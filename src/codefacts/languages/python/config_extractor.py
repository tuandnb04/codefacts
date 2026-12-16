"""Python config_reads extractor."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    eval_string_expr,
    iter_dict_literal_entries,
    node_text,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.models import EnvWrapperSpec
from codefacts.schema import ConfigRead

_ENVIRONS_METHODS = frozenset(
    {
        "str",
        "int",
        "bool",
        "float",
        "list",
        "dict",
        "json",
        "url",
        "path",
        "uuid",
        "decimal",
        "datetime",
        "date",
        "time",
        "timedelta",
        "enum",
        "log_level",
        "raw",
    }
)
_MOUNTED_PATH_PREFIXES = (
    "/etc/",
    "/run/secrets/",
    "/var/run/secrets/",
    "/secrets/",
    "/var/secrets/",
    "/config/",
)


def _extract_default_str(
    node: Node | None, src: bytes, consts: Mapping[str, str]
) -> str:
    """Extract a clean string representation for literal/constant config defaults."""
    if node is None:
        return ""
    sval = eval_string_expr(node, src, consts)
    if sval is not None:
        return sval
    if node.type in ("integer", "float", "true", "false", "none"):
        return node_text(node, src)
    if (
        node.type == "unary_operator"
        and node.named_children
        and node.named_children[0].type in ("integer", "float")
    ):
        return node_text(node, src)
    return ""


def _assigned_name(node: Node, src: bytes, consts: Mapping[str, str] | None = None) -> str:
    """Walk up through wrappers, type annotations, and dict pairs to find target name."""
    cur = node
    for _ in range(10):
        parent = cur.parent
        if parent is None:
            break
        if parent.type == "assignment":
            left = parent.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                return node_text(left, src)
            return ""
        if parent.type == "pair":
            key_node = parent.child_by_field_name("key")
            key_text = strip_quotes(node_text(key_node, src)) if key_node is not None else ""
            if (
                key_node is not None
                and key_node.type == "identifier"
                and consts
                and key_text in consts
            ):
                key_text = consts[key_text]
            grandparent = parent.parent
            if grandparent is not None and grandparent.type == "dictionary":
                great_grandparent = grandparent.parent
                if great_grandparent is not None and great_grandparent.type == "assignment":
                    dict_left = great_grandparent.child_by_field_name("left")
                    if dict_left is not None and dict_left.type == "identifier" and key_text:
                        return f"{node_text(dict_left, src)}.{key_text}"
            if key_text:
                return key_text
        if parent.type in (
            "argument_list",
            "call",
            "attribute",
            "parenthesized_expression",
            "conditional_expression",
            "boolean_operator",
            "comparison_operator",
            "not_operator",
            "type",
        ):
            cur = parent
            continue
        break
    return ""


def _is_env_write(subscript_node: Node) -> bool:
    parent = subscript_node.parent
    if parent is None:
        return False
    if parent.type in ("assignment", "augmented_assignment"):
        return parent.child_by_field_name("left") == subscript_node
    return parent.type == "delete_statement"


def _is_os_environ(text: str, imap: ImportMap) -> bool:
    return text == "os.environ" or imap.symbols.get(text) == ("os", "environ")


def _if_body_reads_var(
    cmp_node: Node, var_name: str, src: bytes, imports: ImportMap
) -> bool:
    """Return True if an `if 'VAR' in os.environ:` body reads os.environ['VAR'] or .get('VAR')."""
    cur: Node | None = cmp_node.parent
    while cur is not None and cur.type in (
        "boolean_operator",
        "not_operator",
        "parenthesized_expression",
    ):
        cur = cur.parent
    if cur is None or cur.type != "if_statement":
        return False
    conseq = cur.child_by_field_name("consequence")
    if conseq is None:
        return False
    for sub in walk(conseq):
        if sub.type == "subscript":
            target_text = node_text(sub.child_by_field_name("value"), src)
            key_node = sub.child_by_field_name("subscript")
            if (
                _is_os_environ(target_text, imports)
                and key_node is not None
                and key_node.type == "string"
                and strip_quotes(node_text(key_node, src)) == var_name
            ):
                return True
        elif sub.type == "call":
            fn_node = sub.child_by_field_name("function")
            if fn_node is not None and fn_node.type == "attribute":
                obj_text = node_text(fn_node.child_by_field_name("object"), src)
                attr_text = node_text(fn_node.child_by_field_name("attribute"), src)
                if _is_os_environ(obj_text, imports) and attr_text in ("get", "setdefault"):
                    pos_args, _ = call_args(sub)
                    if (
                        pos_args
                        and pos_args[0].type == "string"
                        and strip_quotes(node_text(pos_args[0], src)) == var_name
                    ):
                        return True
    return False


def _is_starlette_or_decouple_ctor(fn_t: str, imap: ImportMap) -> bool:
    if fn_t in ("starlette.config.Config", "decouple.Config"):
        return True
    mod, orig = imap.symbols.get(fn_t, ("", ""))
    if orig == "Config":
        return mod in ("starlette.config", "decouple")
    # Only treat bare `Config(...)` as a config client when starlette/decouple is imported.
    if fn_t == "Config":
        return imap.has_package("starlette.config") or imap.has_package("decouple")
    return False


def _is_environs_ctor(fn_t: str, imap: ImportMap) -> bool:
    if fn_t == "environs.Env":
        return True
    mod, orig = imap.symbols.get(fn_t, ("", ""))
    if orig == "Env":
        return mod == "environs"
    if fn_t == "Env":
        return imap.has_package("environs")
    return False


def _collect_config_clients(tree: Tree, src: bytes, imap: ImportMap) -> tuple[set[str], set[str]]:
    starlette_vars: set[str] = set()
    environs_vars: set[str] = set()
    for node in walk(tree.root_node):
        if node.type != "assignment":
            continue
        left = node.child_by_field_name("left")
        right = node.child_by_field_name("right")
        if left is None or left.type != "identifier" or right is None or right.type != "call":
            continue
        fn_t = node_text(right.child_by_field_name("function"), src)
        lname = node_text(left, src)
        if _is_starlette_or_decouple_ctor(fn_t, imap):
            starlette_vars.add(lname)
        elif _is_environs_ctor(fn_t, imap):
            environs_vars.add(lname)
    for local_name, (mod, orig) in imap.symbols.items():
        if mod in ("decouple", "starlette.config") and orig == "config":
            starlette_vars.add(local_name)
    return starlette_vars, environs_vars


@dataclass(frozen=True)
class _ConfigExtractCtx:
    rel_path: str
    src: bytes
    imports: ImportMap
    index: RepoIndex
    consts: Mapping[str, str]
    starlette_vars: set[str]
    environs_vars: set[str]
    out: list[ConfigRead]
    local_config_names: set[str]


def _record_config_read(
    cfg: _ConfigExtractCtx,
    line: int,
    name: str,
    variable: str,
    *,
    required: bool,
    default: str = "",
) -> None:
    cfg.out.append(
        ConfigRead(
            file=cfg.rel_path,
            line=line,
            name=name,
            variable=variable,
            required=required,
            default=default,
        )
    )
    cfg.local_config_names.add(name)


def _extract_pydantic_env_prefix(
    body: Node, src: bytes, consts: Mapping[str, str]
) -> str:
    for stmt in body.named_children:
        if (
            stmt.type == "class_definition"
            and node_text(stmt.child_by_field_name("name"), src) == "Config"
        ):
            config_body = stmt.child_by_field_name("body")
            if config_body is None:
                continue
            for config_stmt in config_body.named_children:
                if config_stmt.type != "expression_statement" or not config_stmt.named_children:
                    continue
                config_expr = config_stmt.named_children[0]
                if (
                    config_expr.type == "assignment"
                    and node_text(config_expr.child_by_field_name("left"), src) == "env_prefix"
                ):
                    val = eval_string_expr(config_expr.child_by_field_name("right"), src, consts)
                    return val if val is not None else ""
        elif stmt.type == "expression_statement" and stmt.named_children:
            expr = stmt.named_children[0]
            if (
                expr.type == "assignment"
                and node_text(expr.child_by_field_name("left"), src) == "model_config"
            ):
                rhs = expr.child_by_field_name("right")
                if rhs is not None and rhs.type == "call":
                    _, mc_kwargs = call_args(rhs)
                    if "env_prefix" in mc_kwargs:
                        val = eval_string_expr(mc_kwargs["env_prefix"], src, consts)
                        if val is not None:
                            return val
                elif rhs is not None and rhs.type == "dictionary":
                    for k, v in iter_dict_literal_entries(rhs, src):
                        if k == "env_prefix":
                            val = eval_string_expr(v, src, consts)
                            if val is not None:
                                return val
    return ""


def _parse_pydantic_field(
    stmt: Node,
    env_prefix: str,
    rel_path: str,
    src: bytes,
    consts: Mapping[str, str],
) -> ConfigRead | None:
    if stmt.type != "expression_statement" or not stmt.named_children:
        return None
    expr = stmt.named_children[0]
    if expr.type != "assignment":
        return None
    left = expr.child_by_field_name("left")
    if left is None or left.type != "identifier":
        return None
    field_name = node_text(left, src)
    if field_name == "model_config" or field_name.startswith("_"):
        return None

    right = expr.child_by_field_name("right")
    var_name = f"{env_prefix}{field_name.upper()}"
    if right is None:
        return ConfigRead(
            file=rel_path,
            line=stmt.start_point[0] + 1,
            name=field_name,
            variable=var_name,
            required=True,
            default="",
        )

    is_field_call = (
        right.type == "call"
        and node_text(right.child_by_field_name("function"), src).split(".")[-1] == "Field"
    )
    if not is_field_call:
        return ConfigRead(
            file=rel_path,
            line=stmt.start_point[0] + 1,
            name=field_name,
            variable=var_name,
            required=False,
            default=_extract_default_str(right, src, consts),
        )

    field_pos_args, field_kwargs = call_args(right)
    for alias_key in ("env", "validation_alias", "alias"):
        if alias_key in field_kwargs:
            alias_val = eval_string_expr(field_kwargs[alias_key], src, consts)
            if alias_val:
                var_name = alias_val
                break

    default_val = ""
    if "default" in field_kwargs:
        default_val = _extract_default_str(field_kwargs["default"], src, consts)
        required = False
    elif "default_factory" in field_kwargs:
        required = False
    elif field_pos_args and node_text(field_pos_args[0], src) != "...":
        default_val = _extract_default_str(field_pos_args[0], src, consts)
        required = False
    else:
        required = True

    return ConfigRead(
        file=rel_path,
        line=stmt.start_point[0] + 1,
        name=field_name,
        variable=var_name,
        required=required,
        default=default_val,
    )


def _extract_pydantic_settings(tree: Tree, cfg: _ConfigExtractCtx) -> None:
    indexed_settings = cfg.index.pydantic_settings_classes_by_file.get(cfg.rel_path, set())
    for node in walk(tree.root_node):
        if node.type != "class_definition":
            continue
        cls_name = node_text(node.child_by_field_name("name"), cfg.src)
        is_settings = cls_name in indexed_settings or "BaseSettings" in node_text(
            node.child_by_field_name("superclasses"), cfg.src
        )
        if not is_settings:
            continue
        body = node.child_by_field_name("body")
        if body is None:
            continue
        env_prefix = _extract_pydantic_env_prefix(body, cfg.src, cfg.consts)
        for stmt in body.named_children:
            parsed = _parse_pydantic_field(stmt, env_prefix, cfg.rel_path, cfg.src, cfg.consts)
            if parsed is not None:
                cfg.out.append(parsed)
                cfg.local_config_names.add(parsed.name)


def _extract_subscript_config(node: Node, line: int, cfg: _ConfigExtractCtx) -> None:
    target_text = node_text(node.child_by_field_name("value"), cfg.src)
    if not _is_os_environ(target_text, cfg.imports) or _is_env_write(node):
        return
    subscript_node = node.child_by_field_name("subscript")
    if (
        subscript_node is None
        or subscript_node.type != "string"
        or any(c.type == "interpolation" for c in subscript_node.children)
    ):
        return
    var = strip_quotes(node_text(subscript_node, cfg.src))
    if var:
        name = _assigned_name(node, cfg.src, cfg.consts) or var
        _record_config_read(cfg, line, name, var, required=True)


def _extract_membership_config(node: Node, line: int, cfg: _ConfigExtractCtx) -> None:
    if len(node.named_children) < 2:
        return
    lhs, rhs = node.named_children[0], node.named_children[-1]
    if not _is_os_environ(node_text(rhs, cfg.src), cfg.imports) or lhs.type != "string":
        return
    var = strip_quotes(node_text(lhs, cfg.src))
    if var and not _if_body_reads_var(node, var, cfg.src, cfg.imports):
        name = _assigned_name(node, cfg.src, cfg.consts) or var
        _record_config_read(cfg, line, name, var, required=False)


def _extract_env_call(
    node: Node,
    line: int,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    *,
    default_required: bool,
    cfg: _ConfigExtractCtx,
) -> None:
    if not pos_args or pos_args[0].type != "string":
        return
    var = strip_quotes(node_text(pos_args[0], cfg.src))
    default = ""
    required = default_required
    if len(pos_args) > 1:
        default = _extract_default_str(pos_args[1], cfg.src, cfg.consts)
        required = False
    elif "default" in kw_args:
        default = _extract_default_str(kw_args["default"], cfg.src, cfg.consts)
        required = False
    name = _assigned_name(node, cfg.src, cfg.consts) or var
    _record_config_read(cfg, line, name, var, required=required, default=default)


def _extract_env_wrapper_call(
    node: Node,
    line: int,
    spec: EnvWrapperSpec,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    cfg: _ConfigExtractCtx,
) -> None:
    var_node = (
        pos_args[spec.var_param_idx]
        if spec.var_param_idx < len(pos_args)
        else kw_args.get(spec.var_param_name)
    )
    if var_node is None or var_node.type != "string":
        return
    var = strip_quotes(node_text(var_node, cfg.src))
    default = ""
    required = True
    if spec.default_param_idx is not None and spec.default_param_idx < len(pos_args):
        default = _extract_default_str(pos_args[spec.default_param_idx], cfg.src, cfg.consts)
        required = False
    elif spec.default_param_name and spec.default_param_name in kw_args:
        default = _extract_default_str(kw_args[spec.default_param_name], cfg.src, cfg.consts)
        required = False
    name = _assigned_name(node, cfg.src, cfg.consts) or var
    _record_config_read(cfg, line, name, var, required=required, default=default)


def _is_os_env_call(func_node: Node | None, func_text: str, imap: ImportMap, src: bytes) -> bool:
    if func_text in ("os.getenv", "os.environ.get", "os.environ.setdefault"):
        return True
    if imap.symbols.get(func_text) == ("os", "getenv"):
        return True
    return (
        func_node is not None
        and func_node.type == "attribute"
        and _is_os_environ(node_text(func_node.child_by_field_name("object"), src), imap)
        and node_text(func_node.child_by_field_name("attribute"), src) in ("get", "setdefault")
    )


def _extract_url_config_lib(
    func_text: str,
    line: int,
    kw_args: dict[str, Node],
    node: Node,
    cfg: _ConfigExtractCtx,
) -> bool:
    if func_text not in ("dj_database_url.config", "django_cache_url.config"):
        return False
    var = "DATABASE_URL" if "database" in func_text else "CACHE_URL"
    if "env" in kw_args:
        env_var = eval_string_expr(kw_args["env"], cfg.src, cfg.consts)
        if env_var:
            var = env_var
    default = (
        _extract_default_str(kw_args["default"], cfg.src, cfg.consts)
        if "default" in kw_args
        else ""
    )
    name = _assigned_name(node, cfg.src, cfg.consts) or var
    _record_config_read(cfg, line, name, var, required="default" not in kw_args, default=default)
    return True


def _extract_environs_method(
    func_node: Node | None,
    line: int,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    node: Node,
    cfg: _ConfigExtractCtx,
) -> bool:
    if func_node is None or func_node.type != "attribute":
        return False
    obj_text = node_text(func_node.child_by_field_name("object"), cfg.src)
    attr_text = node_text(func_node.child_by_field_name("attribute"), cfg.src)
    if (
        obj_text not in cfg.environs_vars
        or attr_text not in _ENVIRONS_METHODS
        or not pos_args
        or pos_args[0].type != "string"
    ):
        return False
    var = strip_quotes(node_text(pos_args[0], cfg.src))
    default = (
        _extract_default_str(kw_args["default"], cfg.src, cfg.consts)
        if "default" in kw_args
        else ""
    )
    name = _assigned_name(node, cfg.src, cfg.consts) or var
    _record_config_read(cfg, line, name, var, required="default" not in kw_args, default=default)
    return True


def _extract_call_config(node: Node, line: int, cfg: _ConfigExtractCtx) -> None:
    func_node = node.child_by_field_name("function")
    func_text = node_text(func_node, cfg.src)
    pos_args, kw_args = call_args(node)

    is_os_getenv = _is_os_env_call(func_node, func_text, cfg.imports, cfg.src)
    is_starlette_or_decouple = (
        func_text in cfg.starlette_vars
        or func_text in cfg.environs_vars
        or (func_text == "decouple.config" and cfg.imports.has_package("decouple"))
    )
    if is_os_getenv or is_starlette_or_decouple:
        _extract_env_call(
            node, line, pos_args, kw_args, default_required=is_starlette_or_decouple, cfg=cfg
        )
        return

    env_hit = cfg.index.resolve_from_map(
        cfg.rel_path, func_text, cfg.index.env_wrappers_by_file, cfg.imports
    )
    if env_hit is not None:
        _extract_env_wrapper_call(node, line, env_hit[1], pos_args, kw_args, cfg)
        return

    if _extract_url_config_lib(func_text, line, kw_args, node, cfg):
        return
    if _extract_environs_method(func_node, line, pos_args, kw_args, node, cfg):
        return

    is_file_open = (
        func_text in ("open", "Path", "pathlib.Path")
        or cfg.imports.symbols.get(func_text) == ("pathlib", "Path")
    )
    if is_file_open and pos_args and pos_args[0].type == "string":
        file_path = strip_quotes(node_text(pos_args[0], cfg.src))
        if file_path.startswith(_MOUNTED_PATH_PREFIXES):
            name = _assigned_name(node, cfg.src, cfg.consts) or Path(file_path).name
            _record_config_read(cfg, line, name, file_path, required=True)


def extract_config_reads(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    local_config_names: set[str],
) -> list[ConfigRead]:
    """Extract all config_reads from a Python file."""
    out: list[ConfigRead] = []
    consts = index.resolve_consts_for_file(rel_path, imap)
    starlette_vars, environs_vars = _collect_config_clients(tree, src, imap)
    cfg = _ConfigExtractCtx(
        rel_path=rel_path,
        src=src,
        imports=imap,
        index=index,
        consts=consts,
        starlette_vars=starlette_vars,
        environs_vars=environs_vars,
        out=out,
        local_config_names=local_config_names,
    )
    _extract_pydantic_settings(tree, cfg)

    for node in walk(tree.root_node):
        line = node.start_point[0] + 1
        if node.type == "subscript":
            _extract_subscript_config(node, line, cfg)
        elif node.type == "comparison_operator":
            _extract_membership_config(node, line, cfg)
        elif node.type == "call":
            _extract_call_config(node, line, cfg)

    return out
