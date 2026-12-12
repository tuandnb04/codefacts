"""Python config_reads extractor."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping
from pathlib import Path

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    eval_string_expr,
    node_text,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing import RepoIndex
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


def _assigned_name(node: Node, src: bytes, consts: Mapping[str, str] | None = None) -> str:
    """Walk up through wrappers, type annotations, and dict pairs to find target name."""
    cur: Node | None = node
    for _ in range(10):
        parent = cur.parent if cur is not None else None
        if parent is None:
            break
        if parent.type == "assignment":
            left = parent.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                return node_text(left, src)
            return ""
        if parent.type == "pair":
            key_n = parent.child_by_field_name("key")
            key_txt = strip_quotes(node_text(key_n, src)) if key_n is not None else ""
            if key_n is not None and key_n.type == "identifier" and consts and key_txt in consts:
                key_txt = consts[key_txt]
            gp = parent.parent
            if gp is not None and gp.type == "dictionary":
                ggp = gp.parent
                if ggp is not None and ggp.type == "assignment":
                    d_left = ggp.child_by_field_name("left")
                    if d_left is not None and d_left.type == "identifier" and key_txt:
                        return f"{node_text(d_left, src)}.{key_txt}"
            if key_txt:
                return key_txt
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


def _if_body_reads_var(cmp_node: Node, var_name: str, src: bytes) -> bool:
    """Return True if an `if 'VAR' in os.environ:` immediately reads os.environ['VAR']."""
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
    body_text = node_text(conseq, src)
    return (
        f'os.environ["{var_name}"]' in body_text
        or f"os.environ['{var_name}']" in body_text
        or f'environ["{var_name}"]' in body_text
        or f"environ['{var_name}']" in body_text
    )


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
        if (
            fn_t in ("Config", "starlette.config.Config")
            or imap.symbols.get(fn_t, ("", ""))[1] == "Config"
        ):
            starlette_vars.add(lname)
        elif fn_t in ("Env", "environs.Env") or imap.symbols.get(fn_t, ("", ""))[1] == "Env":
            environs_vars.add(lname)
    for local_name, (mod, orig) in imap.symbols.items():
        if mod in ("decouple", "starlette.config") and orig == "config":
            starlette_vars.add(local_name)
    return starlette_vars, environs_vars


def _extract_pydantic_settings(
    rel_path: str,
    tree: Tree,
    src: bytes,
    out: list[ConfigRead],
    local_config_names: set[str],
) -> None:
    for node in walk(tree.root_node):
        if node.type != "class_definition":
            continue
        if "BaseSettings" not in node_text(node.child_by_field_name("superclasses"), src):
            continue
        body = node.child_by_field_name("body")
        if body is None:
            continue
        env_prefix = ""
        for stmt in body.named_children:
            if stmt.type == "class_definition" and node_text(
                stmt.child_by_field_name("name"), src
            ) == "Config":
                cbody = stmt.child_by_field_name("body")
                if cbody is not None:
                    for cstmt in cbody.named_children:
                        if cstmt.type == "expression_statement" and cstmt.named_children:
                            cex = cstmt.named_children[0]
                            if (
                                cex.type == "assignment"
                                and node_text(cex.child_by_field_name("left"), src) == "env_prefix"
                            ):
                                env_prefix = strip_quotes(
                                    node_text(cex.child_by_field_name("right"), src)
                                )
            elif stmt.type == "expression_statement" and stmt.named_children:
                ex = stmt.named_children[0]
                if (
                    ex.type == "assignment"
                    and node_text(ex.child_by_field_name("left"), src) == "model_config"
                ):
                    m = re.search(
                        r'env_prefix\s*=\s*["\']([^"\']+)["\']',
                        node_text(ex.child_by_field_name("right"), src),
                    )
                    if m:
                        env_prefix = m.group(1)
        for stmt in body.named_children:
            if stmt.type != "expression_statement" or not stmt.named_children:
                continue
            ex = stmt.named_children[0]
            if ex.type != "assignment":
                continue
            left = ex.child_by_field_name("left")
            if left is None or left.type != "identifier":
                continue
            fname = node_text(left, src)
            if fname == "model_config" or fname.startswith("_"):
                continue
            right = ex.child_by_field_name("right")
            var_name = f"{env_prefix}{fname.upper()}"
            req = right is None
            default_val = ""
            if right is not None:
                if (
                    right.type == "call"
                    and node_text(right.child_by_field_name("function"), src).split(".")[-1]
                    == "Field"
                ):
                    fpos, fkw = call_args(right)
                    if "alias" in fkw:
                        var_name = strip_quotes(node_text(fkw["alias"], src))
                    elif "validation_alias" in fkw:
                        var_name = strip_quotes(node_text(fkw["validation_alias"], src))
                    if "default" in fkw:
                        default_val = strip_quotes(node_text(fkw["default"], src))
                        req = False
                    elif fpos and node_text(fpos[0], src) != "...":
                        default_val = strip_quotes(node_text(fpos[0], src))
                        req = False
                    else:
                        req = True
                else:
                    default_val = strip_quotes(node_text(right, src))
                    req = False
            out.append(
                ConfigRead(
                    file=rel_path,
                    line=stmt.start_point[0] + 1,
                    name=fname,
                    variable=var_name,
                    required=req,
                    default=default_val,
                )
            )
            local_config_names.add(fname)


def _extract_subscript_config(
    node: Node,
    rel_path: str,
    line: int,
    src: bytes,
    imap: ImportMap,
    out: list[ConfigRead],
    local_config_names: set[str],
) -> None:
    if not _is_os_environ(node_text(node.child_by_field_name("value"), src), imap) or _is_env_write(
        node
    ):
        return
    sl = node.child_by_field_name("subscript")
    if sl is None or sl.type != "string" or any(c.type == "interpolation" for c in sl.children):
        return
    var = strip_quotes(node_text(sl, src))
    if var:
        name = _assigned_name(node, src) or var
        out.append(ConfigRead(file=rel_path, line=line, name=name, variable=var, required=True))
        local_config_names.add(name)


def _extract_membership_config(
    node: Node,
    rel_path: str,
    line: int,
    src: bytes,
    imap: ImportMap,
    out: list[ConfigRead],
    local_config_names: set[str],
) -> None:
    if len(node.named_children) < 2:
        return
    lhs, rhs = node.named_children[0], node.named_children[-1]
    if not _is_os_environ(node_text(rhs, src), imap) or lhs.type != "string":
        return
    var = strip_quotes(node_text(lhs, src))
    if var and not _if_body_reads_var(node, var, src):
        name = _assigned_name(node, src) or var
        out.append(ConfigRead(file=rel_path, line=line, name=name, variable=var, required=False))
        local_config_names.add(name)


def _extract_call_config(
    node: Node,
    rel_path: str,
    line: int,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    consts: Mapping[str, str],
    starlette_vars: set[str],
    environs_vars: set[str],
    out: list[ConfigRead],
    local_config_names: set[str],
) -> None:
    func_node = node.child_by_field_name("function")
    func_text = node_text(func_node, src)
    pos, kw = call_args(node)

    is_os_getenv = (
        func_text in ("os.getenv", "os.environ.get", "os.environ.setdefault")
        or imap.symbols.get(func_text) == ("os", "getenv")
        or (
            func_node is not None
            and func_node.type == "attribute"
            and _is_os_environ(node_text(func_node.child_by_field_name("object"), src), imap)
            and node_text(func_node.child_by_field_name("attribute"), src) in ("get", "setdefault")
        )
    )
    is_starlette_or_decouple = func_text in starlette_vars or (
        func_text == "decouple.config" and imap.has_package("decouple")
    )

    if is_os_getenv or is_starlette_or_decouple:
        if pos and pos[0].type == "string":
            var = strip_quotes(node_text(pos[0], src))
            default = ""
            required = is_starlette_or_decouple
            if len(pos) > 1:
                default = strip_quotes(node_text(pos[1], src))
                required = False
            elif "default" in kw:
                default = strip_quotes(node_text(kw["default"], src))
                required = False
            name = _assigned_name(node, src, consts) or var
            out.append(
                ConfigRead(
                    file=rel_path,
                    line=line,
                    name=name,
                    variable=var,
                    required=required,
                    default=default,
                )
            )
            local_config_names.add(name)
        return

    short_fn = func_text.split(".")[-1]
    if short_fn in index.env_wrappers:
        spec = index.env_wrappers[short_fn]
        var_node = (
            pos[spec.var_param_idx]
            if spec.var_param_idx < len(pos)
            else kw.get(spec.var_param_name)
        )
        if var_node is not None and var_node.type == "string":
            var = strip_quotes(node_text(var_node, src))
            default = ""
            required = True
            if spec.default_param_idx is not None and spec.default_param_idx < len(pos):
                default = strip_quotes(node_text(pos[spec.default_param_idx], src))
                required = False
            elif spec.default_param_name and spec.default_param_name in kw:
                default = strip_quotes(node_text(kw[spec.default_param_name], src))
                required = False
            name = _assigned_name(node, src, consts) or var
            out.append(
                ConfigRead(
                    file=rel_path,
                    line=line,
                    name=name,
                    variable=var,
                    required=required,
                    default=default,
                )
            )
            local_config_names.add(name)
        return

    if func_text in ("dj_database_url.config", "django_cache_url.config"):
        var = "DATABASE_URL" if "database" in func_text else "CACHE_URL"
        if "env" in kw:
            ev = eval_string_expr(kw["env"], src, consts)
            if ev:
                var = ev
        default = strip_quotes(node_text(kw["default"], src)) if "default" in kw else ""
        name = _assigned_name(node, src, consts) or var
        out.append(
            ConfigRead(
                file=rel_path,
                line=line,
                name=name,
                variable=var,
                required="default" not in kw,
                default=default,
            )
        )
        local_config_names.add(name)
        return

    if func_node is not None and func_node.type == "attribute":
        obj_t = node_text(func_node.child_by_field_name("object"), src)
        attr_t = node_text(func_node.child_by_field_name("attribute"), src)
        if (
            obj_t in environs_vars
            and attr_t in _ENVIRONS_METHODS
            and pos
            and pos[0].type == "string"
        ):
            var = strip_quotes(node_text(pos[0], src))
            default = strip_quotes(node_text(kw["default"], src)) if "default" in kw else ""
            name = _assigned_name(node, src, consts) or var
            out.append(
                ConfigRead(
                    file=rel_path,
                    line=line,
                    name=name,
                    variable=var,
                    required="default" not in kw,
                    default=default,
                )
            )
            local_config_names.add(name)
            return

    if (
        (
            func_text in ("open", "Path", "pathlib.Path")
            or imap.symbols.get(func_text) == ("pathlib", "Path")
        )
        and pos
        and pos[0].type == "string"
    ):
        fpath = strip_quotes(node_text(pos[0], src))
        if fpath.startswith(_MOUNTED_PATH_PREFIXES):
            name = _assigned_name(node, src, consts) or Path(fpath).name
            out.append(
                ConfigRead(file=rel_path, line=line, name=name, variable=fpath, required=True)
            )
            local_config_names.add(name)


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
    mod_consts = {k[1]: v for k, v in index.module_constants.items() if k[0] == rel_path}
    consts = ChainMap(mod_consts, index.global_constants)

    starlette_vars, environs_vars = _collect_config_clients(tree, src, imap)
    _extract_pydantic_settings(rel_path, tree, src, out, local_config_names)

    for node in walk(tree.root_node):
        line = node.start_point[0] + 1
        if node.type == "subscript":
            _extract_subscript_config(node, rel_path, line, src, imap, out, local_config_names)
        elif node.type == "comparison_operator":
            _extract_membership_config(node, rel_path, line, src, imap, out, local_config_names)
        elif node.type == "call":
            _extract_call_config(
                node,
                rel_path,
                line,
                src,
                imap,
                index,
                consts,
                starlette_vars,
                environs_vars,
                out,
                local_config_names,
            )

    return out
