"""Extract config_reads from Python env vars, config libraries, and mounted secret files."""

from collections import ChainMap
from collections.abc import Mapping
from dataclasses import dataclass, field

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    ScopeCache,
    attr_parts,
    call_args,
    callee_text,
    enclosing_function,
    eval_string_expr,
    extract_literal_default,
    quoted_text,
    unwrap_assignment,
)
from codefacts.languages.python.constants import (
    DJANGO_ENVIRON_URL_METHODS,
    ENVIRONS_METHODS,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.models import EnvWrapperSpec
from codefacts.languages.python.patterns import (
    collect_config_clients,
    django_url_config_var,
    extract_pydantic_env_prefix,
    is_os_env_call,
    is_os_environ,
    is_pydantic_base_settings,
    resolve_imported_module,
    resolve_mounted_config_open,
)
from codefacts.schema import ConfigRead, UnresolvedItem
from codefacts.ts_utils import (
    field_text,
    node_text,
    walk,
)

_MAX_ASSIGN_WALK_DEPTH = 10
_SCALAR_CONFIG_COERCIONS = frozenset(
    {"Path", "Decimal", "UUID", "URL", "Secret", "CommaSeparatedStrings", "PositiveInt"}
)


def _assigned_name(node: Node, src: bytes, consts: Mapping[str, str] | None = None) -> str:
    """Walk up through wrappers, type annotations, and dict pairs to find target name."""
    cur = node
    for _ in range(_MAX_ASSIGN_WALK_DEPTH):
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
            key_text = quoted_text(key_node, src) if key_node is not None else ""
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
        if parent.type == "argument_list":
            # Stop when a call passes multiple env lookups or constructs a non-coercion class.
            arg_calls = sum(1 for ch in parent.named_children if ch.type in ("call", "subscript"))
            if arg_calls >= 2:
                break
            gp = parent.parent
            if gp is not None and gp.type == "call":
                fn_short = callee_text(gp, src).split(".")[-1]
                if fn_short and fn_short[0].isupper() and fn_short not in _SCALAR_CONFIG_COERCIONS:
                    break
            cur = parent
            continue
        if parent.type in (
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


def _if_body_reads_var(
    cmp_node: Node,
    var_name: str,
    src: bytes,
    imap: ImportMap,
    consts: Mapping[str, str],
) -> bool:
    """Return True if an 'if VAR in os.environ:' body reads os.environ['VAR'] or os.getenv."""
    cur: Node | None = cmp_node.parent
    while cur is not None and cur.type in (
        "boolean_operator",
        "not_operator",
        "parenthesized_expression",
    ):
        cur = cur.parent
    if cur is None or cur.type != "if_statement":
        return False
    consequence = cur.child_by_field_name("consequence")
    if consequence is None:
        return False
    for sub in walk(consequence):
        if sub.type == "subscript":
            target_text = field_text(sub, "value", src)
            key_node = sub.child_by_field_name("subscript")
            if (
                is_os_environ(target_text, imap)
                and key_node is not None
                and eval_string_expr(key_node, src, consts) == var_name
            ):
                return True
        elif sub.type == "call":
            fn_node = sub.child_by_field_name("function")
            fn_text = node_text(fn_node, src)
            if is_os_env_call(fn_node, fn_text, imap, src):
                pos_args, kw_args = call_args(sub)
                arg_node = pos_args[0] if pos_args else kw_args.get("key")
                if arg_node is not None and eval_string_expr(arg_node, src, consts) == var_name:
                    return True
    return False


def _extract_field_call_meta(
    field_call: Node,
    default_var: str,
    src: bytes,
    consts: Mapping[str, str],
) -> tuple[list[str], bool, str, bool]:
    field_pos_args, field_kwargs = call_args(field_call)
    var_names: list[str] = []
    has_explicit_alias = False
    for alias_key in ("env", "validation_alias", "alias"):
        if alias_key not in field_kwargs:
            continue
        alias_node = field_kwargs[alias_key]
        alias_val = eval_string_expr(alias_node, src, consts)
        if alias_val:
            var_names = [alias_val]
            has_explicit_alias = True
            break
        if (
            alias_node.type == "call"
            and callee_text(alias_node, src).split(".")[-1] == "AliasChoices"
        ):
            choice_pos, _ = call_args(alias_node)
            choices = [v for a in choice_pos if (v := eval_string_expr(a, src, consts))]
            if choices:
                var_names = choices
                has_explicit_alias = True
                break
    if not var_names:
        var_names = [default_var]

    default_val = ""
    if "default" in field_kwargs:
        default_val = extract_literal_default(field_kwargs["default"], src, consts)
        required = False
    elif "default_factory" in field_kwargs:
        required = False
    elif field_pos_args and node_text(field_pos_args[0], src) != "...":
        default_val = extract_literal_default(field_pos_args[0], src, consts)
        required = False
    else:
        required = True
    return var_names, required, default_val, has_explicit_alias


def _find_annotated_field_call(type_node: Node | None, src: bytes) -> Node | None:
    if type_node is None or "Annotated" not in node_text(type_node, src):
        return None
    for sub in walk(type_node):
        if sub.type == "call" and callee_text(sub, src).split(".")[-1] == "Field":
            return sub
    return None


def _parse_pydantic_field(
    stmt: Node,
    env_prefix: str,
    rel_path: str,
    src: bytes,
    consts: Mapping[str, str],
) -> list[ConfigRead]:
    expr = unwrap_assignment(stmt)
    if expr is None:
        return []
    left = expr.child_by_field_name("left")
    if left is None or left.type != "identifier":
        return []
    type_node = expr.child_by_field_name("type")
    if type_node is not None and "ClassVar" in node_text(type_node, src):
        return []
    field_name = node_text(left, src)
    if field_name == "model_config" or field_name.startswith("_"):
        return []

    right = expr.child_by_field_name("right")
    var_name = f"{env_prefix}{field_name.upper()}"
    ann_field = _find_annotated_field_call(type_node, src)
    if right is None:
        if ann_field is not None:
            var_names, required, default_val, _ = _extract_field_call_meta(
                ann_field, var_name, src, consts
            )
            return [
                ConfigRead(
                    file=rel_path,
                    line=stmt.start_point[0] + 1,
                    name=field_name,
                    variable=v,
                    required=required,
                    default=default_val,
                )
                for v in var_names
            ]
        return [
            ConfigRead(
                file=rel_path,
                line=stmt.start_point[0] + 1,
                name=field_name,
                variable=var_name,
                required=True,
                default="",
            )
        ]

    is_field_call = right.type == "call" and callee_text(right, src).split(".")[-1] == "Field"
    if not is_field_call:
        var_names = (
            _extract_field_call_meta(ann_field, var_name, src, consts)[0]
            if ann_field is not None
            else [var_name]
        )
        default_val = extract_literal_default(right, src, consts)
        return [
            ConfigRead(
                file=rel_path,
                line=stmt.start_point[0] + 1,
                name=field_name,
                variable=v,
                required=False,
                default=default_val,
            )
            for v in var_names
        ]

    var_names, required, default_val, has_alias = _extract_field_call_meta(
        right, var_name, src, consts
    )
    # Default-side Field(...) wins over Annotated[..., Field(...)] unless it omits an alias.
    if not has_alias and ann_field is not None:
        ann_vars, _, _, ann_has_alias = _extract_field_call_meta(ann_field, var_name, src, consts)
        if ann_has_alias:
            var_names = ann_vars

    return [
        ConfigRead(
            file=rel_path,
            line=stmt.start_point[0] + 1,
            name=field_name,
            variable=v,
            required=required,
            default=default_val,
        )
        for v in var_names
    ]


@dataclass(slots=True)
class _ConfigCtx:
    rel_path: str
    src: bytes
    imap: ImportMap
    index: RepoIndex
    consts: ChainMap[str, str]
    scopes: ScopeCache
    starlette_vars: set[str]
    environs_vars: set[str]
    local_config_names: set[str]
    out: list[ConfigRead] = field(default_factory=list)
    unresolved: list[UnresolvedItem] = field(default_factory=list)

    def consts_for(self, node: Node) -> Mapping[str, str]:
        scope = self.scopes.get(node)
        local_strs = {
            k: v for k, v in scope.var_strings.items() if len(scope.var_exprs.get(k, ())) <= 1
        }
        return ChainMap(local_strs, *self.consts.maps) if local_strs else self.consts


def _handle_pydantic_class(node: Node, ctx: _ConfigCtx) -> None:
    indexed_settings = ctx.index.config.pydantic_settings_classes_by_file.get(
        ctx.rel_path, set()
    )
    cls_name = field_text(node, "name", ctx.src)
    is_settings = cls_name in indexed_settings or is_pydantic_base_settings(
        (), field_text(node, "superclasses", ctx.src), ctx.imap
    )
    if not is_settings:
        return
    body = node.child_by_field_name("body")
    if body is None:
        return
    env_prefix = extract_pydantic_env_prefix(body, ctx.src, ctx.consts)
    if not env_prefix:
        for base_key in ctx.index.iter_class_mro(ctx.rel_path, cls_name)[1:]:
            inherited_prefix = ctx.index.config.pydantic_env_prefixes_by_file.get(base_key, "")
            if inherited_prefix:
                env_prefix = inherited_prefix
                break
    for stmt in body.named_children:
        for parsed in _parse_pydantic_field(
            stmt, env_prefix, ctx.rel_path, ctx.src, ctx.consts
        ):
            ctx.out.append(parsed)
            ctx.local_config_names.add(parsed.name)


def _record(
    ctx: _ConfigCtx,
    line: int,
    name: str,
    variable: str,
    *,
    required: bool,
    default: str = "",
) -> None:
    ctx.out.append(
        ConfigRead(
            file=ctx.rel_path,
            line=line,
            name=name,
            variable=variable,
            required=required,
            default=default,
        )
    )
    ctx.local_config_names.add(name)


def _record_env(
    ctx: _ConfigCtx,
    node: Node,
    line: int,
    var: str,
    default_node: Node | None,
    *,
    default_required: bool,
    consts: Mapping[str, str] | None = None,
) -> None:
    active_consts = consts if consts is not None else ctx.consts
    default = (
        extract_literal_default(default_node, ctx.src, active_consts)
        if default_node is not None
        else ""
    )
    if default_node is None and not default_required:
        cur = node
        while cur.parent is not None and cur.parent.type == "parenthesized_expression":
            cur = cur.parent
        parent = cur.parent
        if (
            parent is not None
            and parent.type == "boolean_operator"
            and parent.child_by_field_name("left") == cur
        ):
            op = parent.child_by_field_name("operator")
            if op is not None and node_text(op, ctx.src) == "or":
                default = extract_literal_default(
                    parent.child_by_field_name("right"), ctx.src, active_consts
                )
    required = False if default_node is not None else default_required
    name = _assigned_name(node, ctx.src, active_consts) or var
    _record(ctx, line, name, var, required=required, default=default)


def _in_env_wrapper(node: Node, ctx: _ConfigCtx) -> bool:
    fn_name = enclosing_function(node, ctx.src)
    return (ctx.rel_path, fn_name) in ctx.index.config.env_wrappers_by_file


def _record_unresolved_config(
    ctx: _ConfigCtx, node: Node, line: int, var_node: Node | None
) -> None:
    if var_node is None or _in_env_wrapper(node, ctx):
        return
    if var_node.type == "identifier":
        reason = f"Dynamic config key from variable '{node_text(var_node, ctx.src)}'"
    elif var_node.type == "attribute":
        reason = f"Dynamic config key from attribute '{node_text(var_node, ctx.src)}'"
    elif var_node.type == "call":
        reason = f"Dynamic config key returned by '{callee_text(var_node, ctx.src)}(...)'"
    else:
        reason = "Dynamic config key expression"
    ctx.unresolved.append(
        UnresolvedItem(file=ctx.rel_path, line=line, kind="config_read", reason=reason)
    )


def _handle_subscript(node: Node, line: int, ctx: _ConfigCtx) -> None:
    target_text = field_text(node, "value", ctx.src)
    if not is_os_environ(target_text, ctx.imap) or _is_env_write(node):
        return
    consts = ctx.consts_for(node)
    subscript_node = node.child_by_field_name("subscript")
    var = eval_string_expr(subscript_node, ctx.src, consts)
    if var:
        _record(ctx, line, _assigned_name(node, ctx.src, consts) or var, var, required=True)
    else:
        _record_unresolved_config(ctx, node, line, subscript_node)


def _handle_comparison(node: Node, line: int, ctx: _ConfigCtx) -> None:
    if len(node.named_children) < 2:
        return
    if not any(not ch.is_named and ch.type in ("in", "not in") for ch in node.children):
        return
    lhs, rhs = node.named_children[0], node.named_children[-1]
    if not is_os_environ(node_text(rhs, ctx.src), ctx.imap):
        return
    consts = ctx.consts_for(node)
    var = eval_string_expr(lhs, ctx.src, consts)
    # Skip bare `if "VAR" in os.environ:` guards when the body immediately reads the same key.
    if var and not _if_body_reads_var(node, var, ctx.src, ctx.imap, consts):
        _record(ctx, line, _assigned_name(node, ctx.src, consts) or var, var, required=False)


def _handle_env_wrapper_call(
    node: Node,
    line: int,
    func_text: str,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    ctx: _ConfigCtx,
) -> bool:
    env_hit = ctx.index.resolve_from_map(
        ctx.rel_path, func_text, ctx.index.config.env_wrappers_by_file, ctx.imap
    )
    if env_hit is None:
        return False
    spec: EnvWrapperSpec = env_hit[1]
    var_node = (
        pos_args[spec.var_param_idx]
        if spec.var_param_idx < len(pos_args)
        else kw_args.get(spec.var_param_name)
    )
    consts = ctx.consts_for(node)
    var = eval_string_expr(var_node, ctx.src, consts)
    if var:
        default_node = None
        if spec.default_param_idx is not None and spec.default_param_idx < len(pos_args):
            default_node = pos_args[spec.default_param_idx]
        elif spec.default_param_name and spec.default_param_name in kw_args:
            default_node = kw_args[spec.default_param_name]
        if default_node is not None:
            _record_env(
                ctx,
                node,
                line,
                var,
                default_node,
                default_required=spec.required_when_omitted,
                consts=consts,
            )
        elif spec.has_default_value:
            name = _assigned_name(node, ctx.src, consts) or var
            _record(ctx, line, name, var, required=False, default=spec.default_value)
        else:
            name = _assigned_name(node, ctx.src, consts) or var
            _record(ctx, line, name, var, required=spec.required_when_omitted)
    else:
        _record_unresolved_config(ctx, node, line, var_node)
    return True


def _handle_environs_attr_call(
    node: Node,
    line: int,
    func_node: Node,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    ctx: _ConfigCtx,
) -> bool:
    obj_text, attr_text = attr_parts(func_node, ctx.src)
    if obj_text not in ctx.environs_vars:
        return False
    consts = ctx.consts_for(node)
    if attr_text in ENVIRONS_METHODS:
        var_node = pos_args[0] if pos_args else kw_args.get("var")
        var = eval_string_expr(var_node, ctx.src, consts)
        if var:
            default_node = pos_args[1] if len(pos_args) > 1 else kw_args.get("default")
            _record_env(ctx, node, line, var, default_node, default_required=True, consts=consts)
        else:
            _record_unresolved_config(ctx, node, line, var_node)
        return True
    if attr_text in DJANGO_ENVIRON_URL_METHODS:
        var_node = pos_args[0] if pos_args else kw_args.get("var")
        var = eval_string_expr(var_node, ctx.src, consts) or DJANGO_ENVIRON_URL_METHODS[attr_text]
        _record_env(
            ctx, node, line, var, kw_args.get("default"), default_required=True, consts=consts
        )
        return True
    return False


def _handle_call(node: Node, line: int, ctx: _ConfigCtx) -> None:
    func_node = node.child_by_field_name("function")
    func_text = node_text(func_node, ctx.src)
    pos_args, kw_args = call_args(node)

    is_os_getenv = is_os_env_call(func_node, func_text, ctx.imap, ctx.src)
    is_environs_call = func_text in ctx.environs_vars
    is_config_callable = func_text in ctx.starlette_vars or (
        resolve_imported_module(func_text, ctx.imap) == "decouple.config"
        and ctx.imap.has_package("decouple")
    )
    consts = ctx.consts_for(node)
    if is_os_getenv or is_config_callable or is_environs_call:
        var_node: Node | None
        if pos_args:
            var_node = pos_args[0]
        elif is_environs_call:
            var_node = kw_args.get("var") or kw_args.get("name") or kw_args.get("key")
        else:
            var_node = kw_args.get("key") or kw_args.get("option")
        var = eval_string_expr(var_node, ctx.src, consts)
        if var:
            default_node = pos_args[1] if len(pos_args) > 1 else kw_args.get("default")
            _record_env(
                ctx,
                node,
                line,
                var,
                default_node,
                default_required=is_config_callable or is_environs_call,
                consts=consts,
            )
        else:
            _record_unresolved_config(ctx, node, line, var_node)
        return

    if _handle_env_wrapper_call(node, line, func_text, pos_args, kw_args, ctx):
        return

    dj_url_var = django_url_config_var(func_text, ctx.imap)
    if dj_url_var is not None:
        var = dj_url_var
        if "env" in kw_args:
            env_var = eval_string_expr(kw_args["env"], ctx.src, consts)
            if env_var:
                var = env_var
        _record_env(
            ctx, node, line, var, kw_args.get("default"), default_required=True, consts=consts
        )
        return

    if func_node is not None and func_node.type == "attribute":
        if _handle_environs_attr_call(node, line, func_node, pos_args, kw_args, ctx):
            return

    mounted_path, mounted_node = resolve_mounted_config_open(
        node, func_text, ctx.imap, ctx.src, consts=consts
    )
    if mounted_path is not None and mounted_node is not None:
        name = _assigned_name(mounted_node, ctx.src, consts) or mounted_path.rsplit("/", 1)[-1]
        _record(ctx, line, name, mounted_path, required=True)
        return
    if mounted_node is not None:
        _record_unresolved_config(ctx, mounted_node, line, mounted_node)


def extract_config_reads(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    local_config_names: set[str],
    *,
    scopes: ScopeCache | None = None,
) -> tuple[list[ConfigRead], list[UnresolvedItem]]:
    starlette_vars, environs_vars = collect_config_clients(tree, src, imap)
    imp_s, imp_e = index.resolve_imported_config_clients(rel_path, imap)
    starlette_vars |= imp_s
    environs_vars |= imp_e
    consts = index.resolve_consts_for_file(rel_path, imap)
    ctx = _ConfigCtx(
        rel_path=rel_path,
        src=src,
        imap=imap,
        index=index,
        consts=consts,
        scopes=scopes if scopes is not None else ScopeCache(tree, src, consts),
        starlette_vars=starlette_vars,
        environs_vars=environs_vars,
        local_config_names=local_config_names,
    )
    for node in walk(tree.root_node):
        line = node.start_point[0] + 1
        if node.type == "class_definition":
            _handle_pydantic_class(node, ctx)
        elif node.type == "subscript":
            _handle_subscript(node, line, ctx)
        elif node.type == "comparison_operator":
            _handle_comparison(node, line, ctx)
        elif node.type == "call":
            _handle_call(node, line, ctx)
    return ctx.out, ctx.unresolved
