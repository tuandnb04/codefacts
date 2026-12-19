"""Repository-wide Python index for ORM models, schemas, wrappers, and helpers."""

from collections import ChainMap
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node, Tree

from codefacts.analyzer import AnalyzerContext, FileEntry
from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    callee_text,
    enclosing_scope_node,
    eval_string_expr,
    is_fstring,
    iter_named_assignments,
    named_assignment,
    parse_imports,
    quoted_field_text,
    quoted_text,
    rel_path_to_modules,
    strip_quotes,
    unwrap_assignment,
    unwrap_decorated,
    unwrap_parens,
    walk_scope,
)
from codefacts.languages.python.constants import (
    DJANGO_ENVIRON_URL_METHODS,
    ENVIRONS_METHODS,
    LOGGER_FACTORY_NAMES,
)
from codefacts.languages.python.indexing.class_attrs import index_class_attributes
from codefacts.languages.python.indexing.http_wrappers import index_http_wrappers
from codefacts.languages.python.indexing.models import (
    DjangoModelInfo,
    RawClass,
    RepoIndex,
    SqlAlchemyModelInfo,
)
from codefacts.languages.python.indexing.orm import (
    PYDANTIC_BASES,
    extract_bases,
    index_orm_models,
)
from codefacts.languages.python.indexing.wrappers import (
    index_fn_param_sdks,
    index_functions,
)
from codefacts.languages.python.patterns import (
    collect_config_clients,
    django_url_config_var,
    extract_pydantic_env_prefix,
    is_http_client_ctor,
    is_os_env_call,
    is_os_environ,
    is_pydantic_base_settings,
    is_starlette_or_decouple_ctor,
    resolve_mounted_config_open,
)
from codefacts.ts_utils import (
    field_text,
    node_text,
    walk,
)

__all__ = [
    "DjangoModelInfo",
    "RepoIndex",
    "SqlAlchemyModelInfo",
    "build_repo_index",
]

_LOGGING_PKG_HINTS = ("logging", "pythonjsonlogger", "structlog", "loguru", "colorlog")


def _expr_reads_config(
    expr: Node,
    src: bytes,
    imap: ImportMap,
    *,
    starlette_vars: Collection[str] = (),
    environs_vars: Collection[str] = (),
) -> bool:
    for sub in walk(expr):
        if sub.type == "subscript":
            val_text = field_text(sub, "value", src)
            if is_os_environ(val_text, imap):
                return True
        elif sub.type == "call":
            callee = callee_text(sub, src)
            fn_node = sub.child_by_field_name("function")
            if is_os_env_call(fn_node, callee, imap, src):
                return True
            if django_url_config_var(callee, imap) is not None:
                return True
            if is_starlette_or_decouple_ctor(callee, imap, include_callable=True):
                return True
            if callee in starlette_vars or callee in environs_vars:
                return True
            if "." in callee:
                obj, attr = callee.rsplit(".", 1)
                if obj in environs_vars and (
                    attr in ENVIRONS_METHODS or attr in DJANGO_ENVIRON_URL_METHODS
                ):
                    return True
            if resolve_mounted_config_open(sub, callee, imap, src)[0] is not None:
                return True
    return False


def _expr_creates_http_client(expr: Node, src: bytes, imap: ImportMap) -> bool:
    """Return True if an AST expression instantiates a tracked HTTP client."""
    for sub in walk(expr):
        if sub.type == "call":
            callee = callee_text(sub, src)
            if is_http_client_ctor(callee, imap):
                return True
    return False


def _match_schema_from_tables(prefix: str, suffix: str, tables: Sequence[str]) -> str | None:
    if not tables:
        return None
    schemas = sorted({t.split(".", 1)[0] for t in tables if "." in t})
    matches = [s for s in schemas if s.startswith(prefix) and s.endswith(suffix)]
    return matches[0] if len(matches) == 1 else None


def _collect_scope_string_defaults(
    scope_node: Node, src: bytes
) -> tuple[dict[str, str], dict[str, Node]]:
    string_defaults: dict[str, str] = {}
    var_exprs: dict[str, Node] = {}
    if scope_node.type == "function_definition":
        params_n = scope_node.child_by_field_name("parameters")
        if params_n is not None:
            for param in params_n.named_children:
                if param.type in ("default_parameter", "typed_default_parameter"):
                    name_n = param.child_by_field_name("name")
                    val_n = param.child_by_field_name("value")
                    if (
                        name_n is not None
                        and val_n is not None
                        and val_n.type == "string"
                        and not is_fstring(val_n)
                    ):
                        string_defaults[node_text(name_n, src)] = quoted_text(val_n, src)
    for sub in walk_scope(scope_node):
        if sub.type != "assignment":
            continue
        pair = named_assignment(sub, src)
        if pair is None:
            continue
        var_name, right = pair
        var_exprs[var_name] = right
        if right.type == "string" and not is_fstring(right):
            string_defaults[var_name] = quoted_text(right, src)
        elif right.type == "call":
            fn_text = callee_text(right, src)
            if fn_text == "getenv" or fn_text.endswith((".get", ".getenv")):
                pos_args, kw_args = call_args(right)
                default_node = pos_args[1] if len(pos_args) >= 2 else kw_args.get("default")
                if (
                    default_node is not None
                    and default_node.type == "string"
                    and not is_fstring(default_node)
                ):
                    string_defaults[var_name] = quoted_text(default_node, src)
    return string_defaults, var_exprs


def _extract_sa_default_schema(
    tree: Tree, src: bytes, tables: Sequence[str] = ()
) -> tuple[int, str] | None:
    """Extract default schema from AST schema_translate_map={None: ...} if present."""
    # Inspect SQLAlchemy multi-tenant schema_translate_map={None: ...} configurations.
    # Priority: 1 = literal/local string, 2 = --tables prefix/suffix, 3 = f-string default.
    scope_cache: dict[int, tuple[dict[str, str], dict[str, Node]]] = {}
    best: tuple[int, str] | None = None

    def _get_scope_info(node: Node) -> tuple[dict[str, str], dict[str, Node]]:
        scope_node = enclosing_scope_node(node) or tree.root_node
        key = scope_node.start_byte
        if key not in scope_cache:
            scope_cache[key] = _collect_scope_string_defaults(scope_node, src)
        return scope_cache[key]

    for node in walk(tree.root_node):
        dict_node: Node | None = None
        if node.type == "keyword_argument":
            k = field_text(node, "name", src)
            if k == "schema_translate_map":
                dict_node = node.child_by_field_name("value")
        elif node.type == "pair":
            k = quoted_field_text(node, "key", src)
            if k == "schema_translate_map":
                dict_node = node.child_by_field_name("value")
        if dict_node is None or dict_node.type != "dictionary":
            continue
        for pair in dict_node.named_children:
            if pair.type != "pair":
                continue
            pair_key = pair.child_by_field_name("key")
            pair_val = pair.child_by_field_name("value")
            if pair_key is None or pair_key.type != "none" or pair_val is None:
                continue
            defaults, exprs = _get_scope_info(dict_node)
            target_node: Node | None = pair_val
            if pair_val.type == "identifier":
                ident = node_text(pair_val, src)
                if ident in defaults:
                    return (1, defaults[ident])
                target_node = exprs.get(ident)
            if target_node is None or target_node.type != "string":
                continue
            if not is_fstring(target_node):
                return (1, quoted_text(target_node, src))

            text_parts = [
                node_text(ch, src) for ch in target_node.children if ch.type == "string_content"
            ]
            prefix = text_parts[0] if text_parts else ""
            suffix = text_parts[-1] if len(text_parts) > 1 else ""
            matched = _match_schema_from_tables(prefix, suffix, tables)
            if matched and (best is None or best[0] > 2):
                best = (2, matched)
                continue

            parts: list[str] = []
            all_resolved = True
            for ch in target_node.children:
                if ch.type == "string_content":
                    parts.append(node_text(ch, src))
                elif ch.type == "interpolation":
                    expr = unwrap_parens(ch.child_by_field_name("expression"))
                    if expr is not None and expr.type == "identifier":
                        ident = node_text(expr, src)
                        if ident in defaults:
                            parts.append(defaults[ident])
                            continue
                    all_resolved = False
                    break
            if all_resolved:
                joined = "".join(parts)
                if joined and (best is None or best[0] > 3):
                    best = (3, joined)
    return best


def _is_django_settings_file(rel_path: str) -> bool:
    p = Path(rel_path)
    return p.name == "settings.py" or "settings" in p.parts[:-1]


def _collect_django_app_dirs(files: list[FileEntry]) -> set[str]:
    app_dirs: set[str] = set()
    for rel_path, abs_path, _ in files:
        rel_obj = Path(rel_path)
        if rel_obj.name == "apps.py" or (abs_path.parent / "migrations").is_dir():
            app_dirs.add(rel_obj.parent.as_posix())
    return app_dirs


def _index_if_branch_constants(
    stmt: Node, rel_path: str, src: bytes, index: RepoIndex, imap: ImportMap
) -> None:
    consts = index.resolve_consts_for_file(rel_path, imap)
    for branch in stmt.named_children:
        if branch.type not in ("block", "else_clause"):
            continue
        for branch_stmt in walk(branch):
            if branch_stmt.type != "assignment":
                continue
            pair = named_assignment(branch_stmt, src)
            if pair is None:
                continue
            var_name, branch_right = pair
            str_val = eval_string_expr(branch_right, src, consts)
            if str_val is not None:
                index.constants_by_file.setdefault(rel_path, {}).setdefault(var_name, str_val)


def _index_sa_core_table(
    rel_path: str,
    var_name: str,
    call_node: Node,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> None:
    table_pos, table_kwargs = call_args(call_node)
    if not table_pos or table_pos[0].type != "string":
        return
    raw_table = quoted_text(table_pos[0], src)
    schema_name = (
        quoted_text(table_kwargs["schema"], src)
        if "schema" in table_kwargs
        else index.orm.sa_default_schema
    )
    raw_full = f"{schema_name}.{raw_table}" if schema_name else raw_table
    resolved_table = ctx.resolve_table(raw_full, strict_whitelist=False) or raw_full

    columns: set[str] = set()
    pk_col = "id"
    for arg_node in table_pos[2:]:
        if arg_node.type != "call":
            continue
        arg_fn = callee_text(arg_node, src).split(".")[-1]
        if arg_fn != "Column":
            continue
        col_pos, col_kwargs = call_args(arg_node)
        if col_pos and col_pos[0].type == "string":
            col_name = quoted_text(col_pos[0], src)
            columns.add(col_name)
            if "primary_key" in col_kwargs and node_text(col_kwargs["primary_key"], src) == "True":
                pk_col = col_name

    sa_info = SqlAlchemyModelInfo(
        name=var_name,
        table=resolved_table,
        rel_path=rel_path,
        pk_column=pk_col,
        columns=columns,
    )
    index.orm.sa_models_by_file[(rel_path, var_name)] = sa_info
    index.orm.sa_models_by_name.setdefault(var_name, []).append(sa_info)


def _record_config_var(rel_path: str, var_name: str, index: RepoIndex) -> None:
    index.config.vars_by_file.setdefault(rel_path, set()).add(var_name)
    if _is_django_settings_file(rel_path):
        index.config.django_settings_vars.add(var_name)


@dataclass(slots=True)
class _Pass1State:
    raw_classes: list[RawClass] = field(default_factory=list)
    raw_class_bases: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    pydantic_classes: dict[str, set[str]] = field(default_factory=dict)
    enum_classes: dict[str, set[str]] = field(default_factory=dict)
    raw_class_strings: dict[tuple[str, str, str], str] = field(default_factory=dict)
    sa_mixin_cols: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    raw_var_instantiations: list[tuple[str, str, str]] = field(default_factory=list)


def _index_module_assignments(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext,
    state: _Pass1State,
    client_vars: tuple[Collection[str], Collection[str]],
) -> None:
    starlette_vars, environs_vars = client_vars
    imports = index.imports_by_file[rel_path]
    local_consts = dict(index.constants_by_file.get(rel_path, {}))
    consts = ChainMap(local_consts, *index.resolve_consts_for_file(rel_path, imports).maps)
    for stmt in tree.root_node.named_children:
        if stmt.type == "if_statement":
            _index_if_branch_constants(stmt, rel_path, src, index, imports)
            continue
        expr = unwrap_assignment(stmt)
        if expr is None:
            continue
        pair = named_assignment(expr, src)
        if pair is None:
            continue
        var_name, right = pair
        str_val = eval_string_expr(right, src, consts)
        if str_val is not None:
            local_consts[var_name] = str_val
            index.constants_by_file.setdefault(rel_path, {})[var_name] = str_val

        if _expr_reads_config(
            right, src, imports, starlette_vars=starlette_vars, environs_vars=environs_vars
        ):
            _record_config_var(rel_path, var_name, index)
        if right.type == "call":
            callee_name = callee_text(right, src)
            callee_short = callee_name.split(".")[-1]
            if callee_short == "Table" and imports.has_package("sqlalchemy"):
                _index_sa_core_table(rel_path, var_name, right, src, index, ctx)
            if callee_short in ("declarative_base", "as_declarative") and imports.has_package(
                "sqlalchemy"
            ):
                index.orm.sa_base_classes_by_file.setdefault(rel_path, set()).add(var_name)
            if callee_short in LOGGER_FACTORY_NAMES:
                index.logs.logger_vars_by_file.setdefault(rel_path, set()).add(var_name)
            if callee_short and callee_short[0].isupper():
                state.raw_var_instantiations.append((rel_path, var_name, callee_name))

        if _expr_creates_http_client(right, src, imports):
            index.outbound.http_client_symbols_by_file.setdefault(rel_path, set()).add(var_name)


_ENUM_BASES = frozenset({"Enum", "StrEnum", "IntEnum", "ReprEnum", "Flag", "IntFlag"})


def _index_class_definitions(
    rel_path: str,
    tree: Tree,
    src: bytes,
    state: _Pass1State,
    index: RepoIndex,
    starlette_vars: Collection[str],
    environs_vars: Collection[str],
) -> None:
    imap = index.imports_by_file.get(rel_path) or ImportMap()
    has_logging_pkg = imap.has_any_package(_LOGGING_PKG_HINTS)

    for node in walk(tree.root_node):
        if node.type != "class_definition":
            continue
        class_name = field_text(node, "name", src)
        index.defined_classes_by_file.setdefault(rel_path, set()).add(class_name)
        bases = extract_bases(node, src)
        state.raw_classes.append(RawClass(rel_path, node, src, bases))
        state.raw_class_bases[(rel_path, class_name)] = bases

        if has_logging_pkg and any(
            base == "Formatter" or base.endswith("Formatter") for base in bases
        ):
            index.logs.formatter_classes_by_file.setdefault(rel_path, set()).add(class_name)
        if any(base in PYDANTIC_BASES for base in bases):
            state.pydantic_classes.setdefault(rel_path, set()).add(class_name)
        if any(base in _ENUM_BASES or base.endswith("Enum") for base in bases):
            state.enum_classes.setdefault(rel_path, set()).add(class_name)

        is_base_settings = is_pydantic_base_settings(
            bases, field_text(node, "superclasses", src), imap
        )
        if is_base_settings:
            state.pydantic_classes.setdefault(rel_path, set()).add(class_name)
            index.config.pydantic_settings_classes_by_file.setdefault(rel_path, set()).add(
                class_name
            )

        body = node.child_by_field_name("body")
        if body is None:
            continue
        cols = state.sa_mixin_cols.setdefault((rel_path, class_name), set())
        for class_stmt in walk_scope(body):
            if class_stmt.type != "assignment":
                continue
            attr_left = class_stmt.child_by_field_name("left")
            attr_right = class_stmt.child_by_field_name("right")
            if attr_left is None or attr_left.type != "identifier":
                continue
            attr_name = node_text(attr_left, src)
            attr_rhs_text = node_text(attr_right, src) if attr_right is not None else ""
            type_node = class_stmt.child_by_field_name("type")
            type_text = node_text(type_node, src) if type_node is not None else ""
            is_class_var = "ClassVar" in type_text
            fn_short = (
                callee_text(attr_right, src).split(".")[-1]
                if (attr_right is not None and attr_right.type == "call")
                else ""
            )
            if fn_short in ("Column", "mapped_column"):
                col_pos, _ = call_args(attr_right) if attr_right is not None else ([], {})
                col_name = (
                    quoted_text(col_pos[0], src)
                    if (col_pos and col_pos[0].type == "string" and not is_fstring(col_pos[0]))
                    else attr_name
                )
                cols.add(col_name)
            elif "Mapped" in type_text and not is_class_var and fn_short != "relationship":
                cols.add(attr_name)
            elif attr_right is not None and attr_right.type == "string":
                state.raw_class_strings[(rel_path, class_name, attr_name)] = strip_quotes(
                    attr_rhs_text
                )
            if (
                is_base_settings
                and attr_name != "model_config"
                and not attr_name.startswith("_")
                and not is_class_var
            ):
                index.config.classes_by_file.setdefault((rel_path, class_name), set()).add(
                    attr_name
                )
            elif attr_right is not None and _expr_reads_config(
                attr_right, src, imap, starlette_vars=starlette_vars, environs_vars=environs_vars
            ):
                index.config.classes_by_file.setdefault((rel_path, class_name), set()).add(
                    attr_name
                )


def _resolve_class_bases(
    raw_class_bases: dict[tuple[str, str], list[str]],
    index: RepoIndex,
) -> None:
    classes_by_name: dict[str, list[tuple[str, str]]] = {}
    for rel_path, class_name in raw_class_bases:
        classes_by_name.setdefault(class_name, []).append((rel_path, class_name))

    for (rel_path, class_name), base_names in raw_class_bases.items():
        imap = index.imports_by_file.get(rel_path)
        resolved: list[tuple[str, str]] = []
        for base_name in base_names:
            target = index.resolve_class_target(rel_path, base_name, imap)
            if target is not None:
                resolved.append(target)
                continue
            candidates = classes_by_name.get(base_name, [])
            if len(candidates) == 1:
                resolved.append(candidates[0])
        if resolved:
            index.class_bases_by_file[(rel_path, class_name)] = resolved


def _propagate_class_hierarchies(
    pydantic_classes: dict[str, set[str]],
    enum_classes: dict[str, set[str]],
    index: RepoIndex,
) -> None:
    changed = True
    while changed:
        changed = False
        for (rel_path, class_name), base_keys in index.class_bases_by_file.items():
            for base_rel, base_name in base_keys:
                for cls_map in (
                    index.logs.formatter_classes_by_file,
                    pydantic_classes,
                    enum_classes,
                    index.config.pydantic_settings_classes_by_file,
                ):
                    if base_name in cls_map.get(base_rel, ()) and class_name not in cls_map.get(
                        rel_path, ()
                    ):
                        cls_map.setdefault(rel_path, set()).add(class_name)
                        changed = True
                base_cfg_attrs = index.config.classes_by_file.get((base_rel, base_name))
                if base_cfg_attrs:
                    cur_attrs = index.config.classes_by_file.setdefault(
                        (rel_path, class_name), set()
                    )
                    if not base_cfg_attrs.issubset(cur_attrs):
                        cur_attrs.update(base_cfg_attrs)
                        changed = True


def _index_call_assignments(
    trees: dict[str, tuple[bytes, Tree]],
    index: RepoIndex,
    factory_keys: Collection[tuple[str, str]],
    on_match: Callable[[str, str], None],
) -> None:
    if not factory_keys:
        return
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        for var_name, right in iter_named_assignments(tree.root_node, src):
            if right.type != "call":
                continue
            callee_ref = callee_text(right, src)
            if index.resolve_in_keys(rel_path, callee_ref, factory_keys, imap) is not None:
                on_match(rel_path, var_name)


def _bind_module_config_instances(
    raw_var_instantiations: list[tuple[str, str, str]], index: RepoIndex
) -> None:
    for rel_path, var_name, callee_ref in raw_var_instantiations:
        imap = index.imports_by_file.get(rel_path)
        target = index.resolve_dotted_target(
            rel_path,
            callee_ref,
            imap,
            predicate=lambda f, s: (f, s) in index.config.classes_by_file,
        )
        if target is not None:
            index.config.var_classes_by_file[(rel_path, var_name)] = target


def build_repo_index(
    files: list[FileEntry],
    ctx: AnalyzerContext,
    trees: dict[str, tuple[bytes, Tree]],
) -> RepoIndex:
    """Run Pass 1 over all Python files to build RepoIndex."""
    # Order matters: imports & module map -> assignments/classes -> cross-file constants
    # -> class MRO & ORM models -> wrappers/factories that depend on resolved models.
    index = RepoIndex()
    app_dirs = _collect_django_app_dirs(files)
    state = _Pass1State()

    best_sa_schema: tuple[int, str] | None = None
    for rel_path, _abs_path, _ in files:
        src, tree = trees[rel_path]
        index.imports_by_file[rel_path] = parse_imports(tree, src, rel_path)
        for mod in rel_path_to_modules(rel_path):
            index.module_to_files.setdefault(mod, []).append(rel_path)
        for stmt in tree.root_node.named_children:
            target = unwrap_decorated(stmt)
            if target.type == "function_definition":
                fn_name = field_text(target, "name", src)
                if fn_name:
                    index.defined_functions_by_file.setdefault(rel_path, set()).add(fn_name)
        if best_sa_schema is None or best_sa_schema[0] > 1:
            cand_schema = _extract_sa_default_schema(tree, src, ctx.tables)
            if cand_schema is not None and (
                best_sa_schema is None or cand_schema[0] < best_sa_schema[0]
            ):
                best_sa_schema = cand_schema
    if best_sa_schema is not None:
        index.orm.sa_default_schema = best_sa_schema[1]

    # Second mini-pass: collect config client instances across all files before indexing uses
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file[rel_path]
        s_vars, e_vars = collect_config_clients(tree, src, imap)
        if s_vars:
            index.config.starlette_vars_by_file[rel_path] = s_vars
        if e_vars:
            index.config.environs_vars_by_file[rel_path] = e_vars

    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file[rel_path]
        imp_s, imp_e = index.resolve_imported_config_clients(rel_path, imap)
        starlette_vars = index.config.starlette_vars_by_file.get(rel_path, set()) | imp_s
        environs_vars = index.config.environs_vars_by_file.get(rel_path, set()) | imp_e
        _index_module_assignments(
            rel_path,
            tree,
            src,
            index,
            ctx,
            state,
            (starlette_vars, environs_vars),
        )
        _index_class_definitions(
            rel_path,
            tree,
            src,
            state,
            index,
            starlette_vars,
            environs_vars,
        )

    # Re-evaluate module constants once all files' constants are populated (for cross-file imports)
    for rel_path, (src, tree) in trees.items():
        imports = index.imports_by_file[rel_path]
        consts = index.resolve_consts_for_file(rel_path, imports)
        for var_name, right in iter_named_assignments(tree.root_node, src):
            if var_name not in index.constants_by_file.get(rel_path, ()):
                str_val = eval_string_expr(right, src, consts)
                if str_val is not None:
                    index.constants_by_file.setdefault(rel_path, {})[var_name] = str_val

    _resolve_class_bases(state.raw_class_bases, index)
    _propagate_class_hierarchies(state.pydantic_classes, state.enum_classes, index)
    for raw_cls in state.raw_classes:
        class_name = field_text(raw_cls.node, "name", raw_cls.src)
        if class_name not in index.config.pydantic_settings_classes_by_file.get(
            raw_cls.rel_path, ()
        ):
            continue
        body = raw_cls.node.child_by_field_name("body")
        if body is None:
            continue
        consts = index.resolve_consts_for_file(
            raw_cls.rel_path, index.imports_by_file[raw_cls.rel_path]
        )
        env_prefix = extract_pydantic_env_prefix(body, raw_cls.src, consts)
        if env_prefix:
            index.config.pydantic_env_prefixes_by_file[(raw_cls.rel_path, class_name)] = env_prefix
    for (rel_path, class_name, attr_name), val in state.raw_class_strings.items():
        if class_name in state.enum_classes.get(rel_path, ()) or (
            attr_name.isupper() and not attr_name.startswith("_")
        ):
            index.enum_values_by_file[(rel_path, class_name, attr_name)] = val
    _bind_module_config_instances(state.raw_var_instantiations, index)
    index_orm_models(
        state.raw_classes, app_dirs, state.sa_mixin_cols, state.pydantic_classes, index, ctx
    )
    index_functions(trees, index)
    _index_call_assignments(
        trees,
        index,
        index.logs.logger_factories_by_file,
        lambda rel, var: index.logs.logger_vars_by_file.setdefault(rel, set()).add(var),
    )
    index_class_attributes(state.raw_classes, index)
    index_http_wrappers(state.raw_classes, trees, index)
    index_fn_param_sdks(trees, index)
    _index_call_assignments(
        trees,
        index,
        index.config.env_wrappers_by_file,
        lambda rel, var: _record_config_var(rel, var, index),
    )
    index.freeze_pass1_caches()
    return index
