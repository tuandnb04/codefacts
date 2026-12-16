"""Pass 1 repository index for Python: ORM models, schemas, wrappers, and helpers."""

from __future__ import annotations

from pathlib import Path

from tree_sitter import Node, Parser, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    PY_LANGUAGE,
    ImportMap,
    call_args,
    eval_string_expr,
    node_text,
    parse_imports,
    rel_path_to_modules,
    strip_quotes,
    walk,
)
from codefacts.languages.python.client_specs import is_http_client_ctor
from codefacts.languages.python.indexing.http_wrappers import (
    index_class_http_wrappers,
    index_module_http_wrappers,
)
from codefacts.languages.python.indexing.models import (
    DjangoModelInfo,
    RepoIndex,
    SqlAlchemyModelInfo,
)
from codefacts.languages.python.indexing.orm import (
    PYDANTIC_BASES,
    extract_bases,
    index_orm_models,
)
from codefacts.languages.python.indexing.wrappers import (
    index_class_attributes,
    index_fn_param_sdks,
    index_functions,
)

__all__ = [
    "DjangoModelInfo",
    "RepoIndex",
    "SqlAlchemyModelInfo",
    "build_repo_index",
]

_MOUNTED_CONFIG_PREFIXES = (
    "/etc/",
    "/run/secrets/",
    "/var/run/secrets/",
    "/secrets/",
    "/var/secrets/",
    "/config/",
)
_LOGGING_PKG_HINTS = ("logging", "pythonjsonlogger", "structlog", "loguru", "colorlog")
_LOGGER_FACTORY_NAMES = frozenset({"getLogger", "get_logger", "get_task_logger"})


def _expr_reads_config(expr: Node, src: bytes, imports: ImportMap) -> bool:
    """Return True if an AST expression reads env vars, config libs, or mounted secret files."""
    for sub in walk(expr):
        if sub.type == "subscript":
            val_text = node_text(sub.child_by_field_name("value"), src)
            if val_text == "os.environ" or imports.symbols.get(val_text) == ("os", "environ"):
                return True
        elif sub.type == "call":
            callee = node_text(sub.child_by_field_name("function"), src)
            sym_mod, sym_orig = imports.symbols.get(callee, ("", ""))
            if callee in ("os.getenv", "os.environ.get", "os.environ.setdefault") or (
                sym_mod == "os" and sym_orig == "getenv"
            ):
                return True
            if callee in ("dj_database_url.config", "django_cache_url.config"):
                return True
            if (
                sym_mod in ("decouple", "starlette.config") and sym_orig in ("config", "Config")
            ) or callee in ("starlette.config.Config", "decouple.config"):
                return True
            if (
                callee in ("Config", "config")
                and (imports.has_package("starlette.config") or imports.has_package("decouple"))
            ):
                return True
            if imports.has_package("environs") and "." in callee:
                return True
            if callee in ("open", "Path", "pathlib.Path") or (
                sym_mod == "pathlib" and sym_orig == "Path"
            ):
                pos_args, _ = call_args(sub)
                if pos_args and pos_args[0].type == "string":
                    if strip_quotes(node_text(pos_args[0], src)).startswith(
                        _MOUNTED_CONFIG_PREFIXES
                    ):
                        return True
    return False


def _expr_creates_http_client(expr: Node, src: bytes, imports: ImportMap) -> bool:
    """Return True if an AST expression instantiates a tracked HTTP client."""
    for sub in walk(expr):
        if sub.type == "call":
            callee = node_text(sub.child_by_field_name("function"), src)
            if is_http_client_ctor(callee, imports):
                return True
    return False


def _extract_sa_default_schema(tree: Tree, src: bytes) -> str:
    """Extract default schema from AST `schema_translate_map={None: ...}` if present."""
    for node in walk(tree.root_node):
        dict_node: Node | None = None
        if node.type == "keyword_argument":
            k = node_text(node.child_by_field_name("name"), src)
            if k == "schema_translate_map":
                dict_node = node.child_by_field_name("value")
        elif node.type == "pair":
            k = strip_quotes(node_text(node.child_by_field_name("key"), src))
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
            if pair_val.type == "string":
                if not any(ch.type == "interpolation" for ch in pair_val.children):
                    return strip_quotes(node_text(pair_val, src))
                # Normalize dynamic template parts (e.g. `org_{slug}`) to `default` for matching.
                parts = [
                    "default" if ch.type == "interpolation" else node_text(ch, src)
                    for ch in pair_val.children
                    if ch.type in ("string_content", "interpolation")
                ]
                joined = "".join(parts)
                if joined:
                    return joined
    return ""


def _is_django_settings_file(rel_path: str) -> bool:
    p = Path(rel_path)
    return p.name == "settings.py" or "settings" in p.parts[:-1]


def _collect_django_app_dirs(files: list[tuple[str, Path, str]]) -> set[str]:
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
            branch_left = branch_stmt.child_by_field_name("left")
            branch_right = branch_stmt.child_by_field_name("right")
            if branch_left is None or branch_left.type != "identifier" or branch_right is None:
                continue
            var_name = node_text(branch_left, src)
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
    raw_table = strip_quotes(node_text(table_pos[0], src))
    schema_name = (
        strip_quotes(node_text(table_kwargs["schema"], src))
        if "schema" in table_kwargs
        else index.sa_default_schema
    )
    raw_full = f"{schema_name}.{raw_table}" if schema_name else raw_table
    resolved_table = index.resolve_table(raw_full, ctx, strict_whitelist=False) or raw_full

    columns: set[str] = set()
    pk_col = "id"
    for arg_node in table_pos[2:]:
        if arg_node.type != "call":
            continue
        arg_fn = node_text(arg_node.child_by_field_name("function"), src).split(".")[-1]
        if arg_fn != "Column":
            continue
        col_pos, col_kwargs = call_args(arg_node)
        if col_pos and col_pos[0].type == "string":
            col_name = strip_quotes(node_text(col_pos[0], src))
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
    index.sa_models_by_file[(rel_path, var_name)] = sa_info
    index.sa_models_by_name.setdefault(var_name, []).append(sa_info)


def _record_config_var(rel_path: str, var_name: str, index: RepoIndex) -> None:
    index.config_vars_by_file.setdefault(rel_path, set()).add(var_name)
    if _is_django_settings_file(rel_path):
        index.django_settings_vars.add(var_name)


def _index_module_assignments(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
    ctx: AnalyzerContext,
    raw_var_instantiations: list[tuple[str, str, str]],
) -> None:
    imports = index.imports_by_file[rel_path]
    consts = index.resolve_consts_for_file(rel_path, imports)
    for stmt in tree.root_node.named_children:
        if stmt.type == "if_statement":
            _index_if_branch_constants(stmt, rel_path, src, index, imports)
            continue
        if stmt.type != "expression_statement" or not stmt.named_children:
            continue
        expr = stmt.named_children[0]
        if expr.type != "assignment":
            continue
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if left is None or left.type != "identifier" or right is None:
            continue

        var_name = node_text(left, src)
        str_val = eval_string_expr(right, src, consts)
        if str_val is not None:
            consts.maps[0][var_name] = str_val
            index.constants_by_file.setdefault(rel_path, {})[var_name] = str_val

        if _expr_reads_config(right, src, imports):
            _record_config_var(rel_path, var_name, index)
        if right.type == "call":
            callee_name = node_text(right.child_by_field_name("function"), src)
            callee_short = callee_name.split(".")[-1]
            if callee_short == "Table" and imports.has_package("sqlalchemy"):
                _index_sa_core_table(rel_path, var_name, right, src, index, ctx)
            if callee_short in ("declarative_base", "as_declarative") and imports.has_package(
                "sqlalchemy"
            ):
                index.sa_base_classes_by_file.setdefault(rel_path, set()).add(var_name)
            if callee_short in _LOGGER_FACTORY_NAMES:
                index.logger_vars_by_file.setdefault(rel_path, set()).add(var_name)
            if is_http_client_ctor(callee_name, imports):
                index.http_client_symbols_by_file.setdefault(rel_path, set()).add(var_name)
            if callee_short and callee_short[0].isupper():
                raw_var_instantiations.append((rel_path, var_name, callee_name))

        if _expr_creates_http_client(right, src, imports):
            index.http_client_symbols_by_file.setdefault(rel_path, set()).add(var_name)


def _index_class_definitions(
    rel_path: str,
    tree: Tree,
    src: bytes,
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    raw_class_bases: dict[tuple[str, str], list[str]],
    pydantic_classes: dict[str, set[str]],
    sa_mixin_cols: dict[tuple[str, str], set[str]],
    index: RepoIndex,
) -> None:
    imap = index.imports_by_file.get(rel_path) or ImportMap()
    has_logging_pkg = any(imap.has_package(p) for p in _LOGGING_PKG_HINTS)

    for node in walk(tree.root_node):
        if node.type != "class_definition":
            continue
        class_name = node_text(node.child_by_field_name("name"), src)
        index.defined_classes_by_file.setdefault(rel_path, set()).add(class_name)
        bases = extract_bases(node, src)
        raw_classes.append((rel_path, node, src, bases))
        raw_class_bases[(rel_path, class_name)] = bases

        if has_logging_pkg and any(
            base == "Formatter" or base.endswith("Formatter") for base in bases
        ):
            index.formatter_classes_by_file.setdefault(rel_path, set()).add(class_name)
        if any(base in PYDANTIC_BASES for base in bases):
            pydantic_classes.setdefault(rel_path, set()).add(class_name)

        is_base_settings = "BaseSettings" in bases or "BaseSettings" in node_text(
            node.child_by_field_name("superclasses"), src
        )
        if is_base_settings:
            index.pydantic_settings_classes_by_file.setdefault(rel_path, set()).add(class_name)

        body = node.child_by_field_name("body")
        if body is None:
            continue
        cols = sa_mixin_cols.setdefault((rel_path, class_name), set())
        for class_stmt in walk(body):
            if class_stmt.type != "assignment":
                continue
            attr_left = class_stmt.child_by_field_name("left")
            attr_right = class_stmt.child_by_field_name("right")
            if attr_left is None or attr_left.type != "identifier":
                continue
            attr_name = node_text(attr_left, src)
            attr_rhs_text = node_text(attr_right, src) if attr_right is not None else ""
            if attr_right is not None and attr_right.type == "call":
                fn_short = node_text(attr_right.child_by_field_name("function"), src).split(".")[-1]
                if fn_short in ("Column", "mapped_column"):
                    cols.add(attr_name)
            elif attr_right is not None and attr_right.type == "string":
                index.enum_values_by_file[(rel_path, class_name, attr_name)] = strip_quotes(
                    attr_rhs_text
                )
            if is_base_settings and attr_name != "model_config" and not attr_name.startswith("_"):
                index.config_classes_by_file.setdefault((rel_path, class_name), set()).add(
                    attr_name
                )
            elif attr_right is not None and _expr_reads_config(attr_right, src, imap):
                index.config_classes_by_file.setdefault((rel_path, class_name), set()).add(
                    attr_name
                )


def _resolve_class_bases(
    raw_class_bases: dict[tuple[str, str], list[str]],
    index: RepoIndex,
) -> None:
    classes_by_name: dict[str, list[tuple[str, str]]] = {}
    for rel_path, cname in raw_class_bases:
        classes_by_name.setdefault(cname, []).append((rel_path, cname))

    for (rel_path, cname), base_names in raw_class_bases.items():
        imap = index.imports_by_file.get(rel_path)
        resolved: list[tuple[str, str]] = []
        for bname in base_names:
            target = index.resolve_symbol_target(
                rel_path,
                bname,
                imap,
                predicate=lambda f, s: s in index.defined_classes_by_file.get(f, ()),
            )
            if target is not None:
                resolved.append(target)
                continue
            cands = classes_by_name.get(bname, [])
            if len(cands) == 1:
                resolved.append(cands[0])
        if resolved:
            index.class_bases_by_file[(rel_path, cname)] = resolved


def _propagate_class_hierarchies(
    pydantic_classes: dict[str, set[str]],
    index: RepoIndex,
) -> None:
    changed = True
    while changed:
        changed = False
        for (rel_path, cname), base_keys in index.class_bases_by_file.items():
            for base_rel, base_name in base_keys:
                if base_name in index.formatter_classes_by_file.get(
                    base_rel, ()
                ) and cname not in index.formatter_classes_by_file.get(rel_path, ()):
                    index.formatter_classes_by_file.setdefault(rel_path, set()).add(cname)
                    changed = True
                in_pyd = base_name in pydantic_classes.get(base_rel, set())
                if in_pyd and cname not in pydantic_classes.get(rel_path, set()):
                    pydantic_classes.setdefault(rel_path, set()).add(cname)
                    changed = True
                if base_name in index.pydantic_settings_classes_by_file.get(
                    base_rel, ()
                ) and cname not in index.pydantic_settings_classes_by_file.get(rel_path, ()):
                    index.pydantic_settings_classes_by_file.setdefault(rel_path, set()).add(cname)
                    changed = True
                base_cfg_attrs = index.config_classes_by_file.get((base_rel, base_name))
                if base_cfg_attrs:
                    cur_attrs = index.config_classes_by_file.setdefault((rel_path, cname), set())
                    if not base_cfg_attrs.issubset(cur_attrs):
                        cur_attrs.update(base_cfg_attrs)
                        changed = True


def _index_env_wrapper_assignments(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    if not index.env_wrappers_by_file:
        return
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        for stmt in tree.root_node.named_children:
            if stmt.type != "expression_statement" or not stmt.named_children:
                continue
            expr = stmt.named_children[0]
            if expr.type != "assignment":
                continue
            left = expr.child_by_field_name("left")
            right = expr.child_by_field_name("right")
            if left is None or left.type != "identifier" or right is None or right.type != "call":
                continue
            callee_ref = node_text(right.child_by_field_name("function"), src)
            if (
                index.resolve_from_map(rel_path, callee_ref, index.env_wrappers_by_file, imap)
                is not None
            ):
                _record_config_var(rel_path, node_text(left, src), index)


def _index_logger_var_factories(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    if not index.logger_factories_by_file:
        return
    for rel_path, (src, tree) in trees.items():
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        for stmt in tree.root_node.named_children:
            if stmt.type != "expression_statement" or not stmt.named_children:
                continue
            expr = stmt.named_children[0]
            if expr.type != "assignment":
                continue
            left = expr.child_by_field_name("left")
            right = expr.child_by_field_name("right")
            if left is None or left.type != "identifier" or right is None or right.type != "call":
                continue
            callee_ref = node_text(right.child_by_field_name("function"), src)
            if (
                index.resolve_from_map(rel_path, callee_ref, index.logger_factories_by_file, imap)
                is not None
            ):
                index.logger_vars_by_file.setdefault(rel_path, set()).add(node_text(left, src))


def _bind_module_config_instances(
    raw_var_instantiations: list[tuple[str, str, str]], index: RepoIndex
) -> None:
    for rel_path, var_name, callee_ref in raw_var_instantiations:
        imap = index.imports_by_file.get(rel_path)
        target = index.resolve_dotted_target(
            rel_path,
            callee_ref,
            imap,
            predicate=lambda f, s: (f, s) in index.config_classes_by_file,
        )
        if target is not None and target in index.config_classes_by_file:
            index.config_var_classes_by_file[(rel_path, var_name)] = target


def build_repo_index(
    files: list[tuple[str, Path, str]],
    ctx: AnalyzerContext,
    trees: dict[str, tuple[bytes, Tree]],
) -> RepoIndex:
    """Run Pass 1 over all Python files to build RepoIndex."""
    index = RepoIndex()
    parser = Parser(PY_LANGUAGE)
    app_dirs = _collect_django_app_dirs(files)
    raw_classes: list[tuple[str, Node, bytes, list[str]]] = []
    raw_class_bases: dict[tuple[str, str], list[str]] = {}
    pydantic_classes: dict[str, set[str]] = {}
    sa_mixin_cols: dict[tuple[str, str], set[str]] = {}
    raw_var_instantiations: list[tuple[str, str, str]] = []

    for rel_path, abs_path, _ in files:
        src = abs_path.read_bytes()
        tree = parser.parse(src)
        trees[rel_path] = (src, tree)
        index.imports_by_file[rel_path] = parse_imports(tree, src, rel_path)
        mods = rel_path_to_modules(rel_path)
        index.file_modules[rel_path] = mods
        for mod in mods:
            index.module_to_files.setdefault(mod, []).append(rel_path)
        for stmt in tree.root_node.named_children:
            target = (
                stmt.child_by_field_name("definition")
                if stmt.type == "decorated_definition"
                else stmt
            )
            if target is not None and target.type == "function_definition":
                fn_name = node_text(target.child_by_field_name("name"), src)
                if fn_name:
                    index.defined_functions_by_file.setdefault(rel_path, set()).add(fn_name)
        if not index.sa_default_schema:
            index.sa_default_schema = _extract_sa_default_schema(tree, src)

    # Second mini-pass over parsed ASTs so imported constants & class hierarchies resolve cleanly
    for rel_path, (src, tree) in trees.items():
        _index_module_assignments(rel_path, tree, src, index, ctx, raw_var_instantiations)
        _index_class_definitions(
            rel_path,
            tree,
            src,
            raw_classes,
            raw_class_bases,
            pydantic_classes,
            sa_mixin_cols,
            index,
        )

    # Re-evaluate module constants once all files' constants are populated (for cross-file imports)
    for rel_path, (src, tree) in trees.items():
        imports = index.imports_by_file[rel_path]
        consts = index.resolve_consts_for_file(rel_path, imports)
        for stmt in tree.root_node.named_children:
            if stmt.type != "expression_statement" or not stmt.named_children:
                continue
            expr = stmt.named_children[0]
            if expr.type != "assignment":
                continue
            left = expr.child_by_field_name("left")
            right = expr.child_by_field_name("right")
            if left is None or left.type != "identifier" or right is None:
                continue
            var_name = node_text(left, src)
            if var_name not in index.constants_by_file.get(rel_path, ()):
                str_val = eval_string_expr(right, src, consts)
                if str_val is not None:
                    index.constants_by_file.setdefault(rel_path, {})[var_name] = str_val

    _resolve_class_bases(raw_class_bases, index)
    _propagate_class_hierarchies(pydantic_classes, index)
    _bind_module_config_instances(raw_var_instantiations, index)
    index_orm_models(raw_classes, app_dirs, sa_mixin_cols, pydantic_classes, index, ctx)
    index_functions(trees, index)
    _index_logger_var_factories(trees, index)
    index_class_attributes(raw_classes, index)
    index_class_http_wrappers(raw_classes, index)
    index_module_http_wrappers(trees, index)
    index_fn_param_sdks(trees, index)
    _index_env_wrapper_assignments(trees, index)
    index.freeze_pass1_caches()
    return index
