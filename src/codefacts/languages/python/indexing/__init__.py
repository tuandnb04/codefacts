"""Pass 1 repository index for Python: ORM models, schemas, wrappers, and helpers."""

from __future__ import annotations

from pathlib import Path

from tree_sitter import Node, Parser, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    PY_LANGUAGE,
    call_args,
    eval_string_expr,
    node_text,
    parse_imports,
    strip_quotes,
    walk,
)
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
    SCHEMA_PREFIX_SUB_RE,
    SCHEMA_TRANSLATE_RE,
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

_CONFIG_CALL_TOKENS = (
    "os.getenv",
    "os.environ",
    "getenv(",
    "environ[",
    "environ.get(",
    "config(",
    "Config(",
    "dj_database_url.config",
    "django_cache_url.config",
    'Path("/etc/',
    "Path('/etc/",
    'Path("/run/secrets/',
    "Path('/run/secrets/",
    'open("/etc/',
    "open('/etc/",
    'open("/run/secrets/',
    "open('/run/secrets/",
)
_HTTP_CLIENT_TOKENS = (
    "requests_hardened.Manager",
    "requests.Session",
    "httpx.Client",
    "httpx.AsyncClient",
    "aiohttp.ClientSession",
)


def _collect_django_app_dirs(files: list[tuple[str, Path, str]]) -> set[str]:
    app_dirs: set[str] = set()
    for rel_path, abs_path, _ in files:
        rel_obj = Path(rel_path)
        if rel_obj.name == "apps.py" or (abs_path.parent / "migrations").is_dir():
            app_dirs.add(rel_obj.parent.as_posix())
    return app_dirs


def _index_if_branch_constants(
    stmt: Node, rel_path: str, src: bytes, index: RepoIndex
) -> None:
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
            str_val = eval_string_expr(branch_right, src, index.global_constants)
            if str_val is not None:
                index.module_constants.setdefault((rel_path, var_name), str_val)
                index.global_constants.setdefault(var_name, str_val)


def _index_sa_core_table(
    var_name: str, call_node: Node, src: bytes, index: RepoIndex, ctx: AnalyzerContext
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

    index.sa_models[var_name] = SqlAlchemyModelInfo(
        name=var_name,
        table=resolved_table,
        pk_column=pk_col,
        columns=columns,
    )


def _index_module_assignments(
    rel_path: str, tree: Tree, src: bytes, index: RepoIndex, ctx: AnalyzerContext
) -> None:
    imports = index.imports_by_file[rel_path]
    for stmt in tree.root_node.named_children:
        if stmt.type == "if_statement":
            _index_if_branch_constants(stmt, rel_path, src, index)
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
        rhs_text = node_text(right, src)
        str_val = eval_string_expr(right, src, index.global_constants)
        if str_val is not None:
            index.module_constants[(rel_path, var_name)] = str_val
            index.global_constants.setdefault(var_name, str_val)

        if any(tok in rhs_text for tok in _CONFIG_CALL_TOKENS):
            index.config_names.add(var_name)
        elif right.type == "call":
            callee_name = node_text(right.child_by_field_name("function"), src)
            sym_mod, sym_orig = imports.symbols.get(callee_name, ("", ""))
            if (sym_mod == "os" and sym_orig == "getenv") or (
                sym_mod in ("decouple", "starlette.config") and sym_orig == "config"
            ):
                index.config_names.add(var_name)
            if callee_name.split(".")[-1] == "Table" and imports.has_package("sqlalchemy"):
                _index_sa_core_table(var_name, right, src, index, ctx)

        if any(tok in rhs_text for tok in _HTTP_CLIENT_TOKENS):
            index.http_client_symbols.add(var_name)


def _index_class_definitions(
    rel_path: str,
    tree: Tree,
    src: bytes,
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    formatter_parents: dict[str, list[str]],
    pydantic_classes: set[str],
    sa_mixin_cols: dict[str, set[str]],
    index: RepoIndex,
) -> None:
    for node in walk(tree.root_node):
        if node.type != "class_definition":
            continue
        class_name = node_text(node.child_by_field_name("name"), src)
        bases = extract_bases(node, src)
        raw_classes.append((rel_path, node, src, bases))
        formatter_parents[class_name] = bases
        if any("Formatter" in base for base in bases):
            index.formatter_classes.add(class_name)
        if any(base in pydantic_classes for base in bases):
            pydantic_classes.add(class_name)

        is_base_settings = "BaseSettings" in bases or "BaseSettings" in node_text(
            node.child_by_field_name("superclasses"), src
        )
        body = node.child_by_field_name("body")
        if body is None:
            continue
        cols = sa_mixin_cols.setdefault(class_name, set())
        for class_stmt in walk(body):
            if class_stmt.type != "assignment":
                continue
            attr_left = class_stmt.child_by_field_name("left")
            attr_right = class_stmt.child_by_field_name("right")
            if attr_left is None or attr_left.type != "identifier":
                continue
            attr_name = node_text(attr_left, src)
            if attr_right is not None and attr_right.type == "call":
                fn_short = node_text(attr_right.child_by_field_name("function"), src).split(".")[-1]
                if fn_short in ("Column", "mapped_column"):
                    cols.add(attr_name)
            elif attr_right is not None and attr_right.type == "string":
                index.enum_values[(class_name, attr_name)] = strip_quotes(
                    node_text(attr_right, src)
                )
            if is_base_settings and attr_name != "model_config" and not attr_name.startswith("_"):
                index.config_names.add(attr_name)


def _propagate_class_hierarchies(
    formatter_parents: dict[str, list[str]],
    pydantic_classes: set[str],
    index: RepoIndex,
) -> None:
    changed = True
    while changed:
        changed = False
        for class_name, bases in formatter_parents.items():
            if class_name not in index.formatter_classes and any(
                base in index.formatter_classes for base in bases
            ):
                index.formatter_classes.add(class_name)
                changed = True
            if class_name not in pydantic_classes and any(
                base in pydantic_classes for base in bases
            ):
                pydantic_classes.add(class_name)
                changed = True


def _index_env_wrapper_assignments(trees: dict[str, tuple[bytes, Tree]], index: RepoIndex) -> None:
    if not index.env_wrappers:
        return
    for src, tree in trees.values():
        for stmt in tree.root_node.named_children:
            if stmt.type != "expression_statement" or not stmt.named_children:
                continue
            expr = stmt.named_children[0]
            if expr.type != "assignment":
                continue
            left = expr.child_by_field_name("left")
            right = expr.child_by_field_name("right")
            if left is not None and left.type == "identifier" and right is not None:
                rhs_text = node_text(right, src)
                if any(wrapper in rhs_text for wrapper in index.env_wrappers):
                    index.config_names.add(node_text(left, src))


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
    formatter_parents: dict[str, list[str]] = {}
    pydantic_classes: set[str] = set(PYDANTIC_BASES)
    sa_mixin_cols: dict[str, set[str]] = {}

    for rel_path, abs_path, _ in files:
        src = abs_path.read_bytes()
        tree = parser.parse(src)
        trees[rel_path] = (src, tree)
        index.imports_by_file[rel_path] = parse_imports(tree, src, rel_path)
        src_text = src.decode("utf-8", errors="ignore")

        if not index.sa_default_schema:
            match = SCHEMA_TRANSLATE_RE.search(src_text)
            if match:
                index.sa_default_schema = SCHEMA_PREFIX_SUB_RE.sub("default", match.group(1))

        _index_module_assignments(rel_path, tree, src, index, ctx)
        _index_class_definitions(
            rel_path,
            tree,
            src,
            raw_classes,
            formatter_parents,
            pydantic_classes,
            sa_mixin_cols,
            index,
        )

    _propagate_class_hierarchies(formatter_parents, pydantic_classes, index)
    index_orm_models(raw_classes, app_dirs, sa_mixin_cols, pydantic_classes, index, ctx)
    index_functions(trees, index)
    index_class_attributes(raw_classes, index)
    index_class_http_wrappers(raw_classes, index)
    index_module_http_wrappers(trees, index)
    index_fn_param_sdks(trees, index)
    _index_env_wrapper_assignments(trees, index)
    return index
