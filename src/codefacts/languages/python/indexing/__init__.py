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


def build_repo_index(
    files: list[tuple[str, Path, str]],
    ctx: AnalyzerContext,
    trees: dict[str, tuple[bytes, Tree]],
) -> RepoIndex:
    """Run Pass 1 over all Python files to build RepoIndex."""
    idx = RepoIndex()
    parser = Parser(PY_LANGUAGE)

    app_dirs: set[str] = set()
    for rel_path, abs_path, _ in files:
        p = Path(rel_path)
        if p.name == "apps.py" or (abs_path.parent / "migrations").is_dir():
            app_dirs.add(p.parent.as_posix())

    raw_classes: list[tuple[str, Node, bytes, list[str]]] = []
    formatter_parents: dict[str, list[str]] = {}
    pydantic_classes: set[str] = set(PYDANTIC_BASES)
    sa_mixin_cols: dict[str, set[str]] = {}

    for rel_path, abs_path, _ in files:
        src = abs_path.read_bytes()
        tree = parser.parse(src)
        trees[rel_path] = (src, tree)
        idx.imports_by_file[rel_path] = parse_imports(tree, src, rel_path)
        src_text = src.decode("utf-8", errors="ignore")

        if not idx.sa_default_schema:
            m = SCHEMA_TRANSLATE_RE.search(src_text)
            if m:
                idx.sa_default_schema = SCHEMA_PREFIX_SUB_RE.sub("default", m.group(1))

        for stmt in tree.root_node.named_children:
            if stmt.type == "if_statement":
                for branch in stmt.named_children:
                    if branch.type in ("block", "else_clause"):
                        for bstmt in walk(branch):
                            if bstmt.type == "assignment":
                                bl = bstmt.child_by_field_name("left")
                                br = bstmt.child_by_field_name("right")
                                if bl is not None and bl.type == "identifier" and br is not None:
                                    bl_name = node_text(bl, src)
                                    sval = eval_string_expr(br, src, idx.global_constants)
                                    if sval is not None:
                                        idx.module_constants.setdefault((rel_path, bl_name), sval)
                                        idx.global_constants.setdefault(bl_name, sval)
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
            lname = node_text(left, src)
            rtext = node_text(right, src)
            sval = eval_string_expr(right, src, idx.global_constants)
            if sval is not None:
                idx.module_constants[(rel_path, lname)] = sval
                idx.global_constants.setdefault(lname, sval)
            if any(tok in rtext for tok in _CONFIG_CALL_TOKENS):
                idx.config_names.add(lname)
            elif right.type == "call":
                rfn_t = node_text(right.child_by_field_name("function"), src)
                sym_mod, sym_orig = idx.imports_by_file[rel_path].symbols.get(rfn_t, ("", ""))
                if (sym_mod == "os" and sym_orig == "getenv") or (
                    sym_mod in ("decouple", "starlette.config") and sym_orig == "config"
                ):
                    idx.config_names.add(lname)
                if (
                    rfn_t.split(".")[-1] == "Table"
                    and idx.imports_by_file[rel_path].has_package("sqlalchemy")
                ):
                    t_pos, t_kw = call_args(right)
                    if t_pos and t_pos[0].type == "string":
                        raw_tbl_name = strip_quotes(node_text(t_pos[0], src))
                        schema_name = (
                            strip_quotes(node_text(t_kw["schema"], src))
                            if "schema" in t_kw
                            else idx.sa_default_schema
                        )
                        raw_full = f"{schema_name}.{raw_tbl_name}" if schema_name else raw_tbl_name
                        resolved_tbl = (
                            idx.resolve_table(raw_full, ctx, strict_whitelist=False) or raw_full
                        )
                        tbl_cols: set[str] = set()
                        tbl_pk = "id"
                        for arg_node in t_pos[2:]:
                            if arg_node.type == "call":
                                arg_fn = node_text(
                                    arg_node.child_by_field_name("function"), src
                                ).split(".")[-1]
                                if arg_fn == "Column":
                                    c_pos, c_kw = call_args(arg_node)
                                    if c_pos and c_pos[0].type == "string":
                                        col_name = strip_quotes(node_text(c_pos[0], src))
                                        tbl_cols.add(col_name)
                                        if (
                                            "primary_key" in c_kw
                                            and node_text(c_kw["primary_key"], src) == "True"
                                        ):
                                            tbl_pk = col_name
                        idx.sa_models[lname] = SqlAlchemyModelInfo(
                            name=lname,
                            table=resolved_tbl,
                            pk_column=tbl_pk,
                            columns=tbl_cols,
                        )
            if any(tok in rtext for tok in _HTTP_CLIENT_TOKENS):
                idx.http_client_symbols.add(lname)

        for node in walk(tree.root_node):
            if node.type != "class_definition":
                continue
            cname = node_text(node.child_by_field_name("name"), src)
            bases = extract_bases(node, src)
            raw_classes.append((rel_path, node, src, bases))
            formatter_parents[cname] = bases
            if any("Formatter" in b for b in bases):
                idx.formatter_classes.add(cname)
            if any(b in pydantic_classes for b in bases):
                pydantic_classes.add(cname)
            is_base_settings = "BaseSettings" in bases or "BaseSettings" in node_text(
                node.child_by_field_name("superclasses"), src
            )
            body = node.child_by_field_name("body")
            if body is not None:
                cols = sa_mixin_cols.setdefault(cname, set())
                for cnode in walk(body):
                    if cnode.type != "assignment":
                        continue
                    al = cnode.child_by_field_name("left")
                    ar = cnode.child_by_field_name("right")
                    if (
                        al is not None
                        and al.type == "identifier"
                        and ar is not None
                        and ar.type == "call"
                    ):
                        fn_s = node_text(ar.child_by_field_name("function"), src).split(".")[-1]
                        if fn_s in ("Column", "mapped_column"):
                            cols.add(node_text(al, src))
                    elif (
                        al is not None
                        and al.type == "identifier"
                        and ar is not None
                        and ar.type == "string"
                    ):
                        idx.enum_values[(cname, node_text(al, src))] = strip_quotes(
                            node_text(ar, src)
                        )
                    if is_base_settings and al is not None and al.type == "identifier":
                        f_id = node_text(al, src)
                        if f_id != "model_config" and not f_id.startswith("_"):
                            idx.config_names.add(f_id)

    changed = True
    while changed:
        changed = False
        for cname, bases in formatter_parents.items():
            if cname not in idx.formatter_classes and any(
                b in idx.formatter_classes for b in bases
            ):
                idx.formatter_classes.add(cname)
                changed = True
            if cname not in pydantic_classes and any(b in pydantic_classes for b in bases):
                pydantic_classes.add(cname)
                changed = True

    index_orm_models(raw_classes, app_dirs, sa_mixin_cols, pydantic_classes, idx, ctx)
    index_functions(trees, idx)
    index_class_attributes(raw_classes, idx)
    index_class_http_wrappers(raw_classes, idx)
    index_module_http_wrappers(trees, idx)
    index_fn_param_sdks(trees, idx)

    if idx.env_wrappers:
        for _rel_path, (src, tree) in trees.items():
            for stmt in tree.root_node.named_children:
                if stmt.type == "expression_statement" and stmt.named_children:
                    expr = stmt.named_children[0]
                    if expr.type == "assignment":
                        left = expr.child_by_field_name("left")
                        right = expr.child_by_field_name("right")
                        if left is not None and left.type == "identifier" and right is not None:
                            rt = node_text(right, src)
                            if any(w in rt for w in idx.env_wrappers):
                                idx.config_names.add(node_text(left, src))

    return idx
