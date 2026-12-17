"""Django and SQLAlchemy ORM model, field, relation, and queryset indexing."""

import re
from pathlib import Path

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    camel_to_snake,
    node_text,
    strip_quotes,
    walk,
)
from codefacts.languages.python.indexing.models import (
    DjangoModelInfo,
    RepoIndex,
    SqlAlchemyModelInfo,
)

DJANGO_BASE_HINTS = frozenset({"Model", "AbstractUser", "AbstractBaseUser", "PermissionsMixin"})
PYDANTIC_BASES = frozenset({"BaseModel", "BaseSettings"})
SA_BASE_HINTS = frozenset({"Base", "DeclarativeBase", "DeclarativeBaseNoMeta"})
_DJANGO_WRITE_ATTR_CALLS = frozenset(
    {"create", "bulk_create", "update", "bulk_update", "delete", "_raw_delete"}
)
_COMPOSITE_DJANGO_FIELDS: dict[str, tuple[str, ...]] = {
    "MoneyField": ("_amount", "_currency"),
    "TaxedMoneyField": ("_net_amount", "_gross_amount", "_currency"),
}


def _body_has_sa_markers(body: Node | None, src: bytes) -> bool:
    if body is None:
        return False
    for stmt in body.named_children:
        if stmt.type != "expression_statement" or not stmt.named_children:
            continue
        expr = stmt.named_children[0]
        if expr.type != "assignment":
            continue
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if (
            left is not None
            and left.type == "identifier"
            and node_text(left, src) == "__tablename__"
        ):
            return True
        if right is not None and right.type == "call":
            fn_short = node_text(right.child_by_field_name("function"), src).split(".")[-1]
            if fn_short in ("Column", "mapped_column"):
                return True
    return False


def _method_body_has_django_write(mbody: Node, src: bytes) -> bool:
    for sub in walk(mbody):
        if sub.type != "call":
            continue
        fn_node = sub.child_by_field_name("function")
        if fn_node is None or fn_node.type != "attribute":
            continue
        attr = node_text(fn_node.child_by_field_name("attribute"), src)
        if attr in _DJANGO_WRITE_ATTR_CALLS:
            return True
        if attr == "save":
            obj_text = node_text(fn_node.child_by_field_name("object"), src)
            if obj_text == "self" or obj_text.startswith("super("):
                return True
    return False


def _register_relation_raw(
    pos_args: list[Node],
    kw_args: dict[str, Node],
    src: bytes,
    info: DjangoModelInfo,
    raw_targets: dict[str, str],
    fname: str,
    raw_reverse_specs: list[tuple[DjangoModelInfo, str, str]],
) -> None:
    if not pos_args:
        return
    raw_target = strip_quotes(node_text(pos_args[0], src))
    if not raw_target:
        return
    raw_targets[fname] = raw_target
    rel_name = (
        strip_quotes(node_text(kw_args["related_name"], src))
        if "related_name" in kw_args
        else f"{info.name.lower()}_set"
    )
    if rel_name and rel_name != "+":
        raw_reverse_specs.append((info, raw_target, rel_name))


def infer_django_app_label(rel_path: str, app_dirs: set[str]) -> str:
    p = Path(rel_path)
    for parent in p.parents:
        if parent.as_posix() in app_dirs:
            return parent.name
    parent = p.parent
    if parent.name == "models" and parent.parent.name:
        return parent.parent.name
    return parent.name


def extract_bases(cls_node: Node, src: bytes) -> list[str]:
    super_n = cls_node.child_by_field_name("superclasses")
    if super_n is None:
        return []
    bases: list[str] = []
    for ch in super_n.named_children:
        if ch.type == "identifier":
            bases.append(node_text(ch, src))
        elif ch.type == "attribute":
            bases.append(node_text(ch, src).split(".")[-1])
        elif ch.type == "subscript":
            val = ch.child_by_field_name("value")
            if val is not None:
                bases.append(node_text(val, src).split(".")[-1])
    return bases


def _parse_class_meta(body: Node, src: bytes) -> tuple[bool, str, str]:
    abstract = False
    db_table = ""
    app_label = ""
    for stmt in body.named_children:
        if stmt.type != "class_definition":
            continue
        if node_text(stmt.child_by_field_name("name"), src) != "Meta":
            continue
        meta_body = stmt.child_by_field_name("body")
        if meta_body is None:
            continue
        for meta_stmt in meta_body.named_children:
            if meta_stmt.type != "expression_statement" or not meta_stmt.named_children:
                continue
            expr = meta_stmt.named_children[0]
            if expr.type != "assignment":
                continue
            key = node_text(expr.child_by_field_name("left"), src)
            val = node_text(expr.child_by_field_name("right"), src)
            if key == "abstract" and val == "True":
                abstract = True
            elif key == "db_table":
                db_table = strip_quotes(val)
            elif key == "app_label":
                app_label = strip_quotes(val)
    return abstract, db_table, app_label


def _parse_sa_table_args_schema(expr: Node, src: bytes) -> str:
    def _from_dict(dict_node: Node) -> str:
        for pair in dict_node.named_children:
            if pair.type == "pair":
                key = strip_quotes(node_text(pair.child_by_field_name("key"), src))
                if key == "schema":
                    return strip_quotes(node_text(pair.child_by_field_name("value"), src))
        return ""

    if expr.type == "dictionary":
        return _from_dict(expr)
    if expr.type == "tuple":
        for child in expr.named_children:
            if child.type == "dictionary":
                schema_name = _from_dict(child)
                if schema_name:
                    return schema_name
    return ""


def _parse_django_fields(
    body: Node,
    src: bytes,
    info: DjangoModelInfo,
    raw_fk: dict[str, str],
    raw_m2m: dict[str, str],
    raw_reverse_specs: list[tuple[DjangoModelInfo, str, str]],
) -> None:
    for stmt in body.named_children:
        if stmt.type != "expression_statement" or not stmt.named_children:
            continue
        expr = stmt.named_children[0]
        if expr.type != "assignment":
            continue
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if left is None or left.type != "identifier" or right is None or right.type != "call":
            continue
        fname = node_text(left, src)
        short_fn = node_text(right.child_by_field_name("function"), src).split(".")[-1]
        pos, kw = call_args(right)

        if (
            fname == "objects"
            or "Manager" in short_fn
            or "Queryset" in short_fn
            or "QuerySet" in short_fn
        ):
            info.custom_managers.add(fname)
            if short_fn and short_fn not in ("Manager",):
                mgr_cls = short_fn
                fn_target = right.child_by_field_name("function")
                if short_fn == "from_queryset" and pos:
                    qs_cls = node_text(pos[0], src).split(".")[-1]
                    if qs_cls:
                        mgr_cls = qs_cls
                elif fn_target is not None and fn_target.type == "call":
                    inner_short = node_text(fn_target.child_by_field_name("function"), src).split(
                        "."
                    )[-1]
                    inner_pos, _ = call_args(fn_target)
                    if inner_short == "from_queryset" and inner_pos:
                        qs_cls = node_text(inner_pos[0], src).split(".")[-1]
                        if qs_cls:
                            mgr_cls = qs_cls
                if mgr_cls:
                    info.custom_managers.add(mgr_cls)
            continue
        if "primary_key" in kw and node_text(kw["primary_key"], src) == "True":
            info.pk_column = fname

        if short_fn in ("ForeignKey", "OneToOneField"):
            db_col = (
                strip_quotes(node_text(kw["db_column"], src))
                if "db_column" in kw
                else f"{fname}_id"
            )
            info.fk_columns[fname] = db_col
            info.fields.update((fname, db_col))
            _register_relation_raw(pos, kw, src, info, raw_fk, fname, raw_reverse_specs)
        elif short_fn == "ManyToManyField":
            info.fields.add(fname)
            _register_relation_raw(pos, kw, src, info, raw_m2m, fname, raw_reverse_specs)
        elif short_fn in _COMPOSITE_DJANGO_FIELDS:
            info.fields.add(fname)
            info.fields.update(f"{fname}{suffix}" for suffix in _COMPOSITE_DJANGO_FIELDS[short_fn])
        else:
            info.fields.add(fname)


def _resolve_dj_string_target(
    source_model: DjangoModelInfo,
    raw_target: str,
    index: RepoIndex,
) -> DjangoModelInfo | None:
    cleaned = raw_target.strip()
    if not cleaned:
        return None
    if cleaned == "self":
        return source_model
    if "." in cleaned:
        app_part, model_part = cleaned.rsplit(".", 1)
        for cand in index.django_models_by_name.get(model_part, ()):
            if cand.app_label == app_part:
                return cand
        model_name = model_part
    else:
        model_name = cleaned

    imap = index.imports_by_file.get(source_model.rel_path)
    resolved = index.resolve_django_model(
        model_name, source_model.rel_path, imap, allow_unique_fallback=False
    )
    if resolved is not None:
        return resolved
    cands = index.django_models_by_name.get(model_name, [])
    same_app = [c for c in cands if c.app_label == source_model.app_label]
    if len(same_app) == 1:
        return same_app[0]
    if len(cands) == 1:
        return cands[0]
    return None


def _is_sa_base_ref(rel_path: str, base_name: str, imap: ImportMap, index: RepoIndex) -> bool:
    if base_name in ("DeclarativeBase", "DeclarativeBaseNoMeta"):
        return True
    if base_name in SA_BASE_HINTS and imap.has_package("sqlalchemy"):
        return True
    if index.sa_base_classes_by_file:
        target = index.resolve_symbol_target(
            rel_path,
            base_name,
            imap,
            predicate=lambda f, s: s in index.sa_base_classes_by_file.get(f, ()),
        )
        return target is not None
    return False


def _collect_orm_candidates(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    pydantic_classes: dict[str, set[str]],
    index: RepoIndex,
) -> tuple[
    dict[tuple[str, str], tuple[Node, bytes, list[str]]],
    dict[tuple[str, str], tuple[Node, bytes, list[str]]],
]:
    django_candidates: dict[tuple[str, str], tuple[Node, bytes, list[str]]] = {}
    sa_candidates: dict[tuple[str, str], tuple[Node, bytes, list[str]]] = {}

    for rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        if cname in pydantic_classes.get(rel_path, ()):
            continue
        if any(b in pydantic_classes.get(rel_path, ()) or b in PYDANTIC_BASES for b in bases):
            continue
        is_dj = any(b in DJANGO_BASE_HINTS for b in bases) or "models.Model" in node_text(
            cls_node.child_by_field_name("superclasses"), src
        )
        is_sa = _body_has_sa_markers(body, src) or any(
            _is_sa_base_ref(rel_path, b, imap, index) for b in bases
        )
        if is_sa and not is_dj:
            sa_candidates[(rel_path, cname)] = (cls_node, src, bases)
        elif is_dj:
            django_candidates[(rel_path, cname)] = (cls_node, src, bases)

    # Propagate ORM classification down class inheritance chains
    changed = True
    while changed:
        changed = False
        for rel_path, cls_node, src, bases in raw_classes:
            cname = node_text(cls_node.child_by_field_name("name"), src)
            key = (rel_path, cname)
            if cname in pydantic_classes.get(rel_path, ()):
                continue
            base_keys = index.class_bases_by_file.get(key, [])
            if key not in django_candidates and any(bk in django_candidates for bk in base_keys):
                django_candidates[key] = (cls_node, src, bases)
                changed = True
            elif key not in sa_candidates and any(bk in sa_candidates for bk in base_keys):
                sa_candidates[key] = (cls_node, src, bases)
                changed = True

    return django_candidates, sa_candidates


def _build_django_models(
    django_candidates: dict[tuple[str, str], tuple[Node, bytes, list[str]]],
    app_dirs: set[str],
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> tuple[
    dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]],
    list[tuple[DjangoModelInfo, str, str]],
]:
    raw_rel_map: dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]] = {}
    raw_reverse_specs: list[tuple[DjangoModelInfo, str, str]] = []

    for (rel_path, cname), (cls_node, src, bases) in django_candidates.items():
        body = cls_node.child_by_field_name("body")
        abstract, db_table, meta_app = _parse_class_meta(body, src) if body else (False, "", "")
        app_label = meta_app or infer_django_app_label(rel_path, app_dirs)
        raw_tbl = (
            (db_table if "." in db_table else f"public.{db_table}")
            if db_table
            else f"public.{app_label}_{cname.lower()}"
        )
        resolved_tbl = index.resolve_table(raw_tbl, ctx, strict_whitelist=False) or raw_tbl
        info = DjangoModelInfo(
            name=cname,
            app_label=app_label,
            table=resolved_tbl,
            rel_path=rel_path,
            abstract=abstract,
            bases=bases,
        )
        raw_fk: dict[str, str] = {}
        raw_m2m: dict[str, str] = {}
        if body is not None:
            _parse_django_fields(body, src, info, raw_fk, raw_m2m, raw_reverse_specs)
        raw_rel_map[(rel_path, cname)] = (raw_fk, raw_m2m)
        index.django_models_by_file[(rel_path, cname)] = info
        index.django_models_by_name.setdefault(cname, []).append(info)

    return raw_rel_map, raw_reverse_specs


def _resolve_django_relations(
    raw_rel_map: dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]],
    raw_reverse_specs: list[tuple[DjangoModelInfo, str, str]],
    index: RepoIndex,
) -> None:
    # Resolve string FK/M2M/reverse relations only after all models are registered
    for (rel_path, cname), info in index.django_models_by_file.items():
        raw_fk, raw_m2m = raw_rel_map[(rel_path, cname)]
        for fname, raw_target in raw_fk.items():
            target_info = _resolve_dj_string_target(info, raw_target, index)
            if target_info is not None:
                info.fk_targets[fname] = target_info.name
                info.fk_target_keys[fname] = (target_info.rel_path, target_info.name)
            else:
                info.fk_targets[fname] = raw_target.split(".")[-1]
        for fname, raw_target in raw_m2m.items():
            target_info = _resolve_dj_string_target(info, raw_target, index)
            if target_info is not None:
                info.m2m_targets[fname] = target_info.name
                info.m2m_target_keys[fname] = (target_info.rel_path, target_info.name)
            else:
                info.m2m_targets[fname] = raw_target.split(".")[-1]

    for src_info, raw_target, rel_name in raw_reverse_specs:
        target_info = _resolve_dj_string_target(src_info, raw_target, index)
        if target_info is not None:
            index.reverse_relation_keys[(target_info.rel_path, target_info.name, rel_name)] = (
                src_info.rel_path,
                src_info.name,
            )


def _propagate_django_inheritance(index: RepoIndex) -> None:
    # TODO: handle Django Meta.proxy and multi-table inheritance
    # Repeat until stable so fields from multi-level abstract bases reach leaf models
    changed = True
    while changed:
        changed = False
        for (rel_path, cname), info in index.django_models_by_file.items():
            for base_rel, base_name in index.class_bases_by_file.get((rel_path, cname), ()):
                parent = index.django_models_by_file.get((base_rel, base_name))
                if parent is None:
                    continue
                if not parent.fields.issubset(info.fields):
                    info.fields |= parent.fields
                    changed = True
                for attr_map in (
                    "fk_columns",
                    "fk_targets",
                    "fk_target_keys",
                    "m2m_targets",
                    "m2m_target_keys",
                ):
                    dst = getattr(info, attr_map)
                    for k, v in getattr(parent, attr_map).items():
                        if k not in dst:
                            dst[k] = v
                            changed = True
                if info.pk_column == "id" and parent.pk_column != "id":
                    info.pk_column = parent.pk_column
                    changed = True


def _parse_sa_model_body(
    body: Node, src: bytes, cols: set[str]
) -> tuple[str, str, str, dict[str, str], dict[str, str]]:
    explicit_tbl = ""
    explicit_schema = ""
    pk_col = "id"
    rels: dict[str, str] = {}
    fk_cols: dict[str, str] = {}
    for stmt in body.named_children:
        if stmt.type != "expression_statement" or not stmt.named_children:
            continue
        expr = stmt.named_children[0]
        if expr.type != "assignment":
            continue
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if left is None or left.type != "identifier" or right is None:
            continue
        field_name = node_text(left, src)
        if field_name == "__tablename__":
            explicit_tbl = strip_quotes(node_text(right, src))
        elif field_name == "__table_args__":
            explicit_schema = _parse_sa_table_args_schema(right, src)
        elif right.type == "call":
            fn_short = node_text(right.child_by_field_name("function"), src).split(".")[-1]
            if fn_short in ("Column", "mapped_column"):
                col_pos_args, col_kw_args = call_args(right)
                if (
                    "primary_key" in col_kw_args
                    and node_text(col_kw_args["primary_key"], src) == "True"
                ):
                    pk_col = field_name
                for sub_arg in col_pos_args:
                    for sub in walk(sub_arg):
                        if sub.type != "call":
                            continue
                        sub_fn = node_text(sub.child_by_field_name("function"), src).split(".")[-1]
                        if sub_fn == "ForeignKey":
                            fk_pos, _ = call_args(sub)
                            if fk_pos and fk_pos[0].type == "string":
                                fk_target = strip_quotes(node_text(fk_pos[0], src))
                                if fk_target:
                                    fk_parts = fk_target.split(".")
                                    fk_tbl = fk_parts[-2] if len(fk_parts) >= 2 else fk_parts[0]
                                    fk_cols[fk_tbl] = field_name
            elif fn_short == "relationship":
                rel_pos_args, _ = call_args(right)
                if rel_pos_args:
                    target = strip_quotes(node_text(rel_pos_args[0], src)).split(".")[-1]
                    if target:
                        rels[field_name] = target
    return explicit_tbl, explicit_schema, pk_col, rels, fk_cols


def _build_sqlalchemy_models(
    sa_candidates: dict[tuple[str, str], tuple[Node, bytes, list[str]]],
    sa_mixin_cols: dict[tuple[str, str], set[str]],
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> None:
    raw_sa_rels: dict[tuple[str, str], dict[str, str]] = {}
    for (rel_path, cname), (cls_node, src, _bases) in sa_candidates.items():
        body = cls_node.child_by_field_name("body")
        cols = set(sa_mixin_cols.get((rel_path, cname), ()))
        for base_rel, base_name in index.class_bases_by_file.get((rel_path, cname), ()):
            cols |= sa_mixin_cols.get((base_rel, base_name), set())
        if body is not None:
            explicit_tbl, explicit_schema, pk_col, rels, fk_cols = _parse_sa_model_body(
                body, src, cols
            )
        else:
            explicit_tbl, explicit_schema, pk_col, rels, fk_cols = "", "", "id", {}, {}
        tbl_name = explicit_tbl or camel_to_snake(cname)
        schema = explicit_schema or index.sa_default_schema
        raw_tbl = f"{schema}.{tbl_name}" if schema else tbl_name
        resolved_tbl = index.resolve_table(raw_tbl, ctx, strict_whitelist=False) or raw_tbl
        sa_info = SqlAlchemyModelInfo(
            name=cname,
            table=resolved_tbl,
            rel_path=rel_path,
            pk_column=pk_col,
            columns=cols,
            relationships=rels,
            fk_columns=fk_cols,
        )
        raw_sa_rels[(rel_path, cname)] = rels
        index.sa_models_by_file[(rel_path, cname)] = sa_info
        index.sa_models_by_name.setdefault(cname, []).append(sa_info)

    for (rel_path, cname), rels in raw_sa_rels.items():
        sa_info = index.sa_models_by_file[(rel_path, cname)]
        sa_imap = index.imports_by_file.get(rel_path)
        for rel_field, target_name in rels.items():
            resolved_target = index.resolve_sa_model(target_name, rel_path, sa_imap)
            if resolved_target is not None:
                sa_info.relationship_keys[rel_field] = (
                    resolved_target.rel_path,
                    resolved_target.name,
                )


def _index_querysets_and_bindings(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    index: RepoIndex,
) -> None:
    for (m_rel, mname), info in index.django_models_by_file.items():
        dj_imap = index.imports_by_file.get(m_rel)
        for mgr in sorted(info.custom_managers):
            if mgr != "objects":
                mgr_target = index.resolve_symbol_target(m_rel, mgr, dj_imap)
                key_target = mgr_target if mgr_target is not None else (m_rel, mgr)
                index.queryset_models_by_file.setdefault(key_target, (m_rel, mname))

    for rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        super_txt = node_text(cls_node.child_by_field_name("superclasses"), src)
        qs_imap = index.imports_by_file.get(rel_path)
        if (
            any(b in ("QuerySet", "Manager") for b in bases)
            or "QuerySet[" in super_txt
            or "Manager[" in super_txt
        ):
            m_sub = re.search(
                r"(?:QuerySet|Manager)\[[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?\]", super_txt
            )
            if m_sub:
                model_info = index.resolve_django_model(m_sub.group(1), rel_path, qs_imap)
                if model_info is not None:
                    index.queryset_models_by_file.setdefault(
                        (rel_path, cname), (model_info.rel_path, model_info.name)
                    )
            if (rel_path, cname) in index.queryset_models_by_file and "from_queryset(" in super_txt:
                m_fq = re.search(r"from_queryset\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", super_txt)
                if m_fq:
                    fq_target = index.resolve_symbol_target(rel_path, m_fq.group(1), qs_imap) or (
                        rel_path,
                        m_fq.group(1),
                    )
                    index.queryset_models_by_file.setdefault(
                        fq_target, index.queryset_models_by_file[(rel_path, cname)]
                    )

    for rel_path, cls_node, src, _bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        key = (rel_path, cname)
        cls_imap = index.imports_by_file.get(rel_path)
        for stmt in body.named_children:
            if stmt.type == "function_definition" and (
                key in index.django_models_by_file or key in index.queryset_models_by_file
            ):
                mname = node_text(stmt.child_by_field_name("name"), src)
                mbody = stmt.child_by_field_name("body")
                if mbody is not None and _method_body_has_django_write(mbody, src):
                    index.django_write_methods_by_file.setdefault(key, set()).add(mname)
                    owner_key = index.queryset_models_by_file.get(key)
                    if owner_key is not None:
                        index.django_write_methods_by_file.setdefault(owner_key, set()).add(mname)
            elif stmt.type == "expression_statement" and stmt.named_children:
                expr = stmt.named_children[0]
                if (
                    expr.type == "assignment"
                    and node_text(expr.child_by_field_name("left"), src) == "model"
                ):
                    m_ref = node_text(expr.child_by_field_name("right"), src).strip()
                    model_info = index.resolve_django_model(m_ref, rel_path, cls_imap)
                    if model_info is not None and not model_info.abstract:
                        m_key = (model_info.rel_path, model_info.name)
                        index.class_model_bindings_by_file.setdefault(key, []).append(m_key)
                        for base_key in index.iter_class_mro(rel_path, cname)[1:]:
                            index.class_model_bindings_by_file.setdefault(base_key, []).append(
                                m_key
                            )


def index_orm_models(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    app_dirs: set[str],
    sa_mixin_cols: dict[tuple[str, str], set[str]],
    pydantic_classes: dict[str, set[str]],
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> None:
    """Populate Django & SQLAlchemy models, inheritance, relations, querysets, and bindings."""
    django_candidates, sa_candidates = _collect_orm_candidates(raw_classes, pydantic_classes, index)
    raw_rel_map, raw_reverse_specs = _build_django_models(django_candidates, app_dirs, index, ctx)
    _resolve_django_relations(raw_rel_map, raw_reverse_specs, index)
    _propagate_django_inheritance(index)
    _build_sqlalchemy_models(sa_candidates, sa_mixin_cols, index, ctx)
    _index_querysets_and_bindings(raw_classes, index)
