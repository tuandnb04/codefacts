"""Django and SQLAlchemy ORM model, field, relation, and queryset indexing."""

from __future__ import annotations

import re
from pathlib import Path

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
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
SA_BASE_HINTS = frozenset({"Base", "DeclarativeBase", "CustomBase"})
SCHEMA_TRANSLATE_RE = re.compile(
    r'schema_translate_map\s*=\s*\{[^}]*None\s*:\s*f?["\']([^"\']+)["\']'
)
SCHEMA_PREFIX_SUB_RE = re.compile(r"\{[^}]+\}")
_DJANGO_WRITE_ATTR_CALLS = frozenset(
    {"create", "bulk_create", "update", "bulk_update", "delete", "_raw_delete"}
)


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


def _register_reverse_relation(
    pos: list[Node],
    kw: dict[str, Node],
    src: bytes,
    info: DjangoModelInfo,
    targets: dict[str, str],
    fname: str,
    reverse_rels: dict[tuple[str, str], str],
) -> None:
    if not pos:
        return
    target = strip_quotes(node_text(pos[0], src)).split(".")[-1]
    if not target or target == "self":
        return
    targets[fname] = target
    rel_name = (
        strip_quotes(node_text(kw["related_name"], src))
        if "related_name" in kw
        else f"{info.name.lower()}_set"
    )
    if rel_name and rel_name != "+":
        reverse_rels[(target, rel_name)] = info.name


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
    body: Node, src: bytes, info: DjangoModelInfo, reverse_rels: dict[tuple[str, str], str]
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
            _register_reverse_relation(pos, kw, src, info, info.fk_targets, fname, reverse_rels)
        elif short_fn == "ManyToManyField":
            info.fields.add(fname)
            _register_reverse_relation(pos, kw, src, info, info.m2m_targets, fname, reverse_rels)
        elif short_fn == "MoneyField":
            info.fields.update((fname, f"{fname}_amount", f"{fname}_currency"))
        else:
            info.fields.add(fname)


def index_orm_models(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    app_dirs: set[str],
    sa_mixin_cols: dict[str, set[str]],
    pydantic_classes: set[str],
    idx: RepoIndex,
    ctx: AnalyzerContext,
) -> None:
    """Populate Django & SQLAlchemy models, inheritance, querysets, and model bindings."""
    django_candidates: dict[str, tuple[str, Node, bytes, list[str]]] = {}
    sa_candidates: dict[str, tuple[str, Node, bytes, list[str]]] = {}
    for rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        is_sa = any(b in SA_BASE_HINTS for b in bases) or _body_has_sa_markers(body, src)
        is_dj = any(b in DJANGO_BASE_HINTS for b in bases) or "models.Model" in node_text(
            cls_node.child_by_field_name("superclasses"), src
        )
        if any(b in pydantic_classes for b in bases) and not is_sa and not is_dj:
            continue
        if is_sa and not is_dj:
            sa_candidates[cname] = (rel_path, cls_node, src, bases)
        elif is_dj:
            django_candidates[cname] = (rel_path, cls_node, src, bases)

    changed = True
    while changed:
        changed = False
        for rel_path, cls_node, src, bases in raw_classes:
            cname = node_text(cls_node.child_by_field_name("name"), src)
            if cname in pydantic_classes:
                continue
            if cname not in django_candidates and any(b in django_candidates for b in bases):
                django_candidates[cname] = (rel_path, cls_node, src, bases)
                changed = True
            elif cname not in sa_candidates and any(b in sa_candidates for b in bases):
                sa_candidates[cname] = (rel_path, cls_node, src, bases)
                changed = True

    for cname, (rel_path, cls_node, src, bases) in django_candidates.items():
        body = cls_node.child_by_field_name("body")
        abstract, db_table, meta_app = _parse_class_meta(body, src) if body else (False, "", "")
        app_label = meta_app or infer_django_app_label(rel_path, app_dirs)
        raw_tbl = (
            (db_table if "." in db_table else f"public.{db_table}")
            if db_table
            else f"public.{app_label}_{cname.lower()}"
        )
        resolved_tbl = idx.resolve_table(raw_tbl, ctx, strict_whitelist=False) or raw_tbl
        info = DjangoModelInfo(
            name=cname, app_label=app_label, table=resolved_tbl, abstract=abstract, bases=bases
        )
        if body is not None:
            _parse_django_fields(body, src, info, idx.reverse_relations)
        idx.django_models[cname] = info

    for _ in range(3):
        for info in idx.django_models.values():
            for b in info.bases:
                parent = idx.django_models.get(b)
                if parent is None:
                    continue
                info.fields |= parent.fields
                for k, v in parent.fk_columns.items():
                    info.fk_columns.setdefault(k, v)
                for k, v in parent.fk_targets.items():
                    info.fk_targets.setdefault(k, v)
                for k, v in parent.m2m_targets.items():
                    info.m2m_targets.setdefault(k, v)
                if info.pk_column == "id" and parent.pk_column != "id":
                    info.pk_column = parent.pk_column

    for cname, (_rel_path, cls_node, src, bases) in sa_candidates.items():
        body = cls_node.child_by_field_name("body")
        explicit_tbl = ""
        explicit_schema = ""
        cols = set(sa_mixin_cols.get(cname, ()))
        for b in bases:
            cols |= sa_mixin_cols.get(b, set())
        pk_col = "id"
        rels: dict[str, str] = {}
        fk_cols: dict[str, str] = {}
        if body is not None:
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
                                sub_fn = node_text(sub.child_by_field_name("function"), src).split(
                                    "."
                                )[-1]
                                if sub_fn == "ForeignKey":
                                    fk_pos, _ = call_args(sub)
                                    if fk_pos and fk_pos[0].type == "string":
                                        fk_target = strip_quotes(node_text(fk_pos[0], src))
                                        if fk_target:
                                            fk_parts = fk_target.split(".")
                                            fk_tbl = (
                                                fk_parts[-2] if len(fk_parts) >= 2 else fk_parts[0]
                                            )
                                            fk_cols[fk_tbl] = field_name
                    elif fn_short == "relationship":
                        rel_pos_args, _ = call_args(right)
                        if rel_pos_args:
                            target = strip_quotes(node_text(rel_pos_args[0], src)).split(".")[-1]
                            if target:
                                rels[field_name] = target
        tbl_name = explicit_tbl or camel_to_snake(cname)
        schema = explicit_schema or idx.sa_default_schema
        raw_tbl = f"{schema}.{tbl_name}" if schema else tbl_name
        resolved_tbl = idx.resolve_table(raw_tbl, ctx, strict_whitelist=False) or raw_tbl
        idx.sa_models[cname] = SqlAlchemyModelInfo(
            name=cname,
            table=resolved_tbl,
            pk_column=pk_col,
            columns=cols,
            relationships=rels,
            fk_columns=fk_cols,
        )

    # QuerySet/Manager -> Model mapping
    for mname, info in idx.django_models.items():
        for mgr in info.custom_managers:
            if mgr != "objects":
                idx.queryset_models.setdefault(mgr, mname)
    for _rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        super_txt = node_text(cls_node.child_by_field_name("superclasses"), src)
        if (
            any(b in ("QuerySet", "Manager") for b in bases)
            or "QuerySet[" in super_txt
            or "Manager[" in super_txt
        ):
            m_sub = re.search(
                r"(?:QuerySet|Manager)\[[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?\]", super_txt
            )
            if m_sub and m_sub.group(1) in idx.django_models:
                idx.queryset_models.setdefault(cname, m_sub.group(1))
            if cname in idx.queryset_models and "from_queryset(" in super_txt:
                m_fq = re.search(r"from_queryset\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", super_txt)
                if m_fq:
                    idx.queryset_models.setdefault(m_fq.group(1), idx.queryset_models[cname])

    # Django write methods and class_model_bindings (`class Foo(Base): model = SomeModel`)
    for _rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type == "function_definition" and (
                cname in idx.django_models or cname in idx.queryset_models
            ):
                mname = node_text(stmt.child_by_field_name("name"), src)
                mbody = stmt.child_by_field_name("body")
                if mbody is not None and _method_body_has_django_write(mbody, src):
                    idx.django_write_methods.setdefault(cname, set()).add(mname)
                    owner = idx.queryset_models.get(cname)
                    if owner:
                        idx.django_write_methods.setdefault(owner, set()).add(mname)
            elif stmt.type == "expression_statement" and stmt.named_children:
                expr = stmt.named_children[0]
                if (
                    expr.type == "assignment"
                    and node_text(expr.child_by_field_name("left"), src) == "model"
                ):
                    m_short = (
                        node_text(expr.child_by_field_name("right"), src).split(".")[-1].strip()
                    )
                    if m_short in idx.django_models and not idx.django_models[m_short].abstract:
                        idx.class_model_bindings.setdefault(cname, []).append(m_short)
                        for b in bases:
                            idx.class_model_bindings.setdefault(b, []).append(m_short)
