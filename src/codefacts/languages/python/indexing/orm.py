"""ORM model, relation, manager, and queryset indexing for Django and SQLAlchemy."""

from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    callee_text,
    extract_from_queryset_arg,
    extract_generic_type_arg,
    is_fstring,
    iter_assignments,
    iter_named_assignments,
    quoted_field_text,
    quoted_text,
    strip_quotes,
    unwrap_assignment,
    unwrap_decorated,
)
from codefacts.languages.python.indexing.models import (
    DjangoModelInfo,
    RawClass,
    RepoIndex,
    SqlAlchemyModelInfo,
)
from codefacts.ts_utils import (
    camel_to_snake,
    field_text,
    node_text,
    walk,
)

DJANGO_BASE_HINTS = frozenset({"Model", "AbstractUser", "AbstractBaseUser", "PermissionsMixin"})
PYDANTIC_BASES = frozenset({"BaseModel", "BaseSettings"})
SA_BASE_HINTS = frozenset({"Base", "DeclarativeBase", "DeclarativeBaseNoMeta"})
_DJANGO_WRITE_ATTR_CALLS = frozenset(
    {
        "create",
        "bulk_create",
        "update",
        "bulk_update",
        "delete",
        "_raw_delete",
        "acreate",
        "abulk_create",
        "aupdate",
        "abulk_update",
        "adelete",
    }
)


def _body_has_sa_markers(body: Node | None, src: bytes) -> bool:
    if body is None:
        return False
    for expr in iter_assignments(body):
        left = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if (
            left is not None
            and left.type == "identifier"
            and node_text(left, src) == "__tablename__"
        ):
            return True
        type_node = expr.child_by_field_name("type")
        if type_node is not None and "Mapped" in node_text(type_node, src):
            return True
        if right is not None and right.type == "call":
            fn_short = callee_text(right, src).split(".")[-1]
            if fn_short in ("Column", "mapped_column"):
                return True
    return False


def _method_body_has_django_write(method_body: Node, src: bytes, *, is_queryset: bool) -> bool:
    for sub in walk(method_body):
        if sub.type != "call":
            continue
        fn_node = sub.child_by_field_name("function")
        if fn_node is None or fn_node.type != "attribute":
            continue
        attr = field_text(fn_node, "attribute", src)
        obj_text = field_text(fn_node, "object", src)
        if is_queryset:
            if attr in _DJANGO_WRITE_ATTR_CALLS and (
                obj_text == "self" or obj_text.startswith("super(") or obj_text.endswith(".objects")
            ):
                return True
            if attr in ("save", "asave") and (obj_text == "self" or obj_text.startswith("super(")):
                return True
        else:
            if attr in ("save", "asave", "delete", "adelete", "_raw_delete") and (
                obj_text == "self" or obj_text.startswith("super(")
            ):
                return True
            if attr in _DJANGO_WRITE_ATTR_CALLS and (
                obj_text.endswith(".objects") or obj_text.startswith("super(")
            ):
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
    raw_target = quoted_text(pos_args[0], src)
    if not raw_target:
        return
    raw_targets[fname] = raw_target
    rel_name = (
        quoted_text(kw_args["related_name"], src)
        if "related_name" in kw_args
        else f"{info.name.lower()}_set"
    )
    if rel_name and rel_name != "+":
        raw_reverse_specs.append((info, raw_target, rel_name))


def _infer_django_app_label(rel_path: str, app_dirs: set[str]) -> str:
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
        if field_text(stmt, "name", src) != "Meta":
            continue
        meta_body = stmt.child_by_field_name("body")
        if meta_body is None:
            continue
        for expr in iter_assignments(meta_body):
            key = field_text(expr, "left", src)
            val = field_text(expr, "right", src)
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
                key = quoted_field_text(pair, "key", src)
                if key == "schema":
                    return quoted_field_text(pair, "value", src)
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
    for fname, right in iter_named_assignments(body, src):
        if right.type != "call":
            continue
        short_fn = callee_text(right, src).split(".")[-1]
        pos, kw = call_args(right)

        fn_target = right.child_by_field_name("function")
        is_from_queryset = short_fn == "from_queryset" or (
            fn_target is not None
            and fn_target.type == "call"
            and callee_text(fn_target, src).split(".")[-1] == "from_queryset"
        )
        if (
            fname == "objects"
            or short_fn.endswith(("Manager", "QuerySet", "Queryset"))
            or is_from_queryset
        ):
            info.custom_managers.add(fname)
            if short_fn and short_fn not in ("Manager",):
                mgr_cls = short_fn
                if short_fn == "from_queryset" and pos:
                    qs_cls = node_text(pos[0], src).split(".")[-1]
                    if qs_cls:
                        mgr_cls = qs_cls
                elif fn_target is not None and fn_target.type == "call":
                    inner_short = callee_text(fn_target, src).split(".")[-1]
                    inner_pos, _ = call_args(fn_target)
                    if inner_short == "from_queryset" and inner_pos:
                        qs_cls = node_text(inner_pos[0], src).split(".")[-1]
                        if qs_cls:
                            mgr_cls = qs_cls
                if mgr_cls:
                    info.manager_classes.add(mgr_cls)
            continue
        is_pk = "primary_key" in kw and node_text(kw["primary_key"], src) == "True"

        if short_fn in ("ForeignKey", "OneToOneField"):
            db_col = quoted_text(kw["db_column"], src) if "db_column" in kw else f"{fname}_id"
            info.fk_columns[fname] = db_col
            info.fields.update((fname, db_col))
            if is_pk:
                info.pk_column = db_col
            _register_relation_raw(pos, kw, src, info, raw_fk, fname, raw_reverse_specs)
        elif short_fn == "ManyToManyField":
            info.fields.add(fname)
            _register_relation_raw(pos, kw, src, info, raw_m2m, fname, raw_reverse_specs)
        else:
            db_col = quoted_text(kw["db_column"], src) if "db_column" in kw else fname
            info.fields.update((fname, db_col))
            if is_pk:
                info.pk_column = db_col
            for kw_name, kw_val in kw.items():
                if (
                    kw_name.endswith("_field")
                    and kw_val.type == "string"
                    and not is_fstring(kw_val)
                ):
                    backing = quoted_text(kw_val, src)
                    if backing:
                        info.fields.add(backing)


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
        by_app = index.find_django_model_by_app(app_part, model_part)
        if by_app is not None:
            return by_app
        model_name = model_part
    else:
        model_name = cleaned

    imap = index.imports_by_file.get(source_model.rel_path)
    resolved = index.resolve_django_model(
        model_name, source_model.rel_path, imap, allow_unique_fallback=False
    )
    if resolved is not None:
        return resolved
    cands = index.orm.django_models_by_name.get(model_name, [])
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
    if index.orm.sa_base_classes_by_file:
        target = index.resolve_symbol_target(
            rel_path,
            base_name,
            imap,
            predicate=lambda f, s: s in index.orm.sa_base_classes_by_file.get(f, ()),
        )
        return target is not None
    return False


def _collect_orm_candidates(
    raw_classes: list[RawClass],
    pydantic_classes: dict[str, set[str]],
    index: RepoIndex,
) -> tuple[
    dict[tuple[str, str], RawClass],
    dict[tuple[str, str], RawClass],
]:
    django_candidates: dict[tuple[str, str], RawClass] = {}
    sa_candidates: dict[tuple[str, str], RawClass] = {}

    for raw_cls in raw_classes:
        rel_path, cls_node, src, bases = (
            raw_cls.rel_path,
            raw_cls.node,
            raw_cls.src,
            raw_cls.bases,
        )
        cname = field_text(cls_node, "name", src)
        body = cls_node.child_by_field_name("body")
        imap = index.imports_by_file.get(rel_path) or ImportMap()
        if cname in pydantic_classes.get(rel_path, ()):
            continue
        if any(b in pydantic_classes.get(rel_path, ()) or b in PYDANTIC_BASES for b in bases):
            continue
        is_sa = _body_has_sa_markers(body, src) or any(
            _is_sa_base_ref(rel_path, b, imap, index) for b in bases
        )
        is_dj = (
            any(b in DJANGO_BASE_HINTS for b in bases)
            and not (is_sa and imap.has_package("flask_sqlalchemy"))
        ) or "models.Model" in field_text(cls_node, "superclasses", src)
        if is_sa and not is_dj:
            sa_candidates[(rel_path, cname)] = raw_cls
        elif is_dj:
            django_candidates[(rel_path, cname)] = raw_cls

    # Propagate ORM classification down class inheritance chains
    changed = True
    while changed:
        changed = False
        for raw_cls in raw_classes:
            rel_path, cls_node, src = raw_cls.rel_path, raw_cls.node, raw_cls.src
            cname = field_text(cls_node, "name", src)
            key = (rel_path, cname)
            if cname in pydantic_classes.get(rel_path, ()):
                continue
            base_keys = index.class_bases_by_file.get(key, [])
            if key not in django_candidates and any(bk in django_candidates for bk in base_keys):
                django_candidates[key] = raw_cls
                changed = True
            elif key not in sa_candidates and any(bk in sa_candidates for bk in base_keys):
                sa_candidates[key] = raw_cls
                changed = True

    return django_candidates, sa_candidates


def _build_django_models(
    django_candidates: dict[tuple[str, str], RawClass],
    app_dirs: set[str],
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> tuple[
    dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]],
    list[tuple[DjangoModelInfo, str, str]],
]:
    raw_rel_map: dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]] = {}
    raw_reverse_specs: list[tuple[DjangoModelInfo, str, str]] = []

    for (rel_path, cname), raw_cls in django_candidates.items():
        cls_node, src = raw_cls.node, raw_cls.src
        body = cls_node.child_by_field_name("body")
        abstract, db_table, meta_app = _parse_class_meta(body, src) if body else (False, "", "")
        app_label = meta_app or _infer_django_app_label(rel_path, app_dirs)
        default_tbl = (
            f"public.{app_label}_{cname.lower()}" if app_label else f"public.{cname.lower()}"
        )
        raw_tbl = (
            (db_table if "." in db_table else f"public.{db_table}") if db_table else default_tbl
        )
        resolved_tbl = ctx.resolve_table(raw_tbl, strict_whitelist=False) or raw_tbl
        info = DjangoModelInfo(
            name=cname,
            app_label=app_label,
            table=resolved_tbl,
            rel_path=rel_path,
            abstract=abstract,
        )
        raw_fk: dict[str, str] = {}
        raw_m2m: dict[str, str] = {}
        if body is not None:
            _parse_django_fields(body, src, info, raw_fk, raw_m2m, raw_reverse_specs)
        raw_rel_map[(rel_path, cname)] = (raw_fk, raw_m2m)
        index.orm.django_models_by_file[(rel_path, cname)] = info
        index.orm.django_models_by_name.setdefault(cname, []).append(info)

    return raw_rel_map, raw_reverse_specs


def _resolve_django_relations(
    raw_rel_map: dict[tuple[str, str], tuple[dict[str, str], dict[str, str]]],
    raw_reverse_specs: list[tuple[DjangoModelInfo, str, str]],
    index: RepoIndex,
) -> None:
    # Resolve string FK/M2M/reverse relations only after all models are registered
    for (rel_path, cname), info in index.orm.django_models_by_file.items():
        raw_fk, raw_m2m = raw_rel_map[(rel_path, cname)]
        for raw_map, targets, target_keys in (
            (raw_fk, info.fk_targets, info.fk_target_keys),
            (raw_m2m, info.m2m_targets, info.m2m_target_keys),
        ):
            for fname, raw_target in raw_map.items():
                target_info = _resolve_dj_string_target(info, raw_target, index)
                if target_info is not None:
                    targets[fname] = target_info.name
                    target_keys[fname] = (target_info.rel_path, target_info.name)
                else:
                    targets[fname] = raw_target.split(".")[-1]

    for src_info, raw_target, rel_name in raw_reverse_specs:
        target_info = _resolve_dj_string_target(src_info, raw_target, index)
        if target_info is not None:
            index.orm.reverse_relation_keys[(target_info.rel_path, target_info.name, rel_name)] = (
                src_info.rel_path,
                src_info.name,
            )


def _propagate_django_inheritance(index: RepoIndex) -> None:
    # Propagates fields from abstract bases only (Meta.proxy and multi-table are not modeled).
    changed = True
    while changed:
        changed = False
        for (rel_path, cname), info in index.orm.django_models_by_file.items():
            for base_rel, base_name in index.class_bases_by_file.get((rel_path, cname), ()):
                parent = index.orm.django_models_by_file.get((base_rel, base_name))
                if parent is None or not parent.abstract:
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


def _extract_sa_foreign_keys(col_pos_args: list[Node], src: bytes) -> list[str]:
    fk_tables: list[str] = []
    for sub_arg in col_pos_args:
        for sub in walk(sub_arg):
            if sub.type != "call":
                continue
            sub_fn = callee_text(sub, src).split(".")[-1]
            if sub_fn != "ForeignKey":
                continue
            fk_pos, _ = call_args(sub)
            if fk_pos and fk_pos[0].type == "string":
                fk_target = quoted_text(fk_pos[0], src)
                if fk_target:
                    fk_parts = fk_target.split(".")
                    fk_tables.append(fk_parts[-2] if len(fk_parts) >= 2 else fk_parts[0])
    return fk_tables


def _parse_sa_column_call(right: Node, field_name: str, src: bytes) -> tuple[bool, str, list[str]]:
    col_pos_args, col_kw_args = call_args(right)
    col_name = (
        quoted_text(col_pos_args[0], src)
        if (col_pos_args and col_pos_args[0].type == "string" and not is_fstring(col_pos_args[0]))
        else field_name
    )
    is_pk = "primary_key" in col_kw_args and node_text(col_kw_args["primary_key"], src) == "True"
    return is_pk, col_name, _extract_sa_foreign_keys(col_pos_args, src)


@dataclass(slots=True)
class _SaModelBody:
    explicit_tbl: str = ""
    explicit_schema: str = ""
    pk_col: str = "id"
    rels: dict[str, str] = field(default_factory=dict)
    fk_cols: dict[str, str] = field(default_factory=dict)
    is_abstract: bool = False


def _parse_sa_model_body(body: Node, src: bytes) -> _SaModelBody:
    parsed = _SaModelBody()
    for field_name, right in iter_named_assignments(body, src):
        if field_name == "__tablename__":
            parsed.explicit_tbl = quoted_text(right, src)
        elif field_name == "__abstract__" and node_text(right, src) == "True":
            parsed.is_abstract = True
        elif field_name == "__table_args__":
            parsed.explicit_schema = _parse_sa_table_args_schema(right, src)
        elif right.type == "call":
            fn_short = callee_text(right, src).split(".")[-1]
            if fn_short in ("Column", "mapped_column"):
                is_pk, col_name, fk_tables = _parse_sa_column_call(right, field_name, src)
                if is_pk:
                    parsed.pk_col = col_name
                for fk_tbl in fk_tables:
                    parsed.fk_cols[fk_tbl] = col_name
            elif fn_short == "relationship":
                rel_pos_args, _ = call_args(right)
                if rel_pos_args:
                    target = quoted_text(rel_pos_args[0], src).split(".")[-1]
                    if target:
                        parsed.rels[field_name] = target
    return parsed


def _build_sqlalchemy_models(
    sa_candidates: dict[tuple[str, str], RawClass],
    sa_mixin_cols: dict[tuple[str, str], set[str]],
    index: RepoIndex,
    ctx: AnalyzerContext,
) -> None:
    raw_sa_rels: dict[tuple[str, str], dict[str, str]] = {}
    for (rel_path, cname), raw_cls in sa_candidates.items():
        cls_node, src, bases = raw_cls.node, raw_cls.src, raw_cls.bases
        body = cls_node.child_by_field_name("body")
        cols = set(sa_mixin_cols.get((rel_path, cname), ()))
        for base_rel, base_name in index.iter_class_mro(rel_path, cname)[1:]:
            cols |= sa_mixin_cols.get((base_rel, base_name), set())
        parsed = _parse_sa_model_body(body, src) if body is not None else _SaModelBody()
        if parsed.is_abstract or (
            not parsed.explicit_tbl
            and any(b in ("DeclarativeBase", "DeclarativeBaseNoMeta") for b in bases)
        ):
            continue
        tbl_name = parsed.explicit_tbl or camel_to_snake(cname)
        schema = parsed.explicit_schema or index.orm.sa_default_schema
        raw_tbl = f"{schema}.{tbl_name}" if schema else tbl_name
        resolved_tbl = ctx.resolve_table(raw_tbl, strict_whitelist=False) or raw_tbl
        sa_info = SqlAlchemyModelInfo(
            name=cname,
            table=resolved_tbl,
            rel_path=rel_path,
            pk_column=parsed.pk_col,
            columns=cols,
            relationships=parsed.rels,
            fk_columns=parsed.fk_cols,
        )
        raw_sa_rels[(rel_path, cname)] = parsed.rels
        index.orm.sa_models_by_file[(rel_path, cname)] = sa_info
        index.orm.sa_models_by_name.setdefault(cname, []).append(sa_info)

    for (rel_path, cname), rels in raw_sa_rels.items():
        sa_info = index.orm.sa_models_by_file[(rel_path, cname)]
        sa_imap = index.imports_by_file.get(rel_path)
        for rel_field, target_name in rels.items():
            resolved_target = index.resolve_sa_model(target_name, rel_path, sa_imap)
            if resolved_target is not None:
                sa_info.relationship_keys[rel_field] = (
                    resolved_target.rel_path,
                    resolved_target.name,
                )


def _index_querysets_and_bindings(
    raw_classes: list[RawClass],
    index: RepoIndex,
) -> None:
    for (m_rel, mname), info in index.orm.django_models_by_file.items():
        dj_imap = index.imports_by_file.get(m_rel)
        for mgr in sorted(info.manager_classes):
            mgr_target = index.resolve_symbol_target(m_rel, mgr, dj_imap)
            key_target = mgr_target if mgr_target is not None else (m_rel, mgr)
            index.orm.queryset_models_by_file.setdefault(key_target, (m_rel, mname))

    for raw_cls in raw_classes:
        rel_path, cls_node, src, bases = (
            raw_cls.rel_path,
            raw_cls.node,
            raw_cls.src,
            raw_cls.bases,
        )
        cname = field_text(cls_node, "name", src)
        super_node = cls_node.child_by_field_name("superclasses")
        super_txt = node_text(super_node, src)
        qs_imap = index.imports_by_file.get(rel_path)
        if (
            any(b in ("QuerySet", "Manager") for b in bases)
            or "QuerySet[" in super_txt
            or "Manager[" in super_txt
        ):
            target_model_name = extract_generic_type_arg(super_node, ("QuerySet", "Manager"), src)
            if target_model_name:
                model_info = index.resolve_django_model(target_model_name, rel_path, qs_imap)
                if model_info is not None:
                    index.orm.queryset_models_by_file.setdefault(
                        (rel_path, cname), (model_info.rel_path, model_info.name)
                    )
            if (rel_path, cname) in index.orm.queryset_models_by_file:
                fq_name = extract_from_queryset_arg(super_node, src)
                if fq_name:
                    fq_target = index.resolve_symbol_target(rel_path, fq_name, qs_imap) or (
                        rel_path,
                        fq_name,
                    )
                    index.orm.queryset_models_by_file.setdefault(
                        fq_target, index.orm.queryset_models_by_file[(rel_path, cname)]
                    )

    for raw_cls in raw_classes:
        rel_path, cls_node, src = raw_cls.rel_path, raw_cls.node, raw_cls.src
        cname = field_text(cls_node, "name", src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        key = (rel_path, cname)
        cls_imap = index.imports_by_file.get(rel_path)
        for stmt in body.named_children:
            target = unwrap_decorated(stmt)
            if target.type == "function_definition" and (
                key in index.orm.django_models_by_file or key in index.orm.queryset_models_by_file
            ):
                method_name = field_text(target, "name", src)
                method_body = target.child_by_field_name("body")
                is_qs_cls = key in index.orm.queryset_models_by_file
                if method_body is not None and _method_body_has_django_write(
                    method_body, src, is_queryset=is_qs_cls
                ):
                    index.orm.django_write_methods_by_file.setdefault(key, set()).add(method_name)
                    owner_key = index.orm.queryset_models_by_file.get(key)
                    if owner_key is not None:
                        index.orm.django_write_methods_by_file.setdefault(owner_key, set()).add(
                            method_name
                        )
            elif (
                cname != "Meta"
                and (expr := unwrap_assignment(stmt)) is not None
                and field_text(expr, "left", src) == "model"
            ):
                m_ref = field_text(expr, "right", src).strip()
                model_info = index.resolve_django_model(m_ref, rel_path, cls_imap)
                if model_info is not None and not model_info.abstract:
                    m_key = (model_info.rel_path, model_info.name)
                    direct = index.orm.class_model_bindings_by_file.setdefault(key, [])
                    if m_key not in direct:
                        direct.append(m_key)
                    # Propagate `model = X` up the MRO so base-class `self.model.objects` resolves.
                    for base_key in index.iter_class_mro(rel_path, cname)[1:]:
                        inherited = index.orm.class_model_bindings_by_file.setdefault(base_key, [])
                        if m_key not in inherited:
                            inherited.append(m_key)


def index_orm_models(
    raw_classes: list[RawClass],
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
