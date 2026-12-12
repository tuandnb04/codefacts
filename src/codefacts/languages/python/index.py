"""Pass 1 repository index for Python: ORM models, schemas, wrappers, and helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Node, Parser, Tree

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    PY_LANGUAGE,
    ImportMap,
    call_args,
    camel_to_snake,
    eval_string_expr,
    node_text,
    parse_imports,
    strip_quotes,
    walk,
)
from codefacts.registry import get_sdk_specs

_DJANGO_BASE_HINTS = frozenset({"Model", "AbstractUser", "AbstractBaseUser", "PermissionsMixin"})
_PYDANTIC_BASES = frozenset({"BaseModel", "BaseSettings"})
_SA_BASE_HINTS = frozenset({"Base", "DeclarativeBase", "CustomBase"})
_SCHEMA_TRANSLATE_RE = re.compile(
    r'schema_translate_map\s*=\s*\{[^}]*None\s*:\s*f?["\']([^"\']+)["\']'
)
_SCHEMA_PREFIX_SUB_RE = re.compile(r"\{[^}]+\}")
_DJANGO_TERMINAL_OPS = frozenset(
    {
        "create",
        "bulk_create",
        "update",
        "bulk_update",
        "delete",
        "get",
        "get_or_create",
        "update_or_create",
        "first",
        "last",
        "exists",
        "count",
        "aggregate",
        "in_bulk",
        "earliest",
        "latest",
        "values_list",
        "values",
    }
)
_CONFIG_CALL_TOKENS = (
    "os.getenv",
    "os.environ",
    "config(",
    "Config(",
    "dj_database_url.config",
    "django_cache_url.config",
)
_HTTP_CLIENT_TOKENS = (
    "requests_hardened.Manager",
    "requests.Session",
    "httpx.Client",
    "httpx.AsyncClient",
    "aiohttp.ClientSession",
)


@dataclass
class DjangoModelInfo:
    name: str
    app_label: str
    table: str
    abstract: bool = False
    pk_column: str = "id"
    fields: set[str] = field(default_factory=set)
    fk_columns: dict[str, str] = field(default_factory=dict)
    fk_targets: dict[str, str] = field(default_factory=dict)
    m2m_targets: dict[str, str] = field(default_factory=dict)
    custom_managers: set[str] = field(default_factory=set)
    bases: list[str] = field(default_factory=list)


@dataclass
class SqlAlchemyModelInfo:
    name: str
    table: str
    pk_column: str = "id"
    columns: set[str] = field(default_factory=set)
    relationships: dict[str, str] = field(default_factory=dict)
    fk_columns: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HttpWrapperSpec:
    name: str
    method: str = ""
    method_param_idx: int | None = None
    url_param_idx: int = 0
    base_config: str = ""
    base_prefix: str = ""


@dataclass(frozen=True)
class EnvWrapperSpec:
    name: str
    var_param_idx: int
    var_param_name: str
    default_param_idx: int | None = None
    default_param_name: str | None = None


@dataclass(frozen=True)
class SdkFactorySpec:
    sdk_name: str
    service_hint: str = ""
    service_param_idx: int | None = None


@dataclass(frozen=True)
class DispatchWrapperSpec:
    name: str
    obj_param_idx: int
    method_param_idx: int


@dataclass(frozen=True)
class LogFieldTemplate:
    name: str
    obj_hint: str
    attr_name: str


@dataclass
class RepoIndex:
    """Repository-wide index built in Pass 1 without executing repo code."""

    django_models: dict[str, DjangoModelInfo] = field(default_factory=dict)
    sa_models: dict[str, SqlAlchemyModelInfo] = field(default_factory=dict)
    reverse_relations: dict[tuple[str, str], str] = field(default_factory=dict)
    queryset_models: dict[str, str] = field(default_factory=dict)
    django_write_methods: dict[str, set[str]] = field(default_factory=dict)
    config_names: set[str] = field(default_factory=set)
    env_wrappers: dict[str, EnvWrapperSpec] = field(default_factory=dict)
    http_client_symbols: set[str] = field(default_factory=set)
    sdk_factories: dict[str, SdkFactorySpec] = field(default_factory=dict)
    dispatch_wrappers: dict[str, DispatchWrapperSpec] = field(default_factory=dict)
    dispatch_wrapper_names: set[str] = field(default_factory=set)
    http_wrappers: dict[str, HttpWrapperSpec] = field(default_factory=dict)
    enum_values: dict[tuple[str, str], str] = field(default_factory=dict)
    log_helpers: dict[str, list[LogFieldTemplate]] = field(default_factory=dict)
    class_extra_fields: dict[str, list[LogFieldTemplate]] = field(default_factory=dict)
    class_attr_types: dict[tuple[str, str], str] = field(default_factory=dict)
    class_string_attrs: dict[tuple[str, str], str] = field(default_factory=dict)
    fn_param_sdks: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    sql_builders: dict[str, str] = field(default_factory=dict)
    qs_factories: dict[str, str] = field(default_factory=dict)
    class_model_bindings: dict[str, list[str]] = field(default_factory=dict)
    formatter_classes: set[str] = field(default_factory=set)
    module_constants: dict[tuple[str, str], str] = field(default_factory=dict)
    global_constants: dict[str, str] = field(default_factory=dict)
    imports_by_file: dict[str, ImportMap] = field(default_factory=dict)
    sa_default_schema: str = ""

    def resolve_table(
        self, raw_table: str, ctx: AnalyzerContext, *, strict_whitelist: bool = True
    ) -> str | None:
        """Resolve a table name against --tables whitelist if provided."""
        if not ctx.tables:
            return raw_table
        if raw_table in ctx.tables:
            return raw_table
        raw_bare = raw_table.split(".")[-1]
        matches = [t for t in ctx.tables if t.split(".")[-1] == raw_bare]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raw_schema = raw_table.split(".")[0] if "." in raw_table else ""
            for m in matches:
                if raw_schema and m.startswith(raw_schema + "."):
                    return m
            return matches[0]
        raw_norm = raw_bare.replace("_", "")
        norm_matches = [t for t in ctx.tables if t.split(".")[-1].replace("_", "") == raw_norm]
        if len(norm_matches) == 1:
            return norm_matches[0]
        return None if strict_whitelist else raw_table


def _infer_django_app_label(rel_path: str, app_dirs: set[str]) -> str:
    p = Path(rel_path)
    for parent in p.parents:
        if parent.as_posix() in app_dirs:
            return parent.name
    parent = p.parent
    if parent.name == "models" and parent.parent.name:
        return parent.parent.name
    return parent.name


def _extract_bases(cls_node: Node, src: bytes) -> list[str]:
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
        mbody = stmt.child_by_field_name("body")
        if mbody is None:
            continue
        for mstmt in mbody.named_children:
            if mstmt.type != "expression_statement" or not mstmt.named_children:
                continue
            expr = mstmt.named_children[0]
            if expr.type != "assignment":
                continue
            k = node_text(expr.child_by_field_name("left"), src)
            v = node_text(expr.child_by_field_name("right"), src)
            if k == "abstract" and v == "True":
                abstract = True
            elif k == "db_table":
                db_table = strip_quotes(v)
            elif k == "app_label":
                app_label = strip_quotes(v)
    return abstract, db_table, app_label


def _parse_sa_table_args_schema(expr: Node, src: bytes) -> str:
    def _from_dict(dnode: Node) -> str:
        for pair in dnode.named_children:
            if pair.type == "pair":
                k = strip_quotes(node_text(pair.child_by_field_name("key"), src))
                if k == "schema":
                    return strip_quotes(node_text(pair.child_by_field_name("value"), src))
        return ""

    if expr.type == "dictionary":
        return _from_dict(expr)
    if expr.type == "tuple":
        for ch in expr.named_children:
            if ch.type == "dictionary":
                s = _from_dict(ch)
                if s:
                    return s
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
                if "from_queryset" in node_text(right, src) and pos:
                    qs_cls = node_text(pos[0], src).split(".")[-1]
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
            if pos:
                target = strip_quotes(node_text(pos[0], src)).split(".")[-1]
                if target and target != "self":
                    info.fk_targets[fname] = target
                    rel_name = (
                        strip_quotes(node_text(kw["related_name"], src))
                        if "related_name" in kw
                        else f"{info.name.lower()}_set"
                    )
                    if rel_name and rel_name != "+":
                        reverse_rels[(target, rel_name)] = info.name
        elif short_fn == "ManyToManyField":
            info.fields.add(fname)
            if pos:
                target = strip_quotes(node_text(pos[0], src)).split(".")[-1]
                if target and target != "self":
                    info.m2m_targets[fname] = target
                    rel_name = (
                        strip_quotes(node_text(kw["related_name"], src))
                        if "related_name" in kw
                        else f"{info.name.lower()}_set"
                    )
                    if rel_name and rel_name != "+":
                        reverse_rels[(target, rel_name)] = info.name
        elif short_fn == "MoneyField":
            info.fields.update((fname, f"{fname}_amount", f"{fname}_currency"))
        else:
            info.fields.add(fname)


def _extract_dict_log_templates(
    dict_node: Node, src: bytes, prefix: str = ""
) -> list[LogFieldTemplate]:
    out: list[LogFieldTemplate] = []
    for pair in dict_node.named_children:
        if pair.type != "pair":
            continue
        k = strip_quotes(node_text(pair.child_by_field_name("key"), src))
        v = pair.child_by_field_name("value")
        if not k or v is None:
            continue
        full_k = f"{prefix}.{k}" if prefix else k
        if v.type == "dictionary":
            out.extend(_extract_dict_log_templates(v, src, prefix=full_k))
        elif v.type == "attribute":
            obj_t = node_text(v.child_by_field_name("object"), src).split(".")[-1]
            attr_t = node_text(v.child_by_field_name("attribute"), src)
            out.append(LogFieldTemplate(name=full_k, obj_hint=obj_t, attr_name=attr_t))
        else:
            out.append(LogFieldTemplate(name=full_k, obj_hint="", attr_name=""))
    return out


def _param_names(fn_node: Node, src: bytes) -> list[str]:
    params_n = fn_node.child_by_field_name("parameters")
    if params_n is None:
        return []
    names: list[str] = []
    for param in params_n.named_children:
        if param.type == "identifier":
            names.append(node_text(param, src))
        elif param.type in ("default_parameter", "typed_parameter", "typed_default_parameter"):
            for ch in param.named_children:
                if ch.type == "identifier":
                    names.append(node_text(ch, src))
                    break
    return names


def _index_functions(
    trees: dict[str, tuple[bytes, Tree]],
    idx: RepoIndex,
) -> None:
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        active_specs = {
            sname: sp
            for sname, sp in specs.items()
            if any(imap.has_package(imp) for imp in sp.imports)
        }
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = node_text(node.child_by_field_name("name"), src)
            pnames = _param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None:
                continue
            body_text = node_text(body, src)

            if pnames and ("os.environ" in body_text or "os.getenv" in body_text):
                for p_idx, pname in enumerate(pnames):
                    if pname in ("self", "cls"):
                        continue
                    if re.search(
                        rf"os\.(?:getenv|environ\.get)\(\s*{re.escape(pname)}\b", body_text
                    ) or re.search(rf"os\.environ\[\s*{re.escape(pname)}\s*\]", body_text):
                        def_idx = (
                            p_idx + 1
                            if p_idx + 1 < len(pnames) and "default" in pnames[p_idx + 1]
                            else None
                        )
                        idx.env_wrappers[fn_name] = EnvWrapperSpec(
                            name=fn_name,
                            var_param_idx=p_idx,
                            var_param_name=pname,
                            default_param_idx=def_idx,
                            default_param_name=pnames[def_idx] if def_idx is not None else None,
                        )
                        break

            # Detect getattr(obj_param, method_param)(...) or obj_param.api_call(...)
            if "getattr" in body_text or "api_call" in body_text:
                for call_n in walk(body):
                    if call_n.type != "call":
                        continue
                    fn_c = call_n.child_by_field_name("function")
                    if fn_c is not None and fn_c.type == "call":
                        inner_fn = node_text(fn_c.child_by_field_name("function"), src)
                        if inner_fn == "getattr":
                            gpos, _ = call_args(fn_c)
                            if len(gpos) >= 2:
                                o_txt = node_text(gpos[0], src)
                                m_txt = node_text(gpos[1], src)
                                if o_txt in pnames and m_txt in pnames:
                                    idx.dispatch_wrappers[fn_name] = DispatchWrapperSpec(
                                        name=fn_name,
                                        obj_param_idx=pnames.index(o_txt),
                                        method_param_idx=pnames.index(m_txt),
                                    )
                                    idx.dispatch_wrapper_names.add(fn_name)
                    elif fn_c is not None and fn_c.type == "attribute":
                        attr_c = node_text(fn_c.child_by_field_name("attribute"), src)
                        obj_c = node_text(fn_c.child_by_field_name("object"), src)
                        if attr_c == "api_call" and obj_c in pnames:
                            cpos, _ = call_args(call_n)
                            if cpos and cpos[0].type == "identifier":
                                ep_txt = node_text(cpos[0], src)
                                if ep_txt in pnames:
                                    idx.dispatch_wrappers[fn_name] = DispatchWrapperSpec(
                                        name=fn_name,
                                        obj_param_idx=pnames.index(obj_c),
                                        method_param_idx=pnames.index(ep_txt),
                                    )
                                    idx.dispatch_wrapper_names.add(fn_name)

            ret_type_n = node.child_by_field_name("return_type")
            if ret_type_n is not None:
                rt_str = node_text(ret_type_n, src)
                if "QuerySet" in rt_str:
                    m_qs = re.search(r"QuerySet\[[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?\]", rt_str)
                    if m_qs and m_qs.group(1) in idx.django_models:
                        idx.qs_factories[fn_name] = m_qs.group(1)

            for ret in walk(body):
                if ret.type != "return_statement" or not ret.named_children:
                    continue
                rval = ret.named_children[0]
                if rval.type == "call":
                    rtext = node_text(rval, src)
                    if ".objects." in rtext:
                        after_obj = rtext.split(".objects.", 1)[1]
                        if not any(f".{op}(" in f".{after_obj}" for op in _DJANGO_TERMINAL_OPS):
                            m_name = rtext.split(".objects.", 1)[0].split(".")[-1].strip()
                            if m_name in idx.django_models:
                                idx.qs_factories.setdefault(fn_name, m_name)
                if rval.type == "dictionary":
                    templates = _extract_dict_log_templates(rval, src)
                    if templates:
                        idx.log_helpers[fn_name] = templates
                    continue
                if rval.type == "identifier":
                    rvar = node_text(rval, src)
                    for stmt_b in body.named_children:
                        if stmt_b.type == "expression_statement" and stmt_b.named_children:
                            ex_b = stmt_b.named_children[0]
                            if (
                                ex_b.type == "assignment"
                                and node_text(ex_b.child_by_field_name("left"), src) == rvar
                            ):
                                rhs_b = ex_b.child_by_field_name("right")
                                if rhs_b is not None and rhs_b.type == "dictionary":
                                    templates = _extract_dict_log_templates(rhs_b, src)
                                    if templates:
                                        idx.log_helpers[fn_name] = templates
                                    break
                    continue
                ret_calls = (
                    [rval]
                    if rval.type == "call"
                    else [
                        ch
                        for ch in rval.named_children
                        if ch.type == "call" and rval.type == "tuple"
                    ]
                )
                for rc in ret_calls:
                    if not active_specs:
                        break
                    rfn = node_text(rc.child_by_field_name("function"), src)
                    rfn_short = rfn.split(".")[-1]
                    pos, _ = call_args(rc)
                    for sname, sp in active_specs.items():
                        if (
                            rfn_short in sp.client_classes
                            or rfn in sp.factory_funcs
                            or rfn_short in sp.factory_funcs
                        ):
                            svc_hint = ""
                            svc_param_idx: int | None = None
                            if pos and sname in ("boto3", "googleapiclient"):
                                if pos[0].type == "string":
                                    svc_hint = strip_quotes(node_text(pos[0], src))
                                elif pos[0].type == "identifier":
                                    arg_id = node_text(pos[0], src)
                                    if arg_id in pnames:
                                        svc_param_idx = pnames.index(arg_id)
                            idx.sdk_factories[fn_name] = SdkFactorySpec(
                                sdk_name=sname,
                                service_hint=svc_hint,
                                service_param_idx=svc_param_idx,
                            )
                            break
                sval = eval_string_expr(rval, src, idx.global_constants)
                if sval and re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", sval, re.IGNORECASE):
                    idx.sql_builders[fn_name] = sval


_DJANGO_WRITE_BODY_TOKENS = (
    "self.save(",
    "super().save(",
    ".create(",
    ".bulk_create(",
    ".update(",
    ".bulk_update(",
    ".delete(",
    "._raw_delete(",
)
_HTTP_WRAPPER_LIBS = frozenset({"requests", "httpx", "aiohttp"})
_HTTP_WRAPPER_METHODS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request"}
)


_DJANGO_WRITE_BODY_TOKENS = (
    "self.save(",
    "super().save(",
    ".create(",
    ".bulk_create(",
    ".update(",
    ".bulk_update(",
    ".delete(",
    "._raw_delete(",
)
_HTTP_WRAPPER_LIBS = frozenset({"requests", "httpx", "aiohttp"})
_HTTP_WRAPPER_METHODS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request"}
)


def _index_extra_metadata(
    trees: dict[str, tuple[bytes, Tree]],
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    idx: RepoIndex,
) -> None:
    """Populate queryset_models, django_write_methods, class attrs, http_wrappers, param_sdks."""
    # 1. Django QuerySet/Manager -> Model mapping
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

    # 2. Class attributes, class_extra_fields, and django_write_methods
    for _rel_path, cls_node, src, _bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type == "expression_statement" and stmt.named_children:
                ex = stmt.named_children[0]
                if ex.type == "assignment":
                    left = ex.child_by_field_name("left")
                    type_n = ex.child_by_field_name("type")
                    right = ex.child_by_field_name("right")
                    if left is not None and left.type == "identifier":
                        aname = node_text(left, src)
                        if type_n is not None:
                            t_clean = (
                                node_text(type_n, src)
                                .split("|")[0]
                                .split("[")[-1]
                                .strip("]\"' ")
                                .split(".")[-1]
                            )
                            if t_clean:
                                idx.class_attr_types[(cname, aname)] = t_clean
                        if right is not None:
                            sval = eval_string_expr(right, src, idx.global_constants)
                            if sval is not None:
                                idx.class_string_attrs[(cname, aname)] = sval
            elif stmt.type == "function_definition":
                mname = node_text(stmt.child_by_field_name("name"), src)
                mbody = stmt.child_by_field_name("body")
                if mbody is None:
                    continue
                mbody_txt = node_text(mbody, src)
                if cname in idx.django_models or cname in idx.queryset_models:
                    if any(tok in mbody_txt for tok in _DJANGO_WRITE_BODY_TOKENS):
                        idx.django_write_methods.setdefault(cname, set()).add(mname)
                        owner = idx.queryset_models.get(cname)
                        if owner:
                            idx.django_write_methods.setdefault(owner, set()).add(mname)
                if mname == "__init__":
                    for sub in walk(mbody):
                        if sub.type == "assignment":
                            al = sub.child_by_field_name("left")
                            ar = sub.child_by_field_name("right")
                            if al is not None and al.type == "attribute" and ar is not None:
                                if node_text(al.child_by_field_name("object"), src) == "self":
                                    aname = node_text(al.child_by_field_name("attribute"), src)
                                    if aname == "extra" and ar.type == "dictionary":
                                        tmpls = _extract_dict_log_templates(ar, src)
                                        if tmpls:
                                            idx.class_extra_fields[cname] = tmpls
                                    elif ar.type == "call":
                                        r_fn = node_text(
                                            ar.child_by_field_name("function"), src
                                        ).split(".")[-1]
                                        if r_fn and r_fn[0].isupper():
                                            idx.class_attr_types[(cname, aname)] = r_fn
                                    else:
                                        sval = eval_string_expr(ar, src, idx.global_constants)
                                        if sval is not None:
                                            idx.class_string_attrs[(cname, aname)] = sval
                                        elif (
                                            ar.type == "identifier"
                                            and node_text(ar, src) in idx.config_names
                                        ):
                                            idx.class_string_attrs[(cname, aname)] = node_text(
                                                ar, src
                                            )
                elif mname == "extra":
                    for sub in walk(mbody):
                        if sub.type == "return_statement" and sub.named_children:
                            rv = sub.named_children[0]
                            if rv.type == "dictionary":
                                tmpls = _extract_dict_log_templates(rv, src)
                                if tmpls:
                                    idx.class_extra_fields[cname] = tmpls
                                break

    # 3. HTTP wrappers (single-hop and multi-hop)
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        if not any(imap.has_package(lib) for lib in _HTTP_WRAPPER_LIBS):
            continue
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = node_text(node.child_by_field_name("name"), src)
            pnames = _param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None or not pnames or pnames[0] in ("self", "cls"):
                continue
            for call_n in walk(body):
                if call_n.type != "call":
                    continue
                fn_c = call_n.child_by_field_name("function")
                if fn_c is None or fn_c.type != "attribute":
                    continue
                obj_t = node_text(fn_c.child_by_field_name("object"), src)
                attr_t = node_text(fn_c.child_by_field_name("attribute"), src)
                if obj_t in _HTTP_WRAPPER_LIBS and attr_t in _HTTP_WRAPPER_METHODS:
                    cpos, ckw = call_args(call_n)
                    url_node = cpos[0] if cpos else ckw.get("url")
                    m_str = attr_t.upper()
                    m_param_idx: int | None = None
                    if attr_t == "request" and len(cpos) >= 2:
                        if cpos[0].type == "identifier" and node_text(cpos[0], src) in pnames:
                            m_param_idx = pnames.index(node_text(cpos[0], src))
                        else:
                            m_str = strip_quotes(node_text(cpos[0], src)).upper() or "GET"
                        url_node = cpos[1]
                    if url_node is None:
                        continue
                    url_txt = node_text(url_node, src)
                    for p_idx, pname in enumerate(pnames):
                        if pname in ("self", "cls"):
                            continue
                        if re.search(rf"\b{re.escape(pname)}\b", url_txt):
                            base_cfg = ""
                            for cn in idx.config_names:
                                if re.search(rf"\b{re.escape(cn)}\b", url_txt):
                                    base_cfg = cn
                                    break
                            idx.http_wrappers[fn_name] = HttpWrapperSpec(
                                name=fn_name,
                                method=m_str,
                                method_param_idx=m_param_idx,
                                url_param_idx=p_idx,
                                base_config=base_cfg,
                            )
                            break

    # Multi-hop HTTP wrapper transitive closure (up to 4 hops)
    if idx.http_wrappers:
        for _ in range(4):
            added = False
            for _rel_path, (src, tree) in trees.items():
                for node in walk(tree.root_node):
                    if node.type != "function_definition":
                        continue
                    fn_name = node_text(node.child_by_field_name("name"), src)
                    if fn_name in idx.http_wrappers:
                        continue
                    pnames = _param_names(node, src)
                    body = node.child_by_field_name("body")
                    if body is None or not pnames or pnames[0] in ("self", "cls"):
                        continue
                    for call_n in walk(body):
                        if call_n.type != "call":
                            continue
                        callee = node_text(call_n.child_by_field_name("function"), src).split(".")[
                            -1
                        ]
                        if callee not in idx.http_wrappers:
                            continue
                        hw = idx.http_wrappers[callee]
                        cpos, ckw = call_args(call_n)
                        u_arg = (
                            cpos[hw.url_param_idx]
                            if hw.url_param_idx < len(cpos)
                            else ckw.get("url")
                        )
                        if u_arg is None:
                            continue
                        u_txt = node_text(u_arg, src)
                        for p_idx, pname in enumerate(pnames):
                            if re.search(rf"\b{re.escape(pname)}\b", u_txt):
                                m_str = hw.method
                                m_pidx: int | None = None
                                if hw.method_param_idx is not None and hw.method_param_idx < len(
                                    cpos
                                ):
                                    ma = cpos[hw.method_param_idx]
                                    if ma.type == "identifier" and node_text(ma, src) in pnames:
                                        m_pidx = pnames.index(node_text(ma, src))
                                    else:
                                        m_str = strip_quotes(node_text(ma, src)).upper() or m_str
                                idx.http_wrappers[fn_name] = HttpWrapperSpec(
                                    name=fn_name,
                                    method=m_str,
                                    method_param_idx=m_pidx,
                                    url_param_idx=p_idx,
                                    base_config=hw.base_config,
                                )
                                added = True
                                break
            if not added:
                break

    # 4. Intra-file SDK parameter propagation
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        active_specs = {
            sname: sp
            for sname, sp in specs.items()
            if any(imap.has_package(imp) for imp in sp.imports)
        }
        src_text = src.decode("utf-8", errors="ignore")
        if not active_specs and not any(fn in src_text for fn in idx.sdk_factories):
            continue
        fn_defs: dict[str, list[str]] = {}
        for node in walk(tree.root_node):
            if node.type == "function_definition":
                fn_defs[node_text(node.child_by_field_name("name"), src)] = _param_names(node, src)
        if not fn_defs:
            continue
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            body = node.child_by_field_name("body")
            if body is None:
                continue
            local_sdks: dict[str, tuple[str, str]] = {}
            for sub in walk(body):
                if sub.type == "assignment":
                    al = sub.child_by_field_name("left")
                    ar = sub.child_by_field_name("right")
                    if (
                        al is not None
                        and al.type == "identifier"
                        and ar is not None
                        and ar.type == "call"
                    ):
                        lname = node_text(al, src)
                        rfn = node_text(ar.child_by_field_name("function"), src)
                        rfn_s = rfn.split(".")[-1]
                        pos, _ = call_args(ar)
                        if rfn_s in idx.sdk_factories:
                            fs = idx.sdk_factories[rfn_s]
                            hint = fs.service_hint
                            if (
                                not hint
                                and fs.service_param_idx is not None
                                and fs.service_param_idx < len(pos)
                            ):
                                if pos[fs.service_param_idx].type == "string":
                                    hint = strip_quotes(node_text(pos[fs.service_param_idx], src))
                            local_sdks[lname] = (fs.sdk_name, hint)
                        else:
                            for sname, sp in specs.items():
                                if any(imap.has_package(imp) for imp in sp.imports) and (
                                    rfn_s in sp.client_classes
                                    or rfn in sp.factory_funcs
                                    or rfn_s in sp.factory_funcs
                                ):
                                    local_sdks[lname] = (sname, "")
                                    break
            if not local_sdks:
                continue
            for sub in walk(body):
                if sub.type != "call":
                    continue
                callee = node_text(sub.child_by_field_name("function"), src).split(".")[-1]
                if callee not in fn_defs:
                    continue
                callee_pnames = fn_defs[callee]
                cpos, ckw = call_args(sub)
                for idx_a, arg_n in enumerate(cpos):
                    if arg_n.type == "identifier" and idx_a < len(callee_pnames):
                        aname = node_text(arg_n, src)
                        if aname in local_sdks:
                            idx.fn_param_sdks[(rel_path, callee, callee_pnames[idx_a])] = (
                                local_sdks[aname]
                            )
                for kw_k, arg_n in ckw.items():
                    if arg_n.type == "identifier" and kw_k in callee_pnames:
                        aname = node_text(arg_n, src)
                        if aname in local_sdks:
                            idx.fn_param_sdks[(rel_path, callee, kw_k)] = local_sdks[aname]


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
    pydantic_classes: set[str] = set(_PYDANTIC_BASES)
    sa_mixin_cols: dict[str, set[str]] = {}

    for rel_path, abs_path, _ in files:
        src = abs_path.read_bytes()
        tree = parser.parse(src)
        trees[rel_path] = (src, tree)
        idx.imports_by_file[rel_path] = parse_imports(tree, src, rel_path)
        src_text = src.decode("utf-8", errors="ignore")

        if not idx.sa_default_schema:
            m = _SCHEMA_TRANSLATE_RE.search(src_text)
            if m:
                idx.sa_default_schema = _SCHEMA_PREFIX_SUB_RE.sub("default", m.group(1))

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
            if any(tok in rtext for tok in _HTTP_CLIENT_TOKENS):
                idx.http_client_symbols.add(lname)

        for node in walk(tree.root_node):
            if node.type != "class_definition":
                continue
            cname = node_text(node.child_by_field_name("name"), src)
            bases = _extract_bases(node, src)
            raw_classes.append((rel_path, node, src, bases))
            formatter_parents[cname] = bases
            if any("Formatter" in b for b in bases):
                idx.formatter_classes.add(cname)
            if any(b in pydantic_classes for b in bases):
                pydantic_classes.add(cname)
            body = node.child_by_field_name("body")
            if body is not None:
                cols = sa_mixin_cols.setdefault(cname, set())
                for cnode in walk(body):
                    if cnode.type == "assignment":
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

    # Transitive closures for formatters and Pydantic models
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

    django_candidates: dict[str, tuple[str, Node, bytes, list[str]]] = {}
    sa_candidates: dict[str, tuple[str, Node, bytes, list[str]]] = {}
    for rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body_text = node_text(cls_node.child_by_field_name("body"), src)
        is_sa = (
            any(b in _SA_BASE_HINTS for b in bases)
            or "__tablename__" in body_text
            or "Column(" in body_text
            or "mapped_column(" in body_text
        )
        is_dj = any(b in _DJANGO_BASE_HINTS for b in bases) or "models.Model" in node_text(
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
        app_label = meta_app or _infer_django_app_label(rel_path, app_dirs)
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
                lname = node_text(left, src)
                if lname == "__tablename__":
                    explicit_tbl = strip_quotes(node_text(right, src))
                elif lname == "__table_args__":
                    explicit_schema = _parse_sa_table_args_schema(right, src)
                elif right.type == "call":
                    fn_short = node_text(right.child_by_field_name("function"), src).split(".")[-1]
                    rtxt = node_text(right, src)
                    if fn_short in ("Column", "mapped_column"):
                        if "primary_key=True" in rtxt:
                            pk_col = lname
                        m_fk = re.search(r'ForeignKey\(\s*["\']([^"\']+)["\']', rtxt)
                        if m_fk:
                            fk_cols[m_fk.group(1).split(".")[0]] = lname
                    elif fn_short == "relationship":
                        rpos, _ = call_args(right)
                        if rpos:
                            target = strip_quotes(node_text(rpos[0], src)).split(".")[-1]
                            if target:
                                rels[lname] = target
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

    _index_functions(trees, idx)
    _index_extra_metadata(trees, raw_classes, idx)

    # Populate class_model_bindings for `class Foo(Base): model = SomeModel`
    for _rel_path, cls_node, src, bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type != "expression_statement" or not stmt.named_children:
                continue
            expr = stmt.named_children[0]
            if expr.type != "assignment":
                continue
            if node_text(expr.child_by_field_name("left"), src) == "model":
                m_short = node_text(expr.child_by_field_name("right"), src).split(".")[-1].strip()
                if m_short in idx.django_models and not idx.django_models[m_short].abstract:
                    idx.class_model_bindings.setdefault(cname, []).append(m_short)
                    for b in bases:
                        idx.class_model_bindings.setdefault(b, []).append(m_short)

    # Mark module-level assignments calling discovered env wrappers as config_names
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
