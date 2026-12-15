"""Data models, specs, and shared AST helpers for Pass 1 Python repository indexing."""

from __future__ import annotations

from dataclasses import dataclass, field

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import ImportMap, node_text, strip_quotes


@dataclass
class DjangoModelInfo:
    name: str
    app_label: str
    table: str
    abstract: bool = False
    pk_column: str = "id"
    fields: set[str] = field(default_factory=lambda: set[str]())
    fk_columns: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    fk_targets: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    m2m_targets: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    custom_managers: set[str] = field(default_factory=lambda: set[str]())
    bases: list[str] = field(default_factory=lambda: list[str]())


@dataclass
class SqlAlchemyModelInfo:
    name: str
    table: str
    pk_column: str = "id"
    columns: set[str] = field(default_factory=lambda: set[str]())
    relationships: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    fk_columns: dict[str, str] = field(default_factory=lambda: dict[str, str]())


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

    django_models: dict[str, DjangoModelInfo] = field(
        default_factory=lambda: dict[str, DjangoModelInfo]()
    )
    sa_models: dict[str, SqlAlchemyModelInfo] = field(
        default_factory=lambda: dict[str, SqlAlchemyModelInfo]()
    )
    reverse_relations: dict[tuple[str, str], str] = field(
        default_factory=lambda: dict[tuple[str, str], str]()
    )
    queryset_models: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    django_write_methods: dict[str, set[str]] = field(default_factory=lambda: dict[str, set[str]]())
    config_names: set[str] = field(default_factory=lambda: set[str]())
    env_wrappers: dict[str, EnvWrapperSpec] = field(
        default_factory=lambda: dict[str, EnvWrapperSpec]()
    )
    http_client_symbols: set[str] = field(default_factory=lambda: set[str]())
    sdk_factories: dict[str, SdkFactorySpec] = field(
        default_factory=lambda: dict[str, SdkFactorySpec]()
    )
    dispatch_wrappers: dict[str, DispatchWrapperSpec] = field(
        default_factory=lambda: dict[str, DispatchWrapperSpec]()
    )
    dispatch_wrapper_names: set[str] = field(default_factory=lambda: set[str]())
    http_wrappers: dict[str, HttpWrapperSpec] = field(
        default_factory=lambda: dict[str, HttpWrapperSpec]()
    )
    class_http_wrappers: dict[tuple[str, str], HttpWrapperSpec] = field(
        default_factory=lambda: dict[tuple[str, str], HttpWrapperSpec]()
    )
    class_http_clients: dict[tuple[str, str], tuple[str, str]] = field(
        default_factory=lambda: dict[tuple[str, str], tuple[str, str]]()
    )
    enum_values: dict[tuple[str, str], str] = field(
        default_factory=lambda: dict[tuple[str, str], str]()
    )
    log_helpers: dict[str, list[LogFieldTemplate]] = field(
        default_factory=lambda: dict[str, list[LogFieldTemplate]]()
    )
    class_extra_fields: dict[str, list[LogFieldTemplate]] = field(
        default_factory=lambda: dict[str, list[LogFieldTemplate]]()
    )
    class_attr_types: dict[tuple[str, str], str] = field(
        default_factory=lambda: dict[tuple[str, str], str]()
    )
    class_string_attrs: dict[tuple[str, str], str] = field(
        default_factory=lambda: dict[tuple[str, str], str]()
    )
    fn_param_sdks: dict[tuple[str, str, str], tuple[str, str]] = field(
        default_factory=lambda: dict[tuple[str, str, str], tuple[str, str]]()
    )
    sql_builders: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    qs_factories: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    class_qs_factories: dict[tuple[str, str], str] = field(
        default_factory=lambda: dict[tuple[str, str], str]()
    )
    class_model_bindings: dict[str, list[str]] = field(
        default_factory=lambda: dict[str, list[str]]()
    )
    formatter_classes: set[str] = field(default_factory=lambda: set[str]())
    module_constants: dict[tuple[str, str], str] = field(
        default_factory=lambda: dict[tuple[str, str], str]()
    )
    global_constants: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    imports_by_file: dict[str, ImportMap] = field(default_factory=lambda: dict[str, ImportMap]())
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


def param_names(fn_node: Node, src: bytes) -> list[str]:
    """Return ordered parameter names of a function_definition node."""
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


def extract_dict_log_templates(
    dict_node: Node, src: bytes, prefix: str = ""
) -> list[LogFieldTemplate]:
    """Extract LogFieldTemplate entries from a dictionary literal AST node."""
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
            out.extend(extract_dict_log_templates(v, src, prefix=full_k))
        elif v.type == "attribute":
            obj_name = node_text(v.child_by_field_name("object"), src).split(".")[-1]
            attr_name = node_text(v.child_by_field_name("attribute"), src)
            out.append(LogFieldTemplate(name=full_k, obj_hint=obj_name, attr_name=attr_name))
        else:
            out.append(LogFieldTemplate(name=full_k, obj_hint="", attr_name=""))
    return out
