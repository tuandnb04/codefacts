"""Data models and specifications for Pass 1 Python repository indexing."""

from __future__ import annotations

from dataclasses import dataclass, field

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import ImportMap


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
    class_http_wrappers: dict[tuple[str, str], HttpWrapperSpec] = field(default_factory=dict)
    class_http_clients: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    enum_values: dict[tuple[str, str], str] = field(default_factory=dict)
    log_helpers: dict[str, list[LogFieldTemplate]] = field(default_factory=dict)
    class_extra_fields: dict[str, list[LogFieldTemplate]] = field(default_factory=dict)
    class_attr_types: dict[tuple[str, str], str] = field(default_factory=dict)
    class_string_attrs: dict[tuple[str, str], str] = field(default_factory=dict)
    fn_param_sdks: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    sql_builders: dict[str, str] = field(default_factory=dict)
    qs_factories: dict[str, str] = field(default_factory=dict)
    class_qs_factories: dict[tuple[str, str], str] = field(default_factory=dict)
    class_model_bindings: dict[str, list[str]] = field(default_factory=dict)
    formatter_classes: set[str] = field(default_factory=set)
    module_constants: dict[tuple[str, str], str] = field(default_factory=dict)
    global_constants: dict[str, str] = field(default_factory=dict)
    imports_by_file: dict[str, ImportMap] = field(default_factory=dict)
    sa_default_schema: str = ""
    _tables_cache_key: tuple[str, ...] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _tables_exact: set[str] = field(default_factory=set, init=False, repr=False, compare=False)
    _tables_by_bare: dict[str, list[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _tables_by_norm: dict[str, list[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def _ensure_table_cache(self, tables: list[str]) -> None:
        key = tuple(tables)
        if self._tables_cache_key == key:
            return
        exact: set[str] = set()
        by_bare: dict[str, list[str]] = {}
        by_norm: dict[str, list[str]] = {}
        for tbl in dict.fromkeys(tables):
            exact.add(tbl)
            bare = tbl.split(".")[-1]
            by_bare.setdefault(bare, []).append(tbl)
            by_norm.setdefault(bare.replace("_", ""), []).append(tbl)
        self._tables_cache_key = key
        self._tables_exact = exact
        self._tables_by_bare = by_bare
        self._tables_by_norm = by_norm

    def resolve_table(
        self, raw_table: str, ctx: AnalyzerContext, *, strict_whitelist: bool = True
    ) -> str | None:
        """Resolve a table name against --tables whitelist if provided."""
        if not ctx.tables:
            return raw_table
        self._ensure_table_cache(ctx.tables)
        if raw_table in self._tables_exact:
            return raw_table
        raw_bare = raw_table.rsplit(".", maxsplit=1)[-1]
        matches = self._tables_by_bare.get(raw_bare, [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raw_schema = raw_table.split(".", maxsplit=1)[0] if "." in raw_table else ""
            if raw_schema:
                for m in matches:
                    if m.startswith(raw_schema + "."):
                        return m
            public_match = f"public.{raw_bare}"
            if public_match in self._tables_exact:
                return public_match
            return None if strict_whitelist else raw_table
        raw_norm = raw_bare.replace("_", "")
        norm_matches = self._tables_by_norm.get(raw_norm, [])
        if len(norm_matches) == 1:
            return norm_matches[0]
        return None if strict_whitelist else raw_table
