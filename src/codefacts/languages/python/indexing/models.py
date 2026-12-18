"""Data models and cross-file symbol resolution for the Python index."""

from collections import ChainMap, deque
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, field

from tree_sitter import Node

from codefacts.languages.python.ast_utils import ImportMap

_MAX_IMPORT_DEPTH = 3
_MAX_MRO_NODES = 24


@dataclass(slots=True)
class DjangoModelInfo:
    name: str
    app_label: str
    table: str
    rel_path: str = ""
    abstract: bool = False
    pk_column: str = "id"
    fields: set[str] = field(default_factory=set)
    fk_columns: dict[str, str] = field(default_factory=dict)
    fk_targets: dict[str, str] = field(default_factory=dict)
    m2m_targets: dict[str, str] = field(default_factory=dict)
    fk_target_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    m2m_target_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    custom_managers: set[str] = field(default_factory=set)
    manager_classes: set[str] = field(default_factory=set)


@dataclass(slots=True)
class SqlAlchemyModelInfo:
    name: str
    table: str
    rel_path: str = ""
    pk_column: str = "id"
    columns: set[str] = field(default_factory=set)
    relationships: dict[str, str] = field(default_factory=dict)
    relationship_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    fk_columns: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RawClass:
    rel_path: str
    node: Node
    src: bytes
    bases: list[str]


@dataclass(frozen=True, slots=True)
class HttpWrapperSpec:
    method: str = ""
    method_param_idx: int | None = None
    url_param_idx: int = 0
    base_config: str = ""
    method_param_name: str = ""
    url_param_name: str = ""
    base_prefix: str = ""

    def url_arg(self, pos_args: list[Node], kw_args: dict[str, Node]) -> Node | None:
        if self.url_param_idx < len(pos_args):
            return pos_args[self.url_param_idx]
        if self.url_param_name and self.url_param_name in kw_args:
            return kw_args[self.url_param_name]
        return kw_args.get("url")

    def method_arg(self, pos_args: list[Node], kw_args: dict[str, Node]) -> Node | None:
        if self.method_param_idx is not None and self.method_param_idx < len(pos_args):
            return pos_args[self.method_param_idx]
        if self.method_param_name and self.method_param_name in kw_args:
            return kw_args[self.method_param_name]
        return kw_args.get("method")


@dataclass(frozen=True, slots=True)
class EnvWrapperSpec:
    var_param_idx: int
    var_param_name: str
    default_param_idx: int | None = None
    default_param_name: str | None = None
    default_value: str = ""
    has_default_value: bool = False
    required_when_omitted: bool = True


@dataclass(frozen=True, slots=True)
class SdkFactorySpec:
    sdk_name: str
    service_hint: str = ""
    service_param_idx: int | None = None


@dataclass(frozen=True, slots=True)
class DispatchWrapperSpec:
    obj_param_idx: int
    method_param_idx: int
    terminal_method: str = ""


@dataclass(frozen=True, slots=True)
class LogFieldTemplate:
    name: str
    obj_hint: str
    attr_name: str


def is_django_manager_attr(model: DjangoModelInfo | None, attr: str) -> bool:
    """Return True if attr is a built-in or custom Django model manager."""
    return attr in ("objects", "_default_manager") or (
        model is not None and attr in model.custom_managers
    )


def _snake_to_model(var_name: str, models: Mapping[str, object]) -> str | None:
    parts = var_name.strip("_").split("_")
    cand = "".join(p.capitalize() for p in parts if p)
    if cand in models:
        return cand
    low = var_name.replace("_", "").lower()
    for model_name in models:
        if model_name.lower() == low:
            return model_name
    return None


def guess_model_by_var_name[M](
    var_name: str,
    scoped_models: Mapping[str, M],
    models_by_name: Mapping[str, Sequence[M]],
    *,
    allow_global_fallback: bool = True,
) -> M | None:
    """Guess an ORM model from a variable name, preferring scoped models."""
    if scoped_models:
        guessed = _snake_to_model(var_name, scoped_models)
        if guessed:
            return scoped_models[guessed]
    if not allow_global_fallback:
        return None
    unique_models = {name: cands[0] for name, cands in models_by_name.items() if len(cands) == 1}
    guessed = _snake_to_model(var_name, unique_models)
    return unique_models[guessed] if guessed else None


def _longest_common_prefix_len(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    count = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        count += 1
    return count


@dataclass(slots=True)
class OrmIndex:
    django_models_by_file: dict[tuple[str, str], DjangoModelInfo] = field(default_factory=dict)
    django_models_by_name: dict[str, list[DjangoModelInfo]] = field(default_factory=dict)
    sa_models_by_file: dict[tuple[str, str], SqlAlchemyModelInfo] = field(default_factory=dict)
    sa_models_by_name: dict[str, list[SqlAlchemyModelInfo]] = field(default_factory=dict)
    sa_base_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    reverse_relation_keys: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    queryset_models_by_file: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    django_write_methods_by_file: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    sql_builders_by_file: dict[tuple[str, str], str] = field(default_factory=dict)
    qs_factories_by_file: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    class_qs_factories_by_file: dict[tuple[str, str, str], tuple[str, str]] = field(
        default_factory=dict
    )
    class_model_bindings_by_file: dict[tuple[str, str], list[tuple[str, str]]] = field(
        default_factory=dict
    )
    sa_default_schema: str = ""


@dataclass(slots=True)
class ConfigIndex:
    vars_by_file: dict[str, set[str]] = field(default_factory=dict)
    classes_by_file: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    var_classes_by_file: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    django_settings_vars: set[str] = field(default_factory=set)
    pydantic_settings_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    pydantic_env_prefixes_by_file: dict[tuple[str, str], str] = field(default_factory=dict)
    env_wrappers_by_file: dict[tuple[str, str], EnvWrapperSpec] = field(default_factory=dict)
    starlette_vars_by_file: dict[str, set[str]] = field(default_factory=dict)
    environs_vars_by_file: dict[str, set[str]] = field(default_factory=dict)


@dataclass(slots=True)
class OutboundIndex:
    http_client_symbols_by_file: dict[str, set[str]] = field(default_factory=dict)
    sdk_factories_by_file: dict[tuple[str, str], SdkFactorySpec] = field(default_factory=dict)
    dispatch_wrappers_by_file: dict[tuple[str, str], DispatchWrapperSpec] = field(
        default_factory=dict
    )
    http_wrappers_by_file: dict[tuple[str, str], HttpWrapperSpec] = field(default_factory=dict)
    class_http_wrappers_by_file: dict[tuple[str, str, str], HttpWrapperSpec] = field(
        default_factory=dict
    )
    class_http_clients_by_file: dict[tuple[str, str, str], tuple[str, str]] = field(
        default_factory=dict
    )
    class_sdk_clients_by_file: dict[tuple[str, str, str], tuple[str, str]] = field(
        default_factory=dict
    )
    class_grpc_stubs_by_file: dict[tuple[str, str, str], tuple[str, str]] = field(
        default_factory=dict
    )
    fn_param_sdks: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    called_http_wrappers: set[tuple[str, str]] = field(default_factory=set)
    called_class_http_wrappers: set[tuple[str, str, str]] = field(default_factory=set)


@dataclass(slots=True)
class LogIndex:
    helpers_by_file: dict[tuple[str, str], list[LogFieldTemplate]] = field(default_factory=dict)
    class_extra_fields_by_file: dict[tuple[str, str], list[LogFieldTemplate]] = field(
        default_factory=dict
    )
    formatter_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    logger_vars_by_file: dict[str, set[str]] = field(default_factory=dict)
    logger_factories_by_file: set[tuple[str, str]] = field(default_factory=set)


@dataclass
class RepoIndex:
    # File <-> module mapping & cross-cutting symbol/class registry
    module_to_files: dict[str, list[str]] = field(default_factory=dict)
    defined_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    defined_functions_by_file: dict[str, set[str]] = field(default_factory=dict)
    class_bases_by_file: dict[tuple[str, str], list[tuple[str, str]]] = field(default_factory=dict)
    class_attr_types_by_file: dict[tuple[str, str, str], str] = field(default_factory=dict)
    class_string_attrs_by_file: dict[tuple[str, str, str], str] = field(default_factory=dict)
    enum_values_by_file: dict[tuple[str, str, str], str] = field(default_factory=dict)
    constants_by_file: dict[str, dict[str, str]] = field(default_factory=dict)
    imports_by_file: dict[str, ImportMap] = field(default_factory=dict)

    orm: OrmIndex = field(default_factory=OrmIndex)
    config: ConfigIndex = field(default_factory=ConfigIndex)
    outbound: OutboundIndex = field(default_factory=OutboundIndex)
    logs: LogIndex = field(default_factory=LogIndex)

    def __post_init__(self) -> None:
        self._module_file_cache: dict[tuple[str, str], str | None] = {}
        self._scoped_dj_cache: dict[str, dict[str, DjangoModelInfo]] = {}
        self._scoped_sa_cache: dict[str, dict[str, SqlAlchemyModelInfo]] = {}
        self._pass1_frozen: bool = False
        self._consts_cache: dict[str, ChainMap[str, str]] = {}
        self._config_scope_cache: dict[str, tuple[set[str], dict[str, set[str]]]] = {}

    def freeze_pass1_caches(self) -> None:
        self._pass1_frozen = True
        self._consts_cache.clear()
        self._config_scope_cache.clear()

    def resolve_module_file(self, from_rel: str, mod_name: str) -> str | None:
        if not mod_name:
            return None
        cache_key = (from_rel, mod_name)
        if cache_key in self._module_file_cache:
            return self._module_file_cache[cache_key]
        cands = self.module_to_files.get(mod_name)
        if not cands:
            # Resolve sibling/subproject imports when a repo contains multiple Python roots
            dir_parts = from_rel.split("/")[:-1]
            for i in range(len(dir_parts), 0, -1):
                prefixed = ".".join((*dir_parts[:i], mod_name))
                cands = self.module_to_files.get(prefixed)
                if cands:
                    break
        res: str | None
        if not cands:
            res = None
        elif len(cands) == 1:
            res = cands[0]
        else:
            from_parts = tuple(from_rel.split("/"))
            res = max(
                sorted(cands),
                key=lambda p: _longest_common_prefix_len(from_parts, tuple(p.split("/"))),
            )
        self._module_file_cache[cache_key] = res
        return res

    def _is_local_symbol(self, rel_path: str, ident: str) -> bool:
        return (
            ident in self.defined_classes_by_file.get(rel_path, ())
            or ident in self.defined_functions_by_file.get(rel_path, ())
            or ident in self.constants_by_file.get(rel_path, ())
            or ident in self.config.vars_by_file.get(rel_path, ())
        )

    def _matches_in_file(
        self, rel_path: str, ident: str, predicate: Callable[[str, str], bool] | None
    ) -> bool:
        if predicate is not None:
            return predicate(rel_path, ident)
        return self._is_local_symbol(rel_path, ident)

    def resolve_symbol_target(
        self,
        from_rel: str,
        ident: str,
        imap: ImportMap | None = None,
        *,
        predicate: Callable[[str, str], bool] | None = None,
    ) -> tuple[str, str] | None:
        """Resolve an identifier in from_rel to (defining_file, symbol_name) following imports."""
        if not ident:
            return None
        if self._matches_in_file(from_rel, ident, predicate):
            return (from_rel, ident)

        cur_imap = imap or self.imports_by_file.get(from_rel)
        if cur_imap is None:
            return None

        if ident in cur_imap.symbols:
            mod, orig = cur_imap.symbols[ident]
            target = self._follow_import(from_rel, mod, orig, predicate=predicate)
            if target is not None:
                return target

        for star_mod in cur_imap.star_modules:
            star_file = self.resolve_module_file(from_rel, star_mod)
            if star_file is not None and self._matches_in_file(star_file, ident, predicate):
                return (star_file, ident)
        return None

    def _follow_import(
        self,
        from_rel: str,
        mod: str,
        orig: str,
        *,
        predicate: Callable[[str, str], bool] | None = None,
        depth: int = 0,
        visited: set[tuple[str, str]] | None = None,
    ) -> tuple[str, str] | None:
        if depth > _MAX_IMPORT_DEPTH or not mod or not orig:
            return None
        seen = visited if visited is not None else set()
        target_file = self.resolve_module_file(from_rel, mod)
        if target_file is None:
            return None
        key = (target_file, orig)
        if key in seen:
            return None
        seen.add(key)

        if predicate is not None and predicate(target_file, orig):
            return key
        if self._is_local_symbol(target_file, orig):
            return key if predicate is None else None

        target_imap = self.imports_by_file.get(target_file)
        if target_imap is not None:
            if orig in target_imap.symbols:
                re_mod, re_orig = target_imap.symbols[orig]
                res = self._follow_import(
                    target_file,
                    re_mod,
                    re_orig,
                    predicate=predicate,
                    depth=depth + 1,
                    visited=seen,
                )
                if res is not None:
                    return res
            for star_mod in target_imap.star_modules:
                res = self._follow_import(
                    target_file,
                    star_mod,
                    orig,
                    predicate=predicate,
                    depth=depth + 1,
                    visited=seen,
                )
                if res is not None:
                    return res
        return None

    def resolve_dotted_target(
        self,
        from_rel: str,
        ref_text: str,
        imap: ImportMap | None = None,
        *,
        predicate: Callable[[str, str], bool] | None = None,
    ) -> tuple[str, str] | None:
        """Resolve sym or mod.sym in from_rel to (defining_file, symbol_name)."""
        if "." not in ref_text:
            return self.resolve_symbol_target(from_rel, ref_text, imap, predicate=predicate)
        base, attr = ref_text.rsplit(".", 1)
        cur_imap = imap or self.imports_by_file.get(from_rel)
        if cur_imap is None:
            return None
        mod_path = ""
        if base in cur_imap.module_aliases:
            mod_path = cur_imap.module_aliases[base]
        elif base in cur_imap.all_modules:
            mod_path = base
        elif base in cur_imap.symbols:
            sym_mod, sym_orig = cur_imap.symbols[base]
            mod_path = f"{sym_mod}.{sym_orig}" if sym_mod else sym_orig
        if mod_path:
            res = self._follow_import(from_rel, mod_path, attr, predicate=predicate)
            if res is not None:
                return res
        return None

    def resolve_in_keys(
        self,
        from_rel: str,
        ref_text: str,
        keys: Container[tuple[str, str]],
        imap: ImportMap | None = None,
    ) -> tuple[str, str] | None:
        """Resolve a symbol reference to a (rel_path, symbol) key in keys."""
        return self.resolve_dotted_target(
            from_rel,
            ref_text,
            imap,
            predicate=lambda f, s: (f, s) in keys,
        )

    def resolve_from_map[T](
        self,
        from_rel: str,
        ref_text: str,
        by_file: dict[tuple[str, str], T],
        imap: ImportMap | None = None,
    ) -> tuple[tuple[str, str], T] | None:
        """Resolve a symbol reference to its entry in a (rel_path, symbol) -> value dict."""
        target = self.resolve_in_keys(from_rel, ref_text, by_file, imap)
        if target is not None:
            return target, by_file[target]
        return None

    def resolve_class_target(
        self,
        from_rel: str,
        ref_text: str,
        imap: ImportMap | None = None,
        *,
        dotted: bool = False,
    ) -> tuple[str, str] | None:
        """Resolve a class name (or dotted ref) against defined_classes_by_file."""
        resolver = self.resolve_dotted_target if dotted else self.resolve_symbol_target
        return resolver(
            from_rel,
            ref_text,
            imap,
            predicate=lambda f, s: s in self.defined_classes_by_file.get(f, ()),
        )

    def iter_class_mro(self, rel_path: str, class_name: str) -> list[tuple[str, str]]:
        """Return (rel_path, class_name) and its base classes in BFS order (bounded)."""
        if not class_name:
            return []
        result: list[tuple[str, str]] = []
        queue: deque[tuple[str, str]] = deque([(rel_path, class_name)])
        seen: set[tuple[str, str]] = set()
        # Bound BFS traversal for cyclic or deep class hierarchies.
        while queue and len(seen) < _MAX_MRO_NODES:
            cur = queue.popleft()
            if cur in seen:
                continue
            seen.add(cur)
            result.append(cur)
            for base_key in self.class_bases_by_file.get(cur, ()):
                if base_key not in seen:
                    queue.append(base_key)
        return result

    def resolve_class_member[T](
        self,
        rel_path: str,
        class_name: str,
        member: str,
        by_file: dict[tuple[str, str, str], T],
    ) -> T | None:
        """Resolve (rel_path, class_name, member) walking inherited base classes."""
        for cls_rel, cls_n in self.iter_class_mro(rel_path, class_name):
            key = (cls_rel, cls_n, member)
            if key in by_file:
                return by_file[key]
        return None

    def _is_shadowed_locally(self, from_rel: str, name: str, imap: ImportMap | None) -> bool:
        if name in self.defined_classes_by_file.get(from_rel, ()):
            return True
        cur_imap = imap or self.imports_by_file.get(from_rel)
        return cur_imap is not None and name in cur_imap.symbols

    def _resolve_model[M](
        self,
        ref_text: str,
        from_rel: str,
        by_file: dict[tuple[str, str], M],
        by_name: dict[str, list[M]],
        imap: ImportMap | None,
        allow_unique_fallback: bool,
    ) -> M | None:
        hit = self.resolve_from_map(from_rel, ref_text, by_file, imap)
        if hit is not None:
            return hit[1]
        short = ref_text.split(".")[-1]
        if (
            allow_unique_fallback
            and "." not in ref_text
            and not self._is_shadowed_locally(from_rel, short, imap)
        ):
            cands = by_name.get(short, [])
            if len(cands) == 1:
                return cands[0]
        return None

    def resolve_django_model(
        self,
        ref_text: str,
        from_rel: str,
        imap: ImportMap | None = None,
        *,
        allow_unique_fallback: bool = True,
    ) -> DjangoModelInfo | None:
        """Resolve a Django model reference using imports first, then safe unambiguous fallback."""
        return self._resolve_model(
            ref_text,
            from_rel,
            self.orm.django_models_by_file,
            self.orm.django_models_by_name,
            imap,
            allow_unique_fallback,
        )

    def resolve_sa_model(
        self,
        ref_text: str,
        from_rel: str,
        imap: ImportMap | None = None,
        *,
        allow_unique_fallback: bool = True,
    ) -> SqlAlchemyModelInfo | None:
        """Resolve a SQLAlchemy model reference using imports first, then safe fallback."""
        return self._resolve_model(
            ref_text,
            from_rel,
            self.orm.sa_models_by_file,
            self.orm.sa_models_by_name,
            imap,
            allow_unique_fallback,
        )

    def find_django_model_by_app(self, app_label: str, model_name: str) -> DjangoModelInfo | None:
        """Find a Django model by exact (app_label, model_name)."""
        for cand in self.orm.django_models_by_name.get(model_name, ()):
            if cand.app_label == app_label:
                return cand
        return None

    def guess_django_model(
        self,
        var_name: str,
        rel_path: str,
        imap: ImportMap | None = None,
        *,
        allow_global_fallback: bool = True,
    ) -> DjangoModelInfo | None:
        if not self.orm.django_models_by_file:
            return None
        return guess_model_by_var_name(
            var_name,
            self.get_scoped_django_models(rel_path, imap),
            self.orm.django_models_by_name,
            allow_global_fallback=allow_global_fallback,
        )

    def guess_sa_model(
        self, var_name: str, rel_path: str, imap: ImportMap | None = None
    ) -> SqlAlchemyModelInfo | None:
        if not self.orm.sa_models_by_file:
            return None
        return guess_model_by_var_name(
            var_name, self.get_scoped_sa_models(rel_path, imap), self.orm.sa_models_by_name
        )

    def resolve_django_relation_target(
        self, model: DjangoModelInfo, rel_name: str
    ) -> DjangoModelInfo | None:
        """Follow a FK, M2M, or reverse relation from a DjangoModelInfo."""
        key = model.fk_target_keys.get(rel_name) or model.m2m_target_keys.get(rel_name)
        if key is None and model.rel_path:
            key = self.orm.reverse_relation_keys.get((model.rel_path, model.name, rel_name))
        if key is not None and key in self.orm.django_models_by_file:
            return self.orm.django_models_by_file[key]
        # Fallback for unresolved string relation targets when model name is unique in repo
        target_name = model.fk_targets.get(rel_name) or model.m2m_targets.get(rel_name)
        if target_name:
            cands = self.orm.django_models_by_name.get(target_name, [])
            if len(cands) == 1:
                return cands[0]
        return None

    def resolve_consts_for_file(self, rel_path: str, imap: ImportMap) -> ChainMap[str, str]:
        use_cache = self._pass1_frozen and imap is self.imports_by_file.get(rel_path)
        if use_cache and rel_path in self._consts_cache:
            return self._consts_cache[rel_path]
        local = self.constants_by_file.get(rel_path, {})
        imported: dict[str, str] = {}
        if self.constants_by_file:
            for local_name, (mod, orig) in imap.symbols.items():
                target = self._follow_import(
                    rel_path,
                    mod,
                    orig,
                    predicate=lambda f, s: s in self.constants_by_file.get(f, {}),
                )
                if target is not None:
                    val = self.constants_by_file.get(target[0], {}).get(target[1])
                    if val is not None:
                        imported[local_name] = val
            for star_mod in imap.star_modules:
                star_file = self.resolve_module_file(rel_path, star_mod)
                if star_file is not None:
                    for k, v in self.constants_by_file.get(star_file, {}).items():
                        imported.setdefault(k, v)
        res = ChainMap(dict(local), imported)
        if use_cache:
            self._consts_cache[rel_path] = res
        return res

    def _get_scoped_models[M: (DjangoModelInfo, SqlAlchemyModelInfo)](
        self,
        rel_path: str,
        by_file: dict[tuple[str, str], M],
        by_name: dict[str, list[M]],
        cache: dict[str, dict[str, M]],
        imap: ImportMap | None,
    ) -> dict[str, M]:
        use_cache = self._pass1_frozen and (
            imap is None or imap is self.imports_by_file.get(rel_path)
        )
        if use_cache and rel_path in cache:
            return cache[rel_path]
        scoped: dict[str, M] = {}
        for class_name in self.defined_classes_by_file.get(rel_path, ()):
            model = by_file.get((rel_path, class_name))
            if model is not None:
                scoped[class_name] = model
        cur_imap = imap or self.imports_by_file.get(rel_path)
        if cur_imap is not None:
            for local_name in cur_imap.symbols:
                model = self._resolve_model(local_name, rel_path, by_file, by_name, cur_imap, False)
                if model is not None:
                    scoped[model.name] = model
        if use_cache:
            cache[rel_path] = scoped
        return scoped

    def get_scoped_django_models(
        self, rel_path: str, imap: ImportMap | None = None
    ) -> dict[str, DjangoModelInfo]:
        return self._get_scoped_models(
            rel_path,
            self.orm.django_models_by_file,
            self.orm.django_models_by_name,
            self._scoped_dj_cache,
            imap,
        )

    def get_scoped_sa_models(
        self, rel_path: str, imap: ImportMap | None = None
    ) -> dict[str, SqlAlchemyModelInfo]:
        return self._get_scoped_models(
            rel_path,
            self.orm.sa_models_by_file,
            self.orm.sa_models_by_name,
            self._scoped_sa_cache,
            imap,
        )

    def resolve_config_scope(
        self, rel_path: str, imap: ImportMap, local_config_names: set[str]
    ) -> tuple[set[str], dict[str, set[str]]]:
        use_cache = self._pass1_frozen and imap is self.imports_by_file.get(rel_path)
        if use_cache and rel_path in self._config_scope_cache:
            base_names, base_objects = self._config_scope_cache[rel_path]
            return base_names | local_config_names, {k: set(v) for k, v in base_objects.items()}

        names: set[str] = set(self.config.vars_by_file.get(rel_path, ()))
        objects: dict[str, set[str]] = {}

        # Local var = SettingsClass() instances in this file
        for (f_rel, var_name), cls_key in self.config.var_classes_by_file.items():
            if f_rel == rel_path and cls_key in self.config.classes_by_file:
                objects[var_name] = set(self.config.classes_by_file[cls_key])

        has_var_or_cls = bool(self.config.var_classes_by_file or self.config.classes_by_file)
        for local_name, (mod, orig) in imap.symbols.items():
            if mod == "django.conf" and orig == "settings":
                objects[local_name] = set(self.config.django_settings_vars)
                continue
            if self.config.vars_by_file:
                target_cfg = self._follow_import(
                    rel_path,
                    mod,
                    orig,
                    predicate=lambda f, s: s in self.config.vars_by_file.get(f, ()),
                )
                if target_cfg is not None:
                    names.add(local_name)
                    continue
                mod_cand = f"{mod}.{orig}" if mod else orig
                mod_file = self.resolve_module_file(rel_path, mod_cand)
                if mod_file is not None:
                    file_vars = self.config.vars_by_file.get(mod_file, ())
                    if file_vars:
                        objects[local_name] = set(file_vars)
                    continue
            if has_var_or_cls:
                sym_target = self._follow_import(
                    rel_path,
                    mod,
                    orig,
                    predicate=lambda f, s: (
                        (f, s) in self.config.var_classes_by_file
                        or (f, s) in self.config.classes_by_file
                    ),
                )
                if sym_target is not None:
                    found_cls = self.config.var_classes_by_file.get(sym_target)
                    if found_cls is not None and found_cls in self.config.classes_by_file:
                        objects[local_name] = set(self.config.classes_by_file[found_cls])
                    elif sym_target in self.config.classes_by_file:
                        objects[local_name] = set(self.config.classes_by_file[sym_target])

        if self.config.vars_by_file:
            for alias, mod in imap.module_aliases.items():
                mod_file = self.resolve_module_file(rel_path, mod)
                if mod_file is not None and self.config.vars_by_file.get(mod_file):
                    objects[alias] = set(self.config.vars_by_file[mod_file])

            for star_mod in imap.star_modules:
                star_file = self.resolve_module_file(rel_path, star_mod)
                if star_file is not None:
                    names.update(self.config.vars_by_file.get(star_file, ()))

        if use_cache:
            self._config_scope_cache[rel_path] = (
                set(names),
                {k: set(v) for k, v in objects.items()},
            )
        return names | local_config_names, objects

    def resolve_imported_config_clients(
        self, rel_path: str, imap: ImportMap
    ) -> tuple[set[str], set[str]]:
        """Resolve imported Starlette/decouple and environs client instances."""
        starlette: set[str] = set()
        environs: set[str] = set()
        if not self.config.starlette_vars_by_file and not self.config.environs_vars_by_file:
            return starlette, environs
        for local_name, (mod, orig) in imap.symbols.items():
            target_s = self._follow_import(
                rel_path,
                mod,
                orig,
                predicate=lambda f, s: s in self.config.starlette_vars_by_file.get(f, ()),
            )
            if target_s is not None:
                starlette.add(local_name)
            target_e = self._follow_import(
                rel_path,
                mod,
                orig,
                predicate=lambda f, s: s in self.config.environs_vars_by_file.get(f, ()),
            )
            if target_e is not None:
                environs.add(local_name)
        for star_mod in imap.star_modules:
            star_file = self.resolve_module_file(rel_path, star_mod)
            if star_file is not None:
                starlette.update(self.config.starlette_vars_by_file.get(star_file, ()))
                environs.update(self.config.environs_vars_by_file.get(star_file, ()))
        for alias, mod in imap.module_aliases.items():
            mod_file = self.resolve_module_file(rel_path, mod)
            if mod_file is not None:
                for v in self.config.starlette_vars_by_file.get(mod_file, ()):
                    starlette.add(f"{alias}.{v}")
                for v in self.config.environs_vars_by_file.get(mod_file, ()):
                    environs.add(f"{alias}.{v}")
        return starlette, environs

    def resolve_django_write_methods(self, model: DjangoModelInfo) -> set[str]:
        if not model.rel_path:
            return set()
        methods: set[str] = set()
        for cls_key in self.iter_class_mro(model.rel_path, model.name):
            methods.update(self.orm.django_write_methods_by_file.get(cls_key, ()))
        return methods
