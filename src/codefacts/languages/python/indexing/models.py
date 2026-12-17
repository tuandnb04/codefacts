"""Data models and scoped resolution helpers for Pass 1 Python repository indexing."""

from collections import ChainMap
from collections.abc import Callable, Container, Mapping, Sequence
from dataclasses import dataclass, field

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import ImportMap


@dataclass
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


@dataclass
class SqlAlchemyModelInfo:
    name: str
    table: str
    rel_path: str = ""
    pk_column: str = "id"
    columns: set[str] = field(default_factory=set)
    relationships: dict[str, str] = field(default_factory=dict)
    relationship_keys: dict[str, tuple[str, str]] = field(default_factory=dict)
    fk_columns: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HttpWrapperSpec:
    method: str = ""
    method_param_idx: int | None = None
    url_param_idx: int = 0
    base_config: str = ""


@dataclass(frozen=True)
class EnvWrapperSpec:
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
    obj_param_idx: int
    method_param_idx: int


@dataclass(frozen=True)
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
    """Map a snake_case variable name to a matching ORM model name if present."""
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
) -> M | None:
    """Guess an ORM model from a variable name, preferring scoped models."""
    if scoped_models:
        guessed = _snake_to_model(var_name, scoped_models)
        if guessed:
            return scoped_models[guessed]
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


@dataclass
class _RepoCaches:
    tables_key: tuple[str, ...] | None = None
    tables_exact: set[str] = field(default_factory=set)
    tables_by_bare: dict[str, list[str]] = field(default_factory=dict)
    tables_by_norm: dict[str, list[str]] = field(default_factory=dict)
    module_file: dict[tuple[str, str], str | None] = field(default_factory=dict)
    scoped_dj: dict[str, dict[str, DjangoModelInfo]] = field(default_factory=dict)
    scoped_sa: dict[str, dict[str, SqlAlchemyModelInfo]] = field(default_factory=dict)
    consts_frozen: bool = False
    consts: dict[str, ChainMap[str, str]] = field(default_factory=dict)
    config_scope: dict[str, tuple[set[str], dict[str, set[str]]]] = field(default_factory=dict)


@dataclass
class RepoIndex:
    """Repository-wide index built in Pass 1 without executing repo code."""

    # File <-> module mapping & defined class registry
    module_to_files: dict[str, list[str]] = field(default_factory=dict)
    defined_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    defined_functions_by_file: dict[str, set[str]] = field(default_factory=dict)
    class_bases_by_file: dict[tuple[str, str], list[tuple[str, str]]] = field(default_factory=dict)

    # Scoped ORM models and relations
    django_models_by_file: dict[tuple[str, str], DjangoModelInfo] = field(default_factory=dict)
    django_models_by_name: dict[str, list[DjangoModelInfo]] = field(default_factory=dict)
    sa_models_by_file: dict[tuple[str, str], SqlAlchemyModelInfo] = field(default_factory=dict)
    sa_models_by_name: dict[str, list[SqlAlchemyModelInfo]] = field(default_factory=dict)
    sa_base_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    reverse_relation_keys: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    queryset_models_by_file: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    django_write_methods_by_file: dict[tuple[str, str], set[str]] = field(default_factory=dict)

    # Scoped config, wrappers, constants, logs, SDKs
    config_vars_by_file: dict[str, set[str]] = field(default_factory=dict)
    config_classes_by_file: dict[tuple[str, str], set[str]] = field(default_factory=dict)
    config_var_classes_by_file: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    django_settings_vars: set[str] = field(default_factory=set)
    pydantic_settings_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    env_wrappers_by_file: dict[tuple[str, str], EnvWrapperSpec] = field(default_factory=dict)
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
    enum_values_by_file: dict[tuple[str, str, str], str] = field(default_factory=dict)
    log_helpers_by_file: dict[tuple[str, str], list[LogFieldTemplate]] = field(default_factory=dict)
    class_extra_fields_by_file: dict[tuple[str, str], list[LogFieldTemplate]] = field(
        default_factory=dict
    )
    class_attr_types_by_file: dict[tuple[str, str, str], str] = field(default_factory=dict)
    class_string_attrs_by_file: dict[tuple[str, str, str], str] = field(default_factory=dict)
    fn_param_sdks: dict[tuple[str, str, str], tuple[str, str]] = field(default_factory=dict)
    sql_builders_by_file: dict[tuple[str, str], str] = field(default_factory=dict)
    qs_factories_by_file: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    class_qs_factories_by_file: dict[tuple[str, str, str], tuple[str, str]] = field(
        default_factory=dict
    )
    class_model_bindings_by_file: dict[tuple[str, str], list[tuple[str, str]]] = field(
        default_factory=dict
    )
    formatter_classes_by_file: dict[str, set[str]] = field(default_factory=dict)
    logger_vars_by_file: dict[str, set[str]] = field(default_factory=dict)
    logger_factories_by_file: set[tuple[str, str]] = field(default_factory=set)
    constants_by_file: dict[str, dict[str, str]] = field(default_factory=dict)
    imports_by_file: dict[str, ImportMap] = field(default_factory=dict)
    sa_default_schema: str = ""
    _cache: _RepoCaches = field(default_factory=_RepoCaches, init=False, repr=False, compare=False)

    def freeze_pass1_caches(self) -> None:
        """Enable Pass 2 read-only caches once repo indexing is complete."""
        self._cache.consts_frozen = True
        self._cache.consts.clear()
        self._cache.config_scope.clear()

    def _ensure_table_cache(self, tables: list[str]) -> None:
        key = tuple(tables)
        if self._cache.tables_key == key:
            return
        exact: set[str] = set()
        by_bare: dict[str, list[str]] = {}
        by_norm: dict[str, list[str]] = {}
        for tbl in dict.fromkeys(tables):
            exact.add(tbl)
            bare = tbl.split(".")[-1]
            by_bare.setdefault(bare, []).append(tbl)
            by_norm.setdefault(bare.replace("_", ""), []).append(tbl)
        self._cache.tables_key = key
        self._cache.tables_exact = exact
        self._cache.tables_by_bare = by_bare
        self._cache.tables_by_norm = by_norm

    def resolve_table(
        self, raw_table: str, ctx: AnalyzerContext, *, strict_whitelist: bool = True
    ) -> str | None:
        """Resolve a table name against --tables whitelist if provided."""
        if not ctx.tables:
            return raw_table
        self._ensure_table_cache(ctx.tables)
        if raw_table in self._cache.tables_exact:
            return raw_table
        raw_bare = raw_table.rsplit(".", maxsplit=1)[-1]
        matches = self._cache.tables_by_bare.get(raw_bare, [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raw_schema = raw_table.split(".", maxsplit=1)[0] if "." in raw_table else ""
            if raw_schema:
                for m in matches:
                    if m.startswith(raw_schema + "."):
                        return m
            public_match = f"public.{raw_bare}"
            if public_match in self._cache.tables_exact:
                return public_match
            return None if strict_whitelist else raw_table
        raw_norm = raw_bare.replace("_", "")
        norm_matches = self._cache.tables_by_norm.get(raw_norm, [])
        if len(norm_matches) == 1:
            return norm_matches[0]
        return None if strict_whitelist else raw_table

    def resolve_module_file(self, from_rel: str, mod_name: str) -> str | None:
        """Resolve an import module name to the best matching file in the repo."""
        if not mod_name:
            return None
        cache_key = (from_rel, mod_name)
        if cache_key in self._cache.module_file:
            return self._cache.module_file[cache_key]
        cands = self.module_to_files.get(mod_name)
        if not cands:
            # Handle service-root imports like `from logger import ...` inside `src/svc/...`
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
        self._cache.module_file[cache_key] = res
        return res

    def _is_local_symbol(self, rel_path: str, ident: str) -> bool:
        return (
            ident in self.defined_classes_by_file.get(rel_path, ())
            or ident in self.defined_functions_by_file.get(rel_path, ())
            or ident in self.constants_by_file.get(rel_path, ())
            or ident in self.config_vars_by_file.get(rel_path, ())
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
        if depth > 3 or not mod or not orig:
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
        """Resolve `sym` or `mod.sym` in from_rel to (defining_file, symbol_name)."""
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
        """Resolve a symbol reference to a `(rel_path, symbol)` key in `keys`."""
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
        """Resolve a symbol reference to its entry in a `(rel_path, symbol) -> value` dict."""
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
        """Yield `(rel_path, class_name)` and its base classes in BFS order (bounded)."""
        if not class_name:
            return []
        result: list[tuple[str, str]] = []
        queue: list[tuple[str, str]] = [(rel_path, class_name)]
        seen: set[tuple[str, str]] = set()
        while queue and len(seen) < 24:
            cur = queue.pop(0)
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
        """Resolve `(rel_path, class_name, member)` walking inherited base classes."""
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
            self.django_models_by_file,
            self.django_models_by_name,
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
            self.sa_models_by_file,
            self.sa_models_by_name,
            imap,
            allow_unique_fallback,
        )

    def find_django_model_by_app(self, app_label: str, model_name: str) -> DjangoModelInfo | None:
        """Find a Django model by exact `(app_label, model_name)`."""
        for cand in self.django_models_by_name.get(model_name, ()):
            if cand.app_label == app_label:
                return cand
        return None

    def guess_django_model(
        self, var_name: str, rel_path: str, imap: ImportMap | None = None
    ) -> DjangoModelInfo | None:
        if not self.django_models_by_file:
            return None
        return guess_model_by_var_name(
            var_name, self.get_scoped_django_models(rel_path, imap), self.django_models_by_name
        )

    def guess_sa_model(
        self, var_name: str, rel_path: str, imap: ImportMap | None = None
    ) -> SqlAlchemyModelInfo | None:
        if not self.sa_models_by_file:
            return None
        return guess_model_by_var_name(
            var_name, self.get_scoped_sa_models(rel_path, imap), self.sa_models_by_name
        )

    def resolve_django_relation_target(
        self, model: DjangoModelInfo, rel_name: str
    ) -> DjangoModelInfo | None:
        """Follow a FK, M2M, or reverse relation from a DjangoModelInfo."""
        key = model.fk_target_keys.get(rel_name) or model.m2m_target_keys.get(rel_name)
        if key is None and model.rel_path:
            key = self.reverse_relation_keys.get((model.rel_path, model.name, rel_name))
        if key is not None and key in self.django_models_by_file:
            return self.django_models_by_file[key]
        # Fallback for unresolved string relation targets when model name is unique in repo
        target_name = model.fk_targets.get(rel_name) or model.m2m_targets.get(rel_name)
        if target_name:
            cands = self.django_models_by_name.get(target_name, [])
            if len(cands) == 1:
                return cands[0]
        return None

    def resolve_consts_for_file(self, rel_path: str, imap: ImportMap) -> ChainMap[str, str]:
        """Build scoped string constants (local module + explicitly imported constants)."""
        if self._cache.consts_frozen and rel_path in self._cache.consts:
            return self._cache.consts[rel_path]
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
        if self._cache.consts_frozen:
            self._cache.consts[rel_path] = res
        return res

    def _get_scoped_models[M: (DjangoModelInfo, SqlAlchemyModelInfo)](
        self,
        rel_path: str,
        by_file: dict[tuple[str, str], M],
        by_name: dict[str, list[M]],
        cache: dict[str, dict[str, M]],
        imap: ImportMap | None,
    ) -> dict[str, M]:
        if rel_path in cache:
            return cache[rel_path]
        scoped: dict[str, M] = {}
        for cname in self.defined_classes_by_file.get(rel_path, ()):
            model = by_file.get((rel_path, cname))
            if model is not None:
                scoped[cname] = model
        cur_imap = imap or self.imports_by_file.get(rel_path)
        if cur_imap is not None:
            for local_name in cur_imap.symbols:
                model = self._resolve_model(local_name, rel_path, by_file, by_name, cur_imap, False)
                if model is not None:
                    scoped[model.name] = model
        cache[rel_path] = scoped
        return scoped

    def get_scoped_django_models(
        self, rel_path: str, imap: ImportMap | None = None
    ) -> dict[str, DjangoModelInfo]:
        """Return Django models defined in or explicitly imported into rel_path (cached)."""
        return self._get_scoped_models(
            rel_path,
            self.django_models_by_file,
            self.django_models_by_name,
            self._cache.scoped_dj,
            imap,
        )

    def get_scoped_sa_models(
        self, rel_path: str, imap: ImportMap | None = None
    ) -> dict[str, SqlAlchemyModelInfo]:
        """Return SQLAlchemy models defined in or explicitly imported into rel_path (cached)."""
        return self._get_scoped_models(
            rel_path,
            self.sa_models_by_file,
            self.sa_models_by_name,
            self._cache.scoped_sa,
            imap,
        )

    def resolve_config_scope(
        self, rel_path: str, imap: ImportMap, local_config_names: set[str]
    ) -> tuple[set[str], dict[str, set[str]]]:
        """Return (scoped_config_names, scoped_config_objects) visible in rel_path."""
        if self._cache.consts_frozen and rel_path in self._cache.config_scope:
            base_names, base_objects = self._cache.config_scope[rel_path]
            return base_names | local_config_names, {k: set(v) for k, v in base_objects.items()}

        names: set[str] = set(self.config_vars_by_file.get(rel_path, ()))
        objects: dict[str, set[str]] = {}

        # Local `var = SettingsClass()` instances in this file
        for (f_rel, var_name), cls_key in self.config_var_classes_by_file.items():
            if f_rel == rel_path and cls_key in self.config_classes_by_file:
                objects[var_name] = set(self.config_classes_by_file[cls_key])

        has_var_or_cls = bool(self.config_var_classes_by_file or self.config_classes_by_file)
        for local_name, (mod, orig) in imap.symbols.items():
            if mod == "django.conf" and orig == "settings":
                objects[local_name] = set(self.django_settings_vars)
                continue
            if self.config_vars_by_file:
                target_cfg = self._follow_import(
                    rel_path,
                    mod,
                    orig,
                    predicate=lambda f, s: s in self.config_vars_by_file.get(f, ()),
                )
                if target_cfg is not None:
                    names.add(local_name)
                    continue
                mod_cand = f"{mod}.{orig}" if mod else orig
                mod_file = self.resolve_module_file(rel_path, mod_cand)
                if mod_file is not None:
                    file_vars = self.config_vars_by_file.get(mod_file, ())
                    if file_vars:
                        objects[local_name] = set(file_vars)
                    continue
            if has_var_or_cls:
                sym_target = self._follow_import(
                    rel_path,
                    mod,
                    orig,
                    predicate=lambda f, s: (
                        (f, s) in self.config_var_classes_by_file
                        or (f, s) in self.config_classes_by_file
                    ),
                )
                if sym_target is not None:
                    found_cls = self.config_var_classes_by_file.get(sym_target)
                    if found_cls is not None and found_cls in self.config_classes_by_file:
                        objects[local_name] = set(self.config_classes_by_file[found_cls])
                    elif sym_target in self.config_classes_by_file:
                        objects[local_name] = set(self.config_classes_by_file[sym_target])

        if self.config_vars_by_file:
            for alias, mod in imap.module_aliases.items():
                mod_file = self.resolve_module_file(rel_path, mod)
                if mod_file is not None and self.config_vars_by_file.get(mod_file):
                    objects[alias] = set(self.config_vars_by_file[mod_file])

            for star_mod in imap.star_modules:
                star_file = self.resolve_module_file(rel_path, star_mod)
                if star_file is not None:
                    names.update(self.config_vars_by_file.get(star_file, ()))

        if self._cache.consts_frozen:
            self._cache.config_scope[rel_path] = (
                set(names),
                {k: set(v) for k, v in objects.items()},
            )
        return names | local_config_names, objects

    def resolve_django_write_methods(self, model: DjangoModelInfo) -> set[str]:
        if model.rel_path:
            return self.django_write_methods_by_file.get((model.rel_path, model.name), set())
        return set()
