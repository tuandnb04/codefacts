"""Extensible registries for language analyzers and outbound client SDK specs."""

from collections.abc import Callable
from dataclasses import dataclass, field

from codefacts.analyzer import LanguageAnalyzer

AnalyzerFactory = Callable[[], LanguageAnalyzer]


@dataclass(frozen=True)
class SdkSpec:
    """Declarative specification for an outbound client SDK."""

    name: str
    imports: tuple[str, ...]
    client_classes: tuple[str, ...] = ()
    factory_funcs: tuple[str, ...] = ()
    module_call_style: bool = False  # e.g. stripe.Customer.create(...)
    chained_resource_style: bool = (
        False  # e.g. gateway.transaction.sale(...) or client.chat.completions.create(...)
    )
    class_suffixes: tuple[str, ...] = ()
    service_arg_idx: int | None = None
    subresource_attrs: frozenset[str] = field(default_factory=frozenset)
    subresource_allow_methods: frozenset[str] = field(default_factory=frozenset)
    dispatch_methods: frozenset[str] = field(default_factory=frozenset)
    terminal_method: str = ""
    infer_untyped_dispatch: bool = False
    url_constants: tuple[tuple[str, str], ...] = ()
    allow_methods: frozenset[str] = field(default_factory=frozenset)
    deny_methods: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {
                "get",
                "keys",
                "items",
                "values",
                "update",
                "pop",
                "copy",
                "append",
                "extend",
                "format",
                "strip",
                "lower",
                "upper",
                "close",
                "__init__",
            }
        )
    )
    language: str = "python"


_ANALYZER_FACTORIES: list[AnalyzerFactory] = []
_SDK_SPECS: dict[tuple[str, str], SdkSpec] = {}


def register_analyzer(factory: AnalyzerFactory) -> None:
    """Register a LanguageAnalyzer factory if not already registered."""
    if factory not in _ANALYZER_FACTORIES:
        _ANALYZER_FACTORIES.append(factory)


def get_analyzers() -> list[LanguageAnalyzer]:
    """Instantiate all registered LanguageAnalyzers."""
    return [factory() for factory in _ANALYZER_FACTORIES]


def register_sdk_spec(spec: SdkSpec, *, replace: bool = True) -> None:
    """Register an outbound client SDK specification (optionally preserving existing)."""
    key = (spec.language, spec.name)
    if not replace and key in _SDK_SPECS:
        return
    _SDK_SPECS[key] = spec


def unregister_sdk_spec(name: str, *, language: str | None = None) -> None:
    """Remove a registered SDK specification if present."""
    if language is not None:
        _SDK_SPECS.pop((language, name), None)
        return
    for key in [k for k in _SDK_SPECS if k[1] == name]:
        _SDK_SPECS.pop(key, None)


def get_sdk_specs(language: str | None = None) -> dict[str, SdkSpec]:
    """Return registered SDK specifications, optionally filtered by language."""
    return {
        spec.name: spec
        for (lang, _), spec in _SDK_SPECS.items()
        if language is None or lang == language
    }
