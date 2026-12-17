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


_ANALYZER_FACTORIES: list[AnalyzerFactory] = []
_SDK_SPECS: dict[str, SdkSpec] = {}


def register_analyzer(factory: AnalyzerFactory) -> None:
    """Register a LanguageAnalyzer factory if not already registered."""
    if factory not in _ANALYZER_FACTORIES:
        _ANALYZER_FACTORIES.append(factory)


def get_analyzers() -> list[LanguageAnalyzer]:
    """Instantiate all registered LanguageAnalyzers."""
    return [factory() for factory in _ANALYZER_FACTORIES]


def register_sdk_spec(spec: SdkSpec, *, replace: bool = True) -> None:
    """Register an outbound client SDK specification (optionally preserving existing)."""
    if not replace and spec.name in _SDK_SPECS:
        return
    _SDK_SPECS[spec.name] = spec


def unregister_sdk_spec(name: str) -> None:
    """Remove a registered SDK specification if present."""
    _SDK_SPECS.pop(name, None)


def get_sdk_specs() -> dict[str, SdkSpec]:
    """Return a copy of all registered SDK specifications."""
    return dict(_SDK_SPECS)
