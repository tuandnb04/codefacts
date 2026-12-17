"""Shared call-site and scope-binding context for Python outbound_calls."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self

from codefacts.languages.python.ast_utils import FunctionScope, ImportMap
from codefacts.languages.python.indexing import RepoIndex
from codefacts.registry import SdkSpec
from codefacts.schema import OutboundCall, UnresolvedItem


@dataclass(slots=True)
class ScopeBindings:
    sdk_vars: dict[str, tuple[str, str]] = field(default_factory=dict)
    grpc_channels: dict[str, str] = field(default_factory=dict)
    grpc_stubs: dict[str, tuple[str, str]] = field(default_factory=dict)
    local_http_clients: dict[str, tuple[str, str]] = field(default_factory=dict)
    redis_vars: dict[str, str] = field(default_factory=dict)
    kafka_vars: dict[str, str] = field(default_factory=dict)
    amqp_vars: dict[str, str] = field(default_factory=dict)
    local_config_objects: dict[str, set[str]] = field(default_factory=dict)

    def merge(self, other: Self) -> Self:
        return type(self)(
            sdk_vars={**self.sdk_vars, **other.sdk_vars},
            grpc_channels={**self.grpc_channels, **other.grpc_channels},
            grpc_stubs={**self.grpc_stubs, **other.grpc_stubs},
            local_http_clients={**self.local_http_clients, **other.local_http_clients},
            redis_vars={**self.redis_vars, **other.redis_vars},
            kafka_vars={**self.kafka_vars, **other.kafka_vars},
            amqp_vars={**self.amqp_vars, **other.amqp_vars},
            local_config_objects={**self.local_config_objects, **other.local_config_objects},
        )


@dataclass(slots=True)
class CallSite:
    line: int
    fn: str
    cls_name: str
    scope: FunctionScope
    bindings: ScopeBindings

    @property
    def fn_short(self) -> str:
        return self.fn.split(".")[-1]


@dataclass(slots=True)
class OutboundFileCtx:
    rel_path: str
    src: bytes
    imap: ImportMap
    index: RepoIndex
    specs: dict[str, SdkSpec]
    active_specs: dict[str, SdkSpec]
    consts: Mapping[str, str]
    config_names: set[str]
    config_objects: dict[str, set[str]]
    local_http_symbols: set[str]
    sdk_url_consts: dict[str, tuple[tuple[str, ...], str]]
    calls: list[OutboundCall]
    unresolved: list[UnresolvedItem]

    def add_call(
        self,
        site: CallSite,
        protocol: str,
        method: str,
        base: str,
        path: str,
    ) -> None:
        self.calls.append(
            OutboundCall(
                file=self.rel_path,
                line=site.line,
                function=site.fn,
                protocol=protocol,
                method=method,
                base=base,
                path=path,
            )
        )

    def add_unresolved(self, line: int, reason: str) -> None:
        self.unresolved.append(
            UnresolvedItem(
                file=self.rel_path,
                line=line,
                kind="outbound_call",
                reason=reason,
            )
        )
