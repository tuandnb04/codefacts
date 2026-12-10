"""Output JSON schema dataclasses for codefacts."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class DbAccess:
    file: str
    line: int
    function: str
    op: str  # "read" | "write"
    table: str
    filter_columns: list[str] = field(default_factory=list)
    join_columns: list[str] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    found_by: str = "rule"


@dataclass(frozen=True)
class LogField:
    name: str
    # 'from' is a Python keyword; mapped back to "from" in to_dict().
    from_: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "from": self.from_}


@dataclass(frozen=True)
class LogWrite:
    file: str
    line: int
    function: str
    fields: list[LogField] = field(default_factory=list)
    found_by: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "function": self.function,
            "fields": [f.to_dict() for f in self.fields],
            "found_by": self.found_by,
        }


@dataclass(frozen=True)
class LogFormat:
    file: str
    line: int
    format: str


@dataclass(frozen=True)
class ConfigRead:
    file: str
    line: int
    name: str
    variable: str
    required: bool
    default: str = ""
    found_by: str = "rule"


@dataclass(frozen=True)
class OutboundCall:
    file: str
    line: int
    function: str
    protocol: str
    method: str
    base: str
    path: str
    found_by: str = "rule"


@dataclass(frozen=True)
class UnresolvedItem:
    file: str
    line: int
    kind: str
    reason: str


def _sort_key(item: dict[str, Any]) -> tuple[str, int, str]:
    # Sort deterministically by (file, line), then serialized JSON to break ties.
    return (
        str(item.get("file", "")),
        int(item.get("line", 0)),
        json.dumps(item, sort_keys=True, ensure_ascii=False),
    )


@dataclass
class CodeFactsReport:
    analyzer_version: str
    complete: bool = True
    files: dict[str, str] = field(default_factory=dict)
    db_accesses: list[DbAccess] = field(default_factory=list)
    log_writes: list[LogWrite] = field(default_factory=list)
    log_formats: list[LogFormat] = field(default_factory=list)
    config_reads: list[ConfigRead] = field(default_factory=list)
    outbound_calls: list[OutboundCall] = field(default_factory=list)
    unresolved: list[UnresolvedItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyzer_version": self.analyzer_version,
            "complete": self.complete,
            "files": dict(sorted(self.files.items())),
            "db_accesses": sorted((asdict(x) for x in self.db_accesses), key=_sort_key),
            "log_writes": sorted((x.to_dict() for x in self.log_writes), key=_sort_key),
            "log_formats": sorted((asdict(x) for x in self.log_formats), key=_sort_key),
            "config_reads": sorted((asdict(x) for x in self.config_reads), key=_sort_key),
            "outbound_calls": sorted((asdict(x) for x in self.outbound_calls), key=_sort_key),
            "unresolved": sorted((asdict(x) for x in self.unresolved), key=_sort_key),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
