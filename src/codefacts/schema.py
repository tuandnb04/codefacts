"""Output JSON schema dataclasses for codefacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, cast


@dataclass(frozen=True)
class DbAccess:
    file: str
    line: int
    function: str
    op: str  # "read" | "write"
    table: str
    filter_columns: list[str] = field(default_factory=lambda: list[str]())
    join_columns: list[str] = field(default_factory=lambda: list[str]())
    conditions: list[str] = field(default_factory=lambda: list[str]())
    found_by: str = "rule"

    def __post_init__(self) -> None:
        object.__setattr__(self, "filter_columns", sorted(set(self.filter_columns)))
        object.__setattr__(self, "join_columns", sorted(set(self.join_columns)))
        object.__setattr__(self, "conditions", sorted(set(self.conditions)))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DbAccess:
        return cls(
            file=data["file"],
            line=data["line"],
            function=data["function"],
            op=data["op"],
            table=data["table"],
            filter_columns=list(data.get("filter_columns", [])),
            join_columns=list(data.get("join_columns", [])),
            conditions=list(data.get("conditions", [])),
            found_by=data.get("found_by", "rule"),
        )


@dataclass(frozen=True)
class LogField:
    name: str
    # 'from' is a Python keyword; serialized as "from".
    from_: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "from": self.from_}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogField:
        return cls(
            name=data["name"],
            from_=data.get("from", data.get("from_", "")),
        )


@dataclass(frozen=True)
class LogWrite:
    file: str
    line: int
    function: str
    fields: list[LogField] = field(default_factory=lambda: list[LogField]())
    found_by: str = "rule"

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "function": self.function,
            "fields": [f.to_dict() for f in self.fields],
            "found_by": self.found_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogWrite:
        return cls(
            file=data["file"],
            line=data["line"],
            function=data["function"],
            fields=[LogField.from_dict(f) for f in data.get("fields", [])],
            found_by=data.get("found_by", "rule"),
        )


@dataclass(frozen=True)
class LogFormat:
    file: str
    line: int
    format: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogFormat:
        return cls(
            file=data["file"],
            line=data["line"],
            format=data["format"],
        )


@dataclass(frozen=True)
class ConfigRead:
    file: str
    line: int
    name: str
    variable: str
    required: bool
    default: str = ""
    found_by: str = "rule"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConfigRead:
        return cls(
            file=data["file"],
            line=data["line"],
            name=data["name"],
            variable=data["variable"],
            required=data["required"],
            default=data.get("default", ""),
            found_by=data.get("found_by", "rule"),
        )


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OutboundCall:
        return cls(
            file=data["file"],
            line=data["line"],
            function=data["function"],
            protocol=data["protocol"],
            method=data["method"],
            base=data["base"],
            path=data["path"],
            found_by=data.get("found_by", "rule"),
        )


@dataclass(frozen=True)
class UnresolvedItem:
    file: str
    line: int
    kind: str
    reason: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> UnresolvedItem:
        return cls(
            file=data["file"],
            line=data["line"],
            kind=data["kind"],
            reason=data["reason"],
        )


def _canonical_json(item: dict[str, Any]) -> str:
    return json.dumps(item, sort_keys=True, ensure_ascii=False)


def _sort_key(item: dict[str, Any]) -> tuple[str, int, str]:
    return (
        str(item.get("file", "")),
        int(item.get("line", 0)),
        _canonical_json(item),
    )


def _dedup_sort(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        key = _canonical_json(item)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.sort(key=_sort_key)
    return unique


def _validate_files(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise TypeError("files must be a mapping of str to str")
    out: dict[str, str] = {}
    for k, v in cast(dict[object, object], raw).items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise TypeError("files must be a mapping of str to str")
        out[k] = v
    return out


@dataclass
class CodeFactsReport:
    analyzer_version: str
    complete: bool = True
    files: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    db_accesses: list[DbAccess] = field(default_factory=lambda: list[DbAccess]())
    log_writes: list[LogWrite] = field(default_factory=lambda: list[LogWrite]())
    log_formats: list[LogFormat] = field(default_factory=lambda: list[LogFormat]())
    config_reads: list[ConfigRead] = field(default_factory=lambda: list[ConfigRead]())
    outbound_calls: list[OutboundCall] = field(default_factory=lambda: list[OutboundCall]())
    unresolved: list[UnresolvedItem] = field(default_factory=lambda: list[UnresolvedItem]())

    def to_dict(self) -> dict[str, Any]:
        return {
            "analyzer_version": self.analyzer_version,
            "complete": self.complete,
            "files": dict(sorted(self.files.items())),
            "db_accesses": _dedup_sort([asdict(x) for x in self.db_accesses]),
            "log_writes": _dedup_sort([x.to_dict() for x in self.log_writes]),
            "log_formats": _dedup_sort([asdict(x) for x in self.log_formats]),
            "config_reads": _dedup_sort([asdict(x) for x in self.config_reads]),
            "outbound_calls": _dedup_sort([asdict(x) for x in self.outbound_calls]),
            "unresolved": _dedup_sort([asdict(x) for x in self.unresolved]),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def from_dict(cls, data: object) -> CodeFactsReport:
        """Rebuild a CodeFactsReport from a saved facts.json dict."""
        if not isinstance(data, dict):
            raise TypeError("Report data must be a mapping")

        analyzer_version = cast(dict[str, Any], data)["analyzer_version"]
        if not isinstance(analyzer_version, str):
            raise TypeError("analyzer_version must be a string")

        complete = cast(dict[str, Any], data).get("complete", True)
        if not isinstance(complete, bool):
            raise TypeError("complete must be a boolean")

        files = _validate_files(cast(dict[str, Any], data).get("files", {}))

        return cls(
            analyzer_version=analyzer_version,
            complete=complete,
            files=files,
            db_accesses=[
                DbAccess.from_dict(x) for x in cast(dict[str, Any], data).get("db_accesses", [])
            ],
            log_writes=[
                LogWrite.from_dict(x) for x in cast(dict[str, Any], data).get("log_writes", [])
            ],
            log_formats=[
                LogFormat.from_dict(x) for x in cast(dict[str, Any], data).get("log_formats", [])
            ],
            config_reads=[
                ConfigRead.from_dict(x) for x in cast(dict[str, Any], data).get("config_reads", [])
            ],
            outbound_calls=[
                OutboundCall.from_dict(x)
                for x in cast(dict[str, Any], data).get("outbound_calls", [])
            ],
            unresolved=[
                UnresolvedItem.from_dict(x)
                for x in cast(dict[str, Any], data).get("unresolved", [])
            ],
        )
