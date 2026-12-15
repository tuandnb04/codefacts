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
    filter_columns: list[str] = field(default_factory=lambda: list[str]())
    join_columns: list[str] = field(default_factory=lambda: list[str]())
    conditions: list[str] = field(default_factory=lambda: list[str]())
    found_by: str = "rule"

    def __post_init__(self) -> None:
        object.__setattr__(self, "filter_columns", sorted(set(self.filter_columns)))
        object.__setattr__(self, "join_columns", sorted(set(self.join_columns)))
        object.__setattr__(self, "conditions", sorted(set(self.conditions)))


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


def _dedup_sort(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for item in items:
        key = json.dumps(item, sort_keys=True, ensure_ascii=False)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.sort(key=_sort_key)
    return unique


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
        """Rebuild a CodeFactsReport from a saved facts.json dict (reverse of to_dict)."""
        # Python does not enforce type hints at runtime: fail fast with TypeError on bad JSON
        # (e.g. "[]" or {"analyzer_version": 123}) so load_previous_cache() can discard it.
        if not isinstance(data, dict):
            raise TypeError("Report data must be a mapping")
        from typing import cast

        # Narrow the runtime mapping so comprehensions below have known item types.
        data = cast(dict[str, Any], data)
        analyzer_version = cast(object, data["analyzer_version"])
        if not isinstance(analyzer_version, str):
            raise TypeError("analyzer_version must be a string")
        complete = cast(dict[str, object], data).get("complete", True)
        if not isinstance(complete, bool):
            raise TypeError("complete must be a boolean")
        raw_files = cast(dict[str, object], data).get("files", {})
        if not isinstance(raw_files, dict) or not all(
            isinstance(k, str) and isinstance(v, str)
            for k, v in cast(dict[object, object], raw_files).items()
        ):
            raise TypeError("files must be a mapping of str to str")
        validated_files = cast(dict[str, str], raw_files)
        # Required fields use x["..."] (raises KeyError on corrupt cache); optional ones use .get().
        # dict()/list() make defensive copies; DbAccess.__post_init__ re-sorts/dedups columns.
        return cls(
            analyzer_version=analyzer_version,
            complete=complete,
            files=dict(validated_files),
            db_accesses=[
                DbAccess(
                    file=x["file"],
                    line=x["line"],
                    function=x["function"],
                    op=x["op"],
                    table=x["table"],
                    filter_columns=list(x.get("filter_columns", [])),
                    join_columns=list(x.get("join_columns", [])),
                    conditions=list(x.get("conditions", [])),
                    found_by=x.get("found_by", "rule"),
                )
                for x in data.get("db_accesses", [])
            ],
            log_writes=[
                LogWrite(
                    file=x["file"],
                    line=x["line"],
                    function=x["function"],
                    fields=[
                        LogField(
                            name=f["name"],
                            # JSON uses "from", which is a Python keyword (mapped to from_).
                            from_=f.get("from", f.get("from_", "")),
                        )
                        for f in x.get("fields", [])
                    ],
                    found_by=x.get("found_by", "rule"),
                )
                for x in data.get("log_writes", [])
            ],
            log_formats=[
                LogFormat(
                    file=x["file"],
                    line=x["line"],
                    format=x["format"],
                )
                for x in data.get("log_formats", [])
            ],
            config_reads=[
                ConfigRead(
                    file=x["file"],
                    line=x["line"],
                    name=x["name"],
                    variable=x["variable"],
                    required=x["required"],
                    default=x.get("default", ""),
                    found_by=x.get("found_by", "rule"),
                )
                for x in data.get("config_reads", [])
            ],
            outbound_calls=[
                OutboundCall(
                    file=x["file"],
                    line=x["line"],
                    function=x["function"],
                    protocol=x["protocol"],
                    method=x["method"],
                    base=x["base"],
                    path=x["path"],
                    found_by=x.get("found_by", "rule"),
                )
                for x in data.get("outbound_calls", [])
            ],
            unresolved=[
                UnresolvedItem(
                    file=x["file"],
                    line=x["line"],
                    kind=x["kind"],
                    reason=x["reason"],
                )
                for x in data.get("unresolved", [])
            ],
        )
