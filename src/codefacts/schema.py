"""Output JSON schema dataclasses for codefacts."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Self, cast


def _as_dict(data: object, label: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise TypeError(f"{label} must be a mapping")
    return cast(dict[str, Any], data)


def _req_str(data: dict[str, Any], key: str) -> str:
    val = data[key]
    if not isinstance(val, str):
        raise TypeError(f"{key} must be a string")
    return val


def _req_int(data: dict[str, Any], key: str) -> int:
    val = data[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{key} must be an int")
    return val


def _req_bool(data: dict[str, Any], key: str) -> bool:
    val = data[key]
    if not isinstance(val, bool):
        raise TypeError(f"{key} must be a boolean")
    return val


def _opt_str(data: dict[str, Any], key: str, default: str = "") -> str:
    val = data.get(key, default)
    if not isinstance(val, str):
        raise TypeError(f"{key} must be a string")
    return val


def _opt_str_list(data: dict[str, Any], key: str) -> list[str]:
    val = data.get(key, [])
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise TypeError(f"{key} must be a list of strings")
    return list(val)


def _req_list(data: dict[str, Any], key: str) -> list[Any]:
    val = data.get(key, [])
    if not isinstance(val, list):
        raise TypeError(f"{key} must be a list")
    return val


@dataclass(slots=True)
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

    def __post_init__(self) -> None:
        self.filter_columns = sorted(set(self.filter_columns))
        self.join_columns = sorted(set(self.join_columns))
        self.conditions = sorted(set(self.conditions))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "DbAccess")
        return cls(
            file=_req_str(raw, "file"),
            line=_req_int(raw, "line"),
            function=_req_str(raw, "function"),
            op=_req_str(raw, "op"),
            table=_req_str(raw, "table"),
            filter_columns=_opt_str_list(raw, "filter_columns"),
            join_columns=_opt_str_list(raw, "join_columns"),
            conditions=_opt_str_list(raw, "conditions"),
            found_by=_opt_str(raw, "found_by", "rule"),
        )


@dataclass(frozen=True, slots=True)
class LogField:
    name: str
    # 'from' is a Python keyword; serialized as "from"
    from_: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "from": self.from_}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "LogField")
        from_val = raw.get("from", raw.get("from_", ""))
        if not isinstance(from_val, str):
            raise TypeError("from must be a string")
        return cls(
            name=_req_str(raw, "name"),
            from_=from_val,
        )


def dedupe_log_fields(fields: Iterable[LogField]) -> list[LogField]:
    """Deduplicate log fields by name, preserving order and preferring non-empty lineage."""
    deduped: list[LogField] = []
    idx_by_name: dict[str, int] = {}
    for entry in fields:
        idx = idx_by_name.get(entry.name)
        if idx is None:
            idx_by_name[entry.name] = len(deduped)
            deduped.append(entry)
        elif not deduped[idx].from_ and entry.from_:
            deduped[idx] = entry
    return deduped


@dataclass(slots=True)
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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "LogWrite")
        return cls(
            file=_req_str(raw, "file"),
            line=_req_int(raw, "line"),
            function=_req_str(raw, "function"),
            fields=[LogField.from_dict(f) for f in _req_list(raw, "fields")],
            found_by=_opt_str(raw, "found_by", "rule"),
        )


@dataclass(frozen=True, slots=True)
class LogFormat:
    file: str
    line: int
    format: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "LogFormat")
        return cls(
            file=_req_str(raw, "file"),
            line=_req_int(raw, "line"),
            format=_req_str(raw, "format"),
        )


@dataclass(frozen=True, slots=True)
class ConfigRead:
    file: str
    line: int
    name: str
    variable: str
    required: bool
    default: str = ""
    found_by: str = "rule"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "ConfigRead")
        return cls(
            file=_req_str(raw, "file"),
            line=_req_int(raw, "line"),
            name=_req_str(raw, "name"),
            variable=_req_str(raw, "variable"),
            required=_req_bool(raw, "required"),
            default=_opt_str(raw, "default", ""),
            found_by=_opt_str(raw, "found_by", "rule"),
        )


@dataclass(frozen=True, slots=True)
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
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "OutboundCall")
        return cls(
            file=_req_str(raw, "file"),
            line=_req_int(raw, "line"),
            function=_req_str(raw, "function"),
            protocol=_req_str(raw, "protocol"),
            method=_req_str(raw, "method"),
            base=_req_str(raw, "base"),
            path=_req_str(raw, "path"),
            found_by=_opt_str(raw, "found_by", "rule"),
        )


@dataclass(frozen=True, slots=True)
class UnresolvedItem:
    file: str
    line: int
    kind: str
    reason: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        raw = _as_dict(data, "UnresolvedItem")
        return cls(
            file=_req_str(raw, "file"),
            line=_req_int(raw, "line"),
            kind=_req_str(raw, "kind"),
            reason=_req_str(raw, "reason"),
        )


@dataclass(slots=True)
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
    def from_dict(cls, data: object) -> Self:
        """Rebuild a CodeFactsReport from a saved facts.json dict."""
        if not isinstance(data, dict):
            raise TypeError("Report data must be a mapping")
        raw = cast(dict[str, Any], data)

        analyzer_version = raw["analyzer_version"]
        if not isinstance(analyzer_version, str):
            raise TypeError("analyzer_version must be a string")

        complete = raw.get("complete", True)
        if not isinstance(complete, bool):
            raise TypeError("complete must be a boolean")

        files = _validate_files(raw.get("files", {}))

        return cls(
            analyzer_version=analyzer_version,
            complete=complete,
            files=files,
            db_accesses=[DbAccess.from_dict(x) for x in _req_list(raw, "db_accesses")],
            log_writes=[LogWrite.from_dict(x) for x in _req_list(raw, "log_writes")],
            log_formats=[LogFormat.from_dict(x) for x in _req_list(raw, "log_formats")],
            config_reads=[ConfigRead.from_dict(x) for x in _req_list(raw, "config_reads")],
            outbound_calls=[OutboundCall.from_dict(x) for x in _req_list(raw, "outbound_calls")],
            unresolved=[UnresolvedItem.from_dict(x) for x in _req_list(raw, "unresolved")],
        )


def _dedup_sort(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for item in items:
        unique.setdefault(json.dumps(item, sort_keys=True, ensure_ascii=False), item)
    ordered = sorted(
        unique.items(),
        key=lambda kv: (str(kv[1].get("file", "")), int(kv[1].get("line", 0)), kv[0]),
    )
    return [item for _, item in ordered]


def _validate_files(raw: object) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise TypeError("files must be a mapping of str to str")
    out: dict[str, str] = {}
    for k, v in cast(dict[object, object], raw).items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise TypeError("files must be a mapping of str to str")
        out[k] = v
    return out
