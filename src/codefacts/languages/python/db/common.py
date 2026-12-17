"""Shared context, literal formatting, and model-name helpers for DB extractors."""

from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import (
    FunctionScope,
    ImportMap,
    is_fstring,
    node_text,
    quoted_text,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.schema import DbAccess, UnresolvedItem


@dataclass(frozen=True)
class DbCallContext:
    """Shared per-call-site state passed across DB target resolution and emission."""

    rel_path: str
    line: int
    fn: str
    src: bytes
    scope: FunctionScope
    imap: ImportMap
    consts: Mapping[str, str]
    index: RepoIndex
    ctx: AnalyzerContext
    accesses: list[DbAccess]
    unresolved: list[UnresolvedItem]

    def add_unresolved(self, reason: str) -> None:
        """Record an unresolved db_access item at this call site."""
        self.unresolved.append(
            UnresolvedItem(file=self.rel_path, line=self.line, kind="db_access", reason=reason)
        )

    def add_access(
        self,
        op: str,
        table: str,
        *,
        filter_columns: list[str] | None = None,
        join_columns: list[str] | None = None,
        conditions: list[str] | None = None,
    ) -> None:
        """Append a resolved DbAccess fact at this call site."""
        self.accesses.append(
            DbAccess(
                file=self.rel_path,
                line=self.line,
                function=self.fn,
                op=op,
                table=table,
                filter_columns=filter_columns or [],
                join_columns=join_columns or [],
                conditions=conditions or [],
            )
        )

    def emit_table(
        self,
        raw_table: str,
        op: str,
        *,
        filter_columns: list[str] | None = None,
        join_columns: list[str] | None = None,
        conditions: list[str] | None = None,
        emit_unresolved: bool = True,
    ) -> bool:
        """Resolve raw_table against --tables and emit DbAccess or unresolved."""
        table = self.index.resolve_table(raw_table, self.ctx)
        if table:
            self.add_access(
                op,
                table,
                filter_columns=filter_columns,
                join_columns=join_columns,
                conditions=conditions,
            )
            return True
        if emit_unresolved:
            self.add_unresolved(f"Table '{raw_table}' not in --tables whitelist")
        return False


def literal_str(node: Node | None, src: bytes) -> str | None:
    """Format a literal AST node for DbAccess.conditions, or None if non-literal."""
    if node is None:
        return None
    if node.type in ("true", "false", "none", "integer", "float"):
        return node_text(node, src)
    if node.type == "string" and not is_fstring(node):
        return f"'{quoted_text(node, src)}'"
    return None
