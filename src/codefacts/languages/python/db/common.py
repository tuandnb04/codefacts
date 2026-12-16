"""Shared small helpers and context dataclasses for Python DB access extractors."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from tree_sitter import Node

from codefacts.analyzer import AnalyzerContext
from codefacts.languages.python.ast_utils import FunctionScope, ImportMap, node_text, strip_quotes
from codefacts.languages.python.indexing import DjangoModelInfo, RepoIndex, SqlAlchemyModelInfo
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


def literal_str(node: Node | None, src: bytes) -> str | None:
    """Format a literal AST node for DbAccess.conditions, or None if non-literal."""
    if node is None:
        return None
    if node.type in ("true", "false", "none", "integer", "float"):
        return node_text(node, src)
    if node.type == "string" and not any(c.type == "interpolation" for c in node.children):
        return f"'{strip_quotes(node_text(node, src))}'"
    return None


def snake_to_model(
    var_name: str, models: dict[str, DjangoModelInfo] | dict[str, SqlAlchemyModelInfo]
) -> str | None:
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
