"""Language-agnostic tree-sitter snippet cutter for LLM resolution."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser, Tree

MAX_SNIPPET_LINES = 120
MAX_IMPORT_LINES = 30


@dataclass(frozen=True)
class SnippetLanguageSpec:
    language: Language
    func_types: frozenset[str]
    class_types: frozenset[str]
    import_types: frozenset[str]
    wrapper_types: frozenset[str] = frozenset()


_SNIPPET_SPECS: dict[str, SnippetLanguageSpec] = {}
# TODO(M3): register Go and Java tree-sitter specs for snippet cutting


def register_snippet_language(suffixes: tuple[str, ...], spec: SnippetLanguageSpec) -> None:
    """Register tree-sitter node types for cutting snippets of a file suffix."""
    for suffix in suffixes:
        _SNIPPET_SPECS[suffix] = spec


register_snippet_language(
    (".py",),
    SnippetLanguageSpec(
        language=Language(tspython.language()),
        func_types=frozenset({"function_definition"}),
        class_types=frozenset({"class_definition"}),
        import_types=frozenset({"import_statement", "import_from_statement"}),
        wrapper_types=frozenset({"decorated_definition"}),
    ),
)


class SnippetCutter:
    """Cut enclosing function + top-level imports around a target line."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._parsers: dict[str, Parser] = {}
        self._cache: dict[
            str, tuple[bytes, Tree | None, list[str], SnippetLanguageSpec | None]
        ] = {}

    def cut(self, rel_path: str, target_line: int) -> tuple[str, str]:
        """Return (enclosing_function_name, numbered_snippet_within_budget)."""
        src, tree, lines, spec = self._load(rel_path)
        if not lines:
            return "<module>", ""

        if tree is None or spec is None:
            half = MAX_SNIPPET_LINES // 2
            start = max(1, target_line - half)
            end = min(len(lines), start + MAX_SNIPPET_LINES - 1)
            start = max(1, end - MAX_SNIPPET_LINES + 1)
            return "<module>", self._format_lines(lines, [(start, end)])

        import_ranges: list[tuple[int, int]] = []
        import_count = 0
        for child in tree.root_node.named_children:
            if child.type in spec.import_types:
                s_ln = child.start_point[0] + 1
                e_ln = child.end_point[0] + 1
                span = e_ln - s_ln + 1
                if import_count + span > MAX_IMPORT_LINES:
                    break
                import_ranges.append((s_ln, e_ln))
                import_count += span

        fn_node = self._find_enclosing_function(tree.root_node, target_line - 1, spec.func_types)
        if fn_node is not None:
            fn_name = self._enclosing_name(fn_node, src, spec)
            outer = (
                fn_node.parent
                if fn_node.parent is not None and fn_node.parent.type in spec.wrapper_types
                else fn_node
            )
            fn_start = outer.start_point[0] + 1
            fn_end = outer.end_point[0] + 1
        else:
            fn_name = "<module>"
            fn_start = max(1, target_line - 40)
            fn_end = min(len(lines), target_line + 40)

        remaining = max(20, MAX_SNIPPET_LINES - import_count)
        if fn_end - fn_start + 1 > remaining:
            orig_start = fn_start
            half = remaining // 2
            fn_start = max(orig_start, target_line - half)
            fn_end = min(fn_end, fn_start + remaining - 1)
            fn_start = max(orig_start, fn_end - remaining + 1)

        ranges = self._merge_ranges(import_ranges + [(fn_start, fn_end)])
        return fn_name, self._format_lines(lines, ranges)

    def _load(
        self, rel_path: str
    ) -> tuple[bytes, Tree | None, list[str], SnippetLanguageSpec | None]:
        if rel_path in self._cache:
            return self._cache[rel_path]
        abs_path = self._root / rel_path
        try:
            src = abs_path.read_bytes()
        except OSError:
            entry: tuple[bytes, Tree | None, list[str], SnippetLanguageSpec | None] = (
                b"",
                None,
                [],
                None,
            )
            self._cache[rel_path] = entry
            return entry

        lines = src.decode("utf-8", errors="ignore").splitlines()
        suffix = abs_path.suffix.lower()
        spec = _SNIPPET_SPECS.get(suffix)
        tree: Tree | None = None
        if spec is not None:
            parser = self._parsers.get(suffix)
            if parser is None:
                parser = Parser(spec.language)
                self._parsers[suffix] = parser
            tree = parser.parse(src)
        entry = (src, tree, lines, spec)
        self._cache[rel_path] = entry
        return entry

    @staticmethod
    def _find_enclosing_function(
        root: Node, zero_line: int, func_types: frozenset[str]
    ) -> Node | None:
        best: Node | None = None
        stack: list[Node] = [root]
        while stack:
            node = stack.pop()
            if node.type in func_types and node.start_point[0] <= zero_line <= node.end_point[0]:
                best = node
            for child in reversed(node.named_children):
                stack.append(child)
        return best

    @staticmethod
    def _enclosing_name(fn_node: Node, src: bytes, spec: SnippetLanguageSpec) -> str:
        parts: list[str] = []
        cur: Node | None = fn_node
        while cur is not None:
            if cur.type in spec.func_types or cur.type in spec.class_types:
                name_node = cur.child_by_field_name("name")
                if name_node is not None:
                    text = src[name_node.start_byte : name_node.end_byte].decode("utf-8", "ignore")
                    parts.append(text)
            cur = cur.parent
        if not parts:
            return "<module>"
        parts.reverse()
        return ".".join(parts)

    @staticmethod
    def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not ranges:
            return []
        ordered = sorted(ranges)
        merged: list[tuple[int, int]] = [ordered[0]]
        for start, end in ordered[1:]:
            prev_s, prev_e = merged[-1]
            if start <= prev_e + 1:
                merged[-1] = (prev_s, max(prev_e, end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _format_lines(lines: list[str], ranges: list[tuple[int, int]]) -> str:
        out: list[str] = []
        for idx, (start, end) in enumerate(ranges):
            if idx > 0:
                out.append("...")
            for ln in range(max(1, start), min(len(lines), end) + 1):
                out.append(f"{ln}: {lines[ln - 1]}")
        return "\n".join(out)
