"""Language-agnostic tree-sitter, text, and URL helpers shared across analyzers."""

import re
from collections.abc import Collection, Container, Iterable
from pathlib import Path

from tree_sitter import Language, Node, Parser, Tree

HTTP_METHODS = frozenset({"get", "post", "put", "patch", "delete", "head", "options", "request"})
MOUNTED_CONFIG_PREFIXES = (
    "/etc/",
    "/run/secrets/",
    "/var/run/secrets/",
    "/secrets/",
    "/var/secrets/",
    "/config/",
)


def node_text(node: Node | None, src: bytes) -> str:
    if node is None:
        return ""
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def field_text(node: Node | None, field_name: str, src: bytes) -> str:
    if node is None:
        return ""
    return node_text(node.child_by_field_name(field_name), src)


def walk(node: Node) -> list[Node]:
    out: list[Node] = []
    stack: list[Node] = [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        for child in reversed(cur.named_children):
            stack.append(child)
    return out


def walk_scope(scope_node: Node, stop_types: Collection[str]) -> list[Node]:
    """Walk scope_node without descending into nested nodes whose type is in stop_types."""
    out: list[Node] = []
    stack: list[Node] = list(reversed(scope_node.children))
    while stack:
        cur = stack.pop()
        if cur != scope_node and cur.type in stop_types:
            continue
        out.append(cur)
        for ch in reversed(cur.children):
            stack.append(ch)
    return out


def contains_identifier(
    node: Node | None, ident: str, src: bytes, *, ident_type: str = "identifier"
) -> bool:
    """Return True if an AST subtree references `ident` as an identifier node."""
    if node is None or not ident:
        return False
    return any(cur.type == ident_type and node_text(cur, src) == ident for cur in walk(node))


def enclosing_name(
    node: Node,
    src: bytes,
    *,
    func_types: Collection[str],
    class_types: Collection[str],
    include_self: bool = False,
) -> str:
    """Build dotted `Class.method` / `function` / `<module>` name from enclosing AST nodes."""
    parts: list[str] = []
    cur: Node | None = node if include_self else node.parent
    while cur is not None:
        if cur.type in func_types or cur.type in class_types:
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                parts.append(node_text(name_node, src))
        cur = cur.parent
    if not parts:
        return "<module>"
    parts.reverse()
    return ".".join(parts)


class TreeCache:
    """Per-analyzer tree-sitter parse cache shared between Pass 1 and Pass 2."""

    def __init__(self, language: Language) -> None:
        self._parser = Parser(language)
        self._entries: dict[str, tuple[bytes, Tree]] = {}

    def parse_all(
        self, files: Iterable[tuple[str, Path, str]]
    ) -> dict[str, tuple[bytes, Tree]]:
        self._entries.clear()
        for rel_path, abs_path, _ in files:
            src = abs_path.read_bytes()
            self._entries[rel_path] = (src, self._parser.parse(src))
        return self._entries

    def get(self, rel_path: str, abs_path: Path) -> tuple[bytes, Tree]:
        if rel_path in self._entries:
            return self._entries[rel_path]
        src = abs_path.read_bytes()
        tree = self._parser.parse(src)
        self._entries[rel_path] = (src, tree)
        return src, tree


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def ident_tokens(text: str) -> set[str]:
    """Split a dotted/snake/camel identifier expression into lowercase word tokens."""
    tokens: set[str] = set()
    for seg in re.split(r"[._0-9]+", text):
        if not seg:
            continue
        tokens.add(seg.lower())
        tokens.update(part for part in camel_to_snake(seg).split("_") if part)
    return tokens


def split_url_base_path(raw: str, config_names: Container[str]) -> tuple[str, str]:
    """Split a static URL string into (base_config_name, path)."""
    cleaned = raw.split("?", 1)[0].strip()
    if not cleaned:
        return "", ""
    match = re.match(r"^\{([A-Za-z_][A-Za-z0-9_]*)\}(.*)$", cleaned)
    if match and match.group(1) in config_names:
        return match.group(1), match.group(2) or ""
    if cleaned in config_names:
        return cleaned, ""
    return "", cleaned


def join_url_paths(left_path: str, right_path: str) -> str:
    """Join two URL path fragments and strip any query string."""
    joined = (left_path.rstrip("/") + "/" + right_path.lstrip("/")) if left_path else right_path
    return joined.split("?", 1)[0]
