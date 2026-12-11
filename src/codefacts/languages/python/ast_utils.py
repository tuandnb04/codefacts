"""Tree-sitter Python AST helpers, chain unwinding, import parsing, and scoped vars."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Tree

PY_LANGUAGE = Language(tspython.language())


def node_text(node: Node | None, src: bytes) -> str:
    if node is None:
        return ""
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="ignore")


def strip_quotes(text: str) -> str:
    s = text.strip()
    for prefix in ("f", "r", "b", "u", "fr", "rf", "br", "rb"):
        if s.lower().startswith(prefix) and len(s) > len(prefix) and s[len(prefix)] in ('"', "'"):
            s = s[len(prefix) :]
            break
    if (s.startswith('"""') and s.endswith('"""')) or (s.startswith("'''") and s.endswith("'''")):
        return s[3:-3]
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    return s


def camel_to_snake(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def walk(node: Node) -> list[Node]:
    out: list[Node] = []
    stack: list[Node] = [node]
    while stack:
        cur = stack.pop()
        out.append(cur)
        for child in reversed(cur.children):
            stack.append(child)
    return out


def enclosing_function(node: Node, src: bytes) -> str:
    parts: list[str] = []
    cur: Node | None = node.parent
    while cur is not None:
        if cur.type == "function_definition":
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                parts.append(node_text(name_node, src))
        elif cur.type == "class_definition":
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                parts.append(node_text(name_node, src))
        cur = cur.parent
    if not parts:
        return "<module>"
    parts.reverse()
    return ".".join(parts)


def enclosing_class_name(node: Node, src: bytes) -> str:
    cur: Node | None = node.parent
    while cur is not None:
        if cur.type == "class_definition":
            name_node = cur.child_by_field_name("name")
            if name_node is not None:
                return node_text(name_node, src)
        cur = cur.parent
    return ""


def enclosing_scope_node(node: Node) -> Node | None:
    cur: Node | None = node.parent
    while cur is not None:
        if cur.type in ("function_definition", "module"):
            return cur
        cur = cur.parent
    return None


def call_args(call_node: Node) -> tuple[list[Node], dict[str, Node]]:
    args_node = call_node.child_by_field_name("arguments")
    pos: list[Node] = []
    kw: dict[str, Node] = {}
    if args_node is None:
        return pos, kw
    for child in args_node.named_children:
        if child.type == "keyword_argument":
            k = child.child_by_field_name("name")
            v = child.child_by_field_name("value")
            if k is not None and v is not None:
                kw[k.text.decode("utf-8", errors="ignore") if k.text else ""] = v
        elif child.type != "comment":
            pos.append(child)
    return pos, kw


def is_outermost_chain_call(node: Node) -> bool:
    """Return True if this call node is not immediately the receiver of an attribute call."""
    if node.type != "call":
        return False
    parent = node.parent
    if parent is not None and parent.type == "attribute":
        gp = parent.parent
        if gp is not None and gp.type == "call" and gp.child_by_field_name("function") == parent:
            return False
    return True


def unwind_call_chain(
    call_node: Node, src: bytes
) -> tuple[Node, list[tuple[str, Node, list[Node], dict[str, Node]]]]:
    """Unwind `root.m1(...).m2(...)` into (root_node, [(m1, call1, pos1, kw1), ...])."""
    steps: list[tuple[str, Node, list[Node], dict[str, Node]]] = []
    cur: Node = call_node
    while cur.type == "call":
        fn_node = cur.child_by_field_name("function")
        pos, kw = call_args(cur)
        if fn_node is not None and fn_node.type == "attribute":
            attr = node_text(fn_node.child_by_field_name("attribute"), src)
            obj = fn_node.child_by_field_name("object")
            steps.append((attr, cur, pos, kw))
            if obj is not None and obj.type == "call":
                cur = obj
                continue
            if obj is not None:
                steps.reverse()
                return obj, steps
        break
    steps.reverse()
    return cur, steps


def eval_string_expr(
    node: Node | None,
    src: bytes,
    consts: dict[str, str] | None = None,
) -> str | None:
    """Evaluate a static string expression (plain, concatenated, parenthesized, +)."""
    if node is None:
        return None
    if node.type == "parenthesized_expression":
        for ch in node.named_children:
            return eval_string_expr(ch, src, consts)
        return None
    if node.type == "string":
        if any(c.type == "interpolation" for c in node.children):
            return None
        return strip_quotes(node_text(node, src))
    if node.type == "concatenated_string":
        parts: list[str] = []
        for ch in node.named_children:
            sub = eval_string_expr(ch, src, consts)
            if sub is None:
                return None
            parts.append(sub)
        return "".join(parts)
    if node.type == "binary_operator":
        op = node.child_by_field_name("operator")
        if op is not None and node_text(op, src) == "+":
            left = eval_string_expr(node.child_by_field_name("left"), src, consts)
            right = eval_string_expr(node.child_by_field_name("right"), src, consts)
            if left is not None and right is not None:
                return left + right
        return None
    if node.type == "identifier" and consts is not None:
        return consts.get(node_text(node, src))
    return None


@dataclass
class ImportMap:
    symbols: dict[str, tuple[str, str]] = field(
        default_factory=dict
    )  # local -> (module, orig_name)
    all_modules: set[str] = field(default_factory=set)

    def has_package(self, pkg: str) -> bool:
        return any(m == pkg or m.startswith(pkg + ".") for m in self.all_modules) or any(
            mod == pkg or mod.startswith(pkg + ".") or orig == pkg or f"{mod}.{orig}" == pkg
            for mod, orig in self.symbols.values()
        )


def _resolve_relative_module(rel_path: str, dots: int, mod_name: str) -> str:
    if dots <= 0:
        return mod_name
    parts = list(Path(rel_path).with_suffix("").parts)
    if parts:
        parts.pop()
    up = dots - 1
    if up > 0:
        parts = parts[:-up] if up <= len(parts) else []
    base = ".".join(parts)
    if mod_name:
        return f"{base}.{mod_name}" if base else mod_name
    return base


def parse_imports(tree: Tree, src: bytes, rel_path: str) -> ImportMap:
    imap = ImportMap()
    for node in walk(tree.root_node):
        if node.type == "import_statement":
            for ch in node.named_children:
                if ch.type == "dotted_name":
                    mod = node_text(ch, src)
                    imap.all_modules.add(mod)
                elif ch.type == "aliased_import":
                    name_n = ch.child_by_field_name("name")
                    if name_n is not None:
                        mod = node_text(name_n, src)
                        imap.all_modules.add(mod)
        elif node.type == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            raw_mod = node_text(mod_node, src) if mod_node is not None else ""
            dots = 0
            if raw_mod.startswith("."):
                dots = len(raw_mod) - len(raw_mod.lstrip("."))
                raw_mod = raw_mod.lstrip(".")
            full_mod = _resolve_relative_module(rel_path, dots, raw_mod)
            if full_mod:
                imap.all_modules.add(full_mod)
            for ch in node.named_children:
                if ch == mod_node:
                    continue
                if ch.type in ("dotted_name", "identifier"):
                    sym = node_text(ch, src)
                    imap.symbols[sym] = (full_mod, sym)
                elif ch.type == "aliased_import":
                    name_n = ch.child_by_field_name("name")
                    alias_n = ch.child_by_field_name("alias")
                    if name_n is not None and alias_n is not None:
                        orig = node_text(name_n, src)
                        alias = node_text(alias_n, src)
                        imap.symbols[alias] = (full_mod, orig)
    return imap


def clean_type_annotation(text: str) -> str:
    """Extract primary class name from type annotation like 'Optional[Order]' or 'Order | None'."""
    t = strip_quotes(text.strip())
    if "|" in t:
        parts = [strip_quotes(p.strip()) for p in t.split("|") if p.strip() != "None"]
        t = parts[0] if parts else t
    m = re.match(
        r"^(?:Optional|Annotated|List|list|Sequence|Iterable|Set|set|QuerySet|Manager)\[(.+)\]$",
        t,
    )
    if m:
        inner = m.group(1).split(",")[0].strip()
        t = strip_quotes(inner)
    return t.split(".")[-1].strip()


@dataclass
class FunctionScope:
    """Per-function (or module) local variable, parameter type, and constant tracking."""

    param_types: dict[str, str] = field(default_factory=dict)
    var_exprs: dict[str, list[Node]] = field(default_factory=dict)
    var_strings: dict[str, str] = field(default_factory=dict)


def collect_scope(scope_node: Node, src: bytes, module_consts: dict[str, str]) -> FunctionScope:
    """Collect parameter type annotations and local variable assignments for a function/module."""
    fs = FunctionScope()
    if scope_node.type == "function_definition":
        params = scope_node.child_by_field_name("parameters")
        if params is not None:
            for p in params.named_children:
                if p.type in ("typed_parameter", "typed_default_parameter"):
                    name_n = p.child_by_field_name("name")
                    if name_n is None:
                        # typed_parameter in tree-sitter-python has identifier as first child
                        for ch in p.named_children:
                            if ch.type == "identifier":
                                name_n = ch
                                break
                    type_n = p.child_by_field_name("type")
                    if name_n is not None and type_n is not None:
                        fs.param_types[node_text(name_n, src)] = clean_type_annotation(
                            node_text(type_n, src)
                        )

    # Walk direct body (do not descend into nested function_definition bodies)
    stack: list[Node] = list(reversed(scope_node.children))
    while stack:
        cur = stack.pop()
        if cur != scope_node and cur.type == "function_definition":
            continue
        if cur.type == "assignment":
            left = cur.child_by_field_name("left")
            right = cur.child_by_field_name("right")
            type_n = cur.child_by_field_name("type")
            if left is not None and left.type == "identifier":
                vname = node_text(left, src)
                if type_n is not None:
                    fs.param_types[vname] = clean_type_annotation(node_text(type_n, src))
                if right is not None:
                    fs.var_exprs.setdefault(vname, []).append(right)
                    s_val = eval_string_expr(right, src, {**module_consts, **fs.var_strings})
                    if s_val is not None:
                        fs.var_strings[vname] = s_val
        for ch in reversed(cur.children):
            stack.append(ch)
    return fs
