"""Tree-sitter Python AST helpers, chain unwinding, import parsing, and scoped vars."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Mapping, MutableMapping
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
        for child in reversed(cur.named_children):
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


def unwrap_parens(node: Node | None) -> Node | None:
    """Unwrap any enclosing parenthesized_expression nodes."""
    cur = node
    while cur is not None and cur.type == "parenthesized_expression":
        if cur.named_children:
            cur = cur.named_children[0]
        else:
            return None
    return cur


def is_outermost_chain_call(node: Node) -> bool:
    """Return True if this call node is not immediately the receiver of an attribute call."""
    if node.type != "call":
        return False
    cur: Node | None = node.parent
    while cur is not None and cur.type == "parenthesized_expression":
        cur = cur.parent
    if cur is not None and cur.type == "attribute":
        gp = cur.parent
        if gp is not None and gp.type == "call" and gp.child_by_field_name("function") == cur:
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
            obj = unwrap_parens(fn_node.child_by_field_name("object"))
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
    consts: Mapping[str, str] | None = None,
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
        default_factory=lambda: {}
    )  # local -> (module, orig_name)
    all_modules: set[str] = field(default_factory=set[str])
    _pkg_prefixes: set[str] = field(default_factory=set[str])

    def _add_pkg(self, pkg: str) -> None:
        if not pkg:
            return
        parts = pkg.split(".")
        for i in range(1, len(parts) + 1):
            self._pkg_prefixes.add(".".join(parts[:i]))

    def finalize(self) -> None:
        self._pkg_prefixes.clear()
        for m in self.all_modules:
            self._add_pkg(m)
        for mod, orig in self.symbols.values():
            self._add_pkg(mod)
            if orig:
                self._pkg_prefixes.add(orig)
                if mod:
                    self._pkg_prefixes.add(f"{mod}.{orig}")

    def has_package(self, pkg: str) -> bool:
        return pkg in self._pkg_prefixes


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


_IMPORT_CONTAINERS = frozenset(
    {
        "module",
        "block",
        "if_statement",
        "else_clause",
        "elif_clause",
        "try_statement",
        "except_clause",
        "finally_clause",
        "with_statement",
        "function_definition",
        "class_definition",
        "decorated_definition",
    }
)


def parse_imports(tree: Tree, src: bytes, rel_path: str) -> ImportMap:
    imap = ImportMap()
    stack: list[Node] = [tree.root_node]
    while stack:
        node = stack.pop()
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
        elif node.type in _IMPORT_CONTAINERS:
            for ch in reversed(node.named_children):
                stack.append(ch)
    imap.finalize()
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

    param_types: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    var_exprs: dict[str, list[Node]] = field(default_factory=lambda: dict[str, list[Node]]())
    var_strings: dict[str, str] = field(default_factory=lambda: dict[str, str]())
    for_iterables: dict[str, Node] = field(default_factory=lambda: dict[str, Node]())
    with_exprs: dict[str, Node] = field(default_factory=lambda: dict[str, Node]())
    list_strings: dict[str, list[str]] = field(default_factory=lambda: dict[str, list[str]]())
    except_types: dict[str, str] = field(default_factory=lambda: dict[str, str]())


def _extract_str_list(node: Node, src: bytes, lookup: Mapping[str, str]) -> list[str]:
    items: list[str] = []
    if node.type in ("list", "tuple"):
        for ch in node.named_children:
            s = eval_string_expr(ch, src, lookup)
            if s is not None:
                items.append(s)
    return items


def collect_scope(
    scope_node: Node, src: bytes, module_consts: MutableMapping[str, str]
) -> FunctionScope:
    """Collect parameter type annotations and local variable assignments for a function/module."""
    fs = FunctionScope()
    lookup: ChainMap[str, str] = ChainMap(fs.var_strings, module_consts)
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
                    s_val = eval_string_expr(right, src, lookup)
                    if s_val is not None:
                        fs.var_strings[vname] = s_val
                    elif right.type in ("list", "tuple"):
                        lst = _extract_str_list(right, src, lookup)
                        if lst:
                            fs.list_strings[vname] = lst
            elif (
                left is not None
                and left.type in ("pattern_list", "tuple_pattern")
                and left.named_children
                and right is not None
            ):
                first = left.named_children[0]
                if first.type == "identifier":
                    fs.var_exprs.setdefault(node_text(first, src), []).append(right)
        elif cur.type == "augmented_assignment":
            left = cur.child_by_field_name("left")
            right = cur.child_by_field_name("right")
            op_n = cur.child_by_field_name("operator")
            op_txt = node_text(op_n, src) if op_n is not None else "+="
            if left is not None and left.type == "identifier" and right is not None:
                vname = node_text(left, src)
                if op_txt == "+=" and vname in fs.var_strings:
                    s_add = eval_string_expr(right, src, lookup)
                    if s_add is not None:
                        fs.var_strings[vname] = fs.var_strings[vname] + s_add
                    elif right.type == "string" and any(
                        c.type == "interpolation" for c in right.children
                    ):
                        parts: list[str] = []
                        for ch in right.children:
                            if ch.type == "string_content":
                                parts.append(node_text(ch, src))
                            elif ch.type == "interpolation":
                                if "".join(parts).endswith(("'", '"')):
                                    parts.append("__param__")
                                else:
                                    parts.append(":__param__")
                        fs.var_strings[vname] = fs.var_strings[vname] + "".join(parts)
                lst = _extract_str_list(right, src, lookup)
                if lst:
                    fs.list_strings.setdefault(vname, []).extend(lst)
        elif cur.type == "named_expression":
            name_n = cur.child_by_field_name("name")
            val_n = cur.child_by_field_name("value")
            if name_n is not None and name_n.type == "identifier" and val_n is not None:
                vname = node_text(name_n, src)
                fs.var_exprs.setdefault(vname, []).append(val_n)
                s_val = eval_string_expr(val_n, src, lookup)
                if s_val is not None:
                    fs.var_strings[vname] = s_val
        elif cur.type == "for_statement":
            left = cur.child_by_field_name("left")
            right = cur.child_by_field_name("right")
            if left is not None and left.type == "identifier" and right is not None:
                fs.for_iterables[node_text(left, src)] = right
        elif cur.type == "as_pattern":
            alias_n = cur.child_by_field_name("alias")
            if alias_n is not None and cur.named_children:
                expr_n = cur.named_children[0]
                if alias_n.type == "as_pattern_target" and alias_n.named_children:
                    t_n = alias_n.named_children[0]
                else:
                    t_n = alias_n
                if t_n.type == "identifier":
                    vname = node_text(t_n, src)
                    fs.with_exprs[vname] = expr_n
                    fs.var_exprs.setdefault(vname, []).append(expr_n)
        elif cur.type == "except_clause":
            # `except SomeError as err:`
            err_type = ""
            err_var = ""
            for ch in cur.named_children:
                if ch.type in ("identifier", "attribute") and not err_type:
                    err_type = node_text(ch, src).split(".")[-1]
                elif ch.type == "as_pattern":
                    if ch.named_children:
                        err_type = node_text(ch.named_children[0], src).split(".")[-1]
                    al = ch.child_by_field_name("alias")
                    if al is not None:
                        t_n = al.named_children[0] if al.named_children else al
                        if t_n.type == "identifier":
                            err_var = node_text(t_n, src)
            if err_type and err_var:
                fs.except_types[err_var] = err_type
        elif cur.type == "call":
            fn_n = cur.child_by_field_name("function")
            if fn_n is not None and fn_n.type == "attribute":
                attr = node_text(fn_n.child_by_field_name("attribute"), src)
                obj_n = fn_n.child_by_field_name("object")
                if (
                    attr in ("append", "extend")
                    and obj_n is not None
                    and obj_n.type == "identifier"
                ):
                    vname = node_text(obj_n, src)
                    pos, _ = call_args(cur)
                    if pos:
                        if attr == "append":
                            s = eval_string_expr(pos[0], src, lookup)
                            if s is not None:
                                fs.list_strings.setdefault(vname, []).append(s)
                        else:
                            lst = _extract_str_list(pos[0], src, lookup)
                            if lst:
                                fs.list_strings.setdefault(vname, []).extend(lst)
        for ch in reversed(cur.children):
            stack.append(ch)
    return fs
