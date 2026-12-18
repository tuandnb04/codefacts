"""Tree-sitter Python AST helpers, chain unwinding, import parsing, and scoped vars."""

import re
from collections import ChainMap
from collections.abc import Callable, Iterable, Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Tree

from codefacts.ts_utils import enclosing_name, field_text, node_text, walk
from codefacts.ts_utils import walk_scope as _walk_scope

PY_LANGUAGE = Language(tspython.language())


def callee_text(call_node: Node, src: bytes) -> str:
    return field_text(call_node, "function", src)


def attr_parts(attr_node: Node, src: bytes) -> tuple[str, str]:
    return field_text(attr_node, "object", src), field_text(attr_node, "attribute", src)


def quoted_text(node: Node | None, src: bytes) -> str:
    return strip_quotes(node_text(node, src))


def quoted_field_text(node: Node | None, field_name: str, src: bytes) -> str:
    return strip_quotes(field_text(node, field_name, src))


def is_fstring(node: Node) -> bool:
    return node.type == "string" and any(c.type == "interpolation" for c in node.children)


def unwrap_assignment(stmt: Node) -> Node | None:
    if stmt.type == "expression_statement" and stmt.named_children:
        expr = stmt.named_children[0]
        if expr.type == "assignment":
            return expr
    return None


def unwrap_decorated(stmt: Node) -> Node:
    if stmt.type == "decorated_definition":
        defn = stmt.child_by_field_name("definition")
        if defn is not None:
            return defn
    return stmt


def iter_assignments(body: Node) -> list[Node]:
    return [expr for stmt in body.named_children if (expr := unwrap_assignment(stmt)) is not None]


def named_assignment(expr: Node, src: bytes) -> tuple[str, Node] | None:
    left = expr.child_by_field_name("left")
    right = expr.child_by_field_name("right")
    if left is not None and left.type == "identifier" and right is not None:
        return node_text(left, src), right
    return None


def iter_named_assignments(body: Node, src: bytes) -> list[tuple[str, Node]]:
    return [
        pair for expr in iter_assignments(body) if (pair := named_assignment(expr, src)) is not None
    ]


CallStep = tuple[str, Node, list[Node], dict[str, Node]]


def walk_scope(scope_node: Node) -> list[Node]:
    """Walk scope_node without descending into nested function_definition or class_definition."""
    return _walk_scope(scope_node, ("function_definition", "class_definition"))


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


def enclosing_function(node: Node, src: bytes) -> str:
    return enclosing_name(
        node, src, func_types=("function_definition",), class_types=("class_definition",)
    )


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
            if k is not None and v is not None and k.text:
                key = k.text.decode("utf-8", errors="ignore")
                if key:
                    kw[key] = v
        elif child.type != "comment":
            pos.append(child)
    return pos, kw


def iter_params(fn_node: Node, src: bytes) -> list[tuple[str, str]]:
    """Return ordered (name, clean_type_or_empty) pairs for a function_definition node."""
    params_n = fn_node.child_by_field_name("parameters")
    if params_n is None:
        return []
    out: list[tuple[str, str]] = []
    for param in params_n.named_children:
        if param.type == "identifier":
            out.append((node_text(param, src), ""))
        elif param.type in ("default_parameter", "typed_parameter", "typed_default_parameter"):
            name = ""
            for ch in param.named_children:
                if ch.type == "identifier":
                    name = node_text(ch, src)
                    break
            if not name:
                continue
            type_node = (
                param.child_by_field_name("type")
                if param.type in ("typed_parameter", "typed_default_parameter")
                else None
            )
            type_str = clean_type_annotation(node_text(type_node, src)) if type_node else ""
            out.append((name, type_str))
    return out


def param_names(fn_node: Node, src: bytes) -> list[str]:
    return [name for name, _ in iter_params(fn_node, src)]


def alias_target_name(alias_node: Node | None, src: bytes) -> str:
    if alias_node is None:
        return ""
    target = alias_node.named_children[0] if alias_node.named_children else alias_node
    return node_text(target, src) if target.type == "identifier" else ""


def iter_dict_literal_entries(
    dict_node: Node,
    src: bytes,
    prefix: str = "",
    *,
    splat_vars: list[str] | None = None,
) -> list[tuple[str, Node]]:
    """Flatten nested dictionary literals into (dotted_key, leaf_value_node) pairs."""
    entries: list[tuple[str, Node]] = []
    for pair in dict_node.named_children:
        if pair.type == "dictionary_splat" and splat_vars is not None:
            for child in pair.named_children:
                if child.type == "identifier":
                    splat_vars.append(node_text(child, src))
            continue
        if pair.type != "pair":
            continue
        key = quoted_field_text(pair, "key", src)
        val = pair.child_by_field_name("value")
        if not key or val is None:
            continue
        full_key = f"{prefix}.{key}" if prefix else key
        if val.type == "dictionary":
            entries.extend(
                iter_dict_literal_entries(val, src, prefix=full_key, splat_vars=splat_vars)
            )
        else:
            entries.append((full_key, val))
    return entries


def unwrap_parens(node: Node | None) -> Node | None:
    cur = node
    while cur is not None and cur.type == "parenthesized_expression":
        if cur.named_children:
            cur = cur.named_children[0]
        else:
            return None
    return cur


def unwrap_await(node: Node | None) -> Node | None:
    cur = node
    while cur is not None and cur.type in ("parenthesized_expression", "await"):
        if cur.named_children:
            cur = cur.named_children[0]
        else:
            return None
    return cur


def extract_literal_default(node: Node | None, src: bytes, consts: Mapping[str, str]) -> str:
    """Extract a static string/numeric/boolean/None literal default, or empty string."""
    if node is None:
        return ""
    static_val = eval_string_expr(node, src, consts)
    if static_val is not None:
        return static_val
    if node.type in ("integer", "float", "true", "false", "none"):
        return node_text(node, src)
    if (
        node.type == "unary_operator"
        and node.named_children
        and node.named_children[0].type in ("integer", "float")
    ):
        return node_text(node, src)
    return ""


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


def unwind_call_chain(call_node: Node, src: bytes) -> tuple[Node, list[CallStep]]:
    """Unwind root.m1(...).m2(...) into (root_node, [(m1, call1, pos1, kw1), ...])."""
    steps: list[CallStep] = []
    cur: Node = call_node
    while cur.type == "call":
        fn_node = cur.child_by_field_name("function")
        pos, kw = call_args(cur)
        if fn_node is not None and fn_node.type == "attribute":
            attr = field_text(fn_node, "attribute", src)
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
    parts: list[str] = []
    stack: list[Node] = [node]
    while stack:
        cur = stack.pop()
        if cur.type == "parenthesized_expression":
            if not cur.named_children:
                return None
            stack.append(cur.named_children[0])
        elif cur.type == "string":
            if is_fstring(cur):
                return None
            parts.append(quoted_text(cur, src))
        elif cur.type == "concatenated_string":
            for ch in reversed(cur.named_children):
                stack.append(ch)
        elif cur.type == "binary_operator":
            op = cur.child_by_field_name("operator")
            left_n = cur.child_by_field_name("left")
            right_n = cur.child_by_field_name("right")
            if op is None or node_text(op, src) != "+" or left_n is None or right_n is None:
                return None
            stack.append(right_n)
            stack.append(left_n)
        elif cur.type == "identifier" and consts is not None:
            val = consts.get(node_text(cur, src))
            if val is None:
                return None
            parts.append(val)
        else:
            return None
    return "".join(parts)


@dataclass(slots=True)
class ImportMap:
    symbols: dict[str, tuple[str, str]] = field(
        default_factory=dict
    )  # local -> (module, orig_name)
    module_aliases: dict[str, str] = field(default_factory=dict)  # alias -> full_module
    star_modules: list[str] = field(default_factory=list)
    all_modules: set[str] = field(default_factory=set)
    _pkg_prefixes: set[str] = field(default_factory=set)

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

    def has_any_package(self, pkgs: Iterable[str]) -> bool:
        return any(pkg in self._pkg_prefixes for pkg in pkgs)


def rel_path_to_modules(rel_path: str) -> tuple[str, ...]:
    """Convert a repo-relative Python file path to candidate module import paths."""
    p = Path(rel_path).with_suffix("")
    parts = list(p.parts)
    if not parts:
        return ()
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return ()
    mods: list[str] = [".".join(parts)]
    if len(parts) >= 2 and parts[0] == "src":
        mods.append(".".join(parts[1:]))
    return tuple(dict.fromkeys(m for m in mods if m))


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


def _add_import_statement(node: Node, src: bytes, imap: ImportMap) -> None:
    for child in node.named_children:
        if child.type == "dotted_name":
            mod = node_text(child, src)
            imap.all_modules.add(mod)
            if "." not in mod:
                imap.module_aliases[mod] = mod
        elif child.type == "aliased_import":
            name_node = child.child_by_field_name("name")
            alias_node = child.child_by_field_name("alias")
            if name_node is not None:
                mod = node_text(name_node, src)
                imap.all_modules.add(mod)
                if alias_node is not None:
                    imap.module_aliases[node_text(alias_node, src)] = mod


def _add_import_from_statement(node: Node, src: bytes, rel_path: str, imap: ImportMap) -> None:
    mod_node = node.child_by_field_name("module_name")
    raw_mod = node_text(mod_node, src) if mod_node is not None else ""
    dots = 0
    if raw_mod.startswith("."):
        dots = len(raw_mod) - len(raw_mod.lstrip("."))
        raw_mod = raw_mod.lstrip(".")
    full_mod = _resolve_relative_module(rel_path, dots, raw_mod)
    if full_mod:
        imap.all_modules.add(full_mod)
    for child in node.named_children:
        if child == mod_node:
            continue
        if child.type == "wildcard_import":
            if full_mod and full_mod not in imap.star_modules:
                imap.star_modules.append(full_mod)
        elif child.type in ("dotted_name", "identifier"):
            sym = node_text(child, src)
            imap.symbols[sym] = (full_mod, sym)
        elif child.type == "aliased_import":
            name_node = child.child_by_field_name("name")
            alias_node = child.child_by_field_name("alias")
            if name_node is not None and alias_node is not None:
                imap.symbols[node_text(alias_node, src)] = (
                    full_mod,
                    node_text(name_node, src),
                )


def parse_imports(tree: Tree, src: bytes, rel_path: str) -> ImportMap:
    imports = ImportMap()
    stack: list[Node] = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "import_statement":
            _add_import_statement(node, src, imports)
        elif node.type == "import_from_statement":
            _add_import_from_statement(node, src, rel_path, imports)
        elif node.type in _IMPORT_CONTAINERS:
            for child in reversed(node.named_children):
                stack.append(child)
    imports.finalize()
    return imports


def clean_type_annotation(text: str) -> str:
    """Extract primary class name from type annotation like 'Optional[Order]' or 'Order | None'."""
    t = strip_quotes(text.strip())
    for _ in range(4):
        prev = t
        if "|" in t:
            parts = [strip_quotes(p.strip()) for p in t.split("|") if p.strip() != "None"]
            t = parts[0] if parts else t
        m = re.match(
            r"^(?:Optional|Union|Annotated|List|list|Sequence|Iterable|Set|set|QuerySet|Manager)\[(.+)\]$",
            t,
        )
        if m:
            inner = m.group(1)
            if t.startswith("Union["):
                args = [a.strip() for a in inner.split(",") if a.strip() != "None"]
                t = strip_quotes(args[0]) if args else strip_quotes(inner)
            else:
                t = strip_quotes(inner.split(",")[0].strip())
        if t == prev:
            break
    return t.split(".")[-1].strip()


def extract_generic_type_arg(
    node: Node | None,
    container_names: Iterable[str],
    src: bytes,
) -> str:
    """Extract the inner type argument name from Container[T] or Container['T'] AST nodes."""
    if node is None:
        return ""
    targets = set(container_names)
    for cur in walk(node):
        if cur.type == "subscript":
            val = cur.child_by_field_name("value")
            sub = cur.child_by_field_name("subscript")
            if (
                val is not None
                and sub is not None
                and node_text(val, src).split(".")[-1] in targets
            ):
                return strip_quotes(node_text(sub, src)).split(".")[-1].strip()
        elif cur.type == "generic_type":
            named = cur.named_children
            if len(named) >= 2 and node_text(named[0], src).split(".")[-1] in targets:
                type_param = named[1]
                if type_param.named_children:
                    inner = type_param.named_children[0]
                    return strip_quotes(node_text(inner, src)).split(".")[-1].strip()
    return ""


def extract_from_queryset_arg(superclasses: Node | None, src: bytes) -> str:
    """Extract QS from Manager.from_queryset(QS) in a class superclasses AST node."""
    if superclasses is None:
        return ""
    for cur in walk(superclasses):
        if cur.type != "call":
            continue
        if callee_text(cur, src).split(".")[-1] == "from_queryset":
            pos_args, _ = call_args(cur)
            if pos_args and pos_args[0].type in ("identifier", "attribute"):
                return node_text(pos_args[0], src).strip()
    return ""


def sub_format_fields(
    template: str,
    resolve_pos: Callable[[int, int], str | None],
    resolve_kw: Callable[[str, int], str | None],
) -> str:
    """Substitute {}, {0}, and {key} placeholders in template."""
    auto_idx = 0

    def _rep(match: re.Match[str]) -> str:
        nonlocal auto_idx
        field_key = match.group(1).split("!", 1)[0].split(":", 1)[0].strip()
        start = match.start()
        val: str | None = None
        if field_key == "":
            val = resolve_pos(auto_idx, start)
            auto_idx += 1
        elif field_key.isdigit():
            val = resolve_pos(int(field_key), start)
        else:
            val = resolve_kw(field_key, start)
        return val if val is not None else match.group(0)

    return re.sub(r"\{([^}]*)\}", _rep, template)


def sub_percent_fields(
    template: str,
    right_node: Node,
    src: bytes,
    resolve_arg: Callable[[Node | None, int, str], str | None],
    *,
    resolve_missing: bool = False,
) -> str:
    """Substitute %s/%(key)s placeholders in template using a dict, tuple, or single RHS."""
    if right_node.type == "dictionary":
        kw_map = dict(iter_dict_literal_entries(right_node, src))

        def _rep_kw(match: re.Match[str]) -> str:
            key = match.group(1)
            if key not in kw_map and not resolve_missing:
                return match.group(0)
            val = resolve_arg(kw_map.get(key), match.start(), key)
            return val if val is not None else match.group(0)

        return re.sub(r"%\(([^)]+)\)[sdfr]", _rep_kw, template)

    items = list(right_node.named_children) if right_node.type == "tuple" else [right_node]
    idx = 0

    def _rep_pos(match: re.Match[str]) -> str:
        nonlocal idx
        if idx >= len(items) and not resolve_missing:
            idx += 1
            return match.group(0)
        arg = items[idx] if idx < len(items) else None
        idx += 1
        val = resolve_arg(arg, match.start(), "")
        return val if val is not None else match.group(0)

    return re.sub(r"%[sdfr]", _rep_pos, template)


@dataclass(slots=True)
class FunctionScope:
    """Per-function (or module) local variable, parameter type, and constant tracking."""

    param_types: dict[str, str] = field(default_factory=dict)
    var_exprs: dict[str, list[Node]] = field(default_factory=dict)
    var_strings: dict[str, str] = field(default_factory=dict)
    var_augments: dict[str, list[Node]] = field(default_factory=dict)
    for_iterables: dict[str, Node] = field(default_factory=dict)
    list_strings: dict[str, list[str]] = field(default_factory=dict)
    except_types: dict[str, str] = field(default_factory=dict)


def _extract_str_list(node: Node, src: bytes, lookup: Mapping[str, str]) -> list[str]:
    items: list[str] = []
    if node.type in ("list", "tuple"):
        for ch in node.named_children:
            s = eval_string_expr(ch, src, lookup)
            if s is not None:
                items.append(s)
    return items


def _collect_param_types(scope_node: Node, src: bytes, scope: FunctionScope) -> None:
    if scope_node.type != "function_definition":
        return
    for name, type_str in iter_params(scope_node, src):
        if type_str:
            scope.param_types[name] = type_str


def _record_assignment(
    node: Node, src: bytes, scope: FunctionScope, lookup: ChainMap[str, str]
) -> None:
    left = node.child_by_field_name("left")
    right = node.child_by_field_name("right")
    type_node = node.child_by_field_name("type")
    if left is not None and left.type == "identifier":
        var_name = node_text(left, src)
        if type_node is not None:
            scope.param_types[var_name] = clean_type_annotation(node_text(type_node, src))
        if right is None:
            return
        scope.var_exprs.setdefault(var_name, []).append(right)
        scope.var_augments.pop(var_name, None)
        string_val = eval_string_expr(right, src, lookup)
        if string_val is not None:
            scope.var_strings[var_name] = string_val
        elif right.type in ("list", "tuple"):
            scope.var_strings.pop(var_name, None)
            items = _extract_str_list(right, src, lookup)
            if items:
                scope.list_strings[var_name] = items
        else:
            scope.var_strings.pop(var_name, None)
        return

    # Track the first unpacked identifier (e.g. obj, created = Model.objects.get_or_create(...))
    if (
        left is not None
        and left.type in ("pattern_list", "tuple_pattern")
        and left.named_children
        and right is not None
    ):
        first = left.named_children[0]
        if first.type == "identifier":
            scope.var_exprs.setdefault(node_text(first, src), []).append(right)


def _record_augmented_assignment(
    node: Node, src: bytes, scope: FunctionScope, lookup: ChainMap[str, str]
) -> None:
    left = node.child_by_field_name("left")
    right = node.child_by_field_name("right")
    if left is None or left.type != "identifier" or right is None:
        return
    op_node = node.child_by_field_name("operator")
    op_text = node_text(op_node, src) if op_node is not None else "+="
    var_name = node_text(left, src)
    if op_text == "+=":
        scope.var_augments.setdefault(var_name, []).append(right)
        if var_name in scope.var_strings:
            added_str = eval_string_expr(right, src, lookup)
            if added_str is not None:
                scope.var_strings[var_name] += added_str
            else:
                scope.var_strings.pop(var_name, None)
    items = _extract_str_list(right, src, lookup)
    if items:
        scope.list_strings.setdefault(var_name, []).extend(items)


def _record_named_expression(
    node: Node, src: bytes, scope: FunctionScope, lookup: ChainMap[str, str]
) -> None:
    name_node = node.child_by_field_name("name")
    value_node = node.child_by_field_name("value")
    if name_node is None or name_node.type != "identifier" or value_node is None:
        return
    var_name = node_text(name_node, src)
    scope.var_exprs.setdefault(var_name, []).append(value_node)
    string_val = eval_string_expr(value_node, src, lookup)
    if string_val is not None:
        scope.var_strings[var_name] = string_val


def _record_as_pattern(node: Node, src: bytes, scope: FunctionScope) -> None:
    alias_node = node.child_by_field_name("alias")
    if alias_node is None or not node.named_children:
        return
    var_name = alias_target_name(alias_node, src)
    if var_name:
        scope.var_exprs.setdefault(var_name, []).append(node.named_children[0])


def _record_except_clause(node: Node, src: bytes, scope: FunctionScope) -> None:
    err_type = ""
    err_var = ""
    for child in node.named_children:
        if child.type in ("identifier", "attribute") and not err_type:
            err_type = node_text(child, src).split(".")[-1]
        elif child.type == "as_pattern":
            if child.named_children:
                err_type = node_text(child.named_children[0], src).split(".")[-1]
            err_var = alias_target_name(child.child_by_field_name("alias"), src)
    if err_type and err_var:
        scope.except_types[err_var] = err_type


def _record_list_mutation(
    node: Node, src: bytes, scope: FunctionScope, lookup: ChainMap[str, str]
) -> None:
    fn_node = node.child_by_field_name("function")
    if fn_node is None or fn_node.type != "attribute":
        return
    attr = field_text(fn_node, "attribute", src)
    obj_node = fn_node.child_by_field_name("object")
    if attr not in ("append", "extend") or obj_node is None or obj_node.type != "identifier":
        return
    pos_args, _ = call_args(node)
    if not pos_args:
        return
    var_name = node_text(obj_node, src)
    if attr == "append":
        item = eval_string_expr(pos_args[0], src, lookup)
        if item is not None:
            scope.list_strings.setdefault(var_name, []).append(item)
        return
    items = _extract_str_list(pos_args[0], src, lookup)
    if items:
        scope.list_strings.setdefault(var_name, []).extend(items)


def collect_scope(scope_node: Node, src: bytes, module_consts: Mapping[str, str]) -> FunctionScope:
    """Collect parameter type annotations and local variable assignments for a function/module."""
    scope = FunctionScope()
    base_consts = (
        module_consts if isinstance(module_consts, MutableMapping) else dict(module_consts)
    )
    lookup: ChainMap[str, str] = ChainMap(scope.var_strings, base_consts)
    _collect_param_types(scope_node, src, scope)

    # Walk direct body (do not descend into nested function/class definitions)
    for cur in walk_scope(scope_node):
        if cur.type == "assignment":
            _record_assignment(cur, src, scope, lookup)
        elif cur.type == "augmented_assignment":
            _record_augmented_assignment(cur, src, scope, lookup)
        elif cur.type == "named_expression":
            _record_named_expression(cur, src, scope, lookup)
        elif cur.type == "for_statement":
            left = cur.child_by_field_name("left")
            right = cur.child_by_field_name("right")
            if left is not None and left.type == "identifier" and right is not None:
                scope.for_iterables[node_text(left, src)] = right
        elif cur.type == "as_pattern":
            _record_as_pattern(cur, src, scope)
        elif cur.type == "except_clause":
            _record_except_clause(cur, src, scope)
        elif cur.type == "call":
            _record_list_mutation(cur, src, scope, lookup)
    return scope


class ScopeCache:
    """Lazy per-function FunctionScope cache with module-level fallback bindings."""

    def __init__(self, tree: Tree, src: bytes, consts: Mapping[str, str]) -> None:
        self._tree = tree
        self._src = src
        self._consts = consts
        self._mod_scope = collect_scope(tree.root_node, src, consts)
        self._cache: dict[tuple[str, int], FunctionScope] = {
            (tree.root_node.type, tree.root_node.start_byte): self._mod_scope
        }

    def get(self, node: Node) -> FunctionScope:
        scope_node = enclosing_scope_node(node) or self._tree.root_node
        scope_id = (scope_node.type, scope_node.start_byte)
        if scope_id in self._cache:
            return self._cache[scope_id]
        fn_scope = collect_scope(scope_node, self._src, self._consts)
        pnames = set(param_names(scope_node, self._src))
        for k, v in self._mod_scope.var_exprs.items():
            if k not in pnames and k not in fn_scope.var_exprs:
                fn_scope.var_exprs[k] = list(v)
        for k, s in self._mod_scope.var_strings.items():
            if k not in pnames and k not in fn_scope.var_strings and k not in fn_scope.var_exprs:
                fn_scope.var_strings[k] = s
        for k, items in self._mod_scope.list_strings.items():
            if k not in pnames and k not in fn_scope.list_strings:
                fn_scope.list_strings[k] = list(items)
        for k, t in self._mod_scope.param_types.items():
            if k not in pnames and k not in fn_scope.param_types:
                fn_scope.param_types[k] = t
        self._cache[scope_id] = fn_scope
        return fn_scope
