"""Raw SQL expression resolution and sqlglot delegation for Python DB extractors."""

import re
from collections import ChainMap

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    call_args,
    callee_text,
    describe_dynamic_expr,
    eval_string_expr,
    is_fstring,
    iter_dict_literal_entries,
    node_text,
    unwrap_parens,
)
from codefacts.languages.python.db.common import DbCallContext
from codefacts.sql_extract import extract_sql_facts

_MAX_SQL_RESOLVE_DEPTH = 4


def describe_unresolved_sql(expr_node: Node, call: DbCallContext, *, label: str = "SQL") -> str:
    return describe_dynamic_expr(
        expr_node,
        call.src,
        subject=f"Dynamic {label}",
        var_prefix="from variable/parameter",
    )


def _sql_param_token(
    arg_node: Node | None, preceding: str, call: DbCallContext, lookup: ChainMap[str, str]
) -> str:
    if preceding.endswith(("'", '"')):
        return "__param__"
    if arg_node is not None:
        static_val = eval_string_expr(arg_node, call.src, lookup)
        if static_val and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", static_val):
            return static_val
    return ":__param__"


def _substitute_sql_percent(
    template: str, right_node: Node | None, call: DbCallContext, lookup: ChainMap[str, str]
) -> str | None:
    if right_node is None:
        return None
    if right_node.type == "dictionary":
        kw_map = dict(iter_dict_literal_entries(right_node, call.src))

        def _rep_kw(m: re.Match[str]) -> str:
            return _sql_param_token(kw_map.get(m.group(1)), template[: m.start()], call, lookup)

        return re.sub(r"%\(([^)]+)\)[sdfr]", _rep_kw, template)

    items = list(right_node.named_children) if right_node.type == "tuple" else [right_node]
    idx = 0

    def _rep_pos(m: re.Match[str]) -> str:
        nonlocal idx
        arg = items[idx] if idx < len(items) else None
        idx += 1
        return _sql_param_token(arg, template[: m.start()], call, lookup)

    return re.sub(r"%[sdfr]", _rep_pos, template)


def _substitute_sql_format(
    template: str,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    call: DbCallContext,
    lookup: ChainMap[str, str],
) -> str:
    auto_idx = 0

    def _rep(m: re.Match[str]) -> str:
        nonlocal auto_idx
        field_key = m.group(1).split("!", 1)[0].split(":", 1)[0].strip()
        arg: Node | None = None
        if field_key == "":
            if auto_idx < len(pos_args):
                arg = pos_args[auto_idx]
                auto_idx += 1
        elif field_key.isdigit():
            pos_i = int(field_key)
            if pos_i < len(pos_args):
                arg = pos_args[pos_i]
        elif field_key in kw_args:
            arg = kw_args[field_key]
        return _sql_param_token(arg, template[: m.start()], call, lookup)

    return re.sub(r"\{([^}]*)\}", _rep, template)


def resolve_sql_expr(node: Node, call: DbCallContext, *, depth: int = 0) -> str | None:
    """Resolve a SQL string expression across constants, locals, f-strings, and sql_builders."""
    if depth > _MAX_SQL_RESOLVE_DEPTH:
        return None
    cur = unwrap_parens(node)
    if cur is None:
        return None
    lookup = ChainMap(call.scope.var_strings, dict(call.consts))
    static_val = eval_string_expr(cur, call.src, lookup)
    if static_val is not None:
        return static_val
    if cur.type == "identifier":
        var_name = node_text(cur, call.src)
        augments = call.scope.var_augments.get(var_name, [])
        for rhs in reversed(call.scope.var_exprs.get(var_name, [])):
            base_res = resolve_sql_expr(rhs, call, depth=depth + 1)
            if base_res is None:
                continue
            if not augments:
                return base_res
            sql_parts = [base_res]
            for aug_node in augments:
                aug_res = resolve_sql_expr(aug_node, call, depth=depth + 1)
                if aug_res is not None:
                    sql_parts.append(aug_res)
            return "".join(sql_parts)
        return None
    if cur.type == "concatenated_string":
        c_parts: list[str] = []
        for ch in cur.named_children:
            sub = resolve_sql_expr(ch, call, depth=depth + 1)
            if sub is None:
                return None
            c_parts.append(sub)
        return "".join(c_parts)
    if cur.type == "binary_operator":
        op = cur.child_by_field_name("operator")
        op_text = node_text(op, call.src) if op is not None else ""
        left_n = cur.child_by_field_name("left")
        right_n = cur.child_by_field_name("right")
        if op_text == "+" and left_n is not None and right_n is not None:
            left_s = resolve_sql_expr(left_n, call, depth=depth + 1)
            right_s = resolve_sql_expr(right_n, call, depth=depth + 1)
            return (left_s + right_s) if (left_s is not None and right_s is not None) else None
        if op_text == "%" and left_n is not None:
            tmpl = resolve_sql_expr(left_n, call, depth=depth + 1)
            if tmpl is not None:
                return _substitute_sql_percent(tmpl, right_n, call, lookup)
        return None
    if is_fstring(cur):
        parts: list[str] = []
        for ch in cur.children:
            if ch.type == "string_content":
                parts.append(node_text(ch, call.src))
            elif ch.type == "interpolation":
                preceding = "".join(parts)
                expr = ch.child_by_field_name("expression")
                parts.append(_sql_param_token(expr, preceding, call, lookup))
        return "".join(parts)
    if cur.type == "call":
        fn_node = cur.child_by_field_name("function")
        fn_ref = callee_text(cur, call.src)
        fn_short = fn_ref.split(".")[-1]
        if fn_node is not None and fn_node.type == "attribute" and fn_short == "format":
            obj_n = fn_node.child_by_field_name("object")
            if obj_n is not None:
                tmpl = resolve_sql_expr(obj_n, call, depth=depth + 1)
                if tmpl is not None:
                    pos_a, kw_a = call_args(cur)
                    return _substitute_sql_format(tmpl, pos_a, kw_a, call, lookup)
        if call.rel_path:
            builder_hit = call.index.resolve_from_map(
                call.rel_path, fn_ref, call.index.orm.sql_builders_by_file, call.imap
            )
            if builder_hit is not None:
                return builder_hit[1]
        sym_mod, sym_orig = call.imap.symbols.get(fn_ref, ("", ""))
        if fn_short == "text" or (
            "." not in fn_ref
            and (sym_mod == "sqlalchemy" or sym_mod.startswith("sqlalchemy."))
            and sym_orig == "text"
        ):
            pos, _ = call_args(cur)
            if pos:
                return resolve_sql_expr(pos[0], call, depth=depth + 1)
    return None


def extract_sql(sql_text: str, call: DbCallContext) -> None:
    """Parse a SQL query with sqlglot and emit per-table DbAccess facts."""
    accesses, unresolved = extract_sql_facts(
        sql_text, file=call.rel_path, line=call.line, function=call.fn, ctx=call.ctx
    )
    call.accesses.extend(accesses)
    call.unresolved.extend(unresolved)
