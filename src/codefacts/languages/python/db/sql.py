"""Raw SQL expression resolution and sqlglot delegation for Python DB extractors."""

import re
from collections import ChainMap

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    call_args,
    callee_text,
    eval_string_expr,
    is_fstring,
    sub_format_fields,
    sub_percent_fields,
    unwrap_parens,
)
from codefacts.languages.python.db.common import DbCallContext
from codefacts.sql_extract import extract_sql_facts
from codefacts.ts_utils import (
    node_text,
)

_MAX_SQL_RESOLVE_DEPTH = 4


def describe_unresolved_sql(expr_node: Node, call: DbCallContext, *, label: str = "SQL") -> str:
    if expr_node.type == "identifier":
        return f"Dynamic {label} from variable/parameter '{node_text(expr_node, call.src)}'"
    if expr_node.type == "attribute":
        return f"Dynamic {label} from attribute '{node_text(expr_node, call.src)}'"
    if expr_node.type == "call":
        return f"Dynamic {label} returned by '{callee_text(expr_node, call.src)}(...)'"
    return f"Dynamic {label} expression"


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
    return sub_percent_fields(
        template,
        right_node,
        call.src,
        lambda arg, start, _key: _sql_param_token(arg, template[:start], call, lookup),
        resolve_missing=True,
    )


def _substitute_sql_format(
    template: str,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    call: DbCallContext,
    lookup: ChainMap[str, str],
) -> str:
    return sub_format_fields(
        template,
        lambda idx, start: _sql_param_token(
            pos_args[idx] if idx < len(pos_args) else None, template[:start], call, lookup
        ),
        lambda key, start: _sql_param_token(kw_args.get(key), template[:start], call, lookup),
    )


def resolve_sql_expr(node: Node, call: DbCallContext) -> str | None:
    """Resolve a SQL string expression across constants, locals, f-strings, and sql_builders."""
    lookup = call.consts.new_child(call.scope.var_strings)
    return _resolve_sql_node(node, call, lookup, depth=0)


def _resolve_sql_node(
    node: Node, call: DbCallContext, lookup: ChainMap[str, str], *, depth: int = 0
) -> str | None:
    if depth > _MAX_SQL_RESOLVE_DEPTH:
        return None
    cur = unwrap_parens(node)
    if cur is None:
        return None
    static_val = eval_string_expr(cur, call.src, lookup)
    if static_val is not None:
        return static_val
    if cur.type == "identifier":
        var_name = node_text(cur, call.src)
        augments = call.scope.var_augments.get(var_name, [])
        for rhs in reversed(call.scope.var_exprs.get(var_name, [])):
            base_res = _resolve_sql_node(rhs, call, lookup, depth=depth + 1)
            if base_res is None:
                continue
            if not augments:
                return base_res
            sql_parts = [base_res]
            for aug_node in augments:
                aug_res = _resolve_sql_node(aug_node, call, lookup, depth=depth + 1)
                if aug_res is not None:
                    sql_parts.append(aug_res)
            return "".join(sql_parts)
        return None
    if cur.type == "concatenated_string":
        concat_parts: list[str] = []
        for ch in cur.named_children:
            sub = _resolve_sql_node(ch, call, lookup, depth=depth + 1)
            if sub is None:
                return None
            concat_parts.append(sub)
        return "".join(concat_parts)
    if cur.type == "binary_operator":
        op = cur.child_by_field_name("operator")
        op_text = node_text(op, call.src) if op is not None else ""
        left_node = cur.child_by_field_name("left")
        right_node = cur.child_by_field_name("right")
        if op_text == "+" and left_node is not None and right_node is not None:
            left_sql = _resolve_sql_node(left_node, call, lookup, depth=depth + 1)
            right_sql = _resolve_sql_node(right_node, call, lookup, depth=depth + 1)
            if left_sql is not None and right_sql is not None:
                return left_sql + right_sql
            return None
        if op_text == "%" and left_node is not None:
            template = _resolve_sql_node(left_node, call, lookup, depth=depth + 1)
            if template is not None:
                return _substitute_sql_percent(template, right_node, call, lookup)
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
            obj_node = fn_node.child_by_field_name("object")
            if obj_node is not None:
                template = _resolve_sql_node(obj_node, call, lookup, depth=depth + 1)
                if template is not None:
                    pos_args, kw_args = call_args(cur)
                    return _substitute_sql_format(template, pos_args, kw_args, call, lookup)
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
                return _resolve_sql_node(pos[0], call, lookup, depth=depth + 1)
    return None


def extract_sql(sql_text: str, call: DbCallContext) -> None:
    """Parse a SQL query with sqlglot and emit per-table DbAccess facts."""
    accesses, unresolved = extract_sql_facts(
        sql_text, file=call.rel_path, line=call.line, function=call.fn, ctx=call.ctx
    )
    call.accesses.extend(accesses)
    call.unresolved.extend(unresolved)
