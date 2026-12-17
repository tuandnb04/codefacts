"""Extract config_reads from Python env vars, config libraries, and mounted secret files."""

from collections.abc import Mapping

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    attr_parts,
    call_args,
    callee_text,
    eval_string_expr,
    field_text,
    iter_assignments,
    iter_dict_literal_entries,
    named_assignment,
    node_text,
    quoted_text,
    unwrap_assignment,
    walk,
)
from codefacts.languages.python.constants import (
    CONFIG_LIB_MODULES,
    DJANGO_URL_CONFIG_FUNCS,
)
from codefacts.languages.python.indexing import RepoIndex
from codefacts.languages.python.indexing.models import EnvWrapperSpec
from codefacts.languages.python.patterns import (
    is_environs_ctor,
    is_mounted_config_open,
    is_os_env_call,
    is_os_environ,
    is_starlette_or_decouple_ctor,
)
from codefacts.schema import ConfigRead

_ENVIRONS_METHODS = frozenset(
    {
        "str",
        "int",
        "bool",
        "float",
        "list",
        "dict",
        "tuple",
        "bytes",
        "json",
        "url",
        "path",
        "uuid",
        "decimal",
        "datetime",
        "date",
        "time",
        "timedelta",
        "enum",
        "log_level",
        "raw",
        "get_value",
    }
)
_DJANGO_ENVIRON_URL_METHODS: dict[str, str] = {
    "db": "DATABASE_URL",
    "db_url": "DATABASE_URL",
    "cache": "CACHE_URL",
    "cache_url": "CACHE_URL",
    "email": "EMAIL_URL",
    "email_url": "EMAIL_URL",
    "search_url": "SEARCH_URL",
}


def _extract_default_str(node: Node | None, src: bytes, consts: Mapping[str, str]) -> str:
    """Extract a clean string representation for literal/constant config defaults."""
    if node is None:
        return ""
    sval = eval_string_expr(node, src, consts)
    if sval is not None:
        return sval
    if node.type in ("integer", "float", "true", "false", "none"):
        return node_text(node, src)
    if (
        node.type == "unary_operator"
        and node.named_children
        and node.named_children[0].type in ("integer", "float")
    ):
        return node_text(node, src)
    return ""


def _assigned_name(node: Node, src: bytes, consts: Mapping[str, str] | None = None) -> str:
    """Walk up through wrappers, type annotations, and dict pairs to find target name."""
    cur = node
    for _ in range(10):
        parent = cur.parent
        if parent is None:
            break
        if parent.type == "assignment":
            left = parent.child_by_field_name("left")
            if left is not None and left.type == "identifier":
                return node_text(left, src)
            return ""
        if parent.type == "pair":
            key_node = parent.child_by_field_name("key")
            key_text = quoted_text(key_node, src) if key_node is not None else ""
            if (
                key_node is not None
                and key_node.type == "identifier"
                and consts
                and key_text in consts
            ):
                key_text = consts[key_text]
            grandparent = parent.parent
            if grandparent is not None and grandparent.type == "dictionary":
                great_grandparent = grandparent.parent
                if great_grandparent is not None and great_grandparent.type == "assignment":
                    dict_left = great_grandparent.child_by_field_name("left")
                    if dict_left is not None and dict_left.type == "identifier" and key_text:
                        return f"{node_text(dict_left, src)}.{key_text}"
            if key_text:
                return key_text
        if parent.type in (
            "argument_list",
            "call",
            "attribute",
            "parenthesized_expression",
            "conditional_expression",
            "boolean_operator",
            "comparison_operator",
            "not_operator",
            "type",
        ):
            cur = parent
            continue
        break
    return ""


def _is_env_write(subscript_node: Node) -> bool:
    parent = subscript_node.parent
    if parent is None:
        return False
    if parent.type in ("assignment", "augmented_assignment"):
        return parent.child_by_field_name("left") == subscript_node
    return parent.type == "delete_statement"


def _if_body_reads_var(
    cmp_node: Node,
    var_name: str,
    src: bytes,
    imap: ImportMap,
    consts: Mapping[str, str],
) -> bool:
    """Return True if an `if 'VAR' in os.environ:` body reads os.environ['VAR'] or os.getenv."""
    cur: Node | None = cmp_node.parent
    while cur is not None and cur.type in (
        "boolean_operator",
        "not_operator",
        "parenthesized_expression",
    ):
        cur = cur.parent
    if cur is None or cur.type != "if_statement":
        return False
    conseq = cur.child_by_field_name("consequence")
    if conseq is None:
        return False
    for sub in walk(conseq):
        if sub.type == "subscript":
            target_text = field_text(sub, "value", src)
            key_node = sub.child_by_field_name("subscript")
            if (
                is_os_environ(target_text, imap)
                and key_node is not None
                and eval_string_expr(key_node, src, consts) == var_name
            ):
                return True
        elif sub.type == "call":
            fn_node = sub.child_by_field_name("function")
            fn_text = node_text(fn_node, src)
            if is_os_env_call(fn_node, fn_text, imap, src):
                pos_args, kw_args = call_args(sub)
                arg_node = pos_args[0] if pos_args else kw_args.get("key")
                if arg_node is not None and eval_string_expr(arg_node, src, consts) == var_name:
                    return True
    return False


def _collect_config_clients(tree: Tree, src: bytes, imap: ImportMap) -> tuple[set[str], set[str]]:
    starlette_vars: set[str] = set()
    environs_vars: set[str] = set()
    for node in walk(tree.root_node):
        if node.type != "assignment":
            continue
        pair = named_assignment(node, src)
        if pair is None or pair[1].type != "call":
            continue
        lname, right = pair
        fn_text = callee_text(right, src)
        if is_starlette_or_decouple_ctor(fn_text, imap):
            starlette_vars.add(lname)
        elif is_environs_ctor(fn_text, imap):
            environs_vars.add(lname)
    for local_name, (mod, orig) in imap.symbols.items():
        if mod in CONFIG_LIB_MODULES and orig == "config":
            starlette_vars.add(local_name)
    return starlette_vars, environs_vars


def _extract_model_config_env_prefix(
    rhs: Node | None, src: bytes, consts: Mapping[str, str]
) -> str | None:
    if rhs is None:
        return None
    if rhs.type == "call":
        _, mc_kwargs = call_args(rhs)
        if "env_prefix" in mc_kwargs:
            return eval_string_expr(mc_kwargs["env_prefix"], src, consts)
    elif rhs.type == "dictionary":
        for k, v in iter_dict_literal_entries(rhs, src):
            if k == "env_prefix":
                return eval_string_expr(v, src, consts)
    return None


def _extract_pydantic_env_prefix(body: Node, src: bytes, consts: Mapping[str, str]) -> str:
    for stmt in body.named_children:
        if stmt.type == "class_definition" and field_text(stmt, "name", src) == "Config":
            config_body = stmt.child_by_field_name("body")
            if config_body is None:
                continue
            for config_expr in iter_assignments(config_body):
                if field_text(config_expr, "left", src) == "env_prefix":
                    val = eval_string_expr(config_expr.child_by_field_name("right"), src, consts)
                    return val if val is not None else ""
        else:
            expr = unwrap_assignment(stmt)
            if expr is not None and field_text(expr, "left", src) == "model_config":
                val = _extract_model_config_env_prefix(
                    expr.child_by_field_name("right"), src, consts
                )
                if val is not None:
                    return val
    return ""


def _parse_pydantic_field(
    stmt: Node,
    env_prefix: str,
    rel_path: str,
    src: bytes,
    consts: Mapping[str, str],
) -> ConfigRead | None:
    expr = unwrap_assignment(stmt)
    if expr is None:
        return None
    left = expr.child_by_field_name("left")
    if left is None or left.type != "identifier":
        return None
    field_name = node_text(left, src)
    if field_name == "model_config" or field_name.startswith("_"):
        return None

    right = expr.child_by_field_name("right")
    var_name = f"{env_prefix}{field_name.upper()}"
    if right is None:
        return ConfigRead(
            file=rel_path,
            line=stmt.start_point[0] + 1,
            name=field_name,
            variable=var_name,
            required=True,
            default="",
        )

    is_field_call = right.type == "call" and callee_text(right, src).split(".")[-1] == "Field"
    if not is_field_call:
        return ConfigRead(
            file=rel_path,
            line=stmt.start_point[0] + 1,
            name=field_name,
            variable=var_name,
            required=False,
            default=_extract_default_str(right, src, consts),
        )

    field_pos_args, field_kwargs = call_args(right)
    for alias_key in ("env", "validation_alias", "alias"):
        if alias_key in field_kwargs:
            alias_val = eval_string_expr(field_kwargs[alias_key], src, consts)
            if alias_val:
                var_name = alias_val
                break

    default_val = ""
    if "default" in field_kwargs:
        default_val = _extract_default_str(field_kwargs["default"], src, consts)
        required = False
    elif "default_factory" in field_kwargs:
        required = False
    elif field_pos_args and node_text(field_pos_args[0], src) != "...":
        default_val = _extract_default_str(field_pos_args[0], src, consts)
        required = False
    else:
        required = True

    return ConfigRead(
        file=rel_path,
        line=stmt.start_point[0] + 1,
        name=field_name,
        variable=var_name,
        required=required,
        default=default_val,
    )


def _extract_pydantic_settings(
    rel_path: str,
    tree: Tree,
    src: bytes,
    index: RepoIndex,
    consts: Mapping[str, str],
    out: list[ConfigRead],
    local_config_names: set[str],
) -> None:
    indexed_settings = index.config.pydantic_settings_classes_by_file.get(rel_path, set())
    for node in walk(tree.root_node):
        if node.type != "class_definition":
            continue
        cls_name = field_text(node, "name", src)
        is_settings = cls_name in indexed_settings or "BaseSettings" in field_text(
            node, "superclasses", src
        )
        if not is_settings:
            continue
        body = node.child_by_field_name("body")
        if body is None:
            continue
        env_prefix = _extract_pydantic_env_prefix(body, src, consts)
        for stmt in body.named_children:
            parsed = _parse_pydantic_field(stmt, env_prefix, rel_path, src, consts)
            if parsed is not None:
                out.append(parsed)
                local_config_names.add(parsed.name)


class _ConfigExtractor:
    def __init__(
        self,
        rel_path: str,
        tree: Tree,
        src: bytes,
        imap: ImportMap,
        index: RepoIndex,
        local_config_names: set[str],
    ) -> None:
        self.rel_path = rel_path
        self.tree = tree
        self.src = src
        self.imap = imap
        self.index = index
        self.local_config_names = local_config_names
        self.consts = index.resolve_consts_for_file(rel_path, imap)
        self.starlette_vars, self.environs_vars = _collect_config_clients(tree, src, imap)
        self.out: list[ConfigRead] = []

    def _record(
        self,
        line: int,
        name: str,
        variable: str,
        *,
        required: bool,
        default: str = "",
    ) -> None:
        self.out.append(
            ConfigRead(
                file=self.rel_path,
                line=line,
                name=name,
                variable=variable,
                required=required,
                default=default,
            )
        )
        self.local_config_names.add(name)

    def _record_env(
        self,
        node: Node,
        line: int,
        var: str,
        default_node: Node | None,
        *,
        default_required: bool,
    ) -> None:
        default = (
            _extract_default_str(default_node, self.src, self.consts)
            if default_node is not None
            else ""
        )
        required = False if default_node is not None else default_required
        name = _assigned_name(node, self.src, self.consts) or var
        self._record(line, name, var, required=required, default=default)

    def _handle_subscript(self, node: Node, line: int) -> None:
        target_text = field_text(node, "value", self.src)
        if not is_os_environ(target_text, self.imap) or _is_env_write(node):
            return
        subscript_node = node.child_by_field_name("subscript")
        var = eval_string_expr(subscript_node, self.src, self.consts)
        if var:
            self._record(
                line, _assigned_name(node, self.src, self.consts) or var, var, required=True
            )

    def _handle_comparison(self, node: Node, line: int) -> None:
        if len(node.named_children) < 2:
            return
        if not any(not ch.is_named and ch.type in ("in", "not in") for ch in node.children):
            return
        lhs, rhs = node.named_children[0], node.named_children[-1]
        if not is_os_environ(node_text(rhs, self.src), self.imap):
            return
        var = eval_string_expr(lhs, self.src, self.consts)
        if var and not _if_body_reads_var(node, var, self.src, self.imap, self.consts):
            self._record(
                line, _assigned_name(node, self.src, self.consts) or var, var, required=False
            )

    def _handle_env_wrapper_call(
        self,
        node: Node,
        line: int,
        func_text: str,
        pos_args: list[Node],
        kw_args: dict[str, Node],
    ) -> bool:
        env_hit = self.index.resolve_from_map(
            self.rel_path, func_text, self.index.config.env_wrappers_by_file, self.imap
        )
        if env_hit is None:
            return False
        spec: EnvWrapperSpec = env_hit[1]
        var_node = (
            pos_args[spec.var_param_idx]
            if spec.var_param_idx < len(pos_args)
            else kw_args.get(spec.var_param_name)
        )
        var = eval_string_expr(var_node, self.src, self.consts)
        if var:
            default_node = None
            if spec.default_param_idx is not None and spec.default_param_idx < len(pos_args):
                default_node = pos_args[spec.default_param_idx]
            elif spec.default_param_name and spec.default_param_name in kw_args:
                default_node = kw_args[spec.default_param_name]
            self._record_env(node, line, var, default_node, default_required=True)
        return True

    def _handle_environs_attr_call(
        self,
        node: Node,
        line: int,
        func_node: Node,
        pos_args: list[Node],
        kw_args: dict[str, Node],
    ) -> bool:
        obj_text, attr_text = attr_parts(func_node, self.src)
        if obj_text not in self.environs_vars:
            return False
        if attr_text in _ENVIRONS_METHODS:
            var_node = pos_args[0] if pos_args else kw_args.get("var")
            var = eval_string_expr(var_node, self.src, self.consts)
            if var:
                default_node = pos_args[1] if len(pos_args) > 1 else kw_args.get("default")
                self._record_env(node, line, var, default_node, default_required=True)
            return True
        if attr_text in _DJANGO_ENVIRON_URL_METHODS:
            var_node = pos_args[0] if pos_args else kw_args.get("var")
            var = (
                eval_string_expr(var_node, self.src, self.consts)
                or _DJANGO_ENVIRON_URL_METHODS[attr_text]
            )
            self._record_env(node, line, var, kw_args.get("default"), default_required=True)
            return True
        return False

    def _handle_call(self, node: Node, line: int) -> None:
        func_node = node.child_by_field_name("function")
        func_text = node_text(func_node, self.src)
        pos_args, kw_args = call_args(node)

        is_os_getenv = is_os_env_call(func_node, func_text, self.imap, self.src)
        is_starlette_or_decouple = (
            func_text in self.starlette_vars
            or func_text in self.environs_vars
            or (func_text == "decouple.config" and self.imap.has_package("decouple"))
        )
        if is_os_getenv or is_starlette_or_decouple:
            var_node = pos_args[0] if pos_args else kw_args.get("key")
            var = eval_string_expr(var_node, self.src, self.consts)
            if var:
                default_node = pos_args[1] if len(pos_args) > 1 else kw_args.get("default")
                self._record_env(
                    node, line, var, default_node, default_required=is_starlette_or_decouple
                )
            return

        if self._handle_env_wrapper_call(node, line, func_text, pos_args, kw_args):
            return

        if func_text in DJANGO_URL_CONFIG_FUNCS:
            var = "DATABASE_URL" if "database" in func_text else "CACHE_URL"
            if "env" in kw_args:
                env_var = eval_string_expr(kw_args["env"], self.src, self.consts)
                if env_var:
                    var = env_var
            self._record_env(node, line, var, kw_args.get("default"), default_required=True)
            return

        if func_node is not None and func_node.type == "attribute":
            if self._handle_environs_attr_call(node, line, func_node, pos_args, kw_args):
                return

        mounted_path = is_mounted_config_open(node, func_text, self.imap, self.src)
        if mounted_path is not None:
            name = _assigned_name(node, self.src, self.consts) or mounted_path.rsplit("/", 1)[-1]
            self._record(line, name, mounted_path, required=True)

    def extract(self) -> list[ConfigRead]:
        _extract_pydantic_settings(
            self.rel_path,
            self.tree,
            self.src,
            self.index,
            self.consts,
            self.out,
            self.local_config_names,
        )
        for node in walk(self.tree.root_node):
            line = node.start_point[0] + 1
            if node.type == "subscript":
                self._handle_subscript(node, line)
            elif node.type == "comparison_operator":
                self._handle_comparison(node, line)
            elif node.type == "call":
                self._handle_call(node, line)
        return self.out


def extract_config_reads(
    rel_path: str,
    tree: Tree,
    src: bytes,
    imap: ImportMap,
    index: RepoIndex,
    local_config_names: set[str],
) -> list[ConfigRead]:
    """Extract config_reads from env vars, config libraries, and mounted secret files."""
    return _ConfigExtractor(rel_path, tree, src, imap, index, local_config_names).extract()
