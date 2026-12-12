"""Function/class wrapper, SDK factory, SQL builder, and HTTP client indexing."""

from __future__ import annotations

import re
from collections import ChainMap

from tree_sitter import Node, Tree

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    collect_scope,
    enclosing_class_name,
    eval_string_expr,
    node_text,
    parse_imports,
    strip_quotes,
    unwind_call_chain,
    walk,
)
from codefacts.languages.python.indexing.models import (
    DispatchWrapperSpec,
    EnvWrapperSpec,
    HttpWrapperSpec,
    RepoIndex,
    SdkFactorySpec,
    extract_dict_log_templates,
    param_names,
)
from codefacts.registry import get_sdk_specs

_DJANGO_TERMINAL_OPS = frozenset(
    {
        "create",
        "bulk_create",
        "update",
        "bulk_update",
        "delete",
        "get",
        "get_or_create",
        "update_or_create",
        "first",
        "last",
        "exists",
        "count",
        "aggregate",
        "in_bulk",
        "earliest",
        "latest",
        "values_list",
        "values",
    }
)
_HTTP_WRAPPER_LIBS = frozenset({"requests", "httpx", "aiohttp"})
_HTTP_WRAPPER_METHODS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "options", "request"}
)


def index_functions(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Index env_wrappers, dispatch_wrappers, qs_factories, log_helpers, sdk_factories, sql."""
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        active_specs = {
            sname: sp
            for sname, sp in specs.items()
            if any(imap.has_package(imp) for imp in sp.imports)
        }
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = node_text(node.child_by_field_name("name"), src)
            pnames = param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None:
                continue
            body_text = node_text(body, src)

            if pnames and ("os.environ" in body_text or "os.getenv" in body_text):
                for p_idx, pname in enumerate(pnames):
                    if pname in ("self", "cls"):
                        continue
                    if re.search(
                        rf"os\.(?:getenv|environ\.get)\(\s*{re.escape(pname)}\b", body_text
                    ) or re.search(rf"os\.environ\[\s*{re.escape(pname)}\s*\]", body_text):
                        def_idx = (
                            p_idx + 1
                            if p_idx + 1 < len(pnames) and "default" in pnames[p_idx + 1]
                            else None
                        )
                        idx.env_wrappers[fn_name] = EnvWrapperSpec(
                            name=fn_name,
                            var_param_idx=p_idx,
                            var_param_name=pname,
                            default_param_idx=def_idx,
                            default_param_name=pnames[def_idx] if def_idx is not None else None,
                        )
                        break

            if "getattr" in body_text or "api_call" in body_text:
                for call_n in walk(body):
                    if call_n.type != "call":
                        continue
                    fn_c = call_n.child_by_field_name("function")
                    if fn_c is not None and fn_c.type == "call":
                        inner_fn = node_text(fn_c.child_by_field_name("function"), src)
                        if inner_fn == "getattr":
                            gpos, _ = call_args(fn_c)
                            if len(gpos) >= 2:
                                o_txt = node_text(gpos[0], src)
                                m_txt = node_text(gpos[1], src)
                                if o_txt in pnames and m_txt in pnames:
                                    idx.dispatch_wrappers[fn_name] = DispatchWrapperSpec(
                                        name=fn_name,
                                        obj_param_idx=pnames.index(o_txt),
                                        method_param_idx=pnames.index(m_txt),
                                    )
                                    idx.dispatch_wrapper_names.add(fn_name)
                    elif fn_c is not None and fn_c.type == "attribute":
                        attr_c = node_text(fn_c.child_by_field_name("attribute"), src)
                        obj_c = node_text(fn_c.child_by_field_name("object"), src)
                        if attr_c == "api_call" and obj_c in pnames:
                            cpos, _ = call_args(call_n)
                            if cpos and cpos[0].type == "identifier":
                                ep_txt = node_text(cpos[0], src)
                                if ep_txt in pnames:
                                    idx.dispatch_wrappers[fn_name] = DispatchWrapperSpec(
                                        name=fn_name,
                                        obj_param_idx=pnames.index(obj_c),
                                        method_param_idx=pnames.index(ep_txt),
                                    )
                                    idx.dispatch_wrapper_names.add(fn_name)

            ret_type_n = node.child_by_field_name("return_type")
            is_method = bool(pnames and pnames[0] in ("self", "cls"))
            cls_scope_name = enclosing_class_name(node, src) if is_method else ""
            if ret_type_n is not None:
                rt_str = node_text(ret_type_n, src)
                if "QuerySet" in rt_str:
                    m_qs = re.search(r"QuerySet\[[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?\]", rt_str)
                    if m_qs and m_qs.group(1) in idx.django_models:
                        if is_method and cls_scope_name:
                            idx.class_qs_factories[(cls_scope_name, fn_name)] = m_qs.group(1)
                        else:
                            idx.qs_factories[fn_name] = m_qs.group(1)

            for ret in walk(body):
                if ret.type != "return_statement" or not ret.named_children:
                    continue
                rval = ret.named_children[0]
                if rval.type == "call":
                    rtext = node_text(rval, src)
                    if ".objects." in rtext:
                        after_obj = rtext.split(".objects.", 1)[1]
                        if not any(f".{op}(" in f".{after_obj}" for op in _DJANGO_TERMINAL_OPS):
                            m_name = rtext.split(".objects.", 1)[0].split(".")[-1].strip()
                            if m_name in idx.django_models:
                                if is_method and cls_scope_name:
                                    idx.class_qs_factories.setdefault(
                                        (cls_scope_name, fn_name), m_name
                                    )
                                else:
                                    idx.qs_factories.setdefault(fn_name, m_name)
                fn_scope = collect_scope(node, src, idx.global_constants)
                sval = eval_string_expr(
                    rval, src, ChainMap(fn_scope.var_strings, idx.global_constants)
                )
                if sval and re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", sval, re.IGNORECASE):
                    idx.sql_builders[fn_name] = sval
                if rval.type == "dictionary":
                    templates = extract_dict_log_templates(rval, src)
                    if templates:
                        idx.log_helpers[fn_name] = templates
                    continue
                if rval.type == "identifier":
                    rvar = node_text(rval, src)
                    for stmt_b in body.named_children:
                        if stmt_b.type == "expression_statement" and stmt_b.named_children:
                            ex_b = stmt_b.named_children[0]
                            if (
                                ex_b.type == "assignment"
                                and node_text(ex_b.child_by_field_name("left"), src) == rvar
                            ):
                                rhs_b = ex_b.child_by_field_name("right")
                                if rhs_b is not None and rhs_b.type == "dictionary":
                                    templates = extract_dict_log_templates(rhs_b, src)
                                    if templates:
                                        idx.log_helpers[fn_name] = templates
                                    break
                                if rhs_b is not None and rhs_b.type == "call" and active_specs:
                                    rfn = node_text(rhs_b.child_by_field_name("function"), src)
                                    rfn_short = rfn.split(".")[-1]
                                    for sname, sp in active_specs.items():
                                        if (
                                            rfn_short in sp.client_classes
                                            or rfn in sp.factory_funcs
                                            or rfn_short in sp.factory_funcs
                                        ):
                                            idx.sdk_factories[fn_name] = SdkFactorySpec(
                                                sdk_name=sname
                                            )
                                            break
                    continue
                if rval.type in ("tuple", "expression_list") and active_specs:
                    for elem in rval.named_children:
                        if elem.type != "identifier":
                            continue
                        evar = node_text(elem, src)
                        for stmt_b in body.named_children:
                            if stmt_b.type == "expression_statement" and stmt_b.named_children:
                                ex_b = stmt_b.named_children[0]
                                if (
                                    ex_b.type == "assignment"
                                    and node_text(ex_b.child_by_field_name("left"), src) == evar
                                ):
                                    rhs_b = ex_b.child_by_field_name("right")
                                    if rhs_b is not None and rhs_b.type == "call":
                                        rfn = node_text(rhs_b.child_by_field_name("function"), src)
                                        rfn_short = rfn.split(".")[-1]
                                        for sname, sp in active_specs.items():
                                            if (
                                                rfn_short in sp.client_classes
                                                or rfn in sp.factory_funcs
                                                or rfn_short in sp.factory_funcs
                                            ):
                                                idx.sdk_factories[fn_name] = SdkFactorySpec(
                                                    sdk_name=sname
                                                )
                                                break
                ret_calls = (
                    [rval]
                    if rval.type == "call"
                    else [
                        ch
                        for ch in rval.named_children
                        if ch.type == "call" and rval.type in ("tuple", "expression_list")
                    ]
                )
                for rc in ret_calls:
                    if not active_specs:
                        break
                    rfn = node_text(rc.child_by_field_name("function"), src)
                    rfn_short = rfn.split(".")[-1]
                    pos, _ = call_args(rc)
                    for sname, sp in active_specs.items():
                        if (
                            rfn_short in sp.client_classes
                            or rfn in sp.factory_funcs
                            or rfn_short in sp.factory_funcs
                        ):
                            svc_hint = ""
                            svc_param_idx: int | None = None
                            if pos and sname in ("boto3", "googleapiclient"):
                                if pos[0].type == "string":
                                    svc_hint = strip_quotes(node_text(pos[0], src))
                                elif pos[0].type == "identifier":
                                    arg_id = node_text(pos[0], src)
                                    if arg_id in pnames:
                                        svc_param_idx = pnames.index(arg_id)
                            idx.sdk_factories[fn_name] = SdkFactorySpec(
                                sdk_name=sname,
                                service_hint=svc_hint,
                                service_param_idx=svc_param_idx,
                            )
                            break


def index_class_attributes(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    idx: RepoIndex,
) -> None:
    """Populate class_attr_types, class_string_attrs, class_extra_fields, class_http_clients."""
    for rel_path, cls_node, src, _bases in raw_classes:
        imap = idx.imports_by_file.get(rel_path) or ImportMap()
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type == "expression_statement" and stmt.named_children:
                ex = stmt.named_children[0]
                if ex.type == "assignment":
                    left = ex.child_by_field_name("left")
                    type_n = ex.child_by_field_name("type")
                    right = ex.child_by_field_name("right")
                    if left is not None and left.type == "identifier":
                        aname = node_text(left, src)
                        if type_n is not None:
                            t_clean = (
                                node_text(type_n, src)
                                .split("|")[0]
                                .split("[")[-1]
                                .strip("]\"' ")
                                .split(".")[-1]
                            )
                            if t_clean:
                                idx.class_attr_types[(cname, aname)] = t_clean
                        if right is not None:
                            sval = eval_string_expr(right, src, idx.global_constants)
                            if sval is not None:
                                idx.class_string_attrs[(cname, aname)] = sval
            elif stmt.type == "function_definition":
                mname = node_text(stmt.child_by_field_name("name"), src)
                mbody = stmt.child_by_field_name("body")
                if mbody is None:
                    continue
                if mname == "__init__":
                    for sub in walk(mbody):
                        if sub.type != "assignment":
                            continue
                        al = sub.child_by_field_name("left")
                        ar = sub.child_by_field_name("right")
                        if al is None or al.type != "attribute" or ar is None:
                            continue
                        if node_text(al.child_by_field_name("object"), src) != "self":
                            continue
                        aname = node_text(al.child_by_field_name("attribute"), src)
                        if aname == "extra" and ar.type == "dictionary":
                            tmpls = extract_dict_log_templates(ar, src)
                            if tmpls:
                                idx.class_extra_fields[cname] = tmpls
                        elif ar.type == "call":
                            r_fn = node_text(ar.child_by_field_name("function"), src)
                            r_fn_s = r_fn.split(".")[-1]
                            is_http_c = (
                                r_fn
                                in (
                                    "requests.Session",
                                    "requests_hardened.Manager",
                                    "httpx.Client",
                                    "httpx.AsyncClient",
                                    "aiohttp.ClientSession",
                                    "urllib3.PoolManager",
                                )
                                or (
                                    r_fn_s == "Session"
                                    and imap.has_package("requests")
                                    and not imap.symbols.get("Session", ("", ""))[0].startswith(
                                        "sqlalchemy"
                                    )
                                )
                                or (
                                    r_fn_s in ("Client", "AsyncClient")
                                    and imap.has_package("httpx")
                                )
                                or (r_fn_s == "ClientSession" and imap.has_package("aiohttp"))
                            )
                            if is_http_c:
                                _, ckw = call_args(ar)
                                b_cfg, b_pfx = "", ""
                                b_n = ckw.get("base_url")
                                if b_n is not None:
                                    bt = node_text(b_n, src)
                                    if bt in idx.config_names:
                                        b_cfg = bt
                                    elif b_n.type == "string":
                                        b_pfx = strip_quotes(bt)
                                idx.class_http_clients[(cname, aname)] = (b_cfg, b_pfx)
                            elif r_fn_s and r_fn_s[0].isupper():
                                idx.class_attr_types[(cname, aname)] = r_fn_s
                        else:
                            sval = eval_string_expr(ar, src, idx.global_constants)
                            if sval is not None:
                                idx.class_string_attrs[(cname, aname)] = sval
                            elif (
                                ar.type == "identifier"
                                and node_text(ar, src) in idx.config_names
                            ):
                                idx.class_string_attrs[(cname, aname)] = node_text(ar, src)
                elif mname == "extra":
                    for sub in walk(mbody):
                        if sub.type == "return_statement" and sub.named_children:
                            rv = sub.named_children[0]
                            if rv.type == "dictionary":
                                tmpls = extract_dict_log_templates(rv, src)
                                if tmpls:
                                    idx.class_extra_fields[cname] = tmpls
                                break


def index_class_http_wrappers(
    raw_classes: list[tuple[str, Node, bytes, list[str]]],
    idx: RepoIndex,
) -> None:
    """Index class-level HTTP wrapper methods (e.g. self._request) with 3-hop closure."""
    for _rel_path, cls_node, src, _bases in raw_classes:
        cname = node_text(cls_node.child_by_field_name("name"), src)
        body = cls_node.child_by_field_name("body")
        if body is None:
            continue
        for stmt in body.named_children:
            if stmt.type != "function_definition":
                continue
            mname = node_text(stmt.child_by_field_name("name"), src)
            pnames = param_names(stmt, src)
            mbody = stmt.child_by_field_name("body")
            if mbody is None or not pnames or pnames[0] not in ("self", "cls"):
                continue
            call_pnames = pnames[1:]
            if not call_pnames:
                continue
            for call_n in walk(mbody):
                if call_n.type != "call":
                    continue
                fn_c = call_n.child_by_field_name("function")
                if fn_c is None or fn_c.type != "attribute":
                    continue
                obj_t = node_text(fn_c.child_by_field_name("object"), src)
                attr_t = node_text(fn_c.child_by_field_name("attribute"), src)
                is_self_client = (
                    obj_t.startswith("self.")
                    and (cname, obj_t.split(".", 1)[1]) in idx.class_http_clients
                )
                if not (
                    (obj_t in _HTTP_WRAPPER_LIBS or is_self_client)
                    and attr_t in _HTTP_WRAPPER_METHODS
                ):
                    continue
                cpos, ckw = call_args(call_n)
                url_node = cpos[0] if cpos else ckw.get("url")
                m_str = attr_t.upper()
                c_m_param_idx: int | None = None
                if attr_t == "request":
                    m_node = cpos[0] if cpos else ckw.get("method")
                    if m_node is not None:
                        if m_node.type == "identifier" and node_text(m_node, src) in call_pnames:
                            c_m_param_idx = call_pnames.index(node_text(m_node, src))
                        elif m_node.type == "string":
                            m_str = strip_quotes(node_text(m_node, src)).upper() or "GET"
                    if len(cpos) >= 2:
                        url_node = cpos[1]
                    elif "url" in ckw:
                        url_node = ckw["url"]
                if url_node is None:
                    continue
                url_txt = node_text(url_node, src)
                for p_idx, pname in enumerate(call_pnames):
                    if not re.search(rf"\b{re.escape(pname)}\b", url_txt):
                        continue
                    base_cfg = (
                        idx.class_http_clients[(cname, obj_t.split(".", 1)[1])][0]
                        if is_self_client
                        else ""
                    )
                    if not base_cfg:
                        for cn in idx.config_names:
                            if re.search(rf"\b{re.escape(cn)}\b", url_txt):
                                base_cfg = cn
                                break
                    if not base_cfg:
                        for m_attr in re.finditer(r"self\.([A-Za-z_][A-Za-z0-9_]*)", url_txt):
                            cand_val = idx.class_string_attrs.get((cname, m_attr.group(1)), "")
                            if cand_val in idx.config_names:
                                base_cfg = cand_val
                                break
                    idx.class_http_wrappers[(cname, mname)] = HttpWrapperSpec(
                        name=mname,
                        method=m_str,
                        method_param_idx=c_m_param_idx,
                        url_param_idx=p_idx,
                        base_config=base_cfg,
                    )
                    break

    if not idx.class_http_wrappers:
        return
    for _ in range(3):
        added = False
        for _rel_path, cls_node, src, _bases in raw_classes:
            cname = node_text(cls_node.child_by_field_name("name"), src)
            body = cls_node.child_by_field_name("body")
            if body is None:
                continue
            for stmt in body.named_children:
                if stmt.type != "function_definition":
                    continue
                mname = node_text(stmt.child_by_field_name("name"), src)
                if (cname, mname) in idx.class_http_wrappers:
                    continue
                pnames = param_names(stmt, src)
                mbody = stmt.child_by_field_name("body")
                if mbody is None or not pnames or pnames[0] not in ("self", "cls"):
                    continue
                call_pnames = pnames[1:]
                for call_n in walk(mbody):
                    if call_n.type != "call":
                        continue
                    fn_c = call_n.child_by_field_name("function")
                    if fn_c is None or fn_c.type != "attribute":
                        continue
                    if node_text(fn_c.child_by_field_name("object"), src) != "self":
                        continue
                    callee = node_text(fn_c.child_by_field_name("attribute"), src)
                    if (cname, callee) not in idx.class_http_wrappers:
                        continue
                    hw = idx.class_http_wrappers[(cname, callee)]
                    cpos, ckw = call_args(call_n)
                    u_arg = (
                        cpos[hw.url_param_idx] if hw.url_param_idx < len(cpos) else ckw.get("url")
                    )
                    if u_arg is None:
                        continue
                    u_txt = node_text(u_arg, src)
                    for p_idx, pname in enumerate(call_pnames):
                        if not re.search(rf"\b{re.escape(pname)}\b", u_txt):
                            continue
                        m_str = hw.method
                        c_m_pidx: int | None = None
                        if hw.method_param_idx is not None and hw.method_param_idx < len(cpos):
                            ma = cpos[hw.method_param_idx]
                            if ma.type == "identifier" and node_text(ma, src) in call_pnames:
                                c_m_pidx = call_pnames.index(node_text(ma, src))
                            else:
                                m_str = strip_quotes(node_text(ma, src)).upper() or m_str
                        idx.class_http_wrappers[(cname, mname)] = HttpWrapperSpec(
                            name=mname,
                            method=m_str,
                            method_param_idx=c_m_pidx,
                            url_param_idx=p_idx,
                            base_config=hw.base_config,
                        )
                        added = True
                        break
        if not added:
            break


def index_module_http_wrappers(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Index module-level HTTP wrapper functions (single-hop and 4-hop closure)."""
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        if not any(imap.has_package(lib) for lib in _HTTP_WRAPPER_LIBS):
            continue
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            fn_name = node_text(node.child_by_field_name("name"), src)
            pnames = param_names(node, src)
            body = node.child_by_field_name("body")
            if body is None or not pnames or pnames[0] in ("self", "cls"):
                continue
            for call_n in walk(body):
                if call_n.type != "call":
                    continue
                fn_c = call_n.child_by_field_name("function")
                if fn_c is None or fn_c.type != "attribute":
                    continue
                obj_t = node_text(fn_c.child_by_field_name("object"), src)
                attr_t = node_text(fn_c.child_by_field_name("attribute"), src)
                if obj_t in _HTTP_WRAPPER_LIBS and attr_t in _HTTP_WRAPPER_METHODS:
                    cpos, ckw = call_args(call_n)
                    url_node = cpos[0] if cpos else ckw.get("url")
                    m_str = attr_t.upper()
                    m_param_idx: int | None = None
                    if attr_t == "request":
                        m_node = cpos[0] if cpos else ckw.get("method")
                        if m_node is not None:
                            if m_node.type == "identifier" and node_text(m_node, src) in pnames:
                                m_param_idx = pnames.index(node_text(m_node, src))
                            elif m_node.type == "string":
                                m_str = strip_quotes(node_text(m_node, src)).upper() or "GET"
                        if len(cpos) >= 2:
                            url_node = cpos[1]
                        elif "url" in ckw:
                            url_node = ckw["url"]
                    if url_node is None:
                        continue
                    url_txt = node_text(url_node, src)
                    for p_idx, pname in enumerate(pnames):
                        if pname in ("self", "cls"):
                            continue
                        if re.search(rf"\b{re.escape(pname)}\b", url_txt):
                            base_cfg = ""
                            for cn in idx.config_names:
                                if re.search(rf"\b{re.escape(cn)}\b", url_txt):
                                    base_cfg = cn
                                    break
                            idx.http_wrappers[fn_name] = HttpWrapperSpec(
                                name=fn_name,
                                method=m_str,
                                method_param_idx=m_param_idx,
                                url_param_idx=p_idx,
                                base_config=base_cfg,
                            )
                            break

    if not idx.http_wrappers:
        return
    for _ in range(4):
        added = False
        for _rel_path, (src, tree) in trees.items():
            for node in walk(tree.root_node):
                if node.type != "function_definition":
                    continue
                fn_name = node_text(node.child_by_field_name("name"), src)
                if fn_name in idx.http_wrappers:
                    continue
                pnames = param_names(node, src)
                body = node.child_by_field_name("body")
                if body is None or not pnames or pnames[0] in ("self", "cls"):
                    continue
                for call_n in walk(body):
                    if call_n.type != "call":
                        continue
                    callee = node_text(call_n.child_by_field_name("function"), src).split(".")[-1]
                    if callee not in idx.http_wrappers:
                        continue
                    hw = idx.http_wrappers[callee]
                    cpos, ckw = call_args(call_n)
                    u_arg = (
                        cpos[hw.url_param_idx] if hw.url_param_idx < len(cpos) else ckw.get("url")
                    )
                    if u_arg is None:
                        continue
                    u_txt = node_text(u_arg, src)
                    for p_idx, pname in enumerate(pnames):
                        if not re.search(rf"\b{re.escape(pname)}\b", u_txt):
                            continue
                        m_str = hw.method
                        m_pidx: int | None = None
                        if hw.method_param_idx is not None and hw.method_param_idx < len(cpos):
                            ma = cpos[hw.method_param_idx]
                            if ma.type == "identifier" and node_text(ma, src) in pnames:
                                m_pidx = pnames.index(node_text(ma, src))
                            else:
                                m_str = strip_quotes(node_text(ma, src)).upper() or m_str
                        idx.http_wrappers[fn_name] = HttpWrapperSpec(
                            name=fn_name,
                            method=m_str,
                            method_param_idx=m_pidx,
                            url_param_idx=p_idx,
                            base_config=hw.base_config,
                        )
                        added = True
                        break
        if not added:
            break


def index_fn_param_sdks(trees: dict[str, tuple[bytes, Tree]], idx: RepoIndex) -> None:
    """Propagate intra-file SDK client bindings into called function parameters."""
    specs = get_sdk_specs()
    for rel_path, (src, tree) in trees.items():
        imap = idx.imports_by_file.get(rel_path) or parse_imports(tree, src, rel_path)
        active_specs = {
            sname: sp
            for sname, sp in specs.items()
            if any(imap.has_package(imp) for imp in sp.imports)
        }
        src_text = src.decode("utf-8", errors="ignore")
        if not active_specs and not any(fn in src_text for fn in idx.sdk_factories):
            continue
        fn_defs: dict[str, list[str]] = {}
        for node in walk(tree.root_node):
            if node.type == "function_definition":
                pnames_fn = param_names(node, src)
                if pnames_fn and pnames_fn[0] in ("self", "cls"):
                    continue
                fn_defs[node_text(node.child_by_field_name("name"), src)] = pnames_fn
        if not fn_defs:
            continue
        for node in walk(tree.root_node):
            if node.type != "function_definition":
                continue
            body = node.child_by_field_name("body")
            if body is None:
                continue
            local_sdks: dict[str, tuple[str, str]] = {}
            for sub in walk(body):
                if sub.type != "assignment":
                    continue
                al = sub.child_by_field_name("left")
                ar = sub.child_by_field_name("right")
                if al is None or al.type != "identifier" or ar is None or ar.type != "call":
                    continue
                lname = node_text(al, src)
                rfn = node_text(ar.child_by_field_name("function"), src)
                rfn_s = rfn.split(".")[-1]
                pos, _ = call_args(ar)
                if rfn_s in idx.sdk_factories:
                    fs = idx.sdk_factories[rfn_s]
                    hint = fs.service_hint
                    if (
                        not hint
                        and fs.service_param_idx is not None
                        and fs.service_param_idx < len(pos)
                        and pos[fs.service_param_idx].type == "string"
                    ):
                        hint = strip_quotes(node_text(pos[fs.service_param_idx], src))
                    local_sdks[lname] = (fs.sdk_name, hint)
                    continue
                r_root, r_steps = unwind_call_chain(ar, src)
                if r_root.type == "call" and r_steps:
                    rr_fn = node_text(r_root.child_by_field_name("function"), src).split(".")[-1]
                    if rr_fn in idx.sdk_factories:
                        fs = idx.sdk_factories[rr_fn]
                        rr_pos, _ = call_args(r_root)
                        hint = fs.service_hint
                        if (
                            not hint
                            and fs.service_param_idx is not None
                            and fs.service_param_idx < len(rr_pos)
                            and rr_pos[fs.service_param_idx].type == "string"
                        ):
                            hint = strip_quotes(node_text(rr_pos[fs.service_param_idx], src))
                        step_str = ".".join(s[0] for s in r_steps)
                        local_sdks[lname] = (
                            fs.sdk_name,
                            f"{hint}.{step_str}" if hint else step_str,
                        )
                        continue
                for sname, sp in specs.items():
                    if any(imap.has_package(imp) for imp in sp.imports) and (
                        rfn_s in sp.client_classes
                        or rfn in sp.factory_funcs
                        or rfn_s in sp.factory_funcs
                    ):
                        local_sdks[lname] = (sname, "")
                        break
            if not local_sdks:
                continue
            for sub in walk(body):
                if sub.type != "call":
                    continue
                callee = node_text(sub.child_by_field_name("function"), src).split(".")[-1]
                if callee not in fn_defs:
                    continue
                callee_pnames = fn_defs[callee]
                cpos, ckw = call_args(sub)
                for idx_a, arg_n in enumerate(cpos):
                    if arg_n.type == "identifier" and idx_a < len(callee_pnames):
                        aname = node_text(arg_n, src)
                        if aname in local_sdks:
                            idx.fn_param_sdks[(rel_path, callee, callee_pnames[idx_a])] = (
                                local_sdks[aname]
                            )
                for kw_k, arg_n in ckw.items():
                    if arg_n.type == "identifier" and kw_k in callee_pnames:
                        aname = node_text(arg_n, src)
                        if aname in local_sdks:
                            idx.fn_param_sdks[(rel_path, callee, kw_k)] = local_sdks[aname]
