"""Built-in declarative client SDK specifications for Python outbound_calls."""

from collections.abc import Mapping

from tree_sitter import Node

from codefacts.languages.python.ast_utils import (
    ImportMap,
    call_args,
    field_text,
    node_text,
    quoted_text,
)
from codefacts.languages.python.constants import CONFIG_LIB_MODULES
from codefacts.registry import SdkSpec, register_sdk_spec
from codefacts.ts_utils import MOUNTED_CONFIG_PREFIXES

_BUILTIN_SPECS: tuple[SdkSpec, ...] = (
    SdkSpec(
        name="stripe",
        imports=("stripe",),
        module_call_style=True,
        deny_methods=frozenset({"error", "api_key", "api_base", "construct_event"}),
    ),
    SdkSpec(
        name="braintree",
        imports=("braintree",),
        client_classes=("BraintreeGateway",),
        chained_resource_style=True,
    ),
    SdkSpec(
        name="razorpay",
        imports=("razorpay",),
        client_classes=("Client",),
        chained_resource_style=True,
    ),
    SdkSpec(
        name="authorizenet",
        imports=("authorizenet",),
        class_suffixes=("Controller",),
        url_constants=(
            ("SANDBOX", "https://apitest.authorize.net/xml/v1/request.api"),
            ("PRODUCTION", "https://api2.authorize.net/xml/v1/request.api"),
        ),
        allow_methods=frozenset({"execute"}),
    ),
    SdkSpec(
        name="boto3",
        imports=("boto3",),
        factory_funcs=("boto3.client", "boto3.resource"),
        service_arg_idx=0,
        deny_methods=frozenset(
            {
                "get_paginator",
                "get_waiter",
                "generate_presigned_url",
                "exceptions",
            }
        ),
    ),
    SdkSpec(
        name="google.cloud.pubsub_v1",
        imports=("google.cloud.pubsub_v1", "pubsub_v1"),
        client_classes=("PublisherClient", "SubscriberClient"),
        allow_methods=frozenset(
            {"publish", "pull", "acknowledge", "create_topic", "create_subscription"}
        ),
    ),
    SdkSpec(
        name="google.cloud.secretmanager_v1",
        imports=("google.cloud.secretmanager_v1", "secretmanager_v1"),
        client_classes=("SecretManagerServiceClient",),
        allow_methods=frozenset(
            {
                "access_secret_version",
                "create_secret",
                "add_secret_version",
                "get_secret",
            }
        ),
    ),
    SdkSpec(
        name="langchain_google_genai",
        imports=("langchain_google_genai",),
        client_classes=(
            "ChatGoogleGenerativeAI",
            "GoogleGenerativeAI",
            "GoogleGenerativeAIEmbeddings",
        ),
        allow_methods=frozenset(
            {"invoke", "ainvoke", "stream", "batch", "embed_query", "embed_documents"}
        ),
    ),
    SdkSpec(
        name="slack_sdk",
        imports=("slack_sdk", "slack_bolt"),
        client_classes=("WebClient", "AsyncWebClient", "WebhookClient"),
        dispatch_methods=frozenset({"api_call"}),
    ),
    SdkSpec(
        name="googleapiclient",
        imports=("googleapiclient",),
        client_classes=("Resource",),
        factory_funcs=("build",),
        chained_resource_style=True,
        service_arg_idx=0,
        terminal_method="execute",
        infer_untyped_dispatch=True,
    ),
    SdkSpec(
        name="jira",
        imports=("jira",),
        client_classes=("JIRA",),
        subresource_attrs=frozenset({"issue"}),
        subresource_allow_methods=frozenset({"update", "delete"}),
    ),
    SdkSpec(
        name="pdpyras",
        imports=("pdpyras",),
        client_classes=("APISession", "EventsAPISession", "ChangeEventsAPISession"),
        allow_methods=frozenset(
            {
                "rget",
                "rpost",
                "rput",
                "rdelete",
                "get",
                "post",
                "put",
                "delete",
                "iter_all",
                "jget",
                "trigger",
                "acknowledge",
                "resolve",
            }
        ),
    ),
    SdkSpec(
        name="atlassian",
        imports=("atlassian",),
        client_classes=("Confluence", "Jira", "Bitbucket"),
    ),
    SdkSpec(
        name="duo_client",
        imports=("duo_client",),
        client_classes=("Auth", "Admin", "Accounts"),
        module_call_style=True,
        deny_methods=frozenset({"Auth", "Admin", "Accounts"}),
    ),
    SdkSpec(
        name="msal",
        imports=("msal",),
        client_classes=("ConfidentialClientApplication", "PublicClientApplication"),
        allow_methods=frozenset(
            {
                "acquire_token_for_client",
                "acquire_token_by_authorization_code",
                "acquire_token_silent",
                "acquire_token_by_username_password",
            }
        ),
    ),
    SdkSpec(
        name="openai",
        imports=("openai",),
        client_classes=("OpenAI", "AsyncOpenAI", "AzureOpenAI"),
        chained_resource_style=True,
        allow_methods=frozenset({"create", "retrieve", "list", "delete", "stream", "parse"}),
    ),
    SdkSpec(
        name="anthropic",
        imports=("anthropic",),
        client_classes=("Anthropic", "AsyncAnthropic"),
        chained_resource_style=True,
        allow_methods=frozenset({"create", "stream", "count_tokens"}),
    ),
    SdkSpec(
        name="twilio",
        imports=("twilio", "twilio.rest"),
        client_classes=("Client",),
        chained_resource_style=True,
        allow_methods=frozenset({"create", "fetch", "list", "update", "delete"}),
    ),
    SdkSpec(
        name="google.cloud.storage",
        imports=("google.cloud.storage",),
        client_classes=("Client",),
        allow_methods=frozenset({"get_bucket", "create_bucket", "list_buckets", "list_blobs"}),
    ),
    SdkSpec(
        name="azure.storage.blob",
        imports=("azure.storage.blob",),
        client_classes=("BlobServiceClient", "ContainerClient", "BlobClient"),
        allow_methods=frozenset(
            {"upload_blob", "download_blob", "delete_blob", "list_blobs", "create_container"}
        ),
    ),
    SdkSpec(
        name="resend",
        imports=("resend",),
        module_call_style=True,
        allow_methods=frozenset({"send", "get", "update", "cancel"}),
    ),
)


def register_builtin_sdks() -> None:
    for spec in _BUILTIN_SPECS:
        register_sdk_spec(spec, replace=False)


register_builtin_sdks()

_DIRECT_HTTP_CLIENT_CTORS = frozenset(
    {
        "requests.Session",
        "requests_hardened.Manager",
        "httpx.Client",
        "httpx.AsyncClient",
        "aiohttp.ClientSession",
        "urllib3.PoolManager",
        "urllib3.HTTPConnectionPool",
        "urllib3.HTTPSConnectionPool",
    }
)


def is_http_client_ctor(callee_name: str, imap: ImportMap) -> bool:
    """Return True if callee_name constructs an HTTP client (excluding SQLAlchemy Session)."""
    if callee_name in _DIRECT_HTTP_CLIENT_CTORS:
        return True
    # Bare Session() collides with sqlalchemy.orm.Session
    if callee_name == "Session":
        return imap.has_package("requests") and not imap.symbols.get("Session", ("", ""))[
            0
        ].startswith("sqlalchemy")
    # Bare `Client()` / `AsyncClient()` may belong to other SDKs unless imported from httpx
    if callee_name in ("Client", "AsyncClient"):
        return imap.has_package("httpx") and imap.symbols.get(callee_name, ("", ""))[0] in (
            "",
            "httpx",
        )
    if callee_name == "ClientSession":
        return imap.has_package("aiohttp")
    if callee_name == "PoolManager":
        return imap.has_package("urllib3")
    return False


def is_os_environ(text: str, imap: ImportMap) -> bool:
    """Return True if text refers to os.environ."""
    return text == "os.environ" or imap.symbols.get(text) == ("os", "environ")


def is_starlette_or_decouple_ctor(
    fn_text: str, imap: ImportMap, *, include_callable: bool = False
) -> bool:
    """Return True if fn_text constructs or calls starlette.config / decouple."""
    names = ("Config", "config") if include_callable else ("Config",)
    if any(fn_text == f"{mod}.{name}" for mod in CONFIG_LIB_MODULES for name in names):
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig in names:
        return mod in CONFIG_LIB_MODULES
    if fn_text in names:
        return any(imap.has_package(m) for m in CONFIG_LIB_MODULES)
    return False


def is_environs_ctor(fn_text: str, imap: ImportMap) -> bool:
    """Return True if fn_text constructs environs.Env or django-environ's environ.Env."""
    if fn_text == "environs.Env":
        return True
    if fn_text == "environ.Env" and "environ" in imap.all_modules:
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig == "Env":
        return mod == "environs" or mod == "environ"
    if fn_text == "Env":
        return imap.has_package("environs") or "environ" in imap.all_modules
    return False


def active_sdk_specs(specs: Mapping[str, SdkSpec], imap: ImportMap) -> dict[str, SdkSpec]:
    """Return subset of SdkSpecs whose imports are present in imap."""
    return {
        sdk_name: sdk_spec
        for sdk_name, sdk_spec in specs.items()
        if imap.has_any_package(sdk_spec.imports)
    }


def match_sdk_ctor(callee_name: str, active_specs: Mapping[str, SdkSpec]) -> str | None:
    """Return sdk_name if callee_name matches a client_class or factory_func in active_specs."""
    callee_short = callee_name.split(".")[-1]
    for sdk_name, sdk_spec in active_specs.items():
        if (
            callee_short in sdk_spec.client_classes
            or callee_name in sdk_spec.factory_funcs
            or callee_short in sdk_spec.factory_funcs
        ):
            return sdk_name
    return None


def is_os_env_call(
    func_node: Node | None,
    func_text: str,
    imap: ImportMap,
    src: bytes,
    *,
    include_setdefault: bool = True,
) -> bool:
    """Return True if func_node/func_text calls os.getenv or os.environ.get/setdefault."""
    attrs = ("get", "setdefault", "pop") if include_setdefault else ("get",)
    if func_text in ("os.getenv", *(f"os.environ.{a}" for a in attrs)):
        return True
    if imap.symbols.get(func_text) == ("os", "getenv"):
        return True
    return (
        func_node is not None
        and func_node.type == "attribute"
        and is_os_environ(field_text(func_node, "object", src), imap)
        and field_text(func_node, "attribute", src) in attrs
    )


def is_mounted_config_open(
    call_node: Node, func_text: str, imap: ImportMap, src: bytes
) -> str | None:
    """Return mounted config file path if call_node opens a mounted config/secret path."""
    is_file_open = func_text in ("open", "Path", "pathlib.Path") or imap.symbols.get(func_text) == (
        "pathlib",
        "Path",
    )
    if not is_file_open:
        return None
    pos_args, _ = call_args(call_node)
    if pos_args and pos_args[0].type == "string":
        file_path = quoted_text(pos_args[0], src)
        if file_path.startswith(MOUNTED_CONFIG_PREFIXES):
            return file_path
    return None


def extract_http_method_and_url(
    method_attr: str,
    pos_args: list[Node],
    kw_args: dict[str, Node],
    src: bytes,
    *,
    request_attrs: tuple[str, ...] = ("request",),
    params: list[str] | None = None,
) -> tuple[Node | None, str, int | None]:
    """Extract (url_node, http_method, method_param_idx) from an HTTP client call."""
    method_str = method_attr.upper()
    method_param_idx: int | None = None
    if method_attr in request_attrs:
        method_node = pos_args[0] if pos_args else kw_args.get("method")
        if method_node is not None:
            if (
                params is not None
                and method_node.type == "identifier"
                and node_text(method_node, src) in params
            ):
                method_param_idx = params.index(node_text(method_node, src))
            elif method_node.type == "string":
                method_str = quoted_text(method_node, src).upper() or "GET"
        url_node = pos_args[1] if len(pos_args) >= 2 else kw_args.get("url")
    else:
        url_node = pos_args[0] if pos_args else kw_args.get("url")
    return url_node, method_str, method_param_idx
