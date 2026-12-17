"""Built-in declarative client SDK specifications for Python outbound_calls."""

from codefacts.languages.python.ast_utils import ImportMap
from codefacts.languages.python.constants import CONFIG_LIB_MODULES
from codefacts.registry import SdkSpec, register_sdk_spec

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
        factory_funcs=("BraintreeGateway", "braintree.BraintreeGateway"),
        chained_resource_style=True,
    ),
    SdkSpec(
        name="razorpay",
        imports=("razorpay",),
        client_classes=("Client",),
        factory_funcs=("Client", "razorpay.Client"),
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
        factory_funcs=("build", "googleapiclient.discovery.build"),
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
        factory_funcs=(
            "Auth",
            "Admin",
            "Accounts",
            "duo_client.Auth",
            "duo_client.Admin",
            "duo_client.Accounts",
        ),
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
    """Return True if fn_text constructs environs.Env."""
    if fn_text == "environs.Env":
        return True
    mod, orig = imap.symbols.get(fn_text, ("", ""))
    if orig == "Env":
        return mod == "environs"
    if fn_text == "Env":
        return imap.has_package("environs")
    return False
