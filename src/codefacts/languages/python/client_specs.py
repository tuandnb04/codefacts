"""Built-in declarative client SDK specifications for Python outbound_calls."""

from collections.abc import Mapping
from dataclasses import dataclass, field

from tree_sitter import Node

from codefacts.languages.python.ast_utils import ImportMap, quoted_text
from codefacts.registry import SdkSpec, register_sdk_spec

DEFAULT_PYTHON_DENY_METHODS: frozenset[str] = frozenset(
    {
        "get",
        "keys",
        "items",
        "values",
        "update",
        "pop",
        "copy",
        "append",
        "extend",
        "format",
        "strip",
        "lower",
        "upper",
        "close",
        "__init__",
    }
)


@dataclass(frozen=True, slots=True)
class PythonSdkSpec(SdkSpec):
    """Python-specific SdkSpec with optional controller, subresource, and dispatch knobs."""

    # Controller-style SDKs where each endpoint is a class (e.g. *Controller.execute).
    class_suffixes: tuple[str, ...] = ()
    # Subresource handle attributes (e.g. client.issue(...) -> issue.update()).
    subresource_attrs: frozenset[str] = field(default_factory=frozenset)
    subresource_allow_methods: frozenset[str] = field(default_factory=frozenset)
    # String-based RPC dispatch methods (e.g. client.api_call("users.info")).
    dispatch_methods: frozenset[str] = field(default_factory=frozenset)
    # Discovery-style builders whose resource chains may be passed untyped to helpers.
    infer_untyped_dispatch: bool = False


_URL_CONSTANTS: dict[str, tuple[tuple[str, ...], str]] = {}


def register_url_constants(
    imports: tuple[str, ...],
    constants: Mapping[str, str],
    *,
    replace: bool = False,
) -> None:
    """Register package-scoped URL constant names (e.g. SANDBOX/PRODUCTION) for outbound calls."""
    for name, url in constants.items():
        if replace or name not in _URL_CONSTANTS:
            _URL_CONSTANTS[name] = (imports, url)


def active_url_constants(imap: ImportMap) -> dict[str, tuple[tuple[str, ...], str]]:
    """Return URL constants whose owning package is imported in imap."""
    return {
        name: (pkgs, url)
        for name, (pkgs, url) in _URL_CONSTANTS.items()
        if imap.has_any_package(pkgs)
    }


_BUILTIN_SPECS: tuple[SdkSpec, ...] = (
    SdkSpec(
        name="anthropic",
        imports=("anthropic",),
        client_classes=("Anthropic", "AsyncAnthropic"),
        chained_resource_style=True,
        allow_methods=frozenset({"create", "stream", "count_tokens"}),
    ),
    SdkSpec(
        name="atlassian",
        imports=("atlassian",),
        client_classes=("Confluence", "Jira", "Bitbucket"),
    ),
    PythonSdkSpec(
        name="authorizenet",
        imports=("authorizenet",),
        class_suffixes=("Controller",),
        allow_methods=frozenset({"execute"}),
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
        name="braintree",
        imports=("braintree",),
        client_classes=("BraintreeGateway",),
        chained_resource_style=True,
    ),
    SdkSpec(
        name="duo_client",
        imports=("duo_client",),
        client_classes=("Auth", "Admin", "Accounts"),
        module_call_style=True,
        deny_methods=frozenset({"Auth", "Admin", "Accounts"}),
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
        name="google.cloud.storage",
        imports=("google.cloud.storage",),
        client_classes=("Client",),
        allow_methods=frozenset({"get_bucket", "create_bucket", "list_buckets", "list_blobs"}),
    ),
    PythonSdkSpec(
        name="googleapiclient",
        imports=("googleapiclient",),
        client_classes=("Resource",),
        factory_funcs=("build",),
        chained_resource_style=True,
        service_arg_idx=0,
        terminal_method="execute",
        infer_untyped_dispatch=True,
    ),
    PythonSdkSpec(
        name="jira",
        imports=("jira",),
        client_classes=("JIRA",),
        subresource_attrs=frozenset({"issue"}),
        subresource_allow_methods=frozenset({"update", "delete"}),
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
        name="razorpay",
        imports=("razorpay",),
        client_classes=("Client",),
        chained_resource_style=True,
    ),
    SdkSpec(
        name="resend",
        imports=("resend",),
        module_call_style=True,
        allow_methods=frozenset({"send", "get", "update", "cancel"}),
    ),
    PythonSdkSpec(
        name="slack_sdk",
        imports=("slack_sdk", "slack_bolt"),
        client_classes=("WebClient", "AsyncWebClient", "WebhookClient"),
        dispatch_methods=frozenset({"api_call"}),
    ),
    SdkSpec(
        name="stripe",
        imports=("stripe",),
        module_call_style=True,
        deny_methods=frozenset({"error", "api_key", "api_base", "construct_event"}),
    ),
    SdkSpec(
        name="twilio",
        imports=("twilio", "twilio.rest"),
        client_classes=("Client",),
        chained_resource_style=True,
        allow_methods=frozenset({"create", "fetch", "list", "update", "delete"}),
    ),
)


def register_builtin_sdks() -> None:
    for spec in _BUILTIN_SPECS:
        register_sdk_spec(spec, replace=False)
    register_url_constants(
        ("authorizenet",),
        {
            "SANDBOX": "https://apitest.authorize.net/xml/v1/request.api",
            "PRODUCTION": "https://api2.authorize.net/xml/v1/request.api",
        },
        replace=False,
    )


def active_sdk_specs(specs: Mapping[str, SdkSpec], imap: ImportMap) -> dict[str, SdkSpec]:
    return {
        sdk_name: sdk_spec
        for sdk_name, sdk_spec in specs.items()
        if imap.has_any_package(sdk_spec.imports)
    }


def resolve_sdk_symbol_name(name: str, imap: ImportMap | None) -> str:
    """Resolve an aliased SDK class or factory symbol via ImportMap."""
    if not name or imap is None:
        return name
    if "." not in name:
        if name in imap.symbols:
            mod, orig = imap.symbols[name]
            return f"{mod}.{orig}" if mod else orig
        return name
    head, tail = name.split(".", 1)
    if head in imap.module_aliases:
        return f"{imap.module_aliases[head]}.{tail}"
    return name


def match_sdk_ctor(
    callee_name: str,
    active_specs: Mapping[str, SdkSpec],
    imap: ImportMap | None = None,
) -> str | None:
    """Return sdk_name if callee_name matches a client_class or factory_func in active_specs."""
    callee_short = callee_name.split(".")[-1]
    resolved = resolve_sdk_symbol_name(callee_name, imap)
    resolved_short = resolved.split(".")[-1]
    if "." in resolved:
        for sdk_name, sdk_spec in active_specs.items():
            if any(resolved.startswith(imp + ".") for imp in sdk_spec.imports) and (
                resolved_short in sdk_spec.client_classes
                or resolved in sdk_spec.factory_funcs
                or resolved_short in sdk_spec.factory_funcs
            ):
                return sdk_name
    for sdk_name, sdk_spec in active_specs.items():
        if (
            callee_short in sdk_spec.client_classes
            or resolved_short in sdk_spec.client_classes
            or callee_name in sdk_spec.factory_funcs
            or resolved in sdk_spec.factory_funcs
            or callee_short in sdk_spec.factory_funcs
            or resolved_short in sdk_spec.factory_funcs
        ):
            return sdk_name
    return None


def match_sdk_ctor_with_hint(
    callee_name: str,
    active_specs: Mapping[str, SdkSpec],
    imap: ImportMap | None = None,
) -> tuple[str, str] | None:
    """Match an SDK constructor or class_suffixes pattern, returning (sdk_name, service_hint)."""
    matched_sdk = match_sdk_ctor(callee_name, active_specs, imap)
    if matched_sdk is not None:
        return matched_sdk, ""
    callee_short = callee_name.split(".")[-1]
    resolved_short = resolve_sdk_symbol_name(callee_name, imap).split(".")[-1]
    for sdk_name, sdk_spec in active_specs.items():
        if isinstance(sdk_spec, PythonSdkSpec) and sdk_spec.class_suffixes:
            for cand in (callee_short, resolved_short):
                if any(cand.endswith(suf) for suf in sdk_spec.class_suffixes):
                    return sdk_name, cand
    return None


def resolve_sdk_ctor_pair(
    callee_name: str,
    pos_args: list[Node],
    active_specs: Mapping[str, SdkSpec],
    src: bytes,
    imap: ImportMap | None = None,
) -> tuple[str, str] | None:
    """Match an SDK constructor call to (sdk_name, service_hint)."""
    matched_sdk = match_sdk_ctor(callee_name, active_specs, imap)
    if matched_sdk is not None:
        svc_idx = active_specs[matched_sdk].service_arg_idx
        svc_hint = (
            quoted_text(pos_args[svc_idx], src)
            if (
                svc_idx is not None
                and svc_idx < len(pos_args)
                and pos_args[svc_idx].type == "string"
            )
            else ""
        )
        return matched_sdk, svc_hint
    return match_sdk_ctor_with_hint(callee_name, active_specs, imap)


def match_sdk_client_type(
    type_name: str,
    specs: Mapping[str, SdkSpec],
    imap: ImportMap | None = None,
) -> str | None:
    resolved_short = resolve_sdk_symbol_name(type_name, imap).split(".")[-1]
    for sdk_name, spec in specs.items():
        if type_name in spec.client_classes or resolved_short in spec.client_classes:
            return sdk_name
    return None


def sdk_is_subresource(spec: SdkSpec, attr: str) -> bool:
    return isinstance(spec, PythonSdkSpec) and attr in spec.subresource_attrs


def sdk_subresource_allow_methods(spec: SdkSpec, attr: str) -> frozenset[str] | None:
    if isinstance(spec, PythonSdkSpec) and attr in spec.subresource_attrs:
        return spec.subresource_allow_methods
    return None


def sdk_dispatch_methods(active_specs: Mapping[str, SdkSpec]) -> set[str]:
    return {
        method
        for spec in active_specs.values()
        if isinstance(spec, PythonSdkSpec)
        for method in spec.dispatch_methods
    }


def iter_untyped_dispatch_sdks(active_specs: Mapping[str, SdkSpec]) -> list[str]:
    return [
        sdk_name
        for sdk_name, spec in active_specs.items()
        if isinstance(spec, PythonSdkSpec) and spec.infer_untyped_dispatch
    ]
