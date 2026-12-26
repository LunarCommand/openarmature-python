# Spec: this package implements the llm-provider capability (spec
# proposal 0006).

"""openarmature.llm: LLM provider abstraction.

Public surface: typed ``Message`` / ``Tool`` / ``Response``, the
``Provider`` Protocol, the canonical error categories, an
OpenAI-compatible provider, an Anthropic Messages provider and a Gemini
provider. Users write::

    from openarmature.llm import (
        AssistantMessage,
        OpenAIProvider,
        Provider,
        SystemMessage,
        Tool,
        ToolCall,
        UserMessage,
    )

All seven error categories and the canonical ``TRANSIENT_CATEGORIES``
frozenset are also re-exported here so callers writing custom retry
classifiers don't have to reach into ``openarmature.llm.errors``.
"""

from typing import TYPE_CHECKING

from ._event_fields import cache_breakpoint_locators, serialize_messages
from .errors import (
    PROVIDER_AUTHENTICATION,
    PROVIDER_INVALID_MODEL,
    PROVIDER_INVALID_REQUEST,
    PROVIDER_INVALID_RESPONSE,
    PROVIDER_MODEL_NOT_LOADED,
    PROVIDER_RATE_LIMIT,
    PROVIDER_UNAVAILABLE,
    PROVIDER_UNSUPPORTED_CONTENT_BLOCK,
    STRUCTURED_OUTPUT_INVALID,
    TRANSIENT_CATEGORIES,
    LlmProviderError,
    ProviderAuthentication,
    ProviderInvalidModel,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    ProviderModelNotLoaded,
    ProviderRateLimit,
    ProviderUnavailable,
    ProviderUnsupportedContentBlock,
    StructuredOutputInvalid,
)
from .messages import (
    AssistantContentBlock,
    AssistantMessage,
    CacheBreakpoint,
    CacheTtl,
    ContentBlock,
    ForceTool,
    ImageBlock,
    ImageSource,
    ImageSourceInline,
    ImageSourceURL,
    Message,
    RedactedThinkingBlock,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    Tool,
    ToolCall,
    ToolChoice,
    ToolMessage,
    UserMessage,
)
from .provider import (
    Provider,
    strict_mode_supported,
    validate_message_list,
    validate_prompt_cache,
    validate_response_schema,
    validate_tool_choice,
    validate_tools,
)
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    OpenAIProvider,
    classify_http_error,
    parse_retry_after,
)
from .response import FinishReason, ParsedValue, PromptCache, Response, RuntimeConfig, Usage

if TYPE_CHECKING:
    # Eager-importing LlmRetryConfig would pull its base class from
    # graph.middleware.retry during this package's init, and that module
    # imports back into openarmature.llm (via llm.errors) -- a module-load
    # cycle. Type-checkers see it here; runtime access is lazy (__getattr__).
    from .retry import LlmRetryConfig

__all__ = [
    "AnthropicProvider",
    "PROVIDER_AUTHENTICATION",
    "PROVIDER_INVALID_MODEL",
    "PROVIDER_INVALID_REQUEST",
    "PROVIDER_INVALID_RESPONSE",
    "PROVIDER_MODEL_NOT_LOADED",
    "PROVIDER_RATE_LIMIT",
    "PROVIDER_UNAVAILABLE",
    "PROVIDER_UNSUPPORTED_CONTENT_BLOCK",
    "STRUCTURED_OUTPUT_INVALID",
    "TRANSIENT_CATEGORIES",
    "AssistantContentBlock",
    "AssistantMessage",
    "CacheBreakpoint",
    "CacheTtl",
    "ContentBlock",
    "FinishReason",
    "ForceTool",
    "GeminiProvider",
    "ImageBlock",
    "ImageSource",
    "ImageSourceInline",
    "ImageSourceURL",
    "LlmProviderError",
    "LlmRetryConfig",
    "Message",
    "OpenAIProvider",
    "ParsedValue",
    "PromptCache",
    "Provider",
    "ProviderAuthentication",
    "ProviderInvalidModel",
    "ProviderInvalidRequest",
    "ProviderInvalidResponse",
    "ProviderModelNotLoaded",
    "ProviderRateLimit",
    "ProviderUnavailable",
    "ProviderUnsupportedContentBlock",
    "RedactedThinkingBlock",
    "Response",
    "RuntimeConfig",
    "StructuredOutputInvalid",
    "SystemMessage",
    "TextBlock",
    "ThinkingBlock",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolMessage",
    "Usage",
    "UserMessage",
    "cache_breakpoint_locators",
    "classify_http_error",
    "parse_retry_after",
    "serialize_messages",
    "strict_mode_supported",
    "validate_message_list",
    "validate_prompt_cache",
    "validate_response_schema",
    "validate_tool_choice",
    "validate_tools",
]


def __getattr__(name: str) -> object:
    # PEP 562 lazy export for LlmRetryConfig (proposal 0095). Its base class
    # lives in graph.middleware.retry, which imports back into this package
    # (via llm.errors) -- an eager import here would cycle during init. Deferring
    # the import to first attribute access lets this package finish initializing
    # before graph.middleware.retry is loaded.
    if name == "LlmRetryConfig":
        from .retry import LlmRetryConfig

        return LlmRetryConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
