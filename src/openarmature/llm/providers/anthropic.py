# Spec: realizes llm-provider §8.2 (Anthropic Messages mapping): §8.2.1 request,
# §8.2.1.1 content blocks, §8.2.1.2 the tool-role collapse, §8.2.2 response and
# §8.2.3 errors. §8.2.5 structured output is not realized yet; a call with a
# response_schema is rejected before sending.

"""Anthropic Messages API provider.

Implements the :class:`Provider` Protocol against the Anthropic Messages API
(``POST /v1/messages``). System messages go to the request's top-level
``system`` field, tool calls and tool results travel as content blocks, and
thinking blocks pass through unchanged so an extended-thinking conversation can
continue.

A response's ``message.content`` is always a list of blocks, even for a
text-only reply, so read the text with a block walk rather than assuming a
string. A response cut short with nothing left has ``""`` as its content.

``RuntimeConfig.max_tokens`` is required on every call. ``seed``,
``frequency_penalty`` and ``presence_penalty`` are rejected, since the Messages
API has no such parameters. ``response_schema`` is not supported yet.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from typing import Any, cast
from urllib.parse import quote, urlparse

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from openarmature._managed_extras import ManagedArm, apply_managed_extras
from openarmature._usage import nonneg_int

from ..errors import (
    LlmProviderError,
    ProviderAuthentication,
    ProviderInvalidModel,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    ProviderRateLimit,
    ProviderUnavailable,
    ProviderUnsupportedContentBlock,
)
from ..messages import (
    AssistantMessage,
    ContentBlock,
    ForceTool,
    ImageBlock,
    ImageSourceInline,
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
from ..response import FinishReason, Response, RuntimeConfig, Usage, empty_content_problem
from ._base import _ProviderBase, _StructuredPlan
from ._common import _canonicalize_dict_keys, parse_retry_after
from .openai import _extract_rejected_block_type

_DEFAULT_BASE_URL = "https://api.anthropic.com"
_DEFAULT_API_VERSION = "2023-06-01"

# §8.2.1 managed wire fields (§6 Managed-field collision, proposals 0105 +
# 0108). The structural keys are managed on every call, as §8.1 manages its own;
# §8.2 adds `system`, which the mapping builds from the caller's system messages.
# `stream` is managed on every call because every call fixes a stream mode, and
# this mapping only sends atomic calls, so its managed value is false. The
# declared realizations are managed only while set; `stop_sequences` merges.
_ANTHROPIC_MANAGED_ARMS: dict[str, ManagedArm] = {
    "model": "reject",
    "messages": "reject",
    "system": "reject",
    "tools": "reject",
    "tool_choice": "reject",
    "stream": "reject",
    "temperature": "reject",
    "top_p": "reject",
    "max_tokens": "reject",
    "stop_sequences": "merge",
}
_ANTHROPIC_ALWAYS_MANAGED = frozenset({"model", "messages", "system", "tools", "tool_choice", "stream"})

# §8.2.1: the Messages API has none of these parameters, and a quiet drop is
# forbidden.
_UNSUPPORTED_FIELDS = ("seed", "frequency_penalty", "presence_penalty")

# §8.2.2 stop_reason -> finish_reason. Anything else maps to "error".
_FINISH_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "max_tokens": "length",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "pause_turn": "stop",
    "refusal": "content_filter",
}


class _AnthropicKeyAuth(httpx.Auth):
    # Sets the key per request, so it never sits in the client's default
    # headers, whose repr masks only Authorization-style headers. Once the
    # request has been sent, or has failed, the header is overwritten on the
    # request and on a 3xx response's redirect copy, since httpx errors and
    # responses keep both. httpcore's own copy of the raw headers is out of
    # reach here.
    def __init__(self, api_key: SecretStr) -> None:
        self._api_key = api_key

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        request.headers["x-api-key"] = self._api_key.get_secret_value()
        response: httpx.Response | None = None
        try:
            response = yield request
        finally:
            request.headers["x-api-key"] = "[redacted]"
            if response is not None and response.next_request is not None:
                response.next_request.headers["x-api-key"] = "[redacted]"


class AnthropicProvider(_ProviderBase[_StructuredPlan]):
    """Provider for the Anthropic Messages API.

    Args:
        model: The model to call, sent as the request's ``model``.
        api_key: The Anthropic API key, sent in the ``x-api-key`` header.
            ``None`` sends no key, for a gateway that adds its own.
        base_url: The API host root, without ``/v1``. Defaults to
            ``https://api.anthropic.com``.
        api_version: The ``anthropic-version`` header value.
        transport: An httpx transport to use instead of the network, for
            tests.
        timeout: Seconds before a request times out. Long ``max_tokens``
            or extended-thinking replies can take minutes. Connecting
            times out sooner, after at most 5 seconds.
        genai_system: The provider name on the typed events and spans.
        populate_caller_metadata: Whether the typed events carry the
            invocation's caller metadata.
    """

    _completions_path = "/v1/messages"
    _logger_name = "openarmature.llm.providers.anthropic"

    def __init__(
        self,
        *,
        model: str,
        api_key: SecretStr | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        api_version: str = _DEFAULT_API_VERSION,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 600.0,
        genai_system: str = "anthropic",
        populate_caller_metadata: bool = True,
    ) -> None:
        if api_key is not None and not isinstance(api_key, SecretStr):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("api_key must be a pydantic SecretStr; wrap the key with SecretStr(...)")
        # httpx echoes a header value it rejects in the error message, so a
        # malformed key is refused here, by a message that leaves it out.
        if api_key is not None and _unsafe_header_value(api_key.get_secret_value()):
            raise ValueError(
                "api_key has surrounding whitespace, a control character or a non-ASCII "
                "character, so it cannot be sent in a header; check how the key was loaded"
            )
        self.base_url = _validate_base_url(base_url)
        self.model = model
        self._genai_system = genai_system
        self._populate_caller_metadata = populate_caller_metadata
        self._client: httpx.AsyncClient = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"content-type": "application/json", "anthropic-version": api_version},
            auth=_AnthropicKeyAuth(api_key) if api_key is not None else None,
            transport=transport,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
        )

    async def ready(self) -> None:
        """Check that the API is reachable, the key is accepted and the
        bound model exists, by fetching the model's record. No tokens are
        billed.

        Raises:
            ProviderAuthentication: The key was rejected.
            ProviderInvalidModel: The model does not exist.
            ProviderUnavailable: The API could not be reached.
            ProviderInvalidResponse: The reply was not a model record.
        """
        path = f"/v1/models/{quote(self.model, safe='')}"
        try:
            resp = await self._client.get(path)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc) or type(exc).__name__) from exc
        if resp.status_code != 200:
            raise _classify_http_error(resp)
        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderInvalidResponse(f"GET {path} returned non-JSON body") from exc
        if not isinstance(body, dict):
            raise ProviderInvalidResponse(f"GET {path} returned a non-object body")
        # The endpoint resolves an alias to its full ID, so `id` need not equal self.model.
        model_id = cast("dict[str, Any]", body).get("id")
        if not isinstance(model_id, str) or not model_id:
            raise ProviderInvalidResponse(f"GET {path} returned no model id")

    # ------------------------------------------------------------------
    # The mapping's parts of complete()
    # ------------------------------------------------------------------

    def _plan_structured_output(
        self,
        messages: Sequence[Message],
        schema_dict: dict[str, Any] | None,
        *,
        tools: Sequence[Tool] | None,
        tool_choice: ToolChoice | None,
    ) -> _StructuredPlan:
        if schema_dict is not None:
            raise ProviderInvalidRequest(
                "AnthropicProvider does not support response_schema yet; "
                "parse the reply's text yourself, or use another provider for structured output"
            )
        return _StructuredPlan(messages=messages, path=None)

    def _stop_sequence_sent(self, body: Mapping[str, Any]) -> bool:
        stop = body.get("stop_sequences")
        return isinstance(stop, list) and len(cast("list[Any]", stop)) > 0

    def _classify_http_error(self, resp: httpx.Response) -> LlmProviderError:
        return _classify_http_error(resp)

    # ------------------------------------------------------------------
    # Request building (spec §8.2.1)
    # ------------------------------------------------------------------

    def _build_request_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool] | None,
        config: RuntimeConfig | None,
        schema_dict: dict[str, Any] | None,
        *,
        plan: _StructuredPlan | None = None,
        tool_choice: ToolChoice | None = None,
        collision_hint: Callable[[str], str | None] | None = None,
    ) -> dict[str, Any]:
        # §8.2.1: max_tokens is required, with no default substituted.
        if config is None or config.max_tokens is None:
            raise ProviderInvalidRequest(
                "max_tokens is required by the Anthropic Messages mapping; set RuntimeConfig.max_tokens"
            )
        for name in _UNSUPPORTED_FIELDS:
            if getattr(config, name) is not None:
                raise ProviderInvalidRequest(f"{name} is not supported by the Anthropic Messages API")
        body: dict[str, Any] = {"model": self.model, "max_tokens": config.max_tokens}
        system = [m.content for m in messages if isinstance(m, SystemMessage)]
        if system:
            body["system"] = "\n\n".join(system)
        body["messages"] = _messages_to_wire(messages)
        if tools:
            body["tools"] = [_tool_to_wire(t) for t in tools]
        if tool_choice is not None:
            body["tool_choice"] = _tool_choice_to_wire(tool_choice)
        if config.temperature is not None:
            body["temperature"] = config.temperature
        if config.top_p is not None:
            body["top_p"] = config.top_p
        if config.stop_sequences is not None:
            body["stop_sequences"] = config.stop_sequences
        if config.extras:
            extras = {k: _canonicalize_dict_keys(v) for k, v in config.extras.items()}
            # §8.2.1: stop_sequences is array-only, so a string extra is
            # malformed and, as for any merge-managed field, treated as absent.
            if "stop_sequences" in body and isinstance(extras.get("stop_sequences"), str):
                del extras["stop_sequences"]
            managed: dict[str, ManagedArm] = {
                key: arm
                for key, arm in _ANTHROPIC_MANAGED_ARMS.items()
                if key in body or key in _ANTHROPIC_ALWAYS_MANAGED
            }
            apply_managed_extras(
                body,
                extras,
                managed,
                managed_values={"stream": False},
                collision_hint=collision_hint,
            )
        # §8 wire-byte stability: every object, tool schemas and tool_use input
        # included, goes out with sorted keys.
        return _canonicalize_dict_keys(body)

    # ------------------------------------------------------------------
    # Response parsing (spec §8.2.2)
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        payload: dict[str, Any],
        schema_dict: dict[str, Any] | None,
        schema_class: type[BaseModel] | None,
        *,
        plan: _StructuredPlan | None = None,
    ) -> Response:
        stop_reason = payload.get("stop_reason")
        finish_reason: FinishReason = (
            _FINISH_REASONS.get(stop_reason, "error") if isinstance(stop_reason, str) else "error"
        )
        content_raw = payload.get("content")
        if not isinstance(content_raw, list):
            raise ProviderInvalidResponse("response has no content array")
        try:
            message = _wire_to_assistant_message(
                cast("list[Any]", content_raw), lenient_args=finish_reason == "error"
            )
        except ProviderInvalidResponse:
            raise
        except (ValidationError, ValueError, TypeError) as exc:
            raise ProviderInvalidResponse(f"could not parse assistant message: {exc}") from exc
        problem = empty_content_problem(message, finish_reason)
        if problem is not None:
            raise ProviderInvalidResponse(problem)

        usage_raw = payload.get("usage")
        if isinstance(usage_raw, dict):
            usage_wire = cast("dict[str, Any]", usage_raw)
            prompt = nonneg_int(usage_wire.get("input_tokens"), field="input_tokens", source="llm provider")
            completion = nonneg_int(
                usage_wire.get("output_tokens"), field="output_tokens", source="llm provider"
            )
            # §8.2.2: the total is derived, and is null when either addend is
            # unreported rather than the surviving one.
            total = prompt + completion if prompt is not None and completion is not None else None
            usage = Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)
        else:
            usage = Usage(prompt_tokens=None, completion_tokens=None, total_tokens=None)

        response_id = payload.get("id")
        response_model = payload.get("model")
        return Response(
            message=message,
            finish_reason=finish_reason,
            usage=usage,
            raw=payload,
            response_id=response_id if isinstance(response_id, str) else None,
            response_model=response_model if isinstance(response_model, str) else None,
        )


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


def _unsafe_header_value(value: str) -> bool:
    return value != value.strip() or any(not (" " <= ch <= "~") for ch in value)


def _validate_base_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    path = urlparse(normalized).path.rstrip("/")
    if path.endswith("/v1") or path.endswith("/v1/messages"):
        raise ValueError(
            "AnthropicProvider base_url must not end with '/v1' or '/v1/messages'; the provider "
            f"appends '/v1/messages' itself. Pass the host root instead. Got: {base_url!r}"
        )
    return normalized


# §8.2.1.2: each run of tool messages collapses into one user message of
# tool_result blocks, in order. System messages go to the top-level field.
def _messages_to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, ToolMessage):
            results.append({"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.content})
            continue
        if results:
            out.append({"role": "user", "content": results})
            results = []
        out.append(_user_to_wire(msg) if isinstance(msg, UserMessage) else _assistant_to_wire(msg))
    if results:
        out.append({"role": "user", "content": results})
    return out


def _user_to_wire(msg: UserMessage) -> dict[str, Any]:
    if isinstance(msg.content, str):
        return {"role": "user", "content": msg.content}
    entries = [entry for block in msg.content if (entry := _content_block_to_wire(block)) is not None]
    if not entries:
        raise ProviderInvalidRequest(
            "user message: no content is left once its empty signed text blocks are dropped"
        )
    return {"role": "user", "content": entries}


def _assistant_to_wire(msg: AssistantMessage) -> dict[str, Any]:
    if isinstance(msg.content, str) and not msg.tool_calls:
        return {"role": "assistant", "content": msg.content}
    entries: list[dict[str, Any]] = []
    if isinstance(msg.content, str):
        if msg.content:
            entries.append({"type": "text", "text": msg.content})
    else:
        for block in msg.content:
            if isinstance(block, ThinkingBlock):
                # This mapping reads an unsigned thinking block as another
                # provider's, since Anthropic signs all of its own, and
                # §3.1.7 strips a block another provider produced.
                if block.signature:
                    entries.append({"type": "thinking", "thinking": block.text, "signature": block.signature})
            elif isinstance(block, RedactedThinkingBlock):
                entries.append({"type": "redacted_thinking", "data": block.data})
            elif (entry := _content_block_to_wire(block)) is not None:
                entries.append(entry)
    for call in msg.tool_calls or ():
        entries.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments or {}})
    # §3.1.7: a message the strip leaves empty is rejected, not sent empty.
    if not entries:
        raise ProviderInvalidRequest(
            "assistant message: no content is left once the blocks another provider produced "
            "are stripped, and it has no tool calls"
        )
    return {"role": "assistant", "content": entries}


# §8.2.1.1. Anthropic signs no text blocks, so a TextBlock signature came from
# another provider: it is stripped (§3.1.7), and a block left empty is dropped.
# The image `detail` hint has no Anthropic form and is dropped.
def _content_block_to_wire(block: ContentBlock) -> dict[str, Any] | None:
    if isinstance(block, TextBlock):
        return {"type": "text", "text": block.text} if block.text else None
    if not isinstance(block, ImageBlock):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"unhandled content block type: {type(block).__name__}")
    if isinstance(block.source, ImageSourceInline):
        source: dict[str, Any] = {
            "type": "base64",
            "media_type": block.media_type,
            "data": block.source.base64_data,
        }
    else:
        source = {"type": "url", "url": block.source.url}
    return {"type": "image", "source": source}


def _tool_to_wire(tool: Tool) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}


def _tool_choice_to_wire(tool_choice: ToolChoice) -> dict[str, Any]:
    if isinstance(tool_choice, ForceTool):
        return {"type": "tool", "name": tool_choice.name}
    # §8.2.1: the spec's "required" is Anthropic's "any".
    return {"type": "any" if tool_choice == "required" else tool_choice}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------


# §8.2.2: text / thinking / redacted_thinking entries become blocks in order,
# tool_use entries become tool calls, and any other entry type stays in `raw`
# only. An empty unsigned text entry carries nothing and is left out too. With
# nothing left, the content is "", not an empty list.
def _wire_to_assistant_message(content: list[Any], *, lenient_args: bool) -> AssistantMessage:
    blocks: list[TextBlock | ThinkingBlock | RedactedThinkingBlock] = []
    tool_calls: list[ToolCall] = []
    for raw in content:
        if not isinstance(raw, dict):
            raise ProviderInvalidResponse("content entry is not an object")
        entry = cast("dict[str, Any]", raw)
        kind = entry.get("type")
        if kind == "text":
            text = entry.get("text")
            if not isinstance(text, str):
                raise ProviderInvalidResponse("text entry has no string text")
            if text:
                blocks.append(TextBlock(text=text))
        elif kind == "thinking":
            signature = entry.get("signature")
            # Anthropic signs every thinking block, and the send side reads an
            # unsigned one as another provider's and strips it.
            if not isinstance(signature, str) or not signature:
                raise ProviderInvalidResponse("thinking entry has no signature")
            blocks.append(
                ThinkingBlock.model_validate({"text": entry.get("thinking"), "signature": signature})
            )
        elif kind == "redacted_thinking":
            blocks.append(RedactedThinkingBlock.model_validate({"data": entry.get("data")}))
        elif kind == "tool_use":
            tool_calls.append(_wire_to_tool_call(entry, lenient_args=lenient_args))
    return AssistantMessage(content=blocks or "", tool_calls=tool_calls or None)


def _wire_to_tool_call(entry: dict[str, Any], *, lenient_args: bool) -> ToolCall:
    call_id = entry.get("id")
    name = entry.get("name")
    if not isinstance(call_id, str):
        raise ProviderInvalidResponse("tool_use.id missing or not a string")
    if not isinstance(name, str):
        raise ProviderInvalidResponse("tool_use.name missing or not a string")
    arguments = entry.get("input")
    if not isinstance(arguments, dict):
        # llm-provider §3: under finish_reason "error" a tool call whose
        # arguments could not be read keeps arguments=None.
        if not lenient_args:
            raise ProviderInvalidResponse("tool_use.input is not an object")
        return ToolCall(id=call_id, name=name, arguments=None)
    return ToolCall(id=call_id, name=name, arguments=cast("dict[str, Any]", arguments))


# ---------------------------------------------------------------------------
# Error mapping (spec §8.2.3)
# ---------------------------------------------------------------------------


def _classify_http_error(resp: httpx.Response) -> LlmProviderError:
    status = resp.status_code
    try:
        body_raw = resp.json()
    except ValueError:
        body_raw = {}
    body = cast("dict[str, Any]", body_raw) if isinstance(body_raw, dict) else {}
    error_raw = body.get("error")
    error = cast("dict[str, Any]", error_raw) if isinstance(error_raw, dict) else {}
    error_type = error.get("type")
    message_raw = error.get("message")
    message = message_raw if isinstance(message_raw, str) else f"HTTP {status}"

    if status in (401, 402, 403):
        return ProviderAuthentication(message)
    if status == 404:
        if error_type == "not_found_error" and "model" in message.lower():
            return ProviderInvalidModel(message)
        return ProviderUnavailable(message)
    if status == 413:
        return ProviderInvalidRequest(message)
    if status == 429:
        return ProviderRateLimit(message, retry_after=parse_retry_after(resp.headers.get("retry-after")))
    if status == 400:
        if _looks_like_content_rejection(message):
            return ProviderUnsupportedContentBlock(
                message,
                block_type=_extract_rejected_block_type(None, message),
                reason=message,
            )
        return ProviderInvalidRequest(message)
    return ProviderUnavailable(message)


# §8.2.3: the detection rule for a 400 that rejects a content block is
# implementation-defined. Anthropic reports it as an invalid_request_error whose
# message names the media and says it is unsupported.
def _looks_like_content_rejection(message: str) -> bool:
    lower = message.lower()
    names_media = any(word in lower for word in ("image", "media type", "media_type", "document", "pdf"))
    unsupported = any(phrase in lower for phrase in ("not supported", "unsupported", "does not support"))
    return names_media and unsupported


__all__ = ["AnthropicProvider"]
