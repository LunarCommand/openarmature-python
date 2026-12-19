# Spec: realizes llm-provider §8.2 (Anthropic Messages mapping): §8.2.1 request,
# §8.2.1.1 content blocks, §8.2.1.2 the tool-role collapse, §8.2.2 response,
# §8.2.3 errors, and §8.2.5 structured output with both §8.2.5.1 fallbacks.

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
API has no such parameters. So is a call with more than four cache breakpoints,
automatic caching counting as one, since the API accepts no more.

A call with ``response_schema`` gets structured output in one of three ways,
chosen by the ``structured_output`` constructor argument. ``"native"`` sends the
schema as ``output_config.format``. ``"tool_coercion"`` forces a synthetic tool
whose input schema is the response schema, and reports the tool's input as the
reply's text. ``"prompt_augmentation"`` adds the schema to the ``system``
prompt. The typed LLM events report which one a call used as
``structured_output_path``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast, get_args
from urllib.parse import quote, urlparse

import httpx
from pydantic import BaseModel, SecretStr, ValidationError

from openarmature._headers import check_api_key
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
    StructuredOutputInvalid,
)
from ..messages import (
    AssistantMessage,
    CacheBreakpoint,
    CacheTtl,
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
    _assistant_text,
)
from ..response import FinishReason, ParsedValue, Response, RuntimeConfig, Usage, empty_content_problem
from ._base import _ProviderBase, _StructuredPlan
from ._common import (
    _augment_messages_with_schema_directive,
    _breakpoint_class,
    _canonicalize_dict_keys,
    _parse_and_validate,
    _schema_directive,
    parse_retry_after,
)
from .openai import _extract_rejected_block_type

_DEFAULT_BASE_URL = "https://api.anthropic.com"
_DEFAULT_API_VERSION = "2023-06-01"

# Each value is also the structured_output_path a call on it reports
# (graph-engine §6), so the body, the parser and the event read one value.
_StructuredOutputPath = Literal["native", "tool_coercion", "prompt_augmentation"]
_STRUCTURED_OUTPUT_PATHS: frozenset[str] = frozenset(get_args(_StructuredOutputPath))

# §8.2.5.1 tool-call coercion. The synthetic tool is added only to a call with
# no tools of its own, so its name cannot collide with a caller's.
_SYNTHETIC_TOOL_NAME = "structured_output"
_SYNTHETIC_TOOL_DESCRIPTION = "Return the response as this tool's input, matching its input schema."

# §8.2.1 managed wire fields (§6 Managed-field collision, proposals 0105 +
# 0108). The structural keys are managed on every call, as §8.1 manages its own;
# §8.2 adds `system`, which the mapping builds from the caller's system messages.
# `stream` is managed on every call because every call fixes a stream mode, and
# this mapping only sends atomic calls, so its managed value is false. The
# declared realizations are managed only while the mapping produces them, which
# for `cache_control` means `prompt_cache.automatic` is true; `stop_sequences`
# merges.
# `output_config` is managed member-wise on the native structured-output path,
# by _merge_output_config, rather than through these arms.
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
    "cache_control": "reject",
    "stop_sequences": "merge",
}
_ANTHROPIC_ALWAYS_MANAGED = frozenset({"model", "messages", "system", "tools", "tool_choice", "stream"})

# §8.2.1: the Messages API has none of these parameters, and a quiet drop is
# forbidden.
_UNSUPPORTED_FIELDS = ("seed", "frequency_penalty", "presence_penalty")

# §6 *Prompt caching*: Anthropic's value for each lifetime class.
_TTL: dict[CacheTtl, str] = {"short": "5m", "long": "1h"}

# §8.2.1 *The breakpoint limit*. Automatic caching takes one of the four.
_MAX_BREAKPOINTS = 4

# §8.2.1 *Cache breakpoints*: Anthropic refuses cache_control on these entries.
_UNCACHEABLE_ENTRIES = frozenset({"thinking", "redacted_thinking"})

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


@dataclass(frozen=True)
class _AnthropicPlan(_StructuredPlan):
    # The system message in ``messages`` that holds the schema directive, when it
    # has one of its own. The body builder finds it by identity, so it keeps its
    # place in a reask's longer message list.
    directive: SystemMessage | None = None


class AnthropicProvider(_ProviderBase[_AnthropicPlan]):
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
        structured_output: How a call with ``response_schema`` gets
            structured output. ``"native"`` sends the schema as
            ``output_config.format``, for models that support it.
            ``"tool_coercion"`` forces a synthetic tool whose input schema
            is the response schema, for older models; a call that passes a
            non-empty ``tools`` list or any ``tool_choice`` uses
            ``"prompt_augmentation"`` instead. ``"prompt_augmentation"``
            adds the schema to the ``system`` prompt.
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
        structured_output: _StructuredOutputPath = "native",
        genai_system: str = "anthropic",
        populate_caller_metadata: bool = True,
    ) -> None:
        # The Literal is not enforced at runtime, and an unknown value would
        # otherwise fall through to the free-form wire shape unnoticed.
        if structured_output not in _STRUCTURED_OUTPUT_PATHS:
            raise ValueError(
                f"structured_output must be one of {sorted(_STRUCTURED_OUTPUT_PATHS)} "
                f"(got {structured_output!r})"
            )
        if api_key is not None and not isinstance(api_key, SecretStr):  # pyright: ignore[reportUnnecessaryIsInstance]
            # Keeps the key out of a traceback that records locals.
            del api_key
            raise TypeError("api_key must be a pydantic SecretStr; wrap the key with SecretStr(...)")
        if api_key is not None:
            # An empty x-api-key is a legal header, and the API answers it
            # with a 401 rather than a transport error.
            check_api_key(api_key.get_secret_value(), allow_empty=True)
        self.base_url = _validate_base_url(base_url)
        self.model = model
        self._structured_output: _StructuredOutputPath = structured_output
        self._genai_system = genai_system
        self._populate_caller_metadata = populate_caller_metadata
        self._client: httpx.AsyncClient = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"content-type": "application/json", "anthropic-version": api_version},
            auth=_AnthropicKeyAuth(api_key) if api_key is not None else None,
            transport=transport,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
        )

    @property
    def structured_output(self) -> _StructuredOutputPath:
        """How a call with ``response_schema`` gets structured output:
        ``"native"``, ``"tool_coercion"`` or ``"prompt_augmentation"``. A
        ``"tool_coercion"`` provider uses ``"prompt_augmentation"`` for a
        call that passes a non-empty ``tools`` list or any ``tool_choice``.
        """
        return self._structured_output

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
    ) -> _AnthropicPlan:
        if schema_dict is None:
            return _AnthropicPlan(messages=messages, path=None)
        path = self._structured_output
        # §8.2.5.1: coercion is unavailable when the caller supplies tools. A
        # tool_choice of the caller's own is overridden by the forced synthetic
        # tool too, so it rules coercion out the same way.
        if path == "tool_coercion" and (tools or tool_choice is not None):
            path = "prompt_augmentation"
        if path != "prompt_augmentation":
            return _AnthropicPlan(messages=messages, path=path)
        # §8.2.5.1: the caller's messages are left unchanged, so both branches
        # send a copy, and the directive reaches the `system` field.
        system = [msg for msg in messages if isinstance(msg, SystemMessage)]
        if not _any_marked(system):
            return _AnthropicPlan(
                messages=_augment_messages_with_schema_directive(messages, schema_dict), path=path
            )
        # §8.2.5.1: beside a marked system message the directive goes after all the
        # caller's, in a block of its own. System messages lead the list (§5).
        directive = SystemMessage(content=_schema_directive(schema_dict))
        augmented = list(messages)
        augmented.insert(len(system), directive)
        return _AnthropicPlan(messages=augmented, path=path, directive=directive)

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
        plan: _AnthropicPlan | None = None,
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
        call_ttl = config.prompt_cache.ttl if config.prompt_cache is not None else None
        system = [m for m in messages if isinstance(m, SystemMessage)]
        if system:
            body["system"] = _system_to_wire(
                system, directive=plan.directive if plan is not None else None, call_ttl=call_ttl
            )
        body["messages"] = _messages_to_wire(messages, call_ttl)
        if tools:
            body["tools"] = [_tool_to_wire(t, call_ttl) for t in tools]
        if tool_choice is not None:
            body["tool_choice"] = _tool_choice_to_wire(tool_choice)
        if config.temperature is not None:
            body["temperature"] = config.temperature
        if config.top_p is not None:
            body["top_p"] = config.top_p
        if config.stop_sequences is not None:
            body["stop_sequences"] = config.stop_sequences
        # §8.2.1 *Prompt caching*: Anthropic does not cache automatically unless
        # asked, so automatic: false sends nothing, as does a ttl on its own.
        if config.prompt_cache is not None and config.prompt_cache.automatic is True:
            body["cache_control"] = _cache_control(call_ttl)
        _check_breakpoint_limit(body)
        path = _structured_path(plan, schema_dict)
        if path == "native":
            # §8.2.5: the schema goes verbatim, and the GA field needs no beta header.
            body["output_config"] = {"format": {"type": "json_schema", "schema": schema_dict}}
        elif path == "tool_coercion":
            # §8.2.5.1: the plan takes this path only for a call with no tools
            # and no tool_choice of its own, so nothing of the caller's is replaced.
            body["tools"] = [
                {
                    "name": _SYNTHETIC_TOOL_NAME,
                    "description": _SYNTHETIC_TOOL_DESCRIPTION,
                    "input_schema": schema_dict,
                }
            ]
            body["tool_choice"] = {"type": "tool", "name": _SYNTHETIC_TOOL_NAME}
        if config.extras:
            extras = {k: _canonicalize_dict_keys(v) for k, v in config.extras.items()}
            # §8.2.1: stop_sequences is array-only, so a string extra is
            # malformed and, as for any merge-managed field, treated as absent.
            if "stop_sequences" in body and isinstance(extras.get("stop_sequences"), str):
                del extras["stop_sequences"]
            if "output_config" in body and "output_config" in extras:
                body["output_config"] = _merge_output_config(
                    body["output_config"], extras.pop("output_config")
                )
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
        plan: _AnthropicPlan | None = None,
    ) -> Response:
        stop_reason = payload.get("stop_reason")
        finish_reason: FinishReason = (
            _FINISH_REASONS.get(stop_reason, "error") if isinstance(stop_reason, str) else "error"
        )
        content_raw = payload.get("content")
        if not isinstance(content_raw, list):
            raise ProviderInvalidResponse("response has no content array")
        content = cast("list[Any]", content_raw)
        path = _structured_path(plan, schema_dict)
        synthetic_inputs: list[str] = []
        if path == "tool_coercion":
            content, synthetic_inputs = _synthetic_tool_use_as_text(content)
        try:
            message = _wire_to_assistant_message(content, lenient_args=finish_reason == "error")
        except ProviderInvalidResponse:
            raise
        except (ValidationError, ValueError, TypeError) as exc:
            raise ProviderInvalidResponse(f"could not parse assistant message: {exc}") from exc
        if path == "tool_coercion":
            if message.tool_calls:
                names = ", ".join(repr(call.name) for call in message.tool_calls)
                raise ProviderInvalidResponse(
                    f"the reply holds tool calls ({names}) that the tool_coercion path cannot read "
                    f"as structured output; the request offered only the {_SYNTHETIC_TOOL_NAME!r} tool"
                )
            if finish_reason == "tool_calls":
                # The forced synthetic tool ended the turn, and its input is now
                # the reply's text, so the turn reads as one that ended normally.
                finish_reason = "stop"
        problem = empty_content_problem(message, finish_reason)
        if problem is not None:
            raise ProviderInvalidResponse(problem)

        usage_raw = payload.get("usage")
        if isinstance(usage_raw, dict):
            usage = _wire_to_usage(cast("dict[str, Any]", usage_raw))
        else:
            usage = Usage(prompt_tokens=None, completion_tokens=None, total_tokens=None)

        response_id_raw = payload.get("id")
        response_id = response_id_raw if isinstance(response_id_raw, str) else None
        response_model_raw = payload.get("model")
        response_model = response_model_raw if isinstance(response_model_raw, str) else None

        # §8.2.5: a refusal, a max_tokens cut or a wrong enum capitalization is
        # surfaced with its finish_reason, never coerced. A reply that calls one
        # of the caller's tools carries no structured content.
        parsed: ParsedValue = None
        try:
            if path == "tool_coercion" and schema_dict is not None:
                parsed = _parse_coerced(synthetic_inputs, message, finish_reason, schema_dict, schema_class)
            elif schema_dict is not None and finish_reason != "tool_calls":
                parsed = _parse_and_validate(_assistant_text(message.content), schema_dict, schema_class)
        except StructuredOutputInvalid as exc:
            exc.finish_reason = finish_reason
            exc.usage = usage
            exc.response_id = response_id
            exc.response_model = response_model
            raise

        return Response(
            message=message,
            finish_reason=finish_reason,
            usage=usage,
            raw=payload,
            parsed=parsed,
            response_id=response_id,
            response_model=response_model,
        )


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


def _validate_base_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    path = urlparse(normalized).path.rstrip("/")
    if path.endswith("/v1") or path.endswith("/v1/messages"):
        raise ValueError(
            "AnthropicProvider base_url must not end with '/v1' or '/v1/messages'; the provider "
            f"appends '/v1/messages' itself. Pass the host root instead. Got: {base_url!r}"
        )
    return normalized


def _any_marked(messages: Sequence[SystemMessage]) -> bool:
    return any(msg.cache_breakpoint is not None for msg in messages)


def _cache_control(lifetime: CacheTtl | None) -> dict[str, str]:
    return {"type": "ephemeral"} if lifetime is None else {"type": "ephemeral", "ttl": _TTL[lifetime]}


def _with_cache_control(
    entry: dict[str, Any], markers: Sequence[CacheBreakpoint | None], call_ttl: CacheTtl | None
) -> dict[str, Any]:
    landed = [marker for marker in markers if marker is not None]
    if not landed:
        return entry
    return {**entry, "cache_control": _cache_control(_breakpoint_class(landed, call_ttl))}


# §8.2.1 *Marked user and assistant messages*: each entry carries its own block's
# marker, and the message's marker lands on the last entry that can carry one. With
# no such entry the message's marker sends nothing.
def _mark_entries(
    entries: Sequence[tuple[dict[str, Any], CacheBreakpoint | None]],
    message_marker: CacheBreakpoint | None,
    call_ttl: CacheTtl | None,
) -> list[dict[str, Any]]:
    last = max(
        (idx for idx, (entry, _) in enumerate(entries) if entry["type"] not in _UNCACHEABLE_ENTRIES),
        default=None,
    )
    return [
        _with_cache_control(entry, (marker, message_marker if idx == last else None), call_ttl)
        for idx, (entry, marker) in enumerate(entries)
    ]


# §8.2.1 *Marked system messages*: one text block per system message, so each
# breakpoint stays where the caller put it, with texts that concatenate to the
# joined string. §8.2.5.1: the directive's block comes last and brings its own
# separator, so the caller's blocks are the ones a call without it sends.
def _system_to_wire(
    system: Sequence[SystemMessage], *, directive: SystemMessage | None, call_ttl: CacheTtl | None
) -> str | list[dict[str, Any]]:
    if not _any_marked(system):
        return "\n\n".join(msg.content for msg in system)
    caller = [msg for msg in system if msg is not directive]
    last = len(caller) - 1
    blocks = [
        _with_cache_control(
            {"type": "text", "text": msg.content if idx == last else f"{msg.content}\n\n"},
            (msg.cache_breakpoint,),
            call_ttl,
        )
        for idx, msg in enumerate(caller)
    ]
    if directive is not None:
        blocks.append({"type": "text", "text": f"\n\n{directive.content}"})
    return blocks


# §8.2.1 *The breakpoint limit*: the count is of cache_control entries, so merged
# markers count once and a marker that landed nowhere counts zero. It runs before
# extras are applied, since an extras cache_control is not counted.
def _check_breakpoint_limit(body: Mapping[str, Any]) -> None:
    entries: list[dict[str, Any]] = [*body.get("tools", ())]
    for content in (body.get("system"), *(msg["content"] for msg in body["messages"])):
        if isinstance(content, list):
            entries.extend(cast("list[dict[str, Any]]", content))
    marked = sum("cache_control" in entry for entry in entries)
    automatic = "cache_control" in body
    if marked + automatic > _MAX_BREAKPOINTS:
        raise ProviderInvalidRequest(
            f"the request has {marked} cache breakpoints"
            + (" and automatic caching, which takes one more" if automatic else "")
            + f"; Anthropic accepts at most {_MAX_BREAKPOINTS} per request"
        )


# §8.2.1.2: each run of tool messages collapses into one user message of
# tool_result blocks, in order. System messages go to the top-level field.
def _messages_to_wire(messages: Sequence[Message], call_ttl: CacheTtl | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, ToolMessage):
            results.append(
                _with_cache_control(
                    {"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.content},
                    (msg.cache_breakpoint,),
                    call_ttl,
                )
            )
            continue
        if results:
            out.append({"role": "user", "content": results})
            results = []
        out.append(
            _user_to_wire(msg, call_ttl)
            if isinstance(msg, UserMessage)
            else _assistant_to_wire(msg, call_ttl)
        )
    if results:
        out.append({"role": "user", "content": results})
    return out


# §8.2.1.1: a marked string goes out as a text block, so there is an entry to mark.
# An unmarked one keeps the string form.
def _string_to_wire(
    content: str, marker: CacheBreakpoint | None, call_ttl: CacheTtl | None
) -> str | list[dict[str, Any]]:
    if marker is None:
        return content
    return _mark_entries([({"type": "text", "text": content}, None)], marker, call_ttl)


def _user_to_wire(msg: UserMessage, call_ttl: CacheTtl | None) -> dict[str, Any]:
    if isinstance(msg.content, str):
        return {"role": "user", "content": _string_to_wire(msg.content, msg.cache_breakpoint, call_ttl)}
    entries = [
        (entry, block.cache_breakpoint)
        for block in msg.content
        if (entry := _content_block_to_wire(block)) is not None
    ]
    if not entries:
        raise ProviderInvalidRequest(
            "user message: no content is left once its empty signed text blocks are dropped"
        )
    return {"role": "user", "content": _mark_entries(entries, msg.cache_breakpoint, call_ttl)}


def _assistant_to_wire(msg: AssistantMessage, call_ttl: CacheTtl | None) -> dict[str, Any]:
    if isinstance(msg.content, str) and not msg.tool_calls:
        return {
            "role": "assistant",
            "content": _string_to_wire(msg.content, msg.cache_breakpoint, call_ttl),
        }
    entries: list[tuple[dict[str, Any], CacheBreakpoint | None]] = []
    if isinstance(msg.content, str):
        if msg.content:
            entries.append(({"type": "text", "text": msg.content}, None))
    else:
        for block in msg.content:
            if isinstance(block, ThinkingBlock):
                # This mapping reads an unsigned thinking block as another
                # provider's, since Anthropic signs all of its own, and
                # §3.1.7 strips a block another provider produced.
                if block.signature:
                    thinking = {"type": "thinking", "thinking": block.text, "signature": block.signature}
                    entries.append((thinking, None))
            elif isinstance(block, RedactedThinkingBlock):
                entries.append(({"type": "redacted_thinking", "data": block.data}, None))
            elif (entry := _content_block_to_wire(block)) is not None:
                entries.append((entry, block.cache_breakpoint))
    for call in msg.tool_calls or ():
        tool_use = {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments or {}}
        entries.append((tool_use, None))
    # §3.1.7: a message the strip leaves empty is rejected, not sent empty.
    if not entries:
        raise ProviderInvalidRequest(
            "assistant message: no content is left once the blocks another provider produced "
            "are stripped, and it has no tool calls"
        )
    return {"role": "assistant", "content": _mark_entries(entries, msg.cache_breakpoint, call_ttl)}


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


def _tool_to_wire(tool: Tool, call_ttl: CacheTtl | None) -> dict[str, Any]:
    entry = {"name": tool.name, "description": tool.description, "input_schema": tool.parameters}
    return _with_cache_control(entry, (tool.cache_breakpoint,), call_ttl)


def _tool_choice_to_wire(tool_choice: ToolChoice) -> dict[str, Any]:
    if isinstance(tool_choice, ForceTool):
        return {"type": "tool", "name": tool_choice.name}
    # §8.2.1: the spec's "required" is Anthropic's "any".
    return {"type": "any" if tool_choice == "required" else tool_choice}


def _structured_path(plan: _AnthropicPlan | None, schema_dict: dict[str, Any] | None) -> str | None:
    if schema_dict is None:
        return None
    return plan.path if plan is not None else "native"


# §6 managed-field collision. The native path builds only output_config's
# `format` member, so the other members of an extras output_config, such as
# `effort`, merge in. An extras `format` equal to the mapping's is a no-op and a
# different one is rejected, as for any non-additive managed value. No
# RuntimeConfig field realizes output_config, so the per-attempt collision hint,
# which names one, does not apply.
#
# Off the native path the mapping builds no output_config and an extras one goes
# out as written. §8.2.5's "the request MUST NOT include output_config" for a
# call without response_schema is read as binding what the mapping adds, not a
# caller's extras: `effort` rides on output_config on any call.
def _merge_output_config(managed: dict[str, Any], extra: Any) -> dict[str, Any]:
    if not isinstance(extra, dict):
        raise ProviderInvalidRequest(
            "extras key 'output_config' is not an object, so it cannot merge with the "
            "output_config the mapping builds for response_schema"
        )
    extra_map = cast("dict[str, Any]", extra)
    if "format" in extra_map and extra_map["format"] != managed["format"]:
        raise ProviderInvalidRequest(
            "extras key 'output_config' sets a format that conflicts with the one the mapping "
            "builds from response_schema; a managed field cannot be overridden via extras"
        )
    return {**extra_map, **managed}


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
            if signature is not None and not isinstance(signature, str):
                raise ProviderInvalidResponse("thinking entry has a signature that is not a string")
            # §3.1.4: the signature is optional, and an empty one is none. The
            # next send strips the unsigned block as another provider's (§3.1.7).
            blocks.append(
                ThinkingBlock.model_validate({"text": entry.get("thinking"), "signature": signature or None})
            )
        elif kind == "redacted_thinking":
            blocks.append(RedactedThinkingBlock.model_validate({"data": entry.get("data")}))
        elif kind == "tool_use":
            tool_calls.append(_wire_to_tool_call(entry, lenient_args=lenient_args))
    return AssistantMessage(content=blocks or "", tool_calls=tool_calls or None)


# §8.2.5.1: the synthetic tool's input becomes the reply's text, as JSON, so a
# failure carries it as output_content for the event and for a reask. Returns the
# rewritten content and each synthetic input's JSON. `raw` keeps the entry as
# sent. An entry with no input is left for the tool_use checks to report.
def _synthetic_tool_use_as_text(content: list[Any]) -> tuple[list[Any], list[str]]:
    out: list[Any] = []
    inputs: list[str] = []
    for raw in content:
        entry = cast("dict[str, Any]", raw) if isinstance(raw, dict) else None
        if (
            entry is not None
            and entry.get("type") == "tool_use"
            and entry.get("name") == _SYNTHETIC_TOOL_NAME
            and "input" in entry
        ):
            try:
                text = json.dumps(entry["input"], ensure_ascii=False, separators=(",", ":"))
            except RecursionError as exc:
                # The decoder allows deeper nesting than the encoder can rewrite.
                raise ProviderInvalidResponse(
                    f"the {_SYNTHETIC_TOOL_NAME!r} tool input is nested too deeply to read"
                ) from exc
            out.append({"type": "text", "text": text})
            inputs.append(text)
        else:
            out.append(raw)
    return out, inputs


# §8.2.5.1: Response.parsed comes from the synthetic tool's input alone, so text
# beside the call is not part of the value, and a reply without the call has
# none. §8.2.5: a cut or refused reply is surfaced, never validated into a value;
# a tool call cut off at max_tokens comes back with an empty input, which a
# schema with no required properties would accept. §7: output_content is the
# whole mapped message, text beside the call included, so a failure carries it
# rather than the input alone.
def _parse_coerced(
    synthetic_inputs: list[str],
    message: AssistantMessage,
    finish_reason: FinishReason,
    schema_dict: dict[str, Any],
    schema_class: type[BaseModel] | None,
) -> ParsedValue:
    output_content = _assistant_text(message.content)
    if finish_reason == "length":
        raise StructuredOutputInvalid(
            "response was cut off before the structured output was complete",
            response_schema=schema_dict,
            output_content=output_content,
            error_message="the reply stopped at max_tokens, so its structured output may be partial",
        )
    if finish_reason == "content_filter":
        raise StructuredOutputInvalid(
            "response was refused",
            response_schema=schema_dict,
            output_content=output_content,
            error_message="the model refused, so the reply may not follow the schema",
        )
    if not synthetic_inputs:
        raise StructuredOutputInvalid(
            f"response has no {_SYNTHETIC_TOOL_NAME!r} tool call",
            response_schema=schema_dict,
            output_content=output_content,
            error_message=f"the reply did not call the {_SYNTHETIC_TOOL_NAME} tool, so it has no input",
        )
    try:
        return _parse_and_validate("".join(synthetic_inputs), schema_dict, schema_class)
    except StructuredOutputInvalid as exc:
        exc.output_content = output_content
        raise


_CACHE_COUNTERS = (
    ("cache_read_input_tokens", "cached_tokens"),
    ("cache_creation_input_tokens", "cache_creation_tokens"),
)


def _wire_to_usage(wire: dict[str, Any]) -> Usage:
    """Map an Anthropic ``usage`` object onto ``Usage``."""
    # llm-provider §8.2.2: prompt_tokens is Anthropic's total input, the
    # uncached count plus both cache counters. A cache counter missing or null
    # adds nothing; one present but malformed makes prompt_tokens, and so
    # total_tokens, not reported (§7 Malformed usage counter), while the other
    # counters stand. A derived total is null when either addend is.
    source = "llm provider"
    prompt = nonneg_int(wire.get("input_tokens"), field="input_tokens", source=source)
    completion = nonneg_int(wire.get("output_tokens"), field="output_tokens", source=source)
    cache_fields: dict[str, int | None] = {}
    for wire_key, field in _CACHE_COUNTERS:
        value = wire.get(wire_key)
        if value is None:
            continue
        count = nonneg_int(value, field=wire_key, source=source)
        cache_fields[field] = count
        prompt = prompt + count if prompt is not None and count is not None else None
    creation = wire.get("cache_creation")
    if isinstance(creation, dict):
        long_ttl = cast("dict[str, Any]", creation).get("ephemeral_1h_input_tokens")
        if long_ttl is not None:
            cache_fields["cache_creation_long_ttl_tokens"] = nonneg_int(
                long_ttl, field="ephemeral_1h_input_tokens", source=source
            )
    total = prompt + completion if prompt is not None and completion is not None else None
    return Usage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total, **cache_fields)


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
