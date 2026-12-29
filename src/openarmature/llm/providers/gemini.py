# Spec: realizes llm-provider §8.3 (Gemini generateContent mapping) for atomic
# calls: §8.3.1 request, §8.3.1.1 parts, §8.3.1.2 the tool-role collapse, §8.3.2
# response and §8.3.3 errors. §8.3.5 structured output and §8.3.6 streaming are
# not implemented.

"""Google Gemini API provider.

Implements the :class:`Provider` Protocol against the Gemini API's
``generateContent`` method (``POST /v1beta/models/{model}:generateContent``).
System messages go to the request's ``systemInstruction``, assistant turns go
as ``model`` turns, and tool calls and tool results travel as ``functionCall``
and ``functionResponse`` parts.

Gemini attaches thought signatures to the parts of a reply. Each one stays on
the block or tool call it arrived with, so passing the reply back as history
returns every signature in place, as Gemini requires.

A response's ``message.content`` is a list of blocks, or ``""`` when the reply
has no text, thought summary or signed text part, as for a reply that only
calls tools or one cut short with nothing left. A function call's signature is
on ``ToolCall.signature``. Sampling settings go under ``generationConfig``, and
so do ``RuntimeConfig.extras``. Gemini caches on its own, so ``prompt_cache``
and cache breakpoints send nothing.

A call with ``response_schema`` raises :class:`ProviderInvalidRequest` before
sending, since structured output is not implemented yet.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, cast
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

_GOOGLE_HOST = "generativelanguage.googleapis.com"
_DEFAULT_BASE_URL = f"https://{_GOOGLE_HOST}"
_API_PREFIX = "/v1beta"

# The one-word prompt whose tokens ready() counts. countTokens is not billed.
_COUNT_TOKENS_PROBE = {"contents": [{"role": "user", "parts": [{"text": "ping"}]}]}

# §8.3.1 *RuntimeConfig field mapping*: each declared sampling field and its
# generationConfig wire name.
_GENERATION_FIELDS = (
    ("temperature", "temperature"),
    ("top_p", "topP"),
    ("max_tokens", "maxOutputTokens"),
    ("stop_sequences", "stopSequences"),
    ("seed", "seed"),
    ("frequency_penalty", "frequencyPenalty"),
    ("presence_penalty", "presencePenalty"),
)

_FIELD_FOR_WIRE = {wire_name: field for field, wire_name in _GENERATION_FIELDS}

# §8.3.1 *Declared-field realizations*: extras go under generationConfig, so a
# colliding extras key is the camelCase wire name there. Each field is managed
# only while the mapping produces it. stopSequences merges and the scalars
# reject a conflicting value. The structural root keys cannot collide, since no
# extras key reaches the root.
_GENERATION_ARMS: dict[str, ManagedArm] = {
    "temperature": "reject",
    "topP": "reject",
    "maxOutputTokens": "reject",
    "seed": "reject",
    "frequencyPenalty": "reject",
    "presencePenalty": "reject",
    "stopSequences": "merge",
}

# §8.3.2 finishReason -> finish_reason. Anything else, image-generation values
# included, maps to "error". A reply holding a functionCall part reports
# "tool_calls" whatever its finishReason.
_FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
}

# §8.3.3: the HTTP code decides when the table lists it, then the error.status
# string, then provider_unavailable.
_CATEGORY_BY_CODE: dict[int, str] = {
    400: "provider_invalid_request",
    401: "provider_authentication",
    403: "provider_authentication",
    404: "provider_invalid_model",
    429: "provider_rate_limit",
    500: "provider_unavailable",
    503: "provider_unavailable",
    504: "provider_unavailable",
}
_CATEGORY_BY_STATUS: dict[str, str] = {
    "INVALID_ARGUMENT": "provider_invalid_request",
    "PERMISSION_DENIED": "provider_authentication",
    "UNAUTHENTICATED": "provider_authentication",
    "NOT_FOUND": "provider_invalid_model",
    "RESOURCE_EXHAUSTED": "provider_rate_limit",
    "INTERNAL": "provider_unavailable",
    "UNAVAILABLE": "provider_unavailable",
    "DEADLINE_EXCEEDED": "provider_unavailable",
}
_ERROR_CLASSES: dict[str, type[LlmProviderError]] = {
    "provider_invalid_request": ProviderInvalidRequest,
    "provider_authentication": ProviderAuthentication,
    "provider_invalid_model": ProviderInvalidModel,
    "provider_unavailable": ProviderUnavailable,
}

# §8.3.1.1 infers a URL image's mimeType from the URL. A fixed table keeps the
# request the same on every machine, where the platform's MIME registry varies.
_IMAGE_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

# An API version in a base_url, which the provider adds itself. On another host
# only one at the end counts, since an earlier one belongs to a gateway's own
# routing. A URL that ends in Gemini's own "/v1beta/openai" or
# "/v1beta/models/<id>" counts as ending in one; the same endings under "/v1"
# may be a gateway's. Google's host has no such routing, so any counts there.
_VERSION_AT_END = re.compile(r"/v1(?:(?:alpha|beta)?(?:/models)?|(?:alpha|beta)/(?:openai|models/[^/]+))$")
_VERSION_ANYWHERE = re.compile(r"/v1(?:alpha|beta)?(?:/|$)")

# Key text an error message can echo besides the provider's own key, such as one
# a gateway adds: a Google API key in either format, or the key a consumer is
# named by ("Consumer 'api_key:...'").
_API_KEY_TEXT = re.compile(
    r"(?<=api_key:)[^\s'\"]+|AIza[0-9A-Za-z_-]{35}|(?<![0-9A-Za-z])AQ\.[0-9A-Za-z_-]{20,}"
)

# §8.3.3: the detection rule for a rejected content part is implementation-
# defined. These are Gemini's messages for one: a part's MIME type it does not
# take, a fileUri scheme it does not take (data: and ftp: among them), a gs://
# fileUri, and a fileUri the key cannot read.
_CONTENT_REJECTIONS = (
    "unsupported mime type",
    "unsupported file uri",
    "referencing google cloud storage files directly is not supported",
    "permission to access the file",
)

# A google.rpc.RetryInfo delay, such as "13s" or "0.5s".
_RETRY_DELAY = re.compile(r"(\d+(?:\.\d+)?)s")


class _GeminiKeyAuth(httpx.Auth):
    # Sets the key per request, so it never sits in the client's default
    # headers, and never in the URL, where it would reach logs and traces. Once
    # the request has been sent, or has failed, the header is overwritten on the
    # request and on a 3xx response's redirect copy, since httpx errors and
    # responses keep both. httpcore's own copy of the raw headers is out of
    # reach here.
    def __init__(self, api_key: SecretStr) -> None:
        self._api_key = api_key

    async def async_auth_flow(self, request: httpx.Request) -> AsyncGenerator[httpx.Request, httpx.Response]:
        request.headers["x-goog-api-key"] = self._api_key.get_secret_value()
        response: httpx.Response | None = None
        try:
            response = yield request
        finally:
            request.headers["x-goog-api-key"] = "[redacted]"
            if response is not None and response.next_request is not None:
                response.next_request.headers["x-goog-api-key"] = "[redacted]"


class GeminiProvider(_ProviderBase[_StructuredPlan]):
    """Provider for the Google Gemini API.

    Args:
        model: The model to call, such as ``"gemini-3.5-flash"``, without a
            ``models/`` prefix. It is sent as the model segment of the
            request path.
        api_key: The Gemini API key, sent in the ``x-goog-api-key`` header.
            ``None`` sends no key, for a gateway that adds its own.
        base_url: The API host root, or a gateway's root. It must not end in
            an API version such as ``/v1beta``, nor in ``/v1beta/openai`` or
            ``/v1beta/models/<id>``. Defaults to
            ``https://generativelanguage.googleapis.com``.
        transport: An httpx transport to use instead of the network, for
            tests.
        timeout: Seconds before a request times out. A thinking model can
            take minutes. Connecting times out sooner, after at most 5
            seconds.
        genai_system: The provider name on the typed events and spans.
        populate_caller_metadata: Whether the typed events carry the
            invocation's caller metadata.
    """

    _completions_path = f"{_API_PREFIX}/models/{{model}}:generateContent"
    _logger_name = "openarmature.llm.providers.gemini"

    def __init__(
        self,
        *,
        model: str,
        api_key: SecretStr | None = None,
        base_url: str = _DEFAULT_BASE_URL,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 600.0,
        genai_system: str = "gcp.gemini",
        populate_caller_metadata: bool = True,
    ) -> None:
        if api_key is not None and not isinstance(api_key, SecretStr):  # pyright: ignore[reportUnnecessaryIsInstance]
            # Keeps the key out of a traceback that records locals.
            del api_key
            raise TypeError("api_key must be a pydantic SecretStr; wrap the key with SecretStr(...)")
        if api_key is not None:
            # An empty x-goog-api-key is a legal header, and the API answers it
            # with an error rather than a transport failure.
            check_api_key(api_key.get_secret_value(), allow_empty=True)
        # The model is a path segment, so a "/" would change which method the
        # request reaches.
        if not model or "/" in model:
            raise ValueError(
                "GeminiProvider model must be a bare model id such as 'gemini-3.5-flash', "
                f"without a 'models/' prefix or any other '/'. Got: {model!r}"
            )
        self.base_url = _validate_base_url(base_url)
        self.model = model
        self._api_key = api_key
        self._genai_system = genai_system
        self._populate_caller_metadata = populate_caller_metadata
        self._client: httpx.AsyncClient = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"content-type": "application/json"},
            auth=_GeminiKeyAuth(api_key) if api_key is not None else None,
            transport=transport,
            timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
        )

    async def ready(self) -> None:
        """Check that the API is reachable, the key is accepted and the
        bound model can serve ``generateContent``. It fetches the model's
        record, then counts the tokens of a one-word prompt, which a retired
        model refuses. Neither request bills tokens. A record that lists its
        methods without ``countTokens`` skips the count, so a retired model
        with such a record passes.

        Gemini answers a rejected key with HTTP 400, which raises
        :class:`ProviderInvalidRequest` rather than
        :class:`ProviderAuthentication`.

        Raises:
            ProviderInvalidRequest: The request or the key was rejected.
            ProviderAuthentication: The key may not use this model.
            ProviderInvalidModel: The model does not exist, cannot serve
                ``generateContent``, or is retired.
            ProviderRateLimit: The API throttled the check.
            ProviderUnavailable: The API could not be reached.
            ProviderInvalidResponse: The reply was not a model record.
        """
        path = f"{_API_PREFIX}/models/{quote(self.model, safe='')}"
        resp = await self._probe("GET", path)
        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderInvalidResponse(f"GET {path} returned non-JSON body") from exc
        if not isinstance(body, dict):
            raise ProviderInvalidResponse(f"GET {path} returned a non-object body")
        record = cast("dict[str, Any]", body)
        name = record.get("name")
        if not isinstance(name, str) or not name:
            raise ProviderInvalidResponse(f"GET {path} returned no model name")
        # llm-provider §5: a successful ready() rules out provider_invalid_model
        # on the next complete(). An embedding model has a record but no
        # generateContent, and a retired one keeps both in its record while
        # refusing countTokens as it refuses generateContent. A record without
        # countTokens leaves no unbilled way to tell a retired model from a
        # working one, and rejecting it would refuse a model that may work.
        methods = record.get("supportedGenerationMethods")
        if isinstance(methods, list):
            listed = cast("list[Any]", methods)
            if "generateContent" not in listed:
                raise ProviderInvalidModel(f"{self.model} does not support generateContent")
            if "countTokens" not in listed:
                return
        await self._probe("POST", f"{path}:countTokens", json=_COUNT_TOKENS_PROBE)

    async def _probe(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = await self._client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc) or type(exc).__name__) from exc
        if resp.status_code != 200:
            raise self._classify_http_error(resp)
        return resp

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
            raise ProviderInvalidRequest("GeminiProvider does not support response_schema yet")
        return _StructuredPlan(messages=messages, path=None)

    def _stop_sequence_sent(self, body: Mapping[str, Any]) -> bool:
        generation = body.get("generationConfig")
        if not isinstance(generation, dict):
            return False
        stop = cast("dict[str, Any]", generation).get("stopSequences")
        return isinstance(stop, list) and len(cast("list[Any]", stop)) > 0

    def _classify_http_error(self, resp: httpx.Response) -> LlmProviderError:
        return _classify_http_error(resp, self._api_key)

    def _declared_field_for(self, wire_key: str) -> str:
        return _FIELD_FOR_WIRE.get(wire_key, wire_key)

    # ------------------------------------------------------------------
    # Request building (spec §8.3.1)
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
        body: dict[str, Any] = {}
        # §8.3.1 *System extraction*: every system message, wherever it sits,
        # joins one systemInstruction.
        system = [msg.content for msg in messages if isinstance(msg, SystemMessage)]
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        body["contents"] = _messages_to_wire(messages)
        if tools:
            body["tools"] = [{"functionDeclarations": [_tool_to_wire(tool) for tool in tools]}]
        if tool_choice is not None:
            body["toolConfig"] = {"functionCallingConfig": _tool_choice_to_wire(tool_choice)}
        generation: dict[str, Any] = {}
        if config is not None:
            for field, wire_name in _GENERATION_FIELDS:
                value = getattr(config, field)
                if value is not None:
                    generation[wire_name] = value
            # §8.3.1 *Prompt caching*: prompt_cache sends nothing.
            if config.extras:
                extras = {key: _canonicalize_dict_keys(value) for key, value in config.extras.items()}
                # §8.3.1: stopSequences is array-only, so a string extra is
                # malformed and, as for any merge-managed field, treated as absent.
                if "stopSequences" in generation and isinstance(extras.get("stopSequences"), str):
                    del extras["stopSequences"]
                managed: dict[str, ManagedArm] = {
                    key: arm for key, arm in _GENERATION_ARMS.items() if key in generation
                }
                apply_managed_extras(generation, extras, managed, collision_hint=collision_hint)
        if generation:
            body["generationConfig"] = generation
        # §8.3.1 wire-byte stability: every object goes out with sorted keys.
        return _canonicalize_dict_keys(body)

    # ------------------------------------------------------------------
    # Response parsing (spec §8.3.2)
    # ------------------------------------------------------------------

    def _parse_response(
        self,
        payload: dict[str, Any],
        schema_dict: dict[str, Any] | None,
        schema_class: type[BaseModel] | None,
        *,
        plan: _StructuredPlan | None = None,
    ) -> Response:
        usage = _wire_to_usage(payload.get("usageMetadata"))
        response_id_raw = payload.get("responseId")
        response_id = response_id_raw if isinstance(response_id_raw, str) else None
        response_model_raw = payload.get("modelVersion")
        response_model = response_model_raw if isinstance(response_model_raw, str) else None

        candidates = payload.get("candidates")
        if not candidates:
            # §8.3.2 *Blocked prompt*: a successful response with a block reason
            # and no candidates.
            feedback = payload.get("promptFeedback")
            if isinstance(feedback, dict) and cast("dict[str, Any]", feedback).get("blockReason"):
                return Response(
                    message=AssistantMessage(content=""),
                    finish_reason="content_filter",
                    usage=usage,
                    raw=payload,
                    response_id=response_id,
                    response_model=response_model,
                )
            raise ProviderInvalidResponse("response has no candidates and no promptFeedback.blockReason")
        if not isinstance(candidates, list):
            raise ProviderInvalidResponse("response candidates is not an array")
        candidate_raw = cast("list[Any]", candidates)[0]
        if not isinstance(candidate_raw, dict):
            raise ProviderInvalidResponse("candidate is not an object")
        candidate = cast("dict[str, Any]", candidate_raw)
        raw_reason = candidate.get("finishReason")
        finish_reason: FinishReason = (
            _FINISH_REASONS.get(raw_reason, "error") if isinstance(raw_reason, str) else "error"
        )
        try:
            parts = _candidate_parts(candidate)
            message = _wire_to_assistant_message(parts)
        except ProviderInvalidResponse:
            raise
        except (ValidationError, ValueError, TypeError) as exc:
            raise ProviderInvalidResponse(f"could not parse assistant message: {exc}") from exc
        if message.tool_calls:
            finish_reason = "tool_calls"
        problem = empty_content_problem(message, finish_reason)
        if problem is not None:
            raise ProviderInvalidResponse(problem)
        return Response(
            message=message,
            finish_reason=finish_reason,
            usage=usage,
            raw=payload,
            response_id=response_id,
            response_model=response_model,
        )


# ---------------------------------------------------------------------------
# Request helpers
# ---------------------------------------------------------------------------


def _validate_base_url(base_url: str) -> str:
    normalized = base_url.rstrip("/")
    parsed = urlparse(normalized)
    version = _VERSION_ANYWHERE if parsed.hostname == _GOOGLE_HOST else _VERSION_AT_END
    found = version.search(parsed.path.rstrip("/"))
    if found is not None:
        # Only the version is named. A URL can carry a credential anywhere, and a
        # malformed one does not parse into parts that could be left out.
        segment = found.group().split("/")[1]
        raise ValueError(
            f"GeminiProvider base_url must leave out the API version, and this one has '/{segment}'. The "
            f"provider appends '{_API_PREFIX}/models/...' itself, so pass the host or gateway root instead."
        )
    return normalized


# §8.3.1.2: each run of tool messages collapses into one user Content of
# functionResponse parts, in order, each naming the tool its call named. System
# messages went to systemInstruction.
def _messages_to_wire(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, SystemMessage):
            continue
        if isinstance(msg, ToolMessage):
            # §8.3.1.2: tool content is a string, so it is always wrapped,
            # never parsed.
            response: dict[str, Any] = {
                "name": tool_names.get(msg.tool_call_id),
                "id": msg.tool_call_id,
                "response": {"result": msg.content},
            }
            responses.append({"functionResponse": response})
            continue
        if responses:
            out.append({"role": "user", "parts": responses})
            responses = []
        if isinstance(msg, UserMessage):
            out.append(_user_to_wire(msg))
        else:
            tool_names.update((call.id, call.name) for call in msg.tool_calls or ())
            out.append(_assistant_to_wire(msg))
    if responses:
        out.append({"role": "user", "parts": responses})
    return out


def _user_to_wire(msg: UserMessage) -> dict[str, Any]:
    if isinstance(msg.content, str):
        return {"role": "user", "parts": [{"text": msg.content}]}
    parts = [part for block in msg.content if (part := _user_block_to_part(block)) is not None]
    if not parts:
        raise ProviderInvalidRequest(
            "user message: no content is left once its empty text blocks are dropped"
        )
    return {"role": "user", "parts": parts}


# §8.3.1.1. A user turn carries no Gemini signature, so an empty signed text
# block has nothing to send and is dropped. The image `detail` hint has no
# Gemini form and is dropped.
def _user_block_to_part(block: ContentBlock) -> dict[str, Any] | None:
    if isinstance(block, TextBlock):
        return {"text": block.text} if block.text else None
    if not isinstance(block, ImageBlock):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"unhandled content block type: {type(block).__name__}")
    if isinstance(block.source, ImageSourceInline):
        return {"inlineData": {"mimeType": block.media_type, "data": block.source.base64_data}}
    file_data = {"fileUri": block.source.url}
    mime_type = _infer_mime_type(block.source.url)
    if mime_type is not None:
        file_data["mimeType"] = mime_type
    return {"fileData": file_data}


# §8.3.1.1: a URL image's mimeType is inferred from the URL, from a data: URL's
# header or else the file extension; §3.1.2 ignores a URL source's media_type. A
# URL with neither, or one that does not parse, goes without a mimeType and
# Gemini decides.
def _infer_mime_type(url: str) -> str | None:
    if url[:5].lower() == "data:":
        return url[5:].partition(",")[0].partition(";")[0].strip().lower() or None
    try:
        path = urlparse(url).path
    except ValueError:
        return None
    return _IMAGE_TYPES.get(PurePosixPath(path).suffix.lower())


# §8.3.1.1. Every Gemini part may carry a signature, so a signed block of either
# kind keeps it. A redacted-thinking block is Anthropic's, and §3.1.7 strips it.
def _assistant_to_wire(msg: AssistantMessage) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if isinstance(msg.content, str):
        if msg.content:
            parts.append({"text": msg.content})
    else:
        for block in msg.content:
            if isinstance(block, TextBlock):
                parts.append(_signed({"text": block.text}, block.signature))
            elif isinstance(block, ThinkingBlock):
                parts.append(_signed({"text": block.text, "thought": True}, block.signature))
            elif not isinstance(block, RedactedThinkingBlock):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"unhandled content block type: {type(block).__name__}")
    for call in msg.tool_calls or ():
        function_call = {"name": call.name, "id": call.id, "args": call.arguments or {}}
        parts.append(_signed({"functionCall": function_call}, call.signature))
    # §3.1.7: a message the strip leaves empty is rejected, not sent empty.
    if not parts:
        raise ProviderInvalidRequest(
            "assistant message: no content is left once the blocks another provider produced "
            "are stripped, and it has no tool calls"
        )
    return {"role": "model", "parts": parts}


# §8.3.1.1: thoughtSignature is sent only for a non-empty signature, and omitted
# rather than null otherwise.
def _signed(part: dict[str, Any], signature: str | None) -> dict[str, Any]:
    if signature:
        part["thoughtSignature"] = signature
    return part


def _tool_to_wire(tool: Tool) -> dict[str, Any]:
    return {"name": tool.name, "description": tool.description, "parameters": tool.parameters}


def _tool_choice_to_wire(tool_choice: ToolChoice) -> dict[str, Any]:
    if isinstance(tool_choice, ForceTool):
        return {"mode": "ANY", "allowedFunctionNames": [tool_choice.name]}
    # §8.3.1: the spec's "required" is Gemini's "ANY".
    return {"mode": {"auto": "AUTO", "required": "ANY", "none": "NONE"}[tool_choice]}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------


# §8.3.2: a candidate with no content, a content with no parts and an empty
# parts list are all a candidate with no parts.
def _candidate_parts(candidate: dict[str, Any]) -> list[Any]:
    content = candidate.get("content")
    if content is None:
        return []
    if not isinstance(content, dict):
        raise ProviderInvalidResponse("candidate content is not an object")
    parts = cast("dict[str, Any]", content).get("parts")
    if parts is None:
        return []
    if not isinstance(parts, list):
        raise ProviderInvalidResponse("candidate content parts is not an array")
    return cast("list[Any]", parts)


# §8.3.2: text parts become text blocks, or thinking blocks when flagged
# `thought`, functionCall parts become tool calls, and each keeps the
# thoughtSignature it arrived with. A text part with empty text and no signature
# carries nothing and is left out, and a part of any other type stays in `raw`
# only. With nothing left, the content is "", not an empty list.
def _wire_to_assistant_message(parts: list[Any]) -> AssistantMessage:
    # The union AssistantMessage.content takes; a Gemini reply produces no
    # redacted-thinking block.
    blocks: list[TextBlock | ThinkingBlock | RedactedThinkingBlock] = []
    tool_calls: list[ToolCall] = []
    used_ids = _call_ids(parts)
    for raw in parts:
        if not isinstance(raw, dict):
            raise ProviderInvalidResponse("part is not an object")
        part = cast("dict[str, Any]", raw)
        signature = part.get("thoughtSignature")
        if signature is not None and not isinstance(signature, str):
            raise ProviderInvalidResponse("part has a thoughtSignature that is not a string")
        signature = signature or None
        if "functionCall" in part:
            tool_calls.append(_wire_to_tool_call(part["functionCall"], signature, len(tool_calls), used_ids))
        elif "text" in part:
            text = part["text"]
            if not isinstance(text, str):
                raise ProviderInvalidResponse("text part has no string text")
            if not text and signature is None:
                continue
            if part.get("thought") is True:
                blocks.append(ThinkingBlock(text=text, signature=signature))
            else:
                blocks.append(TextBlock(text=text, signature=signature))
    return AssistantMessage(content=blocks or "", tool_calls=tool_calls or None)


# The ids a reply sets on its own calls, which a generated id must not repeat.
def _call_ids(parts: list[Any]) -> set[str]:
    ids: set[str] = set()
    for part in parts:
        call = cast("dict[str, Any]", part).get("functionCall") if isinstance(part, dict) else None
        call_id = cast("dict[str, Any]", call).get("id") if isinstance(call, dict) else None
        if isinstance(call_id, str):
            ids.add(call_id)
    return ids


def _wire_to_tool_call(raw: Any, signature: str | None, index: int, used_ids: set[str]) -> ToolCall:
    if not isinstance(raw, dict):
        raise ProviderInvalidResponse("functionCall is not an object")
    call = cast("dict[str, Any]", raw)
    name = call.get("name")
    if not isinstance(name, str):
        raise ProviderInvalidResponse("functionCall.name missing or not a string")
    call_id = call.get("id")
    if call_id is None:
        # §3 requires an id on every tool call. Gemini's is optional on the wire,
        # so a call that arrives without one gets an id unique within the message.
        while (call_id := f"call_{index}") in used_ids:
            index += 1
        used_ids.add(call_id)
    elif not isinstance(call_id, str):
        raise ProviderInvalidResponse("functionCall.id is not a string")
    # A call to a function with no parameters may arrive without args. §3 allows
    # unreadable arguments only under finish_reason "error", and a reply holding
    # a functionCall reports "tool_calls", so args that are not an object are a
    # malformed response.
    arguments = call.get("args", {})
    if not isinstance(arguments, dict):
        raise ProviderInvalidResponse("functionCall.args is not an object")
    return ToolCall(id=call_id, name=name, arguments=cast("dict[str, Any]", arguments), signature=signature)


def _wire_to_usage(wire: Any) -> Usage:
    """Map a Gemini ``usageMetadata`` object onto ``Usage``."""
    # §8.3.2: the three counts map directly, and cachedContentTokenCount gives
    # cached_tokens. Gemini reports no cache writes, so the creation fields stay
    # absent. thoughtsTokenCount and the modality breakdowns stay in raw.
    if not isinstance(wire, dict):
        return Usage(prompt_tokens=None, completion_tokens=None, total_tokens=None)
    usage = cast("dict[str, Any]", wire)
    source = "llm provider"
    cache_fields: dict[str, int | None] = {}
    cached = usage.get("cachedContentTokenCount")
    if cached is not None:
        cache_fields["cached_tokens"] = nonneg_int(cached, field="cachedContentTokenCount", source=source)
    return Usage(
        prompt_tokens=nonneg_int(usage.get("promptTokenCount"), field="promptTokenCount", source=source),
        completion_tokens=nonneg_int(
            usage.get("candidatesTokenCount"), field="candidatesTokenCount", source=source
        ),
        total_tokens=nonneg_int(usage.get("totalTokenCount"), field="totalTokenCount", source=source),
        **cache_fields,
    )


# ---------------------------------------------------------------------------
# Error mapping (spec §8.3.3)
# ---------------------------------------------------------------------------


def _classify_http_error(resp: httpx.Response, api_key: SecretStr | None) -> LlmProviderError:
    status = resp.status_code
    try:
        body_raw = resp.json()
    except ValueError:
        body_raw = {}
    body = cast("dict[str, Any]", body_raw) if isinstance(body_raw, dict) else {}
    error_raw = body.get("error")
    error = cast("dict[str, Any]", error_raw) if isinstance(error_raw, dict) else {}
    message_raw = error.get("message")
    raw_reason = message_raw if isinstance(message_raw, str) else f"HTTP {status}"
    reason = _redact_keys(raw_reason, api_key)
    error_status = error.get("status")
    # §8.3.3 puts error.status in Response.raw, and a failed call has none, so
    # the message carries it.
    message = reason
    if isinstance(error_status, str) and error_status:
        message = f"{reason} ({_redact_keys(error_status, api_key)})"

    # §8.3.3 *Precedence*: a 400 or 403 rejecting a content part comes first,
    # whatever its status. A request with no media part has none to reject.
    if status in (400, 403) and _looks_like_content_rejection(raw_reason) and _sent_media(resp):
        # An image is the only non-text part the mapping sends.
        return ProviderUnsupportedContentBlock(message, block_type="image", reason=reason)
    category = _CATEGORY_BY_CODE.get(status)
    if category is None and isinstance(error_status, str):
        category = _CATEGORY_BY_STATUS.get(error_status)
    if category == "provider_rate_limit":
        return ProviderRateLimit(message, retry_after=_retry_after(resp, error))
    return _ERROR_CLASSES[category or "provider_unavailable"](message)


# The provider's own key is matched exactly, since a gateway's key has no known
# format.
def _redact_keys(text: str, api_key: SecretStr | None) -> str:
    key = api_key.get_secret_value() if api_key is not None else ""
    if key:
        text = text.replace(key, "[redacted]")
    return _API_KEY_TEXT.sub("[redacted]", text)


def _looks_like_content_rejection(message: str) -> bool:
    lower = message.lower()
    return any(phrase in lower for phrase in _CONTENT_REJECTIONS)


def _sent_media(resp: httpx.Response) -> bool:
    try:
        body = json.loads(resp.request.content)
    except (RuntimeError, ValueError):
        return False
    if not isinstance(body, dict):
        return False
    contents = cast("dict[str, Any]", body).get("contents")
    if not isinstance(contents, list):
        return False
    for content in cast("list[Any]", contents):
        parts = cast("dict[str, Any]", content).get("parts") if isinstance(content, dict) else None
        for part in cast("list[Any]", parts) if isinstance(parts, list) else ():
            if isinstance(part, dict) and ("inlineData" in part or "fileData" in part):
                return True
    return False


# A Retry-After header when there is one, else the google.rpc.RetryInfo delay
# Gemini puts in a 429's error details.
def _retry_after(resp: httpx.Response, error: Mapping[str, Any]) -> float | None:
    header = parse_retry_after(resp.headers.get("retry-after"))
    if header is not None:
        return header
    details = error.get("details")
    if not isinstance(details, list):
        return None
    for detail_raw in cast("list[Any]", details):
        if not isinstance(detail_raw, dict):
            continue
        detail = cast("dict[str, Any]", detail_raw)
        delay = detail.get("retryDelay")
        if str(detail.get("@type", "")).endswith("google.rpc.RetryInfo") and isinstance(delay, str):
            match = _RETRY_DELAY.fullmatch(delay)
            if match is not None:
                return float(match.group(1))
    return None


__all__ = ["GeminiProvider"]
