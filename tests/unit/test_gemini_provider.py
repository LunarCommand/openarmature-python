"""GeminiProvider behavior the conformance fixtures do not reach.

Fixtures 044 to 049, 052, 080, 092, 094, 097, 100, 104 and 115 cover the
request, response and error tables. These cover construction, the key
handling, ready(), the edge rows the fixtures leave out, and
``ToolCall.signature`` on the other mappings.
"""

from __future__ import annotations

import json
import traceback
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from openarmature.llm import (
    AnthropicProvider,
    AssistantMessage,
    GeminiProvider,
    ImageBlock,
    ImageSourceURL,
    LlmProviderError,
    OpenAIProvider,
    ProviderAuthentication,
    ProviderInvalidModel,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    ProviderRateLimit,
    ProviderUnavailable,
    ProviderUnsupportedContentBlock,
    RedactedThinkingBlock,
    RuntimeConfig,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from openarmature.llm.retry import LlmRetryConfig

_KEY = "gm-test-key-0000"
_SECRET = SecretStr(_KEY)
_PATH = "/v1beta/models/gemini-test:generateContent"
# The live API's message for an inline part type it does not take.
_OCTET_STREAM_REJECTED = (
    "Unsupported mime type: application/octet-stream in contents.inline_data. Only image/*, "
    "text/*, video/*, audio/*, and document MIME types are supported."
)


def _reply(*parts: dict[str, Any], finish: str | None = "STOP", **overrides: Any) -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": list(parts) or [{"text": "ok"}]}}
    if finish is not None:
        candidate["finishReason"] = finish
    body: dict[str, Any] = {
        "candidates": [candidate],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
    }
    body.update(overrides)
    return body


def _provider(
    requests: list[httpx.Request],
    *,
    status: int = 200,
    body: Any = None,
    headers: dict[str, str] | None = None,
    api_key: SecretStr | None = _SECRET,
) -> GeminiProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=_reply() if body is None else body, headers=headers or {})

    return GeminiProvider(
        model="gemini-test", api_key=api_key, base_url="http://test", transport=httpx.MockTransport(handler)
    )


async def _complete(provider: GeminiProvider, messages: list[Any], **kwargs: Any) -> Any:
    try:
        return await provider.complete(messages, **kwargs)
    finally:
        await provider.aclose()


def _sent(requests: list[httpx.Request]) -> dict[str, Any]:
    [request] = requests
    return json.loads(request.content)


# ---------------------------------------------------------------------------
# Construction and the key
# ---------------------------------------------------------------------------


def test_the_key_must_be_a_secret_str() -> None:
    with pytest.raises(TypeError, match="SecretStr"):
        GeminiProvider(model="m", api_key=_KEY)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "base_url",
    [
        "https://generativelanguage.googleapis.com/v1beta",
        "https://generativelanguage.googleapis.com/v1beta/",
        "https://gw.example/gemini/v1beta/models",
        "https://generativelanguage.googleapis.com/v1",
        "https://generativelanguage.googleapis.com/v1alpha/",
        # Google's OpenAI-compatible root, and a model's own URL.
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test",
        "https://gw.example/gemini/v1beta/?region=moon",
        # The same two on a gateway.
        "https://gw.example/gemini/v1beta/openai",
        "https://gw.example/gemini/v1alpha/models/gemini-test/",
    ],
)
def test_a_base_url_carrying_an_api_version_is_rejected(base_url: str) -> None:
    with pytest.raises(ValueError, match="API version"):
        GeminiProvider(model="m", base_url=base_url)


@pytest.mark.parametrize(
    "base_url",
    [
        "https://gw.example/gemini",
        "https://gw.example/v1-proxy",
        # A version segment inside a gateway's own route is the gateway's.
        "https://gateway.ai.cloudflare.com/v1/moonbase/gw/google-ai-studio",
        "https://gw.example/api/v1/gemini",
        # Under "/v1" these are a gateway's own routes, not Gemini's.
        "https://gw.example/v1/openai",
        "https://gw.example/v1/models/moonbase",
    ],
)
async def test_a_gateway_path_is_kept_on_every_request(base_url: str) -> None:
    # The full URL, not just the path, so a request built from the host root
    # instead of joined onto base_url drops the gateway prefix and fails here.
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, json={"name": "models/m"} if request.method == "GET" else _reply())

    provider = GeminiProvider(model="m", base_url=base_url, transport=httpx.MockTransport(handler))
    assert provider.base_url == base_url
    await provider.ready()
    await _complete(provider, [UserMessage(content="hi")])
    assert urls == [
        f"{base_url}/v1beta/models/m",
        f"{base_url}/v1beta/models/m:countTokens",
        f"{base_url}/v1beta/models/m:generateContent",
    ]


@pytest.mark.parametrize(
    "base_url",
    [
        "https://moonbase:hunter2@gw.example/v1beta",
        "https://gw.example/v1beta?key=hunter2",
        "https://gw.example/v1beta#hunter2",
        "https://gw.example/v1beta;key=hunter2",
        "https://gw.example/hunter2/v1beta",
        "https://gw.example/v1beta/models/hunter2",
        # No scheme, and a password holding a "/": neither parses into a host
        # and a user:password.
        "moonbase:hunter2@gw.example/v1beta",
        "https://moonbase:pass/hunter2@gw.example/v1beta",
    ],
)
def test_a_rejected_base_url_is_not_echoed(base_url: str) -> None:
    with pytest.raises(ValueError, match="this one has '/v1beta'") as info:
        GeminiProvider(model="m", base_url=base_url)
    assert "hunter2" not in str(info.value)
    assert "gw.example" not in str(info.value)


@pytest.mark.parametrize("model", ["", "models/gemini-test", "tunedModels/x"])
def test_a_model_that_is_not_a_bare_id_is_rejected(model: str) -> None:
    with pytest.raises(ValueError, match="bare model id"):
        GeminiProvider(model=model)


@pytest.mark.parametrize(
    "key", ["gm-test-key\n", " gm-test-key", "gm-test-\r\nkey", "gm-test-\x00key", "gm-tést"]
)
def test_a_malformed_key_is_rejected_without_echoing_it(key: str) -> None:
    with pytest.raises(ValueError, match="api_key") as info:
        GeminiProvider(model="m", api_key=SecretStr(key))
    assert "gm-test" not in str(info.value)


def test_a_plain_str_key_is_not_in_the_type_error_traceback_locals() -> None:
    # Fails if the constructor raises its SecretStr TypeError while its
    # api_key local still holds the plain str, which is usually a working key.
    with pytest.raises(TypeError) as info:
        GeminiProvider(model="m", api_key=_KEY)  # pyright: ignore[reportArgumentType]
    captured = traceback.TracebackException.from_exception(info.value, capture_locals=True)
    frames = [frame for frame in captured.stack if frame.filename != __file__]
    assert "__init__" in [frame.name for frame in frames]
    assert all("gm-test-key" not in repr(frame.locals) for frame in frames)


async def test_an_empty_key_is_accepted() -> None:
    provider = GeminiProvider(model="m", api_key=SecretStr(""))
    await provider.aclose()


async def test_the_key_goes_in_a_header_on_each_request_not_the_url_or_client_defaults() -> None:
    sent: list[tuple[httpx.Headers, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append((request.headers.copy(), str(request.url)))
        return httpx.Response(200, json=_reply())

    provider = GeminiProvider(
        model="gemini-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    assert _KEY not in repr(provider._client.headers)  # pyright: ignore[reportPrivateUsage]
    await _complete(provider, [UserMessage(content="hi")])
    [(headers, url)] = sent
    assert headers["x-goog-api-key"] == _KEY
    assert _KEY not in url


async def test_the_key_is_overwritten_on_the_request_once_the_call_returns() -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests), [UserMessage(content="hi")])
    [request] = requests
    assert request.url.path == _PATH
    assert request.headers["x-goog-api-key"] == "[redacted]"


async def test_the_key_is_overwritten_on_the_request_a_transport_error_carries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = GeminiProvider(
        model="gemini-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LlmProviderError) as info:
        await _complete(provider, [UserMessage(content="hi")])
    cause = info.value.__cause__
    assert isinstance(cause, httpx.ConnectError)
    assert cause.request.headers["x-goog-api-key"] == "[redacted]"


async def test_the_key_is_overwritten_on_a_redirects_copy_of_the_request() -> None:
    responses: list[httpx.Response] = []

    def handler(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(307, headers={"location": "http://test/v1beta/elsewhere"})
        responses.append(response)
        return response

    provider = GeminiProvider(
        model="gemini-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LlmProviderError):
        await _complete(provider, [UserMessage(content="hi")])
    # httpx copies the headers into next_request before the auth flow's
    # cleanup runs, so this copy keeps the key unless the cleanup reaches it.
    [response] = responses
    assert response.next_request is not None
    assert response.next_request.headers["x-goog-api-key"] == "[redacted]"


async def test_no_key_sends_no_key_header() -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests, api_key=None), [UserMessage(content="hi")])
    assert "x-goog-api-key" not in requests[0].headers


@pytest.mark.parametrize("call", ["ready", "complete"])
async def test_a_transport_error_without_a_message_is_named_by_its_type(call: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("")

    provider = GeminiProvider(
        model="gemini-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ProviderUnavailable) as info:
            if call == "ready":
                await provider.ready()
            else:
                await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert str(info.value) == "ConnectTimeout"


@pytest.mark.parametrize(("timeout", "connect"), [(600.0, 5.0), (2.0, 2.0)])
def test_connecting_times_out_within_five_seconds(timeout: float, connect: float) -> None:
    provider = GeminiProvider(model="m", timeout=timeout)
    client_timeout = provider._client.timeout  # pyright: ignore[reportPrivateUsage]
    assert client_timeout.connect == connect
    assert client_timeout.read == timeout


async def test_the_model_is_percent_encoded_in_the_path() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=_reply())

    provider = GeminiProvider(
        model="gemini 3:x", base_url="http://test", transport=httpx.MockTransport(handler)
    )
    await _complete(provider, [UserMessage(content="hi")])
    assert requests[0].url.raw_path == b"/v1beta/models/gemini%203%3Ax:generateContent"


# ---------------------------------------------------------------------------
# ready()
# ---------------------------------------------------------------------------


async def test_ready_fetches_the_record_then_counts_tokens() -> None:
    requests: list[httpx.Request] = []
    provider = _provider(requests, body={"name": "models/gemini-test", "version": "001"})
    try:
        await provider.ready()
    finally:
        await provider.aclose()
    assert [(r.method, r.url.path) for r in requests] == [
        ("GET", "/v1beta/models/gemini-test"),
        ("POST", "/v1beta/models/gemini-test:countTokens"),
    ]


def _ready_provider(record: dict[str, Any], count_status: int = 200) -> GeminiProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=record)
        if count_status == 200:
            return httpx.Response(200, json={"totalTokens": 1})
        error = {"code": count_status, "message": "no longer available", "status": "NOT_FOUND"}
        return httpx.Response(count_status, json={"error": error})

    return GeminiProvider(model="gemini-test", base_url="http://test", transport=httpx.MockTransport(handler))


async def test_ready_rejects_a_model_that_cannot_generate_content() -> None:
    provider = _ready_provider({"name": "models/gemini-test", "supportedGenerationMethods": ["embedContent"]})
    try:
        with pytest.raises(ProviderInvalidModel, match="generateContent"):
            await provider.ready()
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    "record",
    [
        # A retired model's record still lists generateContent.
        {"name": "models/gemini-test", "supportedGenerationMethods": ["generateContent", "countTokens"]},
        # With no list there is nothing to rule the count out.
        {"name": "models/gemini-test"},
    ],
    ids=["listed", "no-list"],
)
async def test_ready_rejects_a_retired_model_that_refuses_count_tokens(record: dict[str, Any]) -> None:
    provider = _ready_provider(record, count_status=404)
    try:
        with pytest.raises(ProviderInvalidModel):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_skips_the_count_when_the_record_does_not_list_it() -> None:
    requests: list[httpx.Request] = []
    record = {"name": "models/gemini-test", "supportedGenerationMethods": ["generateContent"]}
    provider = _provider(requests, body=record)
    try:
        await provider.ready()
    finally:
        await provider.aclose()
    assert [(r.method, r.url.path) for r in requests] == [("GET", "/v1beta/models/gemini-test")]


async def test_ready_accepts_a_record_without_supported_methods() -> None:
    provider = _ready_provider({"name": "models/gemini-test"})
    try:
        await provider.ready()
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (404, {"error": {"code": 404, "message": "not found", "status": "NOT_FOUND"}}, ProviderInvalidModel),
        # Gemini answers a bad key with a 400, which §8.3.3 maps to an invalid
        # request rather than an authentication failure.
        (
            400,
            {"error": {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"}},
            ProviderInvalidRequest,
        ),
        (
            403,
            {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}},
            ProviderAuthentication,
        ),
        (
            429,
            {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}},
            ProviderRateLimit,
        ),
        (200, ["not", "an", "object"], ProviderInvalidResponse),
        (200, {}, ProviderInvalidResponse),
        (200, {"name": ""}, ProviderInvalidResponse),
    ],
)
async def test_ready_maps_a_failure(status: int, body: Any, error: type[Exception]) -> None:
    provider = _provider([], status=status, body=body)
    try:
        with pytest.raises(error):
            await provider.ready()
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# Request rows the fixtures leave out
# ---------------------------------------------------------------------------


async def test_a_response_schema_is_rejected_before_sending() -> None:
    requests: list[httpx.Request] = []
    with pytest.raises(ProviderInvalidRequest, match="response_schema"):
        await _complete(_provider(requests), [UserMessage(content="hi")], response_schema={"type": "object"})
    assert requests == []


async def test_system_messages_join_into_one_system_instruction() -> None:
    requests: list[httpx.Request] = []
    await _complete(
        _provider(requests),
        [
            SystemMessage(content="Be terse."),
            SystemMessage(content="Answer in English."),
            UserMessage(content="hi"),
        ],
    )
    body = _sent(requests)
    assert body["systemInstruction"] == {"parts": [{"text": "Be terse.\n\nAnswer in English."}]}
    assert [content["role"] for content in body["contents"]] == ["user"]


async def test_consecutive_tool_results_collapse_into_one_user_content_naming_each_tool() -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="Survey both sites."),
        AssistantMessage(
            content="Checking.",
            tool_calls=[
                ToolCall(id="c1", name="survey", arguments={"site": "Shackleton"}),
                ToolCall(id="c2", name="weather", arguments={"site": "Malapert"}),
            ],
        ),
        ToolMessage(content="ice found", tool_call_id="c1"),
        ToolMessage(content="calm", tool_call_id="c2"),
    ]
    await _complete(_provider(requests), history)
    contents = _sent(requests)["contents"]
    assert contents[1] == {
        "role": "model",
        "parts": [
            {"text": "Checking."},
            {"functionCall": {"name": "survey", "id": "c1", "args": {"site": "Shackleton"}}},
            {"functionCall": {"name": "weather", "id": "c2", "args": {"site": "Malapert"}}},
        ],
    }
    assert contents[2] == {
        "role": "user",
        "parts": [
            {"functionResponse": {"name": "survey", "id": "c1", "response": {"result": "ice found"}}},
            {"functionResponse": {"name": "weather", "id": "c2", "response": {"result": "calm"}}},
        ],
    }


async def test_a_tool_call_without_arguments_sends_empty_args() -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="Ping the lander."),
        AssistantMessage(tool_calls=[ToolCall(id="c1", name="ping", arguments=None)]),
        ToolMessage(content="pong", tool_call_id="c1"),
    ]
    await _complete(_provider(requests), history)
    assert _sent(requests)["contents"][1]["parts"] == [
        {"functionCall": {"name": "ping", "id": "c1", "args": {}}}
    ]


async def test_an_empty_signature_sends_no_thought_signature() -> None:
    # llm-provider §8.3.1.1: the key goes out only for a non-empty signature.
    # Mutation-tested: sending it for any signature that is not None fails here.
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="Plan the traverse."),
        AssistantMessage(
            content=[
                ThinkingBlock(text="Weighing it.", signature=""),
                TextBlock(text="Go north.", signature=""),
            ],
            tool_calls=[ToolCall(id="c1", name="survey", arguments={}, signature="")],
        ),
        ToolMessage(content="clear", tool_call_id="c1"),
    ]
    await _complete(_provider(requests), history)
    assert _sent(requests)["contents"][1]["parts"] == [
        {"text": "Weighing it.", "thought": True},
        {"text": "Go north."},
        {"functionCall": {"name": "survey", "id": "c1", "args": {}}},
    ]


async def test_a_redacted_thinking_block_from_another_provider_is_stripped() -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="Plan the traverse."),
        AssistantMessage(content=[RedactedThinkingBlock(data="opaque"), TextBlock(text="Go north.")]),
        UserMessage(content="Why?"),
    ]
    await _complete(_provider(requests), history)
    assert _sent(requests)["contents"][1] == {"role": "model", "parts": [{"text": "Go north."}]}


async def test_a_message_of_only_redacted_thinking_is_rejected_before_sending() -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="Plan the traverse."),
        AssistantMessage(content=[RedactedThinkingBlock(data="opaque")]),
        UserMessage(content="Why?"),
    ]
    with pytest.raises(ProviderInvalidRequest, match="no content is left"):
        await _complete(_provider(requests), history)
    assert requests == []


@pytest.mark.parametrize(
    ("block", "file_data"),
    [
        # A URL source's media_type is ignored.
        (
            ImageBlock(source=ImageSourceURL(url="https://example.com/crater"), media_type="image/webp"),
            {"fileUri": "https://example.com/crater"},
        ),
        (
            ImageBlock(source=ImageSourceURL(url="https://example.com/crater.png"), media_type="image/jpeg"),
            {"fileUri": "https://example.com/crater.png", "mimeType": "image/png"},
        ),
        # The extension matches whatever its case.
        (
            ImageBlock(source=ImageSourceURL(url="https://example.com/CRATER.JPG")),
            {"fileUri": "https://example.com/CRATER.JPG", "mimeType": "image/jpeg"},
        ),
        # A URL that does not parse goes without one, rather than raising.
        (
            ImageBlock(source=ImageSourceURL(url="https://[crater]/far-side.png")),
            {"fileUri": "https://[crater]/far-side.png"},
        ),
        # Inference reads the path, not the query string.
        (
            ImageBlock(source=ImageSourceURL(url="https://example.com/crater.png?size=large")),
            {"fileUri": "https://example.com/crater.png?size=large", "mimeType": "image/png"},
        ),
        # A URL with no type to infer goes without one.
        (
            ImageBlock(source=ImageSourceURL(url="https://example.com/crater")),
            {"fileUri": "https://example.com/crater"},
        ),
        # A data: URL names its type in its header, and goes to the wire unchanged.
        (
            ImageBlock(
                source=ImageSourceURL(url="data:image/png;base64,iVBORw0KGgo="), media_type="image/jpeg"
            ),
            {"fileUri": "data:image/png;base64,iVBORw0KGgo=", "mimeType": "image/png"},
        ),
        (
            ImageBlock(source=ImageSourceURL(url="data:,crater")),
            {"fileUri": "data:,crater"},
        ),
    ],
)
async def test_a_url_images_mime_type(block: ImageBlock, file_data: dict[str, str]) -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests), [UserMessage(content=[TextBlock(text="Describe it."), block])])
    assert _sent(requests)["contents"][0]["parts"][1] == {"fileData": file_data}


async def test_a_call_with_no_config_sends_no_generation_config() -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests), [UserMessage(content="hi")])
    assert "generationConfig" not in _sent(requests)


@pytest.mark.parametrize(
    ("config", "generation"),
    [
        # An undeclared key rides under generationConfig.
        (RuntimeConfig(extras={"topK": 40}), {"topK": 40}),
        # A declared field's wire name rides untouched while the field is unset.
        (RuntimeConfig(extras={"temperature": 0.2}), {"temperature": 0.2}),
        # A matching value is a no-op.
        (RuntimeConfig(temperature=0.2, extras={"temperature": 0.2}), {"temperature": 0.2}),
        # A string stopSequences beside the declared field is treated as absent.
        (
            RuntimeConfig(stop_sequences=["END"], extras={"stopSequences": "HALT"}),
            {"stopSequences": ["END"]},
        ),
        # Gemini selects streaming by endpoint, so an extras stream is a stray key.
        (RuntimeConfig(extras={"stream": True}), {"stream": True}),
    ],
)
async def test_extras_under_generation_config(config: RuntimeConfig, generation: dict[str, Any]) -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests), [UserMessage(content="hi")], config=config)
    assert _sent(requests)["generationConfig"] == generation


@pytest.mark.parametrize("field", ["temperature", "top_p", "max_tokens", "seed", "frequency_penalty"])
async def test_a_conflicting_extras_value_is_rejected_before_sending(field: str) -> None:
    wire = {
        "temperature": "temperature",
        "top_p": "topP",
        "max_tokens": "maxOutputTokens",
        "seed": "seed",
        "frequency_penalty": "frequencyPenalty",
    }[field]
    requests: list[httpx.Request] = []
    config = RuntimeConfig.model_validate({field: 1, "extras": {wire: 2}})
    with pytest.raises(ProviderInvalidRequest, match=wire):
        await _complete(_provider(requests), [UserMessage(content="hi")], config=config)
    assert requests == []


# ---------------------------------------------------------------------------
# Response rows the fixtures leave out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "finish_reason"),
    [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("RECITATION", "content_filter"),
        ("BLOCKLIST", "content_filter"),
        ("PROHIBITED_CONTENT", "content_filter"),
        ("SPII", "content_filter"),
        ("MALFORMED_FUNCTION_CALL", "error"),
        ("UNEXPECTED_TOOL_CALL", "error"),
        ("LANGUAGE", "error"),
        ("OTHER", "error"),
        ("IMAGE_SAFETY", "error"),
        ("SOMETHING_NEW", "error"),
        (None, "error"),
    ],
)
async def test_a_finish_reason_maps(raw: str | None, finish_reason: str) -> None:
    response = await _complete(_provider([], body=_reply(finish=raw)), [UserMessage(content="hi")])
    assert response.finish_reason == finish_reason


async def test_a_function_call_reports_tool_calls_whatever_the_finish_reason() -> None:
    body = _reply({"functionCall": {"name": "survey", "id": "c1", "args": {}}}, finish="MAX_TOKENS")
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    assert response.finish_reason == "tool_calls"


async def test_function_calls_without_ids_get_ids_unique_in_the_message() -> None:
    body = _reply(
        {"functionCall": {"name": "survey", "args": {"site": "Shackleton"}}},
        {"functionCall": {"name": "survey", "args": {"site": "Malapert"}}},
    )
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    assert [call.id for call in response.message.tool_calls] == ["call_0", "call_1"]


@pytest.mark.parametrize(
    ("wire_ids", "expected"),
    [
        ([None, "call_0"], ["call_1", "call_0"]),
        (["call_1", None], ["call_1", "call_2"]),
        # The second generated id must also skip the first one.
        ([None, None, "call_0"], ["call_1", "call_2", "call_0"]),
    ],
)
async def test_a_generated_id_skips_the_ids_the_reply_sets(
    wire_ids: list[str | None], expected: list[str]
) -> None:
    body = _reply(*({"functionCall": {"name": "survey", "id": wire_id}} for wire_id in wire_ids))
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    assert [call.id for call in response.message.tool_calls] == expected


async def test_a_function_call_without_args_has_empty_arguments() -> None:
    response = await _complete(
        _provider([], body=_reply({"functionCall": {"name": "ping", "id": "c1"}})),
        [UserMessage(content="hi")],
    )
    assert response.message.tool_calls == [ToolCall(id="c1", name="ping", arguments={})]


async def test_parts_map_to_blocks_keeping_each_signature() -> None:
    body = _reply(
        {"text": "", "thought": True},
        {"text": "Weighing the sites.", "thought": True},
        {"text": "", "thoughtSignature": "sig-text"},
        {"text": "Shackleton."},
    )
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    # The empty unsigned thought part carries nothing and is left out.
    assert response.message.content == [
        ThinkingBlock(text="Weighing the sites."),
        TextBlock(text="", signature="sig-text"),
        TextBlock(text="Shackleton."),
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"candidates": "x"},
        {"candidates": ["x"]},
        {"candidates": [{"content": "x", "finishReason": "STOP"}]},
        {"candidates": [{"content": {"parts": "x"}, "finishReason": "STOP"}]},
        _reply("x"),  # pyright: ignore[reportArgumentType]
        _reply({"text": 3}),
        _reply({"text": "ok", "thoughtSignature": 7}),
        _reply({"functionCall": "x"}),
        _reply({"functionCall": {"id": "c1", "args": {}}}),
        _reply({"functionCall": {"name": "survey", "id": 9, "args": {}}}),
        _reply({"functionCall": {"name": "survey", "id": "c1", "args": "{}"}}),
        {"usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3}},
        {"candidates": [], "promptFeedback": {}},
    ],
)
async def test_a_malformed_reply_is_an_invalid_response(body: dict[str, Any]) -> None:
    with pytest.raises(ProviderInvalidResponse):
        await _complete(_provider([], body=body), [UserMessage(content="hi")])


async def test_only_the_first_candidate_is_read() -> None:
    body = _reply({"text": "first"})
    body["candidates"].append(
        {"content": {"role": "model", "parts": [{"text": "second"}]}, "finishReason": "STOP"}
    )
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    assert response.message.content == [TextBlock(text="first")]


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "promptTokenCount": 30,
                "candidatesTokenCount": 5,
                "totalTokenCount": 40,
                "cachedContentTokenCount": 20,
            },
            {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 40, "cached_tokens": 20},
        ),
        (
            {"promptTokenCount": 30, "candidatesTokenCount": 5, "totalTokenCount": 40},
            {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 40, "cached_tokens": None},
        ),
        (
            None,
            {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None, "cached_tokens": None},
        ),
        (
            {"promptTokenCount": -1, "candidatesTokenCount": "5", "totalTokenCount": 40},
            {"prompt_tokens": None, "completion_tokens": None, "total_tokens": 40, "cached_tokens": None},
        ),
    ],
)
async def test_usage_maps(usage: dict[str, Any] | None, expected: dict[str, Any]) -> None:
    body = _reply()
    if usage is None:
        del body["usageMetadata"]
    else:
        body["usageMetadata"] = usage
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    dumped = response.usage.model_dump()
    assert {key: dumped[key] for key in expected} == expected
    # Gemini reports no cache writes.
    assert dumped["cache_creation_tokens"] is None


async def test_the_response_id_and_model_come_from_the_reply() -> None:
    body = _reply(responseId="resp-1", modelVersion="gemini-test-001")
    response = await _complete(_provider([], body=body), [UserMessage(content="hi")])
    assert (response.response_id, response.response_model) == ("resp-1", "gemini-test-001")


# ---------------------------------------------------------------------------
# Error rows the fixtures leave out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "error", "category"),
    [
        # The code decides when the table lists it, whatever the status string.
        (400, {"message": "precondition", "status": "FAILED_PRECONDITION"}, ProviderInvalidRequest),
        (401, {"message": "no key", "status": "UNAUTHENTICATED"}, ProviderAuthentication),
        (504, {"message": "slow", "status": "DEADLINE_EXCEEDED"}, ProviderUnavailable),
        # An unlisted code falls to the status string.
        (418, {"message": "gone", "status": "NOT_FOUND"}, ProviderInvalidModel),
        # Neither listed.
        (409, {"message": "aborted", "status": "ABORTED"}, ProviderUnavailable),
        # A request with no media part has no part to reject, so a rejection's
        # wording maps by its code. Both rows fail if the media check is dropped.
        (
            400,
            {
                "message": _OCTET_STREAM_REJECTED,
                "status": "INVALID_ARGUMENT",
            },
            ProviderInvalidRequest,
        ),
        (
            403,
            {
                "message": "You do not have permission to access the File abc123 or it may not exist.",
                "status": "PERMISSION_DENIED",
            },
            ProviderAuthentication,
        ),
    ],
)
async def test_an_error_row(status: int, error: dict[str, Any], category: type[Exception]) -> None:
    body = {"error": {"code": status, **error}}
    with pytest.raises(category):
        await _complete(_provider([], status=status, body=body), [UserMessage(content="hi")])


@pytest.mark.parametrize(
    ("status", "error", "category"),
    [
        # The live API's wording for each rejection. The first names other types
        # too, and the block is still the image.
        (
            400,
            {
                "message": _OCTET_STREAM_REJECTED,
                "status": "INVALID_ARGUMENT",
            },
            ProviderUnsupportedContentBlock,
        ),
        (
            400,
            {
                "message": "Unsupported file URI type: ftp://example.com/far-side.png. File URI must be a "
                "File API, Youtube, or HTTPS URI.",
                "status": "INVALID_ARGUMENT",
            },
            ProviderUnsupportedContentBlock,
        ),
        (
            400,
            {
                "message": "Referencing Google Cloud Storage files directly is not supported. Register "
                "them using FileService.RegisterFile first.",
                "status": "INVALID_ARGUMENT",
            },
            ProviderUnsupportedContentBlock,
        ),
        # An older wording, reported by callers rather than seen on the live API.
        (
            400,
            {
                "message": "Invalid or unsupported file uri: gs://moonbase/far-side.png",
                "status": "INVALID_ARGUMENT",
            },
            ProviderUnsupportedContentBlock,
        ),
        (
            403,
            {
                "message": "You do not have permission to access the File abc123 or it may not exist.",
                "status": "PERMISSION_DENIED",
            },
            ProviderUnsupportedContentBlock,
        ),
        # Messages that mention an image, a file or media without rejecting a part.
        (
            400,
            {
                "message": "Function calling is not supported for models/gemini-2.5-flash-image",
                "status": "INVALID_ARGUMENT",
            },
            ProviderInvalidRequest,
        ),
        (
            400,
            {
                "message": "Model does not support the requested response modalities: image",
                "status": "INVALID_ARGUMENT",
            },
            ProviderInvalidRequest,
        ),
        (
            403,
            {
                "message": "Your profile does not have permission to access this API",
                "status": "PERMISSION_DENIED",
            },
            ProviderAuthentication,
        ),
        (403, {"message": "denied", "status": "PERMISSION_DENIED"}, ProviderAuthentication),
        (400, {"message": "precondition", "status": "FAILED_PRECONDITION"}, ProviderInvalidRequest),
    ],
)
async def test_a_content_part_rejection_on_a_request_with_an_image(
    status: int, error: dict[str, Any], category: type[Exception]
) -> None:
    image = ImageBlock(source=ImageSourceURL(url="https://example.com/far-side.tiff"))
    provider = _provider([], status=status, body={"error": {"code": status, **error}})
    with pytest.raises(category) as info:
        await _complete(provider, [UserMessage(content=[TextBlock(text="Describe it."), image])])
    if isinstance(info.value, ProviderUnsupportedContentBlock):
        assert info.value.block_type == "image"


async def test_the_error_status_is_in_the_message() -> None:
    body = {
        "error": {"code": 400, "message": "User location is not supported", "status": "FAILED_PRECONDITION"}
    }
    with pytest.raises(ProviderInvalidRequest) as info:
        await _complete(_provider([], status=400, body=body), [UserMessage(content="hi")])
    assert str(info.value) == "User location is not supported (FAILED_PRECONDITION)"


# Google-shaped keys built at runtime, so no key-shaped literal sits in the source.
_GOOGLE_KEY = "AIza" + "0" * 35
_NEW_GOOGLE_KEY = "AQ." + "0" * 50


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        (
            "Permission denied: Consumer 'api_key:a-gateways-key' has been suspended.",
            "Permission denied: Consumer 'api_key:[redacted]' has been suspended.",
        ),
        (f"API key {_GOOGLE_KEY} has been suspended.", "API key [redacted] has been suspended."),
        (f"API key {_NEW_GOOGLE_KEY} has been suspended.", "API key [redacted] has been suspended."),
        # The provider's own key, in no format the patterns know.
        (f"API key {_KEY} has been suspended.", "API key [redacted] has been suspended."),
        ("See https://example.com/FAQ." + "a" * 30, "See https://example.com/FAQ." + "a" * 30),
    ],
)
async def test_a_key_in_an_error_message_is_redacted(message: str, shown: str) -> None:
    body = {"error": {"code": 403, "message": message, "status": "PERMISSION_DENIED"}}
    provider = _provider([], status=403, body=body)
    with pytest.raises(ProviderAuthentication) as from_ready:
        await provider.ready()
    with pytest.raises(ProviderAuthentication) as from_complete:
        await _complete(provider, [UserMessage(content="hi")])
    assert str(from_ready.value) == str(from_complete.value) == f"{shown} (PERMISSION_DENIED)"


@pytest.mark.parametrize("api_key", [None, SecretStr("")])
async def test_an_error_message_is_unchanged_without_a_key(api_key: SecretStr | None) -> None:
    # Fails if an empty key is replaced, which would put the marker between
    # every character.
    body = {"error": {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}}
    with pytest.raises(ProviderAuthentication) as info:
        await _complete(_provider([], status=403, body=body, api_key=api_key), [UserMessage(content="hi")])
    assert str(info.value) == "denied (PERMISSION_DENIED)"


async def test_a_key_inside_the_rejection_wording_does_not_hide_the_rejection() -> None:
    # Fails if the content-part check reads the message after redaction.
    image = ImageBlock(source=ImageSourceURL(url="https://example.com/far-side.tiff"))
    body = {"error": {"code": 400, "message": _OCTET_STREAM_REJECTED, "status": "INVALID_ARGUMENT"}}
    provider = _provider([], status=400, body=body, api_key=SecretStr("mime"))
    with pytest.raises(ProviderUnsupportedContentBlock) as info:
        await _complete(provider, [UserMessage(content=[TextBlock(text="Describe it."), image])])
    assert "mime" not in (info.value.reason or "")
    assert "mime" not in str(info.value)


async def test_a_key_in_the_error_status_is_redacted() -> None:
    body = {"error": {"code": 403, "message": "denied", "status": f"BAD {_KEY}"}}
    with pytest.raises(ProviderAuthentication) as info:
        await _complete(_provider([], status=403, body=body), [UserMessage(content="hi")])
    assert str(info.value) == "denied (BAD [redacted])"


async def test_an_error_without_a_json_body_maps_by_its_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=b"<html>oops</html>")

    provider = GeminiProvider(
        model="gemini-test", base_url="http://test", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ProviderUnavailable, match="HTTP 500"):
        await _complete(provider, [UserMessage(content="hi")])


@pytest.mark.parametrize(
    ("headers", "details", "retry_after"),
    [
        (
            {"retry-after": "7"},
            [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "13s"}],
            7.0,
        ),
        ({}, [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "13s"}], 13.0),
        ({}, [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "0.5s"}], 0.5),
        ({}, [{"@type": "type.googleapis.com/google.rpc.Help", "retryDelay": "13s"}], None),
        ({}, [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "soon"}], None),
        ({}, None, None),
    ],
)
async def test_a_rate_limit_carries_retry_after(
    headers: dict[str, str], details: list[dict[str, Any]] | None, retry_after: float | None
) -> None:
    error: dict[str, Any] = {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}
    if details is not None:
        error["details"] = details
    provider = _provider([], status=429, body={"error": error}, headers=headers)
    with pytest.raises(ProviderRateLimit) as info:
        await _complete(provider, [UserMessage(content="hi")])
    assert info.value.retry_after == retry_after


# ---------------------------------------------------------------------------
# ToolCall.signature
# ---------------------------------------------------------------------------


def test_an_unset_signature_stays_out_of_a_dump() -> None:
    assert ToolCall(id="c1", name="survey", arguments={}).model_dump() == {
        "id": "c1",
        "name": "survey",
        "arguments": {},
    }
    assert ToolCall(id="c1", name="survey", arguments={}, signature="s").model_dump()["signature"] == "s"


async def test_another_providers_mapping_drops_a_tool_call_signature() -> None:
    history = [
        UserMessage(content="Survey Shackleton."),
        AssistantMessage(tool_calls=[ToolCall(id="c1", name="survey", arguments={}, signature="sig-g")]),
        ToolMessage(content="ice found", tool_call_id="c1"),
    ]
    sent: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.content)
        if request.url.path == "/v1/messages":
            reply = {
                "type": "message",
                "id": "m1",
                "model": "claude-test",
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        else:
            reply = {
                "id": "c",
                "object": "chat.completion",
                "model": "gpt-test",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
            }
        return httpx.Response(200, json=reply)

    transport = httpx.MockTransport(handler)
    anthropic = AnthropicProvider(model="claude-test", base_url="http://test", transport=transport)
    openai = OpenAIProvider(base_url="http://test", model="gpt-test", transport=transport)
    try:
        await anthropic.complete(history, config=RuntimeConfig(max_tokens=16))
        await openai.complete(history)
    finally:
        await anthropic.aclose()
        await openai.aclose()
    assert len(sent) == 2
    assert all(b"sig-g" not in body for body in sent)


# ---------------------------------------------------------------------------
# The per-attempt collision hint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("base", "override", "hint"),
    [
        (
            RuntimeConfig(extras={"topP": 0.9}),
            RuntimeConfig(top_p=0.5),
            "'topP' was inherited from the base's extras while the override declares the field 'top_p'",
        ),
        (
            None,
            RuntimeConfig(top_p=0.5, extras={"topP": 0.9}),
            "the per-attempt override's extras key 'topP' collides with the declared field 'top_p'",
        ),
        # The base set the field, so the hint must not say the override did.
        (
            RuntimeConfig(top_p=0.5),
            RuntimeConfig(extras={"topP": 0.9}),
            "the per-attempt override's extras key 'topP' collides with the declared field 'top_p'",
        ),
    ],
)
async def test_a_retrys_collision_hint_names_the_field_and_the_wire_key(
    base: RuntimeConfig | None, override: RuntimeConfig, hint: str
) -> None:
    responses = iter(
        [httpx.Response(503, json={"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}})]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return next(responses)

    provider = GeminiProvider(
        model="gemini-test", base_url="http://test", transport=httpx.MockTransport(handler)
    )
    retry = LlmRetryConfig(max_attempts=2, per_attempt_override=[override], backoff=lambda _attempt: 0.0)
    with pytest.raises(ProviderInvalidRequest) as info:
        await _complete(provider, [UserMessage(content="hi")], config=base, retry=retry)
    assert hint in str(info.value)
