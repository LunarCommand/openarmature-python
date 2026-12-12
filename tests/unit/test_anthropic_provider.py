"""AnthropicProvider behavior the conformance fixtures do not reach.

Fixtures 033 to 039, 042, 055, 070, 078, 079, 086, 096, 102 and 106 cover the
request, response and error tables. These cover construction, the key
handling, ready(), and the edge rows the fixtures leave out. Structured output
is in test_anthropic_structured_output.py.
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
    LlmProviderError,
    ProviderAuthentication,
    ProviderInvalidModel,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    ProviderRateLimit,
    ProviderUnavailable,
    RuntimeConfig,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolMessage,
    UserMessage,
)

_KEY = "sk-ant-test-0000"
_SECRET = SecretStr(_KEY)
_CONFIG = RuntimeConfig(max_tokens=64)


def _reply(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "type": "message",
        "id": "msg_1",
        "model": "claude-test",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 1},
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
) -> AnthropicProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=_reply() if body is None else body, headers=headers or {})

    return AnthropicProvider(
        model="claude-test", api_key=api_key, base_url="http://test", transport=httpx.MockTransport(handler)
    )


async def _complete(provider: AnthropicProvider, messages: list[Any], **kwargs: Any) -> Any:
    try:
        return await provider.complete(messages, config=kwargs.pop("config", _CONFIG), **kwargs)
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
        AnthropicProvider(model="m", api_key=_KEY)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.anthropic.com/v1/",
        "https://gw.example/anthropic/v1",
        "https://api.anthropic.com/v1/messages",
    ],
)
def test_a_base_url_ending_in_v1_or_the_messages_path_is_rejected(base_url: str) -> None:
    with pytest.raises(ValueError, match="/v1"):
        AnthropicProvider(model="m", base_url=base_url)


@pytest.mark.parametrize(
    "key",
    ["sk-ant-test-0000\n", " sk-ant-test-0000", "sk-ant-\r\ntest-0000", "sk-ant-\x00test", "sk-ant-tést"],
)
def test_a_malformed_key_is_rejected_without_echoing_it(key: str) -> None:
    with pytest.raises(ValueError, match="api_key") as info:
        AnthropicProvider(model="m", api_key=SecretStr(key))
    assert "sk-ant" not in str(info.value)


def test_a_malformed_key_is_not_in_the_error_traceback_locals() -> None:
    # Fails if check_api_key raises while its own api_key local still holds
    # the plaintext: capture_locals renders every frame's locals, the way an
    # error tracker that records locals does.
    with pytest.raises(ValueError) as info:
        AnthropicProvider(model="m", api_key=SecretStr("sk-ant-test-0000\n"))
    captured = traceback.TracebackException.from_exception(info.value, capture_locals=True)
    # This test's own frame shows the key in its source line, so only the
    # library frames are checked.
    frames = [frame for frame in captured.stack if frame.filename != __file__]
    assert "check_api_key" in [frame.name for frame in frames]
    assert all("sk-ant-test" not in repr(frame.locals) for frame in frames)


def test_a_plain_str_key_is_not_in_the_type_error_traceback_locals() -> None:
    # Fails if the constructor raises its SecretStr TypeError while its
    # api_key local still holds the plain str, which is usually a working key.
    with pytest.raises(TypeError) as info:
        AnthropicProvider(model="m", api_key=_KEY)  # pyright: ignore[reportArgumentType]
    captured = traceback.TracebackException.from_exception(info.value, capture_locals=True)
    frames = [frame for frame in captured.stack if frame.filename != __file__]
    assert "__init__" in [frame.name for frame in frames]
    assert all("sk-ant-test" not in repr(frame.locals) for frame in frames)


async def test_an_empty_key_is_accepted() -> None:
    provider = AnthropicProvider(model="m", api_key=SecretStr(""))
    await provider.aclose()


async def test_the_key_and_version_go_on_each_request_but_not_the_client_defaults() -> None:
    sent_headers: list[httpx.Headers] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent_headers.append(request.headers.copy())
        return httpx.Response(200, json=_reply())

    provider = AnthropicProvider(
        model="claude-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    # httpx masks only Authorization-style headers in reprs, so the key must
    # not sit in the client's default headers.
    assert _KEY not in repr(provider._client.headers)  # pyright: ignore[reportPrivateUsage]
    await _complete(provider, [UserMessage(content="hi")])
    [headers] = sent_headers
    assert headers["x-api-key"] == _KEY
    assert headers["anthropic-version"] == "2023-06-01"


async def test_the_key_is_overwritten_on_the_request_once_the_call_returns() -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests), [UserMessage(content="hi")])
    [request] = requests
    assert request.url.path == "/v1/messages"
    assert request.headers["x-api-key"] == "[redacted]"


async def test_the_key_is_overwritten_on_the_request_a_transport_error_carries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    provider = AnthropicProvider(
        model="claude-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LlmProviderError) as info:
        await _complete(provider, [UserMessage(content="hi")])
    cause = info.value.__cause__
    assert isinstance(cause, httpx.ConnectError)
    assert cause.request.headers["x-api-key"] == "[redacted]"


async def test_the_key_is_overwritten_on_a_redirects_copy_of_the_request() -> None:
    responses: list[httpx.Response] = []

    def handler(request: httpx.Request) -> httpx.Response:
        response = httpx.Response(307, headers={"location": "http://test/v1/elsewhere"})
        responses.append(response)
        return response

    provider = AnthropicProvider(
        model="claude-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(LlmProviderError):
        await _complete(provider, [UserMessage(content="hi")])
    # httpx copies the headers into next_request before the auth flow's
    # cleanup runs, so this copy keeps the key unless the cleanup reaches it.
    [response] = responses
    assert response.next_request is not None
    assert response.next_request.headers["x-api-key"] == "[redacted]"


@pytest.mark.parametrize("call", ["ready", "complete"])
async def test_a_transport_error_without_a_message_is_named_by_its_type(call: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("")

    provider = AnthropicProvider(
        model="claude-test", api_key=_SECRET, base_url="http://test", transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ProviderUnavailable) as info:
            if call == "ready":
                await provider.ready()
            else:
                await provider.complete([UserMessage(content="hi")], config=_CONFIG)
    finally:
        await provider.aclose()
    assert str(info.value) == "ConnectTimeout"


@pytest.mark.parametrize(("timeout", "connect"), [(600.0, 5.0), (2.0, 2.0)])
def test_connecting_times_out_within_five_seconds(timeout: float, connect: float) -> None:
    provider = AnthropicProvider(model="m", timeout=timeout)
    client_timeout = provider._client.timeout  # pyright: ignore[reportPrivateUsage]
    assert client_timeout.connect == connect
    assert client_timeout.read == timeout


async def test_no_key_sends_no_key_header() -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests, api_key=None), [UserMessage(content="hi")])
    assert "x-api-key" not in requests[0].headers


# ---------------------------------------------------------------------------
# ready()
# ---------------------------------------------------------------------------


async def test_ready_fetches_the_bound_models_record() -> None:
    requests: list[httpx.Request] = []
    provider = _provider(requests, body={"type": "model", "id": "claude-test"})
    try:
        await provider.ready()
    finally:
        await provider.aclose()
    assert requests[0].method == "GET"
    assert requests[0].url.path == "/v1/models/claude-test"


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (
            404,
            {"type": "error", "error": {"type": "not_found_error", "message": "model: x"}},
            ProviderInvalidModel,
        ),
        (
            401,
            {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}},
            ProviderAuthentication,
        ),
        (200, ["not", "an", "object"], ProviderInvalidResponse),
        (200, {}, ProviderInvalidResponse),
        (200, {"type": "error", "error": {"type": "api_error", "message": "x"}}, ProviderInvalidResponse),
        (200, {"type": "model", "id": ""}, ProviderInvalidResponse),
    ],
)
async def test_ready_maps_a_failure(status: int, body: Any, error: type[Exception]) -> None:
    provider = _provider([], status=status, body=body)
    try:
        with pytest.raises(error):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_accepts_an_alias_resolved_to_its_full_id() -> None:
    provider = _provider([], body={"type": "model", "id": "claude-test-20260101"})
    try:
        await provider.ready()
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# Request rows the fixtures leave out
# ---------------------------------------------------------------------------


async def test_string_content_beside_tool_calls_goes_out_as_a_text_block() -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="Weather?"),
        AssistantMessage(
            content="Checking.", tool_calls=[ToolCall(id="t1", name="w", arguments={"c": "SF"})]
        ),
        ToolMessage(content="72F", tool_call_id="t1"),
        UserMessage(content="And tomorrow?"),
    ]
    await _complete(_provider(requests), history)
    messages = _sent(requests)["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "t1", "name": "w", "input": {"c": "SF"}},
        ],
    }
    # The tool result and the next user message stay separate messages.
    assert messages[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "72F"}],
    }
    assert messages[3] == {"role": "user", "content": "And tomorrow?"}


async def test_consecutive_tool_results_collapse_into_one_user_message() -> None:
    # No fixture sends two tool results in a row; this kills a mapping that
    # gives each its own user message.
    requests: list[httpx.Request] = []
    calls = [ToolCall(id="t1", name="w", arguments={}), ToolCall(id="t2", name="w", arguments={})]
    history = [
        UserMessage(content="Two cities?"),
        AssistantMessage(content="", tool_calls=calls),
        ToolMessage(content="72F", tool_call_id="t1"),
        ToolMessage(content="55F", tool_call_id="t2"),
    ]
    await _complete(_provider(requests), history)
    assert _sent(requests)["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "72F"},
            {"type": "tool_result", "tool_use_id": "t2", "content": "55F"},
        ],
    }


async def test_a_config_without_max_tokens_is_rejected_before_sending() -> None:
    # Fixture 038 omits the config entirely; this covers a config that sets
    # other fields but not max_tokens.
    requests: list[httpx.Request] = []
    with pytest.raises(ProviderInvalidRequest, match="max_tokens"):
        await _complete(
            _provider(requests), [UserMessage(content="q")], config=RuntimeConfig(temperature=0.5)
        )
    assert requests == []


@pytest.mark.parametrize("signature", [None, ""])
async def test_an_unsigned_thinking_block_from_another_provider_is_stripped(signature: str | None) -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="q"),
        AssistantMessage(content=[ThinkingBlock(text="hmm", signature=signature), TextBlock(text="A.")]),
        UserMessage(content="r"),
    ]
    await _complete(_provider(requests), history)
    assert _sent(requests)["messages"][1]["content"] == [{"type": "text", "text": "A."}]


async def test_a_message_of_only_unsigned_thinking_is_rejected_before_sending() -> None:
    requests: list[httpx.Request] = []
    history = [
        UserMessage(content="q"),
        AssistantMessage(content=[ThinkingBlock(text="hmm")]),
        UserMessage(content="r"),
    ]
    with pytest.raises(ProviderInvalidRequest, match="assistant message"):
        await _complete(_provider(requests), history)
    assert requests == []


@pytest.mark.parametrize(
    ("config", "stop"),
    [
        # A string extra beside a declared list is malformed and ignored.
        (RuntimeConfig(max_tokens=8, stop_sequences=["A"], extras={"stop_sequences": "B"}), ["A"]),
        # With nothing declared, the extra is unmanaged and rides untouched.
        (RuntimeConfig(max_tokens=8, extras={"stop_sequences": "B"}), "B"),
    ],
)
async def test_an_extras_stop_sequences_string(config: RuntimeConfig, stop: Any) -> None:
    requests: list[httpx.Request] = []
    await _complete(_provider(requests), [UserMessage(content="q")], config=config)
    assert _sent(requests)["stop_sequences"] == stop


@pytest.mark.parametrize("key", ["system", "model", "messages", "tools", "tool_choice"])
async def test_an_extras_structural_key_is_rejected(key: str) -> None:
    requests: list[httpx.Request] = []
    config = RuntimeConfig(max_tokens=8, extras={key: "x"})
    with pytest.raises(ProviderInvalidRequest, match=key):
        await _complete(_provider(requests), [UserMessage(content="q")], config=config)
    assert requests == []


# ---------------------------------------------------------------------------
# Response rows the fixtures leave out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stop_reason", "finish_reason"),
    [("pause_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"), ("brand_new", "error")],
)
async def test_a_stop_reason_maps(stop_reason: str, finish_reason: str) -> None:
    response = await _complete(
        _provider([], body=_reply(stop_reason=stop_reason)), [UserMessage(content="q")]
    )
    assert response.finish_reason == finish_reason
    assert response.raw["stop_reason"] == stop_reason


async def test_an_empty_signed_thinking_block_is_kept() -> None:
    body = _reply(
        content=[{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "Done."}]
    )
    response = await _complete(_provider([], body=body), [UserMessage(content="q")])
    assert response.message.content == [ThinkingBlock(text="", signature="sig"), TextBlock(text="Done.")]


@pytest.mark.parametrize(
    "entry",
    [
        {"type": "thinking", "thinking": "hmm"},
        {"type": "thinking", "thinking": "hmm", "signature": ""},
        {"type": "thinking", "thinking": "hmm", "signature": None},
    ],
)
async def test_an_unsigned_thinking_entry_becomes_an_unsigned_block(entry: dict[str, Any]) -> None:
    body = _reply(content=[entry, {"type": "text", "text": "Done."}])
    response = await _complete(_provider([], body=body), [UserMessage(content="q")])
    assert response.message.content == [ThinkingBlock(text="hmm", signature=None), TextBlock(text="Done.")]
    assert response.raw["content"][0] == entry


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({"type": "thinking", "thinking": ""}, "unless the block carries a signature"),
        ({"type": "thinking", "thinking": "hmm", "signature": 7}, "not a string"),
    ],
)
async def test_a_thinking_entry_that_is_not_a_valid_block_is_an_invalid_response(
    entry: dict[str, Any], match: str
) -> None:
    body = _reply(content=[entry, {"type": "text", "text": "Done."}])
    with pytest.raises(ProviderInvalidResponse, match=match):
        await _complete(_provider([], body=body), [UserMessage(content="q")])


async def test_an_unsigned_thinking_block_from_a_reply_is_left_out_of_the_next_call() -> None:
    body = _reply(content=[{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "A."}])
    response = await _complete(_provider([], body=body), [UserMessage(content="q")])
    requests: list[httpx.Request] = []
    history = [UserMessage(content="q"), response.message, UserMessage(content="r")]
    await _complete(_provider(requests), history)
    assert _sent(requests)["messages"][1]["content"] == [{"type": "text", "text": "A."}]


@pytest.mark.parametrize("entry", [{"type": "redacted_thinking", "data": ""}, {"type": "redacted_thinking"}])
async def test_a_redacted_thinking_entry_without_data_is_an_invalid_response(entry: dict[str, Any]) -> None:
    body = _reply(content=[entry, {"type": "text", "text": "Done."}])
    with pytest.raises(ProviderInvalidResponse, match="data"):
        await _complete(_provider([], body=body), [UserMessage(content="q")])


async def test_unreadable_tool_input_is_invalid_except_under_error() -> None:
    content = [{"type": "tool_use", "id": "t1", "name": "w", "input": "not-an-object"}]
    with pytest.raises(ProviderInvalidResponse, match="input"):
        await _complete(
            _provider([], body=_reply(content=content, stop_reason="tool_use")), [UserMessage(content="q")]
        )
    response = await _complete(
        _provider([], body=_reply(content=content, stop_reason="??")), [UserMessage(content="q")]
    )
    assert response.finish_reason == "error"
    assert response.message.tool_calls == [ToolCall(id="t1", name="w", arguments=None)]


async def test_a_reply_without_usage_reports_none() -> None:
    body = _reply()
    del body["usage"]
    response = await _complete(_provider([], body=body), [UserMessage(content="q")])
    assert (response.usage.prompt_tokens, response.usage.completion_tokens, response.usage.total_tokens) == (
        None,
        None,
        None,
    )


# ---------------------------------------------------------------------------
# Error rows the fixtures leave out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "error_type", "message", "category"),
    [
        (404, "not_found_error", "no such endpoint", "provider_unavailable"),
        (502, "api_error", "bad gateway", "provider_unavailable"),
        (
            400,
            "invalid_request_error",
            "this model does not support PDF documents",
            "provider_unsupported_content_block",
        ),
    ],
)
async def test_an_error_row(status: int, error_type: str, message: str, category: str) -> None:
    body = {"type": "error", "error": {"type": error_type, "message": message}}
    with pytest.raises(LlmProviderError) as excinfo:
        await _complete(_provider([], status=status, body=body), [UserMessage(content="q")])
    assert excinfo.value.category == category


async def test_a_rate_limit_carries_retry_after() -> None:
    body = {"type": "error", "error": {"type": "rate_limit_error", "message": "slow down"}}
    with pytest.raises(ProviderRateLimit) as excinfo:
        await _complete(
            _provider([], status=429, body=body, headers={"retry-after": "7"}), [UserMessage(content="q")]
        )
    assert excinfo.value.retry_after == 7.0
