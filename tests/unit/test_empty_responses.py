"""Responses cut short with no content, and the rules around them.

Fixture 107 covers the strip on the OpenAI mapping. The empty-response and
no-reask rules have fixtures only on the Gemini mapping (100, 101), so these
cover them on the OpenAI mapping.
"""

# llm-provider §3 (empty response), §7.1 (no reask on an empty output).

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from openarmature.graph.events import LlmCompletionEvent, LlmFailedEvent, LlmRetryAttemptEvent
from openarmature.graph.middleware import deterministic_backoff
from openarmature.graph.observer import ObserverEvent
from openarmature.llm import (
    AssistantMessage,
    LlmRetryConfig,
    OpenAIProvider,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    Response,
    StructuredOutputInvalid,
    TextBlock,
    Usage,
    UserMessage,
)
from openarmature.observability.correlation import _reset_active_dispatch, _set_active_dispatch

_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}
_USAGE = Usage(prompt_tokens=1, completion_tokens=0, total_tokens=1)
_WIRE_CALL: dict[str, Any] = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "lookup", "arguments": "{}"},
}


def _provider(
    bodies: list[dict[str, Any]],
    finish_reason: str,
    content: Any,
    **message_fields: Any,
) -> OpenAIProvider:
    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-x",
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content, **message_fields},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
            },
        )

    return OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(handler)
    )


@pytest.mark.parametrize("finish_reason", ["length", "content_filter", "error"])
@pytest.mark.parametrize("content", [None, ""])
async def test_a_response_cut_short_maps_to_empty_content(finish_reason: str, content: str | None) -> None:
    provider = _provider([], finish_reason, content)
    try:
        response = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert response.message.content == ""
    assert response.message.tool_calls is None
    assert response.finish_reason == finish_reason
    assert response.usage.prompt_tokens == 5


@pytest.mark.parametrize("content", [None, ""])
async def test_an_empty_stop_response_is_invalid(content: str | None) -> None:
    provider = _provider([], "stop", content)
    try:
        with pytest.raises(ProviderInvalidResponse, match="no content and no tool calls"):
            await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    ("content", "message_fields"),
    [
        pytest.param([], {}, id="content-list"),
        pytest.param(123, {}, id="content-number"),
        pytest.param(None, {"tool_calls": False}, id="tool-calls-false"),
    ],
)
async def test_a_malformed_message_cut_short_is_invalid(content: Any, message_fields: dict[str, Any]) -> None:
    # Without the type checks these normalize to an empty message, which a
    # cut-short finish reason would accept as "".
    provider = _provider([], "length", content, **message_fields)
    try:
        with pytest.raises(ProviderInvalidResponse, match="neither"):
            await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    ("finish_reason", "content", "message_fields", "expected_content", "expected_calls"),
    [
        pytest.param(
            "tool_calls", [{"type": "text"}], {"tool_calls": [_WIRE_CALL]}, "", 1, id="list-beside-calls"
        ),
        pytest.param("stop", "hi", {"tool_calls": False}, "hi", 0, id="false-calls-beside-text"),
    ],
)
async def test_a_malformed_field_beside_usable_content_reads_as_empty(
    finish_reason: str,
    content: Any,
    message_fields: dict[str, Any],
    expected_content: str,
    expected_calls: int,
) -> None:
    # The type check applies only when nothing else is left; these kill a
    # check that rejects every wrong-typed field.
    provider = _provider([], finish_reason, content, **message_fields)
    try:
        response = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert response.message.content == expected_content
    assert len(response.message.tool_calls or []) == expected_calls


async def test_an_empty_stop_response_with_a_schema_is_still_an_invalid_response() -> None:
    # Not structured_output_invalid: the response itself is malformed.
    provider = _provider([], "stop", None)
    try:
        with pytest.raises(ProviderInvalidResponse):
            await provider.complete([UserMessage(content="hi")], response_schema=_SCHEMA)
    finally:
        await provider.aclose()


def test_a_response_holds_empty_content_only_as_a_string_when_cut_short() -> None:
    assert Response(message=AssistantMessage(content=""), finish_reason="length", usage=_USAGE, raw={})
    with pytest.raises(ValidationError, match="no content and no tool calls"):
        Response(message=AssistantMessage(content=""), finish_reason="stop", usage=_USAGE, raw={})
    with pytest.raises(ValidationError, match="no content and no tool calls"):
        Response(message=AssistantMessage(content=[]), finish_reason="length", usage=_USAGE, raw={})


async def test_an_empty_structured_output_fails_with_empty_output_content() -> None:
    provider = _provider([], "length", None)
    try:
        with pytest.raises(StructuredOutputInvalid) as excinfo:
            await provider.complete([UserMessage(content="hi")], response_schema=_SCHEMA)
    finally:
        await provider.aclose()
    assert excinfo.value.output_content == ""
    assert excinfo.value.finish_reason == "length"


async def test_an_empty_structured_output_is_not_reasked(caplog: pytest.LogCaptureFixture) -> None:
    # Without the rule, the reask would append an empty assistant turn; the
    # mapping would then reject the second attempt as provider_invalid_request.
    built: list[str] = []

    def reask(exc: StructuredOutputInvalid) -> str:
        built.append(exc.output_content)
        return "Return JSON."

    bodies: list[dict[str, Any]] = []
    provider = _provider(bodies, "length", None)
    try:
        with caplog.at_level(logging.WARNING), pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="hi")],
                response_schema=_SCHEMA,
                retry=LlmRetryConfig(max_attempts=3, backoff=deterministic_backoff(0), reask=reask),
            )
    finally:
        await provider.aclose()
    assert len(bodies) == 1
    assert built == []
    assert "reask builder raised" not in caplog.text


async def test_a_response_cut_short_cannot_be_sent_back_as_history() -> None:
    bodies: list[dict[str, Any]] = []
    provider = _provider(bodies, "length", None)
    try:
        cut_short = await provider.complete([UserMessage(content="hi")])
        with pytest.raises(ProviderInvalidRequest, match="no content and no tool calls"):
            await provider.complete(
                [UserMessage(content="hi"), cut_short.message, UserMessage(content="go on")]
            )
    finally:
        await provider.aclose()
    assert len(bodies) == 1


async def test_a_signed_text_block_goes_out_without_its_signature() -> None:
    bodies: list[dict[str, Any]] = []
    provider = _provider(bodies, "stop", "ok")
    history = AssistantMessage(
        content=[TextBlock(text="", signature="sig-empty"), TextBlock(text="Ready.", signature="sig-text")]
    )
    try:
        await provider.complete([UserMessage(content="a"), history, UserMessage(content="b")])
    finally:
        await provider.aclose()
    assert bodies[0]["messages"][1] == {"role": "assistant", "content": "Ready."}


async def _events_of(provider: OpenAIProvider, **kwargs: Any) -> list[ObserverEvent]:
    events: list[ObserverEvent] = []
    token = _set_active_dispatch(events.append)
    try:
        with contextlib.suppress(StructuredOutputInvalid):
            await provider.complete([UserMessage(content="hi")], **kwargs)
    finally:
        _reset_active_dispatch(token)
        await provider.aclose()
    return events


async def test_the_completion_event_carries_the_empty_content() -> None:
    # Kills projecting "" to None on the success path; None is kept for a
    # tool-call-only reply.
    [cut_short] = [
        e for e in await _events_of(_provider([], "length", None)) if isinstance(e, LlmCompletionEvent)
    ]
    assert cut_short.output_content == ""
    tool_only = _provider([], "tool_calls", None, tool_calls=[_WIRE_CALL])
    [calls] = [e for e in await _events_of(tool_only) if isinstance(e, LlmCompletionEvent)]
    assert calls.output_content is None


async def test_the_failure_events_mirror_an_empty_structured_output() -> None:
    # Kills projecting the error's "" to None on the failed and attempt events.
    events = await _events_of(
        _provider([], "length", None),
        response_schema=_SCHEMA,
        retry=LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0)),
    )
    [failed] = [e for e in events if isinstance(e, LlmFailedEvent)]
    assert failed.error_category == "structured_output_invalid"
    assert failed.output_content == ""
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [a.output_content for a in attempts] == [""]
