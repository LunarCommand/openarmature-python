"""AnthropicProvider structured output on each of its three paths.

Fixtures 040 and 041 cover the native request and the tool-coercion request
with a reply that validates. These cover how a call picks its path, the
output_config collision rule, replies that fail validation, reask, and the
path the typed events report.
"""

from __future__ import annotations

import json
import logging
from contextvars import Token
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr

from openarmature.graph.events import LlmCompletionEvent, LlmFailedEvent, LlmRetryAttemptEvent
from openarmature.graph.middleware import deterministic_backoff
from openarmature.graph.observer import ObserverEvent
from openarmature.llm import (
    AnthropicProvider,
    LlmRetryConfig,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    Response,
    RuntimeConfig,
    StructuredOutputInvalid,
    SystemMessage,
    TextBlock,
    Tool,
    UserMessage,
)
from openarmature.observability.correlation import _reset_active_dispatch, _set_active_dispatch
from openarmature.observability.diagnostics import STRUCTURED_OUTPUT_SCHEMA_NOT_HONORED, event_name_of

_CONFIG = RuntimeConfig(max_tokens=64)
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"crater": {"type": "string"}, "depth_km": {"type": "number"}},
    "required": ["crater", "depth_km"],
    "additionalProperties": False,
}
_VALID = {"crater": "Tycho", "depth_km": 4.8}
_VALID_TEXT = '{"crater":"Tycho","depth_km":4.8}'
_SURVEY = [UserMessage(content="Name one crater on the near side of the Moon, with its depth.")]
_LANDER_TOOL = Tool(
    name="lander_status",
    description="Report a lunar lander's status.",
    parameters={"type": "object", "properties": {"lander": {"type": "string"}}},
)


class _Crater(BaseModel):
    crater: str
    depth_km: float


def _reply(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_so",
        "model": "claude-test",
        "role": "assistant",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 12, "output_tokens": 9},
    }


def _text(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    return _reply([{"type": "text", "text": text}], stop_reason)


def _coerced(tool_input: Any, stop_reason: str = "tool_use") -> dict[str, Any]:
    return _reply(
        [{"type": "tool_use", "id": "toolu_1", "name": "structured_output", "input": tool_input}], stop_reason
    )


def _provider(
    bodies: list[dict[str, Any]], replies: list[dict[str, Any]], *, structured_output: Any = "native"
) -> AnthropicProvider:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=queue.pop(0))

    return AnthropicProvider(
        model="claude-test",
        api_key=SecretStr("sk-ant-test-0000"),
        base_url="http://test",
        transport=httpx.MockTransport(handler),
        structured_output=structured_output,
    )


async def _complete(provider: AnthropicProvider, messages: list[Any], **kwargs: Any) -> Response:
    try:
        return await provider.complete(messages, config=kwargs.pop("config", _CONFIG), **kwargs)
    finally:
        await provider.aclose()


def _collect_events() -> tuple[list[ObserverEvent], Token[Any]]:
    events: list[ObserverEvent] = []
    return events, _set_active_dispatch(events.append)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_the_native_path_is_the_default() -> None:
    assert AnthropicProvider(model="m").structured_output == "native"


def test_an_unknown_structured_output_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="structured_output"):
        AnthropicProvider(model="m", structured_output="json_mode")  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# Which path a call takes, and what it reports
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "kwargs", "path"),
    [
        pytest.param("native", {}, "native", id="native"),
        pytest.param("native", {"tools": [_LANDER_TOOL]}, "native", id="native-with-tools"),
        pytest.param("tool_coercion", {}, "tool_coercion", id="coercion"),
        pytest.param("tool_coercion", {"tools": []}, "tool_coercion", id="coercion-empty-tools"),
        pytest.param("tool_coercion", {"tools": [_LANDER_TOOL]}, "prompt_augmentation", id="caller-tools"),
        pytest.param("tool_coercion", {"tool_choice": "none"}, "prompt_augmentation", id="caller-choice"),
        pytest.param("prompt_augmentation", {}, "prompt_augmentation", id="augmentation"),
    ],
)
async def test_the_path_a_call_takes_is_the_one_its_events_report(
    configured: str, kwargs: dict[str, Any], path: str
) -> None:
    # llm-provider §8.2.5.1 and graph-engine §6. Each body assertion is paired
    # with the reported path, so a body and a path that drift apart fail here.
    bodies: list[dict[str, Any]] = []
    reply = _coerced(_VALID) if path == "tool_coercion" else _text(_VALID_TEXT)
    events, token = _collect_events()
    try:
        resp = await _complete(
            _provider(bodies, [reply], structured_output=configured),
            _SURVEY,
            response_schema=_SCHEMA,
            **kwargs,
        )
    finally:
        _reset_active_dispatch(token)

    [body] = bodies
    assert resp.parsed == _VALID
    assert ("output_config" in body) is (path == "native")
    synthetic = body.get("tool_choice") == {"type": "tool", "name": "structured_output"}
    assert synthetic is (path == "tool_coercion")
    assert ("JSON Schema" in body.get("system", "")) is (path == "prompt_augmentation")
    attempt = next(e for e in events if isinstance(e, LlmRetryAttemptEvent))
    completion = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert (attempt.structured_output_path, completion.structured_output_path) == (path, path)


@pytest.mark.parametrize("configured", ["native", "tool_coercion", "prompt_augmentation"])
async def test_a_call_without_a_schema_takes_no_path(configured: str) -> None:
    # §8.2.5: without a response_schema the free-form wire shape is kept.
    bodies: list[dict[str, Any]] = []
    events, token = _collect_events()
    try:
        resp = await _complete(_provider(bodies, [_text("Tycho")], structured_output=configured), _SURVEY)
    finally:
        _reset_active_dispatch(token)

    assert set(bodies[0]) == {"max_tokens", "messages", "model"}
    assert resp.parsed is None
    completion = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert completion.structured_output_path is None


# ---------------------------------------------------------------------------
# Native: output_config.format
# ---------------------------------------------------------------------------


async def test_a_pydantic_schema_is_sent_as_its_json_schema_and_parsed_into_the_class() -> None:
    bodies: list[dict[str, Any]] = []
    resp = await _complete(_provider(bodies, [_text(_VALID_TEXT)]), _SURVEY, response_schema=_Crater)

    sent = bodies[0]["output_config"]["format"]
    assert sent["type"] == "json_schema"
    assert sent["schema"]["properties"].keys() == {"crater", "depth_km"}
    assert resp.parsed == _Crater(crater="Tycho", depth_km=4.8)


async def test_a_reply_calling_a_callers_tool_carries_no_parsed_value() -> None:
    bodies: list[dict[str, Any]] = []
    reply = _reply(
        [{"type": "tool_use", "id": "toolu_2", "name": "lander_status", "input": {"lander": "Eagle"}}],
        "tool_use",
    )
    resp = await _complete(_provider(bodies, [reply]), _SURVEY, response_schema=_SCHEMA, tools=[_LANDER_TOOL])

    assert resp.finish_reason == "tool_calls"
    assert resp.parsed is None
    assert resp.message.tool_calls is not None and resp.message.tool_calls[0].name == "lander_status"


@pytest.mark.parametrize(
    ("reply", "finish_reason", "output"),
    [
        pytest.param(
            _text("I can't help with that.", "refusal"),
            "content_filter",
            "I can't help with that.",
            id="refusal",
        ),
        pytest.param(_text('{"crater":"Tyc', "max_tokens"), "length", '{"crater":"Tyc', id="max-tokens"),
        pytest.param(_text('{"crater":"Tycho"}'), "stop", '{"crater":"Tycho"}', id="schema-violation"),
    ],
)
async def test_a_reply_that_fails_validation_is_surfaced_with_its_finish_reason(
    reply: dict[str, Any], finish_reason: str, output: str
) -> None:
    # §8.2.5: a refusal, a max_tokens cut and a schema violation are surfaced,
    # never coerced into a conforming shape.
    with pytest.raises(StructuredOutputInvalid) as info:
        await _complete(_provider([], [reply]), _SURVEY, response_schema=_SCHEMA)

    err = info.value
    assert (err.finish_reason, err.output_content) == (finish_reason, output)
    assert (err.response_id, err.response_model) == ("msg_so", "claude-test")
    assert err.usage is not None and err.usage.total_tokens == 21


async def test_an_enum_value_in_the_wrong_case_fails_validation() -> None:
    # §8.2.5: constrained decoding does not fix an enum value's capitalization,
    # and the reply that differs only there ends normally.
    schema = {"type": "object", "properties": {"phase": {"enum": ["Full", "New"]}}, "required": ["phase"]}
    with pytest.raises(StructuredOutputInvalid) as info:
        await _complete(_provider([], [_text('{"phase":"full"}')]), _SURVEY, response_schema=schema)
    assert info.value.finish_reason == "stop"


# ---------------------------------------------------------------------------
# Native: an extras output_config
# ---------------------------------------------------------------------------


async def test_an_extras_output_config_merges_its_other_members() -> None:
    bodies: list[dict[str, Any]] = []
    config = RuntimeConfig(max_tokens=64, extras={"output_config": {"effort": "low"}})
    await _complete(_provider(bodies, [_text(_VALID_TEXT)]), _SURVEY, response_schema=_SCHEMA, config=config)

    assert bodies[0]["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": _SCHEMA},
    }


async def test_an_extras_format_equal_to_the_mappings_is_a_no_op() -> None:
    bodies: list[dict[str, Any]] = []
    extras = {"output_config": {"format": {"type": "json_schema", "schema": _SCHEMA}}}
    config = RuntimeConfig(max_tokens=64, extras=extras)
    await _complete(_provider(bodies, [_text(_VALID_TEXT)]), _SURVEY, response_schema=_SCHEMA, config=config)

    assert bodies[0]["output_config"] == {"format": {"type": "json_schema", "schema": _SCHEMA}}


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"format": {"type": "json_schema", "schema": {"type": "object"}}}, id="other-format"),
        pytest.param("low", id="not-an-object"),
    ],
)
async def test_a_conflicting_extras_output_config_is_rejected_before_sending(extra: Any) -> None:
    # llm-provider §6: a conflicting value for a field the mapping builds is
    # rejected, never dropped and never allowed to override the mapping's.
    bodies: list[dict[str, Any]] = []
    config = RuntimeConfig(max_tokens=64, extras={"output_config": extra})
    with pytest.raises(ProviderInvalidRequest, match="output_config"):
        await _complete(_provider(bodies, []), _SURVEY, response_schema=_SCHEMA, config=config)
    assert bodies == []


async def test_a_conflicting_output_config_in_a_retry_override_is_rejected_on_that_attempt() -> None:
    # No RuntimeConfig field realizes output_config, so the message must not
    # send the caller looking for a declared field to remove.
    bodies: list[dict[str, Any]] = []
    retry = LlmRetryConfig(
        max_attempts=2,
        backoff=deterministic_backoff(0),
        reask=lambda _e: "Add depth_km.",
        per_attempt_override=[RuntimeConfig(extras={"output_config": "low"})],
    )
    with pytest.raises(ProviderInvalidRequest, match="output_config") as info:
        await _complete(
            _provider(bodies, [_text('{"crater":"Tycho"}')]), _SURVEY, response_schema=_SCHEMA, retry=retry
        )
    assert len(bodies) == 1
    assert "declared field" not in str(info.value)


@pytest.mark.parametrize(
    ("configured", "schema"),
    [
        pytest.param("native", None, id="free-form"),
        pytest.param("tool_coercion", _SCHEMA, id="coercion"),
        pytest.param("prompt_augmentation", _SCHEMA, id="augmentation"),
    ],
)
async def test_off_the_native_path_an_extras_output_config_rides_untouched(
    configured: str, schema: dict[str, Any] | None
) -> None:
    bodies: list[dict[str, Any]] = []
    extra = {"effort": "low", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    config = RuntimeConfig(max_tokens=64, extras={"output_config": extra})
    reply = _coerced(_VALID) if configured == "tool_coercion" else _text(_VALID_TEXT)
    await _complete(
        _provider(bodies, [reply], structured_output=configured),
        _SURVEY,
        response_schema=schema,
        config=config,
    )

    assert bodies[0]["output_config"] == extra


# ---------------------------------------------------------------------------
# Tool-call coercion
# ---------------------------------------------------------------------------


async def test_the_synthetic_tools_input_becomes_the_replys_text() -> None:
    bodies: list[dict[str, Any]] = []
    resp = await _complete(
        _provider(bodies, [_coerced(_VALID)], structured_output="tool_coercion"),
        _SURVEY,
        response_schema=_SCHEMA,
    )

    assert bodies[0]["tools"] == [
        {
            "name": "structured_output",
            "description": "Return the response as this tool's input, matching its input schema.",
            "input_schema": _SCHEMA,
        }
    ]
    # A tool call with no tool_result would break the next request if the reply
    # joined the history, so the synthetic call is reported as the reply's text.
    assert resp.message.content == [TextBlock(text=_VALID_TEXT)]
    assert resp.message.tool_calls is None
    assert resp.finish_reason == "stop"
    assert resp.parsed == _VALID
    assert resp.raw["content"][0]["type"] == "tool_use"


async def test_text_beside_the_synthetic_call_is_not_part_of_the_value() -> None:
    reply = _reply(
        [
            {"type": "text", "text": "Here is the crater:"},
            {"type": "tool_use", "id": "toolu_1", "name": "structured_output", "input": _VALID},
        ],
        "tool_use",
    )
    resp = await _complete(
        _provider([], [reply], structured_output="tool_coercion"), _SURVEY, response_schema=_SCHEMA
    )

    assert resp.parsed == _VALID
    assert resp.message.content == [TextBlock(text="Here is the crater:"), TextBlock(text=_VALID_TEXT)]


async def test_a_failed_coerced_reply_carries_the_text_beside_the_call() -> None:
    # llm-provider §7: output_content is the whole mapped message. Validation
    # reads the tool input alone, but the failure and the reask replay carry
    # the text beside it too.
    first = _reply(
        [
            {"type": "text", "text": "Here is the crater:"},
            {"type": "tool_use", "id": "toolu_1", "name": "structured_output", "input": {"crater": "Tycho"}},
        ],
        "tool_use",
    )
    bodies: list[dict[str, Any]] = []
    retry = LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0), reask=lambda _e: "Add depth_km.")
    resp = await _complete(
        _provider(bodies, [first, _coerced(_VALID)], structured_output="tool_coercion"),
        _SURVEY,
        response_schema=_SCHEMA,
        retry=retry,
    )

    assert resp.parsed == _VALID
    assert bodies[1]["messages"][-2] == {
        "role": "assistant",
        "content": 'Here is the crater:{"crater":"Tycho"}',
    }


async def test_a_coerced_reply_without_the_synthetic_call_fails_validation() -> None:
    # The text is valid JSON for the schema, so only the missing tool call can
    # reject it.
    with pytest.raises(StructuredOutputInvalid, match="no 'structured_output' tool call") as info:
        await _complete(
            _provider([], [_text(_VALID_TEXT)], structured_output="tool_coercion"),
            _SURVEY,
            response_schema=_SCHEMA,
        )
    assert (info.value.finish_reason, info.value.output_content) == ("stop", _VALID_TEXT)


# Every property is optional, so `{}` and a partial input both validate, and
# only the finish reason can reject them.
_LENIENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"crater": {"type": "string"}, "depth_km": {"type": "number"}},
    "additionalProperties": False,
}


@pytest.mark.parametrize(
    ("reply", "finish_reason", "output"),
    [
        # A tool call cut off at max_tokens comes back with an empty input.
        pytest.param(_coerced({}, "max_tokens"), "length", "{}", id="cut-empty-input"),
        pytest.param(
            _coerced({"crater": "Tyc"}, "max_tokens"), "length", '{"crater":"Tyc"}', id="cut-partial"
        ),
        pytest.param(_reply([], "max_tokens"), "length", "", id="cut-before-the-call"),
        pytest.param(
            _coerced({"crater": "Tycho"}, "refusal"), "content_filter", '{"crater":"Tycho"}', id="refused"
        ),
        pytest.param(
            _text("I can't help with that.", "refusal"),
            "content_filter",
            "I can't help with that.",
            id="refused-in-text",
        ),
    ],
)
async def test_a_cut_or_refused_coerced_reply_is_surfaced_without_validation(
    reply: dict[str, Any], finish_reason: str, output: str
) -> None:
    with pytest.raises(StructuredOutputInvalid) as info:
        await _complete(
            _provider([], [reply], structured_output="tool_coercion"),
            _SURVEY,
            response_schema=_LENIENT_SCHEMA,
        )
    assert (info.value.finish_reason, info.value.output_content) == (finish_reason, output)


async def test_a_coerced_reply_calling_another_tool_is_an_invalid_response() -> None:
    reply = _reply(
        [{"type": "tool_use", "id": "toolu_1", "name": "Structured_Output", "input": _VALID}], "tool_use"
    )
    with pytest.raises(ProviderInvalidResponse, match="'Structured_Output'"):
        await _complete(
            _provider([], [reply], structured_output="tool_coercion"), _SURVEY, response_schema=_SCHEMA
        )


async def test_a_synthetic_input_too_deep_to_rewrite_is_an_invalid_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python's decoder accepts nesting the encoder cannot rewrite, in a window
    # whose depth depends on the stack. A real input there is too slow and too
    # fragile for a unit test, so the encoder is made to fail on a marked input.
    real_dumps = json.dumps

    def dumps(obj: Any, *args: Any, **kwargs: Any) -> str:
        if isinstance(obj, dict) and "too_deep" in obj:
            raise RecursionError("maximum recursion depth exceeded")
        return real_dumps(obj, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", dumps)
    with pytest.raises(ProviderInvalidResponse, match="nested too deeply"):
        await _complete(
            _provider([], [_coerced({"too_deep": 1})], structured_output="tool_coercion"),
            _SURVEY,
            response_schema=_SCHEMA,
        )


@pytest.mark.parametrize(
    ("reply", "finish_reason", "output"),
    [
        pytest.param(_coerced({"crater": "Tycho"}), "stop", '{"crater":"Tycho"}', id="schema-violation"),
        pytest.param(_coerced({}, "max_tokens"), "length", "{}", id="max-tokens"),
        pytest.param(_coerced("Tycho"), "stop", '"Tycho"', id="input-not-an-object"),
    ],
)
async def test_a_coerced_input_that_fails_validation_carries_it_as_json(
    reply: dict[str, Any], finish_reason: str, output: str
) -> None:
    with pytest.raises(StructuredOutputInvalid) as info:
        await _complete(
            _provider([], [reply], structured_output="tool_coercion"), _SURVEY, response_schema=_SCHEMA
        )
    assert (info.value.finish_reason, info.value.output_content) == (finish_reason, output)


# ---------------------------------------------------------------------------
# Prompt augmentation
# ---------------------------------------------------------------------------


async def test_prompt_augmentation_puts_the_schema_in_system_and_leaves_the_callers_messages() -> None:
    bodies: list[dict[str, Any]] = []
    messages: list[Any] = [SystemMessage(content="You catalog lunar features."), *_SURVEY]
    before = [m.model_dump() for m in messages]
    resp = await _complete(
        _provider(bodies, [_text(_VALID_TEXT)], structured_output="prompt_augmentation"),
        messages,
        response_schema=_SCHEMA,
    )

    system = bodies[0]["system"]
    assert system.startswith("You catalog lunar features.\n\n")
    assert json.dumps(_SCHEMA, sort_keys=True) in system
    assert bodies[0]["messages"] == [{"role": "user", "content": _SURVEY[0].content}]
    assert [m.model_dump() for m in messages] == before
    assert resp.parsed == _VALID


# ---------------------------------------------------------------------------
# Reask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "first", "first_output"),
    [
        pytest.param("native", _text('{"crater":"Tycho"}'), '{"crater":"Tycho"}', id="native"),
        pytest.param("tool_coercion", _coerced({"crater": "Tycho"}), '{"crater":"Tycho"}', id="coercion"),
        pytest.param(
            "prompt_augmentation", _text('{"crater":"Tycho"}'), '{"crater":"Tycho"}', id="augmentation"
        ),
    ],
)
async def test_reask_replays_the_failed_output_as_assistant_text(
    configured: str, first: dict[str, Any], first_output: str
) -> None:
    # llm-provider §7.1: the reask appends the model's output as an assistant
    # message and the builder's correction as a user message. On the coercion
    # path the output is the synthetic tool's input, so the replay is its JSON,
    # and the retry still forces the synthetic tool.
    bodies: list[dict[str, Any]] = []
    second = _coerced(_VALID) if configured == "tool_coercion" else _text(_VALID_TEXT)
    retry = LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0), reask=lambda _e: "Add depth_km.")
    resp = await _complete(
        _provider(bodies, [first, second], structured_output=configured),
        _SURVEY,
        response_schema=_SCHEMA,
        retry=retry,
    )

    assert resp.parsed == _VALID
    assert bodies[1]["messages"][-2:] == [
        {"role": "assistant", "content": first_output},
        {"role": "user", "content": "Add depth_km."},
    ]
    for key in ("output_config", "tools", "tool_choice", "system"):
        assert (key in bodies[1]) is (key in bodies[0])


# ---------------------------------------------------------------------------
# The schema-not-honored record
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "emitted"),
    [
        pytest.param("native", True, id="native"),
        pytest.param("prompt_augmentation", False, id="augmentation"),
    ],
)
async def test_prose_on_the_native_path_is_recorded_as_a_schema_not_honored(
    configured: str, emitted: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # observability §5.5.7: only the native path promises a constrained reply.
    events, token = _collect_events()
    try:
        with caplog.at_level(logging.WARNING), pytest.raises(StructuredOutputInvalid):
            await _complete(
                _provider([], [_text("Tycho, about 4.8 km deep.")], structured_output=configured),
                _SURVEY,
                response_schema=_SCHEMA,
            )
    finally:
        _reset_active_dispatch(token)

    records = [r for r in caplog.records if event_name_of(r) == STRUCTURED_OUTPUT_SCHEMA_NOT_HONORED]
    assert bool(records) is emitted
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.structured_output_path == configured
