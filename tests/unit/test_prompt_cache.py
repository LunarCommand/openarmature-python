"""Prompt-cache request settings: the types, their validation before a call
sends anything, the OpenAI and Anthropic mapping cases the conformance
fixtures leave out, and what the typed events say about them."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from collections.abc import Awaitable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from openarmature.graph.events import LlmCompletionEvent, LlmFailedEvent, LlmRetryAttemptEvent
from openarmature.graph.middleware import deterministic_backoff
from openarmature.graph.observer import ObserverEvent
from openarmature.llm import (
    AnthropicProvider,
    AssistantMessage,
    CacheBreakpoint,
    ImageBlock,
    ImageSourceURL,
    LlmRetryConfig,
    Message,
    OpenAIProvider,
    PromptCache,
    ProviderInvalidRequest,
    RuntimeConfig,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    Tool,
    ToolCall,
    ToolMessage,
    UserMessage,
    cache_breakpoint_locators,
    validate_message_list,
    validate_prompt_cache,
    validate_tools,
)
from openarmature.llm.providers.openai import _message_to_wire
from openarmature.observability.correlation import _reset_active_dispatch, _set_active_dispatch
from openarmature.prompts import FilesystemPromptBackend, SamplingConfig
from openarmature.prompts.hashing import compute_rendered_hash

_IMAGE = ImageSourceURL(url="https://example.invalid/crater.png")
_MALFORMED = CacheBreakpoint.model_validate({"ttl": "medium"})
_CALL = ToolCall(id="call_1", name="lookup", arguments={"crater": "Tycho"})


def _ok_body() -> dict[str, Any]:
    return {
        "id": "cc-1",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _capturing(bodies: list[dict[str, Any]], *, fail_first: bool = False) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        if fail_first and len(bodies) == 1:
            return httpx.Response(503, json={"error": {"message": "down"}})
        return httpx.Response(200, json=_ok_body())

    return httpx.MockTransport(handler)


def _provider(transport: httpx.MockTransport, *, fallback: bool = False) -> OpenAIProvider:
    return OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=transport,
        force_prompt_augmentation_fallback=fallback,
    )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model",
    [
        SystemMessage(content="You study the Moon."),
        UserMessage(content=[TextBlock(text="Which crater?"), ImageBlock(source=_IMAGE)]),
        AssistantMessage(content="Tycho.", tool_calls=[_CALL]),
        ToolMessage(content="85 km", tool_call_id="call_1"),
        Tool(name="lookup", description="Look up a crater.", parameters={"type": "object"}),
    ],
    ids=["system", "user-blocks", "assistant", "tool-message", "tool"],
)
def test_an_unmarked_model_dumps_without_the_marker_key(model: BaseModel) -> None:
    assert "cache_breakpoint" not in json.dumps(model.model_dump(mode="json"))


def test_a_marked_model_dumps_its_markers() -> None:
    msg = UserMessage(
        content=[TextBlock(text="Which crater?", cache_breakpoint=CacheBreakpoint(ttl="long"))],
        cache_breakpoint=CacheBreakpoint(),
    )
    assert msg.model_dump(mode="json") == {
        "role": "user",
        "content": [{"type": "text", "text": "Which crater?", "cache_breakpoint": {"ttl": "long"}}],
        "cache_breakpoint": {"ttl": None},
    }


# The hash of messages that carry no marker is the hash of their dump without
# the key, so adding the field changed no existing prompt's rendered_hash. A
# serializer that kept `cache_breakpoint: null` fails this.
def test_rendered_hash_of_unmarked_messages_is_unchanged_by_the_marker_field() -> None:
    messages: list[Message] = [
        SystemMessage(content="You study the Moon."),
        UserMessage(content=[TextBlock(text="Which crater?")]),
    ]
    canonical = json.dumps(
        [
            {"content": "You study the Moon.", "role": "system"},
            {"content": [{"text": "Which crater?", "type": "text"}], "role": "user"},
        ],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    assert compute_rendered_hash(messages) == "sha256:" + hashlib.sha256(canonical.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Construction and validation
# ---------------------------------------------------------------------------


def test_a_malformed_value_is_held_until_the_call() -> None:
    assert CacheBreakpoint.model_validate({"ttl": "medium"}).ttl == "medium"
    held = PromptCache.model_validate({"automatic": "true", "ttl": "medium"})
    assert (held.automatic, held.ttl) == ("true", "medium")
    config = RuntimeConfig.model_validate({"prompt_cache": {"automatic": "true"}})
    assert config.prompt_cache is not None and config.prompt_cache.automatic == "true"


@pytest.mark.parametrize(
    ("model", "raw"),
    [
        (CacheBreakpoint, {"ttl": "short", "scope": "global"}),
        (PromptCache, {"retention": "24h"}),
    ],
    ids=["marker", "prompt-cache"],
)
def test_an_unknown_subkey_is_refused_at_construction(model: type[BaseModel], raw: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(raw)


@pytest.mark.parametrize(
    "raw",
    [
        {"ttl": "medium"},
        {"ttl": "SHORT"},
        # Unhashable values: a set lookup on these raises TypeError, not the
        # request error, so they pin the non-string guard.
        {"ttl": ["short"]},
        {"ttl": {"class": "long"}},
        {"automatic": "true"},
        {"automatic": 1},
        {"automatic": 0},
    ],
    ids=[
        "ttl-medium",
        "ttl-uppercase",
        "ttl-list",
        "ttl-dict",
        "automatic-string",
        "automatic-one",
        "automatic-zero",
    ],
)
def test_validate_prompt_cache_rejects_a_malformed_subfield(raw: dict[str, Any]) -> None:
    with pytest.raises(ProviderInvalidRequest, match="prompt_cache"):
        validate_prompt_cache(RuntimeConfig(prompt_cache=PromptCache.model_validate(raw)))


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"automatic": None, "ttl": None},
        {"ttl": "short"},
        {"automatic": False, "ttl": "long"},
        {"automatic": True},
    ],
    ids=["empty", "nulls", "short", "explicit-long", "automatic"],
)
def test_validate_prompt_cache_accepts_a_well_formed_value(raw: dict[str, Any]) -> None:
    validate_prompt_cache(RuntimeConfig(prompt_cache=PromptCache.model_validate(raw)))


def test_validate_prompt_cache_accepts_no_setting() -> None:
    validate_prompt_cache(None)
    validate_prompt_cache(RuntimeConfig())


@pytest.mark.parametrize(
    "messages",
    [
        [SystemMessage(content="s", cache_breakpoint=_MALFORMED), UserMessage(content="u")],
        [UserMessage(content="u", cache_breakpoint=_MALFORMED)],
        [UserMessage(content=[TextBlock(text="t", cache_breakpoint=_MALFORMED)])],
        [UserMessage(content=[ImageBlock(source=_IMAGE, cache_breakpoint=_MALFORMED)])],
        [
            UserMessage(content="u"),
            AssistantMessage(content=[TextBlock(text="a", cache_breakpoint=_MALFORMED)]),
            UserMessage(content="v"),
        ],
        # A marker on a block the OpenAI mapping drops still makes the call
        # malformed: validation reads every marker, not only the ones sent.
        [
            UserMessage(content="u"),
            AssistantMessage(
                content=[
                    TextBlock(text="", signature="sig", cache_breakpoint=_MALFORMED),
                    TextBlock(text="a"),
                ]
            ),
            UserMessage(content="v"),
        ],
        [
            UserMessage(content="u"),
            AssistantMessage(content="", tool_calls=[_CALL]),
            ToolMessage(content="85 km", tool_call_id="call_1", cache_breakpoint=_MALFORMED),
        ],
    ],
    ids=[
        "system",
        "user",
        "text-block",
        "image-block",
        "assistant-block",
        "dropped-block",
        "tool-message",
    ],
)
def test_a_malformed_marker_is_rejected(messages: list[Message]) -> None:
    with pytest.raises(ProviderInvalidRequest, match="cache_breakpoint"):
        validate_message_list(messages)


# Unhashable values: a set lookup on these raises TypeError, not the request
# error, so they pin the non-string guard.
@pytest.mark.parametrize("ttl", [["short"], {}], ids=["list", "dict"])
def test_an_unhashable_marker_ttl_is_rejected(ttl: object) -> None:
    marker = CacheBreakpoint.model_validate({"ttl": ttl})
    with pytest.raises(ProviderInvalidRequest, match="cache_breakpoint"):
        validate_message_list([UserMessage(content="u", cache_breakpoint=marker)])


def test_a_malformed_tool_marker_is_rejected() -> None:
    tool = Tool(name="lookup", description="d", parameters={"type": "object"}, cache_breakpoint=_MALFORMED)
    with pytest.raises(ProviderInvalidRequest, match=r"tools\[0\]\.cache_breakpoint"):
        validate_tools([tool])


def test_a_null_marker_ttl_is_valid() -> None:
    marker = CacheBreakpoint.model_validate({"ttl": None})
    validate_message_list([UserMessage(content="u", cache_breakpoint=marker)])


# ---------------------------------------------------------------------------
# complete() and per-attempt overrides
# ---------------------------------------------------------------------------


async def test_a_malformed_override_is_rejected_before_any_request() -> None:
    bodies: list[dict[str, Any]] = []
    provider = _provider(_capturing(bodies))
    override = RuntimeConfig(prompt_cache=PromptCache.model_validate({"ttl": "medium"}))
    try:
        with pytest.raises(ProviderInvalidRequest, match="prompt_cache.ttl"):
            await provider.complete(
                [UserMessage(content="Which crater?")],
                retry=LlmRetryConfig(
                    max_attempts=2, backoff=deterministic_backoff(0), per_attempt_override=[override]
                ),
            )
    finally:
        await provider.aclose()
    assert bodies == []


# Kills a merge that dumps the override: the dump leaves prompt_cache a plain dict
# on the retry's config. The override replaces the base's record whole.
async def test_an_override_prompt_cache_reaches_the_retry_request() -> None:
    bodies: list[dict[str, Any]] = []
    provider = _provider(_capturing(bodies, fail_first=True))
    try:
        await provider.complete(
            [UserMessage(content="Which crater?")],
            config=RuntimeConfig(prompt_cache=PromptCache(ttl="short")),
            retry=LlmRetryConfig(
                max_attempts=2,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(prompt_cache=PromptCache(automatic=False))],
            ),
        )
    finally:
        await provider.aclose()
    assert [body.get("prompt_cache_options") for body in bodies] == [{"ttl": "30m"}, {"mode": "explicit"}]


# ---------------------------------------------------------------------------
# OpenAI mapping cases the fixtures leave out
# ---------------------------------------------------------------------------


def test_a_marked_assistant_string_with_tool_calls_sends_one_part() -> None:
    wire = _message_to_wire(
        AssistantMessage(content="Checking.", tool_calls=[_CALL], cache_breakpoint=CacheBreakpoint()),
        call_ttl="short",
    )
    assert wire["content"] == [
        {"type": "text", "text": "Checking.", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}}
    ]
    assert [call["id"] for call in wire["tool_calls"]] == ["call_1"]


def test_a_marked_tool_message_with_empty_content_keeps_the_string() -> None:
    wire = _message_to_wire(
        ToolMessage(content="", tool_call_id="call_1", cache_breakpoint=CacheBreakpoint())
    )
    assert wire == {"role": "tool", "content": "", "tool_call_id": "call_1"}


# With no marked system message, the augmentation fallback extends the first
# system message as before. A marker on another role does not move it.
async def test_the_fallback_directive_without_a_marked_system_message_extends_it() -> None:
    bodies: list[dict[str, Any]] = []

    def _answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        body = _ok_body()
        body["choices"][0]["message"]["content"] = '{"crater": "Tycho"}'
        return httpx.Response(200, json=body)

    provider = _provider(httpx.MockTransport(_answer), fallback=True)
    schema = {"type": "object", "properties": {"crater": {"type": "string"}}, "required": ["crater"]}
    try:
        await provider.complete(
            [
                SystemMessage(content="You study the Moon."),
                UserMessage(content="Name a crater.", cache_breakpoint=CacheBreakpoint()),
            ],
            response_schema=schema,
        )
    finally:
        await provider.aclose()
    messages = bodies[0]["messages"]
    assert len(messages) == 2
    assert messages[0]["content"].startswith("You study the Moon.\n\n")
    assert "JSON Schema" in messages[0]["content"]


# Fixture 118 marks one system message per case, so it cannot tell "after the
# last marked" from "after the first marked". Two marked messages can.
async def test_the_fallback_directive_follows_the_last_marked_system_message() -> None:
    bodies: list[dict[str, Any]] = []

    def _answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        body = _ok_body()
        body["choices"][0]["message"]["content"] = '{"crater": "Tycho"}'
        return httpx.Response(200, json=body)

    provider = _provider(httpx.MockTransport(_answer), fallback=True)
    schema = {"type": "object", "properties": {"crater": {"type": "string"}}, "required": ["crater"]}
    try:
        await provider.complete(
            [
                SystemMessage(content="You study the Moon.", cache_breakpoint=CacheBreakpoint()),
                SystemMessage(content="Answer in one word.", cache_breakpoint=CacheBreakpoint()),
                SystemMessage(content="Prefer near-side craters."),
                UserMessage(content="Name a crater."),
            ],
            response_schema=schema,
        )
    finally:
        await provider.aclose()
    messages = bodies[0]["messages"]
    assert [m["role"] for m in messages] == ["system", "system", "system", "system", "user"]
    assert isinstance(messages[2]["content"], str) and "JSON Schema" in messages[2]["content"]
    assert messages[1]["content"] == [
        {"type": "text", "text": "Answer in one word.", "prompt_cache_breakpoint": {"mode": "explicit"}}
    ]
    assert messages[3] == {"role": "system", "content": "Prefer near-side craters."}


# ---------------------------------------------------------------------------
# Anthropic mapping cases the fixtures leave out
# ---------------------------------------------------------------------------

_CRATER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"crater": {"type": "string"}},
    "required": ["crater"],
}


# A reply of None answers with a 529. A caller expecting an error passes `bodies`
# to see what was sent before it.
async def _anthropic_bodies(
    messages: Sequence[Message],
    *,
    replies: Sequence[str | None] = ("ok",),
    augment: bool = False,
    cache: PromptCache | None = None,
    bodies: list[dict[str, Any]] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = [] if bodies is None else bodies
    queue = list(replies)

    def _answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        text = queue.pop(0)
        if text is None:
            return httpx.Response(529, json={"error": {"type": "overloaded_error", "message": "busy"}})
        return httpx.Response(
            200,
            json={
                "type": "message",
                "id": "msg_1",
                "model": "claude-test",
                "role": "assistant",
                "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        )

    provider = AnthropicProvider(
        model="claude-test",
        api_key=SecretStr("test-key"),
        base_url="http://test",
        transport=httpx.MockTransport(_answer),
        structured_output="prompt_augmentation" if augment else "native",
    )
    try:
        await provider.complete(messages, config=RuntimeConfig(max_tokens=64, prompt_cache=cache), **kwargs)
    finally:
        await provider.aclose()
    return sent


# The fixtures set the call's ttl beside markers on tools, system messages and user
# messages only, and mark a string-content assistant message only with tool calls.
async def test_anthropic_assistant_and_tool_message_markers_take_the_calls_ttl() -> None:
    [body] = await _anthropic_bodies(
        [
            UserMessage(content="How wide is Tycho?"),
            AssistantMessage(content="Let me check.", cache_breakpoint=CacheBreakpoint()),
            UserMessage(content="Go on."),
            AssistantMessage(content="", tool_calls=[_CALL], cache_breakpoint=CacheBreakpoint()),
            ToolMessage(content="85 km", tool_call_id="call_1", cache_breakpoint=CacheBreakpoint()),
        ],
        cache=PromptCache(ttl="long"),
    )
    long = {"type": "ephemeral", "ttl": "1h"}
    _, string_turn, _, tool_turn, results = body["messages"]
    assert string_turn["content"] == [{"type": "text", "text": "Let me check.", "cache_control": long}]
    assert [entry["cache_control"] for entry in tool_turn["content"]] == [long]
    assert [entry["cache_control"] for entry in results["content"]] == [long]


# An earlier block keeps its own marker while the message's goes to the last
# entry. The fixtures mark an assistant message's blocks only where the block drops.
async def test_an_anthropic_assistant_block_keeps_its_own_marker() -> None:
    [body] = await _anthropic_bodies(
        [
            UserMessage(content="How wide is Tycho?"),
            AssistantMessage(
                content=[
                    TextBlock(text="Checking.", cache_breakpoint=CacheBreakpoint(ttl="long")),
                    TextBlock(text="One moment."),
                ],
                tool_calls=[_CALL],
                cache_breakpoint=CacheBreakpoint(ttl="short"),
            ),
            ToolMessage(content="85 km", tool_call_id="call_1"),
        ]
    )
    assert [entry.get("cache_control") for entry in body["messages"][1]["content"]] == [
        {"type": "ephemeral", "ttl": "1h"},
        None,
        {"type": "ephemeral", "ttl": "5m"},
    ]


async def test_an_anthropic_image_block_keeps_its_own_marker() -> None:
    [body] = await _anthropic_bodies(
        [
            UserMessage(
                content=[
                    ImageBlock(source=_IMAGE, cache_breakpoint=CacheBreakpoint()),
                    TextBlock(text="Which crater is this?"),
                ]
            )
        ]
    )
    assert body["messages"][0]["content"] == [
        {
            "type": "image",
            "source": {"type": "url", "url": "https://example.invalid/crater.png"},
            "cache_control": {"type": "ephemeral"},
        },
        {"type": "text", "text": "Which crater is this?"},
    ]


# Fixture 110 counts tool, system and user entries. Tool results are the other
# place a marker lands, inside the one user message a run of them collapses into.
async def test_anthropic_tool_result_breakpoints_count_toward_the_limit() -> None:
    calls = [ToolCall(id=f"call_{n}", name="lookup", arguments={}) for n in range(5)]
    with pytest.raises(ProviderInvalidRequest, match="5 cache breakpoints; Anthropic accepts at most 4"):
        await _anthropic_bodies(
            [
                UserMessage(content="How wide are these craters?"),
                AssistantMessage(content="", tool_calls=calls),
                *(
                    ToolMessage(content="85 km", tool_call_id=c.id, cache_breakpoint=CacheBreakpoint())
                    for c in calls
                ),
            ]
        )


# The limit is checked on each attempt's own request. A check made once, against the
# base config, would let the retry send five.
async def test_an_override_that_takes_a_retry_over_the_anthropic_limit_is_rejected() -> None:
    bodies: list[dict[str, Any]] = []
    marked: list[Message] = [
        SystemMessage(content=f"Lunar survey, part {n}.", cache_breakpoint=CacheBreakpoint())
        for n in range(4)
    ]
    with pytest.raises(ProviderInvalidRequest, match="4 cache breakpoints and automatic caching"):
        await _anthropic_bodies(
            [*marked, UserMessage(content="Name a crater.")],
            replies=[None, "ok"],
            bodies=bodies,
            retry=LlmRetryConfig(
                max_attempts=2,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(prompt_cache=PromptCache(automatic=True))],
            ),
        )
    assert len(bodies) == 1


# The fixtures leave the directive's text open and send one attempt. The block
# brings its own separator, and a reask's longer message list leaves `system` as
# the first attempt sent it, so the marked prefix still matches.
async def test_the_anthropic_fallback_directive_stays_a_block_of_its_own_across_a_reask() -> None:
    messages: list[Message] = [
        SystemMessage(content="You study the Moon.", cache_breakpoint=CacheBreakpoint()),
        SystemMessage(content="Answer in one word."),
        UserMessage(content="Name a crater."),
    ]
    first, second = await _anthropic_bodies(
        messages,
        replies=["Tycho", '{"crater": "Tycho"}'],
        augment=True,
        response_schema=_CRATER_SCHEMA,
        retry=LlmRetryConfig(
            max_attempts=2, backoff=deterministic_backoff(0), reask=lambda _e: "Answer as JSON."
        ),
    )
    *caller, directive = first["system"]
    assert caller == [
        {"type": "text", "text": "You study the Moon.\n\n", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Answer in one word."},
    ]
    assert set(directive) == {"type", "text"}
    assert directive["text"].startswith("\n\n")
    assert json.dumps(_CRATER_SCHEMA, sort_keys=True) in directive["text"]
    assert second["system"] == first["system"]
    assert [m["role"] for m in second["messages"]] == ["user", "assistant", "user"]
    assert len(messages) == 3


# The body builder places the directive last wherever the plan holds it, so only the
# event shows the plan's own order. The deque is a Sequence that cannot be sliced.
async def test_the_anthropic_fallback_event_lists_the_directive_where_it_was_sent() -> None:
    messages: deque[Message] = deque(
        [
            SystemMessage(content="You study the Moon.", cache_breakpoint=CacheBreakpoint()),
            SystemMessage(content="Answer in one word."),
            UserMessage(content="Name a crater."),
        ]
    )
    events: list[ObserverEvent] = []
    token = _set_active_dispatch(events.append)
    try:
        await _anthropic_bodies(
            messages, replies=['{"crater": "Tycho"}'], augment=True, response_schema=_CRATER_SCHEMA
        )
    finally:
        _reset_active_dispatch(token)
    [event] = [e for e in events if isinstance(e, LlmCompletionEvent)]
    first, second, directive, last = event.input_messages
    assert [m["content"] for m in (first, second, last)] == [
        "You study the Moon.",
        "Answer in one word.",
        "Name a crater.",
    ]
    assert directive["role"] == "system"
    assert "JSON Schema" in directive["content"]
    assert len(messages) == 3


async def test_the_anthropic_fallback_directive_without_a_marked_system_message_extends_the_string() -> None:
    [body] = await _anthropic_bodies(
        [
            SystemMessage(content="You study the Moon."),
            UserMessage(content="Name a crater.", cache_breakpoint=CacheBreakpoint()),
        ],
        replies=['{"crater": "Tycho"}'],
        augment=True,
        response_schema=_CRATER_SCHEMA,
    )
    assert isinstance(body["system"], str)
    assert body["system"].startswith("You study the Moon.\n\n")
    assert "JSON Schema" in body["system"]


# ---------------------------------------------------------------------------
# What the typed events report
# ---------------------------------------------------------------------------


async def _events_of(call: Awaitable[Any]) -> list[ObserverEvent]:
    events: list[ObserverEvent] = []
    token = _set_active_dispatch(events.append)
    try:
        await call
    except ProviderInvalidRequest:
        # Some calls are meant to be rejected; the failed event is what the test checks.
        pass
    finally:
        _reset_active_dispatch(token)
    return events


# Fixture 163 marks one tool and text blocks only. An unmarked thinking block
# still takes an index, and an image block and a tool message take a marker.
def test_locators_name_each_marked_element_in_the_order_it_ends() -> None:
    marker = CacheBreakpoint()
    schema: dict[str, Any] = {"type": "object"}
    tools = [
        Tool(name="survey", description="d", parameters=schema),
        Tool(name="lookup", description="d", parameters=schema, cache_breakpoint=marker),
    ]
    messages: list[Message] = [
        SystemMessage(content="You study the Moon."),
        UserMessage(
            content=[TextBlock(text="Which crater?"), ImageBlock(source=_IMAGE, cache_breakpoint=marker)]
        ),
        AssistantMessage(
            content=[
                ThinkingBlock(text="Rays.", signature="sig"),
                TextBlock(text="Checking.", cache_breakpoint=marker),
            ],
            tool_calls=[_CALL],
            cache_breakpoint=marker,
        ),
        ToolMessage(content="85 km", tool_call_id="call_1", cache_breakpoint=marker),
    ]
    in_messages = ["messages[1].content[1]", "messages[2].content[1]", "messages[2]", "messages[3]"]
    assert cache_breakpoint_locators(messages, tools) == ["tools[1]", *in_messages]
    assert cache_breakpoint_locators(messages) == in_messages


# Each attempt reports its own config, and the call's event the last attempt's.
async def test_each_attempts_event_reports_its_own_prompt_cache() -> None:
    events = await _events_of(
        _anthropic_bodies(
            [SystemMessage(content="s", cache_breakpoint=CacheBreakpoint()), UserMessage(content="u")],
            replies=[None, "ok"],
            cache=PromptCache(ttl="long"),
            retry=LlmRetryConfig(
                max_attempts=2,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(prompt_cache=PromptCache(automatic=False))],
            ),
        )
    )
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    [completion] = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert [e.prompt_cache for e in attempts] == [{"ttl": "long"}, {"automatic": False}]
    assert [e.cache_breakpoints for e in attempts] == [["messages[0]"], ["messages[0]"]]
    assert completion.prompt_cache == {"automatic": False}


# The directive's message shifts the user message's index, and a reask keeps both.
async def test_anthropic_locators_count_the_directives_message() -> None:
    events = await _events_of(
        _anthropic_bodies(
            [
                SystemMessage(content="You study the Moon.", cache_breakpoint=CacheBreakpoint()),
                UserMessage(content="Name a crater.", cache_breakpoint=CacheBreakpoint()),
            ],
            replies=["Tycho", '{"crater": "Tycho"}'],
            augment=True,
            response_schema=_CRATER_SCHEMA,
            retry=LlmRetryConfig(
                max_attempts=2, backoff=deterministic_backoff(0), reask=lambda _e: "Answer as JSON."
            ),
        )
    )
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [len(e.input_messages) for e in attempts] == [3, 5]
    assert [e.cache_breakpoints for e in attempts] == [["messages[0]", "messages[2]"]] * 2


# Fixture 163's pre-send case has a malformed ttl and no marker or tool.
async def test_a_rejected_calls_event_lists_its_markers_and_only_its_sound_settings() -> None:
    tool = Tool(name="lookup", description="d", parameters={"type": "object"}, cache_breakpoint=_MALFORMED)
    events = await _events_of(
        _anthropic_bodies(
            [UserMessage(content="u", cache_breakpoint=_MALFORMED)],
            tools=[tool],
            cache=PromptCache.model_validate({"automatic": "true", "ttl": "short"}),
        )
    )
    [event] = events
    assert isinstance(event, LlmFailedEvent)
    assert event.cache_breakpoints == ["tools[0]", "messages[0]"]
    assert event.prompt_cache == {"ttl": "short"}


def _holding(model: Any, name: str, value: Any) -> Any:
    # The models validate at construction, not on assignment.
    setattr(model, name, value)
    return model


# The event's fields are built before validation, so a wrongly shaped value must not
# raise there and hide the validation error and its event.
@pytest.mark.parametrize(
    ("messages", "kwargs"),
    [
        ([], {"tools": [{"name": "lookup"}]}),
        ([], {"tools": 5}),
        ([], {"config": _holding(RuntimeConfig(), "prompt_cache", {"ttl": "short"})}),
        ([UserMessage(content="u"), _holding(SystemMessage(content="s"), "content", None)], {}),
        ([SimpleNamespace(role="tool", content="85 km", tool_call_id="call_1")], {}),
    ],
    ids=["tools-entry", "tools-int", "prompt-cache-dict", "content-none", "message-like"],
)
async def test_a_wrongly_shaped_value_does_not_preempt_validation(
    messages: list[Any], kwargs: dict[str, Any]
) -> None:
    bodies: list[dict[str, Any]] = []
    events: list[ObserverEvent] = []
    provider = _provider(_capturing(bodies))
    token = _set_active_dispatch(events.append)
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(messages, **kwargs)
    finally:
        _reset_active_dispatch(token)
        await provider.aclose()
    assert bodies == []
    [event] = events
    assert isinstance(event, LlmFailedEvent)


# Validation would read a one-shot iterator to its end, and the call would go out
# with no tools.
@pytest.mark.parametrize("vendor", ["openai", "anthropic"])
async def test_a_tools_iterator_is_rejected_before_sending(vendor: str) -> None:
    bodies: list[dict[str, Any]] = []
    events: list[ObserverEvent] = []
    tool = Tool(name="lookup", description="d", parameters={"type": "object"})
    tools: Any = (t for t in [tool])
    provider: OpenAIProvider | AnthropicProvider = (
        _provider(_capturing(bodies))
        if vendor == "openai"
        else AnthropicProvider(
            model="claude-test", api_key=SecretStr("test-key"), transport=_capturing(bodies)
        )
    )
    token = _set_active_dispatch(events.append)
    try:
        with pytest.raises(ProviderInvalidRequest, match=r"tools: .*\(got generator\)"):
            await provider.complete(
                [UserMessage(content="u")], tools=tools, config=RuntimeConfig(max_tokens=64)
            )
    finally:
        _reset_active_dispatch(token)
        await provider.aclose()
    assert bodies == []
    [event] = events
    assert isinstance(event, LlmFailedEvent)
    assert list(tools) == [tool]


# A dict view is no Sequence, but it can be read again, so its tools are sent and the
# event has to list their markers.
async def test_a_marked_tool_in_a_dict_view_is_sent_and_reported() -> None:
    bodies: list[dict[str, Any]] = []
    events: list[ObserverEvent] = []
    tool = Tool(
        name="lookup", description="d", parameters={"type": "object"}, cache_breakpoint=CacheBreakpoint()
    )
    tools: Any = {"lookup": tool}.values()
    provider = _provider(_capturing(bodies))
    token = _set_active_dispatch(events.append)
    try:
        await provider.complete([UserMessage(content="u")], tools=tools)
    finally:
        _reset_active_dispatch(token)
        await provider.aclose()
    [body] = bodies
    assert [t["function"]["name"] for t in body["tools"]] == ["lookup"]
    [completion] = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert completion.cache_breakpoints == ["tools[0]"]


# A custom provider fills the field itself. Whatever it holds, the span and the
# Generation must still appear, carrying only the values that are settings.
@pytest.mark.parametrize(
    ("prompt_cache", "shown"),
    [
        (None, {}),
        ({"automatic": True, "ttl": None}, {"automatic": True}),
        ({"automatic": "yes", "ttl": "short"}, {"ttl": "short"}),
        ({"automatic": False, "ttl": "the caller's own words"}, {"automatic": False}),
        (PromptCache(ttl="long"), {}),
    ],
    ids=["none", "null-ttl", "malformed-automatic", "malformed-ttl", "not-a-mapping"],
)
async def test_observers_render_only_sound_cache_settings(prompt_cache: Any, shown: dict[str, Any]) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: PLC0415

    from openarmature.graph import END, GraphBuilder, State  # noqa: PLC0415
    from openarmature.observability.correlation import current_dispatch  # noqa: PLC0415
    from openarmature.observability.langfuse import InMemoryLangfuseClient, LangfuseObserver  # noqa: PLC0415
    from openarmature.observability.otel import OTelObserver  # noqa: PLC0415

    class Survey(State):
        crater: str = ""

    async def ask(_state: Any) -> dict[str, str]:
        dispatch = current_dispatch()
        assert dispatch is not None
        request: dict[str, Any] = {
            "invocation_id": "run",
            "correlation_id": None,
            "node_name": "ask",
            "namespace": ("ask",),
            "attempt_index": 0,
            "fan_out_index": None,
            "branch_name": None,
            "provider": "custom",
            "model": "m",
            "latency_ms": 1.0,
            "input_messages": [],
            "request_params": {},
            "request_extras": {},
            "prompt_cache": prompt_cache,
            "active_prompt": None,
            "active_prompt_group": None,
            "call_id": "call",
        }
        dispatch(LlmRetryAttemptEvent(**request, llm_attempt_index=0))
        dispatch(
            LlmCompletionEvent(
                **request,
                response_id=None,
                response_model=None,
                usage=None,
                finish_reason="stop",
                output_content="Tycho",
            )
        )
        return {"crater": "Tycho"}

    graph = GraphBuilder(Survey).add_node("ask", ask).add_edge("ask", END).set_entry("ask").compile()
    exporter = InMemorySpanExporter()
    otel = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    client = InMemoryLangfuseClient()
    graph.attach_observer(otel)
    graph.attach_observer(LangfuseObserver(client=client))
    await graph.invoke(Survey())
    await graph.drain()
    otel.shutdown()

    [span] = [s for s in exporter.get_finished_spans() if s.name == "openarmature.llm.complete"]
    prefix = "openarmature.llm.request.prompt_cache."
    on_span = {k.removeprefix(prefix): v for k, v in (span.attributes or {}).items() if k.startswith(prefix)}
    assert on_span == shown
    [trace] = client.traces.values()
    [generation] = [o for o in trace.observations if o.type == "generation"]
    assert generation.model_parameters == {f"prompt_cache_{name}": value for name, value in shown.items()}


# ---------------------------------------------------------------------------
# SamplingConfig
# ---------------------------------------------------------------------------


def test_sampling_config_refuses_prompt_cache() -> None:
    with pytest.raises(ValidationError, match="prompt_cache"):
        SamplingConfig(prompt_cache=PromptCache(ttl="short"))
    assert SamplingConfig(temperature=0.2).prompt_cache is None


async def test_a_sidecar_prompt_cache_key_is_ignored_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "production").mkdir()
    (tmp_path / "production" / "summarize.j2").write_text("S: {{ text }}", encoding="utf-8")
    (tmp_path / "production" / "summarize.config.json").write_text(
        '{"temperature": 0.0, "prompt_cache": {"ttl": "short"}}', encoding="utf-8"
    )
    backend = FilesystemPromptBackend(tmp_path, sampling_source="per-prompt-sidecar")
    with caplog.at_level(logging.WARNING):
        prompt = await backend.fetch("summarize", "production")
    assert prompt.sampling is not None
    assert prompt.sampling.temperature == 0.0
    assert prompt.sampling.prompt_cache is None
    assert any("prompt_cache" in r.getMessage() for r in caplog.records)
