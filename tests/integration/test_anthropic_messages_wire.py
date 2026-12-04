"""Integration tests for the Anthropic Messages mapping against the live API.

Gated by the ``ANTHROPIC_API_KEY`` env var: the tests run only when it is set.
Skipped in CI and local runs that don't have it in scope; runs end-to-end
against the live ``/v1/messages`` endpoint when invoked with the key set.

``base_url`` is read from ``ANTHROPIC_BASE_URL`` (default
``https://api.anthropic.com``, origin only), and the bound model from
``ANTHROPIC_MODEL`` (default ``claude-haiku-5-5``). Current models think
adaptively and reject sampling parameters, so no call sets ``temperature``.

The thinking and tool tests send a reply back as the next turn's history.
Anthropic checks each thinking block's signature on the way back in, so a
mapping that altered a block or its order fails there rather than here.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, SecretStr

from openarmature.graph import END, GraphBuilder, LlmCompletionEvent, State
from openarmature.llm import (
    AnthropicProvider,
    Message,
    ProviderAuthentication,
    ProviderInvalidModel,
    Response,
    RuntimeConfig,
    StructuredOutputInvalid,
    TextBlock,
    ThinkingBlock,
    Tool,
    ToolMessage,
    UserMessage,
)

_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-5-5")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _API_KEY, reason="Requires ANTHROPIC_API_KEY (live Anthropic key)"),
]

_CRATER_SCHEMA = {
    "type": "object",
    "properties": {"crater": {"type": "string"}, "diameter_km": {"type": "number"}},
    "required": ["crater", "diameter_km"],
    "additionalProperties": False,
}
_CRATER_QUESTION = UserMessage(content="Name one large crater on the Moon and its diameter in km.")

_LUNAR_FACT = Tool(
    name="lunar_fact",
    description="Look up a physical fact about the Moon by name, such as 'mean radius'.",
    parameters={
        "type": "object",
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    },
)


def _provider(
    *, model: str = _MODEL, api_key: str | None = _API_KEY, structured_output: Any = "native"
) -> AnthropicProvider:
    return AnthropicProvider(
        model=model,
        api_key=SecretStr(api_key or ""),
        base_url=_BASE_URL,
        structured_output=structured_output,
    )


async def _complete(messages: list[Message], *, structured_output: Any = "native", **kwargs: Any) -> Response:
    provider = _provider(structured_output=structured_output)
    try:
        return await provider.complete(messages, **kwargs)
    finally:
        await provider.aclose()


def _text(response: Response) -> str:
    content = response.message.content
    if isinstance(content, str):
        return content
    return "".join(block.text for block in content if isinstance(block, TextBlock))


class _CallState(State):
    done: bool = False


async def test_ready_accepts_the_bound_model() -> None:
    provider = _provider()
    try:
        await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_rejects_an_unknown_model() -> None:
    provider = _provider(model="claude-no-such-model")
    try:
        with pytest.raises(ProviderInvalidModel):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_a_rejected_key_is_an_authentication_error() -> None:
    provider = _provider(api_key="sk-ant-not-a-real-key")
    try:
        with pytest.raises(ProviderAuthentication):
            await provider.complete([UserMessage(content="hi")], config=RuntimeConfig(max_tokens=16))
    finally:
        await provider.aclose()


async def test_a_plain_call_returns_blocks_and_a_derived_total() -> None:
    """The reply is a block list, its total is the sum of the two counts the
    API reports, and the completion event names the provider."""
    provider = _provider()
    outcome: dict[str, Response] = {}

    async def call(_s: _CallState) -> Mapping[str, Any]:
        outcome["response"] = await provider.complete(
            [UserMessage(content="Who was the first person to walk on the Moon? One sentence.")],
            config=RuntimeConfig(max_tokens=1024),
        )
        return {"done": True}

    events: list[Any] = []

    async def collect(event: Any) -> None:
        events.append(event)

    graph = GraphBuilder(_CallState).add_node("call", call).add_edge("call", END).set_entry("call").compile()
    try:
        await graph.invoke(_CallState(), observers=[collect])
    finally:
        await graph.drain()
        await provider.aclose()

    response = outcome["response"]
    assert isinstance(response.message.content, list)
    assert "armstrong" in _text(response).lower()
    assert response.finish_reason == "stop"
    usage = response.usage
    assert usage.prompt_tokens is not None and usage.completion_tokens is not None
    assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
    [completion] = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert completion.provider == "anthropic"
    assert completion.output_content == _text(response)


async def test_thinking_blocks_go_back_unchanged_on_the_next_turn() -> None:
    """A reply's thinking blocks, empty with only a signature by default, are
    accepted when sent back as history."""
    config = RuntimeConfig(max_tokens=4000, extras={"output_config": {"effort": "high"}})
    question = UserMessage(
        content=(
            "A lander hovers 30 m above the lunar surface and cuts its engine. With lunar "
            "gravity at 1.62 m/s^2, how fast is it moving at touchdown? Show the number only."
        )
    )
    first = await _complete([question], config=config)
    thinking = [b for b in first.message.content if isinstance(b, ThinkingBlock)]
    # Without a thinking block the follow-up below would check nothing.
    assert thinking, f"the reply carried no thinking block: {first.message.content!r}"
    assert all(b.signature for b in thinking)

    follow_up = await _complete(
        [question, first.message, UserMessage(content="And from 60 m?")],
        config=config,
    )
    assert follow_up.finish_reason == "stop"
    assert _text(follow_up)


async def test_a_tool_round_trip_keeps_the_assistant_turn() -> None:
    """The model calls a tool, and the reply goes back unchanged, thinking
    included, beside the tool's result."""
    question = UserMessage(
        content="Use the lunar_fact tool to look up the Moon's mean radius, then state it."
    )
    config = RuntimeConfig(max_tokens=4000)
    first = await _complete([question], tools=[_LUNAR_FACT], tool_choice="auto", config=config)
    assert first.finish_reason == "tool_calls", f"expected a tool call, got {first.finish_reason}"
    [call] = first.message.tool_calls or []
    assert call.name == "lunar_fact"

    second = await _complete(
        [question, first.message, ToolMessage(content="1737.4 km", tool_call_id=call.id)],
        tools=[_LUNAR_FACT],
        config=config,
    )
    assert second.finish_reason == "stop"
    assert "1737" in _text(second).replace(",", "")


async def test_a_small_max_tokens_cuts_the_reply_short() -> None:
    response = await _complete(
        [UserMessage(content="Describe the Moon's formation in detail.")],
        config=RuntimeConfig(max_tokens=16),
    )
    assert response.finish_reason == "length"


@pytest.mark.parametrize("path", ["native", "tool_coercion", "prompt_augmentation"])
async def test_each_structured_output_path_returns_a_validated_reply(path: str) -> None:
    response = await _complete(
        [_CRATER_QUESTION],
        structured_output=path,
        config=RuntimeConfig(max_tokens=1024),
        response_schema=_CRATER_SCHEMA,
    )
    assert response.finish_reason == "stop"
    assert isinstance(response.parsed, dict)
    assert set(response.parsed) == {"crater", "diameter_km"}


class _Crater(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    diameter_km: float


async def test_a_pydantic_model_that_forbids_extra_keys_is_accepted_natively() -> None:
    """The model form the Anthropic page shows. Anthropic rejects an object
    schema that does not set additionalProperties to false."""
    response = await _complete(
        [_CRATER_QUESTION], config=RuntimeConfig(max_tokens=1024), response_schema=_Crater
    )
    assert isinstance(response.parsed, _Crater)


async def test_a_cut_off_coerced_reply_is_surfaced_not_validated() -> None:
    """A forced tool call cut off at max_tokens comes back with an empty input,
    which a schema with no required properties would accept."""
    lenient = {**_CRATER_SCHEMA, "required": []}
    with pytest.raises(StructuredOutputInvalid) as info:
        await _complete(
            [UserMessage(content="Write a detailed history of lunar exploration.")],
            structured_output="tool_coercion",
            config=RuntimeConfig(max_tokens=16),
            response_schema=lenient,
        )
    assert info.value.finish_reason == "length"


async def test_an_extras_effort_rides_beside_the_native_format() -> None:
    """The API accepts the output_config the provider builds once an extras
    effort is merged into it."""
    response = await _complete(
        [_CRATER_QUESTION],
        config=RuntimeConfig(max_tokens=1024, extras={"output_config": {"effort": "low"}}),
        response_schema=_CRATER_SCHEMA,
    )
    assert isinstance(response.parsed, dict)


async def test_a_coerced_reply_goes_back_as_history() -> None:
    """A coerced reply carries its answer as text rather than as a tool call,
    so it can be sent back without a tool result."""
    first = await _complete(
        [_CRATER_QUESTION],
        structured_output="tool_coercion",
        config=RuntimeConfig(max_tokens=1024),
        response_schema=_CRATER_SCHEMA,
    )
    assert first.message.tool_calls is None
    follow_up = await _complete(
        [_CRATER_QUESTION, first.message, UserMessage(content="Is it on the near side? Answer yes or no.")],
        config=RuntimeConfig(max_tokens=1024),
    )
    assert follow_up.finish_reason == "stop"
    assert _text(follow_up)
