"""Integration tests for the Gemini mapping against the live API.

Gated by the ``GEMINI_API_KEY`` env var: the tests run only when it is set.
Skipped in CI and local runs that don't have it in scope; runs end-to-end
against the live ``generateContent`` endpoint when invoked with the key set.

``base_url`` is read from ``GEMINI_BASE_URL`` (default
``https://generativelanguage.googleapis.com``, origin only), and the bound
model from ``GEMINI_MODEL`` (default ``gemini-3.5-flash``). The model must be
one that attaches thought signatures to its function calls.

The thinking and tool tests send a reply back as the next turn's history.
Gemini checks the thought signatures on the current turn's function calls,
so a mapping that dropped or moved one fails there rather than here.
"""

from __future__ import annotations

import base64
import os
import struct
import zlib
from collections.abc import Mapping
from typing import Any

import pytest
from pydantic import SecretStr

from openarmature.graph import END, GraphBuilder, LlmCompletionEvent, State
from openarmature.llm import (
    CacheBreakpoint,
    GeminiProvider,
    ImageBlock,
    ImageSourceInline,
    ImageSourceURL,
    Message,
    PromptCache,
    ProviderInvalidModel,
    ProviderInvalidRequest,
    ProviderUnsupportedContentBlock,
    Response,
    RuntimeConfig,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    Tool,
    ToolMessage,
    UserMessage,
)

_API_KEY = os.environ.get("GEMINI_API_KEY")
_BASE_URL = os.environ.get("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com")
_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _API_KEY, reason="Requires GEMINI_API_KEY (live Gemini key)"),
]

# llm-provider §8.3.1 sends a tool's schema as `parameters`, which takes Gemini's
# OpenAPI schema subset: a keyword outside it, such as additionalProperties, gets
# a 400. So this schema stays inside the subset.
_LUNAR_FACT = Tool(
    name="lunar_fact",
    description="Look up a physical fact about the Moon by name, such as 'mean radius'.",
    parameters={
        "type": "object",
        "properties": {"fact": {"type": "string"}},
        "required": ["fact"],
    },
)


def _provider(*, model: str = _MODEL, api_key: str | None = _API_KEY) -> GeminiProvider:
    return GeminiProvider(model=model, api_key=SecretStr(api_key or ""), base_url=_BASE_URL)


async def _complete(messages: list[Message], **kwargs: Any) -> Response:
    provider = _provider()
    try:
        return await provider.complete(messages, **kwargs)
    finally:
        await provider.aclose()


def _text(response: Response) -> str:
    content = response.message.content
    if isinstance(content, str):
        return content
    return "".join(block.text for block in content if isinstance(block, TextBlock))


def _solid_png(rgb: tuple[int, int, int], size: int = 16) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    row = b"\x00" + bytes(rgb) * size
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(row * size))
    return base64.b64encode(png + chunk(b"IEND", b"")).decode()


class _CallState(State):
    done: bool = False


async def test_ready_accepts_the_bound_model() -> None:
    provider = _provider()
    try:
        await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_rejects_an_unknown_model() -> None:
    provider = _provider(model="gemini-no-such-model")
    try:
        with pytest.raises(ProviderInvalidModel):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_a_rejected_key_is_an_invalid_request() -> None:
    # Gemini answers a bad key with HTTP 400 INVALID_ARGUMENT, which
    # llm-provider §8.3.3 maps to provider_invalid_request.
    provider = _provider(api_key="not-a-real-key")
    try:
        with pytest.raises(ProviderInvalidRequest, match="API key"):
            await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()


async def test_a_plain_call_returns_blocks_and_the_reported_counts() -> None:
    """The reply is a block list that follows the system instruction, its
    usage carries the three counts Gemini reports, and the completion event
    names the provider."""
    provider = _provider()
    outcome: dict[str, Response] = {}

    async def call(_s: _CallState) -> Mapping[str, Any]:
        outcome["response"] = await provider.complete(
            [
                SystemMessage(content="Answer in one sentence."),
                UserMessage(content="Who was the first person to walk on the Moon?"),
            ],
            config=RuntimeConfig(max_tokens=2048),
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
    assert usage.prompt_tokens and usage.completion_tokens and usage.total_tokens
    assert response.response_id and response.response_model
    [completion] = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert completion.provider == "gcp.gemini"
    assert completion.output_content == _text(response)


async def test_a_tool_round_trip_returns_the_call_with_its_signature() -> None:
    """The model calls a tool with a thought signature, and the reply goes
    back with the tool's result. Gemini rejects the second call if the
    signature is missing from the function call it sent."""
    question = UserMessage(
        content="Use the lunar_fact tool to look up the Moon's mean radius, then state it."
    )
    first = await _complete([question], tools=[_LUNAR_FACT], tool_choice="auto")
    assert first.finish_reason == "tool_calls", f"expected a tool call, got {first.finish_reason}"
    [call] = first.message.tool_calls or []
    assert call.name == "lunar_fact"
    # Without a signature the second call below would check nothing.
    assert call.signature, "the function call carried no thought signature"

    second = await _complete(
        [question, first.message, ToolMessage(content="1737.4 km", tool_call_id=call.id)],
        tools=[_LUNAR_FACT],
    )
    assert second.finish_reason == "stop"
    assert "1737" in _text(second).replace(",", "")


async def test_thought_summaries_go_back_as_history() -> None:
    """With thought summaries requested through extras, the reply holds a
    thinking block, and the reply is accepted as the next turn's history."""
    config = RuntimeConfig(extras={"thinkingConfig": {"includeThoughts": True}})
    question = UserMessage(
        content=(
            "A lander hovers 30 m above the lunar surface and cuts its engine. With lunar "
            "gravity at 1.62 m/s^2, how fast is it moving at touchdown? Show the number only."
        )
    )
    first = await _complete([question], config=config)
    thinking = [b for b in first.message.content if isinstance(b, ThinkingBlock)]
    assert thinking, f"the reply carried no thinking block: {first.message.content!r}"

    follow_up = await _complete(
        [question, first.message, UserMessage(content="And from 60 m?")], config=config
    )
    assert follow_up.finish_reason == "stop"
    assert _text(follow_up)


async def test_an_inline_image_reaches_the_model() -> None:
    image = ImageBlock(source=ImageSourceInline(base64_data=_solid_png((220, 0, 0))), media_type="image/png")
    response = await _complete(
        [UserMessage(content=[TextBlock(text="What single color fills this image? One word."), image])]
    )
    assert "red" in _text(response).lower()


@pytest.mark.parametrize(
    "image",
    [
        # Gemini takes no data: URL in a fileData part.
        ImageBlock(source=ImageSourceURL(url=f"data:image/png;base64,{_solid_png((0, 0, 220))}")),
        # Nor an inline part whose type is not one it reads.
        ImageBlock(
            source=ImageSourceInline(base64_data=_solid_png((0, 0, 220))),
            media_type="application/octet-stream",
        ),
        # A Files API file the key cannot read.
        ImageBlock(
            source=ImageSourceURL(
                url="https://generativelanguage.googleapis.com/v1beta/files/doesnotexist123"
            )
        ),
        # A Cloud Storage object named directly rather than registered first.
        ImageBlock(source=ImageSourceURL(url="gs://openarmature-no-such-bucket/far-side.png")),
    ],
    ids=["data-url", "octet-stream", "unreadable-file", "cloud-storage"],
)
async def test_a_refused_image_is_an_unsupported_content_block(image: ImageBlock) -> None:
    # The content-part check matches Gemini's own wording for a refused part, so
    # this fails if that wording drifts from what the check looks for.
    with pytest.raises(ProviderUnsupportedContentBlock) as info:
        await _complete([UserMessage(content=[TextBlock(text="What color is this?"), image])])
    assert info.value.block_type == "image"


async def test_prompt_cache_settings_and_markers_send_nothing() -> None:
    """A call carrying prompt_cache and cache breakpoints is accepted, since
    the mapping sends neither."""
    response = await _complete(
        [
            SystemMessage(content="Answer in one word.", cache_breakpoint=CacheBreakpoint(ttl="long")),
            UserMessage(
                content="What is Earth's natural satellite called?", cache_breakpoint=CacheBreakpoint()
            ),
        ],
        config=RuntimeConfig(prompt_cache=PromptCache(automatic=True, ttl="short")),
    )
    assert response.finish_reason == "stop"
    assert "moon" in _text(response).lower()


async def test_a_small_max_tokens_cuts_the_reply_short() -> None:
    response = await _complete(
        [UserMessage(content="Describe the Moon's formation in detail.")],
        config=RuntimeConfig(max_tokens=16),
    )
    assert response.finish_reason == "length"
