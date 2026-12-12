"""Thinking and redacted-thinking blocks on assistant messages.

Fixture 043 covers the OpenAI mapping stripping one thinking block beside
one text block. These cover construction, the strip's other shapes, how
the blocks render in a typed event's input messages, and the event's
output content for a block list.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from openarmature.llm import (
    AssistantMessage,
    ImageBlock,
    ImageSourceURL,
    OpenAIProvider,
    ProviderInvalidRequest,
    RedactedThinkingBlock,
    Response,
    TextBlock,
    ThinkingBlock,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
    serialize_messages,
    validate_message_list,
)
from openarmature.llm._event_fields import _event_request
from openarmature.llm.providers.openai import _message_to_wire

_THOUGHT = ThinkingBlock(text="Let me reason.", signature="sig-abc")
_REDACTED = RedactedThinkingBlock(data="opaque-blob")
_CALL = ToolCall(id="call_1", name="lookup", arguments={"q": "moon"})


def _tool_reply() -> ToolMessage:
    return ToolMessage(content="found", tool_call_id="call_1")


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_a_thinking_block_needs_text_and_may_omit_its_signature() -> None:
    assert ThinkingBlock(text="t").signature is None
    with pytest.raises(ValidationError, match="non-empty"):
        ThinkingBlock(text="")


def test_an_empty_block_is_valid_only_when_signed() -> None:
    # llm-provider §3.1.1, §3.1.4.
    assert ThinkingBlock(text="", signature="sig").text == ""
    assert TextBlock(text="", signature="sig").text == ""
    with pytest.raises(ValidationError, match="non-empty"):
        TextBlock(text="")
    for empty_token in (TextBlock, ThinkingBlock):
        with pytest.raises(ValidationError, match="non-empty"):
            empty_token(text="", signature="")


def test_a_redacted_block_needs_data() -> None:
    # llm-provider §3.1.5, §8.2.1.1: an empty block would go out as sent.
    with pytest.raises(ValidationError, match="at least 1 character"):
        RedactedThinkingBlock(data="")


def test_an_unsigned_text_block_dumps_without_a_signature_key() -> None:
    # rendered_hash and checkpointed state are built from this dump, so an
    # unsigned block's dump keeps the shape it had before the field existed.
    assert TextBlock(text="x").model_dump(mode="json") == {"type": "text", "text": "x"}
    assert UserMessage(content=[TextBlock(text="x")]).model_dump(mode="json")["content"] == [
        {"type": "text", "text": "x"}
    ]
    signed = TextBlock(text="x", signature="s")
    assert signed.model_dump(mode="json") == {"type": "text", "text": "x", "signature": "s"}
    assert TextBlock.model_validate(signed.model_dump()) == signed


def test_an_assistant_message_carries_a_block_list() -> None:
    msg = AssistantMessage(content=[_THOUGHT, TextBlock(text="42.")])
    assert msg.content == [_THOUGHT, TextBlock(text="42.")]


def test_an_assistant_block_list_parses_from_dicts() -> None:
    msg = AssistantMessage.model_validate(
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "text": "t", "signature": "s"},
                {"type": "redacted_thinking", "data": "d"},
                {"type": "text", "text": "x"},
            ],
        }
    )
    assert [type(b) for b in msg.content] == [ThinkingBlock, RedactedThinkingBlock, TextBlock]


def test_an_empty_block_list_needs_tool_calls() -> None:
    # The type builds it; the complete() boundary rejects it without tool calls.
    with pytest.raises(ProviderInvalidRequest, match="no content and no tool calls"):
        validate_message_list(
            [UserMessage(content="q"), AssistantMessage(content=[]), UserMessage(content="r")]
        )
    validate_message_list(
        [UserMessage(content="q"), AssistantMessage(content=[], tool_calls=[_CALL]), _tool_reply()]
    )


def test_an_image_block_is_rejected_on_an_assistant_message() -> None:
    with pytest.raises(ValidationError):
        AssistantMessage(content=[ImageBlock(source=ImageSourceURL(url="https://example.com/m.png"))])  # pyright: ignore[reportArgumentType]


def test_a_thinking_block_is_rejected_on_a_user_message() -> None:
    with pytest.raises(ValidationError):
        UserMessage(content=[_THOUGHT])  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# The OpenAI mapping strips them (llm-provider §8.1.1)
# ---------------------------------------------------------------------------


def test_the_text_blocks_go_out_joined_in_order() -> None:
    msg = AssistantMessage(content=[TextBlock(text="A"), _THOUGHT, _REDACTED, TextBlock(text="B")])
    assert _message_to_wire(msg) == {"role": "assistant", "content": "AB"}


def test_thinking_beside_tool_calls_leaves_null_content() -> None:
    wire = _message_to_wire(AssistantMessage(content=[_THOUGHT], tool_calls=[_CALL]))
    assert wire["content"] is None
    assert wire["tool_calls"][0]["id"] == "call_1"


def test_a_message_the_strip_leaves_empty_is_rejected() -> None:
    # llm-provider §3.1.7: rejected before sending, not sent as "".
    with pytest.raises(ProviderInvalidRequest, match="no content is left"):
        _message_to_wire(AssistantMessage(content=[_THOUGHT, _REDACTED]))


def test_an_empty_signed_text_block_drops_out_and_a_signed_one_keeps_its_text() -> None:
    msg = AssistantMessage(
        content=[TextBlock(text="", signature="sig-empty"), TextBlock(text="Ready.", signature="sig-text")]
    )
    assert _message_to_wire(msg) == {"role": "assistant", "content": "Ready."}
    with pytest.raises(ProviderInvalidRequest, match="no content is left"):
        _message_to_wire(AssistantMessage(content=[TextBlock(text="", signature="sig-empty")]))


def test_a_thinking_only_message_with_tool_calls_still_goes_out() -> None:
    wire = _message_to_wire(AssistantMessage(content=[_THOUGHT], tool_calls=[_CALL]))
    assert wire["content"] is None
    assert [tc["id"] for tc in wire["tool_calls"]] == ["call_1"]


def test_an_empty_signed_text_block_drops_out_of_a_user_message() -> None:
    msg = UserMessage(content=[TextBlock(text="", signature="sig"), TextBlock(text="Hi.")])
    assert _message_to_wire(msg) == {"role": "user", "content": [{"type": "text", "text": "Hi."}]}
    with pytest.raises(ProviderInvalidRequest, match="no content is left"):
        _message_to_wire(UserMessage(content=[TextBlock(text="", signature="sig")]))


# ---------------------------------------------------------------------------
# Typed events
# ---------------------------------------------------------------------------


def test_input_messages_carry_the_blocks_with_their_tokens() -> None:
    unsigned = ThinkingBlock(text="And again.")
    [rendered] = serialize_messages(
        [AssistantMessage(content=[_THOUGHT, unsigned, _REDACTED, TextBlock(text="42.")])]
    )
    assert rendered == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "text": "Let me reason.", "signature": "sig-abc"},
            {"type": "thinking", "text": "And again."},
            {"type": "redacted_thinking", "data": "opaque-blob"},
            {"type": "text", "text": "42."},
        ],
    }


def test_input_messages_carry_a_text_blocks_signature() -> None:
    signed = TextBlock(text="Ready.", signature="sig-text")
    empty_signed = TextBlock(text="", signature="sig-empty")
    assistant, user = serialize_messages(
        [
            AssistantMessage(content=[empty_signed, signed]),
            UserMessage(content=[signed, TextBlock(text="Go.")]),
        ]
    )
    assert assistant["content"] == [
        {"type": "text", "text": "", "signature": "sig-empty"},
        {"type": "text", "text": "Ready.", "signature": "sig-text"},
    ]
    assert user["content"] == [
        {"type": "text", "text": "Ready.", "signature": "sig-text"},
        {"type": "text", "text": "Go."},
    ]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        pytest.param([_THOUGHT, TextBlock(text="4"), TextBlock(text="2.")], "42.", id="text-blocks-joined"),
        pytest.param([_THOUGHT, _REDACTED], "", id="no-text"),
    ],
)
async def test_output_content_is_the_text_of_a_block_list(
    content: list[ThinkingBlock | RedactedThinkingBlock | TextBlock], expected: str | None
) -> None:
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k")
    response = Response(
        message=AssistantMessage(content=content),
        finish_reason="stop",
        usage=Usage(prompt_tokens=None, completion_tokens=None, total_tokens=None),
        raw={},
    )
    try:
        event = provider._build_llm_completion_event(  # pyright: ignore[reportPrivateUsage]
            response,
            1.0,
            call_id="c",
            request=_event_request([UserMessage(content="go")], None),
            active_prompt=None,
            active_prompt_group=None,
            token_budget=None,
        )
    finally:
        await provider.aclose()
    assert event.output_content == expected
