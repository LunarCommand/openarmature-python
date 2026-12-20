"""The fields an LLM provider puts on its typed events: the observed
messages, the request parameters, the extras and the prompt-cache
settings."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, assert_never, cast

from openarmature.observability.llm_event import _sound_prompt_cache, serialize_tool_calls

from .messages import (
    AssistantMessage,
    ImageBlock,
    ImageSourceInline,
    RedactedThinkingBlock,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    UserMessage,
)

if TYPE_CHECKING:
    from .messages import AssistantContentBlock, Message, Tool
    from .response import RuntimeConfig


# Inline image sources are redacted in this step per observability
# §5.5.5: ImageSourceInline → {"type": "inline_redacted",
# "byte_count": N} where N is the byte length of the original base64
# string. media_type stays at the image-block level per llm-provider
# §3.1.2; detail is preserved when present.
#
# Redaction lives here (provider-side) rather than observer-side so
# inline image bytes never leave the provider in event form —
# defense-in-depth that applies to every observer consuming the
# payload, not just OA's own. URL-form images pass through unchanged.
def serialize_messages(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Render messages into the plain-dict shape the typed LLM events carry
    in ``input_messages``.

    An inline image's bytes never appear in the result: its source becomes
    ``{"type": "inline_redacted", "byte_count": N}``, where ``N`` is the
    length of the base64 data, and its ``media_type`` and ``detail`` are
    kept. A URL image passes through unchanged.

    A block list renders block by block, each block with all its fields: a
    text or thinking block's signature and a redacted-thinking block's data
    are kept.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": msg.content})
        elif isinstance(msg, UserMessage):
            if isinstance(msg.content, str):
                out.append({"role": "user", "content": msg.content})
            else:
                rendered_blocks: list[dict[str, Any]] = []
                for block in msg.content:
                    if isinstance(block, TextBlock):
                        rendered_blocks.append(_text_block(block))
                    else:  # ImageBlock
                        # The ImageBlock validator already guarantees
                        # media_type when source is inline.
                        if isinstance(block.source, ImageSourceInline):
                            byte_count = len(block.source.base64_data)
                            source_record: dict[str, Any] = {
                                "type": "inline_redacted",
                                "byte_count": byte_count,
                            }
                        else:
                            source_record = {"type": "url", "url": block.source.url}
                        image_record: dict[str, Any] = {
                            "type": "image",
                            "source": source_record,
                        }
                        if block.media_type is not None:
                            image_record["media_type"] = block.media_type
                        if block.detail is not None:
                            image_record["detail"] = block.detail
                        rendered_blocks.append(image_record)
                out.append({"role": "user", "content": rendered_blocks})
        elif isinstance(msg, AssistantMessage):
            entry: dict[str, Any] = {"role": "assistant", "content": _assistant_content(msg.content)}
            if msg.tool_calls:
                entry["tool_calls"] = serialize_tool_calls(msg.tool_calls)
            out.append(entry)
        else:  # ToolMessage
            out.append({"role": "tool", "content": msg.content, "tool_call_id": msg.tool_call_id})
    return out


def _assistant_content(content: str | list[AssistantContentBlock]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    rendered: list[dict[str, Any]] = []
    for block in content:
        match block:
            case TextBlock():
                rendered.append(_text_block(block))
            # graph-engine §6: input_messages carries the §3 message shape, and
            # inline image bytes are the only redaction it names.
            case ThinkingBlock():
                thinking: dict[str, Any] = {"type": "thinking", "text": block.text}
                if block.signature is not None:
                    thinking["signature"] = block.signature
                rendered.append(thinking)
            case RedactedThinkingBlock():
                rendered.append({"type": "redacted_thinking", "data": block.data})
            case _:
                assert_never(block)
    return rendered


def _text_block(block: TextBlock) -> dict[str, Any]:
    rendered: dict[str, Any] = {"type": "text", "text": block.text}
    if block.signature is not None:
        rendered["signature"] = block.signature
    return rendered


# Only set fields appear in the result. Absence is meaningful per
# observability §5.5.2: "the field was not supplied for this call"
# — distinct from "supplied with a zero value."
def _request_params_from_config(config: RuntimeConfig | None) -> dict[str, Any]:
    """Extract the cross-vendor request parameters from a
    ``RuntimeConfig`` for emission as ``gen_ai.request.*`` attributes."""
    if config is None:
        return {}
    out: dict[str, Any] = {}
    if config.temperature is not None:
        out["temperature"] = config.temperature
    if config.max_tokens is not None:
        out["max_tokens"] = config.max_tokens
    if config.top_p is not None:
        out["top_p"] = config.top_p
    if config.seed is not None:
        out["seed"] = config.seed
    # Three fields promoted in proposal 0032; surfaced under their
    # cross-vendor declared names so the observer emits
    # gen_ai.request.{frequency_penalty,presence_penalty,stop_sequences}.
    if config.frequency_penalty is not None:
        out["frequency_penalty"] = config.frequency_penalty
    if config.presence_penalty is not None:
        out["presence_penalty"] = config.presence_penalty
    if config.stop_sequences is not None:
        out["stop_sequences"] = config.stop_sequences
    return out


def _request_extras_from_config(config: RuntimeConfig | None) -> dict[str, Any]:
    """Return the ``RuntimeConfig`` extras pass-through bag as a plain
    dict; empty when no extras are set or when ``config`` is None."""
    if config is None:
        return {}
    return dict(config.extras)


# observability §5.5.16: the order is the one the elements end in, so tools come
# first and a message's blocks before the message. A marker counts wherever the
# mapping puts it, one that sends nothing included.
#
# An event is described before its call is validated, so a wrongly shaped value is
# passed over here and left for validation to report. An iterator of tools is one,
# and reading it would use it up; any other iterable of them is sent, so it is read.
def cache_breakpoint_locators(messages: Sequence[Message], tools: Sequence[Tool] | None = None) -> list[str]:
    """List where a request's cache breakpoints sit, in the shape the typed
    LLM events carry in ``cache_breakpoints``.

    Each marked element gets one entry: ``"tools[i]"`` for a tool,
    ``"messages[i]"`` for a message and ``"messages[i].content[j]"`` for a
    content block. Tools come first, then messages in order, with a message's
    marked blocks before the message itself.

    Args:
        messages: The messages as sent, the list ``input_messages`` is
            rendered from, so an index names the same message in both.
        tools: The tools passed to ``complete()``.
    """
    sent_tools = tools if isinstance(tools, Iterable) and not isinstance(tools, Iterator) else ()
    locators = [
        f"tools[{idx}]"
        for idx, tool in enumerate(sent_tools)
        if getattr(tool, "cache_breakpoint", None) is not None
    ]
    for idx, msg in enumerate(messages):
        content: object = msg.content
        if isinstance(content, Sequence) and not isinstance(content, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            locators.extend(
                f"messages[{idx}].content[{block_idx}]"
                for block_idx, block in enumerate(cast("Sequence[object]", content))
                if isinstance(block, TextBlock | ImageBlock) and block.cache_breakpoint is not None
            )
        if getattr(msg, "cache_breakpoint", None) is not None:
            locators.append(f"messages[{idx}]")
    return locators


def _prompt_cache_from_config(config: RuntimeConfig | None) -> dict[str, Any]:
    """Return the ``prompt_cache`` subfields the caller supplied."""
    settings: object = getattr(config, "prompt_cache", None)
    return _sound_prompt_cache({name: getattr(settings, name, None) for name in ("automatic", "ttl")})


@dataclass(frozen=True)
class _EventRequest:
    """The request-side fields of a typed LLM event, describing one request."""

    input_messages: list[dict[str, Any]]
    request_params: dict[str, Any]
    request_extras: dict[str, Any]
    prompt_cache: dict[str, Any] = field(default_factory=dict[str, Any])
    cache_breakpoints: list[str] = field(default_factory=list[str])
    structured_output_path: str | None = None


def _event_request(
    messages: Sequence[Message], config: RuntimeConfig | None, tools: Sequence[Tool] | None = None
) -> _EventRequest:
    """Describe a request by its messages, config and tools, with no structured-output path."""
    return _EventRequest(
        input_messages=serialize_messages(messages),
        request_params=_request_params_from_config(config),
        request_extras=_request_extras_from_config(config),
        prompt_cache=_prompt_cache_from_config(config),
        cache_breakpoints=cache_breakpoint_locators(messages, tools),
    )


__all__ = [
    "_EventRequest",
    "_event_request",
    "_prompt_cache_from_config",
    "_request_extras_from_config",
    "_request_params_from_config",
    "cache_breakpoint_locators",
    "serialize_messages",
]
