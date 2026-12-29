# Spec: realizes llm-provider §3 (Message + ToolCall typed surface +
# validation timing) and §4 (Tool definition). Tool-call ids preserved
# verbatim — no rewrite or normalization, per spec §3.

"""Message, Tool, ToolCall: the typed conversation surface.

A conversation is an ordered list of messages, one of four kinds
discriminated by ``role``: ``system``, ``user``, ``assistant``,
``tool``. Each kind has different per-role constraints (system/user
need non-empty content, assistant carries optional tool_calls, tool
needs a tool_call_id matching an earlier assistant ToolCall).

Pydantic enforces most per-role constraints at message construction
time. List-level invariants (like "every tool message's
``tool_call_id`` matches an earlier assistant ``ToolCall.id``") are
checked at the ``complete()`` boundary, not at construction (a
single Message can't see the rest of the list), and so is an
assistant message's non-empty content, since a response cut short
carries an empty one. Both layers are required.

Tool-call ids are preserved verbatim: a provider-supplied id is never
rewritten or normalized. The ``id`` field is a
plain ``str`` with no normalizer, so a UUID with hyphens, a
vendor-prefixed id (``bifrost_abc-def``), or any other string shape
round-trips unchanged.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    SkipValidation,
    model_serializer,
    model_validator,
)

# The two portable prompt-cache lifetime classes (llm-provider §6 *Prompt
# caching*). Each provider mapping sends its own vendor value for a class.
CacheTtl = Literal["short", "long"]


# llm-provider §3 *A malformed marker*: a ttl outside the two classes is rejected
# at pre-send validation, not at construction, so the field holds what the caller
# wrote and validate_message_list / validate_tools check it.
class CacheBreakpoint(BaseModel):
    """Marks the end of a prompt prefix the provider should cache.

    The prefix is everything in the request up to and including the marked
    message, content block or tool. ``CacheBreakpoint()`` marks it with the
    call's lifetime class.

    Attributes:
        ttl: This breakpoint's lifetime class, ``"short"`` or ``"long"``. When
            ``None``, the call's ``RuntimeConfig.prompt_cache.ttl`` applies,
            and when that is unset too, the provider's default. ``complete()``
            rejects any other value with ``ProviderInvalidRequest`` before
            sending. ``OpenAIProvider`` sends no lifetime on a breakpoint, so
            there its entries take the request's.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ttl: SkipValidation[CacheTtl | None] = None


# A dump leaves out each named field whose value is None, so a model that never
# sets it serializes as it did before the field existed: rendered_hash and
# checkpointed state stay the same for it.
def _without_unset(data: dict[str, Any], model: BaseModel, *names: str) -> dict[str, Any]:
    for name in names:
        if getattr(model, name) is None:
            data.pop(name, None)
    return data


class ToolCall(BaseModel):
    """An assistant's request to invoke a named tool.

    ``id`` is an opaque correlator within a single message list. A
    provider-supplied id is kept verbatim, never rewritten or
    normalized.

    ``signature`` is the provider's opaque reasoning-continuity token on a
    tool call it returned, or ``None``. Gemini attaches one. Send it back
    unchanged to the same provider; never construct or change it. Another
    provider's mapping drops it.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    # Per spec §3: under non-error responses, MUST be a parsed mapping
    # conforming to the tool's parameters schema. Under
    # ``finish_reason: "error"``, MAY be ``null`` if the implementation
    # could not parse the provider's bytes as JSON.
    arguments: dict[str, Any] | None
    signature: str | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_signature(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unset(handler(self), self, "signature")


class Tool(BaseModel):
    """A function the model may request the user execute.

    ``parameters`` is a JSON Schema (object schema) describing the
    argument record. Kept as a plain ``dict[str, Any]`` rather than a
    typed schema class so the "JSON Schema, not language-native
    types" intent surfaces directly; implementations may offer
    ergonomic constructors that compile from native types (Pydantic
    ``model_json_schema()``) but the surface is JSON Schema.

    ``cache_breakpoint`` marks the end of a prompt prefix that ends with this
    tool's definition. A provider with no wire form for it sends nothing.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, Any]
    cache_breakpoint: CacheBreakpoint | None = None

    @model_serializer(mode="wrap")
    def _omit_unset_marker(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unset(handler(self), self, "cache_breakpoint")


# Spec: realizes llm-provider §5 `tool_choice` discriminated-union
# (proposal 0025). The string-literal modes (`"auto"`, `"required"`,
# `"none"`) and the `ForceTool` record share the `ToolChoice` alias.
# Implementations validate `tool_choice` against `tools` before send
# (see ``validate_tool_choice`` in :mod:`provider`); violations raise
# ``ProviderInvalidRequest`` per §7.
class ForceTool(BaseModel):
    """Force the model to call exactly the named tool.

    Use the record form of the `tool_choice` discriminated union when
    you need the model to call a specific tool by name. ``type`` is the
    discriminator (``"tool"``); the wire mapping renames it
    to ``"function"`` for the OpenAI body. The
    ``name`` must match a ``Tool.name`` in the supplied ``tools``
    list; ``validate_tool_choice`` enforces this at pre-send time and
    raises ``ProviderInvalidRequest`` on violation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Frozen + extras-forbidden so a ``ForceTool`` instance is safely
    # hashable and structurally pinned. The ``Literal["tool"]`` default
    # makes ``ForceTool(name="search")`` ergonomic at the call site
    # while preserving the spec-level discriminator on the type.
    type: Literal["tool"] = "tool"
    name: str


# Per spec §5: `tool_choice` is one of:
# - ``"auto"`` — the model decides.
# - ``"required"`` — the model MUST call at least one tool.
# - ``"none"`` — the model MUST NOT call tools.
# - ``ForceTool(name=X)`` — the model MUST call the named tool.
# A union of the three string literals plus the record form.
# Callers pass ``tool_choice=None`` (the default) to omit the field
# from the wire — the provider's own default applies, preserving
# pre-0025 behavior.
ToolChoice = Literal["auto", "required", "none"] | ForceTool


# ---------------------------------------------------------------------------
# Per-role message classes
# ---------------------------------------------------------------------------


class _MessageBase(BaseModel):
    """Internal base — each per-role message subclass narrows ``role``
    via Literal and enforces its constraints."""

    model_config = ConfigDict(extra="forbid")

    # Each subclass declares cache_breakpoint last, after its role fields.
    @model_serializer(mode="wrap")
    def _omit_unset_marker(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unset(handler(self), self, "cache_breakpoint")


class SystemMessage(_MessageBase):
    """System messages have non-empty ``content``; no tool_calls; no
    tool_call_id. ``cache_breakpoint`` marks the end of a prompt prefix
    the provider should cache."""

    role: Literal["system"] = "system"
    content: str
    cache_breakpoint: CacheBreakpoint | None = None

    @model_validator(mode="after")
    def _check_content(self) -> SystemMessage:
        if not self.content:
            raise ValueError("system message: content MUST be a non-empty string")
        return self


class TextBlock(BaseModel):
    """Text content block. The content-array equivalent of a plain
    text-string user message; a user message with exactly one
    ``TextBlock(text=T)`` is normatively equivalent to one with
    ``content=T``.

    Attributes:
        type: The discriminator literal ``"text"``.
        text: A non-empty string, or the empty string when the block
            carries a ``signature``.
        signature: The provider's opaque reasoning-continuity token on a
            text block it returned, or ``None``. Send it back unchanged to
            the same provider; never construct or change it.
        cache_breakpoint: Marks the end of a prompt prefix, ending with this
            block, that the provider should cache. ``None`` for no marker.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["text"] = "text"
    text: str
    signature: str | None = None
    cache_breakpoint: CacheBreakpoint | None = None

    # llm-provider §3.1.1: empty text is valid only on a signed block. An
    # empty-string signature does not count as one.
    @model_validator(mode="after")
    def _check_text(self) -> TextBlock:
        if not self.text and not self.signature:
            raise ValueError(
                "text block: text MUST be a non-empty string unless the block carries a signature"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unset(handler(self), self, "signature", "cache_breakpoint")


class ImageSourceURL(BaseModel):
    """URL-referenced image source. The URL is passed to the provider
    unchanged; the framework does not fetch, cache, or transform it.

    Attributes:
        type: The discriminator literal ``"url"``.
        url: The image URL: ``http(s)://``, ``data:`` (RFC 2397
            inline data URI), or another scheme the provider documents
            support for.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["url"] = "url"
    url: str


class ImageSourceInline(BaseModel):
    """Inline base64-encoded image source. The framework does not
    inspect, transcode, or re-encode the bytes; the parent ``ImageBlock``
    needs a ``media_type`` for an inline source.

    Attributes:
        type: The discriminator literal ``"inline"``.
        base64_data: The base64-encoded image bytes.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["inline"] = "inline"
    base64_data: str


# Discriminated union over the two image-source shapes. The
# discriminator is the source's ``type`` field, matching the spec's
# "single image block carries exactly one source — url XOR inline.
# The discriminator is the type field on the source itself."
ImageSource = Annotated[
    ImageSourceURL | ImageSourceInline,
    Field(discriminator="type"),
]


class ImageBlock(BaseModel):
    """Image content block. Carries one source (URL or inline base64),
    a conditional ``media_type`` (required for inline sources; ignored
    for URL sources), and an optional ``detail`` hint.

    The class-level default of ``detail=None`` preserves the
    omit-by-default wire behavior: providers apply their own
    conceptual default (``"auto"``) when ``detail`` is absent from the
    wire payload. To force the wire to carry an explicit ``"auto"``,
    set ``detail="auto"`` on the block.

    Attributes:
        type: The discriminator literal ``"image"``.
        source: One of ``ImageSourceURL`` or ``ImageSourceInline``.
        media_type: IANA media type. Required when source is inline.
            Permitted but ignored when source is a URL; the provider
            works the type out from the URL itself. Every provider accepts
            ``image/png``, ``image/jpeg`` and ``image/webp``, and some
            accept other ``image/*`` types they document support for.
        detail: Image-processing fidelity hint. One of ``"auto"``,
            ``"low"``, ``"high"``. ``None`` (the default) omits the
            field from the wire.
        cache_breakpoint: Marks the end of a prompt prefix, ending with this
            block, that the provider should cache. ``None`` for no marker.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["image"] = "image"
    source: ImageSource
    # llm-provider §3.1.2: providers MUST accept image/png, image/jpeg and
    # image/webp, and MAY accept other image/* types; a URL source's
    # media_type is ignored.
    media_type: str | None = None
    detail: Literal["auto", "low", "high"] | None = None
    cache_breakpoint: CacheBreakpoint | None = None

    @model_validator(mode="after")
    def _check_media_type_for_inline(self) -> ImageBlock:
        if isinstance(self.source, ImageSourceInline) and self.media_type is None:
            raise ValueError("image block: media_type is required when source is inline")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_marker(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unset(handler(self), self, "cache_breakpoint")


# Discriminated union over the two content-block shapes. The
# discriminator is the block's ``type`` field, matching the spec's
# "typed record with a discriminator field identifying the block
# type."
ContentBlock = Annotated[
    TextBlock | ImageBlock,
    Field(discriminator="type"),
]


class ThinkingBlock(BaseModel):
    """Reasoning content a provider emitted, on an assistant message.

    Send the block back unchanged on the next call to the same provider:
    the provider uses ``signature`` to verify it. A provider that does not
    surface reasoning content drops the block when the message is sent to
    it.

    Attributes:
        type: The discriminator literal ``"thinking"``.
        text: The reasoning text. A non-empty string, or the empty string
            when the block carries a ``signature``.
        signature: The provider's opaque verification token, or ``None``
            when the provider carries none on the block. Never construct
            or change it.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["thinking"] = "thinking"
    text: str
    signature: str | None = None

    # llm-provider §3.1.4: empty text is valid only on a signed block. An
    # empty-string signature does not count as one.
    @model_validator(mode="after")
    def _check_text(self) -> ThinkingBlock:
        if not self.text and not self.signature:
            raise ValueError(
                "thinking block: text MUST be a non-empty string unless the block carries a signature"
            )
        return self


class RedactedThinkingBlock(BaseModel):
    """Reasoning content the provider withheld, on an assistant message.

    It holds the reasoning's place in the conversation so the next call to
    the same provider can continue it. Send it back unchanged.

    Attributes:
        type: The discriminator literal ``"redacted_thinking"``.
        data: The provider's opaque blob, a non-empty string. Never
            construct or change it.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["redacted_thinking"] = "redacted_thinking"
    # llm-provider §3.1.5: data is required; §8.2.1.1: an empty block MUST NOT be sent.
    data: str = Field(min_length=1)


# The blocks an assistant message may carry (llm-provider §3, §3.1.4, §3.1.5).
# Image blocks are user-only, and thinking blocks are assistant-only, so the
# two unions are separate.
AssistantContentBlock = Annotated[
    TextBlock | ThinkingBlock | RedactedThinkingBlock,
    Field(discriminator="type"),
]


class UserMessage(_MessageBase):
    """User messages carry content as either a non-empty text string
    or a non-empty ordered sequence of content blocks (text and/or
    image). No tool_calls; no tool_call_id. ``cache_breakpoint`` marks
    the end of a prompt prefix the provider should cache."""

    role: Literal["user"] = "user"
    content: str | list[ContentBlock]
    cache_breakpoint: CacheBreakpoint | None = None

    @model_validator(mode="after")
    def _check_content(self) -> UserMessage:
        if isinstance(self.content, str):
            if not self.content:
                raise ValueError("user message: content MUST be a non-empty string")
        else:
            if not self.content:
                raise ValueError("user message: content MUST be a non-empty list of content blocks")
        return self


class AssistantMessage(_MessageBase):
    """Assistant messages carry content as a text string or an ordered
    list of text, thinking and redacted-thinking blocks, and can carry
    ``tool_calls``. They take no ``tool_call_id``.

    ``content`` is empty only when the message carries tool calls, or on
    a response cut short: one whose ``finish_reason`` is
    ``"content_filter"``, ``"length"`` or ``"error"``, where it is
    ``""``. ``complete()`` rejects a request holding an assistant message
    with empty content and no tool calls, with ``ProviderInvalidRequest``.

    A response carries a block list only from a provider that surfaces
    reasoning content.

    ``cache_breakpoint`` marks the end of a prompt prefix the provider
    should cache. A response never sets it.
    """

    # llm-provider §3: the empty-content rule is checked at the complete()
    # boundary and on Response, not here, because a Response cut short
    # carries an AssistantMessage with content "".
    role: Literal["assistant"] = "assistant"
    content: str | list[AssistantContentBlock] = ""
    tool_calls: list[ToolCall] | None = None
    cache_breakpoint: CacheBreakpoint | None = None


# The text of an assistant message's content: a string as it is, a block list
# as its text blocks joined in order with no separator, thinking left out.
def _assistant_text(content: str | list[AssistantContentBlock]) -> str:
    if isinstance(content, str):
        return content
    return "".join(block.text for block in content if isinstance(block, TextBlock))


class ToolMessage(_MessageBase):
    """Tool messages carry the textual result of a tool call.
    ``tool_call_id`` is required and must match the ``id`` of an
    earlier assistant ``ToolCall`` in the same message list. The
    list-level matching is checked at the ``complete()`` boundary by
    :func:`provider.validate_message_list`, not at construction.
    ``cache_breakpoint`` marks the end of a prompt prefix the provider
    should cache."""

    role: Literal["tool"] = "tool"
    content: str
    tool_call_id: str
    cache_breakpoint: CacheBreakpoint | None = None


# Discriminated union over the four role-typed shapes. Pydantic uses
# the ``role`` field as the discriminator at parse time so a raw dict
# routes to the right subclass automatically.
Message = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage,
    Field(discriminator="role"),
]


__all__ = [
    "_assistant_text",
    "AssistantContentBlock",
    "AssistantMessage",
    "CacheBreakpoint",
    "CacheTtl",
    "ContentBlock",
    "ForceTool",
    "ImageBlock",
    "ImageSource",
    "ImageSourceInline",
    "ImageSourceURL",
    "Message",
    "RedactedThinkingBlock",
    "SystemMessage",
    "TextBlock",
    "ThinkingBlock",
    "Tool",
    "ToolCall",
    "ToolChoice",
    "ToolMessage",
    "UserMessage",
]
