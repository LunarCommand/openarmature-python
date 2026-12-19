# Spec: realizes llm-provider §6 (Response shape + RuntimeConfig).
# ``raw`` follows charter §3.1 principle 8 (Transparency over
# abstraction) — carries everything the provider returned, including
# fields the spec doesn't normalize (logprobs, content-filter detail,
# vendor extensions).

"""Response and RuntimeConfig.

The ``Response`` is what ``Provider.complete()`` returns: the
assistant message, a finish reason, optional usage, and the verbatim
parsed provider response. ``raw`` carries everything the provider
returned; including fields the abstraction doesn't normalize
(logprobs, content-filter detail, vendor-specific extensions) so
users who need them can reach through the abstraction directly.

``RuntimeConfig`` is the optional per-call record of sampling parameters
and prompt-caching settings. Provider-specific fields go in its ``extras``
container.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, model_validator

from .messages import AssistantMessage, CacheTtl

# ``parsed`` may carry either a raw dict (when the caller passed a
# JSON-Schema dict as response_schema) or a Pydantic model instance
# (when the caller passed a BaseModel subclass). The latter is a
# per-language ergonomic — the runtime shape mirrors what the caller
# requested. Absent (None) on calls without response_schema and on
# tool-call responses regardless of whether response_schema was set.
ParsedValue = dict[str, Any] | BaseModel | None

# The five spec §6 finish-reason values. Modeled as a Literal union so
# pydantic rejects unknown values at parse time — provider responses
# carrying a non-standard value surface as ``provider_invalid_response``
# rather than silently passing through.
FinishReason = Literal["stop", "length", "tool_calls", "content_filter", "error"]


# Spec: llm-provider §6 `usage`. The cache fields keep absent and reported
# zero apart: None means the provider did not report the count, 0 that it
# reported zero. Each §8.X mapping documents the wire field it reads.
class Usage(BaseModel):
    """Token-accounting record.

    Each field is a non-negative integer or ``None``. ``prompt_tokens``,
    ``completion_tokens`` and ``total_tokens`` are all ``None`` when the
    provider does not report token counts.

    ``prompt_tokens`` counts every input token the call sent, including
    tokens read from a prompt cache and tokens written to one. The cache
    fields break out parts of it:

    - ``cached_tokens``: input tokens read from a prompt cache.
    - ``cache_creation_tokens``: input tokens written to the cache during
      the call.
    - ``cache_creation_long_ttl_tokens``: the part of
      ``cache_creation_tokens`` written with the long cache lifetime.

    A cache field is ``None`` when the provider does not report that count,
    and ``0`` when it reports zero.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = Field(ge=0)
    completion_tokens: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)
    cached_tokens: int | None = Field(default=None, ge=0)
    cache_creation_tokens: int | None = Field(default=None, ge=0)
    cache_creation_long_ttl_tokens: int | None = Field(default=None, ge=0)


class Response(BaseModel):
    """The result of a ``Provider.complete()`` call.

    Attributes:
        message: The assistant message returned by the model.
            Always ``role: "assistant"``. May carry ``tool_calls``. Its
            content is ``""`` with no tool calls only when the response
            was cut short, with ``finish_reason`` ``"content_filter"``,
            ``"length"`` or ``"error"``.
        finish_reason: One of ``"stop"``, ``"length"``, ``"tool_calls"``,
            ``"content_filter"``, ``"error"``.
        usage: The token record (all ``None`` if the provider didn't
            report usage).
        raw: The parsed provider response, populated on every successful
            return. Carries everything the provider returned; the
            normalized fields above are derived from it.
        parsed: The parsed-and-validated structured value when the call
            supplied a ``response_schema`` and the model returned
            structured content. ``None`` otherwise. The runtime type
            depends on the schema form the caller passed: ``dict`` for
            a JSON-Schema dict input, a ``BaseModel`` instance for a
            Pydantic class input.
    """

    # ``parsed`` is absent (None) on calls that didn't supply a
    # response_schema, and on responses whose finish_reason is
    # "tool_calls" — the tool-call path and the structured-content
    # path are mutually exclusive at the response level.
    #
    # message.content carries the model's content verbatim: a string,
    # or a block list when the provider surfaces reasoning. parsed is
    # the post-receive deserialization of its text against the schema;
    # the content is NOT re-serialized from parsed.
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    message: AssistantMessage
    finish_reason: FinishReason
    usage: Usage
    raw: dict[str, Any]
    parsed: ParsedValue = None
    # The provider's response id (e.g., OpenAI's ``chatcmpl-…``).
    # Surface as a typed field rather than asking callers to reach into
    # ``raw["id"]``; mirrors the gen_ai.response.id semconv attribute
    # the observability mapping (spec §5.5.3) emits onto the LLM span.
    # ``None`` when the provider didn't return one.
    response_id: str | None = None
    # The model identifier the provider returned (the ``model`` field
    # on the response body). May be more specific than the bound
    # request model — e.g., bound ``gpt-4o``, response carries
    # ``gpt-4o-2024-08-06``. Mirrors gen_ai.response.model per §5.5.3.
    # ``None`` when the provider didn't return one.
    response_model: str | None = None

    @model_validator(mode="after")
    def _check_empty_content(self) -> Response:
        problem = empty_content_problem(self.message, self.finish_reason)
        if problem is not None:
            raise ValueError(problem)
        return self


# llm-provider §3: a response with no content and no tool calls is valid only
# when cut short, and its content is then "", not an empty list.
_CUT_SHORT: frozenset[str] = frozenset({"content_filter", "length", "error"})


def empty_content_problem(message: AssistantMessage, finish_reason: str) -> str | None:
    """Return why a response's message is invalid for having no content, or
    ``None`` when it is valid.

    A message with tool calls or with content is valid. One with neither is
    valid only as ``""`` with ``finish_reason`` ``"content_filter"``,
    ``"length"`` or ``"error"``.
    """
    if message.tool_calls or message.content:
        return None
    if finish_reason in _CUT_SHORT and isinstance(message.content, str):
        return None
    return (
        "response: an assistant message with no content and no tool calls is valid only "
        f'as "" with finish_reason content_filter, length or error; got '
        f"finish_reason={finish_reason!r}, content={message.content!r}"
    )


# llm-provider §6 *Prompt caching*: a malformed subfield is rejected at pre-send
# validation, not at construction, so the subfields hold what the caller wrote
# and validate_prompt_cache checks them. A None subfield is unset (null-skip).
class PromptCache(BaseModel):
    """Prompt-caching settings for a call. A cost setting: it changes what
    the call costs, never what the model answers.

    A provider that cannot honor a setting sends nothing for it rather than
    rejecting the call. A call can still be rejected for asking for more
    breakpoints than the provider accepts, as ``AnthropicProvider`` does
    above four, or for an ``extras`` value that conflicts with a field these
    settings produce.

    Attributes:
        automatic: ``True`` turns on the provider's automatic caching, which
            places one breakpoint at the end of the cacheable prompt and moves
            it forward as a conversation grows. ``False`` turns it off.
            ``None`` leaves the provider's default.
        ttl: The lifetime class of the cache entries the call writes,
            ``"short"`` or ``"long"``, and of each ``CacheBreakpoint`` with no
            ``ttl`` of its own. ``None`` leaves the provider's default.

    ``complete()`` rejects an ``automatic`` that is not a bool, or a ``ttl``
    that is not ``"short"`` or ``"long"``, with ``ProviderInvalidRequest``
    before sending.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    automatic: SkipValidation[bool | None] = None
    ttl: SkipValidation[CacheTtl | None] = None


# Spec §6 declared-field surface: eight optional fields. Undeclared fields go in
# the `extras` container and are forwarded to the wire body untouched; declared
# fields with value ``None`` are omitted (null-skip). Both rules are enforced by
# the §8 wire-format mapping, not by RuntimeConfig itself.
class RuntimeConfig(BaseModel):
    """Per-call sampling parameters, budget hints and prompt-caching settings."""

    # §6 (0122): undeclared fields live in a container that is separately
    # addressable from the declared ones, so a caller can set a declared field
    # AND an extras key of the same name in one call. That collision is what
    # 0108 clause (b) governs, and it is unreachable if undeclared keys land
    # flat on the record. The container's name is normative.
    model_config = ConfigDict(extra="forbid")

    extras: dict[str, Any] = Field(default_factory=dict)

    temperature: float | None = None
    max_tokens: int | None = None
    top_p: float | None = None
    # Per spec §6: setting ``seed`` does NOT guarantee determinism; see
    # §9. Best-effort only, useful for providers that support it.
    seed: int | None = None
    # Promoted from extras to a declared field in proposal 0032 (spec
    # v0.24.0). Cross-vendor: OpenAI / Mistral / Cohere accept this
    # name directly; Anthropic and Gemini map to vendor-specific
    # equivalents at the wire layer (per §8.2 / §8.3 when those land).
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    # Declared field name matches the cross-vendor OpenTelemetry GenAI
    # semconv (``gen_ai.request.stop_sequences``) and Anthropic /
    # Gemini wire-key conventions. The §8.1 OpenAI-compatible wire
    # mapping translates ``stop_sequences`` to OpenAI's shorter body
    # key ``stop`` on emission. OpenAI is the outlier on the shorter
    # name; the declared layer matches the cross-vendor norm.
    stop_sequences: list[str] | None = None
    # Proposal 0129. Not a sampling field: prompt-management §3 leaves it off
    # SamplingConfig.
    prompt_cache: PromptCache | None = None

    # Pure Python ergonomic, not a spec contract. The wire-layer null-skip rule
    # already drops ``None``-valued declared fields, so this exists solely to let
    # callers splat a dict whose entries may be ``None`` without filtering at the
    # call site. It does NOT route undeclared names: those go in ``extras`` like
    # anywhere else, so there is one spelling rather than two.
    @classmethod
    def from_partial(cls, **kwargs: Any) -> RuntimeConfig:
        """Construct a config, dropping kwargs whose value is ``None``.

        >>> RuntimeConfig.from_partial(temperature=0.7, top_p=None).top_p is None
        True
        """
        return cls(**{k: v for k, v in kwargs.items() if v is not None})


__all__ = [
    "FinishReason",
    "ParsedValue",
    "PromptCache",
    "Response",
    "RuntimeConfig",
    "Usage",
]
