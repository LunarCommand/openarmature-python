"""Focused tests for the llm-provider module.

The conformance suite (``tests/conformance/test_llm_provider.py``)
covers the spec's behavioral surface end-to-end against the
fixtures. These unit tests fill gaps the conformance suite doesn't
exercise directly: per-role construction errors that fixtures only
hit through the boundary, the tool-call-id verbatim guarantee,
the canonical category-string contract, and the
``classify_http_error`` mapping table.
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import Callable
from contextvars import Token
from typing import Any, cast

import httpx
import pytest
from pydantic import ValidationError

from openarmature.graph.events import LlmCompletionEvent, LlmFailedEvent, LlmRetryAttemptEvent, NodeEvent
from openarmature.graph.middleware import RetryConfig, deterministic_backoff
from openarmature.graph.observer import ObserverEvent
from openarmature.llm import (
    PROVIDER_AUTHENTICATION,
    PROVIDER_INVALID_MODEL,
    PROVIDER_INVALID_REQUEST,
    PROVIDER_INVALID_RESPONSE,
    PROVIDER_MODEL_NOT_LOADED,
    PROVIDER_RATE_LIMIT,
    PROVIDER_UNAVAILABLE,
    TRANSIENT_CATEGORIES,
    AssistantMessage,
    LlmProviderError,
    OpenAIProvider,
    ProviderAuthentication,
    ProviderInvalidModel,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    ProviderModelNotLoaded,
    ProviderRateLimit,
    ProviderUnavailable,
    ProviderUnsupportedContentBlock,
    RuntimeConfig,
    StructuredOutputInvalid,
    SystemMessage,
    Tool,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
    classify_http_error,
    validate_message_list,
    validate_tools,
)
from openarmature.llm._event_fields import _EventRequest
from openarmature.observability.correlation import (
    _set_active_dispatch,
    _set_attempt_index,
    _set_branch_name,
    _set_correlation_id,
    _set_fan_out_index,
    _set_invocation_id,
    _set_namespace_prefix,
)
from openarmature.observability.diagnostics import STRUCTURED_OUTPUT_SCHEMA_NOT_HONORED, event_name_of
from openarmature.observability.metadata import set_invocation_metadata

_DispatchToken = Token[Callable[[ObserverEvent], None] | None]

# ---------------------------------------------------------------------------
# Per-role message construction (Pydantic-on-Message layer)
# ---------------------------------------------------------------------------


def test_system_message_empty_content_rejected() -> None:
    with pytest.raises(ValidationError):
        SystemMessage(content="")


def test_user_message_empty_content_rejected() -> None:
    with pytest.raises(ValidationError):
        UserMessage(content="")


def test_assistant_empty_content_without_tool_calls_rejected_at_the_boundary() -> None:
    # llm-provider §3: a Response cut short carries an empty assistant message,
    # so the type builds one, and complete()'s pre-send check rejects it.
    empty = AssistantMessage(content="")
    with pytest.raises(ProviderInvalidRequest, match="no content and no tool calls"):
        validate_message_list([UserMessage(content="hi"), empty, UserMessage(content="again")])


def test_assistant_empty_content_with_tool_calls_ok() -> None:
    # Content MAY be empty when tool_calls is non-empty per spec §3.
    msg = AssistantMessage(
        content="",
        tool_calls=[ToolCall(id="call_1", name="echo", arguments={"text": "hi"})],
    )
    assert msg.content == ""
    assert msg.tool_calls is not None
    assert msg.tool_calls[0].id == "call_1"


def test_tool_message_construction_does_not_check_id_match() -> None:
    # Per spec §3 "Validation timing": the per-message layer does NOT
    # check whether tool_call_id corresponds to an earlier assistant
    # ToolCall.id — that's the boundary check's job. So a ToolMessage
    # with a fabricated id is constructible on its own.
    msg = ToolMessage(content="result", tool_call_id="never-issued")
    assert msg.tool_call_id == "never-issued"


# ---------------------------------------------------------------------------
# Tool-call id verbatim preservation (spec §3 MUST NOT rewrite)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_id",
    [
        "call_abc123",
        "call_3f9c2c12-3a44-4f6a-9d2e-fbb12c0e2d77",  # uuid w/ hyphens
        "bifrost_abc-def",  # vendor-prefixed
        "TOOL/CALL/01",  # path-shaped
        "id with spaces",  # whitespace tolerated
        "",  # empty string — opaque correlator, no normalization
    ],
)
def test_tool_call_id_preserved_verbatim(raw_id: str) -> None:
    tc = ToolCall(id=raw_id, name="f", arguments={})
    assert tc.id == raw_id
    # And through Pydantic dump/load round trip — no normalizer should
    # change the id.
    dumped = tc.model_dump()
    assert dumped["id"] == raw_id
    rebuilt = ToolCall.model_validate(dumped)
    assert rebuilt.id == raw_id


# ---------------------------------------------------------------------------
# List-level boundary validation (validate_message_list)
# ---------------------------------------------------------------------------


def test_validate_empty_list_rejected() -> None:
    with pytest.raises(ProviderInvalidRequest, match="non-empty"):
        validate_message_list([])


def test_validate_first_message_must_be_system_or_user() -> None:
    with pytest.raises(ProviderInvalidRequest, match="first message MUST"):
        validate_message_list([AssistantMessage(content="hi")])


# The list ends on a user turn so the late system message is its only fault.
# Ending on the system message would let the last-message rule reject it,
# which is how a case can pass with the late-system check removed.
def test_validate_system_message_after_another_role_rejected() -> None:
    msgs = [
        SystemMessage(content="lead"),
        UserMessage(content="hi"),
        SystemMessage(content="surprise"),
        UserMessage(content="still here"),
    ]
    with pytest.raises(ProviderInvalidRequest, match="system message MUST come before"):
        validate_message_list(msgs)


def test_validate_accepts_several_leading_system_messages() -> None:
    validate_message_list(
        [SystemMessage(content="one"), SystemMessage(content="two"), UserMessage(content="hi")]
    )


def test_validate_last_message_must_be_user_or_tool() -> None:
    msgs = [
        UserMessage(content="hi"),
        AssistantMessage(content="hello"),
    ]
    with pytest.raises(ProviderInvalidRequest, match="last message"):
        validate_message_list(msgs)


def test_validate_tool_message_id_must_match_earlier_assistant() -> None:
    msgs = [
        UserMessage(content="run echo"),
        AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="call_real", name="echo", arguments={})],
        ),
        ToolMessage(content="ok", tool_call_id="call_FAKE"),
    ]
    with pytest.raises(ProviderInvalidRequest, match="does not match any earlier"):
        validate_message_list(msgs)


def test_validate_tool_message_id_matches_real_call_passes() -> None:
    msgs = [
        UserMessage(content="run echo"),
        AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="call_real", name="echo", arguments={})],
        ),
        ToolMessage(content="ok", tool_call_id="call_real"),
    ]
    validate_message_list(msgs)  # no raise


def test_validate_minimal_user_only_passes() -> None:
    validate_message_list([UserMessage(content="hi")])


def test_validate_system_then_user_passes() -> None:
    validate_message_list([SystemMessage(content="be helpful"), UserMessage(content="hi")])


# ---------------------------------------------------------------------------
# validate_tools — duplicate name rejection
# ---------------------------------------------------------------------------


def test_validate_tools_none_or_empty() -> None:
    validate_tools(None)
    validate_tools([])


def test_validate_tools_unique_names_pass() -> None:
    validate_tools(
        [
            Tool(name="a", description="", parameters={}),
            Tool(name="b", description="", parameters={}),
        ]
    )


def test_validate_tools_duplicate_names_rejected() -> None:
    with pytest.raises(ProviderInvalidRequest, match="duplicate tool name"):
        validate_tools(
            [
                Tool(name="echo", description="", parameters={}),
                Tool(name="echo", description="", parameters={}),
            ]
        )


# ---------------------------------------------------------------------------
# OpenAIProvider base_url validation
# ---------------------------------------------------------------------------


def test_openai_provider_rejects_v1_suffix() -> None:
    with pytest.raises(ValueError, match=r"base_url must not end with '/v1'"):
        OpenAIProvider(base_url="http://localhost:8090/v1", model="m", api_key="k")


def test_openai_provider_rejects_v1_suffix_with_trailing_slash() -> None:
    with pytest.raises(ValueError, match=r"base_url must not end with '/v1'"):
        OpenAIProvider(base_url="http://localhost:8090/v1/", model="m", api_key="k")


def test_openai_provider_rejects_openai_cloud_with_v1() -> None:
    # The motivating real-world case: api.openai.com/v1 is in the
    # OpenAI docs as the API endpoint, but for OpenAIProvider's
    # base_url the /v1 must be omitted.
    with pytest.raises(ValueError, match=r"base_url must not end with '/v1'"):
        OpenAIProvider(base_url="https://api.openai.com/v1", model="gpt-4", api_key="k")


def test_openai_provider_accepts_host_root() -> None:
    provider = OpenAIProvider(base_url="https://api.openai.com", model="gpt-4", api_key="k")
    assert provider.base_url == "https://api.openai.com"


def test_openai_provider_accepts_host_root_with_trailing_slash() -> None:
    provider = OpenAIProvider(base_url="http://localhost:8090/", model="m", api_key="k")
    assert provider.base_url == "http://localhost:8090"


def test_openai_provider_accepts_non_v1_path() -> None:
    # Proxy prefixes (Cloudflare AI Gateway, internal reverse proxies)
    # are intentional and left alone.
    provider = OpenAIProvider(
        base_url="https://gateway.example.com/openai-proxy",
        model="m",
        api_key="k",
    )
    assert provider.base_url == "https://gateway.example.com/openai-proxy"


def test_openai_provider_accepts_v1_in_middle_of_path() -> None:
    # Only a trailing /v1 is rejected — proxies that include /v1
    # somewhere mid-path are intentional.
    provider = OpenAIProvider(
        base_url="https://gateway.example.com/v1/openai-proxy",
        model="m",
        api_key="k",
    )
    assert provider.base_url == "https://gateway.example.com/v1/openai-proxy"


def test_openai_provider_rejects_v1_with_query_string() -> None:
    # The trailing slash on the path is followed by a query string,
    # so a URL-level rstrip("/") doesn't normalize it. The parsed
    # path's own trailing slash MUST be stripped before the suffix
    # check or this case slips through.
    with pytest.raises(ValueError, match=r"base_url must not end with '/v1'"):
        OpenAIProvider(base_url="https://host/v1/?token=abc", model="m", api_key="k")


def test_openai_provider_rejects_v1_with_fragment() -> None:
    # Same shape as the query-string case but with a URL fragment.
    with pytest.raises(ValueError, match=r"base_url must not end with '/v1'"):
        OpenAIProvider(base_url="https://host/v1/#frag", model="m", api_key="k")


# ---------------------------------------------------------------------------
# Error categories — canonical string contract + __cause__ preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "expected_category"),
    [
        (ProviderAuthentication, PROVIDER_AUTHENTICATION),
        (ProviderUnavailable, PROVIDER_UNAVAILABLE),
        (ProviderInvalidModel, PROVIDER_INVALID_MODEL),
        (ProviderModelNotLoaded, PROVIDER_MODEL_NOT_LOADED),
        (ProviderRateLimit, PROVIDER_RATE_LIMIT),
        (ProviderInvalidResponse, PROVIDER_INVALID_RESPONSE),
        (ProviderInvalidRequest, PROVIDER_INVALID_REQUEST),
    ],
)
def test_error_category_matches_canonical_string(cls: type[LlmProviderError], expected_category: str) -> None:
    err = cls("boom")
    assert err.category == expected_category


def test_provider_rate_limit_retry_after_accessor() -> None:
    err = ProviderRateLimit("429", retry_after=30.0)
    assert err.retry_after == 30.0
    bare = ProviderRateLimit("429")
    assert bare.retry_after is None


def test_error_cause_preserved() -> None:
    underlying = RuntimeError("wire failure")
    try:
        try:
            raise underlying
        except RuntimeError as exc:
            raise ProviderUnavailable("unreachable") from exc
    except ProviderUnavailable as out:
        assert out.__cause__ is underlying


# ---------------------------------------------------------------------------
# TRANSIENT_CATEGORIES — must match exactly the spec's transient set
# ---------------------------------------------------------------------------


def test_transient_categories_exact_set() -> None:
    assert TRANSIENT_CATEGORIES == frozenset(
        {
            PROVIDER_RATE_LIMIT,
            PROVIDER_UNAVAILABLE,
            PROVIDER_MODEL_NOT_LOADED,
        }
    )


def test_transient_categories_excludes_terminal_categories() -> None:
    for terminal in (
        PROVIDER_AUTHENTICATION,
        PROVIDER_INVALID_MODEL,
        PROVIDER_INVALID_REQUEST,
        PROVIDER_INVALID_RESPONSE,
    ):
        assert terminal not in TRANSIENT_CATEGORIES


# ---------------------------------------------------------------------------
# classify_http_error — wire-mapping table (spec §8.1.3)
# ---------------------------------------------------------------------------


def _wire_response(
    status: int, body: dict[str, object] | None = None, headers: dict[str, str] | None = None
) -> httpx.Response:
    """Build an httpx.Response with the given status/body/headers."""
    return httpx.Response(
        status,
        json=body if body is not None else {},
        headers=headers or {},
    )


def test_classify_401_to_authentication() -> None:
    err = classify_http_error(_wire_response(401))
    assert isinstance(err, ProviderAuthentication)


def test_classify_403_to_authentication() -> None:
    err = classify_http_error(_wire_response(403))
    assert isinstance(err, ProviderAuthentication)


def test_classify_400_to_invalid_request() -> None:
    err = classify_http_error(_wire_response(400))
    assert isinstance(err, ProviderInvalidRequest)


def test_classify_404_with_model_not_found_to_invalid_model() -> None:
    err = classify_http_error(
        _wire_response(
            404,
            {"error": {"code": "model_not_found", "message": "no such model"}},
        )
    )
    assert isinstance(err, ProviderInvalidModel)


def test_classify_404_without_model_marker_to_unavailable() -> None:
    err = classify_http_error(_wire_response(404))
    assert isinstance(err, ProviderUnavailable)


def test_classify_429_with_retry_after_to_rate_limit() -> None:
    err = classify_http_error(_wire_response(429, {"error": {"message": "slow down"}}, {"Retry-After": "30"}))
    assert isinstance(err, ProviderRateLimit)
    assert err.retry_after == 30.0


def test_classify_429_without_retry_after_to_rate_limit_no_value() -> None:
    err = classify_http_error(_wire_response(429))
    assert isinstance(err, ProviderRateLimit)
    assert err.retry_after is None


def test_classify_503_with_model_not_loaded_to_model_not_loaded() -> None:
    err = classify_http_error(
        _wire_response(
            503,
            {"error": {"type": "model_not_loaded", "message": "loading"}},
        )
    )
    assert isinstance(err, ProviderModelNotLoaded)


def test_classify_503_without_marker_to_unavailable() -> None:
    err = classify_http_error(_wire_response(503))
    assert isinstance(err, ProviderUnavailable)


def test_classify_500_to_unavailable() -> None:
    err = classify_http_error(_wire_response(500))
    assert isinstance(err, ProviderUnavailable)


def test_classify_502_to_unavailable() -> None:
    err = classify_http_error(_wire_response(502))
    assert isinstance(err, ProviderUnavailable)


def test_classify_504_to_unavailable() -> None:
    err = classify_http_error(_wire_response(504))
    assert isinstance(err, ProviderUnavailable)


# ---------------------------------------------------------------------------
# complete() input non-mutation (spec §5: "messages MUST NOT be mutated")
# ---------------------------------------------------------------------------


async def test_complete_does_not_mutate_messages_or_tools() -> None:
    """The input messages/tools list MUST NOT be mutated by complete().
    Snapshot the inputs (deep-copy via Pydantic round-trip), run a
    happy-path call, and assert the input objects remain equal to
    their pre-call snapshots after the call returns.
    """

    def _ok(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_ok),
    )
    try:
        messages = [
            SystemMessage(content="be helpful"),
            UserMessage(content="hello"),
        ]
        tools = [Tool(name="echo", description="", parameters={})]
        before_messages = [m.model_copy(deep=True) for m in messages]
        before_tools = [t.model_copy(deep=True) for t in tools]
        await provider.complete(messages, tools)
        # Same instances; same field values; lists not reordered or resized.
        assert len(messages) == len(before_messages)
        assert len(tools) == len(before_tools)
        for actual, expected in zip(messages, before_messages, strict=True):
            assert actual == expected
        for actual_t, expected_t in zip(tools, before_tools, strict=True):
            assert actual_t == expected_t
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# Usage counter handling (spec §6 / proposal 0101: a counter is a non-negative
# integer or null; a malformed wire counter is treated as NOT REPORTED -- nulled,
# never raised on, coerced, or clamped. The Usage model still forbids a negative
# passed directly; the wire parse nulls it before it reaches the model.)
# ---------------------------------------------------------------------------


def test_usage_negative_token_count_rejected_at_construction() -> None:
    with pytest.raises(ValidationError):
        Usage(prompt_tokens=-1, completion_tokens=0, total_tokens=0)


async def test_complete_malformed_usage_counter_is_not_reported() -> None:
    # 0101: a malformed counter (a negative prompt_tokens) is treated as not
    # reported -- nulled, not raised on. The sound counters stand, the record
    # stays present, and the verbatim value survives on raw.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": -5, "completion_tokens": 1, "total_tokens": 1}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        resp = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert resp.usage is not None
    assert resp.usage.prompt_tokens is None
    assert resp.usage.completion_tokens == 1
    assert resp.usage.total_tokens == 1
    # The verbatim malformed value is preserved on raw.
    assert resp.raw["usage"]["prompt_tokens"] == -5


async def test_complete_all_malformed_usage_counters_null_together() -> None:
    # 0101 / §6 null-together: every counter malformed -> a present record of
    # nulls (NOT a null record), so LlmCompletionEvent.usage can mirror it.
    # completion_tokens=True exercises the bool-is-not-a-counter exclusion.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": "abc", "completion_tokens": True, "total_tokens": -1}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        resp = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert resp.usage is not None
    assert resp.usage.prompt_tokens is None
    assert resp.usage.completion_tokens is None
    assert resp.usage.total_tokens is None


async def test_complete_malformed_usage_counter_is_not_coerced() -> None:
    # 0101: a numeric-string counter is not reported (null), never coerced --
    # a repaired counter is indistinguishable from a reported one.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": "12", "completion_tokens": 3, "total_tokens": 15}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        resp = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert resp.usage is not None
    assert resp.usage.prompt_tokens is None
    assert resp.usage.completion_tokens == 3
    assert resp.usage.total_tokens == 15


async def test_complete_malformed_total_tokens_is_nulled_addends_stand() -> None:
    # 0101: a malformed wire total_tokens is nulled while the sound addends stand.
    # NOTE (flagged for the batched release spec review): downstream the token-
    # budget helper (0083) DERIVES the total from prompt + completion when both
    # are reported (see test_token_budget_total_falls_back_to_prompt_plus_completion),
    # so a nulled-total budget bound is still evaluated against the derived sum.
    # 0101's "a nulled total means the total bound is not evaluated" reads, for
    # OpenAI's direct wire total, as possibly wanting NOT-evaluated here; python
    # cannot distinguish an absent wire total from a nulled malformed one (both
    # -> None). Reconcile against the 0101 total-bound fixture at the v0.107.0 bump.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": "garbage"}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        resp = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert resp.usage is not None
    assert resp.usage.total_tokens is None
    assert resp.usage.prompt_tokens == 10
    assert resp.usage.completion_tokens == 20


async def test_complete_malformed_usage_counter_logs_warning(caplog: Any) -> None:
    # 0101: a reported-but-malformed counter logs a single WARNING (a misbehaving
    # provider) while the call still succeeds, so a corrupt count is not silently
    # lost. The shared parser attributes it to the "llm provider" source.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": "bad", "completion_tokens": 1, "total_tokens": 1}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    with caplog.at_level(logging.WARNING):
        try:
            await provider.complete([UserMessage(content="hi")])
        finally:
            await provider.aclose()
    warnings = [r for r in caplog.records if "not a non-negative int" in r.getMessage()]
    assert len(warnings) == 1
    assert "llm provider reported a prompt_tokens" in caplog.text


# ---------------------------------------------------------------------------
# Usage cache-stat fields (proposal 0047 — llm-provider §6 extension)
# ---------------------------------------------------------------------------


def test_usage_cache_fields_default_to_none() -> None:
    # Backwards-compat: existing Usage constructions that don't pass
    # cache fields produce instances with cached_tokens = None and
    # cache_creation_tokens = None (the "not reported" state, distinct
    # from a "reported zero" value of 0).
    usage = Usage(prompt_tokens=1, completion_tokens=2, total_tokens=3)
    assert usage.cached_tokens is None
    assert usage.cache_creation_tokens is None


def test_usage_negative_cached_tokens_rejected_at_construction() -> None:
    with pytest.raises(ValidationError):
        Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cached_tokens=-1)


def test_usage_negative_cache_creation_tokens_rejected_at_construction() -> None:
    with pytest.raises(ValidationError):
        Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cache_creation_tokens=-1)


def _make_openai_response_with_usage(usage_body: dict[str, object]) -> httpx.MockTransport:
    """Build a MockTransport returning a minimal Chat Completions
    response with the given ``usage`` body. Helper for the cache-stat
    end-to-end tests below.
    """

    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": usage_body,
            },
        )

    return httpx.MockTransport(_handler)


async def test_complete_sources_cached_tokens_from_nested_prompt_tokens_details() -> None:
    # Cache-hit reported with a positive value. Spec §8.1.2: the
    # OpenAI-compat mapping sources cached_tokens from
    # usage.prompt_tokens_details.cached_tokens.
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 75},
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        assert response.usage.cached_tokens == 75
        # cache_creation_tokens is not sourced by the OpenAI-compat
        # mapping per spec §8.1.2.
        assert response.usage.cache_creation_tokens is None
    finally:
        await provider.aclose()


async def test_complete_reports_zero_cached_tokens_distinct_from_absent() -> None:
    # The spec mandates the absent-vs-reported-zero distinction:
    # absent (None) means the provider didn't report; 0 means the
    # provider reported zero hits. Locks down the distinction.
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 0},
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        assert response.usage.cached_tokens == 0
    finally:
        await provider.aclose()


async def test_complete_cached_tokens_absent_when_prompt_tokens_details_missing() -> None:
    # Common pre-cache path: vLLM without --enable-prompt-tokens-details,
    # OpenAI responses pre-cache-support, etc. No prompt_tokens_details
    # nesting at all → cached_tokens stays None.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        assert response.usage.cached_tokens is None
    finally:
        await provider.aclose()


async def test_complete_cached_tokens_absent_when_nested_key_missing() -> None:
    # Defensive: prompt_tokens_details dict exists (provider may report
    # other details there, e.g., audio_tokens) but cached_tokens is
    # absent within it. Sourcing path stays defensive — no KeyError,
    # cached_tokens stays None.
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"audio_tokens": 0},
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        assert response.usage.cached_tokens is None
    finally:
        await provider.aclose()


async def test_complete_excludes_unset_cached_tokens_when_wire_did_not_report() -> None:
    # When the wire response doesn't carry prompt_tokens_details (or
    # carries it without a cached_tokens key), the parser leaves the
    # Pydantic field unset. model_dump(exclude_unset=True) then omits
    # cached_tokens entirely, giving downstream consumers a clean
    # wire-shape projection. Attribute access still returns None per
    # the spec's absent-vs-reported distinction.
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        assert response.usage.cached_tokens is None
        dumped = response.usage.model_dump(exclude_unset=True)
        assert "cached_tokens" not in dumped
        # Conversely, when the wire DID report (covered separately
        # above), the field IS set and appears in the projection.
    finally:
        await provider.aclose()


async def test_complete_includes_cached_tokens_in_exclude_unset_dump_when_wire_reported() -> None:
    # Companion to the no-wire-report case above: when the wire reports
    # prompt_tokens_details.cached_tokens, the field IS marked set and
    # appears in model_dump(exclude_unset=True). Locks down the
    # bidirectional projection for downstream consumers.
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 75},
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        dumped = response.usage.model_dump(exclude_unset=True)
        assert dumped.get("cached_tokens") == 75
    finally:
        await provider.aclose()


async def test_complete_cached_tokens_absent_when_prompt_tokens_details_not_a_dict() -> None:
    # Defensive against malformed wire responses: if prompt_tokens_details
    # is a non-dict scalar / string / list, the isinstance guard in the
    # parser treats it as absent rather than crashing. cached_tokens
    # stays None.
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": "unexpected_shape",
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        response = await provider.complete([UserMessage(content="hi")])
        assert response.usage.cached_tokens is None
    finally:
        await provider.aclose()


async def test_complete_malformed_cached_tokens_is_not_reported() -> None:
    # 0101 out-of-scope note: cached_tokens follows the same not-reported rule
    # -- a negative (malformed) cache count is nulled, not raised on, and the
    # core counters stand.
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": -1},
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        resp = await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    assert resp.usage is not None
    assert resp.usage.cached_tokens is None
    assert resp.usage.prompt_tokens == 100
    assert resp.usage.completion_tokens == 20


async def test_complete_populates_cached_tokens_on_typed_event() -> None:
    # Proposal 0047: Response.usage.cached_tokens MUST flow onto the
    # typed LlmCompletionEvent's usage record so observers driving
    # §5.5.3.1 cache attribute emission have the cache stat available.
    # This locks the field at the provider-event boundary; the
    # conformance fixture 040 covers the end-to-end OTel span
    # attribute path.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": 42},
        }
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.usage is not None
    assert typed.usage.cached_tokens == 42
    # The OpenAI-compat mapping leaves cache_creation_tokens absent
    # per spec §8.1.2; verify the field stays None on the typed event.
    assert typed.usage.cache_creation_tokens is None


async def test_complete_leaves_cached_tokens_none_when_provider_silent() -> None:
    # Companion to the populated case: when the wire response omits
    # prompt_tokens_details, Response.usage.cached_tokens stays None
    # and the typed event's Usage record reflects that.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.usage is not None
    assert typed.usage.cached_tokens is None
    assert typed.usage.cache_creation_tokens is None


# RuntimeConfig.from_partial — Python ergonomic introduced alongside
# proposal 0032. Wire-layer null-skip already drops Nones; this just
# lets callers splat a partial dict without filtering at the call site.


def test_runtime_config_from_partial_drops_nones() -> None:

    config = RuntimeConfig.from_partial(temperature=0.7, max_tokens=None, top_p=0.9, seed=None)

    assert config.temperature == 0.7
    assert config.top_p == 0.9
    # max_tokens and seed default to None on a base RuntimeConfig, so
    # `is None` alone doesn't prove the drop. model_fields_set carries
    # only explicitly-set fields, so its absence proves from_partial
    # filtered the None kwargs before __init__ ran.
    assert "max_tokens" not in config.model_fields_set
    assert "seed" not in config.model_fields_set
    assert config.max_tokens is None
    assert config.seed is None


def test_runtime_config_from_partial_forwards_extras() -> None:
    # `from_partial` drops None-valued entries; it does not route undeclared
    # names. Extras reach the container the same way they do everywhere else,
    # so there is one spelling rather than two (0122).

    config = RuntimeConfig.from_partial(temperature=0.5, extras={"repetition_penalty": 1.05}, top_k=None)

    assert config.temperature == 0.5
    assert config.extras == {"repetition_penalty": 1.05}
    # The None-dropping is the whole job: an undeclared name whose value is
    # None is dropped before construction, where passing it directly raises.
    with pytest.raises(ValidationError):
        RuntimeConfig(top_k=None)  # type: ignore[call-arg]


def test_runtime_config_from_partial_empty() -> None:

    config = RuntimeConfig.from_partial()

    assert config.temperature is None
    assert config.frequency_penalty is None
    assert config.stop_sequences is None


def test_readiness_probe_unknown_mode_rejected_at_construction() -> None:
    # Literal type is a static hint, not a runtime guard. Unknown modes
    # would otherwise silently no-op both dispatch branches in ready()
    # and report ready, so reject at construction.
    with pytest.raises(ValueError, match="readiness_probe must be one of"):
        OpenAIProvider(
            base_url="http://test",
            model="m",
            api_key="k",
            readiness_probe="bogus",  # pyright: ignore[reportArgumentType]
        )


# ---------------------------------------------------------------------------
# ready() readiness_probe modes
# ---------------------------------------------------------------------------
# Verifies the v0.12.0 default-flip: chat_completions is the strict probe
# (actually exercises inference), models is the opt-in catalog-only probe,
# both runs catalog then chat. Conformance fixture 007 owns the catalog-only
# semantics — these tests cover the new wire paths and the dispatch.


async def test_ready_chat_completions_200_passes() -> None:
    def _ok(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "."},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_ok),
    )
    try:
        await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_chat_completions_405_surfaces_unavailable() -> None:
    # The Bifrost-style proxy case: the catalog endpoint may answer 200
    # (which the older default probe accepted), but POST /v1/chat/completions
    # returns 405 because the proxy doesn't actually serve completions.
    # classify_http_error routes 405 through ProviderUnavailable.
    def _405(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(405, json={"error": {"message": "method not allowed"}})

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_405),
    )
    try:
        with pytest.raises(ProviderUnavailable):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_chat_completions_401_surfaces_authentication() -> None:
    def _401(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_401),
    )
    try:
        with pytest.raises(ProviderAuthentication):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_chat_completions_404_model_not_found_surfaces_invalid_model() -> None:
    def _404(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": {"code": "model_not_found", "message": "no such model 'm'"}},
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_404),
    )
    try:
        with pytest.raises(ProviderInvalidModel):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_both_runs_catalog_then_chat() -> None:
    # The both-mode contract: catalog probe first (so catalog-only failures
    # short-circuit before the billable chat call), then chat probe. This
    # test verifies both endpoints get hit in order on the happy path.
    seen: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        if req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "m", "object": "model"}]},
            )
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "."},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_handler),
        readiness_probe="both",
    )
    try:
        await provider.ready()
    finally:
        await provider.aclose()
    assert seen == ["/v1/models", "/v1/chat/completions"]


async def test_ready_both_catalog_missing_model_short_circuits() -> None:
    # When catalog returns 200 but the bound model isn't in the list, the
    # catalog probe MUST raise ProviderInvalidModel before any chat call.
    # The single ``seen``-tracking handler answers any path with the catalog
    # JSON, so a leaked chat call would silently 200; the real proof of
    # short-circuit is the seen == ["/v1/models"] assertion at the bottom.
    seen: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": "other-model", "object": "model"}],
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_handler),
        readiness_probe="both",
    )
    try:
        with pytest.raises(ProviderInvalidModel):
            await provider.ready()
    finally:
        await provider.aclose()
    assert seen == ["/v1/models"]


async def test_ready_models_mode_still_hits_catalog() -> None:
    # Explicit opt-in to the old default. Verifies the dispatch routes
    # models-mode through the catalog endpoint and ignores the chat path.
    seen: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        return httpx.Response(
            200,
            json={"object": "list", "data": [{"id": "m", "object": "model"}]},
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_handler),
        readiness_probe="models",
    )
    try:
        await provider.ready()
    finally:
        await provider.aclose()
    assert seen == ["/v1/models"]


async def test_ready_models_429_surfaces_rate_limit() -> None:
    # The catalog probe routes non-200 through classify_http_error, so
    # 429 with a Retry-After lands as ProviderRateLimit carrying the
    # parsed delay. Pre-refactor _probe_models would have flattened this
    # to ProviderUnavailable.
    def _429(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "30"},
            json={"error": {"message": "rate limited"}},
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_429),
        readiness_probe="models",
    )
    try:
        with pytest.raises(ProviderRateLimit) as excinfo:
            await provider.ready()
    finally:
        await provider.aclose()
    assert excinfo.value.retry_after == 30.0


async def test_ready_models_503_model_not_loaded_surfaces_canonical_category() -> None:
    # 503 with a model-not-loaded marker now lands as
    # ProviderModelNotLoaded on the catalog probe too, not the previous
    # generic ProviderUnavailable.
    def _503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": {"type": "model_not_loaded", "message": "model is not loaded yet"}},
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_503),
        readiness_probe="models",
    )
    try:
        with pytest.raises(ProviderModelNotLoaded):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_both_catalog_200_chat_405_surfaces_unavailable() -> None:
    # The actual Bifrost case via ``both`` mode: catalog probe sees 200 from
    # ``/v1/models`` with the bound model present, then the chat probe gets
    # 405. classify_http_error routes 405 to ProviderUnavailable. This is
    # the failure shape ``both`` mode is meant to surface that the catalog-
    # only probe missed.
    seen: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        if req.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "m", "object": "model"}]},
            )
        return httpx.Response(405, json={"error": {"message": "method not allowed"}})

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_handler),
        readiness_probe="both",
    )
    try:
        with pytest.raises(ProviderUnavailable):
            await provider.ready()
    finally:
        await provider.aclose()
    assert seen == ["/v1/models", "/v1/chat/completions"]


async def test_ready_chat_completions_network_error_surfaces_unavailable() -> None:
    # httpx network-layer failures (ConnectError, ReadTimeout, etc.) on the
    # chat probe wrap into ProviderUnavailable, same as on the catalog
    # probe. Fixture 007's network_failure case covers the catalog side;
    # this covers the chat-probe side that the catalog fixture can't reach
    # under the new default.
    def _raises(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_raises),
    )
    try:
        with pytest.raises(ProviderUnavailable, match="connection refused"):
            await provider.ready()
    finally:
        await provider.aclose()


@pytest.mark.parametrize("call", ["models_probe", "chat_probe", "complete"])
async def test_a_transport_error_without_a_message_is_named_by_its_type(call: str) -> None:
    # httpx often raises a timeout with an empty message, and a blank
    # ProviderUnavailable says nothing about what failed.
    def _raises(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("")

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_raises),
        readiness_probe="chat_completions" if call == "chat_probe" else "models",
    )
    try:
        with pytest.raises(ProviderUnavailable) as info:
            if call == "complete":
                await provider.complete([UserMessage(content="go")])
            else:
                await provider.ready()
    finally:
        await provider.aclose()
    assert str(info.value) == "ConnectTimeout"


async def test_ready_chat_completions_200_with_error_payload_surfaces_invalid_response() -> None:
    # The residual false-green class: a proxy returning 200 with an
    # error payload (no ``choices`` field) would pass a simple status
    # check but indicates a deeply broken inference path. The chat probe
    # now parses the response shape so this fails with
    # ProviderInvalidResponse rather than reporting ready.
    def _200_error(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "something is wrong"})

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_200_error),
    )
    try:
        with pytest.raises(ProviderInvalidResponse):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_chat_completions_200_with_non_json_body_surfaces_invalid_response() -> None:
    # Same false-green class, JSON-parse leg: a proxy returning 200 with
    # a non-JSON body (HTML error page, plain text) must not pass.
    def _200_html(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<html>error</html>", headers={"content-type": "text/html"})

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_200_html),
    )
    try:
        with pytest.raises(ProviderInvalidResponse, match="non-JSON"):
            await provider.ready()
    finally:
        await provider.aclose()


async def test_ready_chat_completions_503_model_not_loaded() -> None:
    # 503 with a model-not-loaded body routes through classify_http_error
    # to ProviderModelNotLoaded. Covered indirectly by the classifier's
    # own tests, but a single test here pins the dispatch from the chat
    # probe specifically.
    def _503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": {"type": "model_not_loaded", "message": "model is not loaded yet"}},
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_503),
    )
    try:
        with pytest.raises(ProviderModelNotLoaded):
            await provider.ready()
    finally:
        await provider.aclose()


# ---------------------------------------------------------------------------
# LlmCompletionEvent dual-emit (proposal 0049)
# ---------------------------------------------------------------------------


def _collecting_dispatch() -> tuple[list[ObserverEvent], _DispatchToken]:
    """Install a collecting dispatch callback into the
    ``current_dispatch`` ContextVar and return ``(events, token)``.
    The caller is responsible for resetting the token in a try/finally.
    """
    events: list[ObserverEvent] = []

    def _dispatch(event: ObserverEvent) -> None:
        events.append(event)

    token = _set_active_dispatch(_dispatch)
    return events, token


def _release_dispatch(token: _DispatchToken) -> None:
    from openarmature.observability.correlation import _reset_active_dispatch

    _reset_active_dispatch(token)


async def test_complete_success_emits_only_typed_event() -> None:
    # v0.13.0 dropped the success-side sentinel emission. The provider
    # now emits a single typed LlmCompletionEvent on success; no
    # sentinel NodeEvent pair (started or completed) fires for
    # successful calls. External observers consuming LLM events on
    # the success path MUST filter via isinstance(event,
    # LlmCompletionEvent).
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    node_events = [e for e in events if isinstance(e, NodeEvent)]
    typed_events = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert node_events == []
    assert len(typed_events) == 1


async def test_complete_failure_emits_typed_llm_failed_event_only() -> None:
    # Per proposal 0058: failures emit a typed LlmFailedEvent on the
    # observer queue ALONGSIDE the exception (the exception still
    # raises out of complete() — caller-side flow unchanged). Per
    # proposal 0049 §3 alternative 3: LlmCompletionEvent stays
    # success-only — no LlmCompletionEvent fires on failure. v0.13.0
    # dropped sentinel-namespace NodeEvent emission for LLM events
    # entirely; no NodeEvent fires on success OR failure.

    def _503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "down"}})

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_503)
    )
    try:
        with pytest.raises(ProviderUnavailable):
            await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    node_events = [e for e in events if isinstance(e, NodeEvent)]
    completion_events = [e for e in events if isinstance(e, LlmCompletionEvent)]
    failed_events = [e for e in events if isinstance(e, LlmFailedEvent)]
    assert node_events == []
    assert completion_events == []
    assert len(failed_events) == 1
    assert failed_events[0].error_category == "provider_unavailable"
    assert failed_events[0].error_type == "ProviderUnavailable"
    # Proposal 0082: the response-side surface is null for a non-structured
    # (no-response) failure category.
    assert failed_events[0].output_content is None
    assert failed_events[0].finish_reason is None
    assert failed_events[0].usage is None
    assert failed_events[0].response_id is None
    assert failed_events[0].response_model is None


async def test_complete_structured_output_failure_event_carries_response_surface() -> None:
    # Proposal 0082: a structured_output_invalid failure is a completion
    # whose validation gate failed, so the LlmFailedEvent carries the
    # response-side surface (finish_reason for retry triage, output_content,
    # usage, response identity), and error_message carries the failing
    # locator (the error_message) rather than just the terse summary.

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": False,
    }

    def _handler(_req: httpx.Request) -> httpx.Response:
        # Valid JSON missing the required 'age' -> schema-validation failure,
        # finish_reason "stop" (a clean-finish malformed output, not a truncation).
        return httpx.Response(
            200,
            json={
                "id": "cc-xyz",
                "object": "chat.completion",
                "model": "gpt-test-v2",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"name": "Alice"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            },
        )

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        with pytest.raises(StructuredOutputInvalid) as excinfo:
            await provider.complete([UserMessage(content="hi")], response_schema=schema)
    finally:
        await provider.aclose()
        _release_dispatch(token)

    failed = [e for e in events if isinstance(e, LlmFailedEvent)]
    assert len(failed) == 1
    ev = failed[0]
    assert ev.error_category == "structured_output_invalid"
    assert ev.finish_reason == "stop"
    assert ev.output_content == '{"name": "Alice"}'
    assert ev.usage is not None
    assert ev.usage.completion_tokens == 8
    assert ev.response_id == "cc-xyz"
    assert ev.response_model == "gpt-test-v2"
    # error_message carries the failing-field locator, not just the terse
    # category summary (proposal 0082).
    assert "age" in ev.error_message
    assert str(excinfo.value) in ev.error_message
    assert ev.error_message != str(excinfo.value)


def test_structured_output_builder_mirrors_empty_content() -> None:
    # graph-engine §6: the failed event mirrors the error's output_content, ""
    # included (a response cut short with no content). The observers omit an
    # empty output themselves.

    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k")
    exc = StructuredOutputInvalid(
        "empty content", response_schema={}, output_content="", error_message="empty"
    )
    event = provider._build_llm_failed_event(  # noqa: SLF001
        exc,
        latency_ms=1.0,
        call_id="cc",
        request=_EventRequest(input_messages=[], request_params={}, request_extras={}),
        active_prompt=None,
        active_prompt_group=None,
        token_budget=None,
    )
    assert event.error_category == "structured_output_invalid"
    assert event.output_content == ""


async def test_a_refusal_beside_tool_calls_leaves_the_message_as_sent() -> None:
    # The refusal rule applies only to a message with no tool calls, and fixture
    # 083 has no case with both. Killed by dropping the tool-calls check.
    def _refusal_with_tool_call(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cc-refusal",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": "I can't help with that.",
                            "tool_calls": [
                                {
                                    "id": "call_a",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": "{}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_refusal_with_tool_call),
    )
    try:
        response = await provider.complete(
            [UserMessage(content="Look it up.")], tools=[Tool(name="lookup", description="", parameters={})]
        )
    finally:
        await provider.aclose()
    assert response.finish_reason == "tool_calls"
    assert response.message.content == ""
    assert [call.name for call in response.message.tool_calls or []] == ["lookup"]


async def test_a_refusal_replaces_content_sent_beside_it() -> None:
    # The refusal is the content even when OpenAI also sent some, and fixture 083
    # sends none. Killed by applying the refusal only to empty content.
    def _refusal_with_content(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cc-refusal-content",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "partial",
                            "refusal": "I can't help with that.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_refusal_with_content),
    )
    try:
        response = await provider.complete([UserMessage(content="Generate the record.")])
    finally:
        await provider.aclose()
    assert response.finish_reason == "content_filter"
    assert response.message.content == "I can't help with that."
    assert response.raw["choices"][0]["message"]["content"] == "partial"


@pytest.mark.parametrize("message", [None, [], "text"])
async def test_a_malformed_message_raises_provider_invalid_response(message: object) -> None:
    # The refusal check reads the message before it is parsed, so it has to sit
    # inside the parse's guard. Killed by moving the check out of the try.
    def _malformed(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cc-malformed",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_malformed),
    )
    try:
        with pytest.raises(ProviderInvalidResponse):
            await provider.complete([UserMessage(content="Say hello.")])
    finally:
        await provider.aclose()


async def test_complete_populates_output_tool_calls_on_typed_events() -> None:
    # Proposal 0076: provider.complete() populates output_tool_calls
    # (the ToolCall records) on BOTH the terminal LlmCompletionEvent and
    # the per-attempt LlmRetryAttemptEvent — the source the OTel
    # observer renders the §5.5.1 / §5.5.10 output tool-call attributes
    # from. The per-attempt event drives the LLM span; the terminal
    # event carries the field for spec-conformance + the Langfuse path.
    def _tool_call_response(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cc-0076",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_a",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                                },
                                {
                                    "id": "call_b",
                                    "type": "function",
                                    "function": {"name": "get_time", "arguments": '{"tz": "EST"}'},
                                },
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 8, "completion_tokens": 12, "total_tokens": 20},
            },
        )

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_tool_call_response)
    )
    try:
        await provider.complete([UserMessage(content="weather and time?")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    completion = next(e for e in events if isinstance(e, LlmCompletionEvent))
    attempt = next(e for e in events if isinstance(e, LlmRetryAttemptEvent))
    # output_content is None on a tool-call-only response; the calls
    # live in output_tool_calls instead.
    assert completion.output_content is None
    for ev in (completion, attempt):
        assert [tc.name for tc in ev.output_tool_calls] == ["get_weather", "get_time"]
        assert [tc.id for tc in ev.output_tool_calls] == ["call_a", "call_b"]
        assert ev.output_tool_calls[0].arguments == {"city": "NYC"}


# ---------------------------------------------------------------------------
# Call-level retry (proposal 0050)
# ---------------------------------------------------------------------------


def _ok_chat_completion() -> dict[str, object]:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def _fail_n_then_ok(calls: list[int], fail_count: int) -> Callable[[httpx.Request], httpx.Response]:
    def handler(_req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] <= fail_count:
            return httpx.Response(503, json={"error": {"message": "down"}})
        return httpx.Response(200, json=_ok_chat_completion())

    return handler


async def test_call_level_retry_succeeds_after_transient() -> None:
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_fail_n_then_ok(calls, fail_count=1)),
    )
    try:
        response = await provider.complete(
            [UserMessage(content="hi")],
            retry=RetryConfig(max_attempts=2, backoff=deterministic_backoff(0)),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    # One transient failure then success: the wire call was retried.
    assert calls[0] == 2
    assert response.message.content == "ok"
    # Terminal-only: one LlmCompletionEvent, no LlmFailedEvent for the
    # intermediate transient attempt.
    assert len([e for e in events if isinstance(e, LlmCompletionEvent)]) == 1
    assert [e for e in events if isinstance(e, LlmFailedEvent)] == []


async def test_call_level_retry_exhaustion_emits_one_failed_event() -> None:
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_fail_n_then_ok(calls, fail_count=99)),
    )
    try:
        with pytest.raises(ProviderUnavailable):
            await provider.complete(
                [UserMessage(content="hi")],
                retry=RetryConfig(max_attempts=3, backoff=deterministic_backoff(0)),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    # Exhausted all 3 attempts, then propagated. Terminal-only: one
    # LlmFailedEvent (not one per attempt), no LlmCompletionEvent.
    assert calls[0] == 3
    assert [e for e in events if isinstance(e, LlmCompletionEvent)] == []
    assert len([e for e in events if isinstance(e, LlmFailedEvent)]) == 1


async def test_call_level_retry_skips_non_transient() -> None:
    calls = [0]
    events, token = _collecting_dispatch()

    def _400(_req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        return httpx.Response(400, json={"error": {"message": "bad"}})

    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_400)
    )
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="hi")],
                retry=RetryConfig(max_attempts=5, backoff=deterministic_backoff(0)),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    # provider_invalid_request is non-transient: no retry, single attempt.
    assert calls[0] == 1
    assert len([e for e in events if isinstance(e, LlmFailedEvent)]) == 1


async def test_call_level_retry_invokes_on_retry_per_attempt() -> None:
    calls = [0]
    retries: list[tuple[str, int]] = []

    async def _on_retry(exc: Exception, attempt: int) -> None:
        retries.append((type(exc).__name__, attempt))

    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_fail_n_then_ok(calls, fail_count=2)),
    )
    try:
        await provider.complete(
            [UserMessage(content="hi")],
            retry=RetryConfig(max_attempts=3, backoff=deterministic_backoff(0), on_retry=_on_retry),
        )
    finally:
        await provider.aclose()

    # Two transient failures then success: on_retry fires once per
    # retried attempt (before each backoff), with the 0-based index.
    assert calls[0] == 3
    assert retries == [("ProviderUnavailable", 0), ("ProviderUnavailable", 1)]


# ---------------------------------------------------------------------------
# Per-attempt request override (proposal 0095a)
# ---------------------------------------------------------------------------


def _capture_then_ok(bodies: list[dict[str, Any]], calls: list[int], fail_count: int):  # type: ignore[no-untyped-def]
    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        calls[0] += 1
        if calls[0] <= fail_count:
            return httpx.Response(503, json={"error": {"message": "down"}})
        return httpx.Response(200, json=_ok_chat_completion())

    return handler


async def test_call_level_retry_per_attempt_override_varies_sampling() -> None:
    # Proposal 0095a: the per-attempt override varies the outbound request's
    # sampling on RETRIES only. Attempt 0 uses the base config; retry i applies
    # override[i]. Non-overridden base fields (top_p) carry through every
    # attempt. The caller's config is never mutated, and each retry attempt
    # event carries retry_reason="transient" (None on the base attempt).
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_capture_then_ok(bodies, calls, fail_count=2)),
    )
    base_config = RuntimeConfig(temperature=0.0, top_p=0.9)
    try:
        await provider.complete(
            [UserMessage(content="go")],
            config=base_config,
            retry=LlmRetryConfig(
                max_attempts=3,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(temperature=0.3), RuntimeConfig(temperature=0.6)],
            ),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    assert [b.get("temperature") for b in bodies] == [0.0, 0.3, 0.6]
    # Non-overridden base field survives the merge on every attempt.
    assert [b.get("top_p") for b in bodies] == [0.9, 0.9, 0.9]
    # §5 immutability: the caller's config object is untouched.
    assert base_config.temperature == 0.0
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [e.retry_reason for e in attempts] == [None, "transient", "transient"]


async def test_call_level_retry_per_attempt_override_last_entry_carries_forward() -> None:
    # Proposal 0095a: when the override schedule is shorter than the retry
    # count, the last entry carries forward.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_capture_then_ok(bodies, calls, fail_count=2)),
    )
    try:
        await provider.complete(
            [UserMessage(content="go")],
            config=RuntimeConfig(temperature=0.0),
            retry=LlmRetryConfig(
                max_attempts=3,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(temperature=0.5)],  # one entry, two retries
            ),
        )
    finally:
        await provider.aclose()

    # retry 1 applies override[0] (0.5); retry 2 (schedule exhausted) carries it forward.
    assert [b.get("temperature") for b in bodies] == [0.0, 0.5, 0.5]


async def test_call_level_retry_empty_override_uses_base_config() -> None:
    # An empty per_attempt_override schedule applies no override: every attempt
    # replays the base config, same as a plain RetryConfig.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_capture_then_ok(bodies, calls, fail_count=1)),
    )
    try:
        await provider.complete(
            [UserMessage(content="go")],
            config=RuntimeConfig(temperature=0.4),
            retry=LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0), per_attempt_override=[]),
        )
    finally:
        await provider.aclose()

    assert [b.get("temperature") for b in bodies] == [0.4, 0.4]


# ---------------------------------------------------------------------------
# Structured-output reask (proposal 0095b)
# ---------------------------------------------------------------------------

_PERSON_SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}


def _person_completion(content: str) -> dict[str, object]:
    return {
        "id": "cc-reask",
        "object": "chat.completion",
        "model": "gpt-test",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


def _seq_handler(bodies: list[dict[str, Any]], calls: list[int], responses: list[tuple[int, str]]):  # type: ignore[no-untyped-def]
    # responses: (status, content). 200 -> a chat completion with `content`;
    # any other status -> a transient-shaped error body.
    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        status, content = responses[calls[0]]
        calls[0] += 1
        if status != 200:
            return httpx.Response(status, json={"error": {"message": "down"}})
        return httpx.Response(200, json=_person_completion(content))

    return handler


async def test_reask_corrects_on_retry() -> None:
    # Proposal 0095b (062): a structured_output_invalid on attempt 0 with a reask
    # builder appends the model's raw output (assistant) + the builder's exact
    # correction (user) and retries; attempt 1 validates.
    from openarmature.llm import LlmRetryConfig

    def reask(exc: Any) -> str:
        return f"Your previous output {exc.output_content} was invalid. Return corrected JSON."

    bodies: list[dict[str, Any]] = []
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler(bodies, calls, [(200, '{"name":"Alice"}'), (200, '{"name":"Alice","age":30}')])
        ),
    )
    caller_messages = [UserMessage(content="Generate a person record.")]
    try:
        resp = await provider.complete(
            caller_messages,
            response_schema=_PERSON_SCHEMA,
            retry=LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0), reask=reask),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    assert resp.message.content == '{"name":"Alice","age":30}'
    # Attempt 0 sends only the caller's message; the reask retry appends the
    # model's raw output (assistant, exact) then the builder's correction (user).
    assert bodies[0]["messages"][-1] == {"role": "user", "content": "Generate a person record."}
    assert bodies[1]["messages"][-2] == {"role": "assistant", "content": '{"name":"Alice"}'}
    assert bodies[1]["messages"][-1] == {
        "role": "user",
        "content": 'Your previous output {"name":"Alice"} was invalid. Return corrected JSON.',
    }
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [e.retry_reason for e in attempts] == [None, "reask"]
    # The caller's messages are never mutated.
    assert caller_messages == [UserMessage(content="Generate a person record.")]


async def test_reask_off_by_default_raises_without_retry() -> None:
    # Proposal 0095b (064): absent a reask builder, structured_output_invalid is
    # non-transient and raises on attempt 0 -- the loop does not iterate even
    # with max_attempts=2, so the second response is never consumed.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler(bodies, calls, [(200, '{"name":"Cara"}'), (200, '{"name":"Cara","age":9}')])
        ),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="go")],
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0)),
            )
    finally:
        await provider.aclose()
    assert calls[0] == 1  # only one attempt issued; second response never consumed


async def test_reask_budget_exhausted_raises_final() -> None:
    # Proposal 0095b (063): reask consumes the max_attempts budget; when
    # exhausted with every attempt invalid, the final structured_output_invalid
    # propagates.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler(bodies, calls, [(200, '{"name":"Bob"}'), (200, '{"name":"Bob"}')])
        ),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="go")],
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(
                    max_attempts=2, backoff=deterministic_backoff(0), reask=lambda e: "fix it"
                ),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)
    assert calls[0] == 2
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [e.retry_reason for e in attempts] == [None, "reask"]


async def test_reask_composes_with_override_and_accumulates() -> None:
    # Proposal 0095b (065): reask composes with a per-attempt override, and the
    # transcript accumulates across reask retries. Two DIFFERENT invalid outputs
    # then a valid one -> attempt 2 carries both prior (assistant + user) pairs.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler(
                bodies,
                calls,
                [
                    (200, '{"name":"Dan"}'),
                    (200, '{"name":"Dan","age":"forty"}'),
                    (200, '{"name":"Dan","age":40}'),
                ],
            )
        ),
    )
    try:
        resp = await provider.complete(
            [UserMessage(content="go")],
            config=RuntimeConfig(temperature=0.0),
            response_schema=_PERSON_SCHEMA,
            retry=LlmRetryConfig(
                max_attempts=3,
                backoff=deterministic_backoff(0),
                reask=lambda e: f"fix {e.output_content}",
                per_attempt_override=[RuntimeConfig(temperature=0.3), RuntimeConfig(temperature=0.6)],
            ),
        )
    finally:
        await provider.aclose()

    assert resp.message.content == '{"name":"Dan","age":40}'
    # Sampling escalates per attempt (override composes with reask).
    assert [b.get("temperature") for b in bodies] == [0.0, 0.3, 0.6]
    # Attempt 2's transcript accumulates BOTH corrective pairs (4 appended msgs).
    roles = [m["role"] for m in bodies[2]["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert bodies[2]["messages"][1]["content"] == '{"name":"Dan"}'
    assert bodies[2]["messages"][3]["content"] == '{"name":"Dan","age":"forty"}'


async def test_reask_transient_interleave_carries_transcript() -> None:
    # Proposal 0095b (066): a reask retry (attempt 1) then a transient retry
    # (attempt 2). The transient retry re-sends the accumulated transcript
    # unchanged (appends nothing); retry_reason distinguishes the two.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler(
                bodies, calls, [(200, '{"name":"Eve"}'), (503, ""), (200, '{"name":"Eve","age":50}')]
            )
        ),
    )
    try:
        resp = await provider.complete(
            [UserMessage(content="go")],
            response_schema=_PERSON_SCHEMA,
            retry=LlmRetryConfig(
                max_attempts=3, backoff=deterministic_backoff(0), reask=lambda e: f"fix {e.output_content}"
            ),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    assert resp.message.content == '{"name":"Eve","age":50}'
    # The transient retry (attempt 2) sends the EXACT SAME messages as the reask
    # retry (attempt 1) -- it appends no new pair.
    assert bodies[1]["messages"] == bodies[2]["messages"]
    assert bodies[1]["messages"][-2] == {"role": "assistant", "content": '{"name":"Eve"}'}
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [e.retry_reason for e in attempts] == [None, "reask", "transient"]


def test_reask_append_pair_appends_fresh_assistant() -> None:
    # Proposal 0095b: a reask appends the model's raw output as a fresh
    # assistant message, then the correction as a user message. Proposal 0110
    # removed the prefill-continuation branch (unreachable: §3 rejects the
    # assistant-last input it needed), so the helper is always append-only.
    appended = OpenAIProvider._append_reask_pair([UserMessage(content="go")], '{"name":"Al"}', "fix it")
    assert appended == [
        UserMessage(content="go"),
        AssistantMessage(content='{"name":"Al"}'),
        UserMessage(content="fix it"),
    ]

    # The input list + message objects are never mutated.
    original = [UserMessage(content="go")]
    OpenAIProvider._append_reask_pair(original, "X", "Y")
    assert original == [UserMessage(content="go")]


def _reask_returns_none(_exc: Any) -> Any:
    return None


def _reask_raises(_exc: Any) -> Any:
    raise KeyError("template placeholder missing")


@pytest.mark.parametrize(
    "bad_reask",
    [
        pytest.param(_reask_returns_none, id="returns_none"),
        pytest.param(_reask_raises, id="raises"),
    ],
)
async def test_reask_builder_failure_surfaces_original_error(bad_reask: Any) -> None:
    # Adversarial-review finding: the reask builder is caller code and is not
    # exception-isolated. A builder that returns a non-str or raises MUST NOT
    # leak a non-§7 error; the original structured_output_invalid re-raises
    # through the terminal path, so exactly one terminal LlmFailedEvent fires.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler(bodies, calls, [(200, '{"name":"Al"}'), (200, '{"name":"Al"}')])
        ),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="go")],
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0), reask=bad_reask),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    terminal = [type(e).__name__ for e in events if isinstance(e, LlmCompletionEvent | LlmFailedEvent)]
    assert terminal == ["LlmFailedEvent"]
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.error_category == "structured_output_invalid"


async def test_per_attempt_override_none_field_inherits_base() -> None:
    # Adversarial-review finding: an override field explicitly set to None
    # inherits the base (per §6 null-skip), rather than clearing it to null.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = [0]
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_capture_then_ok(bodies, calls, fail_count=1)),
    )
    try:
        await provider.complete(
            [UserMessage(content="go")],
            config=RuntimeConfig(temperature=0.0, top_p=0.9),
            retry=LlmRetryConfig(
                max_attempts=2,
                backoff=deterministic_backoff(0),
                # temperature=None must INHERIT base 0.0, not clear it; max_tokens added.
                per_attempt_override=[RuntimeConfig(temperature=None, max_tokens=100)],
            ),
        )
    finally:
        await provider.aclose()

    assert bodies[1].get("temperature") == 0.0
    assert bodies[1].get("max_tokens") == 100
    assert bodies[1].get("top_p") == 0.9


async def test_call_level_retry_plain_config_replays_identically() -> None:
    # A plain RetryConfig (no per_attempt_override) preserves the byte-identical
    # replay: every attempt sends the base config unchanged.

    bodies: list[dict[str, Any]] = []
    calls = [0]
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_capture_then_ok(bodies, calls, fail_count=1)),
    )
    try:
        await provider.complete(
            [UserMessage(content="go")],
            config=RuntimeConfig(temperature=0.2),
            retry=RetryConfig(max_attempts=2, backoff=deterministic_backoff(0)),
        )
    finally:
        await provider.aclose()

    assert [b.get("temperature") for b in bodies] == [0.2, 0.2]


# ---------------------------------------------------------------------------
# The request each typed event describes (proposal 0126)
# ---------------------------------------------------------------------------

# Not strict: no additionalProperties: false, and "name" is not required.
_LOOSE_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}}


def _unreached(_req: httpx.Request) -> httpx.Response:
    raise AssertionError("the call is rejected before any request is sent")


@pytest.mark.parametrize(
    ("schema", "fallback", "path"),
    [
        pytest.param(_PERSON_SCHEMA, False, "native", id="strict"),
        pytest.param(_LOOSE_SCHEMA, False, "native_unenforced", id="not-strict"),
        pytest.param(_PERSON_SCHEMA, True, "prompt_augmentation", id="fallback"),
        pytest.param(None, False, None, id="no-schema"),
    ],
)
async def test_events_report_the_structured_output_path(
    schema: dict[str, Any] | None, fallback: bool, path: str | None
) -> None:
    # graph-engine §6 and llm-provider §8.1.5: the path follows the strict flag
    # the request carried. The wire flag is asserted beside the path so the two
    # cannot drift: flipping either one alone fails the first two cases.
    bodies: list[dict[str, Any]] = []
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_seq_handler(bodies, [0], [(200, '{"name":"Alice","age":30}')])),
        force_prompt_augmentation_fallback=fallback,
    )
    try:
        await provider.complete([UserMessage(content="go")], response_schema=schema)
    finally:
        await provider.aclose()
        _release_dispatch(token)

    attempt = next(e for e in events if isinstance(e, LlmRetryAttemptEvent))
    completion = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert attempt.structured_output_path == path
    assert completion.structured_output_path == path
    if path in ("native", "native_unenforced"):
        assert bodies[0]["response_format"]["json_schema"]["strict"] is (path == "native")
    else:
        assert "response_format" not in bodies[0]


async def test_a_call_rejected_before_sending_reports_no_path() -> None:
    # graph-engine §6: no request went out, so the path is null although a schema
    # was supplied, and the event describes the caller's request. The extras
    # response_format conflicts with the one the mapping manages (§8.1.5), which
    # only the body build detects. The same schema reports "native" once a
    # request is sent (the parametrized test above).
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_unreached)
    )
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="go")],
                config=RuntimeConfig(extras={"response_format": {"type": "json_object"}}),
                response_schema=_PERSON_SCHEMA,
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    assert not [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.error_category == "provider_invalid_request"
    assert failed.structured_output_path is None
    assert failed.input_messages == [{"role": "user", "content": "go"}]
    assert failed.request_extras == {"response_format": {"type": "json_object"}}


async def test_a_call_validation_rejects_reports_the_callers_list() -> None:
    # graph-engine §6: a call rejected before any request was sent reports the
    # caller's message list. Validation rejects this one, which ends on an
    # assistant message, before the schema or the body is looked at.
    #
    # Killed by rendering the caller's list after validation instead of before
    # it: the event then carries an empty list.
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_unreached)
    )
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="go"), AssistantMessage(content="partial")],
                config=RuntimeConfig(temperature=0.2),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.input_messages == [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "partial"},
    ]
    assert failed.request_params == {"temperature": 0.2}
    assert failed.structured_output_path is None


async def test_a_first_attempt_rejected_before_sending_reports_the_callers_list() -> None:
    # graph-engine §6: the fallback's request carries the schema directive, but
    # this one never went out, so the event reports the caller's list without
    # it. The base config sets temperature both as a field and as an extras key,
    # a collision only the body build detects (§8.1).
    #
    # Killed by recording the attempt's own request before the build on attempt
    # 0 as well as on a retry: the event then leads with the directive.
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_unreached),
        force_prompt_augmentation_fallback=True,
    )
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="go")],
                config=RuntimeConfig(temperature=0.2, extras={"temperature": 0.9}),
                response_schema=_PERSON_SCHEMA,
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.input_messages == [{"role": "user", "content": "go"}]
    assert failed.structured_output_path is None


async def test_a_retry_rejected_before_sending_reports_its_own_request() -> None:
    # Attempt 0 goes out on the base config. Attempt 1's override declares
    # temperature, which collides on the merge with the base's extras key of
    # that name (§8.1), so attempt 1 is rejected before sending. graph-engine §6
    # does not say which request this case describes. The event takes attempt
    # 1's, which holds both halves of the collision, with a null path, since
    # attempt 1 sent nothing.
    #
    # Not vacuous: attempt 0's event reports the base config and "native", so a
    # terminal event describing the last request sent fails every assertion on
    # it. Killed by not recording a retry's request before its body is built.
    from openarmature.llm import LlmRetryConfig

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "upstream"}})

    events, token = _collecting_dispatch()
    provider = _collision_provider(handler)
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="go")],
                config=RuntimeConfig(extras={"temperature": 0.9}),
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(
                    max_attempts=2,
                    backoff=deterministic_backoff(0),
                    per_attempt_override=[RuntimeConfig(temperature=0.3)],
                ),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [(a.request_params, a.structured_output_path) for a in attempts] == [({}, "native")]
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.request_params == {"temperature": 0.3}
    assert failed.request_extras == {"temperature": 0.9}
    assert failed.structured_output_path is None


async def test_each_attempt_and_the_call_describe_the_request_sent() -> None:
    # llm-provider §7.1 and graph-engine §6: each attempt's event describes the
    # request that attempt sent, and the call's event the last attempt's.
    # Attempt 1 differs from attempt 0 in every way a retry can: the override
    # adds stop sequences and an extras key, and the reask turns extend the
    # messages.
    from openarmature.llm import LlmRetryConfig

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(
            _seq_handler([], [0], [(200, "Alice is thirty"), (200, "Alice is thirty")])
        ),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="Generate a person record.")],
                config=RuntimeConfig(extras={"keep": 1}),
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(
                    max_attempts=2,
                    backoff=deterministic_backoff(0),
                    reask=lambda _e: "Return only the JSON object.",
                    per_attempt_override=[RuntimeConfig(stop_sequences=["END"], extras={"relaxed": True})],
                ),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    caller = [{"role": "user", "content": "Generate a person record."}]
    retried = [
        *caller,
        {"role": "assistant", "content": "Alice is thirty"},
        {"role": "user", "content": "Return only the JSON object."},
    ]
    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [a.input_messages for a in attempts] == [caller, retried]
    assert [a.request_params for a in attempts] == [{}, {"stop_sequences": ["END"]}]
    assert [a.request_extras for a in attempts] == [{"keep": 1}, {"keep": 1, "relaxed": True}]
    assert [a.structured_output_path for a in attempts] == ["native", "native"]
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert failed.input_messages == retried
    assert failed.request_params == {"stop_sequences": ["END"]}
    assert failed.request_extras == {"keep": 1, "relaxed": True}
    assert failed.structured_output_path == "native"


async def test_events_carry_the_schema_directive_the_fallback_sent() -> None:
    # graph-engine §6: input_messages is the list as sent, so on the fallback it
    # leads with the schema directive, as the wire does. The directive's wording
    # is the implementation's, so the events are compared with the wire rather
    # than with a copy of it. The caller's own list is left as it was.
    bodies: list[dict[str, Any]] = []
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_seq_handler(bodies, [0], [(200, "Alice is thirty")])),
        force_prompt_augmentation_fallback=True,
    )
    caller_messages = [UserMessage(content="Generate a person record.")]
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(caller_messages, response_schema=_PERSON_SCHEMA)
    finally:
        await provider.aclose()
        _release_dispatch(token)

    sent = bodies[0]["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]
    attempt = next(e for e in events if isinstance(e, LlmRetryAttemptEvent))
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert attempt.input_messages == sent
    assert failed.input_messages == sent
    assert caller_messages == [UserMessage(content="Generate a person record.")]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(httpx.ConnectError, id="connect-error"),
        pytest.param(httpx.ConnectTimeout, id="connect-timeout"),
        pytest.param(httpx.PoolTimeout, id="pool-timeout"),
        pytest.param(httpx.ProxyError, id="proxy-error"),
        pytest.param(httpx.UnsupportedProtocol, id="unsupported-protocol"),
        pytest.param(httpx.WriteError, id="write-error"),
        pytest.param(httpx.ReadTimeout, id="read-timeout"),
    ],
)
async def test_a_transport_failure_keeps_the_path(error: type[httpx.TransportError]) -> None:
    # graph-engine §6: a request counts as sent once it is handed to the
    # transport, so every transport failure keeps the path, including the five
    # httpx raises before writing any of the request. The field defaults to
    # null, so "native" is not the default showing through.
    def handler(_req: httpx.Request) -> httpx.Response:
        raise error("boom")

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ProviderUnavailable):
            await provider.complete([UserMessage(content="go")], response_schema=_PERSON_SCHEMA)
    finally:
        await provider.aclose()
        _release_dispatch(token)

    attempt = next(e for e in events if isinstance(e, LlmRetryAttemptEvent))
    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    assert attempt.structured_output_path == "native"
    assert failed.structured_output_path == "native"


async def test_a_retry_after_a_connection_failure_reports_its_own_request() -> None:
    # Attempt 0's connection never opens, and its event still describes the
    # request it handed to the transport, path included. Attempt 1 goes out
    # with the override's temperature, and the call reports that request.
    from openarmature.llm import LlmRetryConfig

    calls = [0]

    def handler(_req: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 1:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json=_person_completion('{"name":"Alice","age":30}'))

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(handler)
    )
    try:
        await provider.complete(
            [UserMessage(content="go")],
            config=RuntimeConfig(temperature=0.2),
            response_schema=_PERSON_SCHEMA,
            retry=LlmRetryConfig(
                max_attempts=2,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(temperature=0.3)],
            ),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    assert [(a.request_params, a.structured_output_path) for a in attempts] == [
        ({"temperature": 0.2}, "native"),
        ({"temperature": 0.3}, "native"),
    ]
    completion = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert completion.request_params == {"temperature": 0.3}
    assert completion.structured_output_path == "native"


# ---------------------------------------------------------------------------
# A schema the provider did not honor (observability §5.5.7, proposal 0126)
# ---------------------------------------------------------------------------

_PROSE = "Alice is thirty"
_REASK = "Return only the JSON object."


def _replies(*replies: tuple[str, str]) -> Callable[[httpx.Request], httpx.Response]:
    # Each wire attempt takes the next (content, finish_reason). The response
    # names a dated model, which the record must not report.
    calls = [0]

    def handler(_req: httpx.Request) -> httpx.Response:
        content, finish_reason = replies[calls[0]]
        calls[0] += 1
        return httpx.Response(
            200,
            json={
                "id": f"cc-{calls[0]}",
                "object": "chat.completion",
                "model": "gpt-test-2026-01-01",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    return handler


def _not_honored(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    # Every record carrying the name, at any level, so a second record at
    # another level fails a count.
    return [r for r in caplog.records if event_name_of(r) == STRUCTURED_OUTPUT_SCHEMA_NOT_HONORED]


@pytest.mark.parametrize(
    ("content", "finish_reason", "schema", "config", "fallback", "emitted"),
    [
        pytest.param(_PROSE, "stop", _PERSON_SCHEMA, None, False, True, id="prose"),
        pytest.param("[1, 2]", "stop", _PERSON_SCHEMA, None, False, True, id="array"),
        pytest.param('{"name": NaN}', "stop", _PERSON_SCHEMA, None, False, True, id="nan-is-malformed"),
        pytest.param(
            '{"name": "Alice"}', "stop", _PERSON_SCHEMA, None, False, False, id="object-failing-schema"
        ),
        pytest.param('{"name": "Ali', "length", _PERSON_SCHEMA, None, False, False, id="length"),
        pytest.param(_PROSE, "content_filter", _PERSON_SCHEMA, None, False, False, id="content-filter"),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(stop_sequences=["END"]),
            False,
            False,
            id="declared-stop",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(extras={"stop": ["END"]}),
            False,
            False,
            id="extras-stop",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(extras={"stop": "END"}),
            False,
            False,
            id="extras-stop-string",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(stop_sequences=[]),
            False,
            True,
            id="empty-declared-stop",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(extras={"stop": []}),
            False,
            True,
            id="empty-extras-stop",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(stop_sequences=[], extras={"stop": [123]}),
            False,
            True,
            id="malformed-extras-stop-dropped",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(extras={"stop": ""}),
            False,
            False,
            id="empty-string-extras-stop",
        ),
        pytest.param(
            _PROSE,
            "stop",
            _PERSON_SCHEMA,
            RuntimeConfig(stop_sequences=[], extras={"stop": ""}),
            False,
            False,
            id="empty-string-merged-into-empty-list",
        ),
        pytest.param(_PROSE, "stop", _LOOSE_SCHEMA, None, False, False, id="native-unenforced"),
        pytest.param(_PROSE, "stop", _PERSON_SCHEMA, None, True, False, id="prompt-augmentation"),
    ],
)
async def test_the_record_fires_only_for_malformed_content_on_a_normal_native_finish(
    caplog: pytest.LogCaptureFixture,
    content: str,
    finish_reason: str,
    schema: dict[str, Any],
    config: RuntimeConfig | None,
    fallback: bool,
    emitted: bool,
) -> None:
    # observability §5.5.7, as fixture 161 cases 1 to 8, 15 and 18 exercise it.
    # No invocation is active, so the cases that emit also show the record does
    # not wait for an observer (case 14): moving the check after the dispatch
    # check fails every one of them. NaN is malformed because the check reads
    # content the way the validation does. The stop cases read the body as
    # sent: a malformed extra beside a declared list is dropped, so none goes
    # out, and any string is a sequence, since only an empty list carries none.
    caplog.set_level(logging.DEBUG)
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies((content, finish_reason))),
        force_prompt_augmentation_fallback=fallback,
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete([UserMessage(content="go")], config=config, response_schema=schema)
    finally:
        await provider.aclose()

    assert len(_not_honored(caplog)) == (1 if emitted else 0)


async def test_the_record_names_the_call_its_attempt_and_the_bound_model(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # observability §5.5.7: one WARNING record carrying the provider, the bound
    # model rather than the dated one the response reports, the call id that
    # joins it to the call's typed event, and the attempt's index. The provider
    # is not the default, so a hardcoded "openai" fails.
    caplog.set_level(logging.DEBUG)
    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies((_PROSE, "stop"))),
        genai_system="vllm",
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete([UserMessage(content="go")], response_schema=_PERSON_SCHEMA)
    finally:
        await provider.aclose()
        _release_dispatch(token)

    failed = next(e for e in events if isinstance(e, LlmFailedEvent))
    [record] = _not_honored(caplog)
    assert record.levelno == logging.WARNING
    assert getattr(record, "openarmature.llm.provider") == "vllm"
    assert getattr(record, "openarmature.llm.model") == "m"
    assert getattr(record, "openarmature.llm.call_id") == failed.call_id
    assert getattr(record, "openarmature.llm.attempt_index") == 0


async def test_a_refusal_openai_reports_as_stop_emits_no_record(caplog: pytest.LogCaptureFixture) -> None:
    # Fixture 161 case 16: OpenAI reports a refusal with finish_reason "stop",
    # and the mapping reports it as "content_filter" (llm-provider §8.1.6). The
    # check reads the mapped value, so the refusal text, which is not JSON,
    # emits nothing.
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cc-refusal",
                "object": "chat.completion",
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "refusal": "I can't help with that.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            },
        )

    caplog.set_level(logging.DEBUG)
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(StructuredOutputInvalid) as raised:
            await provider.complete([UserMessage(content="go")], response_schema=_PERSON_SCHEMA)
    finally:
        await provider.aclose()

    assert raised.value.finish_reason == "content_filter"
    assert _not_honored(caplog) == []


class _CallersProvider(OpenAIProvider):
    """A caller's subclass, defined outside the openarmature package."""


async def test_a_callers_subclass_still_logs_under_openarmature(caplog: pytest.LogCaptureFixture) -> None:
    # The shared base reads the mapping's fixed logger name. Naming the logger
    # after the subclass's module would move the record out of the
    # ``openarmature`` tree, past any level or filter a caller set there.
    caplog.set_level(logging.DEBUG)
    provider = _CallersProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies((_PROSE, "stop"))),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete([UserMessage(content="go")], response_schema=_PERSON_SCHEMA)
    finally:
        await provider.aclose()

    [record] = _not_honored(caplog)
    assert record.name == "openarmature.llm.providers.openai"


class _AllHooks:
    # Every abstract hook, so a mapping built on it lacks only the class
    # attributes.
    def _plan_structured_output(self, *a: Any, **k: Any) -> Any:
        pass

    def _build_request_body(self, *a: Any, **k: Any) -> Any:
        pass

    def _stop_sequence_sent(self, *a: Any, **k: Any) -> Any:
        pass

    def _parse_response(self, *a: Any, **k: Any) -> Any:
        pass

    def _classify_http_error(self, *a: Any, **k: Any) -> Any:
        pass


def test_a_concrete_mapping_must_name_its_endpoint_and_logger() -> None:
    from openarmature.llm.providers._base import _ProviderBase

    def mapping(attrs: dict[str, Any]) -> Any:
        return type("_Mapping", (_AllHooks, _ProviderBase), attrs)

    with pytest.raises(TypeError, match="_completions_path, _logger_name"):
        mapping({})
    with pytest.raises(TypeError, match="_logger_name"):
        mapping({"_completions_path": "/v1/x"})
    assert mapping({"_completions_path": "/v1/x", "_logger_name": "x"})._logger_name == "x"

    # An abstract intermediate may leave them to its subclasses.
    assert inspect.isabstract(type("_Intermediate", (_ProviderBase,), {}))


async def test_the_plan_sees_the_tools_and_reaches_the_parser() -> None:
    # A mapping's fallback can depend on the caller's tools, and its parser on
    # the path the plan chose, so both hooks get them.
    seen: dict[str, Any] = {}
    tool = Tool(name="lookup", description="d", parameters={"type": "object", "properties": {}})

    class _Spy(OpenAIProvider):
        def _plan_structured_output(
            self, messages: Any, schema_dict: Any, *, tools: Any, tool_choice: Any
        ) -> Any:
            seen["tools"], seen["tool_choice"] = tools, tool_choice
            return super()._plan_structured_output(
                messages, schema_dict, tools=tools, tool_choice=tool_choice
            )

        def _parse_response(
            self, payload: Any, schema_dict: Any, schema_class: Any, *, plan: Any = None
        ) -> Any:
            seen["plan"] = plan
            return super()._parse_response(payload, schema_dict, schema_class, plan=plan)

    provider = _Spy(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies(('{"name": "Alice", "age": 30}', "stop"))),
    )
    try:
        await provider.complete(
            [UserMessage(content="go")], tools=[tool], tool_choice="auto", response_schema=_PERSON_SCHEMA
        )
    finally:
        await provider.aclose()

    assert seen["tools"] == [tool]
    assert seen["tool_choice"] == "auto"
    assert seen["plan"].path == "native"


async def test_a_reask_that_recovers_still_records_the_failed_attempt(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Fixture 161 case 12: the check runs per attempt, so attempt 1's valid
    # answer does not hide attempt 0's prose, and the valid attempt itself
    # emits nothing.
    from openarmature.llm import LlmRetryConfig

    caplog.set_level(logging.DEBUG)
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies((_PROSE, "stop"), ('{"name": "Alice", "age": 30}', "stop"))),
    )
    try:
        response = await provider.complete(
            [UserMessage(content="go")],
            response_schema=_PERSON_SCHEMA,
            retry=LlmRetryConfig(max_attempts=2, backoff=deterministic_backoff(0), reask=lambda _e: _REASK),
        )
    finally:
        await provider.aclose()

    assert response.parsed == {"name": "Alice", "age": 30}
    assert [getattr(r, "openarmature.llm.attempt_index") for r in _not_honored(caplog)] == [0]


async def test_each_attempt_that_qualifies_gets_its_own_record(caplog: pytest.LogCaptureFixture) -> None:
    # Fixture 161 case 19: two attempts return prose, so there are two records,
    # each with its own attempt's index and both with the call's id.
    from openarmature.llm import LlmRetryConfig

    caplog.set_level(logging.DEBUG)
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies((_PROSE, "stop"), (_PROSE, "stop"))),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="go")],
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(
                    max_attempts=2, backoff=deterministic_backoff(0), reask=lambda _e: _REASK
                ),
            )
    finally:
        await provider.aclose()

    records = _not_honored(caplog)
    assert [getattr(r, "openarmature.llm.attempt_index") for r in records] == [0, 1]
    assert len({getattr(r, "openarmature.llm.call_id") for r in records}) == 1


async def test_a_stop_sequence_on_one_attempt_suppresses_only_its_record(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Fixture 161 case 13: the override adds a stop sequence to attempt 1 only.
    # Both attempts return prose, and only attempt 0 is recorded, since the
    # check reads each attempt's own request. Reading the base config instead
    # adds a record for attempt 1, and only this test catches that.
    from openarmature.llm import LlmRetryConfig

    caplog.set_level(logging.DEBUG)
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_replies((_PROSE, "stop"), (_PROSE, "stop"))),
    )
    try:
        with pytest.raises(StructuredOutputInvalid):
            await provider.complete(
                [UserMessage(content="go")],
                response_schema=_PERSON_SCHEMA,
                retry=LlmRetryConfig(
                    max_attempts=2,
                    backoff=deterministic_backoff(0),
                    reask=lambda _e: _REASK,
                    per_attempt_override=[RuntimeConfig(stop_sequences=["END"])],
                ),
            )
    finally:
        await provider.aclose()

    assert [getattr(r, "openarmature.llm.attempt_index") for r in _not_honored(caplog)] == [0]


# ---------------------------------------------------------------------------
# Proposal 0058: per-category field-mapping + pre-send + mutual exclusion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc_factory", "expected_cls_name", "expected_category"),
    [
        (lambda: ProviderAuthentication("boom"), "ProviderAuthentication", "provider_authentication"),
        (lambda: ProviderUnavailable("boom"), "ProviderUnavailable", "provider_unavailable"),
        (lambda: ProviderInvalidModel("boom"), "ProviderInvalidModel", "provider_invalid_model"),
        (lambda: ProviderModelNotLoaded("boom"), "ProviderModelNotLoaded", "provider_model_not_loaded"),
        (lambda: ProviderRateLimit("boom"), "ProviderRateLimit", "provider_rate_limit"),
        (lambda: ProviderInvalidResponse("boom"), "ProviderInvalidResponse", "provider_invalid_response"),
        (lambda: ProviderInvalidRequest("boom"), "ProviderInvalidRequest", "provider_invalid_request"),
        (
            lambda: ProviderUnsupportedContentBlock("boom", block_type="image"),
            "ProviderUnsupportedContentBlock",
            "provider_unsupported_content_block",
        ),
        (
            lambda: StructuredOutputInvalid(
                "boom",
                response_schema={},
                output_content="",
                error_message="",
            ),
            "StructuredOutputInvalid",
            "structured_output_invalid",
        ),
    ],
)
def test_build_llm_failed_event_maps_category_and_type_per_exception(
    exc_factory: Callable[[], LlmProviderError], expected_cls_name: str, expected_category: str
) -> None:
    # Proposal 0058 field mapping: every §7 LlmProviderError subclass
    # populates the typed event's error_category from its ``category``
    # class attribute and error_type from the class name. Locks down
    # the mapping for all 9 categories so future additions to the
    # error hierarchy can't silently drop this.
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k")
    exc = exc_factory()
    event = provider._build_llm_failed_event(  # noqa: SLF001
        exc,
        latency_ms=12.0,
        call_id="cc-test",
        request=_EventRequest(input_messages=[], request_params={}, request_extras={}),
        active_prompt=None,
        active_prompt_group=None,
        token_budget=None,
    )
    assert event.error_category == expected_category
    assert event.error_type == expected_cls_name
    # error_message is str(exc) for all categories except
    # structured_output_invalid, which appends the error_message
    # locator (proposal 0082); startswith covers both.
    assert event.error_message.startswith("boom")
    assert event.latency_ms == 12.0
    assert event.call_id == "cc-test"


async def test_complete_pre_send_validation_emits_llm_failed_event_before_propagating() -> None:
    # Proposal 0058: §7 category exceptions raised from the pre-send
    # validation layer (before any wire contact) MUST dispatch
    # LlmFailedEvent on the observer queue alongside the exception.
    # ProviderInvalidRequest from _normalize_response_schema's non-
    # BaseModel-class rejection is the cleanest pre-send trigger
    # because it bypasses every wire concern.
    class _NotABaseModel:
        pass

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k")
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="hi")],
                response_schema=cast("type", _NotABaseModel),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    failed_events = [e for e in events if isinstance(e, LlmFailedEvent)]
    completion_events = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert completion_events == []
    assert len(failed_events) == 1
    assert failed_events[0].error_category == "provider_invalid_request"
    assert failed_events[0].error_type == "ProviderInvalidRequest"


async def test_llm_completion_and_failed_events_are_mutually_exclusive() -> None:
    # Proposal 0058 mutual-exclusion contract: implementations MUST
    # NOT emit both LlmCompletionEvent and LlmFailedEvent for the same
    # provider.complete() call. Verify the disjoint-count rule on
    # both success and failure paths within the same test so a future
    # restructure that accidentally emits both surfaces here.
    success_events, success_token = _collecting_dispatch()
    success_transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    success_provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=success_transport
    )
    try:
        await success_provider.complete([UserMessage(content="hi")])
    finally:
        await success_provider.aclose()
        _release_dispatch(success_token)

    success_completion = [e for e in success_events if isinstance(e, LlmCompletionEvent)]
    success_failed = [e for e in success_events if isinstance(e, LlmFailedEvent)]
    assert len(success_completion) == 1
    assert success_failed == []

    def _503(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "down"}})

    failure_events, failure_token = _collecting_dispatch()
    failure_provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_503)
    )
    try:
        with pytest.raises(ProviderUnavailable):
            await failure_provider.complete([UserMessage(content="hi")])
    finally:
        await failure_provider.aclose()
        _release_dispatch(failure_token)

    failure_completion = [e for e in failure_events if isinstance(e, LlmCompletionEvent)]
    failure_failed = [e for e in failure_events if isinstance(e, LlmFailedEvent)]
    assert failure_completion == []
    assert len(failure_failed) == 1


async def test_llm_completion_event_carries_typed_outcome_fields() -> None:
    # Field sourcing: provider / model / usage / request_id / finish_reason
    # / latency_ms are all populated from the response + instance state.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 50},
        }
    )
    provider = OpenAIProvider(
        base_url="http://test", model="m-test", api_key="k", transport=transport, genai_system="vllm"
    )
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed_events = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert len(typed_events) == 1
    typed = typed_events[0]
    assert typed.provider == "vllm"
    assert typed.model == "m-test"
    assert typed.finish_reason == "stop"
    assert typed.response_id == "x"  # the helper returns id="x"
    # usage flows through the shared Usage shape; cache field surfaces
    # via the typed event without separate plumbing per the
    # proposal-0047 + proposal-0049 architectural pair.
    assert typed.usage is not None
    assert typed.usage.cached_tokens == 50
    assert typed.latency_ms is not None
    assert typed.latency_ms >= 0.0


async def test_llm_completion_event_carries_input_messages_and_output_content() -> None:
    # Proposal 0057 request-side fields: input_messages carries the
    # serialized message list; output_content carries the assistant
    # message's text. Both populated unconditionally on the typed
    # event (privacy gating sits at observer rendering).
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete(
            [SystemMessage(content="Be helpful."), UserMessage(content="hi")],
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.input_messages == [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "hi"},
    ]
    # The mock response returns content="ok" — see _make_openai_response_with_usage.
    assert typed.output_content == "ok"


async def test_llm_completion_event_output_content_none_on_tool_call_response() -> None:
    # Per llm-provider §6 mutual-exclusion: tool-call responses leave
    # AssistantMessage.content as the empty string. The typed event
    # projects that to None.
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "echo", "arguments": '{"x": 1}'},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=httpx.MockTransport(_handler),
    )
    try:
        await provider.complete(
            [UserMessage(content="call echo")],
            tools=[Tool(name="echo", description="", parameters={})],
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.output_content is None
    assert typed.finish_reason == "tool_calls"


async def test_llm_completion_event_active_prompt_populated_from_context() -> None:
    # Proposal 0057 active_prompt: complete() invoked inside a
    # with_active_prompt block stamps the active PromptResult onto the
    # typed event (the provider reads current_prompt_result()). Covers
    # conformance fixture 064 -- the populated record on the EVENT, not
    # just the observer's span rendering of an injected field.
    from datetime import UTC, datetime

    from openarmature.prompts import PromptResult, with_active_prompt

    now = datetime.now(UTC)
    pr = PromptResult(
        name="greeting",
        version="1",
        label="production",
        template_hash="sha256:tmpl",
        rendered_hash="sha256:rendered",
        messages=[UserMessage(content="hi")],
        variables={"user": "Alice"},
        fetched_at=now,
        rendered_at=now,
    )
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        with with_active_prompt(pr):
            await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.active_prompt == pr


async def test_llm_completion_event_active_prompt_group_populated_from_context() -> None:
    # Proposal 0057 active_prompt_group: complete() inside a
    # with_active_prompt_group block stamps the active PromptGroup onto
    # the typed event (the provider reads current_prompt_group()). Covers
    # conformance fixture 066.
    from datetime import UTC, datetime

    from openarmature.prompts import PromptGroup, PromptResult, with_active_prompt_group

    now = datetime.now(UTC)

    def _pr(name: str) -> PromptResult:
        return PromptResult(
            name=name,
            version="1",
            label="production",
            template_hash="sha256:tmpl",
            rendered_hash="sha256:rendered",
            messages=[UserMessage(content="hi")],
            variables={"user": "Alice"},
            fetched_at=now,
            rendered_at=now,
        )

    # PromptGroup requires N>=2 members.
    group = PromptGroup(group_name="greetings", members=[_pr("greeting"), _pr("farewell")])
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        with with_active_prompt_group(group):
            await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.active_prompt_group == group


async def test_llm_completion_event_request_params_only_carries_supplied_keys() -> None:
    # Proposal 0057 request_params shape: absence-is-meaningful. Only
    # caller-supplied gen_ai.request.* keys appear; unset RuntimeConfig
    # fields are omitted from the mapping (NOT included with None
    # values).

    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete(
            [UserMessage(content="hi")],
            config=RuntimeConfig(temperature=0.7, max_tokens=64),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    # Only the two caller-supplied keys; not top_p / seed / etc.
    assert dict(typed.request_params) == {"temperature": 0.7, "max_tokens": 64}


async def test_llm_completion_event_request_extras_flows_through() -> None:
    # Proposal 0057 request_extras: RuntimeConfig extras pass-through
    # in native mapping form (not JSON-encoded).

    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        # ``guided_decoding`` is a vLLM-specific extra, so it rides the
        # ``extras`` container rather than being passed flat.
        await provider.complete(
            [UserMessage(content="hi")],
            config=RuntimeConfig.model_validate({"extras": {"guided_decoding": {"choice": ["a", "b"]}}}),
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert dict(typed.request_extras) == {"guided_decoding": {"choice": ["a", "b"]}}


async def test_llm_completion_event_response_model_distinct_from_request_model() -> None:
    # Proposal 0057 response_model: provider-returned identifier,
    # distinct from the request-bound model. The OpenAI Chat Completions
    # spec lets the provider return a more specific identifier
    # (e.g. requested gpt-4o → response model gpt-4o-2024-08-06).
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "cc-1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o-2024-08-06",  # distinct from bound model
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="gpt-4o", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.model == "gpt-4o"  # request-side bound model
    assert typed.response_model == "gpt-4o-2024-08-06"  # provider-returned


async def test_llm_completion_event_call_id_always_present_and_distinct_across_calls() -> None:
    # Proposal 0057 call_id contract: always present, freshly minted
    # per provider.complete() call. Two calls produce two distinct
    # call_ids.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete([UserMessage(content="hi")])
        await provider.complete([UserMessage(content="hi again")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed_events = [e for e in events if isinstance(e, LlmCompletionEvent)]
    assert len(typed_events) == 2
    assert typed_events[0].call_id
    assert typed_events[1].call_id
    assert typed_events[0].call_id != typed_events[1].call_id


async def test_llm_completion_event_input_messages_redacts_inline_image_bytes() -> None:
    # Privacy contract: inline image bytes are redacted from
    # input_messages before population. The serializer replaces the
    # ImageSourceInline source with {"type": "inline_redacted",
    # "byte_count": N}; the raw base64_data must never appear on the
    # typed event. Catches regressions in serialize_messages
    # that would leak bytes through the typed-event surface.
    from openarmature.llm import ImageBlock, ImageSourceInline, TextBlock

    inline_bytes = "ZmFrZS1iYXNlNjQtZGF0YQ=="  # arbitrary base64
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete(
            [
                UserMessage(
                    content=[
                        TextBlock(text="Describe this."),
                        ImageBlock(
                            source=ImageSourceInline(base64_data=inline_bytes),
                            media_type="image/png",
                        ),
                    ]
                )
            ]
        )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    # Raw base64 bytes MUST NOT appear anywhere in input_messages.
    serialized = repr(typed.input_messages)
    assert inline_bytes not in serialized, "inline image bytes leaked into LlmCompletionEvent.input_messages"
    # Sanity: the redaction marker IS present.
    assert "inline_redacted" in serialized
    assert "byte_count" in serialized


async def test_caller_invocation_metadata_populated_by_default() -> None:
    # Python default flips proposal 0049's spec-recommended off-by-default
    # so the bundled OTel/Langfuse observers can emit caller-metadata
    # span attributes (§5.6) without callers having to opt in.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        set_invocation_metadata(user_id="u-123")
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.caller_invocation_metadata is not None
    assert typed.caller_invocation_metadata.get("user_id") == "u-123"


async def test_caller_invocation_metadata_omitted_when_opted_out() -> None:
    # The spec's OPTIONAL contract on caller_invocation_metadata is
    # still honored: pass ``populate_caller_metadata=False`` to suppress
    # the snapshot.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    )
    provider = OpenAIProvider(
        base_url="http://test",
        model="m",
        api_key="k",
        transport=transport,
        populate_caller_metadata=False,
    )
    try:
        set_invocation_metadata(user_id="u-123")
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.caller_invocation_metadata is None


async def test_llm_completion_event_request_id_none_when_response_omits_id() -> None:
    # Spec proposal 0049: request_id is the provider-returned response
    # id when present; None otherwise. Pin the None case explicitly.
    def _handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                # Note: no "id" field on the response body.
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    events, token = _collecting_dispatch()
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.response_id is None


async def test_complete_success_emits_per_attempt_then_terminal_typed_event() -> None:
    # A successful no-retry complete() emits two typed events: a
    # per-attempt LlmRetryAttemptEvent (attempt 0, driving the OTel
    # per-attempt span surface) followed by the terminal
    # LlmCompletionEvent. Both are typed — this locks the no-sentinel
    # shape so a regression re-adding a sentinel NodeEvent on success
    # would surface here as an extra NodeEvent. Spec fixture 056 pins
    # the terminal event's bracketing (it arrives between the CALLING
    # NODE's started/completed pair) end-to-end.
    events, token = _collecting_dispatch()
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)

    assert [type(e).__name__ for e in events] == ["LlmRetryAttemptEvent", "LlmCompletionEvent"]
    first, terminal = events
    assert isinstance(first, LlmRetryAttemptEvent)
    assert first.llm_attempt_index == 0
    assert isinstance(terminal, LlmCompletionEvent)


async def test_llm_completion_event_sources_node_identity_from_calling_context() -> None:
    # When the provider is called inside a node body, the typed event
    # sources node_name / namespace / attempt_index / fan_out_index /
    # branch_name from the calling-node ContextVars. The five tests
    # above all ran outside any node body (default empty/None values);
    # this test installs the ContextVars manually to confirm the
    # sourcing path actually reaches the typed event.
    events, token = _collecting_dispatch()
    namespace_token = _set_namespace_prefix(("outer", "scoring"))
    attempt_token = _set_attempt_index(2)
    fan_out_token = _set_fan_out_index(3)
    branch_token = _set_branch_name("fast")
    invocation_token = _set_invocation_id("inv-abc")
    correlation_token = _set_correlation_id("corr-xyz")
    transport = _make_openai_response_with_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    )
    provider = OpenAIProvider(base_url="http://test", model="m", api_key="k", transport=transport)
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
        _release_dispatch(token)
        # Reset the calling-node ContextVars in the same order would
        # work but the engine's normal teardown handles this in
        # production; for the test, the order doesn't matter since
        # we're at end-of-scope.
        from openarmature.observability.correlation import (
            _reset_attempt_index,
            _reset_branch_name,
            _reset_correlation_id,
            _reset_fan_out_index,
            _reset_invocation_id,
            _reset_namespace_prefix,
        )

        _reset_correlation_id(correlation_token)
        _reset_invocation_id(invocation_token)
        _reset_branch_name(branch_token)
        _reset_fan_out_index(fan_out_token)
        _reset_attempt_index(attempt_token)
        _reset_namespace_prefix(namespace_token)

    typed = next(e for e in events if isinstance(e, LlmCompletionEvent))
    assert typed.invocation_id == "inv-abc"
    assert typed.correlation_id == "corr-xyz"
    assert typed.namespace == ("outer", "scoring")
    # node_name is the last element of the namespace per the spec
    # field-table description ("the user-defined node that issued
    # the call").
    assert typed.node_name == "scoring"
    assert typed.attempt_index == 2
    assert typed.fan_out_index == 3
    assert typed.branch_name == "fast"


# ---------------------------------------------------------------------------
# Proposal 0047: intra-impl wire-byte stability
# ---------------------------------------------------------------------------


async def test_wire_byte_equality_across_dict_key_insertion_order_on_tool_parameters() -> None:
    # Spec 0047 §8 intra-impl wire-byte stability: two structurally-
    # equivalent calls whose tool.parameters dicts differ only in
    # key insertion order MUST produce byte-identical wire bytes.
    # Caller-supplied JSON Schemas are the primary source of byte
    # drift under APC; locking them down here pins the contract.

    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    # Tool A: parameters dict built with one key order.
    tool_a = Tool(
        name="lookup",
        description="Look something up.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
            },
            "required": ["query"],
        },
    )
    # Tool B: SAME schema, but ``properties`` keys + top-level keys
    # in a different insertion order.
    tool_b = Tool(
        name="lookup",
        description="Look something up.",
        parameters={
            "required": ["query"],
            "properties": {
                "limit": {"type": "integer"},
                "query": {"type": "string"},
            },
            "type": "object",
        },
    )
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")], tools=[tool_a])
        await provider.complete([UserMessage(content="hi")], tools=[tool_b])
    finally:
        await provider.aclose()

    assert len(captured) == 2
    assert captured[0] == captured[1], (
        f"wire bytes differ under permuted dict keys:\n  A: {captured[0]!r}\n  B: {captured[1]!r}"
    )


async def test_wire_byte_equality_across_runtime_config_extras_dict_order() -> None:
    # Spec 0047 §8: RuntimeConfig.extras keys flow through with sorted
    # ordering even when the caller supplied them in a different
    # insertion order. Catches the vLLM ``guided_decoding={"choice":
    # ["a", "b"]}``-style extras where dict-typed values are the
    # primary cache-stability hit.

    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    config_a = RuntimeConfig.model_validate(
        {"extras": {"guided_decoding": {"choice": ["a", "b"], "backend": "outlines"}}}
    )
    config_b = RuntimeConfig.model_validate(
        {"extras": {"guided_decoding": {"backend": "outlines", "choice": ["a", "b"]}}}
    )
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")], config=config_a)
        await provider.complete([UserMessage(content="hi")], config=config_b)
    finally:
        await provider.aclose()

    assert len(captured) == 2
    assert captured[0] == captured[1]


async def test_wire_byte_array_ordering_preserved() -> None:
    # Spec 0047 §8 / Q5: array ORDER is caller-supplied and MUST be
    # preserved — only dict KEYS get sorted. Verify that swapping
    # the order of items in ``stop_sequences`` produces DIFFERENT
    # wire bytes (the canonicalizer must not silently sort the list).

    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    config_a = RuntimeConfig(stop_sequences=["foo", "bar"])
    config_b = RuntimeConfig(stop_sequences=["bar", "foo"])
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")], config=config_a)
        await provider.complete([UserMessage(content="hi")], config=config_b)
    finally:
        await provider.aclose()

    assert len(captured) == 2
    assert captured[0] != captured[1], (
        "caller-supplied list order MUST be preserved on the wire; "
        f"got identical bytes for [foo,bar] and [bar,foo]: {captured[0]!r}"
    )


async def test_wire_byte_equality_across_tool_call_arguments_dict_order() -> None:
    # Spec 0047 §8: tool_call.arguments is a caller-supplied dict
    # JSON-encoded into a string field. The encoded string MUST be
    # byte-stable across equivalent dicts with different key orders.
    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    assistant_a = AssistantMessage(
        content="",
        tool_calls=[ToolCall(id="c1", name="lookup", arguments={"query": "x", "limit": 5})],
    )
    assistant_b = AssistantMessage(
        content="",
        tool_calls=[ToolCall(id="c1", name="lookup", arguments={"limit": 5, "query": "x"})],
    )
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete(
            [
                UserMessage(content="hi"),
                assistant_a,
                ToolMessage(content="result", tool_call_id="c1"),
            ]
        )
        await provider.complete(
            [
                UserMessage(content="hi"),
                assistant_b,
                ToolMessage(content="result", tool_call_id="c1"),
            ]
        )
    finally:
        await provider.aclose()

    assert len(captured) == 2
    assert captured[0] == captured[1]


async def test_wire_byte_equality_response_format_schema_under_key_permutation() -> None:
    # Spec 0047 §8 / Q5: response_format.json_schema.schema is a
    # caller-supplied JSON Schema that flows through the same
    # canonicalization path as tool.parameters. Verify byte-equality
    # under recursive key permutation including nested ``properties``.
    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"answer": "ok"}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    schema_a: dict[str, Any] = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "score": {"type": "number"},
        },
        "required": ["answer"],
        "additionalProperties": False,
    }
    schema_b: dict[str, Any] = {
        "additionalProperties": False,
        "required": ["answer"],
        "properties": {
            "score": {"type": "number"},
            "answer": {"type": "string"},
        },
        "type": "object",
    }
    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")], response_schema=schema_a)
        await provider.complete([UserMessage(content="hi")], response_schema=schema_b)
    finally:
        await provider.aclose()

    assert len(captured) == 2
    assert captured[0] == captured[1]


def test_canonicalize_dict_keys_sorts_recursively_and_preserves_lists() -> None:
    # Locks down the helper's contract directly — defensive in case
    # the wire-byte tests above ever miss a regression that surfaces
    # only in deeply nested or list-of-objects shapes.
    from openarmature.llm.providers._common import _canonicalize_dict_keys

    src: dict[str, Any] = {
        "z": 1,
        "a": {
            "y": [{"d": 4, "c": 3}, {"b": 2, "a": 1}],
            "x": "v",
        },
    }
    result = _canonicalize_dict_keys(src)
    # Top-level keys sorted.
    assert list(result.keys()) == ["a", "z"]
    # Nested dict keys sorted.
    assert list(result["a"].keys()) == ["x", "y"]
    # List ordering preserved (the two objects stay in source order).
    assert result["a"]["y"][0] == {"c": 3, "d": 4}
    assert result["a"]["y"][1] == {"a": 1, "b": 2}
    # Inside-list dicts have sorted keys.
    assert list(result["a"]["y"][0].keys()) == ["c", "d"]
    assert list(result["a"]["y"][1].keys()) == ["a", "b"]


async def test_wire_body_top_level_keys_arrive_sorted() -> None:
    # Direct assertion on the belt-and-suspenders pass at the end of
    # _build_request_body — independent of any single apply site. Walks
    # the captured JSON body and confirms every dict at every nesting
    # level has lexicographically-sorted keys. Catches a regression
    # where a future code path adds a key after the belt-and-suspenders
    # pass would have run, or where the pass itself gets removed.
    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()

    assert len(captured) == 1
    body = json.loads(captured[0])

    def _assert_sorted(node: Any, path: str) -> None:
        if isinstance(node, dict):
            keys = list(cast("dict[str, Any]", node).keys())
            assert keys == sorted(keys), f"keys at {path} not sorted: {keys}"
            for k, v in cast("dict[str, Any]", node).items():
                _assert_sorted(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(cast("list[Any]", node)):
                _assert_sorted(v, f"{path}[{i}]")

    _assert_sorted(body, "<root>")


async def test_wire_byte_equality_across_image_content_blocks() -> None:
    # The image content-block wire shape (``_block_to_wire``) is
    # fully OA-controlled — no caller-supplied dict passes through.
    # But the canonicalization pass at the body root walks through
    # it, and we want byte-equality across equivalent calls to be
    # observably stable (a future refactor that introduces a caller-
    # supplied source dict at this boundary would need to keep this
    # test passing). Two calls with the same image + same surrounding
    # text produce identical wire bytes.
    from openarmature.llm.messages import ImageBlock, ImageSourceURL, TextBlock

    captured: list[bytes] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        captured.append(bytes(req.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    def _msg() -> UserMessage:
        return UserMessage(
            content=[
                TextBlock(text="what is this?"),
                ImageBlock(source=ImageSourceURL(url="https://example.com/img.png"), detail="auto"),
            ]
        )

    provider = OpenAIProvider(
        base_url="http://test", model="m", api_key="k", transport=httpx.MockTransport(_handler)
    )
    try:
        await provider.complete([_msg()])
        await provider.complete([_msg()])
    finally:
        await provider.aclose()

    assert len(captured) == 2
    assert captured[0] == captured[1]


# --- Managed-field vs extras collision (proposals 0105 + 0108) -------------
# The resolver arms are unit-tested in test_managed_extras.py; these verify the
# OpenAI §8.1 mapping declares the right managed set. Behavior ships ahead of
# the v0.88.0 pin; fixtures 072 / 074 ride the pin bump.


def _ok_handler(bodies: list[dict[str, Any]]):  # type: ignore[no-untyped-def]
    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json=_person_completion('{"name":"Al"}'))

    return handler


def _collision_provider(handler: Any) -> OpenAIProvider:
    return OpenAIProvider(base_url="http://x", model="m", api_key="k", transport=httpx.MockTransport(handler))


# A same-named declared sampling field IS shadowable: `extras` is a container
# separately addressable from the declared fields, so `RuntimeConfig(
# temperature=0.2, extras={"temperature": ...})` sets both and the extras key
# stays an extras key. The other reachable collisions are the STRUCTURAL fields
# (model / messages / tools / tool_choice) and the RENAMED realizations (stop
# from stop_sequences), plus response_format.
async def test_llm_conflicting_structural_extra_rejects() -> None:
    # A structural managed field (model) shadowed by an extra is rejected
    # pre-send rather than silently re-routing the model.
    def never(_req: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("must not send on a collision reject")

    provider = _collision_provider(never)
    with pytest.raises(ProviderInvalidRequest):
        await provider.complete(
            [UserMessage(content="hi")], config=RuntimeConfig.model_validate({"extras": {"model": "other"}})
        )
    await provider.aclose()


async def test_llm_extras_tools_on_no_tools_call_rejects() -> None:
    # tools / tool_choice are structural managed fields (0105 §3.5), managed even
    # on a call that produced none: an extras `tools` / `tool_choice` on a call
    # that passed neither is rejected pre-send rather than smuggling a raw,
    # unvalidated tool array past validate_tools.
    def never(_req: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("must not send on a collision reject")

    provider = _collision_provider(never)
    tool = {"type": "function", "function": {"name": "x"}}
    for extra in ({"tools": [tool]}, {"tool_choice": "auto"}):
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete([UserMessage(content="hi")], config=RuntimeConfig(extras=extra))
    await provider.aclose()


async def test_llm_matching_structural_extra_is_a_noop() -> None:
    # An extras model equal to the bound model is a redundant no-op.
    bodies: list[dict[str, Any]] = []
    provider = _collision_provider(_ok_handler(bodies))
    await provider.complete(
        [UserMessage(content="hi")], config=RuntimeConfig.model_validate({"extras": {"model": "m"}})
    )
    await provider.aclose()
    assert bodies[0]["model"] == "m"


async def test_llm_stop_merges_declared_and_extras() -> None:
    # stop realizes the list-shaped stop_sequences: the declared value and a
    # wire-name extras `stop` MERGE, managed-first, de-duplicated.
    bodies: list[dict[str, Any]] = []
    provider = _collision_provider(_ok_handler(bodies))
    cfg = RuntimeConfig.model_validate({"stop_sequences": ["A"], "extras": {"stop": ["B", "A"]}})
    await provider.complete([UserMessage(content="hi")], config=cfg)
    await provider.aclose()
    assert bodies[0]["stop"] == ["A", "B"]


async def test_llm_unmanaged_extra_rides_untouched() -> None:
    bodies: list[dict[str, Any]] = []
    provider = _collision_provider(_ok_handler(bodies))
    cfg = RuntimeConfig.model_validate({"extras": {"guided_decoding": {"grammar": "g"}}})
    await provider.complete([UserMessage(content="hi")], config=cfg)
    await provider.aclose()
    assert bodies[0]["guided_decoding"] == {"grammar": "g"}


async def test_llm_response_format_rides_untouched_on_free_form_call() -> None:
    # 0105 §3.5: response_format is UNMANAGED on a free-form call (no schema), so
    # a caller's extras response_format rides untouched. (On the structured path
    # it is managed and a conflict rejects; that path is covered by the schema
    # tests.)
    bodies: list[dict[str, Any]] = []
    provider = _collision_provider(_ok_handler(bodies))
    cfg = RuntimeConfig.model_validate({"extras": {"response_format": {"type": "text"}}})
    await provider.complete([UserMessage(content="hi")], config=cfg)
    await provider.aclose()
    assert bodies[0]["response_format"] == {"type": "text"}


@pytest.mark.parametrize(
    ("factory", "declared"),
    [
        ("RuntimeConfig", {"temperature": 0.2}),
        ("SamplingConfig", {"temperature": 0.2}),
        ("EmbeddingRuntimeConfig", {"input_type": "document"}),
        ("RerankRuntimeConfig", {"return_documents": True}),
    ],
)
def test_undeclared_fields_must_go_in_the_extras_container(factory: str, declared: dict[str, Any]) -> None:
    # 0122 gives the extras surface one shape: a container separately
    # addressable from the declared fields. An undeclared name passed flat is
    # rejected, so there is one spelling rather than two.
    #
    # The rejection is the assertion that matters: without it the flat form keeps
    # working alongside the container and there are two spellings.
    from openarmature.prompts import SamplingConfig
    from openarmature.retrieval import EmbeddingRuntimeConfig, RerankRuntimeConfig

    cls = {
        "RuntimeConfig": RuntimeConfig,
        "SamplingConfig": SamplingConfig,
        "EmbeddingRuntimeConfig": EmbeddingRuntimeConfig,
        "RerankRuntimeConfig": RerankRuntimeConfig,
    }[factory]

    # Built through `model_validate` rather than the constructor: `cls` is a
    # union of the four config types here, and a checker cannot verify a keyword
    # against all of them.
    with pytest.raises(ValidationError):
        cls.model_validate({**declared, "vendor_specific_knob": 1})

    # The container is the way through, and the declared field is untouched by it.
    config = cls.model_validate({**declared, "extras": {"vendor_specific_knob": 1}})
    assert config.extras == {"vendor_specific_knob": 1}
    for name, value in declared.items():
        assert getattr(config, name) == value

    # A same-named key is a legitimate extras key, not a rebinding of the
    # declared field. This is the arm the flat reading could not express.
    same_name = next(iter(declared))
    collided = cls.model_validate({**declared, "extras": {same_name: "from-extras"}})
    assert getattr(collided, same_name) == declared[same_name]
    assert collided.extras == {same_name: "from-extras"}


async def test_per_attempt_override_preserves_base_extras() -> None:
    # An override that declares no extras INHERITS the base container. `extras`
    # is the one field whose default is not None, so an empty container survives
    # `exclude_none` and a generic dump would clear the caller's vendor knobs on
    # any override that never mentioned them.
    #
    # Nothing on the wire or in the trace shows the loss: the extras projection
    # (`_request_extras_from_config`) runs once against the base config before
    # the retry loop, so the emitted event reports extras the attempt never sent.
    bodies: list[dict[str, Any]] = []
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "upstream"}})
        return httpx.Response(
            200,
            json={
                "id": "c",
                "model": "m",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    from openarmature.llm import LlmRetryConfig

    provider = _collision_provider(handler)
    await provider.complete(
        [UserMessage(content="hi")],
        config=RuntimeConfig(temperature=0.2, extras={"guided_decoding": {"grammar": "g"}}),
        retry=LlmRetryConfig(
            max_attempts=2,
            backoff=deterministic_backoff(0),
            per_attempt_override=[RuntimeConfig(temperature=0.6)],
        ),
    )
    await provider.aclose()

    assert len(bodies) == 2, f"expected a retry, got {len(bodies)} call(s)"
    assert bodies[0]["guided_decoding"] == {"grammar": "g"}
    assert bodies[1]["guided_decoding"] == {"grammar": "g"}, (
        "the retry attempt dropped the base config's extras"
    )
    # The override's own declared field still applies on the retry.
    assert bodies[1]["temperature"] == 0.6


async def test_per_attempt_override_with_extras_merges_per_key() -> None:
    # Section 7.1: "Undeclared extras (section 6) merge by the same per-key rule."
    # The analogue of a declared field is an extras KEY, not the container, so a
    # key the override sets replaces that key and a key it does not mention
    # inherits the base's.
    #
    # Without this the merge direction is unpinned. Verified by mutation: both
    # dropping `override.extras` and reversing the precedence left the suite
    # green while this test was absent.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []
    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": {"message": "upstream"}})
        return httpx.Response(
            200,
            json={
                "id": "c",
                "model": "m",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    provider = _collision_provider(handler)
    try:
        await provider.complete(
            [UserMessage(content="hi")],
            config=RuntimeConfig(extras={"strict_grammar": "g", "keep": 1}),
            retry=LlmRetryConfig(
                max_attempts=2,
                backoff=deterministic_backoff(0),
                per_attempt_override=[RuntimeConfig(extras={"relaxed": True})],
            ),
        )
    finally:
        await provider.aclose()

    assert len(bodies) == 2, f"expected a retry, got {len(bodies)} call(s)"
    # Attempt 0 carries the base's extras, and none of the override's.
    assert bodies[0]["strict_grammar"] == "g"
    assert "relaxed" not in bodies[0]
    # Attempt 1 carries the override's key AND inherits the base's, which is the
    # per-key rule. Asserting the inherited keys is the non-vacuous half: the
    # override's own key arrives under either reading.
    assert bodies[1]["relaxed"] is True
    assert bodies[1]["strict_grammar"] == "g", (
        "a base extras key the override does not mention must inherit, per the same "
        "per-key rule the declared fields follow"
    )
    assert bodies[1]["keep"] == 1, "every unmentioned base key inherits, not just the first"


async def test_a_collision_with_no_override_in_play_gets_no_merge_advice() -> None:
    # The merge advice explains a collision assembled from two configs. A caller
    # who put a declared field and an extras key of that name in ONE config, with
    # no retry schedule anywhere, has no second channel to be told about, and the
    # section 8.1 message already names both values.
    #
    # Caught by running examples/provider-extras, not by a unit test: every test
    # for the hint supplied a per_attempt_override, so the no-override path was
    # never exercised and the advice fired there claiming an override existed.
    #
    # Not vacuous: the negative assertions are the whole test. The call raises
    # either way, so only the message distinguishes a correct hint from a false
    # one. Killed by passing an empty frozenset instead of None on the paths
    # where no override applies.
    def _unreached(_req: httpx.Request) -> httpx.Response:
        raise AssertionError("the collision rejects before any request is sent")

    provider = _collision_provider(_unreached)
    try:
        with pytest.raises(ProviderInvalidRequest) as caught:
            await provider.complete(
                [UserMessage(content="hi")],
                config=RuntimeConfig(temperature=0.2, extras={"temperature": 0.9}),
            )
    finally:
        await provider.aclose()

    message = str(caught.value)
    assert "temperature" in message, message
    assert "managed field cannot be overridden" in message, message
    assert "override" not in message.replace("overridden", ""), (
        "no per-attempt override is in play, so the message must not mention one: " + message
    )
    assert "inherited" not in message, message
    assert "channel" not in message, message


async def test_merged_extras_key_colliding_with_an_overridden_field_rejects() -> None:
    # A base extras key is the section 6 escape hatch: unmanaged where it was
    # written, because the base leaves the declared field unset so the mapping
    # emits nothing of that name. Merging carries it onto a retry whose override
    # DOES set the field, where it is managed, and section 8.1 rejects the
    # collision pre-send.
    #
    # The merge deliberately does not resolve this. Dropping the inherited key
    # would make one config mean two things depending on how it was assembled:
    # rejected when a caller writes both channels, accepted when a merge produces
    # both. Section 6 also forbids silently discarding a conflicting extras value.
    #
    # Not vacuous in two directions. The call-count assertion fails if the merge
    # starts resolving the collision (three calls instead of one), and the
    # category assertion fails if the collision maps to something other than a
    # pre-send request error. Killed by reinstating a drop of the colliding key.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(503, json={"error": {"message": "upstream"}})

    provider = _collision_provider(handler)
    try:
        with pytest.raises(ProviderInvalidRequest) as caught:
            await provider.complete(
                [UserMessage(content="hi")],
                config=RuntimeConfig(extras={"temperature": 0.9, "keep": 1}),
                retry=LlmRetryConfig(
                    max_attempts=3,
                    backoff=deterministic_backoff(0),
                    per_attempt_override=[RuntimeConfig(temperature=0.3)],
                ),
            )
    finally:
        await provider.aclose()

    # Attempt 0 goes out on the base alone, where nothing collides, so the broken
    # retry config is latent until the first retry. That is the ergonomic cost of
    # the reject and the reason the message has to name both channels.
    assert len(bodies) == 1, f"attempt 0 sends, attempt 1 raises pre-send; got {len(bodies)}"
    assert bodies[0]["temperature"] == 0.9
    assert caught.value.category == "provider_invalid_request"
    # The message has to be actionable from the text alone: both channels named,
    # and the fact that the value was inherited rather than written here.
    message = str(caught.value)
    assert "temperature" in message
    assert "per-attempt override" in message, message
    assert "inherited from the base" in message, message
    assert "channel the base used" in message, message


async def test_a_pre_send_collision_on_a_retry_emits_no_attempt_event() -> None:
    # Pins what the reject COSTS in observability, which is a known gap kept
    # deliberately rather than a defect of this change.
    #
    # `build_body` runs outside the attempt's try block, so a pre-send raise on a
    # retry leaves the loop without emitting that attempt's LlmRetryAttemptEvent
    # and without chaining the transient it was retrying. Only the terminal
    # LlmFailedEvent reports it, describing the request attempt 1 was building
    # (test_a_retry_rejected_before_sending_reports_its_own_request).
    #
    # Asserted so the gap is recorded where someone will see it: moving the build
    # inside the try is what makes this go red, and then this test is the thing
    # that tells you to update it.
    #
    # Not vacuous: attempt 0's event DOES fire, so the count distinguishes "no
    # events at all" from "one attempt short".
    from openarmature.llm import LlmRetryConfig

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "upstream"}})

    events, token = _collecting_dispatch()
    provider = _collision_provider(handler)
    try:
        with pytest.raises(ProviderInvalidRequest):
            await provider.complete(
                [UserMessage(content="hi")],
                config=RuntimeConfig(extras={"temperature": 0.9}),
                retry=LlmRetryConfig(
                    max_attempts=3,
                    backoff=deterministic_backoff(0),
                    per_attempt_override=[RuntimeConfig(temperature=0.3)],
                ),
            )
    finally:
        await provider.aclose()
        _release_dispatch(token)

    attempts = [e for e in events if isinstance(e, LlmRetryAttemptEvent)]
    failures = [e for e in events if isinstance(e, LlmFailedEvent)]

    # Attempt 0 reached the wire and reported; attempt 1 raised before sending
    # and reported nothing.
    assert len(attempts) == 1, f"expected only attempt 0 to report, got {len(attempts)}"
    assert attempts[0].llm_attempt_index == 0
    assert len(failures) == 1, "exactly one terminal failure event"
    assert failures[0].error_category == "provider_invalid_request"


async def test_override_keeping_both_values_in_one_channel_retries_cleanly() -> None:
    # The caller-side fix for the collision above, pinned so the documented
    # remedy cannot rot. The base reached for extras, so the override stays in
    # extras: the per-key merge replaces that key and the declared field is never
    # set, so the mapping emits no temperature and nothing is managed.
    #
    # Not vacuous: asserting the retried value (not just the call count) is what
    # fails if the merge stops letting an override's extras key win.
    from openarmature.llm import LlmRetryConfig

    bodies: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(503, json={"error": {"message": "upstream"}})

    provider = _collision_provider(handler)
    try:
        with pytest.raises(ProviderUnavailable):
            await provider.complete(
                [UserMessage(content="hi")],
                config=RuntimeConfig(extras={"temperature": 0.9, "keep": 1}),
                retry=LlmRetryConfig(
                    max_attempts=3,
                    backoff=deterministic_backoff(0),
                    per_attempt_override=[RuntimeConfig(extras={"temperature": 0.3, "seed": 7})],
                ),
            )
    finally:
        await provider.aclose()

    assert len(bodies) == 3, f"every attempt sends; got {len(bodies)}"
    assert bodies[0]["temperature"] == 0.9
    assert bodies[1]["temperature"] == 0.3, "an override extras key replaces that key"
    assert bodies[1]["seed"] == 7
    assert bodies[1]["keep"] == 1, "an unmentioned base key still inherits"


async def test_override_naming_a_declared_field_in_its_own_extras_collides() -> None:
    # A declared field and an extras key of that name collide wherever the two
    # halves came from, so this takes the same section 8.1 path as the inherited
    # case above. Kept as its own case because it is the shape a caller is most
    # likely to write by hand, and because an implementation that resolved the
    # collision at merge time would have to treat the two differently.
    #
    # Not vacuous: dropping a colliding key from the merged extras makes this
    # call succeed instead of raising, so the assertion flips.
    from openarmature.llm import LlmRetryConfig

    calls = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, json={"error": {"message": "upstream"}})

    provider = _collision_provider(handler)
    try:
        with pytest.raises(ProviderInvalidRequest) as caught:
            await provider.complete(
                [UserMessage(content="hi")],
                config=RuntimeConfig(),
                retry=LlmRetryConfig(
                    max_attempts=2,
                    backoff=deterministic_backoff(0),
                    per_attempt_override=[RuntimeConfig(temperature=0.3, extras={"temperature": 0.5})],
                ),
            )
    finally:
        await provider.aclose()

    # Attempt 0 went out (no override applies to it); attempt 1 raised pre-send,
    # so the collision is what stopped it rather than a transport failure.
    assert calls["n"] == 1
    # The advice names the override's own two entries. Sending this caller to the
    # base config would be wrong: the base set no channel for this field, so
    # there is none to match. That is the distinction the hint keys on.
    message = str(caught.value)
    assert "remove one" in message, message
    assert "inherited" not in message, (
        "nothing was inherited here, so the cross-channel advice must not fire: " + message
    )
