"""Run every spec llm-provider conformance fixture against the bundled providers.

The fixtures (``spec/llm-provider/conformance/``) describe a provider's
behavior in terms of wire-format mock responses + expected
``Provider.complete()`` / ``Provider.ready()`` outcomes. A fixture's
``mapping`` selects the provider: :class:`AnthropicProvider` for
``anthropic``, :class:`GeminiProvider` for ``gemini``, :class:`OpenAIProvider`
when absent. The harness drives
the real provider via ``httpx.MockTransport`` so the wire-mapping path
is exercised end-to-end; mocking at the Provider boundary would skip
what we want to verify.

Fixture shapes the harness handles:

- Top-level fixture with ``mock_provider`` + ``calls`` (e.g. 001, 002).
- Cases-shape with shared/per-case ``mock_provider`` and a single
  ``call:`` (e.g. 004 error-categories).
- ``ready`` operation calls (fixture 007).
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, Literal, cast
from urllib.parse import unquote

import httpx
import pytest
from pydantic import BaseModel, SecretStr, ValidationError

from openarmature.llm import (
    TRANSIENT_CATEGORIES,
    AnthropicProvider,
    AssistantMessage,
    ForceTool,
    GeminiProvider,
    LlmProviderError,
    Message,
    OpenAIProvider,
    ProviderInvalidRequest,
    ProviderRateLimit,
    Response,
    RuntimeConfig,
    SystemMessage,
    Tool,
    ToolCall,
    ToolChoice,
    ToolMessage,
    UserMessage,
)

from ._deferral import skip_if_deferred
from .harness import (
    assert_error_carries,
    match_wire_body,
    read_trace,
    request_body,
)
from .harness.capabilities import assert_some_case_ran, capability_skip_reason, report_recognized_skip
from .harness.mock_messages import FixtureSchemaInvalid
from .harness.wire import (
    Bindings,
    check_wire_includes_body,
    match_wire_includes,
    parse_wire_path,
    wire_element_at,
)

CONFORMANCE_DIR = (
    Path(__file__).resolve().parents[2] / "openarmature-spec" / "spec" / "llm-provider" / "conformance"
)


# Fixtures whose implementation lands in a later PR of the 5-proposal batch.
# Skip-marked here so a green test run at this commit means "everything we
# claim to implement passes." Each subsequent PR drops its own rows as it
# lands the underlying support.
_DEFERRED_FIXTURES: dict[str, str] = {
    # Proposal 0038 (Google Gemini wire-format mapping): the atomic mapping is
    # implemented, and its structured output (§8.3.5) is not yet.
    "050-gemini-structured-output-native": "Gemini structured output (0038 partial)",
    "051-gemini-structured-output-fallback": "Gemini structured output (0038 partial)",
    # ----- v0.12.0 cycle spec-pin bump (v0.38.0 -> v0.45.0) -------------
    # Proposal 0047 (implicit prefix-cache wire-byte stability, v0.39.0)
    # — wire-byte hashing across providers. Queued for v0.13.0 LLM
    # provider hardening batch.
    # Proposal 0050 (call-level retry, v0.42.0) — three fixtures exercise
    # the ``retry`` kwarg on ``complete()`` AND assert per-attempt LLM
    # spans (observability §5.5). They stay deferred in this provider
    # harness (which has no observer) and are activated + asserted in
    # test_observability_otel.py::test_call_level_retry_fixture_per_attempt_spans,
    # which drives them through the provider + an OTel observer.
    "056-call-level-retry-transient": ("per-attempt LLM spans; see test_observability_otel.py"),
    "057-call-level-retry-exhaustion": ("per-attempt LLM spans; see test_observability_otel.py"),
    "058-call-level-retry-non-transient-no-retry": ("per-attempt LLM spans; see test_observability_otel.py"),
    # Proposal 0062 (LLM completion streaming, spec v0.71.0) -- the stream
    # flag on complete() + SSE wire handling + the streaming-unsupported
    # rejection. Unimplemented until a later v0.16.0 PR.
    "059-openai-streaming-wire": "Proposal 0062 streaming; not implemented",
    "060-stream-unsupported-mapping-rejects": "Proposal 0062 streaming; not implemented",
    # ----- v0.17.0 spec-pin bump (v0.88.0 -> v0.107.0) ------------------
    # Behavior for each of these shipped + is unit-tested ahead of the pin;
    # the conformance fixture wiring rides the v0.17.0 fixture-wiring PR,
    # except the provider/streaming rows, which stay deferred for their
    # existing reasons (Anthropic 0037 / Gemini 0038 / streaming 0062).
    # Proposal 0095 (spec v0.91.0) adaptive call-level retry + reask.
    "061-call-level-retry-per-attempt-override": (
        "per-attempt LLM spans + wire_requests; see "
        "test_observability_otel.py::test_call_level_reask_retry_fixture"
    ),
    "062-call-level-reask-success": (
        "per-attempt LLM spans + wire_requests; see "
        "test_observability_otel.py::test_call_level_reask_retry_fixture"
    ),
    "063-call-level-reask-budget-exhausted": (
        "per-attempt LLM spans + wire_requests; see "
        "test_observability_otel.py::test_call_level_reask_retry_fixture"
    ),
    "064-call-level-reask-off-by-default": (
        "per-attempt LLM spans + wire_requests; see "
        "test_observability_otel.py::test_call_level_reask_retry_fixture"
    ),
    "065-call-level-reask-compose-override": (
        "per-attempt LLM spans + wire_requests; see "
        "test_observability_otel.py::test_call_level_reask_retry_fixture"
    ),
    "066-call-level-reask-transient-interleave": (
        "per-attempt LLM spans + wire_requests; see "
        "test_observability_otel.py::test_call_level_reask_retry_fixture"
    ),
    # Proposal 0101 (spec v0.96.0) malformed usage counter.
    "071-usage-counter-malformed-streaming-terminal-chunk": (
        "Proposal 0101 malformed streaming terminal chunk; streaming not implemented (0062)"
    ),
    # Proposal 0105 (spec v0.100.0) managed-field collision, streaming arm.
    "073-managed-stream-options-collision": (
        "Proposal 0105 stream_options collision; streaming not implemented (0062)"
    ),
    "077-managed-declared-stream-collision": (
        "Proposal 0108 stream collision; streaming not implemented (0062)"
    ),
    # ----- v0.18.0 spec-pin bump (v0.119.1 -> v0.121.0) -----------------
    # Proposal 0128 (spec v0.121.0): Anthropic and Gemini streaming, plus the
    # empty-content and strip rules that came with it.
    "084-anthropic-stream-text": "streaming not implemented (0062)",
    "085-anthropic-stream-tool-input": "streaming not implemented (0062)",
    "087-anthropic-stream-unmodeled-events": ("streaming not implemented (0062)"),
    "088-anthropic-stream-error-event": ("streaming not implemented (0062)"),
    "089-gemini-stream-error-chunk": "streaming not implemented (0062)",
    "090-gemini-stream-text-usage": "streaming not implemented (0062)",
    "091-gemini-stream-function-call": "streaming not implemented (0062)",
    "093-gemini-stream-safety-finish": "streaming not implemented (0062)",
    "095-gemini-blocked-prompt-stream": "streaming not implemented (0062)",
    "098-anthropic-stream-truncated": "streaming not implemented (0062)",
    "099-gemini-stream-truncated": "streaming not implemented (0062)",
    "101-gemini-empty-structured-output-no-reask": "Gemini structured output (0038 partial)",
    "103-anthropic-refusal-streamed": "streaming not implemented (0062)",
    "105-openai-stream-empty-delta-no-event": "streaming not implemented (0062)",
    # ----- v0.19.0 spec-pin bump (v0.121.0 -> v0.122.0) -----------------
}

# Per-case deferrals within an otherwise-activated fixture, keyed by
# ``(fixture_stem, case_name)``. The case loop skips a matching case and reports
# it as a RecognizedSkip, so the deferral shows on a passing run; a pytest.skip
# would also hide the sibling cases that do run.
_DEFERRED_CASES: dict[tuple[str, str], str] = {
    # Proposal 0108's stream field on the Anthropic mapping: the streamed
    # cases need complete(stream=...), which is proposal 0062.
    ("078-managed-anthropic-stream-reject", "extras_stream_false_on_streamed_call_rejected_pre_send"): (
        "streamed call; streaming not implemented (0062)"
    ),
    ("078-managed-anthropic-stream-reject", "extras_stream_true_on_streamed_call_no_op"): (
        "streamed call; streaming not implemented (0062)"
    ),
    # Proposal 0128's streamed Anthropic thinking: the two atomic cases, which
    # send thinking blocks back as history, run.
    ("086-anthropic-stream-thinking", "thinking_redacted_and_text_stream"): (
        "streamed call; streaming not implemented (0062)"
    ),
    ("086-anthropic-stream-thinking", "display_omitted_gives_empty_signed_thinking_block"): (
        "streamed call; streaming not implemented (0062)"
    ),
    # Proposal 0126's streamed refusal (llm-provider §8.1.6) needs streaming,
    # which is proposal 0062.
    ("083-openai-refusal-finish-reason", "streamed_refusal_maps_to_content_filter"): (
        "streamed refusal; streaming not implemented (0062)"
    ),
    ("083-openai-refusal-finish-reason", "streamed_null_refusal_leaves_content_and_stop"): (
        "streamed refusal; streaming not implemented (0062)"
    ),
    # Proposal 0128's streamed Gemini cases: the atomic ones run.
    ("092-gemini-stream-thought-and-signed-parts", "streamed_thought_text_and_signed_parts"): (
        "streamed call; streaming not implemented (0062)"
    ),
    (
        "092-gemini-stream-thought-and-signed-parts",
        "streamed_signed_thought_piece_gives_two_thinking_blocks",
    ): ("streamed call; streaming not implemented (0062)"),
    ("092-gemini-stream-thought-and-signed-parts", "empty_unsigned_part_after_function_call_left_out"): (
        "streamed call; streaming not implemented (0062)"
    ),
    ("097-gemini-unmodeled-part", "streamed_unmodeled_part_between_text_parts"): (
        "streamed call; streaming not implemented (0062)"
    ),
    # Proposal 0129's cache usage: the streamed merge needs streaming.
    ("111-anthropic-cache-usage", "streamed_usage_from_message_start"): (
        "streamed call; streaming not implemented (0062)"
    ),
    ("111-anthropic-cache-usage", "streamed_null_delta_counters_replace_nothing"): (
        "streamed call; streaming not implemented (0062)"
    ),
}


def _fixture_paths() -> list[Path]:
    return sorted(CONFORMANCE_DIR.glob("[0-9][0-9][0-9]-*.yaml"))


def _fixture_id(path: Path) -> str:
    return path.stem


def _load(path: Path) -> dict[str, Any]:
    return read_trace.load(path)


# ---------------------------------------------------------------------------
# Mock-transport machinery
# ---------------------------------------------------------------------------

# Fixture 001's header: a mock echo, replaced in the served body by the
# tool_choice name the request carried, so a coercion case's mock can answer
# with the synthetic tool the implementation named.
_REQUEST_TOOL_CHOICE_NAME = "<request_tool_choice_name>"


def _echo_request(body: Any, request: httpx.Request) -> Any:
    def tool_choice_name() -> str:
        tool_choice = request_body(request).get("tool_choice")
        name = (
            cast("Mapping[str, Any]", tool_choice).get("name") if isinstance(tool_choice, Mapping) else None
        )
        if not isinstance(name, str):
            raise AssertionError(
                f"the mock echoes {_REQUEST_TOOL_CHOICE_NAME}, but the request names no tool"
            )
        return name

    def substitute(value: Any) -> Any:
        if value == _REQUEST_TOOL_CHOICE_NAME:
            return tool_choice_name()
        if isinstance(value, Mapping):
            return {k: substitute(v) for k, v in cast("Mapping[str, Any]", value).items()}
        if isinstance(value, list):
            return [substitute(v) for v in cast("list[Any]", value)]
        return value

    return substitute(body)


def _build_handler(
    responses: list[Mapping[str, Any]],
) -> tuple[httpx.MockTransport, list[httpx.Request], dict[int, Any]]:
    """Build an httpx.MockTransport that hands back the configured
    responses in order, plus a list that captures each outbound
    request for round-trip assertions and the body served to each
    request, keyed by the request's ``id``."""
    captured: list[httpx.Request] = []
    served: dict[int, Any] = {}
    iterator = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        try:
            spec = next(iterator)
        except StopIteration as exc:
            raise AssertionError(f"mock provider exhausted at request {len(captured)}") from exc
        body = _echo_request(spec.get("body"), request)
        served[id(request)] = body
        if spec.get("connection_failure"):
            # Simulate connect error before any HTTP response.
            raise httpx.ConnectError("simulated connection failure")
        status = int(spec.get("status", 200))
        headers_raw = cast("Mapping[str, Any]", spec.get("headers") or {})
        headers = {str(k): str(v) for k, v in headers_raw.items()}
        if body is None:
            return httpx.Response(status, headers=headers)
        return httpx.Response(
            status,
            headers=headers,
            content=json.dumps(body).encode("utf-8"),
            extensions={},
        )

    return httpx.MockTransport(handler), captured, served


_Provider = OpenAIProvider | AnthropicProvider | GeminiProvider


def _build_provider(
    mock_provider_cfg: Mapping[str, Any],
    *,
    model: str = "test-model",
    mapping: str | None = None,
) -> tuple[_Provider, list[httpx.Request], dict[int, Any]]:
    # Some fixtures (007 ready-check) use ``health_endpoint`` instead
    # of ``responses`` — that's the same shape, just one entry.
    readiness_probe: Literal["models", "chat_completions", "both"] = "chat_completions"
    if "health_endpoint" in mock_provider_cfg:
        health_endpoint = cast("Mapping[str, Any]", mock_provider_cfg["health_endpoint"])
        responses: list[Mapping[str, Any]] = [health_endpoint]
        # The spec fixture intentionally leaves the probe shape to the
        # implementation (007 comment: "the implementation's chosen probe").
        # Pick the OpenAIProvider readiness_probe mode that matches the
        # fixture's mocked path so the mock is actually exercised. Fixtures
        # 007's cases all mock ``/v1/models``, so the catalog probe is what
        # they verify; a future fixture mocking ``/v1/chat/completions``
        # would automatically route to the chat probe. A missing ``path``
        # field leaves us at the OpenAIProvider default; all current
        # fixtures populate ``path``, so this branch is unreachable in
        # practice and the fallthrough is only defensive.
        endpoint_path = health_endpoint.get("path")
        if endpoint_path == "/v1/models":
            readiness_probe = "models"
        elif endpoint_path == "/v1/chat/completions":
            readiness_probe = "chat_completions"
    else:
        responses = cast(
            "list[Mapping[str, Any]]",
            mock_provider_cfg.get("responses") or [],
        )
    transport, captured, served = _build_handler(responses)
    capabilities = cast("Mapping[str, Any]", mock_provider_cfg.get("capabilities") or {})
    if mapping == "anthropic":
        # conformance-adapter §5.11: `supports_native_structured_output: false`
        # sends the call down the mapping's fallback, which for this adapter is
        # tool-call coercion (anthropic_fallback_tool_coercion).
        coerce = capabilities.get("supports_native_structured_output", True) is False
        provider: _Provider = AnthropicProvider(
            model=model,
            api_key=SecretStr("test-key"),
            base_url="http://mock-llm.test",
            transport=transport,
            structured_output="tool_coercion" if coerce else "native",
        )
        return provider, captured, served
    if mapping == "gemini":
        provider = GeminiProvider(
            model=model,
            api_key=SecretStr("test-key"),
            base_url="http://mock-llm.test",
            transport=transport,
        )
        return provider, captured, served
    if mapping is not None:
        raise AssertionError(f"fixture names a mapping this harness does not build: {mapping!r}")
    # ``capabilities.supports_native_response_format: false`` switches
    # the provider into prompt-augmentation fallback mode for structured
    # output. Absent or true ⇒ native path (default).
    supports_native = capabilities.get("supports_native_response_format", True)
    force_fallback = supports_native is False
    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model=model,
        api_key="test-key",
        transport=transport,
        force_prompt_augmentation_fallback=force_fallback,
        readiness_probe=readiness_probe,
    )
    return provider, captured, served


# ---------------------------------------------------------------------------
# Message + tool translation: fixture YAML -> typed objects
# ---------------------------------------------------------------------------


def _build_message(raw: Mapping[str, Any]) -> Message:
    role = raw["role"]
    # llm-provider §3: any role may carry a cache_breakpoint marker. A block's
    # own marker rides in the block mapping that Pydantic parses.
    marker = raw.get("cache_breakpoint")
    if role == "system":
        return SystemMessage(content=cast("str", raw["content"]), cache_breakpoint=marker)
    if role == "user":
        # Per spec §3, user content is str OR a list of content blocks.
        # Pydantic's discriminated union on the block ``type`` field
        # parses each dict in the list to the right TextBlock /
        # ImageBlock variant automatically.
        return UserMessage(content=raw["content"], cache_breakpoint=marker)
    if role == "assistant":
        tool_calls_raw = raw.get("tool_calls")
        tool_calls: list[ToolCall] | None = None
        if tool_calls_raw:
            tool_calls = [
                ToolCall(
                    id=cast("str", tc["id"]),
                    name=cast("str", tc["name"]),
                    arguments=tc.get("arguments"),
                    signature=tc.get("signature"),
                )
                for tc in cast("list[Mapping[str, Any]]", tool_calls_raw)
            ]
        # A string, or a list of text / thinking / redacted-thinking blocks
        # that Pydantic parses on the block ``type``.
        return AssistantMessage(
            content=raw.get("content") or "", tool_calls=tool_calls, cache_breakpoint=marker
        )
    if role == "tool":
        return ToolMessage(
            content=cast("str", raw["content"]),
            tool_call_id=cast("str", raw["tool_call_id"]),
            cache_breakpoint=marker,
        )
    raise AssertionError(f"unknown message role in fixture: {role!r}")


def _build_tools(raw_list: list[Mapping[str, Any]] | None) -> list[Tool] | None:
    if not raw_list:
        return None
    return [
        Tool(
            name=cast("str", t["name"]),
            description=cast("str", t["description"]),
            parameters=cast("dict[str, Any]", t["parameters"]),
            cache_breakpoint=t.get("cache_breakpoint"),
        )
        for t in raw_list
    ]


def _build_tool_choice(raw: Any) -> ToolChoice | None:
    """Translate a fixture's ``tool_choice:`` value into the
    :class:`ToolChoice` discriminated-union value.

    Two YAML shapes:

    - String: ``auto`` / ``required`` / ``none`` — passes through
      verbatim.
    - Dict: ``{type: tool, name: X}`` — constructed into a
      :class:`ForceTool` record. The wire-side rename (``tool`` →
      ``function``) happens inside the provider, not at parse time.

    Returns ``None`` when the fixture omits ``tool_choice``; the
    provider's own default applies on the wire.
    """
    if raw is None:
        return None
    if isinstance(raw, str):
        return cast("ToolChoice", raw)
    if isinstance(raw, dict):
        return ForceTool.model_validate(raw)
    raise AssertionError(f"unrecognized tool_choice shape in fixture: {raw!r}")


# ---------------------------------------------------------------------------
# Assertion helpers
# ---------------------------------------------------------------------------


async def _maybe_with_retry(
    operation: Callable[[], Awaitable[Any]],
    retry_cfg: Mapping[str, Any] | None,
) -> Any:
    """Optionally wrap an LLM-provider call in retry-middleware
    semantics. The harness simulates RetryMiddleware's default
    classifier (transient if exc.category is in TRANSIENT_CATEGORIES,
    non-transient otherwise) without dragging the graph-engine into
    LLM-provider conformance. ``classifier`` other than ``"default"``
    is not yet supported — raises AssertionError.
    """
    if retry_cfg is None:
        return await operation()
    classifier = retry_cfg.get("classifier", "default")
    if classifier != "default":
        raise AssertionError(f"retry_middleware classifier {classifier!r} not yet supported")
    max_attempts = int(retry_cfg.get("max_attempts", 1))
    attempts = 0
    while True:
        attempts += 1
        try:
            return await operation()
        except LlmProviderError as exc:
            if attempts >= max_attempts:
                raise
            if exc.category not in TRANSIENT_CATEGORIES:
                raise


# conformance-adapter §5.16: for `mapping: gemini` an expected body's `model` is
# compared with the request URL's `{model}` segment, as llm-provider §8.3.1
# puts the model in the path and not the body.
_GEMINI_MODEL_SEGMENT = re.compile(r"/models/([^/:]+):generateContent$")


# The path as sent, percent-encoding kept, to compare with a provider's
# `_request_path`, which encodes the model.
def _sent_path(request: httpx.Request) -> str:
    return request.url.raw_path.split(b"?", 1)[0].decode("ascii")


async def test_the_sent_path_keeps_the_models_percent_encoding() -> None:
    # No fixture model needs encoding, so this is the check that fails if
    # _sent_path compares the decoded path with the encoded _request_path.
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        reply = {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        }
        return httpx.Response(200, json=reply)

    provider = GeminiProvider(
        model="gemini 3:x", base_url="http://test", transport=httpx.MockTransport(handler)
    )
    try:
        await provider.complete([UserMessage(content="hi")])
    finally:
        await provider.aclose()
    [request] = sent
    expected = "/v1beta/models/gemini%203%3Ax:generateContent"
    assert _sent_path(request) == provider._request_path == expected  # pyright: ignore[reportPrivateUsage]


def _sent_body(request: httpx.Request, *, model_in_path: bool) -> dict[str, Any]:
    body = request_body(request)
    if not model_in_path:
        return body
    assert "model" not in body, "a Gemini request carries the model in its path, not its body"
    path = _sent_path(request)
    match = _GEMINI_MODEL_SEGMENT.search(path)
    assert match is not None, f"no model segment in the request path {path!r}"
    return {**body, "model": unquote(match.group(1))}


def _assert_wire_expectations(
    *,
    call_spec: Mapping[str, Any],
    captured: list[httpx.Request],
    wire_count_before: int,
    path: str,
    bindings: Bindings,
    model_in_path: bool = False,
) -> None:
    """Check the wire-request assertions against the completion requests
    this call sent to ``path``."""
    # conformance-adapter §5.16 (proposal 0127): the mapping form of
    # `expected_wire_request` and the includes form each assert that exactly
    # one request was sent; the list form names every request, in order.
    exact = call_spec.get("expected_wire_request")
    includes = cast("Mapping[str, Any] | None", call_spec.get("expected_wire_request_includes"))
    at = cast("Mapping[str, Any] | None", call_spec.get("expected_wire_request_at"))
    absent = cast("list[str] | None", call_spec.get("expected_wire_request_absent_keys"))
    count = call_spec.get("expected_wire_request_count")
    if exact is not None and includes is not None:
        raise FixtureSchemaInvalid("expected_wire_request and expected_wire_request_includes at one position")
    # §5.16: the exact body already fixes every element.
    if exact is not None and at is not None:
        raise FixtureSchemaInvalid("expected_wire_request and expected_wire_request_at at one position")
    at_paths = {key: parse_wire_path(key) for key in at} if at is not None else {}
    bodies = [
        _sent_body(r, model_in_path=model_in_path)
        for r in captured[wire_count_before:]
        if _sent_path(r) == path
    ]
    if count is not None:
        implied = None
        if includes is not None or at is not None:
            implied = 1
        elif exact is not None:
            implied = len(cast("list[Any]", exact)) if isinstance(exact, list) else 1
        if implied is not None and implied != count:
            raise FixtureSchemaInvalid(
                f"expected_wire_request_count {count} disagrees with the {implied} request(s) "
                "the body form names"
            )
        assert len(bodies) == count, f"expected_wire_request_count: actual={len(bodies)}, expected={count}"
    if exact is not None:
        expected_bodies = cast("list[Any]", exact) if isinstance(exact, list) else [exact]
        assert len(bodies) == len(expected_bodies), (
            f"expected_wire_request names {len(expected_bodies)} request(s); the call sent {len(bodies)}"
        )
        for body, want in zip(bodies, expected_bodies, strict=True):
            match_wire_body(body, want, bindings=bindings)
    if includes is not None:
        check_wire_includes_body(includes)
        assert len(bodies) == 1, (
            f"expected_wire_request_includes asserts one request; the call sent {len(bodies)}"
        )
        match_wire_includes(bodies[0], includes, bindings=bindings)
    if at is not None:
        assert len(bodies) == 1, f"expected_wire_request_at asserts one request; the call sent {len(bodies)}"
        for key, want in at.items():
            found, element = wire_element_at(bodies[0], at_paths[key])
            assert found, f"expected_wire_request_at: the request has nothing at {key}"
            match_wire_body(element, want, path=key, bindings=bindings)
    if absent is not None:
        for idx, body in enumerate(bodies):
            present = [key for key in absent if key in body]
            assert not present, (
                f"request {idx} carries {present}, which expected_wire_request_absent_keys excludes"
            )


def _last_completion_request(
    captured: list[httpx.Request],
    since: int,
    path: str,
) -> httpx.Request | None:
    """Pick the most recent completion request to ``path`` captured at or
    after ``since`` (the wire-count baseline before this call started).
    The mock transport sees other requests too (e.g., /v1/models on
    ready()); skipping other URLs keeps the wire-shape assertions
    targeted at the operation under test.
    """
    for req in reversed(captured[since:]):
        if _sent_path(req) == path:
            return req
    return None


def _assert_response_matches(actual: Response, expected: Mapping[str, Any], served_body: Any) -> None:
    """Verify ``actual`` matches the fixture's ``expected.response``
    block. Each ``raw_check.required_keys`` key must appear in ``raw``
    with the value the mock served for this call, and each
    ``raw_check.equals`` key with the value given for it. Other keys may
    also be present."""
    expected_msg = cast("Mapping[str, Any]", expected.get("message") or {})
    if "content" in expected_msg:
        # YAML loads `null` as None — the spec sometimes uses null for
        # tool-call-only messages; our AssistantMessage stores empty
        # string for that case.
        expected_content = expected_msg["content"]
        actual_content: Any = actual.message.content
        if isinstance(actual_content, list):
            actual_content = [
                block.model_dump(mode="json", exclude_none=True)
                for block in cast("list[BaseModel]", actual_content)
            ]
        elif actual_content == "" and expected_content is None:
            # The OpenAI fixtures write a tool-call-only reply's content as
            # null; the message holds "".
            actual_content = None
        expected_content = _without_absent_keys(expected_content, actual_content, "content block")
        assert actual_content == expected_content, (
            f"content mismatch: actual={actual_content!r}, expected={expected_content!r}"
        )
    if "tool_calls" in expected_msg:
        expected_tool_calls = cast("list[dict[str, Any]] | None", expected_msg["tool_calls"])
        if expected_tool_calls is None:
            assert actual.message.tool_calls is None, (
                f"expected no tool_calls, got {actual.message.tool_calls}"
            )
        else:
            assert actual.message.tool_calls is not None, "expected tool_calls but got none"
            actual_tcs = [
                {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                | ({"signature": tc.signature} if tc.signature is not None else {})
                for tc in actual.message.tool_calls
            ]
            expected_tool_calls = _without_absent_keys(expected_tool_calls, actual_tcs, "tool call")
            assert actual_tcs == expected_tool_calls, (
                f"tool_calls mismatch: actual={actual_tcs}, expected={expected_tool_calls}"
            )
    if "finish_reason" in expected:
        assert actual.finish_reason == expected["finish_reason"]
    if "usage" in expected:
        expected_usage = expected["usage"]
        actual_usage_full = actual.usage.model_dump()
        # Subset comparison when the fixture asserts about specific
        # usage fields: spec fixtures pin which fields MUST be present
        # with what values. Impl-extension fields outside the fixture's
        # expected set (e.g., the 0047 cache-stat fields on impls that
        # have adopted them but against fixtures that pre-date the
        # proposal) are ignored when the fixture doesn't assert about
        # them. A fixture key that's absent from actual surfaces as a
        # missing key in the filtered dict and fails the comparison;
        # the impl can't silently drop a field the spec requires.
        #
        # Non-mapping expected_usage (e.g., a fixture sets usage: null)
        # falls back to direct comparison so the assertion fires with a
        # clean shape mismatch rather than crashing on the subset filter.
        if isinstance(expected_usage, dict):
            actual_usage = {k: v for k, v in actual_usage_full.items() if k in expected_usage}
        else:
            actual_usage = actual_usage_full
        assert actual_usage == expected_usage, (
            f"usage mismatch: actual={actual_usage}, expected={expected_usage}"
        )
    # conformance-adapter §8.4: an absent field and one recorded as null are the
    # same state. A name that is not a Usage field fails, so a misspelled key
    # cannot pass as absent.
    for key in cast("list[str]", expected.get("usage_absent_keys") or []):
        fields = actual.usage.model_dump()
        assert key in fields, f"usage_absent_keys names {key!r}, which is not a Usage field"
        assert fields[key] is None, f"usage.{key} MUST be absent; found {fields[key]!r}"
    raw_check = cast("Mapping[str, Any] | None", expected.get("raw_check"))
    if raw_check:
        unread = set(raw_check) - {"required_keys", "equals"}
        assert not unread, f"raw_check carries sub-keys this runner does not apply: {sorted(unread)}"
        # Fixture 001 defines required_keys as a subset assertion: each key
        # appears in raw with the same value as the mock body.
        required = cast("list[str]", raw_check.get("required_keys") or [])
        if required:
            assert isinstance(served_body, Mapping), "raw_check found no body served to this call"
            body = cast("Mapping[str, Any]", served_body)
            for key in required:
                assert key in actual.raw, f"raw missing required key {key!r}"
                assert actual.raw[key] == body.get(key), (
                    f"raw[{key!r}] is not the value the mock served: raw={actual.raw[key]!r}, "
                    f"served={body.get(key)!r}"
                )
        # Fixture 001 defines equals as top-level raw keys mapped to their
        # expected values, compared by deep equality. Python's == also lets a
        # boolean match a number, which the 0127 matching rules forbid; the
        # 0127 note in conformance.toml lists that gap.
        equals = cast("Mapping[str, Any]", raw_check.get("equals") or {})
        for key, value in equals.items():
            assert key in actual.raw, f"raw missing key {key!r} that raw_check.equals names"
            assert actual.raw[key] == value, (
                f"raw[{key!r}] mismatch: raw={actual.raw[key]!r}, expected={value!r}"
            )
    if "parsed" in expected:
        expected_parsed = expected["parsed"]
        actual_parsed = actual.parsed
        # BaseModel-class fixture cases would surface a BaseModel
        # instance on actual.parsed; the fixtures here only use the
        # dict-schema form, so a dict equality compare is sufficient.
        # Future fixtures driving the Pydantic-class overload can
        # extend this with a model_dump() comparison.
        assert actual_parsed == expected_parsed, (
            f"parsed mismatch: actual={actual_parsed!r}, expected={expected_parsed!r}"
        )


# conformance-adapter §8.4: an entry's `absent_keys` names keys the actual entry
# at that position must lack. Returns the expected entries without the key, for
# the equality check that follows.
def _without_absent_keys(expected: Any, actual: Any, label: str) -> Any:
    if not isinstance(expected, list):
        return expected
    actual_entries = cast("list[Any]", actual) if isinstance(actual, list) else []
    out: list[Any] = []
    for idx, entry in enumerate(cast("list[Any]", expected)):
        if isinstance(entry, Mapping) and "absent_keys" in entry:
            mapping = cast("Mapping[str, Any]", entry)
            absent = cast("list[str]", mapping["absent_keys"])
            if idx < len(actual_entries) and isinstance(actual_entries[idx], Mapping):
                present = [key for key in absent if key in actual_entries[idx]]
                assert not present, f"{label} {idx} carries {present}, which absent_keys excludes"
            entry = {key: value for key, value in mapping.items() if key != "absent_keys"}
        out.append(entry)
    return out


def _assert_raises_matches(
    excinfo: pytest.ExceptionInfo[LlmProviderError],
    expected: Mapping[str, Any],
) -> None:
    err = excinfo.value
    assert err.category == expected["category"], (
        f"category mismatch: actual={err.category!r}, expected={expected['category']!r}"
    )
    if "retry_after_seconds" in expected:
        assert isinstance(err, ProviderRateLimit)
        assert err.retry_after == expected["retry_after_seconds"]


# ---------------------------------------------------------------------------
# Test driver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture_path", _fixture_paths(), ids=_fixture_id)
async def test_llm_provider_fixture(fixture_path: Path) -> None:
    fixture_id = fixture_path.stem
    skip_if_deferred(fixture_id, _DEFERRED_FIXTURES)
    spec = _load(fixture_path)

    if "cases" in spec:
        excluded: dict[str, str] = {}
        ran = 0
        for case in cast("list[dict[str, Any]]", spec["cases"]):
            case_name = cast("str", case.get("name") or "<unnamed>")
            deferral = _DEFERRED_CASES.get((fixture_id, case_name))
            if deferral is not None:
                excluded[case_name] = f"per-case deferral: {deferral}"
                report_recognized_skip(fixture_id, case_name, f"per-case deferral: {deferral}")
                continue
            gated = capability_skip_reason(case.get("requires_capability"))
            if gated is not None:
                excluded[case_name] = gated
                report_recognized_skip(fixture_id, case_name, gated)
                continue
            ran += 1
            try:
                await _run_one_case(case, mapping=spec.get("mapping"))
            except AssertionError as e:
                raise AssertionError(f"case {case_name!r}: {e}") from e
        assert_some_case_ran(fixture_id, ran, excluded)
        return

    # A single-case fixture has no siblings to abandon, so its gate is a real skip.
    gated = capability_skip_reason(spec.get("requires_capability"))
    if gated is not None:
        pytest.skip(f"{fixture_id}: {gated}")
    await _run_one_case(spec, mapping=spec.get("mapping"))


# No fixture names the model its provider is bound to; each expects it on the
# wire. Bind the model the first expected wire request names, so a fixture
# written for gpt-test or claude-test sees its own, and keep test-model for
# the rest. The wire assertion still checks the provider sends its bound model.
def _bound_model(spec: Mapping[str, Any]) -> str:
    for call_spec in _iter_calls(spec):
        wire: Any = call_spec.get("expected_wire_request") or call_spec.get("expected_wire_request_includes")
        if isinstance(wire, list):
            wire = cast("list[Any]", wire)[0] if wire else None
        model = cast("Mapping[str, Any]", wire).get("model") if isinstance(wire, Mapping) else None
        if isinstance(model, str):
            return model
    return "test-model"


async def _run_one_case(spec: Mapping[str, Any], *, mapping: str | None) -> None:
    """Run one fixture or one case from a cases-shape fixture.

    A case has either:
    - top-level ``calls: [...]`` (multi-call fixture, e.g. 001, 002)
    - top-level ``call: {...}`` (single-call case, e.g. each 004 sub-case)
    - top-level ``mock_provider:`` configures the wire mock
    """
    mock_cfg = cast("Mapping[str, Any]", spec.get("mock_provider") or {})
    provider, captured, served = _build_provider(mock_cfg, model=_bound_model(spec), mapping=mapping)
    sent_per_call: list[list[httpx.Request]] = []
    # conformance-adapter §5.10: one binding scope covers the whole case.
    bindings: Bindings = {}
    try:
        for call_spec in _iter_calls(spec):
            before = len(captured)
            await _run_one_call(provider, call_spec, captured, served, bindings)
            sent_per_call.append(captured[before:])
    finally:
        await provider.aclose()
    identical = cast("Mapping[str, Any] | None", spec.get("expected_wire_bytes_identical"))
    if identical is not None:
        _assert_wire_bytes_identical(identical, sent_per_call, provider._request_path)  # pyright: ignore[reportPrivateUsage]


# llm-provider §8 wire-byte stability: the named calls' completion requests
# carry byte-identical bodies, compared as sent rather than parsed.
def _assert_wire_bytes_identical(
    identical: Mapping[str, Any], sent_per_call: list[list[httpx.Request]], path: str
) -> None:
    indexes = cast("list[int]", identical["calls"])
    assert len(indexes) >= 2, "expected_wire_bytes_identical names fewer than two calls"
    bodies: list[bytes] = []
    for index in indexes:
        sent = [r for r in sent_per_call[index] if _sent_path(r) == path]
        assert len(sent) == 1, f"call {index} sent {len(sent)} completion request(s); expected one"
        bodies.append(sent[0].content)
    for index, body in zip(indexes[1:], bodies[1:], strict=True):
        assert body == bodies[0], (
            f"call {index}'s wire body differs from call {indexes[0]}'s:\n{body!r}\n{bodies[0]!r}"
        )


# Keys that may live as siblings to a ``call:`` block in a cases-shape
# fixture but are conceptually call-level metadata. ``_iter_calls``
# copies these from the case into the yielded call so the test runner
# sees them in one place.
_CASE_LEVEL_CALL_KEYS = (
    "expected",
    "expected_wire_request",
    "expected_wire_request_includes",
    "expected_wire_request_at",
    "expected_wire_request_absent_keys",
    "expected_wire_request_count",
    "response_schema",
    "retry_middleware",
)


def _iter_calls(spec: Mapping[str, Any]) -> Iterator[Mapping[str, Any]]:
    """Yield each call dict with its case-level metadata attached.

    Two shapes the fixtures use:
    - ``calls: [{operation, messages, expected, ...}]`` — call and
      expected are siblings inside each call entry.
    - ``call: {operation, messages, ...}`` + sibling ``expected: ...``
      (and possibly ``expected_wire_request:``, ``response_schema:``,
      ``retry_middleware:``) — the case-shape, where call-level
      metadata lives alongside the call. All sibling keys in
      ``_CASE_LEVEL_CALL_KEYS`` are folded into the call dict here so
      the runner reads them from one place. The nested ``call`` block
      takes precedence when both are present.
    """
    if "calls" in spec:
        yield from cast("list[Mapping[str, Any]]", spec["calls"])
    elif "call" in spec:
        # `.copy()` rather than `dict()`: the copy keeps recording the keys read
        # from it, which the nested read check counts.
        call = cast("dict[str, Any]", spec["call"]).copy()
        for key in _CASE_LEVEL_CALL_KEYS:
            if key in spec and key not in call:
                call[key] = spec[key]
        yield call
    else:
        raise AssertionError("fixture has neither `calls` nor `call` block")


async def _run_one_call(
    provider: _Provider,
    call_spec: Mapping[str, Any],
    captured: list[httpx.Request],
    served: Mapping[int, Any],
    bindings: Bindings,
) -> None:
    operation = call_spec.get("operation", "complete")
    expected = cast("Mapping[str, Any]", call_spec.get("expected") or {})
    response_schema = call_spec.get("response_schema")
    retry_mw_cfg = cast("Mapping[str, Any] | None", call_spec.get("retry_middleware"))
    config_block = call_spec.get("config")
    # The fixture's `config.extras: {...}` sub-block maps straight onto the
    # config's `extras` container (0122), so it passes through rather than being
    # flattened into the declared-field kwargs.
    if config_block:
        config = RuntimeConfig(**cast("Mapping[str, Any]", config_block))
    else:
        config = None

    if operation == "complete":
        # Per spec §3 "Validation timing" — complete() validates at
        # the boundary. Pydantic also catches per-role constraints at
        # message construction time. The fixture treats both layers as
        # the same boundary check (the user's mental model is "calling
        # complete() with a malformed input raises"), so wrap the
        # construction in the raises path so a pydantic ValidationError
        # surfaces as ProviderInvalidRequest.
        wire_count_before = len(captured)
        path = provider._request_path  # pyright: ignore[reportPrivateUsage]
        if "raises" in expected:
            with pytest.raises(LlmProviderError) as excinfo:
                try:
                    messages = [
                        _build_message(m) for m in cast("list[Mapping[str, Any]]", call_spec["messages"])
                    ]
                    tools = _build_tools(cast("list[Mapping[str, Any]] | None", call_spec.get("tools")))
                    tool_choice = _build_tool_choice(call_spec.get("tool_choice"))
                except ValidationError as ve:
                    raise ProviderInvalidRequest(str(ve)) from ve
                await _maybe_with_retry(
                    lambda: provider.complete(
                        messages,
                        tools,
                        config,
                        response_schema=response_schema,
                        tool_choice=tool_choice,
                    ),
                    retry_mw_cfg,
                )
            _assert_raises_matches(excinfo, expected["raises"])
            carries = cast(
                "Mapping[str, Any] | None",
                cast("Mapping[str, Any]", expected["raises"]).get("carries"),
            )
            if carries:
                assert_error_carries(excinfo.value, carries)
        else:
            messages = [_build_message(m) for m in cast("list[Mapping[str, Any]]", call_spec["messages"])]
            messages_snapshot = [m.model_dump(mode="json") for m in messages]
            tools = _build_tools(cast("list[Mapping[str, Any]] | None", call_spec.get("tools")))
            tool_choice = _build_tool_choice(call_spec.get("tool_choice"))
            response = await _maybe_with_retry(
                lambda: provider.complete(
                    messages,
                    tools,
                    config,
                    response_schema=response_schema,
                    tool_choice=tool_choice,
                ),
                retry_mw_cfg,
            )
            last_request = _last_completion_request(captured, wire_count_before, path)
            _assert_response_matches(
                response,
                cast("Mapping[str, Any]", expected.get("response") or {}),
                served.get(id(last_request)) if last_request is not None else None,
            )
            if expected.get("caller_messages_unmodified") is True:
                post_snapshot = [m.model_dump(mode="json") for m in messages]
                assert post_snapshot == messages_snapshot, (
                    "caller_messages_unmodified: messages list mutated by complete()"
                )

        _assert_wire_expectations(
            call_spec=call_spec,
            captured=captured,
            wire_count_before=wire_count_before,
            path=path,
            bindings=bindings,
            model_in_path=isinstance(provider, GeminiProvider),
        )
        return

    if operation == "ready":
        if "raises" in expected:
            with pytest.raises(LlmProviderError) as excinfo:
                await provider.ready()
            _assert_raises_matches(excinfo, expected["raises"])
        else:
            await provider.ready()
            success = expected.get("success")
            if success is not None:
                assert bool(success), "fixture marked ready() expected.success: false but call succeeded"
        return

    raise AssertionError(f"unknown operation in fixture: {operation!r}")
