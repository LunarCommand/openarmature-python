"""Run spec observability conformance fixtures (001-011) against OTelObserver.

Driven fixtures:

- **001-basic-trace** — full span shape.
- **002-subgraph-hierarchy** — synthetic dispatch span +
  inner-node parenting.
- **003-error-status** — ERROR status mapping for the
  ``node_exception`` case.
- **005-llm-provider-span-nested** — LLM span +
  ``disable_llm_spans`` opt-out + TracerProvider isolation.
- **007-retry-attempt-spans** — sibling attempt spans with
  per-attempt ``attempt_index`` under retry middleware.
- **008-detached-trace-mode** — detached subgraph
  + detached fan-out + cross-trace ``correlation_id``.
- **009-correlation-id-cross-cutting** — every span
  carries ``openarmature.correlation_id``; back-to-back
  invocations get distinct UUIDv4s.
- **010-log-correlation** — log records emitted from
  inside node bodies pick up the active node span's
  ``trace_id``/``span_id`` via the engine-side
  ``prepare_sync`` → OTel context attach pipeline; both nested
  and detached-trace cases.
- **011-determinism** — deterministic span content
  (hierarchy, names, status, attributes minus the canonical
  non-deterministic-by-design list) is identical across runs.
"""

from __future__ import annotations

import copy
import fnmatch
import functools
import re
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest

# Skip the entire module if the ``otel`` extras aren't installed —
# importing ``openarmature.observability.otel`` raises ImportError at
# import time when the extras are missing, which would fail
# collection rather than skipping cleanly. Mirrors the pattern in
# ``tests/unit/test_observability_otel.py``.
pytest.importorskip("opentelemetry.sdk.trace")

from openarmature.observability.correlation import (  # noqa: E402
    current_invocation_id,
)
from openarmature.observability.otel import OTelObserver  # noqa: E402

from .adapter import build_graph, error_cause_category, raised_error_category  # noqa: E402
from .harness import read_trace  # noqa: E402
from .harness.mock_messages import message_for  # noqa: E402
from .harness.subgraph_placement import resolve_subgraphs  # noqa: E402

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import ReadableSpan

    from openarmature.llm import Tool
    from openarmature.llm.response import RuntimeConfig


# OTel SDK 1.x makes ``set_tracer_provider`` one-shot: once a non-default
# provider is set, subsequent calls are no-ops (the SDK logs a warning
# and returns). The set is guarded by a ``Once`` primitive at
# ``opentelemetry.trace._TRACER_PROVIDER_SET_ONCE``, not just by the
# value of ``_TRACER_PROVIDER``. Restoring via the public API silently
# fails after a prior set, leaking the test's global provider into
# subsequent tests that also touch the OTel global. This helper resets
# BOTH the value and the Once via the SDK's private API so a sibling
# test running after this one starts from a clean global state.
def _reset_otel_global_tracer_provider(restore_to: object) -> None:
    from opentelemetry import trace as otel_trace

    once = otel_trace._TRACER_PROVIDER_SET_ONCE  # type: ignore[attr-defined]
    with once._lock:  # pyright: ignore[reportPrivateUsage]
        if isinstance(restore_to, otel_trace.ProxyTracerProvider):
            otel_trace._TRACER_PROVIDER = None  # type: ignore[attr-defined]
            once._done = False  # pyright: ignore[reportPrivateUsage]
        else:
            otel_trace._TRACER_PROVIDER = restore_to  # type: ignore[attr-defined]
            once._done = True  # pyright: ignore[reportPrivateUsage]


CONFORMANCE_DIR = (
    Path(__file__).resolve().parents[2] / "openarmature-spec" / "spec" / "observability" / "conformance"
)


_SUPPORTED_FIXTURES = frozenset(
    {
        # v0.36.0 — proposal 0044 (parallel-branches OTel dispatch
        # span). Asserts the per-branch dispatch span synthesis +
        # §5.7 attribute surface end-to-end against a two-branch
        # parallel-branches graph with calls_llm in each branch.
        "038-otel-parallel-branches-dispatch-span",
        # v0.81.0 — proposal 0084 (nested-fan-out span lineage). An inner
        # fan-out nested in a concurrent outer fan-out instance: no dropped
        # spans (chain-keyed node spans) + nested-LLM exact-match (each
        # llm.complete parents under its own lineage-disambiguated `ask`).
        "132-otel-nested-fan-out-span-keying-and-llm-exact-match",
        # v0.81.0 -- proposal 0084 orphan fallback (§5.5 Lineage-resolved
        # parent). A provider call issued from a node WRAPPER (middleware
        # pre-phase, the calling-node span not open) parents its orphan span
        # under the nearest enclosing wrapper -- the inner fan-out instance
        # span -- chain-routed to the correct inner instance, as a sibling of
        # the later-opened `guard` node span.
        "133-otel-nested-fan-out-orphan-llm-fallback",
        # v0.42.0 — proposal 0050 call-level-retry per-attempt LLM span
        # surface. Single-attempt default: one span, attempt_index 0.
        "057-llm-attempt-index-single-attempt-default",
        # proposal 0048 get_invocation_metadata read access: 043 roundtrip,
        # 044 fan-out scoping, 045 retry-scoping, 046 outside-invocation.
        "043-get-invocation-metadata-roundtrip",
        "044-get-invocation-metadata-fan-out-scoping",
        "045-get-invocation-metadata-retry-scoping",
        "046-get-invocation-metadata-outside-invocation",
        # proposal 0087 (within-node directive execution order, spec
        # v0.82.0). 135 places augment_metadata + capture_invocation_
        # metadata_into in opposite document order across two cases; the
        # captured snapshot diverges only if a node's sibling directives
        # run in fixture order. Reuses the 043/045 metadata driver, which
        # iterates node directives in document (dict insertion) order --
        # see _apply_metadata_directives.
        "135-within-node-directive-execution-order",
        "001-otel-basic-trace",
        "002-otel-subgraph-hierarchy",
        "003-otel-error-status",
        "004-otel-routing-error-attribution",
        "005-otel-llm-provider-span-nested",
        "006-otel-fan-out-instance-attribution",
        "007-otel-retry-attempt-spans",
        "008-otel-detached-trace-mode",
        "009-otel-correlation-id-cross-cutting",
        "010-otel-log-correlation",
        "011-otel-determinism",
        # v0.17.0 — proposal 0024 (friction-roundup #1, #2, #6).
        "012-otel-llm-payload-default-off",
        "013-otel-llm-payload-enabled",
        "014-otel-llm-payload-truncation",
        "015-otel-llm-payload-image-redaction",
        "016-otel-llm-request-params",
        "017-otel-llm-request-params-partial",
        "018-otel-llm-request-extras",
        "019-otel-llm-genai-semconv",
        "020-otel-llm-genai-system-override",
        "021-otel-llm-disable-genai-semconv",
        # v0.24.0 — proposal 0032 (three new declared RuntimeConfig
        # fields surfaced as gen_ai.request.* attributes).
        "025-otel-llm-request-params-extended",
        # v0.10.0 — proposal 0034 (caller-supplied invocation metadata
        # cross-cutting on every span). 026 verifies the
        # ``openarmature.user.*`` attribute family lands on the
        # invocation span, every node span, and the LLM provider span.
        "026-otel-caller-supplied-metadata",
        # 028 — proposal 0034 API-boundary rejection: caller-supplied
        # metadata keys under reserved namespaces (openarmature.*,
        # gen_ai.*) MUST raise at the ``invoke()`` boundary before
        # any work begins. Two cases (one per reserved prefix).
        "028-caller-metadata-namespace-rejection",
        # v0.41.0 — proposal 0047 (§5.5.3.1 OA-namespace cache
        # attributes). Three fixtures cover cache-hit emission (040),
        # absence (041 — no prompt_tokens_details on the wire), and
        # reported-zero (042 — distinct from absent).
        "040-llm-cache-attribute-emission",
        "041-llm-cache-attribute-absence",
        "042-llm-cache-attribute-reported-zero",
        # v0.41.0 — proposal 0049 (typed LlmCompletionEvent variant on
        # the observer event union). Seven fixtures exercise dispatch
        # shape (050), type discrimination (051), opt-in caller
        # metadata (052), success-only scope on failure paths (053),
        # fan_out_index / branch_name population (054 / 055), and
        # strict-serial arrival ordering (056).
        "050-llm-completion-event-dispatch",
        "051-llm-completion-event-type-discrimination",
        "052-llm-completion-event-caller-metadata-opt-in",
        "053-llm-completion-event-no-event-on-failure",
        "054-llm-completion-event-fan-out-index-population",
        "055-llm-completion-event-branch-name-population",
        "056-llm-completion-event-strict-serial-ordering",
        # proposal 0057 LlmCompletionEvent field population (060-068) +
        # proposal 0058 LlmFailedEvent (069-073). Driven through the typed-
        # event-collector runner (the same machinery as 050-056) plus a
        # multi-node-chain variant for 067/071. Fixture-harness catch-up
        # tier 1. Four of the family stay unit-tested for now (see
        # _UNIT_TESTED_FIXTURES): 066 (corrected >=2-member group ships at spec
        # v0.74.1, picked up at the v0.16.0 pin), 069 (asserts a request model
        # the fixture doesn't declare), 070 (missing-tool_call_id message is
        # non-constructible in python -- enforced at construction, not the
        # complete() boundary), 073 (fixture asserts the vendor body error.type
        # verbatim, but python's error_type is the OA exception class name).
        "060-llm-completion-event-input-messages-populated",
        "061-llm-completion-event-output-content-populated",
        "062-llm-completion-event-request-params-populated",
        "063-llm-completion-event-request-extras-populated",
        "064-llm-completion-event-active-prompt-populated",
        "065-llm-completion-event-active-prompt-null",
        "067-llm-completion-event-call-id-always-present-and-distinct",
        "068-llm-completion-event-response-model-distinct-from-request",
        "144-otel-llm-span-omits-input-usage-on-null-counter",
        "071-llm-failure-event-call-id-distinct-from-completion-event",
        "072-llm-failure-event-mutual-exclusion-with-completion-event",
        # proposal 0082: the LlmFailedEvent response-side surface on a
        # structured_output_invalid failure (120/121) + the null-on-non-body
        # companion (122). Rendering fixtures 123-125 stay deferred (later PRs).
        "120-llm-failure-event-structured-output-truncation",
        "121-llm-failure-event-structured-output-schema-mismatch",
        "122-llm-failure-event-response-side-null-on-non-body-failure",
        # proposal 0052 attribution fixture (case 1) + proposal 0061
        # (case 2: the §5.1 attribution lands on the detached trace's own
        # openarmature.invocation span). Wired together now that 0061
        # (v0.61.0) resolves the detached-invocation-span shape case 2
        # presupposed — the whole fixture was unwired pending that.
        "058-implementation-attribution-otel",
        # v0.62.0 — proposal 0064 (Langfuse trace.sessionId / trace.userId
        # population). Cases 2/3/4 (not session-bound + userId promotion)
        # run; session-bound cases 1/5 defer until the sessions capability
        # (0020) supplies openarmature.session_id.
        "084-langfuse-session-user-promotion",
        # v0.67.0 — proposal 0076 (tool-call request observability on the
        # LLM span). The model's output tool calls surface as ungated
        # identity (count / names / ids) plus a gated full serialization
        # on openarmature.llm.complete. Driven through the generic
        # LLM-payload fixture runner.
        "085-llm-tool-call-request-attributes",
        "086-llm-tool-call-request-absent",
        "087-llm-tool-call-request-survives-payload-gating",
        # v0.68.0 — proposal 0067 (GenAI metrics, observability §11). The
        # LLM-path fixtures: token + duration histograms (088), error.type
        # on duration (090), and the enable_metrics-off no-op (091).
        # Captured via a private MeterProvider + InMemoryMetricReader (the
        # §6.9 metric-capture primitive). 089 (embeddings) is deferred.
        "088-llm-metrics-token-and-duration",
        "145-llm-metrics-no-input-token-observation-on-null-counter",
        "090-metrics-error-type-on-duration",
        "091-metrics-disabled-no-measurements",
        # proposal 0082: the OTel error span (124) renders the response-side
        # surface on a structured_output_invalid failure, and the §11 token
        # metric (125) records the failure's usage. The Langfuse rendering
        # (123) stays deferred to the final PR of the split.
        "124-otel-error-span-renders-output-usage-finish-reason",
        "125-metrics-token-usage-on-structured-output-failure",
        # proposal 0083 (per-prompt token-budget observability, spec v0.78.0)
        # completion path: the §5.5.15 budget span attributes + §11.2 budget
        # metrics (utilization histogram + exceeded counter) for a budgeted
        # LLM completion. 126 input-exceeded, 127 total-exceeded, 128
        # under-budget (utilization records, no exceeded), 129 no-budget
        # baseline. 131 is the failure path: the budget evaluates on a
        # structured_output_invalid failure (carries usage, proposal 0082) and
        # NOT on a no-usage provider_unavailable failure. The Langfuse WARNING
        # (130) runs in the dedicated test_observability_langfuse harness.
        "126-token-budget-input-exceeded",
        "146-token-budget-input-bound-not-evaluated-on-null-counter",
        # Declares observers + span_tree as well as metrics; the metrics driver
        # reads neither, so its span claims were dropped entirely.
        "147-otel-null-counter-reaches-no-span-histogram-or-budget",
        "127-token-budget-total-exceeded",
        "128-token-budget-under-budget-no-warning",
        "129-token-budget-absent-unchanged",
        "131-token-budget-on-structured-output-failure",
        # 149 (proposal 0101): a MALFORMED wire counter ("abc" / -5 / true) is
        # nulled by the real complete() mapping BEFORE the typed event and the
        # span render. The event half is the fixture's stated discriminator --
        # an impl sourcing the event from `raw` surfaces the wire value there --
        # so it needs a driver reading both surfaces off one invocation.
        "149-malformed-wire-counter-nulled-through-mapping-to-event-and-span",
        # 152 / 153 (proposal 0084): where a provider span emitted from a
        # WRAPPER lands when the calling node's span is not open. Their driver
        # holds a section 5.1 `await_event_delivery` barrier at the call site,
        # which is what makes the case discriminate: it used to concede a
        # scheduler turn instead, and section 5.1 now states that a yield is
        # insufficient because nothing binds the turn to this call's event.
        "152-otel-parallel-branch-orphan-llm-fallback",
        "153-otel-mixed-nesting-orphan-llm-fallback",
        # v0.69.0 — proposal 0063 (tool-execution observability). A
        # calls_tool node enters the with_tool_call scope; the typed
        # ToolCallEvent / ToolCallFailedEvent drive the OTel tool span +
        # the Langfuse Tool observation.
        "092-tool-call-event-dispatch",
        "093-tool-call-failed-event-dispatch",
        "094-tool-call-event-mutual-exclusion",
        "095-tool-call-id-links-to-llm-request",
        "096-tool-call-payload-gating",
        "097-otel-tool-span-attributes",
        # 098 (proposal 0118, spec v0.112.0): reconciled at this pin. Its
        # failure case moves to disable_provider_payload=false (asserting the
        # message literally is its purpose) and it gains a default-posture
        # failure case carrying the Tool anti-smuggling clause, which 158
        # cannot cover for a detection-capable adapter (that arm raises first).
        "098-langfuse-tool-observation",
        # v0.16.0 — proposal 0059 embedding observability (0059b). A
        # calls_embed node awaits OpenAIEmbeddingProvider.embed() inside the
        # node body; the typed EmbeddingEvent / EmbeddingFailedEvent drive the
        # typed-event collector (074-081), the OTel embedding span
        # (082, openarmature.embedding.complete), and the Langfuse Embedding
        # observation (083 success, 137 failure, 140 no-usage -- the proposal
        # 0089 output_vectors-sourced rendering + the proposal 0093
        # nullable-usage path; 139 is its OTel counterpart). 089 (embedding
        # metrics) stays deferred with the §11 embedding-metrics path.
        "074-embedding-event-dispatch",
        "075-embedding-failure-event-dispatch-on-provider-unavailable",
        "076-embedding-event-mutual-exclusion",
        "077-embedding-event-call-id-distinct",
        "078-embedding-event-input-strings-populated",
        "079-embedding-event-request-params-populated",
        "080-embedding-event-input-count-and-dimensions-populated",
        "081-embedding-event-active-prompt-populated",
        "082-otel-embedding-span-attributes",
        "083-langfuse-embedding-observation",
        # 137 / 138 (proposal 0118): the payload-suppressed cases now assert the
        # harvested error message ABSENT with error_type retained, via the
        # metadata_absent directive that landed in #267.
        "137-langfuse-embedding-failure-observation",
        "150-langfuse-embedding-failure-literal-error-fields",
        "139-otel-embedding-no-usage-input-tokens-omitted",
        "140-langfuse-embedding-no-usage-usagedetails-omitted",
        # proposal 0067 §11 embedding metrics: token.usage (input only) +
        # operation.duration, operation="embeddings", recorded from the terminal
        # embedding event. 089 (usage) + 143 (no-usage: duration only).
        "089-embedding-metrics-token-and-duration",
        "154-embedding-metrics-on-failure",
        "143-embedding-metrics-no-usage-no-token-observation",
        # v0.16.0 — proposal 0060 rerank observability (0060b). A calls_rerank
        # node awaits CohereRerankProvider.rerank() inside the node body; the
        # typed RerankEvent / RerankFailedEvent drive the typed-event collector
        # (099-106), the OTel rerank span (107 / 141,
        # openarmature.rerank.complete), and the Langfuse Retriever observation
        # (108 success, 138 failure, 142 no-usage -- the proposal 0089
        # output_results-sourced rendering + the proposal 0093 nullable-usage
        # path). 109 (rerank §11 metrics) now runs -- the rerank analog of the
        # embedding-metrics path (proposals 0067 + 0060).
        "099-rerank-event-dispatch",
        "100-rerank-failure-event-dispatch-on-provider-unavailable",
        "101-rerank-event-mutual-exclusion",
        "102-rerank-event-call-id-distinct",
        "103-rerank-event-query-and-documents-populated",
        "104-rerank-event-request-params-populated",
        "105-rerank-event-top-k-and-result-count-populated",
        "106-rerank-event-active-prompt-populated",
        "107-otel-rerank-span-attributes",
        "108-langfuse-rerank-observation",
        "138-langfuse-rerank-failure-observation",
        "151-langfuse-rerank-failure-literal-error-fields",
        "141-otel-rerank-no-usage-attributes-omitted",
        "142-langfuse-rerank-no-usage-usagedetails-omitted",
        "109-rerank-metrics-token-and-duration",
        # v0.70.1 — proposal 0075 callable-branch span shape (observability
        # §5.7). The ORIGINAL fixture 110 (span shape + skip-emits-no-span);
        # the branch_count assertion arrives with the v0.73.1 pin (v0.16.0).
        "110-otel-callable-branch-span",
    }
)


# Pinned observability fixtures NOT run by this YAML harness, each with an
# explicit reason. The coverage guard (test_observability_fixture_coverage_
# is_complete) fails on any pinned fixture absent from _SUPPORTED_FIXTURES +
# the three sets below, so a future unwired spec fixture cannot silently
# pytest.skip past CI.
#
# _DEFERRED_FIXTURES — not run because the capability is unimplemented.
_DEFERRED_FIXTURES: dict[str, str] = {
    # Proposal 0118 (spec v0.112.0) gates a failed observation's error_message on
    # disable_provider_payload. The behavior ships ahead of the pin, so at the
    # pinned v0.107.0 these three still assert the message PRESENT under the
    # default posture, which 0118 forbids. Spec reconciles all three at v0.112.0
    # (137/138 assert it absent with error_type retained; 098 gains the tool
    # anti-smuggling case).
    #
    # Un-deferring needs BOTH the pin bump AND the `metadata_absent` directive in
    # _assert_langfuse_observation_tree: 137/138 express the withholding through
    # that directive alone, so re-listing them while it is unimplemented restores
    # a vacuous pass rather than coverage. 098 is unaffected (it asserts a null
    # statusMessage, which is implemented). The directive landed in #267, so the
    # pin bump is now the only remaining prerequisite; the source behavior here is
    # covered meanwhile by the default-posture unit tests in
    # tests/unit/test_langfuse_provider_isolation.py.
    # Proposal 0045 IS implemented (v0.11.0), but the nested-case Langfuse
    # fixture stays deferred: it needs runtime-state item-list lookup for
    # nested fan-outs plus an augment_metadata_from_outer_item directive
    # the harness doesn't model yet.
    "039-nested-lineage-augmentation": (
        "nested-case Langfuse harness wiring not yet implemented (proposal 0045 nested fan-out)"
    ),
    # ---- v0.16.0 spec-pin bump (v0.70.1 -> v0.84.0): new fixtures for
    # proposals deferred to their own later PRs of this release. ----
    # Proposal 0062 (LLM completion streaming, spec v0.71.0). The stream
    # flag on complete() + the per-chunk LlmTokenEvent + §6 streaming
    # assembly are unimplemented in python until a later v0.16.0 PR; the
    # observer-side atomicity + token-event fixtures defer with it.
    **{
        fixture_id: "LLM completion streaming (proposal 0062) not-yet implemented"
        for fixture_id in (
            "111-llm-token-event-dispatch-on-stream",
            "112-llm-token-event-absent-without-stream",
            "113-streamed-tool-call-reassembles-no-token-events",
            "114-llm-token-event-then-failure-mid-stream",
            "115-llm-token-event-call-id-links-to-completion",
            "116-llm-token-event-call-level-retry-one-call-id",
            "117-otel-langfuse-atomic-under-stream",
            "118-llm-token-event-reasoning-delta-kind",
        )
    },
    # Proposal 0075 (parallel-branches lightweight branches) IS implemented
    # (v0.15.0), but fixture 119 -- the v0.73.1 callable-branch dispatch-span
    # attempt_index-under-node-retry coverage round-out -- mixes a graph-style
    # shape the cross-capability parser doesn't model (cf. 110) and has no
    # dedicated runner here yet; defer until the harness wires it.
    # Proposal 0082 (structured-output failure diagnostics, spec v0.77.0).
    # The event surface (120-122), the OTel error-span rendering (124) and the
    # §11 token-usage metric (125) run here; the Langfuse failed-Generation
    # rendering (123) is driven in the dedicated test_observability_langfuse
    # harness (its langfuse_trace shape lives there, like 022-024).
    # Proposals 0119 / 0125 (error_message cap, spec v0.116.0 / v0.118.2).
    # Section 8.7's direct-application arm across all four failed observation
    # types. Three of the four directives it needs are now built here:
    # `message_repeat` (section 5.15), the `metadata_truncation` assertion, and
    # `langfuse_observer.payload_byte_cap`, which the shared kwargs builder now
    # applies and which an unlisted sub-key can no longer silently bypass.
    #
    # What remains is the driver, and one claim that rides with it. Its six cases
    # span calls_embed, calls_llm, calls_rerank and calls_tool, and every runner
    # here builds one node type per driver, so no existing one can carry it.
    #
    # `prefix_of_full_serialization` lands with that driver too. Deciding whether
    # the kept text is the message's own opening needs the pre-truncation
    # message, which is known where the case is built; the tree comparator sees
    # only the emitted observation. It raises there rather than asserting
    # something weaker under a name that promises more.
    "160-langfuse-error-message-truncation": (
        "section 8.7 across four observation types; needs a driver spanning four node "
        "types, which no existing driver here provides, and that driver is where "
        "`prefix_of_full_serialization` gets its input. Its other directives are built"
    ),
    "123-langfuse-failed-generation-renders-output-usage-finish-reason": (
        "Langfuse failed-Generation rendering; driven in test_observability_langfuse"
    ),
    # Proposal 0083 (per-prompt token-budget observability, spec v0.78.0).
    # The completion path (126-129) and the failure path (131) run here (see
    # _SUPPORTED_FIXTURES); the Langfuse WARNING-level rendering (130) is driven
    # in the dedicated test_observability_langfuse harness (its langfuse_trace
    # shape lives there, like 123).
    "130-langfuse-token-budget-warning-level": (
        "Langfuse WARNING-level rendering; driven in test_observability_langfuse"
    ),
    # Proposal 0084 (nested-fan-out span lineage, spec v0.81.0). Fixture 132
    # (span keying + nested-LLM exact-match) and 133 (orphan LLM fallback, via
    # the `calls_llm_from_wrapper` primitive) now run -- see _SUPPORTED_FIXTURES.
    # 134 (Langfuse parent resolution) runs in the sibling Langfuse harness --
    # see _LANGFUSE_HARNESS_FIXTURES.
    # Proposal 0088 (Langfuse parallel-branches mapping parity, spec
    # v0.83.0). The §8.4.8 per-branch dispatch-span Langfuse observation is
    # unimplemented until a later v0.16.0 PR.
    "136-langfuse-parallel-branches-dispatch-span": (
        "Langfuse parallel-branches dispatch-span parity (proposal 0088) not-yet implemented"
    ),
    # ----- v0.17.0 spec-pin bump (v0.88.0 -> v0.107.0) ------------------
    # Behavior for each of these shipped + is unit-tested ahead of the pin
    # (test_observability_otel.py / test_observability_langfuse.py); the
    # conformance fixture wiring rides the v0.17.0 fixture-wiring PR.
    # Proposal 0101 (spec v0.96.0) malformed usage counter -> not reported,
    # threaded through the span / metric / budget observability surfaces.
    # Proposal 0107 (spec v0.102.0) mock_embedding / mock_rerank raises
    # sub-directive -> literal error-field assertion.
    # The 0118 half of these two resolved at this pin (both cases moved to
    # disable_provider_payload=false, since asserting the message literally is
    # their purpose). What remains is the 0107 mock-raises harness wiring.
    # Spec v0.103.1 conformance coverage (0084 orphan-fallback arms + the
    # embedding failure-metrics counterpart).
    # Diagnosed against their sibling drivers rather than guessed: each reaches a
    # driver and fails on a concrete gap, not on "no driver".
    "119-otel-callable-branch-attempt-index-under-node-retry": (
        "the conformance adapter never translates a fixture node's YAML `middleware:` block, so "
        "the retry is never installed and the transient failure is terminal: only attempt 0 runs "
        "and the branch exception escapes. The fix is YAML middleware parsing in adapter.py plus "
        "threading per_node_mw into add_parallel_branches_node, NOT a failure path in the 110 "
        "driver -- that driver is reached and would still see an unretried raise"
    ),
    # Proposal 0126 (structured-output failure reports, spec v0.119.0) is
    # not-yet in conformance.toml.
    "161-structured-output-schema-not-honored": (
        "proposal 0126 not implemented (not-yet): no schema_not_honored diagnostic and no "
        "structured_output_path, and the harness lacks the directives the fixture uses"
    ),
    # Proposal 0109 (spec v0.104.0) token-budget failure-path parity.
    # Proposal 0129 (prompt caching, spec v0.122.0).
    "163-llm-prompt-cache-settings": (
        "proposal 0129 not implemented (not-yet): no prompt_cache setting, no cache_breakpoint "
        "marker, and no cache-settings attributes or event fields"
    ),
}


# _LANGFUSE_HARNESS_FIXTURES — Langfuse-mapping fixtures fixture-tested by the
# sibling conformance runner tests/conformance/test_observability_langfuse.py
# (NOT unit tests). They are skipped here and asserted there; the coverage guard
# counts them as accounted. 035/036 (invocation-id) + 059 (attribution) were
# relocated here from this file by the fixture-harness catch-up; 029 (fan-out
# per-instance) was un-deferred into the sibling runner the same way.
_LANGFUSE_HARNESS_FIXTURES: frozenset[str] = frozenset(
    {
        "022-langfuse-basic-trace",
        "023-langfuse-generation-rendering",
        "024-langfuse-prompt-linkage",
        "027-langfuse-caller-supplied-metadata",
        "029-caller-metadata-fan-out-per-instance",
        "030-caller-metadata-parallel-branches-per-branch",
        "031-langfuse-subgraph-span-hierarchy",
        "032-langfuse-fan-out-per-instance-spans",
        "033-langfuse-detached-trace-mode",
        "034-caller-metadata-open-span-update-serial",
        "035-caller-invocation-id-uuid",
        "036-caller-invocation-id-non-uuid",
        "037-langfuse-trace-input-output",
        "059-implementation-attribution-langfuse",
        "155-langfuse-token-budget-exceeded-flag-on-failure",
        "156-langfuse-token-budget-under-budget-flag-false",
        # 148 (proposal 0101): the Generation's fixed `usage` record omits a
        # counter the provider did not report. The `usage` comparator is a
        # subset match, so the OMISSION -- the whole claim -- is carried by the
        # case's two invariants rather than by the langfuse_trace block.
        "148-langfuse-generation-usage-omits-input-on-null-counter",
        # 134 -- proposal 0084 Langfuse parent resolution (nested exact-match +
        # orphan fallback). Driven by a dedicated hand-built runner in the
        # sibling harness; the generic topology path cannot model the
        # `calls_llm_from_wrapper` orphan-call primitive.
        "134-langfuse-nested-fan-out-parent-resolution",
        # 159 (proposal 0118): the failed Generation's harvested error message
        # under `disable_provider_payload`. Its langfuse_trace shape lives in the
        # sibling harness, like 123 and 130.
        "159-langfuse-llm-failure-error-message",
        # 157 (proposals 0114 / 0115): provider isolation, driven by the dedicated
        # runner in the sibling harness.
        "157-langfuse-provider-isolation",
        # 158 (proposals 0116 / 0117 / 0118): the payload-leak arms, driven by the
        # same isolation runner in the sibling harness.
        "158-langfuse-payload-leak-fail-closed",
        # 162 (proposal 0129): the Generation's cache usage keys beside the LLM
        # span's cache counts, driven by the sibling harness's generic runner.
        "162-langfuse-cache-usage-keys",
    }
)


# _UNIT_TESTED_FIXTURES — implemented behavior covered by the dedicated unit
# suite rather than wired into this YAML harness. Value names the proposal +
# the covering file.
_UNIT_TESTED_FIXTURES: dict[str, str] = {
    fixture_id: reason
    for fixture_ids, reason in (
        # The Langfuse-mapping fixtures are fixture-tested by the sibling
        # conformance runner test_observability_langfuse.py -- see
        # _LANGFUSE_HARNESS_FIXTURES, NOT here (they are not unit-only).
        # Fixture-harness catch-up tier 1 wired the rest of the 0057/0058
        # family into _SUPPORTED_FIXTURES; these three stay here, each blocked
        # on a spec-side fixture change that python picks up at the v0.16.0 pin
        # bump.
        (
            ("066-llm-completion-event-active-prompt-group-populated",),
            # At the current v0.70.1 pin the fixture's group has a single
            # member, which python's PromptGroup (prompt-management §10,
            # >=2 members) correctly rejects. The corrected >=2-member fixture
            # ships at spec v0.74.1; wire it with the v0.16.0 pin bump.
            "proposal 0057 active_prompt_group; corrected >=2-member fixture "
            "ships at spec v0.74.1, wired with the v0.16.0 pin bump; covered by "
            "test_llm_provider.py",
        ),
        (
            ("069-llm-failure-event-dispatch-on-provider-unavailable",),
            # Asserts model "gpt-test" on the failed event but declares no
            # request-side model the harness can bind (no calls_llm.model, and
            # the 503 body carries no model). Needs a spec fixture fix to
            # declare the request model, cf. 068.
            "proposal 0058 LlmFailedEvent; fixture asserts a request model it "
            "doesn't declare; covered by test_llm_provider.py",
        ),
        (
            ("070-llm-failure-event-dispatch-on-provider-invalid-request",),
            # The fixture's malformed message (tool role, no tool_call_id) is
            # non-constructible in python: ToolMessage.tool_call_id is a required
            # field, so the "MUST be present" rule (llm-provider §3) is enforced
            # at construction, not the complete() boundary. python drives
            # provider_invalid_request via the unmatched-tool_call_id shape.
            "proposal 0058 provider_invalid_request; fixture's missing-"
            "tool_call_id message is non-constructible in python; covered by "
            "test_llm_provider.py",
        ),
        (
            ("073-llm-failure-event-error-type-vendor-specific",),
            # The fixture asserts the vendor body ``error.type`` verbatim per
            # case (rate_limit_exceeded / RateLimitError) plus a null case.
            # python deliberately sources error_type from the OA exception
            # class name (e.g. "ProviderRateLimit") -- a spec-permitted
            # "exception class name" style, but it never echoes the body type
            # nor emits null. The behavior is contract-conformant; the fixture
            # over-constrains beyond the permissive field contract.
            "proposal 0058 LlmFailedEvent.error_type; python uses the exception "
            "class name, the fixture asserts the vendor body error.type; covered "
            "by test_llm_provider.py",
        ),
    )
    for fixture_id in fixture_ids
}


# _CONVENTION_ONLY_FIXTURES — proposal 0048 §9 queryable-observer pattern is
# convention-only (no new abstract surface on Observer), satisfied via
# docs/concepts/observability.md, so there is no library API to assert.
_CONVENTION_ONLY_FIXTURES: dict[str, str] = {
    fixture_id: (
        "proposal 0048 §9 queryable-observer pattern is convention-only "
        "(no library surface); satisfied by docs/concepts/observability.md"
    )
    for fixture_id in (
        "047-queryable-observer-pattern",
        "048-queryable-observer-async-safety",
        "049-queryable-observer-lifecycle-drop",
    )
}


# UUIDv4 canonical form: xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx (where y in {8,9,a,b}).
# RFC 9562 section 4: lowercase on output.
_UUIDV4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def _is_uuidv4(value: Any) -> bool:
    return isinstance(value, str) and _UUIDV4_RE.fullmatch(value) is not None


def _fixture_paths() -> list[Path]:
    return sorted(CONFORMANCE_DIR.glob("[0-9][0-9][0-9]-*.yaml"))


def _fixture_id(path: Path) -> str:
    return path.stem


def _load(path: Path) -> dict[str, Any]:
    return read_trace.load(path)


def test_observability_fixture_coverage_is_complete() -> None:
    # Fail-on-unknown guard. Every pinned observability conformance fixture
    # MUST be either run (_SUPPORTED_FIXTURES) or explicitly accounted for:
    # _DEFERRED_FIXTURES (future capability), _UNIT_TESTED_FIXTURES (covered
    # by the unit suite, not this YAML harness), or _CONVENTION_ONLY_FIXTURES
    # (doc-satisfied, no library surface). A new spec fixture that is none of
    # these fails HERE rather than silently pytest.skip-ping past CI.
    all_ids = {p.stem for p in _fixture_paths()}
    accounted = (
        set(_SUPPORTED_FIXTURES)
        | _DEFERRED_FIXTURES.keys()
        | _UNIT_TESTED_FIXTURES.keys()
        | _CONVENTION_ONLY_FIXTURES.keys()
        | _LANGFUSE_HARNESS_FIXTURES
    )
    unaccounted = sorted(all_ids - accounted)
    assert not unaccounted, (
        "unaccounted observability conformance fixtures: wire each into "
        "_SUPPORTED_FIXTURES once it runs, or document it in _DEFERRED_FIXTURES "
        "(future capability) / _UNIT_TESTED_FIXTURES (covered by the unit suite) "
        f"/ _CONVENTION_ONLY_FIXTURES (doc-satisfied): {unaccounted}"
    )
    # An accounting entry whose fixture no longer exists on disk (renamed at
    # a pin bump) should be removed.
    stale = sorted(accounted - all_ids)
    assert not stale, f"accounting entries with no fixture file (remove): {stale}"
    # A fixture cannot be both run and documented-as-not-run.
    not_run = (
        _DEFERRED_FIXTURES.keys()
        | _UNIT_TESTED_FIXTURES.keys()
        | _CONVENTION_ONLY_FIXTURES.keys()
        | _LANGFUSE_HARNESS_FIXTURES
    )
    overlap = sorted(set(_SUPPORTED_FIXTURES) & not_run)
    assert not overlap, f"fixtures both run and documented-as-not-run (pick one): {overlap}"


# ---------------------------------------------------------------------------
# Per-fixture dispatcher
# ---------------------------------------------------------------------------


def _reject_unsupported_capability_gate(fixture_id: str, spec: Mapping[str, Any]) -> None:
    """Fail if a fixture routed here carries an audience gate this runner ignores."""
    # `requires_capability` (conformance-adapter §5.5) selects which adapter class
    # a case applies to. This runner implements no gate, so ignoring one would
    # silently assert the arm meant for a different adapter class rather than
    # skip -- an appearance is an error until this runner grows the same per-case
    # handling the Langfuse runner has. The repo-wide companion check is
    # test_capability_gate_wiring.py's sweep over every fixture directory, which
    # catches a gate landing in a runner that never reaches this function.
    cases = cast("list[Mapping[str, Any]]", spec.get("cases") or [spec])
    gated = [cast("str", c.get("name") or "<unnamed>") for c in cases if c.get("requires_capability")]
    if gated:
        raise AssertionError(
            f"{fixture_id}: cases {gated} carry `requires_capability`, which this runner does "
            f"not implement. Wire the gate (tests/conformance/harness/capabilities.py) before "
            f"activating them -- ignoring it asserts an arm meant for a different adapter class."
        )


# Which `expected` keys each OTel driver actually READS. Derived from the driver
# bodies, not from fixture usage: this exists because 147 and 149 were wired into
# drivers that never look at `span_tree`, so their span claims were dropped while
# both counted as covered. A fixture routed to a driver that ignores one of its
# directives now fails at wiring time instead of passing hollow.
_DRIVER_EXPECTED_KEYS: dict[str, frozenset[str]] = {
    "_run_typed_event_cases": frozenset({"observers", "invariants", "node_completed_event_carries_error"}),
    "_run_metrics_fixture": frozenset({"metrics", "invariants"}),
    "_run_embedding_fixture": frozenset(
        {"span_tree", "metrics", "invariants", "observers", "langfuse_trace"}
    ),
    "_run_rerank_fixture": frozenset({"span_tree", "metrics", "invariants", "observers", "langfuse_trace"}),
    "_run_token_budget_fixture": frozenset({"span_tree", "metrics", "invariants", "observers"}),
    # 149's driver: reads the typed-event and span halves off one invocation.
    "_run_typed_event_with_span_cases": frozenset({"span_tree", "observers", "invariants"}),
    # 152 / 153's driver: span shape plus the absence, count and ordering claims
    # the tree cannot express.
    "_run_orphan_fallback_fixture": frozenset({"span_tree", "invariants"}),
    # `invariants` is documentary here; `observers` is deliberately ABSENT because
    # _run_llm_payload_case reads span_tree ONLY. Claiming observers is what let
    # 149 be re-routed here with its contains_event half silently dropped.
    "_run_llm_payload_fixture": frozenset({"span_tree", "invariants"}),
    "_run_fixture_004": frozenset({"span_tree", "no_edge_spans"}),
    "_run_fixture_005": frozenset(
        {
            "span_tree",
            "span_tree_private",
            "span_tree_global",
            "no_llm_provider_span",
            "no_openarmature_spans_on_global",
        }
    ),
    "_run_fixture_009": frozenset({"span_tree", "invariants"}),
    "_run_fixture_011": frozenset({"determinism_check", "invariants"}),
}


@functools.cache
def _driver_for_fixture() -> dict[str, str]:
    """Map each fixture id to the driver the dispatch chain sends it to."""
    # Parsed from THIS file's own dispatch chain rather than hand-maintained, so
    # the map cannot drift from what actually runs. A hand-written copy is the
    # allowlist-derived-from-usage mistake one level up.
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    tree = ast.parse(inspect.getsource(test_observability_fixture))
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        called = [
            c.func.id
            for c in ast.walk(ast.Module(body=node.body, type_ignores=[]))
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id.startswith("_run_")
        ]
        if not called:
            continue
        ids: list[str] = []
        for cmp_node in ast.walk(node.test):
            if isinstance(cmp_node, ast.Constant) and isinstance(cmp_node.value, str):
                ids.append(cmp_node.value)
        for fid in ids:
            out.setdefault(fid, called[0])
    return out


def _assert_driver_reads_every_expected_key(fixture_id: str, spec: Mapping[str, Any]) -> None:
    """Fail when a fixture declares an `expected` key its driver does not read."""
    # Resolved lazily: the dispatch function it parses is defined below this point.
    driver = _driver_for_fixture().get(fixture_id)
    if driver is None:
        return
    handled = _DRIVER_EXPECTED_KEYS.get(driver)
    if handled is None:
        # FAIL-OPEN, and deliberately narrow. Most drivers are unregistered, so
        # this exempts the majority; registering one is what turns the guard on
        # for its fixtures. Recorded here rather than left implicit because a
        # guard that is dark for two thirds of the corpus must not read as
        # blanket protection -- see the note in AGENTS.md.
        return
    # `or [spec]`, not `or []`: a single-case fixture carries `expected` at the top
    # level with no `cases` list, and `or []` made this guard a no-op for all seven.
    for case in cast("list[dict[str, Any]]", spec.get("cases") or [spec]):
        declared = set(cast("dict[str, Any]", case.get("expected") or {}))
        unread = sorted(declared - handled)
        assert not unread, (
            f"{fixture_id}::{case.get('name')}: declares expected key(s) {unread} that "
            f"{driver} does not read, so those assertions would be silently dropped while the "
            f"fixture still counts as covered. Route it to a driver that reads them, or "
            f"implement them and register the key in _DRIVER_EXPECTED_KEYS."
        )


@pytest.mark.parametrize("fixture_path", _fixture_paths(), ids=_fixture_id)
async def test_observability_fixture(fixture_path: Path) -> None:
    fixture_id = fixture_path.stem
    if fixture_id in _LANGFUSE_HARNESS_FIXTURES:
        pytest.skip(f"{fixture_id}: fixture-tested by tests/conformance/test_observability_langfuse.py")
    skip_reason = (
        _DEFERRED_FIXTURES.get(fixture_id)
        or _UNIT_TESTED_FIXTURES.get(fixture_id)
        or _CONVENTION_ONLY_FIXTURES.get(fixture_id)
    )
    if skip_reason is not None:
        pytest.skip(f"{fixture_id}: {skip_reason}")
    if fixture_id not in _SUPPORTED_FIXTURES:
        # Unaccounted: neither wired nor documented. The coverage guard
        # (test_observability_fixture_coverage_is_complete) fails loudly
        # listing every such fixture; the individual case skips here.
        pytest.skip(f"{fixture_id}: unaccounted -- see the coverage guard")

    spec = _load(fixture_path)
    _reject_unsupported_capability_gate(fixture_id, spec)
    from .harness.capabilities import assert_case_asserts_something  # noqa: PLC0415

    # `or [spec]` because a single-case fixture puts `expected` at the top
    # level with no `cases` list; `or []` skipped seven of them entirely.
    for _case in cast("list[dict[str, Any]]", spec.get("cases") or [spec]):
        assert_case_asserts_something(
            fixture_id,
            cast("str", _case.get("name") or "<unnamed>"),
            cast("Mapping[str, Any]", _case.get("expected") or {}),
            _IMPLEMENTED_INVARIANTS.get(fixture_id, frozenset()),
        )
    # After the hollow-case check, as in the Langfuse runner, so an invariants-only
    # case on a registered driver is reported as hollow, not as an unread key.
    _assert_driver_reads_every_expected_key(fixture_id, spec)
    if fixture_id == "001-otel-basic-trace":
        await _run_fixture_001(spec)
    elif fixture_id == "002-otel-subgraph-hierarchy":
        await _run_fixture_002(spec)
    elif fixture_id == "003-otel-error-status":
        await _run_fixture_003(spec)
    elif fixture_id == "004-otel-routing-error-attribution":
        await _run_fixture_004(spec)
    elif fixture_id == "005-otel-llm-provider-span-nested":
        await _run_fixture_005(spec)
    elif fixture_id == "006-otel-fan-out-instance-attribution":
        await _run_fixture_006(spec)
    elif fixture_id == "007-otel-retry-attempt-spans":
        await _run_fixture_007(spec)
    elif fixture_id == "008-otel-detached-trace-mode":
        await _run_fixture_008(spec)
    elif fixture_id == "009-otel-correlation-id-cross-cutting":
        await _run_fixture_009(spec)
    elif fixture_id == "010-otel-log-correlation":
        await _run_fixture_010(spec)
    elif fixture_id == "011-otel-determinism":
        await _run_fixture_011(spec)
    elif fixture_id == "028-caller-metadata-namespace-rejection":
        await _run_fixture_028(spec)
    elif fixture_id == "038-otel-parallel-branches-dispatch-span":
        await _run_fixture_038(spec)
    elif fixture_id in {
        "110-otel-callable-branch-span",
    }:
        await _run_fixture_110(spec)
    elif fixture_id == "132-otel-nested-fan-out-span-keying-and-llm-exact-match":
        await _run_fixture_132(spec)
    elif fixture_id in {
        "133-otel-nested-fan-out-orphan-llm-fallback",
    }:
        await _run_fixture_133(spec)
    elif fixture_id in {
        "040-llm-cache-attribute-emission",
        "041-llm-cache-attribute-absence",
        "042-llm-cache-attribute-reported-zero",
    }:
        await _run_llm_cache_fixture(spec)
    elif fixture_id == "050-llm-completion-event-dispatch":
        await _run_fixture_050(spec)
    elif fixture_id == "051-llm-completion-event-type-discrimination":
        await _run_fixture_051(spec)
    elif fixture_id == "052-llm-completion-event-caller-metadata-opt-in":
        await _run_fixture_052(spec)
    elif fixture_id == "053-llm-completion-event-no-event-on-failure":
        await _run_fixture_053(spec)
    elif fixture_id == "054-llm-completion-event-fan-out-index-population":
        await _run_fixture_054(spec)
    elif fixture_id == "055-llm-completion-event-branch-name-population":
        await _run_fixture_055(spec)
    elif fixture_id == "056-llm-completion-event-strict-serial-ordering":
        await _run_fixture_056(spec)
    elif fixture_id in {
        "060-llm-completion-event-input-messages-populated",
        "061-llm-completion-event-output-content-populated",
        "062-llm-completion-event-request-params-populated",
        "063-llm-completion-event-request-extras-populated",
        "064-llm-completion-event-active-prompt-populated",
        "065-llm-completion-event-active-prompt-null",
        "068-llm-completion-event-response-model-distinct-from-request",
    }:
        await _run_typed_event_cases(spec)
    elif fixture_id in {
        "072-llm-failure-event-mutual-exclusion-with-completion-event",
        "120-llm-failure-event-structured-output-truncation",
        "121-llm-failure-event-structured-output-schema-mismatch",
        "122-llm-failure-event-response-side-null-on-non-body-failure",
    }:
        await _run_typed_event_cases(spec, expect_failure=True)
    elif fixture_id == "067-llm-completion-event-call-id-always-present-and-distinct":
        await _run_typed_event_chain_cases(spec)
    elif fixture_id == "071-llm-failure-event-call-id-distinct-from-completion-event":
        await _run_typed_event_chain_cases(spec, expect_failure=True)
    elif fixture_id == "058-implementation-attribution-otel":
        await _run_fixture_058(spec)
    elif fixture_id == "084-langfuse-session-user-promotion":
        await _run_fixture_084(spec)
    elif fixture_id in {
        "012-otel-llm-payload-default-off",
        "013-otel-llm-payload-enabled",
        "014-otel-llm-payload-truncation",
        "015-otel-llm-payload-image-redaction",
        "016-otel-llm-request-params",
        "017-otel-llm-request-params-partial",
        "018-otel-llm-request-extras",
        "019-otel-llm-genai-semconv",
        "020-otel-llm-genai-system-override",
        "021-otel-llm-disable-genai-semconv",
        "025-otel-llm-request-params-extended",
        "026-otel-caller-supplied-metadata",
        "057-llm-attempt-index-single-attempt-default",
        "085-llm-tool-call-request-attributes",
        "086-llm-tool-call-request-absent",
        "087-llm-tool-call-request-survives-payload-gating",
        # 0101 null-counter span claims. This driver walks expected.span_tree
        # including attributes_absent -- the half 149 silently dropped under the
        # typed-event driver, and the driver 144 was wrongly deferred for lacking.
        "144-otel-llm-span-omits-input-usage-on-null-counter",
    }:
        await _run_llm_payload_fixture(spec)
    elif fixture_id in {
        "088-llm-metrics-token-and-duration",
        "145-llm-metrics-no-input-token-observation-on-null-counter",
        "090-metrics-error-type-on-duration",
        "091-metrics-disabled-no-measurements",
        "125-metrics-token-usage-on-structured-output-failure",
    }:
        await _run_metrics_fixture(spec)
    elif fixture_id == "124-otel-error-span-renders-output-usage-finish-reason":
        await _run_structured_output_error_span_fixture(spec)
    elif fixture_id in {
        "126-token-budget-input-exceeded",
        "146-token-budget-input-bound-not-evaluated-on-null-counter",
        # Declares observers + span_tree as well as metrics; the metrics driver
        # reads neither, so its span claims were dropped entirely.
        "147-otel-null-counter-reaches-no-span-histogram-or-budget",
        "127-token-budget-total-exceeded",
        "128-token-budget-under-budget-no-warning",
        "129-token-budget-absent-unchanged",
        "131-token-budget-on-structured-output-failure",
    }:
        await _run_token_budget_fixture(spec)
    elif fixture_id in {
        "152-otel-parallel-branch-orphan-llm-fallback",
        "153-otel-mixed-nesting-orphan-llm-fallback",
    }:
        await _run_orphan_fallback_fixture(spec)
    elif fixture_id == "149-malformed-wire-counter-nulled-through-mapping-to-event-and-span":
        # Needs the request model bound independently of the mock; see the driver.
        await _run_typed_event_with_span_cases(spec)
    elif fixture_id in {
        "092-tool-call-event-dispatch",
        "093-tool-call-failed-event-dispatch",
        "094-tool-call-event-mutual-exclusion",
        "095-tool-call-id-links-to-llm-request",
        "096-tool-call-payload-gating",
        "097-otel-tool-span-attributes",
        "098-langfuse-tool-observation",
    }:
        await _run_tool_fixture(spec)
    elif fixture_id in {
        "074-embedding-event-dispatch",
        "075-embedding-failure-event-dispatch-on-provider-unavailable",
        "076-embedding-event-mutual-exclusion",
        "077-embedding-event-call-id-distinct",
        "078-embedding-event-input-strings-populated",
        "079-embedding-event-request-params-populated",
        "080-embedding-event-input-count-and-dimensions-populated",
        "081-embedding-event-active-prompt-populated",
        "082-otel-embedding-span-attributes",
        "083-langfuse-embedding-observation",
        "137-langfuse-embedding-failure-observation",
        "139-otel-embedding-no-usage-input-tokens-omitted",
        "140-langfuse-embedding-no-usage-usagedetails-omitted",
        "089-embedding-metrics-token-and-duration",
        "154-embedding-metrics-on-failure",
        "143-embedding-metrics-no-usage-no-token-observation",
        "150-langfuse-embedding-failure-literal-error-fields",
    }:
        await _run_embedding_fixture(spec)
    elif fixture_id in {
        "099-rerank-event-dispatch",
        "100-rerank-failure-event-dispatch-on-provider-unavailable",
        "101-rerank-event-mutual-exclusion",
        "102-rerank-event-call-id-distinct",
        "103-rerank-event-query-and-documents-populated",
        "104-rerank-event-request-params-populated",
        "105-rerank-event-top-k-and-result-count-populated",
        "106-rerank-event-active-prompt-populated",
        "107-otel-rerank-span-attributes",
        "108-langfuse-rerank-observation",
        "138-langfuse-rerank-failure-observation",
        "141-otel-rerank-no-usage-attributes-omitted",
        "142-langfuse-rerank-no-usage-usagedetails-omitted",
        "109-rerank-metrics-token-and-duration",
        "151-langfuse-rerank-failure-literal-error-fields",
    }:
        await _run_rerank_fixture(spec)
    elif fixture_id in {
        "043-get-invocation-metadata-roundtrip",
        "044-get-invocation-metadata-fan-out-scoping",
        "045-get-invocation-metadata-retry-scoping",
        "046-get-invocation-metadata-outside-invocation",
        "135-within-node-directive-execution-order",
    }:
        await _run_get_invocation_metadata_fixture(spec)
    else:
        raise AssertionError(f"no driver for supported fixture {fixture_id!r}")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _build_observer() -> tuple[OTelObserver, Any]:
    """Build a fresh OTelObserver + InMemorySpanExporter pair."""
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    return observer, exporter


async def _run_graph(
    spec: Mapping[str, Any],
    observer: OTelObserver,
    *,
    correlation_id: str | None = None,
) -> Any:
    """Build + invoke a graph from a fixture spec; return the final
    state. Caller is responsible for calling ``observer.shutdown()``
    afterwards."""
    trace: list[str] = []
    built = build_graph(spec, trace=trace)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(spec.get("initial_state", {}))
    final = await compiled.invoke(initial_state, correlation_id=correlation_id)
    await compiled.drain()
    return final


def _all_correlation_ids(spans: Any) -> set[str]:
    """Pull the ``openarmature.correlation_id`` attribute off every
    span; returns the unique set. Accepts any iterable of spans
    (``InMemorySpanExporter.get_finished_spans`` returns a tuple)."""
    return {cast("str", dict(s.attributes or {}).get("openarmature.correlation_id")) for s in spans}


# ---------------------------------------------------------------------------
# Fixture 001 — basic trace shape
# ---------------------------------------------------------------------------


async def _run_fixture_001(spec: Mapping[str, Any]) -> None:
    observer, exporter = _build_observer()
    final = await _run_graph(spec, observer, correlation_id=spec.get("caller_correlation_id"))
    observer.shutdown()
    spans = exporter.get_finished_spans()
    assert len(spans) == 4, (
        f"expected 4 spans (invocation + 3 nodes); got {len(spans)}: {[s.name for s in spans]}"
    )
    by_name = {s.name: s for s in spans}
    assert "openarmature.invocation" in by_name
    inv = by_name["openarmature.invocation"]
    assert inv.parent is None
    inv_attrs = dict(inv.attributes or {})
    assert inv_attrs.get("openarmature.graph.entry_node") == spec["entry"]
    cid = inv_attrs.get("openarmature.correlation_id")
    assert isinstance(cid, str) and len(cid) > 0
    inv_ctx = inv.context
    assert inv_ctx is not None
    invocation_span_id = inv_ctx.span_id
    for node_name in spec["nodes"]:
        assert node_name in by_name, f"missing span for {node_name!r}"
        node_span = by_name[node_name]
        node_parent = node_span.parent
        assert node_parent is not None and node_parent.span_id == invocation_span_id
        node_attrs = dict(node_span.attributes or {})
        assert node_attrs.get("openarmature.node.name") == node_name
        assert list(node_attrs.get("openarmature.node.namespace") or []) == [node_name]
        assert isinstance(node_attrs.get("openarmature.node.step"), int)
        assert node_attrs.get("openarmature.node.attempt_index") == 0
        assert node_attrs.get("openarmature.correlation_id") == cid
    expected_trace = ["a", "b", "c"]
    assert final.trace == expected_trace  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Fixture 002 — subgraph hierarchy
# ---------------------------------------------------------------------------


async def _run_fixture_002(spec: Mapping[str, Any]) -> None:
    """The subgraph wrapper synthesizes a dispatch span;
    inner-node spans parent under it; the dispatch span parents
    under the invocation."""
    observer, exporter = _build_observer()
    subgraphs = _compile_subgraphs(spec)
    trace_log: list[str] = []
    built = build_graph(spec, subgraphs=subgraphs, trace=trace_log)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(spec.get("initial_state", {}))
    await compiled.invoke(initial_state)
    await compiled.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()

    by_name: dict[str, list[Any]] = {}
    for s in spans:
        by_name.setdefault(s.name, []).append(s)

    # Invocation span at the root.
    inv_list = by_name.get("openarmature.invocation") or []
    assert len(inv_list) == 1, f"expected 1 invocation span; got {len(inv_list)}"
    inv = inv_list[0]
    assert inv.parent is None
    assert inv.context is not None
    invocation_span_id = inv.context.span_id

    # Top-level outer nodes parent under invocation.
    for outer_node in ("outer_in", "outer_out"):
        outer_spans = by_name.get(outer_node) or []
        assert len(outer_spans) == 1, f"expected 1 span for {outer_node!r}; got {len(outer_spans)}"
        node = outer_spans[0]
        assert node.parent is not None and node.parent.span_id == invocation_span_id, (
            f"{outer_node!r} MUST parent under invocation span"
        )

    # The subgraph wrapper synthesizes a dispatch span at namespace
    # ("outer_sub",); its parent is the invocation span.
    sub_dispatch_spans = by_name.get("outer_sub") or []
    assert len(sub_dispatch_spans) == 1, (
        f"expected 1 synthetic subgraph dispatch span for outer_sub; got {len(sub_dispatch_spans)}"
    )
    sub_dispatch = sub_dispatch_spans[0]
    assert sub_dispatch.parent is not None and sub_dispatch.parent.span_id == invocation_span_id, (
        "subgraph dispatch span MUST parent under the invocation span per §4.5"
    )
    assert sub_dispatch.context is not None
    sub_dispatch_id = sub_dispatch.context.span_id
    sub_dispatch_attrs = dict(sub_dispatch.attributes or {})
    # Per observability §5.3: `openarmature.subgraph.name` carries the
    # compiled subgraph's identity, NOT the wrapper node name. The
    # conformance adapter sets ``subgraph_identity = "inner"`` when
    # compiling the fixture's ``subgraph: { name: inner }`` block.
    assert sub_dispatch_attrs.get("openarmature.subgraph.name") == "inner"

    # Inner-node spans parent under the subgraph dispatch span and
    # carry the nested namespace.
    for inner_node in ("inner_x", "inner_y"):
        inner_spans = by_name.get(inner_node) or []
        assert len(inner_spans) == 1, f"expected 1 span for {inner_node!r}; got {len(inner_spans)}"
        inner = inner_spans[0]
        assert inner.parent is not None and inner.parent.span_id == sub_dispatch_id, (
            f"{inner_node!r} MUST parent under the subgraph dispatch span per §4.5"
        )
        inner_attrs = dict(inner.attributes or {})
        assert list(inner_attrs.get("openarmature.node.namespace") or []) == ["outer_sub", inner_node], (
            f"{inner_node!r} namespace MUST be ['outer_sub', '{inner_node}']; got "
            f"{inner_attrs.get('openarmature.node.namespace')!r}"
        )


# ---------------------------------------------------------------------------
# Fixture 003 — error status mapping (node_exception case)
# ---------------------------------------------------------------------------


async def _run_fixture_003(spec: Mapping[str, Any]) -> None:
    """A node-exception failure produces an ERROR span
    with the canonical category in the description, an exception
    event recorded, and the ``openarmature.error.category``
    attribute. Sibling spans before the failure stay OK; the
    invocation span ends ERROR (OTel doesn't auto-propagate child
    status to parents, so the OTelObserver explicitly sets ERROR
    on the invocation span when any child errors per
    ``_handle_completed``)."""
    from opentelemetry.trace import StatusCode

    from openarmature.graph import RuntimeGraphError

    observer, exporter = _build_observer()
    trace_log: list[str] = []
    built = build_graph(spec, trace=trace_log)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(spec.get("initial_state", {}))
    with pytest.raises(RuntimeGraphError):
        await compiled.invoke(initial_state)
    await compiled.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()

    by_name = {s.name: s for s in spans}

    ok_node = by_name.get("ok_node")
    assert ok_node is not None
    assert ok_node.status.status_code == StatusCode.OK, (
        f"ok_node status MUST be OK; got {ok_node.status.status_code}"
    )

    fail_node = by_name.get("fail_node")
    assert fail_node is not None
    assert fail_node.status.status_code == StatusCode.ERROR, (
        f"fail_node status MUST be ERROR; got {fail_node.status.status_code}"
    )
    assert fail_node.status.description == "node_exception", (
        f"fail_node status_description MUST be 'node_exception'; got {fail_node.status.description!r}"
    )
    fail_attrs = dict(fail_node.attributes or {})
    assert fail_attrs.get("openarmature.error.category") == "node_exception"
    # Exception event recorded on the span via record_exception.
    exception_events = [e for e in fail_node.events if e.name == "exception"]
    event_names = [e.name for e in fail_node.events]
    assert len(exception_events) >= 1, (
        f"fail_node MUST have at least one 'exception' event recorded; got {event_names}"
    )

    # Invocation span ends ERROR when any child errors per spec
    # §4.2 / fixture 003. The OTelObserver sets ERROR explicitly in
    # ``_handle_completed`` (OTel doesn't auto-propagate child status
    # to parents).
    inv = by_name.get("openarmature.invocation")
    assert inv is not None
    assert inv.status.status_code == StatusCode.ERROR, (
        f"invocation span status MUST be ERROR when a child errored; got {inv.status.status_code}"
    )


# ---------------------------------------------------------------------------
# Fixture 004 — routing-error attribution (proposal 0012 / spec v0.9.0)
# ---------------------------------------------------------------------------


async def _run_fixture_004(spec: Mapping[str, Any]) -> None:
    """Routing errors land on the preceding node's ``completed`` event
    with ``error`` populated
    (sharing the started/completed pair rather than producing a
    separate one). The OTel observer's existing
    ``_handle_completed`` ERROR-mapping path picks this up
    automatically — no observer-side change needed for the swap.

    Driver verifies: the declared ``span_tree``, including the ERROR
    span's description and exception event, and ``no_edge_spans``."""
    from openarmature.graph import RuntimeGraphError

    observer, exporter = _build_observer()
    trace_log: list[str] = []
    built = build_graph(spec, trace=trace_log)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(spec.get("initial_state", {}))
    with pytest.raises(RuntimeGraphError) as excinfo:
        await compiled.invoke(initial_state)
    assert excinfo.value.category == "routing_error"
    await compiled.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()
    expected = cast("dict[str, Any]", spec["expected"])

    expected_tree = cast("list[dict[str, Any]]", expected["span_tree"])
    inv_root = next((s for s in spans if s.name == "openarmature.invocation" and s.parent is None), None)
    assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
    # Matched from every root the exporter saw, so a span outside the
    # invocation's tree (an unreachable node's, say) fails as well.
    _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)
    _assert_error_span_extras(spans, expected_tree)

    # §4.2: edge logic folds into the preceding node's span. Checked as a closed
    # world over span names, so an edge span fails whatever it is called.
    no_edge_spans = expected.get("no_edge_spans")
    if no_edge_spans is not None:
        assert no_edge_spans is True, f"no_edge_spans: only `true` is supported; got {no_edge_spans!r}"
        allowed = {"openarmature.invocation", *cast("dict[str, Any]", spec["nodes"])}
        extra = sorted(s.name for s in spans if s.name not in allowed)
        assert not extra, f"spans that are neither the invocation nor a node (§4.2): {extra}"


# ---------------------------------------------------------------------------
# Fixture 006 — fan-out instance attribution
# ---------------------------------------------------------------------------


async def _run_fixture_006(spec: Mapping[str, Any]) -> None:
    """Non-detached fan-out instances synthesize per-instance dispatch
    spans nested between
    the fan-out node span and the inner-node spans. The fan-out node
    span carries ``item_count`` / ``concurrency`` / ``error_policy``
    from ``NodeEvent.fan_out_config``; per-instance spans carry
    ``fan_out_index`` and ``parent_node_name``."""
    # Subgraphs declared at the spec level (outside ``cases:``) — the
    # ``worker`` subgraph used by every case in this fixture lives
    # there. Compile once and reuse across cases.
    _patch_unsupported_directives(spec)
    subgraphs = _compile_subgraphs(spec)
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_006_case(case, subgraphs)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_006_case(case: Mapping[str, Any], subgraphs: Mapping[str, Any]) -> None:
    _patch_unsupported_directives(case)

    observer, exporter = _build_observer()
    trace_log: list[str] = []
    built = build_graph(case, subgraphs=dict(subgraphs), trace=trace_log)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(case.get("initial_state", {}))
    await compiled.invoke(initial_state)
    await compiled.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()

    # Span-tree shape per fixture:
    #   invocation
    #   └─ process (fan-out NODE) — item_count=3, concurrency=2, error_policy="collect"
    #      ├─ process (instance, fan_out_index=0) — parent_node_name="process"
    #      │  └─ compute
    #      ├─ process (instance, fan_out_index=1) — parent_node_name="process"
    #      │  └─ compute
    #      └─ process (instance, fan_out_index=2) — parent_node_name="process"
    #         └─ compute
    process_spans = [s for s in spans if s.name == "process"]
    # Expect 4: 1 fan-out node + 3 per-instance dispatch spans.
    assert len(process_spans) == 4, (
        f"expected 4 'process' spans (1 fan-out node + 3 per-instance dispatch); got {len(process_spans)}"
    )
    # Fan-out node span carries the three §5.4 attributes.
    fan_out_node_spans = [
        s
        for s in process_spans
        if dict(s.attributes or {}).get("openarmature.fan_out.item_count") is not None
    ]
    assert len(fan_out_node_spans) == 1, (
        f"expected exactly 1 fan-out NODE span (with item_count attribute); got {len(fan_out_node_spans)}"
    )
    fan_out_node_span = fan_out_node_spans[0]
    fan_out_attrs = dict(fan_out_node_span.attributes or {})
    assert fan_out_attrs.get("openarmature.fan_out.item_count") == 3
    assert fan_out_attrs.get("openarmature.fan_out.concurrency") == 2
    assert fan_out_attrs.get("openarmature.fan_out.error_policy") == "collect"

    # Per-instance dispatch spans: 3 of them, each with
    # fan_out_index 0..2 and parent_node_name "process".
    per_instance_spans = [s for s in process_spans if s != fan_out_node_span]
    assert len(per_instance_spans) == 3
    fan_out_indices: set[int] = set()
    for s in per_instance_spans:
        attrs = dict(s.attributes or {})
        idx = attrs.get("openarmature.node.fan_out_index")
        assert isinstance(idx, int), f"per-instance span MUST carry fan_out_index; got attrs={attrs}"
        fan_out_indices.add(idx)
        assert attrs.get("openarmature.fan_out.parent_node_name") == "process", (
            f"per-instance span MUST carry parent_node_name='process'; got {attrs}"
        )
        # Each per-instance dispatch span parents under the fan-out
        # node span (proposal 0013 + §5.4 nesting).
        assert s.parent is not None and s.parent.span_id == fan_out_node_span.context.span_id, (
            "per-instance dispatch span MUST parent under the fan-out node span"
        )
    assert fan_out_indices == {0, 1, 2}, (
        f"per-instance fan_out_index range MUST be 0..2; got {sorted(fan_out_indices)}"
    )

    # Each per-instance dispatch span has a 'compute' child (the
    # inner-node work).
    per_instance_ids = {s.context.span_id for s in per_instance_spans}
    compute_spans = [s for s in spans if s.name == "compute"]
    assert len(compute_spans) == 3, f"expected 3 compute spans; got {len(compute_spans)}"
    for cs in compute_spans:
        assert cs.parent is not None and cs.parent.span_id in per_instance_ids, (
            "compute span MUST parent under a per-instance dispatch span"
        )


# ---------------------------------------------------------------------------
# Fixture 007 — retry attempt spans
# ---------------------------------------------------------------------------


async def _run_fixture_007(spec: Mapping[str, Any]) -> None:
    """Two sub-cases:

    1. ``three_attempts_third_succeeds`` — retry succeeds on
       attempt 2; expect 3 sibling attempt spans (ERROR, ERROR, OK).
    2. ``retry_exhausts_all_three_spans_error`` — retry exhausts;
       expect 3 sibling attempt spans (all ERROR); invoke raises.
    """
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_007_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_007_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.trace import StatusCode

    from openarmature.graph import RuntimeGraphError
    from openarmature.graph.middleware import RetryConfig, RetryMiddleware
    from openarmature.graph.middleware.retry import deterministic_backoff

    observer, exporter = _build_observer()
    # The fixture's flaky directive uses ``fail_count: N`` shape
    # (fail attempts 0..N-1, succeed on attempt N) which the
    # adapter doesn't translate; rewrite to the adapter's
    # ``failure_sequence`` shape before building.
    flaky_node_name = cast("str", case["entry"])
    nodes = cast("dict[str, Any]", case["nodes"])
    flaky_node = cast("dict[str, Any]", nodes[flaky_node_name])
    flaky_directive = cast("dict[str, Any]", flaky_node["flaky"])
    fail_count = int(flaky_directive["fail_count"])
    fail_category = cast("str", flaky_directive.get("category", "provider_unavailable"))
    on_success = cast("dict[str, Any]", flaky_directive.get("on_success", {}))
    flaky_node["flaky"] = {
        "failure_sequence": [
            {"category": fail_category, "message": f"flaky attempt {i}"} for i in range(fail_count)
        ],
        "success_update": on_success,
    }
    # Translate the per-node retry middleware. The adapter accepts
    # ``node_middleware`` mapping; the YAML's
    # ``nodes.flaky.middleware: [{type: retry, ...}]`` maps in.
    middleware_specs = cast("list[dict[str, Any]]", flaky_node.pop("middleware", []) or [])
    node_middleware: dict[str, list[Any]] = {}
    for mw_spec in middleware_specs:
        if mw_spec["type"] != "retry":
            raise AssertionError(f"fixture 007: unexpected middleware type {mw_spec['type']!r}")
        backoff_cfg = cast(
            "dict[str, Any]", mw_spec.get("backoff") or {"type": "deterministic", "seconds": 0}
        )
        if backoff_cfg["type"] != "deterministic":
            raise AssertionError(f"fixture 007: unsupported backoff type {backoff_cfg['type']!r}")
        backoff = deterministic_backoff(float(backoff_cfg.get("seconds", 0)))
        classifier_cfg = cast("dict[str, Any] | None", mw_spec.get("classifier"))
        if classifier_cfg is not None:
            transient = frozenset(cast("list[str]", classifier_cfg.get("transient_categories", [])))

            def _classifier(exc: Exception, _state: Any, _transient: frozenset[str] = transient) -> bool:
                return getattr(exc, "category", None) in _transient

            classifier_fn: Any = _classifier
        else:
            classifier_fn = None
        node_middleware.setdefault(flaky_node_name, []).append(
            RetryMiddleware(
                RetryConfig(
                    max_attempts=int(mw_spec.get("max_attempts", 3)),
                    backoff=backoff,
                    classifier=classifier_fn,
                )
            )
        )

    trace_log: list[str] = []
    built = build_graph(case, trace=trace_log, node_middleware=node_middleware)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(case.get("initial_state", {}))
    expected_error = case.get("expected_error")
    if expected_error is not None:
        with pytest.raises(RuntimeGraphError):
            await compiled.invoke(initial_state)
    else:
        await compiled.invoke(initial_state)
    await compiled.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()

    attempt_spans = [s for s in spans if s.name == flaky_node_name]
    assert len(attempt_spans) == 3, (
        f"expected 3 sibling attempt spans for {flaky_node_name!r}; got {len(attempt_spans)}"
    )
    # Each attempt span has a distinct attempt_index in 0..2 and
    # they all share the invocation as parent (siblings).
    attempt_indices: list[int] = []
    parent_span_ids: set[int] = set()
    for span in attempt_spans:
        attrs = dict(span.attributes or {})
        idx = attrs.get("openarmature.node.attempt_index")
        assert isinstance(idx, int)
        attempt_indices.append(idx)
        assert span.parent is not None
        parent_span_ids.add(span.parent.span_id)
    assert sorted(attempt_indices) == [0, 1, 2], (
        f"attempt_index values MUST be 0..2; got {sorted(attempt_indices)}"
    )
    assert len(parent_span_ids) == 1, (
        "all attempt spans MUST share the same parent (sibling-level under the invocation); "
        f"got {len(parent_span_ids)} distinct parents"
    )

    # Status assertions.
    by_attempt = {
        cast("int", dict(s.attributes or {})["openarmature.node.attempt_index"]): s for s in attempt_spans
    }
    if expected_error is not None:
        # All three attempts ERROR.
        for idx in (0, 1, 2):
            assert by_attempt[idx].status.status_code == StatusCode.ERROR, (
                f"attempt {idx} status MUST be ERROR (retry exhausted); "
                f"got {by_attempt[idx].status.status_code}"
            )
    else:
        # Attempts 0 + 1 ERROR, attempt 2 OK.
        for idx in (0, 1):
            assert by_attempt[idx].status.status_code == StatusCode.ERROR, (
                f"attempt {idx} status MUST be ERROR (failed before retry succeeded); "
                f"got {by_attempt[idx].status.status_code}"
            )
        assert by_attempt[2].status.status_code == StatusCode.OK, (
            f"attempt 2 status MUST be OK (success on third attempt); got {by_attempt[2].status.status_code}"
        )


# ---------------------------------------------------------------------------
# Fixture 011 — determinism
# ---------------------------------------------------------------------------


# Each `determinism_check.compare` aspect names one part of a span's signature.
_DETERMINISM_ASPECTS = frozenset(
    {"span_tree_structure", "span_names", "span_status", "span_attributes_excluding_ignored"}
)
_DETERMINISM_INVARIANTS = frozenset({"same_execution_path", "span_count_equal_across_runs"})


async def _run_fixture_011(spec: Mapping[str, Any]) -> None:
    """Deterministic span content is identical across repeated
    invocations of the same graph with the same input. Each span's
    signature holds the parts ``determinism_check.compare`` selects,
    with ``ignore_attributes`` removed, and the runs it names must
    produce the same multiset of signatures."""
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_011_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


def _determinism_signature(
    span: Any, by_id: Mapping[int, Any], aspects: AbstractSet[str], ignored: Sequence[str]
) -> tuple[Any, ...]:
    parts: list[Any] = []
    if "span_names" in aspects:
        parts.append(span.name)
    if "span_status" in aspects:
        parts.append(span.status.status_code.name)
    if "span_tree_structure" in aspects:
        # Span ids are random per run, so the hierarchy is the chain of ancestor
        # names. A span moved under a different ancestor changes it.
        ancestors: list[str] = []
        parent = span.parent
        while parent is not None and (above := by_id.get(parent.span_id)) is not None:
            ancestors.append(cast("str", above.name))
            parent = above.parent
        parts.append(tuple(ancestors))
    if "span_attributes_excluding_ignored" in aspects:
        attrs = dict(span.attributes or {})
        kept = (
            (k, _normalize_attr_value(v))
            for k, v in attrs.items()
            if not any(fnmatch.fnmatchcase(k, pattern) for pattern in ignored)
        )
        parts.append(tuple(sorted(kept)))
    return tuple(parts)


async def _run_fixture_011_case(case: Mapping[str, Any]) -> None:
    # Translate the fixture's ``when:`` conditional-edge syntax
    # (``when: {field: counter, gt: 0}``) into the adapter's
    # ``condition: {if_field, equals, then, else}`` shape. The
    # adapter doesn't have a ``gt`` builder, but the deterministic
    # input means ``counter == 1`` always — so ``gt: 0`` is
    # functionally equivalent to ``equals: 1`` for this fixture's
    # flow. The determinism comparison itself doesn't depend on
    # which adapter construct represents the edge; the same
    # branch always fires under identical inputs. (The adapter has
    # no generic ``gt``/``lt`` edge conditions.)
    case_for_build = _translate_011_when_edges(case)
    invocations = int(case.get("invocations", 2))

    expected = cast("dict[str, Any]", case["expected"])
    check = cast("dict[str, Any]", expected["determinism_check"])
    compare_runs = cast("list[int]", check["compare_runs"])
    assert len(set(compare_runs)) >= 2 and all(0 <= i < invocations for i in compare_runs), (
        f"determinism_check.compare_runs {compare_runs} must name two or more of the {invocations} runs"
    )
    ignored = cast("list[str]", check.get("ignore_attributes") or [])
    aspects = frozenset(cast("list[str]", check["compare"]))
    unknown_aspects = sorted(aspects - _DETERMINISM_ASPECTS)
    assert not unknown_aspects, f"determinism_check.compare: unsupported aspect(s) {unknown_aspects}"
    require_equal = check.get("require_equal")
    assert require_equal is True, (
        f"determinism_check.require_equal: only `true` is supported; got {require_equal!r}"
    )
    invariants = cast("dict[str, Any]", expected.get("invariants") or {})
    unknown_invariants = sorted(set(invariants) - _DETERMINISM_INVARIANTS)
    assert not unknown_invariants, f"unsupported invariant(s) {unknown_invariants}"
    for name, value in invariants.items():
        assert value is True, f"invariants.{name}: only `true` is supported; got {value!r}"

    runs: list[list[Any]] = []
    paths: list[list[str]] = []
    for _ in range(invocations):
        observer, exporter = _build_observer()
        trace_log: list[str] = []
        built = build_graph(case_for_build, trace=trace_log)
        compiled = built.builder.compile()
        compiled.attach_observer(observer)
        initial_state = built.initial_state(case.get("initial_state", {}))
        await compiled.invoke(initial_state)
        await compiled.drain()
        observer.shutdown()
        runs.append(list(exporter.get_finished_spans()))
        paths.append(trace_log)

    # The invariants are claims across all runs; the adapter's trace records the
    # nodes each run executed, independent of what the observer emitted.
    if "same_execution_path" in invariants:
        assert all(path == paths[0] for path in paths), f"same_execution_path: runs took {paths}"
    if "span_count_equal_across_runs" in invariants:
        counts = [len(run) for run in runs]
        assert len(set(counts)) == 1, f"span_count_equal_across_runs: span counts {counts}"

    signatures: list[Counter[tuple[Any, ...]]] = []
    for i in compare_runs:
        by_id = {s.context.span_id: s for s in runs[i] if s.context is not None}
        signatures.append(Counter(_determinism_signature(s, by_id, aspects, ignored) for s in runs[i]))
    first = compare_runs[0]
    for i, signature in zip(compare_runs[1:], signatures[1:], strict=True):
        assert signature == signatures[0], (
            f"deterministic span content MUST match across runs; only in run {first}: "
            f"{sorted(signatures[0] - signature, key=repr)}; only in run {i}: "
            f"{sorted(signature - signatures[0], key=repr)}"
        )


async def _run_fixture_028(spec: Mapping[str, Any]) -> None:
    """Caller-supplied metadata keys under reserved namespaces
    (``openarmature.*``, ``gen_ai.*``) MUST
    raise at the ``invoke()`` boundary before any work begins.
    The harness asserts:

    - The invocation raises ``ValueError`` synchronously.
    - No OTel spans are emitted (the OTel observer attached
      to the graph never saw a single event).
    - No Langfuse observations are emitted (the Langfuse
      observer attached likewise saw nothing).
    """
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: PLC0415
        InMemorySpanExporter,
    )

    from openarmature.graph import END, GraphBuilder  # noqa: PLC0415
    from openarmature.observability.langfuse import (  # noqa: PLC0415
        InMemoryLangfuseClient,
        LangfuseObserver,
    )

    # Case-level deferrals for fixture 028. The spec extends the
    # fixture with new negative-control cases as new reserved keys
    # land in §3.4; impl-side coverage for those cases lands in the
    # PR that implements the corresponding key reservation. Stored as
    # a set since the skip is a ``continue`` (no ``pytest.skip``
    # reason surface); rationale lives in the per-block comment above
    # each name.
    _deferred_cases: set[str] = {
        # Proposal 0052 (implementation attribution, spec v0.44.0)
        # extends the reserved-set 24 → 26 names with
        # ``implementation_name`` / ``implementation_version``.
        # Coverage lands in PR 3 of the v0.12.0 cycle alongside the
        # ``openarmature.implementation.*`` invocation-span attribute
        # emission.
        "rejects_reserved_oa_name_implementation_name",
        "rejects_reserved_oa_name_implementation_version",
        # Proposal 0129 (prompt caching, spec v0.122.0) reserves
        # ``cache_breakpoints``; the reservation lands with the cache
        # settings on the observers.
        "rejects_reserved_oa_name_cache_breakpoints",
    }
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        if case_name in _deferred_cases:
            continue
        try:
            # Build a minimal graph from the case's nodes/edges. The
            # fixture's node is a noop update — we never expect it to
            # run since the boundary rejects before any worker spins
            # up.
            from .adapter import build_state_cls  # noqa: PLC0415

            state_cls = build_state_cls("RejectionFixtureState", case["state"]["fields"])
            builder = GraphBuilder(state_cls)
            nodes_spec = cast("dict[str, Any]", case["nodes"])
            for node_name, node_spec in nodes_spec.items():
                node_dict = cast("dict[str, Any]", node_spec)
                update_block = cast("dict[str, Any]", node_dict["update"])
                augment_block = cast("dict[str, Any] | None", node_dict.get("augment_metadata"))

                def _make_body(
                    payload: dict[str, Any],
                    augment: dict[str, Any] | None,
                ) -> Any:
                    # Per spec §3.4 + proposal 0040: the augment_metadata
                    # primitive injects a ``set_invocation_metadata(**augment)``
                    # call at the top of the node body. Used by 028's
                    # mid-invocation-rejection case (reserved name `step`)
                    # and by 034 for the open-span update demonstration.
                    from openarmature.observability.metadata import (  # noqa: PLC0415
                        set_invocation_metadata,
                    )

                    async def _body(_s: Any) -> dict[str, Any]:
                        if augment is not None:
                            set_invocation_metadata(**augment)
                        return dict(payload)

                    return _body

                builder.add_node(node_name, _make_body(update_block, augment_block))
            for edge in cast("list[dict[str, str]]", case["edges"]):
                target_raw = edge["to"]
                target = END if target_raw == "END" else target_raw
                builder.add_edge(edge["from"], target)
            builder.set_entry(cast("str", case["entry"]))
            graph = builder.compile()

            exporter = InMemorySpanExporter()
            otel_observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
            langfuse_client = InMemoryLangfuseClient()
            langfuse_observer = LangfuseObserver(client=langfuse_client)
            graph.attach_observer(otel_observer)
            graph.attach_observer(langfuse_observer)

            caller_metadata = cast("dict[str, Any]", case["caller_metadata"])
            expected = cast("dict[str, Any]", case["expected"])
            expects_boundary_rejection = expected.get("invoke_rejects_at_api_boundary", False)
            expects_call_site_rejection = expected.get("augment_rejects_at_call_site", False)
            try:
                if expects_boundary_rejection:
                    # Boundary-rejection path: invoke()'s caller_metadata
                    # validator rejects before any work begins. Covers
                    # both the prefix-namespace rejection (openarmature.*
                    # / gen_ai.*, from 0034) and the exact-key-name
                    # rejection (0041's §8.4 reserved set). Both error
                    # messages contain "reserved".
                    with pytest.raises(ValueError, match="reserved"):
                        await graph.invoke(state_cls(), metadata=caller_metadata)
                elif expects_call_site_rejection:
                    # Mid-invocation rejection path: caller_metadata
                    # passes the boundary; the node body's
                    # ``set_invocation_metadata(**augment)`` raises a
                    # ValueError at the call site. The engine wraps the
                    # node-body raise in NodeException whose
                    # ``__cause__`` is the ValueError. The §3.4 contract
                    # is that the helper raises at the call site — the
                    # reserved key MUST NOT reach any emission, hence
                    # no spans / no Langfuse observations afterward.
                    from openarmature.graph import NodeException  # noqa: PLC0415

                    with pytest.raises(NodeException) as exc_info:
                        await graph.invoke(state_cls(), metadata=caller_metadata)
                    cause = exc_info.value.__cause__
                    assert isinstance(cause, ValueError), (
                        f"expected NodeException.__cause__ to be ValueError; got {type(cause).__name__}"
                    )
                    assert "reserved" in str(cause), f"expected 'reserved' in cause message; got {cause!s}"
                else:
                    raise AssertionError(
                        "case has neither invoke_rejects_at_api_boundary nor augment_rejects_at_call_site set"
                    )
                await graph.drain()
            finally:
                otel_observer.shutdown()

            if expected.get("no_spans_emitted"):
                spans = exporter.get_finished_spans()
                assert len(spans) == 0, f"expected zero spans, got {[s.name for s in spans]}"
            if expected.get("no_langfuse_observations_emitted"):
                # Trace MAY exist (lazy-open on first event); the
                # invariant is "no observations are emitted." Since
                # invoke rejects before any event fires, neither
                # trace nor observations should be created.
                assert len(langfuse_client.traces) == 0, (
                    f"expected zero Langfuse traces, got {sorted(langfuse_client.traces.keys())}"
                )
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


# ---------------------------------------------------------------------------
# Proposal 0048 read access: get_invocation_metadata (fixtures 043 / 045 / 046).
# Hand-built -- the cross-cap adapter does not model augment_metadata /
# capture_invocation_metadata_into / retry_middleware / direct_call. Mirrors the
# unit tests in test_observability_metadata.py.
# ---------------------------------------------------------------------------


class _MetadataRetryTransient(Exception):
    # The default retry classifier treats provider_rate_limit as retryable; this
    # is the test's "transient_marker_error" for fixture 045.
    category = "provider_rate_limit"


# Keys _apply_metadata_directives accepts: the three handled directives plus the
# structural keys it legitimately skips (per-attempt scaffolding + the
# node-level retry directives consumed by _make_metadata_node_body). Any other
# key raises, so a typo or a new directive fails the harness loudly.
_METADATA_DIRECTIVE_KEYS = frozenset(
    {
        "augment_metadata",
        "capture_invocation_metadata_into",
        "raises",
        "attempt",
        "succeeds",
        "retry_middleware",
        "per_attempt_behavior",
    }
)


def _apply_metadata_directives(
    directives: Mapping[str, Any], types_seen: dict[str, type]
) -> tuple[dict[str, Any], bool]:
    """Run a node's (or per-attempt's) in-node metadata directives, returning the
    resulting state update and whether the node should then raise."""
    # Directives run IN DOCUMENT ORDER -- 043 augments then captures, 045
    # attempt 1 captures then augments, and the YAML document order encodes
    # that. The capture
    # records the read's type so the immutability invariant can verify it was a
    # MappingProxyType. ``raises`` is terminal (a real node body that raises runs
    # nothing after), so stop at it rather than processing later directives.
    from openarmature.observability.metadata import (  # noqa: PLC0415
        get_invocation_metadata,
        set_invocation_metadata,
    )

    update: dict[str, Any] = {}
    should_raise = False
    # Each value is read by name rather than through `.items()`, which the
    # nested read check cannot see.
    for key in directives:
        assert key in _METADATA_DIRECTIVE_KEYS, f"unrecognized metadata directive {key!r}"
        if key == "augment_metadata":
            set_invocation_metadata(**cast("dict[str, Any]", directives[key]))
        elif key == "capture_invocation_metadata_into":
            into = cast("str", directives[key])
            read = get_invocation_metadata()
            types_seen[into] = type(read)
            update[into] = dict(read)
        elif key == "raises":
            should_raise = True
            break
    return update, should_raise


def _make_metadata_node_body(node_spec: Mapping[str, Any], types_seen: dict[str, type]) -> Any:
    """Build a node body that runs the node's metadata directives -- attempt-keyed
    when the node declares ``per_attempt_behavior`` (045), else once per call."""
    per_attempt = cast("list[dict[str, Any]] | None", node_spec.get("per_attempt_behavior"))
    if per_attempt is not None:
        by_attempt = {int(b["attempt"]): b for b in per_attempt}
        for n, behavior in by_attempt.items():
            # `succeeds` states the attempt's outcome, and only `raises` makes an
            # attempt fail here, so the two have to agree.
            if "succeeds" in behavior:
                assert behavior["succeeds"] is ("raises" not in behavior), (
                    f"attempt {n} declares succeeds={behavior['succeeds']!r} "
                    f"{'with' if 'raises' in behavior else 'without'} `raises`"
                )
        attempts: list[int] = []

        async def _retry_body(_s: Any) -> dict[str, Any]:
            n = len(attempts)
            attempts.append(n)
            update, should_raise = _apply_metadata_directives(by_attempt.get(n, {}), types_seen)
            if should_raise:
                raise _MetadataRetryTransient()
            return update

        return _retry_body

    async def _body(_s: Any) -> dict[str, Any]:
        update, should_raise = _apply_metadata_directives(node_spec, types_seen)
        if should_raise:
            raise _MetadataRetryTransient()
        return update

    return _body


async def _run_get_invocation_metadata_fixture(spec: Mapping[str, Any]) -> None:
    """Drive every case of a get_invocation_metadata fixture (043 / 044 / 045 / 046)."""
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        await _run_get_invocation_metadata_case(case)


async def _run_get_invocation_metadata_case(case: Mapping[str, Any]) -> None:
    """Assert one case: a bare get_invocation_metadata() call (046), or a graph
    whose final_state captures the in-node reads (043 / 044 / 045)."""
    from types import MappingProxyType  # noqa: PLC0415

    from openarmature.observability.metadata import get_invocation_metadata  # noqa: PLC0415

    expected = cast("dict[str, Any]", case["expected"])
    invariants = cast("dict[str, Any]", expected.get("invariants") or {})

    # Fixture 046: a bare get_invocation_metadata() call outside any invocation.
    direct_call = cast("dict[str, Any] | None", case.get("direct_call"))
    if direct_call is not None:
        operation = direct_call.get("operation")
        assert operation == "get_invocation_metadata", f"unsupported direct_call operation {operation!r}"
        result = get_invocation_metadata()
        dc = cast("dict[str, Any]", expected["direct_call_result"])
        assert dict(result) == cast("dict[str, Any]", dc.get("value") or {}), (
            f"direct_call value {dict(result)!r} != {dc.get('value')!r}"
        )
        if dc.get("type") == "immutable_mapping":
            assert isinstance(result, MappingProxyType), "direct_call result is not an immutable mapping"
        # ``exception: null`` -- reaching here means the call did not raise.
        return

    # Fixtures 043 / 044 / 045: build the graph (simple or fan-out), invoke with
    # caller metadata, then assert final_state + the immutability invariant.
    types_seen: dict[str, type] = {}
    final = await _build_and_invoke_metadata_graph(case, types_seen)

    for field_name, expected_value in cast("dict[str, Any]", expected.get("final_state") or {}).items():
        actual = getattr(final, field_name)
        assert actual == expected_value, f"final_state.{field_name}: {actual!r} != {expected_value!r}"

    if invariants.get("read_returns_immutable_mapping"):
        assert types_seen and all(t is MappingProxyType for t in types_seen.values()), (
            f"read_returns_immutable_mapping: captured read types {types_seen!r} not all MappingProxyType"
        )


async def _build_and_invoke_metadata_graph(case: Mapping[str, Any], types_seen: dict[str, type]) -> Any:
    """Build the case's graph (simple node chain, or 044's fan-out), invoke it
    with the caller metadata, and return the final state."""
    from openarmature.graph import END, GraphBuilder  # noqa: PLC0415
    from openarmature.graph.middleware import RetryConfig, RetryMiddleware  # noqa: PLC0415

    from .adapter import build_state_cls  # noqa: PLC0415

    nodes = cast("dict[str, Any]", case["nodes"])
    if any("fan_out" in cast("dict[str, Any]", s) for s in nodes.values()):
        return await _build_and_invoke_metadata_fan_out(case, types_seen)

    state_cls = build_state_cls("MetadataFixtureState", cast("dict[str, Any]", case["state"]["fields"]))
    builder = GraphBuilder(state_cls)
    for node_name, node_spec_any in nodes.items():
        node_spec = cast("dict[str, Any]", node_spec_any)
        body = _make_metadata_node_body(node_spec, types_seen)
        retry_cfg = cast("dict[str, Any] | None", node_spec.get("retry_middleware"))
        if retry_cfg is not None:
            # Fail loud if the fixture grows a semantics-bearing knob the runner
            # doesn't model, rather than silently dropping it.
            unexpected = set(retry_cfg) - {"max_attempts", "classifier"}
            assert not unexpected, f"retry_middleware: unhandled keys {sorted(unexpected)}"
            # The fixture's abstract ``classifier`` (transient_marker) maps to the
            # default retry classifier: _MetadataRetryTransient carries the
            # provider_rate_limit category, which that classifier retries. Only
            # max_attempts is read off the directive.
            builder.add_node(
                node_name,
                body,
                middleware=[
                    RetryMiddleware(
                        RetryConfig(max_attempts=int(retry_cfg["max_attempts"]), backoff=lambda _i: 0.0)
                    )
                ],
            )
        else:
            builder.add_node(node_name, body)
    for edge in cast("list[dict[str, str]]", case["edges"]):
        builder.add_edge(edge["from"], END if edge["to"] == "END" else edge["to"])
    builder.set_entry(cast("str", case["entry"]))
    graph = builder.compile()

    final = await graph.invoke(
        state_cls(**cast("dict[str, Any]", case.get("initial_state") or {})),
        metadata=cast("dict[str, Any] | None", case.get("caller_metadata")),
    )
    await graph.drain()
    return final


async def _build_and_invoke_metadata_fan_out(case: Mapping[str, Any], types_seen: dict[str, type]) -> Any:
    """Build and invoke 044's fan-out graph, returning the final state."""
    # Each instance augments item_id (augment_metadata_from_field) then captures
    # its read, collected into the outer per_instance_metadata list; a post-join
    # serial node captures outermost_metadata. The inner capture writes a
    # synthesized inner field that the fan-out collects into the directive's
    # named outer field.
    from openarmature.graph import END, GraphBuilder  # noqa: PLC0415

    from .adapter import build_state_cls  # noqa: PLC0415

    nodes = cast("dict[str, Any]", case["nodes"])
    fan_out_names = [n for n, s in nodes.items() if "fan_out" in cast("dict[str, Any]", s)]
    assert len(fan_out_names) == 1, f"044 build expects exactly one fan-out node; got {fan_out_names}"
    fan_out_name = fan_out_names[0]
    fan_out_spec = cast("dict[str, Any]", nodes[fan_out_name])
    fan_out_cfg = cast("dict[str, Any]", fan_out_spec["fan_out"])
    items_field = cast("str", fan_out_cfg["items_field"])
    augment_map = cast("dict[str, str]", fan_out_cfg.get("augment_metadata_from_field") or {})

    # Inner subgraph: the capture node writes into a synthesized inner field; the
    # fan-out collects it into the outer list named by the directive.
    item_field = "oa_fan_out_item"
    inner_capture_field = "oa_captured_read"
    inner_spec = cast("dict[str, Any]", case["inner_subgraphs"][cast("str", fan_out_cfg["inner_subgraph"])])
    inner_state_cls = build_state_cls(
        "MetaInnerState",
        {inner_capture_field: {"type": "dict", "default": {}}, item_field: {"type": "dict", "default": {}}},
    )
    inner_builder = GraphBuilder(inner_state_cls)
    # 044's inner subgraph is a single capture node; assert that shape so a future
    # multi-node or non-capture inner subgraph fails loudly rather than silently
    # collecting into one slot.
    inner_nodes = cast("dict[str, Any]", inner_spec["nodes"])
    assert len(inner_nodes) == 1, (
        f"fan-out metadata inner subgraph must be one capture node; got {sorted(inner_nodes)}"
    )
    inode_name, inode_spec_any = next(iter(inner_nodes.items()))
    inode_spec = cast("dict[str, Any]", inode_spec_any)
    assert set(inode_spec) == {"capture_invocation_metadata_into"}, (
        f"fan-out inner node {inode_name!r} must declare only capture_invocation_metadata_into; "
        f"got {sorted(inode_spec)}"
    )
    outer_target_field = cast("str", inode_spec["capture_invocation_metadata_into"])
    inner_builder.add_node(inode_name, _make_metadata_capture_body(inner_capture_field, types_seen))
    for edge in cast("list[dict[str, str]]", inner_spec["edges"]):
        inner_builder.add_edge(edge["from"], END if edge["to"] == "END" else edge["to"])
    inner_builder.set_entry(cast("str", inner_spec["entry"]))
    inner_graph = inner_builder.compile()

    # Outer state: the declared fields + the items_field source (shipped via
    # initial_state, like 029).
    outer_fields = dict(cast("dict[str, Any]", case["state"]["fields"]))
    outer_fields.setdefault(items_field, {"type": "list<dict>", "default": []})
    outer_state_cls = build_state_cls("MetaOuterState", outer_fields)
    outer_builder = GraphBuilder(outer_state_cls)
    outer_builder.add_fan_out_node(
        fan_out_name,
        subgraph=inner_graph,
        items_field=items_field,
        item_field=item_field,
        collect_field=inner_capture_field,
        target_field=outer_target_field,
        instance_middleware=[_make_metadata_augment_middleware(augment_map, item_field)],
    )
    for node_name, node_spec_any in nodes.items():
        if node_name == fan_out_name:
            continue
        outer_builder.add_node(
            node_name, _make_metadata_node_body(cast("dict[str, Any]", node_spec_any), types_seen)
        )
    for edge in cast("list[dict[str, str]]", case["edges"]):
        outer_builder.add_edge(edge["from"], END if edge["to"] == "END" else edge["to"])
    outer_builder.set_entry(cast("str", case["entry"]))
    graph = outer_builder.compile()

    final = await graph.invoke(
        outer_state_cls(**cast("dict[str, Any]", case.get("initial_state") or {})),
        metadata=cast("dict[str, Any] | None", case.get("caller_metadata")),
    )
    await graph.drain()
    return final


def _make_metadata_capture_body(capture_field: str, types_seen: dict[str, type]) -> Any:
    """Body that captures get_invocation_metadata() into a fixed state field --
    044's inner-subgraph node, whose read the fan-out then collects."""
    from openarmature.observability.metadata import get_invocation_metadata  # noqa: PLC0415

    async def _body(_s: Any) -> dict[str, Any]:
        read = get_invocation_metadata()
        types_seen[capture_field] = type(read)
        return {capture_field: dict(read)}

    return _body


def _make_metadata_augment_middleware(field_map: dict[str, str], item_field: str) -> Any:
    """Per-instance fan-out middleware (044's augment_metadata_from_field): read
    the instance's item from item_field and set_invocation_metadata from the
    mapped fields, before the inner read. Reads runtime state (the engine has
    placed the item by the time the chain runs)."""
    from openarmature.observability.metadata import set_invocation_metadata  # noqa: PLC0415

    class _AugmentMW:
        async def __call__(self, state: Any, next_: Any, /) -> Any:
            item = getattr(state, item_field, None)
            if isinstance(item, Mapping):
                item_map = cast("Mapping[str, Any]", item)
                set_invocation_metadata(**{key: item_map[field] for key, field in field_map.items()})
            return await next_(state)

    return _AugmentMW()


def _normalize_attr_value(value: Any) -> Any:
    """OTel attribute values can be tuple or list shapes for sequence
    types depending on how they were set; normalize for comparison."""
    if isinstance(value, list):
        return tuple(cast("list[Any]", value))
    if isinstance(value, tuple):
        return cast("tuple[Any, ...]", value)
    return value


def _translate_011_when_edges(case: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite fixture 011's ``when: {field: counter, gt: 0}``
    edges into the adapter's ``condition: {if_field, equals,
    then, else}`` shape. The deterministic input always satisfies
    the branch, so the comparison can be ``equals: 1``."""
    new_case = cast("dict[str, Any]", copy.deepcopy(case))
    new_edges: list[Any] = []
    branch_when_edge: dict[str, Any] | None = None
    branch_default_edge: dict[str, Any] | None = None
    for edge in cast("list[dict[str, Any]]", new_case.get("edges", [])):
        if "when" in edge:
            branch_when_edge = edge
        elif edge.get("from") == "branch" and "when" not in edge:
            branch_default_edge = edge
        else:
            new_edges.append(edge)
    if branch_when_edge is not None and branch_default_edge is not None:
        when = cast("dict[str, Any]", branch_when_edge["when"])
        if_field = cast("str", when["field"])
        # gt: 0 with the deterministic input (counter == 1) →
        # equals: 1 is equivalent for this fixture's flow.
        new_edges.append(
            {
                "from": "branch",
                "condition": {
                    "if_field": if_field,
                    "equals": 1,
                    "then": branch_when_edge["to"],
                    "else": branch_default_edge["to"],
                },
            }
        )
    elif branch_when_edge is not None or branch_default_edge is not None:
        raise AssertionError("fixture 011: expected paired when/default edges from 'branch'")
    new_case["edges"] = new_edges
    return new_case


# ---------------------------------------------------------------------------
# Fixture 009 — correlation_id cross-cutting
# ---------------------------------------------------------------------------


async def _run_fixture_009(spec: Mapping[str, Any]) -> None:
    """Three sub-cases, each in the ``cases:`` block:

    1. caller-supplied correlation_id used verbatim on every span.
    2. auto-generated UUIDv4 used uniformly across all spans.
    3. Two back-to-back invocations get DIFFERENT correlation_ids,
       both UUIDv4 form.
    """
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_009_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


# Names `_run_fixture_009_case` implements.
_CORRELATION_ID_INVARIANTS = frozenset(
    {
        "correlation_id_uniform_across_tree",
        "correlation_id_is_uuidv4",
        "each_invocation_correlation_id_uniform",
        "correlation_ids_differ_across_invocations",
        "all_correlation_ids_uuidv4",
    }
)


# The drivers that implement every invariant a fixture's cases declare, so a
# case that asserts only through them still asserts something.
_IMPLEMENTED_INVARIANTS: dict[str, frozenset[str]] = {
    "009-otel-correlation-id-cross-cutting": _CORRELATION_ID_INVARIANTS,
}


async def _run_fixture_009_case(case: Mapping[str, Any]) -> None:
    expected = cast("dict[str, Any]", case["expected"])
    _assert_invariants_recognized(case, _CORRELATION_ID_INVARIANTS, "fixture 009")
    invariants = cast("dict[str, Any]", expected.get("invariants") or {})
    for name, value in invariants.items():
        if name != "correlation_id_uniform_across_tree":
            assert value is True, f"invariants.{name}: only `true` is supported; got {value!r}"

    observer, exporter = _build_observer()
    built = build_graph(case)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    # Every run shares one compiled graph, so a correlation_id the context
    # primitive failed to reset would carry into the next invocation.
    for _ in range(int(case.get("invocations", 1))):
        await compiled.invoke(
            built.initial_state(case.get("initial_state", {})),
            correlation_id=case.get("caller_correlation_id"),
        )
        await compiled.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()
    assert spans, "no spans were recorded, so every correlation_id claim would pass vacuously"

    if (tree := expected.get("span_tree")) is not None:
        inv_root = next((s for s in spans if s.name == "openarmature.invocation" and s.parent is None), None)
        assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
        # Matched from every root the exporter saw, so a stray root fails as well.
        _assert_span_tree_matches(spans, _exporter_roots(spans), cast("list[dict[str, Any]]", tree))

    # Each invocation is its own trace.
    by_trace: dict[int, list[Any]] = {}
    for s in spans:
        by_trace.setdefault(s.context.trace_id, []).append(s)
    all_cids = _all_correlation_ids(spans)
    per_trace_cids = [_all_correlation_ids(trace_spans) for trace_spans in by_trace.values()]
    not_uuidv4 = sorted(repr(c) for c in all_cids if not _is_uuidv4(c))
    if (uniform := invariants.get("correlation_id_uniform_across_tree")) is not None:
        assert len(all_cids) == 1, f"every span MUST carry the same correlation_id; got {all_cids}"
        assert _attr_equal(next(iter(all_cids)), uniform), (
            f"correlation_id_uniform_across_tree: expected {uniform!r}; got {all_cids}"
        )
    if "correlation_id_is_uuidv4" in invariants:
        assert not not_uuidv4, f"correlation_id MUST be UUIDv4; got {not_uuidv4}"
    if "all_correlation_ids_uuidv4" in invariants:
        assert not not_uuidv4, f"every correlation_id MUST be UUIDv4; got {not_uuidv4}"
    if "each_invocation_correlation_id_uniform" in invariants:
        assert all(len(cids) == 1 for cids in per_trace_cids), (
            f"each invocation MUST uniformly carry one correlation_id; got {per_trace_cids}"
        )
    if "correlation_ids_differ_across_invocations" in invariants:
        assert len(per_trace_cids) >= 2, (
            f"correlation_ids_differ_across_invocations needs two or more traces; got {len(per_trace_cids)}"
        )
        flat = [cid for cids in per_trace_cids for cid in cids]
        assert len(flat) == len(set(flat)), (
            f"back-to-back invocations MUST get distinct correlation_ids; got {per_trace_cids}"
        )


# ---------------------------------------------------------------------------
# Fixtures 005, 008, 038, 110, 132 and 133, with the shared span-tree matcher
# ---------------------------------------------------------------------------


async def _run_fixture_005(spec: Mapping[str, Any]) -> None:
    """Three sub-cases:

    1. ``default`` — LLM span emits with its attributes, parented under
       the calling node.
    2. ``disable_llm_spans`` — opt-out suppresses the LLM span entirely.
    3. ``external_auto_instrumentation_active`` — second exporter on
       the OTel global provider; openarmature spans MUST NOT leak to
       it (the load-bearing TracerProvider isolation guarantee).
    """
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_005_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


# The tracer the harness's node emits through on the global provider, standing
# in for an auto-instrumentation library.
_EXTERNAL_TRACER_SCOPE = "external-instrumentation"


def _exporter_roots(spans: Sequence[Any]) -> list[Any]:
    """The spans whose parent did not reach the same exporter."""
    ids = {s.context.span_id for s in spans if s.context is not None}
    return [s for s in spans if s.parent is None or s.parent.span_id not in ids]


async def _run_fixture_005_case(case: Mapping[str, Any]) -> None:
    disable_llm_spans = bool(case.get("disable_llm_spans", False))
    caller_global_active = bool(case.get("caller_global_otel_active", False))
    expected = cast("dict[str, Any]", case["expected"])

    from opentelemetry import trace as otel_trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    # Optional second exporter on the OTel global provider — sub-case 3.
    # Save the prior global provider so we can restore it after the
    # case (otherwise the global state leaks to subsequent tests).
    global_exporter: InMemorySpanExporter | None = None
    prior_global = otel_trace.get_tracer_provider() if caller_global_active else None
    if caller_global_active:
        global_exporter = InMemorySpanExporter()
        global_provider = TracerProvider()
        global_provider.add_span_processor(SimpleSpanProcessor(global_exporter))
        # OTel SDK 1.x's ``set_tracer_provider`` is guarded by a
        # ``_TRACER_PROVIDER_SET_ONCE`` primitive — once a non-default
        # provider is set, subsequent calls are silent no-ops (with a
        # WARNING log "Overriding of current TracerProvider is not
        # allowed"). If a prior test in the suite-run order left a
        # non-default provider behind, the call below would no-op and
        # this case's ``global_exporter`` would receive 0 spans. Reset
        # both the value AND the Once explicitly so this case's set
        # always wins. The finally block below restores ``prior_global``
        # via the same direct reset so the next test starts clean.
        once = otel_trace._TRACER_PROVIDER_SET_ONCE  # type: ignore[attr-defined]
        with once._lock:  # pyright: ignore[reportPrivateUsage]
            otel_trace._TRACER_PROVIDER = None  # type: ignore[attr-defined]
            once._done = False  # pyright: ignore[reportPrivateUsage]
        otel_trace.set_tracer_provider(global_provider)

    global_spans: Sequence[Any] = ()
    try:
        private_exporter = InMemorySpanExporter()
        observer = OTelObserver(
            span_processor=SimpleSpanProcessor(private_exporter),
            disable_llm_spans=disable_llm_spans,
        )

        # Build a graph whose entry node calls a mock LLM provider.
        graph, _ = _build_graph_with_mock_llm(case)
        graph.attach_observer(observer)

        # Drive the graph. The ``calls_llm`` node body reads the mock
        # responses set up in ``_build_graph_with_mock_llm`` (httpx
        # MockTransport keyed off the response queue).
        await graph.invoke(graph.state_cls())
        await graph.drain()
        observer.shutdown()
        private_spans = private_exporter.get_finished_spans()
        if global_exporter is not None:
            global_spans = global_exporter.get_finished_spans()
    finally:
        if caller_global_active and prior_global is not None:
            # OTel SDK 1.x makes set_tracer_provider one-shot: once a
            # non-default provider is set, subsequent calls are no-ops.
            # Restore by resetting the private Once + state directly so
            # the global doesn't leak into subsequent tests.
            _reset_otel_global_tracer_provider(prior_global)

    # `span_tree` and `span_tree_private` both describe openarmature's own exporter.
    for tree in (expected.get("span_tree"), expected.get("span_tree_private")):
        if tree is not None:
            _assert_span_tree_matches(
                private_spans, _exporter_roots(private_spans), cast("list[dict[str, Any]]", tree)
            )
    if (tree := expected.get("span_tree_global")) is not None:
        assert global_exporter is not None, "span_tree_global needs caller_global_otel_active"
        _assert_span_tree_matches(
            global_spans, _exporter_roots(global_spans), cast("list[dict[str, Any]]", tree)
        )

    no_llm_span = expected.get("no_llm_provider_span")
    if no_llm_span is not None:
        assert no_llm_span is True, f"no_llm_provider_span: only `true` is supported; got {no_llm_span!r}"
        llm_spans = [s for s in private_spans if s.name == "openarmature.llm.complete"]
        assert not llm_spans, f"expected no LLM provider span; got {len(llm_spans)}"

    no_oa_on_global = expected.get("no_openarmature_spans_on_global")
    if no_oa_on_global is not None:
        assert no_oa_on_global is True, (
            f"no_openarmature_spans_on_global: only `true` is supported; got {no_oa_on_global!r}"
        )
        assert global_exporter is not None, "no_openarmature_spans_on_global needs caller_global_otel_active"
        # §6 TracerProvider isolation. Only the harness's external tracer writes to
        # the global provider here, so any other scope is openarmature's, whatever
        # the span is named.
        leaked = [
            (s.name, getattr(s.instrumentation_scope, "name", None))
            for s in global_spans
            if getattr(s.instrumentation_scope, "name", None) != _EXTERNAL_TRACER_SCOPE
        ]
        assert not leaked, f"openarmature spans reached the global TracerProvider: {leaked}"


def _build_graph_with_mock_llm(case: Mapping[str, Any]) -> tuple[Any, list[Any]]:
    """Build a graph whose entry node invokes ``OpenAIProvider.complete``
    against an ``httpx.MockTransport`` preloaded with the fixture's
    ``mock_llm`` responses."""
    import json

    import httpx
    from opentelemetry import trace as otel_trace

    from openarmature.graph import GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage

    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    transport = httpx.MockTransport(_handler)
    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model="test-model",
        api_key="test",
        transport=transport,
    )

    # Build a State subclass with the fixture's declared fields.
    from .adapter import build_state_cls

    state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    state_cls = build_state_cls("LlmFixtureState", state_fields)

    # Node body: calls the LLM provider and writes the response into
    # the configured field.
    nodes = cast("dict[str, Any]", case["nodes"])
    entry_name = cast("str", case["entry"])
    calls_llm_spec = cast("dict[str, Any]", nodes[entry_name]["calls_llm"])
    stores_in = cast("str", calls_llm_spec.get("stores_response_in", "msg"))
    messages_spec = cast("list[dict[str, str]]", calls_llm_spec.get("messages", []))
    messages: Sequence[Any] = [
        UserMessage(content=m["content"]) for m in messages_spec if m.get("role") == "user"
    ]

    global_span = cast("dict[str, Any] | None", nodes[entry_name].get("also_emits_via_global_tracer"))

    async def ask_llm_body(_s: Any) -> dict[str, str]:
        if global_span is None:
            response = await provider.complete(messages)
        else:
            # Auto-instrumentation wraps the provider call from inside the node,
            # through whatever the global provider is at that moment.
            tracer = otel_trace.get_tracer(_EXTERNAL_TRACER_SCOPE)
            with tracer.start_as_current_span(cast("str", global_span["span_name"])):
                response = await provider.complete(messages)
        content = response.message.content
        assert isinstance(content, str)
        return {stores_in: content}

    builder = (
        GraphBuilder(state_cls)
        .add_node(entry_name, ask_llm_body)
        .add_edge(entry_name, _resolve_target_for_005(case))
        .set_entry(entry_name)
    )
    return builder.compile(), mock_responses


def _resolve_target_for_005(case: Mapping[str, Any]) -> Any:
    """Fixture 005's edges go to END. Return the END sentinel."""
    from openarmature.graph import END

    edges = cast("list[dict[str, Any]]", case.get("edges") or [])
    if not edges:
        return END
    target = edges[0].get("to")
    return END if target == "END" else target


async def _run_fixture_038(spec: Mapping[str, Any]) -> None:
    """A two-branch parallel-branches fixture where each branch's inner
    ``ask`` node makes an LLM call.

    The OTel observer MUST synthesize a per-branch dispatch span between
    the parallel-branches NODE span and each branch's inner-node spans;
    the attribute surface (``branch_count`` + ``error_policy`` on
    the NODE span, ``branch_name`` + ``parent_node_name`` on each
    dispatch span, ``branch_name`` on inner-branch leaf spans) MUST
    appear; per-branch dispatch spans MUST close before the NODE span
    in branch-declaration order.
    """
    cases = cast("list[dict[str, Any]]", spec["cases"])
    assert len(cases) == 1, f"fixture 038 expects exactly one case; got {len(cases)}"
    case = cases[0]
    case_name = cast("str", case["name"])
    try:
        await _run_fixture_038_case(case)
    except AssertionError as e:
        raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_038_case(case: Mapping[str, Any]) -> None:
    import json

    import httpx
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import END, BranchSpec, GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage

    from .adapter import build_state_cls

    # ---- Build a queue-backed mock LLM transport.  The fixture's
    # per-branch ``ask`` nodes share a single OpenAIProvider keyed off
    # an httpx MockTransport.  Both branches dispatch concurrently and
    # this fixture asserts span topology + §5.7 attributes only (not
    # response-content routing), so a FIFO mock returning any queued
    # response per call is correct.  Build the queue from the
    # fixture-declared ``calls_llm.response`` values; the per-user-msg
    # bookkeeping below is a side effect of parsing the fixture, not
    # used by the handler.
    branches_spec = cast("dict[str, Any]", case["nodes"]["dispatcher"]["parallel_branches"]["branches"])
    branch_response_by_user_msg: dict[str, str] = {}
    for branch_name, branch_spec in branches_spec.items():
        sub_id = cast("str", branch_spec["subgraph"])
        sub = cast("dict[str, Any]", case["subgraphs"][sub_id])
        ask_calls_llm = cast("dict[str, Any]", sub["nodes"]["ask"]["calls_llm"])
        user_msg = "answer the question"
        if "messages" in ask_calls_llm:
            messages = cast("list[dict[str, str]]", ask_calls_llm["messages"])
            user_msg = next((m["content"] for m in messages if m.get("role") == "user"), user_msg)
        branch_response_by_user_msg[user_msg + f"::{branch_name}"] = cast(
            "str", ask_calls_llm.get("response", f"{branch_name} response")
        )

    fallback_responses = list(branch_response_by_user_msg.values())

    def _handler(_request: httpx.Request) -> httpx.Response:
        # Both branches dispatch concurrently; response-to-branch
        # mapping is non-deterministic by design.  The fixture asserts
        # span topology + §5.7 attributes, NOT response-content
        # routing — so a FIFO mock returning ANY of the queued
        # responses is correct.  Don't add response-content assertions
        # without first switching the mock to a content-routed shape.
        if not fallback_responses:
            raise AssertionError("mock_llm queue exhausted")
        next_response = fallback_responses.pop(0)
        body = {
            "id": "test",
            "object": "chat.completion",
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": next_response},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        return httpx.Response(
            200, content=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )

    transport = httpx.MockTransport(_handler)
    provider = OpenAIProvider(
        base_url="http://mock-llm.test", model="test-model", api_key="test", transport=transport
    )

    # ---- Build the inner subgraphs (one per branch).  Each inner
    # subgraph has a single ``ask`` node that calls the mock provider.
    subgraphs: dict[str, Any] = {}
    for sub_id, sub_spec in cast("dict[str, Any]", case["subgraphs"]).items():
        inner_fields = cast("dict[str, dict[str, Any]]", sub_spec["state"]["fields"])
        inner_state_cls = build_state_cls(f"Inner_{sub_id}", inner_fields)
        ask_calls_llm = cast("dict[str, Any]", sub_spec["nodes"]["ask"]["calls_llm"])
        stores_in = cast("str", ask_calls_llm.get("stores_response_in", "msg"))
        messages_in: tuple[Any, ...] = tuple(
            UserMessage(content=m["content"])
            for m in cast("list[dict[str, str]]", ask_calls_llm.get("messages", []))
            if m.get("role") == "user"
        ) or (UserMessage(content="answer the question"),)

        # Need to bind ``stores_in`` and the messages into the closure
        # for each subgraph independently — default-arg binding is the
        # idiomatic late-binding sidestep for loop-scope closures.
        async def _ask_body(
            _s: Any,
            stores: str = stores_in,
            messages: tuple[Any, ...] = messages_in,
        ) -> dict[str, str]:
            response = await provider.complete(list(messages))
            content = response.message.content
            assert isinstance(content, str)
            return {stores: content}

        subgraphs[sub_id] = (
            GraphBuilder(inner_state_cls)
            .add_node("ask", _ask_body)
            .add_edge("ask", END)
            .set_entry("ask")
            .compile()
        )

    # ---- Build the outer graph with the parallel-branches node.
    outer_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    outer_state_cls = build_state_cls("Outer_038", outer_fields)
    error_policy = cast(
        "str", case["nodes"]["dispatcher"]["parallel_branches"].get("error_policy", "fail_fast")
    )
    branches = {
        branch_name: BranchSpec(subgraph=subgraphs[cast("str", branch_spec["subgraph"])])
        for branch_name, branch_spec in branches_spec.items()
    }
    builder = (
        GraphBuilder(outer_state_cls)
        .add_parallel_branches_node("dispatcher", branches=branches, error_policy=error_policy)  # type: ignore[arg-type]
        .add_edge("dispatcher", END)
        .set_entry("dispatcher")
    )
    graph = builder.compile()

    exporter = InMemorySpanExporter()
    observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    graph.attach_observer(observer)
    try:
        await graph.invoke(outer_state_cls())
        await graph.drain()
    finally:
        observer.shutdown()
        await provider.aclose()

    spans = exporter.get_finished_spans()

    # ---- span_tree assertions
    expected_tree = cast("list[dict[str, Any]]", case["expected"]["span_tree"])
    # Find the invocation root.
    inv_root = next(
        (s for s in spans if s.name == "openarmature.invocation" and cast("Any", s.parent) is None), None
    )
    assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
    _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)

    # ---- Invariants
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    dispatch_spans = [
        s
        for s in spans
        if (s.attributes or {}).get("openarmature.parallel_branches.parent_node_name") is not None
    ]
    node_span = next(
        (
            s
            for s in spans
            if s.name == "dispatcher"
            and (s.attributes or {}).get("openarmature.parallel_branches.branch_count") is not None
        ),
        None,
    )
    if invariants.get("same_named_inner_spans_disambiguated_by_dispatch_parent"):
        ask_spans = [s for s in spans if s.name == "ask"]
        assert len(ask_spans) == 2, f"expected 2 inner ask spans; got {len(ask_spans)}"
        dispatch_span_ids = {cast("Any", d.context).span_id for d in dispatch_spans}
        ask_parents = {cast("Any", s.parent).span_id for s in ask_spans if s.parent is not None}
        assert ask_parents.issubset(dispatch_span_ids), (
            "same-named ask spans MUST parent under distinct per-branch dispatch spans"
        )
        assert len(ask_parents) == 2, "each ask span MUST parent under a DIFFERENT dispatch span"
    if invariants.get("dispatch_spans_close_before_node_span"):
        assert node_span is not None
        node_end = node_span.end_time
        for d in dispatch_spans:
            assert d.end_time is not None and node_end is not None and d.end_time <= node_end, (
                f"dispatch span {d.name!r} MUST close before parallel-branches NODE span"
            )
    declaration_order = cast("list[str] | None", invariants.get("dispatch_spans_close_in_declaration_order"))
    if declaration_order is not None:
        dispatch_by_name = {d.name: d for d in dispatch_spans}
        ends = [
            (name, dispatch_by_name[name].end_time) for name in declaration_order if name in dispatch_by_name
        ]
        found = [n for n, _ in ends]
        assert len(ends) == len(declaration_order), (
            f"declaration_order references {declaration_order!r} but only {found} dispatch spans found"
        )
        for (prev_name, prev_end), (name, end) in zip(ends, ends[1:], strict=False):
            assert prev_end is not None and end is not None and prev_end <= end, (
                f"dispatch span {prev_name!r} (end={prev_end}) MUST close before {name!r} (end={end})"
            )


def _attr_equal(actual: Any, expected: Any) -> bool:
    """Compare a span attribute against a fixture's expected value."""
    # OTel stores a sequence attribute as a TUPLE, while YAML parses the
    # fixture's `[...]` into a LIST, and `['stop'] == ('stop',)` is False. A
    # plain `==` therefore rejects every sequence-valued attribute, which read
    # as "the implementation emitted the wrong value" rather than as a harness
    # gap: 149 is the first fixture to assert `gen_ai.response.finish_reasons`
    # through this matcher, so nothing surfaced it before.
    if isinstance(expected, list) and isinstance(actual, tuple):
        return list(cast("tuple[Any, ...]", actual)) == cast("list[Any]", expected)
    # conformance-adapter §5.10: `<uuid>` matches any canonical UUIDv4.
    if expected == "<uuid>":
        return _is_uuidv4(actual)
    return bool(actual == expected)


def _assert_span_tree_matches(
    all_spans: Sequence[Any],
    actual_roots: Sequence[Any],
    expected_nodes: Sequence[Mapping[str, Any]],
    *,
    under: str = "the top level",
) -> None:
    """Recursive structural match: for every expected node, find a
    matching actual span by name + attribute-subset; recurse on its
    children.  Children are matched as a SET (order independent —
    parallel-branches dispatch order isn't span-emission order).
    A declared list, at the top level or as ``children``, must account
    for every span; a node without ``children`` leaves them unchecked.
    The top level sees only ``actual_roots``, so pass every root the
    exporter saw (``_exporter_roots``) or a stray root goes unchecked."""
    actual_by_name: dict[str, list[Any]] = {}
    for root in actual_roots:
        actual_by_name.setdefault(root.name, []).append(root)

    for expected in expected_nodes:
        expected_name = cast("str", expected["name"])
        candidates = actual_by_name.get(expected_name, [])
        expected_attrs = cast("dict[str, Any]", expected.get("attributes") or {})

        def _matches(span: Any, eattrs: dict[str, Any] = expected_attrs) -> bool:
            attrs = dict(span.attributes or {})
            return all(_attr_equal(attrs.get(k), v) for k, v in eattrs.items())

        matching = [c for c in candidates if _matches(c)]
        assert len(matching) >= 1, (
            f"no span found matching expected node name={expected_name!r} attrs={expected_attrs!r}; "
            f"candidates: {[c.name for c in candidates]}"
        )
        # Ambiguous-match guard: when multiple candidates pass the
        # name + attribute-subset filter, fail loudly rather than
        # silently picking the first one.  Future fixtures with
        # multiple same-named siblings at the same tree level MUST
        # provide a disambiguator attribute in the expected node's
        # ``attributes`` block.
        assert len(matching) == 1, (
            f"ambiguous match for expected node name={expected_name!r} "
            f"attrs={expected_attrs!r}: {len(matching)} candidates pass "
            f"the name + attribute-subset filter.  Add a disambiguating "
            f"attribute to the expected node's ``attributes:`` block."
        )
        matched = matching[0]
        actual_by_name[expected_name] = [c for c in candidates if c is not matched]
        expected_status = cast("str | None", expected.get("status"))
        if expected_status is not None:
            actual_status_name = matched.status.status_code.name
            # OTel's StatusCode default is UNSET — observers set OK
            # explicitly on success ends, but the spec's expected
            # ``status: OK`` semantic is "non-error", so accept
            # UNSET as OK.  ERROR vs OK is the load-bearing
            # distinction.
            if expected_status == "OK" and actual_status_name in {"OK", "UNSET"}:
                pass
            else:
                assert actual_status_name == expected_status, (
                    f"{expected_name!r} status: expected {expected_status!r}, got {actual_status_name!r}"
                )
        expected_children = cast("list[dict[str, Any]] | None", expected.get("children"))
        if expected_children is not None:
            matched_span_id = matched.context.span_id
            actual_children = [
                s for s in all_spans if s.parent is not None and s.parent.span_id == matched_span_id
            ]
            _assert_span_tree_matches(
                all_spans, actual_children, expected_children, under=repr(expected_name)
            )
    # A declared list is the complete set: `children: []` asserts a leaf, and a
    # span the tree does not list fails. The suite's harness note is silent on
    # children, so this reading is pending a spec ruling.
    undeclared = sorted(s.name for group in actual_by_name.values() for s in group)
    assert not undeclared, f"spans under {under} that the expected tree does not declare: {undeclared}"


async def _run_fixture_132(spec: Mapping[str, Any]) -> None:
    # Proposal 0084: nested-fan-out span keying (no dropped spans under
    # concurrent nesting) + nested-LLM exact-match (each provider span parents
    # under ITS OWN lineage-disambiguated calling-node span, never a sibling in
    # the other concurrent outer instance sharing the innermost fan_out_index).
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_132_case(case, spec)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_132_case(case: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    import asyncio
    import json

    import httpx
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage

    from .adapter import build_state_cls

    # ---- FIFO mock provider. The four canned responses are identical; this
    # fixture asserts span topology + the lineage-resolved parent, not
    # response-content routing, so FIFO is correct.
    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        body = cast("dict[str, Any]", mock_responses.pop(0)["body"])
        return httpx.Response(
            200, content=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model="test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
    )

    # ---- Innermost leaf subgraph: the `ask` node calls the mock provider.
    subgraphs_spec = cast("dict[str, Any]", spec["subgraphs"])
    leaf_spec = cast("dict[str, Any]", subgraphs_spec["leaf_sg"])
    leaf_state_cls = build_state_cls(
        "Leaf_132", cast("dict[str, dict[str, Any]]", leaf_spec["state"]["fields"])
    )
    ask_calls_llm = cast("dict[str, Any]", leaf_spec["nodes"]["ask"]["calls_llm"])
    stores_in = cast("str", ask_calls_llm.get("stores_response_in", "score"))
    messages_in: tuple[Any, ...] = tuple(
        UserMessage(content=m["content"])
        for m in cast("list[dict[str, str]]", ask_calls_llm.get("messages", []))
        if m.get("role") == "user"
    ) or (UserMessage(content="score it"),)

    # Rendezvous: hold every inner `ask` until all are in flight (all their
    # node spans open) before any calls the provider, so a scalar-only span
    # key would have collided -- and the second outer instance's provider span
    # would mis-parent -- before any parent is resolved. This is what makes the
    # fixture DISCRIMINATE the fix (without it the instances can run serially
    # enough that no collision occurs and even a scalar-keyed observer passes).
    # Times out to a no-op if fewer run concurrently than expected, so it never
    # deadlocks. Counter increments are atomic under asyncio's single thread.
    outer_items0 = cast(
        "list[list[Any]]",
        case["state"]["fields"][case["nodes"]["outer_fan_out"]["fan_out"]["items_field"]].get("default")
        or [],
    )
    total_asks = sum(len(x) for x in outer_items0)
    # Fail loud rather than silently degenerate: total_asks is derived from the
    # outer items' `default`. If a future case sources them via initial_state
    # instead (leaving the default empty), total_asks would be 0, the gate would
    # fire on the first ask, and the rendezvous would become a no-op -- so the
    # fixture could pass vacuously on the very scalar-key bug it exists to catch.
    assert total_asks > 0, (
        "fixture 132 rendezvous gate degenerated (total_asks=0): the outer items "
        "must be supplied via the field `default` so the concurrent interleaving is forced"
    )
    rendezvous = {"n": 0}
    gate = asyncio.Event()

    async def _ask_body(_s: Any) -> dict[str, str]:
        rendezvous["n"] += 1
        if rendezvous["n"] >= total_asks:
            gate.set()
        try:
            async with asyncio.timeout(5):
                await gate.wait()
        except TimeoutError:
            # Best-effort rendezvous: if fewer asks run concurrently than
            # total_asks the gate never fires, so the timeout releases this ask
            # rather than deadlocking. Interleaving is then not forced, but the
            # test still runs (and total_asks > 0 is asserted above, so the gate
            # cannot degenerate silently).
            pass
        response = await provider.complete(list(messages_in))
        content = response.message.content
        assert isinstance(content, str)
        return {stores_in: content}

    leaf_sg = (
        GraphBuilder(leaf_state_cls)
        .add_node("ask", _ask_body)
        .add_edge("ask", END)
        .set_entry("ask")
        .compile()
    )

    # ---- Middle subgraph: the inner fan-out over `leaf_sg`.
    mid_spec = cast("dict[str, Any]", subgraphs_spec["mid"])
    mid_state_cls = build_state_cls("Mid_132", cast("dict[str, dict[str, Any]]", mid_spec["state"]["fields"]))
    inner_fo = cast("dict[str, Any]", mid_spec["nodes"]["inner_fan_out"]["fan_out"])
    mid = (
        GraphBuilder(mid_state_cls)
        .add_fan_out_node(
            "inner_fan_out",
            subgraph=leaf_sg,
            items_field=cast("str", inner_fo["items_field"]),
            item_field=cast("str", inner_fo["item_field"]),
            collect_field=cast("str", inner_fo["collect_field"]),
            target_field=cast("str", inner_fo["target_field"]),
            error_policy=cast("str", inner_fo.get("error_policy", "fail_fast")),
        )
        .add_edge("inner_fan_out", END)
        .set_entry("inner_fan_out")
        .compile()
    )

    # ---- Outer graph: the outer fan-out over `mid`, forced concurrent so the
    # two outer instances' inner subtrees are in flight at once (the condition
    # the chain keying discriminates -- a scalar key would collide/drop).
    outer_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    outer_state_cls = build_state_cls("Outer_132", outer_fields)
    outer_fo = cast("dict[str, Any]", case["nodes"]["outer_fan_out"]["fan_out"])
    outer_default = cast("list[Any]", outer_fields[cast("str", outer_fo["items_field"])].get("default") or [])
    graph = (
        GraphBuilder(outer_state_cls)
        .add_fan_out_node(
            "outer_fan_out",
            subgraph=mid,
            items_field=cast("str", outer_fo["items_field"]),
            item_field=cast("str", outer_fo["item_field"]),
            collect_field=cast("str", outer_fo["collect_field"]),
            target_field=cast("str", outer_fo["target_field"]),
            error_policy=cast("str", outer_fo.get("error_policy", "fail_fast")),
            concurrency=max(len(outer_default), 2),
        )
        .add_edge("outer_fan_out", END)
        .set_entry("outer_fan_out")
        .compile()
    )

    exporter = InMemorySpanExporter()
    observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    graph.attach_observer(observer)
    try:
        await graph.invoke(outer_state_cls())
        await graph.drain()
    finally:
        observer.shutdown()
        await provider.aclose()

    spans = exporter.get_finished_spans()

    # ---- span_tree: the recursive match enforces the nested-LLM exact-match --
    # each llm.complete is matched only among the children of its own already-
    # disambiguated `ask` parent, so a mis-parent to a sibling outer instance
    # fails the tree match.
    expected_tree = cast("list[dict[str, Any]]", case["expected"]["span_tree"])
    inv_root = next(
        (s for s in spans if s.name == "openarmature.invocation" and cast("Any", s.parent) is None), None
    )
    assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
    _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)

    # ---- Invariants (fail loud on any declared-but-unhandled name).
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    ask_spans = [s for s in spans if s.name == "ask"]
    llm_spans = [s for s in spans if s.name == "openarmature.llm.complete"]
    ask_ids = {cast("Any", s.context).span_id for s in ask_spans}

    if invariants.get("no_inner_spans_dropped_under_concurrent_nesting"):
        assert len(ask_spans) == total_asks and len(llm_spans) == total_asks, (
            f"nested inner spans dropped: {len(ask_spans)} ask / {len(llm_spans)} llm.complete "
            f"(want {total_asks}/{total_asks})"
        )
    if (want := invariants.get("inner_node_span_count")) is not None:
        assert len(ask_spans) == want, f"expected {want} ask spans; got {len(ask_spans)}"
    if (want := invariants.get("llm_provider_span_count")) is not None:
        assert len(llm_spans) == want, f"expected {want} llm.complete spans; got {len(llm_spans)}"
    if invariants.get("llm_span_parents_under_own_lineage_calling_node"):
        llm_parents = [cast("Any", s.parent).span_id for s in llm_spans if s.parent is not None]
        assert all(p in ask_ids for p in llm_parents), (
            "each llm.complete MUST parent under its calling ask span"
        )
        assert len(set(llm_parents)) == len(llm_spans), (
            "each llm.complete MUST parent under a DISTINCT ask span (nested exact-match)"
        )
    under = cast("str | None", invariants.get("unique_fan_out_indices_per_node_span_under"))
    fo_range = cast("list[int] | None", invariants.get("fan_out_index_range"))
    if under is not None and fo_range is not None:
        node_spans = [
            s
            for s in spans
            if s.name == under and (s.attributes or {}).get("openarmature.fan_out.item_count") is not None
        ]
        assert node_spans, f"no {under!r} fan-out NODE span found"
        lo, hi = fo_range
        for ns in node_spans:
            ns_id = cast("Any", ns.context).span_id
            child_indices = sorted(
                cast("int", (s.attributes or {}).get("openarmature.node.fan_out_index"))
                for s in spans
                if s.parent is not None
                and s.parent.span_id == ns_id
                and (s.attributes or {}).get("openarmature.node.fan_out_index") is not None
            )
            assert child_indices == list(range(lo, hi + 1)), (
                f"{under!r} instance indices {child_indices} != expected {list(range(lo, hi + 1))}"
            )
    _handled = {
        "no_inner_spans_dropped_under_concurrent_nesting",
        "inner_node_span_count",
        "llm_provider_span_count",
        "llm_span_parents_under_own_lineage_calling_node",
        "unique_fan_out_indices_per_node_span_under",
        "fan_out_index_range",
    }
    unhandled = set(invariants) - _handled
    assert not unhandled, f"fixture 132 declares unhandled invariants: {sorted(unhandled)}"


async def _run_fixture_133(spec: Mapping[str, Any]) -> None:
    # Proposal 0084 (§5.5 Lineage-resolved parent, orphan fallback): a provider
    # call issued from a node WRAPPER (middleware pre-phase) has no open calling-
    # node span, so its provider span falls back to the nearest enclosing wrapper
    # -- the inner fan-out INSTANCE span -- chain-routed to the correct inner
    # instance (never a coincidentally-indexed sibling inner instance, a fan-out
    # NODE span, or the invocation span), as a SIBLING of the later-opened
    # `guard` node span.
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_133_case(case, spec)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_133_case(case: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    import asyncio
    import json

    import httpx
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage

    from .adapter import build_state_cls

    # ---- FIFO mock provider. The two canned responses are identical; this
    # fixture asserts orphan-span parenting, not response-content routing.
    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        body = cast("dict[str, Any]", mock_responses.pop(0)["body"])
        return httpx.Response(
            200, content=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model="test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
    )

    # ---- Innermost leaf subgraph. The `guard` node's BODY returns the `update`
    # dict (marker=1) so the inner fan-out collect_field has a value; a WRAPPER
    # issues exactly one orphan provider.complete and DISCARDS the response,
    # modelling a guardrail / classifier side call.
    #
    # The wrapper is node middleware on `guard`, as conformance-adapter §5.1
    # defines the primitive, so its call carries guard's own lineage. What keeps
    # it off guard's span is the engine's record that it was issued outside the
    # node body: the OTel observer opens node spans synchronously via
    # ``prepare_sync``, so without the barrier guard's span can already be open
    # when the provider event resolves. `leaf_sg` is the single `guard` node, and
    # the `calls_llm_from_wrapper` directive is read from its spec.
    #
    # The phase is the fixture's, not the harness's. This driver used to hardcode
    # POST because the Langfuse observer created the inner instance observation
    # lazily, so a pre-phase orphan resolved to the OUTER instance there. Proposal
    # 0124 removed that: the parent resolves structurally, so the inner instance
    # is materialized on demand and PRE resolves correctly on both backends.
    #
    # Honouring the declared `phase: pre` is what makes the case discriminate.
    # At POST the node body has already run and its `started` event has
    # synthesized the dispatch span, so no ordering is left for section 5.1's
    # barrier to pin: with the barrier in place at POST, disabling the structural
    # synthesis still passes. At PRE it fails, which is the point.
    subgraphs_spec = cast("dict[str, Any]", spec["subgraphs"])
    leaf_spec = cast("dict[str, Any]", subgraphs_spec["leaf_sg"])
    leaf_state_cls = build_state_cls(
        "Leaf_133", cast("dict[str, dict[str, Any]]", leaf_spec["state"]["fields"])
    )
    guard_spec = cast("dict[str, Any]", leaf_spec["nodes"]["guard"])
    update_map = dict(cast("dict[str, Any]", guard_spec["update"]))
    wrapper_spec = cast("dict[str, Any]", guard_spec["calls_llm_from_wrapper"])
    phase = cast("str", wrapper_spec.get("phase", "pre"))
    awaits_delivery = bool(wrapper_spec.get("await_event_delivery", False))
    # Filled once the graph is compiled, below; the wrapper closure is built first.
    barrier: dict[str, Any] = {}
    # One entry per barrier attempt: None for held, a reason string otherwise.
    barrier_log: list[str | None] = []
    messages_in: tuple[Any, ...] = tuple(
        UserMessage(content=m["content"])
        for m in cast("list[dict[str, str]]", wrapper_spec.get("messages", []))
        if m.get("role") == "user"
    ) or (UserMessage(content="guardrail check"),)

    # Rendezvous: hold every wrapper provider call until all are in flight before
    # any fires, so the two orphan provider spans are emitted while both inner
    # instance subtrees -- whose instance spans share the innermost scalar
    # fan_out_index 0 -- are in flight at once. A scalar-only parent key would
    # then collide and mis-parent outer-1's orphan under outer-0's inner instance;
    # the chain key routes each to its own. This is what makes the fixture
    # DISCRIMINATE the fix. Times out to a no-op if fewer run concurrently than
    # expected, so it never deadlocks. total_asks derives from the outer items'
    # default (2 here: outer_seeds [[0], [0]]).
    outer_items0 = cast(
        "list[list[Any]]",
        case["state"]["fields"][case["nodes"]["outer_fan_out"]["fan_out"]["items_field"]].get("default")
        or [],
    )
    total_asks = sum(len(x) for x in outer_items0)
    assert total_asks > 0, (
        "fixture 133 rendezvous gate degenerated (total_asks=0): the outer items "
        "must be supplied via the field `default` so the concurrent interleaving is forced"
    )
    rendezvous = {"n": 0}
    gate = asyncio.Event()

    async def _fire_orphan_call() -> None:
        rendezvous["n"] += 1
        if rendezvous["n"] >= total_asks:
            gate.set()
        try:
            async with asyncio.timeout(5):
                await gate.wait()
        except TimeoutError:
            # Best-effort rendezvous: release rather than deadlock if fewer run
            # concurrently than total_asks (asserted > 0 above, so the gate cannot
            # degenerate silently on the very bug this fixture exists to catch).
            pass
        # Wrapper-issued side call: fire exactly one completion and DISCARD it
        # (never written to state), modelling a guardrail / classifier check.
        await provider.complete(list(messages_in))
        await _await_delivery()

    async def _await_delivery() -> None:
        # Section 5.1: delivery through THIS call's provider event completes
        # before the wrapper proceeds past the call site. The event is dispatched
        # before `complete()` returns, so the snapshot `drain_events_for` takes
        # at entry already contains it.
        #
        # Outcomes are RECORDED, not asserted here. This runs inside middleware,
        # and a fan-out declared `error_policy: collect` turns a raise into a
        # dropped error record rather than a failure, so an assertion at this
        # point cannot fail the case. `_assert_barrier_held` runs it after the
        # invocation instead.
        if not awaits_delivery:
            return
        if not barrier:
            barrier_log.append("no barrier wired")
            return
        # `drain_events_for` returns a clean, non-timed-out summary for an
        # invocation_id no active worker matches, which is byte-identical to a
        # satisfied barrier. Without this the whole thing degrades to a no-op the
        # moment the id stops matching, and every fixture still passes.
        if current_invocation_id() != barrier["invocation_id"]:
            barrier_log.append(
                f"barrier bound to {barrier['invocation_id']!r} but the live invocation is "
                f"{current_invocation_id()!r}, so the drain resolved no worker"
            )
            return
        summary = await barrier["graph"].drain_events_for(barrier["invocation_id"])
        if summary.timeout_reached:
            barrier_log.append(f"timed out, {summary.undelivered_count} events undelivered")
        else:
            barrier_log.append(None)

    def _assert_barrier_held() -> None:
        # Section 5.1: an adapter that cannot provide the barrier MUST fail the
        # case rather than run it without one.
        if not awaits_delivery:
            return
        assert barrier_log, (
            "`await_event_delivery` is set but the barrier never ran, so the case "
            "executed with pre-0124 behaviour while still counting as coverage"
        )
        problems = [p for p in barrier_log if p is not None]
        assert not problems, f"`await_event_delivery` barrier did not hold: {problems}"

    async def _guard_body(_s: Any) -> Mapping[str, Any]:
        return dict(update_map)

    async def _wrapper_mw(state: Any, next_call: Any) -> Mapping[str, Any]:
        # Node middleware on `guard`. The phase comes from the fixture: at `pre`
        # the call precedes guard's span, at `post` it follows it, and either way
        # the orphan provider span falls back to the nearest enclosing wrapper,
        # the inner fan-out INSTANCE span.
        #
        # Section 5.1's barrier only bites at `pre`: at `post` the node body has
        # already run and its `started` event has synthesized the dispatch span,
        # so no ordering is left for the barrier to pin.
        if phase == "pre":
            await _fire_orphan_call()
            return await next_call(state)
        result = await next_call(state)
        await _fire_orphan_call()
        return result

    leaf_sg = (
        GraphBuilder(leaf_state_cls)
        .add_node("guard", _guard_body, middleware=[_wrapper_mw])
        .add_edge("guard", END)
        .set_entry("guard")
        .compile()
    )

    # ---- Middle subgraph: the inner fan-out over `leaf_sg`.
    mid_spec = cast("dict[str, Any]", subgraphs_spec["mid"])
    mid_state_cls = build_state_cls("Mid_133", cast("dict[str, dict[str, Any]]", mid_spec["state"]["fields"]))
    inner_fo = cast("dict[str, Any]", mid_spec["nodes"]["inner_fan_out"]["fan_out"])
    mid = (
        GraphBuilder(mid_state_cls)
        .add_fan_out_node(
            "inner_fan_out",
            subgraph=leaf_sg,
            items_field=cast("str", inner_fo["items_field"]),
            item_field=cast("str", inner_fo["item_field"]),
            collect_field=cast("str", inner_fo["collect_field"]),
            target_field=cast("str", inner_fo["target_field"]),
            error_policy=cast("str", inner_fo.get("error_policy", "fail_fast")),
        )
        .add_edge("inner_fan_out", END)
        .set_entry("inner_fan_out")
        .compile()
    )

    # ---- Outer graph: the outer fan-out over `mid`, forced concurrent so the
    # two outer instances' inner subtrees are in flight at once (the condition
    # the chain keying discriminates -- a scalar key would collide/mis-parent).
    outer_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    outer_state_cls = build_state_cls("Outer_133", outer_fields)
    outer_fo = cast("dict[str, Any]", case["nodes"]["outer_fan_out"]["fan_out"])
    outer_default = cast("list[Any]", outer_fields[cast("str", outer_fo["items_field"])].get("default") or [])
    graph = (
        GraphBuilder(outer_state_cls)
        .add_fan_out_node(
            "outer_fan_out",
            subgraph=mid,
            items_field=cast("str", outer_fo["items_field"]),
            item_field=cast("str", outer_fo["item_field"]),
            collect_field=cast("str", outer_fo["collect_field"]),
            target_field=cast("str", outer_fo["target_field"]),
            error_policy=cast("str", outer_fo.get("error_policy", "fail_fast")),
            concurrency=max(len(outer_default), 2),
        )
        .add_edge("outer_fan_out", END)
        .set_entry("outer_fan_out")
        .compile()
    )

    exporter = InMemorySpanExporter()
    observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    graph.attach_observer(observer)
    invocation_id = str(uuid.uuid4())
    barrier.update(graph=graph, invocation_id=invocation_id)
    try:
        await graph.invoke(outer_state_cls(), invocation_id=invocation_id)
        await graph.drain()
        _assert_barrier_held()
    finally:
        observer.shutdown()
        await provider.aclose()

    spans = exporter.get_finished_spans()

    # ---- span_tree: the recursive match enforces that each orphan llm.complete
    # is a child of ITS OWN inner fan-out instance span (chain-disambiguated),
    # a sibling of that instance's `guard` node span.
    expected_tree = cast("list[dict[str, Any]]", case["expected"]["span_tree"])
    inv_root = next(
        (s for s in spans if s.name == "openarmature.invocation" and cast("Any", s.parent) is None), None
    )
    assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
    _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)

    # ---- Invariants (fail loud on any declared-but-unhandled name).
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})

    def _attr(s: Any, key: str) -> Any:
        attrs = cast("dict[str, Any]", s.attributes or {})
        return attrs.get(key)

    llm_spans = [s for s in spans if s.name == "openarmature.llm.complete"]
    guard_spans = [s for s in spans if s.name == "guard"]
    guard_ids = {cast("Any", s.context).span_id for s in guard_spans}
    guard_parent_ids = {cast("Any", s.parent).span_id for s in guard_spans if s.parent is not None}
    # Inner fan-out INSTANCE span: carries the scalar fan_out_index AND names its
    # parent fan-out node `inner_fan_out` (distinguishing it from the inner
    # fan-out NODE span, which carries item_count, and from an outer instance).
    inner_instance_ids = {
        cast("Any", s.context).span_id
        for s in spans
        if s.name == "inner_fan_out"
        and _attr(s, "openarmature.node.fan_out_index") is not None
        and _attr(s, "openarmature.fan_out.parent_node_name") == "inner_fan_out"
    }
    fan_out_node_ids = {
        cast("Any", s.context).span_id
        for s in spans
        if _attr(s, "openarmature.fan_out.item_count") is not None
    }
    invocation_ids = {cast("Any", s.context).span_id for s in spans if s.name == "openarmature.invocation"}
    llm_parents = [cast("Any", s.parent).span_id for s in llm_spans if s.parent is not None]

    if invariants.get("orphan_llm_span_parents_under_inner_fan_out_instance"):
        assert llm_parents and all(p in inner_instance_ids for p in llm_parents), (
            "each orphan llm.complete MUST parent under an inner fan-out INSTANCE span"
        )
        assert all(p not in guard_ids for p in llm_parents), (
            "orphan llm.complete MUST NOT parent under the guard node span"
        )
    if invariants.get("orphan_llm_span_not_under_coincidentally_indexed_sibling"):
        assert len(set(llm_parents)) == len(llm_spans), (
            "each orphan llm.complete MUST parent under a DISTINCT inner instance span "
            "(chain-routed, not the coincidentally-indexed sibling sharing fan_out_index)"
        )
    if invariants.get("orphan_llm_span_not_under_fan_out_node_or_invocation"):
        assert all(p not in fan_out_node_ids for p in llm_parents), (
            "orphan llm.complete MUST NOT parent under a fan-out NODE span"
        )
        assert all(p not in invocation_ids for p in llm_parents), (
            "orphan llm.complete MUST NOT parent under the invocation span"
        )
    if invariants.get("orphan_llm_span_sibling_of_calling_node_span"):
        assert all(p in guard_parent_ids for p in llm_parents), (
            "each orphan llm.complete MUST be a SIBLING of its guard node span (share its parent)"
        )
        assert all(p not in guard_ids for p in llm_parents), (
            "orphan llm.complete parent MUST NOT be the guard span itself"
        )
    if (want := invariants.get("llm_provider_span_count")) is not None:
        assert len(llm_spans) == want, f"expected {want} llm.complete spans; got {len(llm_spans)}"

    _handled = {
        "orphan_llm_span_parents_under_inner_fan_out_instance",
        "orphan_llm_span_not_under_coincidentally_indexed_sibling",
        "orphan_llm_span_not_under_fan_out_node_or_invocation",
        "orphan_llm_span_sibling_of_calling_node_span",
        "llm_provider_span_count",
    }
    unhandled = set(invariants) - _handled
    assert not unhandled, f"fixture 133 declares unhandled invariants: {sorted(unhandled)}"


async def _run_fixture_110(spec: Mapping[str, Any]) -> None:
    # Proposal 0075 callable-branch span shape (observability §5.7): an
    # inline-callable parallel branch renders as ONE per-branch dispatch span
    # keyed by openarmature.node.branch_name with NO inner-node spans; a
    # when-skipped branch emits no span. Bundled OTel observer (default config),
    # as for fixtures 038 / 082.
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_110_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_110_case(case: Mapping[str, Any]) -> None:
    observer, exporter = _build_observer()
    final = await _run_graph(case, observer)
    observer.shutdown()

    # ---- final_state: the dispatched callable branches applied their
    # updates; the when-skipped branch contributed nothing.
    expected_final = cast("dict[str, Any]", case["expected"].get("final_state") or {})
    for field_name, expected_value in expected_final.items():
        actual = getattr(final, field_name)
        assert actual == expected_value, f"final_state.{field_name}: {actual!r} != {expected_value!r}"

    spans = exporter.get_finished_spans()
    expected_tree = cast("list[dict[str, Any]]", case["expected"]["span_tree"])
    inv_root = next((s for s in spans if s.name == "openarmature.invocation" and s.parent is None), None)
    assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
    _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)

    # ---- when-skipped branches emit NO span. The span_tree match is
    # subset-based, so assert the skip explicitly: any declared branch absent
    # from the (dispatched) span_tree must have produced no span.
    def _names(nodes: list[dict[str, Any]]) -> set[str]:
        out: set[str] = set()
        for n in nodes:
            out.add(cast("str", n["name"]))
            out |= _names(cast("list[dict[str, Any]]", n.get("children") or []))
        return out

    dispatched = _names(expected_tree)
    nodes = cast("dict[str, Any]", case["nodes"])
    pb_node = next((ns for ns in nodes.values() if "parallel_branches" in ns), None)
    if pb_node is not None:
        declared = set(cast("dict[str, Any]", pb_node["parallel_branches"]["branches"]).keys())
        for branch in declared - dispatched:
            assert [s for s in spans if s.name == branch] == [], (
                f"when-skipped branch {branch!r} MUST emit no span"
            )


async def _run_fixture_008(spec: Mapping[str, Any]) -> None:
    """Two sub-cases: detached subgraph (one Link, two traces, shared
    correlation_id) and detached fan-out (one trace per instance,
    each with a Link from the fan-out node span)."""
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_008_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_detached_case_graph(
    case: Mapping[str, Any], *, expect_raise: bool = False
) -> Sequence[ReadableSpan]:
    """Build + invoke a detached-mode fixture case; return the finished
    spans. Shared by fixture 008 (detached trace mode) and fixture 058
    case 2 (attribution on the detached invocation span).

    ``expect_raise`` swallows the ``invoke()`` exception for the
    error-status case (the detached subgraph raises and propagates); the
    spans are captured regardless.
    """
    # The fixture configures detached subgraphs by the SUBGRAPH'S IDENTITY
    # NAME (the key in ``subgraphs:``), but the OTel observer keys on the
    # WRAPPER NODE'S NAME in the parent graph (graph-engine §6 namespace
    # convention; see the fixture 029 spec note). Translate by looking up
    # the wrapper node that references each detached subgraph identity.
    detached_subgraph_identities = set(cast("list[str]", case.get("detached_subgraphs") or []))
    nodes = cast("dict[str, Any]", case.get("nodes") or {})
    wrapper_names_for_detached: set[str] = set()
    for wrapper_name, node_spec in nodes.items():
        sub_id = cast("dict[str, Any]", node_spec).get("subgraph")
        if isinstance(sub_id, str) and sub_id in detached_subgraph_identities:
            wrapper_names_for_detached.add(wrapper_name)
    detached_subgraphs = frozenset(wrapper_names_for_detached)
    detached_fan_outs = frozenset(cast("list[str]", case.get("detached_fan_outs") or []))

    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    observer = OTelObserver(
        span_processor=SimpleSpanProcessor(exporter),
        detached_subgraphs=detached_subgraphs,
        detached_fan_outs=detached_fan_outs,
    )

    # Patch test-seam directives the adapter doesn't translate
    # (``update_pure_from_state`` etc.) with a benign no-op; these
    # assertions only inspect span structure, not computed values.
    _patch_unsupported_directives(case)

    subgraphs = _compile_subgraphs(case)
    trace_log: list[str] = []
    built = build_graph(case, subgraphs=subgraphs, trace=trace_log)
    compiled = built.builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(case.get("initial_state", {}))
    try:
        await compiled.invoke(initial_state)
    except Exception:
        if not expect_raise:
            raise
    await compiled.drain()
    observer.shutdown()
    return exporter.get_finished_spans()


def _invocation_id_of(span: Any) -> Any:
    """The ``openarmature.invocation_id`` attribute off a span (or None)."""
    return dict(span.attributes or {}).get("openarmature.invocation_id")


def _has_exception_event(span: Any) -> bool:
    """Whether the span recorded an OTel exception event."""
    events = cast("list[Any]", span.events or [])
    return any(getattr(e, "name", None) == "exception" for e in events)


def _assert_detached_raise_both_spans(
    spans: Sequence[ReadableSpan],
    *,
    parent_span_name: str,
    expected_link_count: int,
) -> None:
    # Proposal 0061 §4.2: a raising detached unit surfaces ERROR on BOTH the
    # parent's dispatch span (the one carrying the Link, named
    # ``parent_span_name``) and the per-unit detached invocation span (its own
    # trace) -- distinct traces, shared invocation_id, each with the §4 category
    # + an OTel exception event. The parent's own openarmature.invocation span
    # also inherits ERROR (§4.4): the fixtures' expected span_trees show the
    # parent invocation ERROR.
    parent_dispatch = next((s for s in spans if s.name == parent_span_name and s.links), None)
    assert parent_dispatch is not None, f"expected a parent {parent_span_name!r} span carrying a Link"
    assert parent_dispatch.status.status_code.name == "ERROR", (
        f"parent {parent_span_name!r} span MUST carry ERROR for a raising detached unit"
    )
    assert _has_exception_event(parent_dispatch), (
        f"parent {parent_span_name!r} span MUST record the exception"
    )
    assert dict(parent_dispatch.attributes or {}).get("openarmature.error.category") == "node_exception"
    assert len(parent_dispatch.links) == expected_link_count, (
        f"parent {parent_span_name!r} span MUST carry exactly {expected_link_count} Link(s); "
        f"got {len(parent_dispatch.links)}"
    )
    parent_trace_id = cast("Any", parent_dispatch.context).trace_id
    detached_trace_id = parent_dispatch.links[0].context.trace_id
    assert detached_trace_id != parent_trace_id, "detached + parent traces MUST be distinct"
    inv_spans = [s for s in spans if s.name == "openarmature.invocation"]
    detached_inv = next((s for s in inv_spans if cast("Any", s.context).trace_id == detached_trace_id), None)
    parent_inv = next((s for s in inv_spans if cast("Any", s.context).trace_id == parent_trace_id), None)
    assert detached_inv is not None, "detached trace MUST root in an openarmature.invocation span"
    assert parent_inv is not None
    assert parent_inv.status.status_code.name == "ERROR", (
        "parent openarmature.invocation span MUST inherit ERROR for a raising detached unit (§4.4)"
    )
    assert detached_inv.status.status_code.name == "ERROR", (
        "detached invocation span MUST carry the detached unit's ERROR status (§4.2)"
    )
    assert _has_exception_event(detached_inv), "detached invocation span MUST record the exception"
    assert dict(detached_inv.attributes or {}).get("openarmature.error.category") == "node_exception"
    parent_iid = _invocation_id_of(parent_inv)
    assert parent_iid is not None and _invocation_id_of(detached_inv) == parent_iid, (
        "detached invocation span MUST share the parent's invocation_id"
    )


async def _run_fixture_008_case(case: Mapping[str, Any]) -> None:
    case_name = case["name"]
    expect_raise = case_name in (
        "detached_subgraph_raises_error_status_on_both_spans",
        "detached_fan_out_instance_raises_error_status_on_both_spans",
    )
    spans = await _run_detached_case_graph(case, expect_raise=expect_raise)

    if case_name == "detached_subgraph_two_traces_one_link":
        # Group by trace_id. Span context is non-None for any span
        # the SDK actually exported, so the cast keeps pyright quiet
        # on the `.trace_id` access.
        by_trace: dict[int, list[Any]] = {}
        for s in spans:
            ctx = cast("Any", s.context)
            by_trace.setdefault(ctx.trace_id, []).append(s)
        assert len(by_trace) == 2, (
            f"expected 2 distinct traces (parent + detached subgraph); "
            f"got {len(by_trace)}: {[s.name for s in spans]}"
        )
        # Cross-trace correlation_id consistency (§3).
        cids = _all_correlation_ids(spans)
        assert len(cids) == 1, f"correlation_id MUST flow unchanged across detached boundary; got {cids}"
        # Find the parent dispatch span (it's the one with a Link).
        dispatch_spans = [s for s in spans if s.name == "dispatch"]
        # Two "dispatch" spans: one in parent trace (with Link), one in
        # detached trace (under the detached invocation span). Pick the
        # one with links.
        parent_dispatch = next((s for s in dispatch_spans if s.links), None)
        assert parent_dispatch is not None, "expected a 'dispatch' span carrying a Link to the detached trace"
        assert len(parent_dispatch.links) == 1, (
            f"dispatch span MUST carry exactly one Link; got {len(parent_dispatch.links)}"
        )
        link_target_trace_id = parent_dispatch.links[0].context.trace_id
        # The link's trace_id matches the detached trace's actual trace_id.
        parent_trace_id = cast("Any", parent_dispatch.context).trace_id
        detached_dispatch = next(
            (s for s in dispatch_spans if not s.links and cast("Any", s.context).trace_id != parent_trace_id),
            None,
        )
        assert detached_dispatch is not None
        detached_trace_id = cast("Any", detached_dispatch.context).trace_id
        assert link_target_trace_id == detached_trace_id, (
            f"Link target trace_id MUST match the detached trace's trace_id; "
            f"got link={link_target_trace_id!r}, detached={detached_trace_id!r}"
        )
        # Proposal 0061: the detached trace roots in its OWN
        # openarmature.invocation span sharing the parent's invocation_id
        # (invariant detached_invocation_id_equals_parent).
        inv_spans = [s for s in spans if s.name == "openarmature.invocation"]
        assert len(inv_spans) == 2, f"expected parent + detached invocation spans; got {len(inv_spans)}"
        parent_inv = next((s for s in inv_spans if cast("Any", s.context).trace_id == parent_trace_id), None)
        detached_inv = next(
            (s for s in inv_spans if cast("Any", s.context).trace_id == detached_trace_id), None
        )
        assert detached_inv is not None, "detached trace MUST root in an openarmature.invocation span"
        assert parent_inv is not None
        parent_iid = _invocation_id_of(parent_inv)
        assert parent_iid is not None and _invocation_id_of(detached_inv) == parent_iid, (
            "detached invocation span MUST share the parent's invocation_id (§4.3)"
        )
        return

    if case_name == "detached_fan_out_one_trace_per_instance":
        # Group by trace_id.
        by_trace = {}
        for s in spans:
            ctx = cast("Any", s.context)
            by_trace.setdefault(ctx.trace_id, []).append(s)
        # 4 traces total: 1 parent + 3 instance traces.
        assert len(by_trace) == 4, f"expected 4 traces (parent + 3 instances); got {len(by_trace)}"
        # All 4 share the same correlation_id.
        cids = _all_correlation_ids(spans)
        assert len(cids) == 1, (
            f"correlation_id MUST be uniform across parent + detached instance traces; got {cids}"
        )
        # Find the fan-out node span — it's in the parent trace and
        # carries 3 Links.
        fan_out_node_spans = [s for s in spans if s.name == "per_document_scoring"]
        # Three of these are inside detached instance roots; one is in
        # the parent trace and is the one with Links.
        parent_fan_out = next((s for s in fan_out_node_spans if s.links), None)
        assert parent_fan_out is not None, "expected a fan-out span with Links in parent trace"
        assert len(parent_fan_out.links) == 3, (
            f"fan-out span MUST carry one Link per instance (3); got {len(parent_fan_out.links)}"
        )
        # Proposal 0061: each instance trace roots in its OWN
        # openarmature.invocation span sharing the parent's invocation_id.
        parent_trace_id = cast("Any", parent_fan_out.context).trace_id
        inv_spans = [s for s in spans if s.name == "openarmature.invocation"]
        assert len(inv_spans) == 4, f"expected parent + 3 instance invocation spans; got {len(inv_spans)}"
        parent_inv = next((s for s in inv_spans if cast("Any", s.context).trace_id == parent_trace_id), None)
        assert parent_inv is not None
        parent_iid = _invocation_id_of(parent_inv)
        instance_invs = [s for s in inv_spans if cast("Any", s.context).trace_id != parent_trace_id]
        assert len(instance_invs) == 3, (
            f"expected 3 detached instance invocation spans; got {len(instance_invs)}"
        )
        for inv in instance_invs:
            assert parent_iid is not None and _invocation_id_of(inv) == parent_iid, (
                "each detached instance invocation span MUST share the parent's invocation_id"
            )
        # The expected tree describes the parent trace alone, so the instance
        # traces' roots must not count as stray roots.
        parent_spans = [s for s in spans if cast("Any", s.context).trace_id == parent_trace_id]
        _assert_span_tree_matches(
            parent_spans,
            _exporter_roots(parent_spans),
            cast("list[dict[str, Any]]", cast("Mapping[str, Any]", case["expected"])["span_tree"]),
        )
        return

    if case_name == "detached_subgraph_raises_error_status_on_both_spans":
        # The parent's subgraph-dispatch span (named "dispatch") carries the
        # single Link to the one detached subgraph trace.
        _assert_detached_raise_both_spans(spans, parent_span_name="dispatch", expected_link_count=1)
        return

    if case_name == "detached_fan_out_instance_raises_error_status_on_both_spans":
        # Fan-out-instance variant: the parent's fan-out node span
        # ("per_document_scoring") carries the Link. The single-element fan-out
        # (items [1]) means exactly one instance runs and raises -> one Link.
        _assert_detached_raise_both_spans(
            spans, parent_span_name="per_document_scoring", expected_link_count=1
        )
        return

    raise AssertionError(f"unknown sub-case {case_name!r}")


def _assert_attribution_on_invocation_only(spans: Any) -> None:
    """Assert every openarmature.invocation span carries non-empty
    implementation.name (the canonical python value) and
    implementation.version, and that no inner span carries either."""
    # Proposal 0052 §5.1: the attribution attributes are invocation-span-
    # only (not §5.6 cross-cutting), so inner spans MUST NOT carry them.
    inv_spans = [s for s in spans if s.name == "openarmature.invocation"]
    assert inv_spans, "expected at least one openarmature.invocation span"
    for inv in inv_spans:
        iattrs = dict(inv.attributes or {})
        name = iattrs.get("openarmature.implementation.name")
        version = iattrs.get("openarmature.implementation.version")
        assert name == "openarmature-python", (
            f"implementation.name MUST equal the canonical python value; got {name!r}"
        )
        assert isinstance(version, str) and len(version) > 0, (
            "implementation.version MUST be a non-empty string"
        )
    for s in spans:
        if s.name == "openarmature.invocation":
            continue
        sattrs = dict(s.attributes or {})
        assert "openarmature.implementation.name" not in sattrs, (
            f"inner span {s.name!r} MUST NOT carry implementation.name"
        )
        assert "openarmature.implementation.version" not in sattrs, (
            f"inner span {s.name!r} MUST NOT carry implementation.version"
        )


async def _run_fixture_058(spec: Mapping[str, Any]) -> None:
    """Implementation-attribution attributes. Case 1: present on the
    invocation span, absent on inner spans. Case 2: the attribution
    lands on the detached trace's OWN openarmature.invocation span, with
    the subgraph-wrapper span nested under it."""
    # Case 1 covers proposal 0052 (§5.1 attribution); case 2 additionally
    # depends on proposal 0061 (the detached trace gains its own
    # invocation-span root for the attributes to land on).
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_058_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_058_case(case: Mapping[str, Any]) -> None:
    case_name = case["name"]
    if case_name == "implementation_attribution_attributes_present_on_invocation_span":
        observer, exporter = _build_observer()
        await _run_graph(case, observer)
        observer.shutdown()
        _assert_attribution_on_invocation_only(exporter.get_finished_spans())
        return

    if case_name == "detached_subgraph_attribution_propagates_to_child_trace_invocation_span":
        spans = await _run_detached_case_graph(case)
        # Two invocation spans (parent + detached); §5.1 attribution on
        # both, absent on every inner span across both traces.
        inv_spans = [s for s in spans if s.name == "openarmature.invocation"]
        assert len(inv_spans) == 2, f"expected parent + detached invocation spans; got {len(inv_spans)}"
        _assert_attribution_on_invocation_only(spans)
        # Proposal 0061: the detached subgraph-wrapper span nests BETWEEN
        # the detached invocation span and the inner node (058 case 2
        # added the previously-missing wrapper layer).
        wrapper = next(
            (s for s in spans if dict(s.attributes or {}).get("openarmature.subgraph.detached") is True),
            None,
        )
        assert wrapper is not None, "expected a detached subgraph-wrapper span"
        detached_trace_id = cast("Any", wrapper.context).trace_id
        detached_inv = next(
            (s for s in inv_spans if cast("Any", s.context).trace_id == detached_trace_id), None
        )
        assert detached_inv is not None, "detached trace MUST root in an openarmature.invocation span"
        assert (
            wrapper.parent is not None and wrapper.parent.span_id == cast("Any", detached_inv.context).span_id
        ), "detached subgraph-wrapper span MUST nest under the detached invocation span"
        inner = [
            s
            for s in spans
            if s.parent is not None and s.parent.span_id == cast("Any", wrapper.context).span_id
        ]
        assert inner, "the inner node MUST nest under the subgraph-wrapper span (no skipped layer)"
        return

    raise AssertionError(f"unknown sub-case {case_name!r}")


def _patch_unsupported_directives(spec: Mapping[str, Any]) -> None:
    """Replace test-seam directives the conformance adapter doesn't
    yet translate (``update_pure_from_state`` etc.) with a benign
    ``update_pure: {}`` no-op. The observability fixtures only
    assert span structure (parent-child, Links, trace_ids,
    correlation_id), not state values, so the swap is safe."""

    def patch_nodes(graph_block: Mapping[str, Any] | None) -> None:
        if not graph_block:
            return
        nodes = cast("dict[str, Any]", graph_block.get("nodes") or {})
        for node_spec_any in nodes.values():
            if not isinstance(node_spec_any, dict):
                continue
            node_spec = cast("dict[str, Any]", node_spec_any)
            for unsupported in (
                "update_pure_from_state",
                "calls_llm",
            ):
                if unsupported in node_spec:
                    node_spec.pop(unsupported)
                    node_spec.setdefault("update_pure", {})

    patch_nodes(spec)
    if "subgraph" in spec:
        patch_nodes(cast("Mapping[str, Any]", spec["subgraph"]))
    for sub in cast("dict[str, Any]", spec.get("subgraphs") or {}).values():
        patch_nodes(cast("Mapping[str, Any]", sub))


def _compile_subgraphs(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Build any subgraphs declared by the fixture and return a
    name→compiled-graph registry the adapter consumes."""
    subgraph_specs: dict[str, Any] = {}
    if "subgraph" in spec:
        single = cast("Mapping[str, Any]", spec["subgraph"])
        name = single.get("name") or "subgraph"
        subgraph_specs[name] = single
    if "subgraphs" in spec:
        for k, v in cast("dict[str, Any]", spec["subgraphs"]).items():
            subgraph_specs[k] = v
    compiled_subgraphs: dict[str, Any] = {}
    for name, sub_spec in subgraph_specs.items():
        sub_built = build_graph(sub_spec, trace=[])
        compiled_subgraphs[name] = sub_built.builder.compile()
    return compiled_subgraphs


# ---------------------------------------------------------------------------
# Fixture 031 — span/log assertions deferred
#
# Lives in this file (not test_checkpoint.py) because the assertions
# verify OTel span attributes across the original + resumed runs of
# the same checkpoint fixture. The checkpoint harness already covers the
# record-level half (correlation_id preserved, invocation_id changes);
# this picks up the cross-run span-attribute half.
# ---------------------------------------------------------------------------


_PIPELINE_CONFORMANCE_DIR = (
    Path(__file__).resolve().parents[2] / "openarmature-spec" / "spec" / "pipeline-utilities" / "conformance"
)


async def test_phase5_fixture_031_span_assertions() -> None:
    """Every span across BOTH the original and resumed runs MUST carry
    the same ``openarmature.correlation_id``; ``invocation_id`` differs
    across the two runs (each is its own invocation in the
    observability sense)."""
    fixture_path = _PIPELINE_CONFORMANCE_DIR / "031-checkpoint-correlation-id-preserved-across-resume.yaml"
    spec = _load(fixture_path)
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_031_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_031_case(case: Mapping[str, Any]) -> None:
    from openarmature.checkpoint import CheckpointRecord, InMemoryCheckpointer
    from openarmature.checkpoint.protocol import Checkpointer
    from openarmature.graph import RuntimeGraphError

    class _CapturingCheckpointer:
        """Mirrors the local capture pattern in test_checkpoint.py
        but inlined here so the observability test doesn't depend on
        that file's internal helpers."""

        def __init__(self) -> None:
            self._inner = InMemoryCheckpointer()
            self.saves: list[CheckpointRecord] = []

        async def save(self, invocation_id: str, record: CheckpointRecord) -> None:
            self.saves.append(record)
            await self._inner.save(invocation_id, record)

        async def load(self, invocation_id: str) -> CheckpointRecord | None:
            return await self._inner.load(invocation_id)

        async def list(self, filter: Any = None) -> Any:
            return await self._inner.list(filter)

        async def delete(self, invocation_id: str) -> None:
            await self._inner.delete(invocation_id)

    capturing = _CapturingCheckpointer()
    observer, exporter = _build_observer()

    trace: list[str] = []
    built = build_graph(case, trace=trace)
    builder = built.builder
    builder.with_checkpointer(cast("Checkpointer", capturing))
    compiled = builder.compile()
    compiled.attach_observer(observer)
    initial_state = built.initial_state(case.get("initial_state", {}))

    # First run — expected to abort.
    expected_error = cast("Mapping[str, Any]", case["first_run_expected_error"])
    caller_cid = case.get("caller_correlation_id")
    with pytest.raises(RuntimeGraphError) as excinfo:
        await compiled.invoke(initial_state, correlation_id=caller_cid)
    assert raised_error_category(excinfo.value) == expected_error["category"]
    await compiled.drain()

    # Capture first run's invocation_id from the latest save.
    assert capturing.saves, "expected at least one save before the abort"
    first_invocation_id = capturing.saves[-1].invocation_id
    first_correlation_id = capturing.saves[-1].correlation_id
    if caller_cid is not None:
        assert first_correlation_id == caller_cid, (
            f"first run MUST preserve caller-supplied correlation_id; "
            f"got {first_correlation_id!r}, expected {caller_cid!r}"
        )
    else:
        # Auto-generated → UUIDv4 form.
        assert _is_uuidv4(first_correlation_id), (
            f"auto-generated correlation_id MUST be UUIDv4; got {first_correlation_id!r}"
        )

    # Resume — should succeed.
    capturing.saves.clear()
    await compiled.invoke(initial_state, resume_invocation=first_invocation_id)
    await compiled.drain()
    observer.shutdown()

    # ----- Span assertions (the §10.4 / §3 invariants) -----
    spans = exporter.get_finished_spans()
    # Every span across both runs MUST carry the same correlation_id.
    cids = _all_correlation_ids(spans)
    assert len(cids) == 1, f"correlation_id MUST be uniform across both runs; got {cids}"
    cid = next(iter(cids))
    assert cid == first_correlation_id, (
        f"resumed run MUST preserve original correlation_id; got {cid!r}, original {first_correlation_id!r}"
    )
    # The original and resumed runs MUST have DIFFERENT trace_ids
    # (each invocation is its own trace per §5.1's
    # ``invocation_id`` semantics — different invocation_id ↔
    # different OTel trace_id under the default in-trace
    # parent-child rules).
    trace_ids = {s.context.trace_id for s in spans}
    assert len(trace_ids) == 2, (
        f"original and resumed runs MUST produce DIFFERENT trace_ids "
        f"(per §10.4 step 4 + §5.1); got {len(trace_ids)} distinct trace_ids"
    )


# ---------------------------------------------------------------------------
# Fixture 084 — Langfuse session/user promotion (proposal 0064)
# ---------------------------------------------------------------------------


async def _run_fixture_084(spec: Mapping[str, Any]) -> None:
    from openarmature.observability.langfuse import (  # noqa: PLC0415
        InMemoryLangfuseClient,
        LangfuseObserver,
    )

    # Proposal 0064 §8.4.1. Cases 1 + 5 are session-bound: they supply
    # session_id at invoke(), which needs the sessions capability
    # (proposal 0020, §5.6) to surface openarmature.session_id. That is
    # unimplemented in python until v0.19.0, so trace.sessionId has no
    # source and these cases defer (per-case continue). Cases 2/3/4 (not
    # session-bound + the userId promotion) run now.
    _deferred_cases = {
        "session_bound_sets_trace_session_id",
        "multi_invocation_shared_session_groups",
    }
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        if case_name in _deferred_cases:
            continue
        try:
            client = InMemoryLangfuseClient()
            observer = LangfuseObserver(client=client)
            trace: list[str] = []
            built = build_graph(case, trace=trace)
            compiled = built.builder.compile()
            compiled.attach_observer(observer)
            initial_state = built.initial_state(case.get("initial_state", {}))
            caller_metadata = cast("dict[str, Any] | None", case.get("caller_metadata"))
            if caller_metadata is not None:
                await compiled.invoke(initial_state, metadata=caller_metadata)
            else:
                await compiled.invoke(initial_state)
            await compiled.drain()
            observer.shutdown()

            assert len(client.traces) == 1, f"expected 1 trace, got {len(client.traces)}"
            lf_trace = next(iter(client.traces.values()))
            expected = cast("dict[str, Any]", case["expected"]["langfuse_trace"])
            # trace.sessionId is unset for the runnable cases (no session
            # source until 0020).
            assert lf_trace.session_id == expected.get("sessionId"), (
                f"sessionId: got {lf_trace.session_id!r}, expected {expected.get('sessionId')!r}"
            )
            # trace.userId: promoted from the userId caller key (case 3),
            # unset otherwise (cases 2/4).
            assert lf_trace.user_id == expected.get("userId"), (
                f"userId: got {lf_trace.user_id!r}, expected {expected.get('userId')!r}"
            )
            # Additive promotion + unaffected metadata: every concrete
            # (non-placeholder) expected metadata key also lands top-level.
            expected_md = cast("dict[str, Any]", expected.get("metadata") or {})
            for key, val in expected_md.items():
                if isinstance(val, str) and val.startswith("<") and val.endswith(">"):
                    continue
                assert lf_trace.metadata.get(key) == val, (
                    f"metadata.{key}: got {lf_trace.metadata.get(key)!r}, expected {val!r}"
                )
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


# ---------------------------------------------------------------------------
# Fixture 010 — log correlation
#
# Two sub-cases. Both build the graph by hand rather than going through the
# adapter — fixture 010's ``emits_log:`` directive isn't an adapter primitive
# (the adapter recognizes ``update_pure``, ``subgraph``, etc., and silently
# ignores anything else), and the sub-cases are small enough that hand-built
# python is clearer than threading a new directive through the adapter.
# ---------------------------------------------------------------------------


def _setup_isolated_log_bridge() -> tuple[Any, Any, Any]:
    """Spin up an OTel ``LoggerProvider`` + ``InMemoryLogRecordExporter`` and
    install the log bridge against the root logger, snapshotting the prior
    log state so the caller can restore it in ``finally`` (the bridge mutates
    process-global ``logging`` state — handlers, factory).

    Returns ``(exporter, provider, restore_state)`` where ``restore_state``
    is a snapshot to pass to :func:`_restore_log_state`.
    """
    import logging as _logging  # noqa: PLC0415

    from opentelemetry.sdk._logs import LoggerProvider  # noqa: PLC0415
    from opentelemetry.sdk._logs.export import (  # noqa: PLC0415
        InMemoryLogRecordExporter,
        SimpleLogRecordProcessor,
    )

    from openarmature.observability.otel import install_log_bridge  # noqa: PLC0415

    root = _logging.getLogger()
    snapshot = (list(root.handlers), list(root.filters), _logging.getLogRecordFactory())

    exporter = InMemoryLogRecordExporter()
    provider = LoggerProvider()
    provider.add_log_record_processor(SimpleLogRecordProcessor(exporter))
    install_log_bridge(provider)
    return exporter, provider, snapshot


def _restore_log_state(snapshot: Any) -> None:
    """Pair to :func:`_setup_isolated_log_bridge` — restores the root logger's
    handler list, filters, and ``LogRecord`` factory to the snapshot taken
    before ``install_log_bridge`` ran."""
    import logging as _logging  # noqa: PLC0415

    handlers, filters, factory = snapshot
    root = _logging.getLogger()
    root.handlers[:] = handlers
    root.filters[:] = filters
    _logging.setLogRecordFactory(factory)


def _enable_test_logger_at_info() -> tuple[Any, int]:
    """Bring the fixture-010 test logger up to ``INFO`` so YAML's
    ``level: INFO`` records actually flow through Python's logger-level
    filter to the bridge handler. Returns ``(logger, prior_level)`` to
    pair with a restore in ``finally``."""
    import logging as _logging  # noqa: PLC0415

    test_logger = _logging.getLogger("openarmature.test.fixture_010")
    prior_level = test_logger.level
    test_logger.setLevel(_logging.INFO)
    return test_logger, prior_level


async def _run_fixture_010(spec: Mapping[str, Any]) -> None:
    """Two sub-cases: nested-trace log correlation (single graph, all logs
    share the parent trace_id) and detached-subgraph log correlation
    (logs across the detached boundary carry distinct trace_ids but the
    same correlation_id)."""
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_010_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_010_case(case: Mapping[str, Any]) -> None:
    case_name = cast("str", case["name"])
    if case_name == "log_records_carry_trace_span_correlation_ids":
        await _run_fixture_010_nested_trace(case)
    elif case_name == "detached_subgraph_log_uses_detached_trace_id_keeps_correlation_id":
        await _run_fixture_010_detached(case)
    else:
        raise AssertionError(f"unknown fixture 010 sub-case: {case_name!r}")


async def _run_fixture_010_nested_trace(case: Mapping[str, Any]) -> None:
    """Sub-case 1: 2 nodes ``a`` → ``b``, both emit logs from the FIRST line
    of their body. The log bridge MUST report all logs in the parent
    trace_id, with each log's span_id matching the active node span at
    emission, and all carrying the invocation's correlation_id."""
    from openarmature.graph import END, GraphBuilder, State  # noqa: PLC0415

    nodes_spec = cast("dict[str, Any]", case["nodes"])
    correlation_id = cast("str", case["caller_correlation_id"])
    # Spec YAML is the single source of truth for the log bodies; derive
    # them up front rather than hard-coding so a fixture rename doesn't
    # silently break the driver's record filtering.
    node_emit_messages: dict[str, str] = {
        name: cast("str", cast("dict[str, Any]", nodes_spec[name])["emits_log"]["message"])
        for name in nodes_spec
    }

    class _S(State):
        x: int = 0

    test_logger, prior_level = _enable_test_logger_at_info()

    def _make_body(node_name: str) -> Any:
        spec = cast("dict[str, Any]", nodes_spec[node_name])
        emit_msg = cast("str", spec["emits_log"]["message"])
        update = cast("dict[str, Any]", spec["update_pure"])

        async def body(_s: _S) -> dict[str, Any]:
            # FIRST line, before any await — the load-bearing case
            # the engine attach via ``prepare_sync`` exists to cover.
            test_logger.info(emit_msg)
            return dict(update)

        return body

    builder = GraphBuilder(_S)
    for node_name in nodes_spec:
        builder.add_node(node_name, _make_body(node_name))
    for edge in cast("list[dict[str, Any]]", case["edges"]):
        from_node = cast("str", edge["from"])
        to = edge["to"]
        builder.add_edge(from_node, END if to == "END" else cast("str", to))
    builder.set_entry(cast("str", case["entry"]))
    compiled = builder.compile()

    observer, span_exporter = _build_observer()
    log_exporter, log_provider, snapshot = _setup_isolated_log_bridge()
    try:
        compiled.attach_observer(observer)
        await compiled.invoke(_S(), correlation_id=correlation_id)
        await compiled.drain()
        observer.shutdown()
        log_provider.force_flush()

        records = log_exporter.get_finished_logs()
        # Filter to OUR test loggers so concurrent test setup noise
        # doesn't contaminate the assertions. Expected message set
        # comes from the spec YAML, not hard-coded strings.
        expected_messages = set(node_emit_messages.values())
        ours = [r for r in records if str(r.log_record.body) in expected_messages]
        assert len(ours) == 2, (
            f"expected 2 log records (one per node body); got {len(ours)}: "
            f"{[str(r.log_record.body) for r in ours]}"
        )

        # Group by body for predictable lookup, indexing by the spec's
        # emit-message values.
        by_body = {str(r.log_record.body): r for r in ours}
        a_log = by_body[node_emit_messages["a"]]
        b_log = by_body[node_emit_messages["b"]]

        # Invariant: all_logs_same_trace_id.
        trace_ids = {a_log.log_record.trace_id, b_log.log_record.trace_id}
        assert len(trace_ids) == 1, f"all logs MUST share a trace_id (single nested trace); got {trace_ids}"

        # Invariant: log_span_ids_match_active_span_at_emission.
        spans = span_exporter.get_finished_spans()
        node_span_ids: dict[str, int] = {}
        for s in spans:
            if s.name in {"a", "b"}:
                node_span_ids[s.name] = s.context.span_id
        assert a_log.log_record.span_id == node_span_ids["a"], (
            f"node-a log MUST carry node-a span's span_id; "
            f"got log span_id={a_log.log_record.span_id}, span={node_span_ids['a']}"
        )
        assert b_log.log_record.span_id == node_span_ids["b"], (
            f"node-b log MUST carry node-b span's span_id; "
            f"got log span_id={b_log.log_record.span_id}, span={node_span_ids['b']}"
        )

        # Invariant: all_logs_carry_correlation_id.
        for r in ours:
            attrs = dict(r.log_record.attributes or {})
            assert attrs.get("openarmature.correlation_id") == correlation_id, (
                f"every log MUST carry openarmature.correlation_id={correlation_id!r}; "
                f"got {attrs.get('openarmature.correlation_id')!r}"
            )
    finally:
        test_logger.setLevel(prior_level)
        _restore_log_state(snapshot)


async def _run_fixture_010_detached(case: Mapping[str, Any]) -> None:
    """Sub-case 2: outer invocation has a detached subgraph. Logs emitted
    inside the detached subgraph carry the DETACHED trace's trace_id —
    NOT the parent's — while the correlation_id flows unchanged across
    the boundary."""
    from openarmature.graph import END, GraphBuilder, State  # noqa: PLC0415

    correlation_id = cast("str", case["caller_correlation_id"])
    sub_specs = cast("dict[str, Any]", case["subgraphs"])
    inner_spec = cast("dict[str, Any]", sub_specs["detached_inner"])
    outer_nodes = cast("dict[str, Any]", case["nodes"])

    # Detached subgraph identity → wrapper-node-name translation, same
    # convention as fixture 008. The fixture YAML lists subgraph identities
    # in ``detached_subgraphs:``; OTelObserver keys on the wrapper node's
    # name in the parent graph.
    detached_identities = set(cast("list[str]", case.get("detached_subgraphs") or []))
    wrapper_names: set[str] = set()
    for wrapper_name, node_spec in outer_nodes.items():
        sub_id = cast("dict[str, Any]", node_spec).get("subgraph")
        if isinstance(sub_id, str) and sub_id in detached_identities:
            wrapper_names.add(wrapper_name)
    detached_subgraphs = frozenset(wrapper_names)

    test_logger, prior_level = _enable_test_logger_at_info()

    # Inner subgraph (detached_inner): 1 node ``inner`` with
    # ``update_pure: {y: 1}`` + ``emits_log: "inside detached subgraph"``.
    class _Inner(State):
        y: int = 0

    inner_node_spec = cast("dict[str, Any]", inner_spec["nodes"]["inner"])
    inner_emit = cast("str", inner_node_spec["emits_log"]["message"])
    inner_update = cast("dict[str, Any]", inner_node_spec["update_pure"])

    async def _inner_body(_s: _Inner) -> dict[str, Any]:
        test_logger.info(inner_emit)
        return dict(inner_update)

    inner_compiled = (
        GraphBuilder(_Inner)
        .add_node("inner", _inner_body)
        .add_edge("inner", END)
        .set_entry("inner")
        .compile()
    )

    # Outer graph: ``outer_dispatch`` is a SubgraphNode wrapper around
    # ``inner_compiled`` AND emits a log "before subgraph dispatch".
    # SubgraphNode wrappers don't get ``prepare_sync`` per spec — the
    # outer log is emitted via per-node middleware that fires inside
    # the wrapper's chain. Without an attached span at wrapper scope,
    # the outer log's trace_id is OTel's "no active span" sentinel
    # (0); the inner log's trace_id is the detached trace's. The
    # invariant ``log_trace_ids_differ_when_detached`` holds either
    # way.
    class _Outer(State):
        z: int = 0

    outer_node_spec = cast("dict[str, Any]", outer_nodes["outer_dispatch"])
    outer_emit = cast("str", outer_node_spec["emits_log"]["message"])

    async def _outer_log_middleware(s: Any, next_call: Any) -> Mapping[str, Any]:
        test_logger.info(outer_emit)
        return cast("Mapping[str, Any]", await next_call(s))

    outer_compiled = (
        GraphBuilder(_Outer)
        .add_subgraph_node("outer_dispatch", inner_compiled, middleware=[_outer_log_middleware])
        .add_edge("outer_dispatch", END)
        .set_entry("outer_dispatch")
        .compile()
    )

    observer, _span_exporter = _build_observer_with_detached(detached_subgraphs)
    log_exporter, log_provider, snapshot = _setup_isolated_log_bridge()
    try:
        outer_compiled.attach_observer(observer)
        await outer_compiled.invoke(_Outer(), correlation_id=correlation_id)
        await outer_compiled.drain()
        observer.shutdown()
        log_provider.force_flush()

        records = log_exporter.get_finished_logs()
        ours = [r for r in records if str(r.log_record.body) in {outer_emit, inner_emit}]
        assert len(ours) == 2, (
            f"expected 2 log records (outer + inner); got {len(ours)}: "
            f"{[str(r.log_record.body) for r in ours]}"
        )

        by_body = {str(r.log_record.body): r for r in ours}
        outer_log = by_body[outer_emit]
        inner_log = by_body[inner_emit]

        # Invariant: log_trace_ids_differ_when_detached.
        assert outer_log.log_record.trace_id != inner_log.log_record.trace_id, (
            f"detached-subgraph log MUST carry the detached trace's trace_id, "
            f"DIFFERENT from the parent log; both got {outer_log.log_record.trace_id}"
        )

        # Invariant: all_logs_carry_correlation_id.
        for r in ours:
            attrs = dict(r.log_record.attributes or {})
            assert attrs.get("openarmature.correlation_id") == correlation_id, (
                f"every log MUST carry openarmature.correlation_id={correlation_id!r}; "
                f"got {attrs.get('openarmature.correlation_id')!r}"
            )
    finally:
        test_logger.setLevel(prior_level)
        _restore_log_state(snapshot)


def _build_observer_with_detached(detached_subgraphs: frozenset[str]) -> tuple[OTelObserver, Any]:
    """Variant of :func:`_build_observer` that takes a detached_subgraphs
    set — needed for fixture 010 sub-case 2."""
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: PLC0415
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    observer = OTelObserver(
        span_processor=SimpleSpanProcessor(exporter),
        detached_subgraphs=detached_subgraphs,
    )
    return observer, exporter


# ---------------------------------------------------------------------------
# v0.17.0 LLM-payload + GenAI-semconv fixtures (012-021)
# ---------------------------------------------------------------------------


async def _run_llm_payload_fixture(spec: Mapping[str, Any]) -> None:
    """Generic driver for the ten LLM-attribute fixtures.

    Each fixture is single-case (GraphFixture shape) with a top-level
    ``cases:`` list of one entry; the case carries the graph + the
    ``calls_llm`` config + the optional observer/provider flags.
    """
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        try:
            await _run_llm_payload_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


# The `otel_observer:` sub-keys this harness applies. §5.5 defines more (notably
# `payload_byte_cap`); an unlisted one raises rather than being dropped, since a
# dropped knob and an honoured one look identical from the assertion.
_OTEL_OBSERVER_DIRECTIVE_KEYS = (
    "disable_provider_payload",
    "disable_genai_semconv",
)
# Read from the bare case-level key only. §5.5 does not define it on the
# `otel_observer:` directive, so accepting it there would invent a spelling no
# fixture can rely on.
_BARE_ONLY_OBSERVER_KEYS = ("disable_llm_spans",)


def _observer_kwargs_for_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """The OTel observer construction knobs a fixture case declares."""
    # §5.5 (0121): the knobs arrive under an `otel_observer:` directive. The
    # bare case-level key is the pre-0121 spelling, still read so the harness
    # works either side of the pin bump; the directive wins where both appear,
    # so a half-migrated fixture cannot resolve to the stale value.
    raw = case.get("otel_observer")
    if raw is not None and not isinstance(raw, Mapping):
        raise AssertionError(f"fixture `otel_observer:` must be a mapping; got {type(raw).__name__}")
    directive = cast("Mapping[str, Any]", raw or {})
    # A sub-key this harness does not read would otherwise be dropped in
    # silence, leaving a case that asserts the knob's effect passing with the
    # observer at its default. The case-level unknown-key guard does not descend
    # into a nested directive.
    unknown = sorted(set(directive) - set(_OTEL_OBSERVER_DIRECTIVE_KEYS))
    if unknown:
        raise AssertionError(
            f"fixture `otel_observer:` carries sub-key(s) this harness does not "
            f"apply: {unknown}. Wire them or defer the fixture."
        )
    kwargs: dict[str, Any] = {}
    for key in _OTEL_OBSERVER_DIRECTIVE_KEYS:
        if key in directive:
            kwargs[key] = bool(directive[key])
        elif key in case:
            kwargs[key] = bool(case[key])
    for key in _BARE_ONLY_OBSERVER_KEYS:
        if key in case:
            kwargs[key] = bool(case[key])
    return kwargs


async def _run_llm_payload_case(case: Mapping[str, Any]) -> None:
    """Build + invoke the graph, then walk the expected span tree
    asserting via the LLM-attribute helpers (parse-shape, truncation,
    redaction-substring-absence)."""
    import json

    import httpx
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: PLC0415
        InMemorySpanExporter,
    )

    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider

    from .adapter import build_state_cls
    from .harness.llm_attribute_assertions import (
        assert_attribute_does_not_contain,
        assert_attribute_parses_as_messages,
        assert_attribute_parses_as_object,
        assert_attribute_truncation,
        assert_attributes_absent,
        record_synthesized_base64_prefix,
        reset_synthesized_base64_prefixes,
    )

    reset_synthesized_base64_prefixes()

    # ---- Resolve harness primitives (content_repeat, base64_data_synthetic)
    nodes_spec = cast("dict[str, Any]", case["nodes"])
    entry_name = cast("str", case["entry"])
    # Most LLM-payload fixtures are single-node (the entry IS the
    # calls_llm node); fixture 026 has a non-LLM ``prep`` step
    # before the LLM call. Find whichever node carries ``calls_llm``
    # and treat the others as plain ``update`` nodes.
    llm_node_name = next(
        (name for name, spec in nodes_spec.items() if isinstance(spec, dict) and "calls_llm" in spec),
        entry_name,
    )
    calls_llm_spec = cast("dict[str, Any]", nodes_spec[llm_node_name]["calls_llm"])
    raw_messages = cast("list[dict[str, Any]]", calls_llm_spec.get("messages", []))
    materialized_messages, full_input_serialization = _materialize_messages(
        raw_messages,
        record_base64_prefix=record_synthesized_base64_prefix,
    )

    # ---- RuntimeConfig from the calls_llm.config block
    config_spec = cast("dict[str, Any] | None", calls_llm_spec.get("config"))
    runtime_config: RuntimeConfig | None = _build_runtime_config(config_spec)

    # ---- Provider knobs (provider.genai_system override)
    provider_spec = cast("dict[str, Any] | None", case.get("provider"))
    genai_system = "openai"
    if provider_spec and isinstance(provider_spec.get("genai_system"), str):
        genai_system = cast("str", provider_spec["genai_system"])

    # ---- Mock LLM transport
    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model="test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
        genai_system=genai_system,
    )

    # ---- State + node body
    state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    state_cls = build_state_cls("LlmPayloadFixtureState", state_fields)
    stores_in = cast("str", calls_llm_spec.get("stores_response_in", "msg"))

    async def ask_llm_body(_s: Any) -> dict[str, str]:
        response = await provider.complete(
            cast("Sequence[Any]", materialized_messages),
            config=runtime_config,
        )
        content = response.message.content
        assert isinstance(content, str)
        return {stores_in: content}

    # Build the graph: the calls_llm node uses ``ask_llm_body``; any
    # other node carries an ``update:`` block translated to a simple
    # async function that returns it verbatim. Edges come from the
    # fixture's ``edges:`` list when present (multi-node case); the
    # single-node case falls back to ``entry → END``.
    builder = GraphBuilder(state_cls)
    for node_name, node_spec in nodes_spec.items():
        if node_name == llm_node_name:
            builder.add_node(node_name, ask_llm_body)
            continue
        node_dict = cast("dict[str, Any]", node_spec)
        update_block = cast("dict[str, Any] | None", node_dict.get("update"))
        if update_block is None:
            raise AssertionError(
                f"non-LLM node {node_name!r} in LLM fixture has neither "
                f"`calls_llm` nor `update`; harness needs an extension"
            )

        def _make_update_body(payload: dict[str, Any]) -> Any:
            async def _body(_s: Any) -> dict[str, Any]:
                return dict(payload)

            return _body

        builder.add_node(node_name, _make_update_body(update_block))
    edges_spec = cast("list[dict[str, str]] | None", case.get("edges"))
    if edges_spec is None:
        builder.add_edge(llm_node_name, END)
    else:
        for edge in edges_spec:
            target_raw = edge["to"]
            target = END if target_raw == "END" else target_raw
            builder.add_edge(edge["from"], target)
    builder.set_entry(entry_name)
    graph = builder.compile()

    # ---- Observer
    exporter = InMemorySpanExporter()
    observer_kwargs: dict[str, Any] = {
        "span_processor": SimpleSpanProcessor(exporter),
        **_observer_kwargs_for_case(case),
    }
    observer = OTelObserver(**observer_kwargs)
    graph.attach_observer(observer)

    # ---- Run + collect spans
    initial_state_cls = graph.state_cls
    invoke_kwargs: dict[str, Any] = {}
    caller_metadata = cast("dict[str, Any] | None", case.get("caller_metadata"))
    if caller_metadata is not None:
        invoke_kwargs["metadata"] = caller_metadata
    await graph.invoke(initial_state_cls(), **invoke_kwargs)
    await graph.drain()
    observer.shutdown()
    spans = exporter.get_finished_spans()

    # ---- Walk expected.span_tree and check per-span assertions
    expected = cast("dict[str, Any]", case["expected"])
    expected_tree = cast("list[dict[str, Any]]", expected.get("span_tree") or [])
    _check_payload_span_tree(
        spans,
        expected_tree,
        full_input_serialization=full_input_serialization,
        assert_attributes_absent=assert_attributes_absent,
        assert_attribute_parses_as_messages=assert_attribute_parses_as_messages,
        assert_attribute_parses_as_object=assert_attribute_parses_as_object,
        assert_attribute_does_not_contain=assert_attribute_does_not_contain,
        assert_attribute_truncation=assert_attribute_truncation,
    )


def _materialize_messages(
    raw_messages: list[dict[str, Any]],
    *,
    record_base64_prefix: Any,
) -> tuple[list[Any], str | None]:
    """Resolve harness directives (``content_repeat``,
    ``base64_data_synthetic``) into real ``Message`` instances.

    Returns the message list AND the canonical full-serialization
    string for the materialized payload — the truncation fixture
    needs the latter for its ``prefix_of_full_serialization`` check.
    """
    from openarmature.llm.messages import UserMessage

    out: list[Any] = []
    full_serial_target: str | None = None
    for msg in raw_messages:
        role = msg.get("role")
        # ``content_repeat`` may live at the message level (fixture 014:
        # ``{role: user, content_repeat: {char, bytes}}``) — no ``content``
        # key in that case; synthesize a string of N repeated chars.
        content: Any
        if "content_repeat" in msg:
            repeat = cast("dict[str, Any]", msg["content_repeat"])
            content = cast("str", repeat["char"]) * int(repeat["bytes"])
        else:
            content = msg.get("content")
        if role == "user":
            materialized = _materialize_user_content(
                content,
                record_base64_prefix=record_base64_prefix,
            )
            out.append(UserMessage(content=materialized))
        elif role == "system":
            from openarmature.llm.messages import SystemMessage

            out.append(SystemMessage(content=cast("str", content)))
        else:
            raise AssertionError(f"unsupported role in payload fixture: {role!r}")

    # Compute the full serialization (what the observer would emit
    # before truncation). serialize_messages is the canonical encoder the
    # provider uses; mirror its shape via the same import.
    from openarmature.llm import serialize_messages

    plain = serialize_messages(out)
    import json

    full_serial_target = json.dumps(plain, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return out, full_serial_target


def _materialize_user_content(content: Any, *, record_base64_prefix: Any) -> Any:
    """Resolve the user message's content. Strings pass through; lists
    of blocks materialize the harness directives in each block.

    ``content_repeat: {char, bytes}`` on a string-only message synthesizes
    a repeated-character string of N bytes. ``base64_data_synthetic:
    {bytes}`` on an inline image source synthesizes a deterministic
    base64 blob; the prefix is recorded via the supplied callable so
    the ``attribute_does_not_contain`` assertion can verify absence.
    """
    from openarmature.llm.messages import (
        ImageBlock,
        ImageSourceInline,
        ImageSourceURL,
        TextBlock,
    )

    # Compact form: ``content`` is a dict with ``content_repeat`` —
    # synthesize a string of N repeated chars.
    if isinstance(content, dict) and "content_repeat" in content:
        repeat = cast("dict[str, Any]", content["content_repeat"])
        char = cast("str", repeat["char"])
        nbytes = int(repeat["bytes"])
        return char * nbytes
    if isinstance(content, str):
        return content
    # List of content blocks.
    blocks: list[Any] = []
    for block in cast("list[dict[str, Any]]", content):
        btype = block.get("type")
        if btype == "text":
            blocks.append(TextBlock(text=cast("str", block["text"])))
        elif btype == "image":
            source_spec = cast("dict[str, Any]", block["source"])
            stype = source_spec.get("type")
            if stype == "inline":
                synth = cast("dict[str, Any] | None", source_spec.get("base64_data_synthetic"))
                if synth is not None:
                    nbytes = int(synth["bytes"])
                    blob = _synth_base64(nbytes)
                    record_base64_prefix(blob)
                    source = ImageSourceInline(base64_data=blob)
                else:
                    source = ImageSourceInline(base64_data=cast("str", source_spec["base64_data"]))
            elif stype == "url":
                source = ImageSourceURL(url=cast("str", source_spec["url"]))
            else:
                raise AssertionError(f"unsupported image source type: {stype!r}")
            blocks.append(
                ImageBlock(
                    source=source,
                    media_type=cast("str | None", block.get("media_type")),
                    detail=cast("Any", block.get("detail")),
                )
            )
        else:
            raise AssertionError(f"unsupported content block type: {btype!r}")
    # Compact form: a single ``content_repeat`` entry inside a list.
    return blocks


def _synth_base64(nbytes: int) -> str:
    """Synthesize a deterministic base64 blob of exactly ``nbytes`` bytes.

    Fixture 015 uses 4096 bytes; deterministic so the synthesized prefix
    can be recorded once and the ``attribute_does_not_contain`` helper
    verifies the same prefix is absent from the redacted attribute.
    """
    # Repeated-letter base64 — valid base64 chars, deterministic, length
    # exactly nbytes.
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    # Use a single character so the prefix-check signal is strong; the
    # bytes are not a real PNG (the redaction rule is about SHAPE).
    return alphabet[0] * nbytes


def _check_payload_span_tree(
    spans: Any,
    expected_tree: list[dict[str, Any]],
    *,
    full_input_serialization: str | None,
    assert_attributes_absent: Any,
    assert_attribute_parses_as_messages: Any,
    assert_attribute_parses_as_object: Any,
    assert_attribute_does_not_contain: Any,
    assert_attribute_truncation: Any,
) -> None:
    """Walk ``expected_tree`` and verify each expected span's attribute
    block matches the spans in ``spans``."""
    spans_by_name: dict[str, list[Any]] = {}
    for s in spans:
        spans_by_name.setdefault(s.name, []).append(s)

    def _walk(expected_entries: list[dict[str, Any]]) -> None:
        for entry in expected_entries:
            name = cast("str", entry["name"])
            candidates = spans_by_name.get(name, [])
            assert candidates, f"expected a span named {name!r}; got {sorted(spans_by_name.keys())}"
            # The fixtures we cover have unique span names in each tree.
            span = candidates[0]
            attrs = dict(span.attributes or {})
            # ``attributes:`` block — exact match per key.
            for k, v in cast("dict[str, Any]", entry.get("attributes") or {}).items():
                actual: Any = attrs.get(k)
                # Shared with the span-tree walker: one fixture directive
                # (`attributes:`) is consumed by two comparators in this file,
                # so a fix to attribute matching must not have two landing sites.
                assert _attr_equal(actual, v), (
                    f"span {name!r} attribute {k!r} mismatch: expected {v!r}, got {actual!r}"
                )
            # ``attributes_absent:`` list of names that MUST NOT appear.
            absent = entry.get("attributes_absent")
            if absent:
                assert_attributes_absent(attrs, cast("list[str]", absent))
            # ``attributes_present:`` list of names that MUST appear
            # (presence-only, value not asserted). Fixture 087 case 2
            # uses this for the gated openarmature.llm.output.tool_calls,
            # whose serialized value is checked structurally in the
            # mirror unit test rather than bytewise here.
            present = entry.get("attributes_present")
            if present:
                for attr_name in cast("list[str]", present):
                    assert attr_name in attrs, (
                        f"span {name!r} MUST carry attribute {attr_name!r}; got {sorted(attrs)}"
                    )
            # ``attribute_parses_as_messages:`` shape assertion.
            parses_as_messages = entry.get("attribute_parses_as_messages")
            if parses_as_messages:
                assert_attribute_parses_as_messages(attrs, cast("dict[str, Any]", parses_as_messages))
            # ``attribute_parses_as_object:`` shape assertion.
            parses_as_object = entry.get("attribute_parses_as_object")
            if parses_as_object:
                assert_attribute_parses_as_object(attrs, cast("dict[str, Any]", parses_as_object))
            # ``attribute_does_not_contain:`` substring absence.
            does_not_contain = entry.get("attribute_does_not_contain")
            if does_not_contain:
                assert_attribute_does_not_contain(attrs, cast("dict[str, Any]", does_not_contain))
            # ``attribute_truncation:`` §5.5.5 contract.
            truncation = entry.get("attribute_truncation")
            if truncation:
                full_map: dict[str, str] = {}
                # The fixture is single-attribute; supply the full
                # serialization under the same key for the
                # prefix_of_full_serialization clause.
                if full_input_serialization is not None:
                    for attr_name in cast("dict[str, Any]", truncation):
                        full_map[attr_name] = full_input_serialization
                assert_attribute_truncation(attrs, cast("dict[str, Any]", truncation), full_map)
            # Recurse into children.
            children = cast("list[dict[str, Any]] | None", entry.get("children"))
            if children:
                _walk(children)

    _walk(expected_tree)


# ---------------------------------------------------------------------------
# Proposal 0067 — GenAI metrics fixtures (088 / 090 / 091)
# ---------------------------------------------------------------------------
#
# The §6.9 metric-capture primitive: a private MeterProvider with an
# InMemoryMetricReader, injected into the OTelObserver so recorded
# measurements can be asserted. The driver reuses ``_build_simple_llm_graph``
# (mock transport + provider) and asserts ``expected.metrics`` against the
# recorded data points. Duration values + bucket assignment are not asserted
# (§11.4); token.usage values are (the fixed-usage mock).


async def _run_metrics_fixture(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        try:
            await _run_metrics_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


async def _run_metrics_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import NodeException

    graph, state_cls, provider = _build_simple_llm_graph(case, populate_caller_metadata=False)

    reader = InMemoryMetricReader()
    meter_provider = SdkMeterProvider(metric_readers=[reader])
    exporter = InMemorySpanExporter()
    observer = OTelObserver(
        span_processor=SimpleSpanProcessor(exporter),
        enable_metrics=bool(case.get("enable_metrics", False)),
        meter_provider=meter_provider,
    )
    graph.attach_observer(observer)

    state = _make_state_instance(case, state_cls)
    expected_error = cast("dict[str, Any] | None", case.get("expected_error"))
    try:
        if expected_error is not None:
            # A failed provider call raises (LlmFailedEvent dispatched
            # alongside per 0058); the failed-attempt event is still
            # enqueued before the raise, so the duration metric records.
            with pytest.raises(NodeException):
                await graph.invoke(state)
        else:
            await graph.invoke(state)
        await graph.drain()
    finally:
        await provider.aclose()
        observer.shutdown()

    points = _collect_metric_points(reader)
    expected_metrics = cast("list[dict[str, Any]]", case["expected"].get("metrics") or [])
    _assert_metric_points(points, expected_metrics)
    # `_assert_metrics_invariants` is the ONLY guard on this path, so the
    # token-budget family is deliberately not recognized here: a fixture routed
    # to this driver that declares one must fail, not be silently dropped.
    _assert_invariants_recognized(case, _METRICS_INVARIANTS, "metrics")
    _assert_metrics_invariants(case, points, exporter.get_finished_spans())


# Names `_assert_token_budget_invariants` implements. Overlaps the metrics set by
# one name that BOTH guards check, so this is not a disjoint "only" set.
_TOKEN_BUDGET_INVARIANTS = {
    "no_token_budget_exceeded_observation_when_under_budget",
    "utilization_records_under_budget",
    "no_token_budget_instrument_observations_when_no_budget",
    "token_budget_null_on_completion_event",
    "no_token_budget_instrument_observations_without_usage",
    "token_budget_populated_but_not_evaluated_without_usage",
    "exception_propagates_alongside_typed_event",
    # Proposal 0101 null-counter arms (fixture 146).
    "input_bound_not_evaluated_when_prompt_tokens_null",
    "exceeded_span_signal_absent_not_false_when_only_bound_unevaluable",
    "no_input_token_usage_observation_when_prompt_tokens_null",
    "total_bound_evaluated_when_total_tokens_sound",
    "no_input_kind_budget_observation_when_prompt_tokens_null",
}

_METRICS_INVARIANTS = {
    # Proposal 0101 null-counter arms (fixtures 145 / 147).
    "no_input_token_usage_observation_when_prompt_tokens_null",
    "output_token_usage_observation_recorded_when_completion_sound",
    "null_prompt_tokens_reaches_no_span_histogram_or_budget_surface",
    "span_omits_both_input_usage_attributes",
    "no_input_token_usage_observation",
    "no_token_budget_instrument_observation_for_unevaluable_input_bound",
    "exceeded_span_signal_absent_not_false",
    # Pre-existing metrics fixtures (088 / 090 / 091 / 125). These were being
    # silently dropped too: the driver read no invariants at all, so adding the
    # guard above surfaced them.
    "one_duration_observation_per_call",
    "two_token_usage_observations_input_and_output",
    "errored_call_records_duration_with_error_type",
    "no_token_usage_observation_on_failure",
    "no_measurements_recorded_when_metrics_off",
    "duration_records_error_type_on_failure",
    "token_usage_recorded_on_structured_output_failure",
    # Documentary: states that the duration VALUE is deliberately not asserted
    # (it is wall-clock). Recognized so it cannot read as unhandled, but there is
    # nothing to check.
    "duration_value_not_asserted",
}

# Invariant names whose claim is "some attribute is absent from a SPAN". Each is
# satisfied trivially by a run that produced no spans at all, so declaring one
# obliges the positive anchor below. Enumerated rather than matched by prefix: a
# `startswith` heuristic silently skipped the anchor for the two
# `exceeded_span_signal_*` names, which are exactly this shape.
_SPAN_DEPENDENT_INVARIANTS = {
    "span_omits_both_input_usage_attributes",
    "exceeded_span_signal_absent_not_false",
    "exceeded_span_signal_absent_not_false_when_only_bound_unevaluable",
    "null_prompt_tokens_reaches_no_span_histogram_or_budget_surface",
}


def _assert_invariants_recognized(
    case: Mapping[str, Any],
    recognized: AbstractSet[str],
    label: str,
) -> None:
    """Fail loudly on a declared invariant name no guard on this driver's path
    implements, so a fixture's new invariant cannot pass vacuously."""
    # `recognized` is supplied by the RUNNER, not by an individual guard: it is
    # the union over the guards that runner actually calls. Validating inside a
    # guard against a wider union is what let a token-budget name declared on a
    # metrics fixture read as recognized while nothing checked it.
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    unknown = set(invariants) - recognized
    assert not unknown, f"unhandled {label} invariant(s): {sorted(unknown)}"


def _assert_span_anchor(invariants: Mapping[str, Any], spans: Sequence[Any]) -> None:
    """Assert the LLM span exists before any span-absence predicate reads it."""
    # Every span-dependent claim is of the form "X is absent", which an empty
    # span set satisfies trivially -- deleting the LLM span outright made 147
    # green. Deliberately NOT gated on `spans` being non-empty: no spans at all
    # is the very case this exists to catch.
    if not (set(invariants) & _SPAN_DEPENDENT_INVARIANTS):
        return
    llm_spans = [s for s in spans if s.name == "openarmature.llm.complete"]
    assert llm_spans, (
        f"no openarmature.llm.complete span was recorded, so the span-absence invariants "
        f"would pass vacuously; got {[s.name for s in spans]}"
    )


def _assert_metrics_invariants(
    case: Mapping[str, Any],
    points: Sequence[tuple[str, float, int, dict[str, Any]]],
    spans: Sequence[Any],
) -> None:
    """Evaluate the named invariants on a metrics fixture."""
    # These are ABSENCE predicates, which the `metrics:` list shape cannot
    # express -- it asserts presence only. 145 and 147 say so in their own
    # comments, so for those two the invariants ARE the assertion: without this
    # the fixtures pass while checking nothing but the positive rows. Mirrors the
    # token-budget driver's guard, whose absence here is what let that happen.
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    if not invariants:
        return
    _assert_span_anchor(invariants, spans)

    usage_points = [p for p in points if p[0] == "openarmature.gen_ai.client.token.usage"]
    input_usage = [p for p in usage_points if p[3].get("openarmature.gen_ai.token.type") == "input"]
    output_usage = [p for p in usage_points if p[3].get("openarmature.gen_ai.token.type") == "output"]
    budget_points = [
        p
        for p in points
        if p[0]
        in (
            "openarmature.gen_ai.client.token_budget.exceeded",
            "openarmature.gen_ai.client.token_budget.utilization",
        )
    ]
    input_attrs = ("openarmature.gen_ai.usage.input_tokens", "gen_ai.usage.input_tokens")

    def _spans_carrying(*names: str) -> list[tuple[str, str]]:
        return [(s.name, n) for s in spans for n in names if n in dict(s.attributes or {})]

    if invariants.get("no_input_token_usage_observation_when_prompt_tokens_null") or invariants.get(
        "no_input_token_usage_observation"
    ):
        assert not input_usage, (
            f"a null prompt_tokens MUST record no input token.usage observation; got {input_usage}"
        )
    if invariants.get("output_token_usage_observation_recorded_when_completion_sound"):
        # The non-vacuity partner: without it the absence above is satisfied by
        # an implementation that recorded no usage observations at all.
        assert output_usage, (
            f"a sound completion_tokens MUST still record an output token.usage "
            f"observation; got only {usage_points}"
        )
    if invariants.get("span_omits_both_input_usage_attributes"):
        carrying = _spans_carrying(*input_attrs)
        assert not carrying, (
            f"a null prompt_tokens MUST leave both input-usage span attributes absent; present as {carrying}"
        )
    if invariants.get("no_token_budget_instrument_observation_for_unevaluable_input_bound"):
        input_budget = [
            p for p in budget_points if p[3].get("openarmature.gen_ai.token_budget.kind") == "input"
        ]
        assert not input_budget, (
            f"an unevaluable input bound MUST record no token-budget observation; got {input_budget}"
        )
    if invariants.get("exceeded_span_signal_absent_not_false"):
        attr = "openarmature.llm.token_budget.exceeded"
        carrying = _spans_carrying(attr)
        assert not carrying, (
            f"with no evaluable bound the {attr} span attribute MUST be absent rather than "
            f"false; present on {carrying}"
        )
    duration_points = [p for p in points if p[0] == "openarmature.gen_ai.client.operation.duration"]

    if invariants.get("one_duration_observation_per_call"):
        # p[2] is the histogram's observation COUNT. Asserting only that one data
        # point exists cannot fail the double-record regression this is named for:
        # two observations aggregate into a single point with count 2.
        assert len(duration_points) == 1 and duration_points[0][2] == 1, (
            f"expected exactly one operation.duration observation per call; got {duration_points}"
        )
    if invariants.get("two_token_usage_observations_input_and_output"):
        assert (
            len(input_usage) == 1
            and len(output_usage) == 1
            and input_usage[0][2] == 1
            and output_usage[0][2] == 1
        ), f"expected one input and one output token.usage observation; got {usage_points}"
    if invariants.get("errored_call_records_duration_with_error_type") or invariants.get(
        "duration_records_error_type_on_failure"
    ):
        assert duration_points, "a failed call MUST still record operation.duration"
        assert all(p[3].get("error.type") for p in duration_points), (
            f"a failed call's duration observation MUST carry error.type; got {duration_points}"
        )
    if invariants.get("no_token_usage_observation_on_failure"):
        assert not usage_points, (
            f"a failure with no usage MUST record no token.usage observation; got {usage_points}"
        )
    if invariants.get("token_usage_recorded_on_structured_output_failure"):
        # A structured-output failure DOES carry usage, so the counterpart above
        # must not be over-applied to every failure.
        assert usage_points, "a structured-output failure carries usage, so token.usage MUST still record"
    if invariants.get("no_measurements_recorded_when_metrics_off"):
        assert not points, f"metrics disabled MUST record no measurements at all; got {points}"
    if invariants.get("null_prompt_tokens_reaches_no_span_histogram_or_budget_surface"):
        # The umbrella claim: none of the three surfaces sees the null counter.
        assert not input_usage, f"histogram surface: {input_usage}"
        assert not _spans_carrying(*input_attrs), "span surface carries an input-usage attribute"
        assert not budget_points, f"budget surface: {budget_points}"


# ---------------------------------------------------------------------------
# Proposal 0083 — per-prompt token-budget observability fixtures (126-129)
# ---------------------------------------------------------------------------
#
# These fixtures assert THREE surfaces at once for one budgeted LLM call: the
# typed LlmCompletionEvent.token_budget field (typed_event_collector), the
# §5.5.15 token-budget span attributes (span_tree, including attributes_absent),
# and the §11.2 token-budget metric instruments (metrics + absence invariants).
# The runner threads all three off a single invocation with the metrics reader +
# span exporter + typed collectors attached together.


async def _run_token_budget_fixture(spec: Mapping[str, Any]) -> None:
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        try:
            await _run_token_budget_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


async def _run_token_budget_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    collectors, _ = _parse_typed_observers(case)
    graph, state_cls, provider = _build_simple_llm_graph(case, populate_caller_metadata=False)

    reader = InMemoryMetricReader()
    meter_provider = SdkMeterProvider(metric_readers=[reader])
    exporter = InMemorySpanExporter()
    observer = OTelObserver(
        span_processor=SimpleSpanProcessor(exporter),
        enable_metrics=bool(case.get("enable_metrics", False)),
        meter_provider=meter_provider,
    )
    handles = [graph.attach_observer(observer)]
    handles += [graph.attach_observer(c) for c in collectors.values()]

    state = _make_state_instance(case, state_cls)
    # 131's failure path raises out of the node; the budget still evaluates on
    # the (usage-bearing) structured_output_invalid attempt. The §7 error
    # category rides the span status_description (checked below), NOT the outer
    # NodeException (whose category is always "node_exception"), so only
    # raised_from is asserted against the exception here.
    expected_error = cast("dict[str, Any] | None", case.get("expected_error"))
    try:
        if expected_error is not None:
            from openarmature.graph import NodeException  # noqa: PLC0415

            with pytest.raises(NodeException) as exc_info:
                await graph.invoke(state)
            raised_from = expected_error.get("raised_from")
            if raised_from is not None:
                assert exc_info.value.node_name == raised_from, (
                    f"expected error raised_from: expected {raised_from!r}, got {exc_info.value.node_name!r}"
                )
        else:
            await graph.invoke(state)
        await graph.drain()
    finally:
        for handle in handles:
            handle.remove()
        await provider.aclose()
        observer.shutdown()

    expected = cast("dict[str, Any]", case.get("expected") or {})

    # ---- typed collector: LlmCompletionEvent.token_budget field ----
    observer_expectations = cast("dict[str, Any]", expected.get("observers") or {})
    for name, expectations in observer_expectations.items():
        collector = collectors.get(name)
        if collector is None:
            raise AssertionError(f"fixture references unknown observer {name!r}")
        _assert_observer_expectations(name, collector, cast("dict[str, Any]", expectations))

    # ---- span_tree: §5.5.15 attributes + attributes_absent ----
    spans = exporter.get_finished_spans()
    expected_tree = cast("list[dict[str, Any]] | None", expected.get("span_tree"))
    if expected_tree is not None:
        inv_root = next(
            (s for s in spans if s.name == "openarmature.invocation" and cast("Any", s.parent) is None),
            None,
        )
        assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
        _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)
        # _assert_span_tree_matches ignores attributes_absent; assert the
        # declared-only / no-budget absence claims explicitly.
        _assert_error_span_extras(spans, expected_tree)

    # ---- metrics + absence invariants ----
    points = _collect_metric_points(reader)
    # Only exact-assert when the fixture declares a metrics block. A no-usage
    # failure (131 case 2) declares none: it still records the §11 baseline
    # operation.duration (with error.type), and asserts the token-budget-metric
    # absence via its invariants instead of an exact empty-set match.
    expected_metrics = cast("list[dict[str, Any]] | None", expected.get("metrics"))
    if expected_metrics is not None:
        _assert_metric_points(points, expected_metrics)
    # Both guards run on this path, so the recognized set is their union: 147
    # routes here and declares metrics-family names exclusively.
    _assert_invariants_recognized(case, _METRICS_INVARIANTS | _TOKEN_BUDGET_INVARIANTS, "token-budget")
    _assert_token_budget_invariants(case, points, collectors, spans)
    _assert_metrics_invariants(case, points, spans)


def _assert_token_budget_invariants(
    case: Mapping[str, Any],
    points: Sequence[tuple[str, float, int, dict[str, Any]]],
    collectors: Mapping[str, Any],
    spans: Sequence[Any],
) -> None:
    """Evaluate the token-budget named invariants (128/129/131) as absence
    predicates over the captured measurement set + the typed events.
    The ``metrics:`` list shape asserts presence only, so these cover the
    "no observation recorded" claims the list cannot express."""
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    _assert_span_anchor(invariants, spans)
    exceeded_points = [p for p in points if p[0] == "openarmature.gen_ai.client.token_budget.exceeded"]
    utilization_points = [p for p in points if p[0] == "openarmature.gen_ai.client.token_budget.utilization"]

    if invariants.get("no_token_budget_exceeded_observation_when_under_budget"):
        assert not exceeded_points, (
            f"under-budget call MUST record no token_budget.exceeded observation; got {exceeded_points}"
        )
    if invariants.get("utilization_records_under_budget"):
        assert utilization_points, (
            "under-budget call MUST still record a token_budget.utilization observation; got none"
        )
    if invariants.get("no_token_budget_instrument_observations_when_no_budget"):
        assert not exceeded_points and not utilization_points, (
            "no-budget call MUST record no token-budget instrument observations; got "
            f"exceeded={exceeded_points} utilization={utilization_points}"
        )
    if invariants.get("token_budget_null_on_completion_event"):
        completion_events = [
            e
            for collector in collectors.values()
            for e in collector.events
            if type(e).__name__ == "LlmCompletionEvent"
        ]
        assert completion_events, "expected at least one LlmCompletionEvent to assert token_budget null"
        assert all(getattr(e, "token_budget", "missing") is None for e in completion_events), (
            "no-budget call MUST carry token_budget=None on the completion event"
        )
    if invariants.get("no_token_budget_instrument_observations_without_usage"):
        assert not exceeded_points and not utilization_points, (
            "no-usage failure MUST record no token-budget instrument observations; got "
            f"exceeded={exceeded_points} utilization={utilization_points}"
        )
    if invariants.get("token_budget_populated_but_not_evaluated_without_usage"):
        failed_events = [
            e
            for collector in collectors.values()
            for e in collector.events
            if type(e).__name__ == "LlmFailedEvent"
        ]
        assert failed_events, "expected at least one LlmFailedEvent to assert token_budget populated"
        assert all(getattr(e, "token_budget", None) is not None for e in failed_events), (
            "a no-usage failure from a budgeted prompt MUST still carry token_budget on the event"
        )
        assert not exceeded_points and not utilization_points, (
            "a no-usage failure MUST NOT evaluate the budget (no token-budget metric observation)"
        )
    # ---- proposal 0101: a null prompt_tokens makes the INPUT bound unevaluable
    # while leaving a sound total bound fully evaluated. Absence predicates,
    # because the `metrics:` list shape asserts presence only.
    _BUDGET_KIND = "openarmature.gen_ai.token_budget.kind"
    _TOKEN_TYPE = "openarmature.gen_ai.token.type"
    input_budget_points = [
        p for p in exceeded_points + utilization_points if p[3].get(_BUDGET_KIND) == "input"
    ]

    if invariants.get("input_bound_not_evaluated_when_prompt_tokens_null") or invariants.get(
        "no_input_kind_budget_observation_when_prompt_tokens_null"
    ):
        assert not input_budget_points, (
            "a null prompt_tokens leaves the INPUT bound unevaluable, so it MUST record no "
            f"token-budget observation of kind=input; got {input_budget_points}"
        )
    if invariants.get("total_bound_evaluated_when_total_tokens_sound"):
        # The independence half. Without it the case above is satisfied by an
        # implementation that skipped budget evaluation entirely.
        total_points = [p for p in utilization_points if p[3].get(_BUDGET_KIND) == "total"]
        assert total_points, (
            "a sound total_tokens MUST still evaluate the total bound; got no kind=total "
            f"utilization observation among {utilization_points}"
        )
    if invariants.get("no_input_token_usage_observation_when_prompt_tokens_null"):
        input_usage = [
            p
            for p in points
            if p[0] == "openarmature.gen_ai.client.token.usage" and p[3].get(_TOKEN_TYPE) == "input"
        ]
        assert not input_usage, (
            f"a null prompt_tokens MUST record no input token.usage observation; got {input_usage}"
        )
    if invariants.get("exceeded_span_signal_absent_not_false_when_only_bound_unevaluable"):
        # ABSENT, not present-and-false. A `False` would assert "evaluated, not
        # breached", which is a different and wrong claim when nothing was
        # evaluable at all.
        attr = "openarmature.llm.token_budget.exceeded"
        carrying = [s for s in spans if attr in dict(s.attributes or {})]
        assert not carrying, (
            f"with no evaluable bound the {attr} span attribute MUST be absent rather than false; "
            f"present on {[(s.name, dict(s.attributes or {}).get(attr)) for s in carrying]}"
        )

    if invariants.get("exception_propagates_alongside_typed_event"):
        # The runner's pytest.raises already asserts the exception propagated;
        # assert the typed failure event fired alongside it (both, not either).
        failed_events = [
            e
            for collector in collectors.values()
            for e in collector.events
            if type(e).__name__ == "LlmFailedEvent"
        ]
        assert failed_events, "expected an LlmFailedEvent alongside the propagated exception"


def _assert_error_span_extras(spans: Sequence[Any], expected_tree: list[dict[str, Any]]) -> None:
    """Assert the span-tree keys ``_assert_span_tree_matches`` ignores:
    ``status_description``, ``attributes_absent``, and ``exception_recorded``
    (an event named ``exception`` on the span). Fixture 124's central
    payload-redaction and §4.2 exception-event claims live in these keys."""
    by_name: dict[str, list[Any]] = {}
    for s in spans:
        by_name.setdefault(s.name, []).append(s)

    def _walk(entries: list[dict[str, Any]]) -> None:
        for entry in entries:
            name = cast("str", entry["name"])
            candidates = by_name.get(name, [])
            assert candidates, f"expected a span named {name!r}; got {sorted(by_name)}"
            assert len(candidates) == 1, (
                f"_assert_error_span_extras assumes unique span names; {name!r} matched "
                f"{len(candidates)}. Add name+attribute disambiguation if a fixture emits "
                f"multiple same-named spans (e.g. call-level retry)."
            )
            span = candidates[0]
            desc = entry.get("status_description")
            if desc is not None:
                assert span.status.description == desc, (
                    f"span {name!r} status_description: expected {desc!r}, got {span.status.description!r}"
                )
            attrs = dict(span.attributes or {})
            for absent in cast("list[str]", entry.get("attributes_absent") or []):
                assert absent not in attrs, f"span {name!r} MUST NOT carry {absent!r}; got {sorted(attrs)}"
            if entry.get("exception_recorded"):
                assert any(getattr(e, "name", None) == "exception" for e in span.events), (
                    f"span {name!r} MUST record an exception event; got {[e.name for e in span.events]}"
                )
            _walk(cast("list[dict[str, Any]]", entry.get("children") or []))

    _walk(expected_tree)


async def _run_structured_output_error_span_fixture(spec: Mapping[str, Any]) -> None:
    """Proposal 0082 OTel error-span fixture (124): a structured_output_invalid
    failure renders the response-side surface on the ERROR
    openarmature.llm.complete span, payload-gated by disable_provider_payload."""
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        try:
            await _run_structured_output_error_span_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


async def _run_structured_output_error_span_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import NodeException

    # _build_simple_llm_graph threads calls_llm.response_schema (proposal 0082),
    # so the mocked structured-output failure raises structured_output_invalid.
    graph, state_cls, provider = _build_simple_llm_graph(case, populate_caller_metadata=False)
    exporter = InMemorySpanExporter()
    # disable_provider_payload defaults to True per observability §5.5.4; case 1
    # sets it false to keep output.content, case 2 relies on the default to redact.
    # Payload off unless the case says otherwise, which is this runner's own
    # default rather than the observer's. Every other knob the case resolves is
    # applied too: keeping only one would let a fixture set a knob that passes
    # the directive allowlist and then silently does nothing.
    structured_kwargs: dict[str, Any] = {"disable_provider_payload": True}
    structured_kwargs.update(_observer_kwargs_for_case(case))
    observer = OTelObserver(
        span_processor=SimpleSpanProcessor(exporter),
        **structured_kwargs,
    )
    graph.attach_observer(observer)
    state = _make_state_instance(case, state_cls)
    try:
        with pytest.raises(NodeException):
            await graph.invoke(state)
        await graph.drain()
    finally:
        await provider.aclose()
        observer.shutdown()

    spans = exporter.get_finished_spans()
    expected_tree = cast("list[dict[str, Any]]", case["expected"]["span_tree"])
    inv_root = next(
        (s for s in spans if s.name == "openarmature.invocation" and cast("Any", s.parent) is None),
        None,
    )
    assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
    _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)
    # _assert_span_tree_matches ignores status_description / attributes_absent /
    # exception_recorded; assert those (124's payload redaction + §4.2 exception
    # event) explicitly so the fixture's central claims are actually verified.
    _assert_error_span_extras(spans, expected_tree)


def _collect_metric_points(reader: Any) -> list[tuple[str, float, int, dict[str, Any]]]:
    """Flatten an InMemoryMetricReader's data into
    ``(instrument_name, recorded_value, point_count, point_attributes)``
    tuples. Observations with identical attribute sets aggregate into one
    histogram data point (``sum`` + ``count``). A Counter's data points are
    ``NumberDataPoint`` (``.value``, no ``.sum`` / ``.count``) -- the
    token_budget.exceeded counter -- so branch on the point shape: use
    ``.value`` as the recorded value (count 1) for a Sum/Counter point,
    ``.sum`` / ``.count`` for a Histogram point."""
    data = reader.get_metrics_data()
    points: list[tuple[str, float, int, dict[str, Any]]] = []
    if data is None:
        return points
    for resource_metric in data.resource_metrics:
        for scope_metric in resource_metric.scope_metrics:
            for metric in scope_metric.metrics:
                for pt in metric.data.data_points:
                    if hasattr(pt, "value"):
                        # NumberDataPoint (Sum / Counter): the aggregated value.
                        points.append((metric.name, float(pt.value), 1, dict(pt.attributes)))
                    else:
                        # HistogramDataPoint: sum + observation count.
                        points.append((metric.name, pt.sum, pt.count, dict(pt.attributes)))
    return points


def _assert_metric_points(
    points: list[tuple[str, float, int, dict[str, Any]]],
    expected_metrics: list[dict[str, Any]],
) -> None:
    """Match each ``expected.metrics`` entry (instrument + exact
    dimensions, plus value for token.usage) against a recorded data
    point. An empty expected list asserts no measurements (fixture
    091)."""
    if not expected_metrics:
        assert points == [], f"expected no measurements; got {points}"
        return
    for expected in expected_metrics:
        instrument = cast("str", expected["instrument"])
        exp_dims = cast("dict[str, Any]", expected.get("dimensions") or {})
        candidates = [p for p in points if p[0] == instrument and p[3] == exp_dims]
        assert candidates, (
            f"no {instrument!r} observation with dimensions {exp_dims}; "
            f"recorded: {[(p[0], p[3]) for p in points]}"
        )
        # token.usage asserts the recorded value (from the fixed-usage
        # mock); duration asserts presence + dimensions only (§11.4).
        if "value" in expected:
            assert candidates[0][1] == expected["value"], (
                f"{instrument!r} {exp_dims} value: expected {expected['value']}, got sum {candidates[0][1]}"
            )


# ---------------------------------------------------------------------------
# Proposal 0063 — tool-execution observability fixtures (092-098)
# ---------------------------------------------------------------------------
#
# A calls_tool node enters the with_tool_call instrumentation scope around a
# mock tool (returns -> ToolCallEvent; raises -> ToolCallFailedEvent +
# re-raise). One graph builder serves all three assertion shapes:
# typed-event-collector (092-095), OTel span_tree (096/097), and the Langfuse
# Tool observation tree (098). Dispatch is by which expected.* key appears.


def _make_tool_node_body(spec: Mapping[str, Any]) -> Any:
    from openarmature.observability import with_tool_call

    tool_name = cast("str", spec["tool_name"])
    arguments = cast("dict[str, Any] | None", spec.get("arguments"))
    tool_call_id = cast("str | None", spec.get("tool_call_id"))
    stores_in = cast("str | None", spec.get("stores_result_in"))
    mock = cast("dict[str, Any]", spec["mock_tool"])

    async def body(_state: Any) -> Mapping[str, Any]:
        with with_tool_call(tool_name, arguments, tool_call_id=tool_call_id) as scope:
            raises = cast("dict[str, Any] | None", mock.get("raises"))
            if raises is not None:
                # Synthesize an exception whose class name == error_type
                # so the event captures the fixture's error_type verbatim.
                exc_type = cast("str", raises.get("error_type", "ToolError"))
                exc_cls = type(exc_type, (Exception,), {})
                raise exc_cls(message_for(raises))
            result = mock.get("returns")
            scope.set_result(result)
        return {stores_in: result} if stores_in else {}

    return body


def _make_tool_fixture_llm_body(spec: Mapping[str, Any], provider: Any) -> Any:
    from openarmature.llm import UserMessage

    stores_in = cast("str", spec.get("stores_response_in", "msg"))
    messages = [
        UserMessage(content=cast("str", m["content"]))
        for m in cast("list[dict[str, Any]]", spec.get("messages", []))
        if m.get("role") == "user"
    ]

    async def body(_state: Any) -> Mapping[str, str]:
        response = await provider.complete(messages)
        return {stores_in: response.message.content or ""}

    return body


def _build_tool_graph(case: Mapping[str, Any]) -> tuple[Any, type[Any], list[Any]]:
    """Build a graph whose nodes are calls_tool / calls_llm / update.
    Returns (compiled_graph, state_cls, providers-to-close)."""
    import json

    import httpx

    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider

    from .adapter import build_state_cls

    state_cls = build_state_cls(
        "ToolFixtureState", cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    )
    builder = GraphBuilder(state_cls)
    providers: list[Any] = []
    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    nodes = cast("dict[str, Any]", case["nodes"])
    for node_name, node_spec in nodes.items():
        nd = cast("dict[str, Any]", node_spec)
        if "calls_tool" in nd:
            builder.add_node(node_name, _make_tool_node_body(cast("dict[str, Any]", nd["calls_tool"])))
        elif "calls_llm" in nd:
            provider = OpenAIProvider(
                base_url="http://mock-llm.test",
                model="test-model",
                api_key="test",
                transport=httpx.MockTransport(_handler),
            )
            providers.append(provider)
            builder.add_node(
                node_name, _make_tool_fixture_llm_body(cast("dict[str, Any]", nd["calls_llm"]), provider)
            )
        elif "update" in nd:
            update_block = cast("dict[str, Any]", nd["update"])

            async def _update_body(_s: Any, _payload: dict[str, Any] = update_block) -> dict[str, Any]:
                return dict(_payload)

            builder.add_node(node_name, _update_body)
        else:
            raise AssertionError(f"tool fixture node {node_name!r} has no recognized directive")

    for edge in cast("list[dict[str, str]]", case["edges"]):
        target = END if edge["to"] == "END" else edge["to"]
        builder.add_edge(edge["from"], target)
    builder.set_entry(cast("str", case["entry"]))
    return builder.compile(), state_cls, providers


# The `langfuse_observer:` sub-keys this harness applies. Section 5.5 defines
# more; an unlisted one raises rather than being dropped, because a dropped knob
# and an honoured one look identical from the assertion. Fixture 160 is the case
# in point: every one of its cases sets a non-default `payload_byte_cap`, and an
# adapter that ignored it would keep the 65,536-byte default and emit an
# untruncated message.
_LANGFUSE_OBSERVER_DIRECTIVE_KEYS = ("disable_provider_payload", "payload_byte_cap")


def _langfuse_observer_kwargs(case: Mapping[str, Any]) -> dict[str, Any]:
    """The Langfuse observer construction knobs a case declares."""
    raw = case.get("langfuse_observer")
    # Shape first, and named as a shape problem. A string here would otherwise
    # reach the unknown-key check below, which iterates it into CHARACTERS and
    # reports them as sub-keys, sending a reader to look for a directive spelling
    # that was never the issue.
    assert raw is None or isinstance(raw, Mapping), (
        f"`langfuse_observer` must be a mapping of construction knobs, got {type(raw).__name__}: {raw!r}"
    )
    cfg = cast("dict[str, Any]", raw or {})
    unknown = sorted(set(cfg) - set(_LANGFUSE_OBSERVER_DIRECTIVE_KEYS))
    assert not unknown, (
        f"`langfuse_observer` declares sub-key(s) this harness does not apply: {unknown}. "
        "They would be dropped in silence while the case still reads like coverage."
    )
    kwargs: dict[str, Any] = {}
    if "disable_provider_payload" in cfg:
        kwargs["disable_provider_payload"] = bool(cfg["disable_provider_payload"])
    if "payload_byte_cap" in cfg:
        cap = cfg["payload_byte_cap"]
        # A cap at or below zero cannot produce a truncated value at all, so a
        # case declaring one passes or fails for reasons unrelated to the rule it
        # is testing. No floor at section 5.5.5's 256 is enforced: that is stated
        # as the smallest cap an implementation must ACCEPT, not as a bound on
        # what a fixture may declare.
        assert isinstance(cap, int) and not isinstance(cap, bool) and cap > 0, (
            f"`langfuse_observer.payload_byte_cap` must be a positive integer, got {cap!r}"
        )
        kwargs["payload_byte_cap"] = cap
    return kwargs


# The claims this comparator can evaluate from the emitted value alone.
_METADATA_TRUNCATION_CLAIMS = frozenset({"max_bytes", "marker_pattern", "utf8_valid"})


# Observability section 5.5.5. Three claims, and each exists because the other
# two pass without it. A byte cap alone cannot tell a truncated value from a
# short one. A marker alone cannot tell the right cap from any cap. Both
# together are satisfied by a cut through the middle of a multi-byte sequence,
# which is what `utf8_valid` catches.
def _assert_metadata_truncation(actual: Any, wanted: Mapping[str, Mapping[str, Any]]) -> None:
    """Assert a metadata field was capped.

    Checks each field in ``wanted`` against the claims that field declares.

    All three together are still satisfied by a value that is not the message at
    all. ``prefix_of_full_serialization`` is the claim for that, and it is not
    implemented here: answering it needs the pre-truncation message, which this
    comparator does not receive.
    """
    for field, checks in wanted.items():
        value = cast("dict[str, Any]", actual.metadata).get(field)
        assert isinstance(value, str), (
            f"observation {actual.name!r} metadata.{field}: expected a truncated string, got {value!r}"
        )
        # Encoding is where the section 5.5.5 step 4 failure actually surfaces in
        # a Python adapter. A `str` cannot hold invalid UTF-8, so a cut through a
        # multi-byte sequence does not arrive here as a malformed value; it
        # arrives as a surrogate-bearing string that will not encode. Catching
        # that is what makes `utf8_valid` falsifiable rather than a claim the
        # language satisfies for free.
        try:
            encoded = value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise AssertionError(
                f"observation {actual.name!r} metadata.{field} is not valid UTF-8 after truncation: {exc}"
            ) from exc
        max_bytes = cast("int | None", checks.get("max_bytes"))
        if max_bytes is not None:
            assert len(encoded) <= max_bytes, (
                f"observation {actual.name!r} metadata.{field} is {len(encoded)} bytes, "
                f"over the {max_bytes}-byte cap"
            )
        marker = cast("str | None", checks.get("marker_pattern"))
        if marker is not None:
            assert re.search(marker, value), (
                f"observation {actual.name!r} metadata.{field} carries no truncation marker "
                f"matching {marker!r}: ...{value[-60:]!r}"
            )
        if checks.get("utf8_valid") is True:
            # Section 5.5.5 step 4. A cut inside a multi-byte sequence satisfies
            # the byte cap and produces a value no consumer can decode, so the
            # cap is applied on a code-point boundary rather than on raw bytes.
            assert encoded.decode("utf-8") == value, (
                f"observation {actual.name!r} metadata.{field} is not valid UTF-8 after truncation"
            )
        unimplemented = sorted(set(checks) - _METADATA_TRUNCATION_CLAIMS)
        # `prefix_of_full_serialization` is the one this cannot answer. Deciding
        # whether the kept text is the message's own opening needs the
        # pre-truncation message, which is known where the CASE is built and not
        # here, where only the emitted observation is in scope. Stripping the
        # marker and checking the remainder is non-empty is not that claim: a
        # placeholder carrying a marker passes it, which is the substitution the
        # claim exists to catch. It raises rather than asserting something
        # weaker under a name that promises more.
        assert not unimplemented, (
            f"observation {actual.name!r} metadata.{field} declares truncation claim(s) this "
            f"harness cannot evaluate: {unimplemented}. They would otherwise pass on a weaker "
            "check than their name states."
        )


_LANGFUSE_OBSERVATION_DIRECTIVES = frozenset(
    {
        "children",
        "input",
        "level",
        "metadata",
        "metadata_absent",
        "metadata_truncation",
        "model",
        "name",
        "output",
        "statusMessage",
        "type",
        "usageDetails",
        "usageDetails_absent_keys",
    }
)


def _usage_details_map(usage: Any) -> dict[str, Any]:
    """The ``usageDetails`` map an observation's usage record renders: its
    non-null figures under their camelCase keys, and ``{}`` without a record."""
    # observability §8.4.5 / §8.4.7: only the reported figures render, and an
    # observation with no usage record carries Langfuse's default empty map.
    if usage is None:
        return {}
    figures = {
        "input": usage.input,
        "output": usage.output,
        "total": usage.total,
        "input_cache_read": usage.input_cache_read,
        "input_cache_creation": usage.input_cache_creation,
        "input_cache_creation_1h": usage.input_cache_creation_1h,
        "searchUnits": usage.search_units,
    }
    return {key: value for key, value in figures.items() if value is not None}


def _assert_langfuse_observation_tree(
    trace: Any, expected: list[dict[str, Any]], parent_id: str | None = None
) -> None:
    """Recursively match expected observations against the trace's flat
    observation list (linked by parent_observation_id). type + name are
    matched exactly; level / statusMessage / model / input / output exactly
    when present; usageDetails is subset-matched against the observation's
    usage record; metadata is subset-matched (values honor the
    ``<any-string>`` token via ``_value_matches``)."""
    # Mutable copy: each matched observation is consumed so two
    # same-shape expected siblings can't both bind to one actual.
    remaining = list(trace.children_of(parent_id))
    for exp in expected:
        # An expected block is a chain of ``if "<key>" in exp`` checks, so a key
        # nobody implements is silently skipped: the assertion is dead while
        # still reading like coverage. Fail on an unimplemented directive instead,
        # so a spec-side addition surfaces as a gap rather than a false pass.
        unimplemented = set(exp) - _LANGFUSE_OBSERVATION_DIRECTIVES
        assert not unimplemented, (
            f"langfuse observation {exp.get('name')!r} declares directives this harness does "
            f"not implement: {sorted(unimplemented)}. Implement them in "
            f"_assert_langfuse_observation_tree (and add them to _LANGFUSE_OBSERVATION_DIRECTIVES)."
        )
        exp_type = cast("str", exp["type"])
        exp_name = cast("str | None", exp.get("name"))
        match = next(
            (o for o in remaining if o.type == exp_type and (exp_name is None or o.name == exp_name)),
            None,
        )
        assert match is not None, (
            f"no {exp_type!r} observation named {exp_name!r} under parent {parent_id!r}; "
            f"got {[(o.type, o.name) for o in remaining]}"
        )
        remaining.remove(match)
        if "level" in exp:
            assert match.level == exp["level"], f"{exp_name!r}: level {match.level!r} != {exp['level']!r}"
        if "statusMessage" in exp:
            assert match.status_message == exp["statusMessage"], (
                f"{exp_name!r}: statusMessage {match.status_message!r} != {exp['statusMessage']!r}"
            )
        if "model" in exp:
            assert match.model == exp["model"], f"{exp_name!r}: model {match.model!r} != {exp['model']!r}"
        # conformance-adapter §8.4 (proposal 0127 §1.3 / §1.4): usageDetails
        # matches by the keys it names, and `usageDetails_absent_keys` names
        # keys it must lack.
        usage_map = _usage_details_map(match.usage)
        for uk, uv in cast("dict[str, Any]", exp.get("usageDetails") or {}).items():
            assert uk in usage_map, f"{exp_name!r}: usageDetails lacks {uk!r}: {usage_map!r}"
            assert usage_map[uk] == uv, f"{exp_name!r}: usageDetails.{uk} {usage_map[uk]!r} != {uv!r}"
        for uk in cast("list[str]", exp.get("usageDetails_absent_keys") or []):
            assert uk not in usage_map, f"{exp_name!r}: usageDetails carries {uk!r}: {usage_map!r}"
        if "input" in exp:
            assert match.input == exp["input"], f"{exp_name!r}: input {match.input!r} != {exp['input']!r}"
        if "output" in exp:
            assert match.output == exp["output"], (
                f"{exp_name!r}: output {match.output!r} != {exp['output']!r}"
            )
        for key, val in cast("dict[str, Any]", exp.get("metadata") or {}).items():
            assert _value_matches(match.metadata.get(key), val), (
                f"{exp_name!r}: metadata.{key} {match.metadata.get(key)!r} != {val!r}"
            )
        # `metadata` subset-matches, so a field that MUST NOT be rendered needs
        # its own directive; sibling of the OTel span-level attributes_absent.
        for absent_key in cast("list[str]", exp.get("metadata_absent") or []):
            assert absent_key not in match.metadata, (
                f"{exp_name!r}: metadata[{absent_key!r}] MUST NOT be present; "
                f"found {match.metadata[absent_key]!r}"
            )
        if "metadata_truncation" in exp:
            _assert_metadata_truncation(match, cast("dict[str, Any]", exp["metadata_truncation"]))
        children = cast("list[dict[str, Any]] | None", exp.get("children"))
        # `children: []` asserts a leaf, so an empty list recurses too.
        if children is not None:
            _assert_langfuse_observation_tree(trace, children, parent_id=match.id)
    # Every observation under this parent must be accounted for. Leaving
    # leftovers unasserted lets an unexpected observation ride silently, the
    # same shape as an unimplemented directive being skipped.
    assert not remaining, (
        f"unexpected Langfuse observations under parent {parent_id!r}: "
        f"{[(o.type, o.name) for o in remaining]}"
    )


async def _run_tool_fixture(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        try:
            await _run_tool_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


async def _run_tool_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import NodeException
    from openarmature.observability.langfuse import InMemoryLangfuseClient, LangfuseObserver

    from .harness.llm_attribute_assertions import (
        assert_attribute_does_not_contain,
        assert_attribute_parses_as_messages,
        assert_attribute_parses_as_object,
        assert_attribute_truncation,
        assert_attributes_absent,
    )

    expected = cast("dict[str, Any]", case["expected"])
    expected_error = cast("dict[str, Any] | None", case.get("expected_error"))
    graph, state_cls, providers = _build_tool_graph(case)
    state = _make_state_instance(case, state_cls)

    collectors: dict[str, _TypedEventCollector] = {}
    exporter: Any = None
    otel_observer: Any = None
    langfuse_client: Any = None
    if "observers" in expected:
        collectors, _ = _parse_typed_observers(case)
        for collector in collectors.values():
            graph.attach_observer(collector)
    if "span_tree" in expected:
        exporter = InMemorySpanExporter()
        otel_kwargs: dict[str, Any] = {
            "span_processor": SimpleSpanProcessor(exporter),
            **_observer_kwargs_for_case(case),
        }
        otel_observer = OTelObserver(**otel_kwargs)
        graph.attach_observer(otel_observer)
    if "langfuse_trace" in expected:
        langfuse_client = InMemoryLangfuseClient()
        lf_kwargs: dict[str, Any] = {"client": langfuse_client}
        if "disable_provider_payload" in case:
            lf_kwargs["disable_provider_payload"] = bool(case["disable_provider_payload"])
        # A per-observer block overrides the shared top-level flag, so a fixture
        # can drive the two observers at different postures; mirrors the
        # embedding and rerank runners.
        lf_kwargs.update(_langfuse_observer_kwargs(case))
        graph.attach_observer(LangfuseObserver(**lf_kwargs))

    # Section 8.4.2 puts the caller set on every observation, Tool included.
    # The observer maps it; without passing it here there is nothing to map,
    # which is what fixture 098's caller-set assertions arrive to catch.
    caller_metadata = cast("dict[str, Any] | None", case.get("caller_metadata"))
    try:
        if expected_error is not None:
            with pytest.raises(NodeException):
                await graph.invoke(state, metadata=caller_metadata)
        else:
            await graph.invoke(state, metadata=caller_metadata)
        await graph.drain()
    finally:
        for provider in providers:
            await provider.aclose()
        if otel_observer is not None:
            otel_observer.shutdown()

    if "observers" in expected:
        for obs_name, obs_spec in cast("dict[str, Any]", expected["observers"]).items():
            _assert_observer_expectations(obs_name, collectors[obs_name], cast("dict[str, Any]", obs_spec))
    if "span_tree" in expected and exporter is not None:
        _check_payload_span_tree(
            exporter.get_finished_spans(),
            cast("list[dict[str, Any]]", expected["span_tree"]),
            full_input_serialization=None,
            assert_attributes_absent=assert_attributes_absent,
            assert_attribute_parses_as_messages=assert_attribute_parses_as_messages,
            assert_attribute_parses_as_object=assert_attribute_parses_as_object,
            assert_attribute_does_not_contain=assert_attribute_does_not_contain,
            assert_attribute_truncation=assert_attribute_truncation,
        )
    if "langfuse_trace" in expected and langfuse_client is not None:
        assert len(langfuse_client.traces) == 1, (
            f"expected 1 Langfuse trace; got {sorted(langfuse_client.traces)}"
        )
        trace = next(iter(langfuse_client.traces.values()))
        _assert_langfuse_observation_tree(
            trace, cast("list[dict[str, Any]]", expected["langfuse_trace"].get("observations") or [])
        )


# ---------------------------------------------------------------------------
# Proposal 0059 — embedding observability fixtures (074-083, 137)
# ---------------------------------------------------------------------------
#
# A calls_embed node constructs an OpenAIEmbeddingProvider on an
# httpx.MockTransport built from the fixture's mock_embedding block and awaits
# provider.embed(inputs) INSIDE the node body, so the calling-node ContextVars
# are set and the EmbeddingEvent / EmbeddingFailedEvent flow through the
# observer queue. One graph builder serves all three assertion shapes:
# typed-event-collector (074-081), OTel span_tree (082), and the Langfuse
# Embedding observation tree (083 / 137). Dispatch is by which expected.* key
# appears, mirroring the tool path (_run_tool_case).


def _raise_mock_provider_error(
    spec_resp: Mapping[str, Any],
    classify: Callable[[Any], Any],
) -> None:
    """Honour a ``raises`` sub-directive on a mock_embedding / mock_rerank entry."""
    # Proposal 0107 (conformance-adapter §5.15), the retrieval analogue of the
    # tool path's `mock_tool: {raises: {...}}`. Fixtures 137 / 138 can only assert
    # error_type / error_message by FORMAT, because both are impl-derived: the
    # class name comes from whichever exception the provider's own classifier
    # picked, and the message from the vendor body. `raises` supplies literal
    # values so 150 / 151 can assert them exactly.
    #
    # The category must still come from `status`. So rather than restate the
    # status-to-category table here, which would silently drift from src, run the
    # REAL classifier on a probe response of that status and subclass whatever it
    # returns. `error_category` on the event reads `exc.category`, which the
    # subclass inherits, while `error_type` reads `type(exc).__name__` and
    # `error_message` reads `str(exc)`, which the rename and the message supply.
    #
    # Raised from inside the mock transport, which works because the exception is
    # an LlmProviderError rather than an httpx.HTTPError: the provider's
    # `except httpx.HTTPError` around the post does not catch it, so it reaches
    # the `except LlmProviderError` that builds the failure event.
    import json

    import httpx

    raises = spec_resp.get("raises")
    if not isinstance(raises, Mapping):
        return
    raises_map = cast("Mapping[str, Any]", raises)
    status = int(spec_resp.get("status", 500))
    probe = httpx.Response(
        status,
        content=json.dumps(spec_resp.get("body") or {}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    classified = cast("Exception", classify(probe))
    error_type = cast("str", raises_map.get("error_type") or type(classified).__name__)
    renamed: type[Exception] = type(error_type, (type(classified),), {})
    raise renamed(message_for(raises_map))


def _embedding_model_from_first_response(case: Mapping[str, Any]) -> str | None:
    """Return the ``model`` on the first ``mock_embedding`` response body, so
    the provider binds to the model the fixture's expected event reports."""
    responses = cast("list[dict[str, Any]] | None", case.get("mock_embedding")) or []
    body = cast("dict[str, Any] | None", responses[0].get("body")) if responses else None
    model = (body or {}).get("model")
    if isinstance(model, str):
        return model
    # A failure-path fixture (154) has no response body to carry a model, so bind
    # to the one its expected metric dimensions report instead. Without this the
    # provider binds to the harness default and every dimension match fails on a
    # model name the fixture never mentions.
    expected = cast("dict[str, Any]", case.get("expected") or {})
    for point in cast("list[dict[str, Any]]", expected.get("metrics") or []):
        dims = cast("dict[str, Any]", point.get("dimensions") or {})
        declared = dims.get("gen_ai.request.model")
        if isinstance(declared, str):
            return declared
    return None


def _build_embedding_runtime_config(config_spec: Mapping[str, Any] | None) -> Any:
    """Build an EmbeddingRuntimeConfig from a ``calls_embed.config`` block
    (fixture 079: ``dimensions``), or None when absent."""
    if not config_spec:
        return None
    from openarmature.retrieval import EmbeddingRuntimeConfig

    return EmbeddingRuntimeConfig(**dict(config_spec))


def _make_embedding_node_body(node_spec: Mapping[str, Any], provider: Any, case: Mapping[str, Any]) -> Any:
    calls_embed = cast("dict[str, Any]", node_spec["calls_embed"])
    stores_in = cast("str | None", calls_embed.get("stores_response_in"))
    config = _build_embedding_runtime_config(cast("dict[str, Any] | None", calls_embed.get("config")))
    # A node may render a prompt first (081, RAG retrieval): the rendered
    # PromptResult is stamped active for the embed() call and supplies the
    # input text (one-element list) when input_from_rendered_prompt is set.
    renders_prompt_name = cast("str | None", node_spec.get("renders_prompt"))
    prompt_result = _render_prompt_result(case, renders_prompt_name) if renders_prompt_name else None
    input_from_rendered = bool(calls_embed.get("input_from_rendered_prompt", False))
    explicit_input = cast("list[str] | None", calls_embed.get("input"))

    async def body(_state: Any) -> Mapping[str, Any]:
        if input_from_rendered and prompt_result is not None:
            inputs = [cast("str", prompt_result.messages[0].content)]
        else:
            inputs = list(explicit_input or [])
        if prompt_result is not None:
            from openarmature.prompts import with_active_prompt

            with with_active_prompt(prompt_result):
                response = await provider.embed(inputs, config=config)
        else:
            response = await provider.embed(inputs, config=config)
        return {stores_in: response.model_dump()} if stores_in else {}

    return body


def _build_embedding_graph(
    case: Mapping[str, Any],
    *,
    populate_caller_metadata: bool,
) -> tuple[Any, type[Any], list[Any]]:
    """Build a graph whose nodes are calls_embed. Every embed node gets its own
    OpenAIEmbeddingProvider sharing one MockTransport that replays the case's
    ``mock_embedding`` queue in order (077 has two embed nodes in series).
    Returns (compiled_graph, state_cls, providers-to-close)."""
    import json

    import httpx

    from openarmature.graph import END, GraphBuilder
    from openarmature.retrieval import OpenAIEmbeddingProvider
    from openarmature.retrieval.providers.openai import _classify_embedding_http_error

    from .adapter import build_state_cls

    state_cls = build_state_cls(
        "EmbeddingFixtureState", cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    )
    builder = GraphBuilder(state_cls)
    providers: list[Any] = []
    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_embedding") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_embedding queue exhausted")
        spec_resp = mock_responses.pop(0)
        _raise_mock_provider_error(spec_resp, _classify_embedding_http_error)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    transport = httpx.MockTransport(_handler)
    bound_model = _embedding_model_from_first_response(case) or "text-embedding-test"

    nodes = cast("dict[str, Any]", case["nodes"])
    for node_name, node_spec in nodes.items():
        nd = cast("dict[str, Any]", node_spec)
        if "calls_embed" not in nd:
            raise AssertionError(f"embedding fixture node {node_name!r} has no calls_embed directive")
        provider = OpenAIEmbeddingProvider(
            base_url="http://mock-embed.test",
            model=bound_model,
            api_key="test",
            transport=transport,
            populate_caller_metadata=populate_caller_metadata,
        )
        providers.append(provider)
        builder.add_node(node_name, _make_embedding_node_body(nd, provider, case))

    for edge in cast("list[dict[str, str]]", case["edges"]):
        target = END if edge["to"] == "END" else edge["to"]
        builder.add_edge(edge["from"], target)
    builder.set_entry(cast("str", case["entry"]))
    return builder.compile(), state_cls, providers


async def _run_embedding_fixture(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        try:
            await _run_embedding_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


async def _run_embedding_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import NodeException
    from openarmature.observability.langfuse import InMemoryLangfuseClient, LangfuseObserver

    from .harness.llm_attribute_assertions import (
        assert_attribute_does_not_contain,
        assert_attribute_parses_as_messages,
        assert_attribute_parses_as_object,
        assert_attribute_truncation,
        assert_attributes_absent,
    )

    expected = cast("dict[str, Any]", case["expected"])
    expected_error = cast("dict[str, Any] | None", case.get("expected_error"))
    # The provider's caller-metadata snapshot is opt-in via the collector's
    # include_caller_metadata flag (none of 074-083 set it, so the events carry
    # caller_invocation_metadata=None, matching the fixtures' null assertion).
    collectors, populate_caller_metadata = _parse_typed_observers(case)
    graph, state_cls, providers = _build_embedding_graph(
        case, populate_caller_metadata=populate_caller_metadata
    )
    state = _make_state_instance(case, state_cls)

    exporter: Any = None
    otel_observer: Any = None
    langfuse_client: Any = None
    metrics_observer: Any = None
    reader: Any = None
    if "observers" in expected:
        for collector in collectors.values():
            graph.attach_observer(collector)
    if "span_tree" in expected:
        exporter = InMemorySpanExporter()
        otel_kwargs: dict[str, Any] = {
            "span_processor": SimpleSpanProcessor(exporter),
            **_observer_kwargs_for_case(case),
        }
        otel_observer = OTelObserver(**otel_kwargs)
        graph.attach_observer(otel_observer)
    if "langfuse_trace" in expected:
        langfuse_client = InMemoryLangfuseClient()
        lf_kwargs: dict[str, Any] = {"client": langfuse_client}
        lf_kwargs.update(_langfuse_observer_kwargs(case))
        graph.attach_observer(LangfuseObserver(**lf_kwargs))
    if "metrics" in expected:
        # §11 embedding metrics (proposal 0067, fixtures 089/143): a metrics
        # observer with a private MeterProvider + InMemoryMetricReader (the §6.9
        # capture primitive), mirroring _run_metrics_case for the LLM path.
        from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        metrics_observer = OTelObserver(
            span_processor=SimpleSpanProcessor(InMemorySpanExporter()),
            enable_metrics=bool(case.get("enable_metrics", False)),
            meter_provider=SdkMeterProvider(metric_readers=[reader]),
        )
        graph.attach_observer(metrics_observer)

    try:
        if expected_error is not None:
            with pytest.raises(NodeException):
                await graph.invoke(state)
        else:
            await graph.invoke(state)
        await graph.drain()
    finally:
        for provider in providers:
            await provider.aclose()
        if otel_observer is not None:
            otel_observer.shutdown()
        if metrics_observer is not None:
            metrics_observer.shutdown()

    if "observers" in expected:
        for obs_name, obs_spec in cast("dict[str, Any]", expected["observers"]).items():
            _assert_observer_expectations(obs_name, collectors[obs_name], cast("dict[str, Any]", obs_spec))
    if "span_tree" in expected and exporter is not None:
        _check_payload_span_tree(
            exporter.get_finished_spans(),
            cast("list[dict[str, Any]]", expected["span_tree"]),
            full_input_serialization=None,
            assert_attributes_absent=assert_attributes_absent,
            assert_attribute_parses_as_messages=assert_attribute_parses_as_messages,
            assert_attribute_parses_as_object=assert_attribute_parses_as_object,
            assert_attribute_does_not_contain=assert_attribute_does_not_contain,
            assert_attribute_truncation=assert_attribute_truncation,
        )
    if "langfuse_trace" in expected and langfuse_client is not None:
        assert len(langfuse_client.traces) == 1, (
            f"expected 1 Langfuse trace; got {sorted(langfuse_client.traces)}"
        )
        trace = next(iter(langfuse_client.traces.values()))
        _assert_langfuse_observation_tree(
            trace, cast("list[dict[str, Any]]", expected["langfuse_trace"].get("observations") or [])
        )
    if "metrics" in expected and reader is not None:
        points = _collect_metric_points(reader)
        _assert_metric_points(points, cast("list[dict[str, Any]]", expected.get("metrics") or []))
        _assert_embedding_metrics_invariants(case, points)


def _assert_embedding_metrics_invariants(
    case: Mapping[str, Any],
    points: Sequence[tuple[str, float, int, dict[str, Any]]],
) -> None:
    # Named invariants from the embedding-metrics fixtures (proposal 0067):
    # 089 (usage) asserts the token observation is input-only (no output); 143
    # (no usage) asserts the duration metric records but NO token.usage. The
    # metrics: list asserts presence; these cover the "no observation" and
    # "input-only" claims it cannot express. Fail loudly on an unmapped name.
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    _known = {
        "no_token_usage_observation_when_usage_absent",
        "duration_recorded_when_usage_absent",
        "embedding_records_input_token_only",
        "no_output_token_observation_for_embedding",
        # 154: the failure-path counterpart of 089 / 143.
        "errored_embedding_records_duration_with_error_type",
        "no_token_usage_observation_on_failure",
    }
    unknown = set(invariants) - _known
    assert not unknown, f"unhandled embedding-metrics invariant(s): {sorted(unknown)}"
    token_points = [p for p in points if p[0] == "openarmature.gen_ai.client.token.usage"]
    duration_points = [p for p in points if p[0] == "openarmature.gen_ai.client.operation.duration"]
    input_token_points = [p for p in token_points if p[3].get("openarmature.gen_ai.token.type") == "input"]
    output_token_points = [p for p in token_points if p[3].get("openarmature.gen_ai.token.type") == "output"]
    if invariants.get("no_token_usage_observation_when_usage_absent"):
        assert not token_points, (
            f"no-usage embedding MUST record no token.usage observation; got {token_points}"
        )
    if invariants.get("duration_recorded_when_usage_absent"):
        assert duration_points, "no-usage embedding MUST still record operation.duration"
    if invariants.get("embedding_records_input_token_only"):
        assert input_token_points and not output_token_points, (
            "embedding token.usage MUST record input only; "
            f"input={input_token_points} output={output_token_points}"
        )
    if invariants.get("no_output_token_observation_for_embedding"):
        assert not output_token_points, (
            f"embedding MUST record no output token observation; got {output_token_points}"
        )
    if invariants.get("errored_embedding_records_duration_with_error_type"):
        # The §11 baseline survives the failure, carrying the §7 category. Both
        # halves matter: a duration that records without error.type would lose
        # the only dimension distinguishing a failed call from a slow one.
        assert duration_points, "a failed embedding MUST still record operation.duration"
        assert all(p[3].get("error.type") for p in duration_points), (
            f"a failed embedding's duration MUST carry error.type; got {duration_points}"
        )
    if invariants.get("no_token_usage_observation_on_failure"):
        assert not token_points, (
            f"a failed embedding received no response, so it MUST record no token.usage "
            f"observation; got {token_points}"
        )


# A calls_rerank node constructs a CohereRerankProvider on an httpx.MockTransport
# built from the fixture's mock_rerank block and awaits provider.rerank(query,
# documents) INSIDE the node body, so the calling-node ContextVars are set and
# the RerankEvent / RerankFailedEvent flow through the observer queue. One graph
# builder serves all three assertion shapes: typed-event-collector (099-106),
# OTel span_tree (107 / 141), and the Langfuse Retriever observation tree
# (108 / 138 / 142). Dispatch is by which expected.* key appears, mirroring the
# embedding path (_run_embedding_case).


def _rerank_model_from_first_response(case: Mapping[str, Any]) -> str | None:
    """Return the ``model`` on the first ``mock_rerank`` response body, so the
    provider binds to the model the fixture's expected event reports. Failure
    fixtures return an error body with no model, so this falls back to None."""
    responses = cast("list[dict[str, Any]] | None", case.get("mock_rerank")) or []
    if not responses:
        return None
    body = cast("dict[str, Any] | None", responses[0].get("body")) or {}
    model = body.get("model")
    return model if isinstance(model, str) else None


def _build_rerank_runtime_config(config_spec: Mapping[str, Any] | None) -> Any:
    """Build a RerankRuntimeConfig from a ``calls_rerank.config`` block
    (fixture 104: ``return_documents``), or None when absent."""
    if not config_spec:
        return None
    from openarmature.retrieval import RerankRuntimeConfig

    return RerankRuntimeConfig(**dict(config_spec))


def _make_rerank_node_body(node_spec: Mapping[str, Any], provider: Any, case: Mapping[str, Any]) -> Any:
    calls_rerank = cast("dict[str, Any]", node_spec["calls_rerank"])
    stores_in = cast("str | None", calls_rerank.get("stores_response_in"))
    config = _build_rerank_runtime_config(cast("dict[str, Any] | None", calls_rerank.get("config")))
    top_k = cast("int | None", calls_rerank.get("top_k"))
    documents = list(cast("list[str]", calls_rerank.get("documents") or []))
    # A node may render a query prompt first (106, RAG retrieval): the rendered
    # PromptResult is stamped active for the rerank() call and supplies the
    # query when query_from_rendered_prompt is set.
    renders_prompt_name = cast("str | None", node_spec.get("renders_prompt"))
    prompt_result = _render_prompt_result(case, renders_prompt_name) if renders_prompt_name else None
    query_from_rendered = bool(calls_rerank.get("query_from_rendered_prompt", False))
    explicit_query = cast("str | None", calls_rerank.get("query"))

    async def body(_state: Any) -> Mapping[str, Any]:
        if query_from_rendered and prompt_result is not None:
            query = cast("str", prompt_result.messages[0].content)
        else:
            query = explicit_query or ""
        if prompt_result is not None:
            from openarmature.prompts import with_active_prompt

            with with_active_prompt(prompt_result):
                response = await provider.rerank(query, documents, top_k=top_k, config=config)
        else:
            response = await provider.rerank(query, documents, top_k=top_k, config=config)
        return {stores_in: response.model_dump()} if stores_in else {}

    return body


def _build_rerank_graph(
    case: Mapping[str, Any],
    *,
    populate_caller_metadata: bool,
) -> tuple[Any, type[Any], list[Any]]:
    """Build a graph whose nodes are calls_rerank. Every rerank node gets its
    own CohereRerankProvider sharing one MockTransport that replays the case's
    ``mock_rerank`` queue in order (102 has two rerank nodes in series).
    Returns (compiled_graph, state_cls, providers-to-close)."""
    import json

    import httpx

    from openarmature.graph import END, GraphBuilder
    from openarmature.retrieval import CohereRerankProvider
    from openarmature.retrieval.providers.cohere import _classify_cohere_http_error

    from .adapter import build_state_cls

    state_cls = build_state_cls(
        "RerankFixtureState", cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    )
    builder = GraphBuilder(state_cls)
    providers: list[Any] = []
    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_rerank") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_rerank queue exhausted")
        spec_resp = mock_responses.pop(0)
        _raise_mock_provider_error(spec_resp, _classify_cohere_http_error)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    transport = httpx.MockTransport(_handler)
    bound_model = _rerank_model_from_first_response(case) or "rerank-test"

    nodes = cast("dict[str, Any]", case["nodes"])
    for node_name, node_spec in nodes.items():
        nd = cast("dict[str, Any]", node_spec)
        if "calls_rerank" not in nd:
            raise AssertionError(f"rerank fixture node {node_name!r} has no calls_rerank directive")
        provider = CohereRerankProvider(
            base_url="http://mock-rerank.test",
            model=bound_model,
            api_key="test",
            transport=transport,
            populate_caller_metadata=populate_caller_metadata,
        )
        providers.append(provider)
        builder.add_node(node_name, _make_rerank_node_body(nd, provider, case))

    for edge in cast("list[dict[str, str]]", case["edges"]):
        target = END if edge["to"] == "END" else edge["to"]
        builder.add_edge(edge["from"], target)
    builder.set_entry(cast("str", case["entry"]))
    return builder.compile(), state_cls, providers


async def _run_rerank_fixture(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        try:
            await _run_rerank_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case.get('name')!r}: {e}") from e


async def _run_rerank_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from openarmature.graph import NodeException
    from openarmature.observability.langfuse import InMemoryLangfuseClient, LangfuseObserver

    from .harness.llm_attribute_assertions import (
        assert_attribute_does_not_contain,
        assert_attribute_parses_as_messages,
        assert_attribute_parses_as_object,
        assert_attribute_truncation,
        assert_attributes_absent,
    )

    expected = cast("dict[str, Any]", case["expected"])
    expected_error = cast("dict[str, Any] | None", case.get("expected_error"))
    collectors, populate_caller_metadata = _parse_typed_observers(case)
    graph, state_cls, providers = _build_rerank_graph(case, populate_caller_metadata=populate_caller_metadata)
    state = _make_state_instance(case, state_cls)

    exporter: Any = None
    otel_observer: Any = None
    langfuse_client: Any = None
    metrics_observer: Any = None
    reader: Any = None
    if "observers" in expected:
        for collector in collectors.values():
            graph.attach_observer(collector)
    if "span_tree" in expected:
        exporter = InMemorySpanExporter()
        otel_kwargs: dict[str, Any] = {
            "span_processor": SimpleSpanProcessor(exporter),
            **_observer_kwargs_for_case(case),
        }
        otel_observer = OTelObserver(**otel_kwargs)
        graph.attach_observer(otel_observer)
    if "langfuse_trace" in expected:
        langfuse_client = InMemoryLangfuseClient()
        lf_kwargs: dict[str, Any] = {"client": langfuse_client}
        lf_kwargs.update(_langfuse_observer_kwargs(case))
        graph.attach_observer(LangfuseObserver(**lf_kwargs))
    if "metrics" in expected:
        # §11 rerank metrics (proposals 0067 + 0060, fixture 109): a metrics
        # observer with a private MeterProvider + InMemoryMetricReader, mirroring
        # the embedding-metrics path in _run_embedding_case.
        from opentelemetry.sdk.metrics import MeterProvider as SdkMeterProvider
        from opentelemetry.sdk.metrics.export import InMemoryMetricReader

        reader = InMemoryMetricReader()
        metrics_observer = OTelObserver(
            span_processor=SimpleSpanProcessor(InMemorySpanExporter()),
            enable_metrics=bool(case.get("enable_metrics", False)),
            meter_provider=SdkMeterProvider(metric_readers=[reader]),
        )
        graph.attach_observer(metrics_observer)

    try:
        if expected_error is not None:
            with pytest.raises(NodeException):
                await graph.invoke(state)
        else:
            await graph.invoke(state)
        await graph.drain()
    finally:
        for provider in providers:
            await provider.aclose()
        if otel_observer is not None:
            otel_observer.shutdown()
        if metrics_observer is not None:
            metrics_observer.shutdown()

    if "observers" in expected:
        for obs_name, obs_spec in cast("dict[str, Any]", expected["observers"]).items():
            _assert_observer_expectations(obs_name, collectors[obs_name], cast("dict[str, Any]", obs_spec))
    if "span_tree" in expected and exporter is not None:
        _check_payload_span_tree(
            exporter.get_finished_spans(),
            cast("list[dict[str, Any]]", expected["span_tree"]),
            full_input_serialization=None,
            assert_attributes_absent=assert_attributes_absent,
            assert_attribute_parses_as_messages=assert_attribute_parses_as_messages,
            assert_attribute_parses_as_object=assert_attribute_parses_as_object,
            assert_attribute_does_not_contain=assert_attribute_does_not_contain,
            assert_attribute_truncation=assert_attribute_truncation,
        )
    if "langfuse_trace" in expected and langfuse_client is not None:
        assert len(langfuse_client.traces) == 1, (
            f"expected 1 Langfuse trace; got {sorted(langfuse_client.traces)}"
        )
        trace = next(iter(langfuse_client.traces.values()))
        _assert_langfuse_observation_tree(
            trace, cast("list[dict[str, Any]]", expected["langfuse_trace"].get("observations") or [])
        )
    if "metrics" in expected and reader is not None:
        points = _collect_metric_points(reader)
        _assert_metric_points(points, cast("list[dict[str, Any]]", expected.get("metrics") or []))
        _assert_rerank_metrics_invariants(case, points)


def _assert_rerank_metrics_invariants(
    case: Mapping[str, Any],
    points: Sequence[tuple[str, float, int, dict[str, Any]]],
) -> None:
    # Named invariants from the rerank-metrics fixture 109 (proposals 0067 +
    # 0060): input token recorded only when input_tokens is reported (never for
    # search_units), operation dim "rerank", duration on every call incl. a
    # failure carrying error.type, no token.usage on failure. Fail loudly on an
    # unmapped name.
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    _known = {
        "rerank_records_input_token_when_reported",
        "rerank_operation_dimension_is_rerank",
        "no_token_usage_observation_when_search_units_only",
        "duration_recorded_for_rerank",
        "errored_rerank_records_duration_with_error_type",
        "no_token_usage_observation_on_failure",
    }
    unknown = set(invariants) - _known
    assert not unknown, f"unhandled rerank-metrics invariant(s): {sorted(unknown)}"
    token_points = [p for p in points if p[0] == "openarmature.gen_ai.client.token.usage"]
    duration_points = [p for p in points if p[0] == "openarmature.gen_ai.client.operation.duration"]
    input_token_points = [p for p in token_points if p[3].get("openarmature.gen_ai.token.type") == "input"]
    if invariants.get("rerank_records_input_token_when_reported"):
        assert input_token_points, (
            "rerank MUST record an input token.usage observation when input_tokens is reported"
        )
    if invariants.get("rerank_operation_dimension_is_rerank"):
        assert points and all(p[3].get("openarmature.gen_ai.operation") == "rerank" for p in points), (
            "all rerank metric points MUST carry operation=rerank; "
            f"got {[p[3].get('openarmature.gen_ai.operation') for p in points]}"
        )
    if invariants.get("no_token_usage_observation_when_search_units_only"):
        assert not token_points, f"search_units-only rerank MUST record no token.usage; got {token_points}"
    if invariants.get("duration_recorded_for_rerank"):
        assert duration_points, "rerank MUST record an operation.duration observation"
    if invariants.get("errored_rerank_records_duration_with_error_type"):
        assert any(p[3].get("error.type") for p in duration_points), (
            "errored rerank MUST record a duration observation carrying error.type"
        )
    if invariants.get("no_token_usage_observation_on_failure"):
        assert not token_points, f"failed rerank MUST record no token.usage; got {token_points}"


# ---------------------------------------------------------------------------
# Proposal 0049 — typed LlmCompletionEvent fixtures (050-056)
# ---------------------------------------------------------------------------
#
# Activates the seven 050-056 conformance fixtures introduced by spec
# proposal 0049. The fixtures exercise the typed event variant on the
# observer event union: dispatch shape, type-discrimination filtering,
# the OPTIONAL caller_invocation_metadata opt-in, the success-only
# scope, fan_out_index + branch_name population, and strict-serial
# arrival ordering.
#
# Harness directives introduced:
#   - ``typed_observers`` at the case top level — list of observer
#     definitions with ``kind: typed_event_collector`` plus optional
#     flags (``filter_event_type``, ``include_caller_metadata``,
#     ``retains_arrival_order``).
#   - ``caller_metadata`` at the case top level — a mapping passed to
#     ``graph.invoke(metadata=...)`` for the run.
#   - Assertion shapes under ``expected.observers.<name>``:
#     ``contains_event``, ``contains_exactly_one_event_of_type``,
#     ``contains_event_of_type``, ``contains_exactly_n_events_of_type``,
#     ``does_not_contain_event_of_type``,
#     ``captured_event_field_values_cover``,
#     ``every_captured_event_has``, ``relative_order_of_events_matching``.


def _mock_model_from_first_response(case: Mapping[str, Any]) -> str | None:
    """Return the ``model`` declared on the first ``mock_llm`` response
    body (if any). Used to bind the test provider to the same model
    the fixture's expected events report.
    """
    responses = cast("list[dict[str, Any]] | None", case.get("mock_llm")) or []
    if not responses:
        return None
    body = cast("dict[str, Any] | None", responses[0].get("body")) or {}
    model = body.get("model")
    return model if isinstance(model, str) else None


class _TypedEventCollector:
    """Observer adapter that captures events for fixture introspection.

    Implements the Observer protocol. Appends every event to an
    internal list. When ``filter_event_type`` is set, only events
    whose class name matches are captured; ``None`` captures every
    event (preserves cross-event-type arrival order). The
    ``include_caller_metadata`` directive on the fixture YAML is
    consumed at parse time to set the provider's
    ``populate_caller_metadata`` knob and is not threaded through
    the collector instance. ``retains_arrival_order`` is checked at
    parse time and must be true, since the collector keeps events in
    arrival order.
    """

    def __init__(self, *, filter_event_type: str | None = None) -> None:
        self.filter_event_type = filter_event_type
        self.events: list[Any] = []

    async def __call__(self, event: Any) -> None:
        # LlmRetryAttemptEvent is python-internal (it drives the OTel
        # per-attempt span surface), not a spec-normative observer
        # event, so the conformance collector excludes it from the
        # captured stream that spec fixtures assert against.
        from openarmature.graph import LlmRetryAttemptEvent  # noqa: PLC0415

        if isinstance(event, LlmRetryAttemptEvent):
            return
        if self.filter_event_type is not None:
            if type(event).__name__ != self.filter_event_type:
                return
        self.events.append(event)


def _parse_typed_observers(
    case: Mapping[str, Any],
) -> tuple[dict[str, _TypedEventCollector], bool]:
    """Parse the ``typed_observers`` directive into a name → collector
    mapping plus the aggregate ``populate_caller_metadata`` flag for
    the provider (True when ANY collector's ``include_caller_metadata``
    flag is set).
    """
    raw = cast("list[dict[str, Any]] | None", case.get("typed_observers")) or []
    collectors: dict[str, _TypedEventCollector] = {}
    populate_caller_metadata = False
    for entry in raw:
        name = cast("str", entry["name"])
        kind = cast("str", entry.get("kind", "typed_event_collector"))
        assert kind == "typed_event_collector", f"unsupported typed_observer kind: {kind!r}"
        # The collector appends, so arrival order is the only order it can keep.
        assert entry.get("retains_arrival_order", True) is True, (
            f"typed_observer {name!r}: the collector cannot drop arrival order"
        )
        collectors[name] = _TypedEventCollector(
            filter_event_type=cast("str | None", entry.get("filter_event_type")),
        )
        if bool(entry.get("include_caller_metadata", False)):
            populate_caller_metadata = True
    return collectors, populate_caller_metadata


def _build_simple_llm_graph(
    case: Mapping[str, Any],
    *,
    populate_caller_metadata: bool,
    model: str | None = None,
) -> tuple[Any, type[Any], Any]:
    """Build a single-node graph that calls the LLM provider against a
    mock transport. Matches the simple entry → ask → END pattern used
    by fixtures 050, 051, 052, 053, 056. Returns ``(compiled_graph,
    state_cls, provider)`` — the caller owns the provider's lifecycle
    and MUST call ``await provider.aclose()`` after invoke completes
    to release the underlying httpx.AsyncClient connection pool.
    """
    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider

    from .adapter import build_state_cls

    transport = _make_mock_transport(case)
    state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    state_cls = build_state_cls("LlmTypedFixtureState", state_fields)

    nodes = cast("dict[str, Any]", case["nodes"])
    entry_name = cast("str", case["entry"])
    node_spec = cast("dict[str, Any]", nodes[entry_name])
    calls_llm_spec = cast("dict[str, Any]", node_spec["calls_llm"])
    stores_in = cast("str", calls_llm_spec.get("stores_response_in", "msg"))

    # Bind the provider to the request-side model. Priority: the node's
    # declared ``calls_llm.model`` (the requested identifier per spec
    # §5.5.7 -- 068 needs this to differ from the provider-returned
    # response_model), else the model the first mock response reports
    # (050-056 path), else a default.
    # A caller-supplied `model` sits BELOW the fixture's own declaration and above
    # the mock fallback. Fixtures asserting that `gen_ai.request.model` and
    # `gen_ai.response.model` DIFFER (144, 149) declare no `calls_llm.model`, so
    # the mock fallback would bind the request model to the response model and
    # collapse the distinction they exist to draw; `_run_llm_payload_case`, which
    # drives 144, resolves that by hardcoding "test-model", and this parameter is
    # the same convention made reusable. It must NOT outrank `calls_llm.model`:
    # a driver's blanket default would then silently replace a request model a
    # case declared, and any case not pinning the model attribute stays green.
    bound_model = (
        cast("str | None", calls_llm_spec.get("model"))
        or model
        or _mock_model_from_first_response(case)
        or "test-model"
    )
    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model=bound_model,
        api_key="test",
        transport=transport,
        populate_caller_metadata=populate_caller_metadata,
    )

    runtime_config = _build_runtime_config(cast("dict[str, Any] | None", calls_llm_spec.get("config")))

    # A node may render a prompt before the call (064): the rendered
    # PromptResult is stamped active for the complete() call and supplies
    # the messages when the node declares none explicitly.
    renders_prompt_name = cast("str | None", node_spec.get("renders_prompt"))
    prompt_result = _render_prompt_result(case, renders_prompt_name) if renders_prompt_name else None

    messages_spec = cast("list[dict[str, str]]", calls_llm_spec.get("messages", []))
    if messages_spec:
        messages = _materialize_typed_messages(messages_spec)
    elif prompt_result is not None:
        messages = list(prompt_result.messages)
    else:
        messages = []

    response_schema = cast("dict[str, Any] | None", calls_llm_spec.get("response_schema"))
    tools = _tools_from_spec(cast("list[dict[str, Any]] | None", calls_llm_spec.get("tools")))
    retry = _call_retry_config(cast("dict[str, Any] | None", calls_llm_spec.get("retry")))

    async def ask_body(_s: Any) -> dict[str, str]:
        response = await _complete_with_optional_prompt(
            provider,
            messages,
            config=runtime_config,
            prompt_result=prompt_result,
            response_schema=response_schema,
            tools=tools,
            retry=retry,
        )
        return {stores_in: response.message.content or ""}

    builder = (
        GraphBuilder(state_cls).add_node(entry_name, ask_body).add_edge(entry_name, END).set_entry(entry_name)
    )
    return builder.compile(), state_cls, provider


def _make_mock_transport(case: Mapping[str, Any]) -> Any:
    """Build an httpx.MockTransport that replays the case's ``mock_llm``
    response queue in order, one response popped per request.
    """
    import json

    import httpx

    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    return httpx.MockTransport(_handler)


def _build_runtime_config(config_spec: Mapping[str, Any] | None) -> RuntimeConfig | None:
    """Build a RuntimeConfig from a fixture's ``calls_llm.config`` block, or
    None when absent.
    """
    if not config_spec:
        return None
    from openarmature.llm.response import RuntimeConfig

    # The whole block goes to RuntimeConfig, which rejects a key it does not
    # declare. ``extras`` stays its own container, the provider-specific bag
    # (062 request_params, 063 request_extras).
    fields: dict[str, Any] = {**config_spec, "extras": dict(config_spec.get("extras") or {})}
    return RuntimeConfig(**fields)


def _tools_from_spec(spec: Sequence[Mapping[str, Any]] | None) -> list[Tool] | None:
    """Build the tools a ``calls_llm.tools`` block declares, each written in
    ``Tool``'s own fields."""
    if not spec:
        return None
    from openarmature.llm import Tool

    # conformance-adapter §5.1: calls_llm.tools is written in llm-provider §4
    # form. Each key is read by subscript so the read trace records it.
    return [
        Tool(
            name=cast("str", entry["name"]),
            description=cast("str", entry["description"]),
            parameters=cast("dict[str, Any]", entry["parameters"]),
        )
        for entry in spec
    ]


def _require_text_content(role: object, content: object) -> str:
    """Assert a fixture message's ``content`` is a present, non-empty string and
    return it (the system/user roles require this).
    """
    # Assert with the role + value rather than coercing, so a fixture mistake
    # surfaces on the real field instead of a downstream model ValueError.
    assert isinstance(content, str) and content != "", (
        f"{role} message content MUST be a present non-empty string; got {content!r}"
    )
    return content


def _materialize_typed_messages(messages_spec: Sequence[Mapping[str, Any]]) -> list[Any]:
    """Build typed Message objects from a fixture's ``calls_llm.messages`` list,
    for the system / user / assistant roles the typed-event fixtures use.
    """
    from openarmature.llm import AssistantMessage, SystemMessage, UserMessage

    # 060 sends a system + user pair the event echoes back in full, so dropping
    # non-user roles would under-populate input_messages.
    out: list[Any] = []
    for m in messages_spec:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            out.append(SystemMessage(content=_require_text_content(role, content)))
        elif role == "user":
            out.append(UserMessage(content=_require_text_content(role, content)))
        elif role == "assistant":
            # Assistant content is optional (tool-call-only messages carry none).
            out.append(AssistantMessage(content=cast("str", content or "")))
        else:
            raise AssertionError(f"unsupported message role in typed-event fixture: {role!r}")
    return out


def _render_prompt_result(case: Mapping[str, Any], prompt_name: str) -> Any:
    """Build a PromptResult from ``prompt_backend.prompts.<name>`` rendered
    against ``render_variables``.
    """
    from datetime import UTC, datetime

    from openarmature.llm import Message, UserMessage
    from openarmature.prompts import PromptResult, TokenBudget, compute_rendered_hash

    # The renders_prompt: directive (064): the 5-field identity (name / version
    # / label / template_hash / rendered_hash) is what the event's active_prompt
    # asserts; the rendered messages drive the actual call.
    prompts = cast("dict[str, dict[str, Any]]", case["prompt_backend"]["prompts"])
    entry = prompts[prompt_name]
    variables = cast("dict[str, Any]", case.get("render_variables") or {})
    template = cast("str", entry.get("template", ""))
    rendered = template
    for key, value in variables.items():
        rendered = rendered.replace("{{" + key + "}}", str(value)).replace("{{ " + key + " }}", str(value))
    messages: list[Message] = [UserMessage(content=rendered)]
    now = datetime.now(UTC)
    # Proposal 0083: the prompt's token_budget sub-object (the same config slot
    # 013 puts sampling in) surfaces on PromptResult.token_budget so the
    # provider stamps it onto the typed event. Absent -> None.
    token_budget_spec = cast("dict[str, Any] | None", entry.get("token_budget"))
    token_budget = TokenBudget(**token_budget_spec) if token_budget_spec is not None else None
    # Mirror the real backends: an empty / all-null budget collapses to None.
    if (
        token_budget is not None
        and token_budget.input_max_tokens is None
        and token_budget.total_max_tokens is None
    ):
        token_budget = None
    return PromptResult(
        name=cast("str", entry["name"]),
        version=cast("str", entry["version"]),
        label=cast("str", entry["label"]),
        template_hash=cast("str", entry["template_hash"]),
        rendered_hash=compute_rendered_hash(messages),
        messages=messages,
        variables=variables,
        fetched_at=now,
        rendered_at=now,
        token_budget=token_budget,
    )


def _call_retry_config(spec: Mapping[str, Any] | None) -> Any:
    """The call-level ``RetryConfig`` a ``calls_llm.retry`` block declares, or
    ``None`` without one. Only the deterministic backoff is supported."""
    if spec is None:
        return None
    from openarmature.graph import RetryConfig, deterministic_backoff  # noqa: PLC0415

    backoff = cast("Mapping[str, Any]", spec.get("backoff") or {"type": "deterministic"})
    assert backoff.get("type") == "deterministic", f"unsupported calls_llm.retry backoff: {dict(backoff)!r}"
    return RetryConfig(
        max_attempts=int(spec["max_attempts"]),
        backoff=deterministic_backoff(float(backoff.get("seconds", 0))),
    )


async def _complete_with_optional_prompt(
    provider: Any,
    messages: Sequence[Any],
    *,
    config: Any,
    prompt_result: Any,
    response_schema: Any = None,
    tools: Any = None,
    retry: Any = None,
) -> Any:
    """Call ``provider.complete`` inside the active-prompt context when the node
    rendered a prompt, otherwise call it directly.

    A ``response_schema`` drives the structured-output path (proposal 0082
    fixtures 120/121): complete() validates the content and raises
    structured_output_invalid on a parse/schema failure.
    """
    if prompt_result is not None:
        from openarmature.prompts import with_active_prompt

        # Inside with_active_prompt so the provider stamps active_prompt onto
        # the typed event.
        with with_active_prompt(prompt_result):
            return await provider.complete(
                messages, tools=tools, config=config, response_schema=response_schema, retry=retry
            )
    return await provider.complete(
        messages, tools=tools, config=config, response_schema=response_schema, retry=retry
    )


def _build_chain_llm_graph(
    case: Mapping[str, Any],
    *,
    populate_caller_metadata: bool,
) -> tuple[Any, type[Any], Any]:
    """Build a multi-node graph where every node with a ``calls_llm`` block
    calls one shared provider against one mock-response queue, wired per the
    case's ``edges``. Used by the chain fixtures 067 (three success calls) and
    071 (success then failure). Returns ``(compiled, state_cls, provider)``;
    the caller owns ``provider.aclose()``.
    """
    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider

    from .adapter import build_state_cls

    bound_model = _mock_model_from_first_response(case) or "test-model"
    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model=bound_model,
        api_key="test",
        transport=_make_mock_transport(case),
        populate_caller_metadata=populate_caller_metadata,
    )

    state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    state_cls = build_state_cls("LlmChainFixtureState", state_fields)

    nodes = cast("dict[str, Any]", case["nodes"])
    builder = GraphBuilder(state_cls)

    def _make_node_body(messages: list[Any], stores_in: str, config: Any) -> Any:
        async def _body(_s: Any) -> dict[str, str]:
            response = await provider.complete(messages, config=config)
            content = response.message.content
            assert isinstance(content, str)
            return {stores_in: content}

        return _body

    for node_name, raw in nodes.items():
        node = cast("dict[str, Any]", raw)
        if "calls_llm" not in node:
            raise AssertionError(
                f"_build_chain_llm_graph only supports calls_llm nodes; {node_name!r} has none"
            )
        calls_llm_spec = cast("dict[str, Any]", node["calls_llm"])
        stores_in = cast("str", calls_llm_spec.get("stores_response_in", "msg"))
        messages = _materialize_typed_messages(
            cast("list[dict[str, str]]", calls_llm_spec.get("messages", []))
        )
        config = _build_runtime_config(cast("dict[str, Any] | None", calls_llm_spec.get("config")))
        builder.add_node(node_name, _make_node_body(messages, stores_in, config))

    for edge in cast("list[dict[str, str]]", case.get("edges") or []):
        target = edge["to"]
        builder.add_edge(edge["from"], END if target == "END" else target)
    builder.set_entry(cast("str", case["entry"]))

    return builder.compile(), state_cls, provider


def _assert_expected_error_if_present(case: Mapping[str, Any], exc: Exception) -> None:
    """When the case carries an ``expected_error`` block (071/072), assert the
    raised exception's cause chain carries the declared ``category`` AND
    originates at the declared ``raised_from`` node.
    """
    # category (llm-provider §7) sits on the inner LlmProviderError; raised_from
    # sits on the engine's NodeException wrapper as node_name -- both in one
    # chain. Complements contains_event: LlmFailedEvent: per 0058's exception-
    # flow-preserved contract both must hold (the event fires AND the exception
    # still raises), so this is not a substitute for the event check.
    expected_error = cast("dict[str, Any] | None", case.get("expected_error"))
    if not expected_error:
        return
    category = cast("str", expected_error["category"])
    raised_from = cast("str | None", expected_error.get("raised_from"))
    found_category = False
    node_match = raised_from is None
    err: Any = exc
    while err is not None:
        if getattr(err, "category", None) == category:
            found_category = True
        if raised_from is not None and getattr(err, "node_name", None) == raised_from:
            node_match = True
        err = getattr(err, "__cause__", None)
    if not found_category:
        raise AssertionError(
            f"expected_error category {category!r} not found in the raised exception cause chain"
        )
    if not node_match:
        raise AssertionError(
            f"expected_error raised_from {raised_from!r} not found "
            f"(no NodeException for that node in the cause chain)"
        )


def _assert_call_id_invariants(
    case: Mapping[str, Any],
    collectors: Mapping[str, _TypedEventCollector],
) -> None:
    """Machine-check the call_id presence/distinctness invariants that 067/071
    declare in their ``invariants`` block. A no-op for cases with no call_id
    invariant.
    """
    # The fixtures' ``expected`` blocks assert only event counts, which don't
    # capture the per-call call_id freshness contract they're named for; this
    # closes that gap. Scoped to the terminal events (LlmCompletionEvent /
    # LlmFailedEvent): the per-attempt LlmRetryAttemptEvent shares its call's
    # call_id, so including it would false-collide.
    invariants = cast("dict[str, Any]", case.get("invariants") or {})
    if not any("call_id" in key for key in invariants):
        return
    # Gather terminal events across every collector, deduped by identity, so a
    # filtered-only collector still yields the call_ids (no silent no-op).
    seen: set[int] = set()
    ids: list[str] = []
    for collector in collectors.values():
        for event in collector.events:
            if type(event).__name__ in {"LlmCompletionEvent", "LlmFailedEvent"} and id(event) not in seen:
                seen.add(id(event))
                ids.append(cast("str", event.call_id))
    for cid in ids:
        assert isinstance(cid, str) and cid != "", (
            f"call_id invariant: every terminal event's call_id MUST be a non-empty string; got {cid!r}"
        )
    assert len(ids) == len(set(ids)), (
        f"call_id invariant: terminal-event call_ids MUST be pairwise distinct; got {ids!r}"
    )


async def _run_typed_event_chain_case(
    case: Mapping[str, Any],
    *,
    expect_failure: bool = False,
) -> None:
    """Runner for the multi-node-chain typed-event cases (067 success chain,
    071 success-then-failure chain). Mirrors _run_typed_event_fixture_case but
    builds the graph via _build_chain_llm_graph.
    """
    collectors, populate_caller_metadata = _parse_typed_observers(case)
    graph, state_cls, provider = _build_chain_llm_graph(
        case, populate_caller_metadata=populate_caller_metadata
    )
    try:
        extra: _AllEventsCollector | None = None
        if expect_failure and not any(c.filter_event_type is None for c in collectors.values()):
            extra = _AllEventsCollector()
        final, exc = await _invoke_typed_fixture(case, collectors, graph, state_cls, extra_observer=extra)
        if expect_failure:
            assert exc is not None, "failure-path chain fixture expected an exception"
            _assert_expected_error_if_present(case, exc)
        elif final is None:
            raise AssertionError("expected a non-None final state on success path")
        expected = cast("dict[str, Any]", case.get("expected") or {})
        observer_expectations = cast("dict[str, Any]", expected.get("observers") or {})
        for name, expectations in observer_expectations.items():
            collector = collectors.get(name)
            if collector is None:
                raise AssertionError(f"fixture references unknown observer {name!r}")
            _assert_observer_expectations(name, collector, cast("dict[str, Any]", expectations))
        _assert_call_id_invariants(case, collectors)
    finally:
        await provider.aclose()


async def _run_typed_event_cases(spec: Mapping[str, Any], *, expect_failure: bool = False) -> None:
    """Iterate the simple single-node typed-event cases (060-065, 068 success;
    072 failure), each through _run_typed_event_fixture_case.
    """
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_fixture_case(case, expect_failure=expect_failure)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


# Fixture 149's six invariant names, all DOCUMENTARY: each restates a claim the
# case's concrete directives already pin, so there is nothing here for a guard to
# evaluate. Recognized so they cannot read as unhandled.
#
# Documentary is a verdict, not an assumption, so the claims were mutation-tested
# against src rather than read off the fixture. Coercing a malformed counter to 0
# instead of nulling it fails `contains_event`; emitting the input-usage span
# attribute anyway fails `attributes_absent`. Both directives are live.
#
# `event_usage_is_present_record_of_nulls_not_null_record` is live like the rest.
# It was briefly recorded here as an unfalsifiable negative control, on the
# grounds that `Response.usage` is typed `Usage` rather than `Usage | None`. That
# reasoned about the wrong layer: the invariant and the fixture's contains_event
# block are about the EVENT, and `LlmCompletionEvent.usage` IS nullable
# (graph/events.py). Setting `usage=None` where the event is built
# (llm/providers/openai.py) is accepted and fails 149's contains_event, so the
# nested `usage:` mapping does discriminate a present record of nulls from a
# null record, exactly as the fixture argues.
_MALFORMED_COUNTER_INVARIANTS = {
    # Case 1: one malformed wire counter ("abc").
    "malformed_wire_prompt_tokens_nulled_before_event_and_span",
    "event_usage_prompt_tokens_null_not_verbatim_wire_value",
    "span_omits_both_input_usage_attributes_on_malformed_wire_counter",
    # Case 2: all three malformed ("abc" / -5 / true).
    "all_three_malformed_wire_counters_nulled_before_event_and_span",
    "event_usage_is_present_record_of_nulls_not_null_record",
    "span_omits_all_usage_attributes_when_all_counters_malformed",
}


async def _run_typed_event_with_span_cases(spec: Mapping[str, Any]) -> None:
    """Fixture 149: cases asserting the SAME null-counter claim on the typed
    event AND the OTel span, from one invocation."""
    # 149 declares `observers.contains_event` and `span_tree` together, and the
    # nulling it pins happens BEFORE the fan-out to both, so both must come off
    # ONE invocation. The typed-event driver reads observers only and the
    # LLM-payload driver reads span_tree only, so routing 149 to either silently
    # drops the other half, which an attempted re-route did in each direction.
    #
    # `_run_token_budget_fixture` DOES read both, so this is not "no driver
    # serves both". What stops it is mechanical, and worth recording because the
    # next 0101-family fixture gets triaged against it: it binds the request
    # model from the mock response, so 149's `gen_ai.request.model: test-model`
    # cannot match a `test-model-2026-07-15` response, and it validates
    # invariants against the metrics / token-budget families, which reject 149's
    # six names. Confirmed by running 149 through it -- it reaches the span-tree
    # match and fails on the model attribute.
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_with_span_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_typed_event_with_span_case(case: Mapping[str, Any]) -> None:
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: PLC0415
        InMemorySpanExporter,
    )

    collectors, populate_caller_metadata = _parse_typed_observers(case)
    # 149 mirrors 144's span claims, and both assert that the REQUEST model
    # differs from the model the provider returned, without declaring a
    # `calls_llm.model`. Bind the same default 144's driver uses.
    graph, state_cls, provider = _build_simple_llm_graph(
        case, populate_caller_metadata=populate_caller_metadata, model="test-model"
    )
    exporter = InMemorySpanExporter()
    observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    # Teardown BEFORE the assertions, matching `_run_token_budget_case`: the
    # shutdown ends the `openarmature.invocation` root span, so reading the
    # exporter first sees only the node and LLM spans and the span_tree root
    # lookup fails on harness ordering rather than on behaviour. Verified by
    # moving it after, which fails with "invocation root span missing".
    try:
        final, exc = await _invoke_typed_fixture(case, collectors, graph, state_cls, extra_observer=observer)
    finally:
        await provider.aclose()
        observer.shutdown()

    # `_invoke_typed_fixture` CAPTURES a NodeException rather than raising, so
    # surface it: an implementation that raises on a malformed counter instead
    # of nulling it is one of the two behaviours 149 discriminates, and
    # reporting that as a bare state assertion drops the cause.
    assert final is not None, (
        f"expected a non-None final state on the success path; the invocation raised {exc!r}"
    )

    expected = cast("dict[str, Any]", case.get("expected") or {})
    observer_expectations = cast("dict[str, Any]", expected.get("observers") or {})
    for name, expectations in observer_expectations.items():
        collector = collectors.get(name)
        if collector is None:
            raise AssertionError(f"fixture references unknown observer {name!r}")
        _assert_observer_expectations(name, collector, cast("dict[str, Any]", expectations))

    spans = exporter.get_finished_spans()
    expected_tree = cast("list[dict[str, Any]] | None", expected.get("span_tree"))
    if expected_tree is not None:
        inv_root = next(
            (s for s in spans if s.name == "openarmature.invocation" and cast("Any", s.parent) is None),
            None,
        )
        assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
        _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)
        _assert_error_span_extras(spans, expected_tree)

    _assert_invariants_recognized(case, _MALFORMED_COUNTER_INVARIANTS, "malformed-counter")


# Fixture 152 / 153 invariant names. Split by whether the case's `span_tree`
# already pins the claim, which is the test for documentary here.
#
# `_assert_span_tree_matches` matches each EXPECTED child against the actual
# children and does not reject extras, so it pins "X appears under Y" but NOT
# "nothing else appears under Y", and no count or ordering. That is why the
# absence, count and ordering claims below are implemented rather than recorded
# as documentary: the tree cannot express them.
_ORPHAN_FALLBACK_INVARIANTS = {
    "orphan_llm_span_parents_under_branch_dispatch_span",
    "orphan_llm_span_parents_under_innermost_fan_out_instance",
    "orphan_llm_span_sibling_of_guard_node_span",
    "orphan_llm_span_routed_to_correct_branch_by_name",
    "orphan_llm_span_not_under_dispatcher_node_or_invocation",
    "orphan_llm_span_not_under_work_branch_dispatch_span",
    "orphan_llm_span_not_under_node_or_invocation",
    "dispatch_spans_close_in_declaration_order",
    "llm_provider_span_count",
}

_LLM_SPAN = "openarmature.llm.complete"
_BRANCH_NAME_ATTR = "openarmature.node.branch_name"
# Attributes only a SYNTHESIZED dispatch span carries. Node spans inside a
# branch also carry `openarmature.node.branch_name`, and a fan-out instance
# dispatch span reuses its fan-out node's NAME, so neither name nor branch_name
# distinguishes a dispatch span from a node span. These do.
_BRANCH_DISPATCH_ATTR = "openarmature.parallel_branches.parent_node_name"
_INSTANCE_DISPATCH_ATTR = "openarmature.fan_out.parent_node_name"


def _is_branch_dispatch(span: Any) -> bool:
    return _BRANCH_DISPATCH_ATTR in dict(span.attributes or {})


def _is_instance_dispatch(span: Any) -> bool:
    return _INSTANCE_DISPATCH_ATTR in dict(span.attributes or {})


def _assert_orphan_fallback_invariants(
    case: Mapping[str, Any],
    spans: Sequence[Any],
    subgraph_specs: Mapping[str, Any],
    mock_bodies: Mapping[str, dict[str, Any]],
) -> None:
    """Evaluate 152 / 153's orphan-parenting claims over the captured spans."""
    invariants = cast("dict[str, Any]", case["expected"].get("invariants") or {})
    if not invariants:
        return

    by_id = {s.context.span_id: s for s in spans}

    def _parent_of(span: Any) -> Any:
        parent = span.parent
        return by_id.get(parent.span_id) if parent is not None else None

    llm_spans = [s for s in spans if s.name == _LLM_SPAN]
    # Positive anchor before any absence or parent claim: with no provider span
    # recorded, every "the orphan is not under X" claim holds trivially and
    # every "its parent is Y" claim is vacuous over an empty list.
    assert llm_spans, (
        f"no {_LLM_SPAN} span was recorded, so the orphan-parenting claims would pass "
        f"vacuously; got {sorted({s.name for s in spans})}"
    )

    expected_count = invariants.get("llm_provider_span_count")
    if expected_count is not None:
        assert len(llm_spans) == expected_count, (
            f"expected exactly {expected_count} {_LLM_SPAN} span(s); got {len(llm_spans)}"
        )

    if invariants.get("orphan_llm_span_parents_under_branch_dispatch_span"):
        for llm in llm_spans:
            parent = _parent_of(llm)
            assert parent is not None and _is_branch_dispatch(parent), (
                f"the orphan {_LLM_SPAN} MUST parent under a per-branch DISPATCH span (one carrying "
                f"{_BRANCH_DISPATCH_ATTR}); its parent is {parent.name if parent else None!r} with "
                f"{sorted(dict(parent.attributes or {})) if parent else []}"
            )

    if invariants.get("orphan_llm_span_parents_under_innermost_fan_out_instance"):
        for llm in llm_spans:
            parent = _parent_of(llm)
            assert parent is not None and _is_instance_dispatch(parent), (
                f"the orphan {_LLM_SPAN} MUST parent under the innermost fan-out INSTANCE dispatch "
                f"span (one carrying {_INSTANCE_DISPATCH_ATTR}); its parent is "
                f"{parent.name if parent else None!r} with "
                f"{sorted(dict(parent.attributes or {})) if parent else []}"
            )

    if invariants.get("orphan_llm_span_sibling_of_guard_node_span"):
        # The guard node span opens only AFTER the pre-phase wrapper call, so it
        # cannot be the orphan's parent; it must be its SIBLING.
        guards = [s for s in spans if s.name == "guard"]
        assert guards, f"no `guard` node span was recorded; got {sorted({s.name for s in spans})}"
        guard_parents = {g.parent.span_id for g in guards if g.parent is not None}
        for llm in llm_spans:
            parent = _parent_of(llm)
            assert parent is not None and parent.context.span_id in guard_parents, (
                f"the orphan {_LLM_SPAN} MUST be a SIBLING of the guard node span (same parent), "
                f"not a child of it; orphan parent={parent.name if parent else None!r}"
            )

    if invariants.get("orphan_llm_span_routed_to_correct_branch_by_name"):
        # Each branch's OWN orphan lands under that branch. Counting one per
        # branch does not express this: a full swap satisfies it exactly as well
        # as correct routing, and the span_tree cannot see it either because the
        # two orphan spans are name- and attribute-identical in the declared
        # tree. The mock routes each branch's distinct request content to a
        # distinct response id, so the id on the span identifies its issuer.
        routed = {
            dict(_parent_of(llm).attributes or {}).get(_BRANCH_NAME_ATTR): dict(llm.attributes or {}).get(
                "gen_ai.response.id"
            )
            for llm in llm_spans
            if _parent_of(llm) is not None
        }
        expected_routing = _expected_branch_routing(case, subgraph_specs, mock_bodies)
        assert routed == expected_routing, (
            f"each branch's own orphan MUST land under that branch; expected {expected_routing}, got {routed}"
        )

    for absence_key, forbidden in (
        ("orphan_llm_span_not_under_dispatcher_node_or_invocation", None),
        ("orphan_llm_span_not_under_node_or_invocation", None),
        ("orphan_llm_span_not_under_work_branch_dispatch_span", "work"),
    ):
        if not invariants.get(absence_key):
            continue
        for llm in llm_spans:
            parent = _parent_of(llm)
            assert parent is not None, f"the orphan {_LLM_SPAN} has no parent span at all"
            attrs = dict(parent.attributes or {})
            if forbidden is not None:
                # The `work` BRANCH dispatch span specifically: a fan-out sits
                # between it and the orphan, so parenting there means the
                # fallback stopped one level too high.
                assert not (_is_branch_dispatch(parent) and attrs.get(_BRANCH_NAME_ATTR) == forbidden), (
                    f"the orphan {_LLM_SPAN} MUST NOT parent under the {forbidden!r} branch "
                    f"dispatch span; a fan-out instance sits between them"
                )
            else:
                assert parent.name != "openarmature.invocation", (
                    f"the orphan {_LLM_SPAN} MUST NOT parent under the invocation root"
                )
                # A NODE span is one that is NOT a synthesized dispatch span.
                # Matching on name alone would misfire in both directions: an
                # instance dispatch span reuses its fan-out node's name, and node
                # names inside subgraphs are absent from `case["nodes"]`.
                assert _is_branch_dispatch(parent) or _is_instance_dispatch(parent), (
                    f"the orphan {_LLM_SPAN} MUST NOT parent under a NODE span; its parent is "
                    f"{parent.name!r} carrying {sorted(attrs)}"
                )

    order = cast("list[str] | None", invariants.get("dispatch_spans_close_in_declaration_order"))
    if order is not None:
        # Not expressible in `span_tree` at all: it is about END TIMES, not shape.
        # Compared pairwise rather than by sorting, matching the existing
        # implementation of this invariant name elsewhere in this file; sorting
        # turns a tie into a stable-sort coin flip that reads as a pass.
        dispatch = {
            cast("str", dict(s.attributes or {}).get(_BRANCH_NAME_ATTR)): s
            for s in spans
            if _is_branch_dispatch(s)
        }
        missing = [name for name in order if name not in dispatch]
        assert not missing, (
            f"expected one branch dispatch span per declared branch {order}; missing {missing}, "
            f"got {sorted(dispatch)}"
        )
        for earlier, later in zip(order, order[1:], strict=False):
            assert dispatch[earlier].end_time <= dispatch[later].end_time, (
                f"branch dispatch spans MUST close in declaration order {order}; {earlier!r} closed "
                f"at {dispatch[earlier].end_time} after {later!r} at {dispatch[later].end_time}"
            )


# ---------------------------------------------------------------------------
# Fixtures 152 / 153 — orphan LLM span parent resolution (proposal 0084, §5.5)
# ---------------------------------------------------------------------------
#
# Both assert where a provider span lands when it is issued from a WRAPPER
# rather than the node body, so the calling node's span is not open and the span
# falls back to the nearest enclosing wrapper. 152's is the per-branch DISPATCH
# span; 153 nests a fan-out between them so its is the innermost INSTANCE span.
#
# THE WRAPPER YIELDS ON PURPOSE. Both fixtures passed before the observer
# resolved this structurally, but only because nothing yielded to the event loop
# between the provider call and the next node start: dispatch spans are
# synthesized from inner node events, so a single `await asyncio.sleep(0)` moved
# 152's orphan to the invocation root and 153's to the `work` branch dispatch
# span. Passing without a yield was the defect wearing a green run. The yield is
# the assertion.


def _merged_subgraph_specs(case: Mapping[str, Any], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Subgraph declarations in scope for this case, per section 5.4."""
    # Delegated so the three sites, the innermost-wins ranking and the same-site
    # tie-break are stated once. This read two of the three and had no tie-break,
    # which conformance-adapter fixture 001 exists to catch.
    return cast("dict[str, Any]", resolve_subgraphs(spec, case))


def _subgraph_refs(node_spec: Mapping[str, Any]) -> set[str]:
    """Every subgraph a node spec references, by any of the three spellings."""
    # Kept in one place so fan-out, plain-subgraph and parallel-branches
    # references cannot drift apart. Missing the parallel-branches spelling made
    # a host subgraph compile before its branch targets and die on a bare
    # KeyError from the builder, which reads as a missing declaration.
    refs: set[str] = set()
    fan_out = cast("dict[str, Any]", node_spec.get("fan_out") or {})
    if isinstance(fan_out.get("subgraph"), str):
        refs.add(cast("str", fan_out["subgraph"]))
    if isinstance(node_spec.get("subgraph"), str):
        refs.add(cast("str", node_spec["subgraph"]))
    pb = cast("dict[str, Any]", node_spec.get("parallel_branches") or {})
    branches = cast("dict[str, Any]", pb.get("branches") or {})
    for branch_cfg in branches.values():
        if isinstance(cast("dict[str, Any]", branch_cfg).get("subgraph"), str):
            refs.add(cast("str", cast("dict[str, Any]", branch_cfg)["subgraph"]))
    return refs


def _wrapper_bearing_node(subgraph_spec: Mapping[str, Any]) -> tuple[str, dict[str, Any]] | None:
    for node_name, node_spec in cast("dict[str, Any]", subgraph_spec.get("nodes") or {}).items():
        wrapper = cast("dict[str, Any] | None", node_spec.get("calls_llm_from_wrapper"))
        if wrapper is not None:
            return node_name, wrapper
    return None


def _expected_branch_routing(
    case: Mapping[str, Any],
    subgraphs: Mapping[str, Any],
    bodies: Mapping[str, dict[str, Any]],
) -> dict[str, str]:
    """Map each branch name to the response id its own orphan call must return."""
    # Derived from the fixture, not hardcoded: the branch's subgraph declares the
    # wrapper's request content, and `bodies` says which response that content
    # must receive.
    #
    # `subgraphs` is the MERGED map passed in, not re-read from the case. Reading
    # `case["subgraphs"]` saw only the case-level form, so the same fixture with
    # its declarations hoisted to the document level -- 153's shape -- produced
    # an empty routing map and a spurious failure. This and the compile step now
    # work from one derivation.
    branches: dict[str, Any] = {}
    for node_spec in cast("dict[str, Any]", case["nodes"]).values():
        pb = cast("dict[str, Any] | None", cast("dict[str, Any]", node_spec).get("parallel_branches"))
        if pb is not None:
            branches = cast("dict[str, Any]", pb.get("branches") or {})
            break
    routing: dict[str, str] = {}
    for branch_name, branch_cfg in branches.items():
        sub = cast("dict[str, Any]", subgraphs.get(cast("str", branch_cfg.get("subgraph")) or "") or {})
        found = _wrapper_bearing_node(sub)
        if found is None:
            continue
        content = _wrapper_request_content(found[1])
        body = bodies.get(content)
        if body is not None:
            routing[branch_name] = cast("str", body["id"])
    return routing


def _wrapper_request_content(wrapper_spec: Mapping[str, Any]) -> str:
    messages = cast("list[dict[str, str]]", wrapper_spec.get("messages") or [])
    return next((m["content"] for m in messages if m.get("role") == "user"), "guardrail check")


def _mock_bodies_by_request_content(
    case: Mapping[str, Any], subgraph_specs: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """Map each wrapper's declared request content to the response it must get."""
    # An explicit pairing, built once, rather than a per-request substring guess.
    # The previous heuristic matched a response id's suffix against the last word
    # of the request content: it worked for 152, whose ids encode the branch
    # ("cc-152-a" for "guardrail a"), and matched NOTHING for 153 ("guardrail
    # check" against "cc-153"), where every request silently fell through to a
    # `mocks[0]` fallback. The fixture passed on the fallback, so the routing was
    # dead code there.
    #
    # Paired by declaration order, which is the only association the fixtures
    # express: wrapper-bearing subgraphs in the order their consumers declare
    # them, against `mock_llm` in file order. The count assertion is what keeps
    # that honest -- a fixture whose counts disagree fails here rather than
    # borrowing someone else's response.
    contents: list[str] = []
    for sg_spec in subgraph_specs.values():
        found = _wrapper_bearing_node(cast("Mapping[str, Any]", sg_spec))
        if found is not None:
            contents.append(_wrapper_request_content(found[1]))
    mocks = cast("list[dict[str, Any]]", case.get("mock_llm") or [])
    assert len(contents) == len(mocks), (
        f"cannot pair wrapper requests with canned responses: {len(contents)} wrapper(s) "
        f"{contents} against {len(mocks)} mock_llm entr(ies). Declaration order is the only "
        f"association these fixtures express, so the counts must agree."
    )
    return {content: cast("dict[str, Any]", m["body"]) for content, m in zip(contents, mocks, strict=True)}


async def _run_orphan_fallback_fixture(spec: Mapping[str, Any]) -> None:
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_orphan_fallback_case(case, spec)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_orphan_fallback_case(case: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    import json  # noqa: PLC0415

    import httpx  # noqa: PLC0415

    from openarmature.llm import OpenAIProvider, UserMessage  # noqa: PLC0415

    subgraph_specs = _merged_subgraph_specs(case, spec)
    mock_bodies = _mock_bodies_by_request_content(case, subgraph_specs)

    def _handler(request: httpx.Request) -> httpx.Response:
        # Routed by REQUEST CONTENT, not FIFO. Under concurrent branches the
        # queue order is nondeterministic, so a FIFO mock cannot support the
        # routing invariant: whichever branch called first would take the first
        # id regardless of which branch it was. There is deliberately NO
        # fallback: a request whose content is not in the map fails here rather
        # than borrowing another branch's response, which is what let 153's
        # routing be dead while the fixture stayed green.
        payload = cast("dict[str, Any]", json.loads(request.content.decode()))
        sent = " ".join(
            str(cast("dict[str, Any]", m).get("content", ""))
            for m in cast("list[Any]", payload.get("messages") or [])
        )
        body = mock_bodies.get(sent.strip())
        assert body is not None, (
            f"no canned response declared for request content {sent.strip()!r}; "
            f"the fixture declares {sorted(mock_bodies)}"
        )
        return httpx.Response(
            200, content=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model="test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
    )
    observer, exporter = _build_observer()
    try:
        # Filled in below, once the graph is compiled: `_make_orphan_mw` runs
        # before there is a graph to name, and the barrier needs both.
        barrier: dict[str, Any] = {}
        # One entry per barrier attempt: None for held, a reason string otherwise.
        barrier_log: list[str | None] = []

        # One entry per wrapper that DECLARED the directive, so the count below
        # can tell a barrier that ran from one that was never reached.
        barrier_expected: list[str] = []

        def _assert_barrier_held() -> None:
            # Section 5.1: an adapter that cannot provide the barrier MUST fail
            # the case rather than run it without one. Asserted here rather than
            # inside the middleware, whose raises the engine's error policy may
            # absorb.
            assert len(barrier_log) == len(barrier_expected), (
                f"{len(barrier_expected)} wrapper(s) declared `await_event_delivery` but the "
                f"barrier ran {len(barrier_log)} time(s); a skipped barrier means the case ran "
                "with pre-0124 behaviour while still counting as coverage"
            )
            problems = [x for x in barrier_log if x is not None]
            assert not problems, f"`await_event_delivery` barrier did not hold: {problems}"

        def _make_orphan_mw(wrapper_spec: Mapping[str, Any]) -> Any:
            messages = (UserMessage(content=_wrapper_request_content(wrapper_spec)),)
            phase = cast("str", wrapper_spec.get("phase", "pre"))
            awaits_delivery = bool(wrapper_spec.get("await_event_delivery", False))
            if awaits_delivery:
                barrier_expected.append(_wrapper_request_content(wrapper_spec))

            async def _await_delivery() -> None:
                # Section 5.1: delivery through THIS call's provider event must
                # complete before the wrapper proceeds past the call site. The
                # event is dispatched before `complete()` returns, so the
                # snapshot `drain_events_for` takes at entry already contains it.
                #
                # Recorded rather than asserted: this runs inside middleware, so
                # the engine's error policy decides whether a raise here reaches
                # the case at all. `_assert_barrier_held` checks after the run.
                if not awaits_delivery:
                    return
                if not barrier:
                    barrier_log.append("no barrier wired")
                    return
                # A clean summary comes back for an invocation_id no active
                # worker matches, indistinguishable from a satisfied barrier, so
                # bind-liveness is checked rather than assumed.
                if current_invocation_id() != barrier["invocation_id"]:
                    barrier_log.append(
                        f"barrier bound to {barrier['invocation_id']!r} but the live "
                        f"invocation is {current_invocation_id()!r}"
                    )
                    return
                summary = await barrier["graph"].drain_events_for(barrier["invocation_id"])
                if summary.timeout_reached:
                    barrier_log.append(f"timed out, {summary.undelivered_count} events undelivered")
                else:
                    barrier_log.append(None)

            async def _mw(state: Any, next_call: Any) -> Any:
                if phase == "pre":
                    await provider.complete(list(messages))
                    await _await_delivery()
                    return await next_call(state)
                result = await next_call(state)
                await provider.complete(list(messages))
                await _await_delivery()
                return result

            return _mw

        # ---- Attach each orphan wrapper as node middleware on the node that
        # declares it (conformance-adapter section 5.1). At `pre` it runs before
        # the node's `started` dispatch, so the node's span is not yet open.
        node_mw: dict[str, dict[str, list[Any]]] = {}
        # Parallel-branches hosts live in the case AND in subgraphs, so a
        # wrapper-bearing subgraph used as a branch of a nested pb node is found
        # too; looking only at `case["nodes"]` tripped a misleading assertion.
        host_nodes: list[dict[str, Any]] = [
            cast("dict[str, Any]", ns) for ns in cast("dict[str, Any]", case.get("nodes") or {}).values()
        ]
        for sg in subgraph_specs.values():
            host_nodes.extend(
                cast("dict[str, Any]", ns)
                for ns in cast("dict[str, Any]", cast("dict[str, Any]", sg).get("nodes") or {}).values()
            )
        for sg_name, sg_spec in subgraph_specs.items():
            found = _wrapper_bearing_node(cast("Mapping[str, Any]", sg_spec))
            if found is None:
                continue
            node_name, wrapper_spec = found
            node_mw.setdefault(sg_name, {}).setdefault(node_name, []).append(_make_orphan_mw(wrapper_spec))
            # The orphan parents under the dispatch span enclosing its subgraph,
            # which only a fan-out instance or a parallel branch opens: a plain
            # subgraph host would need the subgraph span 0124 does not yet open.
            hosted = any(
                cast("dict[str, Any]", host.get("fan_out") or {}).get("subgraph") == sg_name
                or any(
                    cast("dict[str, Any]", branch).get("subgraph") == sg_name
                    for branch in cast(
                        "dict[str, Any]",
                        cast("dict[str, Any]", host.get("parallel_branches") or {}).get("branches") or {},
                    ).values()
                )
                for host in host_nodes
            )
            assert hosted, (
                f"subgraph {sg_name!r} declares `calls_llm_from_wrapper` but is neither a fan-out "
                f"target nor a parallel branch, so it has no enclosing wrapper to orphan against"
            )

        # ---- Compile subgraphs innermost-first, so one referencing another sees
        # it already compiled.
        compiled: dict[str, Any] = {}
        remaining = dict(subgraph_specs)
        while remaining:
            progressed = False
            for sg_name, sg_spec in list(remaining.items()):
                nodes = cast("dict[str, Any]", cast("dict[str, Any]", sg_spec).get("nodes") or {})
                needed: set[str] = set()
                for node_spec in nodes.values():
                    needed |= _subgraph_refs(cast("Mapping[str, Any]", node_spec))
                if not needed <= set(compiled):
                    continue
                built_sg = build_graph(
                    cast("Mapping[str, Any]", sg_spec),
                    subgraphs=dict(compiled),
                    trace=[],
                    model_name=f"Sub_{sg_name}",
                    node_middleware=node_mw.get(sg_name, {}),
                )
                compiled[sg_name] = built_sg.builder.compile()
                del remaining[sg_name]
                progressed = True
            assert progressed, (
                f"subgraph dependency cycle or missing declaration among {sorted(remaining)}; "
                f"compiled so far: {sorted(compiled)}"
            )

        built = build_graph(case, subgraphs=compiled, trace=[])
        graph = built.builder.compile()
        graph.attach_observer(observer)
        invocation_id = str(uuid.uuid4())
        barrier.update(graph=graph, invocation_id=invocation_id)
        await graph.invoke(
            built.initial_state(cast("dict[str, Any]", case.get("initial_state") or {})),
            invocation_id=invocation_id,
        )
        await graph.drain()
        _assert_barrier_held()
    finally:
        await provider.aclose()
        observer.shutdown()

    spans = exporter.get_finished_spans()
    expected = cast("dict[str, Any]", case["expected"])
    expected_tree = cast("list[dict[str, Any]] | None", expected.get("span_tree"))
    if expected_tree is not None:
        inv_root = next((s for s in spans if s.name == "openarmature.invocation" and s.parent is None), None)
        assert inv_root is not None, f"invocation root span missing; got {[s.name for s in spans]}"
        # NOT `_assert_error_span_extras` or `_check_payload_span_tree`: both
        # assume unique span names, which 153 breaks (`inner_fan_out` names both
        # the node span and its instance spans). Skipping them is only safe
        # while neither fixture declares a key one of them solely reads, so
        # assert that rather than leaving it to hold by luck.
        _assert_no_skipped_span_tree_keys(expected_tree)
        _assert_span_tree_matches(spans, _exporter_roots(spans), expected_tree)

    _assert_invariants_recognized(case, _ORPHAN_FALLBACK_INVARIANTS, "orphan-fallback")
    _assert_orphan_fallback_invariants(case, spans, subgraph_specs, mock_bodies)


# Span-tree entry keys read ONLY by the two walkers this driver skips.
_SKIPPED_SPAN_TREE_KEYS = frozenset(
    {
        "attributes_absent",
        "status_description",
        "exception_recorded",
        "input_parses_as_messages",
        "attribute_truncated",
        "attribute_does_not_contain",
        "output_parses_as_object",
    }
)


def _assert_no_skipped_span_tree_keys(expected_tree: Sequence[Mapping[str, Any]]) -> None:
    """Fail if an entry declares a key whose only reader this driver skips."""

    def _walk(entries: Sequence[Mapping[str, Any]], path: str) -> None:
        for entry in entries:
            here = f"{path}/{cast('str', entry.get('name') or '<unnamed>')}"
            declared = sorted(_SKIPPED_SPAN_TREE_KEYS & set(entry))
            assert not declared, (
                f"{here} declares {declared}, which only a span-tree walker this driver skips would "
                f"read, so the claim would run nowhere. Teach the walker name+attribute "
                f"disambiguation before this fixture can carry those keys."
            )
            _walk(cast("Sequence[Mapping[str, Any]]", entry.get("children") or []), here)

    _walk(expected_tree, "")


async def _run_typed_event_chain_cases(spec: Mapping[str, Any], *, expect_failure: bool = False) -> None:
    """Iterate the multi-node-chain typed-event cases (067 success, 071
    failure)."""
    for case in cast("list[dict[str, Any]]", spec["cases"]):
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_chain_case(case, expect_failure=expect_failure)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


def _make_state_instance(case: Mapping[str, Any], state_cls: type[Any]) -> Any:
    """Construct a State instance from the case's ``initial_state`` plus
    field defaults declared on the fixture state schema.
    """
    state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    initial = cast("dict[str, Any]", case.get("initial_state") or {})
    state_kwargs: dict[str, Any] = {}
    for field_name, field_spec in state_fields.items():
        if field_name in initial:
            state_kwargs[field_name] = initial[field_name]
        elif "default" in field_spec:
            state_kwargs[field_name] = field_spec["default"]
    return state_cls(**state_kwargs)


async def _invoke_typed_fixture(
    case: Mapping[str, Any],
    collectors: Mapping[str, _TypedEventCollector],
    graph: Any,
    state_cls: type[Any],
    *,
    extra_observer: Any | None = None,
) -> tuple[Any | None, Exception | None]:
    """Attach collectors, invoke the graph with the case's
    ``caller_metadata`` (when present), and return the final state +
    any propagated exception. ``extra_observer`` (when provided, e.g.,
    the failure-path NodeEvent collector) is attached alongside.
    Errors are captured rather than raised so failure-path fixtures
    (053) can assert on observer state.
    """
    from openarmature.graph import NodeException

    handles = [graph.attach_observer(c) for c in collectors.values()]
    if extra_observer is not None:
        handles.append(graph.attach_observer(extra_observer))
    metadata = cast("dict[str, Any] | None", case.get("caller_metadata"))
    state_instance = _make_state_instance(case, state_cls)
    try:
        # ``is not None`` so an explicit ``caller_metadata: {}`` is
        # passed through to graph.invoke() (truthy check would collapse
        # the empty-mapping case to "no metadata" and drop the kwarg).
        if metadata is not None:
            final = await graph.invoke(state_instance, metadata=metadata)
        else:
            final = await graph.invoke(state_instance)
        return final, None
    except NodeException as exc:
        return None, exc
    finally:
        for handle in handles:
            handle.remove()
        await graph.drain()


# Known assertion shape keys on ``expected.observers.<name>``. Used by
# ``_assert_observer_expectations`` to detect fixture typos (an unknown
# key would otherwise silently skip the assertion).
_OBSERVER_ASSERTION_KEYS = frozenset(
    {
        "contains_event",
        "contains_exactly_one_event_of_type",
        "contains_event_of_type",
        "contains_exactly_n_events_of_type",
        # proposal 0063 (092-094) spelling for an exact-count assertion,
        # same shape as contains_exactly_n_events_of_type.
        "event_count",
        # proposal 0058 (071/072): list form of the scalar event_count, one
        # {event_type, count} entry per asserted type in the same observer
        # block.
        "event_counts",
        "does_not_contain_event_of_type",
        "captured_event_field_values_cover",
        "every_captured_event_has",
        "relative_order_of_events_matching",
        # Informational flags carried by fixtures but not driving an
        # assertion in this harness; tracked here so they don't trip
        # the unknown-key guard.
        "sentinel_node_event_emission_is_impl_defined",
    }
)


def _assert_observer_expectations(
    name: str,
    collector: _TypedEventCollector,
    spec: Mapping[str, Any],
) -> None:
    """Apply each observer-level assertion shape from a fixture's
    ``expected.observers.<name>`` block against the collector's
    captured events. Catches fixture typos by rejecting unknown
    assertion keys.
    """
    unknown_keys = set(spec.keys()) - _OBSERVER_ASSERTION_KEYS
    assert not unknown_keys, (
        f"observer {name!r}: unknown assertion key(s) {sorted(unknown_keys)!r}; "
        f"supported keys are {sorted(_OBSERVER_ASSERTION_KEYS)!r}"
    )
    events = collector.events
    if "contains_event" in spec:
        sub = cast("dict[str, Any]", spec["contains_event"])
        _assert_contains_event(name, events, sub)
    if "contains_exactly_one_event_of_type" in spec:
        type_name = cast("str", spec["contains_exactly_one_event_of_type"])
        matching = [e for e in events if type(e).__name__ == type_name]
        assert len(matching) == 1, (
            f"observer {name!r}: expected exactly one {type_name} event; got {len(matching)}"
        )
    if "contains_event_of_type" in spec:
        type_name = cast("str", spec["contains_event_of_type"])
        matching = [e for e in events if type(e).__name__ == type_name]
        assert len(matching) >= 1, f"observer {name!r}: expected at least one {type_name} event; got 0"
    if "contains_exactly_n_events_of_type" in spec:
        sub = cast("dict[str, Any]", spec["contains_exactly_n_events_of_type"])
        type_name = cast("str", sub["event_type"])
        expected_count = int(cast("int", sub["count"]))
        matching = [e for e in events if type(e).__name__ == type_name]
        assert len(matching) == expected_count, (
            f"observer {name!r}: expected exactly {expected_count} {type_name} events; got {len(matching)}"
        )
    if "event_count" in spec:
        sub = cast("dict[str, Any]", spec["event_count"])
        type_name = cast("str", sub["event_type"])
        expected_count = int(cast("int", sub["count"]))
        matching = [e for e in events if type(e).__name__ == type_name]
        assert len(matching) == expected_count, (
            f"observer {name!r}: expected exactly {expected_count} {type_name} events; got {len(matching)}"
        )
    if "event_counts" in spec:
        for item in cast("list[dict[str, Any]]", spec["event_counts"]):
            type_name = cast("str", item["event_type"])
            expected_count = int(cast("int", item["count"]))
            matching = [e for e in events if type(e).__name__ == type_name]
            assert len(matching) == expected_count, (
                f"observer {name!r}: expected {expected_count} {type_name} events; got {len(matching)}"
            )
    if "does_not_contain_event_of_type" in spec:
        type_name = cast("str", spec["does_not_contain_event_of_type"])
        matching = [e for e in events if type(e).__name__ == type_name]
        assert len(matching) == 0, f"observer {name!r}: expected zero {type_name} events; got {len(matching)}"
    if "captured_event_field_values_cover" in spec:
        sub = cast("dict[str, Any]", spec["captured_event_field_values_cover"])
        field_name = cast("str", sub["field"])
        expected_values = cast("list[Any]", sub["values"])
        captured_values = [getattr(e, field_name) for e in events if hasattr(e, field_name)]
        # "Cover" is set-equality semantics: the captured field-value
        # set MUST equal the expected set. Using ``set`` rather than
        # sorted-by-str avoids the latter's ambiguity around None +
        # primitives and matches what the spec text means by "cover".
        try:
            captured_set = set(captured_values)
            expected_set = set(expected_values)
        except TypeError as e:  # unhashable values (lists, dicts) in either side
            raise AssertionError(
                f"observer {name!r}: captured_event_field_values_cover requires hashable "
                f"field values for field {field_name!r}; got captured={captured_values!r}"
            ) from e
        assert captured_set == expected_set, (
            f"observer {name!r}: field {field_name!r} values across captured events: "
            f"got {sorted(captured_values, key=repr)}, "
            f"expected {sorted(expected_values, key=repr)}"
        )
    if "every_captured_event_has" in spec:
        sub = cast("dict[str, Any]", spec["every_captured_event_has"])
        for event in events:
            for field_name, expected_value in sub.items():
                if not hasattr(event, field_name):
                    raise AssertionError(
                        f"observer {name!r}: every_captured_event_has names field "
                        f"{field_name!r} that does not exist on {type(event).__name__}; "
                        f"check for typos in the fixture YAML or add a filter_event_type "
                        f"to scope the captured set"
                    )
                actual = getattr(event, field_name)
                assert actual == expected_value, (
                    f"observer {name!r}: expected every event to have "
                    f"{field_name}={expected_value!r}; got {actual!r} on {type(event).__name__}"
                )
    if "relative_order_of_events_matching" in spec:
        sub = cast("dict[str, Any]", spec["relative_order_of_events_matching"])
        _assert_relative_order(name, events, sub)


def _assert_contains_event(
    observer_name: str,
    events: Sequence[Any],
    spec: Mapping[str, Any],
) -> None:
    """Match ``spec.event_type`` + ``spec.fields`` against captured
    events. At least one event must match every declared field. None
    values in the fixture YAML are matched exactly.
    """
    type_name = cast("str", spec["event_type"])
    expected_fields = cast("dict[str, Any]", spec.get("fields") or {})
    # ``fields_absent_keys`` (062, conformance-adapter §3.2): the named field
    # MUST be a mapping AND none of the listed keys may appear in it. A
    # matching event must satisfy both ``fields`` and ``fields_absent_keys``.
    absent_keys_spec = cast("dict[str, list[str]]", spec.get("fields_absent_keys") or {})
    matching_type = [e for e in events if type(e).__name__ == type_name]
    assert matching_type, (
        f"observer {observer_name!r}: contains_event expected at least one {type_name}; got none"
    )
    for event in matching_type:
        if _event_fields_match(event, expected_fields) and _event_fields_absent_keys(event, absent_keys_spec):
            return
    raise AssertionError(
        f"observer {observer_name!r}: no {type_name} event matched fields {expected_fields!r} "
        f"with absent keys {absent_keys_spec!r}; "
        f"captured: {[_event_to_repr(e) for e in matching_type]}"
    )


def _event_fields_absent_keys(event: Any, absent_spec: Mapping[str, Sequence[str]]) -> bool:
    """Return True when, for each ``field -> [keys]`` in ``absent_spec``, the
    event's field is a mapping containing none of the listed keys. Raises when
    the fixture names a field that doesn't exist on the event (typo guard,
    matching ``_event_fields_match``).
    """
    # Absence-is-meaningful (conformance-adapter §3.2): a key present with a
    # null value still counts as present and fails the check.
    for field_name, keys in absent_spec.items():
        if not hasattr(event, field_name):
            raise AssertionError(
                f"fields_absent_keys references field {field_name!r} that does not exist on "
                f"{type(event).__name__}; check for typos in the fixture YAML"
            )
        actual = getattr(event, field_name)
        if not isinstance(actual, Mapping):
            return False
        actual_map = cast("Mapping[str, Any]", actual)
        for key in keys:
            if key in actual_map:
                return False
    return True


def _event_fields_match(event: Any, expected: Mapping[str, Any]) -> bool:
    """Return True when every key in ``expected`` matches the event's field.

    Comparison delegates to ``_value_matches``, which handles the fixture
    idioms: the ``<any-string>`` value-token, list-vs-tuple sequences
    (``namespace``), and nested mappings compared against either a Mapping or
    a record's attributes (``usage`` Usage, ``active_prompt`` PromptResult).

    Raises AssertionError when the fixture names a field that doesn't exist on
    the event type. Upstream filtering by event type means a missing attribute
    signals a fixture-side typo (e.g. ``node_nam: null`` instead of
    ``node_name: null``), not a None value worth silently matching.
    """
    for field_name, expected_value in expected.items():
        if not hasattr(event, field_name):
            raise AssertionError(
                f"fixture references field {field_name!r} that does not exist on "
                f"{type(event).__name__}; check for typos in the fixture YAML"
            )
        if not _value_matches(getattr(event, field_name), expected_value):
            return False
    return True


def _value_matches(actual: Any, expected: Any) -> bool:
    """Match one captured value against a fixture's expected value.

    - ``<any-string>``: any non-empty string (an empty string fails); used by
      064's ``rendered_hash``.
    - A list expectation against a tuple (the event carries ``namespace`` as a
      tuple) compares as sequences.
    - A mapping expectation compares against either a Mapping or a record's
      attributes (``usage`` -> Usage instance, ``active_prompt`` ->
      PromptResult), recursing so inner tokens still apply.
    - Everything else is plain equality (None matched exactly).
    """
    # <any-string> (conformance-adapter §3.2) matches any NON-EMPTY string; an
    # empty string is non-null but MUST fail (spec ruling on Q3).
    if expected == "<any-string>":
        return isinstance(actual, str) and actual != ""
    if isinstance(expected, list) and isinstance(actual, tuple):
        actual = list(cast("tuple[Any, ...]", actual))
    if isinstance(expected, Mapping):
        if actual is None:
            return False
        for key, sub_expected in cast("Mapping[str, Any]", expected).items():
            if isinstance(actual, Mapping):
                actual_mapping = cast("Mapping[str, Any]", actual)
                if key not in actual_mapping:
                    return False
                sub_actual = actual_mapping[key]
            elif hasattr(actual, key):
                sub_actual = getattr(actual, key)
            else:
                return False
            if not _value_matches(sub_actual, sub_expected):
                return False
        return True
    return bool(actual == expected)


def _event_to_repr(event: Any) -> dict[str, Any]:
    """Compact field dump for assertion error messages."""
    keys = ("invocation_id", "node_name", "namespace", "model", "provider", "finish_reason")
    return {k: getattr(event, k, None) for k in keys}


def _assert_relative_order(
    observer_name: str,
    events: Sequence[Any],
    spec: Mapping[str, Any],
) -> None:
    """Filter events by the fixture's ``filter`` map, then assert the
    resulting subsequence's first len(expected_order) entries match
    the expected (event_type, optional phase) pattern.
    """
    filter_spec = cast("dict[str, Any]", spec.get("filter") or {})
    expected_order = cast("list[dict[str, Any]]", spec.get("expected_order") or [])

    def _matches(event: Any, filt: Mapping[str, Any]) -> bool:
        for key, value in filt.items():
            actual = getattr(event, key, None)
            if actual != value:
                return False
        return True

    filtered = [e for e in events if _matches(e, filter_spec)]
    assert len(filtered) >= len(expected_order), (
        f"observer {observer_name!r}: relative_order expected at least {len(expected_order)} "
        f"filtered events; got {len(filtered)} (captured types: "
        f"{[type(e).__name__ for e in filtered]})"
    )
    for index, expected in enumerate(expected_order):
        event = filtered[index]
        expected_type = cast("str", expected["event_type"])
        assert type(event).__name__ == expected_type, (
            f"observer {observer_name!r}: relative_order at position {index} expected "
            f"{expected_type}; got {type(event).__name__}"
        )
        if "phase" in expected:
            expected_phase = expected["phase"]
            actual_phase = getattr(event, "phase", None)
            assert actual_phase == expected_phase, (
                f"observer {observer_name!r}: relative_order at position {index} expected "
                f"phase {expected_phase!r}; got {actual_phase!r}"
            )


def _assert_node_completed_event_carries_error(
    events: Sequence[Any],
    spec: Mapping[str, Any],
) -> None:
    """Failure-path assertion (fixture 053): the calling node's
    completed NodeEvent carries an error whose direct cause, the error
    the node raised, has the expected category."""
    node_name = cast("str", spec["node_name"])
    expected_category = cast("str", spec["error_category"])
    # The recorder reads the same link, so the two cannot disagree. Walking
    # the whole chain would also accept the wrapper's own category, or a link
    # below the one the node raised.
    seen: list[str | None] = []
    for event in events:
        if type(event).__name__ != "NodeEvent":
            continue
        if getattr(event, "node_name", None) != node_name:
            continue
        if getattr(event, "phase", None) != "completed":
            continue
        error: Any = getattr(event, "error", None)
        if error is None:
            continue
        seen.append(error_cause_category(error))
        if seen[-1] == expected_category:
            return
    raise AssertionError(
        f"no NodeEvent(completed, node_name={node_name!r}) whose error's direct cause has category "
        f"{expected_category!r}; direct-cause categories seen: {seen}"
    )


# Use a single collector that captures EVERY event for fixtures that
# need to assert on NodeEvent(completed, error=...). Distinct from the
# fixture's named typed_observers; attached temporarily and detached
# before fixture assertions run.
class _AllEventsCollector:
    def __init__(self) -> None:
        self.events: list[Any] = []

    async def __call__(self, event: Any) -> None:
        self.events.append(event)


async def _run_llm_cache_fixture(spec: Mapping[str, Any]) -> None:
    """Run the cache-attribute fixtures (040, 041, 042). All three
    share the same simple-shape graph and assert
    on ``Response.usage`` cache fields plus the LLM provider span's
    ``openarmature.llm.cache_read.input_tokens`` /
    ``openarmature.llm.cache_creation.input_tokens`` attribute set.
    """
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_llm_cache_fixture_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_llm_cache_fixture_case(case: Mapping[str, Any]) -> None:
    """Build a simple LLM-calling graph, capture the response, and
    assert on the response_usage and llm_spans expectations.
    """
    import json

    import httpx
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: PLC0415
        InMemorySpanExporter,
    )

    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage
    from openarmature.llm.response import Response

    from .adapter import build_state_cls

    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model=_mock_model_from_first_response(case) or "test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
    )

    state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    state_cls = build_state_cls("LlmCacheFixtureState", state_fields)

    nodes = cast("dict[str, Any]", case["nodes"])
    entry_name = cast("str", case["entry"])
    calls_llm_spec = cast("dict[str, Any]", nodes[entry_name]["calls_llm"])
    stores_in = cast("str", calls_llm_spec.get("stores_response_in", "answer"))
    messages_spec = cast("list[dict[str, str]]", calls_llm_spec.get("messages", []))
    messages = [UserMessage(content=m["content"]) for m in messages_spec if m.get("role") == "user"]

    captured_responses: list[Response] = []

    async def ask_body(_s: Any) -> dict[str, str]:
        response = await provider.complete(messages)
        captured_responses.append(response)
        content = response.message.content
        assert isinstance(content, str)
        return {stores_in: content}

    builder = (
        GraphBuilder(state_cls).add_node(entry_name, ask_body).add_edge(entry_name, END).set_entry(entry_name)
    )
    graph = builder.compile()

    exporter = InMemorySpanExporter()
    observer = OTelObserver(span_processor=SimpleSpanProcessor(exporter))
    graph.attach_observer(observer)
    try:
        await graph.invoke(state_cls())
    finally:
        await graph.drain()
        observer.shutdown()
        # OpenAIProvider owns an httpx.AsyncClient; closing it releases
        # the connection pool. Matches the convention used by fixture
        # 005 / 038 runners elsewhere in this file.
        await provider.aclose()

    expected = cast("dict[str, Any]", case["expected"])

    # ---- Response.usage assertion
    expected_usage = cast("dict[str, Any] | None", expected.get("response_usage"))
    if expected_usage is not None:
        # The cache-attribute fixtures (040/041/042) are single-LLM-call
        # by shape — one ``ask`` node, one mocked response. A future
        # fixture extending to multi-call would need this assertion to
        # loop over captured_responses rather than indexing [0].
        assert len(captured_responses) == 1, (
            f"response_usage assertion expects exactly one LLM call; captured {len(captured_responses)}"
        )
        actual_usage = captured_responses[0].usage
        for field_name, expected_value in expected_usage.items():
            actual = getattr(actual_usage, field_name)
            assert actual == expected_value, (
                f"response_usage.{field_name}: expected {expected_value!r}, got {actual!r}"
            )

    _assert_llm_spans(
        exporter.get_finished_spans(), cast("list[dict[str, Any]]", expected.get("llm_spans") or [])
    )


_LLM_SPAN_ENTRY_KEYS = frozenset({"attempt_index", "attributes", "attributes_absent", "error_category"})


def _assert_llm_spans(spans: Sequence[Any], expected: list[dict[str, Any]]) -> None:
    """Assert the LLM provider spans a call produced against an ``llm_spans`` list."""
    # conformance-adapter §5.11: the list names every LLM provider span the call
    # produced, in attempt order, and each entry asserts only the keys it carries.
    from opentelemetry.trace import StatusCode  # noqa: PLC0415

    llm = sorted(
        (s for s in spans if s.name == "openarmature.llm.complete"),
        key=lambda s: dict(s.attributes or {}).get("openarmature.llm.attempt_index", 0),
    )
    assert len(llm) == len(expected), f"llm_spans names {len(expected)} span(s); the call produced {len(llm)}"
    for position, (span, entry) in enumerate(zip(llm, expected, strict=True)):
        unknown = sorted(set(entry) - _LLM_SPAN_ENTRY_KEYS)
        assert not unknown, f"llm_spans[{position}] carries keys this harness does not read: {unknown}"
        attrs = dict(span.attributes or {})
        if "attempt_index" in entry:
            assert attrs.get("openarmature.llm.attempt_index") == entry["attempt_index"], (
                f"llm_spans[{position}].attempt_index: {attrs.get('openarmature.llm.attempt_index')!r}"
            )
        for name, value in cast("dict[str, Any]", entry.get("attributes") or {}).items():
            assert name in attrs, f"llm_spans[{position}]: attribute {name!r} missing"
            assert attrs[name] == value, f"llm_spans[{position}]: {name}={attrs[name]!r}, expected {value!r}"
        for name in cast("list[str]", entry.get("attributes_absent") or []):
            assert name not in attrs, f"llm_spans[{position}]: {name!r} present with {attrs[name]!r}"
        if "error_category" in entry:
            want = entry["error_category"]
            if want is None:
                assert span.status.status_code != StatusCode.ERROR, f"llm_spans[{position}] failed"
            else:
                assert attrs.get("openarmature.error.category") == want, (
                    f"llm_spans[{position}].error_category: {attrs.get('openarmature.error.category')!r}"
                )


async def _run_typed_event_fixture_case(
    case: Mapping[str, Any],
    *,
    expect_failure: bool = False,
) -> None:
    """Shared runner for the 050-056 simple-shape cases. Parses
    typed_observers, builds the graph, invokes with caller_metadata,
    runs the assertion shapes.

    Failure-path fixtures (053) need access to the calling node's
    ``completed`` NodeEvent (with the wrapped error) to assert error
    category. Unfiltered named collectors capture every event by
    construction; failure-path runs without an unfiltered named
    collector attach a separate ``_AllEventsCollector`` to provide
    the same surface.
    """
    collectors, populate_caller_metadata = _parse_typed_observers(case)
    graph, state_cls, provider = _build_simple_llm_graph(
        case, populate_caller_metadata=populate_caller_metadata
    )
    try:
        extra: _AllEventsCollector | None = None
        if expect_failure and not any(c.filter_event_type is None for c in collectors.values()):
            extra = _AllEventsCollector()
        final, exc = await _invoke_typed_fixture(case, collectors, graph, state_cls, extra_observer=extra)

        expected = cast("dict[str, Any]", case.get("expected") or {})
        if expect_failure:
            assert exc is not None, "failure-path fixture expected an exception"
            _assert_expected_error_if_present(case, exc)
            node_completed = cast("dict[str, Any] | None", expected.get("node_completed_event_carries_error"))
            if node_completed:
                # Source for the assertion: an unfiltered named collector
                # when present, otherwise the failure-path-only extra
                # ``_AllEventsCollector``.
                unfiltered_named = next((c for c in collectors.values() if c.filter_event_type is None), None)
                source = (
                    unfiltered_named.events
                    if unfiltered_named is not None
                    else (extra.events if extra is not None else [])
                )
                _assert_node_completed_event_carries_error(source, node_completed)
        else:
            if final is None:
                raise AssertionError("expected a non-None final state on success path")
        observer_expectations = cast("dict[str, Any]", expected.get("observers") or {})
        for name, expectations in observer_expectations.items():
            collector = collectors.get(name)
            if collector is None:
                raise AssertionError(f"fixture references unknown observer {name!r}")
            _assert_observer_expectations(name, collector, cast("dict[str, Any]", expectations))
        _assert_call_id_invariants(case, collectors)
    finally:
        # _build_simple_llm_graph hands ownership of the provider's
        # httpx.AsyncClient to the runner; close it to release the
        # connection pool.
        await provider.aclose()


async def _run_fixture_050(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_fixture_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_051(spec: Mapping[str, Any]) -> None:
    await _run_fixture_050(spec)


async def _run_fixture_052(spec: Mapping[str, Any]) -> None:
    await _run_fixture_050(spec)


async def _run_fixture_053(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_fixture_case(case, expect_failure=True)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_056(spec: Mapping[str, Any]) -> None:
    await _run_fixture_050(spec)


async def _run_fixture_054(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_fanout_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_055(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_typed_event_branches_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_typed_event_fanout_case(case: Mapping[str, Any]) -> None:
    """Fan-out case (054): outer fan-out node dispatching one inner
    subgraph per item; each inner subgraph runs an LLM-calling node.
    """
    import json

    import httpx

    from openarmature.graph import END, GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage

    from .adapter import build_state_cls

    collectors, populate_caller_metadata = _parse_typed_observers(case)

    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model=_mock_model_from_first_response(case) or "test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
        populate_caller_metadata=populate_caller_metadata,
    )

    inner_subgraphs = cast("dict[str, Any]", case["inner_subgraphs"])
    inner_id = next(iter(inner_subgraphs))
    inner_spec = cast("dict[str, Any]", inner_subgraphs[inner_id])
    ask_spec = cast("dict[str, Any]", inner_spec["nodes"]["ask"]["calls_llm"])
    stores_in = cast("str", ask_spec.get("stores_response_in", "score"))
    msgs_spec = cast("list[dict[str, str]]", ask_spec.get("messages", []))
    inner_messages = [UserMessage(content=m["content"]) for m in msgs_spec if m.get("role") == "user"]

    # Inner subgraph state: an ``input`` field receives the fan-out
    # item (a dict per the fixture's products list); ``score`` holds
    # the LLM response. The fan-out wires items_field=products →
    # item_field=input on dispatch, and inner score → outer results
    # on collect.
    inner_state_cls = build_state_cls(
        f"FanOutInner_{inner_id}",
        {
            "input": {"type": "dict", "default": {}},
            stores_in: {"type": "string", "default": ""},
        },
    )

    async def _ask_body(_s: Any) -> dict[str, str]:
        response = await provider.complete(inner_messages)
        content = response.message.content
        assert isinstance(content, str)
        return {stores_in: content}

    inner_builder = (
        GraphBuilder(inner_state_cls).add_node("ask", _ask_body).add_edge("ask", END).set_entry("ask")
    )
    inner_compiled = inner_builder.compile()

    outer_state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    # The outer state needs a transient ``products`` field for the
    # fan-out source plus the existing ``results`` accumulator. The
    # inner ``score`` is a string (LLM output); the fixture YAML
    # declares ``results: list<dict>`` which mismatches the string
    # we collect. Override to plain ``list`` so the collect step
    # type-checks without forcing the inner subgraph to wrap each
    # score in a dict.
    #
    # TODO: revisit this override if a future spec revision adds
    # final-state assertions to the 054 fixture — the override
    # would silently pass against the wrong shape. The current
    # fixture asserts only on observer events.
    outer_fields_extended = dict(outer_state_fields)
    outer_fields_extended["results"] = {"type": "list", "reducer": "append", "default": []}
    outer_fields_extended.setdefault("products", {"type": "list", "default": []})
    outer_state_cls = build_state_cls("FanOutOuter", outer_fields_extended)

    outer_builder = (
        GraphBuilder(outer_state_cls)
        .add_fan_out_node(
            "fan_out_node",
            subgraph=inner_compiled,
            items_field="products",
            item_field="input",
            collect_field=stores_in,
            target_field="results",
        )
        .add_edge("fan_out_node", END)
        .set_entry("fan_out_node")
    )
    outer_compiled = outer_builder.compile()

    initial = cast("dict[str, Any]", case.get("initial_state") or {})
    state_kwargs: dict[str, Any] = {}
    for field_name, field_spec in outer_fields_extended.items():
        if field_name in initial:
            state_kwargs[field_name] = initial[field_name]
        elif "default" in field_spec:
            state_kwargs[field_name] = field_spec["default"]
    state_instance = outer_state_cls(**state_kwargs)

    handles = [outer_compiled.attach_observer(c) for c in collectors.values()]
    try:
        metadata = cast("dict[str, Any] | None", case.get("caller_metadata"))
        # ``is not None`` so an explicit empty mapping reaches invoke().
        if metadata is not None:
            await outer_compiled.invoke(state_instance, metadata=metadata)
        else:
            await outer_compiled.invoke(state_instance)
    finally:
        for handle in handles:
            handle.remove()
        await outer_compiled.drain()
        # Release the underlying httpx.AsyncClient connection pool.
        await provider.aclose()

    expected = cast("dict[str, Any]", case.get("expected") or {})
    observer_expectations = cast("dict[str, Any]", expected.get("observers") or {})
    for name, expectations in observer_expectations.items():
        collector = collectors.get(name)
        if collector is None:
            raise AssertionError(f"fixture references unknown observer {name!r}")
        _assert_observer_expectations(name, collector, cast("dict[str, Any]", expectations))


async def _run_typed_event_branches_case(case: Mapping[str, Any]) -> None:
    """Parallel-branches case (055): each named branch runs an
    LLM-calling node.
    """
    import json

    import httpx

    from openarmature.graph import END, BranchSpec, GraphBuilder
    from openarmature.llm import OpenAIProvider, UserMessage

    from .adapter import build_state_cls

    collectors, populate_caller_metadata = _parse_typed_observers(case)

    mock_responses = list(cast("list[dict[str, Any]]", case.get("mock_llm") or []))

    def _handler(_request: httpx.Request) -> httpx.Response:
        if not mock_responses:
            raise AssertionError("mock_llm queue exhausted")
        spec_resp = mock_responses.pop(0)
        body = cast("dict[str, Any]", spec_resp.get("body") or {})
        return httpx.Response(
            int(spec_resp.get("status", 200)),
            content=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )

    provider = OpenAIProvider(
        base_url="http://mock-llm.test",
        model=_mock_model_from_first_response(case) or "test-model",
        api_key="test",
        transport=httpx.MockTransport(_handler),
        populate_caller_metadata=populate_caller_metadata,
    )

    inner_subgraphs = cast("dict[str, Any]", case["inner_subgraphs"])

    def _build_branch(branch_name: str) -> Any:
        inner_spec = cast("dict[str, Any]", inner_subgraphs[branch_name])
        ask_spec = cast("dict[str, Any]", inner_spec["nodes"]["ask"]["calls_llm"])
        stores_in = cast("str", ask_spec.get("stores_response_in", "score"))
        msgs_spec = cast("list[dict[str, str]]", ask_spec.get("messages", []))
        msgs = [UserMessage(content=m["content"]) for m in msgs_spec if m.get("role") == "user"]
        inner_state_cls = build_state_cls(
            f"Branch_{branch_name}",
            {stores_in: {"type": "string", "default": ""}},
        )

        async def _body(_s: Any, _msgs: Any = msgs, _stores: str = stores_in) -> dict[str, str]:
            response = await provider.complete(list(_msgs))
            content = response.message.content
            assert isinstance(content, str)
            return {_stores: content}

        builder = GraphBuilder(inner_state_cls).add_node("ask", _body).add_edge("ask", END).set_entry("ask")
        return builder.compile()

    branches_spec = cast("dict[str, Any]", case["nodes"]["branches_node"]["parallel_branches"])
    branch_names = cast("list[str]", branches_spec["branches"])
    branches_map = {name: BranchSpec(subgraph=_build_branch(name)) for name in branch_names}

    outer_state_fields = cast("dict[str, dict[str, Any]]", case["state"]["fields"])
    outer_state_cls = build_state_cls("ParallelBranchesOuter", outer_state_fields)

    outer_builder = (
        GraphBuilder(outer_state_cls)
        .add_parallel_branches_node("branches_node", branches=branches_map)
        .add_edge("branches_node", END)
        .set_entry("branches_node")
    )
    outer_compiled = outer_builder.compile()

    initial = cast("dict[str, Any]", case.get("initial_state") or {})
    state_kwargs: dict[str, Any] = {}
    for field_name, field_spec in outer_state_fields.items():
        if field_name in initial:
            state_kwargs[field_name] = initial[field_name]
        elif "default" in field_spec:
            state_kwargs[field_name] = field_spec["default"]
    state_instance = outer_state_cls(**state_kwargs)

    handles = [outer_compiled.attach_observer(c) for c in collectors.values()]
    try:
        metadata = cast("dict[str, Any] | None", case.get("caller_metadata"))
        # ``is not None`` so an explicit empty mapping reaches invoke().
        if metadata is not None:
            await outer_compiled.invoke(state_instance, metadata=metadata)
        else:
            await outer_compiled.invoke(state_instance)
    finally:
        for handle in handles:
            handle.remove()
        await outer_compiled.drain()
        # Release the underlying httpx.AsyncClient connection pool.
        await provider.aclose()

    expected = cast("dict[str, Any]", case.get("expected") or {})
    observer_expectations = cast("dict[str, Any]", expected.get("observers") or {})
    for name, expectations in observer_expectations.items():
        collector = collectors.get(name)
        if collector is None:
            raise AssertionError(f"fixture references unknown observer {name!r}")
        _assert_observer_expectations(name, collector, cast("dict[str, Any]", expectations))
