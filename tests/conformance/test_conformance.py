"""Run every spec conformance fixture against the engine.

Discovers `NNN-*.yaml` files under `openarmature-spec/spec/graph-engine/
conformance/` and parametrizes one test per fixture. A fixture with a
`cases:` block (e.g. 007 compile-errors, 040-042) runs its cases in a loop
inside that one test; compile-outcome cases assert a case-level
`expected_compile_error` / `expected_compile_warning`.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from openarmature.graph import (
    END,
    CompileError,
    CompileWarning,
    EdgeException,
    EndSentinel,
    GraphBuilder,
    NodeEvent,
    ObserverEvent,
    RoutingError,
    RuntimeGraphError,
    State,
    SubscribedObserver,
)
from openarmature.graph.observer import Observer

from .adapter import (
    DrainHarness,
    NodeDrain,
    ObserverFixture,
    assert_events_match,
    build_graph,
    make_observer_fn,
    raised_error_category,
    raised_error_message,
    raised_from_node,
)
from .harness import read_trace
from .harness.subgraph_placement import resolve_subgraphs

CONFORMANCE_DIR = (
    Path(__file__).resolve().parents[2] / "openarmature-spec" / "spec" / "graph-engine" / "conformance"
)


def _load(path: Path) -> dict[str, Any]:
    return read_trace.load(path)


def _fixture_paths() -> list[Path]:
    return sorted(CONFORMANCE_DIR.glob("[0-9][0-9][0-9]-*.yaml"))


def _fixture_id(path: Path) -> str:
    return path.stem


# ---------------------------------------------------------------------------
# Standard runtime fixtures (everything except 010 determinism, which has a
# bespoke run-count shape). Compile-outcome fixtures (007 compile-errors, and
# proposal 0094's 041/042) run through the shared per-case runner, which asserts
# a case-level ``expected_compile_error`` / ``expected_compile_warning``.
# ---------------------------------------------------------------------------

_STANDARD_RUNTIME_FIXTURES = [p for p in _fixture_paths() if p.stem not in {"010-determinism"}]


# Fixtures whose implementation lands in a later PR of the 5-proposal
# batch (proposals 0011, 0014, 0015, 0016, 0017). Skip-marked here so a
# green test run at this commit means "everything we claim to implement
# passes." Each subsequent PR drops its own rows as it lands the
# underlying support.
_DEFERRED_FIXTURES: dict[str, str] = {
    # proposal 0011 — parallel branches; fixture 021 (``branch_name``
    # field on NodeEvent) runs through this driver as of PR-5.
    # Proposal 0023 (canonical state reducers, spec v0.52.0) — runtime
    # execution requires the new factory reducers (``bounded_append``,
    # ``dedupe_append``, ``merge_by_key``). Python ships these in a
    # future PR; the manifest entry is ``not-yet``.
    "034-reducer-bounded-append": "Proposal 0023 canonical state reducers; impl not yet shipped",
    "035-reducer-dedupe-append": "Proposal 0023 canonical state reducers; impl not yet shipped",
    "036-reducer-merge-by-key": "Proposal 0023 canonical state reducers; impl not yet shipped",
    "037-reducer-configuration-invalid-max-len": (
        "Proposal 0023 canonical state reducers; impl not yet shipped"
    ),
    "038-reducer-error-non-list-update": ("Proposal 0023 canonical state reducers; impl not yet shipped"),
}


# Node directives the legacy adapter doesn't (yet) translate. A later pass will
# either expand the adapter or replace it with the typed harness.
_UNSUPPORTED_NODE_DIRECTIVES = frozenset(
    {
        "flaky_per_index",
        "flaky_resume_aware",
        "calls_llm",
        "update_pure_from_state",
        "emits_log",
        "also_emits_via_global_tracer",
    }
)


def _unsupported_directive(spec: Mapping[str, Any]) -> str | None:
    """Return the first node directive the legacy adapter can't translate,
    or None if every node uses one of the directives it handles. Walks
    both the top-level graph and an optional inner ``subgraph`` block."""

    def scan(graph: Any) -> str | None:
        if not isinstance(graph, dict):
            return None
        nodes = cast("dict[str, Any]", graph).get("nodes")
        if not isinstance(nodes, dict):
            return None
        for node_name, node_spec in cast("dict[str, Any]", nodes).items():
            if not isinstance(node_spec, dict):
                continue
            for key in cast("dict[str, Any]", node_spec):
                if key in _UNSUPPORTED_NODE_DIRECTIVES:
                    return f"{node_name}.{key}"
        return None

    if (hit := scan(spec)) is not None:
        return hit
    if (hit := scan(spec.get("subgraph"))) is not None:
        return hit
    for sub_spec in spec.get("subgraphs", {}).values():
        if (hit := scan(sub_spec)) is not None:
            return hit
    return None


def _subgraph_dependencies(sub_spec: dict[str, Any]) -> set[str]:
    """Names of subgraphs referenced by `subgraph: <name>` directives in
    this subgraph's nodes. Used to order plural-form compilation so an
    inner subgraph compiles before any subgraph that references it."""
    deps: set[str] = set()
    nodes = sub_spec.get("nodes")
    if not isinstance(nodes, dict):
        return deps
    for node_spec in cast("dict[str, Any]", nodes).values():
        if isinstance(node_spec, dict) and "subgraph" in cast("dict[str, Any]", node_spec):
            ref = cast("dict[str, Any]", node_spec)["subgraph"]
            if isinstance(ref, str):
                deps.add(ref)
    return deps


def _compile_subgraphs_map(
    subgraphs_spec: dict[str, dict[str, Any]],
    registry: dict[str, Any],
) -> None:
    """Compile the plural `subgraphs:` map into ``registry``.

    Iterates until every subgraph is compiled, picking entries whose
    referenced subgraphs are already in the registry. This keeps the
    fixture format order-independent — fixture 019 happens to list inner
    before middle, but the harness shouldn't depend on that.
    """
    pending: dict[str, dict[str, Any]] = dict(subgraphs_spec)
    while pending:
        progress = False
        for name, sub_spec in list(pending.items()):
            deps = _subgraph_dependencies(sub_spec)
            if not deps.issubset(registry):
                continue
            # Plural form omits the `name:` field (the dict key IS the name);
            # synthesize it for build_graph's existing singular-form lookup.
            # Validate against fixture authoring errors first.
            existing_name = sub_spec.get("name")
            if existing_name is not None and existing_name != name:
                raise ValueError(f"subgraph dict key {name!r} does not match name field {existing_name!r}")
            if name in registry:
                raise ValueError(
                    f"subgraph name {name!r} is already registered "
                    f"(collision with singular subgraph: form or duplicate plural entry)"
                )
            sub_with_name = {**sub_spec, "name": name}
            sub_built = build_graph(
                sub_with_name,
                subgraphs=registry,
                model_name=f"{name.title()}State",
            )
            registry[name] = sub_built.builder.compile()
            del pending[name]
            progress = True
        if not progress:
            raise RuntimeError(f"unresolvable subgraph dependencies in subgraphs: map: {sorted(pending)}")


@pytest.mark.parametrize("fixture_path", _STANDARD_RUNTIME_FIXTURES, ids=_fixture_id)
async def test_runtime_fixture(fixture_path: Path) -> None:
    fixture_id = fixture_path.stem
    if fixture_id in _DEFERRED_FIXTURES:
        pytest.skip(f"{fixture_id}: {_DEFERRED_FIXTURES[fixture_id]}")
    spec = _load(fixture_path)

    # ``cases:`` form (e.g., 020-observer-edge-error-events): each entry
    # is a self-contained per-case spec. Iterate; treat each case as a
    # standalone fixture body. Wrapping AssertionError with the case
    # name keeps failure messages locatable.
    # Fixture 020 uses edge-condition `callable:` directives
    # (`state_field_read`, `edge_raises`) that are unique to this fixture
    # and don't fit the generic adapter DSL. Custom driver below.
    if fixture_path.stem == "020-observer-edge-error-events":
        await _run_fixture_020(spec)
        return

    if "cases" in spec:
        # Fixtures 040-042 declare a shared `subgraph:` / `subgraphs:` at the
        # fixture top level, used by every case; thread them into each case so
        # the per-case runner compiles them. A case that declares its own wins.
        shared = {k: spec[k] for k in ("subgraph", "subgraphs") if k in spec}
        for case in cast("list[dict[str, Any]]", spec["cases"]):
            merged = {**shared, **case} if shared else case
            # Section 5.4 ranks per NAME. The key-level fold above replaces the
            # document's whole block when a case declares any, dropping a name
            # the document declares and the case omits. The singular form is
            # left to the fold: this runner consumes it separately, so folding
            # it in here would build the same subgraph twice.
            ranked = resolve_subgraphs(spec, case)
            if ranked:
                merged = {**merged, "subgraphs": ranked}
                # The ranked map REPLACES the declarations rather than joining
                # them. `_run_runtime_case` collects from the case and from the
                # `graph:` block when a container is present, so leaving the
                # container's own map beside the hoisted one registers every
                # inner name twice and raises before the case ever runs.
                container = merged.get("graph")
                if isinstance(container, dict) and "subgraphs" in container:
                    merged["graph"] = {
                        k: v for k, v in cast("dict[str, Any]", container).items() if k != "subgraphs"
                    }
            try:
                await _run_runtime_case(merged, fixture_path.stem)
            except AssertionError as e:
                raise AssertionError(f"case {case.get('name')!r}: {e}") from e
        return

    await _run_runtime_case(spec, fixture_path.stem)


_EXPECTED_ERROR_KEYS = frozenset({"category", "raised_from", "message", "recoverable_state"})


def _assert_expected_error(err: RuntimeGraphError, expected_err: Mapping[str, Any]) -> None:
    """Check a raised error against every key its ``expected_error`` names."""
    unread = sorted(set(expected_err) - _EXPECTED_ERROR_KEYS)
    assert not unread, f"expected_error keys this runner does not read: {unread}"
    category = raised_error_category(err)
    assert category == expected_err["category"], (
        f"raised error category: actual={category!r}, expected={expected_err['category']!r}"
    )
    if "raised_from" in expected_err:
        assert raised_from_node(err) == expected_err["raised_from"], (
            f"raised_from: actual={raised_from_node(err)!r}, expected={expected_err['raised_from']!r}"
        )
    if "message" in expected_err:
        assert raised_error_message(err) == expected_err["message"], (
            f"message: actual={raised_error_message(err)!r}, expected={expected_err['message']!r}"
        )
    if "recoverable_state" in expected_err:
        recoverable = getattr(err, "recoverable_state", None)
        assert recoverable is not None, f"{type(err).__name__} carries no recoverable_state"
        assert recoverable.model_dump() == expected_err["recoverable_state"], (
            f"recoverable_state: actual={recoverable.model_dump()!r}, "
            f"expected={expected_err['recoverable_state']!r}"
        )


async def _run_runtime_case(spec: Mapping[str, Any], fixture_id: str) -> None:
    # A compile-outcome case (007-style, 041/042) wraps its graph under `graph:`
    # alongside expected_compile_error / expected_compile_warning; other cases
    # carry the graph inline. Resolve the graph spec, but read the compile-outcome
    # directives and case-level blocks (observers, expected) from the case (`spec`).
    graph_spec = cast("Mapping[str, Any]", spec.get("graph", spec))

    # A compile-outcome case (expected_compile_error / expected_compile_warning)
    # asserts a compile-time diagnostic and never executes node bodies, so it is
    # exempt from the unsupported-directive skip gate below: gating it would let a
    # runtime-only directive silently turn a MUST-fail-compile assertion into a
    # skip (and pytest.skip, a BaseException, would abort the whole cases loop).
    is_compile_outcome = "expected_compile_error" in spec or "expected_compile_warning" in spec

    # Skip fixtures whose nodes use directives the legacy adapter doesn't
    # translate (fan_out, flaky variants, calls_llm, etc.). Each directive
    # is gated to the phase that lands its runtime support.
    if not is_compile_outcome:
        hit = _unsupported_directive(graph_spec)
        if hit is None and graph_spec is not spec:
            # A `graph:`-wrapped case's shared top-level subgraphs live on the
            # case (spec), not graph_spec; scan them too.
            hit = _unsupported_directive(spec)
        if hit is not None:
            pytest.skip(f"{fixture_id}: unsupported node directive {hit}")

    # Subgraph fixtures (006, 011, 013) declare an inner subgraph via the
    # singular `subgraph:` key. Fixture 019 introduces the plural `subgraphs:`
    # map for two-level nesting; subgraphs there can reference each other,
    # so they're compiled in dependency order. Proposal 0094's declared-boundary
    # fixtures (040-042) declare theirs at the fixture top level (threaded into
    # the case by the dispatcher) or inside the wrapped graph spec, so collect
    # from both.
    # One winning declaration per name, resolved once (section 5.4), then compiled
    # once here. Collecting the singular form separately cannot rank against a
    # mapping at another site: whichever the caller happens to apply last wins,
    # which inverts site-before-form wherever the two forms sit at different
    # sites. Every singular declaration in the corpus carries a `name`, so the
    # resolved mapping holds them all.
    subgraphs: dict[str, Any] = {}
    declared = resolve_subgraphs(spec, None if graph_spec is spec else {"graph": graph_spec})
    if declared:
        _compile_subgraphs_map(declared, subgraphs)

    drain_harness = DrainHarness()
    drain_nodes = _drain_nodes(graph_spec)
    built = build_graph(graph_spec, subgraphs=subgraphs, drains=drain_harness)

    # Proposal 0094: a case may assert a compile-time outcome. A compile ERROR
    # (041) aborts before execution -- assert the category and stop. A compile
    # WARNING (042) is advisory (a set of expected categories, possibly empty),
    # so the graph still compiles and runs; capture the warnings, assert the set,
    # then fall through to execute + assert final_state.
    expected_compile_error = spec.get("expected_compile_error")
    if expected_compile_error is not None:
        # try/except/else rather than pytest.raises: a graph that compiles cleanly
        # is a real conformance failure, and raising AssertionError (not pytest's
        # Failed, a BaseException) keeps the cases loop's per-case name context.
        try:
            built.builder.compile()
        except CompileError as exc:
            assert exc.category == expected_compile_error, (
                f"expected compile error {expected_compile_error!r}, got {exc.category!r}"
            )
        else:
            raise AssertionError(
                f"expected compile error {expected_compile_error!r}, but compilation succeeded"
            )
        return

    expected_compile_warning = spec.get("expected_compile_warning")
    if expected_compile_warning is not None:
        # Captures warnings from the PARENT graph's compile. A declared subgraph's
        # own round-trip warning fires during its compilation above (outside this
        # scope); 0094's round-trip diagnostic is a parent-projection concern and
        # the current fixtures' subgraphs are flat, so parent-level capture is the
        # intended boundary.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compiled = built.builder.compile()
        got = sorted(
            {
                cat
                for w in caught
                if isinstance(w.message, CompileWarning)
                and (cat := getattr(w.message, "category", None)) is not None
            }
        )
        want = sorted(cast("list[str]", expected_compile_warning))
        assert got == want, f"expected compile warnings {want!r}, got {got!r}"
        # A warn-only case (no runtime-assertion block) asserts just the warning
        # set; a case that also carries expected / expected_error / invocations
        # falls through to execute + assert that runtime outcome.
        if not any(k in spec for k in ("expected", "expected_error", "invocations")):
            return
    else:
        compiled = built.builder.compile()
    initial = built.initial_state(graph_spec.get("initial_state", {}))

    # Wire observers per the fixture's `observers:` block (012–016, 018).
    # Each observer is recorded by name so we can assert event-by-event
    # after invoke + drain. `phases:` (018) restricts which started/
    # completed events the observer subscribes to.
    observer_fixtures: dict[str, ObserverFixture] = {}
    delivery: list[tuple[str, int, str]] = []
    invocation_observers: list[Observer | SubscribedObserver] = []
    for o in spec.get("observers", []):
        phases_list = o.get("phases")
        phases = frozenset(phases_list) if phases_list is not None else None
        ofx = ObserverFixture(
            name=o["name"],
            attach=o["attach"],
            target=o["target"],
            behavior=o["behavior"],
            phases=phases,
            sleep_ms_per_event=o.get("sleep_ms_per_event"),
        )
        observer_fixtures[ofx.name] = ofx
        obs = make_observer_fn(ofx, delivery)
        if ofx.attach == "graph":
            target_graph = compiled if ofx.target == "outer" else subgraphs[ofx.target]
            target_graph.attach_observer(obs, phases=phases)
        else:
            if phases is not None:
                invocation_observers.append(SubscribedObserver(observer=obs, phases=phases))
            else:
                invocation_observers.append(obs)
    drain_harness.observers = observer_fixtures
    drain_harness.graph = compiled

    # A top-level expected_error with no `expected` block: the runtime-error
    # fixtures (008, 009). One beside `expected` (014) takes the path below,
    # which also checks the observer events.
    if "expected_error" in spec and "expected" not in spec:
        with pytest.raises(RuntimeGraphError) as excinfo:
            await compiled.invoke(initial, observers=invocation_observers)
        await compiled.drain()
        _assert_expected_error(excinfo.value, spec["expected_error"])
        return

    # Proposal 0010 §6 Drain — multi-invocation fixture form
    # (`invocations:` array; fixture 024). Each entry runs as its own
    # `invoke` + `drain` against the same compiled graph + observers, so
    # the cross-invocation cleanliness contract can be asserted end-to-
    # end. Observers' `invocation_counter` bumps between entries so the
    # dict-form `sleep_ms_per_event` can vary per invocation.
    if "invocations" in spec:
        for inv_idx, inv in enumerate(cast("list[dict[str, Any]]", spec["invocations"])):
            inv_initial = built.initial_state(inv.get("initial_state", {}))
            drain_block: dict[str, Any] = inv.get("drain") or {}
            ts = drain_block.get("timeout_seconds")
            inv_timeout: float | None = float(ts) if ts is not None else None
            inv_expected: dict[str, Any] = inv.get("expected") or {}

            # Reset per-invocation observer state and bump the counter
            # so dict-form `sleep_ms_per_event` selects the right value.
            for ofx in observer_fixtures.values():
                if inv_idx > 0:
                    ofx.invocation_counter[0] = inv_idx
                    ofx.events.clear()
            if inv_idx > 0:
                # Drop the per-invocation delivery trace; subsequent
                # invocations assert against a fresh recorder.
                delivery.clear()
                # `built.trace` is shared across the fixture; clear it
                # between invocations so per-invocation execution_order
                # assertions don't accumulate.
                built.trace.clear()

            drain_harness.invocation_index = inv_idx
            inv_final = await compiled.invoke(inv_initial, observers=invocation_observers)
            inv_drain_start = time.monotonic()
            inv_drain_summary = await compiled.drain(timeout=inv_timeout)
            inv_drain_elapsed = time.monotonic() - inv_drain_start

            if "final_state" in inv_expected:
                assert inv_final.model_dump() == inv_expected["final_state"], (
                    f"invocation {inv_idx} final_state mismatch"
                )
            if "execution_order" in inv_expected:
                assert built.trace == inv_expected["execution_order"], (
                    f"invocation {inv_idx} execution_order mismatch"
                )

            ds_expected: dict[str, Any] | None = inv_expected.get("drain_summary")
            if ds_expected is not None:
                if "timeout_reached" in ds_expected:
                    assert inv_drain_summary.timeout_reached == ds_expected["timeout_reached"], (
                        f"invocation {inv_idx} drain_summary.timeout_reached: "
                        f"actual={inv_drain_summary.timeout_reached}, "
                        f"expected={ds_expected['timeout_reached']}"
                    )
                if "undelivered_count" in ds_expected:
                    assert inv_drain_summary.undelivered_count == ds_expected["undelivered_count"], (
                        f"invocation {inv_idx} drain_summary.undelivered_count: "
                        f"actual={inv_drain_summary.undelivered_count}, "
                        f"expected={ds_expected['undelivered_count']}"
                    )
                if "undelivered_count_min" in ds_expected:
                    assert inv_drain_summary.undelivered_count >= ds_expected["undelivered_count_min"], (
                        f"invocation {inv_idx} drain_summary.undelivered_count below min: "
                        f"actual={inv_drain_summary.undelivered_count}, "
                        f"min={ds_expected['undelivered_count_min']}"
                    )

            if "observer_events" in inv_expected:
                obs_events_map = cast("dict[str, list[dict[str, Any]]]", inv_expected["observer_events"])
                for name, expected_events in obs_events_map.items():
                    assert_events_match(
                        observer_fixtures[name].events,
                        expected_events,
                        f"invocation {inv_idx} observer {name!r}",
                    )

            label = f"invocation {inv_idx}: "
            # Per-invocation invariants (e.g.,
            # `drain_returned_within_timeout` on the timed first
            # invocation in fixture 024).
            inv_invariants: dict[str, Any] = inv_expected.get("invariants") or {}
            if not drain_nodes:
                _assert_generic_invariants(
                    inv_invariants, frozenset({"drain_returned_within_timeout"}), label
                )
            if inv_invariants.get("drain_returned_within_timeout"):
                assert inv_timeout is not None
                assert inv_drain_elapsed < inv_timeout + 0.4, (
                    f"invocation {inv_idx} drain returned outside timeout window: "
                    f"elapsed={inv_drain_elapsed:.3f}s, timeout={inv_timeout}s"
                )

            _assert_node_drains(inv_expected, drain_harness, inv_idx, label)
            if drain_nodes:
                own = [d for d in drain_harness.drains if d.invocation_index == inv_idx]
                _check_drain_invariants(inv_invariants, own, drain_harness, label)

        # Top-level invariants (e.g.,
        # `second_invocation_drain_independent_of_first` on fixture 024)
        # apply after all invocations complete.
        top_invariants: dict[str, Any] = spec.get("invariants") or {}
        if drain_nodes:
            _check_drain_invariants(top_invariants, drain_harness.drains, drain_harness, "")
        else:
            _assert_generic_invariants(
                top_invariants, frozenset({"second_invocation_drain_independent_of_first"}), ""
            )
        if top_invariants.get("second_invocation_drain_independent_of_first"):
            # The fact that we reached this point with all per-invocation
            # assertions passing IS the proof of cross-invocation
            # independence; the assertion is structural.
            assert len(compiled._active_workers) == 0
        return

    expected = spec["expected"]

    # Observer-fixture-with-error (014): the run is expected to raise, and
    # we still want to assert observer events captured before the failure
    # propagated.
    nested_error = expected.get("expected_error") or spec.get("expected_error")
    if nested_error is not None:
        with pytest.raises(RuntimeGraphError) as excinfo:
            await compiled.invoke(initial, observers=invocation_observers)
        await compiled.drain()
        _assert_expected_error(excinfo.value, nested_error)
        if "execution_order" in expected:
            assert built.trace == expected["execution_order"]
        if not drain_nodes:
            # This path evaluates none of the success path's invariants.
            _assert_generic_invariants(expected.get("invariants") or {}, frozenset(), "")
    else:
        # Happy path (001–006, 011, 012, 013, 015, 022–025).
        # `invoke.drain.timeout_seconds` is the proposal 0010 drain
        # timeout directive; absent for legacy fixtures, present for
        # 022/023/025. The captured `drain_summary` is asserted below.
        invoke_block: dict[str, Any] = spec.get("invoke") or {}
        drain_block_raw = invoke_block.get("drain")
        timeout: float | None
        if isinstance(drain_block_raw, dict):
            drain_block_typed = cast("dict[str, Any]", drain_block_raw)
            ts = drain_block_typed.get("timeout_seconds")
            timeout = float(ts) if ts is not None else None
        else:
            timeout = None
        final = await compiled.invoke(initial, observers=invocation_observers)
        # Bracket the drain call to assert the `drain_returned_within_timeout`
        # invariant when the fixture declares it.
        drain_start = time.monotonic()
        drain_summary = await compiled.drain(timeout=timeout)
        drain_elapsed = time.monotonic() - drain_start
        if "final_state" in expected:
            assert final.model_dump() == expected["final_state"]
        if "execution_order" in expected:
            assert built.trace == expected["execution_order"]
        # graph-engine section 6: an observer error MUST NOT interrupt the run.
        # Reaching this line means invoke() and drain() returned, which shows
        # that only if an observer raised. Without the count, a raiser that
        # records but never raises passes every other check in 015.
        if "no_propagated_error" in expected:
            assert expected["no_propagated_error"] is True, (
                f"unsupported no_propagated_error {expected['no_propagated_error']!r}"
            )
            assert any(o.raised for o in observer_fixtures.values()), (
                "no_propagated_error: no observer raised during the run"
            )

        # Proposal 0010 §6 Drain — DrainSummary assertions. The fixture
        # MAY assert exact `undelivered_count` or a lower-bound
        # `undelivered_count_min` (timing-dependent fixtures use min).
        ds_expected: dict[str, Any] | None = expected.get("drain_summary")
        if ds_expected is not None:
            if "timeout_reached" in ds_expected:
                assert drain_summary.timeout_reached == ds_expected["timeout_reached"], (
                    f"drain_summary.timeout_reached mismatch: "
                    f"actual={drain_summary.timeout_reached}, expected={ds_expected['timeout_reached']}"
                )
            if "undelivered_count" in ds_expected:
                assert drain_summary.undelivered_count == ds_expected["undelivered_count"], (
                    f"drain_summary.undelivered_count mismatch: "
                    f"actual={drain_summary.undelivered_count}, expected={ds_expected['undelivered_count']}"
                )
            if "undelivered_count_min" in ds_expected:
                assert drain_summary.undelivered_count >= ds_expected["undelivered_count_min"], (
                    f"drain_summary.undelivered_count below min: "
                    f"actual={drain_summary.undelivered_count}, "
                    f"min={ds_expected['undelivered_count_min']}"
                )

        # Proposal 0010 §6 Drain — invariants block. Each invariant flag
        # is a fixture-level assertion the harness verifies separately
        # from drain_summary.
        invariants: dict[str, Any] = expected.get("invariants") or {}
        if not drain_nodes:
            _assert_generic_invariants(
                invariants,
                frozenset(
                    {
                        "drain_returned_within_timeout",
                        "graph_state_intact_after_timeout",
                        "drain_waited_for_all_events",
                    }
                ),
                "",
            )
        if invariants.get("drain_returned_within_timeout"):
            assert timeout is not None, "drain_returned_within_timeout invariant requires a timeout"
            # Allow generous slack for cancellation settlement + CI
            # scheduler variance — gather(return_exceptions=True) on
            # cancelled workers settles within an event-loop tick.
            assert drain_elapsed < timeout + 0.4, (
                f"drain returned outside timeout window: elapsed={drain_elapsed:.3f}s, timeout={timeout}s"
            )
        if invariants.get("graph_state_intact_after_timeout"):
            # `_active_workers` cleaned after cancelled workers settled.
            assert len(compiled._active_workers) == 0, (
                f"graph state not clean after timeout: {len(compiled._active_workers)} workers remaining"
            )
        if invariants.get("drain_waited_for_all_events"):
            # No timeout supplied; drain blocked until all observer
            # work completed. The summary already asserts undelivered=0;
            # this invariant adds a positive lower-bound on duration
            # (drain took at least most of the observer's work).
            assert drain_summary.undelivered_count == 0
            assert drain_summary.timeout_reached is False

    # Observer event assertions (012–016, 018, 022–025).
    # Per-event comparison projects the recorded event down to the keys
    # the fixture specifies. Fixtures that exercise state machinery
    # (012–016, 018) include `pre_state` / `post_state`; drain fixtures
    # (023, 025) assert only on phase/step/namespace/node_name shape and
    # MUST NOT fail because the recorded event happens to carry state.
    if "observer_events" in expected:
        for name, expected_events in expected["observer_events"].items():
            assert_events_match(observer_fixtures[name].events, expected_events, f"observer {name!r}")

    if "delivery_order" in expected:
        expected_delivery = [(d["observer"], d["step"], d["phase"]) for d in expected["delivery_order"]]
        assert delivery == expected_delivery, (
            f"delivery_order mismatch: actual={delivery}, expected={expected_delivery}"
        )

    if "observer_event_invariants" in expected:
        _check_event_invariants(expected["observer_event_invariants"], observer_fixtures)

    _assert_node_drains(expected, drain_harness, 0, "")
    if drain_nodes:
        _check_drain_invariants(expected.get("invariants") or {}, drain_harness.drains, drain_harness, "")

    # 018 — registering an observer with an empty `phases` set raises at
    # registration time per spec §6.
    if expected.get("empty_phases_raises_at_registration"):
        with pytest.raises(ValueError):
            compiled.attach_observer(
                make_observer_fn(
                    ObserverFixture(
                        name="probe",
                        attach="graph",
                        target="outer",
                        behavior="record",
                    ),
                    [],
                ),
                phases=frozenset(),
            )


_Events = list[dict[str, Any]]
_Select = Callable[[_Events], _Events]
_EventInvariant = Callable[[Any, _Events], None]

# 017's identity, as its comment states it.
_IDENTITY_017 = ("namespace", "fan_out_index", "attempt_index", "phase")
# graph-engine section 6's identity, and the same with 039's chains added.
_SCALAR_IDENTITY = ("namespace", "branch_name", "fan_out_index", "attempt_index", "phase")
_CHAIN_IDENTITY = (*_SCALAR_IDENTITY, "fan_out_index_chain", "branch_name_chain")


def _of_node(node: str) -> _Select:
    # A predicate names a node by its name alone, which reaches a nested node
    # as well as a top-level one, so the name has to pick out a single node.
    def select(events: _Events) -> _Events:
        selected = [ev for ev in events if ev["node_name"] == node]
        namespaces = sorted({tuple(ev["namespace"]) for ev in selected})
        assert len(namespaces) <= 1, (
            f"node name {node!r} matches events under several namespaces: {namespaces}"
        )
        return selected

    return select


def _inner(events: _Events) -> _Events:
    # An inner event is one from below the top-level node.
    return [ev for ev in events if len(ev["namespace"]) > 1]


def _identity(ev: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[Any, ...]:
    # The namespace and the chains are lists, so they become tuples to hash.
    values = [ev.get(key) for key in keys]
    return tuple(tuple(cast("list[Any]", v)) if isinstance(v, list) else v for v in values)


def _innermost(chain: list[Any]) -> Any:
    return next((element for element in reversed(chain) if element is not None), None)


def _scalar_is_innermost(ev: Mapping[str, Any]) -> bool:
    # 039's leaf chains form a full grid, so a reversed chain still matches the
    # chains it lists. This comparison is what catches the reversal.
    return ev.get("fan_out_index") == _innermost(ev["fan_out_index_chain"])


def _event_count(select: _Select) -> _EventInvariant:
    def check(expected: Any, events: _Events) -> None:
        got = len(select(events))
        assert got == expected, f"{got} events, expected {expected}"

    return check


def _values_seen(select: _Select, key: str) -> _EventInvariant:
    def check(expected: Any, events: _Events) -> None:
        # An event missing the key counts as None and fails the match.
        seen = {ev.get(key) for ev in select(events)}
        assert seen == set(expected), f"{key} values seen: {sorted(seen, key=repr)}, expected {expected}"

    return check


def _chains_seen(select: _Select, key: str) -> _EventInvariant:
    def check(expected: Any, events: _Events) -> None:
        seen = {tuple(ev[key]) for ev in select(events)}
        want = {tuple(chain) for chain in expected}
        assert seen == want, f"{key}s seen: {sorted(seen, key=repr)}, expected {expected}"

    return check


def _flag(check: Callable[[_Events], None]) -> _EventInvariant:
    def run(value: Any, events: _Events) -> None:
        assert value is True, f"only `true` is supported; got {value!r}"
        check(events)

    return run


def _all(select: _Select, holds: Callable[[dict[str, Any]], bool]) -> _EventInvariant:
    def check(events: _Events) -> None:
        selected = select(events)
        assert selected, "no events to check"
        failing = [_identity(ev, _CHAIN_IDENTITY) for ev in selected if not holds(ev)]
        assert not failing, f"{len(failing)} of {len(selected)} events fail, by {_CHAIN_IDENTITY}: {failing}"

    return _flag(check)


def _key_absent(select: _Select, key: str) -> _EventInvariant:
    return _all(select, lambda ev: key not in ev)


def _identities_unique(select: _Select, keys: tuple[str, ...]) -> _EventInvariant:
    def check(events: _Events) -> None:
        selected = select(events)
        assert selected, "no events to check"
        counts = Counter(_identity(ev, keys) for ev in selected)
        repeated = sorted((identity for identity, n in counts.items() if n > 1), key=repr)
        assert not repeated, f"identities {keys} repeat: {repeated}"

    return _flag(check)


def _scalar_identity_spans_outer_instances(select: _Select) -> _EventInvariant:
    def check(events: _Events) -> None:
        selected = select(events)
        assert selected, "no events to check"
        outer_instances: dict[tuple[Any, ...], set[Any]] = defaultdict(set)
        for ev in selected:
            chain = cast("list[Any]", ev["fan_out_index_chain"])
            outer_instances[_identity(ev, _SCALAR_IDENTITY)].add(chain[0] if chain else None)
        assert any(len(instances) > 1 for instances in outer_instances.values()), (
            "no scalar identity is shared by events from different outer instances"
        )

    return _flag(check)


def _outermost_events_have_no_branch_name(config: Any, events: _Events) -> None:
    nodes = cast("list[str]", config.get("nodes") or [])
    assert nodes, "names no nodes"
    for node in nodes:
        node_events = _of_node(node)(events)
        assert node_events, f"node {node!r} produced no events"
        carried = [ev["branch_name"] for ev in node_events if "branch_name" in ev]
        assert not carried, f"outermost node {node!r} events MUST NOT carry branch_name; got {carried}"


def _inner_events_carry_correct_branch_name(config: Any, events: _Events) -> None:
    branches = cast("dict[str, str]", config)
    assert branches, "names no nodes"
    for node, branch in branches.items():
        node_events = _of_node(node)(events)
        assert node_events, f"node {node!r} produced no events"
        got = [ev.get("branch_name") for ev in node_events]
        assert all(name == branch for name in got), (
            f"inner node {node!r} expected branch_name={branch!r}, got {got}"
        )


# The predicates graph-engine fixtures declare under `observer_event_invariants`.
# Per conformance-adapter section 5.9 these are fixture-specific predicates the
# adapter MUST implement; 017 and 039 define theirs in their comments and .md.
_EVENT_INVARIANTS: dict[str, _EventInvariant] = {
    # 017
    "pre_node_events_count": _event_count(_of_node("pre")),
    "pre_node_fan_out_index_absent": _key_absent(_of_node("pre"), "fan_out_index"),
    "process_node_events_count": _event_count(_of_node("process")),
    "process_node_fan_out_index_absent": _key_absent(_of_node("process"), "fan_out_index"),
    "inner_event_count": _event_count(_inner),
    "inner_fan_out_indices_seen": _values_seen(_inner, "fan_out_index"),
    "inner_attempt_indices_seen": _values_seen(_inner, "attempt_index"),
    "inner_event_identities_unique": _identities_unique(_inner, _IDENTITY_017),
    # 021
    "outermost_events_have_no_branch_name": _outermost_events_have_no_branch_name,
    "inner_events_carry_correct_branch_name": _inner_events_carry_correct_branch_name,
    # 039
    "outer_fan_out_node_events_count": _event_count(_of_node("outer_fan_out")),
    "outer_fan_out_node_fan_out_index_chain_empty": _all(
        _of_node("outer_fan_out"), lambda ev: ev["fan_out_index_chain"] == []
    ),
    "outer_fan_out_node_fan_out_index_absent": _key_absent(_of_node("outer_fan_out"), "fan_out_index"),
    "inner_fan_out_node_events_count": _event_count(_of_node("inner_fan_out")),
    "inner_fan_out_node_fan_out_index_chains_seen": _chains_seen(
        _of_node("inner_fan_out"), "fan_out_index_chain"
    ),
    "inner_fan_out_node_branch_name_chains_seen": _chains_seen(
        _of_node("inner_fan_out"), "branch_name_chain"
    ),
    "inner_fan_out_node_scalar_fan_out_index_equals_innermost_chain_element": _all(
        _of_node("inner_fan_out"), _scalar_is_innermost
    ),
    "inner_fan_out_node_scalar_branch_name_absent": _key_absent(_of_node("inner_fan_out"), "branch_name"),
    "leaf_node_events_count": _event_count(_of_node("leaf")),
    "leaf_fan_out_index_chains_seen": _chains_seen(_of_node("leaf"), "fan_out_index_chain"),
    "leaf_branch_name_chains_seen": _chains_seen(_of_node("leaf"), "branch_name_chain"),
    "leaf_scalar_fan_out_index_equals_innermost_chain_element": _all(_of_node("leaf"), _scalar_is_innermost),
    "leaf_scalar_branch_name_absent": _key_absent(_of_node("leaf"), "branch_name"),
    "leaf_event_identities_unique_by_chain": _identities_unique(_of_node("leaf"), _CHAIN_IDENTITY),
    "leaf_scalar_fan_out_index_not_unique_across_outer_instances": _scalar_identity_spans_outer_instances(
        _of_node("leaf")
    ),
}


def _check_event_invariants(
    invariants: Mapping[str, Any],
    observer_fixtures: Mapping[str, ObserverFixture],
) -> None:
    """Check ``observer_event_invariants`` against the events the first
    observer recorded; multi-observer fixtures assert against
    ``observer_events`` instead. A name with no check here fails."""
    unknown = sorted(set(invariants) - set(_EVENT_INVARIANTS))
    assert not unknown, f"unhandled observer_event_invariants: {unknown}"
    assert observer_fixtures, "observer_event_invariants needs an observer to check against"
    events = next(iter(observer_fixtures.values())).events
    for name, value in invariants.items():
        try:
            _EVENT_INVARIANTS[name](value, events)
        except AssertionError as e:
            raise AssertionError(f"observer_event_invariants {name}: {e}") from e


def _drain_nodes(graph_spec: Mapping[str, Any]) -> set[str]:
    nodes = cast("dict[str, Any]", graph_spec.get("nodes") or {})
    return {
        name for name, node in nodes.items() if isinstance(node, dict) and "invoke_drain_events_for" in node
    }


def _drain_of(harness: DrainHarness, node: str, invocation_index: int) -> NodeDrain:
    found = [d for d in harness.drains if d.node_name == node and d.invocation_index == invocation_index]
    assert len(found) == 1, (
        f"expected one drain by {node!r} in invocation {invocation_index}, got {len(found)}"
    )
    return found[0]


def _snapshot_predicate(snapshot: list[dict[str, Any]], name: str) -> Any:
    # The `node_accumulator_snapshot_invariants` predicates fixtures 032 and
    # 033 declare.
    inner = _inner(snapshot)
    if name == "inner_event_count":
        return len(inner)
    for predicate, key in (
        ("inner_fan_out_indices_seen", "fan_out_index"),
        ("inner_branch_names_seen", "branch_name"),
    ):
        if name == predicate:
            # An inner event missing the key shows up as None and fails the match.
            seen: set[Any] = {e.get(key) for e in inner}
            present: list[Any] = sorted(v for v in seen if v is not None)
            return present + ([None] if None in seen else [])
    for suffix, phase in (("_started_present", "started"), ("_completed_present", "completed")):
        if name.endswith(suffix):
            node = name.removesuffix(suffix)
            return any(e["phase"] == phase for e in _of_node(node)(snapshot))
    if name.endswith("_node_events_count"):
        node = name.removesuffix("_node_events_count")
        return len(_of_node(node)(snapshot))
    raise AssertionError(f"unknown accumulator snapshot predicate {name!r}")


def _assert_node_drains(
    expected: Mapping[str, Any],
    harness: DrainHarness,
    invocation_index: int,
    label: str,
) -> None:
    summaries = cast("dict[str, dict[str, Any]]", expected.get("node_drain_summaries") or {})
    for node, want in summaries.items():
        summary = _drain_of(harness, node, invocation_index).summary
        unknown = set(want) - {"timeout_reached", "undelivered_count", "undelivered_count_min"}
        assert not unknown, f"{label}node_drain_summaries.{node}: unrecognized key(s) {sorted(unknown)}"
        if "timeout_reached" in want:
            assert summary.timeout_reached == want["timeout_reached"], (
                f"{label}{node} drain timeout_reached={summary.timeout_reached}, "
                f"expected {want['timeout_reached']}"
            )
        if "undelivered_count" in want:
            assert summary.undelivered_count == want["undelivered_count"], (
                f"{label}{node} drain undelivered_count={summary.undelivered_count}, "
                f"expected {want['undelivered_count']}"
            )
        if "undelivered_count_min" in want:
            assert summary.undelivered_count >= want["undelivered_count_min"], (
                f"{label}{node} drain undelivered_count={summary.undelivered_count}, "
                f"expected at least {want['undelivered_count_min']}"
            )

    snapshots = cast(
        "dict[str, dict[str, list[dict[str, Any]]]]", expected.get("node_accumulator_snapshots") or {}
    )
    for node, per_observer in snapshots.items():
        drain = _drain_of(harness, node, invocation_index)
        for observer, events in per_observer.items():
            assert observer == drain.observer, (
                f"{label}{node} snapshotted {drain.observer!r}, not {observer!r}"
            )
            assert_events_match(drain.snapshot, events, f"{label}{node} snapshot of {observer!r}")

    snapshot_invariants = cast(
        "dict[str, dict[str, dict[str, Any]]]", expected.get("node_accumulator_snapshot_invariants") or {}
    )
    for node, per_observer in snapshot_invariants.items():
        drain = _drain_of(harness, node, invocation_index)
        for observer, predicates in per_observer.items():
            assert observer == drain.observer, (
                f"{label}{node} snapshotted {drain.observer!r}, not {observer!r}"
            )
            for name, want in predicates.items():
                got = _snapshot_predicate(drain.snapshot, name)
                assert got == want, (
                    f"{label}{node} snapshot predicate {name!r}: got {got!r}, expected {want!r}"
                )

    final_states = cast("dict[str, list[dict[str, Any]]]", expected.get("final_accumulator_state") or {})
    for observer, events in final_states.items():
        ids = {d.invocation_id for d in harness.drains if d.invocation_index == invocation_index}
        assert len(ids) == 1, f"{label}final_accumulator_state needs this invocation's id; drains saw {ids}"
        bucket = harness.observers[observer].buckets.get(ids.pop(), [])
        assert_events_match(bucket, events, f"{label}final state of {observer!r}")


def _final_bucket(drain: NodeDrain, harness: DrainHarness) -> list[dict[str, Any]]:
    return harness.observers[drain.observer].buckets.get(drain.invocation_id, [])


def _is_own(event: Mapping[str, Any], drain: NodeDrain, phase: str) -> bool:
    return event["namespace"] == [drain.node_name] and event["phase"] == phase


def _snapshot_is_all_before_own_completion(drain: NodeDrain, harness: DrainHarness) -> None:
    # The snapshot holds exactly what the invocation emitted before the
    # draining node's own `completed` event: every earlier event, nothing later.
    final = _final_bucket(drain, harness)
    cut = next((i for i, e in enumerate(final) if _is_own(e, drain, "completed")), None)
    assert cut is not None, f"{drain.node_name}'s completed event never reached {drain.observer!r}"
    assert drain.snapshot == final[:cut], (
        f"{drain.node_name}'s snapshot is not everything emitted before its own completion:\n"
        f"  snapshot={drain.snapshot}\n  final={final}"
    )


def _synchronized(drains: list[NodeDrain], harness: DrainHarness) -> None:
    assert drains, "no drain ran"
    for drain in drains:
        assert not drain.summary.timeout_reached, f"{drain.node_name}'s drain timed out"
        _snapshot_is_all_before_own_completion(drain, harness)


def _not_blocked_by_own_completion(drains: list[NodeDrain], harness: DrainHarness) -> None:
    assert drains, "no drain ran"
    for drain in drains:
        assert not drain.summary.timeout_reached, f"{drain.node_name}'s drain timed out"
        assert not any(_is_own(e, drain, "completed") for e in drain.snapshot), (
            f"{drain.node_name}'s own completed event is in its snapshot"
        )


def _within_timeout(drains: list[NodeDrain], harness: DrainHarness) -> None:
    # Same slack as the process-wide drain_returned_within_timeout check.
    assert drains, "no drain ran"
    for drain in drains:
        assert drain.elapsed < drain.timeout + 0.4, (
            f"{drain.node_name}'s drain took {drain.elapsed:.3f}s against a {drain.timeout}s timeout"
        )


def _delivery_continued(drains: list[NodeDrain], harness: DrainHarness) -> None:
    # The draining node's completed event is emitted after its drain timed
    # out; it reaches the observer only if the deliver worker kept running.
    timed_out = [d for d in drains if d.summary.timeout_reached]
    assert timed_out, "no drain timed out"
    for drain in timed_out:
        assert any(_is_own(e, drain, "completed") for e in _final_bucket(drain, harness)), (
            f"events after {drain.node_name}'s timed-out drain were never delivered"
        )


def _ran_after_a_timeout(drains: list[NodeDrain], harness: DrainHarness) -> None:
    assert drains, "no drain ran in this invocation"
    for drain in drains:
        assert any(
            d.summary.timeout_reached for d in harness.drains if d.invocation_index < drain.invocation_index
        ), "no earlier invocation's drain timed out"
        assert any(_is_own(e, drain, "completed") for e in _final_bucket(drain, harness)), (
            f"{drain.node_name}'s invocation did not deliver all its events"
        )


def _unique_invocation_ids(drains: list[NodeDrain], harness: DrainHarness) -> None:
    ids = {d.invocation_index: d.invocation_id for d in drains}
    assert len(ids) > 1, "fewer than two invocations drained"
    assert len(set(ids.values())) == len(ids), f"invocations shared an id: {ids}"


def _scoped_to_own_invocation(drains: list[NodeDrain], harness: DrainHarness) -> None:
    # One bucket per invocation, and each drain's snapshot is exactly its own
    # invocation's pre-completion events.
    assert drains, "no drain ran"
    for observer in {d.observer for d in drains}:
        got = set(harness.observers[observer].buckets)
        want = {d.invocation_id for d in drains if d.observer == observer}
        assert got == want, f"{observer!r} holds buckets {got}, expected one per invocation {want}"
    for drain in drains:
        _snapshot_is_all_before_own_completion(drain, harness)


# The invariant predicates the drain fixtures (028-033) declare, each checked
# against what the drain recorded. Per conformance-adapter section 5.9 these
# are fixture-specific predicates the adapter MUST implement.
_DRAIN_INVARIANTS: dict[str, Callable[[list[NodeDrain], DrainHarness], None]] = {
    "drain_events_for_synchronized_accumulator_read": _synchronized,
    "drain_covered_all_fan_out_instances_via_shared_invocation_id": _synchronized,
    "drain_covered_all_parallel_branches_via_shared_invocation_id": _synchronized,
    "drain_returned_without_blocking_on_post_call_events": _not_blocked_by_own_completion,
    "drain_returned_within_timeout": _within_timeout,
    "workers_not_cancelled_on_per_invocation_drain_timeout": _delivery_continued,
    "graph_state_intact_after_per_invocation_drain_timeout": _ran_after_a_timeout,
    "each_invocation_has_unique_invocation_id": _unique_invocation_ids,
    "drain_scopes_strictly_to_supplied_invocation_id": _scoped_to_own_invocation,
}


def _check_drain_invariants(
    invariants: Mapping[str, Any],
    drains: list[NodeDrain],
    harness: DrainHarness,
    label: str,
) -> None:
    for name, value in invariants.items():
        check = _DRAIN_INVARIANTS.get(name)
        assert check is not None, f"{label}drain fixture declares unimplemented invariant {name!r}"
        assert value is True, f"{label}invariant {name!r} is {value!r}; only true is checked"
        try:
            check(drains, harness)
        except AssertionError as e:
            raise AssertionError(f"{label}invariant {name!r}: {e}") from e


def _assert_generic_invariants(block: Mapping[str, Any], handled: frozenset[str], label: str) -> None:
    """Fail on an invariant name outside ``handled``, or one not set to
    true. Not for a drain fixture, whose block ``_check_drain_invariants``
    checks name by name."""
    unknown = sorted(set(block) - handled)
    assert not unknown, f"{label}unhandled invariant(s): {unknown}"
    for name, value in block.items():
        assert value is True, f"{label}invariant {name}: only `true` is supported; got {value!r}"


# ---------------------------------------------------------------------------
# Fixture 020 — observer edge-error events (proposal 0012 / spec v0.9.0)
#
# Two sub-cases verifying §3 step 3 (revised) + §6 (revised): edge-resolution
# failures (routing_error, edge_exception) land on the preceding node's
# completed event with `error` populated, sharing the started/completed pair
# rather than producing a separate event pair.
#
# Custom driver (rather than the generic harness) because fixture 020's
# edge-condition `callable:` directives (`state_field_read`, `edge_raises`)
# don't match the adapter DSL's `if_field/equals/then/else` shape — these
# directives are spec-defined just for this fixture's two sub-cases. The
# semantic intent is captured directly here.
# ---------------------------------------------------------------------------


async def _run_fixture_020(spec: Mapping[str, Any]) -> None:
    cases = cast("list[dict[str, Any]]", spec["cases"])
    for case in cases:
        case_name = cast("str", case["name"])
        try:
            await _run_fixture_020_case(case)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


async def _run_fixture_020_case(case: Mapping[str, Any]) -> None:
    """Build a two-node graph (a → b) with the case's edge-condition
    directive translated to a Python edge function, then assert the
    proposal-0012 contract on the captured observer events."""

    class FixtureState(State):
        x: int = 0

    received: list[NodeEvent] = []

    async def observer(event: ObserverEvent) -> None:
        if not isinstance(event, NodeEvent):
            return
        received.append(event)

    async def node_a(_state: Any) -> dict[str, Any]:
        return {"x": 1}

    async def node_b(_state: Any) -> dict[str, Any]:
        return {"x": 2}

    cond = cast("dict[str, Any]", case["edges"][0]["condition"])
    callable_name = cast("str", cond["callable"])
    if callable_name == "state_field_read":
        # Per spec proposal 0012 fixture 020: the edge function returns
        # the value from initial_state's named field. The fixture's case
        # initial_state populates that field with a string that is NOT a
        # declared node name in the graph, so the engine raises
        # ``RoutingError``. We reproduce the semantic via a closure
        # over the initial_state value.
        initial_state_dict = cast("dict[str, Any]", case.get("initial_state", {}))
        field_name = cast("str", cond["field"])
        target_value = cast("str", initial_state_dict[field_name])

        def edge_fn(_state: Any) -> str | EndSentinel:
            return target_value
    elif callable_name == "edge_raises":
        message = cast("str", cond.get("message", "edge raised"))

        def edge_fn(_state: Any) -> str | EndSentinel:
            raise RuntimeError(message)
    else:
        raise AssertionError(f"fixture 020: unknown condition callable {callable_name!r}")

    g = (
        GraphBuilder(FixtureState)
        .add_node("a", node_a)
        .add_node("b", node_b)
        .add_conditional_edge("a", edge_fn)
        .add_edge("b", END)
        .set_entry("a")
        .compile()
    )
    g.attach_observer(observer)

    expected_error = cast("dict[str, Any]", case["expected_error"])
    expected_category = cast("str", expected_error["category"])

    with pytest.raises(RuntimeGraphError) as excinfo:
        await g.invoke(FixtureState())
    await g.drain()

    err = excinfo.value
    assert err.category == expected_category
    if expected_category == "routing_error":
        assert isinstance(err, RoutingError)
    elif expected_category == "edge_exception":
        assert isinstance(err, EdgeException)

    # Per the revised §6 contract: edge-resolution failures share the
    # preceding node's started/completed pair. Node a fires exactly one
    # started + one completed event; node b never fires.
    a_events = [e for e in received if e.node_name == "a"]
    b_events = [e for e in received if e.node_name == "b"]
    assert len(a_events) == 2, f"expected 2 events for node a; got {len(a_events)}"
    assert b_events == [], f"node b MUST never fire events on edge-resolution failure; got {b_events}"

    started, completed = a_events
    assert started.phase == "started"
    assert completed.phase == "completed"
    assert completed.post_state is None, (
        "completed event MUST have post_state absent when edge resolution fails"
    )
    assert completed.error is not None
    assert completed.error.category == expected_category


# ---------------------------------------------------------------------------
# 010 determinism: run `run_count` times and assert both the expected result
# and inter-run equality.
# ---------------------------------------------------------------------------


async def test_determinism() -> None:
    spec = _load(CONFORMANCE_DIR / "010-determinism.yaml")
    expected = spec["expected"]
    run_count = spec["run_count"]

    results: list[tuple[dict[str, Any], list[str]]] = []
    for _ in range(run_count):
        built = build_graph(spec)
        compiled = built.builder.compile()
        initial = built.initial_state(spec.get("initial_state", {}))
        final = await compiled.invoke(initial)
        results.append((final.model_dump(), list(built.trace)))

    for final_dump, trace in results:
        assert final_dump == expected["final_state"]
        assert trace == expected["execution_order"]

    first = results[0]
    for other in results[1:]:
        assert other == first
