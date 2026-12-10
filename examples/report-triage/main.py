"""openarmature demo: route crew trouble reports to the team that owns them.

**Use case:** The maintenance desk at a lunar base gets free-text trouble
reports from the crew. Each one belongs to a team: power, life support,
communications or mobility. Triage compares a new report with a few past
reports each team handled and sends it to the closest team. A report that
sits between two teams goes to a person rather than to a guess.

**Demonstrates:** `CohereEmbeddingProvider` with
`input_type="classification"`, the embedding purpose Cohere offers for
labeling text, as opposed to search. Classification by nearest team, using
embeddings alone and no LLM. One `embed()` call for a whole batch of reports.

**What's interesting in the implementation:**

- `input_type="classification"` is a Cohere value. `query` and `document`
  work on every embedding provider, but only the Cohere provider takes
  `classification` and `clustering` as input types. Jina raises
  `ProviderInvalidRequest` on them before sending. The OpenAI provider sends
  the text unchanged, and so does TEI unless its `input_type_prompt_map`
  names the value.
- The past reports and the new ones are embedded with the same input type,
  since both sides are being labeled, not searched.
- Each team is the average of its past reports' vectors. A report goes to the
  team whose average it is closest to, but only when that team wins by at
  least `MIN_MARGIN`. A close call goes to a person.
- Cohere reports billed tokens, which the observer prints from the
  `EmbeddingEvent`.

Run it with a Cohere key:

    COHERE_API_KEY=... uv run python examples/report-triage/main.py

`COHERE_EMBED_MODEL` picks the model (default `embed-v4.0`). Pass a report as
arguments to triage it instead of the sample batch.
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from openarmature.graph import (
    END,
    CompiledGraph,
    EmbeddingEvent,
    GraphBuilder,
    ObserverEvent,
    State,
)
from openarmature.retrieval import CohereEmbeddingProvider, EmbeddingRuntimeConfig

# ---------------------------------------------------------------------------
# Past reports each team handled. A real desk would use dozens per team; a few
# are enough to show the method.
# ---------------------------------------------------------------------------

PAST_REPORTS: dict[str, list[str]] = {
    "power": [
        "Battery bank 2 is down to 40 percent by morning even though the panels charged it fully.",
        "The main bus voltage sags whenever the drill and the habitat heaters run at once.",
        "One string of the solar array reads zero output after the rover parked beside it.",
        "The fuel cell's output drops whenever the habitat draws its evening peak load.",
    ],
    "life support": [
        "Cabin CO2 climbed to 0.8 percent during the night shift.",
        "The water recovery unit is producing less clean water than it did last week.",
        "Humidity in the habitat stays above 70 percent and condensation is forming on the walls.",
        "The cabin air smells stale and the scrubber fan sounds weaker than usual.",
    ],
    "communications": [
        "The link to Earth drops for a few seconds every time the relay satellite passes behind the ridge.",
        "Suit radios crackle and cut out when the crew walks to the far side of the crater.",
        "Telemetry from the rover arrives with gaps and corrupted packets.",
        "The habitat antenna has lost its pointing and needs realigning toward Earth.",
    ],
    "mobility": [
        "The pressurized rover pulls to the left at speeds above 10 km/h.",
        "A wheel motor on the unpressurized rover grinds on slopes.",
        "The cargo trailer's suspension bottoms out on small rocks.",
        "The rover's steering is stiff and its turning circle has grown since the last traverse.",
    ],
}

NEW_REPORTS = [
    "Oxygen in the airlock reads low after every cycle.",
    "Video calls home freeze for about a minute twice a day.",
    "The rover's brakes squeal and it takes longer to stop on the run down to the landing pad.",
    "The greenhouse heater trips its breaker every time the grow lights come on.",
    "The rover's radio cuts out whenever its drive motors are under load.",
]

# The lowest lead the closest team must have over the runner-up, in cosine
# similarity, for the report to be routed without a person looking at it.
# Tune it on reports your desk has already routed.
MIN_MARGIN = 0.03

# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

# Built on first use, never at import time, so importing this module (as the
# smoke test does) opens no connection pool and needs no key.
_embedder: CohereEmbeddingProvider | None = None

# One vector per team: the average of its past reports. Built once in main().
_team_vectors: dict[str, list[float]] = {}

CLASSIFY = EmbeddingRuntimeConfig(input_type="classification")


def _get_embedder() -> CohereEmbeddingProvider:
    global _embedder
    if _embedder is None:
        _embedder = CohereEmbeddingProvider(
            model=os.environ.get("COHERE_EMBED_MODEL", "embed-v4.0"),
            api_key=os.environ["COHERE_API_KEY"],
        )
    return _embedder


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _mean(vectors: Sequence[Sequence[float]]) -> list[float]:
    return [sum(column) / len(vectors) for column in zip(*vectors, strict=True)]


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class Triage(BaseModel):
    report: str
    # The closest team. The report goes there only when review_reason is None.
    nearest_team: str
    score: float
    runner_up: str
    margin: float
    # None when the report is routed; the reason when a person must decide.
    review_reason: str | None = None


class TriageState(State):
    reports: list[str]
    vectors: list[list[float]] = Field(default_factory=list[list[float]])
    results: list[Triage] = Field(default_factory=list[Triage])


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


async def embed_reports(state: TriageState) -> Mapping[str, Any]:
    # One call for the whole batch; one vector per report, in order.
    response = await _get_embedder().embed(state.reports, config=CLASSIFY)
    return {"vectors": response.vectors}


async def classify(state: TriageState) -> Mapping[str, Any]:
    if not _team_vectors:
        raise RuntimeError("the teams are not embedded; call _embed_teams() before invoking the graph")
    results: list[Triage] = []
    for report, vector in zip(state.reports, state.vectors, strict=True):
        scores = sorted(
            ((_cosine(vector, team_vector), team) for team, team_vector in _team_vectors.items()),
            reverse=True,
        )
        (best_score, best), (second_score, second) = scores[0], scores[1]
        margin = best_score - second_score
        reason = None if margin >= MIN_MARGIN else f"too close to call between {best} and {second}"
        results.append(
            Triage(
                report=report,
                nearest_team=best,
                score=best_score,
                runner_up=second,
                margin=margin,
                review_reason=reason,
            )
        )
    return {"results": results}


def build_graph() -> CompiledGraph[TriageState]:
    return (
        GraphBuilder(TriageState)
        .add_node("embed_reports", embed_reports)
        .add_node("classify", classify)
        .add_edge("embed_reports", "classify")
        .add_edge("classify", END)
        .set_entry("embed_reports")
        .compile()
    )


async def trace(event: ObserverEvent) -> None:
    if isinstance(event, EmbeddingEvent):
        tokens = event.usage.input_tokens if event.usage is not None else "?"
        print(
            f"   [obs] embed {event.model}: {event.input_count} reports, {event.dimensions}d, "
            f"input_type {event.request_params.get('input_type')}, {tokens} tokens billed"
        )


async def _embed_teams() -> None:
    # Embed every past report in one call, outside the graph, then average
    # each team's vectors into one.
    global _team_vectors
    teams = list(PAST_REPORTS)
    texts = [report for team in teams for report in PAST_REPORTS[team]]
    response = await _get_embedder().embed(texts, config=CLASSIFY)
    vectors = iter(response.vectors)
    _team_vectors = {team: _mean([next(vectors) for _ in PAST_REPORTS[team]]) for team in teams}


async def main() -> None:
    if not os.environ.get("COHERE_API_KEY"):
        sys.exit("Set COHERE_API_KEY to run this example.")
    report = " ".join(sys.argv[1:]).strip()
    reports = [report] if report else NEW_REPORTS
    graph = build_graph()
    graph.attach_observer(trace)
    try:
        await _embed_teams()
        past = sum(len(reports) for reports in PAST_REPORTS.values())
        print(f"embedded {past} past reports for {len(_team_vectors)} teams\n")

        final = await graph.invoke(TriageState(reports=reports))
        await graph.drain()
        print()
        for result in final.results:
            print(textwrap.fill(result.report, width=76, initial_indent="- ", subsequent_indent="  "))
            if result.review_reason is None:
                print(f"  -> {result.nearest_team} (lead over {result.runner_up}: {result.margin:.3f})")
            else:
                print(f"  -> a person: {result.review_reason} (lead {result.margin:.3f})")
    finally:
        await graph.drain()
        if _embedder is not None:
            await _embedder.aclose()


if __name__ == "__main__":
    asyncio.run(main())
