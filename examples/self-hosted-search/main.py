"""openarmature demo: search a rover's maintenance log on your own hardware.

**Use case:** A lunar rover team keeps its maintenance log on its own
servers and does not send it to a hosted API. A technician asks a question in
plain words ("why did the drive motor overheat?") and gets back the log
entries that answer it, best first. When nothing in the log answers the
question, the search says so instead of returning the least-bad entry.

**Demonstrates:** `TeiEmbeddingProvider` and `TeiRerankProvider` against
self-hosted Text Embeddings Inference servers, one per model. `ready()` at
startup, which checks that each server runs the model it was bound to and the
right kind of model. The retrieve-then-rerank pattern with no LLM in the loop.

**What's interesting in the implementation:**

- The embedding model is asymmetric: BGE models expect a search query to
  start with an instruction and the documents to be embedded as they are.
  TEI realizes `input_type` on the client side here, so the provider is built
  with `query_prefix`, and `input_type="query"` adds it while
  `input_type="document"` sends the entries unchanged.
- TEI echoes each document's text on rerank when asked, so the results carry
  `ScoredDocument.document`. `ScoredDocument.index` is a position in the
  candidate list passed to `rerank()`, not in the log, so the demo maps it
  back to a log entry through the candidates.
- The reranker's scores run from 0 to 1, and the demo drops anything under
  `MIN_SCORE`. A question the log can't answer then returns nothing, rather
  than the closest unrelated entry.
- TEI reports no token usage, so `usage` is `None` on every response and event.

Start the two TEI containers first (see the "Self-hosting TEI" docs page),
then run:

    uv run python examples/self-hosted-search/main.py

`TEI_EMBED_URL` and `TEI_RERANK_URL` point at the servers (defaults
`http://localhost:8083` and `http://localhost:8082`); `TEI_EMBED_MODEL` and
`TEI_RERANK_MODEL` name the models they run. Pass your own question as
arguments to search the log for it.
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
    RerankEvent,
    State,
)
from openarmature.llm import LlmProviderError, ProviderInvalidModel
from openarmature.retrieval import (
    EmbeddingRuntimeConfig,
    RerankRuntimeConfig,
    TeiEmbeddingProvider,
    TeiRerankProvider,
)

# ---------------------------------------------------------------------------
# The maintenance log. In a real deployment it is thousands of entries and
# the vectors live in a vector store; here it is inline so the demo is
# self-contained. Several entries share vocabulary (motors, heaters,
# batteries) so the reranker has something to sort out.
# ---------------------------------------------------------------------------

LOG: list[str] = [
    (
        "Lunar day 12: the left-front drive motor overheated, reaching 85 C on the climb out "
        "of the crater. Regolith had packed into its cooling fins. Cleaned the fins with the "
        "brush tool and added a fin check to the pre-drive list."
    ),
    (
        "Lunar day 12: battery pack B lost 9 percent of its charge overnight. The pack heater "
        "had cycled on more often than planned to hold the cells above freezing."
    ),
    (
        "Lunar day 13: the mast camera's lens cover stuck half open after a cold night. "
        "Running its heater for ten minutes freed it."
    ),
    (
        "Lunar day 14: the right-rear wheel was damaged crossing a field of sharp rocks thrown "
        "out by a recent impact, and two cleats tore off its tread. Route planning now keeps "
        "the rover away from fresh impact debris."
    ),
    (
        "Lunar day 15: the high-gain antenna dropped its lock on Earth for six minutes "
        "behind a ridge. Moved the comms pass to a point with a clear line of sight."
    ),
    (
        "Lunar day 16: the left-front drive motor overheated a second time. The fins were "
        "clean, so the fault was a worn bearing raising friction. Swapped the motor for the "
        "spare."
    ),
    (
        "Lunar day 17: the drill stalled 40 centimeters down in a layer of ice-cemented "
        "regolith. Switched to the hammer mode and reached 60 centimeters."
    ),
    (
        "Lunar day 18: the radiator panel collected a dust film after the drill run and "
        "rejected less heat. Tilted it into the sun's glare and let the vibration of driving "
        "shake most of it off."
    ),
    (
        "Lunar day 19: solar array output fell 12 percent with the sun low on the horizon. "
        "Expected at this latitude; no action taken."
    ),
    (
        "Lunar day 20: the arm's wrist joint read 3 degrees off after a hard stop. "
        "Recalibrated it against the fiducial marks on the deck."
    ),
]

# BGE's query instruction. The model was trained with it on queries and
# without it on documents.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

# How many entries cosine retrieval hands to the reranker, how many the
# reranker keeps, and the lowest reranker score that counts as an answer.
# The cutoff depends on the reranker model: tune it on the questions your
# users ask. This one gives a loosely worded match a few hundredths and an
# unrelated entry about one hundredth or less.
RETRIEVE_K = 5
RERANK_K = 3
MIN_SCORE = 0.02

QUESTIONS = (
    "Why did the drive motor overheat?",
    "What damaged the wheels?",
    "When is the next crew rotation?",
)

# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

# Built on first use, never at import time, so importing this module (as the
# smoke test does) opens no connection pool.
_embedder: TeiEmbeddingProvider | None = None
_reranker: TeiRerankProvider | None = None

# The log's vectors, in LOG order. Built once in main() before any search.
_log_vectors: list[list[float]] = []


def _get_embedder() -> TeiEmbeddingProvider:
    global _embedder
    if _embedder is None:
        _embedder = TeiEmbeddingProvider(
            base_url=os.environ.get("TEI_EMBED_URL", "http://localhost:8083"),
            model=os.environ.get("TEI_EMBED_MODEL", "BAAI/bge-small-en-v1.5"),
            query_prefix=BGE_QUERY_INSTRUCTION,
        )
    return _embedder


def _get_reranker() -> TeiRerankProvider:
    global _reranker
    if _reranker is None:
        _reranker = TeiRerankProvider(
            base_url=os.environ.get("TEI_RERANK_URL", "http://localhost:8082"),
            model=os.environ.get("TEI_RERANK_MODEL", "BAAI/bge-reranker-v2-m3"),
        )
    return _reranker


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


class Match(BaseModel):
    entry: int
    score: float
    text: str


class SearchState(State):
    question: str
    # LOG indices from cosine retrieval, best first.
    candidates: list[int] = Field(default_factory=list[int])
    # Reranked entries at or above MIN_SCORE, best first.
    matches: list[Match] = Field(default_factory=list[Match])


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


async def retrieve(state: SearchState) -> Mapping[str, Any]:
    if not _log_vectors:
        raise RuntimeError("the log is not indexed; call _index_log() before invoking the graph")
    # input_type="query" makes the provider prepend the BGE instruction.
    response = await _get_embedder().embed(
        [state.question],
        config=EmbeddingRuntimeConfig(input_type="query"),
    )
    question_vector = response.vectors[0]
    ranked = sorted(
        range(len(_log_vectors)),
        key=lambda i: _cosine(question_vector, _log_vectors[i]),
        reverse=True,
    )
    return {"candidates": ranked[:RETRIEVE_K]}


async def rerank(state: SearchState) -> Mapping[str, Any]:
    response = await _get_reranker().rerank(
        state.question,
        [LOG[i] for i in state.candidates],
        top_k=RERANK_K,
        config=RerankRuntimeConfig(return_documents=True),
    )
    # result.index points into the candidate list passed above, so it maps
    # back to a LOG index through state.candidates. TEI echoes the text when
    # asked; the provider never fills document in, so fall back to the log.
    matches: list[Match] = []
    for result in response.results:
        if result.relevance_score < MIN_SCORE:
            continue
        entry = state.candidates[result.index]
        text = result.document if result.document is not None else LOG[entry]
        matches.append(Match(entry=entry, score=result.relevance_score, text=text))
    return {"matches": matches}


def build_graph() -> CompiledGraph[SearchState]:
    return (
        GraphBuilder(SearchState)
        .add_node("retrieve", retrieve)
        .add_node("rerank", rerank)
        .add_edge("retrieve", "rerank")
        .add_edge("rerank", END)
        .set_entry("retrieve")
        .compile()
    )


async def trace(event: ObserverEvent) -> None:
    # The calls made inside nodes reach observers as typed events. TEI reports
    # no usage, so it prints as "not reported".
    if isinstance(event, EmbeddingEvent):
        usage = "not reported" if event.usage is None else f"{event.usage.input_tokens} tokens"
        print(f"   [obs] embed  {event.model}: {event.input_count} in, {event.dimensions}d, usage {usage}")
    elif isinstance(event, RerankEvent):
        usage = "not reported" if event.usage is None else str(event.usage)
        print(
            f"   [obs] rerank {event.model}: {event.document_count} in, "
            f"top {event.result_count}, usage {usage}"
        )


async def _index_log() -> None:
    # Embed the whole log once, outside the graph, as documents (no prefix).
    # embed() over a list returns one vector per entry, in LOG order. A list
    # longer than the provider's chunk_size goes out in several requests and
    # comes back stitched in order.
    global _log_vectors
    response = await _get_embedder().embed(
        LOG,
        config=EmbeddingRuntimeConfig(input_type="document"),
    )
    _log_vectors = response.vectors


async def _check_servers() -> None:
    # ready() reads each server's GET /info, then sends one probe request.
    # ProviderInvalidModel means the server runs another model or the wrong
    # kind of model (the two URLs swapped), or the probe got a 404 because the
    # URL has a path on it. One server at a time, so no probe is still running
    # when main() closes the clients.
    servers: tuple[tuple[str, TeiEmbeddingProvider | TeiRerankProvider], ...] = (
        ("embedding", _get_embedder()),
        ("rerank", _get_reranker()),
    )
    for kind, provider in servers:
        try:
            await provider.ready()
        except ProviderInvalidModel as exc:
            sys.exit(
                f"The {kind} server at {provider.base_url} is not running the model this demo "
                f"expects, or the URL is wrong: {exc}"
            )
        except LlmProviderError as exc:
            sys.exit(f"The {kind} server at {provider.base_url} is not ready: {exc}")


async def main() -> None:
    question = " ".join(sys.argv[1:]).strip()
    questions = (question,) if question else QUESTIONS
    graph = build_graph()
    graph.attach_observer(trace)
    try:
        await _check_servers()
        await _index_log()
        print(f"indexed {len(_log_vectors)} log entries\n")

        for question in questions:
            print(f"Q: {question}")
            final = await graph.invoke(SearchState(question=question))
            # Observer events are delivered in the background. Draining here
            # prints this question's [obs] lines before its results.
            await graph.drain()
            if not final.matches:
                print("   no entry in the log answers this\n")
                continue
            for match in final.matches:
                print(f"   [{match.score:.2f}] entry {match.entry}")
                print(textwrap.indent(textwrap.fill(match.text, width=68), "          "))
            print()
    finally:
        await graph.drain()
        if _embedder is not None:
            await _embedder.aclose()
        if _reranker is not None:
            await _reranker.aclose()


if __name__ == "__main__":
    asyncio.run(main())
