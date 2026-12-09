"""openarmature demo: answer questions from mission notes in many languages.

**Use case:** An archive of lunar mission notes holds each record in the
language its agency wrote it in: Chinese for Chang'e, Russian for Luna,
Japanese for SLIM, Hindi for Chandrayaan, Korean for Danuri, English for
Artemis. A researcher asks in English and gets an English answer that cites
the notes it came from, whatever language they are in. Nothing is translated
ahead of time.

**Demonstrates:** `JinaEmbeddingProvider` and `JinaRerankProvider`, whose
multilingual models put a question and a note in the same space whatever
their languages. `AnthropicProvider` writing the answer with structured
output: `response_schema` is a Pydantic class, and `Response.parsed` comes
back as an instance of it.

**What's interesting in the implementation:**

- Jina realizes `input_type` as its own `task` field, so
  `input_type="document"` embeds the notes for retrieval and
  `input_type="query"` embeds the question for searching them, with no
  instruction text in the code.
- Jina reports token usage on both surfaces, and the observer prints it from
  the `EmbeddingEvent` and `RerankEvent`.
- The answer node asks for an `ArchiveAnswer` (the answer, and the ids of the
  notes it used). `AnthropicProvider` sends the schema as
  `output_config.format`, the Messages API's native structured output, and
  the observer prints the path from the call's `LlmCompletionEvent`. The
  Messages API needs `additionalProperties: false` on every object in that
  schema, so the class sets `extra="forbid"`.

Run it with a Jina key and an Anthropic key:

    JINA_API_KEY=jina_... ANTHROPIC_API_KEY=sk-ant-... \\
      uv run python examples/multilingual-archive/main.py

`JINA_EMBED_MODEL` and `JINA_RERANK_MODEL` pick the Jina models (defaults
`jina-embeddings-v3` and `jina-reranker-v3`), and `ANTHROPIC_MODEL` the
answering model (default `claude-opus-5-5`). Pass your own question as
arguments to ask it instead.
"""

from __future__ import annotations

import asyncio
import math
import os
import sys
import textwrap
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr

from openarmature.graph import (
    END,
    CompiledGraph,
    EmbeddingEvent,
    GraphBuilder,
    LlmCompletionEvent,
    ObserverEvent,
    RerankEvent,
    State,
)
from openarmature.llm import AnthropicProvider, RuntimeConfig, SystemMessage, UserMessage
from openarmature.retrieval import (
    EmbeddingRuntimeConfig,
    JinaEmbeddingProvider,
    JinaRerankProvider,
)

# ---------------------------------------------------------------------------
# The archive: (language, note). A note's id is its index in this list.
# ---------------------------------------------------------------------------

NOTES: list[tuple[str, str]] = [
    (
        "Chinese",
        "嫦娥四号于2019年1月3日在月球背面南极-艾特肯盆地内的冯·卡门撞击坑着陆，"
        "是人类探测器首次在月球背面实现软着陆。",
    ),
    (
        "Chinese",
        "嫦娥五号于2020年12月在风暴洋北部采集样品，并将约1731克月球样品带回地球。",
    ),
    (
        "Japanese",
        "小型月着陸実証機SLIMは2024年1月20日に月面へ着陸し、目標地点から100メートル以内に"
        "降りるピンポイント着陸を実証した。降下中にメインエンジンの1基が失われたため、"
        "機体は倒立した姿勢で止まった。",
    ),
    (
        "Russian",
        "Автоматическая станция «Луна-9» 3 февраля 1966 года совершила первую в истории "
        "мягкую посадку на Луну и передала на Землю первые панорамы лунной поверхности.",
    ),
    (
        "Russian",
        "«Луна-16» в сентябре 1970 года стала первой автоматической станцией, доставившей "
        "на Землю образцы лунного грунта, около 101 грамма.",
    ),
    (
        "Hindi",
        "चंद्रयान-3 का विक्रम लैंडर 23 अगस्त 2023 को चंद्रमा के दक्षिणी ध्रुव के पास उतरा। "
        "भारत वहाँ उतरने वाला पहला देश बना।",
    ),
    (
        "Korean",
        "다누리는 2022년 12월 달 궤도에 진입한 한국 최초의 달 궤도선으로, 영구 음영 지역을 "
        "촬영하는 NASA의 섀도캠을 싣고 있다.",
    ),
    (
        "English",
        "Artemis I sent an uncrewed Orion capsule around the Moon in November and December "
        "2022 and tested its heat shield on a fast return to Earth.",
    ),
]

QUESTIONS = (
    "Which missions brought lunar samples back to Earth, and how much did each return?",
    "Which lander came to rest upside down, and why?",
    "Who was first to land near the Moon's south pole?",
)

# How many notes cosine retrieval hands to the reranker, and how many the
# reranker passes on to the answer.
RETRIEVE_K = 5
RERANK_K = 3

# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

# Built on first use, never at import time, so importing this module (as the
# smoke test does) opens no connection pool and needs no keys.
_embedder: JinaEmbeddingProvider | None = None
_reranker: JinaRerankProvider | None = None
_answerer: AnthropicProvider | None = None

# The notes' vectors, in NOTES order. Built once in main() before any question.
_note_vectors: list[list[float]] = []


def _get_embedder() -> JinaEmbeddingProvider:
    global _embedder
    if _embedder is None:
        _embedder = JinaEmbeddingProvider(
            model=os.environ.get("JINA_EMBED_MODEL", "jina-embeddings-v3"),
            api_key=os.environ["JINA_API_KEY"],
        )
    return _embedder


def _get_reranker() -> JinaRerankProvider:
    global _reranker
    if _reranker is None:
        _reranker = JinaRerankProvider(
            model=os.environ.get("JINA_RERANK_MODEL", "jina-reranker-v3"),
            api_key=os.environ["JINA_API_KEY"],
        )
    return _reranker


def _get_answerer() -> AnthropicProvider:
    global _answerer
    if _answerer is None:
        _answerer = AnthropicProvider(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
            api_key=SecretStr(os.environ["ANTHROPIC_API_KEY"]),
            base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        )
    return _answerer


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# State and the answer's shape
# ---------------------------------------------------------------------------


class ArchiveAnswer(BaseModel):
    # Anthropic's structured output needs additionalProperties: false on every
    # object in the schema, which extra="forbid" produces.
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(description="The answer in English, from the notes only.")
    sources: list[int] = Field(description="The ids of the notes the answer uses.")


class ArchiveState(State):
    question: str
    # Note ids from cosine retrieval, best first.
    candidates: list[int] = Field(default_factory=list[int])
    # Note ids after reranking, best first.
    ranked: list[int] = Field(default_factory=list[int])
    answer: ArchiveAnswer | None = None


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


async def retrieve(state: ArchiveState) -> Mapping[str, Any]:
    if not _note_vectors:
        raise RuntimeError("the archive is not indexed; call _index_notes() before invoking the graph")
    # input_type="query" goes out as Jina's task "retrieval.query".
    response = await _get_embedder().embed(
        [state.question],
        config=EmbeddingRuntimeConfig(input_type="query"),
    )
    question_vector = response.vectors[0]
    ranked = sorted(
        range(len(_note_vectors)),
        key=lambda i: _cosine(question_vector, _note_vectors[i]),
        reverse=True,
    )
    return {"candidates": ranked[:RETRIEVE_K]}


async def rerank(state: ArchiveState) -> Mapping[str, Any]:
    response = await _get_reranker().rerank(
        state.question,
        [NOTES[i][1] for i in state.candidates],
        top_k=RERANK_K,
    )
    # result.index points into the candidate list, so map it back to a note id.
    return {"ranked": [state.candidates[result.index] for result in response.results]}


async def answer(state: ArchiveState) -> Mapping[str, Any]:
    notes = "\n".join(f"[{i}] ({NOTES[i][0]}) {NOTES[i][1]}" for i in state.ranked)
    response = await _get_answerer().complete(
        [
            SystemMessage(
                content=(
                    "You answer questions from a lunar mission archive. Use only the notes "
                    "given, whatever language they are in, and answer in English. List the ids "
                    "of the notes you used. If the notes do not answer the question, say so and "
                    "list no sources."
                )
            ),
            UserMessage(content=f"Notes:\n{notes}\n\nQuestion: {state.question}"),
        ],
        response_schema=ArchiveAnswer,
        # The Messages API requires max_tokens.
        config=RuntimeConfig(max_tokens=1024),
    )
    return {"answer": response.parsed}


def build_graph() -> CompiledGraph[ArchiveState]:
    return (
        GraphBuilder(ArchiveState)
        .add_node("retrieve", retrieve)
        .add_node("rerank", rerank)
        .add_node("answer", answer)
        .add_edge("retrieve", "rerank")
        .add_edge("rerank", "answer")
        .add_edge("answer", END)
        .set_entry("retrieve")
        .compile()
    )


async def trace(event: ObserverEvent) -> None:
    if isinstance(event, EmbeddingEvent):
        tokens = event.usage.input_tokens if event.usage is not None else "?"
        print(f"   [obs] embed  {event.model}: {event.input_count} in, {event.dimensions}d, {tokens} tokens")
    elif isinstance(event, RerankEvent):
        tokens = event.usage.input_tokens if event.usage is not None else "?"
        print(
            f"   [obs] rerank {event.model}: {event.document_count} in, "
            f"top {event.result_count}, {tokens} tokens"
        )
    elif isinstance(event, LlmCompletionEvent):
        usage = event.usage
        tokens = "?" if usage is None else f"{usage.prompt_tokens} in / {usage.completion_tokens} out"
        print(f"   [obs] answer {event.model}: {tokens}, structured output {event.structured_output_path}")


async def _index_notes() -> None:
    # Embed every note once, outside the graph. input_type="document" goes out
    # as Jina's task "retrieval.passage".
    global _note_vectors
    response = await _get_embedder().embed(
        [text for _, text in NOTES],
        config=EmbeddingRuntimeConfig(input_type="document"),
    )
    _note_vectors = response.vectors


def _describe(note_id: int) -> str:
    return f"{note_id} ({NOTES[note_id][0]})"


def _cite(note_id: int, given: Sequence[int]) -> str:
    # The model picks the source ids, so one may name a note it was not given.
    return _describe(note_id) if note_id in given else f"{note_id} (not one of the notes given)"


async def main() -> None:
    missing = [key for key in ("JINA_API_KEY", "ANTHROPIC_API_KEY") if not os.environ.get(key)]
    if missing:
        sys.exit(f"Set {' and '.join(missing)} to run this example.")
    question = " ".join(sys.argv[1:]).strip()
    questions = (question,) if question else QUESTIONS
    graph = build_graph()
    graph.attach_observer(trace)
    try:
        # Build all three providers before any billed call, so a key or URL the
        # Anthropic provider rejects stops the run before Jina is used.
        _get_embedder()
        _get_reranker()
        _get_answerer()
        await _index_notes()
        print(f"indexed {len(_note_vectors)} notes in {len({lang for lang, _ in NOTES})} languages\n")
        for question in questions:
            print(f"Q: {question}")
            final = await graph.invoke(ArchiveState(question=question))
            # Observer events are delivered in the background. Draining here
            # prints this question's [obs] lines before its answer.
            await graph.drain()
            print(f"   reranked notes: {', '.join(_describe(i) for i in final.ranked)}")
            if final.answer is None:
                continue
            print("   A: " + "\n      ".join(textwrap.wrap(final.answer.answer, width=70)))
            sources = ", ".join(_cite(i, final.ranked) for i in final.answer.sources)
            print(f"   sources: {sources or 'none'}\n")
    finally:
        await graph.drain()
        for provider in (_embedder, _reranker, _answerer):
            if provider is not None:
                await provider.aclose()


if __name__ == "__main__":
    asyncio.run(main())
