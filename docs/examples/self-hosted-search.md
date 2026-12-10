# Self-hosted search

!!! info "Source"
    [https://github.com/LunarCommand/openarmature-python/blob/main/examples/self-hosted-search/main.py](https://github.com/LunarCommand/openarmature-python/blob/main/examples/self-hosted-search/main.py){target="_blank" rel="noopener"}

Search a lunar rover's maintenance log with an embedding model and a
reranker that both run on your own hardware, and get back the entries
that answer a question, or nothing when none does.

## Overview

A rover team keeps its maintenance log on its own servers. A
technician asks a question in plain words, such as "why did the drive
motor overheat?", and wants the log entries that answer it, best
first. The log never leaves the team's hardware, so both models run
in [Text Embeddings Inference](../retrieval-providers/tei.md)
containers on the same machine.

The search has the two stages of [retrieval-augmented
answering](retrieval-rag.md), without the LLM at the end:

1. **Retrieve.** Embed the question and rank the log by cosine
   similarity. Keep the top five.
2. **Rerank.** Score those five against the question with a
   cross-encoder, keep the top three, and drop anything under a score
   cutoff.

The cutoff is what makes "nothing found" possible. Cosine similarity
always has a closest entry, even for a question the log knows nothing
about. The reranker's score says how well an entry answers the
question, so a low score can mean "no answer here".

## What it teaches

- [`TeiEmbeddingProvider` and
  `TeiRerankProvider`](../retrieval-providers/tei.md) against
  self-hosted servers, one per model, with no API key.
- **`ready()` at startup.** Each provider reads its server's
  `GET /info` and raises `ProviderInvalidModel` when the server runs
  another model, or the wrong kind of model. Swapping the two URLs is
  caught here, before the first search. A server that is down, or that
  answers with a server error, raises `ProviderUnavailable`. The demo
  stops on any readiness failure and names the server that failed.
- **An asymmetric model's query instruction.** BGE embedding models
  expect a search query to begin with an instruction, and documents
  to be embedded as they are. The provider is built with
  `query_prefix`, so `input_type="query"` adds the instruction and
  `input_type="document"` leaves the log entries unchanged.
- **Reranked results that carry their text.** With
  `RerankRuntimeConfig(return_documents=True)`, TEI echoes each
  document, so `ScoredDocument.document` holds the entry. The provider
  never fills it in itself, so the demo falls back to the log when a
  server leaves it out. `ScoredDocument.index` is the result's position
  in the candidate list passed to `rerank()`, not in the log, and the
  demo maps it back to a log entry through the candidates.
- **A score cutoff.** `MIN_SCORE` drops weak matches. The right value
  depends on the reranker model, so tune it on questions your users
  ask.
- **No usage.** TEI reports no token counts, so `usage` is `None` on
  every response and event. The observer prints it as "not reported".

## How to run

Start the two TEI containers first. [Self-hosting
TEI](../retrieval-providers/tei.md) has the `docker run` commands for
the models below. Then:

```bash
uv sync --group examples
uv run python examples/self-hosted-search/main.py
```

| Variable | Default | Notes |
| --- | --- | --- |
| `TEI_EMBED_URL` | `http://localhost:8083` | the embedding server's root |
| `TEI_RERANK_URL` | `http://localhost:8082` | the reranker server's root |
| `TEI_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | the server's `--model-id`, or its `--served-model-name` if set |
| `TEI_RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` | the server's `--model-id`, or its `--served-model-name` if set |

The query instruction in the code is the one BGE models expect. A
different embedding model may want a different instruction, or none.

Pass a question on the command line to search for it instead of the
three built-in ones:

```bash
uv run python examples/self-hosted-search/main.py "What went wrong with the camera?"
```

## The graph

```mermaid
flowchart TD
  start([start])
  retrieve[retrieve]
  rerank[rerank]
  stop([end])

  start --> retrieve --> rerank --> stop
```

The log is embedded once before the first search, outside the graph.
`ready()` also runs before the graph, since a wrong model should stop
the program rather than fail one search.

## Reading the output

```
indexed 10 log entries

Q: Why did the drive motor overheat?
   [obs] embed  BAAI/bge-small-en-v1.5: 1 in, 384d, usage not reported
   [obs] rerank BAAI/bge-reranker-v2-m3: 5 in, top 3, usage not reported
   [0.96] entry 5
          Lunar day 16: the left-front drive motor overheated a second time.
          ...
   [0.76] entry 0
          Lunar day 12: the left-front drive motor overheated, reaching 85 C
          ...

Q: What damaged the wheels?
   ...
   [0.66] entry 3
          Lunar day 14: the right-rear wheel was damaged crossing a field of
          ...

Q: When is the next crew rotation?
   ...
   no entry in the log answers this
```

- **The first question** finds both overheating entries, best first.
- **The second question** returns one entry. Cosine similarity passed
  two drive-motor entries to the reranker along with the wheel entry,
  because their wording is close. The reranker scored both near zero,
  and the cutoff dropped them.
- **The third question** has no answer in the log. Every candidate
  scores under the cutoff, so the search returns nothing.
- **`[obs]` lines** come from the `EmbeddingEvent` and `RerankEvent`
  of the calls made inside the graph. The demo drains the graph after
  each question so they print before its results.

Scores vary a little with the TEI version and hardware. The order and
the cutoff's effect should hold.
