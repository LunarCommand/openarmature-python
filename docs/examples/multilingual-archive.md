# Multilingual archive

!!! info "Source"
    [https://github.com/LunarCommand/openarmature-python/blob/main/examples/multilingual-archive/main.py](https://github.com/LunarCommand/openarmature-python/blob/main/examples/multilingual-archive/main.py){target="_blank" rel="noopener"}

Answer English questions from lunar mission notes written in six
languages, with a cited answer and no translation step.

## Overview

An archive keeps each mission note in the language its agency wrote
it in: Chinese for Chang'e, Russian for Luna, Japanese for SLIM, Hindi
for Chandrayaan, Korean for Danuri, English for Artemis. A researcher
asks in English. Translating the whole archive first would work, and
would have to be redone for every new note and every new language.

Multilingual embedding and rerank models avoid that. They place a
question and a note close together when they mean the same thing,
whatever language each is in. The pipeline is the same as
[retrieval-augmented answering](retrieval-rag.md):

1. **Retrieve.** Embed the question and rank the notes by cosine
   similarity. Keep the top five.
2. **Rerank.** Score those five against the question with Jina's
   multilingual reranker and keep the top three.
3. **Answer.** Claude reads the three notes, in their own languages,
   and writes an English answer with the ids of the notes it used.

## What it teaches

- **`JinaEmbeddingProvider` and `JinaRerankProvider`** from
  `openarmature.retrieval`, with multilingual models.
- **`input_type` as Jina's `task`.** `input_type="document"` goes out
  as `retrieval.passage` and `input_type="query"` as
  `retrieval.query`, so the code holds no instruction text.
- **Usage on the retrieval events.** Jina reports tokens on both
  surfaces. The observer reads them from `EmbeddingEvent.usage` and
  `RerankEvent.usage`.
- **Structured output on
  [`AnthropicProvider`](../model-providers/anthropic.md).** The answer
  node passes `response_schema=ArchiveAnswer`, a Pydantic class, and
  reads `response.parsed` as an instance of it. The provider sends the
  schema as `output_config.format`, the Messages API's native
  structured output.
- **`extra="forbid"` on the schema class.** The Messages API needs
  `additionalProperties: false` on every object in the schema, and a
  Pydantic model produces that with `ConfigDict(extra="forbid")`.
  Without it, the request is rejected.
- **The structured-output path on the event.** The observer prints
  `LlmCompletionEvent.structured_output_path`, which reads `native`
  here.

## How to run

```bash
uv sync --group examples
JINA_API_KEY=jina_... ANTHROPIC_API_KEY=sk-ant-... \
  uv run python examples/multilingual-archive/main.py
```

| Variable | Default | Notes |
| --- | --- | --- |
| `JINA_API_KEY` | required | embeddings and rerank |
| `JINA_EMBED_MODEL` | `jina-embeddings-v3` | |
| `JINA_RERANK_MODEL` | `jina-reranker-v3` | |
| `ANTHROPIC_API_KEY` | required | the answer |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | |
| `ANTHROPIC_BASE_URL` | `https://api.anthropic.com` | |

Pass a question on the command line to ask it instead of the three
built-in ones:

```bash
JINA_API_KEY=jina_... ANTHROPIC_API_KEY=sk-ant-... \
  uv run python examples/multilingual-archive/main.py \
  "Which spacecraft carries a camera for permanently shadowed regions?"
```

## The graph

```mermaid
flowchart TD
  start([start])
  retrieve[retrieve]
  rerank[rerank]
  answer[answer]
  stop([end])

  start --> retrieve --> rerank --> answer --> stop
```

The notes are embedded once before the first question, outside the
graph.

## Reading the output

```
indexed 8 notes in 6 languages

Q: Which missions brought lunar samples back to Earth, and how much did each return?
   [obs] embed  jina-embeddings-v3: 1 in, 1024d, 32 tokens
   [obs] rerank jina-reranker-v3: 5 in, top 3, 478 tokens
   [obs] answer claude-opus-5-5: 603 in / 153 out, structured output native
   reranked notes: 1 (Chinese), 4 (Russian), 3 (Russian)
   A: Two missions in the notes returned lunar samples. Luna 16 (September
      1970) was the first automatic station to bring lunar soil back to
      Earth, about 101 grams. Chang'e 5 (December 2020) ... returned about
      1,731 grams. ...
   sources: 4 (Russian), 1 (Chinese)
```

- **`reranked notes`** are the three notes Claude read. For this
  question, a Chinese note and a Russian note answer it, and a second
  Russian note, about Luna 9, came along as the third candidate.
- **`sources`** are the notes Claude says it used. Luna 9 is left out,
  because it landed but brought nothing back.
- **The answer** is in English, with figures taken from the Chinese
  and Russian text.
- **`structured output native`** means the schema went out as
  `output_config.format`.

The answer's wording changes from run to run. The sources should
not.
