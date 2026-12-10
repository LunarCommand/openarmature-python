# Report triage

!!! info "Source"
    [https://github.com/LunarCommand/openarmature-python/blob/main/examples/report-triage/main.py](https://github.com/LunarCommand/openarmature-python/blob/main/examples/report-triage/main.py){target="_blank" rel="noopener"}

Route crew trouble reports at a lunar base to the team that owns them,
using embeddings alone, and send a close call to a person.

## Overview

The maintenance desk gets free-text trouble reports from the crew.
Each belongs to one of four teams: power, life support,
communications or mobility. Most are easy to route and a few aren't:
a rover radio that cuts out when the drive motors are under load could
be a radio fault or a motor fault.

The desk has past reports each team handled. Triage embeds those, and
averages each team's vectors into one. A new report goes to the team
whose average it is closest to, but only when that team leads the
runner-up by a margin. Anything closer goes to a person, who is better
at the hard cases than a guess.

No LLM is involved. Classification with embeddings is cheap and fast,
which suits a desk that routes many short reports.

## What it teaches

- **`CohereEmbeddingProvider`** from `openarmature.retrieval`.
- **`input_type="classification"`.** Cohere embeds text differently
  for search and for labeling. `query` and `document` are portable
  across every embedding provider; only the Cohere provider takes
  `classification` and `clustering` as input types. Both the past
  reports and the new ones use `classification`, since both sides are
  being labeled. On Jina the same value raises `ProviderInvalidRequest`
  before sending. The OpenAI provider sends the text unchanged, and so
  does TEI unless its `input_type_prompt_map` names the value. See
  [Query vs
  document](../concepts/retrieval.md#query-vs-document-input_type).
- **One call for a batch.** `embed()` over the list of reports returns
  one vector per report, in order.
- **A margin, not only a winner.** The closest team always exists.
  `MIN_MARGIN` decides when its lead is enough to route without a
  person.
- **Billed tokens on the event.** Cohere reports them, and the
  observer prints them from `EmbeddingEvent.usage`, along with the
  `input_type` the call was made with.

## How to run

```bash
uv sync --group examples
COHERE_API_KEY=... uv run python examples/report-triage/main.py
```

| Variable | Default | Notes |
| --- | --- | --- |
| `COHERE_API_KEY` | required | |
| `COHERE_EMBED_MODEL` | `embed-v4.0` | |

Pass a report on the command line to triage it instead of the sample
batch:

```bash
COHERE_API_KEY=... uv run python examples/report-triage/main.py \
  "The habitat's solar inverter clicks and the lights flicker at dusk."
```

## The graph

```mermaid
flowchart TD
  start([start])
  embed_reports[embed_reports]
  classify[classify]
  stop([end])

  start --> embed_reports --> classify --> stop
```

The past reports are embedded and averaged once, before the graph
runs. The graph takes the whole batch of new reports in one
invocation.

## Reading the output

```
embedded 16 past reports for 4 teams

   [obs] embed embed-v4.0: 5 reports, 1536d, input_type classification, 73 tokens billed

- Oxygen in the airlock reads low after every cycle.
  -> life support (lead over power: 0.061)
- Video calls home freeze for about a minute twice a day.
  -> communications (lead over life support: 0.110)
- The rover's brakes squeal and it takes longer to stop on the run down to
  the landing pad.
  -> mobility (lead over communications: 0.094)
- The greenhouse heater trips its breaker every time the grow lights come
  on.
  -> power (lead over life support: 0.118)
- The rover's radio cuts out whenever its drive motors are under load.
  -> a person: too close to call between communications and mobility (lead 0.011)
```

- **The lead** is the cosine similarity to the closest team minus the
  similarity to the runner-up.
- **Four reports are routed.** Each leads by well over `MIN_MARGIN`.
- **The rover radio goes to a person.** Communications wins by 0.011,
  which is too close to call.
- **More past reports per team** make the averages steadier and the
  leads clearer. Tune `MIN_MARGIN` on reports your desk has already
  routed.
