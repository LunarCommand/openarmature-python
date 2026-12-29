# LLMs

The graph engine has no concept of LLMs or tools. A node is just an
async function that reads typed state and returns a partial update.
Calling an LLM is one of the things a node can do during that call, the
same way it might read a file, hit a database, or invoke an internal
service. This page covers the patterns that emerge once you start
mixing LLM calls into graph nodes.

## LLM calls are async IO inside a node

Construct one [`Provider`](../reference/llm.md) when your application
owns its lifecycle (entry-point coroutine, FastAPI startup event,
lazy on-first-use) and share it across nodes. Each `complete()` call
carries the full message list and returns a
[`Response`](../reference/llm.md); the provider is stateless and
reentrant, so multiple nodes (or fan-out instances) can call into it
concurrently without coordination.

`OpenAIProvider` eagerly opens an `httpx.AsyncClient` in its
constructor; that client must be closed with `await provider.aclose()`
to release the connection pool. Constructing the provider as a
module-level side effect (`provider = OpenAIProvider(...)` at the top
of the file) leaks the client in tooling, tests, and docs-build
processes that import the module without running your shutdown path.
Prefer lazy construction or an explicit lifecycle hook.

```python
import os
from openarmature.llm import OpenAIProvider, UserMessage

_provider_instance: OpenAIProvider | None = None


def _get_provider() -> OpenAIProvider:
    global _provider_instance
    if _provider_instance is None:
        _provider_instance = OpenAIProvider(
            base_url=os.environ.get("LLM_BASE_URL", "https://api.openai.com"),
            model="gpt-4o-mini",
            api_key=os.environ["LLM_API_KEY"],
        )
    return _provider_instance


async def analyze(state: AnalysisState) -> dict:
    response = await _get_provider().complete(
        [UserMessage(content=state.text)],
    )
    content = response.message.content
    assert isinstance(content, str)
    return {"raw": content}


async def main() -> None:
    try:
        ...  # build graph, invoke
    finally:
        if _provider_instance is not None:
            await _provider_instance.aclose()
```

The provider goes wherever your application's other long-lived
dependencies go (dependency-injection container, factory, lazy
module-level cache), and you close it on the same lifecycle hook you
use for those. A FastAPI app uses `app.on_event("shutdown")`; a
script uses a `try/finally` around the entry-point coroutine.

A real graph hits LLMs from multiple nodes. The conventional shape:

```python
async def classify(state):    # one provider call
    response = await provider.complete(...)
    return {...}

async def extract(state):     # another provider call
    response = await provider.complete(...)
    return {...}

async def synthesize(state):  # a third
    response = await provider.complete(...)
    return {...}
```

The graph composes the order; the provider sees three independent
stateless calls. Conversational memory (if you want it) is the
caller's responsibility: thread it through state and pass the
accumulated message list into each call.

## Retrying transient failures

LLM endpoints fail in transient ways (rate limits, 503s, brief
outages). Pass a `RetryConfig` to `complete(retry=...)` to retry the
call in-place on those transient categories, without re-running any
surrounding work:

```python
from openarmature.graph import RetryConfig

response = await provider.complete(
    messages,
    retry=RetryConfig(max_attempts=3),
)
```

When `retry` is omitted the call is a single attempt (the default).
With a config, the request is validated once; the wire body is then
assembled per attempt (identically by default, or varied by an
`LlmRetryConfig` `per_attempt_override`, below) and the wire call
retried on transient errors per the config's classifier and backoff; a
non-transient error (a bad request, an auth failure) propagates
immediately without retrying. From observability's point of view the
call stays a single unit: exactly one completion-or-failure event fires
for the terminal outcome, regardless of how many attempts it took. That
event describes the request of the attempt whose outcome it reports, so
after an override or a reask it shows what the last attempt sent, and
each attempt's span shows its own request.

### Varying the request across attempts

By default a retry replays the same request. For a structured-output
call that tends to be self-defeating: a byte-identical replay at
`temperature=0` often reproduces the same invalid output, so retry is
least reliable exactly where a self-heal is most wanted. Pass an
`LlmRetryConfig` (the LLM-scoped superset of `RetryConfig`) with a
`per_attempt_override` schedule to vary the sampling on the retries:

```python
from openarmature.llm import LlmRetryConfig, RuntimeConfig

response = await provider.complete(
    messages,
    config=RuntimeConfig(temperature=0.0),
    retry=LlmRetryConfig(
        max_attempts=3,
        per_attempt_override=[
            RuntimeConfig(temperature=0.3),
            RuntimeConfig(temperature=0.6),
        ],
    ),
)
```

Attempt 0 uses the base `config` unchanged; retry `i` merges
`per_attempt_override[i]` onto it (the override's non-`None` fields
replace, the rest inherited from the base), and the last entry carries
forward when the schedule is shorter than the retry count. The caller's
`config` is never mutated.

`extras` follows the same rule applied one level down, to each key
rather than to the container. A key the override sets replaces that key;
a key it does not mention inherits the base's. An override that declares
no extras therefore inherits all of them, and one that adjusts a single
vendor knob leaves the rest in place.

Two edges are worth knowing. The merge does not resolve an inherited
extras key that collides with a field the override declares. A base
`extras={"temperature": 0.9}` with an override `temperature=0.3` rejects
before the call goes out, like any other managed-field collision, because
dropping the inherited key would make one config mean two things
depending on whether you wrote it or a merge assembled it. If the base
reached for `extras`, keep the override in the same channel:
`RuntimeConfig(extras={"temperature": 0.3})` merges per key and sends.

Note when that surfaces. Attempt 0 uses the base alone, where the
declared field is unset and nothing collides, so a retry config broken
this way sends one successful call and then fails. The error names both
channels and which to change.

Withdrawing a base key for a single attempt is not available. Setting it
to `None` in the override sends JSON `null` on the wire, which is not the
same as omitting the field and many providers treat it differently. If an
attempt genuinely must go out without a key the base carries, make it a
separate call.

### Reasking on invalid structured output

A `response_schema` call that returns schema-invalid output raises
`StructuredOutputInvalid` immediately by default (it is not a transient
failure). Supply a `reask` builder on `LlmRetryConfig` to make it
self-healing: the failure becomes retryable for that call, and before the
next attempt the loop feeds the model its own invalid output back plus a
correction you write:

```python
from openarmature.llm import LlmRetryConfig

response = await provider.complete(
    messages,
    response_schema=schema,
    retry=LlmRetryConfig(
        max_attempts=3,
        reask=lambda err: f"That output was invalid: {err.error_message}. Return corrected JSON.",
    ),
)
```

The builder receives the raised `StructuredOutputInvalid` (its
`output_content` is the model's invalid output, `error_message` the
reason) and returns the correction text. On each invalid attempt the loop
appends the model's raw output as an `assistant` message and your
correction as a `user` message to a working transcript that accumulates
across retries and consumes the `max_attempts` budget. The framework adds
no prompt text of its own; you own every word beyond the model's output,
and the caller's `messages` are never mutated.

**Two different things produce an invalid reply, and the exception tells
them apart.** The model can answer in the wrong shape: prose instead of
JSON, a markdown fence around it, a string where the schema wanted a
number. Or the reply can be cut off mid-object because it hit
`max_tokens`, in which case nothing was wrong with the model's answer and
there simply was not room for it. `finish_reason` is `"length"` in the
second case and not in the first, so a builder can say something
different about each. A reply cut off before any text arrived is the
exception: its `output_content` is `""`, the builder is not called, and
the error is raised as if there were no builder, since re-asking would
send the model an empty turn.

How often you see the first depends on your serving stack rather than on
your model. A schema reaches a model through two channels only: the
endpoint enforces it while decoding, or the call puts it in the prompt. An
endpoint that enforces it cannot return a wrong shape. One that accepts
`response_format` and ignores it, or a proxy that drops the field, leaves
neither channel open, and a model that was never told the field names
invents plausible ones. A stronger model does not fix that.

**Send the schema, not only the objection.** `error_message` names every
violation, each with its location, but it says what was wrong rather than
what right looks like, and a model that returns an invented shape has
usually never seen the schema. `StructuredOutputInvalid` carries `response_schema`, so a builder
can send the contract itself and clear every problem in one round:

```python
def correct(err):
    if err.finish_reason == "length":
        return "That reply was cut off. Send the whole object."
    return (
        f"{err.error_message}\n\nYou sent:\n{err.output_content}\n\n"
        "Return only JSON matching this schema exactly:\n"
        f"{json.dumps(err.response_schema, indent=2)}"
    )
```

The two branches need different information rather than different
wording. A truncated reply already acted on the schema and ran out of
room, so resending the schema tells it nothing.

Reask composes with a `per_attempt_override`, and the two halves do
different work. The builder changes what you say; the override changes
what the attempt is allowed to spend. A truncated reply needs the second:
a correction alone gets cut off in the same place, so raise `max_tokens`
on the retry. A wrong-shaped reply usually needs only the first, though
escalating `temperature` alongside it is the canonical schedule.

### Call-level vs node-level retry

There are two retry layers, for different jobs:

- **Call-level** (`complete(retry=...)`) retries one LLM call. Reach
  for it when a node issues several LLM calls in a loop (chunked
  processing, multi-step) and you do not want a transient failure on
  the fifth call to re-run the four that already succeeded.
- **Node-level** (`RetryMiddleware`, see [Middleware](middleware.md))
  retries a whole node. Reach for it when the node does LLM work plus
  other work (a DB write, a parse) and you want to re-run the entire
  body on failure.

They use the same `RetryConfig` shape and compose: a node-level retry
re-runs the node, and each fresh run gets its own call-level budget.
The thing to avoid is stacking both with overlapping budgets without
meaning to: a 3-attempt node retry wrapping a 5-call node with
3-attempt call-level retry can issue up to 45 calls in the worst case.
Pick intentional budgets per layer.

## Pre-flight readiness check

`Provider.ready()` is the optional pre-flight call you make before
your application starts taking real traffic. It raises one of the
canonical [`LlmProviderError`](../reference/llm.md) categories on
failure and returns `None` on success, so a typical startup hook
looks like:

```python
async def startup() -> None:
    provider = _get_provider()
    try:
        await provider.ready()
    except ProviderAuthentication:
        # Bad API key: fail fast at boot.
        raise
    except ProviderInvalidModel:
        # Bound model isn't served by this endpoint: same.
        raise
    except ProviderUnavailable:
        # Endpoint is down or unreachable: fail fast too.
        raise
```

`OpenAIProvider` ships three probe shapes selected via the
`readiness_probe` constructor kwarg:

- **`"chat_completions"`** (default): issues `POST /v1/chat/completions`
  with a `max_tokens=1` body. Actually exercises the inference wire
  path. Strongest signal at the cost of one prompt's worth of tokens
  on cloud endpoints.
- **`"models"`**: issues `GET /v1/models` and verifies the bound
  model appears in the catalog. Cheaper (no completion billing) but
  blind to proxy wire-mismatch cases: some OpenAI-compatible proxies
  (Bifrost is the motivating example) serve `/v1/models` correctly
  while 405'ing the completions endpoint, so a green catalog probe
  doesn't prove `complete()` will work.
- **`"both"`**: runs the catalog probe first (cheap fail-fast on
  model-not-in-catalog with the cleaner `seen_ids` diagnostic), then
  the chat probe. Strongest signal at double the round-trip cost.

```python
# Local server (LM Studio, vLLM, llama.cpp): chat probe is free.
provider = OpenAIProvider(
    base_url="http://localhost:8000",
    model="qwen2.5-coder",
    readiness_probe="chat_completions",  # default
)

# Cloud endpoint, cost-sensitive: opt back into the catalog-only probe.
provider = OpenAIProvider(
    base_url="https://api.openai.com",
    model="gpt-4o-mini",
    api_key=os.environ["LLM_API_KEY"],
    readiness_probe="models",
)
```

The chat probe is the default because the catalog probe's
false-green failure mode (Bifrost-style proxy mismatch) is silent at
boot but fatal at first real call, and that's worse than the extra
token spend for the small set of cost-sensitive callers who can opt
out explicitly.

## Structured output

Every LLM-using node that produces typed data ends up with the same
shape: render a prompt, call the model, parse the response as JSON,
validate it against the expected schema, retry on parse or validation
failure. Five steps of boilerplate that differ only in the schema and
the prompt.

Structured output collapses that into one parameter. Pass a
`response_schema` to `complete()` and the provider:

1. Tells the model on the wire to produce schema-conforming output.
2. Parses and validates the response against the schema.
3. Surfaces the validated value on `Response.parsed`.
4. Raises `StructuredOutputInvalid` on parse or validation failure.

Two forms are accepted: a Pydantic class (typed-instance return) and a
JSON Schema dict (raw-dict return). Same wire shape underneath.

### Pydantic class form

```python
from typing import Literal

from pydantic import BaseModel

class Classification(BaseModel):
    intent: Literal["research", "summarize"]
    rationale: str


async def classify(state):
    response = await provider.complete(
        [UserMessage(content=f"Route this query: {state.query!r}")],
        response_schema=Classification,
    )
    return {"classification": response.parsed}
```

`Response.parsed` is a validated `Classification` instance at
runtime; the framework calls `.model_json_schema()` under the hood
to derive the wire body and `.model_validate()` to deserialize the
response.

Static typing is shallower. `Response.parsed` is annotated as
`dict[str, Any] | BaseModel | None`, so a type checker won't narrow
to `Classification` from the `response_schema=Classification`
argument alone. Callers that want static field access either
`cast(Classification, response.parsed)`, narrow with `isinstance`,
or assign the value into a typed local. Generic `Response[T]` is on
the table as a follow-up.

### JSON Schema dict form

```python
async def research(state):
    response = await provider.complete(
        [UserMessage(content=f"Plan research: {state.query!r}")],
        response_schema={
            "type": "object",
            "properties": {
                "topics": {"type": "array", "items": {"type": "string"}},
                "follow_up_questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["topics", "follow_up_questions"],
            "additionalProperties": False,
        },
    )
    return {"research_plan": response.parsed}
```

`Response.parsed` is a `dict[str, Any]` populated per the schema. Use
this when the shape is dynamic, generated, or borrowed from another
system that already speaks JSON Schema.

### Wire paths: native and fallback

Real `OpenAIProvider` traffic uses OpenAI's native `response_format`
field on the request body, so the model produces schema-conforming
output in one trip. Some OpenAI-compatible servers (older vLLM, some
LM Studio releases, llama.cpp variants) either reject `response_format`
with a 400 or silently ignore it. For those, construct the provider
with `force_prompt_augmentation_fallback=True`:

```python
provider = OpenAIProvider(
    base_url="http://localhost:8000",
    model="some-local-model",
    force_prompt_augmentation_fallback=True,   # opt into the fallback
)
```

In fallback mode the provider adds a system directive containing the
serialized schema: appended to the first system message, or as a new
first message when there is none. When a system message carries a cache
breakpoint, the directive goes in a system message of its own, directly
after the last marked one, so the prefix you marked is the one cached
(see [Prompt caching](#prompt-caching)). It also omits `response_format` from
the wire and parses-and-validates the response post-receive. The
behavioral contract is identical: `Response.parsed` populates the same
way; failures raise `StructuredOutputInvalid` the same way. The
`uses_prompt_augmentation_fallback` read-only property lets callers
inspect which path is active.

`AnthropicProvider` takes the path from its `structured_output`
constructor argument: `"native"` (the default) sends the schema as
`output_config.format`, `"tool_coercion"` forces a synthetic tool whose
input schema is the response schema, for older models, and
`"prompt_augmentation"` works as above, except that beside a marked
system message the directive goes after all of your system messages. See
[Anthropic](../model-providers/anthropic.md#structured-output).

Each call also reports the path its request took, as
`structured_output_path` on its typed event and
`openarmature.llm.structured_output.path` on its span:
`"prompt_augmentation"` for the fallback, `"tool_coercion"` for
Anthropic's synthetic-tool fallback, and `"native"` or
`"native_unenforced"` for the native path, depending on strict mode
(below). On the prompt-augmentation fallback, the event's
`input_messages` includes the directive, since it records the messages
as sent.

### Strict mode

OpenAI's native path supports a `strict: true` flag that engages the
model's schema-constrained decoding: the model literally cannot emit
non-conforming tokens. The framework decides `strict: true` vs
`strict: false` automatically based on whether your schema satisfies
strict-mode constraints. Either way, the framework validates the
response post-receive against the supplied schema; strict is a
wire-level optimization, not a correctness requirement. A call sent
with `strict: true` reports the `"native"` path, and one sent with
`strict: false` reports `"native_unenforced"`, since OpenAI documents
constrained decoding only for strict mode.

Strict mode cannot produce content that is not a JSON object. So when
a `strict: true` attempt finishes with `finish_reason` `"stop"`, no
stop sequence set, and content that is prose, a bare array or anything
else that is not a JSON object, the provider logs one `WARNING` with
the event name `openarmature.structured_output.schema_not_honored`. It
names the model, the call's `call_id` and the attempt's index. One
cause is an endpoint that accepts `response_format` and ignores it. A
JSON object that fails validation does not trigger the warning. The
warning is advisory: the call still raises `StructuredOutputInvalid`,
and nothing is retried or switched to the fallback because of it.
`AnthropicProvider` logs the same warning for an attempt on its native
path.

`strict_mode_supported(schema)` (exported from `openarmature.llm`)
performs the deep recursive check. The heuristic is conservative:
anything not on the list below trips to `strict: false`:

- Top-level schema is `type: "object"`.
- For every nested object: `additionalProperties` is **explicitly**
  `false`, and every key in `properties` is listed in `required`.
- For every nested array: `items` is present and points to a
  verifiable schema (dict, or tuple-form list of dicts).
- Every branch of `anyOf` / `oneOf` / `allOf` independently satisfies
  the above.
- Internal `$ref` targets (`#/...` or bare `#`) resolve and their
  resolved schema passes. External refs (any other URI) and `$ref`
  cycles are handled conservatively.
- Primitive types (`string`, `integer`, `number`, `boolean`, `null`)
  are accepted as terminal: no nested structure to verify.
- Empty `{}` schemas and unrecognized-keyword schemas (`const`-only,
  `enum`-only, etc.) trip to non-strict; the walker can't statically
  verify them.

If you control the schema and want strict mode, the easiest path is to
set `additionalProperties: false` and put every property in `required`
on every object. Pydantic-derived schemas may need `model_config =
ConfigDict(extra="forbid")` on the class to get the
`additionalProperties: false` in the generated JSON Schema.

## Tool calling

Beyond producing typed text, an LLM call can request work from local
Python functions and resume with their results. The wire shape is a
turn-based loop driven entirely from the same `complete()` call: the
model emits `tool_calls`, the caller dispatches them to local
functions, appends `ToolMessage` responses, and re-calls. The graph
engine has no special concept of tools; the loop fits as a
conditional-edge cycle.

```python
from openarmature.llm import Tool

lookup_mission = Tool(
    name="lookup_mission",
    description="Look up factual records for a named lunar mission.",
    parameters={
        "type": "object",
        "properties": {
            "name": {"type": "string"},
        },
        "required": ["name"],
        "additionalProperties": False,
    },
)

response = await provider.complete(messages, tools=[lookup_mission, ...])
```

When the model decides to use one or more tools, the response carries
`finish_reason="tool_calls"` and `response.message.tool_calls` is a
list of `ToolCall(id, name, arguments)` records. `arguments` is a
parsed dict whose shape matches the corresponding tool's `parameters`
schema. The single edge case where `arguments` is `None` is
`finish_reason="error"` for unparseable model output.

The caller dispatches each call to its local function, appends one
`ToolMessage(content=..., tool_call_id=...)` per call to the message
list, and re-calls. The `tool_call_id` field MUST match the
`ToolCall.id` the model emitted so the model can pair its requests
with the responses. The next turn either emits more `tool_calls` or
returns a normal assistant content message signaling completion.

Wiring the loop as a graph cycle: a `call_llm` node, a
`dispatch_tools` node that resolves calls and appends
`ToolMessage`s, a conditional edge from `call_llm` that routes back
to `call_llm` when `tool_calls` are present and forward to a
termination node when they aren't. A turn cap on the routing function
prevents runaway loops on a model that stays in tool-calling forever.
See [the tool-use example](../examples/tool-use.md) for the
runnable shape.

### Controlling tool-call behavior with `tool_choice`

By default the model decides whether and which tools to call.
`tool_choice` constrains that decision per call. Four modes:

- `"auto"`: the model decides. Equivalent to omitting the parameter
  when `tools` is non-empty.
- `"required"`: the model MUST call at least one tool. Useful for
  routing nodes that branch on tool selection.
- `"none"`: the model MUST NOT call tools, even if `tools` is
  supplied. Useful for guarded LLM calls or for explicitly disabling
  tool-calling without rebuilding a tools-less request.
- `ForceTool(name=...)`: the model MUST call the named tool exactly.

Pre-send validation catches the three failure modes (`required` with
empty tools, `ForceTool` with empty tools, `ForceTool.name` not in
the supplied list) and raises `ProviderInvalidRequest` before the
HTTP request is sent.

```python
from openarmature.llm import ForceTool

# Routing node: model MUST pick one of the supplied tools.
response = await provider.complete(
    messages, tools=[search, summarize], tool_choice="required"
)

# Forced specific tool: useful when the pipeline knows which tool
# the model should call next (e.g., a `dispatch_search` node).
response = await provider.complete(
    messages, tools=[search, summarize], tool_choice=ForceTool(name="search")
)
```

Not all providers honor `tool_choice`; confirm with your provider's
documentation. The `OpenAIProvider` maps the spec shape onto OpenAI's
wire shape per the §8.1.1 mapping table. Whether the model actually
honored the constraint is observable from the returned
`finish_reason` and `tool_calls` fields; the framework does NOT
re-validate the response against the constraint.

## Content blocks

User and assistant messages carry content in one of two shapes: a
plain text string, or an ordered sequence of typed content blocks. The
string form is the common case. User messages use blocks to mix text
and images in one turn. Assistant messages use them to carry a
provider's reasoning beside its text (see
[Thinking blocks](#thinking-blocks) below). Audio and video are
deferred to future proposals.

System and tool messages stay text-string only. Image inputs are
user-only; image outputs (assistant-message-borne images, e.g.
DALL-E-style generation) are out of scope.

### Text and image blocks

A text block is the array-form equivalent of a text-string message:
`TextBlock(text="describe this")`. A user message holding a single
text block is normatively equivalent to one with `content="describe
this"`.

An image block carries one source (URL or inline base64) plus an
optional `detail` hint:

```python
from openarmature.llm import (
    ImageBlock,
    ImageSourceInline,
    ImageSourceURL,
    OpenAIProvider,
    TextBlock,
    UserMessage,
)


async def describe_image(provider: OpenAIProvider) -> str:
    response = await provider.complete(
        [
            UserMessage(
                content=[
                    ImageBlock(
                        source=ImageSourceURL(url="https://example.com/diagram.png"),
                        detail="high",  # optional; omitted from wire when None
                    ),
                    TextBlock(text="What does this diagram show?"),
                ]
            )
        ]
    )
    content = response.message.content
    assert isinstance(content, str)
    return content
```

Block order is preserved on the wire. Providers vary in whether they
treat order as semantically meaningful (an image followed by its
describing text is a different signal from text followed by the
image); construct the sequence in the order you want the model to
perceive it.

### URL vs inline sources

- **URL source** (`ImageSourceURL`): the provider fetches the URL. Any
  scheme the provider documents support for is valid (`http(s)://`,
  `data:`, etc.). The framework passes it through unchanged.
- **Inline source** (`ImageSourceInline`): the image is sent as
  base64-encoded bytes in the request body. The `media_type` field on
  the surrounding `ImageBlock` is **required** for inline sources (and
  ignored for URL sources). The framework constructs an RFC 2397
  `data:<media_type>;base64,<bytes>` URI for the wire; it does not
  inspect, transcode, or re-encode the bytes.

OpenAI, Anthropic, and Google all accept `image/png`, `image/jpeg`,
and `image/webp` as guaranteed media types. `media_type` is typed as
`str | None`, so callers MAY pass additional `image/*` types when
they know the bound model supports them; portable code sticks to the
three.

### The `detail` hint

`detail` is a per-image hint to the provider about processing
fidelity: `"auto"`, `"low"`, or `"high"`. The class default is `None`,
which **omits the field from the wire** and lets the provider apply
its own default (conceptually `"auto"`). Setting `detail="auto"`
explicitly on the spec block forces the wire to carry an explicit
`"auto"`, usually unnecessary since the provider's default is the
same value.

### When the model can't handle the block

`provider_unsupported_content_block` raises when the bound model
rejects a content block type or media variant. Concrete cases:

- A text-only model (e.g., `gpt-3.5-turbo`) received an image block.
- The model supports images but not the requested `media_type`.
- The model supports the type but rejected the specific source variant
  (a URL the provider can't fetch, for example).

The error category is **non-transient**: retrying without changing
the request, the bound model, or the provider won't succeed. Userland
fallback patterns (e.g., a middleware that routes to a multimodal
provider on this category) compose cleanly against it.

`ProviderUnsupportedContentBlock` carries `block_type` ("image",
"audio", "video") and `reason` (the provider's human-readable
message) when those are recoverable from the rejection.

`OpenAIProvider` detects content rejection via the response body:
HTTP 400 with an error code like `image_content_not_supported` or a
message like "does not support image inputs." Pre-send capability
checks (failing fast before the wire trip when you know the model
doesn't support images) live above the provider as userland
middleware; the provider doesn't ship a static model-capability
catalog.

### Thinking blocks

Providers that surface reasoning return it on the assistant message
as `ThinkingBlock` entries (the reasoning text, plus an opaque
`signature` the provider uses to verify it) and `RedactedThinkingBlock`
entries (reasoning the provider withheld, as an opaque `data` blob).
`message.content` is then a list of blocks rather than a string:

```python
from openarmature.llm import TextBlock, ThinkingBlock

content = response.message.content
if isinstance(content, str):
    answer = content
else:
    answer = "".join(b.text for b in content if isinstance(b, TextBlock))
    reasoning = [b.text for b in content if isinstance(b, ThinkingBlock)]
```

`OpenAIProvider` never returns thinking blocks, so its replies are
always strings. `AnthropicProvider` and `GeminiProvider` return a list
whenever the reply holds any block (text, reasoning or a signed text
part), even a text-only reply, and `""` when it holds none, as for a
reply that only calls tools and returns no reasoning. Gemini returns
reasoning only with thought summaries turned on; see
[Anthropic](../model-providers/anthropic.md) and
[Gemini](../model-providers/gemini.md).

To continue the conversation, append the assistant message as you
received it. The provider that issued the blocks checks them on the
next call, so never build or edit one yourself. Sending the same
history to a provider that does not surface reasoning is safe: that
provider drops the thinking and redacted-thinking blocks before
sending and keeps the text. `OpenAIProvider` sends the remaining text
blocks as one string, joined without separators. A message holding
only reasoning, with no text and no tool calls, would go out empty, so
the call raises `ProviderInvalidRequest` before sending; decide what
that turn should say and replace it in the history you send.

Keep a conversation that holds signed reasoning with one provider, as
between Anthropic and Gemini, which both sign reasoning. A signature does
not record which provider issued it, so the other provider receives it
as its own and is likely to reject it.

A `TextBlock` can carry a `signature` too, when a provider attaches one
to a text part, and a signed block may have empty text. Treat both like
a thinking block's signature: send them back unchanged.
`OpenAIProvider` drops the signatures and sends only the text. An empty
signed text block has no text left, so it leaves that block out.

On the typed LLM events, `input_messages` carries text, thinking and
redacted-thinking blocks as they are, signatures and redacted data
included. The tokens are opaque and can be large; the observers'
payload settings apply to them as to any message content.
`output_content` is the reply's text blocks joined, without the
reasoning.

## Routing on parsed fields

A conditional edge is a function `state -> str` that names the next
node. The string can come from anywhere: a hard-coded rule, a lookup
table, the parsed output of an LLM call. The graph engine doesn't
distinguish.

This means LLM-driven routing and deterministic routing have the same
shape. A classifier node writes its parsed `Classification` to state;
the conditional edge reads `state.classification.intent` and returns
that string. The branches don't know whether the LLM or a regex
produced the discriminator.

```python
async def classify(state):
    response = await provider.complete(
        [UserMessage(content=f"Route: {state.query!r}")],
        response_schema=Classification,
    )
    return {"classification": response.parsed}


def route(state) -> str:
    return state.classification.intent


builder.add_conditional_edge("classify", route)
```

The same `route` function could read a feature flag, a config lookup,
or `"research" if "?" in state.query else "summarize"`. The branch
nodes don't change. Swapping a rule-based router for an LLM-based one
is a one-node change.

## Provider-specific extras

`RuntimeConfig` (and the retrieval `EmbeddingRuntimeConfig` /
`RerankRuntimeConfig`) carry undeclared fields in an `extras` container,
and everything in it is forwarded to the wire request untouched. Passing
an undeclared name directly is rejected. This is how you reach a
backend-specific knob the portable config does not model, for example a
vLLM `guided_decoding`:

```python
config = RuntimeConfig(
    temperature=0.2,
    extras={"guided_decoding": {"grammar": "..."}},   # forwarded as-is
)
```

Undeclared knobs go in `extras`, a container separate from the declared
fields. That separation is what lets you set a declared field and an
extras key of the same name in one call, which is how a provider-specific
override of a field OA already models is expressed.

The value itself is never translated or renamed. One caveat for
byte-level consumers: the OpenAI Chat Completions mapping canonicalizes
the request body for reproducibility, so a dict-valued extra keeps its
value but its keys are emitted in sorted order rather than your insertion
order.

The one exception is a key that collides with a field the mapping
**manages** for its own correctness (the model, the messages, a fail-loud
`truncate` flag) or that realizes a declared field on the wire (`stop`
from `stop_sequences`, Jina's `task` from `input_type`). There, forwarding
untouched would defeat the mapping, so the collision is resolved by shape:
a list field like `stop` **merges** your value with the managed one, and a
non-additive field **rejects** a conflicting value with
`ProviderInvalidRequest` before the request is sent (a value equal to the
managed one is a harmless no-op). Reach for a differently-configured
provider instance rather than trying to override a managed field through
extras. Every other extras key still rides through untouched.

## Prompt caching

A provider can cache the start of a prompt and bill a repeated prefix at
a lower rate. Two settings control this. Both change what a call costs,
never what the model answers.

`RuntimeConfig.prompt_cache` sets caching for the whole call:

```python
from openarmature.llm import PromptCache, RuntimeConfig

config = RuntimeConfig(prompt_cache=PromptCache(automatic=False, ttl="long"))
```

- `automatic=True` turns on the provider's automatic caching, which
  places one breakpoint at the end of the cacheable prompt and moves it
  forward as the conversation grows. `automatic=False` turns it off, so
  only the breakpoints you mark are cached.
- `ttl` is how long the cache entries the call writes live, `"short"`
  or `"long"`. Each provider maps the two classes to its own lifetimes.

A field left `None` keeps the provider's default.

`cache_breakpoint` marks where a cached prefix ends: everything in the
request up to and including the marked element. A message of any role,
a `TextBlock`, an `ImageBlock` and a `Tool` each take one:

```python
from openarmature.llm import CacheBreakpoint, SystemMessage, TextBlock, UserMessage

messages = [
    SystemMessage(content=MISSION_HANDBOOK, cache_breakpoint=CacheBreakpoint(ttl="long")),
    UserMessage(
        content=[
            TextBlock(text=APOLLO_17_EVA_LOG, cache_breakpoint=CacheBreakpoint()),
            TextBlock(text="How long was the third moonwalk?"),
        ]
    ),
]
```

A marker with no `ttl` of its own takes the call's `prompt_cache.ttl`,
and with neither, the provider's default. Markers that land on the same
place, as when a marked message's last block is marked too, make one
breakpoint with the longer lifetime. On OpenAI a breakpoint has no
lifetime of its own; see [On `OpenAIProvider`](#on-openaiprovider).

A provider that cannot honor a setting sends nothing for it rather than
failing the call. Two things can still get a call rejected before it is
sent: more breakpoints than the provider accepts, which
[`AnthropicProvider`](#on-anthropicprovider) checks, and an extras value
that conflicts with a field a setting produces.

A malformed value, a `ttl` other than `"short"` or
`"long"` or an `automatic` that is not a bool, is kept when you build
the config or the message, and `complete()` rejects it with
`ProviderInvalidRequest` before sending anything. A per-attempt override
in `LlmRetryConfig` is checked the same way. An override's
`prompt_cache` replaces the base config's whole record, so repeat the
`ttl` in it when the retry should keep one.

What the cache did comes back on `response.usage`: `cached_tokens`
counts input read from the cache, `cache_creation_tokens` input written
to it, and `cache_creation_long_ttl_tokens` the part of those writes
made with the long lifetime. `prompt_tokens` includes all of them.

The call's [span](observability.md#llm-provider-spans) and Langfuse
Generation show what it asked for: its `prompt_cache` settings and where
its breakpoints sit.

### On `OpenAIProvider`

| Setting | Sent as |
|---|---|
| `automatic=False` | `prompt_cache_options.mode: "explicit"` |
| `automatic=True` | nothing, since OpenAI caches automatically by default |
| `ttl="short"` | `prompt_cache_options.ttl: "30m"` |
| `ttl="long"` | nothing, since Chat Completions has no longer lifetime |
| a marker | `prompt_cache_breakpoint: {"mode": "explicit"}` on a content part, with no `ttl` |

Breakpoints go on content parts, which leads to a few rules:

- A marked message whose content is a string goes out as a one-part
  array carrying the breakpoint. An unmarked message keeps the string.
- A message's marker goes on its last content part, after thinking
  blocks and empty signed text blocks are dropped.
- An assistant message that a breakpoint lands on sends one text part
  per text block instead of one joined string, so a marker on an early
  block stays on that block.
- A marker with nowhere to go sends nothing: a marker on a `Tool`, on a
  dropped block, or on an assistant message with only tool calls.

Every breakpoint is sent. OpenAI writes at most four per request and
keeps the latest ones; the provider does not reject a request that
carries more.

OpenAI documents these fields for `gpt-5.6` and later. The provider
sends what you ask for whatever model it is bound to. Models before
`gpt-5.6` reject both fields with a 400, which surfaces as
`ProviderInvalidRequest`, and another OpenAI-compatible server may too.
Of the `prompt_cache` settings, only `automatic=True` and `ttl="long"`
send nothing on the request, so only they are safe in a config shared
with such a server. A marker's breakpoint is always sent, so a marked
call fails there.

A breakpoint never carries a `ttl`, since Chat Completions rejects one.
The entries a call writes take the request's lifetime, which is 30
minutes whether `ttl="short"` sets it or OpenAI's default does. A
`ttl="long"` call gets the same 30 minutes, and its span and Generation
still show `long`.

`prompt_cache_options` is managed while the provider produces it (see
[Provider-specific extras](#provider-specific-extras)): an extras value
equal to it is a no-op, and a different one is rejected. While the call
produces none, an extras `prompt_cache_options` is sent as written.
`prompt_cache_key` is never managed and rides in `extras` untouched.

### On `AnthropicProvider`

| Setting | Sent as |
|---|---|
| `automatic=True` | `cache_control: {"type": "ephemeral", "ttl": ...}` at the top level of the request |
| `automatic=False` | nothing, since Anthropic caches only when asked |
| `ttl="short"` | `"5m"`, on the automatic `cache_control` and on each breakpoint without its own `ttl` |
| `ttl="long"` | `"1h"`, in the same places |
| a marker | `cache_control: {"type": "ephemeral", "ttl": ...}` on the element it marks |

When neither the marker nor the call sets a lifetime, `cache_control`
carries no `ttl`, and Anthropic keeps the entry for five minutes.

Where a marker goes depends on what it marks:

- A `Tool`, a `TextBlock` or an `ImageBlock` carries it on its own
  entry, and a tool message on its `tool_result` block.
- A user or assistant message carries it on its last block, skipping
  thinking blocks, which cannot carry one. Tool calls come after the
  text, so a marked assistant message with tool calls carries it on the
  last `tool_use` block.
- A marked message whose content is a string goes out as one text block.
  An unmarked message keeps the string.
- When any system message is marked, `system` goes out as one text block
  per system message instead of one joined string, so each breakpoint
  stays at the end of the message you marked.
- A marker with nowhere to go sends nothing: a marker on a dropped empty
  signed text block, or on an assistant message that holds only thinking
  blocks.

Anthropic accepts at most four breakpoints per request, and automatic
caching takes one of them. A call that would send more raises
`ProviderInvalidRequest` before sending. Markers that land on the same
block count once, and one that sends nothing does not count. The check
runs on each attempt, so a per-attempt override that turns `automatic`
on can be what takes a retry over the limit.

Anthropic has two more rules, which it checks itself. Breaking either
one comes back as a 400, raised as `ProviderInvalidRequest`:

- A `"long"` breakpoint must come before every shorter one, in the order
  tools, system messages, then the rest. A breakpoint with no lifetime
  counts as five minutes here.
- With `automatic=True`, a marker on the last block must have the same
  lifetime as the automatic one.

A prefix shorter than the model's minimum is not cached and raises no
error; `cache_creation_tokens` comes back `0`.

The top-level `cache_control` is managed while `automatic` is `True`
(see [Provider-specific extras](#provider-specific-extras)): an extras
value equal to it is a no-op, and a different one is rejected. On any
other call an extras `cache_control` is sent as written, and it does not
count toward the four-breakpoint check.

### On `GeminiProvider`

Gemini caches long prompts on its own and has no request field for it,
so `GeminiProvider` sends nothing for `prompt_cache` or for a marker, and
the call goes out as it would without them. A malformed setting is still
rejected. A cache hit shows as `Usage.cached_tokens`.

## Errors at the LLM boundary

Every provider call can fail. The
[`openarmature.llm` reference](../reference/llm.md) lists the canonical
error categories; this section covers how they compose with the rest
of the graph.

**Transient categories** (retry MAY succeed):
`ProviderRateLimit`, `ProviderUnavailable`, `ProviderModelNotLoaded`.
These are the canonical "wrap a node in `RetryMiddleware`" set; the
default classifier picks them up automatically via
`TRANSIENT_CATEGORIES`.

**Non-transient categories** (retry without changing the request will
not succeed): `ProviderAuthentication`, `ProviderInvalidModel`,
`ProviderInvalidRequest`, `ProviderInvalidResponse`,
`StructuredOutputInvalid`. These propagate up as `NodeException` so
the graph's error-recovery middleware (or the caller of `invoke()`)
can handle them.

`StructuredOutputInvalid` is the new one and worth a note. It fires
when a model returns content that fails to parse as JSON, or parses
but fails to validate against the supplied schema. The exception
carries the requested `response_schema`, the `output_content` the model
produced, and an `error_message` describing every violation, each at its
JSON Pointer location (`#/site/lat`). It is non-transient by default
because a model that emits non-conforming output on a given prompt
usually emits the same non-conforming output on retry. Useful retry
strategies for this case involve changing the prompt or doubling
`max_tokens` rather than re-issuing the same call; that's a
middleware concern, not the provider's default.

```python
from openarmature.llm import StructuredOutputInvalid

async def classify_with_diagnostics(state):
    try:
        response = await provider.complete(
            [UserMessage(content=...)],
            response_schema=Classification,
        )
    except StructuredOutputInvalid as exc:
        log.warning(
            "schema-validation failure on classify",
            extra={
                "output_content": exc.output_content,
                "failure": exc.error_message,
            },
        )
        raise
    return {"classification": response.parsed}
```

Callers wanting to retry validation failures specifically can
construct a `RetryMiddleware` with a custom classifier that adds
`structured_output_invalid` to the transient set. The default
classifier won't do this for them.

## Where to next

- [Model Providers](../model-providers/index.md) for the provider
  contract, the shipped `OpenAIProvider`, `AnthropicProvider` and
  `GeminiProvider`, and
  the canonical error categories.
- [Authoring a Provider](../model-providers/authoring.md) for writing
  a provider against a wire format no shipped provider covers
  (Bedrock, an internal gateway).
- [API reference: `openarmature.llm`](../reference/llm.md) for the
  full surface: message types, `Response`, `RuntimeConfig`, every
  error class, validation helpers.
- [Examples: Hello, world](../examples/hello-world.md) for a
  runnable graph exercising both `response_schema` forms in one
  pipeline.
- [Examples: Tool use](../examples/tool-use.md) for the
  agent-loop pattern with two local tools.
- [Examples: Multimodal prompt](../examples/multimodal-prompt.md)
  for content blocks alongside versioned prompts.
- [Examples: Chat with multimodal](../examples/chat-with-multimodal.md)
  for call-level `complete(retry=...)` on a multi-turn chat node,
  alongside the other LLM-failure-handling placements.
