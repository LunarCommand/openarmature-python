# Observability

Two complementary patterns:

- **The `trace` field pattern**: a typed list inside state that nodes
  append to. State-shaped history, accessible from inside the graph,
  visible in the final state. Falls out of existing primitives.
  Covered in [State and reducers](state-and-reducers.md).
- **Observer hooks**: out-of-band events delivered to external code,
  with full pre/post state snapshots, error context, and visibility
  across subgraph boundaries. The control-side equivalent of the
  data-side `trace` field. This page.

The two are complementary, not redundant. `trace` is what state itself
remembers. Observers are what external code sees as state changes.

## An observer is an async callable

```python
from openarmature.graph import NodeEvent


async def my_observer(event: NodeEvent) -> None:
    print(event.phase, event.step, event.namespace, event.node_name)
```

The matching Protocol is `Observer`:

```python
from openarmature.graph import Observer


class StructuredLogger:
    async def __call__(self, event: NodeEvent) -> None: ...


_: Observer = StructuredLogger()  # structural conformance check
```

## Two registration modes

**Graph-attached**: fires on every invocation until removed:

```python
compiled = builder.compile()
handle = compiled.attach_observer(my_observer)
# ...later
handle.remove()                 # idempotent
```

Changes to the registered set during a graph run don't take effect
until the next invocation. The in-flight observer set is fixed at
`invoke()` time.

**Invocation-scoped**: fires only for one specific run:

```python
final = await compiled.invoke(initial, observers=[request_logger])
```

Common pattern: graph-attached for global concerns (Sentry, metrics,
structured tracing); invocation-scoped for per-request concerns (a
request-ID closure, a per-call snapshot ring).

## The NodeEvent shape

```python
@dataclass(frozen=True)
class NodeEvent:
    node_name: str
    namespace: tuple[str, ...]
    step: int
    phase: Literal["started", "completed", "checkpoint_saved"]
    pre_state: State
    post_state: State | None
    error: RuntimeGraphError | None
    parent_states: tuple[State, ...]
    attempt_index: int = 0
    fan_out_index: int | None = None
    fan_out_config: FanOutEventConfig | None = None
    branch_name: str | None = None
```

A walk-through:

- **`phase`**: every node attempt produces a `started` / `completed`
  *pair*. The pair shares `step` and `pre_state`. `started` fires
  before the node body runs; `completed` fires after the reducer
  merge succeeds *and* the outgoing edge has been evaluated. A
  successful pair populates `post_state` on `completed`; a failed
  pair populates `error` on `completed`. **`started` events have
  neither `post_state` nor `error` populated.**

  `checkpoint_saved` is an additional optional phase: when a
  Checkpointer is attached, the engine emits one per successful save
  (post-`completed`, immediately after the save resolves).
  **Default observer subscriptions don't include `checkpoint_saved`**;
  opt in via `phases={"checkpoint_saved"}` when registering (or
  `phases=KNOWN_PHASES`, exported from `openarmature.graph`, to
  subscribe to every phase including `checkpoint_saved`).

- **`node_name`**: the node's local name in its immediate containing
  graph. For nested subgraphs, the inner name, NOT a qualified path.

- **`namespace`**: the qualified path of containing-graph node names
  + the current node's name, outermost-first. For a top-level node:
  `(node_name,)`. For a subgraph-internal node:
  `(outer_subgraph_node_name, inner_name)`. A *tuple of strings*;
  the framework keeps it as a tuple at the API boundary rather than
  joining with a delimiter, so node names can contain any characters
  without parsing ambiguity.

- **`step`**: monotonic counter starting at 0, scoped to one
  outermost invocation. Subgraph-internal nodes increment the same
  counter; subgraph events interleave with outer events. The
  `started`/`completed` pair for one attempt share the same step.

- **`pre_state`** / **`post_state`**: state the node received vs.
  state after the reducer merge. *Shape varies with namespace*: for
  a subgraph-internal node, both are subgraph-state instances, not
  the outer state.

- **`error`**: the wrapped runtime error on `completed` events that
  failed. `event.error.category` gives the canonical error category;
  `event.error.__cause__` gives the original exception. **Edge /
  routing errors land here too**; see *Routing errors and the
  completed event* below.

- **`parent_states`**: one snapshot per containing graph, outermost
  first. Empty tuple for outermost-graph events. Invariant:
  `len(parent_states) == len(namespace) - 1`.

- **`attempt_index`**: 0-based retry attempt counter. `0` for nodes
  not wrapped by retry middleware; `1+` for retries. Retry middleware
  may wrap transitively. A retry on a [parallel-branches
  branch](parallel-branches.md) or fan-out `instance_middleware`
  re-runs the whole subgraph; events from inner nodes carry the
  wrapping retry's attempt counter.

- **`fan_out_index`**: 0-based per-instance index for events inside
  a fan-out instance; `None` outside.

- **`fan_out_config`**: populated on `started` / `completed` events
  for the *fan-out node itself*, carrying the resolved
  `item_count` / `concurrency` / `error_policy` / `parent_node_name`,
  plus `subgraph_identity` when the node declares one. `None` on every
  other event. An observer reads the identity to attribute a
  per-instance span when the event that triggered its synthesis carries
  no `subgraph_identities` of its own, which is the case for a provider
  or tool call issued from instance middleware.

- **`branch_name`**: populated on events from nodes inside a
  [parallel-branches branch](parallel-branches.md), carrying the
  branch's name as declared on the dispatcher. `None` outside.
  Independent of `fan_out_index`; both may be present simultaneously
  when a parallel-branches branch contains a fan-out (or a fan-out
  instance contains a parallel-branches node). On the OTel mapping
  side, an `openarmature.node.branch_name` span attribute is added
  in parallel to the existing `openarmature.node.fan_out_index`.

- **`fan_out_index_chain`** and **`branch_name_chain`**: the fan-out
  index and the branch name at every level, outermost first, one
  entry per containing graph. An entry is `None` where that level is
  neither a fan-out instance nor a branch, and both are empty for a
  node in the outermost graph. `fan_out_index` and `branch_name` are
  the last entries in each chain that aren't `None`.

`(namespace, branch_name, fan_out_index, attempt_index, phase)`
identifies an event's source only when no fan-out or branch sits
inside another. When a fan-out instance runs a subgraph with its own
fan-out, two outer instances running at once can each hold a node
with the same innermost values. Use the two chains in place of
`branch_name` and `fan_out_index` to tell those apart, as the
[custom observer reconciliation](../patterns/observer-state-reconciliation.md)
pattern does.

## Routing errors and the completed event

When a conditional edge raises or returns an invalid target:

1. The preceding node runs and its body returns successfully.
2. The reducer merge succeeds.
3. The engine evaluates the outgoing edge.
4. The edge fn raises (`EdgeException`) OR returns something that
   isn't a declared node name or `END` (`RoutingError`).
5. The engine populates that error into the preceding node's
   `completed` event and dispatches it, sharing the
   started/completed pair rather than synthesising a new event.

So edge / routing errors *do* land on a `NodeEvent`, on the
*preceding* node's `completed` event, with `error` populated and
`post_state` left `None`. Observers see the failure attributed to the
right node without a synthetic event.

## Subgraph events bubble up

A subgraph-attached observer sees its own internal node events
whenever the subgraph runs, directly OR as a subgraph inside a
parent. The parent's observers ALSO see those internal events.

Delivery order for an event from a subgraph-internal node:

```
outermost-graph-attached → ... → subgraph-attached → invocation-scoped
```

Within each level, registration order. The subgraph-as-node wrapper
itself does *not* generate its own event; it's transparent to
observers.

## Serial delivery

Observers receive events serially within a single outermost invocation:

- No two observers receive the same event concurrently.
- No observer sees event N+1 until every observer has finished N.

**Why not parallel?** Two reasons. Parallel observers' output
interleaves nondeterministically (log readers can't reconstruct
ordering), and multi-observer error semantics get fiddly
(first-error-wins? collected exceptions?). Serial keeps per-run
output deterministic and error handling trivial. If a single observer
needs internal parallelism it can `asyncio.gather` itself.

A slow observer holds back delivery of subsequent events to siblings.
Two responses: keep the slow exporter as one observer (it serializes
naturally), or push events to an internal queue and return fast.

## Async-from-graph delivery + drain()

The graph's execution loop dispatches events onto a per-invocation
queue and **does not await** observer processing. Event dispatch is
constant-time from the graph's perspective; observers can't slow
node execution down.

This means `await compiled.invoke(...)` returns when the graph
reaches END (or raises), regardless of whether the observer queue has
finished. For long-running services that's fine. For short-lived
processes (scripts, serverless, CLIs), events dispatched late in the
run may not be delivered before the process exits.

`drain()` waits until every dispatched event has been delivered and
returns a `DrainSummary` reporting the outcome:

```python
final = await compiled.invoke(initial)
summary = await compiled.drain()
# DrainSummary(undelivered_count=0, timeout_reached=False)
```

- Per-graph, not per-invoke. Drain awaits *all* prior invocations'
  queues.
- Snapshot at call time. Events from invocations started concurrently
  with `drain()` may or may not be included.
- Subgraph events are part of the parent. A parent drain covers every
  subgraph event from any of its invocations; no need to drain each
  subgraph separately.

If you forget `drain()` in a CLI, the symptom is an empty trace file
or missing log entries.

### Bounded drain (optional timeout)

`drain()` accepts an optional `timeout` parameter (non-negative
seconds): `await compiled.drain(timeout=5.0)` bounds the wait at five
seconds. When the deadline fires, in-flight workers are cancelled
cleanly so the compiled graph stays usable for subsequent invocations;
partial delivery state from one drain does NOT leak into the next.

The returned `DrainSummary` carries:

- `timeout_reached: bool`: `True` only when the timeout actually
  fired. A drain that finishes before the deadline reports `False`.
- `undelivered_count: int`: events dispatched but not fully delivered
  to every subscribed observer before the deadline. Always `0` when
  `timeout_reached is False`.

Observers **should** be cancellation-safe (idempotent writes,
`try/finally` cleanup) so that interruption by drain timeout does not
leave partial side effects in an inconsistent state.

When to set a timeout: short-lived processes (CLIs, scripts,
serverless functions) where a misbehaving observer holding drain
indefinitely would stall process exit. Long-running services that
control their own lifecycle can leave the timeout off and let drain
wait for natural completion.

## Error isolation

An observer that raises:

- Does NOT propagate its exception to `invoke()`'s caller.
- Does NOT prevent other observers from receiving the same event.
- Does NOT prevent any observer from receiving subsequent events.

Failures are reported via `warnings.warn` (Python's channel for
non-fatal anomalies). A bad observer can't take down the system that's
calling it. The graph run is the source of truth; observability is a
side concern.

## correlation_id is a separate join key

Two identifiers travel with every invocation:

- **`invocation_id`**: unique per `invoke()` call. Identifies *this
  run*. Surfaced on `CheckpointRecord.invocation_id`, observer span
  attributes, log records.
- **`correlation_id`**: a cross-system identifier propagated via
  `ContextVar`. Multiple invocations related by a higher-level
  request (e.g., a parent run that spawns a subgraph via direct
  `await sub.invoke(...)`, or a user-request that drives several
  related graph runs) can share one `correlation_id` while each
  having its own `invocation_id`.

`correlation_id` is the load-bearing join key in the multi-backend
scenario: a Langfuse trace, an OTel trace, and a structured log all
end up with the same `correlation_id` even
though their `invocation_id`s differ. It's exported from the
`openarmature.observability` package as `current_correlation_id` /
`current_invocation_id` (and friends) for code that needs to thread
the IDs explicitly.

## Caller-supplied invocation metadata

`correlation_id` is one string; if you also need to attach
business-domain identifiers (tenant IDs, request IDs, feature
flags, A/B cohort labels), pass them as a structured mapping at
`invoke()` time:

```python
await compiled.invoke(
    initial_state,
    metadata={
        "tenantId": "acme-corp",
        "requestId": "req-12345",
        "featureFlag": "v2-canary",
        "seatCount": 42,
    },
)
```

Every observability backend picks the entries up:

- **OTel** emits each entry as an `openarmature.user.<key>`
  cross-cutting span attribute on every span: invocation, node,
  subgraph wrapper, fan-out instance, LLM provider, retry attempt.
  Backends that consume OTel attributes (Phoenix / Arize, Honeycomb,
  Datadog APM, HyperDX, Grafana Tempo, custom collectors) see them
  uniformly without per-backend wiring.
- **Langfuse** merges each entry as a top-level key into
  `trace.metadata` AND into every `observation.metadata`. The
  Langfuse UI filters on `metadata.<key>` directly, so dashboard
  queries like "show me all traces for `tenantId == acme-corp`"
  work without any custom dashboard config.

Validation runs at the `invoke()` boundary before any work begins.
Three rules:

- **Keys** MUST NOT start with `openarmature.`, `gen_ai.`, or
  `openarmature_` (reserved namespaces; collisions would silently
  overwrite OA-emitted state). `openarmature_` is the underscore
  form, for backends whose key syntax cannot carry a dot, and it is
  a namespace rather than a list: any key under it is rejected, not
  only the ones a mapping happens to write today.
- **Keys** MUST NOT exactly match a reserved name. These are the
  top-level metadata keys OA itself writes alongside yours, so a
  caller key of the same name would overwrite one. The list grows
  with the spec mapping and currently includes `correlation_id`,
  `entry_node`, `spec_version`, `namespace`, `step`, `error_type`,
  `error_message`, `token_budget`, `token_budget_exceeded`, and
  `cache_breakpoints`. The
  authoritative set is `_RESERVED_KEY_NAMES` in
  `openarmature.observability.metadata`.
- **Values** MUST be OTel-attribute-compatible scalars (`str`,
  `int`, `float`, `bool`) or homogeneous arrays of those types.
  `None`, nested objects, and mixed-type arrays are rejected.

`userId` is deliberately not reserved: OA reads it to promote to
Langfuse's first-class `trace.userId`, so you can keep passing it.

Violations raise `ValueError` synchronously: no spans emitted, no
work runs.

### Adding entries mid-invocation

From inside a node body, middleware, or observer, augment the
in-scope metadata via the public helper:

```python
from openarmature.observability import set_invocation_metadata

async def evaluate_product(state: PipelineState) -> dict[str, Any]:
    set_invocation_metadata(productId=state.product_id, productCategory=state.category)
    # Spans emitted AFTER this call carry productId + productCategory
    # in addition to whatever the original invoke() metadata supplied.
    response = await provider.complete(messages)
    content = response.message.content
    assert isinstance(content, str)
    return {"score": parse_score(content)}
```

Spans already closed are NOT retroactively updated. Spans emitted
after the call (the current node's `completed` event, the next
node's `started`, any LLM call inside) pick up the new entries.

**Per-async-context scoping.** The metadata mapping lives in a
`ContextVar`, which Python copies on async-task creation. Fan-out
instances and parallel-branches each receive their own copy at
dispatch time; an instance that calls `set_invocation_metadata`
does NOT leak its augmentation to sibling instances. This is the
canonical pattern for per-instance identifiers:

```python
# Each fan-out instance adds its own productId; siblings stay clean
async def evaluate_product(state: ProductState) -> dict[str, Any]:
    set_invocation_metadata(productId=state.product_id)
    return await score_product(state)
```

Augmentation within the parent context (before fan-out dispatch, or
in code that runs serially) flows forward to subsequent spans in
that context, per normal `ContextVar` semantics.

### Reading the in-scope metadata

`openarmature.observability.get_invocation_metadata()` returns an
immutable `MappingProxyType` snapshot of the entries visible in the
current async context's view, or an empty mapping outside any active
invocation. The read is per-attempt scoped under retry middleware:
values written in a prior failed attempt are not visible. Reads do
NOT emit a metadata-augmentation event; the augmentation event
signals mutations to backends, not consumer reads.

The existing `current_invocation_metadata()` is a stable alias
pointing at the same function; both names live in `__all__`. Pick
whichever reads naturally at the call site — `get_/set_` for
symmetry, `current_` for "the current value of the contextvar".

Three call-site categories:

- **Observers and capability code** (LLM provider span hook, Langfuse
  observer, OTel observer) read this to surface the entries on
  backend-specific records.
- **Downstream pipeline nodes** read the entries an earlier node
  wrote. A common shape: an upstream `classify` node calls
  `set_invocation_metadata(audit_kind="fraud")`; a terminal `persist`
  node calls `get_invocation_metadata()` to read the audit kind
  without round-tripping the field through State.
- **Outside an invocation** the read returns the empty mapping
  silently. Library functions that may be called both inside and
  outside an invocation can branch on `bool(get_invocation_metadata())`
  without special-casing.

The read inherits the per-async-context scoping from `set` exactly:
fan-out instance writes are isolated to the instance's copy and are
NOT visible after the join. Implementations MUST NOT layer a
separate global aggregator structure to make sibling-instance writes
visible across the join — the read surface mirrors the write
surface's scoping.

## Queryable observer pattern

The `Observer` protocol is intentionally minimal: a single async
callable receiving the event union. **Concrete observer types MAY
expose additional read methods on the instance** — pipeline nodes
hold a reference to the observer they attached and consume those
methods at runtime.

This is the *queryable observer pattern*: a convention for letting
an observer carry derived state across the event stream (per-node
token rollups, per-node latency summaries, per-node error counts)
that downstream pipeline nodes consume at the end of an invocation
or at specific summary points.

The pattern is convention, not protocol. The `Observer` surface's
single async-callable shape is unchanged; the read methods live on
the concrete observer type, not on the abstract protocol.

### Read-method contract

Read methods on a queryable observer MUST be:

- **Query-only.** No graph state mutation; observers MUST NOT modify
  pipeline state (the graph engine owns it exclusively).
- **No routing side effects.** The read MUST NOT influence edge
  resolution, conditional branching, or node dispatch.
- **No observer-side emission.** Read methods MUST NOT emit events
  to other observers, directly or indirectly. The observer's role
  in the event stream is event consumption (via the
  `Observer.__call__` surface); cross-observer notification would
  create ordering dependencies the spec does not establish.
- **Non-blocking from the event-loop perspective.** Read methods
  SHOULD be local-state accesses (synchronous reads against
  in-memory data the observer accumulated). I/O-backed reads are
  not forbidden, but the concrete observer accepts responsibility
  for the latency envelope and SHOULD document expectations.

Queryable observers are a *read-augmenting* convenience for patterns
where pipeline computation depends on cross-cutting data derived
from event emissions. They are NOT a replacement for State — see
*Three-channel data-access guidance* below.

### Async-safety

Read methods MAY race with concurrent event emission to the same
observer. Concrete implementations MUST ensure their internal state
is **read-consistent** — a read MUST NOT return a torn or
partially-mutated view (no half-updated dictionaries, no
inconsistent counter pairs) — but they MUST NOT guarantee that a
read sees all events emitted up to a particular point in wall-clock
time.

A consumer that needs **post-completion stability** (e.g., a
final-summary node that wants to read after every event for the
invocation has been delivered) MUST gate the read on observing the
invocation's completion signal. The strictly-serial observer
delivery queue guarantees prior events are delivered before the
invocation's terminal event reaches the observer — gating on the
completion signal is the spec-mandated synchronization point.

Concrete observers MAY offer stricter guarantees (e.g., a
`get_stable_total()` accessor that blocks until completion); the
floor is read-consistency.

### Three-channel data-access guidance

Pipelines have three distinct read surfaces for data accumulated
across an invocation. Use the right one for the use case:

| Channel | Shape | Use when |
| --- | --- | --- |
| **State** | Typed schema with declared reducers; participates in graph routing; survives checkpoint / resume; canonical mutable data plane | Pipeline computation data; data the next node's behavior depends on; data that needs to round-trip through reducers; data that needs to survive a crash |
| **Invocation metadata** | Untyped per-invocation key/value channel; cross-cutting attribution; per-async-context scoped | Span / trace attributes; user / request IDs; audit context; values that don't belong in the typed schema; cross-cutting attribution consumed by one end-of-invocation node |
| **Queryable observer accumulator** | Derived summary state on a concrete observer instance; queried via read methods at runtime | Per-node summaries derived from event emissions (usage tokens per node, latency per node, retry count per node); when adding the summary as a State field would force reducer-shape pollution |

**Default: prefer State.** State is the canonical mutable data
channel for pipeline computation. Invocation metadata and queryable
observer accumulators are narrow carve-outs.

**Invocation metadata** is the right answer when the data is
cross-cutting attribution (user, request, audit context), adding it
as a State field would be schema pollution, the data doesn't need
reducer semantics, and the data doesn't survive across invocations.

**Queryable observer accumulator** is the right answer when the
data is a derived summary (counts, sums, ratios) over event
emissions (not raw input), adding the summary as a State field
would force schema pollution (incompatible reducer shapes, fan-out
vs non-fan-out asymmetry), AND the consuming node is downstream of
the event emissions it needs to read.

The three channels are independent — a real pipeline may use all
three. A `persist` node at the end of an invocation might read its
canonical computation results from State, its user attribution from
invocation metadata, and its per-LLM-call token rollup from a
queryable accumulator.

### Lifecycle

The lifecycle rules below apply only to queryable observers that
accumulate per-invocation state (e.g., per-node-summary accumulators).
Observers that expose query methods over non-accumulated data (e.g.,
a pass-through inspector that returns the latest event seen) are not
subject to these rules.

Accumulating queryable observers MUST NOT auto-drop accumulated
state on the invocation's completion signal — an end-of-invocation
reader (typically a `persist` or `summary` node running as the final
invocation step) legitimately needs to read the bucket BEFORE the
invocation completes; auto-drop on the completion signal would race
against the read.

Concrete accumulating observers MUST provide an **explicit drop /
cleanup mechanism** — typically `drop(invocation_id)` — that
releases the accumulated state for a given invocation. The consuming
node calls drop after reading.

Long-lived accumulators (an observer that survives across many
invocations) accumulate buckets per `invocation_id` until explicitly
dropped — a feature for session-scoped accumulators surviving across
resumes; a cost in memory pressure if drops are missed. The spec does
NOT mandate a maximum retention policy; concrete observers MAY offer
LRU eviction or TTL-based cleanup on top.

### Synchronization with the deliver loop

A subtle race: the strictly-serial observer-delivery queue may still
hold not-yet-dispatched events for the in-flight invocation at the
moment a terminal node reads the accumulator. The accumulator's view
in that moment can be one event behind reality, and a downstream
read can miss the most-recent contribution.

For accumulators where this matters (token rollups consumed by a
`persist` node, latency summaries written to a canonical JSON
artifact), gate the read on the per-invocation drain primitive
`CompiledGraph.drain_events_for(invocation_id, *, timeout)`. The
canonical two-step shape is *drain, then read, then drop* — read via
the accumulator's documented query method (e.g. `get_bucket`), then
release the bucket via the §9.4 `drop` discipline:

```python
async def persist(state: PipelineState) -> Mapping[str, Any]:
    # current_invocation_id() returns the engine-minted (or
    # caller-supplied) id of the active invocation; never None
    # inside a node body.
    invocation_id = current_invocation_id()
    # 1. Wait for every event under this invocation_id to dispatch
    #    to every attached observer; bounded by the timeout.
    await graph.drain_events_for(invocation_id, timeout=2.0)
    # 2. Read the bucket — the accumulator's view now reflects the
    #    full event stream for this invocation.
    usage_records = accumulator.get_bucket(invocation_id)
    # 3. Release the bucket per §9.4. Skip this step only if the
    #    accumulator is intentionally session-scoped across resumes.
    accumulator.drop(invocation_id)
    # ...
```

`drain_events_for` is symmetric with the existing process-wide
`graph.drain()` but scoped to one invocation. Returns the same
`DrainSummary` shape with the same timeout discipline, but with one
load-bearing divergence: a per-invocation drain timeout MUST NOT
cancel the delivery worker. `graph.drain()` cancels because it is a
shutdown primitive; per-invocation drain is an in-flight
synchronization primitive, so the graph stays available to serve
other invocations after the timeout fires, and the deliver loop
keeps processing the queue. The default timeout is `5.0` seconds;
pass `None` to wait indefinitely, or `0.0` for a non-blocking check.

## OpenTelemetry mapping (opt-in)

Install with the `[otel]` extra:

```bash
pip install 'openarmature[otel]'
```

`OTelObserver` maps node events to OTel spans + structured log
correlation:

- Each node `started` / `completed` pair becomes one span.
- Subgraph hierarchy is reflected in span parent-child structure.
- Spec error categories map to OTel `Status.ERROR` with semantic
  attributes.
- Log records emitted during node execution carry the active span's
  `trace_id` / `span_id` plus an `openarmature.correlation_id`
  attribute, so the join key survives the OTel boundary.
- A log record OA emits to signal a condition the spec defines also
  carries a stable **event name** on the OTel `LogRecord`'s `EventName`
  field, so you can alert on the specific diagnostic rather than on a
  severity shared with every other warning. Names never change once
  shipped; the human-readable message is free to.

| Event name | Severity | Emitted when |
| --- | --- | --- |
| `openarmature.langfuse.payload_suppressed` | `WARNING` | OA cannot establish the Langfuse client's provider binding and suppresses every harvested-payload channel |
| `openarmature.langfuse.shared_provider_accepted` | `WARNING` | You accepted a shared provider and OA proceeded onto it |
| `openarmature.langfuse.shared_provider_no_payload` | `INFO` | OA's client is on a provider it did not isolate, but no payload channel is live, so nothing is exported to it |
| `openarmature.structured_output.schema_not_honored` | `WARNING` | A structured-output attempt on OpenAI's `strict: true` path or Anthropic's native path finished normally with content that is not a JSON object, so the schema did not bind ([details](llms.md#strict-mode)) |
| `openarmature.token_budget.exceeded` | `WARNING` | A call exceeded its active prompt's token budget. It is logged once per call, from the usage of the call's last attempt |

  The no-payload one is `INFO` because nothing is leaking on that arm: it
  tells you the binding is latent, not that anything went wrong. Filter at
  `INFO` if you want to see it.

  The constants are importable from `openarmature.observability`
  (`LANGFUSE_PAYLOAD_SUPPRESSED` and siblings), so an alert rule can
  reference the name rather than repeat the string.

### TracerProvider isolation

`OTelObserver` constructs a **private** `TracerProvider` from the
processor you supply. It never registers globally and never reads
`get_tracer_provider()`. This isolation is intentional.

The motivation is concrete: many production stacks already register a
global `TracerProvider` (Langfuse v3's OpenInference integration is
the recurring example) for their own instrumentation. If openarmature
piggybacked on the global provider, every span the engine emits would
also flow to those other backends, doubling exports, corrupting
hierarchies, and tying openarmature's lifecycle to whichever
unrelated library happened to register first. Isolation prevents
that; the observer's spans only flow through the processor you handed
it.

### Detached trace mode

Some subgraphs or fan-outs are better as their own root trace than as
descendants of the parent's span tree: long-running asynchronous
work, retries that would balloon a parent span, or work that gets
reported to a different backend.

Configure detachment on the observer:

```python
obs = OTelObserver(
    processor=processor,
    detached_subgraphs=frozenset({"long_async_step"}),
    detached_fan_outs=frozenset({"daily_batch"}),
)
```

A detached subgraph or fan-out renders into a fresh trace, rooted in
its own `openarmature.invocation` span that carries the same
`invocation_id` as the parent (detached mode is an observer-side
rendering choice, not a separate run). The new trace has a fresh
`trace_id`, and the `correlation_id` still propagates through, so
join semantics survive even when trace boundaries don't.

The non-detached default is what you want most of the time: one
trace per outermost invocation, with subgraphs and fan-out instances
as nested spans.

### LLM provider spans

When an `OpenAIProvider` (or any [custom Provider](../model-providers/authoring.md)
that wires the dispatch hook) is used inside a graph with `OTelObserver`
attached, each `provider.complete()` attempt emits a dedicated span
named `openarmature.llm.complete`, parented under the calling node's
span when the node's body makes the call. A call made by the node's
middleware, such as a guardrail check before `next()`, parents under the
nearest fan-out instance or branch span around the node instead, or the
invocation span when there is none. A call without retry emits one
span; a call-level `retry=` that retries emits
[one span per attempt](#per-attempt-spans-under-call-level-retry).
Each span carries two attribute families.

**`openarmature.llm.*` (always on).** The framework's canonical
namespace: model identifier, finish reason, token counts, prompt
identity from `with_active_prompt(...)`, error category on failure, and
`openarmature.llm.attempt_index` (the 0-based call-level attempt
counter). Set unconditionally whenever the LLM span itself emits.
A call with a `response_schema` also carries
`openarmature.llm.structured_output.path`, the way its request asked
for structured output: `native` when the schema constrained decoding
(OpenAI's `strict: true`, or Anthropic's `output_config.format`),
`native_unenforced` when OpenAI sent the schema with `strict: false`,
`tool_coercion` on Anthropic's synthetic-tool fallback, and
`prompt_augmentation` on the
[schema-directive fallback](llms.md#wire-paths-native-and-fallback).

A call that sets [prompt caching](llms.md#prompt-caching) also carries what
it asked for, which is what explains a cache miss:

- `openarmature.llm.request.prompt_cache.automatic` and
  `openarmature.llm.request.prompt_cache.ttl`: the two settings, each only
  when the call set it.
- `openarmature.llm.request.cache_breakpoints`: a string array naming each
  marked element, as `tools[0]`, `messages[1]` or `messages[1].content[0]`.
  Message indices count in the list as sent, so they include a schema
  directive the fallback added. A marker the provider sends nothing for is
  still listed.

A marker's own `ttl` is not recorded, so `CacheBreakpoint(ttl="long")` and
`CacheBreakpoint()` look the same here, and `prompt_cache.ttl` is only the
call's setting.

These are settings and positions, not content, so neither
`disable_provider_payload` nor `disable_genai_semconv` removes them.

**`gen_ai.*` (OpenTelemetry GenAI semantic conventions, default on).**
Cross-vendor attribute names every LLM-aware backend reads
(Langfuse, Phoenix, Honeycomb's LLM lens, OpenInference-aware
tools). Emitted alongside the OA namespace:

- `gen_ai.system`: `"openai"` by default; override per provider
  instance to `"vllm"` / `"lm_studio"` / `"llama_cpp"` / etc. when
  the OpenAI Chat Completions wire format is hitting a non-OpenAI
  endpoint:

  ```python
  provider = OpenAIProvider(
      base_url="http://vllm.internal:8000",
      model="meta-llama/Llama-3-8B-Instruct",
      genai_system="vllm",
  )
  ```

- `gen_ai.request.model` / `gen_ai.response.model`: the bound
  model and (when the provider returns one) the more-specific
  identifier in the response body.
- `gen_ai.request.temperature` / `max_tokens` / `top_p` / `seed` /
  `frequency_penalty` / `presence_penalty` / `stop_sequences`:
  only emitted for fields the caller actually set; absence on
  the span means "not supplied," distinct from a zero value.
- `gen_ai.usage.input_tokens` / `output_tokens`: token counts. The
  input count includes tokens read from or written to a prompt cache.
- `openarmature.llm.cache_read.input_tokens`,
  `openarmature.llm.cache_creation.input_tokens` and
  `openarmature.llm.cache_creation.long_ttl.input_tokens`: the
  prompt-cache reads, the cache writes, and the part of the writes
  made with the long cache lifetime. Each is emitted only when the
  provider reported it, and `0` is a reported zero. They use the
  OpenArmature namespace because the matching `gen_ai.*` names are
  not yet stable, and they switch off with the rest of this set.
- `gen_ai.response.finish_reasons`: single-element string array.
- `gen_ai.response.id`: when the provider returns one.

Disable the GenAI semconv set with `OTelObserver(disable_genai_semconv=True)`
when an external auto-instrumentation library (OpenInference,
`opentelemetry-instrumentation-openai`) is already the canonical
source on your stack.

#### Per-attempt spans under call-level retry

[Call-level retry](llms.md#retrying-transient-failures)
(`provider.complete(retry=...)`) retries transient provider errors
inside a single call. Each attempt emits its own
`openarmature.llm.complete` span tagged with
`openarmature.llm.attempt_index` (0-based). A call that succeeds on the
first try emits one span at `attempt_index` 0; a call that fails twice
transiently before succeeding emits three spans (indices 0, 1, 2). Each
failed attempt's span carries `ERROR` status plus
`openarmature.error.category`; a `structured_output_invalid` failure
additionally carries the response-side surface (`finish_reason`,
`usage`, and payload-gated `output.content`), since its wire response
was intact. The final attempt's span carries the terminal outcome
(`OK` on success, `ERROR` on an exhausted or non-transient failure).

Each span describes the request its attempt sent. A
`per_attempt_override` shows on the retries it applies to (a
`gen_ai.request.temperature` that escalates across the spans, say), and
with payload attributes on, a reask retry's
`openarmature.llm.input.messages` includes the earlier attempts' output
and the corrections your `reask` builder returned.

`openarmature.llm.attempt_index` is the **call-level** attempt counter,
[independent of the node-level `attempt_index`](llms.md#call-level-vs-node-level-retry):
the former counts attempts inside one `complete()` call, the latter
counts node re-executions driven by retry *middleware*. A node retried
once by middleware, each execution calling a provider that itself
retries once, produces node `attempt_index` 0/1 and, within each,
call-level `attempt_index` 0/1.

### LLM payload attributes

By default, LLM spans do **not** carry the messages sent or the
response content. Opt in with `disable_provider_payload=False`:

```python
observer = OTelObserver(
    span_processor=SimpleSpanProcessor(exporter),
    disable_provider_payload=False,
)
```

This surfaces four attributes:

- `openarmature.llm.input.messages`: JSON-encoded message array
  (the spec §3 message shape: `{role, content, tool_calls?, …}`), as
  sent, so on the schema-directive fallback it includes the directive.
  Thinking and redacted-thinking blocks on assistant messages appear
  here as they are, signatures and redacted data included, even when
  the provider strips them from the request.
- `openarmature.llm.output.content`: the assistant's response
  text: the content string verbatim, or the text blocks joined when
  the content is a block list, without any thinking. Omitted when
  the response has no text, as on tool-call-only responses.
- `openarmature.llm.output.tool_calls`: JSON-encoded `[{id, name,
  arguments}]` array of the tool calls the model requested (the same
  encoding `tool_calls` uses inside `input.messages`). This is the
  output-side home for the request, including the call arguments, so
  it is payload-gated. Emitted only when the response requests tool
  calls.
- `openarmature.llm.request.extras`: JSON-encoded `RuntimeConfig`
  extras bag (provider-specific pass-through fields like
  `repetition_penalty` for vLLM, or `top_k` for HuggingFace
  endpoints). Omitted when empty.

**Default-off is deliberate.** The payload may contain PII the user
hasn't audited; opting in is a separate decision from opting into
observability. The flag name keeps symmetry with `disable_llm_spans`:
the default value (`True`) reads as "the observer disables payload
emission by default."

#### Output tool-call identity (ungated)

The full `openarmature.llm.output.tool_calls` carries the arguments, so
it is payload-gated. But *which* tools the model asked for (their
names and ids) is identity, not payload, the same class as
`openarmature.llm.model`. So three identity projections render
**regardless** of `disable_provider_payload`, surfacing the request
under the default payload-off posture and queryable without parsing
JSON:

- `openarmature.llm.output.tool_calls.count`: the number of tool calls
  requested (an int, equal to the length of `.names`).
- `openarmature.llm.output.tool_calls.names`: the requested tool names,
  in request order.
- `openarmature.llm.output.tool_calls.ids`: the requested `ToolCall`
  ids, index-aligned with `.names` (`names[i]` / `ids[i]` describe the
  same call), the linkage to a downstream tool execution.

The whole family (these three plus the gated full serialization) is
emitted **only** on a tool-calling completion. A completion that
requests no tools emits none of them; absence means "no tools
requested", distinct from `count = 0`.

#### Truncation

Each payload attribute is capped at `payload_max_bytes` UTF-8 bytes
(default 64 KiB, minimum 256). When the serialized value exceeds the
cap, the observer emits the largest UTF-8-code-point-aligned prefix
that fits within `cap - len(marker)` bytes followed by the marker:

```
…[truncated, M bytes total]
```

where M is the pre-truncation byte length. The marker is appended
outside any JSON encoding, so a truncated attribute is *not* parseable
JSON, which is the clean signal backend code can use to detect
truncation without a separate flag.

#### Inline image redaction (always on)

Image content blocks with `ImageSourceInline` are redacted at the
provider, *before* the payload reaches the observer:

```json
{
  "type": "image",
  "source": {"type": "inline_redacted", "byte_count": 4096},
  "media_type": "image/png",
  "detail": "auto"
}
```

The `media_type` and `detail` fields are preserved at the image-block
level (per llm-provider §3.1.2); only `source` is replaced. URL-form
images pass through unchanged: the URL is a short string and is
informative for trace readers.

Redaction is **not** gated by `disable_provider_payload` and is **not**
configurable. Inline image bytes never leave the provider in event
form, so custom observers consuming
[`LlmCompletionEvent` / `LlmFailedEvent`](#consuming-llm-events-in-custom-observers)
cannot accidentally leak raw bytes regardless of how they're
written.

### GenAI metrics (`enable_metrics`)

Spans answer "what happened on this one call"; metrics answer "what is
the token throughput and latency across all calls". The OTel observer
can emit two histogram instruments over provider calls. Opt in with
`enable_metrics=True` (default off):

```python
observer = OTelObserver(
    span_processor=SimpleSpanProcessor(exporter),
    enable_metrics=True,
)
```

When enabled, the observer obtains a `Meter` from the configured
`MeterProvider`. Pass `meter_provider=...` to use a private one;
otherwise it falls back to the OTel global, and recording is a silent
no-op when no provider is configured. The two instruments:

- `openarmature.gen_ai.client.token.usage` (unit `{token}`). Per LLM
  completion it records two observations: the input-token count, tagged
  `openarmature.gen_ai.token.type="input"`, and the output-token count,
  tagged `"output"`, sourced from the response usage record. Recorded
  only when the call returned usage.
- `openarmature.gen_ai.client.operation.duration` (unit `s`). The
  provider-call wall-clock duration, one observation per attempt. A
  failed attempt records too, carrying `error.type`.

Both carry `openarmature.gen_ai.operation` (`"chat"`),
`gen_ai.request.model`, and `gen_ai.system`. Under call-level retry the
duration instrument records once per attempt; the token instrument
records only for attempts that returned usage.

**Metrics are independent of spans.** `enable_metrics` is orthogonal to
the `disable_llm_spans` / `disable_provider_payload` flags: you can
record metrics with spans off, or emit spans with metrics off. Both draw
from the same event stream.

The instrument names are OA-namespaced, mirroring the upstream
`gen_ai.client.*` instruments (still at Development status), so a future
cutover is a mechanical prefix-strip. Metrics target OTel only; there is
no Langfuse mapping.

### Tool-execution observability (`with_tool_call`)

A model requests tools in its completion (the `output_tool_calls` above);
the *caller* executes them in node-body code. OpenArmature does not run,
choose, loop, or feed back tools (that orchestration stays in your graph),
but it can observe a tool execution you wrap in the `with_tool_call`
instrumentation scope:

```python
from openarmature.observability import with_tool_call

async def run_tools(state: AgentState) -> dict:
    with with_tool_call("get_weather", {"city": "Paris"}, tool_call_id="call_abc") as scope:
        result = await get_weather(city="Paris")
        scope.set_result(result)
    return {"weather": result}
```

`with_tool_call` is a context manager (like `with_active_prompt`): you run
the tool inside it and report the outcome with `scope.set_result(...)`. On a
clean exit it dispatches a `ToolCallEvent`; if the tool raises, it dispatches
a `ToolCallFailedEvent` and re-raises (it observes, it does not swallow, so
your node body still sees the exception). `tool_call_id` links the execution
back to the `output_tool_calls` entry that requested it, or is omitted for a
standalone instrumented function.

The events render on both backends:

- OTel: an `openarmature.tool.call` span parented under the calling node,
  carrying `openarmature.tool.name`, `openarmature.tool.call.id`, and (when
  payload is on) `openarmature.tool.call.arguments` / `.result`. A failure
  sets ERROR status with the standard `error.type` attribute.
- Langfuse: a dedicated `Tool` observation (not a Generation) under the
  node's Span observation, with the arguments / result as input / output and
  the tool name and `tool_call_id` in metadata; a failure renders at ERROR
  level.

The arguments and result are payload, gated by `disable_provider_payload`
exactly like the LLM payload attributes (default off keeps tool inputs and
outputs out of traces). `disable_llm_spans` does not affect tool spans. The
`openarmature.tool.*` attribute names mirror the upstream Development
`gen_ai.tool.*` surface, which OpenArmature does not emit in v1, so a future
cutover is a prefix swap.

### Identifying the service: `Resource`

Pass an `opentelemetry.sdk.resources.Resource` to set
`service.name` / `service.version` / etc. without relying on the
`OTEL_SERVICE_NAME` / `OTEL_RESOURCE_ATTRIBUTES` environment
variables (which had to be set *before* `OTelObserver()`
construction to take effect):

```python
from opentelemetry.sdk.resources import Resource

observer = OTelObserver(
    span_processor=SimpleSpanProcessor(exporter),
    resource=Resource.create({"service.name": "claims-pipeline"}),
)
```

### Fanning out to multiple backends

The `span_processor` argument accepts either a single processor or
a sequence. Multi-destination export (HyperDX + Langfuse from one
observer) is a one-line construct:

```python
observer = OTelObserver(
    span_processor=[
        BatchSpanProcessor(OTLPSpanExporter(endpoint=HYPERDX_URL)),
        BatchSpanProcessor(OTLPSpanExporter(endpoint=LANGFUSE_URL)),
    ],
)
```

Every registered processor receives every span.

### Adding backend-specific attributes: `attribute_enrichers`

When a backend needs attributes the framework doesn't emit
(custom `langfuse.observation.*` keys, Honeycomb derived fields,
etc.), the `attribute_enrichers` hook fires just before every
`span.end()` call:

```python
def langfuse_observation_kind(span, event):
    if span.name == "openarmature.llm.complete":
        span.set_attribute("langfuse.observation.type", "generation")

observer = OTelObserver(
    span_processor=processor,
    attribute_enrichers=[langfuse_observation_kind],
)
```

Each enricher receives the live `Span` plus the `NodeEvent` that
triggered the close (or `None` on synthetic close sites: subgraph
dispatch, detached root, fan-out instance, invocation span,
shutdown drain). Setting attributes inside this hook works
correctly; doing it from a `SpanProcessor.on_end` callback does
not, because the framework has already called `span.end()` and the
OTel SDK silently drops `set_attribute` on ended spans.

For the `openarmature.llm.complete` span the close event is an
`LlmRetryAttemptEvent` (one per attempt) rather than a `NodeEvent`;
that is the per-attempt event the observer renders the LLM span from.
An enricher scoped to that span (`span.name ==
"openarmature.llm.complete"`) can read the attempt's outcome straight
off it: `event.llm_attempt_index`, `event.error_category`,
`event.usage`, `event.finish_reason`, and so on.

Exceptions raised by an enricher are caught and warned, never
propagated.

### Consuming LLM events in custom observers

`openarmature.graph.events.LlmCompletionEvent` and
`openarmature.graph.events.LlmFailedEvent` are the two typed event
variants any `Provider` implementation emits around a `complete()`
call. Custom observers consume them via type discrimination:

```python
from openarmature.graph.events import LlmCompletionEvent, LlmFailedEvent

async def my_llm_observer(event):
    if isinstance(event, LlmCompletionEvent):
        # Successful call. Read identity / scoping / outcome
        # directly off the typed fields:
        # event.model, event.input_messages (already image-redacted),
        # event.output_content, event.request_params, event.response_id,
        # event.active_prompt, event.usage, event.latency_ms, …
        return
    if isinstance(event, LlmFailedEvent):
        # §7 category exception was raised. Same identity / scoping
        # surface as the completion variant, plus three failure-
        # specific fields:
        # event.error_category — one of the 9 normative §7 categories
        # event.error_type     — vendor code or upstream class name
        # event.error_message  — human-readable, may be empty
        return
```

The two variants are **mutually exclusive on a single `complete()`
call** — implementations MUST NOT emit both for the same call.
Conformance fixture 072 locks this down. The failure variant carries
the same identity + request-side fields as the completion variant. The
response-side fields (`output_content`, `finish_reason`, `usage`,
`response_id`, `response_model`) are populated only for a
`structured_output_invalid` failure, where the model returned a
response whose content failed downstream parse or validation, so
`finish_reason` (`"length"` signals a truncation) and the token usage
genuinely exist; they are `None` for every other category, where there
was no response to record.

The request-side fields (`input_messages`, `request_params`,
`request_extras`, `prompt_cache`, `cache_breakpoints`) describe the
request the outcome came from, not the
arguments the caller passed. Under call-level retry that is the last
attempt's request, with its reask turns and any `per_attempt_override`
merged in. On the schema-directive fallback `input_messages` includes
the directive, and a call rejected before sending carries the caller's
messages. `structured_output_path` names the path that request took
(`"native"`, `"native_unenforced"`, `"tool_coercion"` or
`"prompt_augmentation"`), and is `None` when no `response_schema` was
supplied or the call was rejected before sending. A request whose
connection failed still reports its path.

A custom `Provider` that wants observers to see the same events
dispatches `LlmCompletionEvent(...)` on success and
`LlmFailedEvent(...)` alongside the §7 category exception on failure
via `current_dispatch()`. See
[Authoring providers](../model-providers/authoring.md) for the full
pattern.

Under [call-level retry](#per-attempt-spans-under-call-level-retry) the
bundled `OpenAIProvider` additionally dispatches a python-internal
`LlmRetryAttemptEvent` once per attempt; that is the event the OTel
observer renders each per-attempt span from (including the lone attempt
of a no-retry call, at index 0). The terminal `LlmCompletionEvent` /
`LlmFailedEvent` above are unchanged: still one per call, still the
stable surface for per-call consumption (token accounting, failure
tracking). An observer that only cares about per-call outcomes can
ignore `LlmRetryAttemptEvent`.

### Flushing under fast teardown

`OTelObserver.shutdown()` calls `provider.shutdown()` on the private
`TracerProvider`, which per OTel SDK contract flushes every
registered span processor. Under unusual teardown orderings (for
example, FastAPI's `TestClient` teardown that closes the event loop
before a `BatchSpanProcessor`'s export thread finishes), spans can
appear dropped. Two workarounds:

- Call `observer._provider.force_flush(timeout_millis=...)`
  explicitly before `shutdown()`.
- Use `SimpleSpanProcessor` instead of `BatchSpanProcessor` in
  tests; it exports synchronously and is unaffected by teardown
  timing.

## Langfuse mapping (opt-in)

A second sibling observer maps the same `NodeEvent` stream onto
Langfuse's native Trace + Observation data model: Traces at the
top, Span observations for graph nodes, Generation observations for
LLM calls, and Tool observations for instrumented tool executions.
Use it instead of (or alongside) the OTel observer when
your trace UI is Langfuse and you want first-class Generation
rendering without going through Langfuse's OTLP ingest.

```python
from openarmature.observability.langfuse import (
    InMemoryLangfuseClient,
    LangfuseObserver,
)

client = InMemoryLangfuseClient()  # or langfuse.Langfuse(...) in prod
observer = LangfuseObserver(client=client)
graph.attach_observer(observer)
```

The `client` is anything matching the `LangfuseClient` Protocol:
the bundled `InMemoryLangfuseClient` (used by the conformance
harness, useful for unit tests), or a real `langfuse.Langfuse()`
instance wrapped in `LangfuseSDKAdapter` for production. Install
the optional extras to bring in the Langfuse SDK:

```bash
pip install 'openarmature[langfuse]'
```

Production wire-up:

```python
from pydantic import SecretStr
from openarmature.observability.langfuse import LangfuseObserver

observer = LangfuseObserver.from_credentials(
    public_key="pk-lf-...",
    secret_key=SecretStr("sk-lf-..."),
    host="https://cloud.langfuse.com",
    disable_provider_payload=False,
)
```

Prefer `from_credentials`: openarmature builds the Langfuse client on a
dedicated `TracerProvider`, so its observations do not also land on the
provider your application registered globally. A client you build
yourself binds the global provider unless you pass `tracer_provider=`,
which exports every observation, prompts and completions included, to
your application's tracing backend as well.

If you must build the client yourself (to reuse an existing instance,
say), isolate it explicitly and hand it in; openarmature never mutates
a client you supply:

```python
from langfuse import Langfuse
from opentelemetry.sdk.trace import TracerProvider
from openarmature.observability.langfuse import (
    LangfuseObserver,
    LangfuseSDKAdapter,
)

langfuse_client = Langfuse(
    public_key="pk-lf-...",
    secret_key="sk-lf-...",
    host="https://cloud.langfuse.com",
    tracer_provider=TracerProvider(),   # keep observations off the global provider
)
observer = LangfuseObserver(
    client=LangfuseSDKAdapter(langfuse_client),
    disable_provider_payload=False,
)
```

The adapter bridges `langfuse>=4.6`'s unified `start_observation`
API onto our `LangfuseClient` Protocol; the observer code is the
same in tests and production. See
[`examples/langfuse-observability`](../examples/langfuse-observability.md)
for a runnable demo.

!!! info "Langfuse SDK version compatibility"

    Validated against `langfuse>=4.6,<5`. The v4 SDK introduced an
    OTel-based architecture with `start_observation` /
    `propagate_attributes` replacing the v2/v3 `trace` / `span` /
    `generation` low-level API; the bundled `LangfuseSDKAdapter`
    handles the bridge so the observer surface is stable across
    future v4 patches.

    Earlier SDK versions (v2.x, v3.x) are NOT supported. Projects on
    those versions either upgrade to v4 or supply their own adapter
    matching the `LangfuseClient` Protocol.

    A runtime `isinstance(adapter, LangfuseClient)` check ships in
    the unit suite, so if a future v4 patch breaks the Protocol's
    surface, the test fails loudly.

### What Langfuse sees

- **Trace ID = invocation ID.** The Trace's `id` is the OA
  `invocation_id` verbatim, so cross-system lookup by invocation_id
  finds the Langfuse Trace directly (spec §8.4.1).
- **Trace name.** Defaults to the entry-node name (spec §8.6
  fallback). Caller-supplied invocation labels land in PR 4
  (proposal 0034).
- **Session / user grouping (`trace.sessionId` / `trace.userId`).**
  The observer populates the two cross-trace grouping fields behind
  Langfuse's Sessions and Users dashboards (spec §8.4.1, proposal
  0064). `trace.userId` is promoted from a recognized `userId` key in
  the caller-supplied invocation metadata, automatically and
  additively (the key also stays at `trace.metadata.userId`); an
  absent key leaves it unset. `trace.sessionId` is sourced from
  `openarmature.session_id` (the sessions capability), which is not
  yet implemented, so it is unset for now. There is no OTel
  equivalent (an OTel trace has no trace-level session / user field);
  the same identity already rides as `openarmature.session_id` and the
  `openarmature.user.*` family on the OTel span side.
- **Per-observation metadata.** Each Span / Generation carries
  `namespace`, `step`, `attempt_index`, optional `fan_out_index` /
  `branch_name`, and the `correlation_id` cross-cutting join key
  (spec §8.5).
- **Generation fields.** LLM calls become Generation observations
  with `model`, `model_parameters` (the `gen_ai.request.*` request
  parameters lifted by inclusion per §8.4.3), `usageDetails`, and
  `metadata.finish_reason` / `system` / `response_model` /
  `response_id`.
- **Generation cache settings.** A call's prompt-cache settings are
  `model_parameters` too, as `prompt_cache_automatic` and
  `prompt_cache_ttl`, and the positions of its cache breakpoints are
  `metadata.cache_breakpoints`. A failed call carries them as well.
- **Generation usage.** Langfuse prices each `usageDetails` key as
  its own bucket, so prompt-cache tokens get keys of their own and
  `input` leaves them out: `input_cache_read` for cache reads,
  `input_cache_creation` for cache writes, and
  `input_cache_creation_1h` for writes made with the long cache
  lifetime, which only the Anthropic provider reports. `output` and
  `total` are the provider's counts. A key is left out when the
  provider didn't report its count.
- **Generation parent.** A Generation sits under the calling node's
  Span observation when the node's body makes the call. A call made by
  the node's middleware sits under the nearest fan-out instance or
  branch observation around the node instead, or directly under the
  Trace when there is none, matching the OTel tree.

### Payload + truncation

`disable_provider_payload` mirrors the OTel observer's flag and defaults
to `True` for the same privacy reason. Flip to `False` to populate
`generation.input` / `output` / `metadata.request_extras` from the
LLM event payload.

```python
observer = LangfuseObserver(
    client=client,
    disable_provider_payload=False,
    payload_byte_cap=65536,
)
```

When a payload exceeds `payload_byte_cap`, the observer emits the
serialized form with the §5.5.5 truncation marker
(`…[truncated, M bytes total]`) verbatim as a raw string instead of
parsing back to native shape. The unparseable JSON IS the
truncation signal in the Langfuse UI.

`disable_provider_payload` also governs a **failed** observation's
`error_message`, on all four provider observations (Generation,
Embedding, Tool, Retriever) and for every failure category. An
exception string is harvested runtime content: a provider 4xx routinely
quotes the request or the flagged prompt, and a structured-output
failure quotes the model's own output. So with payloads at their
default-off, a failed observation carries no exception text.

What remains is enough to triage the failure. `error_type` is a
classification token (an exception class name or vendor code), never
gated, and the error category still rides as the observation's status
message wherever the event carries one. A **tool** failure has no
category, so when the message is withheld its status message is null
rather than falling back to the exception string. The full exception
text is unaffected on the OTel side.

Where the flag does permit the message, it is capped at
`payload_byte_cap` like any other payload value. The cap is applied
directly by this observer rather than inherited: the OTel surface
defines no `error_message` span attribute, so unlike
`generation.input` / `output` the value arrives untruncated and has
been capped by nobody upstream. A tool failure renders the same string
twice, in `metadata.error_message` and as the status message, and both
copies are capped, so a provider that echoes an HTML error page cannot
render in full through either one.

### Prompt linkage

When a Prompt's source backend exposes a Langfuse Prompt entity
reference under `Prompt.observability_entities['langfuse_prompt']`,
the Generation observation links to that entity natively (spec
§8.4.4 case 1). Backends that don't surface a Langfuse reference
(filesystem, in-memory, etc.) leave the Generation with
`metadata.prompt` populated but no entity link (case 2).

### Composition with OTel

The two observers are independent §6 event consumers and can be
attached together. They share the `correlation_id` as the
cross-backend join key: find a slow Generation in Langfuse, search
for its `correlation_id` in OTel logs, see the surrounding
infrastructure activity.

```python
otel_observer = OTelObserver(span_processor=...)
langfuse_observer = LangfuseObserver(client=langfuse_client)
graph.attach_observer(otel_observer)
graph.attach_observer(langfuse_observer)
```

Each observer's `disable_llm_spans` / `disable_provider_payload` flag is
independent; one MAY emit while the other suppresses.
