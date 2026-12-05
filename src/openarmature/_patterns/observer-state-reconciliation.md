# Custom observer: reconciling started → completed pairs

**Problem.** A custom observer needs to thread per-call state
between a node's `started` and `completed` events: measure
duration, capture request/response payloads, attach a custom ID
that downstream uses. The engine doesn't carry a correlation field
across the pair (it doesn't need one for its own logic, since
events arrive serially per spec §6). How does the observer
reconcile which `completed` matches which `started`?

## Approach

The pair identity is the tuple
`(namespace, branch_name_chain, fan_out_index_chain, attempt_index)`.
No two node attempts running at the same time in one invocation
share it. The namespace separates subgraph wrappers from their
parents. The two chains hold the branch name and the fan-out index
at every level from the outermost graph down, so they tell apart
parallel-branches branches and fan-out instances, nested ones
included. `attempt_index` distinguishes retried attempts of the
same node. Carry per-invocation state in
`dict[invocation_id, dict[tuple, value]]`, look up on `completed`,
and sweep the outer entry when the per-invocation sub-dict
empties.

Key on the chains, not on the `branch_name` and `fan_out_index`
fields. Those hold only the innermost values. When a fan-out
instance runs a subgraph with a fan-out of its own, the node in
inner instance 1 of outer instance 0 and the node in inner
instance 1 of outer instance 1 have the same namespace, the same
`fan_out_index` and the same attempt. With the outer instances
running at once, a key built from those fields matches one
instance's `completed` to the other's `started`. Their
`fan_out_index_chain` values differ: `(0, 1)` and `(1, 1)`. The
same goes for `branch_name` when branches and fan-outs nest.

A node `score` inside parallel-branches `branch=fast` and the same
node inside `branch=slow` are two pair identities, and so are the
copies a fan-out runs as instances 3 and 4.

The observer also receives events that are not node events, such
as the invocation's start and completion and every LLM call, and
those have no `phase`. Check for `NodeEvent` first.

## Snippet

```python
import time
from typing import NamedTuple

from openarmature.graph import NodeEvent, ObserverEvent
from openarmature.observability.correlation import current_invocation_id


PairKey = tuple[tuple[str, ...], tuple[str | None, ...], tuple[int | None, ...], int]


class StepTiming(NamedTuple):
    node_name: str
    namespace: tuple[str, ...]
    branch_name_chain: tuple[str | None, ...]
    fan_out_index_chain: tuple[int | None, ...]
    attempt_index: int
    duration_s: float


class StepTimingObserver:
    """Custom observer that records wall-clock duration per node
    attempt. Stitches started -> completed via the per-invocation
    pair-identity dict.
    """

    def __init__(self) -> None:
        # invocation_id -> {pair_key: start_monotonic}
        self._pending: dict[str, dict[PairKey, float]] = {}
        # Final per-call timings, surfaced to whatever consumes them
        # (metrics exporter, log line, in-test assertion).
        self.timings: list[StepTiming] = []

    async def __call__(self, event: ObserverEvent) -> None:
        if not isinstance(event, NodeEvent):
            return
        invocation_id = current_invocation_id()
        if invocation_id is None:
            return

        key: PairKey = (
            event.namespace,
            event.branch_name_chain,
            event.fan_out_index_chain,
            event.attempt_index,
        )

        if event.phase == "started":
            self._pending.setdefault(invocation_id, {})[key] = time.monotonic()
            return

        if event.phase == "completed":
            start = self._pending.get(invocation_id, {}).pop(key, None)
            if start is not None:
                self.timings.append(
                    StepTiming(
                        node_name=event.node_name,
                        namespace=event.namespace,
                        branch_name_chain=event.branch_name_chain,
                        fan_out_index_chain=event.fan_out_index_chain,
                        attempt_index=event.attempt_index,
                        duration_s=time.monotonic() - start,
                    )
                )
            # Sweep when the dict empties for this invocation.
            if not self._pending.get(invocation_id):
                self._pending.pop(invocation_id, None)
```

Attach with `graph.attach_observer(StepTimingObserver())`. Run
the invocation; the observer's `timings` list carries one entry
per node attempt with its duration and identifying tuple.

## When this is the right pattern

- A custom observer needs paired-event state that the spec doesn't
  carry across the pair.
- The pair identity needs to be unique across fan-out instances or
  parallel-branches branches, including nested ones. A key that
  omits the chains, or uses the innermost `branch_name` and
  `fan_out_index` in their place, can collide.
- Long-running services need the dict to drain naturally as
  invocations complete. The "sweep when sub-dict empties" pattern
  prevents the outer dict from growing per-invocation forever.

## When it isn't

- You only need a final-summary signal at invocation completion.
  Subscribe to the invocation `completed` event and read the final
  state directly; no per-call reconciliation needed.
- The `OTelObserver` or `LangfuseObserver` already provides what
  you want. Both stitch `started` / `completed` internally to open
  / close spans; you don't need a custom observer to track timings
  if a span carries the duration already.
- The metric is cross-invocation. A pair-identity dict scoped to a
  single invocation_id won't aggregate; use a global counter or
  push to an external metrics backend instead.

## Cross-references

- [Observability concept page](https://openarmature.ai/concepts/observability/): the
  `NodeEvent` shape, `started` / `completed` lifecycle.
- [Caller-supplied trace identifiers](https://openarmature.ai/patterns/caller-supplied-trace-identifiers/):
  adjacent pattern for tagging the events your observer sees.
- Spec: [graph-engine](https://openarmature.org/capabilities/graph-engine/),
  observer events, what identifies an event's source, and the
  lineage chains that tell nested instances apart.
