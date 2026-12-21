# Spec: realizes graph-engine §6 (started/completed event pair model
# from proposal 0005, v0.6.0). FanOutEventConfig is the fan-out node
# event payload added by proposal 0013 (v0.10.0).

"""Node-boundary observer events.

Each node attempt produces a started/completed event PAIR. The engine
dispatches the started event before invoking the wrapped node function
and the completed event after the reducer merge succeeds (with
``post_state`` populated) or after the node, reducer, or state
validation fails (with ``error`` populated).

Frozen dataclass; observers receive a snapshot, not a live handle.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from openarmature.observability.metadata import AttributeValue

from .cause_chain import CaughtException
from .errors import RuntimeGraphError
from .state import State

# TYPE_CHECKING import — the runtime Usage class lives in the llm
# package, which transitively imports from graph.events (the
# OpenAI provider imports NodeEvent). Using a TYPE_CHECKING import
# plus a string annotation on LlmCompletionEvent.usage avoids the
# circular runtime import while keeping pyright type-safe.
if TYPE_CHECKING:
    from openarmature.llm.messages import ToolCall
    from openarmature.llm.response import Usage
    from openarmature.retrieval.response import EmbeddingUsage, RerankUsage, ScoredDocument

# Sentinel empty metadata mapping for events constructed without a
# live caller-metadata snapshot (test helpers, synthetic events).
# Read-only proxy keeps the default allocation-free.
_EMPTY_METADATA: MappingProxyType[str, AttributeValue] = MappingProxyType({})


# Spec: realizes observability §5.4 fan-out attributes via the
# event-payload mechanism added by proposal 0013 (v0.10.0). Backend
# observers cache ``parent_node_name`` off the fan-out node's
# started event and apply it on every per-instance span they
# synthesize (observability §5.4 mandates
# ``openarmature.fan_out.parent_node_name`` on per-instance spans).
@dataclass(frozen=True)
class FanOutEventConfig:
    """Resolved fan-out configuration carried on a fan-out node's
    own events.

    Fan-out node events carry the resolved configuration so backend
    observers can attribute the fan-out node span (``item_count`` /
    ``concurrency`` / ``error_policy``) and synthesize per-instance
    spans with the right ``parent_node_name``.

    Populated ONLY on ``started`` and ``completed`` events for a
    fan-out node itself (partition by node type, not event category;
    INCLUDES retried attempts of a fan-out node when retry middleware
    wraps it). All other events leave ``NodeEvent.fan_out_config``
    null.

    Field shapes:

    - ``item_count``: non-negative int. The resolved instance count
      (matches ``count_field`` value when configured; matches
      ``len(items_field)`` in items_field mode).
    - ``concurrency``: positive int OR ``None`` (unbounded). Zero or
      negative is rejected at config resolution time as
      ``fan_out_invalid_concurrency``. Backend mappings may translate
      ``None`` to a sentinel at the attribute layer (e.g.,
      ``openarmature.fan_out.concurrency = 0``); that translation is
      observer-internal, not engine-internal.
    - ``error_policy``: one of ``"fail_fast"`` or ``"collect"``.
    - ``parent_node_name``: the fan-out node's name in the parent
      graph. Carried here for caching by backend observers when
      attributing per-instance spans.

    All four fields MUST be present when ``fan_out_config`` is
    populated. Only ``concurrency`` is nullable.
    """

    item_count: int
    concurrency: int | None
    error_policy: str
    parent_node_name: str
    # An OPTIONAL fifth key. graph-engine §6 requires all four whenever the
    # field is populated but does not close the set.
    #
    # It is the only carrier of the declared identity when no inner node event
    # is emitted, which happens when a fan-out's instance middleware issues its
    # call and returns without calling `next_call`. Otherwise the identity
    # reaches an observer only through `subgraph_identities`. `parent_node_name`
    # rides here for the same reason.
    #
    # `None` when the fan-out declares no identity, which stays the empty string
    # on the span.
    subgraph_identity: str | None = None


# Spec: realizes observability §5.7 parallel-branches attributes via
# the event-payload mechanism added by proposal 0044 (v0.36.0).
# Backend observers cache ``parent_node_name`` off the parallel-
# branches node's started event and apply it on every per-branch
# dispatch span they synthesize (observability §5.7 mandates
# ``openarmature.parallel_branches.parent_node_name`` on per-branch
# dispatch spans). Mirrors :class:`FanOutEventConfig`'s shape.
@dataclass(frozen=True)
class ParallelBranchesEventConfig:
    """Resolved parallel-branches configuration carried on a parallel-
    branches node's own events.

    Parallel-branches node events carry the resolved configuration so
    backend observers can attribute the parallel-branches node span
    (``branch_count`` / ``error_policy``) and synthesize per-branch
    dispatch spans with the right ``branch_names`` + ``parent_node_name``.

    Populated ONLY on ``started`` and ``completed`` events for a
    parallel-branches node itself (partition by node type, not event
    category; INCLUDES retried attempts of a parallel-branches node
    when retry middleware wraps it). All other events leave
    ``NodeEvent.parallel_branches_config`` null.

    Field shapes:

    - ``branch_names``: non-empty ordered tuple of strings. The branch
      identifiers in declaration / dispatch order, as configured on
      the parallel-branches node.
    - ``branch_count``: positive int. Equals ``len(branch_names)``.
      Surfaced explicitly so observers don't have to derive it.
    - ``error_policy``: one of ``"fail_fast"`` or ``"collect"``.
    - ``parent_node_name``: the parallel-branches node's name in the
      parent graph. Carried here for caching by backend observers
      when attributing per-branch dispatch spans.

    All four fields MUST be present when ``parallel_branches_config``
    is populated.
    """

    branch_names: tuple[str, ...]
    branch_count: int
    error_policy: str
    parent_node_name: str


# Spec: realizes graph-engine §6 NodeEvent (started/completed pair
# model from proposal 0005, v0.6.0). The ``checkpoint_saved`` phase
# is the Python shape for §10.8 save events (§10.8 SHOULDs an event
# emit but leaves the shape implementation-defined). ``fan_out_config``
# is the observability §5.4 / proposal 0013 (v0.10.0) addition.
@dataclass(frozen=True)
class NodeEvent:
    """A single node-boundary event delivered to observers.

    - ``phase`` is ``"started"`` (dispatched before the node runs) or
      ``"completed"`` (dispatched after the node returns or raises
      and the merge runs/fails). Each node attempt produces exactly
      one of each in that order. The engine ALSO dispatches a
      ``"checkpoint_saved"`` event on the same shape after a
      successful ``Checkpointer.save`` call; observers MUST opt in
      explicitly via ``phases={"checkpoint_saved"}`` to receive these
      (default subscription is ``{"started", "completed"}`` only, so
      legacy observers don't see them).
    - ``node_name`` is the name under which this node was registered
      in its immediate containing graph.
    - ``namespace`` is an ordered sequence of node names from the
      outermost graph down to this node. For a node in the outermost
      graph, ``namespace`` is ``(node_name,)``. For nested subgraphs,
      the chain extends.
    - ``step`` is a monotonically-increasing counter starting at 0,
      scoped to a single outermost invocation. Subgraph-internal nodes
      increment the same counter. The started/completed pair for one
      attempt share the same step.
    - ``pre_state`` is the state the node received, before reducer
      merge. Populated on both phases (identical across the pair).
    - ``post_state`` is the state after the node's partial update
      merged successfully. Populated only on ``completed`` events
      that succeeded.
    - ``error`` is the wrapped runtime error (``NodeException``,
      ``ReducerError``, or ``StateValidationError``) when the node
      failed. Populated only on ``completed`` events that failed.
    - ``parent_states`` carries one state snapshot per containing
      graph, outermost first; for a node in the outermost graph it's
      an empty tuple. Invariant:
      ``len(parent_states) == len(namespace) - 1``.
    - ``attempt_index`` is the 0-based index of this attempt among
      any retries. ``0`` for nodes not wrapped by retry middleware.
    - ``fan_out_index`` is the 0-based index of this fan-out instance
      among its siblings. ``None`` for nodes not inside a fan-out.
    - ``fan_out_config`` carries resolved fan-out configuration on
      events from a fan-out NODE itself. See
      :class:`FanOutEventConfig`. ``None`` on every other event.
    - ``branch_name`` is the non-empty string name of the
      parallel-branches branch this event came from. ``None`` for
      nodes outside any branch. ``branch_name`` and
      ``fan_out_index`` are independent; both MAY be present when a
      branch's subgraph contains a fan-out (or a fan-out instance
      contains a parallel-branches node).
    - ``fan_out_index_chain`` and ``branch_name_chain`` hold the
      fan-out index and the branch name at every level, outermost
      first, one entry per containing graph. An entry is ``None``
      where that level is neither a fan-out instance nor a branch.
      Both are empty for a node in the outermost graph.
      ``fan_out_index`` and ``branch_name`` are the last entries in
      each chain that aren't ``None``.

    ``namespace``, ``branch_name``, ``fan_out_index``,
    ``attempt_index`` and ``phase`` together identify an event's
    source only when no fan-out or branch sits inside another. Two
    outer fan-out instances running at once can each hold a node
    with the same innermost values. Use the two chains in place of
    ``branch_name`` and ``fan_out_index`` to tell those apart.

    Invariants:

    - On ``started`` events, ``post_state`` and ``error`` MUST both
      be ``None``.
    - On ``completed`` events, exactly one of ``post_state`` and
      ``error`` is populated.

    **Synthetic phases.** ``"checkpoint_saved"`` and
    ``"checkpoint_migrated"`` repurpose this dataclass for non-node
    events. Both
    are opt-in via ``phases={...}`` on observer registration;
    default subscriptions are ``{"started", "completed"}`` only, so
    legacy observers never see them. Conventions on synthetic
    events:

    - ``checkpoint_saved``: ``pre_state`` carries the saved
      post-merge state (still a real ``State`` instance for this
      phase), ``post_state`` is ``None``. ``step`` matches the
      saving node's step.
    - ``checkpoint_migrated``: ``step=-1`` (no graph-step
      sequencing; migrations run before any node fires).
      ``node_name="openarmature.checkpoint.migrate"`` and
      ``namespace=("openarmature.checkpoint.migrate",)`` are
      dotted-pseudo identifiers, not real node names. ``pre_state``
      carries a private ``_MigrationSummary`` dataclass with
      ``from_version`` / ``to_version`` / ``chain_length``, NOT a
      ``State`` instance. ``parent_states`` is the empty tuple.

    Because ``pre_state`` is no longer guaranteed to be a ``State``
    on the synthetic phases, its type is declared as ``Any`` and
    observer authors who subscribe to those phases MUST narrow
    per-phase before reading ``pre_state``.
    """

    node_name: str
    namespace: tuple[str, ...]
    step: int
    phase: Literal[
        "started",
        "completed",
        "checkpoint_saved",
        # Synthetic phase per spec §6 cross-ref in proposal 0014:
        # fires once at the start of a versioned resume to carry
        # the migration chain's metadata. ``pre_state`` on this
        # phase carries a ``_MigrationSummary`` (not a ``State``);
        # the field type stays permissive on this dataclass and
        # the OTel observer narrows defensively via ``isinstance``.
        "checkpoint_migrated",
    ]
    pre_state: Any
    post_state: State | None
    error: RuntimeGraphError | None
    parent_states: tuple[State, ...]
    attempt_index: int = 0
    fan_out_index: int | None = None
    fan_out_config: FanOutEventConfig | None = None
    # Per observability §5.7 / proposal 0044 (v0.36.0): resolved
    # parallel-branches configuration carried on the parallel-branches
    # NODE's own events (mirroring ``fan_out_config`` on a fan-out
    # NODE's events). Populated on both ``started`` and ``completed``
    # events for a parallel-branches NODE (including retried
    # attempts); absent on every other event. Carries the §5.7
    # branch_count + error_policy + parent_node_name surface so
    # backend observers can attribute the parallel-branches NODE span
    # and synthesize per-branch dispatch spans without re-reading the
    # graph's static config.
    parallel_branches_config: ParallelBranchesEventConfig | None = None
    # Per pipeline-utilities §11 / graph-engine §6 (proposal 0011):
    # optional non-empty string populated only on events from nodes
    # that execute inside a parallel-branches branch. With
    # ``namespace``, ``fan_out_index``, ``attempt_index`` and
    # ``phase`` it identifies an event source except under nesting,
    # where the chains below disambiguate (graph-engine §6).
    # ``branch_name`` and ``fan_out_index`` are independent; both MAY
    # be present simultaneously when a branch's subgraph contains a
    # fan-out (and vice versa).
    branch_name: str | None = None
    # Per proposal 0045 (v0.37.0): per-depth lineage chains parallel
    # to ``namespace``.  Position ``i`` is the fan_out_index (or
    # branch_name) at the dispatch boundary leading to namespace
    # depth ``i+1`` — or ``None`` when that boundary is a subgraph
    # wrapper (not a fan-out, not a parallel-branches branch).
    # ``fan_out_index`` and ``branch_name`` above carry the
    # INNERMOST values; the chains carry the full lineage so
    # observers can apply the §3.4 lineage-aware boundary rule
    # without re-deriving it from successive events.
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()
    # §5.3: compiled-subgraph identities parallel to the wrapper positions of
    # ``namespace``, so index ``i`` is the identity for the wrapper at
    # ``namespace[i]``, or ``None`` where it tracks none. Always shorter than
    # ``namespace``, whose last element is the current node rather than a
    # wrapper. Observers read by depth and fall back to the empty string.
    subgraph_identities: tuple[str | None, ...] = ()
    # §3.4 + §5.6: a snapshot taken where the event is constructed, in the
    # engine task's Context. An observer MUST read this rather than
    # re-reading the ContextVar: it runs on `deliver_loop`, whose Context was
    # copied at task creation and so never sees a mid-invocation augmentation
    # made by a node body.
    #
    # Rendered as `openarmature.user.<key>` (OTel) / `metadata.<key>`
    # (Langfuse).
    caller_invocation_metadata: Mapping[str, AttributeValue] = field(default_factory=lambda: _EMPTY_METADATA)


# Spec: realizes observability §3.4 + graph-engine §6 augmentation
# event mechanism (proposal 0040). Emitted by
# ``set_invocation_metadata`` when called mid-invocation; carries the
# delta + the augmenting context's lineage identity so observers can
# resolve which of their open observations belong to the augmenting
# context's subtree and apply the entries in place.
@dataclass(frozen=True)
class MetadataAugmentationEvent:
    """A metadata-augmentation event delivered to observers.

    Emitted by :func:`openarmature.observability.metadata.set_invocation_metadata`
    when called mid-invocation. Carries:

    - ``entries``: the delta merged into the per-async-context
      invocation metadata mapping by the call. Read-only view.
    - ``namespace`` / ``attempt_index`` / ``fan_out_index`` /
      ``branch_name``: the four lineage fields that jointly identify
      the augmenting execution context (the calling node's identity
      tuple). When ``set_invocation_metadata`` is called from outside
      a node body, ``namespace`` is the empty tuple, ``attempt_index``
      is ``0``, and both ``fan_out_index`` and ``branch_name`` are
      ``None`` — the invocation-level identity.

    Distinct from :class:`NodeEvent` because there is no node phase,
    no pre/post state, and no error: this event reports a side-channel
    augmentation, not a node-attempt boundary. The event is NOT
    subject to the observer ``phases`` filter (which only governs
    ``NodeEvent`` phases); the delivery worker forwards it to every
    subscribed observer. Observers that handle it iterate their open
    observations whose lineage is an ancestor of (or equal to) the
    augmenting context's lineage and apply the entries as
    ``openarmature.user.<key>`` (OTel) / ``metadata.<key>``
    (Langfuse).
    """

    entries: Mapping[str, AttributeValue]
    namespace: tuple[str, ...]
    attempt_index: int = 0
    fan_out_index: int | None = None
    branch_name: str | None = None
    # Per proposal 0045 (v0.37.0): the augmenter's per-depth lineage
    # chain.  Two parallel tuples indexed by namespace position —
    # position ``i`` is the fan_out_index (or branch_name) at
    # namespace depth ``i+1``, or ``None`` if that depth's dispatch
    # boundary is not a fan-out instance (not a parallel-branches
    # branch).  Required by §3.4's lineage-aware boundary rule so
    # observers can identify the augmenter's call-stack ancestor
    # chain rather than only the innermost dispatch.
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


# Spec: realizes observability §8.4.1 *Trace input/output sourcing*
# (proposal 0043). Emitted by the engine at invocation entry, BEFORE
# any node fires. Carries the initial state observers can use to
# resolve trace.input via the three-lever decision tree (caller hook
# → raw state when disable_state_payload is OFF → privacy-safe
# minimal stub). Distinct from NodeEvent because there is no node
# context — the event is invocation-scoped.
@dataclass(frozen=True)
class InvocationStartedEvent:
    """An invocation-entry event delivered to observers.

    Emitted once per invocation, before any node fires. Observers that
    populate Trace-level input fields (the Langfuse observer, today)
    consume it to resolve ``trace.input`` per the three-lever decision
    tree. Observers without a Trace-level input concept (the OTel
    observer) treat it as a no-op.

    Carries:

    - ``initial_state``: the raw state object the engine constructed
      from ``invoke()``'s arguments (the typed-state instance).
    - ``invocation_id``: the invocation id (caller-supplied or
      framework-generated).
    - ``correlation_id``: the correlation id when present.
    - ``entry_node``: the outermost-graph entry node name.

    The event is NOT subject to the observer ``phases`` filter (which
    only governs ``NodeEvent`` phases); the delivery worker forwards it
    to every subscribed observer.
    """

    initial_state: Any
    invocation_id: str
    correlation_id: str | None
    entry_node: str


# Spec: realizes observability §8.4.1 *Trace input/output sourcing*
# (proposal 0043). Emitted by the engine at invocation exit, on both
# the success path (status="completed") and the failure path
# (status="failed"). Carries the final state observers can use to
# resolve trace.output via the three-lever decision tree, plus the
# closed status enum for the privacy-safe minimal stub.
@dataclass(frozen=True)
class InvocationCompletedEvent:
    """An invocation-exit event delivered to observers.

    Emitted once per invocation, after the last node has fired (and
    after a failure boundary on the failure path). Observers that
    populate Trace-level output fields (the Langfuse observer, today)
    consume it to resolve ``trace.output`` per the three-lever
    decision tree. Observers without a Trace-level output concept (the
    OTel observer) treat it as a no-op.

    Carries:

    - ``final_state``: the state at invocation exit (the engine's
      returned state on the success path; the state at point-of-
      failure on the failure path).
    - ``status``: closed enum ``"completed"`` (END reached) or
      ``"failed"`` (any node, edge, reducer, or boundary validator
      raised before END).
    - ``final_node``: the name of the node whose execution preceded
      the END-reached transition on the success path, or the node
      that raised on the failure path.
    - ``invocation_id`` / ``correlation_id``: the run + correlation ids.

    The event is NOT subject to the observer ``phases`` filter; the
    delivery worker forwards it to every subscribed observer.
    """

    final_state: Any
    status: Literal["completed", "failed"]
    final_node: str
    invocation_id: str
    correlation_id: str | None


# graph-engine §6 + observability §5.5.7. Dispatched on every LLM call that
# returns a structured response, alongside the calling node's NodeEvent pair.
# Failures take the exception path and emit `LlmFailedEvent` instead. Not
# subject to the §6 ``phases`` filter. Field names match the spec table.
#
# The payload-bearing fields (input_messages, output_content, request_extras)
# are populated unconditionally per §5.5.7, with the observer-side privacy gates
# applying at RENDERING, symmetric with the §5.5.1 span attribute path. A custom
# §9 observer therefore owns its own redaction posture. Inline image bytes are
# redacted per §5.5.5 before population, by the provider's
# `serialize_messages`.
@dataclass(frozen=True)
class LlmCompletionEvent:
    """A typed LLM provider call event delivered to observers.

    Carries identity, scoping, and outcome data for an LLM call as
    structured fields. Observer code filters by type discrimination
    (``isinstance(event, LlmCompletionEvent)``) rather than by the
    impl-current sentinel-namespace string match the legacy
    NodeEvent pattern uses.

    The request-side fields describe the request the reported outcome
    came from. Under call-level retry the event reports the call's last
    attempt, so they describe that attempt's request: its messages,
    reask turns included, and its config after any per-attempt override
    is merged.

    Field set:

    - ``invocation_id``: the outer invocation's identifier.
    - ``correlation_id``: cross-backend correlation id when present.
    - ``node_name``: the user-defined node that issued the call.
    - ``namespace``: the calling node's namespace tuple (NOT the
      legacy sentinel namespace).
    - ``attempt_index``: retry-attempt index (0 on first attempt).
    - ``fan_out_index``: fan-out instance index when the calling
      node ran inside a fan-out instance; ``None`` otherwise.
    - ``branch_name``: parallel-branches branch name when the
      calling node ran inside a branch; ``None`` otherwise.
    - ``provider``: provider identifier; matches ``gen_ai.system``.
    - ``model``: the model identifier the call targeted (the
      request-side bound model; distinct from ``response_model``).
    - ``response_id``: provider-returned response id; ``None`` when
      the provider didn't return one.
    - ``response_model``: provider-returned model identifier;
      distinct from ``model`` (the provider may return a more
      specific identifier than the one requested). ``None`` when
      the provider didn't return one.
    - ``usage``: token-accounting record reusing the existing
      ``openarmature.llm.response.Usage`` class. ``None`` when the
      call returned no usage at all.
    - ``latency_ms``: wall-clock latency measured at the adapter
      boundary, in milliseconds. ``None`` when latency was not
      measured.
    - ``finish_reason``: the call's finish reason; ``None`` when
      the call did not complete normally.
    - ``input_messages``: the message list as sent, serialized to the
      plain-dict shape. It includes the schema directive when the
      call took the prompt-augmentation fallback. A call rejected
      before any request was sent carries the caller's list.
      Non-nullable; empty list when the call had no history. Inline
      image bytes are redacted before population (see the comment
      block above for the redaction contract). Thinking and
      redacted-thinking blocks on assistant messages appear here as
      they are, signatures and redacted data included, even when the
      provider strips them from the request.
    - ``output_content``: the text of the response's assistant
      message: its content string, or its text blocks joined when
      the content is a block list, without any thinking. ``None``
      on a tool-call-only response with no text (the
      structured-response and tool-call paths are mutually exclusive
      at the response level), and ``""`` on a response cut short with
      no content.
    - ``output_tool_calls``: the assistant message's output tool
      calls (the ``ToolCall`` records). Populated unconditionally;
      empty list when the response carried no tool calls. The output
      tool calls live here rather than in ``output_content`` (which
      is the response text and is empty on a tool-call-only response).
    - ``request_params``: the GenAI request-parameter set supplied
      for the request. Absence-is-meaningful: only supplied keys
      appear; empty mapping when none supplied. Keys are the
      cross-vendor parameter names without the ``gen_ai.request.``
      prefix (e.g. ``temperature``, ``max_tokens``).
    - ``request_extras``: the request's ``RuntimeConfig`` extras
      pass-through bag in native mapping form (not JSON-encoded).
      Empty mapping when no extras supplied.
    - ``prompt_cache``: the ``RuntimeConfig.prompt_cache`` subfields
      supplied for the request, keyed ``automatic`` and ``ttl``.
      Absence-is-meaningful, as for ``request_params``. A malformed
      subfield is left out. Empty mapping when none supplied.
    - ``cache_breakpoints``: where the request's cache breakpoints
      sit, one entry per marked element: ``"tools[i]"``,
      ``"messages[i]"`` or ``"messages[i].content[j]"``, with message
      indices counted in ``input_messages``. Empty list when nothing
      is marked. A marker the provider sends nothing for is listed
      too. A marker's own ``ttl`` is not recorded.
    - ``structured_output_path``: how the request asked for
      structured output when the call supplied a ``response_schema``.
      ``"native"`` when the schema constrained decoding,
      ``"native_unenforced"`` when it was sent natively in a form that
      does not, ``"tool_coercion"`` when it was sent as a synthetic
      tool's input schema, and ``"prompt_augmentation"`` when the call
      took the schema-directive fallback. ``None`` when no schema was
      supplied or the call was rejected before sending. A request whose
      connection failed still reports its path. It names a path rather than
      carrying request content, so ``disable_provider_payload`` does
      not gate it.
    - ``active_prompt``: 5-field identity snapshot of the active
      ``PromptResult`` at LLM-call time (``name`` / ``version`` /
      ``label`` / ``template_hash`` / ``rendered_hash``).
      ``None`` when the call ran outside any prompt-context
      binding. Typed as ``Any`` because the prompts package
      imports State indirectly; observer-side narrowing reads
      the attribute names directly.
    - ``active_prompt_group``: ``{group_name}`` snapshot when the
      call ran inside a ``PromptGroup`` context; ``None``
      otherwise. Same ``Any`` typing rationale as
      ``active_prompt``.
    - ``call_id``: per-call disambiguator minted by the
      implementation. Always present, freshly minted per
      ``provider.complete()`` call, stable for the call's
      lifetime, unique within the run. Distinct from
      ``response_id``.
    - ``caller_invocation_metadata``: optional snapshot of caller-
      supplied invocation metadata at LLM-call time. OPTIONAL; the
      python OpenAIProvider populates it by default so
      the bundled OTel/Langfuse observers can emit the
      ``openarmature.user.<key>`` span-attribute family without an
      extra opt-in. Pass ``populate_caller_metadata=False`` to suppress
      the snapshot. Future non-OpenAI providers MAY default to
      ``None``.
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    response_id: str | None
    response_model: str | None
    # Usage is a string-typed forward reference per the TYPE_CHECKING
    # import above — keeps the runtime import direction graph → llm
    # off the module-load path while preserving pyright resolution.
    usage: "Usage | None"
    latency_ms: float | None
    finish_reason: str | None
    # Proposal 0057 (spec v0.51.0) additive request-side fields.
    # Non-nullable for input_messages / request_params /
    # request_extras — absence is represented as empty list / empty
    # mapping, not None. output_content stays nullable for tool-
    # call-only assistant messages; a cut-short reply's "" is kept.
    input_messages: list[dict[str, Any]]
    output_content: str | None
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    call_id: str
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0083 (graph-engine §6 / observability §5.5.15): the active
    # prompt's advisory per-prompt token budget at LLM-call time (the
    # Prompt.token_budget snapshot). None when the call ran outside a
    # budgeted prompt-context binding. Typed as Any -- same rationale as
    # active_prompt (the prompts package isn't imported here); the observer
    # reads input_max_tokens / total_max_tokens off it directly and compares
    # them reactively against the reported usage to drive the budget signals.
    token_budget: Any = None
    # Proposal 0076 (spec v0.67.0): the assistant message's output tool
    # calls in typed-event-native form (the ToolCall records, not a
    # pre-serialized shape — they carry no inline-image bytes, so the
    # input_messages redaction-driven pre-serialization doesn't apply).
    # Populated unconditionally by the provider; empty list when the
    # response carried no tool calls. Source for the §5.5.1 gated
    # ``openarmature.llm.output.tool_calls`` serialization + the §5.5.10
    # ungated ``.count`` / ``.names`` / ``.ids`` identity projections.
    # Defaulted (default_factory) so existing kwargs-constructors that
    # predate this field keep working; the provider always populates it.
    output_tool_calls: list["ToolCall"] = field(default_factory=list["ToolCall"])
    # Proposal 0084 (graph-engine §6, spec v0.81.0): per-depth enclosing
    # fan-out / branch lineage chains, parallel to ``namespace`` -- position
    # ``i`` is the fan_out_index (or branch_name) at the dispatch boundary
    # leading to namespace depth ``i+1``, or ``None`` at a non-fan-out /
    # non-branch boundary. Mirror of NodeEvent's chains; observers resolve the
    # lineage-disambiguated span parent from these rather than the innermost
    # scalar (which coincides across concurrent enclosing instances). Empty for
    # a top-level (non-nested) call; the scalars above carry the innermost value.
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()
    # graph-engine §6: the structured-output path of the request this event
    # describes. Defaulted to None, the value for a call without a
    # response_schema, so a custom provider that never takes one need not set it.
    structured_output_path: str | None = None
    # graph-engine §6 + observability §5.5.16. Defaulted, so a custom provider
    # need not set them.
    prompt_cache: Mapping[str, Any] = field(default_factory=dict[str, Any])
    cache_breakpoints: list[str] = field(default_factory=list[str])


# graph-engine §6 + observability §5.5.7. Dispatched whenever `complete()`
# raises a §7 category exception, covering both the adapter-caught provider
# path and the pre-send validation raises that never reach the provider. It
# rides ALONGSIDE the exception; caller-side flow is unchanged.
#
# Mutually exclusive with LlmCompletionEvent for one `complete()` call, never
# both. Fixture 072 locks that down.
#
# Privacy posture as LlmCompletionEvent: payload fields populated
# unconditionally, gates applied at rendering, image bytes redacted per
# §5.5.5.
@dataclass(frozen=True)
class LlmFailedEvent:
    """A typed LLM provider call failure event delivered to observers.

    Carries identity, scoping, and failure-context data for an LLM
    call that raised a llm-provider category exception. Observer
    code filters by type discrimination (``isinstance(event,
    LlmFailedEvent)``) rather than by the impl-current sentinel-
    namespace string match.

    Identity / scoping / request-side field set mirrors
    ``LlmCompletionEvent`` 1:1 — same field semantics, same nullability
    rules. The response-side fields (``output_content``,
    ``finish_reason``, ``usage``, ``response_id``, ``response_model``)
    are populated ONLY for a ``structured_output_invalid`` failure — the
    one category where the provider returned a response (content that
    failed downstream parse or validation), so this event is in effect a
    completion whose final validation gate failed, and ``output_content``
    is the error's ``output_content``, ``""`` for a response cut short
    with no content. They are ``None`` for every other category (no
    response was received). ``output_content``
    is payload-bearing (gated observer-side by ``disable_provider_payload``
    like the success variant); the other four are not gated.
    ``error_message`` carries the failure summary plus the failing-locator
    description for this category, so observers read the diagnostic there
    without a dedicated field. The validated value is not carried, as on
    the completion event.

    Failure-specific fields:

    - ``error_category``: the llm-provider normative error category
      the call raised. One of the 9 canonical strings
      (``provider_authentication``, ``provider_unavailable``,
      ``provider_invalid_model``, ``provider_model_not_loaded``,
      ``provider_rate_limit``, ``provider_invalid_response``,
      ``provider_invalid_request``,
      ``provider_unsupported_content_block``,
      ``structured_output_invalid``). Always present.
    - ``error_type``: OPTIONAL impl-level / vendor-specific error
      type or code. Two acceptable styles:
      vendor error code (e.g. ``"rate_limit_exceeded"``) OR
      upstream exception class name (e.g. ``"RateLimitError"``).
      ``None`` when no impl-side type is available.
    - ``error_message``: human-readable message from the raised
      exception. Always present (empty string when the exception
      carried no message).
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    latency_ms: float | None
    input_messages: list[dict[str, Any]]
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    call_id: str
    error_category: str
    error_message: str
    error_type: str | None = None
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Response-side surface, populated only for structured_output_invalid
    # (the failure is a downstream parse/validation step on an intact wire
    # response). None for every other category. output_content is
    # payload-bearing; the other four are not gated. Mirrors the same fields
    # on LlmCompletionEvent, less output_tool_calls (a structured-output
    # failure never carries tool calls).
    output_content: str | None = None
    finish_reason: str | None = None
    usage: "Usage | None" = None
    response_id: str | None = None
    response_model: str | None = None
    # Proposal 0083 (graph-engine §6 / observability §5.5.15): the active
    # prompt's advisory per-prompt token budget at LLM-call time. None when
    # the call ran outside a budgeted prompt-context binding. Typed as Any --
    # same rationale as active_prompt. On a structured_output_invalid failure
    # (which carries the response-side usage) the budget eval fires as it does
    # on a completion; None-carrying every other category leaves it inert.
    token_budget: Any = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()
    # graph-engine §6: as on LlmCompletionEvent, and None also when the request
    # this event describes was rejected before it was sent.
    structured_output_path: str | None = None
    # graph-engine §6: as on LlmCompletionEvent.
    prompt_cache: Mapping[str, Any] = field(default_factory=dict[str, Any])
    cache_breakpoints: list[str] = field(default_factory=list[str])


# Python-internal per-attempt LLM event. NOT a spec-normative event type
# (unlike LlmCompletionEvent / LlmFailedEvent): it is the observer-side
# vehicle for the observability §5.5 per-attempt span surface under
# llm-provider §7.1 call-level retry. One is dispatched per in-call
# attempt (including the single attempt of a no-retry call); the OTel
# observer renders one openarmature.llm.complete span from each, while
# the terminal LlmCompletionEvent / LlmFailedEvent stay one-per-call
# (payload/latency, Langfuse mapping, the fixture-072 mutual exclusion).
@dataclass(frozen=True)
class LlmRetryAttemptEvent:
    """One LLM-call attempt delivered to observers for per-attempt span
    rendering.

    Carries the full request-side surface plus that attempt's outcome.
    ``error_category`` discriminates the outcome: ``None`` for a
    successful attempt (the response-side fields are populated), a
    category string for a failed attempt (the response-side fields are
    ``None`` — no response was received — with one exception: a
    ``structured_output_invalid`` failure carries the response-side surface,
    since its wire response was intact and failed only downstream
    validation, mirroring :class:`LlmFailedEvent`).

    Field set:

    - ``llm_attempt_index``: the call-level retry-attempt index, ``0``
      for the first attempt and ``0..N-1`` across the N attempts of a
      call-level retry. Distinct from ``attempt_index`` (the node-level
      retry index used for calling-span resolution); the two are
      independent.
    - identity / scoping (``invocation_id`` ... ``call_id``) and
      ``active_prompt`` / ``active_prompt_group`` mirror
      :class:`LlmCompletionEvent`, carried on every attempt.
    - request side (``input_messages`` / ``request_params`` /
      ``request_extras`` / ``prompt_cache`` / ``cache_breakpoints`` /
      ``structured_output_path``): the same fields as on
      :class:`LlmCompletionEvent`, describing the request
      this attempt sent. A retry's messages include the reask turns
      before it, and its config has the per-attempt override merged.
    - response side (``response_id`` / ``response_model`` / ``usage`` /
      ``finish_reason`` / ``output_content`` / ``output_tool_calls``):
      populated on a successful attempt; ``None`` / empty list on a
      failed attempt, except a ``structured_output_invalid`` failure,
      which populates ``output_content`` / ``finish_reason`` / ``usage`` /
      ``response_id`` / ``response_model`` from its intact wire response
      (``output_tool_calls`` stays empty — a structured failure carries no
      tool calls). ``output_tool_calls`` is the source the OTel observer
      renders the output tool-call attributes from (this is the per-attempt
      event that drives the LLM span).
    - failure side (``error_category`` / ``error_message`` /
      ``error_type``): populated on a failed attempt; ``None`` on a
      successful one.
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    call_id: str
    llm_attempt_index: int
    latency_ms: float | None
    input_messages: list[dict[str, Any]]
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    response_id: str | None = None
    response_model: str | None = None
    usage: "Usage | None" = None
    finish_reason: str | None = None
    output_content: str | None = None
    error_category: str | None = None
    error_message: str | None = None
    error_type: str | None = None
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0083 (graph-engine §6 / observability §5.5.15): the active
    # prompt's advisory per-prompt token budget at LLM-call time. None outside
    # a budgeted prompt-context binding. Typed as Any -- same rationale as
    # active_prompt. This per-attempt event is the source of the OTel span's
    # exceeded attribute, compared against event.usage on every attempt
    # carrying usage (success OR a structured_output_invalid failure). The
    # WARNING log and the budget metrics come from the terminal event instead.
    token_budget: Any = None
    # Proposal 0076: the attempt's output tool calls (ToolCall records),
    # mirroring LlmCompletionEvent.output_tool_calls. Populated on a
    # successful attempt; empty list on a failed one (no response). The
    # OTel observer renders the observability §5.5.1 / §5.5.10 output
    # tool-call span attributes from this field (the per-attempt event is
    # the LLM-span source).
    output_tool_calls: list["ToolCall"] = field(default_factory=list["ToolCall"])
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()
    # Proposal 0095 (llm-provider §7.1): the reason a retry attempt fired,
    # "transient" (a retry-eligible §7 failure) or "reask" (a
    # structured_output_invalid re-ask, 0095b). None on attempt 0 (the base
    # attempt is not a retry). The OTel per-attempt span renders it as
    # openarmature.llm.retry_reason (present only on retries); the detailed
    # §5.5 / Langfuse mapping is a tracked follow-on.
    retry_reason: str | None = None
    # The structured-output path of this attempt's request, which the OTel
    # span renders as openarmature.llm.structured_output.path (observability
    # §5.5).
    structured_output_path: str | None = None
    # This attempt's own settings and markers, which the OTel span renders
    # (observability §5.5.16).
    prompt_cache: Mapping[str, Any] = field(default_factory=dict[str, Any])
    cache_breakpoints: list[str] = field(default_factory=list[str])


# Spec: realizes graph-engine §6 + observability §5.5.9 -- the typed
# EmbeddingEvent / EmbeddingFailedEvent pair (proposal 0059,
# retrieval-provider capability). Dispatched on the observer delivery
# queue per EmbeddingProvider.embed() call: the success variant after the
# response is parsed + validated, the failure variant alongside a raised
# §7 category exception (mutually exclusive per call). Scalar
# fan_out_index / branch_name only; the lineage chains arrive uniformly
# across the provider events with proposal 0084 (v0.81.0). input_strings /
# request_extras are payload-bearing, populated unconditionally; observer-
# side privacy gates (OTel disable_provider_payload, Langfuse equivalents)
# apply at rendering, symmetric with LlmCompletionEvent.
@dataclass(frozen=True)
class EmbeddingEvent:
    """A typed embedding provider call event delivered to observers.

    Carries identity, scoping, and outcome data for a successful
    ``EmbeddingProvider.embed()`` call. Observer code filters by type
    discrimination (``isinstance(event, EmbeddingEvent)``).

    The identity / scoping / request-side fields mirror
    ``LlmCompletionEvent``'s convention; the outcome fields are
    embedding-specific:

    - ``input_strings``: the input strings the call was made with;
      non-nullable, populated unconditionally (privacy gating is
      observer-side at rendering).
    - ``input_count``: ``len(input_strings)``; a convenience field.
    - ``dimensions``: the output vector dimensionality from the response;
      ``None`` when the response surfaced no determinate dimensionality.
    - ``response_model`` / ``response_id``: the provider-returned model
      and response identifiers; ``None`` when the provider returned none.
    - ``usage``: the embedding token record; ``None`` when the call
      returned no usage.
    - ``request_params``: the embedding request parameters the caller
      supplied (e.g. ``dimensions``). Absence-is-meaningful: only supplied
      keys appear; an empty mapping when none.
    - ``request_extras``: the runtime-config extras pass-through bag.
    - ``active_prompt`` / ``active_prompt_group``: prompt-context
      snapshots at embed-call time; ``None`` outside a binding.
    - ``call_id``: a per-call disambiguator, always present, freshly
      minted per ``embed()`` call.
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    response_id: str | None
    response_model: str | None
    # EmbeddingUsage is a string-typed forward reference per the
    # TYPE_CHECKING import -- keeps the runtime import direction
    # graph -> retrieval off the module-load path.
    usage: "EmbeddingUsage | None"
    latency_ms: float | None
    input_strings: list[str]
    input_count: int
    dimensions: int | None
    # Spec graph-engine §6 (proposal 0089, v0.84.0): the output embedding
    # vectors (sourced from EmbeddingResponse.vectors at dispatch). Populated
    # unconditionally on the success event -- payload-bearing like
    # input_strings, gated observer-side at the rendering boundary (OTel
    # disable_provider_payload, Langfuse equivalents) per observability
    # §5.5.9. The §8.4.5 embedding.output mapping reads this field, not the
    # response object. No output field on EmbeddingFailedEvent (no response).
    output_vectors: list[list[float]]
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    call_id: str
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


# Spec: the failure sibling of EmbeddingEvent (proposal 0059). Dispatched
# whenever EmbeddingProvider.embed() raises a §7 category exception --
# covers both the provider-caught path and the pre-send validation raise
# (provider_invalid_request on an empty input list). Dispatched ALONGSIDE
# the exception, not in place of it; mutually exclusive with EmbeddingEvent
# on the same call. The response-side fields are absent (no response).
@dataclass(frozen=True)
class EmbeddingFailedEvent:
    """A typed embedding provider call failure event delivered to observers.

    Carries identity, scoping, and failure-context data for an ``embed()``
    call that raised a retrieval-provider category exception. Observer code
    filters by type discrimination
    (``isinstance(event, EmbeddingFailedEvent)``).

    The identity / scoping / request-side field set mirrors
    ``EmbeddingEvent``; the response-side fields are absent. Failure-
    specific fields:

    - ``error_category``: the error category the call raised (one of the
      embedding-applicable provider categories). Always present.
    - ``error_type``: an optional impl-level / vendor-specific type or
      code; ``None`` when unavailable.
    - ``error_message``: a human-readable message; always present (the
      empty string when the exception carried no message).
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    latency_ms: float | None
    input_strings: list[str]
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    call_id: str
    error_category: str
    error_message: str
    error_type: str | None = None
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


# graph-engine §6: the rerank sibling to the Embedding pair. One per
# `rerank()` call, the success variant after the response is parsed and
# validated, the failure variant alongside a raised §7 exception, never both.
# query / documents / request_extras / output_results are payload-bearing and
# populated unconditionally, with the gates applied at rendering.
@dataclass(frozen=True)
class RerankEvent:
    """A typed rerank provider call event delivered to observers.

    Carries identity, scoping, and outcome data for a successful
    ``RerankProvider.rerank()`` call. Observer code filters by type
    discrimination (``isinstance(event, RerankEvent)``).

    The identity / scoping / request-side fields mirror ``EmbeddingEvent``'s
    convention; the outcome fields are rerank-specific:

    - ``query``: the query string the call was made with; non-nullable,
      populated unconditionally (privacy gating is observer-side at
      rendering).
    - ``documents``: the input documents list; non-nullable, populated
      unconditionally. Same privacy posture as ``query``.
    - ``document_count``: ``len(documents)``; a convenience field.
    - ``top_k``: the caller-supplied ``top_k`` value; ``None`` when the
      caller passed ``None``.
    - ``result_count``: ``len(output_results)``; a convenience field.
    - ``output_results``: the scored results the call returned; populated
      unconditionally on the success event (privacy gating is observer-side
      at rendering).
    - ``response_model`` / ``response_id``: the provider-returned model and
      response identifiers; ``None`` when the provider returned none.
    - ``usage``: the rerank usage record; ``None`` when the call returned
      no usage.
    - ``request_params``: the rerank request parameters the caller supplied
      (e.g. ``return_documents``). Absence-is-meaningful: only supplied keys
      appear; an empty mapping when none.
    - ``request_extras``: the runtime-config extras pass-through bag.
    - ``active_prompt`` / ``active_prompt_group``: prompt-context snapshots
      at rerank-call time; ``None`` outside a binding.
    - ``call_id``: a per-call disambiguator, always present, freshly minted
      per ``rerank()`` call.
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    response_id: str | None
    response_model: str | None
    # RerankUsage is a string-typed forward reference per the TYPE_CHECKING
    # import -- keeps the runtime import direction graph -> retrieval off the
    # module-load path.
    usage: "RerankUsage | None"
    latency_ms: float | None
    query: str
    documents: list[str]
    document_count: int
    top_k: int | None
    result_count: int
    # Spec graph-engine §6 (proposal 0089): the output scored results (sourced
    # from RerankResponse.results at dispatch). Populated unconditionally on the
    # success event -- payload-bearing like query / documents, gated observer-
    # side at the rendering boundary. The §8.4.7 rerank output mapping reads
    # this field. No output field on RerankFailedEvent (no response).
    output_results: list["ScoredDocument"]
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    call_id: str
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


# Spec: the failure sibling of RerankEvent (proposal 0060). Dispatched
# whenever RerankProvider.rerank() raises a §7 category exception -- covers
# both the provider-caught path and the pre-send validation raise
# (provider_invalid_request on an empty query / documents list / non-positive
# top_k). Dispatched ALONGSIDE the exception, not in place of it; mutually
# exclusive with RerankEvent on the same call. The response-side fields
# (usage / response_id / response_model / result_count / output_results) are
# absent (no response).
@dataclass(frozen=True)
class RerankFailedEvent:
    """A typed rerank provider call failure event delivered to observers.

    Carries identity, scoping, and failure-context data for a ``rerank()``
    call that raised a retrieval-provider category exception. Observer code
    filters by type discrimination (``isinstance(event, RerankFailedEvent)``).

    The identity / scoping / request-side field set mirrors ``RerankEvent``;
    the response-side fields are absent. Failure-specific fields:

    - ``error_category``: the error category the call raised (one of the
      rerank-applicable provider categories). Always present.
    - ``error_type``: an optional impl-level / vendor-specific type or code;
      ``None`` when unavailable.
    - ``error_message``: a human-readable message; always present (the empty
      string when the exception carried no message).
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    provider: str
    model: str
    latency_ms: float | None
    query: str
    documents: list[str]
    document_count: int
    top_k: int | None
    request_params: Mapping[str, Any]
    request_extras: Mapping[str, Any]
    active_prompt: Any
    active_prompt_group: Any
    call_id: str
    error_category: str
    error_message: str
    error_type: str | None = None
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


# pipeline-utilities §6.3. Emitted by FailureIsolationMiddleware when it catches
# an exception escaping the inner chain and substitutes a degraded update. A
# framework event kind rather than a NodeEvent, so it reuses none of node_name /
# namespace / error, and like the other framework events it is enqueued via
# ``current_dispatch()`` and exempt from the ``phases`` filter.
@dataclass(frozen=True)
class FailureIsolatedEvent:
    """A failure-isolation event delivered to observers.

    Reports that ``FailureIsolationMiddleware`` caught an exception at
    a node and substituted a degraded partial update for the node's
    output. Observer code filters by type discrimination
    (``isinstance(event, FailureIsolatedEvent)``).

    Field set:

    - ``event_name``: the caller-supplied identifier for this catch
      site, from the middleware's configuration.
    - ``namespace`` / ``attempt_index`` / ``fan_out_index`` /
      ``branch_name``: the wrapped node's lineage identity, surfaced
      for correlation with the node's other events.
    - ``pre_state``: the state the wrapped node received.
    - ``post_state``: the degraded partial update the middleware
      returned in place of the node's output.
    - ``caught_exception``: a :class:`CaughtException` record of the
      caught exception (its derived category / message and the full
      cause ``chain``).
    """

    event_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    pre_state: Any
    post_state: Mapping[str, Any]
    caught_exception: CaughtException
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage chains
    # parallel to ``namespace`` (see LlmCompletionEvent). The marker's
    # calling-node span/observation is already closed by delivery time (its
    # completed event precedes this one on the serial queue), so both observers
    # take the §5.5 orphan fallback and parent the marker under the nearest
    # enclosing wrapper on this lineage (the fan-out instance / branch / subgraph
    # span, else the invocation span / Trace). The chains disambiguate that
    # enclosing wrapper across concurrent sibling instances.
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()
    # OPTIONAL, the same shape graph-engine §6 already defines for the provider
    # events (an absent-by-default snapshot of the caller-supplied invocation
    # metadata). Added here because this event can SYNTHESIZE a dispatch span:
    # when a wrapper sets metadata and then raises without issuing a provider
    # call first, this is the only event that can open the span, and without the
    # field the span carried no `openarmature.user.*` at all with nothing able to
    # repair it. Reading the metadata live in the observer instead is unsound --
    # it is per-async-context per observability §3.4, and observers resolve on
    # the serial delivery queue rather than in the engine task.
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None


# Spec: realizes graph-engine §6 tool-execution observer events
# (proposal 0063, spec v0.69.0), the success+failure pair the
# tool-call instrumentation scope (``with_tool_call``) dispatches around
# a caller's tool execution. OA observes the execution; it does NOT run,
# select, loop, or feed back tools (llm-provider §1). Mirrors the
# 0049/0058 LLM completion/failure pairing and the §6 dispatch treatment
# (no ``phase`` discriminator, not subject to the ``phases`` filter;
# observers filter by type discrimination). ``arguments`` / ``result``
# are payload-bearing: populated unconditionally here, observer-side
# gating applies at rendering per observability §5.5.4
# (``disable_provider_payload``).
@dataclass(frozen=True)
class ToolCallEvent:
    """A successful tool execution delivered to observers.

    Dispatched by the tool-call instrumentation scope when a caller's
    tool execution returns a result. Observer code filters by type
    discrimination (``isinstance(event, ToolCallEvent)``).

    Field set:

    - ``invocation_id`` / ``correlation_id`` / ``node_name`` /
      ``namespace`` / ``attempt_index`` / ``fan_out_index`` /
      ``branch_name``: the scope-entry identity of the node that ran
      the tool (captured when the scope was entered).
    - ``call_id``: per-execution disambiguator minted when the scope is
      entered. Always present; distinct from ``tool_call_id`` (this is
      OA's own correlation token for the execution).
    - ``tool_name``: the name of the tool / function executed.
    - ``tool_call_id``: the ``ToolCall.id`` of the
      ``LlmCompletionEvent.output_tool_calls`` entry this execution
      satisfies (the linkage back to the requesting LLM call); ``None``
      when the instrumented function did not originate from an LLM tool
      request.
    - ``arguments``: the arguments the tool was invoked with; ``None``
      when the tool takes no arguments. Payload-bearing.
    - ``result``: the tool's return value as the tool produced it
      (pre-serialization, language-idiomatic; opaque to OA).
      Payload-bearing.
    - ``latency_ms``: wall-clock latency measured at the scope boundary,
      in milliseconds; ``None`` when not measured.
    - ``caller_invocation_metadata``: optional snapshot of caller-
      supplied invocation metadata, same opt-in semantics as on
      :class:`LlmCompletionEvent`.
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    call_id: str
    tool_name: str
    tool_call_id: str | None
    arguments: Mapping[str, Any] | None
    result: Any
    latency_ms: float | None
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


# Spec: the failure variant (proposal 0063). Mirrors ToolCallEvent's
# identity / scoping / request-side fields with ``result`` absent and
# two failure fields. DELIBERATELY carries NO ``error_category``: tool
# execution is arbitrary user / third-party code with no closed
# llm-provider §7 failure taxonomy (the departure from LlmFailedEvent /
# EmbeddingFailedEvent). Mutually exclusive with ToolCallEvent per
# execution; dispatched ALONGSIDE the re-raised exception, not in place
# of it.
@dataclass(frozen=True)
class ToolCallFailedEvent:
    """A failed tool execution delivered to observers.

    Dispatched by the tool-call instrumentation scope when a caller's
    tool execution raises (the exception then re-raises out of the
    scope; the event is dispatched alongside it, not in place of it).
    Observer code filters by type discrimination.

    Field set: the identity / scoping / request-side fields of
    :class:`ToolCallEvent` (``tool_name`` / ``tool_call_id`` /
    ``arguments`` / ``latency_ms`` / ``call_id``), the success-only
    ``result`` absent, plus:

    - ``error_type``: the exception class name (e.g. ``"TimeoutError"``)
      or a tool-defined error code; ``None`` when no type is available.
    - ``error_message``: the message from the raised exception; always
      present (empty string when the exception carried no message).

    There is no ``error_category`` (the deliberate departure from the
    provider failure events).
    """

    invocation_id: str
    correlation_id: str | None
    node_name: str
    namespace: tuple[str, ...]
    attempt_index: int
    fan_out_index: int | None
    branch_name: str | None
    call_id: str
    tool_name: str
    tool_call_id: str | None
    arguments: Mapping[str, Any] | None
    latency_ms: float | None
    error_type: str | None
    error_message: str
    caller_invocation_metadata: Mapping[str, AttributeValue] | None = None
    # Proposal 0084 (spec v0.81.0): enclosing fan-out / branch lineage
    # chains parallel to ``namespace`` (see LlmCompletionEvent).
    fan_out_index_chain: tuple[int | None, ...] = ()
    branch_name_chain: tuple[str | None, ...] = ()


__all__ = [
    "EmbeddingEvent",
    "EmbeddingFailedEvent",
    "FailureIsolatedEvent",
    "FanOutEventConfig",
    "InvocationCompletedEvent",
    "InvocationStartedEvent",
    "LlmCompletionEvent",
    "LlmFailedEvent",
    "LlmRetryAttemptEvent",
    "MetadataAugmentationEvent",
    "NodeEvent",
    "ParallelBranchesEventConfig",
    "RerankEvent",
    "RerankFailedEvent",
    "ToolCallEvent",
    "ToolCallFailedEvent",
]
