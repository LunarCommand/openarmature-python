"""Run every spec retrieval-provider conformance fixture against the reference providers.

The fixtures (``spec/retrieval-provider/conformance/``) describe an
``EmbeddingProvider`` / ``RerankProvider``'s behavior as mock responses +
expected ``embed()`` / ``rerank()`` outcomes. Each fixture wraps the call in a
single-node graph, but that node is just one provider call, so the harness
extracts the ``calls_embed`` / ``calls_rerank`` directive + ``mock_embedding``
/ ``mock_rerank`` and drives the real :class:`OpenAIEmbeddingProvider` /
:class:`CohereRerankProvider` through ``httpx.MockTransport`` directly,
mirroring ``test_llm_provider`` (no graph engine; the observed-event fixtures
cover the observer path).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from openarmature.llm import LlmProviderError
from openarmature.observability.correlation import (
    _reset_active_dispatch,
    _reset_namespace_prefix,
    _set_active_dispatch,
    _set_namespace_prefix,
)
from openarmature.retrieval import (
    CohereEmbeddingProvider,
    CohereRerankProvider,
    EmbeddingRuntimeConfig,
    EmbeddingUsage,
    JinaEmbeddingProvider,
    JinaRerankProvider,
    OpenAIEmbeddingProvider,
    RerankRuntimeConfig,
    TeiEmbeddingProvider,
    TeiRerankProvider,
)

from ._deferral import skip_if_deferred
from .harness import as_record_mapping, match_wire_body, read_trace
from .harness.mock_messages import FixtureSchemaInvalid
from .harness.wire import (
    EXACT_EVENT_FIELDS,
    check_wire_includes_body,
    match_wire_includes,
    matches,
)

# The wire endpoint each mapping posts to, keyed by the fixture's ``mapping``
# directive (None => the harness-internal default). The wire-capture assertion
# checks the captured request path against this.
_EMBED_PATHS: dict[str | None, str] = {
    None: "/v1/embeddings",
    "openai": "/v1/embeddings",
    "tei": "/embed",
    "jina": "/v1/embeddings",
    "cohere": "/v2/embed",
}
_RERANK_PATHS: dict[str | None, str] = {
    None: "/v2/rerank",
    "cohere": "/v2/rerank",
    "tei": "/rerank",
    "jina": "/v1/rerank",
}

CONFORMANCE_DIR = (
    Path(__file__).resolve().parents[2] / "openarmature-spec" / "spec" / "retrieval-provider" / "conformance"
)

# Default bound model when a fixture's calls_embed omits one; matches the
# fixtures' mock-body model.
_DEFAULT_MODEL = "text-embedding-test"

# Default bound rerank model when a fixture's calls_rerank omits one; matches
# the rerank fixtures' mock-body model.
_DEFAULT_RERANK_MODEL = "rerank-test"

# The rerank protocol fixtures (006-012) run against the reference
# CohereRerankProvider (proposal 0060) as of v0.16.0.
#
# The v0.84.0 pin bump also introduced the retrieval-provider WIRE-MAPPING
# fixtures (013-027) for proposals 0077 (TEI) / 0078 (Jina) / 0079
# (OpenAI-compatible). The TEI batch (013-017), the Jina batch (018-022), and
# the OpenAI-compatible batch (023-027) now ship: this runner captures the
# outbound httpx.Request bodies + headers through the MockTransport and asserts
# them against expected_wire_request / expected_wire_headers (proposals 0077 /
# 0078 / 0079).
#
# The v0.88.0 pin pulls in the Cohere wire mappings + the general embed
# batch-chunking rule: 028-031 (0090 Cohere rerank), 032-037 (0091 Cohere
# embed), 038 (0092 TEI /embed over-cap chunk-and-stitch). 028-031 ship with
# 0090 and 032-037 with 0091 (CohereEmbeddingProvider against POST /v2/embed,
# driven through the general wire-capture harness). 038 ships with 0092:
# TeiEmbeddingProvider.embed() chunk-and-stitches by its construction chunk_size
# via the shared chunk_and_stitch_embed helper (also adopted by Cohere /v2/embed),
# so no retrieval fixtures remained deferred at that pin. The v0.107.0 pin bump
# re-deferred 042 / 043 / 052; 042 (contains_event record match) and 043
# (chunk_size directive) are now wired, leaving only 052 (the same-name declared
# collision, held for the batched spec review).
_DEFERRED_FIXTURES: dict[str, str] = {
    # v0.17.0 spec-pin bump (v0.88.0 -> v0.107.0). Behavior for each of
    # these shipped + is unit-tested ahead of the pin; the conformance
    # fixture wiring rides the v0.17.0 fixture-wiring PR.
}


def _fixture_paths() -> list[Path]:
    return sorted(CONFORMANCE_DIR.glob("[0-9][0-9][0-9]-*.yaml"))


def _fixture_id(path: Path) -> str:
    return path.stem


def _load(path: Path) -> dict[str, Any]:
    return read_trace.load(path)


def _build_handler(
    responses: list[Mapping[str, Any]],
) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    """MockTransport handing back the configured responses in arrival order."""
    captured: list[httpx.Request] = []
    iterator = iter(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        try:
            spec = next(iterator)
        except StopIteration as exc:
            raise AssertionError(f"mock provider exhausted at request {len(captured)}") from exc
        status = int(spec.get("status", 200))
        body = spec.get("body")
        if body is None:
            return httpx.Response(status)
        return httpx.Response(status, content=json.dumps(body).encode("utf-8"))

    return httpx.MockTransport(handler), captured


def _build_provider(
    responses: list[Mapping[str, Any]],
    *,
    model: str,
    mapping: str | None,
    spec: Mapping[str, Any],
) -> tuple[Any, list[httpx.Request]]:
    """Build the embedding provider selected by the fixture ``mapping``.

    ``mapping: tei`` builds a TeiEmbeddingProvider from the suite-level
    ``tei_embedding_provider`` block; ``mapping: jina`` builds a
    JinaEmbeddingProvider from ``jina_embedding_provider`` (api_key from the
    block, sent as Authorization: Bearer); ``mapping: cohere`` builds a
    CohereEmbeddingProvider from ``cohere_embedding_provider`` (base_url / model
    / api_key with defaults). ``mapping: openai`` builds an
    OpenAIEmbeddingProvider from the ``openai_embedding_provider`` block
    (base_url / model / api_key + optional query_prefix / document_prefix);
    any other value (or absent) builds the default OpenAIEmbeddingProvider.
    All drive the same MockTransport.
    """
    transport, captured = _build_handler(responses)
    if mapping == "tei":
        block = cast("Mapping[str, Any]", spec["tei_embedding_provider"])
        provider: Any = TeiEmbeddingProvider(
            base_url=cast("str", block["base_url"]),
            model=cast("str", block.get("model", model)),
            api_key="test-key",
            transport=transport,
            chunk_size=cast("int", block.get("chunk_size", 32)),
            input_type_prompt_map=cast("Mapping[str, str] | None", block.get("input_type_prompt_map")),
            query_prefix=cast("str | None", block.get("query_prefix")),
            document_prefix=cast("str | None", block.get("document_prefix")),
        )
    elif mapping == "jina":
        block = cast("Mapping[str, Any]", spec["jina_embedding_provider"])
        provider = JinaEmbeddingProvider(
            base_url=cast("str", block["base_url"]),
            model=cast("str", block.get("model", model)),
            api_key=cast("str", block["api_key"]),
            transport=transport,
        )
    elif mapping == "cohere":
        # The §8.4 embed wire-mapping fixtures (032-037) declare the bound
        # provider in cohere_embedding_provider: base_url / model / api_key
        # (sent as Authorization: Bearer). base_url / api_key are read with
        # defaults -- §8.4 makes base_url optional (the provider defaults to the
        # Cohere origin) and api_key optional (no auth header) -- so a block that
        # omits either binds the default rather than raising KeyError (the §8.4
        # cohere_rerank_provider pattern).
        block = cast("Mapping[str, Any]", spec["cohere_embedding_provider"])
        provider = CohereEmbeddingProvider(
            base_url=cast("str", block.get("base_url", "https://api.cohere.com")),
            model=cast("str", block.get("model", model)),
            api_key=cast("str | None", block.get("api_key")),
            transport=transport,
        )
    else:
        block = cast("Mapping[str, Any] | None", spec.get("openai_embedding_provider"))
        if block is not None:
            # The §8.3 wire-mapping fixtures (023-027) declare the bound
            # provider in openai_embedding_provider: base_url / model / api_key
            # (sent as Authorization: Bearer) + the optional client-side
            # query_prefix / document_prefix (027's asymmetric-endpoint case).
            # base_url / api_key are read with defaults -- §8.3 makes base_url
            # optional (the provider defaults to the OpenAI origin) and api_key
            # optional (no auth header), so a block that omits either binds the
            # default rather than raising KeyError.
            provider = OpenAIEmbeddingProvider(
                base_url=cast("str", block.get("base_url", "https://api.openai.com")),
                model=cast("str", block.get("model", model)),
                api_key=cast("str | None", block.get("api_key")),
                transport=transport,
                query_prefix=cast("str | None", block.get("query_prefix")),
                document_prefix=cast("str | None", block.get("document_prefix")),
                # §5.14 test-only cap override; absent -> the fixed vendor 2048.
                chunk_size=cast("int | None", block.get("chunk_size")),
            )
        else:
            # The pre-0079 protocol fixtures (001-012, mapping absent) carry no
            # provider block; the default construction serves them.
            provider = OpenAIEmbeddingProvider(
                base_url="http://mock-embed.test",
                model=model,
                api_key="test-key",
                transport=transport,
            )
    return provider, captured


def _build_config(config_block: Mapping[str, Any] | None) -> EmbeddingRuntimeConfig | None:
    if not config_block:
        return None
    # `config.extras` maps onto the config's own extras container (0122).
    return EmbeddingRuntimeConfig(**config_block)


def _build_rerank_provider(
    responses: list[Mapping[str, Any]],
    *,
    model: str,
    mapping: str | None,
    spec: Mapping[str, Any],
) -> tuple[Any, list[httpx.Request]]:
    """Build the rerank provider selected by the fixture ``mapping``.

    ``mapping: tei`` builds a TeiRerankProvider from the suite-level
    ``tei_rerank_provider`` block; ``mapping: jina`` builds a JinaRerankProvider
    from ``jina_rerank_provider`` (api_key from the block, sent as
    Authorization: Bearer); any other value (or absent) builds a
    CohereRerankProvider, from the ``cohere_rerank_provider`` block
    (base_url / model / api_key) when the fixture declares one, else the
    default construction. All drive the same MockTransport.
    """
    transport, captured = _build_handler(responses)
    if mapping == "tei":
        block = cast("Mapping[str, Any]", spec["tei_rerank_provider"])
        provider: Any = TeiRerankProvider(
            base_url=cast("str", block["base_url"]),
            model=cast("str", block.get("model", model)),
            api_key="test-key",
            transport=transport,
            chunk_size=cast("int", block.get("chunk_size", 32)),
        )
    elif mapping == "jina":
        block = cast("Mapping[str, Any]", spec["jina_rerank_provider"])
        provider = JinaRerankProvider(
            base_url=cast("str", block["base_url"]),
            model=cast("str", block.get("model", model)),
            api_key=cast("str", block["api_key"]),
            transport=transport,
        )
    else:
        block = cast("Mapping[str, Any] | None", spec.get("cohere_rerank_provider"))
        if block is not None:
            # The §8.4 wire-mapping fixtures (028-031) declare the bound provider
            # in cohere_rerank_provider: base_url / model / api_key (sent as
            # Authorization: Bearer). base_url / api_key are read with defaults --
            # §8.4 makes base_url optional (the provider defaults to the Cohere
            # origin) and api_key optional (no auth header) -- so a block that
            # omits either binds the default rather than raising KeyError.
            provider = CohereRerankProvider(
                base_url=cast("str", block.get("base_url", "https://api.cohere.com")),
                model=cast("str", block.get("model", model)),
                api_key=cast("str | None", block.get("api_key")),
                transport=transport,
            )
        else:
            # The 0060 protocol fixtures (006-012, mapping absent) carry no
            # provider block; the default construction serves them.
            provider = CohereRerankProvider(
                base_url="http://mock-rerank.test",
                model=model,
                api_key="test-key",
                transport=transport,
            )
    return provider, captured


def _build_rerank_config(config_block: Mapping[str, Any] | None) -> RerankRuntimeConfig | None:
    if not config_block:
        return None
    # `config.extras` maps onto the config's own extras container (0122).
    return RerankRuntimeConfig(**config_block)


def _assert_embedding_response(
    response: Any,
    expected: Mapping[str, Any],
) -> None:
    """Assert the response against the expected.final_state.embedding_response
    block. The block uses assertion keys (vectors_length / dimensions / ...)
    and/or a literal ``vectors`` list."""
    for key, val in expected.items():
        if key == "vectors":
            assert response.vectors == [[float(x) for x in v] for v in val], (
                f"vectors mismatch: {response.vectors} != {val}"
            )
        elif key == "vectors_length":
            assert len(response.vectors) == val
        elif key == "dimensions":
            assert response.dimensions == val
        elif key == "inner_vector_lengths_all_equal":
            assert all(len(v) == val for v in response.vectors)
        elif key == "model":
            assert response.model == val
        elif key == "response_id":
            assert response.response_id == val
        elif key == "usage":
            # usage is nullable (proposal 0093): a fixture asserting ``usage:
            # null`` (e.g. TEI /embed) expects response.usage is None; otherwise
            # the record's input_tokens is checked.
            if val is None:
                assert response.usage is None
            else:
                assert response.usage is not None, "expected a usage record, got None"
                assert response.usage.input_tokens == cast("Mapping[str, Any]", val)["input_tokens"]
        # Unknown keys are skipped (tolerant, matching the llm-provider
        # harness): a new spec assertion key is a no-op here until wired,
        # rather than breaking the whole parametrized suite.


def _check_success_invariants(
    response: Any,
    input_strings: list[str],
    invariants: Mapping[str, Any],
) -> None:
    for key, val in invariants.items():
        if not val:
            continue
        if key == "vectors_length_matches_input_length":
            assert len(response.vectors) == len(input_strings)
        elif key == "all_vectors_same_dimensionality":
            assert len({len(v) for v in response.vectors}) <= 1
        elif key == "dimensions_field_matches_inner_vector_length":
            assert not response.vectors or response.dimensions == len(response.vectors[0])
        elif key.startswith("vector_at_index_"):
            # Order assertions; covered by the literal final_state.vectors check.
            continue
        # Unknown invariants are skipped (tolerant); the structural invariants
        # above plus the baseline count assertion cover the core contract.


def _assert_rerank_response(
    response: Any,
    expected: Mapping[str, Any],
) -> None:
    """Assert the rerank response against the expected.final_state.<stored>
    block: the sorted results (index / relevance_score / document), model,
    response_id, and usage (search_units / input_tokens, null-aware)."""
    for key, val in expected.items():
        if key == "results":
            results = cast("list[Mapping[str, Any]]", val)
            assert len(response.results) == len(results), (
                f"result count mismatch: {len(response.results)} != {len(results)}"
            )
            for got, want in zip(response.results, results, strict=True):
                assert got.index == want["index"], f"index mismatch: {got.index} != {want['index']}"
                assert got.relevance_score == want["relevance_score"], (
                    f"relevance_score mismatch: {got.relevance_score} != {want['relevance_score']}"
                )
                # ``document`` is only asserted when the expected entry carries
                # the key (null included -- the omitted-echo case asserts None).
                if "document" in want:
                    assert got.document == want["document"], (
                        f"document mismatch: {got.document!r} != {want['document']!r}"
                    )
        elif key == "model":
            assert response.model == val
        elif key == "response_id":
            assert response.response_id == val
        elif key == "usage":
            if val is None:
                assert response.usage is None
            else:
                usage = cast("Mapping[str, Any]", val)
                assert response.usage is not None, "expected a usage record, got None"
                if "search_units" in usage:
                    assert response.usage.search_units == usage["search_units"]
                if "input_tokens" in usage:
                    assert response.usage.input_tokens == usage["input_tokens"]
        # Unknown keys are skipped (tolerant), matching the embedding harness.


def _check_rerank_success_invariants(
    response: Any,
    documents: list[str],
    invariants: Mapping[str, Any],
) -> None:
    for key, val in invariants.items():
        if not val:
            continue
        if key == "results_sorted_by_relevance_descending":
            scores = [r.relevance_score for r in response.results]
            assert scores == sorted(scores, reverse=True), f"results not sorted descending: {scores}"
        elif key == "each_index_valid_into_input_documents":
            assert all(0 <= r.index < len(documents) for r in response.results)
        elif key == "result_count_at_most_document_count":
            assert len(response.results) <= len(documents)
        # Unknown invariants are skipped (tolerant); the structural invariants
        # above cover the core §6 contract.


# -- wire-capture assertion (general; reused by 0078 / 0079 / 0090 / 0091) -----


def _assert_one_wire_request(
    request: httpx.Request,
    want: Mapping[str, Any] | None,
    absent_keys: list[str],
    expected_path: str,
    expected_headers: Mapping[str, str] | None = None,
    expected_base_url: str | None = None,
    expected_url: str | None = None,
) -> None:
    """Assert a single captured request's route, headers and absent keys, and,
    when ``want`` is supplied, its exact body.

    Checks the method (POST) and the URL path. With ``want``, each listed key's
    value must match and the wire body may carry no key beyond those listed.
    When ``expected_headers`` is supplied (the hosted-vendor mappings'
    expected_wire_headers), each named request header must be present with the
    given value (subset match; httpx header names are case-insensitive). When
    ``expected_base_url`` is supplied (the provider's bound base_url), the
    request's origin (scheme + host + port) must match it -- this is what makes
    the base_url-override fixtures actually verify routing, since MockTransport
    intercepts every host and the path alone would pass a hardcoded-origin
    regression.

    ``expected_url`` (``expected_wire_url``) is the fully-resolved route the
    fixture itself declares. The path and origin checks above compare against
    harness-side values -- ``_EMBED_PATHS[mapping]`` and the provider's own bound
    ``base_url`` -- so neither reads what the fixture claims. Asserting the
    resolved URL is what holds the mapping to the fixture's statement of it.
    """
    assert request.method == "POST", f"expected POST, got {request.method}"
    assert request.url.path == expected_path, f"wire path {request.url.path!r} != {expected_path!r}"
    if expected_url is not None:
        assert str(request.url) == expected_url, (
            f"wire request went to {str(request.url)!r}, expected_wire_url declares {expected_url!r}"
        )
    if expected_base_url is not None:
        want_origin = httpx.URL(expected_base_url)
        got_origin = (request.url.scheme, request.url.host, request.url.port)
        assert got_origin == (want_origin.scheme, want_origin.host, want_origin.port), (
            f"wire request routed to {request.url!r}, expected origin {expected_base_url!r}"
        )
    body = cast("dict[str, Any]", json.loads(request.content))
    for key in absent_keys:
        assert key not in body, f"wire body must not carry key {key!r} (absent from expected)"
    if want is not None:
        match_wire_body(body, want)
    # expected_wire_headers (§8.2's hosted-vendor auth surface): a subset match
    # against the captured request headers, locking e.g. Authorization: Bearer
    # <api_key> without asserting the exact header set (content-type etc. remain).
    if expected_headers:
        for name, header_val in expected_headers.items():
            got = request.headers.get(name)
            assert got == header_val, f"wire header {name!r} = {got!r} != {header_val!r}"


def _assert_wire_requests(
    captured: list[httpx.Request],
    case: Mapping[str, Any],
    expected_path: str,
    expected_base_url: str | None = None,
) -> None:
    """Assert the captured requests against the case's wire assertions.

    ``expected_wire_request`` takes two forms: a single dict (one request) and
    a list of dicts (one per chunk, in chunk order).
    ``expected_wire_request_includes`` matches one request's body by the keys
    it names. The count, the absent keys, the headers and the URL apply with or
    without a body form. ``expected_base_url`` (the provider's bound base_url)
    is asserted as the request origin so the base_url-override fixtures verify
    routing.
    """
    expected = case.get("expected_wire_request")
    includes = cast("Mapping[str, Any] | None", case.get("expected_wire_request_includes"))
    count = cast("int | None", case.get("expected_wire_request_count"))
    absent_keys = cast("list[str]", case.get("expected_wire_request_absent_keys") or [])
    headers = cast("Mapping[str, str] | None", case.get("expected_wire_headers"))
    # Every request a case captures goes to the same route, so one declared URL
    # applies to each of them rather than pairing with a body by position.
    wire_url = cast("str | None", case.get("expected_wire_url"))
    if expected is None and includes is None and count is None and not absent_keys:
        return
    if expected is not None and includes is not None:
        raise FixtureSchemaInvalid("expected_wire_request and expected_wire_request_includes at one position")
    if count is not None:
        assert len(captured) == count, f"expected {count} requests, captured {len(captured)}"
    if isinstance(expected, list):
        bodies: list[Mapping[str, Any] | None] = list(cast("list[Mapping[str, Any]]", expected))
        assert len(captured) == len(bodies), (
            f"captured {len(captured)} requests, expected_wire_request lists {len(bodies)}"
        )
    elif expected is not None or includes is not None:
        assert len(captured) == 1, f"single-body form expects exactly one request, captured {len(captured)}"
        bodies = [cast("Mapping[str, Any] | None", expected)]
    else:
        bodies = [None] * len(captured)
    for request, want in zip(captured, bodies, strict=True):
        _assert_one_wire_request(
            request, want, absent_keys, expected_path, headers, expected_base_url, wire_url
        )
    if includes is not None:
        check_wire_includes_body(includes)
        match_wire_includes(json.loads(captured[0].content), includes)


# -- typed-observer assertion (contains_event on the dispatched typed events) --


def _install_typed_collector(case: Mapping[str, Any]) -> tuple[list[Any], Callable[[], None]]:
    """Install a dispatch collector when the case declares typed_observers.

    Returns ``(events, cleanup)``; ``cleanup`` is a no-op when no collector was
    installed. The harness drives the provider directly (no engine), so the
    calling-node identity ContextVar is also set to the entry node name so the
    dispatched event carries the fixture's node_name (contains_event asserts
    it). The caller invokes ``cleanup`` in a finally.
    """
    if not case.get("typed_observers"):
        return [], lambda: None
    for observer in cast("list[Mapping[str, Any]]", case["typed_observers"]):
        kind = observer.get("kind", "typed_event_collector")
        assert kind == "typed_event_collector", f"unsupported typed_observers kind {kind!r}"
    events: list[Any] = []
    dispatch_token = _set_active_dispatch(events.append)
    entry = cast("str", case["entry"])
    namespace_token = _set_namespace_prefix((entry,))

    def _cleanup() -> None:
        _reset_namespace_prefix(namespace_token)
        _reset_active_dispatch(dispatch_token)

    return events, _cleanup


def _contains_field_matches(actual: Any, expected: Any) -> bool:
    # A Mapping-valued expectation (e.g. usage: {input_tokens: 500}) is a subset
    # match against a record-valued field (EmbeddingUsage): coerce the field to a
    # dict and require each named key to be PRESENT with an equal value, ignoring
    # keys the fixture omits. Requiring presence keeps a named key expected as
    # null from matching a record that simply lacks the field. Scalars and null
    # use plain equality (so usage: null matches a null record).
    if isinstance(expected, Mapping):
        actual_map = as_record_mapping(actual)
        if actual_map is None:
            return False
        return all(
            k in actual_map and actual_map[k] == v for k, v in cast("Mapping[str, Any]", expected).items()
        )
    return bool(actual == expected)


def _event_field_matches(event: Any, key: str, expected: Any) -> bool:
    actual = getattr(event, key, None)
    if key in EXACT_EVENT_FIELDS:
        return matches(match_wire_body, actual, expected)
    return _contains_field_matches(actual, expected)


def _assert_contains_event(events: list[Any], expected: Mapping[str, Any]) -> None:
    """Assert each observer's contains_event against the collected events.

    ``contains_event`` names an event_type and a fields mapping; a collected
    event of that type must match every listed field. A scalar / null field uses
    equality; a mapping-valued field is a subset match against the event's record
    field (e.g. ``usage: {input_tokens: 500}`` vs an ``EmbeddingUsage``), except
    the fields in ``EXACT_EVENT_FIELDS``, which compare as whole values.
    """
    observers = cast("Mapping[str, Any]", expected.get("observers") or {})
    for obs_name, obs_expect in observers.items():
        obs = cast("Mapping[str, Any]", obs_expect)
        contains = cast("Mapping[str, Any] | None", obs.get("contains_event"))
        if contains is None:
            continue
        event_type = cast("str", contains["event_type"])
        want_fields = cast("Mapping[str, Any]", contains.get("fields") or {})
        candidates = [e for e in events if type(e).__name__ == event_type]
        for event in candidates:
            if all(_event_field_matches(event, key, val) for key, val in want_fields.items()):
                break
        else:
            raise AssertionError(
                f"observer {obs_name!r}: no {event_type} with fields {dict(want_fields)}; "
                f"saw {[type(e).__name__ for e in events]}"
            )


@pytest.mark.parametrize("fixture_path", _fixture_paths(), ids=_fixture_id)
async def test_retrieval_provider_fixture(fixture_path: Path) -> None:
    fixture_id = fixture_path.stem
    skip_if_deferred(fixture_id, _DEFERRED_FIXTURES)
    spec = _load(fixture_path)
    for case in cast("list[dict[str, Any]]", spec.get("cases", [])):
        case_name = case.get("name", "<unnamed>")
        try:
            await _run_one_case(case, spec)
        except AssertionError as e:
            raise AssertionError(f"case {case_name!r}: {e}") from e


def _assert_expected_error(raised: LlmProviderError, expected_error: Mapping[str, Any], entry: str) -> None:
    assert raised.category == expected_error["category"], (
        f"expected {expected_error['category']}, got {raised.category}"
    )
    # The harness calls the provider for the entry node alone, with no engine
    # around it, so that node is the only one an error can come from.
    raised_from = expected_error.get("raised_from", entry)
    assert raised_from == entry, (
        f"expected_error.raised_from is {raised_from!r}, but the harness drives {entry!r}"
    )


def _assert_entry_only_graph(case: Mapping[str, Any], entry: str) -> None:
    # The harness calls the provider for the entry node alone, with no engine
    # around it, so any other node or edge would never run.
    nodes = sorted(cast("Mapping[str, Any]", case["nodes"]))
    edges = [
        (edge.get("from"), edge.get("to"))
        for edge in cast("list[Mapping[str, Any]]", case.get("edges") or [])
    ]
    assert nodes == [entry] and edges == [(entry, "END")], (
        f"the harness drives {entry!r} alone, but the graph has nodes {nodes} and edges {edges}"
    )


async def _run_one_case(case: Mapping[str, Any], spec: Mapping[str, Any]) -> None:
    mapping = cast("str | None", spec.get("mapping"))
    entry = cast("str", case["entry"])
    _assert_entry_only_graph(case, entry)
    node = cast("Mapping[str, Any]", cast("Mapping[str, Any]", case["nodes"])[entry])
    if "calls_rerank" in node:
        await _run_rerank_case(case, spec, cast("Mapping[str, Any]", node["calls_rerank"]), mapping)
        return
    calls_embed = cast("Mapping[str, Any]", node["calls_embed"])
    input_strings = cast("list[str]", calls_embed["input"])
    model = cast("str", calls_embed.get("model", _DEFAULT_MODEL))
    config = _build_config(cast("Mapping[str, Any] | None", calls_embed.get("config")))
    responses = cast("list[Mapping[str, Any]]", case.get("mock_embedding") or [])
    provider, captured = _build_provider(responses, model=model, mapping=mapping, spec=spec)
    expected_error = cast("Mapping[str, Any] | None", case.get("expected_error"))
    expected = cast("Mapping[str, Any]", case.get("expected") or {})
    invariants = cast("Mapping[str, Any]", expected.get("invariants") or {})
    events, cleanup = _install_typed_collector(case)
    try:
        if expected_error is not None:
            with pytest.raises(LlmProviderError) as excinfo:
                await provider.embed(input_strings, config=config)
            _assert_expected_error(excinfo.value, expected_error, entry)
        else:
            response = await provider.embed(input_strings, config=config)
            # Baseline assertion: every success case checks the core
            # one-vector-per-input invariant, so a fixture without a
            # final_state / invariants block still asserts something real.
            assert len(response.vectors) == len(input_strings), (
                f"expected {len(input_strings)} vectors, got {len(response.vectors)}"
            )
            final_state = cast("Mapping[str, Any]", expected.get("final_state") or {})
            stored = cast("str | None", calls_embed.get("stores_response_in"))
            if stored is not None and stored in final_state:
                _assert_embedding_response(response, cast("Mapping[str, Any]", final_state[stored]))
            _check_success_invariants(response, input_strings, invariants)
        _assert_wire_requests(captured, case, _EMBED_PATHS[mapping], provider.base_url)
        _assert_contains_event(events, expected)
    finally:
        cleanup()
        await provider.aclose()


async def _run_rerank_case(
    case: Mapping[str, Any],
    spec: Mapping[str, Any],
    calls_rerank: Mapping[str, Any],
    mapping: str | None,
) -> None:
    query = cast("str", calls_rerank["query"])
    documents = cast("list[str]", calls_rerank["documents"])
    top_k = cast("int | None", calls_rerank.get("top_k"))
    model = cast("str", calls_rerank.get("model", _DEFAULT_RERANK_MODEL))
    config = _build_rerank_config(cast("Mapping[str, Any] | None", calls_rerank.get("config")))
    responses = cast("list[Mapping[str, Any]]", case.get("mock_rerank") or [])
    provider, captured = _build_rerank_provider(responses, model=model, mapping=mapping, spec=spec)
    expected_error = cast("Mapping[str, Any] | None", case.get("expected_error"))
    expected = cast("Mapping[str, Any]", case.get("expected") or {})
    invariants = cast("Mapping[str, Any]", expected.get("invariants") or {})
    events, cleanup = _install_typed_collector(case)
    try:
        if expected_error is not None:
            with pytest.raises(LlmProviderError) as excinfo:
                await provider.rerank(query, documents, top_k=top_k, config=config)
            _assert_expected_error(excinfo.value, expected_error, cast("str", case["entry"]))
        else:
            response = await provider.rerank(query, documents, top_k=top_k, config=config)
            # Baseline assertion: every success case satisfies the §6
            # at-most-len(documents) bound, so a fixture without a
            # final_state / invariants block still asserts something real.
            assert len(response.results) <= len(documents), (
                f"expected at most {len(documents)} results, got {len(response.results)}"
            )
            final_state = cast("Mapping[str, Any]", expected.get("final_state") or {})
            stored = cast("str | None", calls_rerank.get("stores_response_in"))
            if stored is not None and stored in final_state:
                _assert_rerank_response(response, cast("Mapping[str, Any]", final_state[stored]))
            _check_rerank_success_invariants(response, documents, invariants)
        _assert_wire_requests(captured, case, _RERANK_PATHS[mapping], provider.base_url)
        _assert_contains_event(events, expected)
    finally:
        cleanup()
        await provider.aclose()


def test_contains_field_matches() -> None:
    # The contains_event field comparator: scalars / null by equality, a mapping
    # expectation by record-subset (present-key required).
    assert _contains_field_matches("embed_node", "embed_node")
    assert not _contains_field_matches("a", "b")
    assert _contains_field_matches(None, None)
    # A mapping expectation subset-matches a record, ignoring unnamed fields.
    assert _contains_field_matches(EmbeddingUsage(input_tokens=500), {"input_tokens": 500})
    assert _contains_field_matches({"a": 1, "b": 2}, {"a": 1})
    # A mapping expectation never matches a null / non-record actual.
    assert not _contains_field_matches(None, {"input_tokens": 500})
    # A named key the record lacks does not match even when expected null: the
    # present-key requirement keeps a missing field from reading as an explicit
    # null (the .get()-based comparison this replaced would have matched here).
    assert not _contains_field_matches(EmbeddingUsage(input_tokens=500), {"missing": None})
