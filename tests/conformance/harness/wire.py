"""Generic helpers for conformance fixtures that assert on captured wire
requests and on the attributes of raised exceptions.

These helpers are capability-agnostic: any fixture format that uses
``expected_wire_request`` (exact compare), ``expected_wire_request_includes``
(compare by named keys) or ``expected.raises.carries`` (error-attribute
introspection) can drive into the same helpers.

The ``"<any-string>"`` value in an expected string slot matches any
non-empty string, and a ``"<tool_name_X>"`` binding token matches any present
value that every other occurrence of the same token shares.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any, cast

import httpx

from .mock_messages import FixtureSchemaInvalid

# conformance-adapter §5.10 (proposal 0127): `<any-string>` matches a present,
# non-empty string. It replaces the retired `"*"` wildcard.
ANY_STRING = "<any-string>"

# conformance-adapter §5.10 binding tokens, as the llm-provider suite defines
# them (fixture 001's header): `<tool_name_X>` names a value the implementation
# chooses, and every occurrence of one token in a case holds the same value.
_BINDING_TOKEN = re.compile(r"<tool_name_[A-Za-z0-9_]+>")

# The values a case's binding tokens took, keyed by token. One mapping serves a
# whole case.
Bindings = dict[str, Any]


def request_body(captured: httpx.Request) -> dict[str, Any]:
    """Decode a captured httpx request's body as a JSON object."""
    parsed = json.loads(captured.content)
    if not isinstance(parsed, dict):
        raise AssertionError(f"wire body is not a JSON object: {parsed!r}")
    return cast("dict[str, Any]", parsed)


def match_wire_body(
    actual: Any,
    expected: Any,
    *,
    path: str = "$",
    bindings: Bindings | None = None,
) -> None:
    """Recursive deep-equal between an actual wire-body value and an
    expected shape. ``"<any-string>"`` in the expected value matches any
    non-empty string. Keys present in ``actual`` but absent from
    ``expected`` are NOT allowed; :func:`match_wire_includes` is the
    named-keys form.

    ``bindings`` holds the values the case's binding tokens took so far; pass
    one mapping for every assertion in a case.

    Raises :class:`AssertionError` with a JSON-pointer-style path on
    mismatch.
    """
    if bindings is None:
        bindings = {}
    if _matches_any_string(actual, expected, path) or _matches_binding(actual, expected, path, bindings):
        return

    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise AssertionError(f"wire mismatch at {path}: expected object, got {type(actual).__name__}")
        expected_map = cast("Mapping[str, Any]", expected)
        actual_map = cast("Mapping[str, Any]", actual)
        extra = set(actual_map) - set(expected_map)
        if extra:
            raise AssertionError(f"wire mismatch at {path}: unexpected extra keys in actual: {sorted(extra)}")
        for key, exp_v in expected_map.items():
            if key not in actual_map:
                raise AssertionError(f"wire mismatch at {path}: missing key {key!r}")
            match_wire_body(actual_map[key], exp_v, path=f"{path}.{key}", bindings=bindings)
        return

    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise AssertionError(f"wire mismatch at {path}: expected list, got {type(actual).__name__}")
        expected_list = cast("list[Any]", expected)
        actual_list = cast("list[Any]", actual)
        if len(actual_list) != len(expected_list):
            raise AssertionError(
                f"wire mismatch at {path}: length differs "
                f"(actual={len(actual_list)}, expected={len(expected_list)})"
            )
        for idx, (a, e) in enumerate(zip(actual_list, expected_list, strict=True)):
            match_wire_body(a, e, path=f"{path}[{idx}]", bindings=bindings)
        return

    if isinstance(actual, str) and isinstance(expected, str) and _JSON_ENCODED.search(path):
        if json.loads(actual) != json.loads(expected):
            raise AssertionError(f"wire mismatch at {path}: actual={actual!r}, expected={expected!r}")
        return

    if actual != expected:
        raise AssertionError(f"wire mismatch at {path}: actual={actual!r}, expected={expected!r}")


# conformance-adapter §5.16: a value the mapping defines as a JSON-encoded string
# compares after decoding. On the llm-provider §8.1 wire that is a tool call's
# function.arguments.
_JSON_ENCODED = re.compile(r"\.tool_calls\[\d+\]\.function\.arguments$")


def _matches_any_string(actual: Any, expected: Any, path: str) -> bool:
    if not (isinstance(expected, str) and expected == ANY_STRING):
        return False
    if not (isinstance(actual, str) and actual):
        raise AssertionError(f"wire mismatch at {path}: expected a non-empty string, got {actual!r}")
    return True


# conformance-adapter §5.10: a token matches only a present, non-null value, and
# a repeated token also asserts equality. A case passes if some assignment makes
# every assertion hold; the wire bodies hold no unordered or existence list, so
# the first occurrence fixes the only assignment there is.
def _matches_binding(actual: Any, expected: Any, path: str, bindings: Bindings) -> bool:
    if not (isinstance(expected, str) and _BINDING_TOKEN.fullmatch(expected)):
        return False
    if actual is None:
        raise AssertionError(f"wire mismatch at {path}: {expected} needs a non-null value")
    if expected not in bindings:
        bindings[expected] = actual
    elif bindings[expected] != actual:
        raise AssertionError(
            f"wire mismatch at {path}: {expected} is {actual!r} here and "
            f"{bindings[expected]!r} where it first occurred"
        )
    return True


# conformance-adapter §8.4 (proposal 0127 §1.3): the wire copies of a value the
# case supplies stay exact inside an includes body, so a schema the mapping
# rewrote cannot pass by matching only the keys the fixture names.
_EXACT_INCLUDES_PATHS = (
    ("response_format", "json_schema", "schema"),
    ("output_config", "format", "schema"),
    ("tools", "*", "function", "parameters"),
    ("tools", "*", "input_schema"),
    ("tools", "*", "functionDeclarations", "*", "parameters"),
)


def _is_exact_position(keys: tuple[str, ...]) -> bool:
    for pattern in _EXACT_INCLUDES_PATHS:
        if len(pattern) == len(keys) and all(p in ("*", k) for p, k in zip(pattern, keys, strict=True)):
            return True
    return False


def match_wire_includes(actual: Any, expected: Any, *, bindings: Bindings | None = None) -> None:
    """Match a wire body by the keys ``expected`` names.

    The wire copy of a response schema or a tool's parameter schema compares
    exactly; everything else follows :func:`match_by_named_keys`. ``bindings``
    is as for :func:`match_wire_body`.
    """
    _match_named(
        actual,
        expected,
        path="$",
        keys=(),
        exact=_is_exact_position,
        label="wire",
        bindings={} if bindings is None else bindings,
    )


# conformance-adapter §8.4: a tool call's arguments are an exact position wherever
# the tool call is written.
def _is_tool_call_arguments(keys: tuple[str, ...]) -> bool:
    return keys[-3:] == ("tool_calls", "*", "arguments")


def match_by_named_keys(actual: Any, expected: Any, *, label: str = "value") -> None:
    """Match a parsed JSON document by the keys ``expected`` names.

    A mapping asserts only the keys it names, at every depth, and a sibling
    ``<key>_absent_keys`` list names keys that must be missing from ``<key>``.
    ``absent_keys`` inside a list entry names keys missing from that entry. A
    list compares complete and in order, and ``"<any-string>"`` matches any
    non-empty string. A tool call's ``arguments`` compare exactly.
    """
    _match_named(actual, expected, path="$", keys=(), exact=_is_tool_call_arguments, label=label, bindings={})


# conformance-adapter §5.5 + §8.4: at these event fields the written mapping is the
# whole value, so `{}` asserts that the event carries no key.
EXACT_EVENT_FIELDS = frozenset({"prompt_cache", "request_extras", "request_params"})


def matches(matcher: Callable[[Any, Any], None], actual: Any, expected: Any) -> bool:
    """Whether ``matcher`` accepts ``actual``, for a caller choosing among candidates."""
    try:
        matcher(actual, expected)
    except AssertionError:
        return False
    return True


def _match_named(
    actual: Any,
    expected: Any,
    *,
    path: str,
    keys: tuple[str, ...],
    exact: Callable[[tuple[str, ...]], bool],
    label: str,
    bindings: Bindings,
) -> None:
    if keys and exact(keys):
        match_wire_body(actual, expected, path=path, bindings=bindings)
        return
    if _matches_any_string(actual, expected, path) or _matches_binding(actual, expected, path, bindings):
        return
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            raise AssertionError(f"{label} mismatch at {path}: expected object, got {type(actual).__name__}")
        expected_map = cast("Mapping[str, Any]", expected)
        actual_map = cast("Mapping[str, Any]", actual)
        for key, exp_v in expected_map.items():
            if key == "absent_keys" or key.endswith("_absent_keys"):
                owner = key[: -len("_absent_keys")] if key != "absent_keys" else None
                target = actual_map if owner is None else actual_map.get(owner)
                if owner is not None and owner not in actual_map:
                    raise AssertionError(
                        f"{label} mismatch at {path}: {key} names {owner!r}, which is missing"
                    )
                if not isinstance(target, Mapping):
                    raise AssertionError(f"{label} mismatch at {path}.{owner}: expected object for {key}")
                present = [k for k in cast("list[str]", exp_v) if k in cast("Mapping[str, Any]", target)]
                if present:
                    raise AssertionError(f"{label} mismatch at {path}: {key} found present keys {present}")
                continue
            if key not in actual_map:
                raise AssertionError(f"{label} mismatch at {path}: missing key {key!r}")
            _match_named(
                actual_map[key],
                exp_v,
                path=f"{path}.{key}",
                keys=(*keys, key),
                exact=exact,
                label=label,
                bindings=bindings,
            )
        return
    if isinstance(expected, list):
        if not isinstance(actual, list):
            raise AssertionError(f"{label} mismatch at {path}: expected list, got {type(actual).__name__}")
        expected_list = cast("list[Any]", expected)
        actual_list = cast("list[Any]", actual)
        if len(actual_list) != len(expected_list):
            raise AssertionError(
                f"{label} mismatch at {path}: length differs "
                f"(actual={len(actual_list)}, expected={len(expected_list)})"
            )
        for idx, (a, e) in enumerate(zip(actual_list, expected_list, strict=True)):
            _match_named(
                a,
                e,
                path=f"{path}[{idx}]",
                keys=(*keys, "*"),
                exact=exact,
                label=label,
                bindings=bindings,
            )
        return
    if actual != expected:
        raise AssertionError(f"{label} mismatch at {path}: actual={actual!r}, expected={expected!r}")


def check_wire_includes_body(expected: Mapping[str, Any]) -> None:
    """Reject an includes body that writes top-level absence inside itself."""
    # conformance-adapter §5.16: top-level absence belongs in
    # `expected_wire_request_absent_keys`; `absent_keys` here is
    # fixture_schema_invalid.
    if "absent_keys" in expected:
        raise FixtureSchemaInvalid(
            "expected_wire_request_includes carries a top-level absent_keys; write "
            "expected_wire_request_absent_keys instead"
        )


# conformance-adapter §5.16 `expected_wire_request_at`: a path is a top-level
# member name, then any number of `.name` and `[i]` steps. A name holds no `.`,
# `[` or `]`, and `i` is a non-negative integer.
_WIRE_PATH = re.compile(r"([^.\[\]]+)((?:\.[^.\[\]]+|\[\d+\])*)")
_WIRE_PATH_STEP = re.compile(r"\.([^.\[\]]+)|\[(\d+)\]")


def parse_wire_path(key: str) -> tuple[str | int, ...]:
    """Split an ``expected_wire_request_at`` key into its steps: a member name
    as a string, an array index as an int."""
    match = _WIRE_PATH.fullmatch(key)
    if match is None:
        raise FixtureSchemaInvalid(f"expected_wire_request_at key {key!r} is not a request body path")
    steps: list[str | int] = [match.group(1)]
    for step in _WIRE_PATH_STEP.finditer(match.group(2)):
        name, index = step.groups()
        steps.append(name if name is not None else int(index))
    return tuple(steps)


def wire_element_at(body: Mapping[str, Any], steps: tuple[str | int, ...]) -> tuple[bool, Any]:
    """Read the element a parsed path names. Returns ``(False, None)`` when
    nothing is there, including when a step meets a value of the wrong kind."""
    current: Any = body
    for step in steps:
        if isinstance(step, str):
            if not isinstance(current, Mapping) or step not in current:
                return False, None
            current = cast("Mapping[str, Any]", current)[step]
        else:
            if not isinstance(current, list) or step >= len(cast("list[Any]", current)):
                return False, None
            current = cast("list[Any]", current)[step]
    return True, current


def assert_error_carries(exc: BaseException, carries: Mapping[str, Any]) -> None:
    """Introspect attributes of a raised exception against an
    expected-carries block. Supported keys:

    - ``<attribute>_present: true`` — attribute MUST be set to a
      truthy non-None value (e.g., ``response_schema_present``,
      ``error_message_present``).
    - ``<attribute>: <value>`` — attribute value equals the supplied
      value (e.g., ``output_content: '...'``).
    - ``<attribute>_mentions: <substring>`` — string attribute value
      contains the supplied substring (e.g.,
      ``error_message_mentions: 'age'``).
    """
    for key, expected in carries.items():
        if key.endswith("_present"):
            attr = key[: -len("_present")]
            actual = _get_carries_attr(exc, attr)
            if bool(expected) and (actual is None or actual == ""):
                raise AssertionError(f"carries check failed: expected {attr!r} to be present, got {actual!r}")
            if not bool(expected) and (actual is not None and actual != ""):
                raise AssertionError(f"carries check failed: expected {attr!r} to be absent, got {actual!r}")
        elif key.endswith("_mentions"):
            attr = key[: -len("_mentions")]
            actual = _get_carries_attr(exc, attr)
            if not isinstance(actual, str):
                raise AssertionError(
                    f"carries check failed: {attr!r} is not a string (got {type(actual).__name__}); "
                    f"cannot substring-match {expected!r}"
                )
            missing = [needle for needle in mention_list(key, expected) if needle not in actual]
            if missing:
                raise AssertionError(
                    f"carries check failed: {attr!r}={actual!r} does not mention {missing!r}"
                )
        else:
            actual = _get_carries_attr(exc, key)
            if isinstance(expected, Mapping):
                # A mapping-valued field (e.g. usage) is a subset match: each
                # named key must be PRESENT on the actual with an equal value,
                # reading a pydantic record's fields (Usage) or a plain mapping.
                # Keys the fixture omits are ignored (the record MAY carry
                # optional extras); requiring presence keeps a named key expected
                # as null from matching a record that simply lacks the field.
                actual_map = as_record_mapping(actual)
                if actual_map is None:
                    raise AssertionError(
                        f"carries check failed: {key!r} is not a mapping/record "
                        f"(got {type(actual).__name__}); cannot subset-match {expected!r}"
                    )
                for subkey, subval in cast("Mapping[str, Any]", expected).items():
                    if subkey not in actual_map or actual_map[subkey] != subval:
                        raise AssertionError(
                            f"carries check failed: {key!r}[{subkey!r}] "
                            f"actual={actual_map.get(subkey)!r}, expected={subval!r}"
                        )
            elif actual != expected:
                raise AssertionError(
                    f"carries check failed: {key!r} actual={actual!r}, expected={expected!r}"
                )


# conformance-adapter §5.12 / §5.13: a `_mentions` value is a string or a non-empty
# list, and a list asserts every substring.
def mention_list(key: str, expected: Any) -> list[str]:
    if isinstance(expected, str):
        return [expected]
    if isinstance(expected, list):
        needles = cast("list[Any]", expected)
        if needles and all(isinstance(needle, str) for needle in needles):
            return cast("list[str]", needles)
    raise FixtureSchemaInvalid(f"{key}: expected a string or a non-empty list of strings, got {expected!r}")


def as_record_mapping(value: Any) -> Mapping[str, Any] | None:
    """Coerce a value to a mapping for subset comparison: a plain Mapping
    passes through; a pydantic record (e.g. Usage / EmbeddingUsage) is dumped to
    a dict; anything else returns None (not comparable as a mapping). Shared by
    the carries matcher (here) and the typed-event contains_event matcher."""
    if isinstance(value, Mapping):
        return cast("Mapping[str, Any]", value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return cast("Mapping[str, Any]", dump())
    return None


def _get_carries_attr(exc: BaseException, name: str) -> Any:
    # Resolve a carries key straight to an exception attribute. This used to
    # carry an alias table bridging llm-provider section 7's `output_content` /
    # `error_message` onto the implementation's own attribute names, with a
    # comment saying it would stay correct if the implementation ever renamed
    # them to match. It has, so the alias resolved to itself and is gone.
    #
    # (The pre-0098 wire-side label raw_response_content is fully retired from
    # the fixtures.)
    return getattr(exc, name, None)
