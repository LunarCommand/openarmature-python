"""Checks on credentials the bundled providers send in HTTP headers."""

from __future__ import annotations


def check_api_key(api_key: str, *, allow_empty: bool = False) -> None:
    """Raise when ``api_key`` is not a usable header value.

    A key that is not a ``str`` raises ``TypeError``. A key with surrounding
    whitespace, a control character or a non-ASCII character raises
    ``ValueError``, and so does an empty key unless ``allow_empty`` is set.
    No message includes the key.
    """
    # Both raises drop api_key first, so a traceback that records locals does
    # not show it. The calling constructors drop their own copy the same way.
    if not isinstance(api_key, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        type_name = type(api_key).__name__
        del api_key
        raise TypeError(f"api_key must be a str (got {type_name})")
    if not api_key and not allow_empty:
        raise ValueError("api_key is empty; check how the key was loaded")
    # httpx rejects a key with a line break, NUL or trailing whitespace and
    # repeats it in its error, which the providers wrap into
    # ProviderUnavailable. The rest of the rule refuses keys that are almost
    # always a loading mistake.
    if api_key != api_key.strip() or any(not (" " <= ch <= "~") for ch in api_key):
        del api_key
        raise ValueError(
            "api_key has surrounding whitespace, a control character or a non-ASCII "
            "character; check how the key was loaded"
        )
