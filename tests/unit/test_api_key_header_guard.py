import traceback
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import SecretStr

from openarmature.llm import OpenAIProvider
from openarmature.retrieval import (
    CohereEmbeddingProvider,
    CohereRerankProvider,
    JinaEmbeddingProvider,
    JinaRerankProvider,
    OpenAIEmbeddingProvider,
    TeiEmbeddingProvider,
    TeiRerankProvider,
)

# Each builds a provider around the given key. AnthropicProvider takes a
# SecretStr and has its own tests in test_anthropic_provider.py.
_PROVIDERS: dict[str, Callable[[Any], Any]] = {
    "jina-embed": lambda key: JinaEmbeddingProvider(model="m", api_key=key),
    "jina-rerank": lambda key: JinaRerankProvider(model="m", api_key=key),
    "cohere-embed": lambda key: CohereEmbeddingProvider(model="m", api_key=key),
    "cohere-rerank": lambda key: CohereRerankProvider(model="m", api_key=key),
    "tei-embed": lambda key: TeiEmbeddingProvider(base_url="http://tei", model="m", api_key=key),
    "tei-rerank": lambda key: TeiRerankProvider(base_url="http://tei", model="m", api_key=key),
    "openai-embed": lambda key: OpenAIEmbeddingProvider(model="m", api_key=key),
    "openai-llm": lambda key: OpenAIProvider(base_url="http://llm", model="m", api_key=key),
}

_BAD_KEYS = [
    "sk-test-0000\n",
    "sk-test-0000 ",
    "sk-\r\ntest-0000",
    "sk-\x00test",
    " sk-test-0000",
    "sk-\x01test",
    "sk-a\tb",
    "sk-\x7ftest",
    "sk-tést",
]


@pytest.mark.parametrize("build", _PROVIDERS.values(), ids=_PROVIDERS.keys())
@pytest.mark.parametrize("key", _BAD_KEYS)
def test_a_malformed_key_is_rejected_without_echoing_it(build: Callable[[Any], Any], key: str) -> None:
    # Without the check, the first four keys build, and the first call fails
    # with a ProviderUnavailable that names the key. The leading-space, \x01,
    # tab and DEL keys are legal header values, refused as loading mistakes,
    # so without the check they build and are sent. The non-ASCII key raises
    # UnicodeEncodeError, which match= rejects.
    with pytest.raises(ValueError, match="api_key") as info:
        build(key)
    assert "sk-" not in str(info.value)


@pytest.mark.parametrize("build", _PROVIDERS.values(), ids=_PROVIDERS.keys())
def test_an_empty_key_is_rejected(build: Callable[[Any], Any]) -> None:
    # Without the check, every call sends "Authorization: Bearer ", which
    # httpx rejects, and fails as a retryable ProviderUnavailable.
    with pytest.raises(ValueError, match="api_key is empty"):
        build("")


# bytes shows its value in repr and str, so a message that included the key
# would fail the assertion below; a SecretStr masks itself and could not.
@pytest.mark.parametrize("key", [SecretStr("sk-test-0000"), b"sk-test-0000"], ids=["SecretStr", "bytes"])
@pytest.mark.parametrize("build", _PROVIDERS.values(), ids=_PROVIDERS.keys())
def test_a_key_that_is_not_a_str_raises_type_error(build: Callable[[Any], Any], key: object) -> None:
    with pytest.raises(TypeError, match="api_key must be a str") as info:
        build(key)
    assert "sk-" not in str(info.value)


@pytest.mark.parametrize("key", ["sk-test-0000\n", b"sk-test-0000"], ids=["malformed-str", "bytes"])
@pytest.mark.parametrize("build", _PROVIDERS.values(), ids=_PROVIDERS.keys())
def test_the_key_is_not_in_the_error_traceback_locals(build: Callable[[Any], Any], key: object) -> None:
    # Fails if the constructor or check_api_key raises while its own api_key
    # local still holds the key: capture_locals renders every frame's locals,
    # the way an error tracker that records locals does. The malformed str
    # takes the ValueError path and the bytes key the TypeError path.
    with pytest.raises((TypeError, ValueError)) as info:
        build(key)
    captured = traceback.TracebackException.from_exception(info.value, capture_locals=True)
    # The _PROVIDERS lambdas and this test's own frame hold the key, so only
    # the library frames are checked.
    frames = [frame for frame in captured.stack if frame.filename != __file__]
    assert {"__init__", "check_api_key"} <= {frame.name for frame in frames}
    assert all("sk-test" not in repr(frame.locals) for frame in frames)


@pytest.mark.parametrize("build", _PROVIDERS.values(), ids=_PROVIDERS.keys())
async def test_a_well_formed_key_is_accepted(build: Callable[[Any], Any]) -> None:
    provider = build("sk-test-0000_ABC.xyz")
    await provider.aclose()
