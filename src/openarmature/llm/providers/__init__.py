"""Concrete provider implementations.

Each provider talks to a specific LLM backend's wire format and
satisfies the :class:`openarmature.llm.Provider` Protocol. The current
catalog ships :class:`OpenAIProvider` (OpenAI Chat Completions wire
format; also covers vLLM, LM Studio, llama.cpp) and
:class:`AnthropicProvider` (the Anthropic Messages API).

Users typically import from the package root::

    from openarmature.llm import OpenAIProvider

This subpackage exists to keep the provider catalog grouped and to
mirror the ``openarmature.graph.middleware`` layout.
"""

from .anthropic import AnthropicProvider
from .openai import OpenAIProvider, classify_http_error, parse_retry_after

__all__ = [
    "AnthropicProvider",
    "OpenAIProvider",
    "classify_http_error",
    "parse_retry_after",
]
