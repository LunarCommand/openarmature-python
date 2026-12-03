# Anthropic

`AnthropicProvider` talks to the Anthropic Messages API
(`POST /v1/messages`). It takes the same messages, tools and
`RuntimeConfig` as `OpenAIProvider`, so a node can switch providers
without changing how it builds a call. This page covers what differs.

## The 30-second version

```python
import asyncio
import os

from pydantic import SecretStr

from openarmature.llm import AnthropicProvider, RuntimeConfig, SystemMessage, TextBlock, UserMessage


async def main() -> None:
    provider = AnthropicProvider(
        model="claude-opus-5-5",
        api_key=SecretStr(os.environ.get("ANTHROPIC_API_KEY", "")),
    )
    messages = [
        SystemMessage(content="You are a lunar geology tutor."),
        UserMessage(content="Why are the lunar maria darker than the highlands?"),
    ]
    config = RuntimeConfig(max_tokens=512)  # required on every call
    # await provider.ready()                          # pre-flight; needs a live endpoint
    # response = await provider.complete(messages, config=config)
    # answer = "".join(b.text for b in response.message.content if isinstance(b, TextBlock))
    _ = (messages, config)                            # used once the calls above are uncommented
    await provider.aclose()


asyncio.run(main())
```

The key is a pydantic `SecretStr`, so its repr is masked. It travels in
the `x-api-key` header, set on each request rather than stored in the
client's headers. Once the call ends, the header is overwritten on the
httpx request and on the redirect copy a `3xx` response holds, so the
request an error or response exposes no longer shows the key. httpx's
transport layer keeps its own copy of the headers, though, which a
traceback's local variables can reach, so an error tracker that records
locals may still capture the key. A key with surrounding whitespace, a
control character or a non-ASCII character raises `ValueError` when the
provider is created, since it cannot be sent in a header. `base_url`
defaults to `https://api.anthropic.com`; pass the host root of a
gateway to route through one, without a `/v1` suffix.

## What differs from `OpenAIProvider`

**`max_tokens` is required.** The Messages API has no default, and the
provider does not pick one for you. A call without
`RuntimeConfig.max_tokens` raises `ProviderInvalidRequest` before
anything is sent.

**Some settings are rejected.** The Messages API has no `seed`,
`frequency_penalty` or `presence_penalty`. Setting any of them raises
`ProviderInvalidRequest` rather than being dropped quietly.
`temperature`, `top_p` and `stop_sequences` map directly, but most
current Claude models reject `temperature` and `top_p`; the API's 400
then surfaces as `ProviderInvalidRequest`. The provider sends API
version `2023-06-01` by default. Pass `api_version=` to send another.

**A reply's content is always a list of blocks**, even a plain text
reply, because Anthropic returns content that way and a reply may hold
reasoning blocks beside its text. Read the text by walking the blocks:

```python
from openarmature.llm import Response, TextBlock


def reply_text(response: Response) -> str:
    content = response.message.content
    if isinstance(content, str):
        return content  # "" on a reply cut short with nothing left
    return "".join(block.text for block in content if isinstance(block, TextBlock))
```

A reply cut short with nothing to show, such as a refusal
(`finish_reason="content_filter"`), has `""` as its content instead.
Don't append that reply to a conversation you will send again: the next
`complete()` rejects an assistant message with no content and no tool
calls.

**System messages** go to the request's top-level `system` field, and
**tool results** travel as `tool_result` blocks inside a user message.
You build the conversation the same way as for any provider; the
mapping happens on the wire.

**`tool_choice="required"`** becomes Anthropic's `{"type": "any"}`.
The other modes and `ForceTool` map directly. Several current models,
Claude Opus 5.5 and Claude Sonnet 5.5 among them, reject forced tool use
(`"required"` or `ForceTool`) with a 400, which surfaces as
`ProviderInvalidRequest`; use `"auto"` and name the tool in the prompt
instead.

**Images** go out as `url` or `base64` sources. The `detail` hint has
no Anthropic form and is dropped.

## Extended thinking

Current Claude models think by default. Their replies hold
`ThinkingBlock` (and sometimes `RedactedThinkingBlock`) entries before
the text, and each carries a signature Anthropic checks on the next
turn, so append the assistant message exactly as you received it. By
default the reasoning text is left out and the block arrives empty with
only its signature; it is still a valid block and goes back the same
way.

The request's `thinking` and `output_config` parameters have no
`RuntimeConfig` field, so pass them through `extras`. For example, to
get readable summaries of the reasoning and set the effort level:

```python
from openarmature.llm import RuntimeConfig

config = RuntimeConfig(
    max_tokens=16000,
    extras={
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    },
)
```

Anthropic signs no text blocks. A `TextBlock` signature in your history
came from another provider, so `AnthropicProvider` sends the text
without it, and leaves out a block that only carried a signature.
Anthropic does sign every thinking block, so a `ThinkingBlock` without
a signature came from another provider too, and is left out. A reply
holding a thinking block without a signature raises
`ProviderInvalidResponse`. An assistant message left with nothing to
send raises `ProviderInvalidRequest`.

The same `extras` route works for any other Messages API parameter
without a `RuntimeConfig` field, such as `top_k` or `metadata`. The
keys the provider builds itself are reserved: `model`, `messages`,
`system`, `tools`, `tool_choice` and `stream`, plus `temperature`,
`top_p` and `max_tokens` when `RuntimeConfig` sets them. An `extras`
value for a reserved key raises `ProviderInvalidRequest`, unless it
matches what the provider sends, in which case it is ignored. A
`stop_sequences` extra is merged with `RuntimeConfig.stop_sequences`.

## Not supported yet

- **Structured output.** `complete(response_schema=...)` raises
  `ProviderInvalidRequest` before sending. Ask for JSON in the prompt
  and parse the reply's text yourself in the meantime.
- **Streaming.** Calls are atomic.
- **`disable_parallel_tool_use` and `is_error`.** The first belongs
  inside the request's `tool_choice`, which is reserved, and the second
  on a `tool_result` block, which `ToolMessage` has no field for, so
  neither can be sent yet.

## `ready()`

`ready()` fetches the bound model's record
(`GET /v1/models/{model}`), which checks the key and that the model
exists without billing any tokens. A missing model raises
`ProviderInvalidModel`; a rejected key raises `ProviderAuthentication`.
A reply that is not a model record, as a misconfigured gateway might
send, raises `ProviderInvalidResponse`.

## Errors

Anthropic's errors map onto the same categories as every provider's.
Two are worth knowing: a `402` billing error raises
`ProviderAuthentication`, since the account cannot be used until it is
fixed, and a `529` overloaded error raises `ProviderUnavailable`, which
the default retry classifier treats as transient. A `429` carries its
`retry-after` delay on `ProviderRateLimit.retry_after`.

## Observability

Spans and typed events name the provider `anthropic`. Pass
`genai_system=` to the constructor to report something else, such as a
gateway's name.

## Example

The [landing-site review](../examples/landing-site-review.md) example
runs a tool-calling review on `AnthropicProvider` with extended thinking,
printing summaries of the reasoning and keeping the thinking blocks in
the history across tool turns.
