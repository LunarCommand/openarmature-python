# Gemini

`GeminiProvider` talks to the Google Gemini API's `generateContent`
method (`POST /v1beta/models/{model}:generateContent`). It takes the
same messages, tools and `RuntimeConfig` as `OpenAIProvider`, so a node
can switch providers without changing how it builds a call. This page
covers what differs.

## The 30-second version

```python
import asyncio
import os

from pydantic import SecretStr

from openarmature.llm import GeminiProvider, RuntimeConfig, SystemMessage, TextBlock, UserMessage


async def main() -> None:
    provider = GeminiProvider(
        model="gemini-3.5-flash",
        api_key=SecretStr(os.environ.get("GEMINI_API_KEY", "")),
    )
    messages = [
        SystemMessage(content="You are a lunar geology tutor."),
        UserMessage(content="Why are the lunar maria darker than the highlands?"),
    ]
    config = RuntimeConfig(max_tokens=2048)  # optional on Gemini
    # await provider.ready()                          # pre-flight; needs a live endpoint
    # response = await provider.complete(messages, config=config)
    # answer = "".join(b.text for b in response.message.content if isinstance(b, TextBlock))
    _ = (messages, config)                            # used once the calls above are uncommented
    await provider.aclose()


asyncio.run(main())
```

`model` is the bare model id, such as `"gemini-3.5-flash"`, without
Google's `models/` prefix. It goes in the request path, not the body, so
a model containing `/` raises `ValueError` when the provider is created.

The key is a pydantic `SecretStr`, so its repr is masked. It travels in
the `x-goog-api-key` header, set on each request rather than stored in
the client's headers, and never in the URL, where it would reach logs
and traces. Once the call ends, the header is overwritten on the httpx
request and on the redirect copy a `3xx` response holds. httpx's
transport layer keeps its own copy of the headers, though, which a
traceback's local variables can reach, so an error tracker that records
locals may still capture the key. A key with surrounding whitespace, a
control character or a non-ASCII character raises `ValueError` when the
provider is created, with a message that leaves the key out. `base_url`
defaults to `https://generativelanguage.googleapis.com`; pass a
gateway's root to route through one. It must not end in an API version
such as `/v1beta`, nor in `/v1beta/openai` or `/v1beta/models/<id>`. A
version segment earlier in the gateway's own route is fine.

## What differs from `OpenAIProvider`

**A reply's content is a list of blocks** whenever it holds text, a
thought summary or a signed text part, even a plain text reply, because
a Gemini reply may hold thought summaries and signed text parts beside
its text. Read the text by walking the blocks:

```python
from openarmature.llm import Response, TextBlock


def reply_text(response: Response) -> str:
    content = response.message.content
    if isinstance(content, str):
        return content  # "" when the reply has no text
    return "".join(block.text for block in content if isinstance(block, TextBlock))
```

A reply with none of those has `""` as its content instead. The common
case is a reply that only calls tools, whose calls are in
`message.tool_calls`; a call's signature, when Gemini sends one, is on
`ToolCall.signature`. With thought summaries turned on, that same reply
comes back as a list of its `ThinkingBlock`s beside the tool calls, and
those blocks go back unchanged in the next request. The others have
nothing to show: a reply cut off at `max_tokens`
(`finish_reason="length"`), one Gemini filtered (`"content_filter"`), or
a prompt Gemini blocked outright, which also reports `"content_filter"`
and keeps the block reason in `Response.raw["promptFeedback"]`. Don't
append one of those to a conversation you will send again: the next
`complete()` rejects an assistant message with no content and no tool
calls.

**Sampling settings go under `generationConfig`.** All seven
`RuntimeConfig` sampling fields map there: `temperature`, `top_p` as
`topP`, `max_tokens` as `maxOutputTokens`, `stop_sequences` as
`stopSequences`, `seed`, and the two penalties. None is required. A
value outside Gemini's range comes back as a 400, raised as
`ProviderInvalidRequest`. On a thinking model `maxOutputTokens` also
caps the thinking, so a small value can end a reply before any text.

**System messages** go to the request's `systemInstruction`, joined in
order with a blank line between them when there are several. Assistant
messages go as Gemini `model` turns. **Tool results** travel as
`functionResponse` parts in a user turn, each wrapped as
`{"result": <your string>}`. You build the conversation the same way as
for any provider; the mapping happens on the wire.

**Tools** go out as `functionDeclarations`, with your JSON Schema under
`parameters`. Gemini reads that field as an OpenAPI schema subset and
rejects a keyword outside it, such as `additionalProperties`, with a
400. Pydantic adds `additionalProperties` for a model with
`extra="forbid"`, and other keywords such as `$defs` may also fall
outside the subset. Keep tool schemas to plain types, properties,
`required`, `enum` and `description` for now.

A tool call that did not come from Gemini, because another provider made
it or you built it yourself, has no thought signature, and current
Gemini models reject a current turn whose function calls carry none.
So a tool loop cannot move to `GeminiProvider` partway through.

**`tool_choice="required"`** becomes Gemini's `ANY` mode, and a
`ForceTool` becomes `ANY` limited to the one function. `"auto"` and
`"none"` map to `AUTO` and `NONE`.

**Images** go out as `inlineData` for an inline source and `fileData`
for a URL. A URL image's `mimeType` comes from the URL's file extension,
such as `.png` or `.jpg`, or from the header of a `data:` URL; a URL
with neither, or with an extension the provider does not know, such as
`.svg`, goes without a `mimeType`.
`media_type` is ignored for a URL source, as it is on every provider.
The `detail` hint has no Gemini form and is dropped.

Gemini fetches a `fileData` URI itself, under the key's Google project.
That includes files uploaded to the project through Gemini's Files API,
so don't pass an image URL from your users straight through. An
allowlist of hosts covers external URLs only: a Files API URI is on
Gemini's own host and can name any file in the project, so look those up
from your own record of each user's uploads rather than accepting them
from a client. A file the key cannot read raises
`ProviderUnsupportedContentBlock`, and so does a `data:` or `gs://` URL,
which Gemini refuses in a `fileData` part; send image bytes you hold as
an inline source instead. A URL Gemini cannot fetch can come back as a
404, which raises `ProviderInvalidModel` even though the model is fine,
or as a 400, which raises `ProviderInvalidRequest`.

## Thought signatures

Current Gemini models attach a thought signature to the parts of a
reply: to a function call, though only to the first of several made in
parallel, and sometimes to a text part. The
provider keeps each one on the block or tool call it arrived with, as
`ToolCall.signature`, `TextBlock.signature` or `ThinkingBlock.signature`,
and sends it back in place when you append the assistant message
exactly as you received it. Gemini rejects the next call with a 400 if a
function call from the current turn comes back without its signature,
so never build or edit these yourself.

Thought summaries are off by default. Gemini's `thinkingConfig` has no
`RuntimeConfig` field, so turn them on through `extras`, which the
provider places under `generationConfig`:

```python
from openarmature.llm import RuntimeConfig

config = RuntimeConfig(extras={"thinkingConfig": {"includeThoughts": True}})
```

Summaries arrive as `ThinkingBlock`s before the text. A
`RedactedThinkingBlock` in your history came from Anthropic, so the
provider leaves it out. An assistant message left with nothing to send
raises `ProviderInvalidRequest`.

Keep a conversation that holds signed reasoning with one provider. A
signature carries no record of which provider issued it, so a signed
`ThinkingBlock` from Anthropic goes to Gemini with Anthropic's signature,
and a signed one from Gemini goes to Anthropic with Gemini's. The
receiving provider is likely to reject it.

The same `extras` route works for any other `generationConfig` member
without a `RuntimeConfig` field, such as `topK`. The provider places
every extras key under `generationConfig`, not at the request root. A
`generationConfig` key the provider builds from `RuntimeConfig` is
reserved while that field is set: an extras value for it raises
`ProviderInvalidRequest`, unless it matches what the provider sends, in
which case it is ignored. A `stopSequences` extra that is a list of
strings is merged with `RuntimeConfig.stop_sequences` instead, and one of
any other shape is ignored. While a field is unset, an extras key of its
wire name goes out as written. Only the camelCase name is reserved:
Gemini also accepts `top_p` for `topP`, and an extras key spelled that
way goes out beside the field without a check, so use the camelCase
names.

## Prompt caching

Gemini caches long prompts on its own and has no request field to turn
that on or off. So `RuntimeConfig.prompt_cache` and cache breakpoint
markers send nothing, and a call carrying them goes out as it would
without them. A malformed setting is still rejected before sending. A
cache hit shows as `Usage.cached_tokens`; Gemini reports no cache
writes, so `cache_creation_tokens` stays `None`. Gemini's explicit
cache, which you create and then reference, is not supported. See
[Prompt caching](../concepts/llms.md#on-geminiprovider).

## Not supported yet

- **Structured output.** A call with `response_schema` raises
  `ProviderInvalidRequest` before sending.
- **Streaming.** Calls are atomic.
- **Safety settings and the `VALIDATED` tool mode.** `tool_choice` has
  no value for `VALIDATED`, and both it and `safetySettings` would have
  to be set at the request root, which `extras` does not reach.

## `ready()`

`ready()` fetches the bound model's record
(`GET /v1beta/models/{model}`), then counts the tokens of a one-word
prompt (`POST /v1beta/models/{model}:countTokens`), unless the record
lists the model's methods without `countTokens`. Together they check
the key and that the model can serve `generateContent`, without billing
any tokens. A missing model, one whose record lists its methods without
`generateContent` (an embedding model, say), and one Google has retired
all raise `ProviderInvalidModel`. The token count is what finds a
retired model, so one that skips it passes `ready()` and fails on the
first `complete()`.

## Errors

Gemini's errors map onto the same categories as every provider's, by
HTTP code and then by Gemini's `error.status` string. One is worth
knowing: **Gemini answers a rejected API key with HTTP 400
`INVALID_ARGUMENT`**, so a wrong key raises `ProviderInvalidRequest`,
not `ProviderAuthentication`. A key without access to a model raises
`ProviderAuthentication`. When Gemini's error body carries an
`error.status`, the message ends with it in parentheses, such as
`(FAILED_PRECONDITION)`, which tells apart errors that share a
category. If the error Gemini or a gateway sends back quotes the
provider's API key, or text in a Google API key's format, the message
shows `[redacted]` instead. A `429` carries its retry delay on
`ProviderRateLimit.retry_after`, read from a `Retry-After` header or
from the delay Gemini puts in the error's details.

## Observability

Spans and typed events name the provider `gcp.gemini`. Pass
`genai_system=` to the constructor to report something else, such as a
gateway's name.
