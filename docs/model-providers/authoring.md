# Authoring a Provider

When you target a wire format no shipped provider covers (Bedrock, an
internal gateway, a hand-rolled inference service), implement the
`Provider` Protocol yourself. The
shipped `OpenAIProvider` is much larger because it handles every
edge case; a minimum-viable Provider is closer to 60 lines.

If you're new to Providers, read [Model Providers](index.md) for the
overview and contract guarantees before continuing.

## Skeleton

A minimal OpenAI-compatible Provider targeting any
`/v1/chat/completions` endpoint. Compare with
`openarmature.llm.OpenAIProvider` to see what a full implementation
adds (tool-call wire mapping, observability spans, the `/v1/models`
catalog probe, retry-after parsing, lenient argument parsing under
`finish_reason="error"`, etc.).

```python
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import BaseModel
from openarmature.llm import (
    AssistantMessage,
    Message,
    ProviderInvalidRequest,
    ProviderInvalidResponse,
    ProviderUnavailable,
    Response,
    RuntimeConfig,
    SystemMessage,
    TextBlock,
    Tool,
    ToolMessage,
    Usage,
    UserMessage,
    classify_http_error,
    validate_message_list,
    validate_prompt_cache,
    validate_tools,
)


class MyProvider:
    def __init__(self, *, base_url: str, model: str, api_key: str | None = None) -> None:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=60.0
        )
        self.model = model

    async def ready(self) -> None:
        try:
            resp = await self._client.get("/v1/models")
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc)) from exc
        if resp.status_code != 200:
            raise classify_http_error(resp)

    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[Tool] | None = None,
        config: RuntimeConfig | None = None,
        response_schema: dict[str, Any] | type[BaseModel] | None = None,
    ) -> Response:
        # response_schema is part of the Protocol; a skeleton provider
        # MUST NOT silently ignore it: callers expect either
        # Response.parsed populated or a StructuredOutputInvalid raise.
        # Until the wire path is implemented, raise
        # ProviderInvalidRequest when response_schema is set. A
        # production provider wires it through to native response_format
        # support or the prompt-augmentation fallback; see
        # ``openarmature.llm.OpenAIProvider``.
        if response_schema is not None:
            raise ProviderInvalidRequest(
                "response_schema is not supported by this provider"
            )
        validate_message_list(messages)
        validate_tools(tools)
        validate_prompt_cache(config)

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [_msg_to_wire(m) for m in messages],
        }
        if config and config.temperature is not None:
            body["temperature"] = config.temperature

        try:
            resp = await self._client.post("/v1/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(str(exc)) from exc
        if resp.status_code != 200:
            raise classify_http_error(resp)

        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderInvalidResponse("non-JSON response body") from exc

        choice = payload["choices"][0]
        wire_msg = choice["message"]
        usage = payload.get("usage", {})

        message = AssistantMessage(content=wire_msg.get("content") or "")
        finish_reason = choice["finish_reason"]
        # An empty reply is valid only when the response was cut short.
        if not message.content and finish_reason not in ("content_filter", "length", "error"):
            raise ProviderInvalidResponse("response has no content and no tool calls")

        return Response(
            message=message,
            finish_reason=finish_reason,
            usage=Usage(
                # All three fields are required; pass ``None`` when
                # the provider doesn't report usage.
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
            ),
            raw=payload,
        )


def _msg_to_wire(msg: Message) -> dict[str, Any]:
    if isinstance(msg, SystemMessage):
        return {"role": "system", "content": msg.content}
    if isinstance(msg, UserMessage):
        return {"role": "user", "content": msg.content}
    if isinstance(msg, AssistantMessage):
        # This wire has no form for thinking blocks, so only the text goes out.
        content = msg.content
        if not isinstance(content, str):
            content = "".join(b.text for b in content if isinstance(b, TextBlock))
        if not content and not msg.tool_calls:
            raise ProviderInvalidRequest("assistant message: no text left to send")
        return {"role": "assistant", "content": content}
    if isinstance(msg, ToolMessage):
        return {
            "role": "tool",
            "content": msg.content,
            "tool_call_id": msg.tool_call_id,
        }
    raise ValueError(f"unhandled message type: {type(msg).__name__}")
```

## Contract checklist

When you ship a Provider, the following must hold:

**Statelessness + reentrancy.**

- [ ] `complete()` MUST NOT carry state across calls. Each call sees
      the full message list; there is no implicit conversation state.
- [ ] Multiple `complete()` calls MAY run concurrently on the same
      Provider instance. The HTTP client should be safe for
      concurrent use (httpx.AsyncClient is).

**Non-mutation.**

- [ ] `messages` passed to `complete()` MUST NOT be mutated. Build
      wire bodies from copies / projections; never modify the input.

**Boundary validation.**

- [ ] Call `validate_message_list(messages)` to enforce the
      list-level invariants (non-empty list; any `system` messages
      come before every other role; last must be `user` or `tool`;
      every `tool_call_id` matches an earlier assistant
      `ToolCall.id`; no assistant message has empty content and no
      tool calls; every cache breakpoint's `ttl` is `"short"`,
      `"long"` or `None`).
- [ ] If your wire has no form for thinking blocks or text-block
      signatures, drop them before sending, along with any empty
      `TextBlock` that only carried a signature. When that leaves an
      assistant message with no text and no tool calls, raise
      `ProviderInvalidRequest` rather than sending an empty turn.
- [ ] Call `validate_tools(tools)` if tools are accepted
      (duplicate names, and each tool's cache breakpoint `ttl`).
- [ ] Call `validate_prompt_cache(config)` so a malformed
      `prompt_cache` is rejected before sending. A wire with no
      caching settings sends nothing for a well-formed one and never
      rejects it.

**Error mapping.**

- [ ] Network failures (connection errors, timeouts) →
      `ProviderUnavailable`.
- [ ] HTTP 401/403 → `ProviderAuthentication`.
- [ ] HTTP 400 → `ProviderInvalidRequest`.
- [ ] HTTP 404 with model-not-found → `ProviderInvalidModel`;
      otherwise → `ProviderUnavailable`.
- [ ] HTTP 429 → `ProviderRateLimit` with `retry_after` from the
      header.
- [ ] HTTP 503 with model-loading → `ProviderModelNotLoaded`;
      otherwise → `ProviderUnavailable`.
- [ ] HTTP 5xx (other) → `ProviderUnavailable`.
- [ ] 200 OK that fails to parse into the expected response shape →
      `ProviderInvalidResponse`.

For OpenAI-compatible endpoints, `classify_http_error` does the
whole non-200 mapping table for you; the skeleton above just
delegates.

**Finish reasons.**

- [ ] Return one of: `"stop"`, `"length"`, `"tool_calls"`,
      `"content_filter"`, `"error"`. Map the wire format's
      finish-reason vocabulary to these five.
- [ ] If the wire format reports a refusal apart from the content,
      as OpenAI's `refusal` field does, return `"content_filter"`
      with the refusal text as the message's content (§8.1.2).
- [ ] A response with no content and no tool calls is valid only
      with `"content_filter"`, `"length"` or `"error"`, and its
      content is then `""`, not an empty list. With any other finish
      reason, raise `ProviderInvalidResponse`. `Response` rejects such
      a message with a pydantic `ValidationError`, so check before you
      build it.

## Beyond the skeleton

The skeleton omits things real Providers usually need. Reach for
`openarmature.llm.OpenAIProvider` as a reference when you need any
of:

- **Tool calls.** Wire-mapping the `tool_calls` array on
  `AssistantMessage` to the Provider's expected shape, parsing tool
  results back from `ToolMessage`s.
- **Content blocks (multimodal user input).** Wire-mapping the
  `list[ContentBlock]` form of `UserMessage.content` to the provider's
  multimodal shape (OpenAI's `image_url` content-array entries,
  Anthropic's image blocks, Google's `inlineData` parts, etc.). The
  spec types (`TextBlock`, `ImageBlock`, `ImageSourceURL`,
  `ImageSourceInline`) are stable across providers; only the wire
  shape differs. Provider authors targeting non-multimodal models
  MUST surface `ProviderUnsupportedContentBlock` when the request
  carries blocks the bound model can't serve (pre-send or
  post-receive per §7).
- **Structured output.** Threading `response_schema` through the
  request body (native `response_format` if the underlying wire
  supports it; prompt-augmentation fallback otherwise) and validating
  the response against the schema before returning. Populate
  `Response.parsed` with the validated value;
  raise `StructuredOutputInvalid` on parse or validation failure.
  Its `error_message` lists every violation the content commits, each
  with its location as a JSON Pointer in URI-fragment form
  (`#/site/lat`) and the constraint that failed, naming the expected
  type for a type violation; content that cannot be parsed is one
  violation with no location (§7). A single validator message, such
  as `str(jsonschema_error)`, names only one violation and falls short.
  Use `validate_response_schema` and `strict_mode_supported` from
  `openarmature.llm` to share the provider-agnostic boundary checks.
  Report the path each request took as the typed events'
  `structured_output_path`: `"native"` when the provider's native
  constraint governs decoding, `"native_unenforced"` when the schema
  goes out natively in a form that does not, `"tool_coercion"` when it
  rides as a synthetic tool's input schema, and `"prompt_augmentation"`
  on the fallback.
- **Observability events.** Opt-in typed-event dispatch around the
  wire call so the bundled OTel and Langfuse observers (plus any
  custom observer using type discrimination) can build LLM spans
  and Generation observations. Dispatch
  `openarmature.graph.events.LlmCompletionEvent` on successful
  calls and `LlmFailedEvent` alongside any `LlmProviderError` your
  adapter raises. The sketch below is the success and failure
  emission shape inside `complete()`. The bundled providers share
  their call machinery, and its `_build_llm_completion_event` and
  `_build_llm_failed_event` in
  `src/openarmature/llm/providers/_base.py` are the reference
  implementations.

  ```python
  import time
  import uuid

  from openarmature.graph.events import LlmCompletionEvent, LlmFailedEvent
  from openarmature.llm import TextBlock, cache_breakpoint_locators, serialize_messages
  from openarmature.llm.errors import LlmProviderError
  from openarmature.observability.correlation import (
      current_attempt_index,
      current_branch_name,
      current_correlation_id,
      current_dispatch,
      current_fan_out_index,
      current_invocation_id,
      current_namespace_prefix,
  )


  async def complete(self, messages, /, *, tools=None, config=None):
      dispatch = current_dispatch()
      call_id = str(uuid.uuid4())  # fresh per call (per-attempt under retry)
      adapter_start = time.perf_counter()

      # Capture request-side data ONCE so both success and failure
      # paths populate the typed event from the same projection.
      serialized_messages: list[dict] = []  # image-redacted; see below
      request_params = self._project_request_params(config)
      request_extras = self._project_request_extras(config)
      prompt_cache = self._project_prompt_cache(config)  # {"automatic": ..., "ttl": ...}
      cache_breakpoints = cache_breakpoint_locators(messages, tools)

      try:
          serialized_messages = serialize_messages(messages)
          response = await self._wire_call(messages, tools, config)
      except LlmProviderError as exc:
          # Alongside the exception — caller-side flow unchanged
          # (the exception still raises out of complete()).
          if dispatch is not None:
              latency_ms = (time.perf_counter() - adapter_start) * 1000.0
              dispatch(LlmFailedEvent(
                  invocation_id=current_invocation_id() or "",
                  correlation_id=current_correlation_id(),
                  node_name=(current_namespace_prefix() or ("",))[-1],
                  namespace=current_namespace_prefix(),
                  attempt_index=current_attempt_index(),
                  fan_out_index=current_fan_out_index(),
                  branch_name=current_branch_name(),
                  provider="my-provider",
                  model=self.model,
                  latency_ms=latency_ms,
                  input_messages=serialized_messages,
                  request_params=request_params,
                  request_extras=request_extras,
                  prompt_cache=prompt_cache,
                  cache_breakpoints=cache_breakpoints,
                  active_prompt=None,
                  active_prompt_group=None,
                  call_id=call_id,
                  error_category=exc.category,
                  error_type=type(exc).__name__,
                  error_message=str(exc),
              ))
          raise

      # A block list contributes only its text blocks.
      content = response.message.content
      response_text = content if isinstance(content, str) else "".join(
          b.text for b in content if isinstance(b, TextBlock)
      )
      if dispatch is not None:
          latency_ms = (time.perf_counter() - adapter_start) * 1000.0
          dispatch(LlmCompletionEvent(
              invocation_id=current_invocation_id() or "",
              correlation_id=current_correlation_id(),
              node_name=(current_namespace_prefix() or ("",))[-1],
              namespace=current_namespace_prefix(),
              attempt_index=current_attempt_index(),
              fan_out_index=current_fan_out_index(),
              branch_name=current_branch_name(),
              provider="my-provider",
              model=self.model,
              response_id=response.response_id,
              response_model=response.response_model,
              usage=response.usage,
              latency_ms=latency_ms,
              finish_reason=response.finish_reason,
              input_messages=serialized_messages,
              # None only for a tool-call-only reply; a cut-short "" stays.
              output_content=(
                  None if response.message.tool_calls and not response_text else response_text
              ),
              output_tool_calls=list(response.message.tool_calls or []),
              request_params=request_params,
              request_extras=request_extras,
              prompt_cache=prompt_cache,
              cache_breakpoints=cache_breakpoints,
              active_prompt=None,
              active_prompt_group=None,
              call_id=call_id,
          ))
      return response
  ```

  Three contracts the bundled provider follows that custom providers
  SHOULD match:

  - **Mutual exclusion.** A single `complete()` call emits exactly
    one `LlmCompletionEvent` (success) **or** exactly one
    `LlmFailedEvent` (failure) — never both. Conformance fixture 072
    locks this down.
  - **Exception-flow preservation.** `LlmFailedEvent` is dispatched
    **alongside** the §7 exception, not in place of it. The
    exception still raises out of `complete()`; caller-side error
    handling is unchanged. The typed event is on the observer
    queue.
  - **The request as sent.** `input_messages`, `request_params`,
    `request_extras`, `prompt_cache` and `cache_breakpoints` describe
    the request the reported outcome came from. Leave a subfield the
    caller did not set, or set to a malformed value, out of
    `prompt_cache`. Pass `cache_breakpoint_locators` the same message
    list you serialize, so its indices match `input_messages`. Messages your mapping rewrote, such as a schema directive,
    appear as sent. The exception is thinking and redacted-thinking
    blocks your mapping drops: they stay in `input_messages`, so
    serialize the messages before you strip them. If your provider
    retries inside one call, the call's event describes the last
    attempt's request. A call you reject before sending carries the
    caller's messages and a `None` `structured_output_path`. A request
    counts as sent once you hand it to your HTTP client, so a request
    whose connection then fails still reports its path.

  Inline image bytes MUST be redacted in the provider's
  serialization step before reaching the typed event's
  `input_messages` field (see
  [Observability: Inline image
  redaction](../concepts/observability.md#inline-image-redaction-always-on))
  so observers consuming the typed events cannot leak raw bytes.
  `serialize_messages` from `openarmature.llm`, which the sketch
  above uses, renders that field with the redaction applied.
- **Lenient response parsing** under `finish_reason="error"`.
  Degraded responses surface what they can; tool-call arguments that
  fail to parse populate `arguments=None` instead of raising.
- **Catalog-aware `ready()`.** `GET /v1/models` plus checking
  whether the bound model is in the returned catalog (and, for local
  servers like LM Studio, whether it's actually loaded).
- **`Retry-After` parsing.** Use `parse_retry_after` (re-exported
  from `openarmature.llm`) to populate the `retry_after` field of
  `ProviderRateLimit` from the response header.

The conformance fixtures under
`tests/conformance/test_llm_provider.py` exercise the wire mapping
end-to-end; a custom Provider that passes those fixtures matches
the contract.
