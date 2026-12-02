"""openarmature demo: review candidate lunar landing sites with Claude.

**Use case:** A mission planner shortlists south-pole landing sites for a
crewed lander and asks which one the crew should take. The reviewer looks up
each site's survey record with a local tool (slope, sunlight, distance to
ice, Earth visibility), weighs them, and recommends one. Claude reasons
before it answers, and the demo prints a summary of that reasoning so the
planner can see why a site won.

**Demonstrates:** `AnthropicProvider` against the Anthropic Messages API.
Extended-thinking settings passed through `RuntimeConfig.extras` (readable
reasoning summaries, the effort level). A reply whose content is a list of
blocks: thinking first, then text, with tool calls alongside. Thinking blocks
kept in the conversation across tool turns. The agent loop as a graph cycle.

**What's interesting in the implementation:**

- Each reply is appended to the history exactly as it came back, thinking
  blocks and all. Anthropic checks every thinking block's signature on the
  next call, so a reply rebuilt from its text alone would lose the reasoning
  the model is continuing from.
- `_text(...)` and `_reasoning(...)` read the reply by walking its blocks,
  since the content is a list even when the reply is plain text.
- When the model looks up several sites in one turn, `dispatch_tools`
  answers them all, and the provider sends the results back together as
  one turn.
- A reply cut short with nothing in it (`content == ""`, no tool calls)
  stays out of the history: the next call would reject it.

Run it with an Anthropic key:

    ANTHROPIC_API_KEY=sk-ant-... uv run python examples/landing-site-review/main.py

`ANTHROPIC_MODEL` picks the model (default `claude-opus-5-5`). Pass your own
question as arguments to ask about other sites from the survey table.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import Field, SecretStr

from openarmature.graph import (
    END,
    CompiledGraph,
    GraphBuilder,
    State,
    append,
)
from openarmature.llm import (
    AnthropicProvider,
    AssistantMessage,
    Message,
    Response,
    RuntimeConfig,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    Tool,
    ToolMessage,
    UserMessage,
)

# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------

_provider_instance: AnthropicProvider | None = None


def _get_provider() -> AnthropicProvider:
    global _provider_instance
    if _provider_instance is None:
        _provider_instance = AnthropicProvider(
            model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
            api_key=SecretStr(os.environ["ANTHROPIC_API_KEY"]),
            base_url=os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
        )
    return _provider_instance


# The Messages API requires max_tokens. The thinking and output_config
# parameters have no RuntimeConfig field, so they travel in extras: readable
# summaries of the reasoning, and a higher effort level than the default.
CONFIG = RuntimeConfig(
    max_tokens=16000,
    extras={
        "thinking": {"type": "adaptive", "display": "summarized"},
        "output_config": {"effort": "high"},
    },
)


# ---------------------------------------------------------------------------
# The survey tool. Stand-in for a query against a real site database; the
# figures are illustrative.
# ---------------------------------------------------------------------------

SITE_SURVEYS: dict[str, dict[str, float]] = {
    "shackleton rim": {"slope_deg": 6.0, "sunlight_pct": 86.0, "ice_km": 3.5, "earth_visible_pct": 62.0},
    "de gerlache rim": {"slope_deg": 4.5, "sunlight_pct": 78.0, "ice_km": 6.0, "earth_visible_pct": 71.0},
    "malapert massif": {"slope_deg": 9.5, "sunlight_pct": 71.0, "ice_km": 14.0, "earth_visible_pct": 100.0},
    "haworth": {"slope_deg": 7.0, "sunlight_pct": 64.0, "ice_km": 1.5, "earth_visible_pct": 48.0},
    "nobile rim": {"slope_deg": 5.5, "sunlight_pct": 69.0, "ice_km": 8.0, "earth_visible_pct": 55.0},
}

SITE_SURVEY = Tool(
    name="site_survey",
    description=(
        "Look up the survey record for a named lunar south-pole landing site: mean slope in "
        "degrees, the share of the year in sunlight, the distance in km to the nearest "
        "permanently shadowed region (likely ice), and the share of time Earth is in view."
    ),
    parameters={
        "type": "object",
        "properties": {"site": {"type": "string", "description": "The site name, e.g. 'Shackleton rim'."}},
        "required": ["site"],
    },
)


def site_survey(site: str) -> str:
    record = SITE_SURVEYS.get(site.strip().lower())
    if record is None:
        known = ", ".join(sorted(SITE_SURVEYS))
        return f"No survey for {site!r}. Surveyed sites: {known}."
    return json.dumps({"site": site, **record})


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

MAX_TURNS = 6


class ReviewState(State):
    messages: list[Message] = Field(default_factory=list[Message])
    turn: int = 0
    surveys: int = 0
    recommendation: str = ""
    reasoning: Annotated[list[str], append] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Reading a reply
# ---------------------------------------------------------------------------


def _text(message: AssistantMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "".join(block.text for block in message.content if isinstance(block, TextBlock))


def _reasoning(response: Response) -> list[str]:
    content = response.message.content
    if isinstance(content, str):
        return []
    return [block.text for block in content if isinstance(block, ThinkingBlock) and block.text]


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


async def call_llm(s: ReviewState) -> Mapping[str, Any]:
    response = await _get_provider().complete(
        s.messages, tools=[SITE_SURVEY], tool_choice="auto", config=CONFIG
    )
    reply = response.message
    update: dict[str, Any] = {"turn": s.turn + 1, "reasoning": _reasoning(response)}
    # A reply cut short can be empty; the next call would reject it as history.
    if reply.content or reply.tool_calls:
        update["messages"] = [*s.messages, reply]
    return update


async def dispatch_tools(s: ReviewState) -> Mapping[str, Any]:
    last = s.messages[-1]
    if not isinstance(last, AssistantMessage) or not last.tool_calls:
        raise RuntimeError("dispatch_tools entered without a tool-calling assistant message")
    results: list[Message] = []
    for call in last.tool_calls:
        site = (call.arguments or {}).get("site")
        content = site_survey(site) if isinstance(site, str) else "The site_survey call needs a 'site' name."
        results.append(ToolMessage(content=content, tool_call_id=call.id))
    return {"messages": [*s.messages, *results], "surveys": s.surveys + len(results)}


async def present(s: ReviewState) -> Mapping[str, Any]:
    last = s.messages[-1]
    if isinstance(last, AssistantMessage) and _text(last):
        return {"recommendation": _text(last)}
    return {"recommendation": "(the review ended without a recommendation)"}


def route_after_llm(s: ReviewState) -> str:
    if s.turn >= MAX_TURNS:
        return "present"
    last = s.messages[-1]
    if isinstance(last, AssistantMessage) and last.tool_calls:
        return "dispatch_tools"
    return "present"


def build_graph() -> CompiledGraph[ReviewState]:
    return (
        GraphBuilder(ReviewState)
        .add_node("call_llm", call_llm)
        .add_node("dispatch_tools", dispatch_tools)
        .add_node("present", present)
        .add_conditional_edge("call_llm", route_after_llm)
        .add_edge("dispatch_tools", "call_llm")
        .add_edge("present", END)
        .set_entry("call_llm")
        .compile()
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You review candidate lunar south-pole landing sites for a crewed lander. Look up "
    "every site the planner names with the site_survey tool before you decide. Prefer "
    "slopes under 8 degrees, more sunlight for power, ice within 10 km for the science "
    "objectives, and more Earth visibility for direct communication. Recommend one site "
    "and explain the trade-offs in one short paragraph."
)

DEFAULT_QUESTION = (
    "We're choosing between Shackleton rim, de Gerlache rim and Malapert massif. "
    "Which should the crew land at?"
)


async def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY to run this example.")
    question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION

    print("=" * 72)
    print("Lunar landing-site review")
    print("=" * 72)
    print()
    print(f"  question: {question}")
    print()

    graph = build_graph()
    initial = ReviewState(messages=[SystemMessage(content=SYSTEM_PROMPT), UserMessage(content=question)])
    try:
        final = await graph.invoke(initial)
        print(f"  turns: {final.turn}   site surveys: {final.surveys}")
        print()
        print("  reasoning summaries:")
        for summary in final.reasoning or ["(none returned)"]:
            for line in summary.splitlines():
                print(f"    {line}")
            print()
        print("  recommendation:")
        for line in final.recommendation.splitlines() or [""]:
            print(f"    {line}")
    finally:
        await graph.drain()
        if _provider_instance is not None:
            await _provider_instance.aclose()


if __name__ == "__main__":
    asyncio.run(main())
