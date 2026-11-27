
import json
from types import SimpleNamespace

from langchain_core.messages import ToolMessage

import app.agents.research_graph as research_module


def test_run_research_collects_and_deduplicates_sources(monkeypatch):
    tool_response_1 = ToolMessage(
        content=json.dumps([
            {
                "title": "First source",
                "url": "https://example.com/article",
                "snippet": "First snippet",
            },
        ]),
        tool_call_id="call_1",
    )

    tool_response_2 = ToolMessage(
        content=json.dumps([
            {
                "title": "Duplicate source",
                "url": "https://EXAMPLE.com/article#part",
                "snippet": "Duplicate snippet",
            },
            {
                "title": "Second source",
                "url": "https://another.com/page",
                "snippet": "Second snippet",
            },
        ]),
        tool_call_id="call_2",
    )

    final_message = SimpleNamespace(
        content=[
            {"type": "text", "text": "Research findings."},
        ],
        tool_calls=[],
    )

    tool_call_message = SimpleNamespace(
        content="",
        tool_calls=[{"name": "search_web"}],
    )

    class FakeGraph:
        def invoke(self, input_data, config):
            assert config["recursion_limit"] == 12

            return {
                "messages": [
                    input_data["messages"][0],
                    tool_call_message,
                    tool_response_1,
                    tool_response_2,
                    final_message,
                ]
            }

    monkeypatch.setattr(
        research_module,
        "research_graph",
        FakeGraph(),
    )

    result = research_module.run_research("Research AI agents")

    assert result["answer"] == "Research findings."
    assert len(result["sources"]) == 2
    assert result["tools_called"] == ["search_web"]
