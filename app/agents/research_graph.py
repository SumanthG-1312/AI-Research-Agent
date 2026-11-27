import json
from typing import Annotated, TypedDict
from urllib.parse import urlsplit, urlunsplit

from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.core.config import settings
from app.tools.web_search import web_search


# ==========================================
# 1. RESEARCH STATE
# ==========================================

class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]


# ==========================================
# 2. CONFIGURATION
# ==========================================

MAX_SEARCH_RESULTS = 3
MAX_SNIPPET_LENGTH = 500
MAX_SEARCH_RESPONSE_LENGTH = 2500
MAX_RESEARCH_STEPS = 8


# ==========================================
# 3. WEB SEARCH TOOL
# ==========================================

@tool
def search_web(query: str) -> str:
    """
    Search the internet for current information and evidence.
    Returns a limited number of relevant search results.
    """

    try:
        results = web_search(query)

        # Handle JSON search results
        if isinstance(results, str):
            data = json.loads(results)
        else:
            data = results

        if not isinstance(data, list):
            return str(results)[:MAX_SEARCH_RESPONSE_LENGTH]

        optimized_results = []

        for item in data[:MAX_SEARCH_RESULTS]:

            if not isinstance(item, dict):
                continue

            optimized_results.append({
                "title": str(item.get("title") or "")[:200],
                "url": str(item.get("url") or ""),
                "snippet": str(
                    item.get("snippet") or ""
                )[:MAX_SNIPPET_LENGTH],
            })

        return json.dumps(
            optimized_results,
            ensure_ascii=False
        )

    except Exception as e:
        return json.dumps({
            "error": f"Web search failed: {str(e)}"
        })


tools = [search_web]


# ==========================================
# 4. GROQ LLM
# ==========================================

llm = ChatGroq(
    model=settings.GROQ_MODEL,
    api_key=settings.GROQ_API_KEY,
    temperature=0,
)

llm_with_tools = llm.bind_tools(tools)


# ==========================================
# 5. SYSTEM PROMPT
# ==========================================

SYSTEM_PROMPT = """
You are an AI Research Assistant.

Your job is to answer user questions accurately using evidence.

RESEARCH INSTRUCTIONS:

1. Understand the user's question before researching.
2. Decide whether web research is necessary.
3. Use search_web for current, specific, or research-heavy questions.
4. Use a maximum of 3 web searches per research request.
5. Avoid repeating searches for information already retrieved.
6. Analyze existing search results before requesting additional searches.
7. Prefer primary sources, official documentation, research papers,
   and reputable reporting.
8. Compare evidence instead of blindly trusting a single result.
9. Never invent sources, URLs, statistics, or quotations.
10. Cite sources using their actual URLs when available.
11. Clearly distinguish verified information from uncertainty.
12. If web research is unnecessary, answer using your knowledge.
13. Structure the final answer with useful headings.
14. Keep explanations concise but informative.
15. Focus on relevant evidence instead of collecting excessive information.

IMPORTANT:
- Do not perform unnecessary tool calls.
- Do not repeat previous searches.
- Use the available search results effectively.
"""


# ==========================================
# 6. RESEARCH AGENT
# ==========================================

def research_agent(state: ResearchState):

    messages = state["messages"]

    response = llm_with_tools.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            *messages
        ]
    )

    return {
        "messages": [response]
    }


# ==========================================
# 7. BUILD LANGGRAPH
# ==========================================

builder = StateGraph(ResearchState)

builder.add_node("agent", research_agent)

builder.add_node(
    "tools",
    ToolNode(tools)
)

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")


research_graph = builder.compile()


# ==========================================
# 8. EXTRACT FINAL ANSWER
# ==========================================

def _extract_answer(content) -> str:
    """
    Handle both ordinary string content
    and block-based message content.
    """

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        text_parts = []

        for part in content:

            if isinstance(part, str):
                text_parts.append(part)

            elif isinstance(part, dict):

                if part.get("type") == "text":

                    text_parts.append(
                        str(part.get("text") or "")
                    )

        return "\n".join(
            part for part in text_parts if part
        )

    return str(content or "")


# ==========================================
# 9. NORMALIZE SOURCE URL
# ==========================================

def _source_key(url: str) -> str:
    """
    Normalize URLs for source deduplication.
    """

    try:

        parts = urlsplit(url.strip())

        if parts.scheme not in ("http", "https"):
            return ""

        if not parts.netloc:
            return ""

        return urlunsplit((
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            parts.query,
            "",
        ))

    except ValueError:
        return ""


# ==========================================
# 10. COLLECT RESEARCH SOURCES
# ==========================================

def _collect_sources(messages: list) -> list[dict]:
    """
    Collect valid, unique sources from search-tool responses.
    """

    sources = []
    seen_urls = set()

    for message in messages:

        if not isinstance(message, ToolMessage):
            continue

        try:

            data = json.loads(message.content)

        except (ValueError, TypeError):
            continue

        if not isinstance(data, list):
            continue

        for item in data:

            if not isinstance(item, dict):
                continue

            url = str(
                item.get("url") or ""
            ).strip()

            key = _source_key(url)

            if not key or key in seen_urls:
                continue

            seen_urls.add(key)

            sources.append({
                "title": str(
                    item.get("title") or "Untitled"
                ).strip(),

                "url": url,

                "snippet": str(
                    item.get("snippet") or ""
                ).strip() or None,
            })

    return sources


# ==========================================
# 11. TRACK TOOL USAGE
# ==========================================

def _collect_tools(messages: list) -> list[str]:

    tools_called = []

    for message in messages:

        for call in getattr(
            message,
            "tool_calls",
            []
        ) or []:

            name = call.get("name")

            if name and name not in tools_called:
                tools_called.append(name)

    return tools_called


# ==========================================
# 12. MAIN RESEARCH FUNCTION
# ==========================================

def run_research(query: str):
    """
    Execute the research graph and return:
    - Final answer
    - Research sources
    - Tools used
    """

    try:

        result = research_graph.invoke(
            {
                "messages": [
                    HumanMessage(content=query)
                ]
            },

            config={
                "recursion_limit": MAX_RESEARCH_STEPS
            }
        )

        messages = result.get("messages", [])

        final_answer = ""

        if messages:

            final_answer = _extract_answer(
                messages[-1].content
            )

        return {
            "answer": final_answer,

            "sources": _collect_sources(
                messages
            ),

            "tools_called": _collect_tools(
                messages
            ),

        }

    except Exception as e:

        print(
            f"Research workflow failed: {str(e)}"
        )

        raise
