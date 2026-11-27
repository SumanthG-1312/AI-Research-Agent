
import json
from typing import TypedDict, Annotated

from langchain_groq import ChatGroq
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    ToolMessage
)
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from app.core.config import settings
from app.tools.web_search import web_search


# 1. Workflow state
class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]


# 2. Define the search tool
@tool
def search_web(query: str) -> str:
    """Search the internet for current information and evidence."""
    return web_search(query)


# 3. Initialize the LLM
llm = ChatGroq(
    model=settings.GROQ_MODEL,
    api_key=settings.GROQ_API_KEY,
    temperature=0
)

tools = [search_web]
llm_with_tools = llm.bind_tools(tools)


SYSTEM_PROMPT = """
You are an AI Research Assistant.

Your job is to answer user questions accurately and clearly.

Instructions:
1. Understand the user's question.
2. Decide whether web research is necessary.
3. Use search_web for current, specific, or research-heavy questions.
4. Search multiple times if additional evidence is needed.
5. Analyze the retrieved results before answering.
6. Never invent sources or URLs.
7. Cite sources using their actual URLs when available.
8. Clearly distinguish verified information from uncertainty.
9. If web search is not needed, answer using your knowledge.
10. Be structured, informative, and concise.
"""


# 4. Agent node
def research_agent(state: ResearchState):

    response = llm_with_tools.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"]
        ]
    )

    return {
        "messages": [response]
    }


# 5. Build workflow
builder = StateGraph(ResearchState)

builder.add_node("agent", research_agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")

research_graph = builder.compile()


# 6. Execute workflow
def run_research(query: str):

    result = research_graph.invoke({
        "messages": [
            HumanMessage(content=query)
        ]
    })

    messages = result["messages"]

    final_answer = ""

    sources = []
    tools_called = []

    for message in messages:

        if getattr(message, "tool_calls", None):
            for call in message.tool_calls:
                tools_called.append(call["name"])

        if isinstance(message, ToolMessage):

            try:
                data = json.loads(message.content)

                if isinstance(data, list):
                    sources.extend(data)

            except (ValueError, TypeError):
                pass

    if messages:
        final_answer = messages[-1].content

    return {
        "answer": final_answer,
        "sources": sources,
        "tools_called": list(set(tools_called))
    }
