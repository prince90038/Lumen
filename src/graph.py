"""LangGraph Graph builder and compiler — Phase 3: ReAct tool loop.

This file wires together:
  - State schema (`ChatState`)
  - Nodes (`chatbot_node` and `ToolNode(TOOLS)`)
  - Conditional loop:
      START -> chatbot --(has tool_calls)--> tools -> chatbot
                       --(final answer)----> END
  - Checkpointer (`SqliteSaver` backed by `data/checkpoints.db`)
"""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.memory import get_checkpointer
from src.nodes import chatbot_node
from src.state import ChatState
from src.tools import TOOLS


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Build and compile the tool-enabled chatbot StateGraph."""
    builder = StateGraph(ChatState)

    # 1. Register nodes
    builder.add_node("chatbot", chatbot_node)
    builder.add_node("tools", ToolNode(TOOLS))

    # 2. Define edges (ReAct loop)
    builder.add_edge(START, "chatbot")
    # Route to "tools" if the latest AIMessage contains tool_calls, else END.
    builder.add_conditional_edges("chatbot", tools_condition)
    # After executing tools, always loop back so Gemini can read the results.
    builder.add_edge("tools", "chatbot")

    # 3. Compile with memory (checkpointer)
    saver = checkpointer if checkpointer is not None else get_checkpointer()
    return builder.compile(checkpointer=saver)


def get_graph_mermaid(graph: CompiledStateGraph) -> str:
    """Return the compiled graph as a Mermaid diagram string for inspection."""
    return graph.get_graph().draw_mermaid()
