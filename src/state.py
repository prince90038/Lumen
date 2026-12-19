"""LangGraph State definition.

In LangGraph, every node receives the current State and returns a partial dict
with the fields it wants to update.

The `add_messages` reducer tells LangGraph:
  "When a node returns {'messages': [new_msg]}, APPEND it to the existing list
   instead of overwriting the whole list."
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ChatState(TypedDict):
    """Shared state flowing through every node in the conversation graph."""

    messages: Annotated[list[BaseMessage], add_messages]
