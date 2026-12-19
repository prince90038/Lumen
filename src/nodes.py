"""LangGraph Node functions.

A node is a regular Python function that takes:
  - state: the current ChatState
  - config (optional): runtime settings passed via `config={"configurable": ...}`

It returns a dictionary containing only the state updates for this step.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.config import (
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    get_llm,
)
from src.state import ChatState
from src.tools import TOOLS


def chatbot_node(state: ChatState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
    """Call Gemini (with bound tools) and return the AI response.

    Notice we prepend the SystemMessage only for this LLM call instead of
    saving it into `state["messages"]`. That way:
      1. You can edit the system prompt live in the sidebar.
      2. The system prompt is never duplicated in saved history.
    """
    configurable = config.get("configurable", {})
    model = configurable.get("model", DEFAULT_MODEL)
    temperature = configurable.get("temperature", DEFAULT_TEMPERATURE)
    system_prompt = configurable.get("system_prompt", DEFAULT_SYSTEM_PROMPT).strip()

    # Bind Phase 3 tools so Gemini can choose to emit `tool_calls`.
    llm = get_llm(model=model, temperature=temperature).bind_tools(TOOLS)

    messages: list[BaseMessage] = list(state["messages"])
    if system_prompt:
        messages = [SystemMessage(content=system_prompt), *messages]

    response = llm.invoke(messages, config=config)

    # Returning [response] appends it via the `add_messages` reducer in ChatState.
    return {"messages": [response]}
