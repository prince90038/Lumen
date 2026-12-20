"""Streamlit UI for the LangGraph + Gemini learning chatbot (Phase 3).

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import streamlit as st
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from streamlit_cookies_controller import CookieController

from src.config import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TEMPERATURE,
    has_api_key,
)
from src.graph import build_graph, get_graph_mermaid
from src.memory import (
    DB_PATH,
    delete_thread,
    get_checkpointer,
    list_threads,
    make_scoped_thread_id,
    short_thread_label,
)
from src.tools import TOOLS

USER_COOKIE_NAME = "lumen_user_id"
COOKIE_MAX_AGE_SECONDS = 365 * 24 * 60 * 60  # 1 year

st.set_page_config(
    page_title="Lumen",
    page_icon="🤖",
    layout="centered",
)


@st.cache_resource
def load_graph_and_checkpointer():
    """Open the SQLite checkpointer and compile the graph ONCE per server.

    Streamlit reruns this script on every interaction. Caching prevents opening
    a new SQLite connection on every message while still persisting all state
    to disk in `data/checkpoints.db`.
    """
    checkpointer = get_checkpointer()
    graph = build_graph(checkpointer=checkpointer)
    return graph, checkpointer


def extract_text(content: Any) -> str:
    """Normalize LangChain/Gemini message content into plain text.

    Gemini responses can be either a plain string or a list of content blocks
    (for example when thinking or multimodal blocks are present).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return ""


def get_thread_messages(graph, thread_id: str) -> list[BaseMessage]:
    """Read the saved messages for `thread_id` directly from LangGraph state."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot or not snapshot.values:
        return []
    return list(snapshot.values.get("messages", []))


def make_thread_title(messages: list[BaseMessage], fallback: str) -> str:
    """Derive a short sidebar title from the first user message in a thread."""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            text = extract_text(msg.content).strip().replace("\n", " ")
            if text:
                return f"{text[:32]}..." if len(text) > 32 else text
    return fallback


def format_tool_output(content: Any) -> str:
    """Normalize ToolMessage content into a printable string."""
    if isinstance(content, (str, list)):
        text = extract_text(content)
        return text if text else str(content)
    return str(content)


def format_tool_label(count: int) -> str:
    """Human-readable label for a completed `st.status` tool box."""
    return f"Used {count} tool" if count == 1 else f"Used {count} tools"


def render_tool_steps(steps: list[dict[str, Any]]) -> None:
    """Render tool calls and outputs inside an `st.status` container."""
    for idx, step in enumerate(steps):
        if idx > 0:
            st.divider()
        st.markdown(f"**Tool call:** `{step['name']}`")
        args = step.get("args")
        if args:
            st.json(args)
        else:
            st.caption("No arguments")

        output = step.get("output")
        if output is None:
            st.caption("Running...")
        else:
            st.markdown("**Result:**")
            st.code(output, language="text")


def render_assistant_turn(tool_steps: list[dict[str, Any]], texts: list[str]) -> None:
    """Render a saved assistant turn (optional tool steps + final answer)."""
    final_text = "\n\n".join(part for part in texts if part).strip()
    if not tool_steps and not final_text:
        return
    with st.chat_message("assistant"):
        if tool_steps:
            with st.status(
                format_tool_label(len(tool_steps)),
                state="complete",
                expanded=False,
            ):
                render_tool_steps(tool_steps)
        if final_text:
            st.markdown(final_text)


def render_history(history: list[BaseMessage]) -> None:
    """Render persisted messages, grouping tool calls with the assistant turn."""
    pending_tools: list[dict[str, Any]] = []
    tool_index: dict[str, int] = {}
    pending_texts: list[str] = []

    def flush_assistant() -> None:
        nonlocal pending_tools, tool_index, pending_texts
        render_assistant_turn(pending_tools, pending_texts)
        pending_tools = []
        tool_index = {}
        pending_texts = []

    for msg in history:
        if isinstance(msg, HumanMessage):
            flush_assistant()
            with st.chat_message("user"):
                st.markdown(extract_text(msg.content))
        elif isinstance(msg, AIMessage):
            text = extract_text(msg.content).strip()
            if msg.tool_calls:
                if text:
                    pending_texts.append(text)
                for tc in msg.tool_calls:
                    call_id = tc.get("id")
                    step = {
                        "name": tc.get("name", "tool"),
                        "args": tc.get("args", {}),
                        "output": None,
                    }
                    if call_id:
                        tool_index[call_id] = len(pending_tools)
                    pending_tools.append(step)
            elif text:
                pending_texts.append(text)
                flush_assistant()
        elif isinstance(msg, ToolMessage):
            output = format_tool_output(msg.content)
            idx = tool_index.get(msg.tool_call_id)
            if idx is not None:
                pending_tools[idx]["output"] = output
            else:
                pending_tools.append(
                    {
                        "name": msg.name or "tool",
                        "args": {},
                        "output": output,
                    }
                )

    flush_assistant()


def run_and_render_turn(
    graph,
    user_text: str,
    run_config: dict[str, Any],
) -> None:
    """Run the ReAct graph, showing live tool calls via `st.status` and streaming tokens."""
    input_state = {"messages": [HumanMessage(content=user_text)]}
    status_slot = st.empty()
    answer_slot = st.empty()

    tool_steps: list[dict[str, Any]] = []
    tool_index: dict[str, int] = {}
    status_handle = None
    streamed_text = ""
    need_separator = False

    def redraw_status(label: str, state: str = "running", expanded: bool = True) -> None:
        nonlocal status_handle
        status_handle = status_slot.status(label, state=state, expanded=expanded)
        with status_handle:
            render_tool_steps(tool_steps)

    try:
        for mode, payload in graph.stream(
            input_state,
            config=run_config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                chunk, metadata = payload
                if metadata.get("langgraph_node") != "chatbot":
                    continue
                if isinstance(chunk, (AIMessageChunk, AIMessage)):
                    delta = extract_text(chunk.content)
                    if delta:
                        if need_separator and streamed_text:
                            streamed_text += "\n\n"
                            need_separator = False
                        streamed_text += delta
                        answer_slot.markdown(streamed_text + "▌")

            elif mode == "updates" and isinstance(payload, dict):
                for node_name, update in payload.items():
                    if not isinstance(update, dict):
                        continue
                    msgs = update.get("messages", [])
                    if node_name == "chatbot":
                        added = False
                        for msg in msgs:
                            if isinstance(msg, AIMessage) and msg.tool_calls:
                                for tc in msg.tool_calls:
                                    call_id = tc.get("id")
                                    if call_id and call_id in tool_index:
                                        continue
                                    step = {
                                        "name": tc.get("name", "tool"),
                                        "args": tc.get("args", {}),
                                        "output": None,
                                    }
                                    if call_id:
                                        tool_index[call_id] = len(tool_steps)
                                    tool_steps.append(step)
                                    added = True
                        if added:
                            if streamed_text:
                                need_separator = True
                            names = ", ".join(
                                step["name"] for step in tool_steps if step["output"] is None
                            )
                            redraw_status(f"Running tool(s): {names}...")

                    elif node_name == "tools":
                        updated = False
                        for msg in msgs:
                            if isinstance(msg, ToolMessage):
                                output = format_tool_output(msg.content)
                                idx = tool_index.get(msg.tool_call_id)
                                if idx is not None:
                                    tool_steps[idx]["output"] = output
                                else:
                                    tool_steps.append(
                                        {
                                            "name": msg.name or "tool",
                                            "args": {},
                                            "output": output,
                                        }
                                    )
                                updated = True
                        if updated:
                            done = sum(1 for step in tool_steps if step["output"] is not None)
                            redraw_status(
                                f"Executed {done}/{len(tool_steps)} tool call(s) — drafting answer..."
                            )

        if status_handle is not None:
            status_handle.update(
                label=format_tool_label(len(tool_steps)),
                state="complete",
                expanded=False,
            )
        if streamed_text:
            answer_slot.markdown(streamed_text)

    except Exception:
        if status_handle is not None:
            status_handle.update(
                label="Error during tool loop",
                state="error",
                expanded=True,
            )
        raise


def _is_valid_uuid(value: str) -> bool:
    """Return True if `value` is a canonical UUID string."""
    try:
        return str(UUID(value)) == value
    except (ValueError, TypeError):
        return False


def _is_https_request() -> bool:
    """Detect whether the user is accessing Lumen over HTTPS (e.g. AWS ALB)."""
    headers = getattr(st.context, "headers", {})
    forwarded_proto = headers.get("x-forwarded-proto", "")
    if forwarded_proto.split(",", 1)[0].strip().lower() == "https":
        return True
    url = str(getattr(st.context, "url", ""))
    return url.startswith("https://")


def get_or_create_browser_id() -> str:
    """Return a persistent UUID scoped to this browser via a cookie.

    Reads instantaneously from `st.context.cookies` on returning visits.
    When no valid cookie is present yet, generates a UUID once in session state
    and persists it via `CookieController` (no extra immediate rerun needed).
    """
    existing = st.context.cookies.get(USER_COOKIE_NAME)
    if existing and _is_valid_uuid(existing):
        st.session_state.browser_user_id = existing
        return existing

    user_id = st.session_state.get("browser_user_id")
    if not user_id or not _is_valid_uuid(user_id):
        user_id = str(uuid4())
        st.session_state.browser_user_id = user_id

    controller = CookieController(key="lumen_cookie_controller")
    controller.set(
        USER_COOKIE_NAME,
        user_id,
        path="/",
        max_age=COOKIE_MAX_AGE_SECONDS,
        same_site="lax",
        secure=_is_https_request(),
    )
    return user_id


def load_threads(graph, checkpointer, owner_id: str) -> dict[str, str]:
    """Merge this browser's persisted SQLite threads with any draft thread."""
    saved_ids = list_threads(checkpointer, owner_id=owner_id)
    threads: dict[str, str] = {}

    # Keep the current draft thread at the top if it has no checkpoints yet.
    draft_id = st.session_state.get("draft_thread_id")
    if draft_id and draft_id.startswith(f"{owner_id}:") and draft_id not in saved_ids:
        threads[draft_id] = "New Chat"

    for idx, tid in enumerate(saved_ids, start=1):
        messages = get_thread_messages(graph, tid)
        threads[tid] = make_thread_title(messages, fallback=f"Saved Chat {idx}")

    if not threads:
        first_id = make_scoped_thread_id(owner_id)
        st.session_state.draft_thread_id = first_id
        threads[first_id] = "New Chat"

    return threads


def init_active_thread(threads: dict[str, str]) -> str:
    """Ensure `active_thread_id` points to a valid thread."""
    active_id = st.session_state.get("active_thread_id")
    if active_id not in threads:
        active_id = next(iter(threads))
        st.session_state.active_thread_id = active_id
    return active_id


def create_new_thread(owner_id: str) -> None:
    """Start a fresh conversation thread (saved to SQLite on first message)."""
    new_id = make_scoped_thread_id(owner_id)
    st.session_state.draft_thread_id = new_id
    st.session_state.active_thread_id = new_id


def main() -> None:
    owner_id = get_or_create_browser_id()
    graph, checkpointer = load_graph_and_checkpointer()
    threads = load_threads(graph, checkpointer, owner_id=owner_id)
    active_id = init_active_thread(threads)

    # ── Sidebar Controls ────────────────────────────────────────────────────
    with st.sidebar:
        st.header("Settings")

        col_new, col_del = st.columns(2)
        with col_new:
            if st.button("➕ New Chat", use_container_width=True):
                create_new_thread(owner_id)
                st.rerun()
        with col_del:
            if st.button("🗑️ Delete", use_container_width=True):
                delete_thread(checkpointer, active_id, owner_id=owner_id)
                if st.session_state.get("draft_thread_id") == active_id:
                    st.session_state.pop("draft_thread_id", None)
                st.session_state.pop("active_thread_id", None)
                st.rerun()

        thread_ids = list(threads.keys())
        selected_id = st.selectbox(
            f"Conversations ({len(thread_ids)})",
            options=thread_ids,
            index=thread_ids.index(active_id),
            format_func=lambda tid: f"{threads[tid]} · {short_thread_label(tid)}",
        )
        if selected_id != active_id:
            st.session_state.active_thread_id = selected_id
            st.rerun()

        st.divider()

        model_choice = st.selectbox(
            "Gemini Model",
            options=AVAILABLE_MODELS,
            index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
        )
        custom_model = st.text_input(
            "Custom Model ID (optional)",
            placeholder="e.g. gemini-2.5-flash",
            help="Overrides the dropdown if filled in.",
        ).strip()
        active_model = custom_model or model_choice

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=DEFAULT_TEMPERATURE,
            step=0.1,
        )

        system_prompt = st.text_area(
            "System Prompt",
            value=DEFAULT_SYSTEM_PROMPT,
            height=110,
        )

        st.divider()

        # Learning aid: inspect the live LangGraph state & structure
        with st.expander("🔍 Inspect LangGraph"):
            messages_in_state = get_thread_messages(graph, active_id)
            st.caption(f"**Browser ID:** `{owner_id[:8]}...`")
            st.caption(f"**Thread ID:** `{short_thread_label(active_id, length=8)}...`")
            st.caption(f"**Messages in State:** {len(messages_in_state)}")
            st.caption(
                f"**Your Persisted Threads:** {len(list_threads(checkpointer, owner_id=owner_id))}"
            )
            st.caption(f"**Checkpointer:** `SqliteSaver` (`data/{DB_PATH.name}`)")
            st.caption(
                "**Tools:** " + ", ".join(f"`{t.name}`" for t in TOOLS)
            )
            st.markdown("**Graph Diagram (Mermaid):**")
            st.code(get_graph_mermaid(graph), language="mermaid")

    # ── Main Chat Area ──────────────────────────────────────────────────────
    st.title("Lumen")
    st.caption(
        f"Model: `{active_model}` · Tools: {len(TOOLS)} · Memory: `SqliteSaver` (`data/{DB_PATH.name}`)"
    )

    if not has_api_key():
        st.warning(
            "**Missing `GOOGLE_API_KEY`.** Copy `.env.example` to `.env`, add your "
            "Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey), "
            "then restart Streamlit."
        )
        st.stop()

    history = get_thread_messages(graph, active_id)
    render_history(history)

    if prompt := st.chat_input("Ask Lumen anything..."):
        was_empty = not history

        with st.chat_message("user"):
            st.markdown(prompt)

        run_config: dict[str, Any] = {
            "configurable": {
                "thread_id": active_id,
                "model": active_model,
                "temperature": temperature,
                "system_prompt": system_prompt,
            }
        }

        with st.chat_message("assistant"):
            try:
                run_and_render_turn(graph, prompt, run_config)
                if was_empty and st.session_state.get("draft_thread_id") == active_id:
                    st.session_state.pop("draft_thread_id", None)
            except Exception as exc:
                st.error(f"Error calling Gemini: {exc}")


if __name__ == "__main__":
    main()
