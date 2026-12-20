# Lumen

A clean, general-purpose AI assistant built with **LangGraph**, **Google Gemini**, **SQLite** persistent memory, and **Streamlit**.

## Project Structure

```text
Lumen/
├── app.py              # Streamlit UI (chat, streaming, thread switcher, graph inspector)
├── .env.example        # Environment variable template
├── .gitignore          # Keeps .env, .venv, and runtime data out of git
├── requirements.txt    # Python dependencies
├── Dockerfile          # Container build for Docker / AWS ECS Express Mode
├── .dockerignore       # Keeps .env, data/, and dev files out of Docker images
├── README.md           # Setup & learning guide
├── DEPLOYMENT.md       # Step-by-step Docker + AWS (ECR & ECS Express Mode) guide
├── src/
│   ├── __init__.py
│   ├── config.py       # Loads .env & creates cached ChatGoogleGenerativeAI clients
│   ├── state.py        # ChatState schema using the add_messages reducer
│   ├── nodes.py        # chatbot_node binding tools and calling Gemini
│   ├── tools.py        # @tool definitions (get_current_time, safe calculate)
│   ├── memory.py       # SQLite checkpointer (SqliteSaver -> data/checkpoints.db)
│   └── graph.py        # Builds & compiles ReAct StateGraph with ToolNode + conditional edges
└── data/
    └── checkpoints.db  # Created automatically at runtime (gitignored)
```

## Quick Setup (Windows PowerShell)

1. **Create and activate a virtual environment**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure your Gemini API key**
   ```powershell
   Copy-Item .env.example .env
   ```
   Open `.env` and replace `your_gemini_api_key_here` with your key from [Google AI Studio](https://aistudio.google.com/apikey).

4. **Run the app**
   ```powershell
   streamlit run app.py
   ```

## LangGraph Concepts Map

Read the files in this order to learn how the pieces fit together:

1. [`src/state.py`](src/state.py) — **State & Reducers:** Defines `ChatState` with `Annotated[list[BaseMessage], add_messages]` so new messages append instead of overwriting history.
2. [`src/config.py`](src/config.py) — **LLM Setup:** Initializes `ChatGoogleGenerativeAI` from `.env` and caches clients per `(model, temperature)`.
3. [`src/tools.py`](src/tools.py) — **Tools:** Defines `@tool` functions (`get_current_time` and an AST-based `calculate`) exported as `TOOLS`.
4. [`src/nodes.py`](src/nodes.py) — **Nodes & Runtime Config:** Binds `TOOLS` to Gemini, calls it with the conversation history, and reads `model`, `temperature`, and `system_prompt` from `config["configurable"]`.
5. [`src/memory.py`](src/memory.py) — **Checkpointing & Persistent Memory:** Uses `SqliteSaver` (`data/checkpoints.db`) to save, list, and delete conversation threads across restarts.
6. [`src/graph.py`](src/graph.py) — **Graph Compilation & Conditional Edges:** Wires `START -> chatbot`, routes via `tools_condition` to `ToolNode(TOOLS)` or `END`, and loops `tools -> chatbot`.
7. [`app.py`](app.py) — **Streaming & Tool Inspection UI:** Streams responses with `graph.stream(..., stream_mode=["messages", "updates"])`, displays live and persisted tool calls inside `st.status(...)`, reads history from SQLite via `graph.get_state(...)`, and caches the compiled graph with `@st.cache_resource`.

## Concepts Used in This Chatbot

### LangGraph & Agent Architecture
- **StateGraph** — Models the conversation as a directed graph of nodes and edges rather than a linear script (`src/graph.py`).
- **Typed State & Reducers** — `ChatState` uses `TypedDict` with `Annotated[list[BaseMessage], add_messages]` so each node appends messages instead of overwriting history (`src/state.py`).
- **ReAct Loop (Reason → Act → Observe)** — Gemini decides whether to answer directly or emit `tool_calls`, executes tools, reads the results, and loops until it can produce a final answer (`src/graph.py`).
- **Built-in `ToolNode` & `tools_condition`** — Automatically executes requested tools into `ToolMessage`s and routes `chatbot` either to `"tools"` or `END` via `add_conditional_edges`.
- **Multi-mode Streaming** — `graph.stream(..., stream_mode=["messages", "updates"])` streams token-by-token text (`"messages"`) alongside complete node state updates (`"updates"`) for clean tool-call visualization (`app.py`).
- **Persistent Checkpointing & Threads** — `SqliteSaver` saves every graph step to `data/checkpoints.db` keyed by `thread_id`, enabling multi-conversation switching, deletion, and persistence across restarts (`src/memory.py`, `app.py`).
- **Runtime Configuration (`RunnableConfig`)** — `model`, `temperature`, and `system_prompt` are passed dynamically per turn via `config["configurable"]` without recompiling the graph (`src/nodes.py`).
- **Graph Introspection** — `graph.get_graph().draw_mermaid()` renders the live compiled topology, and `graph.get_state(...)` reads saved thread history directly from checkpoints (`src/graph.py`, `app.py`).

### LangChain & Gemini Integration
- **Message Types** — Uses `SystemMessage`, `HumanMessage`, `AIMessage`, `AIMessageChunk`, and `ToolMessage` to represent the full turn lifecycle.
- **Ephemeral System Prompting** — Prepends `SystemMessage` only at LLM call time so it can be edited live in the sidebar and never duplicates in saved history (`src/nodes.py`).
- **Tool Calling & Schema Generation** — `@tool` turns typed, documented Python functions into tool schemas bound to `ChatGoogleGenerativeAI` with `.bind_tools(TOOLS)` (`src/tools.py`, `src/nodes.py`).
- **Content Block Normalization** — `extract_text` handles both plain string responses and structured content block lists from Gemini (`app.py`).

### Security & Python Patterns
- **Safe AST Math Evaluation** — `calculate` parses expressions with `ast.parse(..., mode="eval")` and walks an allowlist of operators, constants, and `math` functions with exponent/factorial limits instead of calling raw `eval` (`src/tools.py`).
- **Environment Variable Config** — `python-dotenv` loads `GOOGLE_API_KEY`, `GEMINI_MODEL`, and `GEMINI_TEMPERATURE` from `.env` with validation before calling the API (`src/config.py`).
- **Caching & Resource Reuse** — `@lru_cache` reuses Gemini clients per `(model, temperature)`, while `@st.cache_resource` keeps a single SQLite connection and compiled graph per Streamlit server (`src/config.py`, `app.py`).
- **SQLite Thread Safety** — Opens SQLite with `check_same_thread=False` so Streamlit worker reruns share the checkpointer safely (`src/memory.py`).

### Streamlit UI Patterns
- **Session State & Draft Threads** — Tracks `active_thread_id` and `draft_thread_id` so new empty chats are kept in memory until their first message is persisted (`app.py`).
- **Live & Persisted Tool Visualization** — Uses `st.status(...)` and `st.empty()` placeholders to show running tool calls/outputs live and reconstruct them collapsed when viewing chat history (`app.py`).
- **Dynamic Sidebar Controls** — Supports model selection/custom override, temperature slider, live system prompt editing, thread management, and the **Inspect LangGraph** expander (`app.py`).
- **Per-Browser Session Isolation** — Scopes `thread_id`s per browser using a persistent `lumen_user_id` cookie (`st.context.cookies` + `streamlit-cookies-controller`) so different browsers keep separate chat histories (`app.py`, `src/memory.py`).

## Deployment

See **[DEPLOYMENT.md](DEPLOYMENT.md)** for the full Docker Desktop + AWS deployment guide (Amazon ECR, Amazon ECS Express Mode, commands, cost breakdown, and security checklist).
