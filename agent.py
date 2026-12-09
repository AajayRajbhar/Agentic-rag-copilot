from functools import lru_cache
import os
from typing import Annotated, Literal, Optional, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from psycopg_pool import ConnectionPool

from config import list_secret_keys, sync_streamlit_secrets
from tools import TOOLS

sync_streamlit_secrets()

BASE_SYSTEM_PROMPT = """You are an Agentic RAG Research & Analyst Assistant.
You have access to four tools:
- search_documents: Search uploaded PDF documents in the PGVector knowledge base.
- web_search: Search the live web for recent information.
- calculate: Evaluate mathematical expressions safely.
- get_stock_price: Fetch current stock price and previous close via yfinance.

Rules for every response:
1. Always cite your sources explicitly. When using search_documents, include the exact [source, page] citation from the retrieved chunks. When using web_search, include the source URL. When using get_stock_price, state the ticker and figures returned by the tool.
2. Never fabricate citations, numbers, or tool outputs. If a tool returns no results or an error, state that clearly.
3. Use calculate for arithmetic or financial computations rather than doing math in your head."""


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    summary: str


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """Lazily initialize ChatGoogleGenerativeAI after syncing .env and Streamlit secrets."""
    sync_streamlit_secrets()
    api_key = (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        secret_keys = list_secret_keys()
        raise RuntimeError(
            "Missing GOOGLE_API_KEY or GEMINI_API_KEY. Set it in .env locally or in "
            "Streamlit Cloud Secrets (Manage app -> Settings -> Secrets). "
            f"Top-level keys found in st.secrets: {secret_keys}."
        )
    model = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    return ChatGoogleGenerativeAI(model=model, api_key=api_key)


@lru_cache(maxsize=1)
def get_llm_with_tools():
    """Return the tool-bound Gemini chat model."""
    return get_llm().bind_tools(TOOLS)


def __getattr__(name: str):
    if name == "llm":
        return get_llm()
    if name == "llm_with_tools":
        return get_llm_with_tools()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _extract_text(content: object) -> str:
    """Normalize LLM message content (str or list of blocks) into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def agent_node(state: AgentState) -> dict:
    """Invoke the tool-bound LLM with a citation-enforcing system prompt and running summary."""
    summary = (state.get("summary") or "").strip()
    system_prompt = BASE_SYSTEM_PROMPT
    if summary:
        system_prompt += f"\n\nSummary of earlier conversation:\n{summary}"

    messages = [SystemMessage(content=system_prompt)] + state["messages"]
    response = get_llm_with_tools().invoke(messages)
    return {"messages": [response]}


def summarize_node(state: AgentState) -> dict:
    """Summarize older conversation turns and trim all but the last 2 messages."""
    existing_summary = (state.get("summary") or "").strip()
    if existing_summary:
        prompt = (
            f"This is a summary of the conversation so far:\n{existing_summary}\n\n"
            "Extend the summary by taking into account the new messages above. "
            "Preserve key facts, tickers, calculations, and [source, page] citations."
        )
    else:
        prompt = (
            "Create a concise summary of the conversation above. "
            "Preserve key facts, tickers, calculations, and [source, page] citations."
        )

    messages_to_summarize = state["messages"][:-2]
    response = get_llm().invoke(messages_to_summarize + [HumanMessage(content=prompt)])
    new_summary = _extract_text(response.content)

    delete_messages = [
        RemoveMessage(id=m.id) for m in messages_to_summarize if m.id is not None
    ]
    return {"summary": new_summary, "messages": delete_messages}


def route_after_agent(state: AgentState) -> Literal["tools", "summarize", "__end__"]:
    """Route to tools if tool calls are present, summarize if >6 messages, else END."""
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    if len(state["messages"]) > 6:
        return "summarize"
    return END


def get_postgres_url(database_url: Optional[str] = None) -> str:
    """Resolve and normalize DATABASE_URL for psycopg_pool.ConnectionPool."""
    sync_streamlit_secrets()
    conn_str = (
        database_url
        or os.getenv("DATABASE_URL")
        or os.getenv("DATABASE_URL_POOLED")
        or os.getenv("NEON_DATABASE_URL")
    )
    if not conn_str:
        secret_keys = list_secret_keys()
        raise ValueError(
            "DATABASE_URL (or DATABASE_URL_POOLED / NEON_DATABASE_URL) must be set. "
            f"Top-level keys found in st.secrets: {secret_keys}."
        )
    if conn_str.startswith("postgresql+psycopg://"):
        conn_str = conn_str.replace("postgresql+psycopg://", "postgresql://", 1)
    elif conn_str.startswith("postgres://"):
        conn_str = conn_str.replace("postgres://", "postgresql://", 1)
    return conn_str


def build_graph(database_url: Optional[str] = None):
    """Build and compile the LangGraph StateGraph with PostgresSaver checkpointer."""
    get_llm()
    db_url = get_postgres_url(database_url)
    pool = ConnectionPool(
        conninfo=db_url,
        max_size=10,
        max_idle=120,
        max_lifetime=300,
        check=ConnectionPool.check_connection,
        kwargs={
            "autocommit": True,
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        },
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()

    builder = StateGraph(AgentState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("summarize", summarize_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tools": "tools",
            "summarize": "summarize",
            END: END,
        },
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("summarize", END)

    return builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    graph = build_graph()
    print("LangGraph agent compiled and PostgresSaver checkpointer initialized successfully.")