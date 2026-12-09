import os
from pathlib import Path
import tempfile
import uuid

from dotenv import load_dotenv
import streamlit as st

load_dotenv()

# Sync Streamlit Cloud secrets into os.environ before importing agent or ingest (ignore locally if no secrets.toml)
try:
    for key in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "DATABASE_URL",
        "NEON_DATABASE_URL",
        "GEMINI_MODEL",
    ):
        if key not in os.environ and key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

from langchain_core.messages import AIMessage, HumanMessage
import psycopg

from agent import _extract_text, build_graph, get_postgres_url
from ingest import ingest_pdf

st.set_page_config(
    page_title="Agentic RAG Research & Analyst Assistant",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource
def get_compiled_graph():
    """Initialize and cache the compiled LangGraph agent with PostgresSaver."""
    return build_graph()


def list_persisted_threads() -> list[str]:
    """Fetch distinct thread_ids stored in the PostgresSaver checkpoints table."""
    try:
        db_url = get_postgres_url()
        with psycopg.connect(db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT DISTINCT thread_id FROM checkpoints ORDER BY thread_id DESC;"
                )
                return [row[0] for row in cur.fetchall() if row[0]]
    except Exception:
        return []


def init_session_state():
    """Ensure an active thread_id exists in Streamlit session state."""
    if "thread_id" not in st.session_state:
        existing_threads = list_persisted_threads()
        st.session_state.thread_id = (
            existing_threads[0] if existing_threads else f"thread-{uuid.uuid4().hex[:8]}"
        )


def render_sidebar():
    """Render PDF ingestion controls and the resumable session manager."""
    with st.sidebar:
        st.header("📄 Knowledge Base")

        uploaded_file = st.file_uploader("Upload a PDF document", type=["pdf"])
        if st.button("Index PDF", use_container_width=True, disabled=uploaded_file is None):
            if uploaded_file is not None:
                with st.spinner(f"Indexing {uploaded_file.name}..."):
                    tmp_path = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name
                        chunk_count = ingest_pdf(tmp_path, uploaded_file.name)
                        if chunk_count > 0:
                            st.success(f"Indexed {chunk_count} chunks from `{uploaded_file.name}`.")
                        else:
                            st.warning(f"No extractable text found in `{uploaded_file.name}`.")
                    except Exception as exc:
                        st.error(f"Failed to index PDF: {exc}")
                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            os.remove(tmp_path)

        if st.button("⚡ Load Sample Docs", use_container_width=True):
            sample_dir = Path("sample_docs")
            pdf_files = sorted(sample_dir.glob("*.pdf")) if sample_dir.is_dir() else []
            if not pdf_files:
                st.warning("No PDF files found in `sample_docs/`.")
            else:
                total_chunks = 0
                with st.spinner(f"Indexing {len(pdf_files)} sample PDF(s)..."):
                    try:
                        for pdf_path in pdf_files:
                            total_chunks += ingest_pdf(pdf_path, pdf_path.name)
                        st.success(
                            f"Indexed {total_chunks} chunks from {len(pdf_files)} sample document(s)."
                        )
                    except Exception as exc:
                        st.error(f"Error loading sample docs: {exc}")

        st.divider()
        st.header("💬 Resumable Sessions")

        if st.button("+ New Thread", use_container_width=True):
            st.session_state.thread_id = f"thread-{uuid.uuid4().hex[:8]}"
            st.rerun()

        persisted_threads = list_persisted_threads()
        active_thread = st.session_state.thread_id
        thread_options = [active_thread] + [
            t for t in persisted_threads if t != active_thread
        ]

        selected_thread = st.selectbox(
            "Switch Thread (Postgres)",
            options=thread_options,
            index=0,
        )
        if selected_thread != active_thread:
            st.session_state.thread_id = selected_thread
            st.rerun()


def main():
    init_session_state()
    render_sidebar()

    graph = get_compiled_graph()
    active_thread = st.session_state.thread_id
    config = {"configurable": {"thread_id": active_thread}}

    st.title("📊 Agentic RAG Research & Analyst Assistant")
    st.caption(f"Active Thread: `{active_thread}`")

    # Load persisted state from PostgresSaver
    state_snapshot = graph.get_state(config)
    state_values = state_snapshot.values if state_snapshot and state_snapshot.values else {}
    rolling_summary = (state_values.get("summary") or "").strip()
    history_messages = state_values.get("messages", [])

    if rolling_summary:
        with st.expander("📝 Rolling Summary (Active)", expanded=False):
            st.markdown(rolling_summary)

    # Render persisted conversation history
    for msg in history_messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(_extract_text(msg.content))
        elif isinstance(msg, AIMessage):
            text = _extract_text(msg.content).strip()
            if text:
                with st.chat_message("assistant"):
                    st.markdown(text)

    # Handle new user prompt with real-time graph streaming
    if prompt := st.chat_input("Ask about your PDFs, live web, calculations, or stock prices..."):
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            final_response = ""
            with st.status("Running agent workflow...", expanded=True) as status:
                try:
                    for update in graph.stream(
                        {"messages": [HumanMessage(content=prompt)]},
                        config=config,
                        stream_mode="updates",
                    ):
                        for node_name, node_output in update.items():
                            if node_name == "agent":
                                msgs = node_output.get("messages", [])
                                if msgs:
                                    last_msg = msgs[-1]
                                    tool_calls = getattr(last_msg, "tool_calls", None)
                                    if tool_calls:
                                        for tc in tool_calls:
                                            st.write(
                                                f"🔧 **Tool Call:** `{tc.get('name')}` "
                                                f"with `{tc.get('args')}`"
                                            )
                                    else:
                                        final_response = _extract_text(last_msg.content)
                                        st.write("✅ **Agent:** Generated final response.")
                            elif node_name == "tools":
                                for tm in node_output.get("messages", []):
                                    tool_name = getattr(tm, "name", "tool")
                                    preview = _extract_text(tm.content).strip().replace("\n", " ")
                                    if len(preview) > 180:
                                        preview = preview[:180] + "..."
                                    st.write(f"📥 **`{tool_name}` output:** {preview}")
                            elif node_name == "summarize":
                                st.write(
                                    "🗜️ **Memory Compression:** Summarized older turns and trimmed message history."
                                )
                    status.update(label="Completed", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Error", state="error", expanded=True)
                    st.error(f"Agent execution failed: {exc}")

            if final_response:
                st.markdown(final_response)


if __name__ == "__main__":
    main()