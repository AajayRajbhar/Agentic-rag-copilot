import argparse
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
import psycopg
from pypdf import PdfReader

COLLECTION_NAME = "agentic_rag_docs"
EMBEDDING_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
_SECRET_KEYS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DATABASE_URL",
    "NEON_DATABASE_URL",
    "GEMINI_MODEL",
)


def sync_streamlit_secrets() -> None:
    """Sync Streamlit Cloud secrets into os.environ when available (no-op locally)."""
    try:
        import streamlit as st

        for key in _SECRET_KEYS:
            if key not in os.environ and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass


load_dotenv()
sync_streamlit_secrets()


def get_connection_string(connection_string: Optional[str] = None) -> str:
    """Resolve and normalize the PostgreSQL connection string for psycopg3."""
    conn_str = connection_string or os.getenv("DATABASE_URL") or os.getenv("NEON_DATABASE_URL")
    if not conn_str:
        raise ValueError(
            "Database connection string not found. Set DATABASE_URL (or NEON_DATABASE_URL) "
            "in your environment or pass connection_string explicitly."
        )

    # Normalize postgres:// or postgresql:// to postgresql+psycopg:// for SQLAlchemy / PGVector
    if conn_str.startswith("postgres://"):
        conn_str = conn_str.replace("postgres://", "postgresql+psycopg://", 1)
    elif conn_str.startswith("postgresql://") and "+psycopg" not in conn_str:
        conn_str = conn_str.replace("postgresql://", "postgresql+psycopg://", 1)

    return conn_str


def test_db_connection(connection_string: Optional[str] = None) -> bool:
    """Verify PostgreSQL connectivity and ensure the pgvector extension is available."""
    raw_conn_str = (
        connection_string or os.getenv("DATABASE_URL") or os.getenv("NEON_DATABASE_URL")
    )
    if not raw_conn_str:
        raise ValueError("DATABASE_URL or NEON_DATABASE_URL must be set.")

    # psycopg.connect expects postgresql:// (without +psycopg driver prefix)
    psycopg_conn_str = raw_conn_str.replace("postgresql+psycopg://", "postgresql://", 1)
    if psycopg_conn_str.startswith("postgres://"):
        psycopg_conn_str = psycopg_conn_str.replace("postgres://", "postgresql://", 1)

    with psycopg.connect(psycopg_conn_str) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector';")
            has_vector = cur.fetchone() is not None
            if not has_vector:
                raise RuntimeError(
                    "Connected to PostgreSQL, but the 'vector' (pgvector) extension is not enabled. "
                    "Run 'CREATE EXTENSION IF NOT EXISTS vector;' on your Neon database."
                )
    return True


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize the Gemini embedding model."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)


def get_vector_store(
    connection_string: Optional[str] = None,
    collection_name: str = COLLECTION_NAME,
) -> PGVector:
    """Return a configured PGVector store instance."""
    conn_str = get_connection_string(connection_string)
    embeddings = get_embeddings()
    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=conn_str,
        use_jsonb=True,
    )


def extract_and_chunk_pdf(file_path: str | Path, source_name: str) -> list[Document]:
    """Extract text per page from a PDF and split into overlapping chunks with metadata."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    reader = PdfReader(str(path))
    page_docs: list[Document] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        page_docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": source_name,
                    "page": page_num,
                },
            )
        )

    if not page_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(page_docs)


def ingest_pdf(
    file_path: str | Path,
    source_name: str,
    connection_string: Optional[str] = None,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Extract, chunk, embed, and store a PDF in PGVector. Returns the number of chunks stored."""
    chunks = extract_and_chunk_pdf(file_path=file_path, source_name=source_name)
    if not chunks:
        return 0

    vector_store = get_vector_store(
        connection_string=connection_string,
        collection_name=collection_name,
    )
    vector_store.add_documents(chunks)
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test Neon PGVector connectivity or ingest a PDF.")
    parser.add_argument("--test-db", action="store_true", help="Test PostgreSQL + pgvector connectivity.")
    parser.add_argument("--pdf", type=str, help="Path to a PDF file to ingest.")
    parser.add_argument("--source", type=str, help="Source name metadata for the PDF.")
    args = parser.parse_args()

    if args.test_db:
        test_db_connection()
        print("Database connection and pgvector extension verified successfully.")

    if args.pdf:
        src = args.source or Path(args.pdf).name
        count = ingest_pdf(args.pdf, src)
        print(f"Ingested {count} chunks from '{src}' into collection '{COLLECTION_NAME}'.")