import os

from dotenv import load_dotenv

_SECRET_KEYS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "DATABASE_URL",
    "DATABASE_URL_POOLED",
    "NEON_DATABASE_URL",
    "GEMINI_MODEL",
)


def sync_streamlit_secrets() -> None:
    """Load .env and sync Streamlit Cloud secrets into os.environ (fail-safe locally)."""
    load_dotenv()
    try:
        import streamlit as st

        for key in _SECRET_KEYS:
            if not os.environ.get(key) and key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except Exception:
        pass
