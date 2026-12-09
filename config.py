from collections.abc import Mapping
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


def _lookup_secret(secrets_obj: Mapping, key: str) -> str:
    """Look up a secret at top level or inside one-level nested TOML sections."""
    if key in secrets_obj:
        val = secrets_obj[key]
        if not isinstance(val, Mapping):
            return str(val).strip()

    for section_val in secrets_obj.values():
        if isinstance(section_val, Mapping) and key in section_val:
            val = section_val[key]
            if not isinstance(val, Mapping):
                return str(val).strip()

    return ""


def sync_streamlit_secrets() -> None:
    """Load .env and sync Streamlit Cloud secrets into os.environ (fail-safe locally)."""
    load_dotenv()
    try:
        import streamlit as st

        for key in _SECRET_KEYS:
            if not os.environ.get(key):
                val = _lookup_secret(st.secrets, key)
                if val:
                    os.environ[key] = val
    except Exception:
        pass


def list_secret_keys() -> list[str]:
    """Return top-level key names found in st.secrets (never values) for diagnostics."""
    try:
        import streamlit as st

        return [str(k) for k in st.secrets.keys()]
    except Exception:
        return []
