"""Runtime configuration.

Model choices live here, driven by environment variables, so the app does
not depend on one free-tier model staying available. Nothing is instantiated
at import time: importing this module never requires an API key.

Environment variables:
    OPENROUTER_API_KEY      Required to run the LLM and embeddings.
    RESEARCH_LLM_MODEL      Primary chat model id.
    RESEARCH_LLM_MODELS     Comma-separated fallback model ids, tried in order
                            when a provider rate-limits (429) or errors.
    RESEARCH_EMBEDDING_MODEL Embedding model id (default: text-embedding-3-small).
    RESEARCH_EMBEDDING_BASE_URL Embedding API base (default: OpenRouter).
    SEMANTIC_SCHOLAR_API_KEY Optional; raises Semantic Scholar rate limits.
"""

import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional; real env vars still work
    pass

DEFAULT_LLM_MODEL = "z-ai/glm-5.3:free"  # verified in OpenRouter catalog 2026-12-24; previous cohere/north-mini-code:free was retired (404)
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"  # free on OpenRouter, verified 2026-12-24; previous text-embedding-3-small needs credits
DEFAULT_EMBEDDING_BASE_URL = "https://openrouter.ai/api/v1"

# Free providers rate-limit (429) and retire models without notice, so the
# request carries an ordered fallback list and OpenRouter tries the next
# model on error. Verified in the OpenRouter catalog on 2026-12-24.
# OpenRouter rejects a models array with more than 3 items.
DEFAULT_FALLBACK_MODELS = [
    "z-ai/glm-5.3:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
]

_llm = None
_embeddings = None


def _setting(name, default=""):
    """Environment first, then Streamlit Secrets when running on Streamlit Cloud."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        import streamlit as st

        return str(st.secrets.get(name, default))
    except Exception:
        return default


def llm_model() -> str:
    return _setting("RESEARCH_LLM_MODEL", DEFAULT_LLM_MODEL)


def llm_models() -> list:
    """Ordered fallback list: primary model first, then configured fallbacks."""
    configured = _setting("RESEARCH_LLM_MODELS")
    models = [m.strip() for m in configured.split(",") if m.strip()] if configured else list(DEFAULT_FALLBACK_MODELS)
    primary = llm_model()
    return ([primary] + [m for m in models if m != primary])[:3]


def _require_api_key() -> str:
    api_key = _setting("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add "
            "your key, or set RESEARCH_LLM_MODEL to a model your key can access."
        )
    return api_key


def get_llm():
    """Return the shared chat model, creating it on first use."""
    global _llm
    if _llm is None:
        _require_api_key()
        from langchain_openrouter import ChatOpenRouter

        _llm = ChatOpenRouter(model=llm_model(), temperature=0, model_kwargs={"models": llm_models()})
    return _llm


def get_embeddings():
    """Return the shared embedding model, creating it on first use."""
    global _embeddings
    if _embeddings is None:
        from langchain_openai import OpenAIEmbeddings

        _embeddings = OpenAIEmbeddings(
            model=_setting("RESEARCH_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            api_key=_require_api_key(),
            base_url=_setting("RESEARCH_EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_BASE_URL),
        )
    return _embeddings
