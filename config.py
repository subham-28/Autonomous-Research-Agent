"""Runtime configuration.

Model choices live here, driven by environment variables, so the app does
not depend on one free-tier model staying available. Nothing is instantiated
at import time: importing this module never requires an API key.

Environment variables:
    GOOGLE_API_KEY          Preferred LLM provider (Gemini free tier, strongest
                            free quality/limits). Also used for embeddings.
    GROQ_API_KEY            Second provider (GPT-OSS 120B free tier).
    OPENROUTER_API_KEY      Last-resort provider and fallback embeddings.
    At least one of the three keys is required. Providers are tried in the
    order above and fall back automatically on rate limits or errors, so a
    single free tier running out does not stop the pipeline.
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
DEFAULT_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-8b:free"  # free on OpenRouter, verified 2026-12-24; previous text-embedding-3-small needs credits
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
            "No LLM API key is set. Add GOOGLE_API_KEY (recommended, free at "
            "aistudio.google.com), GROQ_API_KEY, or OPENROUTER_API_KEY to .env "
            "or Streamlit Secrets."
        )
    return api_key


def _chat_models():
    """Configured chat models in priority order: Gemini, Groq, OpenRouter."""
    models = []
    google_key = _setting("GOOGLE_API_KEY") or _setting("GEMINI_API_KEY")
    if google_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        models.append(ChatGoogleGenerativeAI(
            model=_setting("RESEARCH_GEMINI_MODEL", "gemini-3.5-flash-lite"),
            google_api_key=google_key, temperature=0))
    groq_key = _setting("GROQ_API_KEY")
    if groq_key:
        from langchain_groq import ChatGroq

        models.append(ChatGroq(
            model=_setting("RESEARCH_GROQ_MODEL", "openai/gpt-oss-120b"),
            api_key=groq_key, temperature=0))
    if _setting("OPENROUTER_API_KEY") and not models:
        # OpenRouter free chat models retire/rate-limit often and mask real
        # errors, so it is chat provider only when nothing else is configured.
        # Its key is still used for embedding fallback in get_embeddings().
        from langchain_openrouter import ChatOpenRouter

        models.append(ChatOpenRouter(
            model=llm_model(), temperature=0, model_kwargs={"models": llm_models()}))
    if not models:
        _require_api_key()  # raises with setup instructions
    return models


def _with_fallbacks(runnables):
    # Retry transient 429s with backoff first, then fall back across providers.
    retried = [r.with_retry(stop_after_attempt=3, wait_exponential_jitter=True) for r in runnables]
    return retried[0].with_fallbacks(retried[1:]) if len(retried) > 1 else retried[0]


def get_llm():
    """Chat model with automatic provider fallback on rate limits/errors."""
    global _llm
    if _llm is None:
        _llm = _with_fallbacks(_chat_models())
    return _llm


def get_structured_llm(schema):
    """Structured-output model with the same provider fallback chain.

    Groq's GPT-OSS models ignore forced tool choice and its JSON mode
    rejects prompts without the word "json", so Groq is excluded from the
    structured chain and kept as plain-call fallback only. Gemini handles
    structured output; if no structured-capable provider is configured,
    fall back to all providers so the error stays visible.
    """
    models = _chat_models()
    structured = [m for m in models if type(m).__name__ != "ChatGroq"]
    return _with_fallbacks([m.with_structured_output(schema) for m in (structured or models)])


class _FallbackEmbeddings:
    """Try the primary embedding model; on quota/error use the fallback.

    Note: vectors from the two models live in different spaces, so a single
    vector store must use one model consistently. The fallback therefore
    applies per embed_documents/embed_query call, and extraction builds a
    fresh store per paper, so consistency holds within each store.
    """

    def __init__(self, primary, *fallbacks):
        self._models = [primary, *fallbacks]
        self._index = 0

    def _call(self, method, arg):
        last = None
        while self._index < len(self._models):
            try:
                return getattr(self._models[self._index], method)(arg)
            except Exception as exc:  # quota, degraded endpoint, format
                last = exc
                self._index += 1
        raise last

    def embed_documents(self, texts):
        return self._call("embed_documents", texts)

    def embed_query(self, text):
        return self._call("embed_query", text)


class _LocalHashEmbeddings:
    """Dependency-free hashing embeddings: last resort when every API
    embedding provider is down or out of quota. Quality is below real
    embedding models, but extraction still completes."""

    def __init__(self, dim=384):
        self._dim = dim

    def _embed(self, text):
        import hashlib, math, re
        vec = [0.0] * self._dim
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(token.encode()).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            vec[idx] += 1.0 if digest[4] % 2 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


def get_embeddings():
    """Return the shared embedding model, creating it on first use."""
    global _embeddings
    if _embeddings is None:
        google_key = _setting("GOOGLE_API_KEY") or _setting("GEMINI_API_KEY")
        if google_key and not _setting("RESEARCH_EMBEDDING_MODEL") and _setting("OPENROUTER_API_KEY"):
            # Gemini embedding quota exhausts quickly on the free tier, so
            # fall back to the free OpenRouter embedding model on error.
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            from langchain_openai import OpenAIEmbeddings

            _embeddings = _FallbackEmbeddings(
                GoogleGenerativeAIEmbeddings(
                    model="models/gemini-embedding-001", google_api_key=google_key),
                OpenAIEmbeddings(
                    model=DEFAULT_EMBEDDING_MODEL,
                    api_key=_setting("OPENROUTER_API_KEY"),
                    base_url=DEFAULT_EMBEDDING_BASE_URL,
                    check_embedding_ctx_length=False),
                _LocalHashEmbeddings(),
            )
        elif google_key and not _setting("RESEARCH_EMBEDDING_MODEL"):
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            _embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001", google_api_key=google_key)
        else:
            from langchain_openai import OpenAIEmbeddings

            _embeddings = OpenAIEmbeddings(
                model=_setting("RESEARCH_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
                api_key=_require_api_key(),
                base_url=_setting("RESEARCH_EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_BASE_URL),
                check_embedding_ctx_length=False,
            )
    return _embeddings


def configured_providers() -> list:
    """Provider names with a key configured, in priority order (no key values)."""
    providers = []
    if _setting("GOOGLE_API_KEY") or _setting("GEMINI_API_KEY"):
        providers.append("Gemini")
    if _setting("GROQ_API_KEY"):
        providers.append("Groq")
    if _setting("OPENROUTER_API_KEY"):
        providers.append("OpenRouter (embeddings)" if providers else "OpenRouter")
    return providers
