# Changelog

## 2026-12-24

- Fixed Streamlit Cloud 404: previous default free model `cohere/north-mini-code:free` was retired by OpenRouter. Default is now `z-ai/glm-5.3:free`, overridable via `RESEARCH_LLM_MODEL`.
- `config.py` now reads Streamlit Secrets as a fallback to environment variables.
- Pipeline failures show an actionable message instead of a raw traceback.
- Added missing `pypdf` dependency (required by PyPDFLoader).
- Repository reorganised: `notebooks/`, `examples/sample-papers/`, `examples/sample-outputs/`, `docs/` (architecture, deployment), `.streamlit/` config and secrets example.
- ML Paper Comparator upgrade: env-driven model config, triage ranking, evidence CSV and BibTeX downloads, additive evidence schema fields, agent skill package under `skills/`, offline tests, README. Core LangGraph logic unchanged.
