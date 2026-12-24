# Architecture

Core LangGraph workflow (`backend.py` wiring, `nodes.py` logic):

```
Planner ──► local PDFs? ──yes──► Extract (RAG)
              │no                     ▲
              ▼                       │
        Fetch candidates              │
        arXiv + Semantic Scholar      │
        dedupe + triage ranking       │
              ▼                       │
        LLM selects 2-3 papers        │
              ▼                       │
        Human approval (interrupt) ───┘
              ▼
        Extract structured evidence (page citations)
              ▼
        Critic: missing fields? ──yes──► Rewrite queries ──► re-extract (max 3)
              │no
              ▼
        Comparison synthesis report
```

## Files

| Path | Role |
|---|---|
| `main.py` | Streamlit UI: query, human approval, results, downloads |
| `backend.py` | LangGraph graph wiring and checkpointer |
| `nodes.py` | Planner, fetch, selection, RAG extraction, critic, rewrite, comparison |
| `config.py` | Env/Secrets-driven model configuration, lazy client creation |
| `artifacts.py` | Triage ranking, BibTeX and evidence-CSV export (stdlib only, unit-tested) |
| `skills/autonomous-research-agent/` | Same workflow packaged as an agent skill (SKILL.md + search script) |
| `tests/` | Offline unit tests, no network or API key |
| `notebooks/` | Experiment notebooks |
| `examples/` | Sample papers and sample outputs |

## Design choices

- Human approval is a LangGraph interrupt, not a UI trick: the graph state pauses and resumes with the approved papers.
- Model choice is configuration, not code, because free-tier models are retired without notice.
- The skill form needs no hosted model: the buyer's agent is the reasoning engine and free academic APIs supply metadata.
