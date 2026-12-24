# Autonomous Research Agent — ML Paper Comparator

Most research tools summarise papers. This one compares them as evidence: which models were tested, on which datasets, with which metrics, under what protocol, with page-level citations — and where the claims break.

Built with LangGraph and Streamlit. Also packaged as an agent skill in [`skills/autonomous-research-agent/`](skills/autonomous-research-agent/) for Claude Code, Codex, Cursor and similar agents.

## How it works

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

1. **Plan** — the query is broken into research subtasks.
2. **Fetch** — candidates from arXiv and Semantic Scholar, deduplicated by title and ranked by a transparent triage score (query overlap, recency, citations, PDF availability).
3. **Human checkpoint** — the LLM proposes 2-3 papers with reasoning; you approve, remove or add before extraction. The graph pauses on a LangGraph interrupt.
4. **Extract** — each paper (or your uploaded PDFs) is chunked, embedded and retrieved against targeted queries; a structured schema captures problem domain, novel architecture, models, datasets, metrics, protocol, conclusions, limitations and gaps, each with page citations. Abstract-only fallback is labelled as such.
5. **Critic loop** — missing required fields trigger targeted re-search with rewritten queries, up to 3 retries, then fields are reported as missing rather than invented.
6. **Synthesise** — comparison matrix, key claims with evidence, disagreements, limitations, gaps and a bottom-line answer.

## Outputs

- Synthesis report (Markdown download)
- Evidence table (CSV, one row per paper)
- References (BibTeX)

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env   # add OPENROUTER_API_KEY
streamlit run main.py
```

Model choices are environment-driven (`RESEARCH_LLM_MODEL`, `RESEARCH_EMBEDDING_MODEL`), defaulting to the original free OpenRouter model, so the app survives a free model being retired. `SEMANTIC_SCHOLAR_API_KEY` is optional and only raises rate limits.

## Tests

```bash
python3 -m unittest discover -s tests
```

Offline tests cover triage ranking, BibTeX/CSV export and config defaults. No network or API key needed.

## Agent skill

`skills/autonomous-research-agent/` contains the same workflow as a `SKILL.md` package with a no-key standard-library search script, triage rubric, domain templates (ML benchmarks, tabular ML, SciML/PINNs, reliability under shift) and report template. In that form the buyer's own agent is the reasoning engine, so there is no hosted model dependency.

## Repository layout

```
main.py            Streamlit UI
backend.py         LangGraph wiring
nodes.py           Planner / fetch / select / extract / critic / compare
config.py          Model configuration (env vars or Streamlit Secrets)
artifacts.py       Triage ranking, BibTeX, evidence CSV
skills/            Agent-skill package (SKILL.md)
tests/             Offline unit tests
notebooks/         Experiment notebooks
examples/          Sample papers and outputs
docs/              Architecture and deployment notes
```

Deploying on Streamlit Cloud: see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Licence

MIT — see [LICENSE](LICENSE).
