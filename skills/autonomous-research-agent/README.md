# Autonomous Research Agent — ML Paper Comparator

Most research tools summarise papers. This skill compares them as evidence: models, datasets, metrics, evaluation protocol and page-level citations, ending in a report, an evidence table and a BibTeX file you can reuse.

## How to use

Ask your agent, for example:

- "Compare deep learning architectures vs XGBoost on tabular datasets"
- "Do a literature review on PINNs for battery state-of-health forecasting"
- "Read these PDFs and compare the methods, datasets and results"
- "Find research gaps in conformal prediction under distribution shift"

Modes: quick scan, deep compare (default), PDF compare, gap finder. You approve the paper shortlist before deep extraction, so you stay in control of the sources.

## What you get

- A research plan and a scored shortlist with selection reasoning
- Structured extraction per paper: problem domain, novel architecture, models, datasets, metrics, protocol, conclusions, limitations, gaps — with page citations
- A comparison matrix, key claims with evidence, disagreements, and a bottom-line answer with evidence strength stated
- Artifacts where supported: `report.md`, `evidence-table.csv`, `references.bib`

## How it works

Discovery uses a bundled standard-library Python script (`scripts/search_papers.py`) that queries the free arXiv and Semantic Scholar APIs — no API key, no account, no hosted backend. It deduplicates and ranks candidates and exports BibTeX. Your agent does the reasoning, so there is no free-tier model dependency. Agensi research tools are optional and priced per run by Agensi, quoted before use.

Domain templates cover ML benchmark comparison, tabular ML, scientific ML/PINNs, and reliability under distribution shift.

## Honesty rules

No invented papers or metrics. Abstract-only sources are labelled abstract-only. Paywalls are respected. Missing fields are marked "Not reported" after a bounded re-search, never filled from guesswork.

Based on the open-source Autonomous-Research-Agent project by Subham Mohanty (MIT): https://github.com/subham-28/Autonomous-Research-Agent
