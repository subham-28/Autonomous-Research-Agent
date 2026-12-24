---
name: autonomous-research-agent
description: "Use when the user asks to compare ML/AI papers, review literature on a model or method, extract models/datasets/metrics from papers or PDFs, find research gaps, or produce a cited evidence table, BibTeX file and synthesis report from arXiv and Semantic Scholar sources."
---

# Autonomous Research Agent — ML Paper Comparator

Most research tools summarise papers. This skill compares them as evidence: which models were tested, on which datasets, with which metrics, under what protocol, with page-level citations, and where the claims break.

Run the workflow in order: plan, search, triage with human approval, extract, critic-check, synthesise. Produce reusable artifacts, not just chat text: a Markdown report, an evidence table (CSV or Markdown table) and a BibTeX file when your environment supports files.

Based on the open-source Autonomous-Research-Agent project by Subham Mohanty (MIT licence): https://github.com/subham-28/Autonomous-Research-Agent

## Modes

Pick the mode from the request; ask only if genuinely ambiguous.

- **Quick scan** — "what's out there on X": search, triage, shortlist with abstracts and scores. No deep extraction.
- **Deep compare** (default) — full workflow on 2-3 approved papers, with evidence table and synthesis.
- **PDF compare** — user provides PDFs; skip search, extract and compare directly.
- **Gap finder** — deep compare plus a ranked list of research gaps, each tied to a limitation or future-work statement in a named paper.

## Inputs to collect first

1. The research question, in the user's own words.
2. Scope limits if any: year range, domain, number of papers (default 2-3 for deep extraction).
3. Any local PDFs. Provided PDFs are primary sources.

If the question is too broad to search (for example "research AI"), ask one narrowing question first.

## Procedure

### 1. Plan

Break the question into 3-6 subtasks: comparison criteria, benchmark papers to find, datasets and metrics to extract, limitations and gaps to check. Pick the matching template in `references/domain-templates.md` (ML benchmark, tabular ML, scientific ML/PINNs, reliability under shift) and show the plan briefly.

### 2. Search

Prefer, in order:

1. The bundled script, when you can run Python: `python3 scripts/search_papers.py "<query>" --out candidates.json --bibtex references.bib`. It queries the free arXiv and Semantic Scholar APIs (no key required), deduplicates by title, ranks candidates with a transparent heuristic, and writes JSON plus BibTeX. Tell the user it makes network calls to those two academic APIs before running it.
2. Agensi research tools if available (for example Perplexity, Exa or Tavily with citations, page and PDF fetching). Quote the per-run price first and stay within the budget the user approved.
3. Your own web search, targeting arXiv and Semantic Scholar.
4. If nothing is available, ask for paper titles, links or PDFs. Never invent papers.

Free APIs rate-limit. If a source returns 429 or fails, back off, note the failure in the report, and continue with the remaining sources. A smaller honest candidate set beats a fabricated complete one.

### 3. Triage and human approval (required checkpoint)

Score candidates with `references/triage-rubric.md`: relevance, evidence type, comparability, recency, accessibility. Present the top 2-3 with scores, selection reasoning and abstracts. Keep at least one paper that disagrees with or limits the others when one exists.

Stop and wait for the user to approve, remove or add papers. Skip this checkpoint only if the user explicitly said to proceed without review.

### 4. Extract structured evidence

For each approved paper, extract the fields in `references/extraction-schema.md` plus the domain-template fields. Rules:

- Extract only what the source states. Missing field = "Not reported". Never guess.
- Page citation on every model, dataset, metric and major claim: `XGBoost (Page 4)`.
- Abstract-only access must be labelled "abstract-only". Never present abstract claims as full-text findings.
- Optimizers and datasets do not belong in the models list.
- Respect paywalls: open-access versions or user-provided PDFs only.
- Record evaluation protocol honestly: baselines tuned or not, variance/seeds reported or not, compute cost if stated.

### 5. Critic check and self-correction

Check each extraction for missing required fields: title, authors, problem domain, models, datasets, metrics, main conclusion.

- Missing field + full text available: re-search the paper with targeted queries ("we evaluate on the following datasets", "evaluation metrics", "limitations").
- Maximum 3 retries, then "Not reported".
- Also flag red flags from the triage rubric: single small dataset, no variance, abstract claims the tables do not support.

### 6. Synthesise and deliver artifacts

Use `references/report-template.md`. The report must include:

1. Comparison matrix: papers × models, datasets, metrics, conclusion, with page citations.
2. Key claims and evidence, each mapped to a paper and page.
3. Agreements, disagreements and likely reasons (datasets, metrics, protocol, tuning).
4. Limitations, including limits of this review: paper count, abstract-only sources, source failures.
5. Research gaps ranked by how directly a paper states them.
6. Bottom line answering the original question, with evidence strength stated plainly.

Report rules:
- Identify every paper by title, first author and year; never only as "Paper 1".
- Use "guarantee", "guaranteed" or "provably" only for proved results, with their assumptions stated; otherwise write "empirically observed" or "reported".
- Flag metric values that make a method impractical in its setting instead of quoting them neutrally.
- If papers differ in task, data type or protocol, state they are not directly comparable; do not rank across incomparable settings.
- Write "not reported" for absent information (variance, seeds, compute) instead of guessing.
- No generic future-work sentences; tie the bottom line to the specific numbers extracted.
- Extract up to 5 headline PERFORMANCE results per paper (values, win rates, margins, page citations; never dataset sizes or sample counts) and quote them in key claims and the bottom line; if a paper reports no performance numbers, say so.
- Search results tables and dataset lists specifically; list all datasets individually, or name the benchmark suite with its count.
- Do not add a guarantee note when the topic has no formal guarantees at stake.

Deliver, when files are supported: `report.md`, `evidence-table.csv` (one row per paper, schema fields as columns) and `references.bib`. In chat-only environments, present the same content as Markdown tables.

## Why this scales without paid APIs

The buyer's own agent is the reasoning engine, so there is no hosted model to pay for or rate-limit. Discovery uses free academic APIs with backoff and graceful degradation; Agensi research tools are an optional paid upgrade the buyer approves per run. Nothing in this skill requires the creator's servers, keys or accounts, so quality does not depend on a free-tier model staying available.

## Guardrails

- Never invent a paper, author, result, metric or page number.
- Never ask for API keys or passwords. The bundled script needs none.
- Short attributed quotes only; summarise in your own words.
- State uncertainty plainly. A small honest report beats a confident fabricated one.
