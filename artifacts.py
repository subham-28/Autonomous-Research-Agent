"""Candidate ranking and export helpers.

Pure standard-library functions with no network or LLM calls, so they can be
unit-tested offline. Ranking is a transparent triage heuristic that supports
the existing LLM selection and human approval; it does not replace either.
"""

import csv
import io
import math
import re
from datetime import datetime, timezone


def _terms(query):
    return [t for t in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(t) > 2]


def triage_score(paper, query, current_year=None):
    """Score a candidate paper for human triage. Higher is more promising."""
    current_year = current_year or datetime.now(timezone.utc).year
    terms = _terms(query)
    title = (paper.get("title") or "").lower()
    abstract = (paper.get("abstract") or "").lower()
    overlap = sum(2.0 if t in title else 1.0 if t in abstract else 0.0 for t in terms)
    relevance = overlap / max(len(terms), 1)
    year = paper.get("year")
    recency = max(0.0, 1.0 - (current_year - year) / 10.0) if year else 0.0
    citations = paper.get("citation_count") or 0
    citation_signal = min(math.log10(citations + 1) / 3.0, 1.0)
    pdf_bonus = 0.5 if paper.get("url") else 0.0
    return round(relevance * 3 + recency + citation_signal + pdf_bonus, 3)


def rank_candidates(papers, query):
    """Attach triage_score to each candidate and return them best-first."""
    for paper in papers:
        paper["triage_score"] = triage_score(paper, query)
    return sorted(papers, key=lambda p: p["triage_score"], reverse=True)


def _bibtex_key(paper):
    authors = paper.get("authors") or []
    first_author = authors[0].split()[-1].lower() if authors else "unknown"
    words = re.findall(r"[a-z0-9]+", (paper.get("title") or "").lower())
    return f"{first_author}{paper.get('year') or 'nd'}{words[0] if words else 'paper'}"


def papers_to_bibtex(papers):
    entries = []
    for paper in papers:
        authors = " and ".join(paper.get("authors") or []) or "Unknown"
        lines = [
            f"@article{{{_bibtex_key(paper)},",
            f"  title = {{{paper.get('title', 'Untitled')}}},",
            f"  author = {{{authors}}},",
        ]
        if paper.get("year"):
            lines.append(f"  year = {{{paper['year']}}},")
        if paper.get("url"):
            lines.append(f"  url = {{{paper['url']}}},")
        lines.append("}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries) + ("\n" if entries else "")


EVIDENCE_FIELDS = [
    "title", "authors", "publication_year", "problem_domain",
    "novel_architecture_proposed", "models_evaluated", "datasets_used",
    "evaluation_metrics", "evaluation_protocol", "variance_reported",
    "compute_cost", "evidence_level", "main_conclusion", "key_limitations",
    "research_gap_addressed", "future_research_gaps", "code_repository_url",
    "key_citations",
]


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value)
    return str(value)


def summaries_to_csv(summaries):
    """Evidence table: one row per extracted paper, schema fields as columns."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=EVIDENCE_FIELDS)
    writer.writeheader()
    for summary in summaries:
        writer.writerow({field: _cell(getattr(summary, field, "")) for field in EVIDENCE_FIELDS})
    return buffer.getvalue()
