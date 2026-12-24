#!/usr/bin/env python3
"""Search arXiv and Semantic Scholar for candidate papers. No API key required.

Uses only the Python standard library. Network access goes to exactly two
public academic APIs:
  - export.arxiv.org (arXiv Atom API)
  - api.semanticscholar.org (Semantic Scholar Graph API)

An optional SEMANTIC_SCHOLAR_API_KEY environment variable is used if the
user has already set one; the script never asks for credentials.

Outputs a deduplicated, ranked candidates JSON file and, optionally, a
BibTeX file. Ranking is a transparent heuristic (query-term overlap,
open-access PDF availability, recency, citation count) meant to support
human triage, not replace it.
"""

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"
USER_AGENT = "autonomous-research-agent-skill/2.0 (academic literature search)"
ATOM = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def http_get(url, headers=None, retries=3):
    """GET with exponential backoff on 429/5xx. Returns bytes or raises."""
    delay = 3
    last_error = None
    for attempt in range(retries):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code not in (429, 500, 502, 503) or attempt == retries - 1:
                raise
        except urllib.error.URLError as error:
            last_error = error
            if attempt == retries - 1:
                raise
        time.sleep(delay)
        delay *= 3
    raise last_error  # pragma: no cover


def clean(text):
    return re.sub(r"\s+", " ", (text or "")).strip()


def parse_arxiv(xml_bytes):
    papers = []
    root = ET.fromstring(xml_bytes)
    for entry in root.findall("atom:entry", ATOM):
        title = clean(entry.findtext("atom:title", "", ATOM))
        if not title:
            continue
        published = entry.findtext("atom:published", "", ATOM)
        pdf_url = ""
        for link in entry.findall("atom:link", ATOM):
            if link.get("title") == "pdf" or (link.get("href") or "").endswith(".pdf"):
                pdf_url = link.get("href") or ""
        papers.append({
            "title": title,
            "authors": [clean(a.findtext("atom:name", "", ATOM)) for a in entry.findall("atom:author", ATOM)],
            "year": int(published[:4]) if published[:4].isdigit() else None,
            "abstract": clean(entry.findtext("atom:summary", "", ATOM)),
            "source": "arXiv",
            "url": clean(entry.findtext("atom:id", "", ATOM)),
            "pdf_url": pdf_url,
            "citation_count": None,
        })
    return papers


def parse_semantic_scholar(payload):
    papers = []
    for item in payload.get("data", []) or []:
        title = clean(item.get("title"))
        if not title or not item.get("abstract"):
            continue
        open_pdf = item.get("openAccessPdf") or {}
        papers.append({
            "title": title,
            "authors": [clean(a.get("name")) for a in item.get("authors", []) if a.get("name")],
            "year": item.get("year"),
            "abstract": clean(item.get("abstract")),
            "source": "Semantic Scholar",
            "url": item.get("url") or "",
            "pdf_url": open_pdf.get("url") or "",
            "citation_count": item.get("citationCount"),
        })
    return papers


def search_arxiv(query, max_results):
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
    })
    return parse_arxiv(http_get(f"{ARXIV_API}?{params}"))


def search_semantic_scholar(query, max_results):
    params = urllib.parse.urlencode({
        "query": query,
        "limit": max_results,
        "fields": "title,abstract,url,year,openAccessPdf,authors,citationCount",
    })
    headers = {}
    api_key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
    if api_key:
        headers["x-api-key"] = api_key
    payload = json.loads(http_get(f"{S2_API}?{params}", headers=headers).decode("utf-8"))
    return parse_semantic_scholar(payload)


def normalise_title(title):
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def score(paper, query_terms, current_year):
    """Transparent triage heuristic. Higher is more worth a human look."""
    title = paper["title"].lower()
    abstract = paper["abstract"].lower()
    overlap = sum(2.0 if term in title else 1.0 if term in abstract else 0.0 for term in query_terms)
    relevance = overlap / max(len(query_terms), 1)
    recency = 0.0
    if paper.get("year"):
        recency = max(0.0, 1.0 - (current_year - paper["year"]) / 10.0)
    citations = paper.get("citation_count") or 0
    citation_signal = min(math.log10(citations + 1) / 3.0, 1.0)
    pdf_bonus = 0.5 if paper.get("pdf_url") else 0.0
    return round(relevance * 3 + recency + citation_signal + pdf_bonus, 3)


def deduplicate_and_rank(papers, query, year_from=None):
    query_terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    current_year = datetime.now(timezone.utc).year
    seen = {}
    for paper in papers:
        if year_from and paper.get("year") and paper["year"] < year_from:
            continue
        key = normalise_title(paper["title"])
        existing = seen.get(key)
        # Prefer the record with a PDF link and citation data.
        if existing is None or (paper.get("pdf_url") and not existing.get("pdf_url")):
            seen[key] = paper
    ranked = list(seen.values())
    for paper in ranked:
        paper["triage_score"] = score(paper, query_terms, current_year)
    ranked.sort(key=lambda p: p["triage_score"], reverse=True)
    return ranked


def bibtex_key(paper):
    first_author = (paper["authors"][0].split()[-1] if paper["authors"] else "unknown").lower()
    first_word = re.findall(r"[a-z0-9]+", paper["title"].lower())
    return f"{first_author}{paper.get('year') or 'nd'}{first_word[0] if first_word else 'paper'}"


def to_bibtex(papers):
    entries = []
    for paper in papers:
        authors = " and ".join(paper["authors"]) or "Unknown"
        lines = [
            f"@article{{{bibtex_key(paper)},",
            f"  title = {{{paper['title']}}},",
            f"  author = {{{authors}}},",
        ]
        if paper.get("year"):
            lines.append(f"  year = {{{paper['year']}}},")
        if paper.get("url"):
            lines.append(f"  url = {{{paper['url']}}},")
        lines.append("}")
        entries.append("\n".join(lines))
    return "\n\n".join(entries) + "\n"


def self_test():
    sample_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <title>Tabular Deep Learning Benchmarks</title>
    <summary>We compare FT-Transformer and XGBoost on tabular datasets.</summary>
    <published>2024-01-02T00:00:00Z</published>
    <author><name>Ada Lovelace</name></author>
    <link title="pdf" href="https://arxiv.org/pdf/2401.00001"/>
  </entry>
</feed>"""
    arxiv_papers = parse_arxiv(sample_xml)
    assert len(arxiv_papers) == 1 and arxiv_papers[0]["year"] == 2024
    s2_papers = parse_semantic_scholar({"data": [{
        "title": "Tabular Deep Learning Benchmarks",
        "abstract": "Duplicate record without a PDF.",
        "url": "https://example.org/paper",
        "year": 2024,
        "authors": [{"name": "Ada Lovelace"}],
        "citationCount": 42,
        "openAccessPdf": None,
    }]})
    ranked = deduplicate_and_rank(arxiv_papers + s2_papers, "tabular deep learning xgboost")
    assert len(ranked) == 1, "duplicate titles must collapse to one record"
    assert ranked[0]["pdf_url"], "the record with a PDF link should win deduplication"
    assert "@article{lovelace2024tabular," in to_bibtex(ranked)
    print("self-test passed: parsing, deduplication, ranking and BibTeX export work offline.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", help="Research query, e.g. 'tabular deep learning vs XGBoost'")
    parser.add_argument("--max", type=int, default=8, help="Max results per source (default 8)")
    parser.add_argument("--year-from", type=int, default=None, help="Drop papers older than this year")
    parser.add_argument("--out", default="candidates.json", help="Output JSON path")
    parser.add_argument("--bibtex", default=None, help="Optional BibTeX output path")
    parser.add_argument("--self-test", action="store_true", help="Run offline parser tests and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        self_test()
        return 0
    if not args.query:
        parser.error("a query is required unless --self-test is used")

    papers, failures = [], []
    for name, search in (("arXiv", search_arxiv), ("Semantic Scholar", search_semantic_scholar)):
        try:
            found = search(args.query, args.max)
            print(f"{name}: {len(found)} candidates", file=sys.stderr)
            papers.extend(found)
        except Exception as error:  # keep going with the other source
            failures.append(f"{name}: {error}")
            print(f"{name} failed ({error}); continuing with remaining sources.", file=sys.stderr)
        time.sleep(1)  # be polite to free academic APIs

    ranked = deduplicate_and_rank(papers, args.query, year_from=args.year_from)
    output = {
        "query": args.query,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_failures": failures,
        "candidates": ranked,
    }
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {len(ranked)} ranked candidates to {args.out}", file=sys.stderr)

    if args.bibtex:
        with open(args.bibtex, "w", encoding="utf-8") as handle:
            handle.write(to_bibtex(ranked))
        print(f"Wrote BibTeX to {args.bibtex}", file=sys.stderr)
    return 0 if ranked else 1


if __name__ == "__main__":
    raise SystemExit(main())
