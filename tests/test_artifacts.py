"""Offline tests for ranking/export helpers and config defaults.

Run: python3 -m unittest discover -s tests
No network, no API key, no LangChain import required.
"""

import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from artifacts import papers_to_bibtex, rank_candidates, summaries_to_csv, triage_score


class TestRanking(unittest.TestCase):
    def test_relevant_recent_cited_paper_ranks_first(self):
        papers = [
            {"title": "Unrelated Cooking Study", "abstract": "Recipes.", "year": 2010,
             "url": "", "citation_count": 0, "authors": ["A B"]},
            {"title": "Tabular Deep Learning vs XGBoost", "abstract": "Benchmarks on tabular data.",
             "year": 2025, "url": "https://arxiv.org/pdf/1", "citation_count": 120,
             "authors": ["Ada Lovelace"]},
        ]
        ranked = rank_candidates(papers, "tabular deep learning xgboost")
        self.assertEqual(ranked[0]["title"], "Tabular Deep Learning vs XGBoost")
        self.assertIn("triage_score", ranked[0])

    def test_score_handles_missing_metadata(self):
        self.assertGreaterEqual(triage_score({"title": "X", "abstract": ""}, "x"), 0)


class TestExports(unittest.TestCase):
    def test_bibtex(self):
        bib = papers_to_bibtex([{
            "title": "Tabular Deep Learning Benchmarks",
            "authors": ["Ada Lovelace"], "year": 2024,
            "url": "https://arxiv.org/abs/2401.00001",
        }])
        self.assertIn("@article{lovelace2024tabular,", bib)
        self.assertIn("year = {2024}", bib)

    def test_evidence_csv(self):
        summary = SimpleNamespace(
            title="Paper", authors=["Ada Lovelace"], publication_year=2024,
            problem_domain="Tabular ML", novel_architecture_proposed=None,
            models_evaluated=["XGBoost (Page 4)"], datasets_used=["Adult (Page 5)"],
            evaluation_metrics=["Accuracy (Page 6)"], evaluation_protocol=None,
            variance_reported=None, compute_cost=None, evidence_level="full-text",
            main_conclusion="Trees win.", key_limitations=None,
            research_gap_addressed=None, future_research_gaps=None,
            code_repository_url=None, key_citations=["Claim (Page 6)"],
        )
        csv_text = summaries_to_csv([summary])
        self.assertIn("evidence_level", csv_text.splitlines()[0])
        self.assertIn("XGBoost (Page 4)", csv_text)
        self.assertIn("full-text", csv_text)


class TestConfig(unittest.TestCase):
    def test_import_needs_no_api_key_and_defaults_preserved(self):
        os.environ.pop("OPENROUTER_API_KEY", None)
        os.environ.pop("RESEARCH_LLM_MODEL", None)
        import config

        self.assertEqual(config.llm_model(), "z-ai/glm-5.3:free")
        with self.assertRaises(RuntimeError):
            config.get_llm()
        # OpenRouter rejects models arrays longer than 3.
        self.assertLessEqual(len(config.llm_models()), 3)
        self.assertEqual(config.llm_models()[0], "z-ai/glm-5.3:free")


if __name__ == "__main__":
    unittest.main()
