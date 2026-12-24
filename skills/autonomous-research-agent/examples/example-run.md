# Example run

User prompt:

> Compare deep learning architectures vs XGBoost on tabular datasets. Use recent papers and show me the shortlist before extracting.

What the agent does:

1. Plan: define comparison criteria (accuracy, training cost, tuning effort), find benchmark papers, extract datasets and metrics, note limitations.
2. Search: collects candidates from arXiv and Semantic Scholar, deduplicates by title.
3. Triage checkpoint: presents 3 papers with selection reasoning and abstracts, waits for approval.
4. Extraction: for each approved paper, fills the extraction schema with page citations, for example "FT-Transformer (Page 3)", "Adult, Higgs, California Housing (Page 5)", "Accuracy, RMSE (Page 6)".
5. Critic check: if a paper's datasets field is empty, re-searches the full text for the experimental setup; after 3 attempts marks it "Not reported".
6. Synthesis: comparison matrix, key claims with page references, disagreements, limitations, gaps, and a bottom-line answer that states how many papers were reviewed and whether extraction was full-text or abstract-only.
