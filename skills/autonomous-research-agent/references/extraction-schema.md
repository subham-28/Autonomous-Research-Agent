# Extraction schema

Extract these fields for every approved paper. Write "Not reported" when the source does not state a field. Attach page numbers to models, datasets, metrics and major claims.

| Field | What to capture |
|---|---|
| Title | Official paper title |
| Authors | Full author list as printed |
| Year | Publication year |
| Source | arXiv, Semantic Scholar, venue, or user-provided PDF |
| Problem domain | The specific problem, e.g. tabular data classification, time-series forecasting |
| Abstract summary | 2-3 sentences in your own words |
| Novel architecture | Name of the proposed model, or "None — survey/comparative study" |
| Models evaluated | Models tested or compared, each with a page citation. Exclude optimizers and datasets |
| Datasets used | Benchmark datasets, each with a page citation |
| Evaluation metrics | Metrics used, each with a page citation |
| Main conclusion | The primary finding, with a page citation |
| Key limitations | Limitations stated by the authors |
| Research gap addressed | The gap in prior work the paper targets |
| Future research gaps | Open questions or future work stated by the authors |
| Code repository | URL if the paper provides one, otherwise "Not reported" |
| Key citations | 2-3 major claims, each mapped to its exact page |
| Evidence level | Full text, or abstract-only |

## Critic checklist

Before synthesis, confirm none of these are empty: title, authors, problem domain, models evaluated, datasets used, evaluation metrics, main conclusion. If any is missing and full text is available, re-search the paper with a targeted query. Maximum 3 retries, then mark "Not reported".
