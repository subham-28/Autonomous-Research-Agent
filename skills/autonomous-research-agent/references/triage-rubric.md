# Triage rubric

Score every candidate before recommending a shortlist. Show the user the scores and the reason for each pick; never present ranking as objective truth.

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Direct relevance | Tangential topic | Related method or domain | Directly answers the question |
| Evidence type | Opinion or position piece | Single-dataset or demo result | Benchmark, ablation or survey with comparisons |
| Comparability | No shared datasets/metrics | Some overlap with other papers | Same datasets and metrics as other shortlisted papers |
| Recency | Superseded by newer work | Still cited, methods current | Recent, or a recognised landmark paper |
| Accessibility | Abstract only, paywalled | Open abstract + partial text | Full open-access PDF |

Shortlist rule: prefer 2-3 papers with the highest total, but keep at least one paper that disagrees with or limits the others when one exists. A shortlist where every paper agrees usually means the search was too narrow.

Red flags to surface to the user:
- Results on a single small dataset with no baseline.
- Metrics reported without variance, seeds or statistical testing.
- Claims in the abstract that the tables do not support.
- Preprint never published or updated after strong criticism, when that is visible from the source.
