# Intelligent Multi-Document Investigation of Financial Filings
*NLP Examination WS2026, [Your name], SRH Hochschule Heidelberg*

> Fill every [ ] with your own numbers from `results/`. Do not invent results.

## 1. Introduction and domain
- Domain: financial intelligence. Problem: the same metric appears with different values across filings.
- Goal: traceable answers that separate facts, conflicts, inferences and missing information.

## 2. Dataset
- Source: SEC EDGAR, public domain. Companies: Tesla, NVIDIA, Apple. Period: 2025-01-01 to [date].
- Documents: [n] (10-K: [n] HTML, 10-Q: [n] TXT, press releases: [n] PDF), [n] chunks (`results/index_stats.json`).
- Ground truth: XBRL company facts, kept out of the corpus.
- Limitations: 3 companies, English only, press releases converted to PDF, table extraction heuristics.

## 3. Architecture
(Insert a diagram: loaders → dedup → chunking → BM25 / dense / graph / claims → router → decomposition → generation → verification → contradiction analysis → UI)

## 4. Design rationale
One short paragraph per component: why this choice, what alternative was rejected (use `EXAM_PREP.md`).

## 5. Document processing results
- Document classifier: rules [acc] vs TF-IDF+LR [acc] (leave-one-out).
- Near-duplicate detection: Jaccard scores of most similar pairs [..]; threshold 0.85 justified by [..].
- Incremental add of 2 docs: [s] vs full build [s].

## 6. Retrieval evaluation
Table from `summary.md` (5 strategies, Hit@5, MRR, nDCG@5) + by query type. Discuss which strategy wins for which query type.

## 7. Transformer components
- NLI: distilroberta [acc / F1] vs TF-IDF [acc] vs majority [acc]; electra-small [acc] (size trade-off).
- Intent: embedding+LR [acc] vs rules [acc].

## 8. Multi-step and contradiction analysis
- Example of decomposition (sub-queries, two documents, computed change).
- Ablation without decomposition: change/compare accuracy drops from [x] to [y].
- Conflict examples: period / scope / basis / terminology / genuine (restatements found: [n], `eval/restated_values.json`).

## 9. Verification
- Table from `verification_eval.csv`: numbers-only vs NLI-only vs combined. Explain why NLI alone fails on tables.
- Ablation without verification: wrong-answer rate [x] → [y].

## 10. Resource experiments (dev set)
Chunk size, embedding model, top-k, exact vs HNSW (incl. 200k test), LLM size × context, NLI size. Final configuration: [..], justified by [..].

## 11. Overall results, baseline and ablations
Answer quality table (accuracy, abstain rate, wrong-answer rate, latency). Runtime p50/p95.

## 12. Failure analysis
Group `failures.csv` into categories with counts + 3 worked examples. Explain unexpected results.

## 13. Limitations and recommendations
- Template-based test questions are easier than real questions.
- Table parsing heuristics (column order).
- NLI domain gap (MultiNLI vs finance).
- Recommendations: financial NLI data, layout-aware table parsing, more companies, user study.

## 14. AI usage
See `AI_USAGE_DECLARATION.md`.

## References
SEC EDGAR; Robertson & Zaragoza (2009) BM25; Williams et al. (2018) MultiNLI; Sanh et al. (2019) DistilBERT; Reimers & Gurevych (2019) Sentence-BERT; Malkov & Yashunin (2018) HNSW; Cormack et al. (2009) Reciprocal Rank Fusion; Broder (1997) MinHash. (Check each reference before citing.)
