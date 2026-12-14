# Exam prep: "What did you do in the code, and why?"

Short answers for each requirement. Learn the **why**.

---

## The idea in one sentence
Financial documents often show *different numbers for the same thing*, usually because of
different periods, segments or accounting rules, not because they're wrong. My system finds
the numbers, connects them across documents, and explains each difference.

## Dataset (Section 3)
- **What:** 2025–2026 SEC filings of Tesla, NVIDIA and Apple: 10-K (yearly), 10-Q (quarterly), 8-K earnings press releases.
- **Why:** public domain (legal), recent, and full of natural "conflicts" (quarter vs year-to-date, GAAP vs non-GAAP, segment vs total, fiscal vs calendar year: NVIDIA's year ends in January).
- **Limitations:** only 3 companies; US filings only; press releases converted to PDF by me (format variety); table parsing is imperfect.

## A. Document processing
| What | Why |
|---|---|
| 3 formats: HTML, TXT, PDF (+DOCX/JSON for uploads) | requirement; real data arrives in many formats |
| Tables kept as rows "Total revenues \| 22,496 \| 25,500" | the numbers live in tables; flattening loses which number belongs to which label |
| Hidden inline-XBRL removed | it's machine data, not readable text, and would pollute search |
| Chunks of ~250 words, overlap 50, never cutting a line | small enough to be precise, big enough to keep context; tested 150/250/500 |
| Header on every chunk "[TSLA \| quarterly_report \| period 2025-06-30]" | 10-Qs repeat the same text every quarter; without the header the retriever can't tell Q1 from Q2 |
| Doc classifier: rules vs TF-IDF + logistic regression | shows ML vs. baseline; classifies uploads without labels |
| Exact duplicates: SHA-1 hash. Near duplicates: **MinHash** | MinHash estimates Jaccard similarity cheaply: P(min-hashes equal) = Jaccard |
| NER (spaCy) + relations (person–role–company, org co-mentions, number claims) | feeds the entity graph for "who is the CFO" style questions |
| Incremental add | new docs go into every index without a rebuild (BM25 stats computed at query time, FAISS `add`) |

## B. Retrieval
- **BM25 from scratch** (`src/bm25.py`). Know the formula:
  `score = Σ IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))`, with `IDF = ln((N − df + 0.5)/(df + 0.5) + 1)`.
  - k1 = 1.5: a word appearing 10 times isn't 10× more important (saturation).
  - b = 0.75: long chunks don't win just for being long.
  - Why BM25: exact financial terms and numbers ("diluted EPS", "22,496") need exact matching.
- **Dense (MiniLM)**: finds paraphrases ("sales" ≈ "revenue").
- **Graph**: entity → chunks, for relationship questions.
- **Fusion = Reciprocal Rank Fusion**: `Σ w / (60 + rank)`. It uses ranks, so BM25 scores and cosine scores (different scales) can be combined.
- **Adaptive router**: intent classifier + query features (companies, dates, quoted terms) → which retrievers, which weights, which filters (company, period). Temporal queries → period filter.
- **Exact vs approximate**: FAISS Flat (exact) vs HNSW (graph-based approximate). At our size exact is fast enough; at 200k vectors HNSW is faster but misses a few neighbours (measured in step 6).

- **Temporal queries:** dates, quarters, fiscal years, "latest", "after/before <date>". "Latest" is
  resolved to the newest period in the corpus for that company; period filters restrict retrieval.

## C. Transformer tasks (3+)
1. **NLI / contradiction detection**: fine-tuned **distilroberta-base** on MultiNLI.
2. **Semantic similarity**: MiniLM sentence embeddings (retrieval + intent features).
3. **Intent classification**: MiniLM embeddings + logistic regression.
4. **NER**: spaCy (plus relation extraction).

**Why distilroberta for NLI?**
- It's a *cross-encoder*: premise and hypothesis are read together, so attention compares words across both sentences. That matters for spotting "increased" vs "decreased".
- It's distilled: 82M parameters, about 40% smaller and faster than RoBERTa-base, with most of its accuracy. It runs on a laptop CPU.
- Compared against baselines: majority class and TF-IDF + logistic regression (results in `results/nli_*.json`).
- Model-size comparison: electra-small (14M) vs distilroberta (82M).

**Why MultiNLI and not financial data?** No large public financial NLI dataset. Limitation: domain gap (MNLI is general text); that's why the verifier doesn't rely on NLI alone.

## D. Multi-step retrieval
"How did Tesla's revenue change from Q1 to Q2?" → sub-query 1 (Q1) + sub-query 2 (Q2) → two separate retrievals → two values → computed change.
**Proof it depends on combined evidence:** for every change/compare answer the system records which
documents were used and checks that **no single retrieved passage contains all the values**
(`results/multistep_evidence.csv`). Also, the ablation without decomposition gets the change/compare questions wrong (`results/summary.md`).

## E. Contradiction intelligence
Two different numbers for the same company and metric are checked in order:
0. different **entity** (Tesla vs Apple) → not a contradiction
1. different **period** (3 months vs 6 months, Q1 vs Q2) → not a contradiction
2. different **scope** (automotive segment vs total) → not a contradiction
3. different **basis** (GAAP vs non-GAAP) → not a contradiction
4. same value, different words ("net sales" vs "revenue") → terminology, consistent
5. none of these → **genuine contradiction**

The output is separated into supported facts / conflicting evidence / inferences / missing info / uncertainty, every fact with its `[doc_id]`.

## F. Verification (not "ask the LLM if it's right")
For each answer sentence:
- copied verbatim from evidence → supported
- every number must appear in the evidence **and on the same line as the metric** (blocks "right number, wrong metric"). Each table column is its own claim with its own period (prior-year columns included).
- NLI entailment check with my fine-tuned model
- names must appear in the evidence
- missing-info check: asked-for company not covered, or company not in the corpus → abstain
- if not verified → retrieve again with larger k and no filters → still not verified → **abstain**

**Evaluated independently:** true claims vs corrupted claims (wrong number ±13%, wrong metric), comparing numbers-only, NLI-only and combined (`results/verification_eval.csv`).

## G. Resource experiments
Chunk size, embedding model, top-k, exact vs HNSW (also at 200k vectors), LLM size (0.5B vs 1.5B) ×
context length (2/4/8 chunks) × generation latency, NLI model size (82M vs 14M); all on the **dev**
set, never on test. `recommend()` picks the best accuracy and, among near-ties, the cheapest option
→ `recommended_config.json`. That is the "justify the final configuration with measured results" part.

**Ambiguity resolution (bonus task):** "Q1 2025" for NVIDIA could be fiscal Q1 (ends April 2025)
or calendar Q1. The system prefers the fiscal quarter, prints the exact end date, and adds a note.

## Evaluation
- 50+ test queries; answers from **XBRL** (the companies' official machine-readable numbers), which are *not* in the search corpus → independent ground truth. 15+ hand-checked.
- Dev and test queries are separate; the intent classifier is trained on hand-written queries about *other* companies.
- Metrics: Hit@k, Recall@k, MRR, nDCG; answer accuracy, abstain rate, **wrong-answer rate** (more important than accuracy: a wrong confident answer is worse than "I don't know"); latency.
- Ablations: −verification, −decomposition, −filters, −intent model, −router.

## Likely tough questions
- **"Your scores are high. Is it reliable?"** Template-generated questions are easier than real users' questions; the XBRL facts are mostly the headline numbers. See failure analysis.
- **"Why not just use a big LLM?"** Hardware limits, traceability (every number has a source), and verification is easier with extractive answers. I measured a 0.5B vs 1.5B LLM in step 6.
- **"Why is the verifier not circular?"** It uses separate components (number matching, a separately trained NLI model), not the generator judging itself.
- **"Fiscal vs calendar?"** NVIDIA's Q1 FY2026 ends April 2025. The period matcher accepts fiscal labels and calendar quarters and always prints the exact end date, so the user can see which period was used.
