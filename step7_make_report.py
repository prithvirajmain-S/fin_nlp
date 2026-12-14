"""
STEP 7 - Write the report draft and the dataset card from YOUR measured results.

Creates:
  report/REPORT_DRAFT.md   technical report (architecture, design rationale, baselines,
                           ablation, failure analysis, recommendations) with all tables
  data/DATASET_CARD.md     dataset provenance, scope, licence, limitations

Numbers are read from results/ - nothing is invented. Sections marked [WRITE]
need your own words (failure examples, unexpected results). Read and edit
everything before submitting: you must be able to defend every sentence.

Run:  python step7_make_report.py
"""
import json

import pandas as pd

import config


def read_csv(name, **kw):
    p = config.RESULTS / name
    try:
        return pd.read_csv(p, **kw) if p.exists() else None
    except pd.errors.EmptyDataError:
        return None


def table(df, index=False):
    return df.to_markdown(index=index) if df is not None and len(df) else "_(not available - run the step first)_"


def jload(path):
    return json.loads(path.read_text()) if path.exists() else {}


def dataset_card(manifest, stats):
    by = manifest.groupby(["company", "doc_type"]).size().unstack(fill_value=0)
    gt = sum(len(pd.read_csv(p)) for p in config.GROUND_TRUTH.glob("*_facts.csv"))
    return f"""# Dataset card

## Provenance
- Source: U.S. SEC EDGAR (https://www.sec.gov/edgar), downloaded with `step1_download_sec.py`
  using the official JSON APIs (`data.sec.gov/submissions`, `data.sec.gov/api/xbrl/companyfacts`).
- Licence: U.S. government public records (public domain). No personal or confidential data
  beyond names of executives that the companies publish themselves.
- Download date: see file dates in `data/raw/`. Every document has its `source_url` in `data/manifest.csv`.

## Scope
- Companies: {", ".join(config.COMPANY_DISPLAY.values())}. Filings dated from {config.START_DATE}.
- Documents downloaded: {len(manifest)} ({stats.get("formats")}); indexed after duplicate removal:
  {stats.get("documents")} | chunks: {stats.get("chunks")} | extracted claims: {stats.get("claims")}

{by.to_markdown()}

- Formats: 10-K kept as original HTML; 10-Q converted to plain TXT; 8-K press releases
  (exhibit 99.1) converted to PDF. Conversion was done to test three loaders on real content.
- Ground truth: {gt} XBRL facts (revenue, net income, gross profit, operating income,
  diluted EPS) in `data/ground_truth/`. They are NOT indexed, only used to build answers
  for evaluation.

## Preparation
HTML -> text with tables kept row by row; hidden inline-XBRL removed; exact and MinHash
near-duplicate check; chunks of {config.CHUNK_WORDS} words with {config.CHUNK_OVERLAP}-word overlap
and a metadata header; metadata per chunk: company, document type, period end, fiscal
year/period, filing date, source URL, format.

## Limitations
- Only three large US companies -> results may not transfer to small firms or other countries.
- Press releases were converted to PDF by us (clean text PDFs, not scanned documents).
- Table parsing assumes the SEC column order (current period first).
- XBRL ground truth covers headline numbers only; questions are template-based.
- NVIDIA and Apple use non-calendar fiscal years -> quarter names are ambiguous.
"""


def main():
    manifest = pd.read_csv(config.DATA / "manifest.csv")
    stats = jload(config.RESULTS / "index_stats.json")
    (config.DATA / "DATASET_CARD.md").write_text(dataset_card(manifest, stats))

    retr = read_csv("retrieval_comparison.csv")
    ans = read_csv("answer_quality.csv")
    ans_t = read_csv("answer_quality_by_type.csv")
    ver = read_csv("verification_eval.csv")
    fails = read_csv("failures.csv")
    deps = read_csv("multistep_evidence.csv")
    intent = jload(config.RESULTS / "intent_eval.json")
    nli = [jload(p) for p in sorted(config.RESULTS.glob("nli_*.json"))]
    exp_dir = config.RESULTS / "experiments"
    rec = jload(exp_dir / "recommended_config.json")
    exps = {p.stem: pd.read_csv(p) for p in sorted(exp_dir.glob("*.csv"))}
    n_test = sum(1 for _ in open(config.EVAL_DIR / "test_queries.jsonl"))
    review = pd.read_csv(config.EVAL_DIR / "test_review.csv") if (config.EVAL_DIR / "test_review.csv").exists() else None
    n_checked = int((review["verified_by_me"].astype(str).str.lower() == "yes").sum()) if review is not None else 0

    nli_df = pd.DataFrame([{"model": r["model"], "params (M)": r["params_millions"], "accuracy": round(r["accuracy"], 3),
                            "macro-F1": round(r["macro_f1"], 3), "TF-IDF+LR acc": round(r["baselines"]["tfidf_lr_accuracy"], 3),
                            "majority acc": round(r["baselines"]["majority_accuracy"], 3),
                            "train (s)": r["train_seconds"], "ms/pair": r["inference_ms_per_pair"]} for r in nli]) if nli else None
    fail_counts = fails["auto_category"].value_counts().to_frame("count") if fails is not None and len(fails) else None
    get = lambda df, row, col: (df.set_index(df.columns[0]).loc[row, col] if df is not None and row in set(df.iloc[:, 0]) else "n/a")
    full = "FULL (adaptive + decomposition + filters + verification)"
    base = "BASELINE: dense top-k, no router/decomposition/verification"

    md = f"""# Intelligent Multi-Document Investigation of SEC Financial Filings
NLP Examination WS2026 - [Your name], SRH Hochschule Heidelberg

> Draft generated by `step7_make_report.py` from measured results. Edit before submission.
> Sections marked **[WRITE]** need your own analysis.

## 1. Problem and domain
Domain: **financial intelligence**. The same financial metric appears in several documents
(annual report, quarterly report, press release) with different values. Most differences are
legitimate (other reporting period, segment, accounting basis, wording, company), some are
real conflicts. The system answers questions across documents, keeps every claim traceable to
its source, separates facts from inferences, conflicts and missing information, and verifies
its own answers. It is deliberately **not** a chatbot or a basic RAG pipeline.

## 2. Dataset
See `data/DATASET_CARD.md` (provenance, scope, licence, limitations).
{len(manifest)} documents, {stats.get("chunks")} chunks, formats {stats.get("formats")}.

## 3. Architecture
```
 upload / SEC download
        |
 loaders (HTML | TXT | PDF | DOCX | JSON) -> clean text, tables row by row
        |
 doc classifier -> exact + MinHash dedup -> chunking + metadata header
        |
 +--------------+----------------+-------------------+---------------------+
 | BM25 (own)   | dense MiniLM   | entity graph      | claim extraction    |
 | lexical      | FAISS exact/   | spaCy NER +       | company, metric,    |
 |              | HNSW           | relations         | value, period, basis|
 +--------------+----------------+-------------------+---------------------+
        |   (all incremental: new documents are appended, nothing rebuilt)
 query -> intent classifier + features (company, period, metric, quotes)
        -> router: retriever weights, company/period filters, decomposition
        -> [multi-step: sub-queries -> intermediate evidence -> combine]
        -> RRF fusion -> answer generation (extractive or small LLM)
        -> verification (verbatim / numbers-next-to-metric / NLI / names / missing info)
             -> accept | retrieve more | abstain
        -> contradiction analysis (entity / period / scope / basis / terminology / genuine)
        -> output: facts | conflicts | inferences | missing | uncertainty, with sources
```

## 4. Design rationale
| Decision | Reason | Alternative rejected |
|---|---|---|
| Tables kept as "label \\| v1 \\| v2" rows | numbers live in tables; flattening separates label and value | plain `get_text()` |
| Chunk header with company/type/period | quarterly filings repeat identical text; the header makes chunks distinguishable | metadata only as filter |
| Chunk size {config.CHUNK_WORDS} words | chosen from experiment A | fixed 512 tokens |
| BM25 from scratch | exact financial terms + numbers; transparent maths | library BM25 |
| Dense {config.EMBED_MODEL.split("/")[-1]} | paraphrases ("net sales" ~ "revenue"); chosen in experiment B | larger models: slower |
| Reciprocal Rank Fusion | combines ranks, so different score scales do not matter | score averaging |
| Adaptive router | each query type needs other retrievers/filters (sections 6, 11) | one fixed pipeline |
| Fine-tuned distilroberta NLI (cross-encoder) | reads premise + hypothesis jointly; small enough for CPU | bi-encoder similarity, big LLM |
| Extractive answers by default | numbers copied from sources -> traceable, verifiable, fast (experiment E) | free-text LLM answers |
| Verifier with independent checks | does not ask the generator if it is right | LLM self-check |
| XBRL as ground truth, not indexed | independent reference answers | answers written from the same text |

## 5. Document processing
- Document classifier (leave-one-document-out): {stats.get("doc_classifier")}
- Duplicates: exact SHA-1 + MinHash (128 permutations, word 5-shingles), threshold {config.NEAR_DUP_THRESHOLD}.
  Most-similar Jaccard per document is in `results/index_stats.json` ("near_duplicate_scores").
- Incremental addition: last 2 documents added in {stats.get("incremental_2_docs_seconds")} s vs
  {stats.get("build_seconds")} s for the initial build (no rebuild).
- NER + relations: {stats.get("entities")} entity mentions, {stats.get("relations")} relations, {stats.get("claims")} financial claims.

## 6. Retrieval: strategies compared (test set, document level)
{table(retr, index=False)}

**[WRITE]** Which strategy wins for which query type (see `results/summary.md`, by type), and why.

## 7. Transformer components and baselines
**NLI / contradiction detection (MultiNLI mismatched test set):**
{table(nli_df)}

**Intent classification:** {intent}

**Semantic similarity:** MiniLM embeddings (retrieval, intent features, evidence sentence ranking).
**NER:** spaCy `en_core_web_sm`; relations by patterns over NER output.

## 8. Answer quality: full system, baseline and ablation study
{table(ans, index=False)}

Accuracy by question type:
{table(ans_t, index=False)}

- Full system accuracy {get(ans, full, "accuracy")} vs baseline {get(ans, base, "accuracy")};
  wrong-answer rate {get(ans, full, "wrong_answer_rate")} vs {get(ans, base, "wrong_answer_rate")}.
- Each ablation removes ONE component; the drop isolates that component's contribution.
- **[WRITE]** Explain the biggest drops and any component whose removal did NOT hurt (unexpected result).

## 9. Multi-step retrieval: answers depend on combined evidence
{("Change/compare answers: " + str(len(deps)) + "; using more than one document: " + str(int((deps.documents_used > 1).sum())) + "; answerable from a single passage: " + str(int(deps.single_passage_sufficient.sum())) + ".") if deps is not None and len(deps) else "(run step 5)"}
Without decomposition, accuracy on change/compare questions falls (table above, "ABLATION - decomposition").

## 10. Contradiction and evidence intelligence
Pairs of values for the same metric are classified as entity / period / scope / basis /
terminology difference or genuine contradiction. Restatements found in XBRL: see
`eval/restated_values.json`. **[WRITE]** one worked example from the app (screenshot).

## 11. Verification mechanism (evaluated independently)
True claims vs corrupted claims (value +-13 %, wrong metric):
{table(ver)}

**[WRITE]** Why NLI alone fails on table rows (domain gap: MultiNLI is general prose) and why
the number-next-to-metric rule catches "right number, wrong metric".

## 12. Resource-constrained optimisation (dev set only)
""" + "\n".join(f"### {k}\n{table(v)}\n" for k, v in exps.items()) + f"""
**Final configuration (chosen from these measurements):**
""" + ("\n".join(f"- `{k} = {v['value']}`: {v['why']}" for k, v in rec.items()) or "(run step 6)") + f"""

## 13. Evaluation set
- {n_test} test queries (lookup, change, compare, conflict, unanswerable) + separate dev set for tuning.
- Reference answers from XBRL (independent of the indexed text); {n_checked} checked by hand against the filings.
- The intent classifier is trained on hand-written queries about other companies (no overlap).

## 14. Failure analysis
{table(fail_counts, index=True)}

**[WRITE]** 3 worked examples from `results/failures.csv` (question, what happened, root cause, fix).
**[WRITE]** Why high scores alone do not prove reliability here (template questions, headline numbers only).

## 15. Runtime
See `results/summary.md` (mean / p50 / p95 seconds per question) and experiments C-E.

## 16. Limitations and recommendations
- Template-generated questions are easier than real analyst questions -> run a small user study.
- NLI trained on general text -> fine-tune on financial NLI pairs (e.g. built from XBRL facts).
- Table parsing by column position -> use layout-aware table extraction.
- More companies / non-US filings; scanned PDFs need OCR.

## 17. AI usage
See `report/AI_USAGE_DECLARATION.md`.
"""
    (config.ROOT / "report" / "REPORT_DRAFT.md").write_text(md)
    print("Wrote report/REPORT_DRAFT.md and data/DATASET_CARD.md")


if __name__ == "__main__":
    main()
