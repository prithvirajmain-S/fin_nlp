# Financial Filing Investigator

**Intelligent multi-document investigation of SEC financial filings**
NLP Examination WS2026 · SRH Hochschule Heidelberg · Prithvi

The system answers questions about the 2025–2026 SEC filings of **Tesla, NVIDIA and Apple**.
It finds evidence across documents, combines facts from several filings, explains **why reported
numbers differ** (different period, segment, accounting basis, company or wording), and **checks its
own answers** before showing them. Every fact is linked to its source document.

> It is deliberately more than a chatbot or basic RAG pipeline: adaptive multi-strategy retrieval,
> multi-step reasoning, contradiction analysis and independent answer verification.

---

## Results at a glance

| Measure (57 test questions) | Full system | Baseline (plain semantic search) |
|---|---|---|
| Answer accuracy | **0.81** | 0.54 |
| Wrong-answer rate | **0.16** | 0.35 |
| Right document in top 5 (hit@5) | **1.00** | 0.96 |
| Unanswerable questions correctly refused | **100%** | 60% |

| Component | Result | Baseline |
|---|---|---|
| Fine-tuned NLI model (DistilRoBERTa) | 72% accuracy | TF-IDF + logistic regression 46% |
| Intent classifier (bge-small + logistic regression) | 100% | keyword rules 79% |
| Document-type classifier (TF-IDF + logistic regression) | 100% | keyword rules 58% |
| Answer verifier (numbers + NLI) | F1 0.92 | NLI only 0.00 |

Full tables: [`results/summary.md`](results/summary.md) · Report: [`report/REPORT_FINAL.md`](report/REPORT_FINAL.md)

---

## Architecture

The system has **4 parts**.

### Part 1 – Data
```
SEC EDGAR (36 filings: Tesla, NVIDIA, Apple, 2025-2026)
      |
      |-- 10-K annual reports    -> HTML
      |-- 10-Q quarterly reports -> TXT
      |-- 8-K press releases     -> PDF
      |
XBRL official numbers  -> kept separate, used only as the answer key
```

### Part 2 – Building the library
```
Documents
   |
   v
Load as text  -->  Remove duplicates  -->  Classify type  -->  Cut into chunks
(tables kept       (SHA-1 + MinHash)       (TF-IDF + LR)       (500 words + label)
 row by row)
   |
   v
Find names, links and number facts (spaCy NER, relations, table rows)
   |
   v
3 search tools:   BM25 (exact words) | bge-small vectors (meaning) | graph (names)
   |
   v
Saved library (index/store.pkl) - new documents are added without rebuilding
```

### Part 3 – Answering a question
```
Question
   |
   v
Understand it    (company, metric, period, question type)
   |
   v
Router           (choose tool mix + filter by company and period)
   |
   v
Multi-step?      (yes: split into sub-questions, one search each)
   |
   v
Search + combine (3 tools, merged with Reciprocal Rank Fusion -> best chunks)
   |
   v
Extract answer   (exact number + source document)
```

### Part 4 – Checking and explaining
```
Answer
   |
   v
Verify           (number next to its metric in the evidence + NLI model)
   |-- not supported -> search again or refuse ("insufficient evidence")
   v
Explain conflicts (period / scope / basis / company / wording / genuine)
   |
   v
Output: facts | conflicts | inferences | missing info | uncertainty  (with sources)
```

### How it works, in short

**1. Building the library** (`step2_build_index.py`)

| Stage | What it does |
|---|---|
| Loaders | Turn HTML, TXT and PDF into text. Tables stay as rows: `Total revenues \| 28,095 \| 25,182` |
| Duplicates | Exact copies by SHA-1 fingerprint; near-copies by MinHash (5-word pieces, 128 hashes, Jaccard ≥ 0.85) |
| Classification | TF-IDF + logistic regression decides: annual report, quarterly report or press release |
| Chunking | 500-word chunks with 50-word overlap; each gets a label like `[TSLA \| quarterly_report \| 2025-09-30]` |
| Names & links | spaCy NER finds people, companies, dates and money; patterns find relations (person → CFO → company) |
| Number facts | Each table column becomes a fact with its own period (current, prior year, year-to-date) |
| Search indexes | BM25 (exact words), bge-small vectors in FAISS (meaning), entity graph (names) |

New documents are added **incrementally**, without rebuilding the library.

**2. Answering a question** (`src/pipeline.py`)

| Stage | What it does |
|---|---|
| Understand | Finds company, metric and period; the intent model classifies the question type |
| Router | Chooses the tool mix: BM25 for numbers, vectors for "why", graph for "who"; filters by company and period |
| Multi-step | Splits change/compare questions into sub-questions, one search each, then combines the values |
| Fusion | Reciprocal Rank Fusion merges the rankings: `score = Σ weight / (60 + rank)` |
| Extraction | Picks the matching number fact and keeps its source |
| Verification | The number must appear next to its metric in the evidence; NLI and name checks; otherwise search again or refuse |
| Contradictions | Explains differing numbers: period, scope, basis, company or wording; otherwise a genuine contradiction |

**3. Models**

| Model | Use | Trained by me? |
|---|---|---|
| DistilRoBERTa (82M) | NLI: agree / contradict / neutral | ✅ fine-tuned on MultiNLI |
| bge-small-en-v1.5 | embeddings for search and intent | pre-trained (chosen over MiniLM by experiment) |
| Logistic regression | intent classifier, document classifier | ✅ |
| spaCy `en_core_web_sm` | named entity recognition | pre-trained |
| BM25 | lexical search | ✅ implemented from scratch |

Small local LLMs (Qwen 0.5B / 1.5B) were tested for answer writing. They were 70–800× slower on a laptop CPU and less accurate on financial tables, so the final system uses extractive answers.

---

## How to run

Python 3.10–3.12 recommended.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
Put your email in `config.py` → `USER_AGENT` (required by the SEC).

| Step | Command | What it does |
|---|---|---|
| 1 | `python step1_download_sec.py` | download filings + XBRL answer key |
| 2 | `python step2_build_index.py` | build the library, train intent + document classifiers |
| 3 | `python step3_train_nli.py --n_train 8000` | fine-tune the NLI model |
| 4 | `python step4_make_eval.py` | create dev and test questions |
| 5 | `python step5_evaluate.py` | final evaluation, baseline, ablations |
| 6 | `python step6_experiments.py --quick --apply` | experiments (chunk size, models, top-k, LLMs) |
| 7 | `python step7_make_report.py` | write the report tables |
| App | `streamlit run app.py` | ask questions, upload documents, compare search strategies |

> `models/` is not in the repository (the NLI model is larger than GitHub's file limit).
> Run steps 2 and 3 to recreate it.

---

## Project structure

```
fin_nlp/
├── config.py               all settings (chosen by experiments)
├── step1_ … step7_         the pipeline steps
├── app.py                  Streamlit demo
├── src/                    the engine
│   ├── loaders.py          file formats -> text
│   ├── dedup.py            SHA-1 + MinHash
│   ├── doc_classifier.py   document type
│   ├── preprocess.py       chunking
│   ├── ner_relations.py    NER + relations
│   ├── claims.py           number facts
│   ├── bm25.py             BM25 from scratch
│   ├── dense.py            embeddings + FAISS
│   ├── store.py            the library (incremental)
│   ├── router.py           intent + routing
│   ├── retrieval.py        5 strategies + RRF
│   ├── decompose.py        multi-step questions
│   ├── generate.py         answer extraction
│   ├── verify.py           answer verification
│   ├── contradiction.py    explaining differences
│   ├── nli.py              NLI model
│   ├── pipeline.py         everything connected
│   └── metrics.py          evaluation metrics
├── data/                   filings, manifest, XBRL answer key, dataset card
├── index/                  the built library
├── eval/                   test + dev questions, hand-check sheet
├── results/                all results and experiments
└── report/                 final report, AI usage declaration
```

---

## Data and licence

All documents come from **SEC EDGAR**, U.S. government public records (public domain).
Details: [`data/DATASET_CARD.md`](data/DATASET_CARD.md). NLI training data: MultiNLI (research use).

## AI usage

AI assistance was used for topic selection, code generation and error analysis.
See [`report/AI_USAGE_DECLARATION.md`](report/AI_USAGE_DECLARATION.md).
