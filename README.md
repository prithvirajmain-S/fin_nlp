# Financial Filing Investigator (NLP exam project)

Finds answers in 2025–2026 SEC filings (Tesla, NVIDIA, Apple), connects facts across
documents, detects conflicting numbers and explains *why* they differ, and checks
its own answers before showing them.

---

## Step-by-step (do these in order)

Python 3.10, 3.11 or 3.12 is recommended.

### 0. Setup (10 min)
```bash
cd fin_nlp
python -m venv venv
# Windows:   venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
Open `config.py` and put **your real email** in `USER_AGENT` (the SEC blocks requests without one).

### 1. Download the data (5 min)
```bash
python step1_download_sec.py
```
Creates `data/raw/` (10-K as HTML, 10-Q as TXT, press releases as PDF),
`data/manifest.csv` and `data/ground_truth/` (official XBRL numbers, used only for evaluation).

### 2. Build the index (5–10 min)
```bash
python step2_build_index.py
```
Creates `index/store.pkl` and `results/index_stats.json`.

### 3. Fine-tune the transformer (15–30 min on CPU)
```bash
python step3_train_nli.py --n_train 8000
python step3_train_nli.py --base google/electra-small-discriminator --out models/nli_small --n_train 8000
```
The second command is the smaller model for the **model-size** comparison (required, Section G).

### 4. Create the evaluation questions (1 min + 20 min of your own checking)
```bash
python step4_make_eval.py
```
Open `eval/test_review.csv`, check **at least 15 answers by hand** against the filing
(`source_url`) and write `yes` in `verified_by_me`. This is your "independently verified" proof.

### 5. Experiments (20–40 min)
```bash
python step6_experiments.py --quick --apply
```
Dev questions only. Measures chunk size, embedding model, top-k, exact vs approximate index,
and **LLM size × context length × latency** (downloads Qwen 0.5B + 1.5B the first time).
`--apply` writes the best measured settings into `config.py`.
**Then run step 2 again** (the chunk size or embedding model may have changed):
```bash
python step2_build_index.py
```

### 6. Final evaluation (5–15 min)
```bash
python step5_evaluate.py
```
Test questions only → `results/summary.md`, `failures.csv` (with automatic failure categories:
add your own notes), `multistep_evidence.csv`, `verification_eval.csv`.

### 7. Report draft + dataset card (1 min)
```bash
python step7_make_report.py
pip freeze > requirements-lock.txt
```
Creates `report/REPORT_DRAFT.md` (all your numbers filled in) and `data/DATASET_CARD.md`.
Finish the **[WRITE]** parts in your own words.

### 8. Demo app
```bash
streamlit run app.py
```

**Everything at once:** `./run_all.sh` (Mac/Linux) runs steps 1–7 in the right order.

**Check you did everything:** `report/REQUIREMENTS_CHECKLIST.md` maps every line of the exam PDF to code + proof.
Before the exam, read `report/EXAM_PREP.md`.

**Mac crash ("segmentation fault")?** Already handled in `config.py`. If it still happens, use a clean
Python 3.11 environment: `conda create -n nlp python=3.11 -y && conda activate nlp`.

---

## Folder map
| Path | What it is |
|---|---|
| `config.py` | all settings |
| `run_all.sh` | runs every step in order |
| `step7_make_report.py` | report draft + dataset card from results |
| `report/` | report draft, checklist, exam prep, AI declaration |
| `step1_...` to `step6_...` | the steps above |
| `app.py` | Streamlit demo |
| `src/loaders.py` | HTML / PDF / TXT / DOCX / JSON → text (tables kept as rows) |
| `src/preprocess.py` | chunking + chunk headers |
| `src/dedup.py` | exact + MinHash near-duplicate detection (from scratch) |
| `src/doc_classifier.py` | document type classifier (rules vs TF-IDF+LR) |
| `src/ner_relations.py` | spaCy NER + role / co-mention relations |
| `src/claims.py` | financial claim extraction (company, metric, value, period, basis, scope) |
| `src/bm25.py` | BM25 from scratch |
| `src/dense.py` | embeddings + FAISS exact / HNSW index |
| `src/store.py` | the index, incremental adding |
| `src/router.py` | intent classifier + adaptive routing |
| `src/retrieval.py` | 5 retrieval strategies + rank fusion |
| `src/decompose.py` | multi-step question decomposition |
| `src/generate.py` | answer generation (extractive or small LLM) |
| `src/verify.py` | answer verification |
| `src/contradiction.py` | conflict detection + explanation |
| `src/pipeline.py` | everything connected |
| `src/metrics.py` | evaluation metrics |

## Data licence
SEC EDGAR filings are US government public records (public domain). The XBRL data is
used only as evaluation ground truth. MultiNLI (for NLI training) is distributed for research use.
