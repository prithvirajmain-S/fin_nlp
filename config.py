"""
All settings in one place.
Change USER_AGENT to your real name + email before downloading (SEC rule).
The "final configuration" values below should be updated after step 6
(experiments) using your measured results.
"""
import os
from pathlib import Path

# Mac/Anaconda fix: PyTorch and FAISS/NumPy each load an OpenMP library -> segfault.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")       # try "4" for speed; back to "1" if it crashes
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"                  # downloaded documents (the corpus)
GROUND_TRUTH = DATA / "ground_truth"  # XBRL numbers, used ONLY for evaluation
UPLOADS = DATA / "uploads"
INDEX_DIR = ROOT / "index"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
EVAL_DIR = ROOT / "eval"

# ---------- data download ----------
USER_AGENT = "Prithvi Student SRH-Heidelberg your.email@example.com"  # <- CHANGE
COMPANIES = {"TSLA": "0001318605", "NVDA": "0001045810", "AAPL": "0000320193"}
COMPANY_ALIASES = {
    "TSLA": ["tesla", "tsla"],
    "NVDA": ["nvidia", "nvda"],
    "AAPL": ["apple", "aapl"],
}
COMPANY_DISPLAY = {"TSLA": "Tesla", "NVDA": "NVIDIA", "AAPL": "Apple"}
START_DATE = "2025-01-01"
MAX_PER_FORM = {"10-K": 2, "10-Q": 5, "8-K": 5}

# ---------- preprocessing ----------
CHUNK_WORDS = 500        # tested in step 6 (150 / 250 / 500)
CHUNK_OVERLAP = 50
NEAR_DUP_THRESHOLD = 0.85  # MinHash Jaccard: above this = near-duplicate
MINHASH_PERM = 128

# ---------- retrieval ----------
EMBED_MODEL = 'BAAI/bge-small-en-v1.5'  # tested in step 6  #'sentence-transformers/all-MiniLM-L6-v2'
INDEX_TYPE = 'exact'     # "exact" (FAISS flat) or "hnsw" (approximate)
TOP_K = 20                # tested in step 6
RRF_K = 60               # reciprocal rank fusion constant
BM25_K1 = 1.5
BM25_B = 0.75

# ---------- models ----------
NLI_BASE_MODEL = "distilroberta-base"      # fine-tuned in step 3
NLI_MODEL_DIR = MODELS / "nli"
NLI_LABELS = ["entailment", "neutral", "contradiction"]  # MultiNLI order
SPACY_MODEL = "en_core_web_sm"

# Generation: "extractive" (fast, no LLM) or "llm" (small instruct model)
GENERATOR = 'extractive'
LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"   # step 6 compares 0.5B vs 1.5B
LLM_CONTEXT_CHUNKS = 4
LLM_MAX_NEW_TOKENS = 120

# ---------- verification ----------
ENTAIL_THRESHOLD = 0.5
NUMBER_TOLERANCE = 0.002   # 0.2 % relative difference counts as "same number" (rounding)
MAX_RETRIES = 1            # extra retrieval rounds before abstaining

for p in [RAW, GROUND_TRUTH, UPLOADS, INDEX_DIR, MODELS, RESULTS, EVAL_DIR]:
    p.mkdir(parents=True, exist_ok=True)
