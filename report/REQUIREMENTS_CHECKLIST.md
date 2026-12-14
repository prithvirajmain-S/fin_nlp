# Exam brief → where it is done

Every requirement in `NLP_Examination_WS2026.pdf`, where it lives in the code, and where the proof is.

## 2. Assignment
| Requirement | Where | Proof |
|---|---|---|
| Functioning NLP app in Python, more than a chatbot / basic RAG | whole project, `app.py` | demo |
| You choose architecture, models, data, evaluation | `report/REPORT_DRAFT.md` §3–4 | report |

## 3. Domain and data
| Requirement | Where | Proof |
|---|---|---|
| One domain | financial intelligence (SEC filings) | `data/DATASET_CARD.md` |
| Own legally usable dataset | `step1_download_sec.py` (public domain) | `data/manifest.csv` (source URL per doc) |
| Provenance, scope, limitations | `step7_make_report.py` | `data/DATASET_CARD.md` |
| No confidential / personal data | only published company filings | dataset card |

## 4A. Intelligent document processing
| Requirement | Where | Proof |
|---|---|---|
| ≥3 formats / source types | `src/loaders.py` (HTML, TXT, PDF, DOCX, JSON); 10-K / 10-Q / 8-K | `index_stats.json` "formats" |
| Automatic document classification | `src/doc_classifier.py` (rules vs TF-IDF+LR) | `index_stats.json` "doc_classifier" |
| Duplicate + near-duplicate detection | `src/dedup.py` (SHA-1, MinHash from scratch) | `index_stats.json` "near_duplicate_scores", app upload |
| NER + relationship extraction | `src/ner_relations.py`, `src/claims.py` | `index_stats.json` entities / relations / claims |
| Metadata management | `src/store.py` (per doc + per chunk), app sidebar table | app "Documents and metadata" |
| Incremental addition, no rebuild | `DocumentStore.add_documents`, BM25 stats at query time, FAISS `add` | step 2 output "incremental_2_docs_seconds", app upload |
| Justify preprocessing + representation | `src/loaders.py`, `src/preprocess.py` docstrings | report §4, `EXAM_PREP.md` |

## 4B. Adaptive retrieval engine
| Requirement | Where | Proof |
|---|---|---|
| ≥3 approaches incl. lexical + semantic | `src/retrieval.py`: BM25, dense, graph, hybrid, adaptive | `retrieval_comparison.csv` |
| Automatic selection / combination by query | `src/router.py` (intent + features → weights, filters, decomposition) | ablation "router", "intent model" |
| Exact terminology queries | BM25 + boost for quoted terms (`router.analyse`) | app |
| Semantic queries | dense retrieval, "explanation" route | app |
| Temporal queries | `textutils.find_periods` (dates, quarters, fiscal years, latest, before/after), `QA.resolve_periods`, period filter | app, ablation "filters" |
| Relationship queries | entity graph + role relations (`retrieval._graph`, `generate.relation_answer`) | app ("Who is the CFO of Tesla?") |
| One retrieval algorithm from scratch + maths | `src/bm25.py` (formula in docstring) | `EXAM_PREP.md` |

## 4C. Transformer-based language understanding
| Requirement | Where | Proof |
|---|---|---|
| ≥3 tasks | NLI / contradiction detection, semantic similarity, intent classification, NER, relation extraction, ambiguity resolution (fiscal vs calendar) | — |
| Train / fine-tune ≥1 transformer | `step3_train_nli.py` (distilroberta on MultiNLI) | `models/nli`, `results/nli_nli.json` |
| Baseline comparison | majority + TF-IDF/LR (NLI); keyword rules (intent, doc type) | `summary.md` |
| Justify architecture | cross-encoder, distilled, CPU-friendly; size comparison with electra-small | report §4, §7 |

## 4D. Multi-step retrieval
| Requirement | Where | Proof |
|---|---|---|
| Questions needing several documents and retrievals | `src/decompose.py` | "change" and "compare" test questions |
| Decompose, retrieve intermediate evidence, combine | `plan()` → one retrieval per sub-query → `combine()` | app "Inferences" tab |
| Show the answer depends on combined evidence | `evidence_dependency` (docs used, no single passage holds all values) + ablation | `multistep_evidence.csv`, ablation "decomposition" |

## 4E. Contradiction and evidence intelligence
| Requirement | Where | Proof |
|---|---|---|
| Identify conflicting statements | `src/contradiction.py` (numbers + NLI on sentences) | app "Conflicting evidence" |
| Separate genuine contradictions from period / entity / scope / terminology differences | labels: entity, period, scope, basis, terminology, genuine | "conflict" test questions |
| Show facts / conflicts / inferences / missing / uncertainty separately | `src/pipeline.py` output, app tabs | app |
| Source references for facts | `[doc_id]` on every claim + source URL | app "Evidence" tab |

## 4F. Self-evaluating response generation
| Requirement | Where | Proof |
|---|---|---|
| Check claims are supported | `src/verify.py` (verbatim, numbers next to metric, NLI, names) | app "Supported facts" tab |
| Check missing information | missing companies, unknown companies, missing sub-answers | app "Missing info" tab |
| Decide on more retrieval or abstention | retry with larger k, then abstain (`pipeline.py`) | "unanswerable" test questions |
| Not just asking the LLM | separate components, no self-judging | `EXAM_PREP.md` |
| Evaluate the verifier independently | true vs corrupted claims | `verification_eval.csv` |

## 4G. Resource-constrained optimisation
| Requirement | Where | Proof |
|---|---|---|
| Model size | NLI distilroberta vs electra-small; LLM 0.5B vs 1.5B | `F_nli_model_size.csv`, `E_llm_size_context.csv` |
| Chunk size | experiment A | `A_chunk_size.csv/.png` |
| Retrieval depth | experiment C | `C_retrieval_depth.csv/.png` |
| Embedding model | experiment B | `B_embedding_model.csv` |
| Exact vs approximate indexing | experiment D (+200k vectors) | `D_exact_vs_approx.csv` |
| Context length | experiment E (2 / 4 / 8 chunks) | `E_llm_size_context.csv` |
| Generation latency | experiment E + runtime in step 5 | `E_...csv`, `summary.md` |
| Justify final config by measurements | `recommend()` in step 6 | `recommended_config.json`, report §12 |

## 5. Evaluation
| Requirement | Where | Proof |
|---|---|---|
| ≥50 distinct test queries | `step4_make_eval.py` (57) | `eval/test_queries.jsonl` |
| Independently verified reference answers | XBRL facts (not indexed) + hand check | `eval/test_review.csv` ("verified_by_me") |
| Relevant source evidence | `relevant_docs` per query | test file |
| Eval separate from training / tuning | dev set for step 6; intent trained on other companies | report §13 |
| Retrieval + answer metrics | Hit@k, Recall@k, MRR, nDCG; accuracy, abstain, wrong-answer rate | `summary.md` |
| Baseline comparisons | dense-only baseline, NLI / intent / doc baselines | `summary.md` |
| Runtime | per-query mean / p50 / p95 | `summary.md` |
| Critical failure analysis | auto categories + your notes | `failures.csv`, report §14 |
| ≥1 ablation study | 5 ablations | `answer_quality.csv` |
| Explain unexpected results + limitations | report [WRITE] sections | report |

## 6. Deliverables
| Requirement | Where |
|---|---|
| App: upload, unseen queries, inspect evidence, compare strategies | `app.py` |
| Source code, model config, dependencies, run instructions | `src/`, `config.py`, `models/`, `requirements.txt` + `requirements-lock.txt`, `README.md`, `run_all.sh` |
| Dataset / access instructions, eval queries, ground truth, results | `step1_download_sec.py`, `data/`, `eval/`, `results/` |
| Technical report | `report/REPORT_DRAFT.md` (finish the [WRITE] parts) |
| AI usage declaration | `report/AI_USAGE_DECLARATION.md` |
