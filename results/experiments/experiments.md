# Experiments (dev set only)

## Chosen configuration (from measurements)
- **CHUNK_WORDS** = `500`: best answer accuracy + hit@5 (0.542, 0.958); ties -> faster build
- **EMBED_MODEL** = `BAAI/bge-small-en-v1.5`: best adaptive hit@5/MRR (0.917/0.889); ties -> faster to embed (436.4s)
- **TOP_K** = `20`: answer accuracy 0.5 + hit@k 1.0; ties -> lower latency (k >= 3 so conflicts across documents stay visible)
- **INDEX_TYPE** = `exact`: 3915 vectors: exact search is fast enough and loses no neighbours; HNSW only pays off at larger scale (see 200k test)
- **GENERATOR** = `extractive`: extractive (no LLM) (5 chunks): accuracy 0.417 at 0.715s/answer; best accuracy, ties -> fastest

## A_chunk_size
|   chunk_words |   chunks |   build_s |   hit@5 |   mrr |   query_ms |   answer_acc |
|--------------:|---------:|----------:|--------:|------:|-----------:|-------------:|
|           150 |     7459 |     176.3 |   0.917 | 0.854 |       17.8 |        0.417 |
|           250 |     3915 |      90.3 |   0.875 | 0.816 |       12.9 |        0.542 |
|           500 |     1673 |      40.3 |   0.958 | 0.878 |       13.7 |        0.542 |

## B_embedding_model
| embed_model       |   dim |   build_s |   dense_hit@5 |   dense_mrr |   dense_query_ms |   adaptive_hit@5 |   adaptive_mrr |   adaptive_query_ms |
|:------------------|------:|----------:|--------------:|------------:|-----------------:|-----------------:|---------------:|--------------------:|
| all-MiniLM-L6-v2  |   384 |      90.1 |         0.5   |       0.306 |             14.2 |            0.875 |          0.816 |                15.7 |
| bge-small-en-v1.5 |   384 |     436.4 |         0.917 |       0.654 |             23.2 |            0.917 |          0.889 |                19.4 |

## C_retrieval_depth
|   k |   hit@k |   mrr |   answer_acc |   answer_latency_s |
|----:|--------:|------:|-------------:|-------------------:|
|   1 |   0.792 | 0.792 |        0.167 |              0.127 |
|   3 |   0.833 | 0.806 |        0.375 |              0.46  |
|   5 |   0.875 | 0.816 |        0.417 |              0.715 |
|  10 |   0.917 | 0.822 |        0.458 |              1.431 |
|  20 |   1     | 0.834 |        0.5   |              2.377 |

## D_exact_vs_approx
| index   |   vectors |   query_ms |   recall@10_vs_exact |   dense_hit@5 |   dense_mrr |   dense_query_ms |
|:--------|----------:|-----------:|---------------------:|--------------:|------------:|-----------------:|
| exact   |      3915 |      13.54 |                    1 |           0.5 |       0.306 |             13.5 |
| hnsw    |      3915 |      11.04 |                    1 |           0.5 |       0.306 |             15.4 |

## E_llm_size_context
| llm                   |   context_chunks |   answer_acc |   latency_s | note                                 |
|:----------------------|-----------------:|-------------:|------------:|:-------------------------------------|
| Qwen2.5-0.5B-Instruct |                2 |        0     |      72.1   | nan                                  |
| Qwen2.5-0.5B-Instruct |                4 |        0     |     132.4   | nan                                  |
| Qwen2.5-0.5B-Instruct |                8 |        0     |     320.1   | nan                                  |
| Qwen2.5-1.5B-Instruct |                2 |        0     |     814.8   | nan                                  |
| Qwen2.5-1.5B-Instruct |                4 |      nan     |     nan     | stopped: >800 s/answer on laptop CPU |
| extractive (no LLM)   |                5 |        0.417 |       0.715 | from experiment C, k=5               |

## F_nli_model_size
| model              |   params_M |   accuracy |   train_s |   ms_per_pair |
|:-------------------|-----------:|-----------:|----------:|--------------:|
| distilroberta-base |       82.1 |     0.7565 |    1040.6 |         13.49 |