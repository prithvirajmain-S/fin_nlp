# Evaluation summary (test set)

Test queries: 57  |  documents: 36  |  chunks: 1673

## Retrieval strategies (document level, k=5/10)
| strategy   |   hit@5 |   recall@5 |   mrr |   ndcg@5 |   hit@10 |   recall@10 |   latency_s |
|:-----------|--------:|-----------:|------:|---------:|---------:|------------:|------------:|
| adaptive   |   1     |      0.714 | 0.978 |    0.773 |    1     |       0.714 |       0.024 |
| bm25       |   0.904 |      0.682 | 0.755 |    0.629 |    0.942 |       0.741 |       0.111 |
| dense      |   0.962 |      0.707 | 0.768 |    0.656 |    0.981 |       0.787 |       0.024 |
| graph      |   0.865 |      0.683 | 0.739 |    0.645 |    0.885 |       0.734 |       0.013 |
| hybrid     |   1     |      0.827 | 0.891 |    0.796 |    1     |       0.863 |       0.024 |

### Hit@5 / MRR by query type
| type     |   ('hit@5', 'adaptive') |   ('hit@5', 'bm25') |   ('hit@5', 'dense') |   ('hit@5', 'graph') |   ('hit@5', 'hybrid') |   ('mrr', 'adaptive') |   ('mrr', 'bm25') |   ('mrr', 'dense') |   ('mrr', 'graph') |   ('mrr', 'hybrid') |
|:---------|------------------------:|--------------------:|---------------------:|---------------------:|----------------------:|----------------------:|------------------:|-------------------:|-------------------:|--------------------:|
| change   |                       1 |               1     |                1     |                1     |                     1 |                 1     |             0.906 |              0.823 |              0.938 |               0.875 |
| compare  |                       1 |               1     |                1     |                1     |                     1 |                 1     |             1     |              0.667 |              1     |               1     |
| conflict |                       1 |               1     |                1     |                0.833 |                     1 |                 1     |             0.917 |              0.625 |              0.833 |               1     |
| lookup   |                       1 |               0.844 |                0.938 |                0.812 |                     1 |                 0.964 |             0.642 |              0.799 |              0.622 |               0.854 |

## Answer quality: full system, baseline, ablations
| system                                                      |   accuracy |   abstain_rate |   wrong_answer_rate |   mean_latency_s |
|:------------------------------------------------------------|-----------:|---------------:|--------------------:|-----------------:|
| FULL (adaptive + decomposition + filters + verification)    |      0.807 |          0.123 |               0.158 |            3.523 |
| BASELINE: dense top-k, no router/decomposition/verification |      0.544 |          0.158 |               0.351 |            0.112 |
| ABLATION - verification                                     |      0.807 |          0.053 |               0.193 |            0.128 |
| ABLATION - decomposition                                    |      0.561 |          0.123 |               0.404 |            3.133 |
| ABLATION - company/period filters                           |      0.807 |          0.123 |               0.158 |            3.224 |
| ABLATION - intent model (keyword rules instead)             |      0.789 |          0.105 |               0.175 |            3.604 |
| ABLATION - router (fixed hybrid fusion)                     |      0.596 |          0.123 |               0.368 |            2.94  |

### Accuracy by query type
| system                                                      |   change |   compare |   conflict |   lookup |   unanswerable |
|:------------------------------------------------------------|---------:|----------:|-----------:|---------:|---------------:|
| FULL (adaptive + decomposition + filters + verification)    |        1 |         1 |      0.167 |    0.812 |            1   |
| BASELINE: dense top-k, no router/decomposition/verification |        0 |         0 |      0     |    0.875 |            0.6 |
| ABLATION - verification                                     |        1 |         1 |      0.333 |    0.844 |            0.6 |
| ABLATION - decomposition                                    |        0 |         0 |      0.167 |    0.812 |            1   |
| ABLATION - company/period filters                           |        1 |         1 |      0.167 |    0.812 |            1   |
| ABLATION - intent model (keyword rules instead)             |        1 |         1 |      0.167 |    0.812 |            0.8 |
| ABLATION - router (fixed hybrid fusion)                     |        0 |         0 |      0.167 |    0.875 |            1   |

## Verification mechanism (evaluated independently)
| verifier             |   cases |   accuracy |   precision_supported |   recall_supported |    f1 |   false_accepts |
|:---------------------|--------:|-----------:|----------------------:|-------------------:|------:|----------------:|
| numbers only         |     126 |      0.96  |                 0.935 |              0.906 | 0.921 |               2 |
| NLI only             |     126 |      0.746 |                 0     |              0     | 0     |               0 |
| numbers + NLI (used) |     126 |      0.96  |                 0.935 |              0.906 | 0.921 |               2 |

## NLI model vs baselines (MultiNLI mismatched test)
| model                              |   params_M |   accuracy |   macro_f1 |   tfidf_baseline_acc |   majority_acc |   train_s |   ms_per_pair |
|:-----------------------------------|-----------:|-----------:|-----------:|---------------------:|---------------:|----------:|--------------:|
| distilroberta-base                 |       82.1 |      0.721 |   0.718352 |                0.463 |         0.3095 |     507.9 |         17.54 |
| google/electra-small-discriminator |       13.5 |      0.607 |   0.594369 |                0.463 |         0.3095 |     164.2 |          8.17 |

## Intent classifier
{"rule_accuracy": 0.7894736842105263, "embedding_lr_accuracy": 1.0, "n": 57}

## Document classifier (leave-one-out)
{"rule_accuracy": 0.5833333333333334, "tfidf_lr_accuracy": 1.0, "n_docs": 36}

## Runtime (full system, per query)
{"mean_s": 3.523, "p50_s": 3.082, "p95_s": 6.486, "max_s": 7.122}

## Multi-step: does the answer need combined evidence?
14 change/compare answers; used >1 document: 14; a single passage contained all values: 9. Compare with the 'ABLATION - decomposition' row above.

## Failures: 11 (see failures.csv)
| auto_category                                                         |   count |
|:----------------------------------------------------------------------|--------:|
| wrong value extracted (table column / period / metric mix-up)         |       5 |
| false genuine contradiction flagged                                   |       4 |
| wrongly abstained (verification too strict or evidence not retrieved) |       2 |