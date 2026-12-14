#!/bin/bash
# Runs the whole pipeline in the right order. Stops at the first error.
set -e
python step1_download_sec.py
python step2_build_index.py
python step3_train_nli.py --n_train 8000
python step3_train_nli.py --base google/electra-small-discriminator --out models/nli_small --n_train 8000
python step4_make_eval.py
python step6_experiments.py --quick --apply
python step2_build_index.py          # rebuild with the chosen chunk size / embedding model
python step5_evaluate.py
python step7_make_report.py
pip freeze > requirements-lock.txt   # exact versions, for reproducibility
echo "Done. Open results/summary.md and report/REPORT_DRAFT.md"
