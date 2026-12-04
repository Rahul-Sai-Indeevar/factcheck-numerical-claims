# Phase scripts

The scripts each phase used while the system was being built. They are kept for the record.
They read model files from `.cache/` that the final pipeline no longer writes, so the
numbers in the main README come from `src/train.py` and `src/experiments.py`, not from here.

| Script | Phase | What it did |
| :--- | :--- | :--- |
| `tune_retrieval.py` | 2 | BM25 (k1, b) grid search on dev MRR |
| `ablate_dev.py` | 2 | rule classifier on live vs provided evidence |
| `tune_classifier.py` | 3 | LogisticRegression on provided train passages |
| `tune_classifier_live.py` | 3 | the same, on live BM25 train passages |
| `ablation_phase4.py` | 4 | evidence source, top_k, decomposed-question fusion |
| `tune_phase5.py` | 5 | top_k, C, class weight and label-weight sweep |
| `error_analysis.py` | 5 | per-taxonomy breakdown of dev errors |
| `make_plots.py` | 5 | figures, with the Phase 5 numbers typed in |
