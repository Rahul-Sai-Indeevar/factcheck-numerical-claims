"""End-to-end fact-checking pipeline: retrieve, featurize, classify, write CSV.

    python -m src.pipeline --split dev    # predictions/dev_predictions.csv + local score
    python -m src.pipeline --split test   # predictions/test_predictions.csv

The model and its settings (retrieval mode, top_k, C, mixing weight, label weights) are read
from models/verifier.pkl. If that file is missing, or with --retrain, the
model is trained first with src/train.py (about 2 minutes on a laptop CPU).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import classification_report, confusion_matrix

from src.model import LABELS, Verifier, featurize, macro_f1
from src.retrieval import EVIDENCE_CORPUS, retrieve_for_claims
from src.utils import (
    TEST_CLAIMS,
    VAL_CLAIMS,
    build_index_claim_pairs,
    get_claim_label,
    load_claims,
    norm,
)

PRED_DIR = os.path.join(ROOT, "predictions")
RESULTS_DIR = os.path.join(ROOT, "results")
MODEL_PATH = os.path.join(ROOT, "models", "verifier.pkl")


def load_model(retrain=False):
    if retrain or not os.path.exists(MODEL_PATH):
        from src import train
        sys.argv = sys.argv[:1]
        train.main()
    return Verifier.load(MODEL_PATH)


def run_split(split, retrain=False, top_k=None):
    model = load_model(retrain)
    cfg = model.config
    top_k = top_k or cfg["top_k"]
    claims = load_claims(VAL_CLAIMS if split == "dev" else TEST_CLAIMS)
    pairs = build_index_claim_pairs(claims)

    t0 = time.time()
    out = retrieve_for_claims(pairs, top_k=top_k, corpus_path=EVIDENCE_CORPUS,
                              use_pre_retrieved=None, k1=cfg["k1"], b=cfg["b"],
                              mode=cfg["retrieval"])
    print(f"Retrieved {len(out)} claims ({cfg['retrieval']} BM25, top_k={top_k}) "
          f"in {time.time() - t0:.1f}s")
    preds = model.predict(featurize([(o["claim"], o["evidences"]) for o in out]),
                          [o["claim"] for o in out])

    os.makedirs(PRED_DIR, exist_ok=True)
    df = pd.DataFrame({"index": range(len(claims)),
                       "claim": [c["claim"] for c in claims],
                       "verdict": [norm(p) for p in preds]})
    path = os.path.join(PRED_DIR, split + "_predictions.csv")
    df.to_csv(path, index=False)
    print(f"Wrote {os.path.relpath(path, ROOT)} ({len(df)} rows)")

    if split == "dev":
        gold = [get_claim_label(c) for c in claims]
        print(classification_report(gold, preds, labels=LABELS, digits=4, zero_division=0))
        cm = confusion_matrix(gold, preds, labels=LABELS)
        print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
        print(cm)
        f1 = macro_f1(gold, preds)
        print(f"Macro-F1: {f1:.4f}")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--retrain", action="store_true",
                    help="train models/verifier.pkl again before predicting")
    ap.add_argument("--top_k", type=int, default=None,
                    help="override the tuned top_k (for experiments only)")
    args = ap.parse_args()
    run_split(args.split, retrain=args.retrain, top_k=args.top_k)
