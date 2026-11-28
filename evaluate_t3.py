"""Official scorer for IR Project Topic 2 (CheckThat! 2025 Task 3).

Reproduced from the project PDF. Computes macro-averaged F1 over the three
labels True / False / Conflicting, plus per-class F1 and a confusion matrix.

Usage:
    python evaluate_t3.py --gold data/val_claims_quantemp.json \
        --pred predictions/dev_predictions.csv
"""

import argparse
import json

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

LABELS = ["True", "False", "Conflicting"]


def norm(x):
    x = str(x).strip()
    if x.lower() in {"conflicting", "half true/false"}:
        return "Conflicting"
    else:
        return x.capitalize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    a = ap.parse_args()

    gold = [norm(g["label"]) for g in json.load(open(a.gold))]

    p = pd.read_csv(a.pred).sort_values("index")

    assert len(p) == len(gold), "expected {0} rows, got {1}".format(len(gold), len(p))

    assert list(p["index"]) == list(range(len(gold))), "index must be 0..N-1"

    pred = [norm(v) for v in p["verdict"]]

    bad = sorted(set(pred) - set(LABELS))
    assert not bad, "unknown labels: " + str(bad)

    print(classification_report(gold, pred, labels=LABELS, digits=4, zero_division=0))

    print("Confusion matrix (rows = gold, cols = predicted):", LABELS)
    print(confusion_matrix(gold, pred, labels=LABELS))

    print("Macro-F1: " + format(
        f1_score(gold, pred, labels=LABELS, average='macro'), '.4f'))
