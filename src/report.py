"""Score the prediction files and rebuild every number and chart in the README.

    python -m src.report

Reads predictions/, results/train_sweep.json, results/ablations.json and
results/mrr.json. Writes results/summary.json, results/error_analysis_dev.csv
and the PNGs in docs/figures/. The test gold file is read only here, to score
the final predictions/test_predictions.csv.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.model import LABELS
from src.utils import TEST_GOLD, VAL_CLAIMS, load_claims, norm

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "docs", "figures")
BLUE, ORANGE, GREEN, GREY, RED = "#2f6db5", "#e8862a", "#3a9a5b", "#b8b8b8", "#c8423b"
TAXONOMIES = ["statistical", "temporal", "comparison", "interval"]


def metrics(gold, pred):
    per = f1_score(gold, pred, labels=LABELS, average=None, zero_division=0)
    return {"macro_f1": round(float(np.mean(per)), 4),
            "accuracy": round(accuracy_score(gold, pred), 4),
            **{f"f1_{l}": round(float(v), 4) for l, v in zip(LABELS, per)},
            "confusion": confusion_matrix(gold, pred, labels=LABELS).tolist(),
            "n": len(gold)}


def read_preds(split):
    p = pd.read_csv(os.path.join(ROOT, "predictions", f"{split}_predictions.csv")).sort_values("index")
    return [norm(v) for v in p["verdict"]]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x" if ax.get_xlim()[1] < 2 else "y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    dev = load_claims(VAL_CLAIMS)
    gold_dev = [norm(c["label"]) for c in dev]
    pred_dev = read_preds("dev")
    gold_test = [norm(c["label"]) for c in load_claims(TEST_GOLD)]
    pred_test = read_preds("test")

    with open(os.path.join(ROOT, "models", "config.json")) as f:
        cfg = json.load(f)
    summary = {"config": cfg, "dev": metrics(gold_dev, pred_dev),
               "test": metrics(gold_test, pred_test), "taxonomy": {}}

    for t in TAXONOMIES:
        idx = [i for i, c in enumerate(dev) if c.get("taxonomy_label") == t]
        summary["taxonomy"][t] = metrics([gold_dev[i] for i in idx], [pred_dev[i] for i in idx])

    errs = pd.DataFrame({"index": range(len(dev)), "claim": [c["claim"] for c in dev],
                         "taxonomy": [c.get("taxonomy_label") for c in dev],
                         "gold": gold_dev, "pred": pred_dev})
    errs[errs.gold != errs.pred].to_csv(os.path.join(RES, "error_analysis_dev.csv"), index=False)

    with open(os.path.join(RES, "ablations.json")) as f:
        abl = json.load(f)
    with open(os.path.join(RES, "train_sweep.json")) as f:
        sweep = json.load(f)
    with open(os.path.join(RES, "mrr.json")) as f:
        mrr = json.load(f)
    summary["mrr_final"] = next(r for r in mrr["rows"] if r["final"])

    with open(os.path.join(RES, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # 1. ablations
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(abl) + 0.8))
    names = [a["system"] for a in abl][::-1]
    vals = [a["dev_macro_f1"] for a in abl][::-1]
    full = abl[0]["dev_macro_f1"]
    colors = [BLUE if n == "Final system" else (GREEN if v > full else GREY) for n, v in zip(names, vals)]
    ax.barh(names, vals, color=colors)
    ax.axvline(full, color=BLUE, linestyle="--", linewidth=1)
    for i, v in enumerate(vals):
        ax.text(v + 0.004, i, f"{v:.4f}", va="center", fontsize=8)
    ax.set_xlabel("dev macro-F1")
    ax.set_xlim(0, max(vals) + 0.08)
    style(ax)
    save(fig, "ablation.png")

    # 2. top_k sweep
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for mode, c in (("exact", BLUE), ("pruned", ORANGE)):
        pts = [(s["top_k"], s["dev_macro_f1"]) for s in sweep if s["stage"] == "top_k" and s["mode"] == mode]
        if pts:
            ax.plot(*zip(*pts), marker="o", color=c, label=f"{mode} BM25")
    ax.set_xlabel("passages per claim (top_k)")
    ax.set_ylabel("dev macro-F1")
    ax.legend(frameon=False)
    style(ax)
    save(fig, "top_k.png")

    # 3. confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for ax, split in zip(axes, ("dev", "test")):
        cm = np.array(summary[split]["confusion"])
        ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] / cm[i].sum() > 0.5 else "black")
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("predicted")
        ax.set_ylabel("gold")
        ax.set_title(f"{split} · macro-F1 {summary[split]['macro_f1']:.4f}", fontsize=10)
    save(fig, "confusion_matrices.png")

    # 4. taxonomy
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(TAXONOMIES))
    for i, (l, c) in enumerate(zip(LABELS, (GREEN, RED, ORANGE))):
        ax.bar(x + (i - 1) * 0.26, [summary["taxonomy"][t][f"f1_{l}"] for t in TAXONOMIES],
               0.26, color=c, label=f"F1 {l}")
    ax.set_xticks(x, [f"{t}\nn={summary['taxonomy'][t]['n']}" for t in TAXONOMIES])
    ax.set_ylabel("dev F1")
    ax.legend(frameon=False, ncol=3, fontsize=8)
    style(ax)
    save(fig, "taxonomy.png")

    print(json.dumps({k: summary[k] for k in ("dev", "test", "mrr_final")}, indent=1))


if __name__ == "__main__":
    main()
