"""Train the final verdict model. Every choice is made on dev.

    python -m src.train

Steps:
  1. Retrieve the top 10 passages for every train and dev claim with live BM25
     (k1=1.5, b=0.75), once per retrieval mode. Cached in .cache/.
  2. Sweep top_k (1-10) and the BM25 mode (exact / pruned) with C=0.3,
     balanced classes. Keep the best dev macro-F1.
  3. Sweep C and class_weight at that top_k.
  4. Train the claim-text model (TF-IDF of the claim, LR) and sweep its C and
     the mixing weight alpha between the two models.
  5. Tune one weight per label on dev (coordinate ascent over a fixed grid).
  6. Save models/verifier.pkl, models/config.json and results/train_sweep.json.

Train evidence comes from the same live retriever as dev and test evidence.
The test files are never opened here.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np

from src.model import (LABELS, ClaimTextModel, Verifier, featurize, macro_f1, tune_weights,
                       weighted_argmax)
from src.retrieval import EVIDENCE_CORPUS, load_pre_retrieved, retrieve_for_claims
from src.utils import (
    TEST_CLAIMS,
    TRAIN_BM25_MAP,
    TRAIN_CLAIMS,
    VAL_BM25_MAP,
    VAL_CLAIMS,
    build_index_claim_pairs,
    load_claims,
    norm,
)

CACHE_DIR = os.path.join(ROOT, ".cache")
MODEL_DIR = os.path.join(ROOT, "models")
RESULTS_DIR = os.path.join(ROOT, "results")
MODEL_PATH = os.path.join(MODEL_DIR, "verifier.pkl")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")

K1, B = 1.5, 0.75
K_MAX = 10
TOP_KS = (1, 2, 3, 4, 5, 6, 7, 8, 10)
MODES = ("exact", "pruned")
CS = (0.03, 0.1, 0.3, 1.0, 3.0)
CLASS_WEIGHTS = ("balanced", None)
TEXT_CS = (0.1, 0.3, 1.0, 3.0)
ALPHAS = tuple(round(a, 1) for a in np.arange(0.0, 1.01, 0.1))

SPLIT_FILES = {"train": TRAIN_CLAIMS, "dev": VAL_CLAIMS, "test": TEST_CLAIMS}


def labels_of(split):
    return [norm(c.get("label", "Conflicting")) for c in load_claims(SPLIT_FILES[split])]


def retrieved(split, mode="exact", k1=K1, b=B, k_max=K_MAX):
    """[(claim, top-k_max evidences)] in file order, cached on disk."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"ret_{split}_{mode}_k1{k1}_b{b}_top{k_max}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    claims = load_claims(SPLIT_FILES[split])
    pairs = build_index_claim_pairs(claims)
    t0 = time.time()
    out = retrieve_for_claims(pairs, top_k=k_max, corpus_path=EVIDENCE_CORPUS,
                              use_pre_retrieved=None, k1=k1, b=b, mode=mode)
    ce = [(o["claim"], o["evidences"]) for o in out]
    print(f"  retrieved {split} ({mode}): {len(ce)} claims in {time.time() - t0:.0f}s", flush=True)
    with open(path, "wb") as f:
        pickle.dump(ce, f, protocol=pickle.HIGHEST_PROTOCOL)
    return ce


def pre_retrieved(split):
    """[(claim, evidences)] from the project's claim_to_bm25_evidence_mapping."""
    mapping = load_pre_retrieved(TRAIN_BM25_MAP if split == "train" else VAL_BM25_MAP)
    ce = []
    for c in load_claims(SPLIT_FILES[split]):
        texts = mapping.get(c["claim"], [])
        ce.append((c["claim"], [{"doc_id": str(i), "text": t, "score": 0.0, "rank": i + 1}
                                for i, t in enumerate(texts)]))
    return ce


def cut(ce, k):
    return [(c, evs[:k]) for c, evs in ce]


def fused(p_evidence, p_text, alpha):
    if p_text is None or alpha == 0:
        return p_evidence
    return alpha * p_text + (1 - alpha) * p_evidence


def fit_eval(Xtr, ytr, Xdev, ydev, C=0.3, class_weight="balanced", columns=None,
             tune=True, p_text=None, alpha=0.0):
    """Fit the evidence model on train, mix with the claim-text dev probabilities
    (if given), optionally tune label weights on dev. Returns (model, dev F1)."""
    m = Verifier(C=C, class_weight=class_weight, columns=columns).fit(Xtr, ytr)
    p = fused(m.evidence_proba(Xdev), p_text, alpha)
    if tune:
        m.weights = tune_weights(p, ydev)
    return m, macro_f1(ydev, weighted_argmax(p, m.weights))


def claims_of(split):
    return [c["claim"] for c in load_claims(SPLIT_FILES[split])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    args = ap.parse_args()

    ytr, ydev = labels_of("train"), labels_of("dev")
    sweep = []

    print("Sweep 1: retrieval mode x top_k (C=0.3, balanced, tuned label weights)")
    best = None
    feats = {}
    for mode in args.modes:
        tr, dev = retrieved("train", mode), retrieved("dev", mode)
        for k in TOP_KS:
            Xtr, Xdev = featurize(cut(tr, k)), featurize(cut(dev, k))
            feats[(mode, k)] = (Xtr, Xdev)
            _, f1 = fit_eval(Xtr, ytr, Xdev, ydev)
            sweep.append({"stage": "top_k", "mode": mode, "top_k": k, "C": 0.3,
                          "class_weight": "balanced", "dev_macro_f1": round(f1, 4)})
            print(f"  {mode:6s} top_k={k:2d}  dev macro-F1 {f1:.4f}", flush=True)
            if best is None or f1 > best["dev_macro_f1"] + 1e-12:
                best = {"mode": mode, "top_k": k, "C": 0.3, "class_weight": "balanced",
                        "dev_macro_f1": f1}

    print(f"Sweep 2: C x class_weight at {best['mode']} top_k={best['top_k']}")
    Xtr, Xdev = feats[(best["mode"], best["top_k"])]
    for C in CS:
        for cw in CLASS_WEIGHTS:
            _, f1 = fit_eval(Xtr, ytr, Xdev, ydev, C=C, class_weight=cw)
            sweep.append({"stage": "C", "mode": best["mode"], "top_k": best["top_k"],
                          "C": C, "class_weight": cw, "dev_macro_f1": round(f1, 4)})
            print(f"  C={C:<5} class_weight={str(cw):8s}  dev macro-F1 {f1:.4f}", flush=True)
            if f1 > best["dev_macro_f1"] + 1e-12:
                best.update(C=C, class_weight=cw, dev_macro_f1=f1)

    print("Sweep 3: claim-text model C x mixing weight alpha")
    ev_model, _ = fit_eval(Xtr, ytr, Xdev, ydev, C=best["C"], class_weight=best["class_weight"])
    p_ev = ev_model.evidence_proba(Xdev)
    ctr, cdev = claims_of("train"), claims_of("dev")
    best.update(text_C=None, alpha=0.0)
    texts = {}
    for tc in TEXT_CS:
        texts[tc] = ClaimTextModel(C=tc).fit(ctr, ytr)
        p_t = texts[tc].proba(cdev)
        for a in ALPHAS:
            p = fused(p_ev, p_t, a)
            f1 = macro_f1(ydev, weighted_argmax(p, tune_weights(p, ydev)))
            sweep.append({"stage": "text", "text_C": tc, "alpha": a, "dev_macro_f1": round(f1, 4)})
            if f1 > best["dev_macro_f1"] + 1e-12:
                best.update(text_C=tc, alpha=a, dev_macro_f1=f1)
        print(f"  text C={tc:<4} best so far: text_C={best['text_C']} alpha={best['alpha']} "
              f"dev macro-F1 {best['dev_macro_f1']:.4f}", flush=True)

    model = ev_model
    if best["text_C"] is not None:
        model.text, model.alpha = texts[best["text_C"]], best["alpha"]
    p = model.proba(Xdev, cdev)
    model.weights = tune_weights(p, ydev)
    f1 = macro_f1(ydev, model.predict(Xdev, cdev))
    config = {"retrieval": best["mode"], "k1": K1, "b": B, "top_k": best["top_k"],
              "C": best["C"], "class_weight": best["class_weight"],
              "text_C": best["text_C"], "alpha": best["alpha"],
              "label_weights": model.weights, "dev_macro_f1": round(f1, 4),
              "n_features": int(Xtr.shape[1])}
    model.config = config

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "train_sweep.json"), "w") as f:
        json.dump(sweep, f, indent=2)
    print("Final config:", json.dumps(config))
    print(f"Saved {os.path.relpath(MODEL_PATH, ROOT)}")


if __name__ == "__main__":
    main()
