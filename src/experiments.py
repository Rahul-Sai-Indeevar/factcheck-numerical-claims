"""Ablations and retrieval metrics on dev. Writes results/ablations.json and results/mrr.json.

    python -m src.experiments

Run after src.train (it reuses the cached retrieval and models/config.json).
Every ablation changes one thing in the final system, retrains on train and
re-tunes the label weights on dev, so each row is a fair comparison.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.classifier_rule import predict_verdict as rule_verdict
from src.model import FEATURE_GROUPS, columns_without, featurize, macro_f1
from src.retrieval import (
    EVIDENCE_CORPUS,
    build_relevance_judgments,
    build_text_to_docid_index,
    compute_mrr,
    get_retriever,
    judgments_to_docids,
    rerank_with_numbers,
)
from src.train import CONFIG_PATH, RESULTS_DIR, cut, fit_eval, labels_of, pre_retrieved, retrieved
from src.utils import VAL_CLAIMS, VAL_DECOMP_MAP, load_claims


def ablations(cfg):
    ytr, ydev = labels_of("train"), labels_of("dev")
    mode, k = cfg["retrieval"], cfg["top_k"]
    C, cw = cfg["C"], cfg["class_weight"]
    tr, dev = cut(retrieved("train", mode), k), cut(retrieved("dev", mode), k)
    Xtr, Xdev = featurize(tr), featurize(dev)
    rows = []

    def add(name, f1, note=""):
        rows.append({"system": name, "dev_macro_f1": round(f1, 4), "note": note})
        print(f"  {f1:.4f}  {name}", flush=True)

    _, full = fit_eval(Xtr, ytr, Xdev, ydev, C=C, class_weight=cw)
    add("Final system", full, f"{mode} BM25, top_k={k}, LR C={C}, tuned label weights")

    _, f1 = fit_eval(Xtr, ytr, Xdev, ydev, C=C, class_weight=cw, tune=False)
    add("- label-weight tuning", f1, "argmax of LR probabilities")

    _, f1 = fit_eval(Xtr, ytr, Xdev, ydev, C=C, class_weight=None)
    add("- balanced class weights", f1, "class_weight=None")

    for g in FEATURE_GROUPS:
        cols = columns_without([g])
        _, f1 = fit_eval(Xtr, ytr, Xdev, ydev, C=C, class_weight=cw, columns=cols)
        add(f"- {g} features", f1, f"{len(cols)} of {Xtr.shape[1]} features left")

    other = "pruned" if mode == "exact" else "exact"
    Xtr2 = featurize(cut(retrieved("train", other), k))
    Xdev2 = featurize(cut(retrieved("dev", other), k))
    _, f1 = fit_eval(Xtr2, ytr, Xdev2, ydev, C=C, class_weight=cw)
    add(f"{other} BM25 instead of {mode}", f1,
        "pruned = score only docs with the rarest query term (Phase 2 retriever)")

    rr_tr = [(c, rerank_with_numbers(c, evs)[:k]) for c, evs in retrieved("train", mode)]
    rr_dev = [(c, rerank_with_numbers(c, evs)[:k]) for c, evs in retrieved("dev", mode)]
    _, f1 = fit_eval(featurize(rr_tr), ytr, featurize(rr_dev), ydev, C=C, class_weight=cw)
    add("+ number-aware reranking of top 10", f1, "BM25 score + 1.5 x matching numbers")

    pre_tr, pre_dev = pre_retrieved("train"), pre_retrieved("dev")
    _, f1 = fit_eval(featurize(pre_tr), ytr, featurize(pre_dev), ydev, C=C, class_weight=cw)
    add("Provided BM25 passages (train + dev) instead of live BM25", f1,
        "claim_to_bm25_evidence_mapping, up to 3 passages; not available for test")

    _, f1 = fit_eval(featurize(pre_tr), ytr, Xdev, ydev, C=C, class_weight=cw)
    add("Train on provided passages, predict on live BM25", f1, "evidence mismatch")

    no_ev_tr = [(c, []) for c, _ in tr]
    no_ev_dev = [(c, []) for c, _ in dev]
    _, f1 = fit_eval(featurize(no_ev_tr), ytr, featurize(no_ev_dev), ydev, C=C, class_weight=cw)
    add("No evidence (classifier sees zeros)", f1, "lower bound for the classifier")

    add("Rule classifier on the same evidence", macro_f1(ydev, [rule_verdict(c, e) for c, e in dev]),
        "Phase 1 rules: number match -> True, number clash -> False, else Conflicting")

    add("Always 'False' (majority class)", macro_f1(ydev, ["False"] * len(ydev)))
    return rows


def mrr(cfg):
    """MRR@1 / MRR@5 on dev. Relevant = passages the organisers' BM25 returned
    for the claim's decomposed sub-questions, matched to corpus doc_ids by text."""
    dev = load_claims(VAL_CLAIMS)
    judg = judgments_to_docids(build_relevance_judgments(VAL_DECOMP_MAP),
                               build_text_to_docid_index(EVIDENCE_CORPUS))
    claims = [c["claim"] for c in dev]
    covered = [c for c in claims if judg.get(c)]
    print(f"  dev claims with at least one relevant doc: {len(covered)} of {len(claims)}")

    rows = []
    settings = [("exact", 1.5, 0.75, False), ("pruned", 1.5, 0.75, False),
                ("exact", 1.5, 0.75, True)]
    settings += [("exact", k1, b, False) for k1 in (0.9, 1.2, 2.0) for b in (0.4, 0.75, 1.0)]
    settings += [("exact", 1.5, b, False) for b in (0.4, 1.0)]
    for mode, k1, b, rerank in settings:
        r = get_retriever(mode, EVIDENCE_CORPUS, k1=k1, b=b)
        ranked = {}
        for c in covered:
            evs = r.retrieve(c, top_k=10 if rerank else 5)
            if rerank:
                evs = rerank_with_numbers(c, evs)
            ranked[c] = [e["doc_id"] for e in evs[:5]]
        m = compute_mrr(ranked, judg, k_values=(1, 5))
        row = {"retrieval": mode, "k1": k1, "b": b, "number_rerank": rerank,
               "MRR@1": round(m[1], 4), "MRR@5": round(m[5], 4),
               "final": (mode, k1, b, rerank) == (cfg["retrieval"], cfg["k1"], cfg["b"], False)}
        rows.append(row)
        print(f"  {mode:6s} k1={k1} b={b} rerank={rerank}  MRR@1 {m[1]:.4f}  MRR@5 {m[5]:.4f}",
              flush=True)
    return {"n_dev_claims": len(claims), "n_with_judgments": len(covered), "rows": rows}


def main():
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Ablations (dev macro-F1)")
    rows = ablations(cfg)
    with open(os.path.join(RESULTS_DIR, "ablations.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("Retrieval (dev MRR)")
    m = mrr(cfg)
    with open(os.path.join(RESULTS_DIR, "mrr.json"), "w") as f:
        json.dump(m, f, indent=2)


if __name__ == "__main__":
    main()
