"""Phase 4: comprehensive ablation study on dev.

Compares:
  - Classifier: FeatureClassifier vs RuleClassifier
  - Evidence source: live BM25 vs pre-retrieved mappings
  - top_k: 3 vs 5
Reports macro-F1 for each configuration.
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import f1_score

from src.utils import (
    VAL_CLAIMS,
    VAL_BM25_MAP,
    load_claims,
    norm,
    build_index_claim_pairs,
)
from src.retrieval import (
    retrieve_for_claims,
    load_pre_retrieved,
    EVIDENCE_CORPUS,
)
from src.classifier import (
    FeatureClassifier,
    RuleClassifier,
    LABELS,
)
from src.features import fit_feature_names
import pickle

CACHE_DIR = os.path.join(ROOT, '.cache')
MODEL_PATH = os.path.join(CACHE_DIR, 'feature_classifier_live.pkl')


def load_feature_clf():
    with open(MODEL_PATH, 'rb') as f:
        blob = pickle.load(f)
    clf = blob['clf']
    clf._fitted = True
    return clf


def run_config(name, claims, dev_labels, dev_pre, use_live, top_k, clf_obj,
               k1=1.5, b=0.75, use_fusion=False):
    """Run one ablation config and return macro-F1."""
    pairs = build_index_claim_pairs(claims)
    if use_fusion:
        # Fusion: retrieve per claim across sub-questions (slower)
        from src.retrieval import get_cached_fast_retriever, get_sub_questions, fuse_retrieval
        retriever = get_cached_fast_retriever(EVIDENCE_CORPUS, k1=k1, b=b)
        retrieved = []
        for idx, claim in pairs:
            sub_qs = get_sub_questions('English/decomposed_questions_with_mapped_bm25_evidence/val_claimdecomp_evidence_question_mapping.json', claim)
            if sub_qs:
                lists = [retriever.retrieve(q, top_k=top_k) for q in sub_qs]
                ev = fuse_retrieval(lists, top_k=top_k)
            else:
                ev = retriever.retrieve(claim, top_k=top_k)
            retrieved.append({'index': idx, 'claim': claim, 'evidences': ev})
    else:
        pre_retrieved = None if use_live else dev_pre
        retrieved = retrieve_for_claims(
            pairs, top_k=top_k, corpus_path=EVIDENCE_CORPUS,
            use_pre_retrieved=pre_retrieved, k1=k1, b=b,
        )

    preds = []
    for item in retrieved:
        if isinstance(clf_obj, FeatureClassifier):
            v = clf_obj.predict_verdict(
                item['claim'], item['evidences'],
                thresholds={l: 1.0 for l in LABELS})
        else:
            v = clf_obj.predict_verdict(item['claim'], item['evidences'])
        preds.append(v)

    f1 = f1_score(dev_labels, preds, labels=LABELS, average='macro', zero_division=0)
    return f1


def main():
    dev = load_claims(VAL_CLAIMS)
    dev_pre = load_pre_retrieved(VAL_BM25_MAP)
    dev_labels = [norm(c.get('label', 'Conflicting')) for c in dev]
    print('Dev claims: ' + str(len(dev)))

    clf = load_feature_clf()
    rule = RuleClassifier()

    # Fit feature names
    fit_feature_names([("x", [{"text": "dummy", "doc_id": "1", "score": 0.0, "rank": 1}])])

    configs = [
        # (name, use_live, top_k, classifier, use_fusion)
        ('Rule + pre-retrieved k=3 (Phase 1 baseline)', False, 3, rule, False),
        ('Rule + live BM25 k=3 (Phase 2)', True, 3, rule, False),
        ('Feature + pre-retrieved k=3', False, 3, clf, False),
        ('Feature + live BM25 k=3 (Phase 3 FINAL)', True, 3, clf, False),
        ('Feature + live BM25 k=5', True, 5, clf, False),
        ('Feature + live BM25 k=3 + decomp fusion', True, 3, clf, True),
    ]

    results = []
    for name, use_live, top_k, clf_obj, use_fusion in configs:
        print('\n=== ' + name + ' ===')
        t0 = time.time()
        f1 = run_config(name, dev, dev_labels, dev_pre, use_live, top_k,
                        clf_obj, use_fusion=use_fusion)
        dt = time.time() - t0
        print('Time: ' + format(dt, '.1f') + 's | Macro-F1: ' + format(f1, '.4f'))
        results.append((name, f1))

    print('\n' + '=' * 60)
    print('ABLATION SUMMARY (dev macro-F1)')
    print('=' * 60)
    for name, f1 in sorted(results, key=lambda x: -x[1]):
        print('  ' + format(f1, '.4f') + '  ' + name)


if __name__ == '__main__':
    main()
