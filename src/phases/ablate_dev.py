"""Phase 2: dev ablation comparing retrieval configs by macro-F1."""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import f1_score

from src.utils import (
    VAL_CLAIMS,
    VAL_BM25_MAP,
    load_claims,
    build_index_claim_pairs,
    get_claim_label,
    norm,
)
from src.retrieval import (
    retrieve_for_claims,
    load_pre_retrieved,
    EVIDENCE_CORPUS,
)
from src.classifier import predict_for_claims

LABELS = ['True', 'False', 'Conflicting']


def evaluate(config_name, retrieved, gold_by_index):
    predicted = predict_for_claims(retrieved)
    gold = []
    preds = []
    for item in predicted:
        idx = item['index']
        g = gold_by_index.get(idx)
        if g is None:
            continue
        gold.append(g)
        preds.append(norm(item.get('verdict', 'Conflicting')))

    if not gold:
        print(config_name + ': no labels')
        return None
    macro = f1_score(gold, preds, labels=LABELS, average='macro')
    print(config_name + ': macro-F1=' + format(macro, '.4f') +
          ' n=' + str(len(gold)))
    return macro


def main():
    dev = load_claims(VAL_CLAIMS)
    gold_by_index = {i: get_claim_label(c) for i, c in enumerate(dev)}
    pairs = build_index_claim_pairs(dev)
    pre_retrieved = load_pre_retrieved(VAL_BM25_MAP)

    configs = [
        ('Phase1 baseline (pre-retrieved, k=3)', {
            'top_k': 3, 'use_pre_retrieved': pre_retrieved,
            'k1': 1.5, 'b': 0.75, 'use_rerank': False,
            'use_sub_questions': False}),
        ('Pre-retrieved k=5 (no rerank)', {
            'top_k': 5, 'use_pre_retrieved': pre_retrieved,
            'k1': 1.5, 'b': 0.75, 'use_rerank': False,
            'use_sub_questions': False}),
        ('Tuned live BM25 (k1=1.2, b=0.75, k=5)', {
            'top_k': 5, 'use_pre_retrieved': None,
            'k1': 1.2, 'b': 0.75, 'use_rerank': False,
            'use_sub_questions': False, 'corpus_path': EVIDENCE_CORPUS}),
        ('Tuned + rerank (k1=1.2, b=0.75, k=5)', {
            'top_k': 5, 'use_pre_retrieved': None,
            'k1': 1.2, 'b': 0.75, 'use_rerank': True,
            'use_sub_questions': False, 'corpus_path': EVIDENCE_CORPUS}),
    ]

    results = {}
    for name, cfg in configs:
        print('\n--- ' + name + ' ---')
        retrieved = retrieve_for_claims(pairs, **cfg)
        macro = evaluate(name, retrieved, gold_by_index)
        results[name] = macro

    print('\n=== Summary ===')
    for name, macro in results.items():
        if macro is not None:
            print(name + ': ' + format(macro, '.4f'))


if __name__ == '__main__':
    main()
