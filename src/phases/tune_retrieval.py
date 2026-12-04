"""Phase 2: BM25 tuning on dev using MRR@1/MRR@5.

Builds relevance judgments from the decomposed-questions mapping
(val_claimdecomp_evidence_question_mapping.json) and grid-searches
(k1, b, top_k) to maximize MRR@5 on dev.
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.utils import (
    VAL_CLAIMS,
    VAL_DECOMP_MAP,
    EVIDENCE_CORPUS,
    load_claims,
    load_json,
)
from src.retrieval import (
    build_relevance_judgments,
    build_text_to_docid_index,
    judgments_to_docids,
    tune_on_dev,
)


def main():
    dev = load_claims(VAL_CLAIMS)
    dev_claims = [c['claim'] for c in dev]
    print('Dev claims: ' + str(len(dev_claims)))

    # 1. Relevance judgments from decomposed questions (top_k_doc passages)
    judgments = build_relevance_judgments(VAL_DECOMP_MAP)
    print('Claims with relevance judgments: ' + str(len(judgments)))

    # 2. Map relevant passage texts -> corpus doc_ids
    text_to_docid = build_text_to_docid_index(EVIDENCE_CORPUS)
    print('Corpus entries indexed: ' + str(len(text_to_docid)))

    relevance_docids = judgments_to_docids(judgments, text_to_docid)
    claims_with_relevant_docs = sum(1 for v in relevance_docids.values() if v)
    print('Claims with matched relevant doc_ids: ' + str(claims_with_relevant_docs))

    # Show match rate detail
    total_relevant_texts = sum(len(v) for v in judgments.values())
    total_matched = sum(len(v) for v in relevance_docids.values())
    print('Relevant texts: ' + str(total_relevant_texts) +
          ', matched to corpus doc_ids: ' + str(total_matched))

    # 3. Grid search (k1, b, top_k) maximizing MRR@5
    print('\nGrid search over (k1, b, top_k) ...')
    best, results = tune_on_dev(
        dev_claims,
        relevance_docids,
        k1_values=(1.2, 1.5, 2.0),
        b_values=(0.5, 0.75, 1.0),
        top_k_values=(3, 5, 10),
        corpus_path=EVIDENCE_CORPUS,
    )

    print('\n=== Tuning results (sorted by MRR@5 desc) ===')
    results_sorted = sorted(results, key=lambda r: r['MRR@5'], reverse=True)
    for r in results_sorted:
        print('k1={k1}  b={b}  top_k={top_k}  MRR@1={MRR@1:.4f}  MRR@5={MRR@5:.4f}'.format(**r))

    print('\n=== BEST ===')
    print('k1={k1}  b={b}  top_k={top_k}  MRR@1={MRR@1:.4f}  MRR@5={MRR@5:.4f}'.format(**best))


if __name__ == '__main__':
    main()
