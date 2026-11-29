"""Retrieval over the evidence corpus with tuning support (Phase 2).

Features:
  - Fast BM25 with inverted index over the ~426K-snippet corpus.
  - Pre-retrieved BM25 mappings for train/dev (project-provided).
  - MRR@K evaluation using decomposed-question top_k_doc as relevance judgments.
  - BM25 hyperparameter tuning (k1, b) and top-K selection on dev.
  - Query variants: raw claim vs. decomposed sub-questions (fusion).
  - Number-aware reranking: boost passages containing claim numbers.
  - Cached index (built once).
"""

from __future__ import annotations

import os
import pickle
import re

import numpy as np
from rank_bm25 import BM25Okapi

from src.utils import (
    EVIDENCE_CORPUS,
    TRAIN_BM25_MAP,
    VAL_BM25_MAP,
    TEST_DECOMP_MAP,
    VAL_DECOMP_MAP,
    load_evidence_corpus,
    load_json,
)

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.cache')
BM25_CACHE = os.path.join(CACHE_DIR, 'bm25_retriever.pkl')
FAST_CACHE = os.path.join(CACHE_DIR, 'fast_bm25_retriever.pkl')

_NUMBER_RE = re.compile(r"\d[\d,\.]*")


def tokenize(text):
    return str(text).lower().split()


def extract_numbers(text):
    nums = set()
    for m in _NUMBER_RE.findall(str(text)):
        norm = m.replace(',', '').replace('.', '')
        if norm.isdigit() and len(norm) >= 2:
            nums.add(norm)
    return nums


# ---------------------------------------------------------------------------
# Fast BM25 retriever (inverted index)
# ---------------------------------------------------------------------------
class FastBM25Retriever:
    """BM25 retriever using an inverted index.

    Only documents that share at least one term with the query are scored,
    making retrieval over the 426K-doc corpus fast (~0.001 s/query).
    """

    def __init__(self, corpus=None, k1=1.5, b=0.75):
        self.corpus = corpus or load_evidence_corpus(EVIDENCE_CORPUS)
        self.doc_ids = list(self.corpus.keys())
        self.texts = [self.corpus[did] for did in self.doc_ids]
        self.N = len(self.doc_ids)
        self.k1 = k1
        self.b = b

        # Inverted index: term -> {doc_idx: term_freq}
        self.index = {}
        self.doc_len = [0] * self.N
        for didx, text in enumerate(self.texts):
            tokens = tokenize(text)
            self.doc_len[didx] = len(tokens)
            for t in tokens:
                self.index.setdefault(t, {})
                self.index[t][didx] = self.index[t].get(didx, 0) + 1

        # IDF
        self.idf = {}
        for t, postings in self.index.items():
            df = len(postings)
            self.idf[t] = np.log((self.N - df + 0.5) / (df + 0.5) + 1.0)

        self.avgdl = sum(self.doc_len) / self.N if self.N else 0.0

    def retrieve(self, query, top_k=3):
        """Return top_k passages for a query.

        Each result: {doc_id, text, score, rank}.
        """
        tokenized_query = [t for t in tokenize(query) if t in self.index]
        if not tokenized_query:
            return []

        # Candidate docs: postings of the rarest query term (small candidate set).
        rarest = min(tokenized_query, key=lambda t: len(self.index[t]))
        candidates = list(self.index[rarest].keys())

        scores = {}
        for didx in candidates:
            score = 0.0
            for t in tokenized_query:
                if didx not in self.index[t]:
                    continue
                tf = self.index[t][didx]
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[didx] / self.avgdl)
                score += self.idf[t] * (tf * (self.k1 + 1)) / denom
            scores[didx] = score

        top_idx = sorted(scores, key=scores.get, reverse=True)[:top_k]
        results = []
        for rank, idx in enumerate(top_idx, start=1):
            results.append({
                'doc_id': self.doc_ids[idx],
                'text': self.texts[idx],
                'score': float(scores[idx]),
                'rank': rank,
            })
        return results

    def retrieve_many(self, queries, top_k=3):
        return [self.retrieve(q, top_k=top_k) for q in queries]


def get_cached_fast_retriever(corpus_path=None, k1=1.5, b=0.75, force_rebuild=False):
    """Build or load a cached FastBM25Retriever."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not force_rebuild and os.path.exists(FAST_CACHE):
        with open(FAST_CACHE, 'rb') as f:
            retriever = pickle.load(f)
            # Allow overriding k1/b without rebuild
            retriever.k1 = k1
            retriever.b = b
            return retriever
    retriever = FastBM25Retriever(
        load_evidence_corpus(corpus_path or EVIDENCE_CORPUS), k1=k1, b=b)
    with open(FAST_CACHE, 'wb') as f:
        pickle.dump(retriever, f)
    return retriever


# ---------------------------------------------------------------------------
# Pre-retrieved mappings (train / dev)
# ---------------------------------------------------------------------------
def load_pre_retrieved(mapping_path):
    """Load a claim->evidences mapping file.

    Returns dict: claim_text -> list of evidence passage strings.
    """
    data = load_json(mapping_path)
    mapping = {}
    for item in data:
        claim = item.get('claim', '')
        passages = []
        for ev in item.get('evidences', []):
            for doc in ev.get('top_k_doc', []):
                passages.append(doc)
        mapping[claim] = passages
    return mapping


# ---------------------------------------------------------------------------
# Relevance judgments from decomposed questions (for MRR)
# ---------------------------------------------------------------------------
def build_relevance_judgments(mapping_path):
    """Build {claim: set of relevant passage texts} from a decomposed mapping.

    Uses the top_k_doc passage(s) from each sub-question as relevant evidence.
    """
    data = load_json(mapping_path)
    judgments = {}
    for item in data:
        claim = item.get('claim', '')
        relevant = set()
        for ev in item.get('evidences', []):
            for doc in ev.get('top_k_doc', []):
                if doc:
                    relevant.add(doc)
        judgments[claim] = relevant
    return judgments


def build_text_to_docid_index(corpus_path=None):
    """Build {passage_text: doc_id} from the full corpus (exact match)."""
    corpus = load_evidence_corpus(corpus_path or EVIDENCE_CORPUS)
    return {text: did for did, text in corpus.items()}


def judgments_to_docids(judgments, text_to_docid):
    """Convert {claim: set of relevant texts} -> {claim: set of relevant doc_ids}."""
    out = {}
    for claim, texts in judgments.items():
        docids = set()
        for t in texts:
            if t in text_to_docid:
                docids.add(text_to_docid[t])
        out[claim] = docids
    return out


# ---------------------------------------------------------------------------
# MRR computation
# ---------------------------------------------------------------------------
def compute_mrr(retrieved_per_claim, relevant_per_claim, k_values=(1, 5)):
    """Compute MRR@K for each k.

    retrieved_per_claim: {claim: list of retrieved doc_ids (ranked)}
    relevant_per_claim:  {claim: set of relevant doc_ids}
    Returns: {k: mrr_value}
    """
    results = {k: 0.0 for k in k_values}
    n = len(retrieved_per_claim)
    if n == 0:
        return results
    for claim, ranked in retrieved_per_claim.items():
        relevant = relevant_per_claim.get(claim, set())
        if not relevant:
            continue
        for k in k_values:
            top_k = ranked[:k]
            rr = 0.0
            for rank, doc_id in enumerate(top_k, start=1):
                if doc_id in relevant:
                    rr = 1.0 / rank
                    break
            results[k] += rr
    for k in k_values:
        results[k] /= n
    return results


# ---------------------------------------------------------------------------
# Query variants
# ---------------------------------------------------------------------------
def get_sub_questions(mapping_path, claim):
    """Return list of sub-question strings for a claim (from decomposed mapping)."""
    data = load_json(mapping_path)
    for item in data:
        if item.get('claim', '') == claim:
            qs = []
            for ev in item.get('evidences', []):
                q = ev.get('questions', '')
                if q:
                    qs.append(q.strip())
            return qs
    return []


def fuse_retrieval(retrieval_lists, top_k=3):
    """Fuse multiple ranked retrieval lists using reciprocal rank fusion.

    retrieval_lists: list of lists of {doc_id, text, score, rank}
    Returns fused list of {doc_id, text, score, rank} (top_k).
    """
    rrf_scores = {}
    texts = {}
    for ret_list in retrieval_lists:
        for item in ret_list:
            did = item['doc_id']
            rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / item['rank']
            texts.setdefault(did, item['text'])
    ranked = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
    results = []
    for rank, did in enumerate(ranked, start=1):
        results.append({
            'doc_id': did,
            'text': texts[did],
            'score': float(rrf_scores[did]),
            'rank': rank,
        })
    return results


# ---------------------------------------------------------------------------
# Number-aware reranking
# ---------------------------------------------------------------------------
def rerank_with_numbers(claim, evidences, boost=1.5):
    """Rerank evidences by boosting those containing claim numbers.

    Returns a new list sorted by adjusted score (descending).
    """
    claim_nums = extract_numbers(claim)
    if not claim_nums or not evidences:
        return evidences

    scored = []
    for e in evidences:
        ev_nums = extract_numbers(e.get('text', ''))
        overlap = len(claim_nums & ev_nums)
        # adjusted score = bm25 score + boost * number_overlap
        adj = e.get('score', 0.0) + boost * overlap
        scored.append((adj, e))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = []
    for rank, (adj, e) in enumerate(scored, start=1):
        results.append({
            'doc_id': e['doc_id'],
            'text': e['text'],
            'score': float(adj),
            'rank': rank,
        })
    return results


# ---------------------------------------------------------------------------
# Main retrieval entry point
# ---------------------------------------------------------------------------
def retrieve_for_claims(
    index_claim_pairs,
    top_k=3,
    corpus_path=None,
    use_pre_retrieved=None,
    k1=1.5,
    b=0.75,
    use_rerank=False,
    use_sub_questions=False,
    sub_questions_map=None,
):
    """Retrieve evidence for several claims.

    Parameters
    ----------
    index_claim_pairs : list of (index, claim)
    top_k : int
    use_pre_retrieved : dict claim->passages, or None (use live BM25)
    k1, b : BM25 hyperparameters
    use_rerank : apply number-aware reranking
    use_sub_questions : fuse retrieval across decomposed sub-questions
    sub_questions_map : dict claim->list of sub-question strings (or path)

    Returns list of {index, claim, evidences: [{doc_id, text, score, rank}]}.
    """
    out = []
    retriever = None
    if use_pre_retrieved is None:
        retriever = get_cached_fast_retriever(corpus_path, k1=k1, b=b)

    # Resolve sub-questions map
    sub_map = None
    if use_sub_questions:
        if isinstance(sub_questions_map, str):
            sub_map = load_json(sub_questions_map)
            # convert to claim->qs
            sub_map = {
                item.get('claim', ''): [
                    ev.get('questions', '').strip()
                    for ev in item.get('evidences', [])
                    if ev.get('questions', '').strip()
                ]
                for item in sub_map
            }
        elif sub_questions_map is not None:
            sub_map = sub_questions_map

    for idx, claim in index_claim_pairs:
        # Pre-retrieved (dev train mappings)
        if use_pre_retrieved and claim in use_pre_retrieved:
            passages = use_pre_retrieved[claim][:top_k]
            evidences = []
            for rank, text in enumerate(passages, start=1):
                evidences.append({
                    'doc_id': str(rank),
                    'text': text,
                    'score': 0.0,
                    'rank': rank,
                })
            if use_rerank:
                evidences = rerank_with_numbers(claim, evidences)
            out.append({'index': idx, 'claim': claim, 'evidences': evidences})
            continue

        # Live BM25
        if retriever is None:
            retriever = get_cached_fast_retriever(corpus_path, k1=k1, b=b)

        if use_sub_questions and sub_map and claim in sub_map:
            # Fuse retrieval across sub-questions
            lists = []
            for qs in sub_map[claim]:
                lists.append(retriever.retrieve(qs, top_k=top_k))
            evidences = fuse_retrieval(lists, top_k=top_k)
        else:
            evidences = retriever.retrieve(claim, top_k=top_k)

        if use_rerank:
            evidences = rerank_with_numbers(claim, evidences)

        out.append({'index': idx, 'claim': claim, 'evidences': evidences})

    return out


# ---------------------------------------------------------------------------
# BM25 tuning on dev
# ---------------------------------------------------------------------------
def tune_on_dev(
    dev_claims,
    relevance_docids,
    k1_values=(1.2, 1.5, 2.0),
    b_values=(0.5, 0.75, 1.0),
    top_k_values=(3, 5, 10),
    corpus_path=None,
):
    """Grid search over (k1, b, top_k) maximizing MRR@5 on dev.

    dev_claims: list of claim strings
    relevance_docids: {claim: set of relevant doc_ids}
    Returns: (best_params, results_list) where best_params = {k1, b, top_k}
    """
    results = []
    best = None
    best_mrr = -1.0

    for k1 in k1_values:
        for b in b_values:
            retriever = get_cached_fast_retriever(
                corpus_path, k1=k1, b=b, force_rebuild=False)
            for top_k in top_k_values:
                retrieved = {}
                for claim in dev_claims:
                    ev = retriever.retrieve(claim, top_k=top_k)
                    retrieved[claim] = [e['doc_id'] for e in ev]
                mrr = compute_mrr(retrieved, relevance_docids, k_values=(1, 5))
                entry = {
                    'k1': k1, 'b': b, 'top_k': top_k,
                    'MRR@1': mrr[1], 'MRR@5': mrr[5],
                }
                results.append(entry)
                if mrr[5] > best_mrr:
                    best_mrr = mrr[5]
                    best = {'k1': k1, 'b': b, 'top_k': top_k,
                            'MRR@1': mrr[1], 'MRR@5': mrr[5]}

    return best, results


if __name__ == '__main__':
    from src.utils import load_claims, VAL_CLAIMS

    dev = load_claims(VAL_CLAIMS)
    pairs = [(i, c['claim']) for i, c in enumerate(dev[:3])]
    results = retrieve_for_claims(pairs, top_k=3)
    for r in results:
        print('index=' + str(r['index']) + ' | claim=' + r['claim'][:60] + '...')
        for e in r['evidences']:
            print('   [' + str(e['rank']) + '] score=' + format(e['score'], '.3f') + ' :: ' + e['text'][:120])
