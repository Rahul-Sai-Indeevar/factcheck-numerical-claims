"""Baseline retrieval over the evidence corpus."""

from __future__ import annotations

import os
import pickle

import numpy as np
from rank_bm25 import BM25Okapi

from src.utils import (
    EVIDENCE_CORPUS,
    TRAIN_BM25_MAP,
    VAL_BM25_MAP,
    TEST_DECOMP_MAP,
    load_evidence_corpus,
    load_json,
)

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.cache')
BM25_CACHE = os.path.join(CACHE_DIR, 'bm25_retriever.pkl')


def tokenize(text):
    return str(text).lower().split()


class BM25Retriever:
    def __init__(self, corpus=None, k1=1.5, b=0.75):
        self.corpus = corpus or load_evidence_corpus(EVIDENCE_CORPUS)
        self.doc_ids = list(self.corpus.keys())
        self.texts = [self.corpus[did] for did in self.doc_ids]
        self.tokenized_corpus = [tokenize(t) for t in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b)

    def retrieve(self, query, top_k=3):
        tokenized_query = tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        top_idx = np.argsort(scores)[::-1][:top_k]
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


def get_cached_retriever(corpus_path=None, k1=1.5, b=0.75, force_rebuild=False):
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not force_rebuild and os.path.exists(BM25_CACHE):
        with open(BM25_CACHE, 'rb') as f:
            return pickle.load(f)
    retriever = BM25Retriever(load_evidence_corpus(corpus_path or EVIDENCE_CORPUS), k1=k1, b=b)
    with open(BM25_CACHE, 'wb') as f:
        pickle.dump(retriever, f)
    return retriever


def load_pre_retrieved(mapping_path):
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
# Fast BM25 with inverted index (only scores docs sharing query terms)
# ---------------------------------------------------------------------------
class FastBM25Retriever:
    """BM25 retriever using an inverted index.

    Only documents that share at least one term with the query are scored,
    making retrieval over the 426K-doc corpus fast enough for the test set.
    """

    def __init__(self, corpus=None, k1=1.5, b=0.75):
        self.corpus = corpus or load_evidence_corpus(EVIDENCE_CORPUS)
        self.doc_ids = list(self.corpus.keys())
        self.texts = [self.corpus[did] for did in self.doc_ids]
        self.N = len(self.doc_ids)
        self.k1 = k1
        self.b = b

        # Build inverted index: term -> {doc_idx: term_freq}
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
        tokenized_query = [t for t in tokenize(query) if t in self.index]
        if not tokenized_query:
            return []

        # Candidate docs: use only the rarest query term's postings to keep the
        # candidate set small (standard BM25 optimization).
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
    cache = os.path.join(CACHE_DIR, 'fast_bm25_retriever.pkl')
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not force_rebuild and os.path.exists(cache):
        with open(cache, 'rb') as f:
            return pickle.load(f)
    retriever = FastBM25Retriever(load_evidence_corpus(corpus_path or EVIDENCE_CORPUS), k1=k1, b=b)
    with open(cache, 'wb') as f:
        pickle.dump(retriever, f)
    return retriever


def retrieve_for_claims(
    index_claim_pairs,
    top_k=3,
    corpus_path=None,
    use_pre_retrieved=None,
):
    out = []
    live_retriever = None
    for idx, claim in index_claim_pairs:
        passages = None
        if use_pre_retrieved and claim in use_pre_retrieved:
            passages = use_pre_retrieved[claim][:top_k]
        if passages is None:
            if live_retriever is None:
                live_retriever = get_cached_fast_retriever(corpus_path)
            passages = [e['text'] for e in live_retriever.retrieve(claim, top_k=top_k)]
        evidences = []
        for rank, text in enumerate(passages, start=1):
            evidences.append({
                'doc_id': str(rank),
                'text': text,
                'score': 0.0,
                'rank': rank,
            })
        out.append({'index': idx, 'claim': claim, 'evidences': evidences})
    return out


if __name__ == '__main__':
    from src.utils import load_claims, VAL_CLAIMS
    dev = load_claims(VAL_CLAIMS)
    pairs = [(i, c['claim']) for i, c in enumerate(dev[:3])]
    results = retrieve_for_claims(pairs, top_k=3)
    for r in results:
        print('index=' + str(r['index']) + ' | claim=' + r['claim'][:60] + '...')
        for e in r['evidences']:
            print('   [' + str(e['rank']) + '] score=' + format(e['score'], '.3f') + ' :: ' + e['text'][:120])
