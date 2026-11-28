# Fact-Checking Numerical Claims — IR Project Topic 2

**CheckThat! 2025 Task 3** — Given a claim that contains numbers or dates, retrieve
evidence from a corpus of ~420,000 English web snippets and predict one verdict per
claim: **True / False / Conflicting**. Optimized for **macro-averaged F1** over the
three labels.

**Repo:** https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims  
**Phase:** 1 of 5 (baseline pipeline)  
**Data:** `English/` folder (train / dev / test + evidence corpus)

---

## 1. Introduction

The task is to build an automated fact-checker for **numerical claims** — statements
that contain numbers or dates, which are notoriously hard to verify because small
numeric differences can flip a claim from True to False.

For each claim the system must:
1. Retrieve relevant evidence passages from a large web-snippet corpus (~420K snippets).
2. Compare the claim against the retrieved evidence.
3. Output a single verdict: `True`, `False`, or `Conflicting`.

This is the **CheckThat! 2025 Task 3** setup. The official evaluation metric is
**macro-averaged F1** over the three labels (equal weight to each class), computed by
`evaluate_t3.py`.

The project is split across 5 phases so it can be equally divided among 5 team
members (see the plan in `docs/`). This repository currently contains the **Phase 1
baseline**: data loading, BM25 retrieval, a rule-based verdict classifier, an
end-to-end pipeline, and the official scorer, with results on both dev and test.

---

## 2. Method

### 2.1 Data

All files live in `English/` (not committed; see `.gitignore`).

| File | Rows | Use |
|------|------|-----|
| `train_claims_quantemp.json` | 9,935 | Training + tuning |
| `val_claims_quantemp.json` | 3,084 | Development / model selection |
| `test_set_english_claim.json` | 3,656 | Final test predictions (claims only, no labels) |
| `english_test_gold_labels.json` | 3,656 | Final scoring only (held out) |

Train label distribution: **5,770 False**, **1,824 True**, **2,341 Conflicting**.

Evidence sources:
- `claim_to_bm25_evidence_mapping/` — up to 3 pre-retrieved BM25 passages per train/dev claim (claim as query).
- `decomposed_questions_with_mapped_bm25_evidence/` — sub-questions + top BM25 passage per question (test: sub-questions only, no evidence).
- `bm25_evidence/val_claim_only_evidence_final.json` — top 100 BM25 passages per dev claim.
- `Evidence corpus/final_english_corpus.json` — ~420,000 snippets (`doc_id → text`).

**Protocol rules followed:**
- Never use the `doc` field as evidence (it is the fact-checkers' own article and contains the answer).
- Test claims carry no evidence — evidence must be retrieved from the corpus.
- Some train/dev claims have no retrieved passages — the system uses a `Conflicting` fallback.
- Develop and tune **only on train + dev**; score test **once at the end**.
- Label normalization: "Half True/False" → `Conflicting` (matches the scorer's `norm()`).

### 2.2 Pipeline (Phase 1 baseline)

The pipeline has three stages, implemented in `src/`:

**Stage 1 — Retrieval (`src/retrieval.py`)**
- For dev: uses the provided pre-retrieved BM25 mappings (fast, project-provided).
- For test: runs BM25 (`rank_bm25`) live over the full 426,740-snippet corpus.
- A fast inverted-index variant is used so only documents sharing the rarest query
  term are scored (~0.001 s/query; full test set in ~4 s).
- The BM25 index is cached to `.cache/` so it is built only once.
- Top-K = 3 passages per claim.

**Stage 2 — Classification (`src/classifier.py`)**
- Rule-based baseline verdict predictor.
- Required fallback: if no evidence is retrieved → `Conflicting`.
- If claim numbers and evidence numbers overlap → `True`; if evidence has numbers but
  none match the claim → `False`; otherwise → `Conflicting`.

**Stage 3 — Output (`src/pipeline.py`)**
- Writes `predictions/<split>_predictions.csv` with columns `index,claim,verdict`,
  rows in the same order as the test file, index 0..N-1.
- On dev, also prints per-class F1, confusion matrix, and macro-F1 locally.

### 2.3 Scoring

Official scorer: `evaluate_t3.py` (reproduced from the project PDF). It loads gold
labels, reads the prediction CSV, normalizes labels, asserts index 0..N-1 and valid
labels, then prints per-class F1, confusion matrix, and **macro-F1**.

---

## 3. Results

### 3.1 Official metric (macro-averaged F1)

| Split | Macro-F1 | Accuracy | True F1 | False F1 | Conflicting F1 |
|-------|----------|----------|---------|----------|----------------|
| Dev (3,084) | **0.2859** | 0.3038 | 0.2693 | 0.3762 | 0.2123 |
| Test (3,656) | **0.3199** | 0.3805 | 0.2656 | 0.5097 | 0.1845 |

### 3.2 Confusion matrices (rows = gold, cols = predicted)

**Dev:**
```
[[253 225 139]
 [742 525 528]
 [267 246 159]]
```
Labels: [True, False, Conflicting]

**Test:**
```
[[259 337 121]
 [752 999 524]
 [222 309 133]]
```
Labels: [True, False, Conflicting]

### 3.3 Retrieval metrics (MRR@1 / MRR@5)

| Split | MRR@1 | MRR@5 | Note |
|-------|-------|-------|------|
| Dev | TBD | TBD | To be computed in Phase 2 with proper relevance judgments |
| Test | TBD | TBD | To be computed in Phase 2 |

### 3.4 Ablations (what each component adds)

| Component | Removed | Dev macro-F1 | Change |
|-----------|---------|--------------|--------|
| Full baseline | — | 0.2859 | — |
| No fallback | empty-evidence → majority class | TBD | Phase 2 |
| Top-3 evidence | top-1 only | TBD | Phase 2 |
| Rule classifier | majority-class baseline | TBD | Phase 2 |

*(To be filled in during Phases 2–4.)*

---

## 4. Discussion

This project applies core Information Retrieval concepts from the course:

- **BM25 retrieval** over a large unstructured corpus (term-frequency / inverse-document-frequency weighting, document-length normalization).
- **Inverted-index optimization** so retrieval scales to ~426K documents (only candidate docs sharing query terms are scored).
- **Classification / verification** by comparing a claim against retrieved evidence (numeric overlap in the baseline; to be replaced by an NLI/fine-tuned model in Phase 3).
- **Evaluation protocol**: tune only on train + dev, score test once, macro-averaged F1 as the official metric, and a fixed prediction CSV format (`index,claim,verdict`) graded by `evaluate_t3.py`.

The Phase 1 baseline establishes a working end-to-end system that reproduces the official scorer's output exactly. Key limitations to address in later phases: the rule-based classifier is brittle for numerical reasoning, retrieval quality (MRR) has not yet been optimized, and no ablations have been run yet.

---

## 5. How to run

```bash
# 1. Clone and install
git clone https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims.git
cd factcheck-numerical-claims
pip install -r requirements.txt

# 2. Place the data
# The English/ folder (train/val/test claims + evidence corpus) must be present.
# It is gitignored (large data); point the repo at your local copy.

# 3. Dev predictions + local score
python -m src.pipeline --split dev --top_k 3

# 4. Official scorer on dev
python evaluate_t3.py --gold English/val_claims_quantemp.json \
    --pred predictions/dev_predictions.csv

# 5. Test predictions (submission file) — uses live BM25 over the corpus
python -m src.pipeline --split test --top_k 3

# 6. Final score — run ONCE on the held-out test gold labels
python evaluate_t3.py --gold English/english_test_gold_labels.json \
    --pred predictions/test_predictions.csv
```

Outputs are written to `predictions/`. The expected prediction format:

```
index,claim,verdict
0,"40,000 australian children disappear each year and are subjected to abuse.",False
1,"a petrified book dating back 300 million years has been found on a west australian beach.",True
```

---

## 6. Team

| Name | Roll number | Contribution |
|------|-------------|--------------|
| Member 1 | — | Phase 1: data inventory, environment, retrieval, classifier, pipeline, scorer, README |
| Member 2 | — | Phase 2: retrieval optimization (BM25 tuning, MRR@1/MRR@5, fallback) |
| Member 3 | — | Phase 3: verdict classification model (NLI / fine-tuned, thresholds) |
| Member 4 | — | Phase 4: end-to-end pipeline, test predictions, ablations, reproducibility |
| Member 5 | — | Phase 5: error analysis by taxonomy label, final README, submission |

All members receive the same marks for the project.

---

## Reproducibility

The grader will run the code and check that it reproduces the results in this README.
- Dev macro-F1 **0.2859** and test macro-F1 **0.3199** were produced by
  `python -m src.pipeline` + `evaluate_t3.py` as shown above.
- All tunable choices (retrieval settings, model, hyperparameters, thresholds) are
  made on train + dev only; the test gold labels are used once, at the end.
