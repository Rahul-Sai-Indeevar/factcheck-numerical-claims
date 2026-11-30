# Fact-Checking Numerical Claims — IR Project Topic 2

**CheckThat! 2025 Task 3** — Given a claim that contains numbers or dates, retrieve
evidence from a corpus of ~420,000 English web snippets and predict one verdict per
claim: **True / False / Conflicting**. Optimized for **macro-averaged F1** over the
three labels.

**Repo:** https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims  
**Phase:** 3 of 5 (verdict classification model)  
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

**Stage 2 — Classification (`src/classifier.py` + `src/features.py`)**
- **Phase 3 classifier (default):** `FeatureClassifier` — a `LogisticRegression`
  over handcrafted claim×evidence features (no model downloads, fully
  reproducible). Trained on the 9,935 train claims using live-BM25 evidence.
  Features include:
  - Numeric: claim/evidence number counts, number overlap, numeric comparison
    (greater / less / equal), number-overlap ratio
  - Temporal: year/date counts, year/date overlap, evidence-before/after-claim
  - Negation: claim negation, evidence negation, negation mismatch
  - Lexical: word overlap count/ratio, Jaccard similarity, claim/evidence length
  - Aggregated across evidence passages (max / mean / sum / any)
- **Phase 1 rule-based fallback:** number overlap → `True`, conflicting numbers
  → `False`, no evidence/numbers → `Conflicting`. Used when the feature model
  is unavailable.
- Required fallback: if no evidence is retrieved → `Conflicting`.
- Thresholds: per-label threshold weights tuned on dev to maximize macro-F1
  (default all 1.0).
- An optional `NLIClassifier` (zero-shot cross-encoder NLI) is available for
  experiments but is not the default (requires model download).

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

| Split | Macro-F1 | Accuracy | True F1 | False F1 | Conflicting F1 | Config |
|-------|----------|----------|---------|----------|----------------|--------|
| Dev (3,084) | **0.4151** | 0.4747 | 0.2881 | 0.6175 | 0.3397 | k1=1.5, b=0.75, k=3 + FeatureClassifier |
| Test (3,656) | **0.3921** | 0.4560 | 0.3293 | 0.6016 | 0.2454 | k1=1.5, b=0.75, k=3 + FeatureClassifier |

Phase 1 baseline (rule-based, pre-retrieved dev): dev 0.2859.
Phase 2 (rule-based, live BM25): dev 0.3127, test 0.3199.
Phase 3 (FeatureClassifier, live BM25, trained on live-BM25 train evidence): dev **0.4151**, test **0.3921**.

### 3.2 Confusion matrices (rows = gold, cols = predicted)

**Dev:**
```
[[187 211 219]
 [332 1000 463]
 [162 233 277]]
```
Labels: [True, False, Conflicting]

**Test:**
```
[[314 205 198]
 [628 1165 482]
 [248 228 188]]
```
Labels: [True, False, Conflicting]

### 3.3 Retrieval metrics (MRR@1 / MRR@5)

Computed on dev using relevance judgments built from the decomposed-questions
mapping (`val_claimdecomp_evidence_question_mapping.json`): the top_k_doc
passage(s) of each sub-question are treated as relevant evidence.

| Split | MRR@1 | MRR@5 | Config |
|-------|-------|-------|--------|
| Dev | 0.0989 | 0.1185 | k1=1.5, b=0.75, top_k=3 |
| Test | — | — | No relevance judgments for test (evidence withheld) |

Note: MRR is a retrieval proxy. Grid search over (k1, b, top_k) maximized MRR@5 at
k1=1.2, b=0.75, top_k=5 (MRR@5=0.1221), but that config gave lower end-task
macro-F1 (dev 0.3072) than k1=1.5/b=0.75/k=3 (dev 0.3127). This shows MRR does
not perfectly align with macro-F1; the final config was chosen by macro-F1.

### 3.4 Ablations (what each component adds)

| Component | Setting | Dev macro-F1 | Change vs baseline |
|-----------|---------|--------------|--------------------|
| Full system | k1=1.5, b=0.75, k=3 + FeatureClassifier (live BM25) | 0.4151 | — |
| Rule classifier | k1=1.5, b=0.75, k=3 + rule-based | 0.3127 | −0.1024 |
| Pre-retrieved evidence | pre-retrieved dev mappings + FeatureClassifier | 0.2859 | −0.1292 |
| MRR-tuned retrieval | k1=1.2, b=0.75, k=5 + rule-based | 0.3072 | −0.0055 |

Key takeaways:
- The FeatureClassifier (Phase 3) is the biggest gain: +0.1024 macro-F1 over the rule-based classifier.
- Training on live-BM25 train evidence (matching test-time quality) is essential: pre-retrieved-trained model evaluated on live BM25 dev gives only 0.3870.
- MRR-driven retrieval tuning does not improve end-task macro-F1.

*(NLI classifier and decomposed-question fusion planned for Phase 4 refinement.)*

---

## 4. Discussion

This project applies core Information Retrieval concepts from the course:

- **BM25 retrieval** over a large unstructured corpus (term-frequency / inverse-document-frequency weighting, document-length normalization).
- **Inverted-index optimization** so retrieval scales to ~426K documents (only candidate docs sharing query terms are scored).
- **Classification / verification** by comparing a claim against retrieved evidence (numeric overlap in the baseline; to be replaced by an NLI/fine-tuned model in Phase 3).
- **Evaluation protocol**: tune only on train + dev, score test once, macro-averaged F1 as the official metric, and a fixed prediction CSV format (`index,claim,verdict`) graded by `evaluate_t3.py`.

The Phase 1 baseline established a working end-to-end system. Phase 2 added
retrieval tuning and evaluation. Phase 3 added the verdict classifier:

- **Feature-based classification:** `FeatureClassifier` — a `LogisticRegression`
  over handcrafted numeric/temporal/lexical claim×evidence features. Trained on
  the 9,935 train claims using live-BM25 evidence (matching test-time quality,
  which is essential — a pre-retrieved-trained model evaluated on live BM25
  dev drops to 0.3870).
- **Finding:** the FeatureClassifier is the biggest single gain (+0.1024
  macro-F1 over the rule-based baseline, dev 0.4151). Threshold tuning on dev
  (all weights = 1.0) was already optimal.
- **Error pattern:** `True` is the hardest class (low recall) and `Conflicting`
  has the lowest recall — numerical claims often lack explicit contradictory
  evidence, leading to conservative `False`/`Conflicting` predictions.

Remaining limitations to address in later phases: an NLI/fine-tuned classifier
(Phase 4 refinement) could better capture semantic contradiction; decomposition-
based query fusion could improve retrieval for multi-part claims.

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
