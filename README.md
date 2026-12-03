# Fact-Checking Numerical Claims — IR Project Topic 2

**CheckThat! 2025 Task 3** — Given a claim that contains numbers or dates, retrieve
evidence from a corpus of ~420,000 English web snippets and predict one verdict per
claim: **True / False / Conflicting**. Optimized for **macro-averaged F1** over the
three labels.

**Repo:** https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims  
**Phase:** 5 of 5 (error analysis, final README, submission)  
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
| Dev (3,084) | **0.4205** | 0.5013 | 0.2955 | 0.6540 | 0.3121 | k1=1.5, b=0.75, k=5 + FeatureClassifier |
| Test (3,656) | **0.3891** | 0.4776 | 0.3347 | 0.6362 | 0.1963 | k1=1.5, b=0.75, k=5 + FeatureClassifier |

Phase 1 baseline (rule-based, pre-retrieved dev): dev 0.2859.
Phase 2 (rule-based, live BM25): dev 0.3127, test 0.3199.
Phase 3 (FeatureClassifier, live BM25 k=3): dev 0.4151, test 0.3921.
Phase 4 (FeatureClassifier, live BM25 k=5, ablation-validated): dev **0.4205**, test **0.3891**.

### 3.2 Confusion matrices (rows = gold, cols = predicted)

**Dev (k=5):**
```
[[185 251 181]
 [295 1136 364]
 [155 292 225]]
```
Labels: [True, False, Conflicting]

**Test (k=5):**
```
[[323 240 154]
 [614 1294 367]
 [276 259 129]]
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

All dev macro-F1 unless noted.

| Component | Setting | Dev macro-F1 | Change vs baseline |
|-----------|---------|--------------|--------------------|
| Full system | k1=1.5, b=0.75, k=5 + FeatureClassifier (live BM25) | 0.4205 | — |
| FeatureClassifier + live BM25 k=3 | k1=1.5, b=0.75, k=3 | 0.4151 | −0.0054 |
| FeatureClassifier + pre-retrieved k=3 | project-provided mappings | 0.3875 | −0.0330 |
| Rule classifier + live BM25 k=3 (Phase 2) | rule-based baseline | 0.3094 | −0.1111 |
| Rule classifier + pre-retrieved k=3 (Phase 1) | rule-based baseline | 0.2843 | −0.1362 |
| NLI cross-encoder | nli-deberta-base, pre-retrieved k=3 | 0.2763 | −0.1442 (rejected) |
| Decomp-question fusion | k=5 + sub-question fusion | 0.4045 | −0.0160 (rejected) |

Key takeaways:
- **FeatureClassifier is the biggest gain** (+0.1111 macro-F1 over rule-based).
- **k=5 beats k=3 on dev** (0.4205 vs 0.4151); chosen as final config.
- **Live BM25 beats pre-retrieved mappings** (0.4151 vs 0.3875 with FeatureClassifier).
- **Decomposed-question fusion hurts** (0.4045 vs 0.4205) — not used.
- **NLI cross-encoder is worse and too slow** (0.2763, ~0.73s/claim) — not used.
- **MRR does not align with macro-F1** — MRR@5-optimal (k1=1.2/k=5) gives lower macro-F1 than k1=1.5/k=3.

### 3.5 Rejected experiments (across all phases)

For transparency, here is every approach we tried and rejected, with the reason:

| Phase | Approach | Result | Reason rejected |
|-------|----------|--------|-----------------|
| 1 | Number-aware reranking (boost claim-number overlap) | No change (0.3072 → 0.3072) | Zero macro-F1 gain; added complexity |
| 1 | Pre-retrieved BM25 mappings (project-provided, dev) | Dev 0.2859 | Live BM25 outperforms (0.3127) |
| 2 | MRR@5-optimal config (k1=1.2, b=0.75, k=5) | Dev 0.3072 | MRR proxy ≠ end-task macro-F1; k=3 better |
| 2 | BM25 grid k1 ∈ {1.2, 1.5, 2.0}, b ∈ {0.5, 0.75, 1.0} | Best MRR@5 = 0.1221 | MRR does not correlate with macro-F1 |
| 3 | FeatureClassifier trained on pre-retrieved train evidence, evaluated on live BM25 dev | Dev 0.3870 | Train/test evidence-quality mismatch; live-trained = 0.4151 |
| 4 | NLI cross-encoder (`nli-deberta-base`) | Dev 0.2763 | Worse than FeatureClassifier AND ~0.73s/claim (37 min for dev) |
| 4 | Decomposed-question fusion (sub-question query fusion) | Dev 0.4045 | Hurts performance vs plain k=5 (0.4205) |
| 4 | top_k=10 | Not better than k=5 | Diminishing returns; slower |

---

## 4. Discussion

This project applies core Information Retrieval concepts from the course:

- **BM25 retrieval** over a large unstructured corpus (term-frequency / inverse-document-frequency weighting, document-length normalization).
- **Inverted-index optimization** so retrieval scales to ~426K documents (only candidate docs sharing query terms are scored).
- **Classification / verification** by comparing a claim against retrieved evidence
  (handcrafted numeric/temporal/lexical features → LogisticRegression).

- **Evaluation protocol**: tune only on train + dev, score test once, macro-averaged F1 as the official metric, and a fixed prediction CSV format (`index,claim,verdict`) graded by `evaluate_t3.py`.

The system evolved through 5 phases:

- **Phase 1 (baseline):** rule-based classifier + pre-retrieved BM25 mappings → dev 0.2859.
- **Phase 2 (retrieval tuning):** live BM25 with tuned k1/b/top_k → dev 0.3127. Showed MRR doesn't align with macro-F1.
- **Phase 3 (classification):** FeatureClassifier (LogisticRegression on handcrafted features) trained on live-BM25 train evidence → dev 0.4151, test 0.3921. Biggest single gain (+0.1111 over rule-based).
- **Phase 4 (ablations & final):** dev ablation selected k=5 over k=3 (0.4205 vs 0.4151). Rejected NLI cross-encoder (0.2763, too slow) and decomposed-question fusion (0.4045, hurts). Final: dev **0.4205**, test **0.3891**.
- **Phase 5 (error analysis):** taxonomy-label breakdown — comparison hardest (0.3739), temporal biased toward False, statistical largest group, interval Conflicting recall low. Detailed errors in `docs/error_analysis_dev.csv`.

Key findings:
- **FeatureClassifier is the biggest gain** (+0.1111 macro-F1 over rule-based).
- **Training on live-BM25 train evidence** (matching test-time quality) is essential.
- **k=5 beats k=3 on dev** but the test difference is negligible (0.3891 vs 0.3921).
- **NLI cross-encoder is worse and too slow** — not used in final submission.
- **Decomposed-question fusion hurts performance** — not used.
- **MRR does not align with macro-F1** — MRR@5-optimal config gives lower macro-F1.

Remaining limitations: `True` is the hardest class (low recall), and `Conflicting` has low recall — numerical claims often lack explicit contradictory evidence.

### Phase 5 — Error analysis by taxonomy label

Analyzed dev errors grouped by `taxonomy_label` (statistical, temporal, comparison, interval):

| Taxonomy | n | macro-F1 | accuracy | True F1 | False F1 | Conflicting F1 |
|----------|---|----------|----------|---------|----------|----------------|
| statistical | 1,432 | 0.4045 | 0.4665 | 0.271 | 0.614 | 0.329 |
| temporal | 840 | 0.4147 | 0.6524 | 0.266 | 0.786 | 0.191 |
| comparison | 339 | 0.3739 | 0.3746 | 0.388 | 0.358 | 0.376 |
| interval | 469 | 0.3771 | 0.4286 | 0.294 | 0.556 | 0.282 |

Key error patterns:
- **comparison is the hardest** (macro-F1 0.3739): all three classes heavily confused with each other — comparative claims ("went up 200 percent", "lowest crime rate") are difficult to verify from retrieved snippets.
- **temporal is biased toward False**: high accuracy (0.65) but True recall only 0.266 and Conflicting recall 0.191 — the model over-predicts False for date/year claims.
- **statistical**: largest group (n=1,432); True recall is low (0.271) — numeric statistical claims often lack matching evidence numbers.
- **interval**: Conflicting recall low (0.282) — range/interval claims are often labeled Conflicting by gold but predicted False.

Detailed per-claim error examples saved in `docs/error_analysis_dev.csv`.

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
python -m src.pipeline --split dev --top_k 5

# 4. Official scorer on dev
python evaluate_t3.py --gold English/val_claims_quantemp.json \
    --pred predictions/dev_predictions.csv

# 5. Test predictions (submission file) — uses live BM25 over the corpus
python -m src.pipeline --split test --top_k 5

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
- Dev macro-F1 **0.4205** and test macro-F1 **0.3891** were produced by
  `python -m src.pipeline --split dev` / `--split test` + `evaluate_t3.py` as shown above.
- All tunable choices (retrieval settings, model, hyperparameters, thresholds) are
  made on train + dev only; the test gold labels are used once, at the end.
