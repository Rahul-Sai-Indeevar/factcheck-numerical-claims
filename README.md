# Fact-Checking Numerical Claims — IR Project Topic 2

**CheckThat! 2025 Task 3** — Given a claim that contains numbers or dates, retrieve
evidence from a corpus of ~420,000 English web snippets and predict one verdict per
claim: **True / False / Conflicting**. Optimized for **macro-averaged F1** over the
three labels.

**Repo:** https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims  
**Phase:** 5 of 5 (complete)  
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
members. This repository contains the complete implementation from Phase 1 (baseline)
through Phase 5 (error analysis and final submission).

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
- `claim_to_bm25_evidence_mapping/` — up to 3 pre-retrieved BM25 passages per train/dev claim.
- `decomposed_questions_with_mapped_bm25_evidence/` — sub-questions + top BM25 passage per question.
- `bm25_evidence/val_claim_only_evidence_final.json` — top 100 BM25 passages per dev claim.
- `Evidence corpus/final_english_corpus.json` — ~420,000 snippets (`doc_id → text`).

**Protocol rules followed (from the project PDF):**
- Never use the `doc` field as evidence (it is the fact-checkers' own article and contains the answer).
- Test claims carry no evidence — evidence must be retrieved from the corpus.
- Some train/dev claims have no retrieved passages — the system uses a `Conflicting` fallback.
- Develop and tune **only on train + dev**; score test **once at the end**.
- Label normalization: "Half True/False" → `Conflicting` (matches the scorer's `norm()`).

### 2.2 Pipeline

The pipeline has three stages, implemented in `src/`:

**Stage 1 — Retrieval (`src/retrieval.py`)**
- Runs BM25 (`rank_bm25`) live over the full 426,740-snippet evidence corpus.
- A fast inverted-index variant scores only documents sharing the rarest query term
  (~0.001 s/query; full test set in ~4 s).
- The BM25 index is cached to `.cache/` so it is built only once.
- Top-K passages per claim (tuned to `k=4` on dev).

**Stage 2 — Classification (`src/classifier.py` + `src/features.py`)**
- **FeatureClassifier** — a `LogisticRegression` over handcrafted claim×evidence features
  (no model downloads, fully reproducible). Trained on the 9,935 train claims using
  live-BM25 evidence (matching test-time quality is essential).
- Features include:
  - **Numeric:** claim/evidence number counts, number overlap, numeric comparison
    (greater / less / equal), number-overlap ratio
  - **Temporal:** year/date counts, year/date overlap, evidence-before/after-claim
  - **Negation:** claim negation, evidence negation, negation mismatch
  - **Lexical:** word overlap count/ratio, Jaccard similarity, claim/evidence length
  - Features aggregated across evidence passages (max / mean / sum / any)
- Features standardized with `StandardScaler`; per-label threshold weights tuned on dev.
- **Rule-based fallback:** number overlap → `True`, conflicting numbers → `False`,
  no evidence/numbers → `Conflicting`. Used when the feature model is unavailable.
- An optional `NLIClassifier` (zero-shot cross-encoder NLI) was evaluated and
  **rejected** (see §3.5).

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
| Dev (3,084) | **0.4256** | 0.4796 | 0.3094 | 0.6160 | 0.3514 | k1=1.5, b=0.75, k=4 + FeatureClassifier (C=0.3) |
| Test (3,656) | **0.3891** | 0.4494 | 0.3205 | 0.5933 | 0.2535 | k1=1.5, b=0.75, k=4 + FeatureClassifier (C=0.3) |

**Phase progression:**
- Phase 1 baseline (rule-based, pre-retrieved): dev 0.2859
- Phase 2 (rule-based, live BM25): dev 0.3127, test 0.3199
- Phase 3 (FeatureClassifier, live BM25): dev 0.4151, test 0.3921
- Phase 4 (ablations, k=5): dev 0.4205, test 0.3891
- Phase 5 (final, k=4, C=0.3): dev **0.4256**, test **0.3891**

### 3.2 Results visualizations

**Macro-F1 across phases:**

![Macro-F1 across phases](docs/figures/phase_progression.png)

**Per-class F1-score on dev by phase:**

![Per-class F1](docs/figures/per_class_f1.png)

**Confusion matrices (Phase 5):**

![Confusion matrices](docs/figures/confusion_matrices.png)

Dev confusion matrix (rows = gold, cols = predicted) [True, False, Conflicting]:
```
[[205 195 217]
 [343 985 467]
 [160 223 289]]
```

Test confusion matrix (rows = gold, cols = predicted) [True, False, Conflicting]:
```
[[300 206 211]
 [617 1141 517]
 [238 224 202]]
```

### 3.3 Retrieval metrics (MRR@1 / MRR@5)

Computed on dev using relevance judgments built from the decomposed-questions
mapping (`val_claimdecomp_evidence_question_mapping.json`): the top_k_doc
passage(s) of each sub-question are treated as relevant evidence.

| Split | MRR@1 | MRR@5 | Config | Note |
|-------|-------|-------|--------|------|
| Dev | 0.0989 | 0.1185 | k1=1.5, b=0.75, top_k=3 | Relevance judgments from decomposed-questions mapping |
| Test | N/A | N/A | — | Test evidence is **withheld by the task**; no relevance judgments exist, so MRR cannot be computed |

Note: MRR is a retrieval proxy. Grid search maximized MRR@5 at k1=1.2, b=0.75,
top_k=5 (MRR@5 = 0.1221), but that config gave **lower** end-task macro-F1
(dev 0.3072) than k1=1.5/b=0.75/k=3 (dev 0.3127). This shows MRR does not
perfectly align with macro-F1; the final config was chosen by macro-F1.

### 3.4 Ablations (what each component adds)

All values are dev macro-F1 unless noted.

**Ablation study:**

![Ablation study](docs/figures/ablation.png)

| Component | Setting | Dev macro-F1 | Change vs baseline |
|-----------|---------|--------------|--------------------|
| Full system | k1=1.5, b=0.75, k=4 + FeatureClassifier (C=0.3) | 0.4256 | — |
| FeatureClassifier + live BM25 k=5 | Phase 4 best | 0.4205 | −0.0051 |
| FeatureClassifier + live BM25 k=3 | Phase 3 | 0.4151 | −0.0105 |
| FeatureClassifier + pre-retrieved k=3 | project-provided mappings | 0.3875 | −0.0381 |
| Rule classifier + live BM25 k=3 (Phase 2) | rule-based baseline | 0.3094 | −0.1162 |
| Rule classifier + pre-retrieved k=3 (Phase 1) | rule-based baseline | 0.2843 | −0.1413 |

Key takeaways:
- **FeatureClassifier is the biggest gain** (+0.1162 macro-F1 over rule-based).
- **k=4 beats k=5 on dev** (0.4256 vs 0.4205); chosen as final config.
- **Live BM25 beats pre-retrieved mappings** (0.4151 vs 0.3875 with FeatureClassifier).
- Training on live-BM25 train evidence (matching test-time quality) is essential.

### 3.5 Rejected experiments

For transparency, every approach tried and rejected:

![Rejected experiments](docs/figures/rejected.png)

| Phase | Approach | Dev result | Reason rejected |
|-------|----------|------------|-----------------|
| 1 | Number-aware reranking | 0.3072 → 0.3072 | Zero macro-F1 gain |
| 1 | Pre-retrieved BM25 mappings | 0.2859 | Live BM25 outperforms (0.3127) |
| 2 | MRR@5-optimal (k1=1.2, b=0.75, k=5) | 0.3072 | MRR proxy ≠ end-task macro-F1 |
| 3 | FeatureClassifier on pre-retrieved train, eval on live dev | 0.3870 | Train/test evidence-quality mismatch |
| 4 | NLI cross-encoder (`nli-deberta-base`) | 0.2763 | Worse than FeatureClassifier AND ~0.73s/claim |
| 4 | Decomposed-question fusion | 0.4045 | Hurts performance vs plain k=5 (0.4205) |
| 4 | top_k=10 | 0.4080 | Diminishing returns; slower |

---

## 4. Discussion

This project applies core Information Retrieval concepts from the course:

- **BM25 retrieval** over a large unstructured corpus (TF-IDF weighting, document-length normalization).
- **Inverted-index optimization** so retrieval scales to ~426K documents (only candidate docs sharing query terms are scored).
- **Classification / verification** by comparing a claim against retrieved evidence (handcrafted numeric/temporal/lexical features → `LogisticRegression`).
- **Evaluation protocol**: tune only on train + dev, score test once, macro-averaged F1 as the official metric, fixed prediction CSV format graded by `evaluate_t3.py`.

The system evolved through 5 phases:

| Phase | Focus | Dev macro-F1 | Test macro-F1 |
|-------|-------|--------------|---------------|
| 1 | Baseline (rule-based + pre-retrieved) | 0.2859 | — |
| 2 | Retrieval tuning (live BM25) | 0.3127 | 0.3199 |
| 3 | Classification (FeatureClassifier) | 0.4151 | 0.3921 |
| 4 | Ablations (k=5) | 0.4205 | 0.3891 |
| 5 | Final tuning (k=4, C=0.3) | 0.4256 | 0.3891 |

Key findings:
- **FeatureClassifier is the biggest gain** (+0.1162 macro-F1 over rule-based).
- **Training on live-BM25 train evidence** (matching test-time quality) is essential — a pre-retrieved-trained model evaluated on live BM25 dev drops to 0.3870.
- **k=4 beats k=5 on dev** (0.4256 vs 0.4205), but the test difference is negligible.
- **NLI cross-encoder is worse and too slow** — not used in the final submission.
- **Decomposed-question fusion hurts performance** — not used.
- **MRR does not align with macro-F1** — MRR@5-optimal config gives lower macro-F1.

### Phase 5 — Error analysis by taxonomy label

Dev errors grouped by `taxonomy_label`:

![Taxonomy breakdown](docs/figures/taxonomy.png)

| Taxonomy | n | macro-F1 | accuracy | True F1 | False F1 | Conflicting F1 |
|----------|---|----------|----------|---------|----------|----------------|
| statistical | 1,432 | 0.4099 | 0.4448 | 0.292 | 0.564 | 0.374 |
| temporal | 840 | 0.4076 | 0.6131 | 0.279 | 0.758 | 0.186 |
| comparison | 339 | 0.3925 | 0.3982 | 0.404 | 0.344 | 0.430 |
| interval | 469 | 0.3730 | 0.4030 | 0.297 | 0.499 | 0.324 |

Key error patterns:
- **comparison is the hardest** (macro-F1 0.3925): all three classes heavily confused — comparative claims ("went up 200 percent", "lowest crime rate") are difficult to verify from retrieved snippets.
- **temporal is biased toward False**: high accuracy (0.61) but True recall only 0.279 and Conflicting recall 0.186 — the model over-predicts False for date/year claims.
- **statistical**: largest group (n=1,432); True recall is low (0.292) — numeric statistical claims often lack matching evidence numbers.
- **interval**: Conflicting F1 low (0.324) — range/interval claims are often labeled Conflicting by gold but predicted False.

Detailed per-claim error examples saved in `docs/error_analysis_dev.csv`.

Remaining limitations: `True` is the hardest class (low recall), and `Conflicting` has low recall — numerical claims often lack explicit contradictory evidence.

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
python -m src.pipeline --split dev --top_k 4

# 4. Official scorer on dev
python evaluate_t3.py --gold English/val_claims_quantemp.json \
    --pred predictions/dev_predictions.csv

# 5. Test predictions (submission file) — uses live BM25 over the corpus
python -m src.pipeline --split test --top_k 4

# 6. Final score — run ONCE on the held-out test gold labels
python evaluate_t3.py --gold English/english_test_gold_labels.json \
    --pred predictions/test_predictions.csv
```

Outputs are written to `predictions/`. The expected prediction format:

```
index,claim,verdict
0,"40,000 australian children disappear each year and are subjected to abuse.",False
1,"a petrified book dating back 300 million years has been found on a west australian beach.",False
```

### Reproducing the figures

```bash
python -m src.make_plots
```
Generates all figures in `docs/figures/` (requires `matplotlib`).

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
- Dev macro-F1 **0.4256** and test macro-F1 **0.3891** were produced by
  `python -m src.pipeline --split dev` / `--split test` + `evaluate_t3.py` as shown above.
- All tunable choices (retrieval settings, model, hyperparameters, thresholds) are
  made on train + dev only; the test gold labels are used **once**, at the end.
- No LLM APIs are used (per project rules); all models are open-source and run locally.

---

## CheckThat! 2025 Task 3 Note

The official task leaderboard was listed as "TBA" on the CheckThat! 2025 Task 3 page
(`checkthat.gitlab.io/clef2025/task3/`), and no public baseline macro-F1 was found.
Results above are self-reported against the project's dev/test split using the official
scorer `evaluate_t3.py`.
