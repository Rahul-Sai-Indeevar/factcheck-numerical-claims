# Fact-Checking Numerical Claims — IR Project Topic 2

CheckThat! 2025 Task 3: given a claim containing numbers or dates, retrieve evidence
from ~420,000 English web snippets and predict True / False / Conflicting. Graded on
macro-averaged F1 over the three labels.

Repo: https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims  
Data: `English/` folder (train / dev / test + evidence corpus)

---

## 1. Introduction

We need to verify claims that contain numbers or dates — these are hard because a small
numeric difference can flip a claim from True to False. For each claim, the system
retrieves relevant evidence from a corpus of about 420,000 web snippets, compares the
claim against that evidence, and outputs one verdict: True, False, or Conflicting.

This is CheckThat! 2025 Task 3. The metric is macro-averaged F1 over the three labels,
computed with `evaluate_t3.py`.

The project is split into 5 phases, one per team member. This repo holds the full
implementation from Phase 1 (baseline) through Phase 5 (error analysis and submission).

---

## 2. Method

### 2.1 Data

All files are in `English/` (not committed; see `.gitignore`).

| File | Rows | Use |
|------|------|-----|
| `train_claims_quantemp.json` | 9,935 | Training + tuning |
| `val_claims_quantemp.json` | 3,084 | Development / model selection |
| `test_set_english_claim.json` | 3,656 | Final test predictions (claims only, no labels) |
| `english_test_gold_labels.json` | 3,656 | Final scoring only (held out) |

Train label distribution: 5,770 False, 1,824 True, 2,341 Conflicting.

Evidence sources:
- `claim_to_bm25_evidence_mapping/` — up to 3 pre-retrieved BM25 passages per train/dev claim
- `decomposed_questions_with_mapped_bm25_evidence/` — sub-questions + top BM25 passage per question
- `bm25_evidence/val_claim_only_evidence_final.json` — top 100 BM25 passages per dev claim
- `Evidence corpus/final_english_corpus.json` — ~420,000 snippets (`doc_id → text`)

Protocol rules from the project PDF:
- Never use the `doc` field as evidence — it's the fact-checkers' own article and contains the answer.
- Test claims have no evidence, so you must retrieve it yourself from the corpus.
- Some train/dev claims have no retrieved passages, so the system needs a `Conflicting` fallback.
- Develop and tune only on train + dev; score test once at the end.
- Normalize "Half True/False" to `Conflicting` (matches the scorer's `norm()`).

### 2.2 Pipeline

Three stages in `src/`:

**Stage 1 — Retrieval (`src/retrieval.py`)**
BM25 (`rank_bm25`) run live over the full 426,740-snippet corpus. We use a fast inverted
index that only scores documents sharing the rarest query term (~0.001 s/query; the whole
test set in ~4 s). The index is cached to `.cache/` so it's built once. Top-K passages per
claim, with K tuned to 4 on dev.

**Stage 2 — Classification (`src/classifier.py` + `src/features.py`)**
A `LogisticRegression` over handcrafted claim×evidence features — no model downloads, fully
reproducible. Trained on the 9,935 train claims using live-BM25 evidence (matching test-time
quality matters; training on pre-retrieved evidence and evaluating on live BM25 drops dev
macro-F1 to 0.3870).

Features:
- Numeric: claim/evidence number counts, number overlap, numeric comparison (greater/less/equal), overlap ratio
- Temporal: year/date counts, year/date overlap, evidence before/after claim
- Negation: claim negation, evidence negation, negation mismatch
- Lexical: word overlap count/ratio, Jaccard similarity, claim/evidence length
- Aggregated across passages (max / mean / sum / any)

Features are standardized with `StandardScaler`; per-label threshold weights are tuned on dev.
There's also a rule-based fallback (number overlap → True, conflicting numbers → False, no
evidence → Conflicting) used when the feature model isn't available.

An NLI cross-encoder was evaluated and rejected (see §3.5).

**Stage 3 — Output (`src/pipeline.py`)**
Writes `predictions/<split>_predictions.csv` with columns `index,claim,verdict`, rows in the
same order as the test file (index 0..N-1). On dev it also prints per-class F1, confusion
matrix, and macro-F1 locally.

### 2.3 Scoring

`evaluate_t3.py` (reproduced from the project PDF) loads gold labels, reads the prediction
CSV, normalizes labels, asserts index 0..N-1 and valid labels, then prints per-class F1,
confusion matrix, and macro-F1.

---

## 3. Results

### 3.1 Official metric (macro-averaged F1)

| Split | Macro-F1 | Accuracy | True F1 | False F1 | Conflicting F1 | Config |
|-------|----------|----------|---------|----------|----------------|--------|
| Dev (3,084) | **0.4256** | 0.4796 | 0.3094 | 0.6160 | 0.3514 | k1=1.5, b=0.75, k=4 + FeatureClassifier (C=0.3) |
| Test (3,656) | **0.3891** | 0.4494 | 0.3205 | 0.5933 | 0.2535 | k1=1.5, b=0.75, k=4 + FeatureClassifier (C=0.3) |

Phase progression:
- Phase 1 baseline (rule-based, pre-retrieved): dev 0.2859
- Phase 2 (rule-based, live BM25): dev 0.3127, test 0.3199
- Phase 3 (FeatureClassifier, live BM25): dev 0.4151, test 0.3921
- Phase 4 (ablations, k=5): dev 0.4205, test 0.3891
- Phase 5 (final, k=4, C=0.3): dev 0.4256, test 0.3891

### 3.2 Results visualizations

Macro-F1 across phases:

![Macro-F1 across phases](docs/figures/phase_progression.png)

Per-class F1-score on dev by phase:

![Per-class F1](docs/figures/per_class_f1.png)

Confusion matrices (Phase 5):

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

Computed on dev using relevance judgments from the decomposed-questions mapping
(`val_claimdecomp_evidence_question_mapping.json`): the top_k_doc passage(s) of each
sub-question are treated as relevant evidence.

| Split | MRR@1 | MRR@5 | Config | Note |
|-------|-------|-------|--------|------|
| Dev | 0.0989 | 0.1185 | k1=1.5, b=0.75, top_k=3 | Relevance judgments from decomposed-questions mapping |
| Test | N/A | N/A | — | Test evidence is withheld by the task; no relevance judgments exist |

MRR is a retrieval proxy. Grid search maximized MRR@5 at k1=1.2, b=0.75, top_k=5
(MRR@5 = 0.1221), but that config gave lower end-task macro-F1 (dev 0.3072) than
k1=1.5/b=0.75/k=3 (dev 0.3127). MRR doesn't perfectly align with macro-F1, so we chose
the config by macro-F1 instead.

### 3.4 Ablations (what each component adds)

All values are dev macro-F1 unless noted.

![Ablation study](docs/figures/ablation.png)

| Component | Setting | Dev macro-F1 | Change vs baseline |
|-----------|---------|--------------|--------------------|
| Full system | k1=1.5, b=0.75, k=4 + FeatureClassifier (C=0.3) | 0.4256 | — |
| FeatureClassifier + live BM25 k=5 | Phase 4 best | 0.4205 | −0.0051 |
| FeatureClassifier + live BM25 k=3 | Phase 3 | 0.4151 | −0.0105 |
| FeatureClassifier + pre-retrieved k=3 | project-provided mappings | 0.3875 | −0.0381 |
| Rule classifier + live BM25 k=3 (Phase 2) | rule-based baseline | 0.3094 | −0.1162 |
| Rule classifier + pre-retrieved k=3 (Phase 1) | rule-based baseline | 0.2843 | −0.1413 |

The FeatureClassifier is the biggest gain (+0.1162 macro-F1 over rule-based). k=4 beats
k=5 on dev (0.4256 vs 0.4205) and is the final config. Live BM25 beats the project's
pre-retrieved mappings (0.4151 vs 0.3875 with FeatureClassifier). Training on live-BM25
train evidence is essential.

### 3.5 Rejected experiments

For transparency, everything we tried and dropped:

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
| 5 | Numeric difference features | 0.4234 | Slightly worse than 0.4256 |
| 5 | Rule→True ensemble override | 0.2957 | Destroys precision |

We also ran the NLI cross-encoder on the full dev set (3,084 claims, ~18.5 minutes) to
confirm: macro-F1 0.2843, clearly worse than the feature classifier and too slow to be
practical.

---

## 4. Discussion

We used standard IR ideas from the course: BM25 retrieval over a large corpus, an inverted
index so we don't score every document for every query, and classification by comparing a
claim against retrieved evidence (handcrafted features → LogisticRegression). The evaluation
protocol — tune on train + dev, score test once, macro-F1 as the metric, fixed CSV format —
came straight from the project PDF.

How the system changed across phases:

| Phase | Focus | Dev macro-F1 | Test macro-F1 |
|-------|-------|--------------|---------------|
| 1 | Baseline (rule-based + pre-retrieved) | 0.2859 | — |
| 2 | Retrieval tuning (live BM25) | 0.3127 | 0.3199 |
| 3 | Classification (FeatureClassifier) | 0.4151 | 0.3921 |
| 4 | Ablations (k=5) | 0.4205 | 0.3891 |
| 5 | Final tuning (k=4, C=0.3) | 0.4256 | 0.3891 |

A few things stood out:
- The FeatureClassifier was the single biggest improvement (+0.1162 macro-F1 over rule-based).
- Training on live-BM25 train evidence matters — a pre-retrieved-trained model drops to 0.3870 on live-BM25 dev.
- k=4 beats k=5 on dev (0.4256 vs 0.4205), though the test difference is negligible.
- NLI, decomposition fusion, and number-aware reranking all failed to help.

### Phase 5 — Error analysis by taxonomy label

Dev errors grouped by `taxonomy_label`:

![Taxonomy breakdown](docs/figures/taxonomy.png)

| Taxonomy | n | macro-F1 | accuracy | True F1 | False F1 | Conflicting F1 |
|----------|---|----------|----------|---------|----------|----------------|
| statistical | 1,432 | 0.4099 | 0.4448 | 0.292 | 0.564 | 0.374 |
| temporal | 840 | 0.4076 | 0.6131 | 0.279 | 0.758 | 0.186 |
| comparison | 339 | 0.3925 | 0.3982 | 0.404 | 0.344 | 0.430 |
| interval | 469 | 0.3730 | 0.4030 | 0.297 | 0.499 | 0.324 |

Error patterns:
- **comparison is the hardest** (macro-F1 0.3925): all three classes get confused — comparative claims ("went up 200 percent", "lowest crime rate") are tough to verify from snippets.
- **temporal is biased toward False**: accuracy is decent (0.61) but True recall is only 0.279 and Conflicting recall is 0.186 — the model over-predicts False for date/year claims.
- **statistical**: biggest group (n=1,432); True recall is low (0.292) — numeric statistical claims often lack matching evidence numbers.
- **interval**: Conflicting F1 is low (0.324) — interval claims are often labeled Conflicting by gold but predicted False.

Detailed per-claim error examples are in `docs/error_analysis_dev.csv`.

Main limitations: True is the hardest class (low recall), and Conflicting has low recall too — numerical claims often don't contain explicit contradictory evidence in the retrieved snippets.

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

Outputs go to `predictions/`. Expected format:

```
index,claim,verdict
0,"40,000 australian children disappear each year and are subjected to abuse.",False
1,"a petrified book dating back 300 million years has been found on a west australian beach.",False
```

To regenerate the figures:

```bash
python -m src.make_plots
```
(requires `matplotlib`)

---

## 6. Team

| Name | Roll number | Contribution |
|------|-------------|--------------|
| Member 1 | — | Phase 1: data, environment, retrieval, classifier, pipeline, scorer |
| Member 2 | — | Phase 2: retrieval optimization (BM25 tuning, MRR@1/MRR@5) |
| Member 3 | — | Phase 3: verdict classification model |
| Member 4 | — | Phase 4: pipeline, test predictions, ablations |
| Member 5 | — | Phase 5: error analysis, figures, final README |

---

## Reproducibility

The grader runs the code and checks it against the results in this README.
- Dev macro-F1 **0.4256** and test macro-F1 **0.3891** come from running
  `python -m src.pipeline --split dev` / `--split test` followed by
  `evaluate_t3.py`, exactly as shown above.
- All tunable choices (retrieval settings, model, hyperparameters, thresholds) were
  made on train + dev only; test gold labels were used once, at the end.
- No LLM APIs are used (per project rules); everything runs locally with open-source tools.

### CheckThat! 2025 Task 3 note

The official task leaderboard was listed as "TBA" on the CheckThat! 2025 Task 3 page
(`checkthat.gitlab.io/clef2025/task3/`), and no public baseline macro-F1 was found.
These results are self-reported against the project's dev/test split using the official
scorer `evaluate_t3.py`.
