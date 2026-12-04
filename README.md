<div align="center">

# Fact-Checking Numerical Claims

**BM25 over 426,740 web snippets, 86 hand-built features, one logistic regression.**<br>
CheckThat! 2025 Task 3 (English) · IR course project, Topic 2 · retrains from scratch on a laptop CPU in under 4 minutes.

<img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
<img src="https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn 1.8">
<img src="https://img.shields.io/badge/retrieval-BM25-1F6FEB" alt="BM25">
<img src="https://img.shields.io/badge/no%20GPU-no%20LLM-6E40C9" alt="No GPU, no LLM">

<br><br>

<table>
  <tr>
    <td align="center"><b>Test macro-F1</b><br><b>0.4019</b></td>
    <td align="center"><b>Dev macro-F1</b><br>0.4261</td>
    <td align="center"><b>Dev MRR@1 / MRR@5</b><br>0.0989 / 0.1216</td>
    <td align="center"><b>Majority-class baseline</b><br>0.2453 dev</td>
  </tr>
</table>

</div>

---

## Introduction

A claim such as *"40,000 Australian children disappear each year and are subjected to abuse"* is true, false or
somewhere in between depending on one number. The task gives 9,935 labelled training claims, 3,084 dev claims,
3,656 test claims and a corpus of 426,740 English web snippets. For each claim the system has to find evidence in
the corpus and output **True**, **False** or **Conflicting**. The score is macro-F1 over the three labels, so the
rare True and Conflicting classes count as much as False.

Our system does it in three steps. BM25 retrieves the 4 best snippets for the claim. 86 features compare the
numbers, years, dates, negations and words of the claim with those snippets. A class-balanced logistic regression
turns the features into a verdict. No neural model and no LLM is used. Every setting was chosen on dev; the test gold
labels were used once, to score the final prediction file
[`predictions/test_predictions.csv`](predictions/test_predictions.csv).

---

## Method

```
claim ──► BM25 over 426,740 snippets ──► top 4 passages ──► 86 features ──► StandardScaler ──► LogisticRegression ──► × label weights ──► verdict
          (k1 = 1.5, b = 0.75)                              (claim vs each passage,             (C = 3.0, balanced)     (True 1.0, False 1.15,
                                                             max / mean / sum / any)                                     Conflicting 1.0)
```

### 1. Data handling

- The `doc` field (the fact-checkers' own article) is never read. It contains the answer.
- "Half True/False" in the evidence files and "Conflicting" in the claim files are the same class. `src/utils.norm()`
  is a copy of the scorer's `norm()`, so local scores and the scorer always agree.
- Test claims come without evidence, so every split gets its evidence from the same live retriever. A claim with no
  matching snippet gets an all-zero feature vector (the fallback); the model has learned what to do with it.

### 2. Retrieval: [`src/retrieval.py`](src/retrieval.py)

Lower-cased whitespace tokens, Okapi BM25 with `k1 = 1.5`, `b = 0.75`, IDF `log((N - df + 0.5) / (df + 0.5) + 1)`.
Two implementations share the same tokenizer and IDF:

| Mode | How | Speed | Used |
| :--- | :--- | :--- | :--- |
| `pruned` | inverted index; only documents that contain the **rarest** query term are scored | 13,019 claims in ~15 s | **final system** |
| `exact` | sparse document × term matrix of BM25 weights; every document sharing any query term is scored | 13,019 claims in ~30 s | ablation |

`pruned` is an approximation of BM25: a snippet that matches every query word except the rarest one is never
scored. We expected `exact` to win. It does on retrieval (MRR@1 doubles, see Results), but it loses 0.01 to 0.02 of
verdict macro-F1 at most `top_k`. Every passage `pruned` returns contains the claim's rarest word (a name, a place,
a number in 11% of dev claims), which may make its passages more specific to the claim. We did not test this
further and kept the retriever that dev chose.

### 3. Features: [`src/features.py`](src/features.py)

For every (claim, passage) pair, 24 values in four groups. Numbers are parsed with commas and units
(`40,000`, `3.5 million`); two numbers match when they differ by at most max(1, 2%).

| Group | Features |
| :--- | :--- |
| numeric | numbers in claim / passage, matching numbers (count, ratio, any), passage number greater / less / equal |
| temporal | years in claim / passage, year and full-date overlap, passage year before / after the claim year |
| negation | negation cue in claim, in passage, mismatch between the two |
| lexical | word overlap (count, ratio), Jaccard, claim length, passage length |

Each value is aggregated over the 4 passages with max, mean, any (and sum for counts), plus the number of passages:
86 features in total.

### 4. Classifier: [`src/model.py`](src/model.py)

`StandardScaler` then `LogisticRegression(C=3.0, class_weight="balanced", max_iter=5000)`, trained on the 9,935 train
claims with **live BM25 evidence**, the same kind of evidence it will see on test. The predicted probabilities are
multiplied by one weight per label and the largest wins. The weights are tuned on dev by coordinate ascent over
`{0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7}`.

### 5. Model selection: [`src/train.py`](src/train.py)

All on dev macro-F1, label weights re-tuned for every candidate:

1. retrieval mode (`exact`, `pruned`) × `top_k` ∈ {1, 2, 3, 4, 5, 6, 7, 8, 10}, with C = 0.3, balanced
2. C ∈ {0.03, 0.1, 0.3, 1, 3} × class weight ∈ {balanced, none} at the best `top_k`
3. label weights

Result: `pruned`, `top_k = 4`, `C = 3.0`, balanced, weights True 1.0 · False 1.15 · Conflicting 1.0. The whole sweep
is in [`results/train_sweep.json`](results/train_sweep.json); the chosen settings are in
[`models/config.json`](models/config.json).

<img src="docs/figures/top_k.png" width="560" alt="Dev macro-F1 against top_k for exact and pruned BM25. Pruned peaks at top_k 4 with 0.4256; exact peaks at top_k 8 with 0.4228 and dips to 0.4051 at top_k 3.">

---

## Results

Every number below is in a file under [`results/`](results); `python -m src.report` recomputes the scores from
the prediction files and redraws the charts.

### Final system (official scorer `evaluate_t3.py`)

| Split | Macro-F1 | Accuracy | F1 True | F1 False | F1 Conflicting | MRR@1 | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev (3,084) | **0.4261** | 0.5065 | 0.2898 | 0.6552 | 0.3333 | 0.0989 | 0.1216 |
| Test (3,656) | **0.4019** | 0.4847 | 0.3125 | 0.6393 | 0.2540 | n/a | n/a |

**MRR.** There are no relevance labels for retrieval, so we use the closest thing the task provides: for each dev
claim, the passages the organisers' BM25 returned for its decomposed sub-questions
(`val_claimdecomp_evidence_question_mapping.json`) count as relevant. They are matched to corpus doc ids by exact
text, and all 3,084 dev claims have at least one. MRR@5 is computed on a 5-passage list. The test split has no
sub-question evidence (only the questions), so **test MRR cannot be computed** with this definition.

<img src="docs/figures/confusion_matrices.png" width="720" alt="Confusion matrices. Dev rows (gold True, False, Conflicting): 173 260 184; 266 1140 389; 138 285 249. Test rows: 265 262 190; 506 1317 452; 208 266 190.">

### Ablations (what each component adds)

Each row changes one thing in the final system, retrains on train and re-tunes the label weights on dev
([`src/experiments.py`](src/experiments.py), [`results/ablations.json`](results/ablations.json)).

| System | Dev macro-F1 | vs final |
| :--- | ---: | ---: |
| **Final system** (pruned BM25, top 4, LR C = 3, label weights) | **0.4261** | |
| without label-weight tuning | 0.4231 | −0.0030 |
| without balanced class weights | 0.4129 | −0.0132 |
| without numeric features | 0.4109 | −0.0152 |
| without temporal features | 0.4070 | −0.0191 |
| without negation features | 0.4165 | −0.0096 |
| without lexical features | 0.3905 | −0.0356 |
| exact BM25 instead of pruned (top 4) | 0.4126 | −0.0135 |
| plus number-aware reranking of the top 10 | 0.4257 | −0.0004 |
| provided BM25 passages for train and dev instead of live BM25 | 0.4169 | −0.0092 |
| trained on provided passages, predicting on live BM25 | 0.3776 | −0.0485 |
| no evidence (all-zero features) | 0.2453 | −0.1808 |
| rule classifier (Phase 1) on the same evidence | 0.3069 | −0.1192 |
| always "False" | 0.2453 | −0.1808 |

Retrieval ablations on dev MRR ([`results/mrr.json`](results/mrr.json)):

| Retriever | k1 | b | MRR@1 | MRR@5 |
| :--- | ---: | ---: | ---: | ---: |
| **pruned (final)** | 1.5 | 0.75 | **0.0989** | **0.1216** |
| exact | 1.5 | 0.75 | 0.2037 | 0.2753 |
| exact + number-aware reranking | 1.5 | 0.75 | 0.2076 | 0.2803 |
| exact | 0.9 | 0.75 | 0.2073 | 0.2793 |
| exact | 1.2 | 0.75 | 0.2070 | 0.2777 |
| exact | 2.0 | 0.75 | 0.2050 | 0.2753 |
| exact | 1.5 | 0.4 | 0.1988 | 0.2678 |
| exact | 1.5 | 1.0 | 0.2044 | 0.2740 |

<img src="docs/figures/ablation.png" width="720" alt="Bar chart of the ablation table above.">

### What we found

1. **Evidence is worth 0.18 macro-F1.** With all-zero evidence features the model can only predict the majority
   class (0.2453). With 4 BM25 passages it reaches 0.4261.
2. **Lexical overlap is the strongest feature group** (−0.0356 without it), then temporal (−0.0191) and numeric
   (−0.0152). Negation adds the least (−0.0096).
3. **Train on the evidence you will test on.** A model trained on the provided passages and run on live BM25
   passages drops to 0.3776. Trained and run on live BM25 it gets 0.4261. The provided passages themselves are fine
   (0.4169 when used for both train and dev); the mismatch is the problem, and test has only live evidence.
4. **Better retrieval did not mean better verdicts.** Exact BM25 doubles MRR@1 (0.0989 to 0.2037) but loses 0.0135
   macro-F1 at top 4, and its best `top_k` (8, 0.4228) is still below pruned at top 4. MRR here measures agreement
   with the organisers' BM25 on the sub-questions, not whether a passage settles the claim.
5. **Tuning gains are small.** Class balancing adds 0.0132 and the label weights 0.0030. Across C values the
   spread is 0.0017. Most dev differences under 0.01 are within noise; the test score (0.4019) is 0.024 below dev.
6. **True and Conflicting stay hard.** False F1 is 0.64 on test, True 0.31, Conflicting 0.25. Of the 717 True test
   claims, 265 are found; 262 are called False and 190 Conflicting.

### Error analysis by taxonomy (dev)

| Taxonomy | n | Macro-F1 | Accuracy | F1 True | F1 False | F1 Conflicting |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| statistical | 1,432 | 0.4049 | 0.4630 | 0.2674 | 0.6005 | 0.3467 |
| temporal | 840 | 0.4014 | 0.6583 | 0.2667 | 0.7969 | 0.1405 |
| comparison | 339 | 0.3922 | 0.3953 | 0.3721 | 0.3671 | 0.4375 |
| interval | 469 | 0.3958 | 0.4478 | 0.2902 | 0.5732 | 0.3241 |

<img src="docs/figures/taxonomy.png" width="560" alt="Per-class dev F1 for each taxonomy label.">

- **temporal**: highest accuracy (0.66) but Conflicting F1 is only 0.14. Date claims are pushed to False.
- **comparison** ("went up 200 percent", "lowest crime rate"): the three classes are about equally hard. A single
  snippet rarely contains both sides of a comparison.
- **statistical**, the largest group: True F1 0.27. The exact statistic is often not in the top 4 passages.
- **interval**: Conflicting claims are mostly predicted False.

All 1,522 misclassified dev claims are in [`results/error_analysis_dev.csv`](results/error_analysis_dev.csv).

---

## Discussion

The project uses the core of the IR course. Retrieval is Okapi BM25 with its term-frequency saturation (`k1`) and
length normalisation (`b`), served from an inverted index, and we compared it with a pruned variant that only
scores the posting list of the rarest term, which is a form of dynamic index pruning. We evaluated retrieval with
MRR@1 and MRR@5 against pseudo-relevance judgments built from the provided sub-question evidence and tuned `k1`,
`b` and the cut-off `top_k`. Verification is a text classification problem over query and document features
(term overlap, Jaccard similarity, number and date matching), learned with logistic regression, and evaluated with
per-class and macro-averaged F1 and confusion matrices, following the train / dev / test protocol of the course:
every choice on dev, test scored once.

---

## How to run

Python 3.10 or newer. CPU only. Measured on a laptop: training 1.5 min, dev and test predictions 15 s, ablations and
MRR 2 min.

```bash
git clone https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims.git
cd factcheck-numerical-claims
pip install -r requirements.txt

# Data: unzip the course's English/ folder into the repo root (English/train_claims_quantemp.json, ...),
# or point to it with:  export FACTCHECK_DATA=/path/to/English

# 1. Reproduce the submission with the trained model in models/verifier.pkl
python -m src.pipeline --split dev      # predictions/dev_predictions.csv, prints dev macro-F1 0.4261
python -m src.pipeline --split test     # predictions/test_predictions.csv
python evaluate_t3.py --gold English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
python evaluate_t3.py --gold English/english_test_gold_labels.json --pred predictions/test_predictions.csv   # 0.4019

# 2. Retrain from scratch (same result: training is deterministic)
python -m src.train                     # sweeps on dev, writes models/ and results/train_sweep.json

# 3. Ablations, MRR, error analysis and the charts in this README
python -m src.experiments               # results/ablations.json, results/mrr.json
python -m src.report                    # results/summary.json, results/error_analysis_dev.csv, docs/figures/
```

The first run builds the BM25 index and caches it in `.cache/`. We checked reproducibility by deleting `.cache/`,
running blocks 2, 1 and 3, and comparing checksums: `models/config.json`, both prediction files and every JSON in
`results/` came out byte for byte the same.

### Repository layout

| Path | Content |
| :--- | :--- |
| `src/utils.py` | data paths, loaders, the scorer's `norm()` |
| `src/retrieval.py` | pruned and exact BM25, provided-passage loader, MRR, number-aware reranking |
| `src/features.py` | number, date, negation and word-overlap features |
| `src/model.py` | `Verifier`: scaler, logistic regression and label weights in one pickle |
| `src/train.py` | dev sweep and final training |
| `src/pipeline.py` | retrieve, classify and write the prediction CSV |
| `src/experiments.py` | ablations and retrieval MRR |
| `src/report.py` | scores, taxonomy breakdown, error file, figures |
| `src/classifier_rule.py` | Phase 1 rule classifier, used as an ablation |
| `src/classifier.py`, `src/phases/` | the scripts each phase used during development (see [`src/phases/README.md`](src/phases/README.md)) |
| `evaluate_t3.py` | official scorer, copied from the project PDF |
| `models/` | `verifier.pkl` (5 KB) and `config.json` |
| `predictions/` | `dev_predictions.csv`, `test_predictions.csv` (the submission) |
| `results/` | every number in this README |
| `docs/data_inventory.md` | what each data file holds |

---

## Team

| Name | Roll number | GitHub | Contribution |
| :--- | :--- | :--- | :--- |
| Nayan Pal | 24AI10039 | [@DevZyan](https://github.com/DevZyan) | Phase 1: data, environment, baseline retrieval, classifier and pipeline, scorer; final reproducibility pass and retraining |
| Sirangi Suprith | 24AI10046 | [@suprith2007-ss](https://github.com/suprith2007-ss) | Phase 2: BM25 tuning, MRR@1 / MRR@5 evaluation |
| Vonteddu Rahul Sai Indeevar | 24AI10048 | [@Rahul-Sai-Indeevar](https://github.com/Rahul-Sai-Indeevar) | Phase 3: feature-based verdict classifier |
| Anumandla Purna Sai | 24AI10017 | [@purnasai-ai](https://github.com/purnasai-ai) | Phase 4: test predictions, ablations, NLI and sub-question experiments |
| Aditya Shashikant Arakharao | 24AI10009 | [@CodexQuasar](https://github.com/CodexQuasar) | Phase 5: error analysis by taxonomy, figures |

---

## Milestones

| Date | Milestone | Dev macro-F1 |
| :--- | :--- | ---: |
| Nov 28 | **Phase 1, baseline.** Loaders, rule classifier on the provided passages, prediction CSV and scorer. | 0.2859 |
| Nov 29 | **Phase 2, retrieval.** Live BM25 over the full corpus with an inverted index, (k1, b) grid search on MRR. | 0.3127 |
| Nov 30 | **Phase 3, classifier.** Logistic regression on numeric, temporal, negation and lexical features. Training on live-BM25 train evidence instead of provided passages. | 0.4151 |
| Dec 3 | **Phase 4, ablations.** NLI cross-encoder (`nli-deberta-base`, 0.2763, 0.73 s per claim) and sub-question fusion (0.4045) tried and dropped. | 0.4205 |
| Dec 4 | **Phase 5, tuning and error analysis.** top_k = 4, feature scaling, taxonomy breakdown. | 0.4256 |
| Dec 4 | **Reproducibility pass.** The trained model, prediction files and results were only in the git-ignored `.cache/`, so a fresh clone retrained a different model. Model and predictions are now committed, training is one deterministic script, MRR@5 is computed on 5 passages (it was cut at 3), and every README number is generated. Retrained; test 0.3891 → 0.4019. | 0.4261 |

<sub>Rows before Dec 4 (second row) are the numbers each phase reported at the time, with the code in `src/phases/`.</sub>

---

## Notes

- No LLM API is used anywhere. The only optional neural model (the Phase 4 NLI cross-encoder in
  `src/classifier.py`) is not part of the final system.
- The CheckThat! 2025 Task 3 page ([checkthat.gitlab.io/clef2025/task3](https://checkthat.gitlab.io/clef2025/task3/))
  lists no public baseline score for this split, so the numbers above are compared only with our own baselines.
