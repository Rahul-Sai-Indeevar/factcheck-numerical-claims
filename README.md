<div align="center">

# Fact-Checking Numerical Claims

**BM25 over 426,740 web snippets, 86 hand-built evidence features, a TF-IDF model of the claim, two logistic regressions.**<br>
CheckThat! 2025 Task 3 (English) · IR course project, Topic 2 · retrains from scratch on a laptop CPU in about 4 minutes.

<img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python 3.13">
<img src="https://img.shields.io/badge/scikit--learn-1.8-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn 1.8">
<img src="https://img.shields.io/badge/retrieval-BM25-1F6FEB" alt="BM25">
<img src="https://img.shields.io/badge/no%20GPU-no%20LLM-6E40C9" alt="No GPU, no LLM">

<br><br>

<table>
  <tr>
    <td align="center"><b>Test macro-F1</b><br><b>0.4990</b></td>
    <td align="center"><b>Dev macro-F1</b><br>0.5421</td>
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

Our system has two parts. The **evidence model**: BM25 retrieves the 4 best snippets for the claim, 86 features
compare the numbers, years, dates, negations and words of the claim with those snippets, and a class-balanced
logistic regression scores the three labels. The **claim-text model**: a logistic regression on TF-IDF word and
character n-grams of the claim alone. The two probability vectors are mixed 0.2 / 0.8 and the largest label wins. No
neural model and no LLM is used. Every setting was chosen on dev; the test gold labels were only used to score the
final prediction file [`predictions/test_predictions.csv`](predictions/test_predictions.csv).

One result shapes everything else: **the claim text alone gets most of the score** (dev 0.5362), and the evidence
adds 0.006 on top. The words of a claim ("photo shows", "video shows", "arrested", "fake") say a lot about which
fact-checkers picked it up and how they tend to rule. That is a real signal in this dataset, but it is not
verification, and we report the evidence model on its own (dev 0.4261) next to it.

---

## Method

```
          ┌─► BM25 over 426,740 snippets ─► top 4 passages ─► 86 features ─► StandardScaler ─► LogisticRegression ─┐ × 0.2
          │   (pruned, k1 = 1.5, b = 0.75)                     (claim vs passage)                (C = 3.0, balanced)     │
claim ────┤                                                                                                           ├─► sum ─► argmax ─► verdict
          │                                                                                                           │
          └─► TF-IDF word 1-2 grams + char 2-5 grams of the claim ─────────────────────────► LogisticRegression ──────┘ × 0.8
                                                                                              (C = 1.0, balanced)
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

### 4. Evidence model: [`src/model.py`](src/model.py)

`StandardScaler` then `LogisticRegression(C=3.0, class_weight="balanced", max_iter=5000)`, trained on the 9,935 train
claims with **live BM25 evidence**, the same kind of evidence it will see on test.

### 5. Claim-text model: [`src/model.py`](src/model.py)

TF-IDF of the claim alone: word 1-2 grams (min_df 2) and character 2-5 grams inside word boundaries (min_df 3, at
most 200,000), both sublinear, stacked into one sparse matrix. `LogisticRegression(C=1.0, class_weight="balanced")`.
The words with the largest weights:

| Label | Top word features |
| :--- | :--- |
| False | modi, video shows, photo shows, arrested, fake, photo, rs, bill gates, free |
| Conflicting | dates, photograph shows, says he, dates to, billion, president obama, clip, not |
| True | 2021, than, every, some, since, restaurant, funding, authentic |

### 6. Mixing and decision

`p = 0.8 · p_text + 0.2 · p_evidence`. Each label's probability can be multiplied by a weight from
`{0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7}` (coordinate ascent on dev); for the final mix all three came out at 1.0,
so the verdict is the plain argmax.

### 7. Model selection: [`src/train.py`](src/train.py)

All on dev macro-F1, label weights re-tuned for every candidate:

1. retrieval mode (`exact`, `pruned`) × `top_k` ∈ {1, 2, 3, 4, 5, 6, 7, 8, 10} for the evidence model (C = 0.3, balanced)
2. C ∈ {0.03, 0.1, 0.3, 1, 3} × class weight ∈ {balanced, none} for the evidence model at the best `top_k`
3. claim-text C ∈ {0.1, 0.3, 1, 3} × mixing weight α ∈ {0, 0.1, ..., 1.0}
4. label weights

Result: `pruned`, `top_k = 4`, evidence `C = 3.0`, text `C = 1.0`, `α = 0.8`. The whole sweep (72 settings) is in
[`results/train_sweep.json`](results/train_sweep.json); the chosen settings are in
[`models/config.json`](models/config.json).

<img src="docs/figures/top_k.png" width="560" alt="Evidence-model dev macro-F1 against top_k for exact and pruned BM25. Pruned peaks at top_k 4 with 0.4256; exact peaks at top_k 8 with 0.4228 and dips to 0.4051 at top_k 3.">

<sub>The top_k chart is for the evidence model alone, which is where top_k was chosen.</sub>

---

## Results

Every number below is in a file under [`results/`](results); `python -m src.report` recomputes the scores from
the prediction files and redraws the charts.

### Final system (official scorer `evaluate_t3.py`)

| Split | Macro-F1 | Accuracy | F1 True | F1 False | F1 Conflicting | MRR@1 | MRR@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev (3,084) | **0.5421** | 0.6164 | 0.4394 | 0.7664 | 0.4205 | 0.0989 | 0.1216 |
| Test (3,656) | **0.4990** | 0.6037 | 0.4104 | 0.7494 | 0.3371 | n/a | n/a |

**MRR.** There are no relevance labels for retrieval, so we use the closest thing the task provides: for each dev
claim, the passages the organisers' BM25 returned for its decomposed sub-questions
(`val_claimdecomp_evidence_question_mapping.json`) count as relevant. They are matched to corpus doc ids by exact
text, and all 3,084 dev claims have at least one. MRR@5 is computed on a 5-passage list. The test split has no
sub-question evidence (only the questions), so **test MRR cannot be computed** with this definition.

<img src="docs/figures/confusion_matrices.png" width="720" alt="Confusion matrices. Dev rows (gold True, False, Conflicting): 281 133 203; 201 1312 282; 180 184 308. Test rows: 315 244 158; 328 1669 278; 175 266 223.">

### Ablations (what each component adds)

Each row changes one thing in the final system, retrains on train and re-tunes the label weights on dev. Rows that
change the evidence side keep the same claim-text model and α = 0.8
([`src/experiments.py`](src/experiments.py), [`results/ablations.json`](results/ablations.json)).

| System | Dev macro-F1 | vs final |
| :--- | ---: | ---: |
| **Final system** (evidence model 0.2 + claim-text model 0.8) | **0.5421** | |
| claim-text model only (no evidence at all) | 0.5362 | −0.0059 |
| evidence model only (no claim-text model) | 0.4261 | −0.1160 |
| without label-weight tuning | 0.5421 | 0 |
| without balanced class weights in the evidence model | 0.5419 | −0.0002 |
| without numeric features | 0.5369 | −0.0052 |
| without temporal features | 0.5399 | −0.0022 |
| without negation features | 0.5442 | +0.0021 |
| without lexical features | 0.5402 | −0.0019 |
| exact BM25 instead of pruned (top 4) | 0.5396 | −0.0025 |
| plus number-aware reranking of the top 10 | 0.5421 | 0 |
| provided BM25 passages for train and dev instead of live BM25 | 0.5411 | −0.0010 |
| trained on provided passages, predicting on live BM25 | 0.5378 | −0.0043 |
| evidence model with no evidence (all-zero features) | 0.2453 | −0.2968 |
| rule classifier (Phase 1) on the same evidence | 0.3069 | −0.2352 |
| always "False" | 0.2453 | −0.2968 |

Evidence model alone (α = 0), same protocol ([`results/ablations_evidence_only.json`](results/ablations_evidence_only.json)):

| Evidence model | Dev macro-F1 |
| :--- | ---: |
| full (pruned BM25, top 4) | **0.4261** |
| without numeric / temporal / negation / lexical features | 0.4109 / 0.4070 / 0.4165 / 0.3905 |
| exact BM25 instead of pruned | 0.4126 |
| provided passages for train and dev | 0.4169 |
| trained on provided passages, predicting on live BM25 | 0.3776 |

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

1. **The claim's wording is the strongest signal.** A TF-IDF model that never sees evidence gets 0.5362 on dev; the
   evidence model alone gets 0.4261. Both beat the majority class (0.2453) by a wide margin.
2. **Evidence still helps, a little.** Mixing in the evidence model adds 0.0059 on dev. On its own the evidence model
   shows what the evidence is worth: 0.18 macro-F1 over no evidence.
3. **Inside the mix, numbers matter most.** Without the numeric features the final system loses 0.0052, more than
   any other group. On its own the evidence model leans most on lexical overlap (−0.0356 without it). Dropping the
   negation features scores 0.0021 higher on dev; we did not remove them, since a dev-picked feature subset this
   close to noise would not carry over to test.
4. **Train on the evidence you will test on.** The evidence model trained on the provided passages and run on live
   BM25 drops from 0.4261 to 0.3776. Test has only live evidence.
5. **Better retrieval did not mean better verdicts.** Exact BM25 doubles MRR@1 (0.0989 to 0.2037) but scores lower
   in both settings. MRR here measures agreement with the organisers' BM25 on the sub-questions, not whether a
   passage settles the claim.
6. **Dev to test drop: 0.043.** Test macro-F1 is 0.4990. Conflicting suffers most (0.42 dev, 0.34 test). False
   stays easy (0.75 test); of the 717 True test claims, 315 are found, 244 are called False and 158 Conflicting.

### Error analysis by taxonomy (dev)

| Taxonomy | n | Macro-F1 | Accuracy | F1 True | F1 False | F1 Conflicting |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| statistical | 1,432 | 0.5356 | 0.5747 | 0.4357 | 0.7214 | 0.4498 |
| temporal | 840 | 0.4970 | 0.7417 | 0.3667 | 0.8576 | 0.2667 |
| comparison | 339 | 0.5502 | 0.5487 | 0.5771 | 0.5864 | 0.4872 |
| interval | 469 | 0.4679 | 0.5693 | 0.3250 | 0.7240 | 0.3545 |

<img src="docs/figures/taxonomy.png" width="560" alt="Per-class dev F1 for each taxonomy label.">

- **temporal**: highest accuracy (0.74) but Conflicting F1 is only 0.27. Date claims are pushed to False.
- **interval** is now the hardest group (0.4679): True F1 0.33, and Conflicting claims are mostly predicted False.
- **comparison** ("went up 200 percent", "lowest crime rate") improved the most from the claim-text model (0.39 to
  0.55 macro-F1); comparative wording is a strong cue.
- **statistical**, the largest group: all three classes between 0.44 and 0.72.

All 1,183 misclassified dev claims are in [`results/error_analysis_dev.csv`](results/error_analysis_dev.csv).

---

## Discussion

The project uses the core of the IR course. Retrieval is Okapi BM25 with its term-frequency saturation (`k1`) and
length normalisation (`b`), served from an inverted index, and we compared it with a pruned variant that only
scores the posting list of the rarest term, which is a form of dynamic index pruning. We evaluated retrieval with
MRR@1 and MRR@5 against pseudo-relevance judgments built from the provided sub-question evidence and tuned `k1`,
`b` and the cut-off `top_k`. Verification is a text classification problem: once over query and document features
(term overlap, Jaccard similarity, number and date matching), and once over the vector space model of the claim
itself (TF-IDF weighted word and character n-grams with sublinear term frequency). Both are learned with logistic
regression and combined by a linear mix of their probabilities, and everything is evaluated with per-class and
macro-averaged F1 and confusion matrices, following the train / dev / test protocol of the course: every choice on
dev. The test gold labels scored two final systems, the retrained evidence model (0.4019) and the mixed model
(0.4990); no setting was picked from a test score.

---

## How to run

Python 3.10 or newer. CPU only. Measured on a laptop: training 2 min, dev and test predictions 15 s, ablations and
MRR 2 min.

```bash
git clone https://github.com/Rahul-Sai-Indeevar/factcheck-numerical-claims.git
cd factcheck-numerical-claims
pip install -r requirements.txt

# Data: unzip the course's English/ folder into the repo root (English/train_claims_quantemp.json, ...),
# or point to it with:  export FACTCHECK_DATA=/path/to/English

# 1. Reproduce the submission with the trained model in models/verifier.pkl
python -m src.pipeline --split dev      # predictions/dev_predictions.csv, prints dev macro-F1 0.5421
python -m src.pipeline --split test     # predictions/test_predictions.csv
python evaluate_t3.py --gold English/val_claims_quantemp.json --pred predictions/dev_predictions.csv
python evaluate_t3.py --gold English/english_test_gold_labels.json --pred predictions/test_predictions.csv   # 0.4990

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
| `src/model.py` | `Verifier`: evidence model, claim-text model, mixing weight and label weights in one pickle |
| `src/train.py` | dev sweep and final training |
| `src/pipeline.py` | retrieve, classify and write the prediction CSV |
| `src/experiments.py` | ablations and retrieval MRR |
| `src/report.py` | scores, taxonomy breakdown, error file, figures |
| `src/classifier_rule.py` | Phase 1 rule classifier, used as an ablation |
| `src/classifier.py`, `src/phases/` | the scripts each phase used during development (see [`src/phases/README.md`](src/phases/README.md)) |
| `evaluate_t3.py` | official scorer, copied from the project PDF |
| `models/` | `verifier.pkl` (4.5 MB) and `config.json` |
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
| Dec 4 | **Claim-text model.** TF-IDF of the claim mixed with the evidence model (α = 0.8 on dev). Test 0.4019 → 0.4990. | 0.5421 |

<sub>Rows before Dec 4 (second row) are the numbers each phase reported at the time, with the code in `src/phases/`.</sub>

---

## Notes

- No LLM API is used anywhere. The only optional neural model (the Phase 4 NLI cross-encoder in
  `src/classifier.py`) is not part of the final system.
- The CheckThat! 2025 Task 3 page ([checkthat.gitlab.io/clef2025/task3](https://checkthat.gitlab.io/clef2025/task3/))
  lists no public baseline score for this split, so the numbers above are compared only with our own baselines.
