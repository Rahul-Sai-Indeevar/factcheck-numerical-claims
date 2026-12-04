# Data inventory

All files live in the `English/` folder in the repo root (not committed; see `.gitignore`), or wherever `FACTCHECK_DATA` points.

## Claims files

| File | Rows | Fields | Use |
|------|------|--------|-----|
| `train_claims_quantemp.json` | 9,935 | crawled_date, country_of_origin, label, url, lang, claim, doc, taxonomy_label, label_original | Training + tuning |
| `val_claims_quantemp.json` | 3,084 | same as train | Development / model selection |
| `test_set_english_claim.json` | 3,656 | claim | Final test predictions (no labels) |
| `english_test_gold_labels.json` | 3,656 | claim, label | Final scoring only (held out) |

Train label distribution: 5,770 False, 1,824 True, 2,341 Conflicting.

`taxonomy_label` values: statistical, temporal, comparison, interval (useful for error analysis).

> **Important:** Never use the `doc` field as evidence. It is the fact-checkers' own article and contains the answer.

## Evidence files

| File / folder | Covers | What it holds |
|---------------|--------|---------------|
| `claim_to_bm25_evidence_mapping/train_claimonly_evidence_question_mapping.json` | train | claim + evidences[{questions, top_k_doc:[...]}] + label; up to 3 BM25 passages per claim |
| `claim_to_bm25_evidence_mapping/val_claimonly_evidence_question_mapping.json` | dev | same structure as train |
| `decomposed_questions_with_mapped_bm25_evidence/test_english_final_claim_question_mapping.json` | test | claim + questions[{questions: "..."}] (sub-questions only, NO evidence) |
| `decomposed_questions_with_mapped_bm25_evidence/train_claimdecomp_evidence_question_mapping.json` | train | claim split into sub-questions, top BM25 passage per question |
| `decomposed_questions_with_mapped_bm25_evidence/val_claimdecomp_evidence_question_mapping.json` | dev | same as train |
| `bm25_evidence/val_claim_only_evidence_final.json` | dev | top 100 BM25 passages per dev claim with doc IDs + scores |
| `Evidence corpus/final_english_corpus.json` | all | 426,740 snippets: {doc_id: text}. The corpus we retrieve from |
| `Evidence corpus/corpus_evidence_unified.json` | all | 423,320 snippets, same {doc_id: text} format; not used |

> Test claims come with **no evidence**. You must retrieve it yourself from the evidence corpus.
> Some train/dev claims have no evidence passages. Your system needs a fallback.

## Label naming note

Evidence files call the third class "Half True/False"; claim files call it "Conflicting".
Normalize both to `Conflicting` (see `src/utils.norm()` and `evaluate_t3.norm()`).

## Prediction output format

A CSV file with a header and one row per claim, in the **same order as the test file**.
`index` is the claim's position (0 to 3,655); `verdict` is True / False / Conflicting.

```
index,claim,verdict
0,"40,000 australian children disappear each year and are subjected to abuse.",False
1,"a petrified book dating back 300 million years has been found on a west australian beach.",False
```

Write with:
`pd.DataFrame({"index": range(len(test)), "claim": [...], "verdict": preds}).to_csv("test_predictions.csv", index=False)`
