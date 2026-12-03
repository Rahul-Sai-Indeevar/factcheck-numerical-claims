"""Phase 5: error analysis by taxonomy label.

Loads dev predictions + gold labels + taxonomy_label, then reports:
  - Per-taxonomy macro-F1, accuracy, support
  - Confusion matrix per taxonomy
  - Most common error patterns (examples)
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd
from sklearn.metrics import f1_score, classification_report, confusion_matrix

from src.utils import VAL_CLAIMS, load_claims, norm

LABELS = ['True', 'False', 'Conflicting']


def main():
    dev = load_claims(VAL_CLAIMS)
    preds_df = pd.read_csv(os.path.join(ROOT, 'predictions', 'dev_predictions.csv'))

    # Align by index
    pred_map = {row['index']: norm(row['verdict']) for _, row in preds_df.iterrows()}

    rows = []
    for pos, item in enumerate(dev):
        idx = pos  # dev claims use positional index (matches predictions CSV)
        gold = norm(item.get('label', 'Conflicting'))
        pred = pred_map.get(idx)
        if pred is None:
            continue
        rows.append({
            'index': idx,
            'claim': item.get('claim', ''),
            'gold': gold,
            'pred': pred,
            'taxonomy': item.get('taxonomy_label', 'unknown'),
        })

    df = pd.DataFrame(rows)
    print('Total analyzed: ' + str(len(df)))
    print('Overall macro-F1: ' + format(
        f1_score(df['gold'], df['pred'], labels=LABELS, average='macro', zero_division=0), '.4f'))

    print('\n' + '=' * 70)
    print('PER-TAXONOMY BREAKDOWN (dev)')
    print('=' * 70)

    tax_orders = ['statistical', 'temporal', 'comparison', 'interval']
    for tax in tax_orders:
        sub = df[df['taxonomy'] == tax]
        if sub.empty:
            continue
        f1 = f1_score(sub['gold'], sub['pred'], labels=LABELS, average='macro', zero_division=0)
        acc = (sub['gold'] == sub['pred']).mean()
        print('\n--- ' + tax.upper() + ' (n=' + str(len(sub)) + ') ---')
        print('  macro-F1: ' + format(f1, '.4f') + ' | accuracy: ' + format(acc, '.4f'))
        print(classification_report(sub['gold'], sub['pred'], labels=LABELS,
                                    digits=3, zero_division=0))
        cm = confusion_matrix(sub['gold'], sub['pred'], labels=LABELS)
        print('  Confusion matrix (rows=gold, cols=pred) [True, False, Conflicting]:')
        print(cm)

    # Per-taxonomy support table
    print('\n' + '=' * 70)
    print('TAXONOMY SUPPORT TABLE')
    print('=' * 70)
    summary = []
    for tax in tax_orders:
        sub = df[df['taxonomy'] == tax]
        if sub.empty:
            continue
        f1 = f1_score(sub['gold'], sub['pred'], labels=LABELS, average='macro', zero_division=0)
        acc = (sub['gold'] == sub['pred']).mean()
        summary.append((tax, len(sub), format(f1, '.4f'), format(acc, '.4f')))
    print('Taxonomy   | n     | macro-F1 | accuracy')
    print('-' * 45)
    for tax, n, f1, acc in summary:
        print('{:<10}| {:<5} | {:<8} | {}'.format(tax, n, f1, acc))

    # Error examples per taxonomy
    print('\n' + '=' * 70)
    print('ERROR EXAMPLES BY TAXONOMY (gold vs pred)')
    print('=' * 70)
    for tax in tax_orders:
        sub = df[(df['taxonomy'] == tax) & (df['gold'] != df['pred'])]
        if sub.empty:
            continue
        print('\n--- ' + tax.upper() + ' errors (n=' + str(len(sub)) + ') ---')
        shown = 0
        for _, r in sub.iterrows():
            if shown >= 3:
                break
            print('  [gold=' + r['gold'] + ' pred=' + r['pred'] + '] ' + r['claim'][:150])
            shown += 1

    # Save detailed CSV
    out = os.path.join(ROOT, 'docs', 'error_analysis_dev.csv')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print('\nDetailed error analysis saved to ' + out)


if __name__ == '__main__':
    main()
