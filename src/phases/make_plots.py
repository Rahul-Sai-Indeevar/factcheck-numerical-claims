"""Generate all plots for the README (Phase 5).

Saves PNG figures to docs/figures/ for embedding in README.md.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

FIGS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs', 'figures')


def _save(fig, name):
    path = os.path.join(FIGS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved ' + path)


def style_ax(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.25, linestyle='--')
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 1. Phase progression: macro-F1 across phases (dev & test)
# ---------------------------------------------------------------------------
def plot_phase_progression():
    phases = ['Phase 1\n(baseline)', 'Phase 2\n(retrieval)', 'Phase 3\n(classifier)',
              'Phase 4\n(ablations)', 'Phase 5\n(final)']
    dev = [0.2859, 0.3127, 0.4151, 0.4205, 0.4256]
    test = [0.3199, 0.3199, 0.3921, 0.3891, 0.3891]

    x = np.arange(len(phases))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - w / 2, dev, w, label='Dev', color='#4c78a8', edgecolor='white', linewidth=0.5)
    b2 = ax.bar(x + w / 2, test, w, label='Test', color='#f58518', edgecolor='white', linewidth=0.5)

    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            ax.annotate(f'{h:.3f}', (r.get_x() + r.get_width() / 2, h),
                        textcoords='offset points', xytext=(0, 4), ha='center',
                        fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(phases, fontsize=9)
    ax.set_ylabel('Macro-averaged F1', fontsize=10)
    ax.set_ylim(0, 0.55)
    ax.set_title('Macro-F1 Across Project Phases', fontsize=12, fontweight='bold', pad=12)
    ax.legend(fontsize=9, loc='upper left')
    style_ax(ax)
    _save(fig, 'phase_progression.png')


# ---------------------------------------------------------------------------
# 2. Per-class F1 by phase (dev)
# ---------------------------------------------------------------------------
def plot_per_class_f1():
    phases = ['Phase 1', 'Phase 2', 'Phase 3', 'Phase 4', 'Phase 5']
    labels = ['True', 'False', 'Conflicting']
    # Per-class F1 on dev for each phase (best config of that phase)
    data = {
        'True': [0.2693, 0.3762, 0.2881, 0.2955, 0.3094],
        'False': [0.3762, 0.4704, 0.6175, 0.6540, 0.6160],
        'Conflicting': [0.2123, 0.2314, 0.3397, 0.3121, 0.3514],
    }

    x = np.arange(len(phases))
    w = 0.26
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {'True': '#4c78a8', 'False': '#f58518', 'Conflicting': '#54a24b'}
    for i, lab in enumerate(labels):
        vals = data[lab]
        b = ax.bar(x + (i - 1) * w, vals, w, label=lab, color=colors[lab],
                   edgecolor='white', linewidth=0.5)
        for r in b:
            h = r.get_height()
            ax.annotate(f'{h:.2f}', (r.get_x() + r.get_width() / 2, h),
                        textcoords='offset points', xytext=(0, 3), ha='center',
                        fontsize=7, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(phases, fontsize=9)
    ax.set_ylabel('F1-score (dev)', fontsize=10)
    ax.set_ylim(0, 0.75)
    ax.set_title('Per-Class F1-Score on Dev by Phase', fontsize=12, fontweight='bold', pad=12)
    ax.legend(fontsize=9, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.12))
    style_ax(ax)
    _save(fig, 'per_class_f1.png')


# ---------------------------------------------------------------------------
# 3. Confusion matrices (dev & test, Phase 5)
# ---------------------------------------------------------------------------
def plot_confusion_matrices():
    cm_dev = np.array([[205, 195, 217], [343, 985, 467], [160, 223, 289]])
    cm_test = np.array([[300, 206, 211], [617, 1141, 517], [238, 224, 202]])
    labels = ['True', 'False', 'Conflicting']

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    titles = ['Dev (macro-F1 = 0.4256)', 'Test (macro-F1 = 0.3891)']
    cms = [cm_dev, cm_test]

    for ax, cm, title in zip(axes, cms, titles):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues', vmin=0, vmax=1)
        ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
        ax.set_xticks(np.arange(3))
        ax.set_yticks(np.arange(3))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('Predicted', fontsize=9)
        ax.set_ylabel('Gold', fontsize=9)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f'{cm[i, j]}', ha='center', va='center',
                        fontsize=9, fontweight='bold',
                        color='white' if cm_norm[i, j] > 0.5 else 'black')
        ax.grid(False)

    plt.tight_layout()
    _save(fig, 'confusion_matrices.png')


# ---------------------------------------------------------------------------
# 4. Taxonomy breakdown (dev macro-F1)
# ---------------------------------------------------------------------------
def plot_taxonomy():
    taxonomies = ['Statistical', 'Temporal', 'Comparison', 'Interval']
    macro_f1 = [0.4099, 0.4076, 0.3925, 0.3730]
    support = [1432, 840, 339, 469]

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['#4c78a8', '#f58518', '#54a24b', '#e45756']
    bars = ax.bar(taxonomies, macro_f1, 0.6, color=colors, edgecolor='white', linewidth=0.5)

    for r, sup in zip(bars, support):
        h = r.get_height()
        ax.annotate(f'{h:.4f}\n(n={sup})', (r.get_x() + r.get_width() / 2, h),
                    textcoords='offset points', xytext=(0, 4), ha='center',
                    fontsize=8, fontweight='bold')

    ax.set_ylabel('Macro-averaged F1 (dev)', fontsize=10)
    ax.set_ylim(0, 0.5)
    ax.set_title('Dev Macro-F1 by Claim Taxonomy Label', fontsize=12, fontweight='bold', pad=12)
    style_ax(ax)
    _save(fig, 'taxonomy.png')


# ---------------------------------------------------------------------------
# 5. Ablation results (dev macro-F1)
# ---------------------------------------------------------------------------
def plot_ablation():
    systems = ['Full system\n(k=4 + Feature)', 'Feature + k=5', 'Feature + k=3',
               'Feature + pre-retrieved', 'Rule + live BM25', 'Rule + pre-retrieved',
               'NLI cross-encoder', 'Decomp. fusion']
    f1 = [0.4256, 0.4205, 0.4151, 0.3875, 0.3094, 0.2843, 0.2763, 0.4045]
    rejected = [False, False, False, False, False, False, True, True]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ['#4c78a8' if not r else '#c4c4c4' for r in rejected]
    bars = ax.bar(systems, f1, 0.6, color=colors, edgecolor='white', linewidth=0.5)

    for r, b in zip(rejected, bars):
        h = b.get_height()
        ax.annotate(f'{h:.4f}', (b.get_x() + b.get_width() / 2, h),
                    textcoords='offset points', xytext=(0, 4), ha='center',
                    fontsize=7.5, fontweight='bold',
                    color='#888888' if r else '#000000')

    ax.set_ylabel('Dev macro-F1', fontsize=10)
    ax.set_ylim(0, 0.5)
    ax.set_title('Ablation Study — Dev Macro-F1', fontsize=12, fontweight='bold', pad=12)
    ax.tick_params(axis='x', rotation=15, labelsize=8)
    style_ax(ax)
    # Legend for rejected
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#4c78a8', label='Used in final system'),
                       Patch(color='#c4c4c4', label='Rejected')], fontsize=8, loc='lower left')
    _save(fig, 'ablation.png')


# ---------------------------------------------------------------------------
# 6. Rejected experiments comparison
# ---------------------------------------------------------------------------
def plot_rejected():
    exps = ['Number-aware\nreranking', 'Pre-retrieved\nmappings', 'MRR-optimal\n(k1=1.2,k=5)',
            'NLI cross-encoder', 'Decomp.\nfusion', 'top_k=10']
    dev = [0.3072, 0.2859, 0.3072, 0.2763, 0.4045, 0.4080]
    final = 0.4256

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(exps, dev, 0.6, color='#e45756', edgecolor='white', linewidth=0.5, alpha=0.85)
    ax.axhline(final, color='#4c78a8', linestyle='--', linewidth=2,
               label=f'Final system ({final:.4f})')

    for r, v in zip(bars, dev):
        ax.annotate(f'{v:.4f}', (r.get_x() + r.get_width() / 2, v),
                    textcoords='offset points', xytext=(0, 4), ha='center',
                    fontsize=7.5, fontweight='bold')

    ax.set_ylabel('Dev macro-F1', fontsize=10)
    ax.set_ylim(0, 0.5)
    ax.set_title('Rejected Experiments vs Final System (dev)', fontsize=12, fontweight='bold', pad=12)
    ax.tick_params(axis='x', rotation=15, labelsize=8)
    ax.legend(fontsize=9, loc='lower left')
    style_ax(ax)
    _save(fig, 'rejected.png')


if __name__ == '__main__':
    os.makedirs(FIGS_DIR, exist_ok=True)
    plot_phase_progression()
    plot_per_class_f1()
    plot_confusion_matrices()
    plot_taxonomy()
    plot_ablation()
    plot_rejected()
    print('\nAll plots generated in ' + FIGS_DIR)
