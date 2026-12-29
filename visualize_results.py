"""
Visualize edge reconstruction experiment results.

Output structure:
    results/
        <date>/                    # e.g. 2026-12-28
            <dataset>/             # e.g. cora
                auc_vs_removal.png
                threshold_metrics.png
                scores_10pct.png
                scores_20pct.png
                classification_vs_reconstruction.png
            combined/              # cross-dataset comparisons
                auc_vs_removal.png
                classification_vs_reconstruction.png

Usage:
    python visualize_results.py results/experiment_20261228_201347.json
    python visualize_results.py results/  # loads all JSON files in directory
"""

import argparse
import glob
import json
import os
from datetime import datetime
from itertools import groupby

import matplotlib.pyplot as plt
import numpy as np


def load_results(path):
    """Load results from a JSON file or all JSON files in a directory."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "experiment_*.json")))
        if not files:
            files = sorted(glob.glob(os.path.join(path, "**", "experiment_*.json"), recursive=True))
        if not files:
            raise FileNotFoundError(f"No experiment_*.json files in {path}")
        all_results = []
        for f in files:
            with open(f) as fh:
                all_results.extend(json.load(fh))
        print(f"Loaded {len(all_results)} results from {len(files)} file(s)")
        return all_results
    else:
        with open(path) as f:
            results = json.load(f)
        print(f"Loaded {len(results)} results from {path}")
        return results


def group_results(results):
    """Group results by (dataset, remove_pct)."""
    key_fn = lambda r: (r['dataset'], r['remove_pct'])
    grouped = {}
    for key, group in groupby(sorted(results, key=key_fn), key=key_fn):
        grouped[key] = list(group)
    return grouped


def get_date_str():
    return datetime.now().strftime("%Y-%m-%d")


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def plot_auc_vs_removal(results, output_base):
    """Plot AUC-ROC and Avg Precision vs edge removal percentage -- per dataset + combined."""
    grouped = group_results(results)
    datasets = sorted(set(r['dataset'] for r in results))
    colors = plt.cm.Set2(np.linspace(0, 1, max(len(datasets), 3)))
    date_str = get_date_str()

    # Per-dataset plots
    for ds_idx, ds in enumerate(datasets):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for idx, (metric, label) in enumerate([('auc_roc', 'AUC-ROC'), ('avg_precision', 'Average Precision')]):
            ax = axes[idx]
            pcts, means, stds = [], [], []
            for (d, p), group in sorted(grouped.items()):
                if d != ds:
                    continue
                vals = [r[metric] for r in group]
                pcts.append(p * 100)
                means.append(np.mean(vals))
                stds.append(np.std(vals))

            if pcts:
                means, stds = np.array(means), np.array(stds)
                ax.plot(pcts, means, 'o-', color=colors[ds_idx], linewidth=2, markersize=6)
                ax.fill_between(pcts, means - stds, means + stds, alpha=0.15, color=colors[ds_idx])

            ax.set_xlabel('Edge Removal (%)', fontsize=12)
            ax.set_ylabel(label, fontsize=12)
            ax.set_title(label, fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(bottom=0)

        fig.suptitle(f'{ds}: Edge Reconstruction Performance vs Edge Removal', fontsize=15, y=1.02)
        plt.tight_layout()
        ds_dir = ensure_dir(os.path.join(output_base, date_str, ds.lower()))
        path = os.path.join(ds_dir, 'auc_vs_removal.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close(fig)

    # Combined plot (all datasets)
    if len(datasets) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for idx, (metric, label) in enumerate([('auc_roc', 'AUC-ROC'), ('avg_precision', 'Average Precision')]):
            ax = axes[idx]
            for ds_idx, ds in enumerate(datasets):
                pcts, means, stds = [], [], []
                for (d, p), group in sorted(grouped.items()):
                    if d != ds:
                        continue
                    vals = [r[metric] for r in group]
                    pcts.append(p * 100)
                    means.append(np.mean(vals))
                    stds.append(np.std(vals))
                if pcts:
                    means, stds = np.array(means), np.array(stds)
                    ax.plot(pcts, means, 'o-', color=colors[ds_idx], label=ds, linewidth=2, markersize=6)
                    ax.fill_between(pcts, means - stds, means + stds, alpha=0.15, color=colors[ds_idx])
            ax.set_xlabel('Edge Removal (%)', fontsize=12)
            ax.set_ylabel(label, fontsize=12)
            ax.set_title(label, fontsize=14)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(bottom=0)

        fig.suptitle('Edge Reconstruction Performance vs Edge Removal (All Datasets)', fontsize=15, y=1.02)
        plt.tight_layout()
        combined_dir = ensure_dir(os.path.join(output_base, date_str, 'combined'))
        path = os.path.join(combined_dir, 'auc_vs_removal.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close(fig)


def plot_precision_recall_at_thresholds(results, output_base):
    """Plot precision, recall, F1 at different quantile thresholds -- per dataset."""
    grouped = group_results(results)
    datasets = sorted(set(r['dataset'] for r in results))
    date_str = get_date_str()

    for ds in datasets:
        ds_groups = {p: g for (d, p), g in grouped.items() if d == ds}
        if not ds_groups:
            continue

        quantiles = ['q80', 'q85', 'q90', 'q95']
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(ds_groups)))

        for metric_idx, (metric, title) in enumerate([
            ('precision', 'Precision'), ('recall', 'Recall'), ('f1', 'F1 Score')
        ]):
            ax = axes[metric_idx]
            for pct_idx, (pct, group) in enumerate(sorted(ds_groups.items())):
                vals_per_q = []
                for q in quantiles:
                    q_vals = [r['thresholds'][q][metric] for r in group]
                    vals_per_q.append(np.mean(q_vals))

                ax.plot([80, 85, 90, 95], vals_per_q, 'o-', color=colors[pct_idx],
                        label=f'{pct*100:.0f}% removed', linewidth=2, markersize=6)

            ax.set_xlabel('Score Quantile Threshold', fontsize=11)
            ax.set_ylabel(title, fontsize=11)
            ax.set_title(title, fontsize=13)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
            ax.set_xticks([80, 85, 90, 95])

        fig.suptitle(f'{ds}: Precision / Recall / F1 at Quantile Thresholds', fontsize=14, y=1.02)
        plt.tight_layout()
        ds_dir = ensure_dir(os.path.join(output_base, date_str, ds.lower()))
        path = os.path.join(ds_dir, 'threshold_metrics.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close(fig)


def plot_score_distributions(results, output_base):
    """Plot positive vs negative score distributions -- per dataset/removal%."""
    grouped = group_results(results)
    date_str = get_date_str()

    for (ds, pct), group in sorted(grouped.items()):
        pos_means = [r['pos_score_mean'] for r in group]
        neg_means = [r['neg_score_mean'] for r in group]
        pos_stds = [r['pos_score_std'] for r in group]
        neg_stds = [r['neg_score_std'] for r in group]

        fig, ax = plt.subplots(figsize=(8, 4))

        x = np.arange(len(group))
        width = 0.35
        ax.bar(x - width/2, pos_means, width, yerr=pos_stds, label='Removed edges (positive)',
               color='steelblue', alpha=0.8, capsize=4)
        ax.bar(x + width/2, neg_means, width, yerr=neg_stds, label='Non-edges (negative)',
               color='coral', alpha=0.8, capsize=4)

        ax.set_xlabel('Repetition', fontsize=11)
        ax.set_ylabel('Cosine Similarity Score', fontsize=11)
        ax.set_title(f'{ds} ({pct*100:.0f}% removed): Score Distribution', fontsize=13)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Rep {r['rep']+1}" for r in group])
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        ds_dir = ensure_dir(os.path.join(output_base, date_str, ds.lower()))
        path = os.path.join(ds_dir, f'scores_{int(pct*100)}pct.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close(fig)


def plot_training_metrics(results, output_base):
    """Plot node classification accuracy alongside edge reconstruction AUC -- per dataset + combined."""
    grouped = group_results(results)
    datasets = sorted(set(r['dataset'] for r in results))
    date_str = get_date_str()

    # Per-dataset plots
    for ds in datasets:
        fig, ax = plt.subplots(figsize=(7, 5))
        pcts, test_accs, aucs = [], [], []

        for (d, p), group in sorted(grouped.items()):
            if d != ds:
                continue
            pcts.append(p * 100)
            test_accs.append(np.mean([r['test_acc'] for r in group]))
            aucs.append(np.mean([r['auc_roc'] for r in group]))

        if pcts:
            ax2 = ax.twinx()
            l1, = ax.plot(pcts, test_accs, 's-', color='steelblue', label='Test Acc', linewidth=2, markersize=6)
            l2, = ax2.plot(pcts, aucs, 'D-', color='coral', label='AUC-ROC', linewidth=2, markersize=6)
            ax.set_xlabel('Edge Removal (%)', fontsize=11)
            ax.set_ylabel('Node Classification Accuracy', fontsize=11, color='steelblue')
            ax2.set_ylabel('Edge Reconstruction AUC-ROC', fontsize=11, color='coral')
            ax.set_title(f'{ds}: Node Classification vs Edge Reconstruction', fontsize=13)
            ax.legend(handles=[l1, l2], fontsize=10, loc='lower left')
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        ds_dir = ensure_dir(os.path.join(output_base, date_str, ds.lower()))
        path = os.path.join(ds_dir, 'classification_vs_reconstruction.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close(fig)

    # Combined plot
    if len(datasets) > 1:
        fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 5), squeeze=False)
        for ds_idx, ds in enumerate(datasets):
            ax = axes[0][ds_idx]
            pcts, test_accs, aucs = [], [], []
            for (d, p), group in sorted(grouped.items()):
                if d != ds:
                    continue
                pcts.append(p * 100)
                test_accs.append(np.mean([r['test_acc'] for r in group]))
                aucs.append(np.mean([r['auc_roc'] for r in group]))
            if pcts:
                ax2 = ax.twinx()
                l1, = ax.plot(pcts, test_accs, 's-', color='steelblue', label='Test Acc', linewidth=2, markersize=6)
                l2, = ax2.plot(pcts, aucs, 'D-', color='coral', label='AUC-ROC', linewidth=2, markersize=6)
                ax.set_xlabel('Edge Removal (%)', fontsize=11)
                ax.set_ylabel('Node Classification Accuracy', fontsize=11, color='steelblue')
                ax2.set_ylabel('Edge Reconstruction AUC-ROC', fontsize=11, color='coral')
                ax.set_title(ds, fontsize=13)
                ax.legend(handles=[l1, l2], fontsize=10, loc='lower left')
                ax.grid(True, alpha=0.3)

        fig.suptitle('Node Classification vs Edge Reconstruction', fontsize=14, y=1.02)
        plt.tight_layout()
        combined_dir = ensure_dir(os.path.join(output_base, date_str, 'combined'))
        path = os.path.join(combined_dir, 'classification_vs_reconstruction.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        print(f"Saved: {path}")
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Visualize experiment results")
    parser.add_argument('path', type=str, help='Path to results JSON file or directory')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Base output directory (default: results)')
    args = parser.parse_args()

    results = load_results(args.path)

    plot_auc_vs_removal(results, args.output_dir)
    plot_precision_recall_at_thresholds(results, args.output_dir)
    plot_score_distributions(results, args.output_dir)
    plot_training_metrics(results, args.output_dir)

    date_str = get_date_str()
    print(f"\nAll plots saved under {args.output_dir}/{date_str}/<dataset>/")
