"""
Edge Reconstruction Experiment for Graph Neural ODEs.

Evaluates how well learned node embeddings recover removed edges across
multiple datasets, removal percentages, and repetitions.

Usage:
    python experiment.py                          # Run all datasets, default sweep
    python experiment.py --datasets Cora Pubmed   # Specific datasets
    python experiment.py --remove_pcts 0.1 0.2    # Specific removal percentages
    python experiment.py --reps 10                 # More repetitions
"""

import argparse
import json
import os
import random
import sys
import time
import warnings

warnings.filterwarnings('ignore')
from collections import defaultdict
from datetime import datetime

# Force unbuffered output so progress shows in real time
os.environ['PYTHONUNBUFFERED'] = '1'

import torch
# Patch for newer PyTorch versions where torch.jit.script was removed
if not hasattr(torch.jit, 'script'):
    torch.jit.script = lambda f=None, *args, **kwargs: f if f else lambda f: f

import numpy as np
import torch.nn.functional as F
import yaml
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import negative_sampling

from GNN import GNN
from mutual import get_optimizer, train, add_labels, test


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(base_path, override_path=None):
    with open(base_path) as f:
        base = yaml.safe_load(f)
    if override_path and os.path.exists(override_path):
        with open(override_path) as f:
            override = yaml.safe_load(f)
        if override:
            base.update(override)
    return base


def prepare_data(dataset_name, percentage_remove, seed=None):
    """Remove a fraction of edges and return the modified dataset + removed edges."""
    if seed is not None:
        set_seed(seed)

    dataset = Planetoid(root='data', name=dataset_name)
    original_edges = dataset.data.edge_index
    num_edges = original_edges.size(1)
    num_to_remove = int(num_edges * percentage_remove)

    perm = torch.randperm(num_edges)
    removed_indices = perm[:num_to_remove]
    kept_indices = perm[num_to_remove:]

    removed_edges = original_edges[:, removed_indices]
    dataset.data.edge_index = original_edges[:, kept_indices]

    removed_set = set(
        tuple(sorted((int(u), int(v))))
        for u, v in zip(removed_edges[0], removed_edges[1])
    )

    return dataset, removed_edges, removed_set


def train_model(opt, dataset, device, verbose=False):
    """Train the GNN model and return it with training metrics."""
    if device.type == 'mps':
        dataset.data.x = dataset.data.x.float()
    model = GNN(opt, dataset, device).to(device)
    data = dataset.data.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = get_optimizer(opt['optimizer'], parameters, lr=opt['lr'], weight_decay=opt['decay'])

    best_val = best_test = best_train = 0
    best_epoch = 0

    for epoch in range(1, opt['epoch'] + 1):
        loss = train(model, optimizer, data)
        train_acc, val_acc, test_acc = test(model, data)

        if val_acc > best_val:
            best_val = val_acc
            best_test = test_acc
            best_train = train_acc
            best_epoch = epoch

        if verbose and epoch % 20 == 0:
            print(f"  Epoch {epoch:3d} | Loss {loss:.4f} | Val {val_acc:.4f} | Test {test_acc:.4f}")

    return model, data, {
        'train_acc': best_train,
        'val_acc': best_val,
        'test_acc': best_test,
        'best_epoch': best_epoch,
        'final_loss': loss,
    }


def get_embeddings(model, data):
    """Extract node embeddings from trained model."""
    model.eval()
    with torch.no_grad():
        feat = data.x
        if model.opt['use_labels']:
            feat = add_labels(feat, data.y, data.train_mask, model.num_classes, model.device)
        embeddings = model(feat, None)
    return embeddings


def evaluate_edge_reconstruction(embeddings, data, removed_edges, removed_set, num_neg_samples=50000):
    """
    Evaluate edge reconstruction using proper link prediction metrics.

    Returns AUC-ROC, Average Precision, and per-threshold reconstruction counts.
    """
    num_nodes = data.num_nodes

    # Positive samples: the removed edges
    pos_edges = removed_edges
    pos_src = embeddings[pos_edges[0]]
    pos_dst = embeddings[pos_edges[1]]
    pos_scores = F.cosine_similarity(pos_src, pos_dst).cpu()

    # Negative samples: edges that never existed
    neg_edges = negative_sampling(
        edge_index=data.edge_index,
        num_nodes=num_nodes,
        num_neg_samples=num_neg_samples,
    )
    neg_src = embeddings[neg_edges[0]]
    neg_dst = embeddings[neg_edges[1]]
    neg_scores = F.cosine_similarity(neg_src, neg_dst).cpu()

    # Combine for AUC / AP
    labels = torch.cat([torch.ones(pos_scores.size(0)), torch.zeros(neg_scores.size(0))]).numpy()
    scores = torch.cat([pos_scores, neg_scores]).numpy()

    auc = roc_auc_score(labels, scores)
    ap = average_precision_score(labels, scores)

    # Threshold-based analysis: what fraction of removed edges are recovered at various thresholds
    all_candidate_edges = torch.cat([pos_edges, neg_edges], dim=1)
    all_candidate_scores = torch.cat([pos_scores, neg_scores])

    threshold_results = {}
    for quantile in [0.80, 0.85, 0.90, 0.95]:
        threshold = torch.quantile(all_candidate_scores, quantile).item()
        predicted_mask = all_candidate_scores >= threshold
        predicted_edges = all_candidate_edges[:, predicted_mask]

        predicted_set = set(
            tuple(sorted((int(u), int(v))))
            for u, v in zip(predicted_edges[0], predicted_edges[1])
        )

        true_positives = predicted_set & removed_set
        false_positives = predicted_set - removed_set

        precision = len(true_positives) / max(len(predicted_set), 1)
        recall = len(true_positives) / max(len(removed_set), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)

        threshold_results[f"q{int(quantile*100)}"] = {
            'threshold': threshold,
            'predicted': len(predicted_set),
            'true_positives': len(true_positives),
            'false_positives': len(false_positives),
            'precision': precision,
            'recall': recall,
            'f1': f1,
        }

    return {
        'auc_roc': auc,
        'avg_precision': ap,
        'num_removed': len(removed_set),
        'pos_score_mean': float(pos_scores.mean()),
        'pos_score_std': float(pos_scores.std()),
        'neg_score_mean': float(neg_scores.mean()),
        'neg_score_std': float(neg_scores.std()),
        'thresholds': threshold_results,
    }


def run_experiment(datasets, remove_pcts, reps, config_dir, device, verbose=False):
    """Run the full experiment sweep."""
    all_results = []

    if device.type in ('cuda', 'mps'):
        base_config = os.path.join(config_dir, "base_gpu.yaml")
    else:
        base_config = os.path.join(config_dir, "base_cpu.yaml")
    if not os.path.exists(base_config):
        base_config = os.path.join(config_dir, "base.yaml")
    print(f"Config: {os.path.basename(base_config)}")

    for ds_name in datasets:
        override_path = os.path.join(config_dir, f"{ds_name.lower()}.yaml")
        opt = load_config(base_config, override_path)
        opt['dataset'] = ds_name

        for pct in remove_pcts:
            pct_results = []
            print(f"\n{'='*60}")
            print(f"Dataset: {ds_name} | Edge removal: {pct*100:.0f}% | Reps: {reps}")
            print(f"{'='*60}")

            for rep in range(reps):
                seed = 42 + rep
                set_seed(seed)

                print(f"\n  Rep {rep+1}/{reps} (seed={seed})")
                t0 = time.time()

                dataset, removed_edges, removed_set = prepare_data(ds_name, pct, seed=seed)
                removed_edges_device = removed_edges.to(device)

                print(f"    Edges: {dataset.data.edge_index.size(1)} kept, {len(removed_set)} removed")

                model, data, train_metrics = train_model(opt, dataset, device, verbose=verbose)
                print(f"    Training: val={train_metrics['val_acc']:.4f} test={train_metrics['test_acc']:.4f} "
                      f"(epoch {train_metrics['best_epoch']})")

                embeddings = get_embeddings(model, data)
                recon_metrics = evaluate_edge_reconstruction(
                    embeddings, data, removed_edges_device, removed_set
                )

                elapsed = time.time() - t0
                print(f"    AUC-ROC: {recon_metrics['auc_roc']:.4f} | "
                      f"Avg Precision: {recon_metrics['avg_precision']:.4f} | "
                      f"Time: {elapsed:.1f}s")

                q90 = recon_metrics['thresholds']['q90']
                print(f"    @q90: precision={q90['precision']:.4f} recall={q90['recall']:.4f} "
                      f"f1={q90['f1']:.4f} ({q90['true_positives']}/{recon_metrics['num_removed']} recovered)")

                result = {
                    'dataset': ds_name,
                    'remove_pct': pct,
                    'rep': rep,
                    'seed': seed,
                    'time_seconds': elapsed,
                    **train_metrics,
                    **recon_metrics,
                }
                pct_results.append(result)
                all_results.append(result)

            # Summary for this dataset + percentage
            aucs = [r['auc_roc'] for r in pct_results]
            aps = [r['avg_precision'] for r in pct_results]
            print(f"\n  Summary [{ds_name} @ {pct*100:.0f}% removal]:")
            print(f"    AUC-ROC:  {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
            print(f"    Avg Prec: {np.mean(aps):.4f} +/- {np.std(aps):.4f}")

    return all_results


def save_results(results, output_dir="results"):
    """Save results as JSON with a timestamp."""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"experiment_{timestamp}.json")
    with open(path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {path}")
    return path


def print_summary_table(results):
    """Print a compact summary table across all conditions."""
    from itertools import groupby

    print(f"\n{'='*80}")
    print("EXPERIMENT SUMMARY")
    print(f"{'='*80}")
    print(f"{'Dataset':<12} {'Remove%':<10} {'Reps':<6} {'AUC-ROC':>12} {'Avg Prec':>12} "
          f"{'Val Acc':>12} {'Test Acc':>12}")
    print(f"{'-'*80}")

    key_fn = lambda r: (r['dataset'], r['remove_pct'])
    sorted_results = sorted(results, key=key_fn)

    for (ds, pct), group in groupby(sorted_results, key=key_fn):
        group = list(group)
        n = len(group)
        auc_m, auc_s = np.mean([r['auc_roc'] for r in group]), np.std([r['auc_roc'] for r in group])
        ap_m, ap_s = np.mean([r['avg_precision'] for r in group]), np.std([r['avg_precision'] for r in group])
        val_m = np.mean([r['val_acc'] for r in group])
        test_m = np.mean([r['test_acc'] for r in group])

        print(f"{ds:<12} {pct*100:>5.0f}%     {n:<6} "
              f"{auc_m:>6.4f}+/-{auc_s:.4f} {ap_m:>6.4f}+/-{ap_s:.4f} "
              f"{val_m:>10.4f}   {test_m:>10.4f}")

    print(f"{'='*80}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Edge Reconstruction Experiment")
    parser.add_argument('--datasets', nargs='+', default=['Cora', 'Citeseer', 'Pubmed'],
                        help='Datasets to evaluate')
    parser.add_argument('--remove_pcts', nargs='+', type=float,
                        default=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
                        help='Edge removal percentages to sweep')
    parser.add_argument('--reps', type=int, default=5,
                        help='Number of repetitions per condition')
    parser.add_argument('--config_dir', type=str, default='configs',
                        help='Path to config directory')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Where to save results')
    parser.add_argument('--verbose', action='store_true',
                        help='Print per-epoch training logs')
    parser.add_argument('--seed_base', type=int, default=42,
                        help='Base seed for reproducibility')
    parser.add_argument('--device', type=str, default=None,
                        help='Force device: cpu, cuda, or mps')
    args = parser.parse_args()

    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")
    print(f"Datasets: {args.datasets}")
    print(f"Removal percentages: {[f'{p*100:.0f}%' for p in args.remove_pcts]}")
    print(f"Repetitions: {args.reps}")

    results = run_experiment(
        datasets=args.datasets,
        remove_pcts=args.remove_pcts,
        reps=args.reps,
        config_dir=args.config_dir,
        device=device,
        verbose=args.verbose,
    )

    print_summary_table(results)
    save_results(results, args.output_dir)
