#!/usr/bin/env python3
"""
Comprehensive Aggregation of All SLURM Sweep Results

Loads all JSON results from multiple seed runs across different methods and weights,
produces aggregated statistics, and generates publication-quality plots.

Usage:
    python aggregate_all_results.py --base-dir .
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def load_all_results(base_dir):
    """Load all sweep JSON files from all results_* directories."""
    base_dir = Path(base_dir)
    results_dirs = sorted(base_dir.glob('results_*'))
    
    if not results_dirs:
        raise FileNotFoundError(f'No results_* directories found in {base_dir}')
    
    print(f'Found {len(results_dirs)} result directories')
    
    # Organize results by method
    results_by_method = defaultdict(list)
    
    for results_dir in results_dirs:
        print(f'\nProcessing: {results_dir.name}')
        json_files = sorted(results_dir.glob('*.json'))
        
        for json_file in json_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                    method = data['meta']['method']
                    seed = data['meta']['seed']
                    results_by_method[method].append(data)
                    print(f'  {json_file.name}: {method} (seed={seed})')
            except Exception as e:
                print(f'  ERROR loading {json_file.name}: {e}')
    
    return results_by_method


def aggregate_curves(results_by_method):
    """
    Aggregate curves across seeds for each method.
    
    Returns:
        {
            'baseline': {'mean': [...], 'std': [...], 'curves': [...]},
            'warm_5': {'mean': [...], 'std': [...], 'curves': [...]},
            ...
        }
    """
    aggregated = {}
    
    for method in sorted(results_by_method.keys()):
        results = results_by_method[method]
        print(f'\nAggregating {method} ({len(results)} seeds)...')
        
        # Extract curves
        regret_curves = []
        ape_curves = []
        
        for result in results:
            if 'baseline' in result:
                regret_curves.append(result['baseline']['regret'])
                ape_curves.append(result['baseline']['ape'])
            elif 'warm' in result:
                # Find the warm weight (should be only one)
                for weight, data in result['warm'].items():
                    regret_curves.append(data['regret'])
                    ape_curves.append(data['ape'])
        
        # Pad to same length
        max_len_regret = max(len(c) for c in regret_curves)
        max_len_ape = max(len(c) for c in ape_curves)
        
        padded_regret = []
        padded_ape = []
        
        for regret, ape in zip(regret_curves, ape_curves):
            if len(regret) < max_len_regret:
                regret = list(regret) + [regret[-1]] * (max_len_regret - len(regret))
            padded_regret.append(list(regret))
            
            if len(ape) < max_len_ape:
                ape = list(ape) + [ape[-1]] * (max_len_ape - len(ape))
            padded_ape.append(list(ape))
        
        # Compute statistics
        mean_regret = np.mean(padded_regret, axis=0).tolist()
        std_regret = np.std(padded_regret, axis=0).tolist()
        
        mean_ape = np.mean(padded_ape, axis=0).tolist()
        std_ape = np.std(padded_ape, axis=0).tolist()
        
        aggregated[method] = {
            'regret': {
                'mean': mean_regret,
                'std': std_regret,
                'curves': padded_regret,
                'num_seeds': len(regret_curves)
            },
            'ape': {
                'mean': mean_ape,
                'std': std_ape,
                'curves': padded_ape,
                'num_seeds': len(ape_curves)
            }
        }
    
    return aggregated


def get_method_label(method):
    """Convert method name to display label."""
    if method == 'baseline':
        return 'Baseline'
    elif method.startswith('warm:'):
        weight = method.split(':')[1]
        return f'Warm w={weight}'
    else:
        return method


def get_weight_value(method):
    """Extract numeric weight from method name for sorting."""
    if method == 'baseline':
        return -1  # Baseline sorts first
    elif method.startswith('warm:'):
        return int(method.split(':')[1])
    else:
        return 999


def plot_comparison(aggregated, metric, batch_size, output_path):
    """Plot all methods together with error bands."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Color scheme: baseline black, warm-start colors
    colors = {}
    colors['baseline'] = 'black'
    color_palette = plt.cm.tab10(np.linspace(0, 1, len(methods) - 1))
    for idx, method in enumerate([m for m in methods if m != 'baseline']):
        colors[method] = color_palette[idx]
    
    # Baseline first
    if 'baseline' in methods:
        data = aggregated['baseline'][metric]
        x = [(i + 1) * batch_size for i in range(len(data['mean']))]
        ax.plot(x, data['mean'], label='Baseline', color=colors['baseline'], 
               linestyle='--', linewidth=2.5, zorder=10)
        ax.fill_between(x,
                        np.array(data['mean']) - np.array(data['std']),
                        np.array(data['mean']) + np.array(data['std']),
                        color='gray', alpha=0.15)
    
    # Warm-start methods
    for method in sorted([m for m in methods if m != 'baseline'], key=get_weight_value):
        data = aggregated[method][metric]
        x = [(i + 1) * batch_size for i in range(len(data['mean']))]
        label = get_method_label(method)
        ax.plot(x, data['mean'], label=label, color=colors[method], linewidth=2.2)
        ax.fill_between(x,
                        np.array(data['mean']) - np.array(data['std']),
                        np.array(data['mean']) + np.array(data['std']),
                        color=colors[method], alpha=0.12)
    
    ax.set_xlabel('Number of Method Evaluations', fontsize=13)
    metric_label = 'Simple Regret' if metric == 'regret' else 'Avg. APE'
    ax.set_ylabel(metric_label, fontsize=13)
    title = f'Warm-Start RCP Aggregated Results - {metric_label}'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle=':')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_individual_subplots(aggregated, metric, batch_size, output_dir):
    """Create individual subplots for each method."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    n_methods = len(methods)
    
    # Arrange in 2x3 or similar grid
    n_cols = 3
    n_rows = (n_methods + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 5 * n_rows))
    if n_methods == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, method in enumerate(methods):
        ax = axes[idx]
        data = aggregated[method][metric]
        x = [(i + 1) * batch_size for i in range(len(data['mean']))]
        
        label = get_method_label(method)
        ax.plot(x, data['mean'], label=label, color='steelblue', linewidth=2.5)
        ax.fill_between(x,
                        np.array(data['mean']) - np.array(data['std']),
                        np.array(data['mean']) + np.array(data['std']),
                        color='steelblue', alpha=0.25)
        
        # Add individual seed curves faintly
        for curve in data['curves']:
            ax.plot(x, curve, color='gray', alpha=0.1, linewidth=0.8)
        
        metric_label = 'Simple Regret' if metric == 'regret' else 'Avg. APE'
        ax.set_title(label, fontsize=12, fontweight='bold')
        ax.set_xlabel('Evaluations', fontsize=10)
        ax.set_ylabel(metric_label, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle=':')
        ax.legend(loc='best', fontsize=10)
    
    # Hide unused subplots
    for idx in range(n_methods, len(axes)):
        axes[idx].set_visible(False)
    
    plt.suptitle(f'Individual Method Curves - {metric.upper()}', 
                fontsize=15, fontweight='bold', y=1.00)
    plt.tight_layout()
    output_path = output_dir / f'individual_methods_{metric}.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_final_values_comparison(aggregated, output_dir):
    """Bar plot comparing final regret and APE values."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    
    regret_means = []
    regret_stds = []
    ape_means = []
    ape_stds = []
    labels = []
    
    for method in methods:
        regret_means.append(aggregated[method]['regret']['mean'][-1])
        regret_stds.append(aggregated[method]['regret']['std'][-1])
        ape_means.append(aggregated[method]['ape']['mean'][-1])
        ape_stds.append(aggregated[method]['ape']['std'][-1])
        labels.append(get_method_label(method))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(labels))
    width = 0.7
    
    # Regret
    ax1.bar(x, regret_means, width, yerr=regret_stds, capsize=5, 
           color='steelblue', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Final Simple Regret', fontsize=12)
    ax1.set_title('Final Regret Comparison', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y', linestyle=':')
    
    # APE
    ax2.bar(x, ape_means, width, yerr=ape_stds, capsize=5,
           color='coral', alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Final Avg. APE', fontsize=12)
    ax2.set_title('Final APE Comparison', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y', linestyle=':')
    
    plt.tight_layout()
    output_path = output_dir / 'final_values_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_improvement_curves(aggregated, batch_size, output_dir):
    """Plot improvement vs baseline."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    baseline_regret = np.array(aggregated['baseline']['regret']['mean'])
    baseline_len = len(baseline_regret)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    for method in sorted([m for m in methods if m != 'baseline'], key=get_weight_value):
        warm_regret = np.array(aggregated[method]['regret']['mean'])
        
        # Truncate to minimum length to ensure proper alignment
        min_len = min(baseline_len, len(warm_regret))
        baseline_trunc = baseline_regret[:min_len]
        warm_trunc = warm_regret[:min_len]
        
        # Calculate improvement, avoiding division by zero
        improvement = np.zeros_like(baseline_trunc)
        valid = baseline_trunc > 0
        improvement[valid] = (baseline_trunc[valid] - warm_trunc[valid]) / baseline_trunc[valid] * 100
        
        x = [(i + 1) * batch_size for i in range(len(improvement))]
        
        label = get_method_label(method)
        ax.plot(x, improvement, label=label, linewidth=2.2, marker='o', markersize=4, markevery=max(1, len(x)//10))
    
    ax.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.7, label='Baseline (0%)')
    ax.set_xlabel('Number of Method Evaluations', fontsize=12)
    ax.set_ylabel('Improvement over Baseline (%)', fontsize=12)
    ax.set_title('Regret Improvement vs Baseline (Warm-Start Methods)', fontsize=13, fontweight='bold')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, linestyle=':')
    plt.tight_layout()
    
    output_path = output_dir / 'improvement_vs_baseline.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_convergence_speed(aggregated, batch_size, output_dir):
    """Plot how quickly each method reaches different regret thresholds."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    thresholds = [0.20, 0.18, 0.16, 0.14, 0.12]  # Regret thresholds
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    x_pos = np.arange(len(methods))
    width = 0.15
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(thresholds)))
    
    for thresh_idx, threshold in enumerate(thresholds):
        convergence_steps = []
        
        for method in methods:
            regret_curve = np.array(aggregated[method]['regret']['mean'])
            # Find first step where regret <= threshold
            reached = np.where(regret_curve <= threshold)[0]
            if len(reached) > 0:
                steps = (reached[0] + 1) * batch_size
            else:
                steps = len(regret_curve) * batch_size  # Never reached
            convergence_steps.append(steps)
        
        ax.bar(x_pos + thresh_idx * width, convergence_steps, width, 
              label=f'Regret ≤ {threshold:.2f}', color=colors[thresh_idx], edgecolor='black', linewidth=0.5)
    
    ax.set_ylabel('Evaluations to Reach Threshold', fontsize=12)
    ax.set_title('Convergence Speed: Steps to Reach Regret Thresholds', fontsize=13, fontweight='bold')
    ax.set_xticks(x_pos + width * 2)
    ax.set_xticklabels([get_method_label(m) for m in methods], rotation=45, ha='right')
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y', linestyle=':')
    
    plt.tight_layout()
    output_path = output_dir / 'convergence_speed.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def plot_best_values(aggregated, output_dir):
    """Plot the best regret value achieved by each method."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    
    best_regrets = []
    best_regret_stds = []
    best_apes = []
    best_ape_stds = []
    labels = []
    
    for method in methods:
        regret_curves = aggregated[method]['regret']['curves']
        ape_curves = aggregated[method]['ape']['curves']
        
        # Best value per seed
        best_per_seed_regret = [min(curve) for curve in regret_curves]
        best_per_seed_ape = [min(curve) for curve in ape_curves]
        
        best_regrets.append(np.mean(best_per_seed_regret))
        best_regret_stds.append(np.std(best_per_seed_regret))
        best_apes.append(np.mean(best_per_seed_ape))
        best_ape_stds.append(np.std(best_per_seed_ape))
        labels.append(get_method_label(method))
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    x = np.arange(len(labels))
    width = 0.7
    
    # Best regret
    ax1.bar(x, best_regrets, width, yerr=best_regret_stds, capsize=5,
           color='darkgreen', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('Best Simple Regret (across all evaluations)', fontsize=12)
    ax1.set_title('Best Regret Achieved', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y', linestyle=':')
    
    # Best APE
    ax2.bar(x, best_apes, width, yerr=best_ape_stds, capsize=5,
           color='darkred', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Best Avg. APE (across all evaluations)', fontsize=12)
    ax2.set_title('Best APE Achieved', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=45, ha='right')
    ax2.grid(True, alpha=0.3, axis='y', linestyle=':')
    
    plt.tight_layout()
    output_path = output_dir / 'best_values_achieved.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {output_path}')


def save_summary_json(aggregated, output_path):
    """Save comprehensive JSON summary."""
    summary = {}
    
    for method in aggregated:
        summary[method] = {
            'regret': {
                'final_mean': aggregated[method]['regret']['mean'][-1],
                'final_std': aggregated[method]['regret']['std'][-1],
                'best': min(aggregated[method]['regret']['mean']),
                'num_seeds': aggregated[method]['regret']['num_seeds']
            },
            'ape': {
                'final_mean': aggregated[method]['ape']['mean'][-1],
                'final_std': aggregated[method]['ape']['std'][-1],
                'best': min(aggregated[method]['ape']['mean']),
                'num_seeds': aggregated[method]['ape']['num_seeds']
            }
        }
    
    with open(output_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f'Saved summary: {output_path}')


def print_summary_statistics(aggregated):
    """Print comprehensive summary statistics."""
    methods = sorted(aggregated.keys(), key=get_weight_value)
    
    print('\n' + '=' * 80)
    print('AGGREGATED RESULTS SUMMARY')
    print('=' * 80)
    
    # Create table
    print(f'\n{"Method":<20} {"Seeds":<8} {"Regret (Final)":<20} {"APE (Final)":<20}')
    print('-' * 80)
    
    for method in methods:
        regret_final = aggregated[method]['regret']['mean'][-1]
        regret_std = aggregated[method]['regret']['std'][-1]
        ape_final = aggregated[method]['ape']['mean'][-1]
        ape_std = aggregated[method]['ape']['std'][-1]
        num_seeds = aggregated[method]['regret']['num_seeds']
        
        label = get_method_label(method)
        regret_str = f'{regret_final:.6f} ± {regret_std:.6f}'
        ape_str = f'{ape_final:.4f} ± {ape_std:.4f}'
        
        print(f'{label:<20} {num_seeds:<8} {regret_str:<20} {ape_str:<20}')
    
    # Compute improvements
    baseline_regret = aggregated['baseline']['regret']['mean'][-1]
    baseline_ape = aggregated['baseline']['ape']['mean'][-1]
    
    print('\n' + '=' * 80)
    print('IMPROVEMENT OVER BASELINE')
    print('=' * 80)
    print(f'\n{"Method":<20} {"Regret Improvement":<20} {"APE Improvement":<20}')
    print('-' * 80)
    
    for method in sorted([m for m in methods if m != 'baseline'], key=get_weight_value):
        regret_final = aggregated[method]['regret']['mean'][-1]
        ape_final = aggregated[method]['ape']['mean'][-1]
        
        regret_imp = (baseline_regret - regret_final) / baseline_regret * 100
        ape_imp = (baseline_ape - ape_final) / baseline_ape * 100
        
        label = get_method_label(method)
        regret_str = f'{regret_imp:+.2f}%'
        ape_str = f'{ape_imp:+.2f}%'
        
        print(f'{label:<20} {regret_str:<20} {ape_str:<20}')
    
    print('\n' + '=' * 80)


def main():
    parser = argparse.ArgumentParser(description='Aggregate all SLURM sweep results')
    parser.add_argument('--base-dir', type=str, default='.',
                       help='Base directory containing results_* folders')
    parser.add_argument('--output-dir', type=str, default='aggregated_output',
                       help='Output directory for plots and summaries')
    parser.add_argument('--batch-size', type=int, default=20,
                       help='Batch size (for x-axis scaling)')
    
    args = parser.parse_args()
    
    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f'Base directory: {base_dir}')
    print(f'Output directory: {output_dir}')
    
    # Load results
    print('\n' + '=' * 80)
    print('LOADING RESULTS')
    print('=' * 80)
    results_by_method = load_all_results(base_dir)
    
    # Aggregate
    print('\n' + '=' * 80)
    print('AGGREGATING RESULTS')
    print('=' * 80)
    aggregated = aggregate_curves(results_by_method)
    
    # Generate plots
    print('\n' + '=' * 80)
    print('GENERATING PLOTS')
    print('=' * 80)
    
    plot_comparison(aggregated, 'regret', args.batch_size, output_dir / 'aggregated_regret.png')
    plot_comparison(aggregated, 'ape', args.batch_size, output_dir / 'aggregated_ape.png')
    
    plot_individual_subplots(aggregated, 'regret', args.batch_size, output_dir)
    plot_individual_subplots(aggregated, 'ape', args.batch_size, output_dir)
    
    plot_final_values_comparison(aggregated, output_dir)
    plot_improvement_curves(aggregated, args.batch_size, output_dir)
    plot_convergence_speed(aggregated, args.batch_size, output_dir)
    plot_best_values(aggregated, output_dir)
    
    # Save summary
    print('\n' + '=' * 80)
    print('SAVING SUMMARY')
    print('=' * 80)
    save_summary_json(aggregated, output_dir / 'aggregated_summary.json')
    
    # Print statistics
    print_summary_statistics(aggregated)
    
    print(f'\n✓ All results saved to: {output_dir}')


if __name__ == '__main__':
    main()
