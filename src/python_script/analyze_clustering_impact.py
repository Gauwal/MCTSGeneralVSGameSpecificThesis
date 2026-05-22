import json
import argparse
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def create_bar_chart(labels, baseline_vals, cluster_vals, title, ylabel, out_path, higher_is_better=True):
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    rects1 = ax.bar(x - width/2, baseline_vals, width, label='No Clustering (Baseline)', color='steelblue')
    rects2 = ax.bar(x + width/2, cluster_vals, width, label='With Clustering', color='darkorange')

    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    
    # Add gridlines
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Attach value labels
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            
            # Formatting logic to make text fit safely above/below 0
            if height >= 0:
                ypos = height + (max(max(baseline_vals), max(cluster_vals)) * 0.01)
                va = 'bottom'
            else:
                ypos = height - (max(max(baseline_vals), max(cluster_vals)) * 0.01)
                va = 'top'
                
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, ypos),
                        xytext=(0, 0),  
                        textcoords="offset points",
                        ha='center', va=va, fontsize=9)

    autolabel(rects1)
    autolabel(rects2)

    fig.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Analyze and plot the impact of game clustering on model performance.')
    parser.add_argument('--baseline', required=True, help='Path to baseline best_model_info_all.json')
    parser.add_argument('--clustered', required=True, help='Path to clustered best_model_info_all.json')
    parser.add_argument('--out-dir', default='outputs/clustering_impact_report', help='Folder to save analysis plots')
    
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading Baseline  : {args.baseline}")
    print(f"Loading Clustered : {args.clustered}")
    
    baseline_data = load_json(args.baseline)['all_models']
    cluster_data = load_json(args.clustered)['all_models']

    models = sorted(list(baseline_data.keys()))
    
    # We want to extract specifically the models that exist in both sets
    valid_models = [m for m in models if m in cluster_data]
    
    print(f"Comparing models: {valid_models}")
    
    mse_base, mse_clus = [], []
    r2_base, r2_clus = [], []
    
    draw_r2_base, draw_r2_clus = [], []
    win_r2_base, win_r2_clus = [], []
    mo_models = []

    for m in valid_models:
        # Global metrics
        mse_base.append(baseline_data[m]['mse'])
        mse_clus.append(cluster_data[m]['mse'])
        
        r2_base.append(baseline_data[m]['r2'])
        r2_clus.append(cluster_data[m]['r2'])
        
        # Multi-output specific metrics
        if baseline_data[m].get('multi_output') and cluster_data[m].get('multi_output'):
            mo_models.append(m)
            draw_r2_base.append(baseline_data[m].get('r2_drawrate', 0))
            draw_r2_clus.append(cluster_data[m].get('r2_drawrate', 0))
            win_r2_base.append(baseline_data[m].get('r2_winrate', 0))
            win_r2_clus.append(cluster_data[m].get('r2_winrate', 0))

    # Plot 1: Overall Score MSE
    create_bar_chart(
        valid_models, mse_base, mse_clus, 
        'Overall Score MSE (Lower is Better)', 'MSE', 
        os.path.join(args.out_dir, 'overall_score_mse_comparison.png'),
        higher_is_better=False
    )
    
    # Plot 2: Overall Score R2
    create_bar_chart(
        valid_models, r2_base, r2_clus, 
        'Overall Score R² (Higher is Better)', 'R² Score', 
        os.path.join(args.out_dir, 'overall_score_r2_comparison.png'),
        higher_is_better=True
    )
    
    if len(mo_models) > 0:
        # Plot 3: Drawrate R2
        create_bar_chart(
            mo_models, draw_r2_base, draw_r2_clus, 
            'Drawrate R² Impact (Multi-Output Models)', 'Drawrate R²', 
            os.path.join(args.out_dir, 'drawrate_r2_comparison.png'),
            higher_is_better=True
        )
        
        # Plot 4: Winrate R2
        create_bar_chart(
            mo_models, win_r2_base, win_r2_clus, 
            'Winrate R² Impact (Multi-Output Models)', 'Winrate R²', 
            os.path.join(args.out_dir, 'winrate_r2_comparison.png'),
            higher_is_better=True
        )

    print(f"\nAnalysis complete! Figures have been safely generated in: {os.path.abspath(args.out_dir)}")
    
    # Compute quick statistical summaries on the terminal 
    print("\n--- Summary ---")
    avg_r2_shift = np.mean(r2_clus) - np.mean(r2_base)
    print(f"Average Global R² Shift : {avg_r2_shift:+.4f}")
    if draw_r2_clus:
        avg_draw_shift = np.mean(draw_r2_clus) - np.mean(draw_r2_base)
        print(f"Average Draw R² Shift   : {avg_draw_shift:+.4f}")
    
if __name__ == "__main__":
    main()