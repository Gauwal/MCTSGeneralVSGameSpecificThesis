import os
import json
import glob
import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def get_best_model_info(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

def _pick_latest(candidates, keywords):
    """Return the most recently modified path from candidates that contains any keyword."""
    lower_keywords = [k.lower() for k in keywords]
    filtered = [p for p in candidates if any(k in p.lower() for k in lower_keywords)]
    if not filtered:
        return None
    return max(filtered, key=os.path.getmtime)


def main():
    out_dir = os.path.join('src', 'python_script', 'outputs', 'comparison_all_datasets')
    os.makedirs(out_dir, exist_ok=True)

    # Find all candidate best-model info JSON files in the workspace
    candidates = glob.glob('**/best_model_info*.json', recursive=True)

    datasets = {}
    # Pick the most recent 1F Timevar run
    datasets['1F Timevar'] = _pick_latest(candidates, ['1f_timevar']) or 'src/python_script/outputs/1f_timevar_2026_03_24/best_model_info_all.json'
    # Pick the most recent Combo Timevar run
    datasets['Combo Timevar'] = _pick_latest(candidates, ['combo_timevar']) or 'src/python_script/outputs/combo_timevar_2026_03_24/best_model_info_all.json'
    # Pick the most recent Ludii run (either named ludii or ludii_raw)
    datasets['Ludii Raw'] = _pick_latest(candidates, ['ludii', 'ludii_raw']) or 'output/ludii_raw_dataset/best_model_info_ludii.json'

    # Report which files we picked
    print('Selected model-info files:')
    for k, v in datasets.items():
        print(f'  - {k}: {v}')

    models_data = {}
    for name, path in datasets.items():
        data = get_best_model_info(path)
        if data:
            models_data[name] = data

    if not models_data:
        print("No model info files found.")
        return

    # Extract MSE and R2 for the best models 
    labels = list(models_data.keys())
    best_mses = [models_data[l]['best_mse'] for l in labels]
    
    # We can also compare all models if we want, but let's compare the Best MSEs first
    
    fig, ax1 = plt.subplots(figsize=(8, 6))
    
    x = np.arange(len(labels))
    width = 0.4
    
    rects1 = ax1.bar(x, best_mses, width, color='crimson')
    ax1.set_ylabel('Best Model Mean Squared Error')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title('Comparison of Best Single-Target Predictor MSE across Datasets')
    
    # Optional: Attach values on bars
    for rect in rects1:
        height = rect.get_height()
        ax1.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom')

    plt.tight_layout()
    plot_path = os.path.join(out_dir, 'dataset_predictor_mse_comparison.png')
    plt.savefig(plot_path, dpi=150)
    plt.close()
    
    print(f"Saved dataset comparison plot to: {plot_path}")

    # --- Compare the standard models across all selected datasets ---
    # Include only models that appear in every selected dataset to avoid misleading zeros.
    model_sets = [set(models_data[l]['all_models'].keys()) for l in labels]
    if model_sets:
        common_models = set.intersection(*model_sets)
    else:
        common_models = set()
    all_model_names = sorted(list(common_models))

    if not all_model_names:
        print("No common model names found across datasets; skipping thorough comparison.")
    else:
        fig, ax = plt.subplots(figsize=(12, 6))
        width = 0.8 / max(len(labels), 1)
        x = np.arange(len(all_model_names))
        colors = ['skyblue', 'orange', 'mediumseagreen', 'purple', 'green']

        for i, label in enumerate(labels):
            mses = [models_data[label]['all_models'][m_name]['mse'] for m_name in all_model_names]
            offsets = x + (i - (len(labels)-1)/2.0) * width
            ax.bar(offsets, mses, width, label=label, color=colors[i % len(colors)])

        ax.set_ylabel('Score MSE')
        ax.set_title('Cross-Dataset Predictor Model Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(all_model_names, rotation=45, ha='right')
        ax.legend(title="Dataset")

        plt.tight_layout()
        plot_path2 = os.path.join(out_dir, 'all_models_cross_dataset_comparison.png')
        plt.savefig(plot_path2, dpi=150)
        plt.close()
        print(f"Saved thorough comparison plot to: {plot_path2}")

if __name__ == "__main__":
    main()
