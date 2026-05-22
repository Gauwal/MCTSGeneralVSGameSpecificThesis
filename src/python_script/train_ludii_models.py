"""
Trains and tunes regression models on the Ludii GGP dataset predicting MCTS variants score.

Usage: python train_ludii_models.py <path_to_csv>
"""

import os
import sys
import json
import datetime
import numpy as np
import pandas as pd
import joblib
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Mirroring train_winrate.py Matrix builder
# ---------------------------------------------------------------------------

def build_feature_matrix(df):
    rows = df.dropna(subset=['score']).copy()
    game_cols = sorted(c for c in rows.columns if c.startswith('game_'))

    # Exclude string helper cols
    game_cols = [c for c in game_cols if c not in ('game_clean', 'game_match', 'game_raw', 'game')]
    
    X_game = rows[game_cols].astype(float).values
    
    token_names = []
    token_mats = []
    variant_catalogue = {}
    
    VARIANT_COMP_COLS = ['variant_select', 'variant_simulation', 'variant_backprop', 'variant_finalmove']
    
    for comp in VARIANT_COMP_COLS:
        vals = rows[comp].fillna('').astype(str)
        unique = sorted(v for v in vals.unique() if v)
        variant_catalogue[comp] = unique
        for u in unique:
            token_names.append(f'{comp}={u}')
        mat = np.zeros((len(rows), len(unique)), dtype=float)
        for i, v in enumerate(vals):
            if v in unique:
                mat[i, unique.index(v)] = 1.0
        token_mats.append(mat)
    
    X_tokens = np.hstack(token_mats)
    X = np.hstack([X_game, X_tokens])
    
    targets = {
        'score': rows['score'].values.astype(float),
        'winrate': rows['winrate'].values.astype(float),
        'drawrate': rows['drawrate'].values.astype(float)
    }
    feature_names = game_cols + token_names
    return X, targets, feature_names, variant_catalogue, rows


# ---------------------------------------------------------------------------
# Mirroring Model Grids
# ---------------------------------------------------------------------------

def _get_model_configs():
    _impute_scale = [
        ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
        ('scaler', StandardScaler()),
    ]
    return {
        'Ridge': {
            'pipeline': Pipeline(_impute_scale + [('model', Ridge())]),
            'param_grid': {'model__alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]},
            'multi_output': False
        },
        'RandomForest': {
            'pipeline': Pipeline(_impute_scale + [('model', RandomForestRegressor(random_state=42))]),
            'param_grid': {
                'model__n_estimators': [100, 200],
                'model__max_depth': [10, 20, None],
                'model__min_samples_leaf': [1, 5],
                'model__max_features': [1.0, 0.5, 'sqrt']
            },
            'multi_output': False
        },
        'HistGradientBoosting': {
            'pipeline': Pipeline([
                ('scaler', StandardScaler(with_mean=False)),
                ('model', HistGradientBoostingRegressor(random_state=42))
            ]),
            'param_grid': {
                'model__learning_rate': [0.05, 0.1],
                'model__max_iter': [100, 200],
                'model__max_depth': [3, 5, None],
                'model__l2_regularization': [0.0, 1.0]
            },
            'multi_output': False
        },
        'Ridge_MO': {
            'pipeline': Pipeline(_impute_scale + [('model', Ridge())]),
            'param_grid': {'model__alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]},
            'multi_output': True
        },
        'RandomForest_MO': {
            'pipeline': Pipeline(_impute_scale + [('model', RandomForestRegressor(random_state=42))]),
            'param_grid': {
                'model__n_estimators': [100, 200],
                'model__max_depth': [10, 20, None],
                'model__min_samples_leaf': [1, 5],
                'model__max_features': [1.0, 0.5, 'sqrt']
            },
            'multi_output': True
        },
        'HistGradientBoosting_MO': {
            'pipeline': Pipeline([
                ('scaler', StandardScaler(with_mean=False)),
                ('model', MultiOutputRegressor(HistGradientBoostingRegressor(random_state=42)))
            ]),
            'param_grid': {
                'model__estimator__learning_rate': [0.05, 0.1],
                'model__estimator__max_iter': [100, 200],
                'model__estimator__max_depth': [3, 5, None],
                'model__estimator__l2_regularization': [0.0, 1.0]
            },
            'multi_output': True
        }
    }


def _plot_scatter(y_true, y_pred, model_name, out_path):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.3, edgecolor='k')
    plt.plot([0, 1], [0, 1], 'r--')
    plt.title(f"[{model_name}] True vs Predicted Score")
    plt.xlabel("True Score")
    plt.ylabel("Predicted Score")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

def _plot_comparison(results, label, out_dir):
    models = []
    mse_scores = []
    r2_scores = []
    for model_name, res in results.items():
        models.append(model_name)
        mse_scores.append(res['mse'])
        r2_scores.append(res['r2'])

    idx = np.argsort(mse_scores)
    models = [models[i] for i in idx]
    mse_scores = [mse_scores[i] for i in idx]
    r2_scores = [r2_scores[i] for i in idx]

    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(models))
    width = 0.35

    rects1 = ax1.bar(x - width/2, mse_scores, width, label='Score MSE', color='crimson')
    ax1.set_ylabel('Mean Squared Error (Lower is better)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha='right')

    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width/2, r2_scores, width, label='Score $R^2$', color='steelblue')
    ax2.set_ylabel('$R^2$ (Higher is better)')
    ax2.set_ylim(-1.0, 1.0)

    # Legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper center')

    plt.title(f'Model Comparison [{label}]')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f'plot_comparison_{label}.png'), dpi=150)
    plt.close()


def _compute_naive_baselines(rows, idx_train, idx_test, y_train, y_test):
    """Compute simple baselines on the exact same split as trained models."""
    rows_train = rows.iloc[idx_train].reset_index(drop=True)
    rows_test = rows.iloc[idx_test].reset_index(drop=True)

    global_mean = float(np.mean(y_train))
    pred_global = np.full(len(y_test), global_mean, dtype=float)

    baselines = {
        'GlobalMean': {
            'mse': float(mean_squared_error(y_test, pred_global)),
            'mae': float(mean_absolute_error(y_test, pred_global)),
            'r2': float(r2_score(y_test, pred_global)),
        }
    }

    # Variant mean baseline
    variant_train = rows_train['variant_select'].fillna('').astype(str)
    variant_test = rows_test['variant_select'].fillna('').astype(str)
    variant_means = pd.DataFrame({'k': variant_train.values, 'y': y_train}).groupby('k')['y'].mean().to_dict()
    pred_variant = np.array([variant_means.get(k, global_mean) for k in variant_test.values], dtype=float)
    baselines['VariantMean'] = {
        'mse': float(mean_squared_error(y_test, pred_variant)),
        'mae': float(mean_absolute_error(y_test, pred_variant)),
        'r2': float(r2_score(y_test, pred_variant)),
    }

    # Game+variant mean baseline (when a game identifier exists)
    game_col = None
    for candidate in ['game_raw', 'game', 'game_clean']:
        if candidate in rows.columns:
            game_col = candidate
            break

    if game_col is not None:
        gv_train = rows_train[game_col].fillna('').astype(str) + '||' + variant_train
        gv_test = rows_test[game_col].fillna('').astype(str) + '||' + variant_test
        gv_means = pd.DataFrame({'k': gv_train.values, 'y': y_train}).groupby('k')['y'].mean().to_dict()
        pred_gv = np.array([gv_means.get(k, global_mean) for k in gv_test.values], dtype=float)
        baselines['GameVariantMean'] = {
            'mse': float(mean_squared_error(y_test, pred_gv)),
            'mae': float(mean_absolute_error(y_test, pred_gv)),
            'r2': float(r2_score(y_test, pred_gv)),
        }

    return baselines


def _plot_baseline_vs_best_model(baselines, best_model_name, best_model_result, out_dir):
    names = list(baselines.keys()) + [best_model_name]
    mses = [baselines[n]['mse'] for n in baselines.keys()] + [best_model_result['mse']]

    idx = np.argsort(mses)
    names = [names[i] for i in idx]
    mses = [mses[i] for i in idx]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, mses, color=['#999999'] * (len(names) - 1) + ['#2a9d8f'])
    plt.ylabel('MSE (lower is better)')
    plt.title('Best Model vs Naive Baselines')
    plt.xticks(rotation=20, ha='right')

    for bar in bars:
        h = bar.get_height()
        plt.annotate(
            f'{h:.4f}',
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords='offset points',
            ha='center',
            va='bottom',
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'plot_baseline_vs_best_model_ludii.png'), dpi=150)
    plt.close()


def train_all_models(csv_path):
    dataset_name = os.path.basename(os.path.dirname(csv_path)) 
    if not dataset_name or dataset_name == 'outputs':
        dataset_name = "custom_dataset"
        
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", f"training_results_{dataset_name}_{timestamp}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"Reading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Dataset ready. Size: {df.shape[0]} rows.")

    X, targets, feature_names, variant_catalogue, rows = build_feature_matrix(df)
    print(f"Feature matrix: {X.shape[0]} samples x {X.shape[1]} features.")

    # Dump feature info
    with open(os.path.join(OUTPUT_DIR, 'features_ludii.json'), 'w') as f:
        json.dump(feature_names, f)
    with open(os.path.join(OUTPUT_DIR, 'variant_catalogue_ludii.json'), 'w') as f:
        json.dump(variant_catalogue, f)

    # Train/test split
    idx_train, idx_test = train_test_split(np.arange(len(X)), test_size=0.1, random_state=42)
    
    X_train, X_test = X[idx_train], X[idx_test]
    y_score_train = targets['score'][idx_train]
    y_score_test = targets['score'][idx_test]
    
    y_mo_train = np.column_stack([targets['winrate'][idx_train], targets['drawrate'][idx_train]])
    y_mo_test = np.column_stack([targets['winrate'][idx_test], targets['drawrate'][idx_test]])

    baselines = _compute_naive_baselines(rows, idx_train, idx_test, y_score_train, y_score_test)
    print("\n  Naive baselines on same split:")
    for base_name, base_metrics in baselines.items():
        print(
            f"    [{base_name}] MSE={base_metrics['mse']:.5f} "
            f" MAE={base_metrics['mae']:.5f} R²={base_metrics['r2']:.5f}"
        )

    configs = _get_model_configs()
    results = {}
    best_mse = float('inf')
    best_model_name = None
    best_pipeline = None

    for model_name, cfg in configs.items():
        print(f"\n  [{model_name}] — GridSearchCV (5-fold, {len(X_train)} train samples)...")
        multi_output = cfg['multi_output']
        y_tr = y_mo_train if multi_output else y_score_train

        grid = GridSearchCV(cfg['pipeline'], cfg['param_grid'], cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
        grid.fit(X_train, y_tr)

        best_pipe = grid.best_estimator_
        print(f"    Best params : {grid.best_params_}")

        if multi_output:
            raw_pred = best_pipe.predict(X_test)
            wr_pred = np.clip(raw_pred[:, 0], 0, 1)
            dr_pred = np.clip(raw_pred[:, 1], 0, 1)
            derived_score = np.clip(wr_pred + 0.5 * dr_pred, 0, 1)

            wr_true = y_mo_test[:, 0]
            dr_true = y_mo_test[:, 1]

            res_info = {
                'multi_output': True,
                'wr_mse': float(mean_squared_error(wr_true, wr_pred)),
                'wr_r2': float(r2_score(wr_true, wr_pred)),
                'dr_mse': float(mean_squared_error(dr_true, dr_pred)),
                'dr_r2': float(r2_score(dr_true, dr_pred)),
                'mse': float(mean_squared_error(y_score_test, derived_score)),
                'mae': float(mean_absolute_error(y_score_test, derived_score)),
                'r2': float(r2_score(y_score_test, derived_score)),
            }
            print(f"    Score    MSE={res_info['mse']:.5f}  MAE={res_info['mae']:.5f}  R²={res_info['r2']:.5f}")
            _plot_scatter(y_score_test, derived_score, model_name, os.path.join(OUTPUT_DIR, f'plot_scatter_{model_name}_ludii.png'))
            
        else:
            raw_pred = best_pipe.predict(X_test)
            score_pred = np.clip(raw_pred, 0, 1)

            res_info = {
                'multi_output': False,
                'mse': float(mean_squared_error(y_score_test, score_pred)),
                'mae': float(mean_absolute_error(y_score_test, score_pred)),
                'r2': float(r2_score(y_score_test, score_pred)),
            }
            print(f"    Score    MSE={res_info['mse']:.5f}  MAE={res_info['mae']:.5f}  R²={res_info['r2']:.5f}")
            _plot_scatter(y_score_test, score_pred, model_name, os.path.join(OUTPUT_DIR, f'plot_scatter_{model_name}_ludii.png'))

        results[model_name] = res_info

        if res_info['mse'] < best_mse:
            best_mse = res_info['mse']
            best_model_name = model_name
            best_pipeline = best_pipe

    print(f"\n  ★ Best model: {best_model_name}  (Score MSE={best_mse:.5f})")
    
    _plot_comparison(results, 'ludii', OUTPUT_DIR)
    _plot_baseline_vs_best_model(baselines, best_model_name, results[best_model_name], OUTPUT_DIR)

    best_vs_baselines = {}
    for base_name, base_metrics in baselines.items():
        base_mse = base_metrics['mse']
        if base_mse > 0:
            best_vs_baselines[base_name] = {
                'mse_reduction_pct': float(100.0 * (1.0 - best_mse / base_mse)),
                'best_mse': float(best_mse),
                'baseline_mse': float(base_mse),
            }
    
    info_dict = {
        'best_model_name': best_model_name,
        'best_mse': best_mse,
        'multi_output': configs[best_model_name]['multi_output'],
        'all_models': results,
        'naive_baselines': baselines,
        'best_model_vs_baselines': best_vs_baselines,
    }
    
    with open(os.path.join(OUTPUT_DIR, 'best_model_info_ludii.json'), 'w') as f:
        json.dump(info_dict, f, indent=2)
        
    joblib.dump(best_pipeline, os.path.join(OUTPUT_DIR, 'best_model_ludii.joblib'))
    print(f"\nTraining outputs stored in: {OUTPUT_DIR}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python train_ludii_models.py <path_to_csv>")
        sys.exit(1)
        
    csv_input_path = sys.argv[1]
    if not os.path.exists(csv_input_path):
        print(f"File not found: {csv_input_path}")
        sys.exit(1)
        
    train_all_models(csv_input_path)
