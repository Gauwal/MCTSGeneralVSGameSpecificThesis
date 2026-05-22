"""
Trains and tunes regression models on the Ludii GGP dataset predicting MCTS variants score.

This uses the same model setups, hyperparameters, and scoring logic as `train_winrate.py`
but targets the newly structured `output/ludii_raw_dataset/`.
"""

import os
import json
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

HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(HERE, "output", "ludii_raw_dataset")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def build_ludii_dataset_chunked(chunk_size=50):
    """
    Reads raw Alpha_rank data, splits each game/variant trials into chunks of 50,
    and calculates score, winrate, and drawrate for each chunk to mimic independent SLURM jobs.
    """
    records = []
    game_path = "Best_Agent_Identification_GGP/datasets/ludii_raw/"
    game_names = sorted(os.listdir(game_path))
    
    for game in game_names:
        game_folder = os.path.join(game_path, game)
        if not os.path.isdir(game_folder):
            continue
        agent_names = sorted(os.listdir(game_folder))
        
        for agent in agent_names:
            csv_path = os.path.join(game_folder, agent, "alpha_rank_data.csv")
            if not os.path.exists(csv_path): 
                continue
                
            csv_input = pd.read_csv(csv_path, sep=',', header=0)
            if 'score' not in csv_input.columns:
                continue
                
            scores = csv_input['score'].to_numpy()
            
            # Shuffle so chunks are random
            np.random.seed(42)
            np.random.shuffle(scores)
            
            agent_new = agent.split("UCT")[0]
            
            for i in range(0, len(scores), chunk_size):
                chunk = scores[i:i+chunk_size]
                if len(chunk) == 0: 
                    continue
                
                # In alpha_rank_data: 1.0 = win, 0.5 = draw, 0.0 = loss
                wins = np.sum(chunk == 1.0)
                draws = np.sum(chunk == 0.5)
                
                winrate = wins / len(chunk)
                drawrate = draws / len(chunk)
                score = np.mean(chunk)
                
                records.append({
                    'game_raw': game,
                    'variant_raw': agent_new,
                    'score': score,
                    'winrate': winrate,
                    'drawrate': drawrate
                })
            
    df_results = pd.DataFrame(records)
    
    # Load game properties and join
    df_props = pd.read_csv("game_properties.csv")
    
    def clean_name(n):
        return str(n).replace(" ", "_").replace("'", "").replace(".", "")
        
    df_props['game_clean'] = df_props['game'].apply(clean_name)
    df_results['game_clean'] = df_results['game_raw'].apply(clean_name)
    
    matched = pd.merge(df_props, df_results, on='game_clean', how='inner')
    
    # If inner merge has few lines, use substring matching
    if len(matched) < len(df_results) * 0.1:
        df_props['game_match'] = df_props['game'].str.replace(" ", "_")
        matches = []
        for g in df_results['game_raw'].values:
            best_match = None
            for p in df_props['game_match'].values:
                if g.startswith(p):
                    best_match = p
                    break
            matches.append(best_match)
        df_results['game_match'] = matches
        df_results = df_results.dropna(subset=['game_match'])
        matched = pd.merge(df_props, df_results, on='game_match')

    # Reconstruct the variant components
    matched['variant_select'] = matched['variant_raw']
    matched['variant_simulation'] = 'None'
    matched['variant_backprop'] = 'None'
    matched['variant_finalmove'] = 'None'
    
    return matched

# ---------------------------------------------------------------------------
# Mirroring train_winrate.py Matrix builder
# ---------------------------------------------------------------------------

def build_feature_matrix(df):
    rows = df.dropna(subset=['score']).copy()
    game_cols = sorted(c for c in rows.columns if c.startswith('game_'))
    
    # Exclude string helper cols
    game_cols = [c for c in game_cols if c not in ('game_clean', 'game_match', 'game_raw')]
    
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
    return X, targets, feature_names, variant_catalogue


# ---------------------------------------------------------------------------
# Mirroring Model Grids
# ---------------------------------------------------------------------------

def _get_model_configs():
    _impute_scale = [
        ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
        ('scaler', StandardScaler()),
    ]
    return {
        'KernelRidge': {
            'pipeline': Pipeline(_impute_scale + [('model', KernelRidge())]),
            'param_grid': [
                {'model__kernel': ['rbf'], 'model__alpha': [0.1, 1.0, 10.0], 'model__gamma': [0.01, 0.1, 1.0]},
                {'model__kernel': ['poly'], 'model__alpha': [0.1, 1.0, 10.0], 'model__degree': [2, 3]}
            ],
            'multi_output': False
        },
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

def _plot_comparison(results, label):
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
    plt.savefig(os.path.join(OUTPUT_DIR, f'plot_comparison_{label}.png'), dpi=150)
    plt.close()


def train_all_models():
    print("Building raw dataset sequentially chunked (50 per row)...")
    df = build_ludii_dataset_chunked(chunk_size=50)
    print(f"Dataset ready. Size: {df.shape[0]} rows.")

    X, targets, feature_names, variant_catalogue = build_feature_matrix(df)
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
    
    _plot_comparison(results, 'ludii')
    
    info_dict = {
        'best_model_name': best_model_name,
        'best_mse': best_mse,
        'multi_output': configs[best_model_name]['multi_output'],
        'all_models': results
    }
    
    with open(os.path.join(OUTPUT_DIR, 'best_model_info_ludii.json'), 'w') as f:
        json.dump(info_dict, f, indent=2)
        
    joblib.dump(best_pipeline, os.path.join(OUTPUT_DIR, 'best_model_ludii.joblib'))

if __name__ == '__main__':
    train_all_models()
