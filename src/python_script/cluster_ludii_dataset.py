"""
Performs cluster analysis on the ludii dataset (or any prediction dataset matching the structure).

Usage: python cluster_ludii_dataset.py <path_to_csv>
"""

import os
import sys
import datetime
import numpy as np
import pandas as pd
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

def build_feature_matrix(df):
    rows = df.dropna(subset=['score']).copy()
    game_cols = sorted(c for c in rows.columns if c.startswith('game_'))
    
    # Exclude string helper cols
    game_cols = [c for c in game_cols if c not in ('game_clean', 'game_match', 'game_raw', 'game')]
    
    X_game = rows[game_cols].astype(float).values
    
    token_names = []
    token_mats = []
    
    VARIANT_COMP_COLS = ['variant_select', 'variant_simulation', 'variant_backprop', 'variant_finalmove']
    
    for comp in VARIANT_COMP_COLS:
        if comp in rows.columns:
            vals = rows[comp].fillna('').astype(str)
            unique = sorted(v for v in vals.unique() if v)
            for u in unique:
                token_names.append(f'{comp}={u}')
            mat = np.zeros((len(rows), len(unique)), dtype=float)
            for i, v in enumerate(vals):
                if v in unique:
                    mat[i, unique.index(v)] = 1.0
            token_mats.append(mat)
    
    if len(token_mats) > 0:
        X_tokens = np.hstack(token_mats)
        X = np.hstack([X_game, X_tokens])
        feature_names = game_cols + token_names
    else:
        X = X_game
        feature_names = game_cols
        
    return X, feature_names, rows

def run_cluster_analysis(csv_path):
    dataset_name = os.path.basename(os.path.dirname(csv_path)) 
    if not dataset_name or dataset_name == 'outputs':
        dataset_name = os.path.basename(csv_path).replace(".csv", "")
        
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "outputs", f"clustering_results_{dataset_name}_{timestamp}")
    os.makedirs(out_dir, exist_ok=True)
    
    print(f"Reading dataset: {csv_path}")
    df = pd.read_csv(csv_path)
    
    X, feature_names, rows = build_feature_matrix(df)
    print(f"Clustering {X.shape[0]} samples with {X.shape[1]} features...")
    
    # Preprocessing
    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value=0.0)),
        ('scaler', StandardScaler())
    ])
    
    X_scaled = pipeline.fit_transform(X)
    
    # Determine number of clusters (Using 4 as default here, could be tuned)
    n_clusters = 5
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    rows['Cluster'] = cluster_labels
    
    # PCA Plot
    print("Running PCA for visualization...")
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    rows['PCA1'] = X_pca[:, 0]
    rows['PCA2'] = X_pca[:, 1]
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x='PCA1', y='PCA2', hue='Cluster', palette='Set1', data=rows, alpha=0.5)
    plt.title(f"PCA Clusters ({dataset_name})")
    plt.savefig(os.path.join(out_dir, f'clustering_pca_{dataset_name}.png'), dpi=150)
    plt.close()

    # t-SNE Plot
    print("Running t-SNE for visualization (may take a moment)...")
    # Subsample if too large to avoid memory/time issues during TSNE
    tsne_rows = rows.sample(min(len(rows), 5000), random_state=42)
    X_tsne_scaled = X_scaled[tsne_rows.index]
    tsne_labels = tsne_rows['Cluster']
    
    tsne = TSNE(n_components=2, random_state=42, n_jobs=-1)
    X_tsne = tsne.fit_transform(X_tsne_scaled)
    
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c=tsne_labels, cmap='Set1', alpha=0.5)
    plt.legend(*scatter.legend_elements(), title="Cluster")
    plt.title(f"t-SNE Clusters Subsample ({dataset_name})")
    plt.savefig(os.path.join(out_dir, f'clustering_tsne_{dataset_name}.png'), dpi=150)
    plt.close()
    
    # Analyze clusters vs Winrate/Score
    if 'score' in rows.columns:
        plt.figure(figsize=(8, 6))
        sns.boxplot(x='Cluster', y='score', data=rows)
        plt.title(f"Cluster vs Score ({dataset_name})")
        plt.savefig(os.path.join(out_dir, f'clustering_score_distribution_{dataset_name}.png'), dpi=150)
        plt.close()

    # Save results
    output_csv = os.path.join(out_dir, 'clustered_dataset.csv')
    rows.to_csv(output_csv, index=False)
    
    print(f"Clustering complete!")
    print(f"Results saved to: {out_dir}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python cluster_ludii_dataset.py <path_to_csv>")
        sys.exit(1)
        
    csv_input_path = sys.argv[1]
    if not os.path.exists(csv_input_path):
        print(f"File not found: {csv_input_path}")
        sys.exit(1)
        
    run_cluster_analysis(csv_input_path)
