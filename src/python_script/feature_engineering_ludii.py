"""
Feature engineering for the chunked Ludii dataset.

This script is intentionally standalone so you can run it on any transformed CSV
without touching the training pipeline.

What it does:
1) Builds lexical token features from variant names (CamelCase + underscore aware).
2) Adds game-complexity ratio features from numeric game properties.
3) Adds token x complexity interaction features.
4) Saves an engineered dataset CSV + a JSON report explaining generated features.
5) Runs a quick baseline-vs-engineered benchmark with HistGradientBoostingRegressor.

Example:
    python src/python_script/feature_engineering_ludii.py \
      --input ../../data/ludii_raw_chunked/chunked_dataset.csv
"""

import argparse
import datetime as dt
import json
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

TARGET_COLS = ["score", "winrate", "drawrate"]
VARIANT_COLS = [
    "variant_select",
    "variant_simulation",
    "variant_backprop",
    "variant_finalmove",
]
TEXT_ID_COLS = [
    "game",
    "game_clean",
    "game_raw",
    "variant_raw",
    "variant_select",
    "variant_simulation",
    "variant_backprop",
    "variant_finalmove",
]


def _normalize_variant_piece(value: object) -> str:
    """Normalize variant field values and drop placeholders/NaN-like values."""
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.lower() in {"none", "nan", "null"}:
        return ""
    return text


def _slugify(value: str) -> str:
    value = (value or "dataset").strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "dataset"


def _tokenize_camel_and_underscore(text: str) -> List[str]:
    """Split strings like CeProxNeg_1 into tokens: ['ce', 'prox', 'neg', '1']."""
    if text is None:
        return []

    parts = re.split(r"[_\-\s]+", str(text))
    tokens: List[str] = []

    for part in parts:
        if not part or part.lower() in {"none", "nan", "null"}:
            continue
        # CamelCase / acronym / number splitter
        pieces = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", part)
        if pieces:
            tokens.extend(p.lower() for p in pieces if p)
        else:
            tokens.append(part.lower())

    return tokens


def _combine_variant_text(row: pd.Series) -> str:
    values = []
    for col in VARIANT_COLS:
        v = _normalize_variant_piece(row.get(col, ""))
        if v:
            values.append(v)
    return "_".join(values)


def _coerce_numeric_columns(df: pd.DataFrame, skip_cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    skip = set(skip_cols)
    for col in out.columns:
        if col in skip:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _numeric_feature_columns(df: pd.DataFrame, excluded: Iterable[str]) -> List[str]:
    excluded_set = set(excluded)
    cols = []
    for col in df.columns:
        if col in excluded_set:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def build_variant_token_features(
    df: pd.DataFrame,
    min_token_frequency: int,
    max_token_features: int,
) -> Tuple[pd.DataFrame, List[str], Dict[str, int]]:
    """Create sparse binary token columns from variant strings."""
    combined_variant = df.apply(_combine_variant_text, axis=1)
    tokens_per_row: List[List[str]] = [
        _tokenize_camel_and_underscore(v) for v in combined_variant.tolist()
    ]

    freq = Counter()
    for row_tokens in tokens_per_row:
        freq.update(set(row_tokens))

    selected_tokens = [
        token
        for token, count in sorted(freq.items(), key=lambda x: (-x[1], x[0]))
        if count >= min_token_frequency
    ][:max_token_features]

    feature_df = pd.DataFrame(index=df.index)

    for token in selected_tokens:
        col = f"tok_{token}"
        feature_df[col] = [1.0 if token in set(row_tokens) else 0.0 for row_tokens in tokens_per_row]

    # Structural variant features
    feature_df["variant_token_count"] = [float(len(toks)) for toks in tokens_per_row]
    feature_df["variant_unique_token_count"] = [float(len(set(toks))) for toks in tokens_per_row]
    feature_df["variant_name_char_len"] = [float(len(txt)) for txt in combined_variant.tolist()]
    feature_df["variant_has_digit"] = [float(any(t.isdigit() for t in toks)) for toks in tokens_per_row]
    feature_df["variant_digit_sum"] = [float(sum(int(t) for t in toks if t.isdigit())) for toks in tokens_per_row]

    for marker in ["pos", "neg", "adv", "prox", "line", "mat", "mob", "inf"]:
        feature_df[f"variant_has_{marker}"] = [
            1.0 if marker in set(toks) else 0.0 for toks in tokens_per_row
        ]

    # Family features from first token in variant_select
    first_token = []
    for value in df.get("variant_select", pd.Series([""] * len(df), index=df.index)).tolist():
        toks = _tokenize_camel_and_underscore(_normalize_variant_piece(value))
        first_token.append(toks[0] if toks else "none")

    family_dummies = pd.get_dummies(pd.Series(first_token, index=df.index), prefix="family", dtype=float)
    feature_df = pd.concat([feature_df, family_dummies], axis=1)

    return feature_df, selected_tokens, dict(freq)


def build_game_ratio_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Add human-readable ratio/interaction features from known game properties."""
    eps = 1e-9
    feat = pd.DataFrame(index=df.index)
    created: List[str] = []

    def add_ratio(name: str, a: str, b: str) -> None:
        if a in df.columns and b in df.columns:
            feat[name] = df[a] / (df[b] + eps)
            created.append(name)

    add_ratio("ratio_edges_per_vertex", "numEdges", "numVertices")
    add_ratio("ratio_vertices_per_cell", "numVertices", "numCells")
    add_ratio("ratio_playable_per_cell", "numPlayableSites", "numCells")
    add_ratio("ratio_playable_per_vertex", "numPlayableSites", "numVertices")
    add_ratio("ratio_state_log_per_playable", "stateSpaceLog", "numPlayableSites")
    add_ratio("ratio_components_per_phase", "numComponents", "numPhases")

    if "numRows" in df.columns and "numColumns" in df.columns and "numCells" in df.columns:
        board_area = (df["numRows"] * df["numColumns"]).replace(0, np.nan)
        feat["ratio_board_fill"] = (df["numCells"] / board_area).fillna(0.0)
        created.append("ratio_board_fill")

    if "avgNumOrthogonal" in df.columns and "avgNumDiagonal" in df.columns:
        feat["movement_ortho_minus_diag"] = df["avgNumOrthogonal"] - df["avgNumDiagonal"]
        created.append("movement_ortho_minus_diag")

    if "avgNumDirections" in df.columns and "numPlayers" in df.columns:
        feat["movement_per_player"] = df["avgNumDirections"] / (df["numPlayers"] + eps)
        created.append("movement_per_player")

    return feat.fillna(0.0), created


def build_token_complexity_interactions(
    df_numeric: pd.DataFrame,
    token_features: pd.DataFrame,
    selected_tokens: List[str],
    max_interaction_tokens: int,
) -> Tuple[pd.DataFrame, List[str]]:
    """Interaction terms: token_presence * game_complexity_numeric."""
    complexity_candidates = [
        "stateSpaceLog",
        "numCells",
        "numVertices",
        "numEdges",
        "numPlayableSites",
        "avgNumDirections",
    ]
    complexity_cols = [c for c in complexity_candidates if c in df_numeric.columns]

    token_cols = [f"tok_{t}" for t in selected_tokens[:max_interaction_tokens] if f"tok_{t}" in token_features.columns]

    interactions = pd.DataFrame(index=df_numeric.index)
    created = []
    for tok_col in token_cols:
        for c_col in complexity_cols:
            name = f"int_{tok_col}_x_{c_col}"
            interactions[name] = token_features[tok_col] * df_numeric[c_col].fillna(0.0)
            created.append(name)

    return interactions, created


def evaluate_baseline_vs_engineered(
    baseline_df: pd.DataFrame,
    engineered_df: pd.DataFrame,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, np.ndarray]]:
    """Quick benchmark using fixed HGB settings (fast sanity check, not full grid search)."""
    y = pd.to_numeric(baseline_df["score"], errors="coerce")
    valid_idx = y.dropna().index

    base = baseline_df.loc[valid_idx].copy()
    eng = engineered_df.loc[valid_idx].copy()
    y = y.loc[valid_idx].astype(float)

    # Baseline matrix: original numeric game features + one-hot variants
    base_numeric_cols = _numeric_feature_columns(base, excluded=TARGET_COLS + TEXT_ID_COLS)
    base_variant = pd.get_dummies(base[VARIANT_COLS].astype(str), prefix=VARIANT_COLS, dtype=float)
    X_base = pd.concat([base[base_numeric_cols].fillna(0.0), base_variant], axis=1)

    # Engineered matrix: all numeric non-target columns in engineered dataset
    engineered_text_cols = [c for c in TEXT_ID_COLS if c in eng.columns]
    eng_numeric_cols = _numeric_feature_columns(eng, excluded=TARGET_COLS + engineered_text_cols)
    X_eng = eng[eng_numeric_cols].fillna(0.0)

    idx_train, idx_test = train_test_split(np.arange(len(y)), test_size=0.1, random_state=42)

    def run_hgb(X: pd.DataFrame) -> Tuple[Dict[str, float], np.ndarray, pd.Series]:
        model = HistGradientBoostingRegressor(
            random_state=42,
            learning_rate=0.05,
            max_iter=200,
            max_depth=None,
            l2_regularization=0.0,
        )
        model.fit(X.iloc[idx_train], y.iloc[idx_train])
        pred = np.clip(model.predict(X.iloc[idx_test]), 0.0, 1.0)
        y_test = y.iloc[idx_test]
        metrics = {
            "mse": float(mean_squared_error(y_test, pred)),
            "mae": float(mean_absolute_error(y_test, pred)),
            "r2": float(r2_score(y_test, pred)),
            "n_train": int(len(idx_train)),
            "n_test": int(len(idx_test)),
            "n_features": int(X.shape[1]),
        }
        return metrics, pred, y_test

    baseline_metrics, baseline_pred, y_test = run_hgb(X_base)
    engineered_metrics, engineered_pred, _ = run_hgb(X_eng)

    metric_payload = {
        "baseline": baseline_metrics,
        "engineered": engineered_metrics,
        "delta_engineered_minus_baseline": {
            "mse": engineered_metrics["mse"] - baseline_metrics["mse"],
            "mae": engineered_metrics["mae"] - baseline_metrics["mae"],
            "r2": engineered_metrics["r2"] - baseline_metrics["r2"],
            "feature_count_delta": engineered_metrics["n_features"] - baseline_metrics["n_features"],
        },
    }

    plot_payload = {
        "y_true": y_test.to_numpy(dtype=float),
        "baseline_pred": baseline_pred.astype(float),
        "engineered_pred": engineered_pred.astype(float),
    }

    return metric_payload, plot_payload


def plot_top_token_frequencies(token_freq: Dict[str, int], out_path: str, top_k: int = 20) -> None:
    filtered = [(k, v) for k, v in token_freq.items() if k not in {"none", "nan", "null"}]
    top_items = sorted(filtered, key=lambda x: (-x[1], x[0]))[:top_k]
    if not top_items:
        return

    labels = [x[0] for x in top_items]
    values = [x[1] for x in top_items]

    plt.figure(figsize=(10, 6))
    plt.barh(labels[::-1], values[::-1], color="#1f77b4")
    plt.xlabel("Frequency (# rows containing token)")
    plt.title(f"Top {len(top_items)} Variant Tokens")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_metric_comparison(metrics: Dict[str, Dict[str, float]], out_path: str) -> None:
    metric_names = ["mse", "mae", "r2"]
    baseline_vals = [metrics["baseline"][m] for m in metric_names]
    engineered_vals = [metrics["engineered"][m] for m in metric_names]

    x = np.arange(len(metric_names))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, baseline_vals, width, label="Baseline", color="#d62728")
    plt.bar(x + width / 2, engineered_vals, width, label="Engineered", color="#2ca02c")
    plt.xticks(x, [m.upper() for m in metric_names])
    plt.title("Baseline vs Engineered (Quick Evaluation)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_true_vs_pred_scatter(plot_payload: Dict[str, np.ndarray], out_path: str) -> None:
    y_true = plot_payload["y_true"]
    baseline_pred = plot_payload["baseline_pred"]
    engineered_pred = plot_payload["engineered_pred"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    axes[0].scatter(y_true, baseline_pred, alpha=0.3, s=10, color="#d62728")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title("Baseline")
    axes[0].set_xlabel("True Score")
    axes[0].set_ylabel("Predicted Score")

    axes[1].scatter(y_true, engineered_pred, alpha=0.3, s=10, color="#2ca02c")
    axes[1].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[1].set_title("Engineered")
    axes[1].set_xlabel("True Score")

    for ax in axes:
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)

    plt.suptitle("True vs Predicted Scores")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_residual_histogram(plot_payload: Dict[str, np.ndarray], out_path: str) -> None:
    y_true = plot_payload["y_true"]
    baseline_res = plot_payload["baseline_pred"] - y_true
    engineered_res = plot_payload["engineered_pred"] - y_true

    plt.figure(figsize=(9, 5))
    plt.hist(baseline_res, bins=60, alpha=0.5, label="Baseline", color="#d62728", density=True)
    plt.hist(engineered_res, bins=60, alpha=0.5, label="Engineered", color="#2ca02c", density=True)
    plt.axvline(0.0, color="black", linestyle="--", linewidth=1)
    plt.title("Residual Distribution (Prediction - True)")
    plt.xlabel("Residual")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature engineering for Ludii chunked dataset.")
    parser.add_argument("--input", required=True, help="Path to chunked_dataset.csv")
    parser.add_argument("--out-root", default="outputs", help="Root output folder")
    parser.add_argument("--min-token-frequency", type=int, default=120, help="Minimum row frequency for a token feature")
    parser.add_argument("--max-token-features", type=int, default=40, help="Maximum number of token indicator features")
    parser.add_argument("--max-interaction-tokens", type=int, default=12, help="How many top tokens to use for token x game interactions")
    parser.add_argument("--skip-eval", action="store_true", help="Skip quick baseline-vs-engineered benchmark")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.input):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    raw_df = pd.read_csv(args.input)
    raw_df = _coerce_numeric_columns(raw_df, skip_cols=TEXT_ID_COLS)

    # Start engineered dataset from raw rows and append new feature families.
    engineered = raw_df.copy()

    token_features, selected_tokens, token_freq = build_variant_token_features(
        raw_df,
        min_token_frequency=args.min_token_frequency,
        max_token_features=args.max_token_features,
    )
    engineered = pd.concat([engineered, token_features], axis=1)

    ratio_features, ratio_feature_names = build_game_ratio_features(raw_df)
    engineered = pd.concat([engineered, ratio_features], axis=1)

    numeric_raw = raw_df[_numeric_feature_columns(raw_df, excluded=TEXT_ID_COLS)].copy().fillna(0.0)
    interaction_features, interaction_feature_names = build_token_complexity_interactions(
        df_numeric=numeric_raw,
        token_features=token_features,
        selected_tokens=selected_tokens,
        max_interaction_tokens=args.max_interaction_tokens,
    )
    engineered = pd.concat([engineered, interaction_features], axis=1)

    # Build output folder
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_hint = os.path.basename(os.path.dirname(args.input)) or os.path.splitext(os.path.basename(args.input))[0]
    dataset_hint = _slugify(dataset_hint)
    out_dir = os.path.join(args.out_root, f"feature_engineering_{dataset_hint}_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    engineered_csv_path = os.path.join(out_dir, "engineered_dataset.csv")
    engineered.to_csv(engineered_csv_path, index=False)

    report = {
        "input_path": args.input,
        "output_dir": out_dir,
        "rows": int(len(engineered)),
        "original_columns": int(raw_df.shape[1]),
        "engineered_columns": int(engineered.shape[1]),
        "added_columns": int(engineered.shape[1] - raw_df.shape[1]),
        "token_settings": {
            "min_token_frequency": int(args.min_token_frequency),
            "max_token_features": int(args.max_token_features),
            "max_interaction_tokens": int(args.max_interaction_tokens),
        },
        "selected_tokens": selected_tokens,
        "token_frequencies": {k: int(v) for k, v in token_freq.items()},
        "ratio_features": ratio_feature_names,
        "interaction_features": interaction_feature_names,
    }

    report_path = os.path.join(out_dir, "feature_engineering_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    top_tokens_plot = os.path.join(out_dir, "plot_top_variant_tokens.png")
    plot_top_token_frequencies(token_freq=token_freq, out_path=top_tokens_plot, top_k=20)

    print("Feature engineering complete.")
    print(f"Input rows: {len(raw_df)}")
    print(f"Original columns: {raw_df.shape[1]}")
    print(f"Engineered columns: {engineered.shape[1]}")
    print(f"Engineered dataset saved to: {engineered_csv_path}")
    print(f"Feature report saved to: {report_path}")
    print(f"Top token plot saved to: {top_tokens_plot}")

    if not args.skip_eval:
        metrics, plot_payload = evaluate_baseline_vs_engineered(raw_df, engineered)
        metrics_path = os.path.join(out_dir, "quick_eval_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        metric_plot_path = os.path.join(out_dir, "plot_quick_eval_metric_comparison.png")
        scatter_plot_path = os.path.join(out_dir, "plot_true_vs_pred_baseline_vs_engineered.png")
        residual_plot_path = os.path.join(out_dir, "plot_residual_histogram_baseline_vs_engineered.png")

        plot_metric_comparison(metrics=metrics, out_path=metric_plot_path)
        plot_true_vs_pred_scatter(plot_payload=plot_payload, out_path=scatter_plot_path)
        plot_residual_histogram(plot_payload=plot_payload, out_path=residual_plot_path)

        print("Quick benchmark complete (HistGradientBoosting, fixed split, no grid search).")
        print(f"Baseline MSE:   {metrics['baseline']['mse']:.6f}")
        print(f"Engineered MSE: {metrics['engineered']['mse']:.6f}")
        print(f"Delta MSE (eng - base): {metrics['delta_engineered_minus_baseline']['mse']:.6f}")
        print(f"Quick eval saved to: {metrics_path}")
        print(f"Metric comparison plot saved to: {metric_plot_path}")
        print(f"True-vs-pred scatter plot saved to: {scatter_plot_path}")
        print(f"Residual histogram saved to: {residual_plot_path}")


if __name__ == "__main__":
    main()
