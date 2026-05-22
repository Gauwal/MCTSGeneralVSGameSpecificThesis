# Game-Specific vs. Generalized MCTS Approaches — Full Reproduction Guide

**Thesis:** *Game-Specific vs. Generalized MCTS Approaches — A Study Using Ludii's Game Library*  
**Author:** Gauwain Savary–Kerneïs (UCLouvain, EPL, 2025–2026)

---

## Table of Contents

1. [Repository layout](#1-repository-layout)
2. [External dependencies to install first](#2-external-dependencies-to-install-first)
   - 2.1 [Ludii JAR](#21-ludii-jar)
   - 2.2 [Python environment](#22-python-environment)
   - 2.3 [Best Agent Identification repository (BAI)](#23-best-agent-identification-repository-bai)
   - 2.4 [The ludii_raw dataset](#24-the-ludii_raw-dataset)
3. [Per-file reference](#3-per-file-reference)
   - Java sources
   - Python analysis scripts
   - Warm-start / BAI pipeline
   - Data files
   - Pre-trained models
4. [Section-by-section reproduction guide](#4-section-by-section-reproduction-guide)
   - §3 Experimental framework (Java pipeline)
   - §4.2 Primary results — Figures 4.1, 4.2, 4.3
   - §4.3.1 Learning curves — Figure 4.4
   - §4.3.1 Feature engineering — Figure 4.5
   - §4.3.2 PCA & clustering — Figures 4.6, 4.7, 4.8
   - §4.3.3 ludii_raw robustness — Figure 4.9, Table 4.3
   - §4.4.1 Heavy warm-start — Figure 4.10
   - §4.4.2 Fractional warm-start — Figure 4.11
5. [Quick reference table](#5-quick-reference-table)

---

## 1. Repository layout

```
MCTSVariationsAndBAI/
│
├── src/
│   ├── mcts/                              ← Custom MCTS Java classes
│   │   ├── MCTSVariations.java
│   │   ├── backpropagation/
│   │   │   ├── ImplicitMinimaxBackprop.java
│   │   │   └── ScoreBoundedBackprop.java
│   │   ├── selection/
│   │   │   ├── AlphaBetaSelection.java
│   │   │   ├── ImplicitMinimaxSelection.java
│   │   │   └── ProgressiveWidening.java
│   │   └── simulation/
│   │       └── LGRSimulation.java
│   │
│   ├── experiments/                       ← 5-stage pipeline Java classes
│   │   ├── catalog/
│   │   │   ├── BuildGameCatalog.java
│   │   │   └── GameCatalog.java
│   │   └── planning/
│   │       ├── GenerateTestPlan.java
│   │       ├── GenerateSlurmScripts.java
│   │       ├── RunPlannedTest.java
│   │       └── ReportPlannedTestCoverage.java
│   │
│   └── python_script/                     ← Python analysis scripts
│       ├── parse_slurm_results.py
│       ├── train_winrate.py
│       ├── train_winrate_ludii_raw.py
│       ├── train_ludii_models.py
│       ├── analyze_data_sufficiency.py
│       ├── cluster_ludii_dataset.py
│       ├── analyze_clustering_impact.py
│       ├── feature_engineering_ludii.py
│       ├── compare_datasets.py
│       └── requirements.txt
│
├── slurm_sweep_full_dataset/              ← Warm-start BAI sweep pipeline
│   ├── main_sweep.py
│   ├── main_sweep_fractional.py
│   ├── aggregate_all_results.py
│   ├── aggregate_results.py
│   ├── submit_all.sh
│   ├── submit_method.sh
│   ├── submit_fractional_all.sh
│   ├── submit_fractional_method.sh
│   └── requirements.txt
│
├── Best_Agent_Identification_GGP/         ← BAI sub-repo (clone separately)
│   ├── BestAgentIdentification.py         ← BAI algorithm implementations
│   ├── BestAgentIdentification.ipynb
│   └── datasets/
│       └── ludii_raw/                     ← Download separately (192 MB)
│           └── <GameName>/
│               └── <AgentName>/
│                   └── alpha_rank_data.csv
│
├── data/                                  ← Pre-parsed experimental results
│   ├── results_1f/
│   │   └── dataset_all.csv               ← OFAT results (1497 rows)
│   ├── results_combo/
│   │   ├── dataset_all.csv               ← Combo results (1785 rows)
│   │   └── dataset_notimeout.csv
│   └── ludii_raw_chunked/
│       └── chunked_dataset.csv           ← ludii_raw pre-processed for ML
│
├── outputs/
│   └── trained_models_ludii_raw/         ← Pre-trained model for warm-start
│       ├── best_model_ludii.joblib
│       ├── best_model_info_ludii.json
│       ├── features_ludii.json
│       └── variant_catalogue_ludii.json
│
├── game_catalog.csv                       ← All Ludii game structural features
├── game_properties.csv                    ← Simplified feature set for Python ML
├── planned_tests_1f_timevar.csv           ← OFAT experiment plan (2000 tests)
├── planned_tests_combo_timevar.csv        ← Full-combo experiment plan (2000 tests)
├── small_scale_warm_start.py              ← Warm-start utilities (imported by sweep)
└── thesis_figures/                        ← All thesis figures, labelled by number
```

---

## 2. External dependencies to install first

### 2.1 Ludii JAR

The Java experiment pipeline requires `Ludii-1.3.14.jar`.

1. Download from: https://ludii.games/downloads.php → "Ludii-1.3.14.jar"
2. Place it at the repo root: `./Ludii-1.3.14.jar`
3. When compiling Java, add it to the classpath (see §4.1 below).

> You only need the JAR if you want to **re-run** the MCTS experiments from scratch. To just reproduce figures from the pre-parsed datasets, the JAR is not needed.

### 2.2 Python environment

Python 3.10 or later is required. Install all dependencies:

```bash
# For analysis scripts (Figs 4.1–4.9):
pip install -r src/python_script/requirements.txt

# For warm-start sweep scripts (Figs 4.10–4.11):
pip install -r slurm_sweep_full_dataset/requirements.txt
```

Key packages: `scikit-learn>=1.3`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `joblib`.

### 2.3 Best Agent Identification repository (BAI)

The warm-start experiments and the `BestAgentIdentification.py` module come from the external BAI repository:

```
https://github.com/stepmat/Best_Agent_Identification_GGP
```

**How to set it up:**

```bash
# From the repo root:
git clone https://github.com/stepmat/Best_Agent_Identification_GGP.git \
    Best_Agent_Identification_GGP_upstream

# Copy only the Python module (the one in this repo is the version used in the thesis)
# The copy already in Best_Agent_Identification_GGP/BestAgentIdentification.py is correct.
# You do NOT need to replace it.
```

> **Important:** The `BestAgentIdentification.py` already present in this repo is the exact version used for the thesis experiments. **Do not replace it** with a newer version from the upstream repo — the API may have changed. Only clone the upstream repo to obtain the `datasets/` folder.

**What the BAI module provides:**

- `ludii_dataset_import()` — loads `datasets/ludii_raw/` into a nested dict `{game: {agent: [win_rate_trials...]}}`
- `average_results()` — computes true win rates (used as ground truth)
- `regretChangePotential()` — the RCP algorithm (the "online" BAI method)
- `calculatePossibleRegretChange()`, `findMaxScore()` — internals of RCP used by `run_warm_start_rcp()` in `small_scale_warm_start.py`
- `regret()`, `average_probability_error()` — metrics

**How the warm-start pipeline calls it:**

```
main_sweep.py
  ├── imports BestAgentIdentification as bai        (from Best_Agent_Identification_GGP/)
  ├── imports small_scale_warm_start as ssw          (from repo root)
  │
  ├── bai.ludii_dataset_import()                     → loads datasets/ludii_raw/
  ├── bai.average_results()                          → computes true win rates
  ├── ssw.get_predictions_ludii()                    → loads trained model, generates predictions
  ├── bai.regretChangePotential()   [baseline]       → cold start RCP
  └── ssw.run_warm_start_rcp()      [warm start]     → RCP with prior injection
```

### 2.4 The ludii_raw dataset

The `datasets/ludii_raw/` folder contains 1085 games × 21 agents × 100 trials = ~2.3 million win-rate observations. It is NOT included in this repo (192 MB).

**To obtain it:**

```bash
# Option A — clone the BAI upstream repo and copy the dataset:
git clone https://github.com/stepmat/Best_Agent_Identification_GGP.git /tmp/bai_upstream
cp -r /tmp/bai_upstream/datasets/ludii_raw Best_Agent_Identification_GGP/datasets/ludii_raw

# Option B — if you have the original LudiiMCTSVariations project:
cp -r /path/to/LudiiMCTSVariations/Best_Agent_Identification_GGP/datasets/ludii_raw \
      Best_Agent_Identification_GGP/datasets/ludii_raw
```

**Verify the structure:**
```
Best_Agent_Identification_GGP/datasets/ludii_raw/
├── 1D_Chess/
│   ├── CeProxNegUCT/
│   │   └── alpha_rank_data.csv     ← columns: score, moves (100 rows per agent)
│   ├── CeProxPosUCT/
│   │   └── alpha_rank_data.csv
│   └── ... (21 agents total)
├── 20_SquaresSeleucid_Scholarly/
│   └── ...
└── ... (1085 games total)
```

**alpha_rank_data.csv format:**
```
score,moves
1.0,11.0      ← win  (score=1.0)
1.0,11.0
0.0,15.0      ← loss (score=0.0)
0.5,20.0      ← draw (score=0.5)
```

> **What "score" means here:** 1.0 = win, 0.5 = draw, 0.0 = loss for the agent in question against all other agents in a round-robin tournament. These are the raw trial outcomes used by both `ludii_dataset_import()` (for BAI/RCP experiments) and `train_winrate_ludii_raw.py` (for ML training, §4.3.3).

**Which experiments require this dataset:**

| Experiment | Needs ludii_raw? | Alternative |
|---|---|---|
| §4.2 (Figs 4.1–4.3) OFAT & Combo model training | ❌ No | Pre-parsed CSVs in `data/` |
| §4.3.1 (Fig 4.4) Learning curves | ❌ No | Pre-parsed CSVs in `data/` |
| §4.3.1 (Fig 4.5) Feature engineering | ❌ No | Pre-parsed CSVs in `data/` |
| §4.3.2 (Figs 4.6–4.8) Clustering & PCA | ❌ No | Pre-parsed CSVs in `data/` |
| §4.3.3 (Fig 4.9, Table 4.3) ludii_raw robustness | ⚠️ Needed for step 1 only | `data/ludii_raw_chunked/chunked_dataset.csv` already provided |
| §4.4.1 (Fig 4.10) Heavy warm-start sweep | ✅ Yes | No alternative |
| §4.4.2 (Fig 4.11) Fractional warm-start | ✅ Yes | No alternative |

---

## 3. Per-file reference

### Java sources (`src/`)

---

#### `src/mcts/MCTSVariations.java`

**Role:** Central MCTS agent class. Instantiates any combination of selection + simulation + backpropagation + final-move strategy via string identifiers.

**Used by:** `RunPlannedTest.java`

**How to use:** Do not call directly. It is instantiated by `RunPlannedTest` when executing a planned matchup. Strategy names are case-insensitive; unknown names fall back to the baseline.

```java
// Example instantiation (from RunPlannedTest internals):
MCTSVariations agent = new MCTSVariations(
    "Progressive Widening",   // selection
    "MAST",                   // simulation
    "Score Bounded",          // backpropagation
    "Robust"                  // final move
);
```

**Produces:** (library class — no direct output)

**Thesis:** §3.2; Tables 3.1, 3.2, 3.3

---

#### `src/mcts/backpropagation/ImplicitMinimaxBackprop.java`

**Role:** Custom backpropagation strategy. Blends Monte Carlo simulation returns with minimax-estimated node values from a depth-limited minimax search.

**Used by:** `MCTSVariations.java` when `backpropagation = "Implicit Minimax"`

**Produces:** (library class)

**Thesis:** Table 3.3

---

#### `src/mcts/backpropagation/ScoreBoundedBackprop.java`

**Role:** Custom backpropagation strategy. Limits the influence of extreme score values by applying score bounds during backup, reducing variance from lucky/unlucky playouts.

**Used by:** `MCTSVariations.java` when `backpropagation = "Score Bounded"`

**Produces:** (library class)

**Thesis:** Table 3.3

---

#### `src/mcts/selection/AlphaBetaSelection.java`

**Role:** Custom selection strategy that integrates alpha-beta pruning into the MCTS tree policy, pruning clearly dominated branches during selection.

**Used by:** `MCTSVariations.java` when `selection = "Alpha-Beta"`

**Produces:** (library class)

**Thesis:** Table 3.1

---

#### `src/mcts/selection/ImplicitMinimaxSelection.java`

**Role:** Custom selection strategy blending UCB scores with minimax-backed value estimates. Related to `ImplicitMinimaxBackprop`.

**Used by:** `MCTSVariations.java` when `selection = "Implicit Minimax"`

**Produces:** (library class)

**Thesis:** Table 3.1

---

#### `src/mcts/selection/ProgressiveWidening.java`

**Role:** Custom selection strategy that throttles child expansion using the formula k·n^α, preventing early over-commitment in high branching-factor games.

**Used by:** `MCTSVariations.java` when `selection = "Progressive Widening"`

**Produces:** (library class)

**Thesis:** Table 3.1; §2.4.2 (theoretically motivated predictor for branching factor)

---

#### `src/mcts/simulation/LGRSimulation.java`

**Role:** Custom Last Good Reply simulation policy. Replays moves that proved effective in prior simulations as a biased playout strategy.

**Used by:** `MCTSVariations.java` when `simulation = "LGR"`

**Produces:** (library class)

**Thesis:** Table 3.2

---

#### `src/experiments/catalog/BuildGameCatalog.java`

**Role:** **Pipeline Stage 1.** Iterates over all Ludii games, loads each one via `GameLoader`, extracts structural and topological properties, and writes `game_catalog.csv`.

**Requires:** Ludii JAR on classpath, the full Ludii game library (bundled inside the JAR).

**How to run:**
```bash
java -cp "out:Ludii-1.3.14.jar" experiments.catalog.BuildGameCatalog \
    --out game_catalog.csv
```

**Produces:** `game_catalog.csv` — one row per game, columns per Table 3.4 in the thesis.

**Thesis:** §3.3.1; Table 3.4 (feature categories); the file is also the input to `GenerateTestPlan.java`

> `game_catalog.csv` is pre-provided at the repo root — re-running this is only needed if you want a fresh extraction or use a different Ludii version.

---

#### `src/experiments/catalog/GameCatalog.java`

**Role:** Helper class providing static methods to load `game_catalog.csv`, apply corpus filtering criteria (two-player, deterministic, alternating, non-deduction), and return a filtered list of games as structured objects.

**Used by:** `BuildGameCatalog.java`, `GenerateTestPlan.java`, `GenerateSlurmScripts.java`

**Produces:** (library class)

**Thesis:** §3.3.2 (corpus filtering criteria)

---

#### `src/experiments/planning/GenerateTestPlan.java`

**Role:** **Pipeline Stage 2.** Reads `game_catalog.csv` and generates a planned test CSV specifying every variant–baseline matchup to run, according to the chosen experimental design (OFAT or full combination).

**Requires:** `game_catalog.csv`

**How to run:**
```bash
# OFAT design (one component varied at a time):
java -cp "out:Ludii-1.3.14.jar" experiments.planning.GenerateTestPlan \
    --catalog game_catalog.csv \
    --design ofat \
    --n-tests 2000 \
    --time-budgets "0.2,0.5,1.0,2.0" \
    --seed 42 \
    --out planned_tests_1f_timevar.csv

# Full-combination design:
java -cp "out:Ludii-1.3.14.jar" experiments.planning.GenerateTestPlan \
    --catalog game_catalog.csv \
    --design combo \
    --n-tests 2000 \
    --time-budgets "0.2,0.5,1.0,2.0" \
    --seed 42 \
    --out planned_tests_combo_timevar.csv
```

**Produces:** CSV with columns:
`testId, gameName, component, variantSelection, variantSimulation, variantBackprop, variantFinalMove, baselineSelection, baselineSimulation, baselineBackprop, baselineFinalMove, moveTimeSeconds, gamesPerMatchup, maxMoves, usesHeuristic`

**Thesis:** §3.4 (experimental design); Table 4.1 (test coverage)

> Both CSVs are pre-provided. Re-run only if you want a fresh randomised plan.

---

#### `src/experiments/planning/GenerateSlurmScripts.java`

**Role:** **Pipeline Stage 3.** Reads a planned test CSV and generates one SLURM `sbatch` script per test, plus a master `submit_all.sh`. Resource requirements (CPU, memory, wall-clock) are estimated from game properties.

**Requires:** `planned_tests_*.csv`, `game_catalog.csv`

**How to run:**
```bash
java -cp "out:Ludii-1.3.14.jar" experiments.planning.GenerateSlurmScripts \
    --plan planned_tests_1f_timevar.csv \
    --catalog game_catalog.csv \
    --out-dir slurm_jobs/ \
    --project-dir /absolute/path/to/repo \
    --jar Ludii-1.3.14.jar \
    --slurm-logs-dir results
```

Then submit all jobs:
```bash
bash slurm_jobs/submit_all.sh
```

Each SLURM job calls `RunPlannedTest` for exactly one test ID and writes a `T<id>.csv` result file to `slurm_jobs/results/`.

**Produces:** `slurm_jobs/*.sh` (one per test), `slurm_jobs/submit_all.sh`

**Thesis:** §3.6 (execution infrastructure)

---

#### `src/experiments/planning/RunPlannedTest.java`

**Role:** **Pipeline Stage 4.** Executes one planned matchup: loads the game, instantiates the variant and baseline agents, runs `gamesPerMatchup` games (default 100) with alternating starting positions, and writes a result row to a CSV.

**Requires:** `planned_tests_*.csv`, Ludii JAR

**How to run a single test manually:**
```bash
java -cp "out:Ludii-1.3.14.jar" experiments.planning.RunPlannedTest \
    --plan planned_tests_1f_timevar.csv \
    --test-id T1 \
    --out slurm_jobs/results/T1.csv
```

**Output CSV columns:**
```
testId, gameName, component,
variantSelection, variantSimulation, variantBackprop, variantFinalMove,
baselineSelection, baselineSimulation, baselineBackprop, baselineFinalMove,
moveTimeSeconds, gamesPerMatchup, maxMoves, usesHeuristic,
variantWins, baselineWins, draws, failures,
completedGames, attemptedGames, averageMoves, lastError
```

The STDOUT line printed for each test is also used by `parse_slurm_results.py` when processing `.out` log files:
```
Completed T1 (Breakthrough) -> completed=100/100, wins=53, losses=47, draws=0, failures=0, avgMoves=32.1
```

**Thesis:** §3.1 (pipeline stage 4); §3.4.4 (100 games per matchup, 4 time budgets)

---

#### `src/experiments/planning/ReportPlannedTestCoverage.java`

**Role:** **Pipeline utility.** Reports which tests have been completed vs. pending from a results directory. Used to audit experiment progress before and after cluster runs.

**How to run:**
```bash
java -cp "out:Ludii-1.3.14.jar" experiments.planning.ReportPlannedTestCoverage \
    --plan planned_tests_1f_timevar.csv \
    --results slurm_jobs/results/
```

**Produces:** Coverage summary to stdout.

**Thesis:** §3.6 (auditability)

---

### Python analysis scripts (`src/python_script/`)

---

#### `parse_slurm_results.py`

**Role:** Reads raw experiment output files and builds ML-ready datasets. Supports two input formats: (a) per-test result CSV files (`T*.csv`) from `RunPlannedTest`, and (b) SLURM `.out`/`.err` log file pairs. Handles timeout detection (lines matching "Game exceeded time limit" in `.err` files inflate draw counts, which this script corrects).

**Used by:** `train_winrate.py` (imported as a module); can also be run standalone.

**Inputs:**
- A directory containing either `T*.csv` files OR `.out`/`.err` SLURM log pairs
- `game_properties.csv` — to join game features to each result row

**How to use (standalone):**
```bash
cd src/python_script
python parse_slurm_results.py \
    --results-dir /path/to/slurm_jobs/results \
    --game-props ../../game_properties.csv \
    --out-dir /path/to/output_dir
```

**Produces:**
- `dataset_all.csv` — all results with at least one non-timeout game
- `dataset_notimeout.csv` — only results with zero timeouts
- `dataset_raw.csv` — unfiltered raw rows

**dataset_all.csv schema:**
```
variant_select, variant_simulation, variant_backprop, variant_finalmove,
winrate, drawrate, score, n_timeouts, moveTime, maxMoves,
game_numPlayers, game_numCells, game_numVertices, game_numEdges,
game_numComponents, game_numPhases, game_numRows, game_numColumns,
game_numCorners, game_numPlayableSites, game_avgNumDirections,
game_avgNumOrthogonal, game_avgNumDiagonal, game_isStacking,
game_isStochastic, game_hasHiddenInfo, game_requiresTeams, game_hasTrack,
game_hasCard, game_hasHandDice, game_isVertexGame, game_isEdgeGame,
game_isCellGame, game_isDeductionPuzzle, game_isSimultaneous, game_isAlternating,
game_maxCount, game_maxLocalStates, game_stateSpaceLog
```

**Score definition:** `score = (wins + 0.5 × effective_draws) / effective_total`

**Thesis:** §3.5 (data pipeline)

---

#### `train_winrate.py`

**Role:** Main ML training script for §4.2. Trains four model families on a parsed dataset and produces model comparison bar charts and scatter plots.

**Model families trained:**
- Single-target: KernelRidge, Ridge, HistGradientBoosting, RandomForest
- Multi-output (winrate + drawrate simultaneously): Ridge_MO, HistGradientBoosting_MO, RandomForest_MO

**CLI arguments:**
```
--results-dir    Path to raw SLURM results (used if not passing --dataset-in)
--game-props     Path to game_properties.csv
--out-dir        Directory for all outputs
--dataset-in     Path to an already-parsed dataset_all.csv (SKIPS SLURM parsing)
--use-clusters   If set, adds cluster ID from game_clusters.csv as a feature
```

**How to run on pre-parsed data (recommended):**
```bash
cd src/python_script

# OFAT dataset → produces Fig 4.1 and Fig 4.3 (left)
python train_winrate.py \
    --dataset-in ../../data/results_1f/dataset_all.csv \
    --game-props ../../game_properties.csv \
    --out-dir ../../outputs/ofat_results

# Full-combination dataset → produces Fig 4.2 and Fig 4.3 (right)
python train_winrate.py \
    --dataset-in ../../data/results_combo/dataset_all.csv \
    --game-props ../../game_properties.csv \
    --out-dir ../../outputs/combo_results
```

**Outputs (written to --out-dir):**
```
dataset_all.csv                          ← re-saved (or passed through)
dataset_notimeout.csv
best_model_all.joblib                    ← serialised best pipeline
best_model_info_all.json                 ← metrics for all 7 models
features_all.json                        ← feature name list
variant_catalogue_all.json               ← valid variant component values
plot_comparison_all.png                  ← Fig 4.1 / Fig 4.2 (MSE + R² bar chart)
plot_scatter_<ModelName>_all.png         ← Fig 4.3 (true vs predicted scatter, one per model)
```

**Key metrics (pre-verified):**
- OFAT: RandomForest_MO → MSE=0.0198, R²=0.6679 (Table 4.2)
- Combo: HistGradientBoosting → MSE=0.0288, R²=0.4290 (Table 4.2)

**90/10 train-test split** with 5-fold cross-validation within the training set.

**Thesis:** §4.2.1; Figs 4.1, 4.2, 4.3; Table 4.2

---

#### `train_winrate_ludii_raw.py`

**Role:** Builds the ML-ready `chunked_dataset.csv` from the raw `ludii_raw/` directory structure. Also trains models on it (but the key output for §4.3.3 is the dataset + model artefacts compatible with `train_ludii_models.py`).

**Requires:** `Best_Agent_Identification_GGP/datasets/ludii_raw/` (192 MB), `game_properties.csv`

**What it does:**
1. Iterates over every game folder in `datasets/ludii_raw/`
2. For each agent, reads `alpha_rank_data.csv` (100 trial rows)
3. Shuffles trials and splits into 50-trial chunks
4. Computes `score = mean(chunk)`, `winrate = wins/50`, `drawrate = draws/50` per chunk
5. Joins game features from `game_properties.csv` on game name
6. Strips `"UCT"` suffix from agent names (e.g., `CeProxNegUCT` → `CeProxNeg`)

**How to run (from repo root):**
```bash
cd src/python_script
python train_winrate_ludii_raw.py
```

This script uses **hardcoded relative paths** (`Best_Agent_Identification_GGP/datasets/ludii_raw/` and `game_properties.csv`), so it must be run from either `src/python_script/` with the repo root two levels up, or you can edit the path constants at the top.

**Produces:**
```
output/luddi_raw_dataset/chunked_dataset.csv   ← main output (also pre-provided as data/ludii_raw_chunked/chunked_dataset.csv)
output/luddi_raw_dataset/best_model_ludii.joblib
output/luddi_raw_dataset/best_model_info_ludii.json
output/luddi_raw_dataset/features_ludii.json
output/luddi_raw_dataset/variant_catalogue_ludii.json
output/luddi_raw_dataset/plot_comparison_ludii.png
output/luddi_raw_dataset/plot_scatter_*.png
```

> **Shortcut:** `data/ludii_raw_chunked/chunked_dataset.csv` is already provided. You only need to re-run this script if you want to regenerate the chunked dataset from scratch.

**Thesis:** §4.3.3 (ludii_raw dataset construction)

---

#### `train_ludii_models.py`

**Role:** Trains the same seven model families as `train_winrate.py` but on a pre-built chunked CSV (either from `train_winrate_ludii_raw.py` or the provided `data/ludii_raw_chunked/chunked_dataset.csv`). Produces the figures and metrics for §4.3.3.

**CLI arguments:**
```
positional arg:  path to the chunked CSV
```

**How to run:**
```bash
cd src/python_script
python train_ludii_models.py ../../data/ludii_raw_chunked/chunked_dataset.csv
```

Outputs are written **next to the input CSV** (same directory).

**Produces:**
```
best_model_info_ludii.json               ← Table 4.3 metrics (RandomForest R²=0.7571, MSE=0.0323)
best_model_ludii.joblib                  ← trained model pipeline
features_ludii.json                      ← feature names
variant_catalogue_ludii.json             ← variant categories
plot_scatter_RandomForest_ludii.png      ← Fig 4.9 left panel
plot_scatter_HistGradientBoosting_ludii.png ← Fig 4.9 right panel
plot_comparison_ludii.png               ← model comparison bar chart
```

---

#### `analyze_data_sufficiency.py`

**Role:** Generates learning curves showing how validation MSE evolves as training set size increases, for DummyMean, Ridge, HistGradientBoosting, and RandomForest. Demonstrates the plateau effect that proves the representation bottleneck (not a data-quantity problem).

**CLI arguments:**
```
--dataset    Path to dataset_all.csv
--out-dir    Output directory for plots and metrics
```

**How to run:**
```bash
cd src/python_script
python analyze_data_sufficiency.py \
    --dataset ../../data/results_1f/dataset_all.csv \
    --out-dir ../../outputs/learning_curves
```

Uses `ShuffleSplit` to sample training fractions from 10% to 100% (9 points). Imports `build_feature_matrix` from `train_winrate.py`.

**Produces:**
```
learning_curve_mse.png       ← Fig 4.4 (validation MSE vs training size)
learning_curve_metrics.csv   ← tabular MSE per model per fraction
learning_curve_summary.json  ← plateau detection summary
```

**Key numbers from thesis (§4.3.1):**
- HistGradientBoosting: 0.0575 → 0.0405
- RandomForest: 0.0490 → 0.0413

**Thesis:** §4.3.1; Fig 4.4

---

#### `feature_engineering_ludii.py`

**Role:** Adds two hand-crafted interaction features to the OFAT dataset and runs a quick benchmark comparing baseline (62 features) vs. engineered (64 features) using HistGradientBoosting with a simple train-test split. Documents the slightly worse performance with engineering.

**Feature engineering performed:**
1. Lexical token features from variant names (CamelCase and underscore decomposition)
2. Game complexity ratio features (e.g., `numEdges / numCells`)
3. Token × complexity interaction features

**CLI arguments:**
```
--input      Path to dataset_all.csv
--out-dir    Output directory
```

**How to run:**
```bash
cd src/python_script
python feature_engineering_ludii.py \
    --input ../../data/results_1f/dataset_all.csv \
    --out-dir ../../outputs/feature_engineering
```

**Produces:**
```
plot_quick_eval_metric_comparison.png   ← Fig 4.5 (baseline vs engineered bar chart)
quick_eval_metrics.json                 ← exact numbers: baseline MSE=0.02019, engineered MSE=0.02161
engineered_dataset.csv                  ← dataset with added features
feature_engineering_report.json         ← which features were added
plot_true_vs_pred_baseline_vs_engineered.png
plot_residual_histogram_baseline_vs_engineered.png
```

**Thesis:** §4.3.1; Fig 4.5

---

#### `cluster_ludii_dataset.py`

**Role:** Performs K-means clustering (K sweep 2–10 via silhouette score), PCA, and cluster profile analysis on game structural features from a dataset CSV. Determines that K=2 is optimal and characterises the two clusters.

**CLI arguments:**
```
positional arg:  path to dataset_all.csv
--out-dir        output directory
```

**How to run:**
```bash
cd src/python_script
python cluster_ludii_dataset.py \
    ../../data/results_combo/dataset_all.csv \
    --out-dir ../../outputs/clustering
```

Uses `log1p` transform + median imputation + standardisation as preprocessing.

**Produces:**
```
kmeans_evaluation.png   ← Fig 4.6 (elbow curve + silhouette scores + PCA explained variance)
pca_clusters.png        ← Fig 4.8 (PC1 vs PC2 scatter coloured by cluster)
                           Fig 4.7 (cluster feature profiles heatmap) is part of kmeans_evaluation.png
game_clusters.csv       ← game → cluster_id mapping (used by train_winrate.py --use-clusters)
```

**Key results (§4.3.2):**
- Optimal K=2 (silhouette=0.2531)
- Cluster 0 (268 games): large dense board games
- Cluster 1 (291 games): vertex-oriented and track-based games
- PC1+PC2 explain only 48.26% variance

**Thesis:** §4.3.2; Figs 4.6, 4.7, 4.8

---

#### `analyze_clustering_impact.py`

**Role:** Compares two sets of trained model metrics — one run without clustering, one run with `--use-clusters` — and produces side-by-side bar charts showing the marginal improvement from adding cluster ID as a feature.

**CLI arguments:**
```
--no-cluster-dir    Path to outputs from train_winrate.py WITHOUT --use-clusters
--cluster-dir       Path to outputs from train_winrate.py WITH --use-clusters
--out-dir           Output directory
```

**How to run** (after running `train_winrate.py` twice):
```bash
cd src/python_script

# Step 1: run without clusters
python train_winrate.py \
    --dataset-in ../../data/results_combo/dataset_all.csv \
    --game-props ../../game_properties.csv \
    --out-dir ../../outputs/combo_nocluster

# Step 2: run clustering to get game_clusters.csv
python cluster_ludii_dataset.py \
    ../../data/results_combo/dataset_all.csv \
    --out-dir ../../outputs/clustering

# Step 3: run with clusters (reads game_clusters.csv from --out-dir of step 2)
python train_winrate.py \
    --dataset-in ../../data/results_combo/dataset_all.csv \
    --game-props ../../game_properties.csv \
    --use-clusters \
    --out-dir ../../outputs/combo_cluster

# Step 4: compare
python analyze_clustering_impact.py \
    --no-cluster-dir ../../outputs/combo_nocluster \
    --cluster-dir    ../../outputs/combo_cluster \
    --out-dir        ../../outputs/clustering_impact
```

**Produces:**
```
overall_score_mse_comparison.png   ← per-model MSE with/without cluster ID
overall_score_r2_comparison.png
winrate_r2_comparison.png
drawrate_r2_comparison.png
```

**Key result (§4.3.2):** HistGradientBoosting MSE 0.02881 → 0.02836 with cluster ID, no generalisation across model families.

**Thesis:** §4.3.2 (marginal cluster improvement analysis)

---

#### `compare_datasets.py`

**Role:** Cross-dataset comparison: plots MSE and R² for all models across OFAT, combo, and ludii_raw datasets side-by-side to assess robustness of findings.

**CLI arguments:**
```
--dirs          Comma-separated list of output directories from train_winrate.py runs
--labels        Comma-separated labels for each directory
--out-dir       Output directory
```

**How to run:**
```bash
cd src/python_script
python compare_datasets.py \
    --dirs "../../outputs/ofat_results,../../outputs/combo_results,../../outputs/ludii_raw_models" \
    --labels "OFAT,Combo,ludii_raw" \
    --out-dir ../../outputs/cross_dataset
```

**Produces:**
```
all_models_cross_dataset_comparison.png
dataset_predictor_mse_comparison.png
```

**Thesis:** §4.3.3 (cross-dataset robustness discussion)

---

### Warm-start / BAI pipeline (`slurm_sweep_full_dataset/` + `small_scale_warm_start.py`)

---

#### `small_scale_warm_start.py` (repo root)

**Role:** Utility module imported by both `main_sweep.py` and `main_sweep_fractional.py`. Provides two key functions:

**`get_predictions_ludii(original_results, model_folder)`**
- Loads `best_model_ludii.joblib`, `features_ludii.json`, `variant_catalogue_ludii.json` from `model_folder`
- Loads `game_properties.csv` from the current working directory (so run from repo root)
- For each game-agent pair in `original_results`, constructs the feature vector and calls the model
- Returns `{game: {agent: predicted_score}}` — predicted scores in [0, 1]

**`run_warm_start_rcp(original_results, true_win_rate, prior_samples, n, batch_size, ...)`**
- Identical to `bai.regretChangePotential()` except it starts from `prior_samples` (a pre-filled `sample_results` dict) instead of empty
- At each iteration: calls `bai.calculatePossibleRegretChange()` and `bai.findMaxScore()` from the BAI module, then appends a real draw from `original_results`
- Returns `(regret_list, ape_list)` at every `batch_size` pulls

**How the prior injection works:**

For **heavy prior** (`main_sweep.py`):
```python
# w binary samples drawn from Bernoulli(predicted_probability p)
priors[g][a] = list(np.random.binomial(1, p, size=w).astype(float))
# Effect: arm starts with n=w, μ̂≈p → strong prior commitment
```

For **fractional warm start** (`main_sweep_fractional.py`):
```python
# Exactly one sample with value = predicted probability (not 0 or 1)
priors[g][a] = [float(p)]
# Effect: arm starts with n=1, μ̂=p → directional nudge, CI remains wide
```

**Requires:** `Best_Agent_Identification_GGP/BestAgentIdentification.py` importable (it is imported as `bai` at the top of this file, with the BAI directory added to `sys.path`).

**Thesis:** §4.4 (both subsections)

---

#### `slurm_sweep_full_dataset/main_sweep.py`

**Role:** Entry point for the **heavy warm-start sweep** (§4.4.1, Fig 4.10). Runs one method (baseline or warm:w) for one seed and saves results.

**CLI arguments:**
```
--method        "baseline" or "warm:<weight>"  (e.g., "warm:50")
--time-limit    Wall-clock seconds for the run (default 3600)
--seed          Random seed (int, 0–4 for the 5-seed design)
--output-dir    Where to save JSON and PNG results
```

**Execution flow:**
1. Changes cwd to `Best_Agent_Identification_GGP/` and calls `bai.ludii_dataset_import()` to load the full 1085-game dataset
2. Runs a 100-pull timing probe to estimate pulls/second
3. Computes budget: `per_method_n = time_limit / secs_per_pull / 7`
4. If baseline: calls `bai.regretChangePotential()` cold
5. If warm:w: calls `ssw.get_predictions_ludii()`, builds `priors` dict (w binary samples per arm), calls `ssw.run_warm_start_rcp()`
6. Saves JSON results + PNG plots

**Where the trained model is loaded from:**
```python
model_dir = os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..', 
    'outputs', 'training_results_luddi_raw_dataset_20260422_192655_20260422_203612')
)
```
In this cleaned repo, that path resolves to `outputs/trained_models_ludii_raw/` (already present).

**How to run locally (single method, single seed):**
```bash
cd /repo/root    # IMPORTANT: must run from repo root
python slurm_sweep_full_dataset/main_sweep.py \
    --method baseline \
    --seed 0 \
    --time-limit 7200 \
    --output-dir slurm_sweep_full_dataset/results_local
```

**Produces (in output-dir):**
```
sweep_baseline_0_<timestamp>.json      ← regret and APE arrays + metadata
sweep_baseline_0_<timestamp>_regret.png
sweep_baseline_0_<timestamp>_ape.png
```

**Thesis:** §4.4.1; Fig 4.10

---

#### `slurm_sweep_full_dataset/main_sweep_fractional.py`

**Role:** Entry point for the **fractional warm-start sweep** (§4.4.2, Fig 4.11). Identical structure to `main_sweep.py` but uses the fractional prior injection (`n=1, μ̂=p`) instead of binary samples.

**CLI arguments:** Same as `main_sweep.py`, but `--method` is either `"baseline"` or `"warm"` (no weight).

**How to run:**
```bash
cd /repo/root
python slurm_sweep_full_dataset/main_sweep_fractional.py \
    --method warm \
    --seed 0 \
    --time-limit 7200 \
    --output-dir slurm_sweep_full_dataset/output_fractional/warm/seed_0
```

**Produces:**
```
sweep_fractional_warm_0_<timestamp>.json
sweep_fractional_warm_0_<timestamp>_regret.png
sweep_fractional_warm_0_<timestamp>_ape.png
```

**Thesis:** §4.4.2; Fig 4.11

---

#### `slurm_sweep_full_dataset/aggregate_all_results.py`

**Role:** Loads all JSON result files from multiple `results_<TIMESTAMP>/` directories (one per seed × method), aggregates regret and APE arrays across seeds (mean ± std), and generates publication-quality plots comparing all methods.

**CLI arguments:**
```
--base-dir    Directory containing the results_* subdirectories (default: current dir)
--out-dir     Output directory (default: <base-dir>/aggregated_output)
```

**How to run** (after running all 35 sweep jobs):
```bash
cd slurm_sweep_full_dataset
python aggregate_all_results.py --base-dir .
```

**Produces:**
```
aggregated_output/aggregated_regret.png    ← Fig 4.10 (all warm weights vs baseline)
aggregated_output/aggregated_ape.png
aggregated_output/aggregated_summary.json
aggregated_output/individual_methods_*.png
aggregated_output/best_values_achieved.png
aggregated_output/convergence_speed.png
aggregated_output/final_values_comparison.png
```

**Thesis:** §4.4.1; Fig 4.10

---

#### `slurm_sweep_full_dataset/aggregate_results.py`

**Role:** Simpler aggregation for the fractional warm-start results. Loads `output_fractional/baseline/seed_*/` and `output_fractional/warm/seed_*/`, aggregates across 5 seeds, and generates Fig 4.11.

**How to run:**
```bash
cd slurm_sweep_full_dataset
python aggregate_results.py --base-dir output_fractional
```

**Produces:**
```
output_fractional/aggregated_fractional/fractional_regret.png   ← Fig 4.11 top
output_fractional/aggregated_fractional/fractional_ape.png      ← Fig 4.11 bottom
output_fractional/aggregated_fractional/fractional_summary.json
```

**Thesis:** §4.4.2; Fig 4.11

---

#### `slurm_sweep_full_dataset/submit_all.sh`

**Role:** Master SLURM submission script for the heavy warm-start sweep (§4.4.1). Submits 7 methods × 5 seeds = 35 array jobs in parallel.

**Methods submitted:** `baseline, warm:5, warm:20, warm:50, warm:100, warm:200, warm:500`

**Before using, you MUST edit `submit_method.sh`:**
```bash
# Line to change:
PROJECT_ROOT="/home/users/g/s/gsavary/LudiiMCTSVariations"
# Change to:
PROJECT_ROOT="/your/absolute/path/to/repo"

# Also change the venv activation:
source "/home/users/g/s/gsavary/venvs/myproj/bin/activate"
# Change to:
source "/your/venv/bin/activate"
```

**How to use:**
```bash
# Preview (dry run):
bash slurm_sweep_full_dataset/submit_all.sh --dry-run

# Submit all 35 jobs:
bash slurm_sweep_full_dataset/submit_all.sh
```

Each job calls: `python main_sweep.py --method <method> --time-limit 7200 --seed $SLURM_ARRAY_TASK_ID`

Results go to timestamped directories: `slurm_sweep_full_dataset/results_<TIMESTAMP>/`

**Thesis:** §4.4.1 (execution infrastructure)

---

#### `slurm_sweep_full_dataset/submit_method.sh`

**Role:** SLURM job template for individual sweep methods. Called by `submit_all.sh` via `sbatch --array=0-4 submit_method.sh <method>`. SLURM_ARRAY_TASK_ID (0–4) is used as the random seed.

**Edit before use:** `PROJECT_ROOT` and venv path (see above).

**Thesis:** §4.4.1 (execution infrastructure)

---

#### `slurm_sweep_full_dataset/submit_fractional_all.sh`

**Role:** Master SLURM submission script for the fractional warm-start sweep (§4.4.2). Submits 2 methods × 5 seeds = 10 array jobs.

**Methods submitted:** `baseline, warm`

**Before using:** Edit `submit_fractional_method.sh` with your `PROJECT_ROOT` and venv path.

**How to use:**
```bash
bash slurm_sweep_full_dataset/submit_fractional_all.sh --dry-run
bash slurm_sweep_full_dataset/submit_fractional_all.sh
```

Results go to: `slurm_sweep_full_dataset/output_fractional/<method>/seed_<N>/`

**Thesis:** §4.4.2

---

#### `slurm_sweep_full_dataset/submit_fractional_method.sh`

**Role:** SLURM job template for fractional sweep jobs. Called by `submit_fractional_all.sh`.

Calls: `python main_sweep_fractional.py --method <method> --time-limit 7200 --seed $SLURM_ARRAY_TASK_ID --output-dir output_fractional/<method>/seed_<N>`

**Edit before use:** `PROJECT_ROOT` and venv path.

---

### Data files

---

#### `game_catalog.csv`

**Role:** Static game feature table. One row per Ludii game. Columns cover all feature categories in Table 3.4: structural (numPlayers, numCells, numVertices, numEdges, numRows, numColumns, numComponents, numPlayableSites), topological (avgNumDirections, avgNumOrthogonal, avgNumDiagonal), and boolean flags (isStochastic, isAlternating, hasHiddenInfo, isStacking, hasTrack, isVertexGame, isEdgeGame, isCellGame, hasHeuristics, isDeductionPuzzle).

**Used by:** `GenerateTestPlan.java`, `GenerateSlurmScripts.java` (Java pipeline), and Python scripts via `game_properties.csv` (which is a reformatted subset).

**Thesis:** §3.3; Table 3.4

---

#### `game_properties.csv`

**Role:** Simplified/reformatted version of `game_catalog.csv` used specifically by `parse_slurm_results.py` and `train_winrate.py` when building ML feature matrices. Column names follow the `game_*` prefix convention used in `dataset_all.csv`.

**Used by:** All Python analysis scripts that need game features.

**Thesis:** §3.5; all ML experiments (Figs 4.1–4.9)

---

#### `planned_tests_1f_timevar.csv`

**Role:** The OFAT experiment plan (2000 tests, 778 unique games, 4 time controls: 0.2s, 0.5s, 1.0s, 2.0s, 500 tests each). Each row defines one complete matchup: game, variant configuration (4 components), baseline configuration, time budget, games per matchup (100), max moves.

**Used by:** `GenerateSlurmScripts.java` (to create SLURM scripts), `RunPlannedTest.java` (to execute a test), `parse_slurm_results.py` (for metadata joining, optional).

**Thesis:** Table 4.1 (test coverage)

---

#### `planned_tests_combo_timevar.csv`

**Role:** The full-combination experiment plan (2000 tests, 841 unique games). Same structure as above but each row has all four MCTS components modified simultaneously.

**Thesis:** Table 4.1

---

#### `data/results_1f/dataset_all.csv`

**Role:** Pre-parsed OFAT experimental results. 1497 rows (1347 train, 150 test in the 90/10 split). Each row is one completed test with game features merged in. **This is the primary input for §4.2.1, §4.3.1, and §4.3.2 analyses.**

**Schema:** See `parse_slurm_results.py` section above.

**Thesis:** §4.1; all OFAT analyses

---

#### `data/results_combo/dataset_all.csv`

**Role:** Pre-parsed full-combination experimental results. 1785 rows (1606 train, 179 test). Primary input for §4.2.1 combo analyses.

**Thesis:** §4.1; all combo analyses

---

#### `data/results_combo/dataset_notimeout.csv`

**Role:** Filtered version of combo `dataset_all.csv` excluding any rows where `n_timeouts > 0`. Used as a secondary quality check.

**Thesis:** §4.2 (secondary check)

---

#### `data/ludii_raw_chunked/chunked_dataset.csv`

**Role:** The ludii_raw dataset transformed into ML-ready format: 50-trial chunks with computed `score`, `winrate`, `drawrate`, and game features joined. Produced by `train_winrate_ludii_raw.py`. **This is the input for `train_ludii_models.py` (§4.3.3).**

**Thesis:** §4.3.3; Fig 4.9; Table 4.3

---

### Pre-trained models (`outputs/trained_models_ludii_raw/`)

---

#### `best_model_ludii.joblib`

**Role:** The trained RandomForest pipeline (preprocessing + model) fitted on the ludii_raw chunked dataset. This is the model that generates the per-game-agent predictions used in the warm-start experiments (§4.4).

**Loaded by:** `small_scale_warm_start.py::get_predictions_ludii()` which is called by both `main_sweep.py` and `main_sweep_fractional.py`.

**Performance:** R²=0.7571, MSE=0.0323 on the ludii_raw test split (Table 4.3).

**Thesis:** §4.4 (warm-start predictor)

---

#### `features_ludii.json`

**Role:** Ordered list of feature names matching the columns expected by `best_model_ludii.joblib`. Required to construct the input feature vector at inference time in `get_predictions_ludii()`.

**Thesis:** §4.4

---

#### `variant_catalogue_ludii.json`

**Role:** Dictionary mapping each variant component column (`variant_select`, `variant_simulation`, `variant_backprop`, `variant_finalmove`) to its list of valid string values, used for one-hot encoding at inference time.

**Thesis:** §4.4

---

#### `best_model_info_ludii.json`

**Role:** Records which model won the competition and full metrics for all 7 models on the ludii_raw test set. Contains the values reported in Table 4.3 and §4.3.3.

**Thesis:** §4.3.3; Table 4.3

---

## 4. Section-by-section reproduction guide

### §3 — Java experiment pipeline (re-running from scratch)

This section is only needed to re-run the MCTS experiments. To just reproduce figures, skip to §4.2.

**Step 0: Compile all Java sources**
```bash
javac -cp ".:Ludii-1.3.14.jar" -d out \
    src/mcts/MCTSVariations.java \
    src/mcts/backpropagation/*.java \
    src/mcts/selection/*.java \
    src/mcts/simulation/*.java \
    src/experiments/catalog/*.java \
    src/experiments/planning/*.java
```

**Stage 1: Build game catalog** (already done — `game_catalog.csv` provided)
```bash
java -cp "out:Ludii-1.3.14.jar" experiments.catalog.BuildGameCatalog \
    --out game_catalog.csv
```

**Stage 2: Generate test plans** (already done — CSVs provided)
```bash
# OFAT:
java -cp "out:Ludii-1.3.14.jar" experiments.planning.GenerateTestPlan \
    --catalog game_catalog.csv --design ofat --n-tests 2000 \
    --time-budgets "0.2,0.5,1.0,2.0" --seed 42 --out planned_tests_1f_timevar.csv

# Combo:
java -cp "out:Ludii-1.3.14.jar" experiments.planning.GenerateTestPlan \
    --catalog game_catalog.csv --design combo --n-tests 2000 \
    --time-budgets "0.2,0.5,1.0,2.0" --seed 42 --out planned_tests_combo_timevar.csv
```

**Stage 3: Generate SLURM scripts**
```bash
java -cp "out:Ludii-1.3.14.jar" experiments.planning.GenerateSlurmScripts \
    --plan planned_tests_1f_timevar.csv \
    --catalog game_catalog.csv \
    --out-dir slurm_jobs/ \
    --project-dir $(pwd) \
    --jar Ludii-1.3.14.jar
```

**Stage 4: Submit to cluster**
```bash
bash slurm_jobs/submit_all.sh
```

**Stage 5: Parse results → datasets**
```bash
cd src/python_script
python train_winrate.py \
    --results-dir ../../slurm_jobs/results \
    --game-props ../../game_properties.csv \
    --out-dir ../../outputs/ofat_results
```

---

### §4.2 — Figures 4.1, 4.2, 4.3 (model comparisons and scatter plots)

**Prerequisites:** None (pre-parsed datasets provided in `data/`).

```bash
cd src/python_script

# OFAT → Fig 4.1 (MSE+R² bar) and Fig 4.3 left (scatter for RandomForest_MO)
python train_winrate.py \
    --dataset-in ../../data/results_1f/dataset_all.csv \
    --game-props ../../game_properties.csv \
    --out-dir ../../outputs/ofat_results

# Combo → Fig 4.2 (MSE+R² bar) and Fig 4.3 right (scatter for HistGradientBoosting)
python train_winrate.py \
    --dataset-in ../../data/results_combo/dataset_all.csv \
    --game-props ../../game_properties.csv \
    --out-dir ../../outputs/combo_results
```

**Key outputs:**
- `outputs/ofat_results/plot_comparison_all.png` → **Fig 4.1**
- `outputs/combo_results/plot_comparison_all.png` → **Fig 4.2**
- `outputs/ofat_results/plot_scatter_RandomForest_MO_all.png` → **Fig 4.3 left**
- `outputs/combo_results/plot_scatter_HistGradientBoosting_all.png` → **Fig 4.3 right**

---

### §4.3.1 — Figure 4.4 (learning curves)

```bash
cd src/python_script
python analyze_data_sufficiency.py \
    --dataset ../../data/results_1f/dataset_all.csv \
    --out-dir ../../outputs/learning_curves
```
**Output:** `outputs/learning_curves/learning_curve_mse.png` → **Fig 4.4**

---

### §4.3.1 — Figure 4.5 (feature engineering)

```bash
cd src/python_script
python feature_engineering_ludii.py \
    --input ../../data/results_1f/dataset_all.csv \
    --out-dir ../../outputs/feature_engineering
```
**Output:** `outputs/feature_engineering/plot_quick_eval_metric_comparison.png` → **Fig 4.5**

---

### §4.3.2 — Figures 4.6, 4.7, 4.8 (clustering & PCA)

```bash
cd src/python_script
python cluster_ludii_dataset.py \
    ../../data/results_combo/dataset_all.csv \
    --out-dir ../../outputs/clustering
```
**Outputs:**
- `outputs/clustering/kmeans_evaluation.png` → **Fig 4.6** (and embedded **Fig 4.7**)
- `outputs/clustering/pca_clusters.png` → **Fig 4.8**

---

### §4.3.3 — Figure 4.9 and Table 4.3 (ludii_raw robustness)

**Step 1:** Build chunked dataset *(skip if using `data/ludii_raw_chunked/chunked_dataset.csv`)*
```bash
# Requires: Best_Agent_Identification_GGP/datasets/ludii_raw/ populated
cd src/python_script
python train_winrate_ludii_raw.py
# Produces: output/luddi_raw_dataset/chunked_dataset.csv
```

**Step 2:** Train models on chunked dataset
```bash
cd src/python_script
python train_ludii_models.py ../../data/ludii_raw_chunked/chunked_dataset.csv
```
**Outputs (next to input CSV):**
- `plot_scatter_RandomForest_ludii.png` → **Fig 4.9 left**
- `plot_scatter_HistGradientBoosting_ludii.png` → **Fig 4.9 right**
- `best_model_info_ludii.json` → **Table 4.3** values

---

### §4.4.1 — Figure 4.10 (heavy warm-start sweep)

**Prerequisites:** `Best_Agent_Identification_GGP/datasets/ludii_raw/` populated (§2.4).

**On a SLURM cluster:**
```bash
# Edit submit_method.sh: set PROJECT_ROOT and venv path
nano slurm_sweep_full_dataset/submit_method.sh

bash slurm_sweep_full_dataset/submit_all.sh
# Wait for 35 jobs to complete...

cd slurm_sweep_full_dataset
python aggregate_all_results.py --base-dir .
```

**Without SLURM (local, slower):**
```bash
cd /repo/root
for method in "baseline" "warm:5" "warm:20" "warm:50" "warm:100" "warm:200" "warm:500"; do
    for seed in 0 1 2 3 4; do
        python slurm_sweep_full_dataset/main_sweep.py \
            --method "$method" --seed $seed --time-limit 7200 \
            --output-dir slurm_sweep_full_dataset/results_local
    done
done
cd slurm_sweep_full_dataset
python aggregate_all_results.py --base-dir .
```

**Output:** `slurm_sweep_full_dataset/aggregated_output/aggregated_regret.png` → **Fig 4.10**

---

### §4.4.2 — Figure 4.11 (fractional warm-start)

**Prerequisites:** Same as §4.4.1.

**On a SLURM cluster:**
```bash
# Edit submit_fractional_method.sh: set PROJECT_ROOT and venv path
nano slurm_sweep_full_dataset/submit_fractional_method.sh

bash slurm_sweep_full_dataset/submit_fractional_all.sh
# Wait for 10 jobs...

cd slurm_sweep_full_dataset
python aggregate_results.py --base-dir output_fractional
```

**Without SLURM:**
```bash
cd /repo/root
for method in "baseline" "warm"; do
    for seed in 0 1 2 3 4; do
        python slurm_sweep_full_dataset/main_sweep_fractional.py \
            --method "$method" --seed $seed --time-limit 7200 \
            --output-dir slurm_sweep_full_dataset/output_fractional/${method}/seed_${seed}
    done
done
cd slurm_sweep_full_dataset
python aggregate_results.py --base-dir output_fractional
```

**Outputs:**
- `output_fractional/aggregated_fractional/fractional_regret.png` → **Fig 4.11 top**
- `output_fractional/aggregated_fractional/fractional_ape.png` → **Fig 4.11 bottom**

---

## 5. Quick reference table

| Figure | Script | Input | Key output |
|--------|--------|-------|------------|
| Fig 4.1 | `train_winrate.py` | `data/results_1f/dataset_all.csv` | `plot_comparison_all.png` |
| Fig 4.2 | `train_winrate.py` | `data/results_combo/dataset_all.csv` | `plot_comparison_all.png` |
| Fig 4.3 | `train_winrate.py` | same as above | `plot_scatter_<Model>_all.png` |
| Fig 4.4 | `analyze_data_sufficiency.py` | `data/results_1f/dataset_all.csv` | `learning_curve_mse.png` |
| Fig 4.5 | `feature_engineering_ludii.py` | `data/results_1f/dataset_all.csv` | `plot_quick_eval_metric_comparison.png` |
| Fig 4.6–4.8 | `cluster_ludii_dataset.py` | `data/results_combo/dataset_all.csv` | `kmeans_evaluation.png`, `pca_clusters.png` |
| Fig 4.9 | `train_ludii_models.py` | `data/ludii_raw_chunked/chunked_dataset.csv` | `plot_scatter_*_ludii.png` |
| Table 4.3 | `train_ludii_models.py` | same | `best_model_info_ludii.json` |
| Fig 4.10 | `main_sweep.py` + `aggregate_all_results.py` | `datasets/ludii_raw/` (192 MB) | `aggregated_regret.png` |
| Fig 4.11 | `main_sweep_fractional.py` + `aggregate_results.py` | `datasets/ludii_raw/` (192 MB) | `fractional_regret.png`, `fractional_ape.png` |
