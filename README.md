# ENEE436 Script Quick Start

## Setup

Open a Linux, WSL, or macOS terminal in the folder containing `ENEE436_FinalProject.py` and `download_data.sh`.

Create the Python environment and install the model dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib scikit-learn
```

Download the CSV files:

```bash
bash download_data.sh
```

The downloader saves `games.csv` and `team_stats.csv` under `Data/Raw/`. It uses `.venv/bin/python` when available and installs `nflreadpy` if needed. An internet connection is required.

## Run

```bash
python ENEE436_FinalProject.py
```

By default, this runs all rolling windows and prints a model-accuracy table for each. The training, meta-training, and testing game counts appear once in each window heading.

## Options

- `--window VALUE`: Run `2`, `4`, `6`, `8`, `10`, or `12`; use `all` for all windows. Repeat the flag to choose multiple windows. Default: all.
- `--feature-stats`: Print all candidate features’ F-statistics, highest first, and skip classifier training. Scores are calculated from the training set only. Can be combined with `--window` and `--plots`.
- `--plots`: Save diagrams under `plots/`. Normal mode saves accuracy and feature-ranking plots; with `--feature-stats`, it saves only the feature-ranking plot.
- `--data-dir PATH`: Read `games.csv` and `team_stats.csv` from another folder instead of `Data/Raw/`.
- `--plot-dir PATH`: Choose a different folder for saved diagrams.
- `-h`, `--help`: Show all options.
