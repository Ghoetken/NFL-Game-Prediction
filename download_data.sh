#!/usr/bin/env bash
set -euo pipefail

# Download nflverse schedules and weekly team statistics for seasons 2003-2025.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/Data/Raw"

if [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
else
    PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1 && [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python was not found. Create/activate the project .venv or install Python 3." >&2
    exit 1
fi

if ! "$PYTHON_BIN" -c "import nflreadpy" >/dev/null 2>&1; then
    echo "Installing nflreadpy with $PYTHON_BIN..."
    "$PYTHON_BIN" -m pip install nflreadpy
fi

mkdir -p "$DATA_DIR"
export ENEE436_DATA_DIR="$DATA_DIR"

"$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
import nflreadpy as nfl

seasons = list(range(2003, 2026))
data_dir = Path(os.environ["ENEE436_DATA_DIR"])
print(f"Downloading NFL schedules for {seasons[0]}-{seasons[-1]}...")
games = nfl.load_schedules(seasons=seasons).to_pandas()
print(f"Downloading weekly team statistics for {seasons[0]}-{seasons[-1]}...")
team_stats = nfl.load_team_stats(seasons=seasons, summary_level="week").to_pandas()

games_path = data_dir / "games.csv"
stats_path = data_dir / "team_stats.csv"
games.to_csv(games_path, index=False)
team_stats.to_csv(stats_path, index=False)
print(f"Saved {len(games):,} schedule rows to {games_path}")
print(f"Saved {len(team_stats):,} team-stat rows to {stats_path}")
PY
