ENEE436 NFL WINNER MODEL
=========================================

OVERVIEW
--------
ENEE436_FinalProject.py compares NFL winner-prediction models using rolling
team-statistic averages over different numbers of previous games. It prints
one accuracy report per selected window. The script uses command-line options
to select windows, locate data, and save optional diagrams.

GET THE DATA
------------
The downloader retrieves NFL schedule data and weekly team statistics for the
2003-2025 seasons through nflreadpy, the nflverse Python package. See the
nflreadpy data-loading documentation at:
https://nflreadpy.nflverse.com/api/load_functions/

The download script requires Bash and Python. It is intended for Linux, macOS,
or WSL. From the project folder, create and activate the environment, then run:

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install numpy pandas matplotlib scikit-learn nflreadpy
    bash download_data.sh

The shell script uses .venv/bin/python when that environment exists. It checks
for nflreadpy and installs it if needed. It creates Data/Raw and writes:

    Data/Raw/games.csv
    Data/Raw/team_stats.csv

The script overwrites those two CSV files if they already exist. An internet
connection is required for the download. The loader functions accept a list
of seasons and return Polars dataframes, which the script converts to pandas
before saving as CSV.

SET UP THE MODEL ENVIRONMENT
----------------------------
The downloader installs nflreadpy if needed. The model script itself reads the
saved CSVs and uses numpy, pandas, matplotlib, and scikit-learn. If you already
installed these packages in the project .venv, no additional setup is needed.

For Windows PowerShell, the model dependencies can be installed with:

    py -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install numpy pandas matplotlib scikit-learn

The .sh downloader is intended for Bash (including WSL). If using native
Windows PowerShell, run the downloader through WSL or another Bash environment.

RUN THE MODEL SCRIPT
--------------------
From the project folder, with the virtual environment activated:

    python ENEE436_FinalProject.py

With no --window option, the script runs all six rolling windows: 2, 4, 6, 8,
10, and 12 previous games. For each window, it prints the training, meta-
training, and testing game counts once in the header, followed by a table with
the baseline, six individual models, and the stacking ensemble and their
accuracies. Game counts can differ by window because longer windows require
more prior games with complete statistics.

COMMAND-LINE FLAGS
------------------
--window VALUE
    Select a rolling window. Allowed values: 2, 4, 6, 8, 10, 12, all.
    Repeat the option to run multiple windows. Default: all.

--data-dir PATH
    Folder containing games.csv and team_stats.csv. Default: Data/Raw beside
the script. Relative paths are resolved from the project folder.

--plots
    Save two PNG diagrams per selected window: model test accuracy and
    training-set feature F-statistic ranking. Off by default.

--plot-dir PATH
    Folder for diagrams when --plots is used. Default: plots beside the script.

-h, --help
    Print all options and exit.
