set -e

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn nflreadpy scikit-learn
python -c "import numpy, pandas, matplotlib, seaborn, nflreadpy, sklearn; print('Environment is ready')"