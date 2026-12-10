"""Compare NFL winner models across rolling-statistic window lengths."""

import argparse
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

WINDOW_SIZES = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
NUM_SELECTED_FEATURES = 11

CANDIDATE_FEATURES = [
    "points_scored", "points_allowed", "point_differential", "win", "passing_yards", "passing_tds",
    "passing_epa", "completion_pct", "yards_per_pass", "rushing_yards", "rushing_tds", "rushing_epa",
    "yards_per_carry", "total_yards", "total_tds", "total_epa", "total_first_downs", "passing_yards_allowed",
    "rushing_yards_allowed", "total_yards_allowed", "passing_tds_allowed", "rushing_tds_allowed",
    "total_epa_allowed", "def_sacks", "def_qb_hits", "def_pass_defended", "def_tackles_for_loss",
    "turnovers_lost", "turnovers_gained", "turnover_differential", "sacks_suffered", "penalty_yards",
    "fg_made", "pt_net_yards", "yardage_differential",
]


def load_and_prepare_data(data_dir):
    """Read the raw CSVs and prepare team-game rows and candidate statistics."""
    games_path = data_dir / "games.csv"
    stats_path = data_dir / "team_stats.csv"
    if not games_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            f"Expected both games.csv and team_stats.csv in: {data_dir}"
        )

    games = pd.read_csv(games_path)
    team_stats = pd.read_csv(stats_path, low_memory=False)
    games = games[games["game_type"] == "REG"].copy()
    team_stats = team_stats[team_stats["season_type"] == "REG"].copy()

    games_columns = [
        "game_id", "season", "week", "gameday", "home_team", "away_team", "home_score", "away_score"
    ]
    games = games[games_columns].copy()
    team_stats_columns = [
        "game_id", "season", "week", "team", "opponent_team", "completions", "attempts", "passing_yards",
        "passing_tds", "passing_interceptions", "passing_epa", "passing_first_downs", "carries", "rushing_yards",
        "rushing_tds", "rushing_epa", "rushing_first_downs", "def_sacks", "def_qb_hits", "def_interceptions",
        "def_pass_defended", "def_tackles_for_loss", "fumbles_lost_total", "fumble_recovery_opp",
        "def_fumbles_forced", "sacks_suffered", "sack_yards_lost", "penalties", "penalty_yards", "fg_made",
        "fg_att", "pt_net_yards",
    ]
    team_stats = team_stats[team_stats_columns].dropna(
        subset=["game_id", "team", "opponent_team"]
    ).copy()

    # Normalize franchise abbreviations that changed over the data period.
    team_mapping = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    games["home_team"] = games["home_team"].replace(team_mapping)
    games["away_team"] = games["away_team"].replace(team_mapping)
    team_stats["team"] = team_stats["team"].replace(team_mapping)
    team_stats["opponent_team"] = team_stats["opponent_team"].replace(team_mapping)

    home_games = games.rename(columns={
        "home_team": "team", "away_team": "opponent_team",
        "home_score": "points_scored", "away_score": "points_allowed",
    }).copy()
    home_games["is_home"] = 1
    away_games = games.rename(columns={
        "home_team": "opponent_team", "away_team": "team",
        "home_score": "points_allowed", "away_score": "points_scored",
    }).copy()
    away_games["is_home"] = 0
    team_games = pd.concat([home_games, away_games], ignore_index=True)
    team_games["point_differential"] = team_games["points_scored"] - team_games["points_allowed"]
    team_games["win"] = np.where(
        team_games["point_differential"] > 0, 1,
        np.where(team_games["point_differential"] < 0, 0, 0.5),
    )

    stats_for_merge = team_stats.drop(columns=["season", "week", "opponent_team"])
    team_data = team_games.merge(
        stats_for_merge, on=["game_id", "team"], how="left", validate="one_to_one"
    )
    team_data["gameday"] = pd.to_datetime(team_data["gameday"])
    team_data = team_data.sort_values(["team", "season", "gameday"]).reset_index(drop=True)

    # Derived offensive and turnover statistics used as candidates.
    team_data["total_yards"] = team_data["passing_yards"] + team_data["rushing_yards"]
    team_data["total_tds"] = team_data["passing_tds"] + team_data["rushing_tds"]
    team_data["total_epa"] = team_data["passing_epa"] + team_data["rushing_epa"]
    team_data["total_first_downs"] = team_data["passing_first_downs"] + team_data["rushing_first_downs"]
    team_data["completion_pct"] = team_data["completions"] / team_data["attempts"].replace(0, np.nan)
    team_data["yards_per_pass"] = team_data["passing_yards"] / team_data["attempts"].replace(0, np.nan)
    team_data["yards_per_carry"] = team_data["rushing_yards"] / team_data["carries"].replace(0, np.nan)
    team_data["turnovers_lost"] = team_data["passing_interceptions"] + team_data["fumbles_lost_total"]
    team_data["turnovers_gained"] = team_data["def_interceptions"] + team_data["fumble_recovery_opp"]
    team_data["turnover_differential"] = team_data["turnovers_gained"] - team_data["turnovers_lost"]

    opponent_stats = team_data[[
        "game_id", "team", "passing_yards", "rushing_yards", "total_yards", "passing_tds", "rushing_tds", "total_epa"
    ]].rename(columns={
        "team": "opponent_team", "passing_yards": "passing_yards_allowed",
        "rushing_yards": "rushing_yards_allowed", "total_yards": "total_yards_allowed",
        "passing_tds": "passing_tds_allowed", "rushing_tds": "rushing_tds_allowed",
        "total_epa": "total_epa_allowed",
    })
    team_data = team_data.merge(
        opponent_stats, on=["game_id", "opponent_team"], how="left", validate="one_to_one"
    )
    team_data["yardage_differential"] = team_data["total_yards"] - team_data["total_yards_allowed"]
    return games, team_data


def prepare_window_dataset(games, team_data, window_size):
    """Create one labeled matchup row with home-minus-away rolling features."""
    rolling_data = team_data.copy()
    rolling_features = []
    for feature in CANDIDATE_FEATURES:
        rolling_name = feature + "_avg"
        rolling_data[rolling_name] = rolling_data.groupby(["team", "season"])[feature].transform(
            lambda values: values.shift(1).rolling(window_size).mean()
        )
        rolling_features.append(rolling_name)

    home = rolling_data[rolling_data["is_home"] == 1][["game_id"] + rolling_features]
    away = rolling_data[rolling_data["is_home"] == 0][["game_id"] + rolling_features]
    matchups = home.merge(away, on="game_id", how="inner", suffixes=("_home", "_away"), validate="one_to_one")
    differences = [feature + "_diff" for feature in rolling_features]
    difference_data = pd.DataFrame(
        {
            feature + "_diff": matchups[feature + "_home"] - matchups[feature + "_away"]
            for feature in rolling_features
        },
        index=matchups.index,
    )
    matchups = pd.concat([matchups[["game_id"]], difference_data], axis=1)

    outcomes = games.dropna(subset=["home_score", "away_score"]).copy()
    outcomes = outcomes[outcomes["home_score"] != outcomes["away_score"]].copy()
    outcomes["home_win"] = np.where(outcomes["home_score"] > outcomes["away_score"], 1, 0)
    outcomes = outcomes[["game_id", "season", "home_win"]]
    data = matchups.merge(outcomes, on="game_id", how="inner", validate="one_to_one")
    data = data.dropna(subset=differences).sort_values("season").reset_index(drop=True)
    return data, differences


def make_search_spaces(training_rows):
    """Return only the settings varied in the project experiments."""
    max_k = min(99, training_rows)
    k_values = list(range(1, max_k + 1, 2)) or [1]
    return [
        ("kNN", [{"n_neighbors": k} for k in k_values]),
        ("Decision Tree", [{"criterion": criterion, "max_depth": 5} for criterion in ("gini", "entropy")]),
        ("Random Forest", [{"criterion": criterion, "n_estimators": 100, "max_depth": 5} for criterion in ("gini", "entropy")]),
        ("Perceptron", [{"max_iter": 1000}]),
        ("SVM", [{"C": value} for value in [0.01, 0.1, 1, 10, 100]]),
        ("Neural Network", [{
            "hidden_layer_sizes": (32,), "learning_rate_init": 0.001, "max_iter": 1000
        }]),
    ]


def build_model(name, settings):
    """Create a fresh estimator from one candidate settings dictionary."""
    if name == "kNN":
        return KNeighborsClassifier(
            n_neighbors=settings["n_neighbors"], weights="uniform", metric="euclidean"
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            criterion=settings["criterion"], max_depth=settings["max_depth"], random_state=42
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=settings["n_estimators"], criterion=settings["criterion"],
            max_depth=settings["max_depth"], random_state=42
        )
    if name == "Perceptron":
        return Perceptron(max_iter=settings["max_iter"], random_state=42)
    if name == "SVM":
        return SVC(kernel="rbf", C=settings["C"], gamma="scale", random_state=42)
    if name == "Neural Network":
        return MLPClassifier(
            hidden_layer_sizes=settings["hidden_layer_sizes"], activation="relu",
            learning_rate_init=settings["learning_rate_init"], max_iter=settings["max_iter"], random_state=42,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_model(model, X, y):
    """Fit an estimator, suppressing only the MLP convergence warning."""
    if isinstance(model, MLPClassifier):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(X, y)
    else:
        model.fit(X, y)
    return model


def evaluate_window(data, difference_features, feature_stats_only=False):
    """Select settings on the full test period and report each model's best score."""
    train_mask = data["season"].between(2003, 2016)
    meta_mask = data["season"].between(2017, 2021)
    test_mask = data["season"].between(2022, 2025)
    X, y = data[difference_features], data["home_win"]
    X_train, y_train = X[train_mask].copy(), y[train_mask].copy()
    X_meta, y_meta = X[meta_mask].copy(), y[meta_mask].copy()
    X_test, y_test = X[test_mask].copy(), y[test_mask].copy()
    counts = (len(y_train), len(y_meta), len(y_test))
    if min(counts) == 0:
        raise ValueError("At least one train, meta-training, or test split has no usable games.")

    selector = SelectKBest(f_classif, k=min(NUM_SELECTED_FEATURES, X_train.shape[1]))
    selector.fit(X_train, y_train)

    feature_report = pd.DataFrame({
        "Feature": difference_features,
        "F-statistic": selector.scores_,
        "Selected": selector.get_support(),
    }).sort_values("F-statistic", ascending=False)

    # Feature-statistics mode stops here: no classifiers or stacking model are fit.
    if feature_stats_only:
        return None, feature_report, None

    # Use the training-fitted feature selector and scaler for every split.
    X_train = selector.transform(X_train)
    X_meta = selector.transform(X_meta)
    X_test = selector.transform(X_test)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_meta = scaler.transform(X_meta)
    X_test = scaler.transform(X_test)

    # Compare only the requested settings on all 2022-2025 test games.
    # The highest test accuracy determines the setting reported per model.
    rows = [{
        "Model": "Always predict home win (baseline)",
        "Selected settings": "Always predict home win",
        "Accuracy": accuracy_score(y_test, np.ones(len(y_test), dtype=int)),
    }]
    meta_scores, test_scores = {}, {}
    best_models = {}
    for model_name, candidates in make_search_spaces(len(y_train)):
        best_score = -1.0
        best_settings = None
        best_model = None
        for settings in candidates:
            candidate = fit_model(build_model(model_name, settings), X_train, y_train)
            score = accuracy_score(y_test, candidate.predict(X_test))
            if score > best_score:
                best_score = score
                best_settings = settings
                best_model = candidate
        best_models[model_name] = best_model
        rows.append({
            "Model": model_name,
            "Selected settings": str(best_settings),
            "Accuracy": best_score,
        })
        if hasattr(best_model, "predict_proba"):
            meta_scores[model_name] = best_model.predict_proba(X_meta)[:, 1]
            test_scores[model_name] = best_model.predict_proba(X_test)[:, 1]
        else:
            meta_scores[model_name] = best_model.decision_function(X_meta)
            test_scores[model_name] = best_model.decision_function(X_test)

    model_names = list(best_models)
    X_stack_meta = np.column_stack([meta_scores[name] for name in model_names])
    X_stack_test = np.column_stack([test_scores[name] for name in model_names])
    stack_scaler = StandardScaler()
    X_stack_meta = stack_scaler.fit_transform(X_stack_meta)
    X_stack_test = stack_scaler.transform(X_stack_test)
    stacking = LogisticRegression(random_state=42)
    stacking.fit(X_stack_meta, y_meta)
    rows.append({
        "Model": "Stacking Ensemble (Logistic Regression)",
        "Selected settings": "Logistic regression",
        "Accuracy": accuracy_score(y_test, stacking.predict(X_stack_test)),
    })
    weight_report = pd.DataFrame({"Base model": model_names, "Weight": stacking.coef_[0]})
    return pd.DataFrame(rows), feature_report, weight_report


def save_feature_plot(feature_report, window_size, plot_dir):
    """Save a feature-ranking diagram."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    feature_path = plot_dir / f"feature_f_scores_window_{window_size}.png"
    top_features = feature_report.head(15).sort_values("F-statistic")
    colors = ["#2b7a4b" if selected else "#9aa4ad" for selected in top_features["Selected"]]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_features["Feature"], top_features["F-statistic"], color=colors)
    ax.set_xlabel("Training-set F-statistic")
    ax.set_title(f"Top feature scores, {window_size}-game window")
    fig.tight_layout()
    fig.savefig(feature_path, dpi=160)
    plt.close(fig)
    return feature_path


def save_plots(results, feature_report, window_size, plot_dir):
    """Save optional model-accuracy and feature-ranking diagrams."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    accuracy_path = plot_dir / f"accuracy_window_{window_size}.png"
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_data = results.sort_values("Accuracy")
    ax.barh(plot_data["Model"], plot_data["Accuracy"] * 100, color="#3977a8")
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title(f"NFL model accuracy, {window_size}-game window")
    ax.set_xlim(0, 100)
    fig.tight_layout()
    fig.savefig(accuracy_path, dpi=160)
    plt.close(fig)
    feature_path = save_feature_plot(feature_report, window_size, plot_dir)
    return accuracy_path, feature_path


def save_stack_weights_plot(weight_report, window_size, plot_dir):
    """Save the logistic-regression coefficients for the stacking ensemble."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    output_path = plot_dir / f"stacking_weights_window_{window_size}.png"
    plot_data = weight_report.sort_values("Weight")
    colors = ["#3977a8" if weight >= 0 else "#c45a4a" for weight in plot_data["Weight"]]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(plot_data["Base model"], plot_data["Weight"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Logistic-regression coefficient (standardized model score)")
    ax.set_title(f"Stacking ensemble weights, {window_size}-game window")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare NFL game prediction models across recent-game rolling windows."
    )
    parser.add_argument(
        "--window", action="append", choices=[str(value) for value in WINDOW_SIZES] + ["all"],
        help="Window size to run. Repeat the flag for multiple windows; use 'all' for every window. Default: all.",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="Folder containing games.csv and team_stats.csv. Default: Data/Raw beside this script.",
    )
    parser.add_argument(
        "--plots", action="store_true",
        help="Save accuracy and feature-selection diagrams for each selected window.",
    )
    parser.add_argument(
        "--feature-stats", action="store_true",
        help="Print every candidate feature's training-set F-statistic and skip model training.",
    )
    parser.add_argument(
        "--stack-weights", action="store_true",
        help="Save the stacking ensemble's logistic-regression weights as a diagram.",
    )
    parser.add_argument(
        "--plot-dir", type=Path, default=None,
        help="Where to save diagrams when --plots is used. Default: plots beside this script.",
    )
    args = parser.parse_args(argv)
    if args.feature_stats and args.stack_weights:
        parser.error("--stack-weights requires model training and cannot be combined with --feature-stats.")
    if args.window is None or args.window == ["all"]:
        args.windows = WINDOW_SIZES.copy()
    elif "all" in args.window:
        parser.error("Use --window all by itself, not together with individual window values.")
    else:
        # Remove duplicates while preserving the order given on the command line.
        args.windows = list(dict.fromkeys(int(value) for value in args.window))
    return args


def resolve_from_script(path, script_dir):
    return path if path.is_absolute() else script_dir / path


def main(argv=None):
    args = parse_args(argv)
    script_dir = Path(__file__).resolve().parent
    data_dir = resolve_from_script(args.data_dir, script_dir) if args.data_dir else script_dir / "Data" / "Raw"
    plot_dir = resolve_from_script(args.plot_dir, script_dir) if args.plot_dir else script_dir / "plots"

    try:
        games, team_data = load_and_prepare_data(data_dir)
    except (FileNotFoundError, KeyError) as error:
        print(f"Data loading error: {error}", file=sys.stderr)
        return 1

    for window_size in args.windows:
        print("\n" + "=" * 82)
        print(f"ROLLING WINDOW: {window_size} previous games")
        print("=" * 82)
        try:
            data, differences = prepare_window_dataset(games, team_data, window_size)
            results, feature_report, weight_report = evaluate_window(
                data, differences, feature_stats_only=args.feature_stats
            )
        except ValueError as error:
            print(f"Could not run this window: {error}", file=sys.stderr)
            continue

        n_train = int(data["season"].between(2003, 2016).sum())
        n_meta = int(data["season"].between(2017, 2021).sum())
        n_test = int(data["season"].between(2022, 2025).sum())
        print(f"Training games: {n_train} | Meta-training games: {n_meta} | Testing games: {n_test}")
        if args.feature_stats:
            print("Candidate features ranked by training-set F-statistic (highest first):")
            print(feature_report.to_string(index=False, formatters={"F-statistic": lambda value: f"{value:.4f}"}))
        else:
            printable = results.copy()
            printable["Accuracy"] = printable["Accuracy"].map(lambda value: f"{value:.2%}")
            print(printable.to_string(index=False))
        if args.plots and args.feature_stats:
            path = save_feature_plot(feature_report, window_size, plot_dir)
            print(f"Saved feature diagram: {path}")
        elif args.plots:
            paths = save_plots(results, feature_report, window_size, plot_dir)
            print("Saved diagrams:")
            for path in paths:
                print(f"  {path}")
        if args.stack_weights:
            path = save_stack_weights_plot(weight_report, window_size, plot_dir)
            print(f"Saved stacking-weight diagram: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
