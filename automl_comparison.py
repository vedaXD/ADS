from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from lazypredict.Supervised import LazyClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
RESULTS_PATH = ROOT / "automl_results.json"
REPORT_PATH = ROOT / "automl_report.md"
SEED = 42


def to_serializable(value):
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_serializable(v) for v in value]
    if isinstance(value, tuple):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def load_dataset():
    data = load_breast_cancer(as_frame=True)
    features = data.data
    target = data.target
    return features, target, data


def evaluate_predictions(y_true, y_pred, y_prob):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def run_lazypredict(X_train, X_test, y_train, y_test):
    clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
    models_df, _ = clf.fit(X_train, X_test, y_train, y_test)

    best_name = models_df.sort_values(
        by=["Accuracy", "Balanced Accuracy"], ascending=False
    ).index[0]
    metrics = {
        "accuracy": round(float(models_df.loc[best_name, "Accuracy"]), 4),
        "balanced_accuracy": round(
            float(models_df.loc[best_name, "Balanced Accuracy"]), 4
        ),
        "f1_weighted": round(float(models_df.loc[best_name, "F1 Score"]), 4),
    }

    return {
        "tool": "LazyPredict",
        "best_model": best_name,
        "metrics": metrics,
        "top_models": (
            models_df.sort_values(by="Accuracy", ascending=False)
            .head(5)
            .reset_index()
            .rename(columns={"index": "model"})
            .to_dict(orient="records")
        ),
        "model_repr": "LazyPredict returns leaderboard metrics rather than a reusable fitted estimator object.",
    }


def build_optuna_model(trial: optuna.Trial):
    model_name = trial.suggest_categorical(
        "model_name", ["logistic_regression", "random_forest", "extra_trees"]
    )

    if model_name == "logistic_regression":
        c_value = trial.suggest_float("lr_c", 1e-3, 10.0, log=True)
        max_iter = trial.suggest_int("lr_max_iter", 300, 1200)
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=c_value,
                        max_iter=max_iter,
                        solver="liblinear",
                        random_state=SEED,
                    ),
                ),
            ]
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int("rf_n_estimators", 100, 500),
            max_depth=trial.suggest_int("rf_max_depth", 2, 20),
            min_samples_split=trial.suggest_int("rf_min_samples_split", 2, 12),
            min_samples_leaf=trial.suggest_int("rf_min_samples_leaf", 1, 6),
            random_state=SEED,
            n_jobs=1,
        )

    return ExtraTreesClassifier(
        n_estimators=trial.suggest_int("et_n_estimators", 100, 500),
        max_depth=trial.suggest_int("et_max_depth", 2, 20),
        min_samples_split=trial.suggest_int("et_min_samples_split", 2, 12),
        min_samples_leaf=trial.suggest_int("et_min_samples_leaf", 1, 6),
        random_state=SEED,
        n_jobs=1,
    )


def run_optuna(X_train, X_test, y_train, y_test):
    def objective(trial: optuna.Trial):
        model = build_optuna_model(trial)
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        return scores.mean()

    sampler = optuna.samplers.TPESampler(seed=SEED)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=15, show_progress_bar=False)

    best_model = build_optuna_model(study.best_trial)
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred

    metrics = evaluate_predictions(y_test, y_pred, y_prob)
    metrics["cv_accuracy"] = round(float(study.best_value), 4)

    return {
        "tool": "Optuna",
        "best_model": study.best_trial.params["model_name"],
        "metrics": metrics,
        "best_params": {
            key: value
            for key, value in study.best_trial.params.items()
            if key != "model_name"
        },
        "n_trials": len(study.trials),
        "model_repr": str(best_model),
    }


def run_randomized_search(X_train, X_test, y_train, y_test):
    search = RandomizedSearchCV(
        estimator=RandomForestClassifier(random_state=SEED),
        param_distributions={
            "n_estimators": np.arange(100, 501, 50),
            "max_depth": np.arange(2, 21),
            "min_samples_split": np.arange(2, 13),
            "min_samples_leaf": np.arange(1, 7),
            "criterion": ["gini", "entropy", "log_loss"],
        },
        n_iter=15,
        cv=5,
        scoring="accuracy",
        random_state=SEED,
        n_jobs=1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    metrics = evaluate_predictions(y_test, y_pred, y_prob)
    metrics["cv_accuracy"] = round(float(search.best_score_), 4)

    return {
        "tool": "RandomizedSearchCV",
        "best_model": best_model.__class__.__name__,
        "metrics": metrics,
        "best_params": search.best_params_,
        "n_candidates_tested": 15,
        "model_repr": str(best_model),
    }


def make_report(dataset_info, results):
    lines = [
        "# AutoML Comparison Report",
        "",
        "## Dataset",
        f"- Name: {dataset_info['name']}",
        f"- Samples: {dataset_info['samples']}",
        f"- Features: {dataset_info['features']}",
        f"- Target classes: {dataset_info['classes']}",
        "",
        "## Tools Chosen",
        "- LazyPredict: quick baseline model selection across many classic classifiers.",
        "- Optuna: hyperparameter optimization using Bayesian/TPE search.",
        "- RandomizedSearchCV: automated hyperparameter search using random sampling.",
        "",
        "## Results",
    ]

    for item in results:
        lines.extend(
            [
                f"### {item['tool']}",
                f"- Best model: {item['best_model']}",
                f"- Metrics: {json.dumps(item['metrics'])}",
                "",
            ]
        )

    ranked = sorted(
        results,
        key=lambda x: (
            x["metrics"].get("accuracy", -math.inf),
            x["metrics"].get("roc_auc", -math.inf),
        ),
        reverse=True,
    )
    winner = ranked[0]
    lines.extend(
        [
            "## Best Performer",
            (
                f"- {winner['tool']} with {winner['best_model']} "
                f"achieved the strongest test accuracy of {winner['metrics']['accuracy']}."
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    X, y, data = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    dataset_info = {
        "name": "Breast Cancer Wisconsin (Diagnostic)",
        "samples": int(X.shape[0]),
        "features": int(X.shape[1]),
        "classes": list(map(str, data.target_names)),
    }

    runners = [run_lazypredict, run_optuna, run_randomized_search]
    results = []

    for runner in runners:
        start = time.perf_counter()
        result = runner(X_train, X_test, y_train, y_test)
        result["runtime_seconds"] = round(time.perf_counter() - start, 2)
        results.append(result)

    payload = to_serializable({"dataset": dataset_info, "results": results})
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(make_report(dataset_info, payload["results"]), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    print(f"\nSaved report to: {REPORT_PATH}")
    print(f"Saved raw results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
