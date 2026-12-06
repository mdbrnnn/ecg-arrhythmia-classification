from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import LinearSVC


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def path(value: str | Path) -> Path:
    result = Path(value)
    return result if result.is_absolute() else PROJECT_ROOT / result


def load_config(value: str | Path) -> dict[str, Any]:
    with path(value).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data(config: dict[str, Any], experiment: str):
    processed = path(config["input"]["processed_dir"])
    split_dir = path(config["split"]["output_root"]) / experiment
    beats = np.load(processed / "beats.npy", mmap_mode="r")
    labels = np.load(processed / "labels.npy", allow_pickle=True).astype(str)
    records = np.load(processed / "record_ids.npy", allow_pickle=True).astype(str)
    patients = np.load(processed / "patient_ids.npy", allow_pickle=True).astype(str)
    report = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    indices = {
        name: np.load(split_dir / f"{name}_indices.npy")
        for name in ["train", "validation", "test"]
    }
    return beats, labels, records, patients, report["classes"], indices


def build_model(name: str, config: dict[str, Any], seed: int):
    training = config["training"]
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logistic_regression":
        cfg = training["logistic_regression"]
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=float(cfg["C"]),
                        max_iter=int(cfg["max_iter"]),
                        class_weight="balanced",
                        solver="lbfgs",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "linear_svm":
        cfg = training["linear_svm"]
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LinearSVC(
                        C=float(cfg["C"]),
                        max_iter=int(cfg["max_iter"]),
                        class_weight="balanced",
                        dual="auto",
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "random_forest":
        cfg = training["random_forest"]
        return RandomForestClassifier(
            n_estimators=int(cfg["n_estimators"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features=cfg["max_features"],
            n_jobs=int(cfg["n_jobs"]),
            class_weight="balanced_subsample",
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


def score_matrix(model, x: np.ndarray, n_classes: int) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)
    else:
        scores = model.decision_function(x)
        if scores.ndim == 1:
            scores = np.column_stack([-scores, scores])
        scores = scores - np.max(scores, axis=1, keepdims=True)
        scores = np.exp(scores)
        scores /= np.sum(scores, axis=1, keepdims=True)
    if scores.shape[1] != n_classes:
        raise ValueError(f"Expected {n_classes} score columns, got {scores.shape}")
    return scores


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    labels = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        specificity = tn / max(tn + fp, 1)
        per_class.append(
            {
                "class": name,
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "specificity": float(specificity),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )

    y_binary = label_binarize(y_true, classes=labels)
    pr_values, roc_values = [], []
    for i in labels:
        if len(np.unique(y_binary[:, i])) < 2:
            pr_values.append(float("nan"))
            roc_values.append(float("nan"))
        else:
            pr_values.append(float(average_precision_score(y_binary[:, i], scores[:, i])))
            roc_values.append(float(roc_auc_score(y_binary[:, i], scores[:, i])))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_pr_auc_ovr": float(np.nanmean(pr_values)),
        "macro_roc_auc_ovr": float(np.nanmean(roc_values)),
    }
    for i, item in enumerate(per_class):
        item["pr_auc_ovr"] = pr_values[i]
        item["roc_auc_ovr"] = roc_values[i]
    return metrics, per_class, cm


def save_confusion_matrix(cm: np.ndarray, classes: list[str], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes,
                yticklabels=classes, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def fit_and_evaluate(
    model_name: str,
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    eval_indices: np.ndarray,
    records: np.ndarray,
    patients: np.ndarray,
    encoder: LabelEncoder,
    output_dir: Path,
) -> dict[str, float]:
    model_dir = output_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nTraining {model_name} ...")
    model.fit(x_train, y_train)
    predicted = model.predict(x_eval)
    scores = score_matrix(model, x_eval, len(encoder.classes_))
    metrics, per_class, cm = evaluate(
        y_eval, predicted, scores, encoder.classes_.tolist()
    )
    joblib.dump(model, model_dir / "model.joblib")
    pd.DataFrame(per_class).to_csv(model_dir / "per_class_metrics.csv", index=False)
    save_confusion_matrix(cm, encoder.classes_.tolist(), model_dir / "confusion_matrix.png")

    prediction_table = pd.DataFrame(
        {
            "row_index": eval_indices,
            "record_id": records[eval_indices],
            "patient_id": patients[eval_indices],
            "true_label": encoder.inverse_transform(y_eval),
            "predicted_label": encoder.inverse_transform(predicted),
        }
    )
    for i, class_name in enumerate(encoder.classes_):
        prediction_table[f"score_{class_name}"] = scores[:, i]
    prediction_table.to_csv(model_dir / "predictions.csv", index=False)
    (model_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(
        f"{model_name}: macro_F1={metrics['macro_f1']:.4f}, "
        f"balanced_acc={metrics['balanced_accuracy']:.4f}, "
        f"PR-AUC={metrics['macro_pr_auc_ovr']:.4f}"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase06.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--stage", choices=["develop", "final"], default="develop")
    parser.add_argument("--model", default=None, help="Required only to override final selection.")
    args = parser.parse_args()

    config = load_config(args.config)
    training = config["training"]
    experiment = args.experiment or training["experiment"]
    beats, labels, records, patients, classes, indices = load_data(config, experiment)
    encoder = LabelEncoder()
    encoder.fit(classes)
    seed = int(training["random_seed"])
    output_dir = path(training["output_root"]) / experiment / args.stage
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "develop":
        train_indices = indices["train"]
        eval_indices = indices["validation"]
        model_names = list(training["models"])
    else:
        train_indices = np.sort(np.concatenate([indices["train"], indices["validation"]]))
        eval_indices = indices["test"]
        selection_path = path(training["output_root"]) / experiment / "develop" / "selection.json"
        if args.model:
            model_names = [args.model]
        elif selection_path.exists():
            model_names = [json.loads(selection_path.read_text())["best_model"]]
        else:
            raise FileNotFoundError(
                "Run --stage develop first or supply --model for the final stage."
            )

    x_train = np.asarray(beats[train_indices], dtype=np.float32)
    x_eval = np.asarray(beats[eval_indices], dtype=np.float32)
    y_train = encoder.transform(labels[train_indices])
    y_eval = encoder.transform(labels[eval_indices])

    rows = []
    for name in model_names:
        model = build_model(name, config, seed)
        metrics = fit_and_evaluate(
            name, model, x_train, y_train, x_eval, y_eval, eval_indices,
            records, patients, encoder, output_dir
        )
        rows.append({"model": name, **metrics})

    results = pd.DataFrame(rows).sort_values(
        training["selection_metric"], ascending=False
    )
    results.to_csv(output_dir / "all_metrics.csv", index=False)
    if args.stage == "develop":
        selection = {
            "experiment": experiment,
            "selection_set": "validation",
            "selection_metric": training["selection_metric"],
            "best_model": str(results.iloc[0]["model"]),
            "best_value": float(results.iloc[0][training["selection_metric"]]),
            "test_was_evaluated": False,
        }
        (output_dir / "selection.json").write_text(
            json.dumps(selection, indent=2), encoding="utf-8"
        )
        print(f"\nSelected on validation: {selection}")
        print("Test remains untouched. Review validation results before --stage final.")
    else:
        print("\nFinal test evaluation completed. Do not tune using these results.")


if __name__ == "__main__":
    main()

