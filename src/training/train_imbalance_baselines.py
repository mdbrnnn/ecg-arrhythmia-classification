from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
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
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder, label_binarize


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    result = Path(value)
    return result if result.is_absolute() else PROJECT_ROOT / result


def load_config(config_path: str | Path) -> dict[str, Any]:
    with project_path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_arrays(config: dict[str, Any], experiment: str):
    processed = project_path(config["input"]["processed_dir"])
    split_dir = project_path(config["input"]["split_root"]) / experiment
    required = [
        processed / "beats.npy",
        processed / "labels.npy",
        processed / "record_ids.npy",
        processed / "patient_ids.npy",
        split_dir / "train_indices.npy",
        split_dir / "validation_indices.npy",
        split_dir / "test_indices.npy",
        split_dir / "split_report.json",
    ]
    missing = [str(item) for item in required if not item.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    beats = np.load(processed / "beats.npy", mmap_mode="r")
    labels = np.load(processed / "labels.npy", allow_pickle=True).astype(str)
    records = np.load(processed / "record_ids.npy", allow_pickle=True).astype(str)
    patients = np.load(processed / "patient_ids.npy", allow_pickle=True).astype(str)
    split_report = json.loads(
        (split_dir / "split_report.json").read_text(encoding="utf-8")
    )
    indices = {
        name: np.load(split_dir / f"{name}_indices.npy")
        for name in ("train", "validation", "test")
    }
    return beats, labels, records, patients, split_report["classes"], indices


def class_counts(y: np.ndarray, encoder: LabelEncoder) -> dict[str, int]:
    counts = Counter(y.tolist())
    return {
        str(name): int(counts.get(index, 0))
        for index, name in enumerate(encoder.classes_)
    }


def manual_class_weights(
    y: np.ndarray,
    encoder: LabelEncoder,
    config: dict[str, Any],
) -> tuple[dict[int, float], dict[str, float]]:
    counts = np.bincount(y, minlength=len(encoder.classes_)).astype(float)
    if np.any(counts == 0):
        missing = encoder.classes_[counts == 0].tolist()
        raise ValueError(f"Training data is missing classes: {missing}")
    cfg = config["training"]["manual_weights"]
    maximum_count = float(counts.max())
    weights = np.power(maximum_count / counts, float(cfg["power"]))
    weights = np.clip(
        weights,
        float(cfg["minimum"]),
        float(cfg["maximum"]),
    )
    numeric = {index: float(value) for index, value in enumerate(weights)}
    named = {
        str(encoder.classes_[index]): float(value)
        for index, value in enumerate(weights)
    }
    return numeric, named


def oversampling_targets(
    y: np.ndarray,
    encoder: LabelEncoder,
    config: dict[str, Any],
) -> tuple[dict[int, int], dict[str, int]]:
    counts = np.bincount(y, minlength=len(encoder.classes_))
    majority_count = int(counts.max())
    cfg = config["training"]["oversampling"]
    fractions = {str(k): float(v) for k, v in cfg["target_fraction"].items()}
    cap = int(cfg["maximum_target_per_class"])
    numeric: dict[int, int] = {}
    named: dict[str, int] = {}
    for index, label in enumerate(encoder.classes_):
        fraction = fractions.get(str(label))
        if fraction is None:
            continue
        target = min(cap, int(round(majority_count * fraction)))
        target = max(int(counts[index]), target)
        if target > int(counts[index]):
            numeric[index] = target
            named[str(label)] = target
    if not numeric:
        raise ValueError("Oversampling strategy did not increase any class.")
    return numeric, named


def build_random_forest(
    config: dict[str, Any],
    seed: int,
    class_weight,
) -> RandomForestClassifier:
    cfg = config["training"]["random_forest"]
    return RandomForestClassifier(
        n_estimators=int(cfg["n_estimators"]),
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        max_features=cfg["max_features"],
        n_jobs=int(cfg["n_jobs"]),
        class_weight=class_weight,
        random_state=seed,
    )


def prepare_method(
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    encoder: LabelEncoder,
    config: dict[str, Any],
    seed: int,
):
    before = class_counts(y_train, encoder)
    details: dict[str, Any] = {
        "method": method,
        "class_counts_before": before,
        "sampler": None,
        "class_weights": None,
    }

    if method == "rf_balanced_subsample":
        model = build_random_forest(config, seed, "balanced_subsample")
        return model, x_train, y_train, details

    if method == "rf_manual_weights":
        numeric_weights, named_weights = manual_class_weights(
            y_train, encoder, config
        )
        details["class_weights"] = named_weights
        model = build_random_forest(config, seed, numeric_weights)
        return model, x_train, y_train, details

    if method == "balanced_random_forest":
        cfg = config["training"]["random_forest"]
        model = BalancedRandomForestClassifier(
            n_estimators=int(cfg["n_estimators"]),
            min_samples_leaf=int(cfg["min_samples_leaf"]),
            max_features=cfg["max_features"],
            n_jobs=int(cfg["n_jobs"]),
            sampling_strategy="all",
            replacement=True,
            bootstrap=False,
            class_weight=None,
            random_state=seed,
        )
        details["sampler"] = "internal balanced bootstrap per tree"
        return model, x_train, y_train, details

    targets_numeric, targets_named = oversampling_targets(
        y_train, encoder, config
    )
    if method == "random_oversampling_rf":
        sampler = RandomOverSampler(
            sampling_strategy=targets_numeric,
            random_state=seed,
        )
        details["sampler"] = {
            "name": "RandomOverSampler",
            "targets": targets_named,
        }
    elif method == "smote_rf":
        smallest_targeted = min(
            int(np.sum(y_train == class_index))
            for class_index in targets_numeric
        )
        max_k = int(config["training"]["smote"]["maximum_k_neighbors"])
        k_neighbors = min(max_k, smallest_targeted - 1)
        if k_neighbors < 1:
            raise ValueError("SMOTE needs at least two Train samples per target class.")
        sampler = SMOTE(
            sampling_strategy=targets_numeric,
            k_neighbors=k_neighbors,
            random_state=seed,
        )
        details["sampler"] = {
            "name": "SMOTE",
            "targets": targets_named,
            "k_neighbors": k_neighbors,
        }
    else:
        raise ValueError(f"Unknown imbalance method: {method}")

    # This function receives Train only. Validation/Test never enter fit_resample.
    x_resampled, y_resampled = sampler.fit_resample(x_train, y_train)
    x_resampled = np.asarray(x_resampled, dtype=np.float32)
    y_resampled = np.asarray(y_resampled, dtype=np.int64)
    details["class_counts_after"] = class_counts(y_resampled, encoder)
    details["rows_before"] = int(len(y_train))
    details["rows_after"] = int(len(y_resampled))
    model = build_random_forest(config, seed, None)
    return model, x_resampled, y_resampled, details


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    encoder: LabelEncoder,
) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    numeric_classes = np.arange(len(encoder.classes_))
    cm = confusion_matrix(y_true, y_pred, labels=numeric_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=numeric_classes,
        zero_division=0,
    )
    binary = label_binarize(y_true, classes=numeric_classes)
    pr_auc, roc_auc = [], []
    for index in numeric_classes:
        if len(np.unique(binary[:, index])) < 2:
            pr_auc.append(float("nan"))
            roc_auc.append(float("nan"))
        else:
            pr_auc.append(
                float(average_precision_score(binary[:, index], probabilities[:, index]))
            )
            roc_auc.append(
                float(roc_auc_score(binary[:, index], probabilities[:, index]))
            )

    per_class: list[dict[str, Any]] = []
    for index, label in enumerate(encoder.classes_):
        tp = int(cm[index, index])
        fn = int(cm[index, :].sum() - tp)
        fp = int(cm[:, index].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_class.append(
            {
                "class": str(label),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "specificity": float(tn / max(tn + fp, 1)),
                "f1": float(f1[index]),
                "support": int(support[index]),
                "pr_auc_ovr": pr_auc[index],
                "roc_auc_ovr": roc_auc[index],
            }
        )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_pr_auc_ovr": float(np.nanmean(pr_auc)),
        "macro_roc_auc_ovr": float(np.nanmean(roc_auc)),
    }
    return metrics, per_class, cm


def save_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        ax=ax,
    )
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def guardrail_status(
    per_class: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    lookup = {row["class"]: row for row in per_class}
    required_recalls = config["selection"]["recall_guardrails"]
    checks: dict[str, bool] = {}
    for label, threshold in required_recalls.items():
        checks[f"recall_{label}"] = (
            label in lookup and lookup[label]["recall"] >= float(threshold)
        )
    if "V" in lookup:
        checks["f1_V"] = lookup["V"]["f1"] >= float(
            config["selection"]["minimum_v_f1"]
        )
    return {
        "checks": checks,
        "all_passed": bool(checks) and all(checks.values()),
    }


def align_probabilities(
    model,
    probabilities: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    aligned = np.zeros((len(probabilities), n_classes), dtype=np.float64)
    for source_column, class_index in enumerate(model.classes_):
        aligned[:, int(class_index)] = probabilities[:, source_column]
    return aligned


def train_one(
    method: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    y_eval: np.ndarray,
    eval_indices: np.ndarray,
    records: np.ndarray,
    patients: np.ndarray,
    encoder: LabelEncoder,
    config: dict[str, Any],
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    method_dir = output_dir / method
    method_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 70}\n{method}\n{'=' * 70}")
    start = time.perf_counter()
    model, fit_x, fit_y, sampling_report = prepare_method(
        method, x_train, y_train, encoder, config, seed
    )
    print(f"Fit rows: {len(fit_y):,}")
    model.fit(fit_x, fit_y)
    y_pred = model.predict(x_eval)
    probabilities = align_probabilities(
        model,
        model.predict_proba(x_eval),
        len(encoder.classes_),
    )
    metrics, per_class, cm = evaluate(
        y_eval, y_pred, probabilities, encoder
    )
    elapsed = time.perf_counter() - start
    metrics["runtime_seconds"] = float(elapsed)
    guardrails = guardrail_status(per_class, config)

    joblib.dump(model, method_dir / "model.joblib", compress=3)
    pd.DataFrame(per_class).to_csv(
        method_dir / "per_class_metrics.csv", index=False
    )
    save_confusion_matrix(
        cm, encoder.classes_.tolist(), method_dir / "confusion_matrix.png"
    )
    prediction_table = pd.DataFrame(
        {
            "row_index": eval_indices,
            "record_id": records[eval_indices],
            "patient_id": patients[eval_indices],
            "true_label": encoder.inverse_transform(y_eval),
            "predicted_label": encoder.inverse_transform(y_pred),
        }
    )
    for class_index, label in enumerate(encoder.classes_):
        prediction_table[f"probability_{label}"] = probabilities[:, class_index]
    prediction_table.to_csv(method_dir / "predictions.csv", index=False)
    (method_dir / "sampling_report.json").write_text(
        json.dumps(sampling_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (method_dir / "metrics.json").write_text(
        json.dumps(
            {
                "overall": metrics,
                "guardrails": guardrails,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    class_lookup = {row["class"]: row for row in per_class}
    result = {
        "method": method,
        **metrics,
        "recall_S": class_lookup.get("S", {}).get("recall", float("nan")),
        "f1_S": class_lookup.get("S", {}).get("f1", float("nan")),
        "recall_F": class_lookup.get("F", {}).get("recall", float("nan")),
        "f1_F": class_lookup.get("F", {}).get("f1", float("nan")),
        "f1_V": class_lookup.get("V", {}).get("f1", float("nan")),
        "guardrails_passed": guardrails["all_passed"],
    }
    print(
        f"Macro F1={metrics['macro_f1']:.4f} | "
        f"Balanced Acc={metrics['balanced_accuracy']:.4f} | "
        f"Recall S={result['recall_S']:.4f} | Recall F={result['recall_F']:.4f}"
    )
    return result


def select_best(
    results: pd.DataFrame,
    config: dict[str, Any],
) -> dict[str, Any]:
    metric = str(config["training"]["selection_metric"])
    passing = results[results["guardrails_passed"] == True]  # noqa: E712
    if len(passing):
        candidates = passing
        reason = "highest Macro F1 among methods passing all guardrails"
    else:
        candidates = results
        reason = "no method passed all guardrails; highest Macro F1 selected"
    best = candidates.sort_values(
        [metric, "balanced_accuracy", "macro_pr_auc_ovr"],
        ascending=False,
    ).iloc[0]
    return {
        "best_method": str(best["method"]),
        "selection_metric": metric,
        "selection_value": float(best[metric]),
        "reason": reason,
        "guardrails_passed": bool(best["guardrails_passed"]),
        "test_was_used_for_selection": False,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare imbalance treatments for MIT-BIH baseline models."
    )
    parser.add_argument("--config", default="configs/phase06_imbalance.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--stage", choices=["develop", "final"], default="develop")
    parser.add_argument(
        "--method",
        default=None,
        help="Optional method override; mainly useful for the final stage.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    experiment = args.experiment or config["training"]["experiment"]
    beats, labels, records, patients, classes, indices = load_arrays(
        config, experiment
    )
    encoder = LabelEncoder()
    encoder.fit(classes)
    seed = int(config["training"]["random_seed"])

    output_dir = (
        project_path(config["output"]["root"]) / experiment / args.stage
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "develop":
        fit_indices = indices["train"]
        eval_indices = indices["validation"]
        methods = (
            [args.method]
            if args.method
            else list(config["training"]["methods"])
        )
    else:
        fit_indices = np.sort(
            np.concatenate([indices["train"], indices["validation"]])
        )
        eval_indices = indices["test"]
        selection_path = (
            project_path(config["output"]["root"])
            / experiment
            / "develop"
            / "selection.json"
        )
        if args.method:
            methods = [args.method]
        elif selection_path.exists():
            methods = [
                json.loads(selection_path.read_text(encoding="utf-8"))[
                    "best_method"
                ]
            ]
        else:
            raise FileNotFoundError(
                "Run the develop stage first or provide --method."
            )

    x_train = np.asarray(beats[fit_indices], dtype=np.float32)
    y_train = encoder.transform(labels[fit_indices])
    x_eval = np.asarray(beats[eval_indices], dtype=np.float32)
    y_eval = encoder.transform(labels[eval_indices])

    rows = []
    for method in methods:
        rows.append(
            train_one(
                method=method,
                x_train=x_train,
                y_train=y_train,
                x_eval=x_eval,
                y_eval=y_eval,
                eval_indices=eval_indices,
                records=records,
                patients=patients,
                encoder=encoder,
                config=config,
                output_dir=output_dir,
                seed=seed,
            )
        )

    results = pd.DataFrame(rows).sort_values(
        ["macro_f1", "balanced_accuracy", "macro_pr_auc_ovr"],
        ascending=False,
    )
    results.to_csv(output_dir / "all_imbalance_metrics.csv", index=False)
    if args.stage == "develop":
        selection = select_best(results, config)
        selection["experiment"] = experiment
        selection["selection_set"] = "validation"
        (output_dir / "selection.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSelection: {selection}")
        print("Test remains untouched by this imbalance comparison.")
    else:
        print("\nFinal Test evaluation completed once for the selected method.")


if __name__ == "__main__":
    main()

