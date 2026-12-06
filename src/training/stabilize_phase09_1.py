from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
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
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.models.cnn1d import ECGCNN1D


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path) -> dict[str, Any]:
    with project_path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(requested: str) -> torch.device:
    requested = requested.lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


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
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Phase 9.1 cannot start because required project data are missing:\n"
            + "\n".join(missing)
        )

    beats = np.load(processed / "beats.npy", mmap_mode="r")
    labels = np.load(processed / "labels.npy", allow_pickle=True).astype(str)
    records = np.load(processed / "record_ids.npy", allow_pickle=True).astype(str)
    patients = np.load(processed / "patient_ids.npy", allow_pickle=True).astype(str)
    report = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    indices = {
        name: np.load(split_dir / f"{name}_indices.npy")
        for name in ("train", "validation", "test")
    }
    return beats, labels, records, patients, report["classes"], indices


class BeatDataset(Dataset):
    def __init__(self, beats: np.ndarray, labels: np.ndarray, indices: np.ndarray):
        self.beats = beats
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        row = int(self.indices[item])
        signal = np.asarray(self.beats[row], dtype=np.float32).copy()
        return (
            torch.from_numpy(signal).unsqueeze(0),
            torch.tensor(int(self.labels[row]), dtype=torch.long),
            row,
        )


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 1.0):
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        loss = ((1.0 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


def calculate_class_weights(
    labels: np.ndarray,
    train_indices: np.ndarray,
    num_classes: int,
    power: float,
    maximum: float,
) -> np.ndarray:
    counts = np.bincount(labels[train_indices], minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Training split is missing class indices: {np.flatnonzero(counts == 0).tolist()}")
    weights = np.power(counts.max() / counts, float(power))
    weights = np.minimum(weights, float(maximum))
    weights /= weights.mean()
    return weights.astype(np.float32)


def build_loaders(
    beats: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    eval_indices: np.ndarray,
    config: dict[str, Any],
):
    common = {
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": int(config["training"]["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        BeatDataset(beats, labels, train_indices),
        shuffle=True,
        drop_last=False,
        **common,
    )
    eval_loader = DataLoader(
        BeatDataset(beats, labels, eval_indices),
        shuffle=False,
        drop_last=False,
        **common,
    )
    return train_loader, eval_loader


def build_model(num_classes: int, config: dict[str, Any], device: torch.device) -> nn.Module:
    cfg = config["model"]
    return ECGCNN1D(
        num_classes=num_classes,
        channels=cfg["channels"],
        kernel_sizes=cfg["kernel_sizes"],
        dropout=float(cfg["dropout"]),
    ).to(device)


def build_loss(
    strategy: str,
    labels: np.ndarray,
    train_indices: np.ndarray,
    num_classes: int,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, float]]:
    if strategy == "standard_ce":
        return nn.CrossEntropyLoss(), {}

    if strategy == "weighted_ce_sqrt":
        values = calculate_class_weights(
            labels,
            train_indices,
            num_classes,
            float(config["imbalance"]["weighted_ce_power"]),
            float(config["imbalance"]["weighted_ce_maximum"]),
        )
        return nn.CrossEntropyLoss(weight=torch.tensor(values, device=device)), {
            str(i): float(v) for i, v in enumerate(values)
        }

    if strategy == "mild_focal":
        values = calculate_class_weights(
            labels,
            train_indices,
            num_classes,
            float(config["imbalance"]["focal_alpha_power"]),
            float(config["imbalance"]["focal_alpha_maximum"]),
        )
        loss = FocalLoss(
            alpha=torch.tensor(values, device=device),
            gamma=float(config["imbalance"]["focal_gamma"]),
        )
        return loss, {str(i): float(v) for i, v in enumerate(values)}

    raise ValueError(f"Unknown Phase 9.1 strategy: {strategy}")


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for signals, targets, _ in loader:
        signals = signals.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(signals)
            loss = loss_fn(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch = len(targets)
        total_loss += float(loss.item()) * batch
        n += batch
    return total_loss / max(n, 1)


def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool):
    model.eval()
    ys, probs, rows = [], [], []
    with torch.inference_mode():
        for signals, targets, row_indices in loader:
            signals = signals.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(signals)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            ys.append(targets.numpy())
            rows.append(row_indices.numpy())
    return np.concatenate(ys), np.concatenate(probs), np.concatenate(rows)


def evaluate(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]):
    y_pred = probabilities.argmax(axis=1)
    classes = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    binary = label_binarize(y_true, classes=classes)
    pr_auc, roc_auc = [], []
    for i in classes:
        if len(np.unique(binary[:, i])) < 2:
            pr_auc.append(float("nan"))
            roc_auc.append(float("nan"))
        else:
            pr_auc.append(float(average_precision_score(binary[:, i], probabilities[:, i])))
            roc_auc.append(float(roc_auc_score(binary[:, i], probabilities[:, i])))

    per_class = []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_class.append({
            "class": name,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "specificity": float(tn / max(tn + fp, 1)),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "pr_auc_ovr": pr_auc[i],
            "roc_auc_ovr": roc_auc[i],
        })

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_pr_auc_ovr": float(np.nanmean(pr_auc)),
        "macro_roc_auc_ovr": float(np.nanmean(roc_auc)),
    }
    return metrics, per_class, cm


def save_confusion_matrix(cm: np.ndarray, class_names: list[str], path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="True",
        title=title,
    )
    threshold = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:d}", ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_history(df: pd.DataFrame, out_dir: Path) -> None:
    df.to_csv(out_dir / "training_history.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df["epoch"], df["validation_macro_f1"], label="Macro-F1")
    ax.plot(df["epoch"], df["validation_balanced_accuracy"], label="Balanced accuracy")
    ax.set(xlabel="Epoch", ylabel="Score", title="Validation metrics")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_history.png", dpi=180)
    plt.close(fig)


def lookup(per_class: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["class"]: row for row in per_class}


def guardrails(metrics: dict[str, float], per_class: list[dict[str, Any]], config: dict[str, Any]):
    pc = lookup(per_class)
    cfg = config["selection"]
    checks = {
        "accuracy": metrics["accuracy"] >= float(cfg["minimum_accuracy"]),
        "balanced_accuracy": metrics["balanced_accuracy"] >= float(cfg["minimum_balanced_accuracy"]),
        "V_precision": pc.get("V", {}).get("precision", 0.0) >= float(cfg["minimum_v_precision"]),
        "V_recall": pc.get("V", {}).get("recall", 0.0) >= float(cfg["minimum_v_recall"]),
        "S_precision": pc.get("S", {}).get("precision", 0.0) >= float(cfg["minimum_s_precision"]),
    }
    return {"checks": checks, "all_passed": all(checks.values())}


def stability_score(metrics: dict[str, float], config: dict[str, Any]) -> float:
    w = config["selection"]["stability_weights"]
    return float(
        float(w["macro_f1"]) * metrics["macro_f1"]
        + float(w["balanced_accuracy"]) * metrics["balanced_accuracy"]
        + float(w["accuracy"]) * metrics["accuracy"]
        + float(w["macro_precision"]) * metrics["macro_precision"]
        + float(w["macro_recall"]) * metrics["macro_recall"]
    )


def run_candidate(
    strategy: str,
    beats: np.ndarray,
    labels: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    encoder: LabelEncoder,
    records: np.ndarray,
    patients: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    candidate_dir: Path,
) -> dict[str, Any]:
    seed = int(config["training"]["random_seed"])
    set_seed(seed)
    out = candidate_dir / strategy
    out.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(beats, labels, train_indices, validation_indices, config)
    model = build_model(len(encoder.classes_), config, device)
    loss_fn, raw_weights = build_loss(strategy, labels, train_indices, len(encoder.classes_), config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(config["training"]["scheduler_factor"]),
        patience=int(config["training"]["scheduler_patience"]),
        min_lr=float(config["training"]["minimum_learning_rate"]),
    )
    amp_enabled = bool(config["training"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    best_value = -float("inf")
    best_epoch = 0
    no_improve = 0
    history = []
    started = time.perf_counter()

    print(f"\n{'=' * 72}\nPhase 9.1 candidate: {strategy}\n{'=' * 72}")
    if raw_weights:
        print("Class weights:", {
            encoder.classes_[int(i)]: round(v, 4) for i, v in raw_weights.items()
        })
    else:
        print("Class weights: none")

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        loss = train_epoch(model, train_loader, loss_fn, optimizer, scaler, device, amp_enabled)
        y_true, probs, _ = predict(model, val_loader, device, amp_enabled)
        metrics, _, _ = evaluate(y_true, probs, encoder.classes_.tolist())
        scheduler.step(metrics["macro_f1"])
        lr = float(optimizer.param_groups[0]["lr"])
        history.append({
            "epoch": epoch,
            "train_loss": loss,
            "learning_rate": lr,
            **{f"validation_{k}": v for k, v in metrics.items()},
        })
        print(
            f"epoch={epoch:03d} loss={loss:.5f} "
            f"val_acc={metrics['accuracy']:.4f} "
            f"val_macro_f1={metrics['macro_f1']:.4f} "
            f"val_bal_acc={metrics['balanced_accuracy']:.4f} "
            f"lr={lr:.2e}"
        )

        if metrics["macro_f1"] > best_value + 1e-6:
            best_value = metrics["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "strategy": strategy,
                "classes": encoder.classes_.tolist(),
                "best_epoch": best_epoch,
                "best_validation_metrics": metrics,
                "model_config": config["model"],
                "phase": "9.1",
            }, out / "best_model.pt")
        else:
            no_improve += 1
        if no_improve >= int(config["training"]["patience"]):
            print(f"Early stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(out / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    y_true, probs, row_indices = predict(model, val_loader, device, amp_enabled)
    metrics, per_class, cm = evaluate(y_true, probs, encoder.classes_.tolist())
    status = guardrails(metrics, per_class, config)
    score = stability_score(metrics, config)
    runtime = time.perf_counter() - started

    metrics["best_epoch"] = int(best_epoch)
    metrics["runtime_seconds"] = float(runtime)
    metrics["stability_score"] = score
    pd.DataFrame(per_class).to_csv(out / "per_class_metrics.csv", index=False)
    save_confusion_matrix(cm, encoder.classes_.tolist(), out / "confusion_matrix.png", f"Validation confusion matrix — {strategy}")
    save_history(pd.DataFrame(history), out)

    y_pred = probs.argmax(axis=1)
    pred_df = pd.DataFrame({
        "row_index": row_indices,
        "record_id": records[row_indices],
        "patient_id": patients[row_indices],
        "true_label": encoder.inverse_transform(y_true),
        "predicted_label": encoder.inverse_transform(y_pred),
    })
    for i, name in enumerate(encoder.classes_):
        pred_df[f"probability_{name}"] = probs[:, i]
    pred_df.to_csv(out / "validation_predictions.csv", index=False)

    (out / "metrics.json").write_text(json.dumps({
        "overall": metrics,
        "guardrails": status,
        "strategy": strategy,
        "test_used": False,
    }, indent=2), encoding="utf-8")

    pc = lookup(per_class)
    row = {
        "strategy": strategy,
        **metrics,
        "precision_S": pc.get("S", {}).get("precision", float("nan")),
        "recall_S": pc.get("S", {}).get("recall", float("nan")),
        "f1_S": pc.get("S", {}).get("f1", float("nan")),
        "precision_F": pc.get("F", {}).get("precision", float("nan")),
        "recall_F": pc.get("F", {}).get("recall", float("nan")),
        "f1_F": pc.get("F", {}).get("f1", float("nan")),
        "precision_V": pc.get("V", {}).get("precision", float("nan")),
        "recall_V": pc.get("V", {}).get("recall", float("nan")),
        "f1_V": pc.get("V", {}).get("f1", float("nan")),
        "guardrails_passed": status["all_passed"],
    }
    return row


def select_candidate(results: pd.DataFrame) -> dict[str, Any]:
    passing = results[results["guardrails_passed"] == True]  # noqa: E712
    if len(passing):
        pool = passing.sort_values(
            ["macro_f1", "stability_score", "balanced_accuracy", "accuracy"],
            ascending=False,
        )
        reason = "highest validation Macro-F1 among candidates passing stability guardrails"
    else:
        pool = results.sort_values(
            ["stability_score", "macro_f1", "balanced_accuracy", "accuracy"],
            ascending=False,
        )
        reason = "no candidate passed every guardrail; highest validation stability score"
    best = pool.iloc[0]
    return {
        "selected_strategy": str(best["strategy"]),
        "selected_best_epoch": int(best["best_epoch"]),
        "validation_macro_f1": float(best["macro_f1"]),
        "validation_balanced_accuracy": float(best["balanced_accuracy"]),
        "validation_accuracy": float(best["accuracy"]),
        "validation_stability_score": float(best["stability_score"]),
        "guardrails_passed": bool(best["guardrails_passed"]),
        "reason": reason,
        "selection_used_test": False,
        "note": "Phase 9.1 was motivated after reviewing the earlier Phase-9 test result; treat the final test result as a post-hoc stabilization result rather than a pristine untouched-test estimate.",
    }


def evaluate_selected_on_test(
    selected_strategy: str,
    checkpoint_path: Path,
    beats: np.ndarray,
    labels: np.ndarray,
    test_indices: np.ndarray,
    encoder: LabelEncoder,
    records: np.ndarray,
    patients: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    _, test_loader = build_loaders(beats, labels, test_indices, test_indices, config)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(len(encoder.classes_), config, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    amp_enabled = bool(config["training"]["amp"]) and device.type == "cuda"

    y_true, probs, row_indices = predict(model, test_loader, device, amp_enabled)
    metrics, per_class, cm = evaluate(y_true, probs, encoder.classes_.tolist())
    pd.DataFrame(per_class).to_csv(output_dir / "per_class_metrics.csv", index=False)
    save_confusion_matrix(cm, encoder.classes_.tolist(), output_dir / "confusion_matrix.png", "Phase 9.1 final confusion matrix")

    y_pred = probs.argmax(axis=1)
    pred_df = pd.DataFrame({
        "row_index": row_indices,
        "record_id": records[row_indices],
        "patient_id": patients[row_indices],
        "true_label": encoder.inverse_transform(y_true),
        "predicted_label": encoder.inverse_transform(y_pred),
    })
    for i, name in enumerate(encoder.classes_):
        pred_df[f"probability_{name}"] = probs[:, i]
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False)

    result = {
        "overall": metrics,
        "selected_strategy": selected_strategy,
        "selected_checkpoint_epoch": int(checkpoint["best_epoch"]),
        "test_evaluated_in_phase09_1": True,
        "selection_used_test": False,
        "methodological_note": "The earlier Phase-9 test result had already been inspected before Phase 9.1 was designed. This is therefore a post-hoc stabilization evaluation, not a pristine untouched-test estimate.",
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def write_report(output_dir: Path, selection: dict[str, Any], test_result: dict[str, Any] | None) -> None:
    lines = [
        "# Phase 9.1 — Final Stabilization Report",
        "",
        "## Selected model",
        "",
        f"- Architecture: Phase-7 1D CNN",
        f"- Strategy: **{selection['selected_strategy']}**",
        f"- Best validation epoch: **{selection['selected_best_epoch']}**",
        f"- Validation Macro-F1: **{selection['validation_macro_f1']:.4f}**",
        f"- Validation Balanced Accuracy: **{selection['validation_balanced_accuracy']:.4f}**",
        f"- Validation Accuracy: **{selection['validation_accuracy']:.4f}**",
        f"- Guardrails passed: **{selection['guardrails_passed']}**",
        f"- Selection reason: {selection['reason']}",
        "",
        "## Design decision",
        "",
        "WeightedRandomSampler was removed. Phase 9.1 compared standard cross-entropy, square-root weighted cross-entropy, and a mild focal loss while keeping the same CNN architecture.",
        "The selected checkpoint is the best validation checkpoint; the model is not retrained from scratch on train+validation after selection, avoiding the instability observed in the earlier wrap-up run.",
    ]
    if test_result is not None:
        m = test_result["overall"]
        lines += [
            "",
            "## Final test result",
            "",
            f"- Accuracy: **{m['accuracy']:.4f}**",
            f"- Balanced Accuracy: **{m['balanced_accuracy']:.4f}**",
            f"- Macro-F1: **{m['macro_f1']:.4f}**",
            f"- Weighted-F1: **{m['weighted_f1']:.4f}**",
            f"- Macro PR-AUC: **{m['macro_pr_auc_ovr']:.4f}**",
            f"- Macro ROC-AUC: **{m['macro_roc_auc_ovr']:.4f}**",
            "",
            "> Methodological note: the previous Phase-9 test output had already been reviewed before this stabilization phase was designed. Therefore this final test result should be described as a post-hoc stabilization result, not as an untouched-test estimate.",
        ]
    (output_dir / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 9.1 — stabilize and select the final ECG CNN.")
    p.add_argument("--config", default="configs/phase09_1.yaml")
    p.add_argument("--experiment", default=None)
    p.add_argument("--validation-only", action="store_true", help="Train/select candidates but do not evaluate the test split.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    experiment = args.experiment or config["project"]["experiment"]
    device = choose_device(str(config["training"]["device"]))
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Experiment: {experiment}")
    print(f"Device: {device}")
    print("Phase 9.1 intentionally does NOT use WeightedRandomSampler.")

    beats, raw_labels, records, patients, expected_classes, indices = load_arrays(config, experiment)
    encoder = LabelEncoder()
    encoder.fit(expected_classes)

    # labels.npy is a GLOBAL label array and may contain labels intentionally
    # excluded from this experiment (for example Q in aami4_nonpaced).
    # We must preserve the original global row indices used by the split files,
    # so encode only the experiment classes and leave excluded rows as -1.
    labels = np.full(len(raw_labels), -1, dtype=np.int64)
    for class_index, class_name in enumerate(encoder.classes_):
        labels[raw_labels == class_name] = class_index

    # Safety check: the train/validation/test split for this experiment must not
    # contain any excluded or unknown class. This catches a corrupted/mismatched
    # split without failing on harmless Q rows elsewhere in the global dataset.
    for split_name in ("train", "validation", "test"):
        bad_mask = labels[indices[split_name]] < 0
        if np.any(bad_mask):
            bad_rows = indices[split_name][bad_mask]
            bad_names = np.unique(raw_labels[bad_rows]).tolist()
            raise ValueError(
                f"{split_name} split contains labels outside experiment classes "
                f"{encoder.classes_.tolist()}: {bad_names}"
            )

    print(f"Experiment classes: {encoder.classes_.tolist()}")
    excluded_global = sorted(set(np.unique(raw_labels).tolist()) - set(encoder.classes_.tolist()))
    if excluded_global:
        print(f"Ignored global labels not used by this experiment: {excluded_global}")

    output_dir = project_path(config["output"]["root"]) / experiment
    candidate_dir = output_dir / "candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for strategy in config["strategies"]:
        results.append(run_candidate(
            strategy,
            beats,
            labels,
            indices["train"],
            indices["validation"],
            encoder,
            records,
            patients,
            config,
            device,
            candidate_dir,
        ))

    comparison = pd.DataFrame(results)
    comparison.to_csv(output_dir / "candidate_validation_comparison.csv", index=False)
    selection = select_candidate(comparison)
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    selected_strategy = selection["selected_strategy"]
    selected_checkpoint = candidate_dir / selected_strategy / "best_model.pt"
    shutil.copy2(selected_checkpoint, output_dir / "FINAL_MODEL.pt")
    shutil.copy2(candidate_dir / selected_strategy / "training_history.csv", output_dir / "training_history.csv")

    test_result = None
    if not args.validation_only:
        test_result = evaluate_selected_on_test(
            selected_strategy,
            selected_checkpoint,
            beats,
            labels,
            indices["test"],
            encoder,
            records,
            patients,
            config,
            device,
            output_dir,
        )

    write_report(output_dir, selection, test_result)
    (output_dir / "RUN_COMPLETE.txt").write_text(
        "Phase 9.1 completed successfully.\n"
        f"Selected strategy: {selected_strategy}\n"
        f"Final model: {output_dir / 'FINAL_MODEL.pt'}\n",
        encoding="utf-8",
    )

    print("\nPhase 9.1 complete.")
    print(f"Selected strategy: {selected_strategy}")
    print(f"Output directory: {output_dir}")
    print(f"Final model: {output_dir / 'FINAL_MODEL.pt'}")
    if test_result is not None:
        print("Final test metrics:")
        for key, value in test_result["overall"].items():
            print(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
