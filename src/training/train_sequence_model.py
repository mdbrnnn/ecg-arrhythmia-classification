from __future__ import annotations
import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.build_sequences import build as build_sequence_indices
from src.models.cnn_bilstm import CNNBiLSTMAttention


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    result = Path(value)
    return result if result.is_absolute() else PROJECT_ROOT / result


def load_config(config_path: str | Path) -> dict[str, Any]:
    with project_path(config_path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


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
    sequence_dir = project_path(config["input"]["sequence_root"]) / experiment
    required = [
        processed / "beats.npy",
        processed / "labels.npy",
        processed / "record_ids.npy",
        processed / "patient_ids.npy",
        split_dir / "train_indices.npy",
        split_dir / "validation_indices.npy",
        split_dir / "test_indices.npy",
        split_dir / "split_report.json",
        sequence_dir / "sequence_report.json",
        sequence_dir / "train_windows.npy",
        sequence_dir / "validation_windows.npy",
        sequence_dir / "test_windows.npy",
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
    windows = {
        name: np.load(sequence_dir / f"{name}_windows.npy", mmap_mode="r")
        for name in ("train", "validation", "test")
    }
    for name in windows:
        if len(windows[name]) != len(indices[name]):
            raise ValueError(f"{name} windows and split indices have different lengths.")
        if not np.array_equal(np.asarray(windows[name][:, windows[name].shape[1] // 2]), indices[name]):
            raise ValueError(f"{name} sequence centers do not match split indices.")
    return beats, labels, records, patients, split_report["classes"], indices, windows


class ECGSequenceDataset(Dataset):
    def __init__(
        self,
        beats: np.ndarray,
        encoded_labels: np.ndarray,
        windows: np.ndarray,
        target_indices: np.ndarray,
        augment: bool,
        augment_class_indices: set[int],
        augmentation_config: dict[str, Any],
    ):
        self.beats = beats
        self.labels = encoded_labels
        self.windows = windows
        self.indices = np.asarray(target_indices, dtype=np.int64)
        if len(self.windows) != len(self.indices):
            raise ValueError("windows and target_indices must have equal lengths.")
        self.augment = augment
        self.augment_classes = augment_class_indices
        self.cfg = augmentation_config

    def __len__(self) -> int:
        return len(self.indices)

    def _augment(self, sequence: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        result = sequence.copy()
        result *= np.random.uniform(
            float(cfg["amplitude_scale_min"]),
            float(cfg["amplitude_scale_max"]),
        )

        max_shift = int(cfg["maximum_shift_samples"])
        shift = int(np.random.randint(-max_shift, max_shift + 1))
        if shift:
            result = np.roll(result, shift, axis=-1)

        noise_std = np.random.uniform(
            float(cfg["gaussian_noise_std_min"]),
            float(cfg["gaussian_noise_std_max"]),
        )
        result += np.random.normal(0.0, noise_std, size=result.shape)

        amplitude = np.random.uniform(
            0.0, float(cfg["baseline_wander_amplitude_max"])
        )
        frequency = np.random.uniform(
            float(cfg["baseline_wander_frequency_min"]),
            float(cfg["baseline_wander_frequency_max"]),
        )
        phase = np.random.uniform(0.0, 2.0 * np.pi)
        time_axis = np.arange(result.shape[-1]) / float(cfg["sampling_rate"])
        wander = amplitude * np.sin(2.0 * np.pi * frequency * time_axis + phase)
        result += wander[None, :]
        return result.astype(np.float32)

    def __getitem__(self, item: int):
        row_index = int(self.indices[item])
        window_rows = np.asarray(self.windows[item], dtype=np.int64)
        sequence = np.asarray(self.beats[window_rows], dtype=np.float32).copy()
        label = int(self.labels[row_index])
        if (
            self.augment
            and label in self.augment_classes
            and np.random.random() < float(self.cfg["probability"])
        ):
            sequence = self._augment(sequence)
        return (
            torch.from_numpy(sequence).unsqueeze(1),
            torch.tensor(label, dtype=torch.long),
            row_index,
        )


class FocalLoss(nn.Module):
    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
    ):
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = nn.functional.cross_entropy(
            logits,
            targets,
            reduction="none",
        )
        probability = torch.exp(-cross_entropy)
        loss = ((1.0 - probability) ** self.gamma) * cross_entropy
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


def calculate_class_weights(
    encoded_labels: np.ndarray,
    train_indices: np.ndarray,
    num_classes: int,
    power: float,
    maximum: float,
) -> np.ndarray:
    counts = np.bincount(
        encoded_labels[train_indices],
        minlength=num_classes,
    ).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Train is missing classes: {np.flatnonzero(counts == 0)}")
    weights = np.power(counts.max() / counts, float(power))
    weights = np.minimum(weights, float(maximum))
    weights /= weights.mean()
    return weights.astype(np.float32)


def build_sampler(
    encoded_labels: np.ndarray,
    train_indices: np.ndarray,
    power: float,
    seed: int,
) -> WeightedRandomSampler:
    train_labels = encoded_labels[train_indices]
    counts = np.bincount(train_labels).astype(np.float64)
    class_weights = np.power(counts.max() / counts, float(power))
    sample_weights = class_weights[train_labels]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(train_indices),
        replacement=True,
        generator=generator,
    )


def build_loaders(
    strategy: str,
    beats: np.ndarray,
    encoded_labels: np.ndarray,
    fit_windows: np.ndarray,
    fit_indices: np.ndarray,
    eval_windows: np.ndarray,
    eval_indices: np.ndarray,
    encoder: LabelEncoder,
    config: dict[str, Any],
    seed: int,
):
    augmentation_cfg = config["augmentation"]
    augment_class_indices = {
        int(encoder.transform([label])[0])
        for label in augmentation_cfg["minority_classes"]
        if label in encoder.classes_
    }
    train_dataset = ECGSequenceDataset(
        beats,
        encoded_labels,
        fit_windows,
        fit_indices,
        augment=strategy == "sequence_augmentation",
        augment_class_indices=augment_class_indices,
        augmentation_config=augmentation_cfg,
    )
    eval_dataset = ECGSequenceDataset(
        beats,
        encoded_labels,
        eval_windows,
        eval_indices,
        augment=False,
        augment_class_indices=set(),
        augmentation_config=augmentation_cfg,
    )

    sampler = None
    shuffle = True
    if strategy == "weighted_sampler":
        sampler = build_sampler(
            encoded_labels,
            fit_indices,
            float(config["imbalance"]["sampler_weight_power"]),
            seed,
        )
        shuffle = False

    common = {
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": int(config["training"]["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=shuffle,
        sampler=sampler,
        drop_last=False,
        **common,
    )
    eval_loader = DataLoader(
        eval_dataset,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return train_loader, eval_loader


def build_loss(
    strategy: str,
    class_weights: torch.Tensor,
    config: dict[str, Any],
) -> nn.Module:
    if strategy == "weighted_ce" or strategy == "sequence_augmentation":
        return nn.CrossEntropyLoss(weight=class_weights)
    if strategy == "focal_loss":
        return FocalLoss(
            alpha=class_weights,
            gamma=float(config["imbalance"]["focal_gamma"]),
        )
    if strategy == "weighted_sampler":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unknown strategy: {strategy}")


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_enabled: bool,
):
    model.eval()
    labels, probabilities, row_indices = [], [], []
    with torch.inference_mode():
        for signals, targets, rows in loader:
            signals = signals.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=amp_enabled,
            ):
                logits = model(signals)
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            labels.append(targets.numpy())
            row_indices.append(rows.numpy())
    return (
        np.concatenate(labels),
        np.concatenate(probabilities),
        np.concatenate(row_indices),
    )


def evaluate(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, float], list[dict[str, Any]], np.ndarray]:
    y_pred = probabilities.argmax(axis=1)
    numeric_classes = np.arange(len(class_names))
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

    per_class = []
    for index, class_name in enumerate(class_names):
        tp = int(cm[index, index])
        fn = int(cm[index, :].sum() - tp)
        fp = int(cm[:, index].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_class.append(
            {
                "class": class_name,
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


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    gradient_clip_norm: float,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for signals, targets, _ in loader:
        signals = signals.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type,
            enabled=amp_enabled,
        ):
            logits = model(signals)
            loss = loss_function(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), gradient_clip_norm
        )
        scaler.step(optimizer)
        scaler.update()
        batch_size = len(targets)
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
    return loss_sum / max(sample_count, 1)


def build_model(
    num_classes: int,
    config: dict[str, Any],
    device: torch.device,
) -> CNNBiLSTMAttention:
    cfg = config["model"]
    return CNNBiLSTMAttention(
        num_classes=num_classes,
        cnn_channels=cfg["cnn_channels"],
        kernel_sizes=cfg["kernel_sizes"],
        embedding_dim=int(cfg["embedding_dim"]),
        lstm_hidden_size=int(cfg["lstm_hidden_size"]),
        lstm_layers=int(cfg["lstm_layers"]),
        bidirectional=bool(cfg["bidirectional"]),
        dropout=float(cfg["dropout"]),
        attention=bool(cfg["attention"]),
    ).to(device)


def guardrails(
    per_class: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    lookup = {row["class"]: row for row in per_class}
    checks = {}
    for label, threshold in config["selection"]["recall_guardrails"].items():
        checks[f"recall_{label}"] = (
            label in lookup and lookup[label]["recall"] >= float(threshold)
        )
    if "V" in lookup:
        checks["f1_V"] = lookup["V"]["f1"] >= float(
            config["selection"]["minimum_v_f1"]
        )
    return {"checks": checks, "all_passed": bool(checks) and all(checks.values())}


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_history(history: pd.DataFrame, output_dir: Path) -> None:
    history.to_csv(output_dir / "history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history["epoch"], history["train_loss"])
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(history["epoch"], history["validation_macro_f1"], label="Macro F1")
    axes[1].plot(
        history["epoch"],
        history["validation_balanced_accuracy"],
        label="Balanced accuracy",
    )
    axes[1].set(title="Validation metrics", xlabel="Epoch", ylabel="Score")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_history.png", dpi=180)
    plt.close(fig)


def run_development_strategy(
    strategy: str,
    beats: np.ndarray,
    encoded_labels: np.ndarray,
    train_windows: np.ndarray,
    train_indices: np.ndarray,
    validation_windows: np.ndarray,
    validation_indices: np.ndarray,
    encoder: LabelEncoder,
    records: np.ndarray,
    patients: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    seed = int(config["training"]["random_seed"])
    set_seed(seed)
    strategy_dir = output_dir / strategy
    strategy_dir.mkdir(parents=True, exist_ok=True)
    train_loader, validation_loader = build_loaders(
        strategy,
        beats,
        encoded_labels,
        train_windows,
        train_indices,
        validation_windows,
        validation_indices,
        encoder,
        config,
        seed,
    )
    class_weight_values = calculate_class_weights(
        encoded_labels,
        train_indices,
        len(encoder.classes_),
        float(config["imbalance"]["class_weight_power"]),
        float(config["imbalance"]["class_weight_maximum"]),
    )
    class_weights = torch.tensor(class_weight_values, device=device)
    model = build_model(len(encoder.classes_), config, device)
    loss_function = build_loss(strategy, class_weights, config)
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
    epochs_without_improvement = 0
    history_rows = []
    start = time.perf_counter()
    metric_name = str(config["training"]["selection_metric"])

    print(f"\n{'=' * 72}\nStrategy: {strategy}\n{'=' * 72}")
    print(
        "Class weights:",
        {
            label: round(float(class_weight_values[index]), 4)
            for index, label in enumerate(encoder.classes_)
        },
    )
    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        train_loss = train_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            scaler,
            device,
            amp_enabled,
            float(config["training"]["gradient_clip_norm"]),
        )
        y_true, probabilities, _ = predict(
            model, validation_loader, device, amp_enabled
        )
        metrics, per_class, _ = evaluate(
            y_true, probabilities, encoder.classes_.tolist()
        )
        scheduler.step(metrics[metric_name])
        learning_rate = float(optimizer.param_groups[0]["lr"])
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "learning_rate": learning_rate,
                **{f"validation_{key}": value for key, value in metrics.items()},
            }
        )
        print(
            f"epoch={epoch:03d} loss={train_loss:.5f} "
            f"val_macro_f1={metrics['macro_f1']:.4f} "
            f"val_bal_acc={metrics['balanced_accuracy']:.4f} "
            f"lr={learning_rate:.2e}"
        )
        if metrics[metric_name] > best_value + 1e-6:
            best_value = metrics[metric_name]
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "strategy": strategy,
                    "experiment_classes": encoder.classes_.tolist(),
                    "best_epoch": best_epoch,
                    "best_validation_metrics": metrics,
                    "model_config": config["model"],
                },
                strategy_dir / "best_model.pt",
            )
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= int(config["training"]["patience"]):
            print(f"Early stopping at epoch {epoch}.")
            break

    checkpoint = torch.load(
        strategy_dir / "best_model.pt",
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    y_true, probabilities, row_indices = predict(
        model, validation_loader, device, amp_enabled
    )
    metrics, per_class, cm = evaluate(
        y_true, probabilities, encoder.classes_.tolist()
    )
    status = guardrails(per_class, config)
    runtime = time.perf_counter() - start
    metrics["runtime_seconds"] = float(runtime)
    metrics["best_epoch"] = int(best_epoch)

    pd.DataFrame(per_class).to_csv(
        strategy_dir / "per_class_metrics.csv", index=False
    )
    save_confusion_matrix(
        cm,
        encoder.classes_.tolist(),
        strategy_dir / "confusion_matrix.png",
    )
    save_history(pd.DataFrame(history_rows), strategy_dir)
    predicted = probabilities.argmax(axis=1)
    predictions = pd.DataFrame(
        {
            "row_index": row_indices,
            "record_id": records[row_indices],
            "patient_id": patients[row_indices],
            "true_label": encoder.inverse_transform(y_true),
            "predicted_label": encoder.inverse_transform(predicted),
        }
    )
    for index, label in enumerate(encoder.classes_):
        predictions[f"probability_{label}"] = probabilities[:, index]
    predictions.to_csv(strategy_dir / "validation_predictions.csv", index=False)
    (strategy_dir / "metrics.json").write_text(
        json.dumps(
            {"overall": metrics, "guardrails": status},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    lookup = {row["class"]: row for row in per_class}
    return {
        "strategy": strategy,
        **metrics,
        "recall_S": lookup.get("S", {}).get("recall", float("nan")),
        "f1_S": lookup.get("S", {}).get("f1", float("nan")),
        "recall_F": lookup.get("F", {}).get("recall", float("nan")),
        "f1_F": lookup.get("F", {}).get("f1", float("nan")),
        "f1_V": lookup.get("V", {}).get("f1", float("nan")),
        "guardrails_passed": status["all_passed"],
    }


def select_strategy(results: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    metric = str(config["training"]["selection_metric"])
    passing = results[results["guardrails_passed"] == True]  # noqa: E712
    if len(passing):
        candidates = passing
        reason = "best validation Macro F1 among strategies passing guardrails"
    else:
        candidates = results
        reason = "no strategy passed every guardrail; best validation Macro F1"
    best = candidates.sort_values(
        [metric, "balanced_accuracy", "macro_pr_auc_ovr"],
        ascending=False,
    ).iloc[0]
    return {
        "best_strategy": str(best["strategy"]),
        "best_epoch": int(best["best_epoch"]),
        "selection_metric": metric,
        "selection_value": float(best[metric]),
        "reason": reason,
        "guardrails_passed": bool(best["guardrails_passed"]),
        "test_was_used_for_selection": False,
    }


def run_final(
    strategy: str,
    epochs: int,
    beats: np.ndarray,
    encoded_labels: np.ndarray,
    fit_windows: np.ndarray,
    fit_indices: np.ndarray,
    test_windows: np.ndarray,
    test_indices: np.ndarray,
    encoder: LabelEncoder,
    records: np.ndarray,
    patients: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    output_dir: Path,
) -> None:
    seed = int(config["training"]["random_seed"])
    set_seed(seed)
    final_dir = output_dir / strategy
    final_dir.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader = build_loaders(
        strategy,
        beats,
        encoded_labels,
        fit_windows,
        fit_indices,
        test_windows,
        test_indices,
        encoder,
        config,
        seed,
    )
    weights = calculate_class_weights(
        encoded_labels,
        fit_indices,
        len(encoder.classes_),
        float(config["imbalance"]["class_weight_power"]),
        float(config["imbalance"]["class_weight_maximum"]),
    )
    model = build_model(len(encoder.classes_), config, device)
    loss_function = build_loss(
        strategy,
        torch.tensor(weights, device=device),
        config,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    amp_enabled = bool(config["training"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    history = []
    for epoch in range(1, epochs + 1):
        loss = train_epoch(
            model,
            train_loader,
            loss_function,
            optimizer,
            scaler,
            device,
            amp_enabled,
            float(config["training"]["gradient_clip_norm"]),
        )
        history.append({"epoch": epoch, "train_loss": loss})
        print(f"final epoch={epoch:03d}/{epochs:03d} loss={loss:.5f}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "strategy": strategy,
            "classes": encoder.classes_.tolist(),
            "epochs": epochs,
            "model_config": config["model"],
        },
        final_dir / "final_model.pt",
    )
    y_true, probabilities, row_indices = predict(
        model, test_loader, device, amp_enabled
    )
    metrics, per_class, cm = evaluate(
        y_true, probabilities, encoder.classes_.tolist()
    )
    pd.DataFrame(history).to_csv(final_dir / "training_history.csv", index=False)
    pd.DataFrame(per_class).to_csv(
        final_dir / "per_class_metrics.csv", index=False
    )
    save_confusion_matrix(
        cm, encoder.classes_.tolist(), final_dir / "confusion_matrix.png"
    )
    predicted = probabilities.argmax(axis=1)
    predictions = pd.DataFrame(
        {
            "row_index": row_indices,
            "record_id": records[row_indices],
            "patient_id": patients[row_indices],
            "true_label": encoder.inverse_transform(y_true),
            "predicted_label": encoder.inverse_transform(predicted),
        }
    )
    for index, label in enumerate(encoder.classes_):
        predictions[f"probability_{label}"] = probabilities[:, index]
    predictions.to_csv(final_dir / "test_predictions.csv", index=False)
    (final_dir / "test_metrics.json").write_text(
        json.dumps(
            {
                "overall": metrics,
                "test_evaluated_once": True,
                "strategy_selected_on_validation": strategy,
                "training_epochs_selected_on_validation": epochs,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Phase-8 ECG CNN-BiLSTM.")
    parser.add_argument("--config", default="configs/phase08.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--stage", choices=["develop", "final"], default="develop")
    parser.add_argument("--strategy", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    experiment = args.experiment or config["training"]["experiment"]
    sequence_dir = project_path(config["input"]["sequence_root"]) / experiment
    if not (sequence_dir / "sequence_report.json").exists():
        print("Sequence indices are missing; building them now...")
        build_sequence_indices(config, experiment, force=False)
    beats, labels, records, patients, classes, indices, windows = load_arrays(config, experiment)
    encoder = LabelEncoder()
    encoder.fit(classes)
    # The global labels file can contain classes intentionally excluded by the
    # selected experiment (for example Q in aami4_nonpaced). Encode only known
    # classes while preserving global row indices used by split arrays.
    encoded_labels = np.full(len(labels), -1, dtype=np.int64)
    for class_index, class_name in enumerate(encoder.classes_):
        encoded_labels[labels == class_name] = class_index
    device = choose_device(str(config["training"]["device"]))
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    experiment_root = project_path(config["output"]["root"]) / experiment
    if args.stage == "develop":
        output_dir = experiment_root / "develop"
        output_dir.mkdir(parents=True, exist_ok=True)
        strategies = (
            [args.strategy]
            if args.strategy
            else list(config["training"]["strategies"])
        )
        rows = []
        for strategy in strategies:
            rows.append(
                run_development_strategy(
                    strategy=strategy,
                    beats=beats,
                    encoded_labels=encoded_labels,
                    train_windows=windows["train"],
                    train_indices=indices["train"],
                    validation_windows=windows["validation"],
                    validation_indices=indices["validation"],
                    encoder=encoder,
                    records=records,
                    patients=patients,
                    config=config,
                    device=device,
                    output_dir=output_dir,
                )
            )
        results = pd.DataFrame(rows).sort_values(
            ["macro_f1", "balanced_accuracy", "macro_pr_auc_ovr"],
            ascending=False,
        )
        results.to_csv(output_dir / "all_sequence_metrics.csv", index=False)
        selection = select_strategy(results, config)
        selection["experiment"] = experiment
        (output_dir / "selection.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nSelection: {selection}")
        print("Test has not been loaded into any development DataLoader.")
    else:
        development_dir = experiment_root / "develop"
        selection_path = development_dir / "selection.json"
        if not selection_path.exists() and not args.strategy:
            raise FileNotFoundError(
                "Run develop first or provide --strategy. The selected epoch "
                "must still come from Validation."
            )
        if selection_path.exists():
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(
                "selection.json is required to obtain a Validation-selected epoch."
            )
        strategy = args.strategy or selection["best_strategy"]
        if strategy != selection["best_strategy"]:
            strategy_metrics = (
                development_dir / strategy / "best_model.pt"
            )
            if not strategy_metrics.exists():
                raise FileNotFoundError(
                    f"No developed checkpoint exists for {strategy}."
                )
            checkpoint = torch.load(
                strategy_metrics, map_location="cpu", weights_only=False
            )
            epochs = int(checkpoint["best_epoch"])
        else:
            epochs = int(selection["best_epoch"])
        run_final(
            strategy=strategy,
            epochs=epochs,
            beats=beats,
            encoded_labels=encoded_labels,
            fit_windows=np.concatenate(
                [np.asarray(windows["train"]), np.asarray(windows["validation"])], axis=0
            ),
            fit_indices=np.concatenate([indices["train"], indices["validation"]]),
            test_windows=windows["test"],
            test_indices=indices["test"],
            encoder=encoder,
            records=records,
            patients=patients,
            config=config,
            device=device,
            output_dir=experiment_root / "final",
        )
        print("\nFinal Test evaluation complete. Do not tune from this result.")


if __name__ == "__main__":
    main()
