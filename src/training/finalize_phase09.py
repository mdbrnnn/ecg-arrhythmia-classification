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
from src.models.cnn1d import ECGCNN1D
from src.models.cnn_bilstm import CNNBiLSTMAttention


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_yaml(path: str | Path) -> dict[str, Any]:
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


def resolve_template(value: str, experiment: str) -> Path:
    return project_path(value.format(experiment=experiment))


def load_candidate_table(config: dict[str, Any], experiment: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metric_name = str(config["selection"]["metric"])
    for candidate in config["selection"]["candidates"]:
        selection_path = resolve_template(candidate["selection_json"], experiment)
        metrics_path = resolve_template(candidate["metrics_csv"], experiment)
        if not selection_path.exists():
            raise FileNotFoundError(f"Missing candidate selection file: {selection_path}")
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing candidate metrics file: {metrics_path}")

        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        metrics = pd.read_csv(metrics_path)
        strategy = str(selection["best_strategy"])
        match = metrics.loc[metrics["strategy"].astype(str) == strategy]
        if match.empty:
            raise ValueError(
                f"Strategy '{strategy}' from {selection_path} was not found in {metrics_path}."
            )
        row = match.iloc[0].to_dict()
        row.update(
            {
                "phase": str(candidate["phase"]),
                "family": str(candidate["family"]),
                "strategy": strategy,
                "best_epoch": int(selection["best_epoch"]),
                "selection_metric": metric_name,
                "selection_value": float(selection.get("selection_value", row[metric_name])),
                "guardrails_passed": bool(selection.get("guardrails_passed", False)),
                "selection_source": str(selection_path.relative_to(PROJECT_ROOT)),
                "test_used_for_selection": bool(selection.get("test_was_used_for_selection", False)),
            }
        )
        rows.append(row)

    table = pd.DataFrame(rows)
    if table.empty:
        raise RuntimeError("No Phase-9 candidates were loaded.")
    if table["test_used_for_selection"].any():
        raise RuntimeError("At least one candidate reports test-set use during selection; aborting.")
    return table


def select_candidate(table: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.Series, str]:
    metric = str(config["selection"]["metric"])
    candidates = table
    if bool(config["selection"].get("prefer_guardrail_passing", True)):
        passing = table[table["guardrails_passed"] == True]  # noqa: E712
        if not passing.empty:
            candidates = passing
            reason = f"highest validation {metric} among guardrail-passing finalists"
        else:
            reason = f"no finalist passed every guardrail; highest validation {metric}"
    else:
        reason = f"highest validation {metric}"

    sort_cols = [metric]
    for tie in ("balanced_accuracy", "macro_pr_auc_ovr"):
        if tie in candidates.columns:
            sort_cols.append(tie)
    winner = candidates.sort_values(sort_cols, ascending=False).iloc[0]
    return winner, reason


def load_base_arrays(config: dict[str, Any], experiment: str):
    processed = project_path(config["input"]["processed_dir"])
    split_dir = project_path(config["input"]["split_root"]) / experiment
    required = [
        processed / "beats.npy",
        processed / "labels.npy",
        processed / "record_ids.npy",
        processed / "patient_ids.npy",
        split_dir / "split_report.json",
        split_dir / "train_indices.npy",
        split_dir / "validation_indices.npy",
        split_dir / "test_indices.npy",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Phase 9 found the previous results, but the training arrays are missing:\n"
            + "\n".join(missing)
        )

    beats = np.load(processed / "beats.npy", mmap_mode="r")
    labels = np.load(processed / "labels.npy", allow_pickle=True).astype(str)
    records = np.load(processed / "record_ids.npy", allow_pickle=True).astype(str)
    patients = np.load(processed / "patient_ids.npy", allow_pickle=True).astype(str)
    split_report = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    indices = {
        name: np.asarray(np.load(split_dir / f"{name}_indices.npy"), dtype=np.int64)
        for name in ("train", "validation", "test")
    }
    return beats, labels, records, patients, split_report["classes"], indices


def encode_labels(labels: np.ndarray, classes: list[str]):
    encoder = LabelEncoder()
    encoder.fit(classes)
    encoded = np.full(len(labels), -1, dtype=np.int64)
    for class_index, class_name in enumerate(encoder.classes_):
        encoded[labels == class_name] = class_index
    return encoder, encoded


class BeatDataset(Dataset):
    def __init__(
        self,
        beats: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        augment: bool,
        augment_classes: set[int],
        cfg: dict[str, Any],
    ):
        self.beats = beats
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.augment = augment
        self.augment_classes = augment_classes
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.indices)

    def _augment(self, signal: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        result = signal.copy()
        result *= np.random.uniform(float(cfg["amplitude_scale_min"]), float(cfg["amplitude_scale_max"]))
        shift = int(np.random.randint(-int(cfg["maximum_shift_samples"]), int(cfg["maximum_shift_samples"]) + 1))
        if shift:
            result = np.roll(result, shift)
        noise_std = np.random.uniform(float(cfg["gaussian_noise_std_min"]), float(cfg["gaussian_noise_std_max"]))
        result += np.random.normal(0.0, noise_std, size=result.shape)
        amplitude = np.random.uniform(0.0, float(cfg["baseline_wander_amplitude_max"]))
        frequency = np.random.uniform(float(cfg["baseline_wander_frequency_min"]), float(cfg["baseline_wander_frequency_max"]))
        phase = np.random.uniform(0.0, 2.0 * np.pi)
        t = np.arange(len(result)) / float(cfg["sampling_rate"])
        result += amplitude * np.sin(2.0 * np.pi * frequency * t + phase)
        return result.astype(np.float32)

    def __getitem__(self, item: int):
        row = int(self.indices[item])
        signal = np.asarray(self.beats[row], dtype=np.float32).copy()
        label = int(self.labels[row])
        if self.augment and label in self.augment_classes and np.random.random() < float(self.cfg["probability"]):
            signal = self._augment(signal)
        return torch.from_numpy(signal).unsqueeze(0), torch.tensor(label, dtype=torch.long), row


class SequenceDataset(Dataset):
    def __init__(
        self,
        beats: np.ndarray,
        labels: np.ndarray,
        windows: np.ndarray,
        target_indices: np.ndarray,
        augment: bool,
        augment_classes: set[int],
        cfg: dict[str, Any],
    ):
        self.beats = beats
        self.labels = labels
        self.windows = windows
        self.indices = np.asarray(target_indices, dtype=np.int64)
        self.augment = augment
        self.augment_classes = augment_classes
        self.cfg = cfg
        if len(windows) != len(self.indices):
            raise ValueError("Sequence windows and target indices have different lengths.")

    def __len__(self) -> int:
        return len(self.indices)

    def _augment(self, sequence: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        result = sequence.copy()
        result *= np.random.uniform(float(cfg["amplitude_scale_min"]), float(cfg["amplitude_scale_max"]))
        shift = int(np.random.randint(-int(cfg["maximum_shift_samples"]), int(cfg["maximum_shift_samples"]) + 1))
        if shift:
            result = np.roll(result, shift, axis=-1)
        noise_std = np.random.uniform(float(cfg["gaussian_noise_std_min"]), float(cfg["gaussian_noise_std_max"]))
        result += np.random.normal(0.0, noise_std, size=result.shape)
        amplitude = np.random.uniform(0.0, float(cfg["baseline_wander_amplitude_max"]))
        frequency = np.random.uniform(float(cfg["baseline_wander_frequency_min"]), float(cfg["baseline_wander_frequency_max"]))
        phase = np.random.uniform(0.0, 2.0 * np.pi)
        t = np.arange(result.shape[-1]) / float(cfg["sampling_rate"])
        result += (amplitude * np.sin(2.0 * np.pi * frequency * t + phase))[None, :]
        return result.astype(np.float32)

    def __getitem__(self, item: int):
        row = int(self.indices[item])
        window_rows = np.asarray(self.windows[item], dtype=np.int64)
        sequence = np.asarray(self.beats[window_rows], dtype=np.float32).copy()
        label = int(self.labels[row])
        if self.augment and label in self.augment_classes and np.random.random() < float(self.cfg["probability"]):
            sequence = self._augment(sequence)
        return torch.from_numpy(sequence).unsqueeze(1), torch.tensor(label, dtype=torch.long), row


class FocalLoss(nn.Module):
    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        probability = torch.exp(-ce)
        loss = ((1.0 - probability) ** self.gamma) * ce
        if self.alpha is not None:
            loss = self.alpha[targets] * loss
        return loss.mean()


def class_weights(labels: np.ndarray, indices: np.ndarray, num_classes: int, cfg: dict[str, Any]) -> np.ndarray:
    counts = np.bincount(labels[indices], minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"Final training split is missing classes: {np.flatnonzero(counts == 0).tolist()}")
    weights = np.power(counts.max() / counts, float(cfg["class_weight_power"]))
    weights = np.minimum(weights, float(cfg["class_weight_maximum"]))
    weights /= weights.mean()
    return weights.astype(np.float32)


def make_sampler(labels: np.ndarray, indices: np.ndarray, cfg: dict[str, Any], seed: int) -> WeightedRandomSampler:
    train_labels = labels[indices]
    counts = np.bincount(train_labels).astype(np.float64)
    cw = np.power(counts.max() / counts, float(cfg["sampler_weight_power"]))
    sw = cw[train_labels]
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sw, dtype=torch.double),
        num_samples=len(indices),
        replacement=True,
        generator=generator,
    )


def load_sequence_windows(config: dict[str, Any], experiment: str, indices: dict[str, np.ndarray]):
    sequence_dir = project_path(config["input"]["sequence_root"]) / experiment
    required = [sequence_dir / "sequence_report.json"] + [sequence_dir / f"{name}_windows.npy" for name in indices]
    if not all(p.exists() for p in required):
        print("Phase-8 sequence windows are missing; rebuilding leakage-safe windows...")
        builder_cfg = {
            "input": {
                "processed_dir": config["input"]["processed_dir"],
                "split_root": config["input"]["split_root"],
                "sequence_root": config["input"]["sequence_root"],
            },
            "training": {"experiment": experiment},
            "sequence": config["sequence"],
        }
        build_sequence_indices(builder_cfg, experiment, force=False)
    windows = {name: np.load(sequence_dir / f"{name}_windows.npy", mmap_mode="r") for name in indices}
    for name in windows:
        center = np.asarray(windows[name][:, windows[name].shape[1] // 2])
        if not np.array_equal(center, indices[name]):
            raise ValueError(f"{name} sequence centers do not match split indices.")
    return windows


def build_model(family: str, num_classes: int, config: dict[str, Any], device: torch.device) -> nn.Module:
    if family == "cnn1d":
        cfg = config["models"]["cnn1d"]
        model = ECGCNN1D(
            num_classes=num_classes,
            channels=cfg["channels"],
            kernel_sizes=cfg["kernel_sizes"],
            dropout=float(cfg["dropout"]),
        )
    elif family == "cnn_bilstm":
        cfg = config["models"]["cnn_bilstm"]
        model = CNNBiLSTMAttention(
            num_classes=num_classes,
            cnn_channels=cfg["cnn_channels"],
            kernel_sizes=cfg["kernel_sizes"],
            embedding_dim=int(cfg["embedding_dim"]),
            lstm_hidden_size=int(cfg["lstm_hidden_size"]),
            lstm_layers=int(cfg["lstm_layers"]),
            bidirectional=bool(cfg["bidirectional"]),
            dropout=float(cfg["dropout"]),
            attention=bool(cfg["attention"]),
        )
    else:
        raise ValueError(f"Unsupported model family: {family}")
    return model.to(device)


def build_loaders(
    family: str,
    strategy: str,
    beats: np.ndarray,
    labels: np.ndarray,
    fit_indices: np.ndarray,
    test_indices: np.ndarray,
    encoder: LabelEncoder,
    config: dict[str, Any],
    sequence_windows: dict[str, np.ndarray] | None,
):
    aug_cfg = config["augmentation"]
    augment_classes = {
        int(encoder.transform([name])[0])
        for name in aug_cfg["minority_classes"]
        if name in encoder.classes_
    }
    augment = strategy in {"ecg_augmentation", "sequence_augmentation"}

    if family == "cnn1d":
        train_ds = BeatDataset(beats, labels, fit_indices, augment, augment_classes, aug_cfg)
        test_ds = BeatDataset(beats, labels, test_indices, False, set(), aug_cfg)
    else:
        if sequence_windows is None:
            raise RuntimeError("Sequence windows are required for CNN-BiLSTM.")
        fit_windows = np.concatenate(
            [np.asarray(sequence_windows["train"]), np.asarray(sequence_windows["validation"])], axis=0
        )
        test_windows = sequence_windows["test"]
        train_ds = SequenceDataset(beats, labels, fit_windows, fit_indices, augment, augment_classes, aug_cfg)
        test_ds = SequenceDataset(beats, labels, test_windows, test_indices, False, set(), aug_cfg)

    sampler = None
    shuffle = True
    if strategy == "weighted_sampler":
        sampler = make_sampler(labels, fit_indices, config["imbalance"], int(config["training"]["random_seed"]))
        shuffle = False

    common = {
        "batch_size": int(config["training"]["batch_size"]),
        "num_workers": int(config["training"]["num_workers"]),
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=shuffle, sampler=sampler, drop_last=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, drop_last=False, **common)
    return train_loader, test_loader


def make_loss(strategy: str, weights: torch.Tensor, config: dict[str, Any]) -> nn.Module:
    if strategy in {"weighted_ce", "ecg_augmentation", "sequence_augmentation"}:
        return nn.CrossEntropyLoss(weight=weights)
    if strategy == "focal_loss":
        return FocalLoss(alpha=weights, gamma=float(config["imbalance"]["focal_gamma"]))
    if strategy == "weighted_sampler":
        return nn.CrossEntropyLoss()
    raise ValueError(f"Unsupported strategy: {strategy}")


def train_final(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    amp_enabled: bool,
    gradient_clip_norm: float,
) -> pd.DataFrame:
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        for signals, targets, _ in loader:
            signals = signals.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(signals)
                loss = loss_fn(logits, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if gradient_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * len(targets)
            total_count += len(targets)
        epoch_loss = total_loss / max(total_count, 1)
        history.append({"epoch": epoch, "train_loss": epoch_loss})
        print(f"final epoch={epoch:03d}/{epochs:03d} loss={epoch_loss:.5f}")
    return pd.DataFrame(history)


def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp_enabled: bool):
    model.eval()
    ys, probs, rows = [], [], []
    with torch.inference_mode():
        for signals, targets, row_ids in loader:
            signals = signals.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(signals)
            ys.append(targets.numpy())
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
            rows.append(row_ids.numpy())
    return np.concatenate(ys), np.concatenate(probs), np.concatenate(rows)


def evaluate(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]):
    y_pred = probabilities.argmax(axis=1)
    numeric = np.arange(len(class_names))
    cm = confusion_matrix(y_true, y_pred, labels=numeric)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=numeric, zero_division=0
    )
    binary = label_binarize(y_true, classes=numeric)
    pr_auc, roc_auc = [], []
    for idx in numeric:
        if len(np.unique(binary[:, idx])) < 2:
            pr_auc.append(float("nan")); roc_auc.append(float("nan"))
        else:
            pr_auc.append(float(average_precision_score(binary[:, idx], probabilities[:, idx])))
            roc_auc.append(float(roc_auc_score(binary[:, idx], probabilities[:, idx])))
    per_class = []
    for idx, name in enumerate(class_names):
        tp = int(cm[idx, idx]); fn = int(cm[idx, :].sum() - tp); fp = int(cm[:, idx].sum() - tp)
        tn = int(cm.sum() - tp - fn - fp)
        per_class.append({
            "class": name,
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "specificity": float(tn / max(tn + fp, 1)),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
            "pr_auc_ovr": pr_auc[idx],
            "roc_auc_ovr": roc_auc[idx],
        })
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "macro_pr_auc_ovr": float(np.nanmean(pr_auc)),
        "macro_roc_auc_ovr": float(np.nanmean(roc_auc)),
    }
    return metrics, per_class, cm, y_pred


def save_confusion_matrix(cm: np.ndarray, classes: list[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title="Phase 9 final confusion matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def model_parameter_count(family: str, num_classes: int, config: dict[str, Any]) -> int:
    model = build_model(family, num_classes, config, torch.device("cpu"))
    return int(sum(p.numel() for p in model.parameters()))


def write_report(
    output_dir: Path,
    winner: pd.Series,
    reason: str,
    validation_table: pd.DataFrame,
    test_metrics: dict[str, float],
    elapsed: float,
) -> None:
    lines = [
        "# Phase 9 — Wrap-up & Final Model Selection",
        "",
        "## Selection protocol",
        "The final candidate was selected from development/validation results only. The test split was not used to choose the model family, imbalance strategy, or epoch count.",
        "",
        "## Selected final model",
        f"- Phase: **{winner['phase']}**",
        f"- Family: **{winner['family']}**",
        f"- Strategy: **{winner['strategy']}**",
        f"- Frozen epoch count: **{int(winner['best_epoch'])}**",
        f"- Reason: {reason}",
        "",
        "## Final one-shot test metrics",
    ]
    for key, value in test_metrics.items():
        lines.append(f"- {key}: **{value:.6f}**")
    lines += [
        "",
        "## Reproducibility",
        f"- Runtime (seconds): {elapsed:.2f}",
        "- Final checkpoint: `FINAL_MODEL.pt`",
        "- Test predictions: `test_predictions.csv`",
        "- Per-class metrics: `per_class_metrics.csv`",
        "- Candidate comparison: `candidate_validation_comparison.csv`",
        "",
        "## Validation finalists",
        validation_table.to_markdown(index=False),
        "",
    ]
    (output_dir / "FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 9 wrap-up and final model selection.")
    parser.add_argument("--config", default="configs/phase09.yaml")
    parser.add_argument("--select-only", action="store_true", help="Only create the validation comparison and selection files; do not retrain/test.")
    parser.add_argument("--force", action="store_true", help="Overwrite an existing Phase-9 final run.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    experiment = str(config["project"]["experiment"])
    output_dir = project_path(config["output"]["root"]) / experiment
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_table = load_candidate_table(config, experiment)
    try:
        split_report_path = project_path(config["input"]["split_root"]) / experiment / "split_report.json"
        if split_report_path.exists():
            classes_for_count = json.loads(split_report_path.read_text(encoding="utf-8"))["classes"]
            validation_table["parameter_count"] = [
                model_parameter_count(str(row.family), len(classes_for_count), config)
                for row in validation_table.itertuples(index=False)
            ]
    except Exception as exc:
        print(f"Warning: parameter count could not be added: {exc}")

    validation_table.to_csv(output_dir / "candidate_validation_comparison.csv", index=False)
    winner, reason = select_candidate(validation_table, config)
    selection_payload = {
        "experiment": experiment,
        "selected_phase": str(winner["phase"]),
        "selected_family": str(winner["family"]),
        "selected_strategy": str(winner["strategy"]),
        "selected_best_epoch": int(winner["best_epoch"]),
        "selection_metric": str(config["selection"]["metric"]),
        "selection_value": float(winner[str(config["selection"]["metric"])]),
        "reason": reason,
        "test_was_used_for_selection": False,
    }
    (output_dir / "selection.json").write_text(json.dumps(selection_payload, indent=2), encoding="utf-8")

    print("\nPhase 9 finalists (validation only):")
    print(validation_table[["phase", "family", "strategy", "best_epoch", "macro_f1", "balanced_accuracy", "guardrails_passed"]].to_string(index=False))
    print(f"\nSelected: {winner['phase']} / {winner['family']} / {winner['strategy']} @ epoch {int(winner['best_epoch'])}")
    print(f"Reason: {reason}")

    if args.select_only:
        print(f"\nSelection-only outputs saved to: {output_dir}")
        return

    final_model_path = output_dir / "FINAL_MODEL.pt"
    if final_model_path.exists() and not args.force:
        raise FileExistsError(
            f"{final_model_path} already exists. Use --force only if you intentionally want to rerun Phase 9."
        )

    start = time.perf_counter()
    seed = int(config["training"]["random_seed"])
    set_seed(seed)
    device = choose_device(str(config["training"]["device"]))
    print(f"\nDevice: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")

    beats, labels, records, patients, classes, indices = load_base_arrays(config, experiment)
    encoder, encoded_labels = encode_labels(labels, classes)
    fit_indices = np.concatenate([indices["train"], indices["validation"]]).astype(np.int64)
    test_indices = indices["test"].astype(np.int64)
    if set(fit_indices.tolist()) & set(test_indices.tolist()):
        raise ValueError("Train+validation overlaps test; aborting Phase 9.")

    family = str(winner["family"])
    strategy = str(winner["strategy"])
    epochs = int(winner["best_epoch"])
    sequence_windows = None
    if family == "cnn_bilstm":
        sequence_windows = load_sequence_windows(config, experiment, indices)

    train_loader, test_loader = build_loaders(
        family, strategy, beats, encoded_labels, fit_indices, test_indices,
        encoder, config, sequence_windows
    )
    weights_np = class_weights(encoded_labels, fit_indices, len(encoder.classes_), config["imbalance"])
    model = build_model(family, len(encoder.classes_), config, device)
    loss_fn = make_loss(strategy, torch.tensor(weights_np, device=device), config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    amp_enabled = bool(config["training"]["amp"]) and device.type == "cuda"
    history = train_final(
        model, train_loader, loss_fn, optimizer, device, epochs, amp_enabled,
        float(config["training"]["gradient_clip_norm"]),
    )
    history.to_csv(output_dir / "training_history.csv", index=False)

    checkpoint = {
        "phase": "phase_09_final",
        "source_phase": str(winner["phase"]),
        "family": family,
        "strategy": strategy,
        "classes": encoder.classes_.tolist(),
        "epochs": epochs,
        "selection_metric": str(config["selection"]["metric"]),
        "selection_value": float(winner[str(config["selection"]["metric"])]),
        "model_config": config["models"][family],
        "model_state_dict": model.state_dict(),
    }
    torch.save(checkpoint, final_model_path)

    y_true, probabilities, row_indices = predict(model, test_loader, device, amp_enabled)
    metrics, per_class, cm, y_pred = evaluate(y_true, probabilities, encoder.classes_.tolist())
    pd.DataFrame(per_class).to_csv(output_dir / "per_class_metrics.csv", index=False)
    save_confusion_matrix(cm, encoder.classes_.tolist(), output_dir / "confusion_matrix.png")

    predictions = pd.DataFrame({
        "row_index": row_indices,
        "record_id": records[row_indices],
        "patient_id": patients[row_indices],
        "true_label": encoder.inverse_transform(y_true),
        "predicted_label": encoder.inverse_transform(y_pred),
    })
    for idx, name in enumerate(encoder.classes_):
        predictions[f"probability_{name}"] = probabilities[:, idx]
    predictions.to_csv(output_dir / "test_predictions.csv", index=False)

    elapsed = time.perf_counter() - start
    test_payload = {
        "overall": metrics,
        "test_evaluated_once_in_phase09": True,
        "selection_used_test": False,
        "selected_phase": str(winner["phase"]),
        "selected_family": family,
        "selected_strategy": strategy,
        "training_epochs_selected_on_validation": epochs,
        "runtime_seconds": elapsed,
    }
    (output_dir / "test_metrics.json").write_text(json.dumps(test_payload, indent=2), encoding="utf-8")

    write_report(output_dir, winner, reason, validation_table, metrics, elapsed)
    print("\nPhase 9 complete.")
    print(f"Final model: {final_model_path}")
    print(f"Report:      {output_dir / 'FINAL_REPORT.md'}")
    print(f"Metrics:     {output_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
