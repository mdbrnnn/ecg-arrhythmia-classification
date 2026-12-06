from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict[str, Any]:
    with project_path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def required_paths(config: dict[str, Any], experiment: str) -> tuple[Path, Path]:
    processed = project_path(config["input"]["processed_dir"])
    split_dir = project_path(config["input"]["split_root"]) / experiment
    required = [
        processed / "beats.npy",
        processed / "labels.npy",
        processed / "record_ids.npy",
        processed / "patient_ids.npy",
        split_dir / "split_report.json",
    ] + [split_dir / f"{name}_indices.npy" for name in ("train", "validation", "test")]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))
    return processed, split_dir


def make_windows(
    target_indices: np.ndarray,
    records: np.ndarray,
    record_to_rows: dict[str, np.ndarray],
    length: int,
) -> tuple[np.ndarray, int]:
    half = length // 2
    positions = {
        record: {int(row): position for position, row in enumerate(rows)}
        for record, rows in record_to_rows.items()
    }
    windows = np.empty((len(target_indices), length), dtype=np.int64)
    padded_values = 0
    offsets = np.arange(-half, half + 1)
    for output_row, target in enumerate(target_indices):
        target = int(target)
        record = str(records[target])
        rows = record_to_rows[record]
        center = positions[record][target]
        raw_positions = center + offsets
        padded_values += int(np.count_nonzero((raw_positions < 0) | (raw_positions >= len(rows))))
        windows[output_row] = rows[np.clip(raw_positions, 0, len(rows) - 1)]
    return windows, padded_values


def validate_split_isolation(indices: dict[str, np.ndarray], records: np.ndarray) -> None:
    record_sets = {name: set(records[value].astype(str)) for name, value in indices.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = record_sets[left] & record_sets[right]
        if overlap:
            raise ValueError(f"Record leakage between {left} and {right}: {sorted(overlap)}")


def build(config: dict[str, Any], experiment: str, force: bool) -> Path:
    processed, split_dir = required_paths(config, experiment)
    labels = np.load(processed / "labels.npy", allow_pickle=True).astype(str)
    records = np.load(processed / "record_ids.npy", allow_pickle=True).astype(str)
    patients = np.load(processed / "patient_ids.npy", allow_pickle=True).astype(str)
    indices = {
        name: np.asarray(np.load(split_dir / f"{name}_indices.npy"), dtype=np.int64)
        for name in ("train", "validation", "test")
    }
    if not (len(labels) == len(records) == len(patients)):
        raise ValueError("labels, record_ids and patient_ids have inconsistent lengths.")
    validate_split_isolation(indices, records)

    length = int(config["sequence"]["length"])
    if length < 3 or length % 2 == 0:
        raise ValueError("sequence.length must be an odd integer >= 3.")
    if str(config["sequence"]["padding"]) != "edge":
        raise ValueError("This phase supports sequence.padding=edge only.")

    output_dir = project_path(config["input"]["sequence_root"]) / experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "sequence_report.json"
    outputs = [output_dir / f"{name}_windows.npy" for name in indices]
    if not force and report_path.exists() and all(path.exists() for path in outputs):
        print(f"Sequence files already exist: {output_dir}")
        print("Use --force to rebuild them.")
        return output_dir

    # Phase 4 appends beats record-by-record and annotation-by-annotation. Global
    # row order is therefore the available chronological order inside each record.
    record_to_rows = {
        record: np.flatnonzero(records == record).astype(np.int64)
        for record in np.unique(records)
    }
    report: dict[str, Any] = {
        "experiment": experiment,
        "sequence_length": length,
        "center_position_zero_based": length // 2,
        "padding": "repeat first/last beat within the same record",
        "chronology_assumption": (
            "Global preprocessing row order follows MIT-BIH annotation order within each record."
        ),
        "no_cross_record_windows": True,
        "partitions": {},
    }
    for name, target_indices in indices.items():
        windows, padded_values = make_windows(target_indices, records, record_to_rows, length)
        center = windows[:, length // 2]
        if not np.array_equal(center, target_indices):
            raise AssertionError(f"Center-row mismatch in {name}.")
        if np.any(records[windows] != records[target_indices, None]):
            raise AssertionError(f"A {name} window crosses a record boundary.")
        np.save(output_dir / f"{name}_windows.npy", windows)
        context_labels = labels[windows]
        target_classes = set(labels[target_indices].tolist())
        outside_context = int(np.count_nonzero(~np.isin(context_labels, list(target_classes))))
        report["partitions"][name] = {
            "targets": int(len(target_indices)),
            "records": int(len(np.unique(records[target_indices]))),
            "patients": int(len(np.unique(patients[target_indices]))),
            "target_class_counts": dict(Counter(labels[target_indices].tolist())),
            "edge_padded_positions": padded_values,
            "context_positions_with_non_target_class": outside_context,
        }
        print(f"{name:10s}: {len(target_indices):6d} windows -> {windows.shape}")

    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved sequence indices and audit report to: {output_dir}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build leakage-safe Phase-8 beat sequences.")
    parser.add_argument("--config", default="configs/phase08.yaml")
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    experiment = args.experiment or str(config["training"]["experiment"])
    build(config, experiment, args.force)


if __name__ == "__main__":
    main()
