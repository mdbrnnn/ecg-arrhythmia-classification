from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict[str, Any]:
    with project_path(path).open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def canonical(values: np.ndarray) -> np.ndarray:
    output = []
    for value in np.asarray(values).reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            output.append(str(int(value)))
        else:
            output.append(str(value).strip())
    return np.asarray(output, dtype="<U64")


def load_metadata(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    root = project_path(config["input"]["processed_dir"])
    labels = canonical(np.load(root / "labels.npy", allow_pickle=True))
    records = canonical(np.load(root / "record_ids.npy", allow_pickle=True))
    patients = canonical(np.load(root / "patient_ids.npy", allow_pickle=True))
    n = len(labels)
    if len(records) != n or len(patients) != n:
        raise ValueError("labels, record_ids, and patient_ids are not aligned.")

    for group in config["split"].get("known_same_patient_record_groups", []):
        group = [str(value) for value in group]
        mask = np.isin(records, group)
        if set(np.unique(records[mask])) != set(group):
            raise ValueError(f"Incomplete known patient group: {group}")
        patients[mask] = "known_patient_" + "_".join(sorted(group))
    return labels, records, patients


def group_matrix(
    indices: np.ndarray,
    patients: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    groups = np.unique(patients[indices])
    matrix = np.zeros((len(groups), len(classes)), dtype=np.int64)
    group_lookup = {value: i for i, value in enumerate(groups)}
    class_lookup = {value: i for i, value in enumerate(classes)}
    for row in indices:
        matrix[group_lookup[patients[row]], class_lookup[labels[row]]] += 1
    return groups, matrix


def candidate_score(
    selected: np.ndarray,
    matrix: np.ndarray,
    fraction: float,
    minimum: int,
) -> float:
    total_counts = matrix.sum(axis=0)
    target_counts = total_counts * fraction
    selected_counts = matrix[selected].sum(axis=0)
    total_size = total_counts.sum()
    target_size = total_size * fraction
    selected_size = selected_counts.sum()

    size_error = abs(selected_size - target_size) / max(target_size, 1.0)
    # Relative error gives rare F/Q classes real influence instead of allowing
    # the majority N class to dominate the search.
    relative_class_error = np.mean(
        np.abs(selected_counts - target_counts) / np.maximum(target_counts, 1.0)
    )
    feasible = total_counts >= minimum * 3
    shortage = np.maximum(minimum - selected_counts, 0)
    shortage_penalty = np.sum(shortage[feasible] / max(minimum, 1)) * 4.0
    return float(size_error + relative_class_error + shortage_penalty)


def choose_group_partition(
    indices: np.ndarray,
    patients: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    fraction: float,
    minimum: int,
    seed: int,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    groups, matrix = group_matrix(indices, patients, labels, classes)
    if len(groups) < 3:
        raise ValueError("Too few patient groups for a train/validation/test split.")

    rng = np.random.default_rng(seed)
    target_groups = max(1, round(len(groups) * fraction))
    low = max(1, target_groups - 3)
    high = min(len(groups) - 1, target_groups + 3)
    best_score = float("inf")
    best_groups = None

    for _ in range(iterations):
        count = int(rng.integers(low, high + 1))
        selected = rng.choice(len(groups), size=count, replace=False)
        score = candidate_score(selected, matrix, fraction, minimum)
        if score < best_score:
            best_score = score
            best_groups = groups[selected]

    if best_groups is None:
        raise RuntimeError("Failed to find a grouped split.")
    selected_mask = np.isin(patients[indices], best_groups)
    return np.sort(indices[~selected_mask]), np.sort(indices[selected_mask])


def verify(
    partitions: dict[str, np.ndarray],
    patients: np.ndarray,
    records: np.ndarray,
    labels: np.ndarray,
    classes: list[str],
    minimums: dict[str, int],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    names = list(partitions)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            patient_overlap = np.intersect1d(
                np.unique(patients[partitions[left]]),
                np.unique(patients[partitions[right]]),
            )
            record_overlap = np.intersect1d(
                np.unique(records[partitions[left]]),
                np.unique(records[partitions[right]]),
            )
            if len(patient_overlap) or len(record_overlap):
                raise ValueError(
                    f"Leakage {left}/{right}: patients={patient_overlap.tolist()}, "
                    f"records={record_overlap.tolist()}"
                )

    for name, indices in partitions.items():
        counts = Counter(labels[indices].tolist())
        class_counts = {label: int(counts.get(label, 0)) for label in classes}
        below = {
            label: count
            for label, count in class_counts.items()
            if count < int(minimums[name])
        }
        if below:
            raise ValueError(
                f"{name} does not have enough samples for a reliable experiment: "
                f"{below}. Change the split seed/profile rather than training."
            )
        report[name] = {
            "beats": int(len(indices)),
            "records": int(len(np.unique(records[indices]))),
            "patients": int(len(np.unique(patients[indices]))),
            "class_counts": class_counts,
            "record_ids": sorted(np.unique(records[indices]).tolist()),
        }
    return report


def prepare_experiment(
    name: str,
    profile: dict[str, Any],
    config: dict[str, Any],
    labels: np.ndarray,
    records: np.ndarray,
    patients: np.ndarray,
) -> None:
    classes = [str(value) for value in profile["classes"]]
    excluded_records = [str(value) for value in profile["excluded_records"]]
    excluded_labels = [str(value) for value in profile["excluded_labels"]]
    keep = np.isin(labels, classes)
    if excluded_records:
        keep &= ~np.isin(records, excluded_records)
    if excluded_labels:
        keep &= ~np.isin(labels, excluded_labels)
    eligible = np.flatnonzero(keep)

    split = config["split"]
    minimums = {key: int(value) for key, value in split["minimum_samples_per_class"].items()}
    development, test = choose_group_partition(
        eligible,
        patients,
        labels,
        classes,
        float(split["test_fraction"]),
        minimums["test"],
        int(split["random_seed"]),
        int(split["search_iterations"]),
    )
    relative_validation = float(split["validation_fraction"]) / (
        float(split["train_fraction"]) + float(split["validation_fraction"])
    )
    train, validation = choose_group_partition(
        development,
        patients,
        labels,
        classes,
        relative_validation,
        minimums["validation"],
        int(split["random_seed"]) + 1,
        int(split["search_iterations"]),
    )
    partitions = {"train": train, "validation": validation, "test": test}
    summary = verify(
        partitions, patients, records, labels, classes, minimums
    )

    output_dir = project_path(split["output_root"]) / name
    output_dir.mkdir(parents=True, exist_ok=True)
    split_column = np.full(len(labels), "not_used", dtype="<U10")
    for partition, indices in partitions.items():
        np.save(output_dir / f"{partition}_indices.npy", indices.astype(np.int64))
        split_column[indices] = partition

    manifest = pd.DataFrame(
        {
            "row_index": np.arange(len(labels)),
            "split": split_column,
            "label": labels,
            "record_id": records,
            "patient_id": patients,
        }
    )
    manifest.to_csv(output_dir / "split_manifest.csv", index=False)
    metadata = {
        "experiment": name,
        "classes": classes,
        "excluded_records": excluded_records,
        "excluded_labels": excluded_labels,
        "random_seed": int(split["random_seed"]),
        "summary": summary,
    }
    (output_dir / "split_report.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n{name}")
    for partition, values in summary.items():
        print(
            f"  {partition:10s} beats={values['beats']:,} "
            f"patients={values['patients']:2d} classes={values['class_counts']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase06.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    labels, records, patients = load_metadata(config)
    for name, profile in config["experiments"].items():
        prepare_experiment(
            name, profile, config, labels, records, patients
        )
    print("\nExperiment-specific leakage-free splits are ready.")


if __name__ == "__main__":
    main()

