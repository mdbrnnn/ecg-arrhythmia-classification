from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Arrays:
    beats: np.ndarray
    labels: np.ndarray
    records: np.ndarray
    patients: np.ndarray


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = resolve(path)
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def canonical_ids(values: np.ndarray) -> np.ndarray:
    """Convert numeric/byte/object identifiers to stable strings."""
    output: list[str] = []
    for value in np.asarray(values).reshape(-1):
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, (float, np.floating)) and float(value).is_integer():
            output.append(str(int(value)))
        else:
            output.append(str(value).strip())
    return np.asarray(output, dtype=str)


def load_arrays(config: dict[str, Any]) -> Arrays:
    source = config["input"]
    processed_dir = resolve(source["processed_dir"])

    paths = {
        "beats": processed_dir / source["beats_file"],
        "labels": processed_dir / source["labels_file"],
        "records": processed_dir / source["record_ids_file"],
        "patients": processed_dir / source["patient_ids_file"],
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required phase-4 files:\n" + "\n".join(missing))

    return Arrays(
        beats=np.load(paths["beats"], mmap_mode="r"),
        labels=np.load(paths["labels"], allow_pickle=True),
        records=canonical_ids(np.load(paths["records"], allow_pickle=True)),
        patients=canonical_ids(np.load(paths["patients"], allow_pickle=True)),
    )


def enforce_known_patient_groups(arrays: Arrays, config: dict[str, Any]) -> Arrays:
    """Force records known to share one subject into the same split group."""
    patients = np.asarray(arrays.patients, dtype="<U64").copy()
    for group in config["split"].get("known_same_patient_record_groups", []):
        records = [str(value) for value in group]
        mask = np.isin(arrays.records, records)
        observed = sorted(np.unique(arrays.records[mask]).tolist())
        if observed != sorted(records):
            raise ValueError(
                f"Known same-patient record group {records} is incomplete; "
                f"found {observed}."
            )
        patients[mask] = "known_patient_" + "_".join(sorted(records))
    return Arrays(
        beats=arrays.beats,
        labels=arrays.labels,
        records=arrays.records,
        patients=patients,
    )


def normalize_labels(
    raw_labels: np.ndarray,
    integer_class_names: dict[str, str],
) -> tuple[np.ndarray, list[str], dict[str, str]]:
    labels = np.asarray(raw_labels).reshape(-1)
    mapping = {str(key): str(value) for key, value in integer_class_names.items()}

    if labels.dtype.kind in "iu":
        canonical = np.asarray([mapping.get(str(int(x)), str(int(x))) for x in labels])
        raw_to_name = {
            str(int(x)): mapping.get(str(int(x)), str(int(x)))
            for x in np.unique(labels)
        }
    elif labels.dtype.kind == "f":
        if not np.all(np.isfinite(labels)) or not np.all(labels == labels.astype(int)):
            raise ValueError("Floating labels must be finite integer-valued class IDs.")
        canonical = np.asarray(
            [mapping.get(str(int(x)), str(int(x))) for x in labels],
            dtype=str,
        )
        raw_to_name = {
            str(int(x)): mapping.get(str(int(x)), str(int(x)))
            for x in np.unique(labels)
        }
    else:
        canonical = canonical_ids(labels)
        raw_to_name = {name: name for name in np.unique(canonical)}

    preferred_order = ["N", "S", "V", "F", "Q"]
    observed = set(canonical.tolist())
    class_names = [name for name in preferred_order if name in observed]
    class_names.extend(sorted(observed.difference(class_names)))
    return canonical, class_names, raw_to_name


def array_audit(
    arrays: Arrays,
    labels: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    checks = config["quality_checks"]
    lengths = {
        "beats": int(arrays.beats.shape[0]),
        "labels": int(arrays.labels.shape[0]),
        "record_ids": int(arrays.records.shape[0]),
        "patient_ids": int(arrays.patients.shape[0]),
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Phase-4 arrays are not aligned: {lengths}")
    if arrays.beats.ndim != 2:
        raise ValueError(f"beats.npy must be 2-D [beat, sample], got {arrays.beats.shape}")
    expected_length = int(checks["expected_beat_length"])
    if arrays.beats.shape[1] != expected_length:
        raise ValueError(
            f"Expected beat length {expected_length}; got {arrays.beats.shape[1]}."
        )
    if np.any(arrays.records == "") or np.any(arrays.patients == ""):
        raise ValueError("Empty record_id or patient_id detected.")

    # Scan memory-mapped beats in chunks to avoid a large RAM copy.
    finite = True
    absolute_max = 0.0
    sum_value = 0.0
    sum_square = 0.0
    element_count = 0
    chunk_size = 8192
    for start in range(0, arrays.beats.shape[0], chunk_size):
        chunk = np.asarray(arrays.beats[start : start + chunk_size], dtype=np.float64)
        finite = finite and bool(np.isfinite(chunk).all())
        if chunk.size:
            absolute_max = max(absolute_max, float(np.nanmax(np.abs(chunk))))
            sum_value += float(np.nansum(chunk))
            sum_square += float(np.nansum(chunk * chunk))
            element_count += int(chunk.size)

    if checks["require_finite_beats"] and not finite:
        raise ValueError("beats.npy contains NaN or infinite values.")

    mean = sum_value / max(element_count, 1)
    variance = max(sum_square / max(element_count, 1) - mean * mean, 0.0)
    std = variance**0.5
    unique_records = np.unique(arrays.records)

    warnings: list[str] = []
    expected_records = int(checks["expected_record_count"])
    if len(unique_records) != expected_records:
        warnings.append(
            f"Expected {expected_records} records but found {len(unique_records)}."
        )
    threshold = float(checks["maximum_absolute_value_warning"])
    if absolute_max > threshold:
        warnings.append(
            f"Maximum absolute beat value {absolute_max:.4f} exceeds warning "
            f"threshold {threshold:.4f}; inspect normalization/filtering."
        )

    return {
        "array_lengths": lengths,
        "beats_shape": list(arrays.beats.shape),
        "beats_dtype": str(arrays.beats.dtype),
        "labels_dtype": str(arrays.labels.dtype),
        "finite_beats": finite,
        "global_beat_mean": mean,
        "global_beat_std": std,
        "maximum_absolute_beat_value": absolute_max,
        "unique_record_count": int(len(unique_records)),
        "unique_patient_count": int(len(np.unique(arrays.patients))),
        "class_counts": dict(Counter(labels.tolist())),
        "warnings": warnings,
    }


def group_class_matrix(
    indices: np.ndarray,
    groups: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    unique_groups = np.unique(groups[indices])
    matrix = np.zeros((len(unique_groups), len(class_names)), dtype=np.int64)
    class_to_index = {name: index for index, name in enumerate(class_names)}
    group_to_index = {name: index for index, name in enumerate(unique_groups)}
    for row in indices:
        matrix[group_to_index[groups[row]], class_to_index[labels[row]]] += 1
    return unique_groups, matrix


def split_grouped_indices(
    candidate_indices: np.ndarray,
    groups: np.ndarray,
    labels: np.ndarray,
    class_names: list[str],
    validation_fraction: float,
    seed: int,
    iterations: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomized group search balancing size and class distribution."""
    unique_groups, matrix = group_class_matrix(
        candidate_indices, groups, labels, class_names
    )
    if len(unique_groups) < 2:
        raise ValueError("At least two unique groups are required for a grouped split.")

    group_sizes = matrix.sum(axis=1)
    total_size = group_sizes.sum()
    target_size = validation_fraction * total_size
    global_props = matrix.sum(axis=0) / max(total_size, 1)
    target_group_count = max(1, round(validation_fraction * len(unique_groups)))
    rng = np.random.default_rng(seed)

    best_score = float("inf")
    best_validation_groups: np.ndarray | None = None
    min_count = max(1, target_group_count - 2)
    max_count = min(len(unique_groups) - 1, target_group_count + 2)

    for _ in range(iterations):
        count = int(rng.integers(min_count, max_count + 1))
        selected = rng.choice(len(unique_groups), size=count, replace=False)
        val_counts = matrix[selected].sum(axis=0)
        val_size = val_counts.sum()
        if val_size == 0 or val_size == total_size:
            continue

        size_error = abs(val_size - target_size) / max(total_size, 1)
        val_props = val_counts / val_size
        active = matrix.sum(axis=0) > 0
        distribution_error = float(np.mean(np.abs(val_props[active] - global_props[active])))
        missing_penalty = float(np.sum((val_counts == 0) & active)) * 0.10
        score = size_error + distribution_error + missing_penalty
        if score < best_score:
            best_score = score
            best_validation_groups = unique_groups[selected]

    if best_validation_groups is None:
        raise RuntimeError("Could not create a valid grouped train/validation split.")

    validation_mask = np.isin(groups[candidate_indices], best_validation_groups)
    validation_indices = candidate_indices[validation_mask]
    train_indices = candidate_indices[~validation_mask]
    return np.sort(train_indices), np.sort(validation_indices)


def create_de_chazal_split(
    arrays: Arrays,
    labels: np.ndarray,
    class_names: list[str],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    split = config["split"]
    ds1 = {str(x) for x in split["ds1_records"]}
    ds2 = {str(x) for x in split["ds2_records"]}
    excluded = {str(x) for x in split["excluded_records"]}

    if ds1 & ds2 or ds1 & excluded or ds2 & excluded:
        raise ValueError("DS1, DS2, and excluded record lists must be disjoint.")

    observed = set(np.unique(arrays.records).tolist())
    configured = ds1 | ds2 | excluded
    missing = sorted((ds1 | ds2).difference(observed))
    unknown = sorted(observed.difference(configured))
    if missing:
        raise ValueError(f"Configured DS1/DS2 records missing from processed data: {missing}")
    if unknown:
        raise ValueError(
            "Processed records are not assigned to DS1, DS2, or excluded: "
            f"{unknown}"
        )

    development = np.flatnonzero(np.isin(arrays.records, sorted(ds1)))
    test = np.flatnonzero(np.isin(arrays.records, sorted(ds2)))
    excluded_indices = np.flatnonzero(np.isin(arrays.records, sorted(excluded)))

    train, validation = split_grouped_indices(
        candidate_indices=development,
        groups=arrays.patients,
        labels=labels,
        class_names=class_names,
        validation_fraction=float(split["validation_fraction_of_development"]),
        seed=int(split["random_seed"]),
        iterations=int(split["search_iterations"]),
    )
    return {"train": train, "validation": validation, "test": np.sort(test)}, excluded_indices


def create_patient_grouped_split(
    arrays: Arrays,
    labels: np.ndarray,
    class_names: list[str],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    split = config["split"]
    excluded_records = {
        str(value) for value in split.get("excluded_records", [])
    }
    excluded_indices = np.flatnonzero(
        np.isin(arrays.records, sorted(excluded_records))
    )
    all_indices = np.flatnonzero(
        ~np.isin(arrays.records, sorted(excluded_records))
    )
    development, test = split_grouped_indices(
        candidate_indices=all_indices,
        groups=arrays.patients,
        labels=labels,
        class_names=class_names,
        validation_fraction=float(split["test_fraction_for_patient_grouped"]),
        seed=int(split["random_seed"]),
        iterations=int(split["search_iterations"]),
    )
    train, validation = split_grouped_indices(
        candidate_indices=development,
        groups=arrays.patients,
        labels=labels,
        class_names=class_names,
        validation_fraction=float(split["validation_fraction_of_development"]),
        seed=int(split["random_seed"]) + 1,
        iterations=int(split["search_iterations"]),
    )
    return {
        "train": train,
        "validation": validation,
        "test": np.sort(test),
    }, np.sort(excluded_indices)


def assert_no_leakage(
    partitions: dict[str, np.ndarray],
    records: np.ndarray,
    patients: np.ndarray,
) -> dict[str, Any]:
    names = ["train", "validation", "test"]
    report: dict[str, Any] = {}
    for left_index, left in enumerate(names):
        for right in names[left_index + 1 :]:
            row_overlap = np.intersect1d(partitions[left], partitions[right])
            record_overlap = np.intersect1d(
                np.unique(records[partitions[left]]),
                np.unique(records[partitions[right]]),
            )
            patient_overlap = np.intersect1d(
                np.unique(patients[partitions[left]]),
                np.unique(patients[partitions[right]]),
            )
            key = f"{left}_vs_{right}"
            report[key] = {
                "row_overlap_count": int(len(row_overlap)),
                "record_overlap": record_overlap.tolist(),
                "patient_overlap": patient_overlap.tolist(),
            }
            if len(row_overlap) or len(record_overlap) or len(patient_overlap):
                raise ValueError(f"Data leakage detected for {key}: {report[key]}")
    return report


def check_class_coverage(
    partitions: dict[str, np.ndarray],
    labels: np.ndarray,
    class_names: list[str],
    quality: dict[str, Any],
) -> dict[str, Any]:
    requirements = {
        "train": bool(quality["require_all_classes_in_train"]),
        "validation": bool(quality["require_all_classes_in_validation"]),
        "test": bool(quality["require_all_classes_in_test"]),
    }
    result = {}
    for name, indices in partitions.items():
        observed = set(labels[indices].tolist())
        missing = [class_name for class_name in class_names if class_name not in observed]
        result[name] = {"observed": sorted(observed), "missing": missing}
        if requirements[name] and missing:
            raise ValueError(f"{name} split is missing required classes: {missing}")
    return result


def partition_summary(
    name: str,
    indices: np.ndarray,
    labels: np.ndarray,
    records: np.ndarray,
    patients: np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    counts = Counter(labels[indices].tolist())
    total = int(len(indices))
    return {
        "partition": name,
        "beat_count": total,
        "record_count": int(len(np.unique(records[indices]))),
        "patient_count": int(len(np.unique(patients[indices]))),
        "records": sorted(np.unique(records[indices]).tolist()),
        "patients": sorted(np.unique(patients[indices]).tolist()),
        "class_counts": {name: int(counts.get(name, 0)) for name in class_names},
        "class_fractions": {
            class_name: float(counts.get(class_name, 0) / max(total, 1))
            for class_name in class_names
        },
    }


def write_outputs(
    arrays: Arrays,
    labels: np.ndarray,
    class_names: list[str],
    raw_to_name: dict[str, str],
    partitions: dict[str, np.ndarray],
    excluded_indices: np.ndarray,
    audit: dict[str, Any],
    leakage: dict[str, Any],
    coverage: dict[str, Any],
    config: dict[str, Any],
) -> None:
    split_dir = resolve(config["output"]["split_dir"])
    report_dir = resolve(config["output"]["report_dir"])
    split_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    manifest = np.full(len(labels), "excluded", dtype="<U10")
    for name, indices in partitions.items():
        np.save(split_dir / f"{name}_indices.npy", indices.astype(np.int64))
        manifest[indices] = name
    np.save(split_dir / "excluded_indices.npy", excluded_indices.astype(np.int64))

    if np.any(manifest == "excluded"):
        expected_excluded = np.sort(excluded_indices)
        actual_excluded = np.flatnonzero(manifest == "excluded")
        if not np.array_equal(expected_excluded, actual_excluded):
            raise ValueError("Some rows were neither assigned nor intentionally excluded.")

    manifest_table = pd.DataFrame(
        {
            "row_index": np.arange(len(labels)),
            "split": manifest,
            "record_id": arrays.records,
            "patient_id": arrays.patients,
            "label": labels,
        }
    )
    manifest_table.to_csv(split_dir / "split_manifest.csv", index=False)

    summary = {
        name: partition_summary(
            name, indices, labels, arrays.records, arrays.patients, class_names
        )
        for name, indices in partitions.items()
    }
    rows = []
    for partition, values in summary.items():
        row = {
            "partition": partition,
            "beat_count": values["beat_count"],
            "record_count": values["record_count"],
            "patient_count": values["patient_count"],
        }
        for class_name in class_names:
            row[f"{class_name}_count"] = values["class_counts"][class_name]
            row[f"{class_name}_fraction"] = values["class_fractions"][class_name]
        rows.append(row)
    pd.DataFrame(rows).to_csv(report_dir / "split_summary.csv", index=False)

    report = {
        "strategy": config["split"]["strategy"],
        "random_seed": int(config["split"]["random_seed"]),
        "class_names": class_names,
        "raw_label_to_class_name": raw_to_name,
        "phase_4_audit": audit,
        "partition_summary": summary,
        "excluded": {
            "beat_count": int(len(excluded_indices)),
            "records": sorted(np.unique(arrays.records[excluded_indices]).tolist())
            if len(excluded_indices)
            else [],
        },
        "leakage_checks": leakage,
        "class_coverage": coverage,
    }
    report_path = report_dir / "split_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    digest = hashlib.sha256()
    for name in ["train", "validation", "test"]:
        digest.update(np.asarray(partitions[name], dtype=np.int64).tobytes())
    (split_dir / "split_fingerprint.txt").write_text(
        digest.hexdigest() + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("PHASE 5 COMPLETED — LEAKAGE-SAFE SPLIT")
    print("=" * 72)
    for row in rows:
        counts = ", ".join(
            f"{class_name}={row[f'{class_name}_count']:,}"
            for class_name in class_names
        )
        print(
            f"{row['partition']:10s}: beats={row['beat_count']:,}, "
            f"records={row['record_count']}, patients={row['patient_count']} | {counts}"
        )
    print(f"Excluded beats: {len(excluded_indices):,}")
    print("Patient leakage: NONE")
    print(f"Split files: {split_dir}")
    print(f"Report: {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit phase-4 arrays and create leakage-safe MIT-BIH splits."
    )
    parser.add_argument("--config", default="configs/split.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    arrays = enforce_known_patient_groups(load_arrays(config), config)
    labels, class_names, raw_to_name = normalize_labels(
        arrays.labels,
        config["labels"]["integer_class_names"],
    )
    audit = array_audit(arrays, labels, config)

    strategy = config["split"]["strategy"]
    if strategy == "de_chazal":
        partitions, excluded_indices = create_de_chazal_split(
            arrays, labels, class_names, config
        )
    elif strategy == "patient_grouped":
        partitions, excluded_indices = create_patient_grouped_split(
            arrays, labels, class_names, config
        )
    else:
        raise ValueError(
            f"Unknown split strategy {strategy!r}; use "
            "'de_chazal' or 'patient_grouped'."
        )

    leakage = assert_no_leakage(partitions, arrays.records, arrays.patients)
    coverage = check_class_coverage(
        partitions, labels, class_names, config["quality_checks"]
    )
    write_outputs(
        arrays=arrays,
        labels=labels,
        class_names=class_names,
        raw_to_name=raw_to_name,
        partitions=partitions,
        excluded_indices=excluded_indices,
        audit=audit,
        leakage=leakage,
        coverage=coverage,
        config=config,
    )


if __name__ == "__main__":
    main()
