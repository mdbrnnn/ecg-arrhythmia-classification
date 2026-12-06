from __future__ import annotations

import argparse
import json
from pathlib import Path

import wfdb
from tqdm import tqdm

from src.utils.config import load_config, project_path


def discover_records(raw_dir: Path) -> list[str]:
    """Return record names that have signal headers in raw_dir."""
    return sorted(path.stem for path in raw_dir.glob("*.hea"))


def download_database(db_name: str, raw_dir: Path, overwrite: bool) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = discover_records(raw_dir)
    if existing and not overwrite:
        print(
            f"Found {len(existing)} existing records in {raw_dir}. "
            "Skipping download. Use --overwrite to download again."
        )
        return

    print(f"Downloading PhysioNet database '{db_name}' to {raw_dir} ...")
    wfdb.dl_database(db_name, dl_dir=str(raw_dir), keep_subdirs=False)


def validate_database(
    raw_dir: Path,
    annotation_extension: str,
    expected_fs: float,
    expected_count: int,
) -> dict:
    records = discover_records(raw_dir)
    if not records:
        raise FileNotFoundError(
            f"No WFDB .hea records were found in {raw_dir}. Run without --validate-only."
        )

    details: list[dict] = []
    failures: list[dict] = []

    for record_name in tqdm(records, desc="Validating records"):
        record_path = raw_dir / record_name
        try:
            header = wfdb.rdheader(str(record_path))
            annotation = wfdb.rdann(str(record_path), annotation_extension)
            item = {
                "record": record_name,
                "sampling_rate": float(header.fs),
                "signal_length": int(header.sig_len),
                "duration_seconds": float(header.sig_len / header.fs),
                "n_signals": int(header.n_sig),
                "signal_names": list(header.sig_name),
                "annotation_count": int(len(annotation.sample)),
            }
            details.append(item)
        except Exception as exc:
            failures.append({"record": record_name, "error": str(exc)})

    sampling_rates = sorted({row["sampling_rate"] for row in details})
    summary = {
        "status": "ok" if not failures else "failed",
        "raw_dir": str(raw_dir.resolve()),
        "record_count": len(records),
        "valid_record_count": len(details),
        "expected_record_count": expected_count,
        "record_count_matches_expected": len(records) == expected_count,
        "sampling_rates": sampling_rates,
        "sampling_rate_matches_expected": sampling_rates == [float(expected_fs)],
        "total_annotations": sum(row["annotation_count"] for row in details),
        "failures": failures,
        "records": details,
    }

    report_path = raw_dir / "download_validation_report.json"
    report_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if failures:
        raise RuntimeError(
            f"{len(failures)} records failed validation. See {report_path}."
        )
    if not summary["record_count_matches_expected"]:
        print(
            f"WARNING: found {len(records)} records; expected {expected_count}. "
            "The downloaded database may be incomplete."
        )
    if not summary["sampling_rate_matches_expected"]:
        print(
            f"WARNING: sampling rates {sampling_rates} differ from expected {expected_fs} Hz."
        )

    print(f"Validated {len(details)} records.")
    print(f"Total annotations: {summary['total_annotations']:,}")
    print(f"Validation report: {report_path.resolve()}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and validate the MIT-BIH Arrhythmia Database."
    )
    parser.add_argument("--config", default="configs/project.yaml")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    raw_dir = project_path(config["paths"]["raw_dir"])
    dataset = config["dataset"]

    if not args.validate_only:
        download_database(
            db_name=dataset["physionet_name"],
            raw_dir=raw_dir,
            overwrite=args.overwrite,
        )

    validate_database(
        raw_dir=raw_dir,
        annotation_extension=dataset["annotation_extension"],
        expected_fs=float(dataset["expected_sampling_rate"]),
        expected_count=int(dataset["expected_record_count"]),
    )


if __name__ == "__main__":
    main()

