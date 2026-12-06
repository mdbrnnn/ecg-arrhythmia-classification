from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import wfdb
from tqdm import tqdm

from src.utils.config import load_config, project_path


NON_BEAT_SYMBOLS = {
    "[", "]", "!", "x", "(", ")", "p", "t", "u", "`", "'", "^", "|", "~", "+",
    "s", "T", "*", "D", "=", '"', "@",
}

AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}


def list_records(raw_dir: Path) -> list[str]:
    return sorted(path.stem for path in raw_dir.glob("*.hea"))


def load_record(raw_dir: Path, record_name: str, ann_ext: str):
    path = raw_dir / record_name
    return wfdb.rdrecord(str(path)), wfdb.rdann(str(path), ann_ext)


def build_record_summary(raw_dir: Path, records: list[str], ann_ext: str) -> pd.DataFrame:
    rows = []
    for name in tqdm(records, desc="Reading metadata"):
        record, ann = load_record(raw_dir, name, ann_ext)
        counts = Counter(ann.symbol)
        beat_count = sum(count for symbol, count in counts.items() if symbol not in NON_BEAT_SYMBOLS)
        rows.append(
            {
                "record": name,
                "sampling_rate": record.fs,
                "signal_length": record.sig_len,
                "duration_minutes": record.sig_len / record.fs / 60,
                "n_signals": record.n_sig,
                "signal_names": "|".join(record.sig_name),
                "annotation_count": len(ann.sample),
                "estimated_beat_annotations": beat_count,
            }
        )
    return pd.DataFrame(rows)


def build_annotation_summary(raw_dir: Path, records: list[str], ann_ext: str) -> pd.DataFrame:
    rows = []
    for name in tqdm(records, desc="Counting annotations"):
        ann = wfdb.rdann(str(raw_dir / name), ann_ext)
        for symbol, count in Counter(ann.symbol).items():
            rows.append(
                {
                    "record": name,
                    "symbol": symbol,
                    "count": count,
                    "is_beat_candidate": symbol not in NON_BEAT_SYMBOLS,
                    "aami_class": AAMI_MAP.get(symbol),
                }
            )
    return pd.DataFrame(rows)


def plot_preview(
    raw_dir: Path,
    output_dir: Path,
    record_name: str,
    ann_ext: str,
    start_seconds: float,
    duration_seconds: float,
) -> None:
    record, ann = load_record(raw_dir, record_name, ann_ext)
    fs = float(record.fs)
    start = int(start_seconds * fs)
    end = min(record.sig_len, int((start_seconds + duration_seconds) * fs))
    lead_index = 0
    time = np.arange(start, end) / fs
    signal = record.p_signal[start:end, lead_index]

    mask = (ann.sample >= start) & (ann.sample < end)
    peaks = ann.sample[mask]
    symbols = np.asarray(ann.symbol, dtype=object)[mask]

    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(time, signal, linewidth=1, color="#174a7e", label=record.sig_name[lead_index])
    for sample, symbol in zip(peaks, symbols):
        local_index = int(sample - start)
        if 0 <= local_index < len(signal):
            ax.scatter(sample / fs, signal[local_index], s=18, color="#c83e4d", zorder=3)
            ax.annotate(
                str(symbol),
                (sample / fs, signal[local_index]),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set(
        title=f"MIT-BIH record {record_name}: ECG and annotations",
        xlabel="Time (s)",
        ylabel="Amplitude (mV)",
    )
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"record_{record_name}_preview.png", dpi=180)
    plt.close(fig)


def plot_class_distributions(annotation_summary: pd.DataFrame, output_dir: Path) -> None:
    symbols = (
        annotation_summary.groupby("symbol", as_index=False)["count"]
        .sum()
        .sort_values("count", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(14, 6))
    sns.barplot(data=symbols, x="symbol", y="count", ax=ax, color="#3f7cac")
    ax.set(title="MIT-BIH annotation-symbol distribution", xlabel="Symbol", ylabel="Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_dir / "annotation_symbol_distribution.png", dpi=180)
    plt.close(fig)

    aami = annotation_summary.dropna(subset=["aami_class"])
    aami = (
        aami.groupby("aami_class", as_index=False)["count"]
        .sum()
        .set_index("aami_class")
        .reindex(["N", "S", "V", "F", "Q"])
        .fillna(0)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=aami, x="aami_class", y="count", ax=ax, color="#d95f59")
    ax.set(title="Provisional AAMI five-class distribution", xlabel="AAMI class", ylabel="Count")
    fig.tight_layout()
    fig.savefig(output_dir / "aami_class_distribution.png", dpi=180)
    plt.close(fig)


def plot_rr_distribution(raw_dir: Path, records: list[str], ann_ext: str, output_dir: Path) -> dict:
    rr_values = []
    for name in tqdm(records, desc="Calculating RR intervals"):
        record, ann = load_record(raw_dir, name, ann_ext)
        beat_samples = [
            sample
            for sample, symbol in zip(ann.sample, ann.symbol)
            if symbol in AAMI_MAP
        ]
        if len(beat_samples) > 1:
            rr = np.diff(np.asarray(beat_samples)) / float(record.fs)
            rr_values.extend(rr[(rr >= 0.2) & (rr <= 3.0)].tolist())

    rr_array = np.asarray(rr_values, dtype=float)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(rr_array, bins=100, kde=True, ax=ax, color="#4d9078")
    ax.set(title="RR interval distribution", xlabel="RR interval (s)", ylabel="Count")
    fig.tight_layout()
    fig.savefig(output_dir / "rr_interval_distribution.png", dpi=180)
    plt.close(fig)

    return {
        "count": int(rr_array.size),
        "mean_seconds": float(np.mean(rr_array)),
        "std_seconds": float(np.std(rr_array)),
        "median_seconds": float(np.median(rr_array)),
        "min_seconds": float(np.min(rr_array)),
        "max_seconds": float(np.max(rr_array)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MIT-BIH exploratory data analysis.")
    parser.add_argument("--config", default="configs/project.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    raw_dir = project_path(config["paths"]["raw_dir"])
    output_dir = project_path(config["paths"]["reports_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    records = list_records(raw_dir)
    if not records:
        raise FileNotFoundError(
            f"No MIT-BIH records found in {raw_dir}. Run "
            "`python -m src.data.download_mitdb` first."
        )

    ann_ext = config["dataset"]["annotation_extension"]
    record_summary = build_record_summary(raw_dir, records, ann_ext)
    annotation_summary = build_annotation_summary(raw_dir, records, ann_ext)

    record_summary.to_csv(output_dir / "record_summary.csv", index=False)
    annotation_summary.to_csv(output_dir / "annotation_counts_by_record.csv", index=False)

    total_symbols = (
        annotation_summary.groupby(["symbol", "is_beat_candidate", "aami_class"], dropna=False)["count"]
        .sum()
        .reset_index()
        .sort_values("count", ascending=False)
    )
    total_symbols.to_csv(output_dir / "annotation_summary.csv", index=False)

    plot_preview(
        raw_dir=raw_dir,
        output_dir=output_dir,
        record_name=str(config["eda"]["preview_record"]),
        ann_ext=ann_ext,
        start_seconds=float(config["eda"]["preview_start_seconds"]),
        duration_seconds=float(config["eda"]["preview_duration_seconds"]),
    )
    plot_class_distributions(annotation_summary, output_dir)
    rr_stats = plot_rr_distribution(raw_dir, records, ann_ext, output_dir)

    aami_counts = (
        annotation_summary.dropna(subset=["aami_class"])
        .groupby("aami_class")["count"]
        .sum()
        .to_dict()
    )
    report = {
        "record_count": len(records),
        "total_annotations": int(annotation_summary["count"].sum()),
        "aami_counts": {str(key): int(value) for key, value in aami_counts.items()},
        "rr_interval_statistics": rr_stats,
        "important_note": (
            "AAMI mapping is provisional for exploration. Final label inclusion/exclusion "
            "and inter-patient split must be fixed before model training."
        ),
    }
    (output_dir / "eda_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"EDA completed. Results: {output_dir.resolve()}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

