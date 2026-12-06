import json
from pathlib import Path

import numpy as np
import wfdb

from src.preprocessing.filters import bandpass_filter
from src.preprocessing.normalize import zscore_normalize
from src.preprocessing.segmentation import extract_beat
from src.preprocessing.label_mapping import map_label


RAW_DATA_DIR = Path("data/raw/mitdb")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_record_list():
    """
    Return all MIT-BIH record names.
    """

    records = []

    for file in RAW_DATA_DIR.glob("*.dat"):
        records.append(file.stem)

    records.sort()

    return records






def process_record(record_name):

    print(f"Processing record {record_name}")

    record_path = RAW_DATA_DIR / record_name

    record = wfdb.rdrecord(str(record_path))
    annotation = wfdb.rdann(str(record_path), "atr")

    if "MLII" in record.sig_name:
        channel = record.sig_name.index("MLII")
    else:
        channel = 0

    signal = record.p_signal[:, channel]

    signal = np.asarray(signal, dtype=np.float32)

    signal = np.nan_to_num(signal)

    filtered_signal = bandpass_filter(signal, record.fs)

    beats = []
    labels = []

    for r_peak, symbol in zip(annotation.sample, annotation.symbol):

        label = map_label(symbol)

        if label is None:
            continue

        beat = extract_beat(filtered_signal, r_peak)

        if beat is None:
            continue

        beat = zscore_normalize(beat)

        beats.append(beat)
        labels.append(label)

    return beats, labels





def main():

    all_beats = []
    all_labels = []
    all_record_ids = []
    all_patient_ids = []

    records = get_record_list()

    print("=" * 60)
    print(f"Found {len(records)} records")
    print("=" * 60)

    for record_name in records:

        beats, labels = process_record(record_name)

        all_beats.extend(beats)
        all_labels.extend(labels)

        all_record_ids.extend([record_name] * len(beats))

        # فعلاً Patient ID همان Record ID در نظر گرفته می‌شود
        # در فاز ۵ در صورت نیاز Mapping واقعی اعمال می‌شود.
        all_patient_ids.extend([record_name] * len(beats))

        print(f"{record_name}: {len(beats)} beats")

    print()
    print("=" * 60)
    print("Finished preprocessing")
    print("=" * 60)

    all_beats = np.asarray(all_beats, dtype=np.float32)
    all_labels = np.asarray(all_labels)
    all_record_ids = np.asarray(all_record_ids)
    all_patient_ids = np.asarray(all_patient_ids)

    print("Beats shape:", all_beats.shape)
    print("Labels:", all_labels.shape)

    np.save(OUTPUT_DIR / "beats.npy", all_beats)
    np.save(OUTPUT_DIR / "labels.npy", all_labels)
    np.save(OUTPUT_DIR / "record_ids.npy", all_record_ids)
    np.save(OUTPUT_DIR / "patient_ids.npy", all_patient_ids)

    unique, counts = np.unique(all_labels, return_counts=True)

    class_distribution = {}

    for label, count in zip(unique, counts):
        class_distribution[str(label)] = int(count)

    report = {
        "total_records": len(records),
        "total_beats": int(len(all_beats)),
        "segment_length": 256,
        "sampling_rate": 360,
        "classes": class_distribution
    }

    with open(
        OUTPUT_DIR / "preprocessing_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(report, f, indent=4)

    print()
    print("Files saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()