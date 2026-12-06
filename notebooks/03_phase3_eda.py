# %% [markdown]
# # Phase 3 — Exploratory analysis of MIT-BIH
#
# This file uses Jupyter/VS Code/PyCharm cell markers. It can be run interactively
# like a notebook, or executed as an ordinary Python file. First run all commands
# from the project root.

# %%
from pathlib import Path
import sys

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

# %%
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import wfdb

from src.analysis.explore_mitdb import AAMI_MAP, NON_BEAT_SYMBOLS
from src.utils.config import load_config, project_path

sns.set_theme(style="whitegrid")
config = load_config("configs/project.yaml")
raw_dir = project_path(config["paths"]["raw_dir"])
records = sorted(path.stem for path in raw_dir.glob("*.hea"))
len(records), records[:5]

# %% [markdown]
# ## Load one record and its annotations

# %%
record_name = str(config["eda"]["preview_record"])
record = wfdb.rdrecord(str(raw_dir / record_name))
annotation = wfdb.rdann(
    str(raw_dir / record_name),
    config["dataset"]["annotation_extension"],
)

print("Shape:", record.p_signal.shape)
print("Sampling rate:", record.fs)
print("Lead names:", record.sig_name)
print("First annotation symbols:", annotation.symbol[:20])

# %% [markdown]
# ## Plot a ten-second ECG section with reference annotations

# %%
start_seconds = float(config["eda"]["preview_start_seconds"])
duration_seconds = float(config["eda"]["preview_duration_seconds"])
start = int(start_seconds * record.fs)
end = int((start_seconds + duration_seconds) * record.fs)
end = min(end, record.sig_len)

time = np.arange(start, end) / record.fs
signal = record.p_signal[start:end, 0]
mask = (annotation.sample >= start) & (annotation.sample < end)

plt.figure(figsize=(16, 5))
plt.plot(time, signal, linewidth=1)
for sample, symbol in zip(
    annotation.sample[mask],
    np.asarray(annotation.symbol, dtype=object)[mask],
):
    local = sample - start
    plt.scatter(sample / record.fs, signal[local], color="red", s=18)
    plt.annotate(symbol, (sample / record.fs, signal[local]), xytext=(0, 8),
                 textcoords="offset points", ha="center")
plt.title(f"Record {record_name} — {record.sig_name[0]}")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude (mV)")
plt.show()

# %% [markdown]
# ## Count raw annotation symbols in all records

# %%
rows = []
for name in records:
    ann = wfdb.rdann(
        str(raw_dir / name),
        config["dataset"]["annotation_extension"],
    )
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

annotation_df = pd.DataFrame(rows)
symbol_counts = (
    annotation_df.groupby("symbol", as_index=False)["count"]
    .sum()
    .sort_values("count", ascending=False)
)
symbol_counts

# %%
plt.figure(figsize=(14, 6))
sns.barplot(data=symbol_counts, x="symbol", y="count", color="#3f7cac")
plt.title("MIT-BIH annotation-symbol distribution")
plt.xticks(rotation=45)
plt.show()

# %% [markdown]
# ## Provisional AAMI five-class distribution
#
# This mapping is used for exploration. The exact inclusion/exclusion rules and
# patient-level split must be finalized before training.

# %%
aami_counts = (
    annotation_df.dropna(subset=["aami_class"])
    .groupby("aami_class", as_index=False)["count"]
    .sum()
    .set_index("aami_class")
    .reindex(["N", "S", "V", "F", "Q"])
    .fillna(0)
    .reset_index()
)
aami_counts

# %%
plt.figure(figsize=(9, 5))
sns.barplot(data=aami_counts, x="aami_class", y="count", color="#d95f59")
plt.title("Provisional AAMI five-class distribution")
plt.show()

# %% [markdown]
# ## Reproducible full report
#
# Execute the following command in the project root to generate CSV, JSON, and
# PNG outputs for every record:
#
# `python -m src.analysis.explore_mitdb`

