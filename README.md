# ECG Arrhythmia Classification with the MIT-BIH Database

An independent bachelor's research project investigating heartbeat classification from ECG signals. The project implements a modular pipeline for data acquisition, signal preprocessing, patient-grouped splitting, classical machine learning, deep learning, class imbalance experiments and model evaluation.

The objective is to investigate the challenges of ECG beat classification, particularly minority-class recognition, rather than to develop a clinically validated diagnostic system.

## Key Research Findings

- **Model complexity does not guarantee better performance.** The compact 1D CNN achieved a validation Macro-F1 of 0.5294 with 113,252 parameters, outperforming the CNN–BiLSTM–Attention architecture, which achieved 0.4926 with 544,933 parameters.
- **Class imbalance remains the primary challenge.** Despite evaluating SMOTE, weighted losses, oversampling, focal loss and ECG-specific augmentation, minority-class recognition remained limited.
- **Model stabilization involves trade-offs.** The Phase 9.1 stabilization experiment reduced excessive false positives observed during Phase 9, although minority-class recall remained limited.
- **Accuracy alone is misleading.** The final model achieved 94.34% accuracy but a Macro-F1 of 0.4750 and balanced accuracy of 43.83%.
- **Classical baselines remain competitive.** The Random Forest baseline achieved a historical test Macro-F1 of 0.5047, demonstrating that deep learning does not necessarily outperform classical machine learning in this setting.

The final CNN represents the selected stabilized deep-learning model, rather than the best-performing model across every historical experiment.

## Dataset and methodology

The project uses the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) from PhysioNet, containing 48 ECG recordings sampled at 360 Hz. The preprocessing pipeline includes filtering, 256-sample heartbeat segmentation, normalization and AAMI label mapping. The main four-class experiment excludes paced records 102, 104, 107 and 217; a five-class setup is also included in the experimental code.

The Phase 5 split configuration ([`configs/split.yaml`](configs/split.yaml)) uses patient-grouped splitting with seed 42. The later experiment-specific split generator ([`src/splitting/prepare_experiments.py`](src/splitting/prepare_experiments.py)) uses [`configs/phase06.yaml`](configs/phase06.yaml) and targets 65% training, 15% validation and 20% test. It groups records 201 and 202 together and checks for patient/record overlap between partitions. The actual proportions can differ from the targets because entire patient groups are assigned together. Phase 9.1 consumes the experiment-specific `aami4_nonpaced` split rather than the earlier Phase 5 split.

## Research pipeline

| Phase | Objective |
| --- | --- |
| 1 | Environment setup and dependency checks |
| 2 | Dataset acquisition and validation |
| 3 | Exploratory analysis of ECG recordings, annotations, class distributions and RR intervals |
| 4 | Signal filtering, beat segmentation, normalization and label mapping |
| 5 | Patient-grouped splitting and leakage checks |
| 6 | Classical baselines and class imbalance mitigation |
| 7 | 1D CNN experiments with weighted cross-entropy, focal loss, sampling and augmentation |
| 8 | CNN–BiLSTM–attention experiments using nine-beat sequences |
| 9 | Comparison of model families and final model selection |
| 9.1 | Stabilization and validation-based checkpoint selection |

## Final model (Phase 9.1)

| Setting | Value |
| --- | --- |
| Architecture | 1D CNN |
| Channels | 32, 64, 128 |
| Kernel sizes | 7, 5, 3 |
| Dropout | 0.35 |
| Selected strategy | Mild focal loss (`mild_focal`) |
| Focal gamma | 1.0 |
| Selection metric | Validation macro F1 |
| Best validation epoch | 1 |
| Weighted random sampling | Not used |

Phase 9.1 compared three loss strategies while keeping the CNN architecture fixed. The selected checkpoint was retained rather than retraining on the combined training and validation sets.

| Candidate | Validation accuracy | Validation macro F1 | Stability guardrails |
| --- | ---: | ---: | --- |
| Standard cross-entropy | 93.66% | 0.4894 | Passed |
| Square-root weighted cross-entropy | 91.05% | 0.4855 | Failed |
| Mild focal loss | 92.99% | **0.4956** | Passed |

## Results

The following results are from the Phase 9.1 post-hoc stabilization evaluation.

| Metric | Value |
| --- | ---: |
| Accuracy | 94.34% |
| Balanced accuracy | 43.83% |
| Macro F1 | 0.4750 |
| Weighted F1 | 0.9330 |
| Macro precision | 0.5775 |
| Macro recall | 0.4383 |
| Macro PR-AUC (one-vs-rest) | 0.5153 |
| Macro ROC-AUC (one-vs-rest) | 0.7838 |

### Per-class performance

| AAMI class | Precision | Recall | F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| N — Normal/non-ectopic | 0.9489 | 0.9916 | 0.9698 | 18,243 |
| S — Supraventricular ectopic | 0.3982 | 0.0781 | 0.1306 | 576 |
| V — Ventricular ectopic | 0.9628 | 0.6835 | 0.7995 | 1,365 |
| F — Fusion | 0.0000 | 0.0000 | 0.0000 | 29 |

### Confusion matrix

![Phase 9.1 final confusion matrix](outputs/phase_09_1_stabilization/aami4_nonpaced/confusion_matrix.png)

See the [final stabilization report](outputs/phase_09_1_stabilization/aami4_nonpaced/FINAL_REPORT.md), [test metrics](outputs/phase_09_1_stabilization/aami4_nonpaced/test_metrics.json), and [candidate comparison](outputs/phase_09_1_stabilization/aami4_nonpaced/candidate_validation_comparison.csv) for the recorded results.

## Limitations and future work

- The test set is highly imbalanced. A classifier predicting only N would obtain approximately 90.25% accuracy, so accuracy alone is insufficient to evaluate this task.
- Recognition of the S and F classes remains poor, despite experiments addressing class imbalance.
- Phase 9 test results were inspected before Phase 9.1 was designed. Although Phase 9.1 checkpoint selection was based on validation performance, its test results are post-hoc and should not be interpreted as an untouched-test estimate.
- Future work could investigate minority-class recognition, more robust validation and independent held-out or external evaluation.

## Repository structure

```text
configs/       # YAML experiment settings
notebooks/     # Exploratory analysis script
src/
  analysis/       # Exploratory analysis
  data/           # Dataset download and sequence construction
  models/         # Neural network architectures
  preprocessing/  # Filtering, segmentation, normalization and labels
  splitting/      # Dataset partitioning and experiment preparation
  training/       # Baselines, neural networks and model selection
  utils/          # Configuration utilities
outputs/       # Selected experiment reports and plots
check_environment.py
requirements.txt
run_phase09.ps1
run_phase09_1.ps1
```

## Environment setup (Windows PowerShell)

The original development environment used Python 3.9.13 and PyTorch 2.6.0 with the CUDA 12.4 build. The instructions below target reproduction of that historical environment; Python 3.9 is no longer supported upstream. The CPU alternative has not yet been tested with this project.

Run the following from the repository root with Python 3.9 installed:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\python.exe --version
```

Install core dependencies using the new environment's Python:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install one PyTorch build (not both):

```powershell
# Original CUDA 12.4 build (requires compatible NVIDIA hardware and driver)
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

Or, for CPU-only installation:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Check the environment:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe check_environment.py
```

The dependency file pins the known core versions and retains ranges for packages whose original versions have not yet been confirmed. A fresh installation and full pipeline execution have not yet been validated.

## Running the project

The dataset, generated arrays, individual predictions and trained model checkpoints are intentionally excluded from Git. The repository includes historical evaluation outputs so that results can be inspected without retraining. The following commands are derived from the source entry points and YAML configurations, but have not yet been validated in a fresh Windows environment.

**Important:** run reproduction experiments in a separate clone or working copy. These scripts can overwrite existing reports, figures and checkpoints under `outputs/`. Training from scratch may require substantial time and memory, and exact results may vary with hardware and package versions.

### 1. Download and prepare the data

From the repository root, after completing environment setup:

```powershell
.\.venv\Scripts\python.exe -m src.data.download_mitdb
.\.venv\Scripts\python.exe -m src.analysis.explore_mitdb
.\.venv\Scripts\python.exe -m src.preprocessing.preprocess_dataset
.\.venv\Scripts\python.exe -m src.splitting.create_splits
.\.venv\Scripts\python.exe -m src.splitting.prepare_experiments
```

The download script obtains the PhysioNet MIT-BIH data. Preprocessing generates heartbeat arrays under `data/processed/`. The final command creates experiment-specific split indices and reports for `aami4_nonpaced` and `aami5_all` under `data/splits/`. The EDA and initial Phase 5 split are part of the historical workflow but are not prerequisites for Phase 9.1.

### 2. Reproduce the final stabilization experiment (Phase 9.1)

```powershell
.\.venv\Scripts\python.exe -m src.training.stabilize_phase09_1 --config configs/phase09_1.yaml
```

This trains the three CNN candidates and selects a checkpoint using validation metrics before evaluating the test split. It requires the processed arrays and experiment-specific splits, not the earlier trained checkpoints. Use `--validation-only` if you want to train and select candidates without evaluating the test split. Even this option writes output files.

### 3. Optional: reproduce earlier experiments

The following commands run the development (training/validation) experiments for the main four-class setup:

```powershell
.\.venv\Scripts\python.exe -m src.training.train_baselines --experiment aami4_nonpaced --stage develop
.\.venv\Scripts\python.exe -m src.training.train_imbalance_baselines --experiment aami4_nonpaced --stage develop
.\.venv\Scripts\python.exe -m src.training.train_cnn --experiment aami4_nonpaced --stage develop
.\.venv\Scripts\python.exe -m src.data.build_sequences --experiment aami4_nonpaced
.\.venv\Scripts\python.exe -m src.training.train_sequence_model --experiment aami4_nonpaced --stage develop
```

Phase 9 compares the Phase 7 and Phase 8 development results. To reproduce the historical wrap-up, after these outputs and arrays exist:

```powershell
.\.venv\Scripts\python.exe -m src.training.finalize_phase09 --config configs/phase09.yaml
```

Use `--select-only` for candidate selection without retraining or test evaluation. Phase 9.1 is a subsequent stabilization experiment; it does not load Phase 9's trained checkpoint. The historical test-set reuse limitation described above still applies.

## Intended use

This project is for educational and research purposes only. It is not a clinical diagnostic tool and has not been validated for medical use.

## Dataset attribution

MIT-BIH Arrhythmia Database, PhysioNet. See the [dataset page](https://physionet.org/content/mitdb/1.0.0/) for the original citation and data-use terms.
