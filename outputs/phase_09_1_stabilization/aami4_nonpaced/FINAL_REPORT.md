# Phase 9.1 — Final Stabilization Report

## Selected model

- Architecture: Phase-7 1D CNN
- Strategy: **mild_focal**
- Best validation epoch: **1**
- Validation Macro-F1: **0.4956**
- Validation Balanced Accuracy: **0.4876**
- Validation Accuracy: **0.9299**
- Guardrails passed: **True**
- Selection reason: highest validation Macro-F1 among candidates passing stability guardrails

## Design decision

WeightedRandomSampler was removed. Phase 9.1 compared standard cross-entropy, square-root weighted cross-entropy, and a mild focal loss while keeping the same CNN architecture.
The selected checkpoint is the best validation checkpoint; the model is not retrained from scratch on train+validation after selection, avoiding the instability observed in the earlier wrap-up run.

## Final test result

- Accuracy: **0.9434**
- Balanced Accuracy: **0.4383**
- Macro-F1: **0.4750**
- Weighted-F1: **0.9330**
- Macro PR-AUC: **0.5153**
- Macro ROC-AUC: **0.7838**

> Methodological note: the previous Phase-9 test output had already been reviewed before this stabilization phase was designed. Therefore this final test result should be described as a post-hoc stabilization result, not as an untouched-test estimate.
