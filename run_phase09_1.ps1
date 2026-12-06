$ErrorActionPreference = "Stop"
Write-Host "Running Phase 9.1 - Final Stabilization..." -ForegroundColor Cyan
python -m src.training.stabilize_phase09_1 --config configs/phase09_1.yaml
if ($LASTEXITCODE -ne 0) {
    throw "Phase 9.1 failed with exit code $LASTEXITCODE"
}
Write-Host "Phase 9.1 finished successfully." -ForegroundColor Green
Write-Host "See: outputs\phase_09_1_stabilization\aami4_nonpaced" -ForegroundColor Green
