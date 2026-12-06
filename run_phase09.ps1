$ErrorActionPreference = "Stop"

Write-Host "Phase 9 - Wrap-up & Final Model Selection" -ForegroundColor Cyan
Write-Host "Using the currently activated Python environment." -ForegroundColor DarkGray

python -m src.training.finalize_phase09 --config configs/phase09.yaml
if ($LASTEXITCODE -ne 0) {
    throw "Phase 9 failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "Done. Outputs are in:" -ForegroundColor Green
Write-Host "outputs\phase_09_final\aami4_nonpaced\"
