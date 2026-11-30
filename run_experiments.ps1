# =============================================================================
# PART 2 OF 2: training, evaluation, speedup, figures and tables.
# Run in PowerShell on WINDOWS (needs the GPU), after run_fenicsx.sh:
#
#     .\run_experiments.ps1                              all 12 runs, then figures
#     .\run_experiments.ps1 -Tags baseline -Epochs 2     quick test of the whole chain
#     .\run_experiments.ps1 -Force                       redo runs that are already done
#
# A run that is already finished (runs\<tag>\summary.json exists) is skipped,
# so after a crash just start the script again. Use -Force after a quick test.
#
# Writes runs\<tag>\..., results\summary.csv, results\speedup.json,
# results\latex_tables.txt, figures\*.png and logs\*.log.
# =============================================================================
param(
    [string[]]$Tags = @("baseline", "w8", "w16", "w64", "m4", "m8", "m12", "m24",
                        "r32", "r128", "loss_h1", "loss_h1_masked"),
    [int]$Epochs = 0,
    [switch]$Force
)

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path logs | Out-Null
$start = Get-Date

function Fail($msg) { Write-Host $msg -ForegroundColor Red; exit 1 }

# --- Checks -----------------------------------------------------------------
python -c "import torch, matplotlib, numpy; print('PyTorch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
if ($LASTEXITCODE -ne 0) { Fail "Python is missing torch, numpy or matplotlib (pip install ...)." }
python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if ($LASTEXITCODE -ne 0) { Fail "PyTorch does not see the GPU. Install a CUDA build of PyTorch (pytorch.org) and try again." }
if (-not (Test-Path data\dataset_g64.npz)) { Fail "No dataset found. Run 'bash run_fenicsx.sh' in the dev container first." }

$epochArgs = @()
if ($Epochs -gt 0) { $epochArgs = @("--epochs", "$Epochs") }

# --- Train and evaluate every run -----------------------------------------------
$i = 0
foreach ($t in $Tags) {
    $i++
    Write-Host "`n================ [$i/$($Tags.Count)] $t ================" -ForegroundColor Cyan
    if ((Test-Path "runs\$t\summary.json") -and -not $Force) {
        Write-Host "Already trained; skipping training (use -Force to redo)."
    } else {
        python -u train.py --tag $t @epochArgs | Tee-Object -FilePath "logs\train_$t.log"
        if ($LASTEXITCODE -ne 0) { Fail "Training '$t' failed; see logs\train_$t.log" }
    }
    python -u evaluate.py --tag $t | Tee-Object -FilePath "logs\evaluate_$t.log"
    if ($LASTEXITCODE -ne 0) { Fail "Evaluation '$t' failed; see logs\evaluate_$t.log" }
}

# --- Speedup (Table 3) -----------------------------------------------------------
Write-Host "`n================ Speedup ================" -ForegroundColor Cyan
if (Test-Path "runs\baseline\model.pth") {
    python -u benchmark.py --tag baseline | Tee-Object -FilePath "logs\benchmark.log"
} else {
    Write-Host "No baseline model yet; skipping the speedup table."
}

# --- Figures and tables ----------------------------------------------------------
Write-Host "`n================ Figures and tables ================" -ForegroundColor Cyan
python -u make_figures.py | Tee-Object -FilePath "logs\figures.log"

$min = [math]::Round(((Get-Date) - $start).TotalMinutes, 1)
Write-Host "`nDone in $min min. Figures: figures\   Tables and numbers: results\latex_tables.txt" -ForegroundColor Green
