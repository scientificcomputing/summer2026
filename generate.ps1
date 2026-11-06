Set-Location $PSScriptRoot

if (Test-Path digicells_fno_dataset.npz) {
    $stamp = Get-Date -Format "yyyyMMdd-HHmm"
    Move-Item digicells_fno_dataset.npz "digicells_fno_dataset_$stamp.npz"
}

$cores = [Environment]::ProcessorCount
docker run --rm -v "${PWD}:/root/shared" emi-fenicsx mpirun -n $cores python3 generate_dataset.py
docker run --rm -v "${PWD}:/root/shared" emi-fenicsx python3 verify_dataset.py