#!/usr/bin/env bash
# =============================================================================
# PART 1 OF 2: every FEniCSx step. Run INSIDE the dev container:
#
#     bash run_fenicsx.sh          (12 MPI ranks)
#     bash run_fenicsx.sh 8        (other number of ranks)
#
# Writes:
#   error_convergence.png             Fig. 1 (MMS convergence)
#   data/dataset_g{32,64,128,256}.npz the dataset, same cells at every grid
#   data/dataset_info.npz             ids, shapes, timings
#   figures/sample_verification.png   Fig. 2
#   results/ground_truth_check.json   mesh-density check (Methods)
#   results/fenicsx_timing.json       FEniCSx time per sample (Table 3)
#   logs/*.log                        everything printed
#
# Then run PART 2 on Windows:  .\run_experiments.ps1
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

RANKS="${1:-12}"
HALF=$(( RANKS / 2 > 0 ? RANKS / 2 : 1 ))
export OMP_NUM_THREADS=1      # one thread per MPI process
mkdir -p logs

step() { echo; echo "================ $1 ================"; }
start=$(date +%s)

step "1/5 Solver verification (MMS, Fig. 1)"
python3 emi_passive.py 2>&1 | tee logs/1_mms.log

step "2/5 Dataset ($RANKS ranks)"
if [ -f data/dataset_g64.npz ]; then
    echo "data/ already has a dataset. Delete the data/ folder to make a new one. Skipping."
else
    mpirun -n "$RANKS" python3 generate_dataset.py 2>&1 | tee logs/2_dataset.log
fi

step "3/5 Dataset check (Fig. 2)"
python3 verify_dataset.py 2>&1 | tee logs/3_verify.log

step "4/5 Ground-truth check ($HALF ranks, to limit memory)"
mpirun -n "$HALF" python3 check_ground_truth.py 2>&1 | tee logs/4_ground_truth.log

step "5/5 FEniCSx timing (one process, one thread)"
python3 benchmark_fenicsx.py 2>&1 | tee logs/5_fenicsx_timing.log

echo
echo "FEniCSx part finished in $(( ($(date +%s) - start) / 60 )) min."
echo "Next: open PowerShell on Windows in this folder and run  .\\run_experiments.ps1"
