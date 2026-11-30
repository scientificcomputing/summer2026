"""
How accurate is the FEniCSx ground truth on IRREGULAR cells?
(MMS only verifies the rectangle.)

Solves the same cells (dataset samples 0..n-1) at several mesh densities,
samples each on a 256 x 256 grid, and compares with the finest mesh.
Use it to choose MESH_DENSITY in config.py, and report the number in the paper.

Run in Docker:
    mpirun -n 12 python3 check_ground_truth.py
    mpirun -n 12 python3 check_ground_truth.py --meshes 64 128 256 512 1024   (if it fits in memory)
"""
import argparse
import json
import os

import numpy as np
from mpi4py import MPI

import config as C
from generate_dataset import solve_single_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, default=12)
    parser.add_argument("--meshes", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--grid", type=int, default=256)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    # Largest meshes first, so the slowest jobs start early
    jobs = [(c, M) for M in sorted(args.meshes, reverse=True) for c in range(args.cells)]
    my_jobs = jobs[rank::size]

    results = []
    for cell, M in my_jobs:
        fields, _, times, _ = solve_single_sample(cell, M, [args.grid])
        phi, u = fields[args.grid]
        results.append((cell, M, u, times["total"]))
        print(f"[Rank {rank}] cell {cell}, M = {M}: {times['total']:.1f} s", flush=True)

    gathered = comm.gather(results, root=0)
    if rank != 0:
        return

    flat = [r for part in gathered for r in part]
    u = {(c, M): uu for c, M, uu, _ in flat}
    t = {}
    for c, M, _, tt in flat:
        t.setdefault(M, []).append(tt)

    ref = max(args.meshes)
    print(f"\nRelative L2 difference to M = {ref}, sampled on a {args.grid} x {args.grid} grid "
          f"({args.cells} cells):")
    print(f"{'M':>6} {'mean %':>10} {'max %':>10} {'time/sample (s)':>18}")
    rows = []
    for M in sorted(args.meshes):
        tm = float(np.mean(t[M]))
        if M == ref:
            print(f"{M:>6} {'(reference)':>21} {tm:>18.2f}")
            rows.append({"M": M, "time_s": tm})
            continue
        d = [np.linalg.norm(u[(c, M)] - u[(c, ref)]) / np.linalg.norm(u[(c, ref)])
             for c in range(args.cells)]
        print(f"{M:>6} {100 * np.mean(d):>10.3f} {100 * np.max(d):>10.3f} {tm:>18.2f}")
        rows.append({"M": M, "rel_diff_mean": float(np.mean(d)),
                     "rel_diff_max": float(np.max(d)), "time_s": tm})

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    path = os.path.join(C.RESULTS_DIR, "ground_truth_check.json")
    with open(path, "w") as fh:
        json.dump({"reference_M": ref, "grid": args.grid, "cells": args.cells, "rows": rows}, fh, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
