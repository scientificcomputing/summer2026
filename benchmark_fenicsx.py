"""
Times FEniCSx for ONE sample on ONE process, for the speedup table (Table 3).

Run in Docker WITHOUT mpirun, single-threaded:
    docker run --rm -e OMP_NUM_THREADS=1 -v "${PWD}:/root/shared" emi-fenicsx python3 benchmark_fenicsx.py

Phases timed per sample:
    geometry : mesh, cell tags, submeshes, interface
    solve    : function spaces, forms, assembly and linear solve
    sample   : evaluation on the training grid
    total    : everything (= end-to-end; this is what the FNO replaces)
"""
import argparse
import json
import os

import numpy as np

import config as C
from generate_dataset import solve_single_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--mesh", type=int, default=C.MESH_DENSITY)
    parser.add_argument("--grid", type=int, default=C.TRAIN_RES)
    args = parser.parse_args()

    # Warm-up: the first solve includes form compilation (JIT), which is cached afterwards
    for i in range(args.warmup):
        solve_single_sample(i, args.mesh, [args.grid])

    rows = []
    for i in range(args.n):
        _, _, t, _ = solve_single_sample(i, args.mesh, [args.grid])
        rows.append(t)
        print(f"Sample {i}: total {t['total'] * 1000:.1f} ms (solve {t['solve'] * 1000:.1f} ms)", flush=True)

    out = {"mesh": args.mesh, "grid": args.grid, "n": args.n}
    print(f"\nFEniCSx, one process, M = {args.mesh}, grid {args.grid}, {args.n} cells:")
    for key in ["geometry", "solve", "sample", "total"]:
        v = np.array([r[key] for r in rows]) * 1000
        out[f"{key}_ms_mean"] = float(v.mean())
        out[f"{key}_ms_std"] = float(v.std())
        print(f"  {key:>8}: {v.mean():9.1f} +- {v.std():.1f} ms")

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    path = os.path.join(C.RESULTS_DIR, "fenicsx_timing.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
