"""
Checks the generated datasets and makes Fig. 2 (figures/sample_verification.png).

Run (host or Docker):
    python verify_dataset.py
    python verify_dataset.py --data-dir data_pilot      (pilot run)
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=C.DATA_DIR)
    parser.add_argument("--sample", type=int, default=0)
    args = parser.parse_args()

    info = np.load(os.path.join(args.data_dir, "dataset_info.npz"))
    grids = info["grids"].tolist()
    total = info["times"][:, 3]
    print(f"Samples OK: {len(info['ids'])}, failed: {len(info['failed'])}, "
          f"mesh density: {int(info['mesh_density'])}, grids: {grids}")
    print(f"Time per sample (one core): {total.mean():.2f} +- {total.std():.2f} s "
          f"(solve {info['times'][:, 1].mean():.2f} s, sampling {info['times'][:, 2].mean():.2f} s)")

    problems = 0
    for res in grids:
        d = np.load(C.dataset_path(res, args.data_dir))
        inputs, targets, ids = d["inputs"], d["targets"], d["ids"]
        print(f"\n{res} x {res}: inputs {inputs.shape}, targets {targets.shape}")
        print(f"  mask values {np.unique(inputs).tolist()}, mean cell area fraction {inputs.mean():.3f}")
        print(f"  u range [{targets.min():.4f}, {targets.max():.4f}]")
        if not np.array_equal(ids, info["ids"]):
            print("  PROBLEM: sample ids differ from dataset_info.npz")
            problems += 1
        if not np.all(np.isfinite(targets)):
            print("  PROBLEM: non-finite values in targets")
            problems += 1
        if targets.min() < -0.05 or targets.max() > 1.05:
            print("  PROBLEM: u outside [0, 1]; check the solver")
            problems += 1
    print(f"\n{'All checks passed.' if problems == 0 else f'{problems} problem(s) found.'}")

    # Fig. 2: one sample at the training resolution
    res = C.TRAIN_RES if C.TRAIN_RES in grids else grids[0]
    d = np.load(C.dataset_path(res, args.data_dir))
    phi, u = d["inputs"][args.sample, 0], d["targets"][args.sample, 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axes[0].imshow(phi.T, origin="lower", extent=[0, 1, 0, 1], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(r"Geometry mask $\phi$")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(u.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis")
    lin = np.linspace(0, 1, res)
    axes[1].contour(lin, lin, phi.T, levels=[0.5], colors="white", linewidths=0.8)
    axes[1].set_title(r"Potential $u$ (FEniCSx)")
    fig.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    os.makedirs(C.FIG_DIR, exist_ok=True)
    path = os.path.join(C.FIG_DIR, "sample_verification.png")
    plt.savefig(path, dpi=300)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
