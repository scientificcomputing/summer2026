"""
Shared settings for every script. Change values HERE only.

FEniCSx scripts (run in Docker) and PyTorch scripts (run on the host GPU)
both import this file, so it must only use the standard library.
"""
import os

SEED = 2026

# ---------------------------------------------------------------------------
# Data generation (FEniCSx, Docker)
# ---------------------------------------------------------------------------
DATA_DIR = "data"
N_SAMPLES = 2000
MESH_DENSITY = 256            # cells per side; set from check_ground_truth.py (step 3)
GRIDS = [32, 64, 128, 256]    # every sample is saved at ALL these resolutions
TRAIN_RES = 64                # baseline training resolution

# Random cell shapes: r(theta) = r0 + sum_k A_k sin(k theta + phi_k)
MIN_R, MAX_R = 0.15, 0.25     # base radius r0
N_BUMPS = (3, 5)              # number of bumps, inclusive range
BUMP_AMP = (0.01, 0.04)       # amplitude range for each A_k

# Physics (dimensionless)
SIGMA_I = 1.0
SIGMA_E = 2.0
G_M = 1.0
FEM_ELEMENT = ("Lagrange", 1)
INT_MARKER, EXT_MARKER, INTER_MARKER, BND_MARKER = 2, 3, 4, 5

# ---------------------------------------------------------------------------
# Training and evaluation (PyTorch, host)
# ---------------------------------------------------------------------------
SPLIT = (0.8, 0.1, 0.1)       # train / val / test
EPOCHS = 200
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-4
PAD_FRAC = 1 / 8              # FNO padding as a fraction of the grid width

RUNS_DIR = "runs"
RESULTS_DIR = "results"
FIG_DIR = "figures"
TEST_GRIDS = [32, 64, 128, 256]


def _run(res=TRAIN_RES, width=32, modes=16, loss="rel_l2"):
    return dict(res=res, width=width, modes=modes, loss=loss)


# Every training run in the paper. train.py --tag <name> looks the settings up here.
RUNS = {
    "baseline": _run(),
    # E2a/E2b: width sweep (16 modes) and modes sweep (width 32)
    "w8": _run(width=8),
    "w16": _run(width=16),
    "w64": _run(width=64),
    "m4": _run(modes=4),
    "m8": _run(modes=8),
    "m12": _run(modes=12),
    "m24": _run(modes=24),
    # E2c: training resolution
    "r32": _run(res=32),
    "r128": _run(res=128),
    # E3: loss variants
    "loss_h1": _run(loss="h1"),
    "loss_h1_masked": _run(loss="h1_masked"),
}
WIDTH_SWEEP = ["w8", "w16", "baseline", "w64"]
MODES_SWEEP = ["m4", "m8", "m12", "baseline", "m24"]
RES_SWEEP = ["r32", "baseline", "r128"]
LOSS_SWEEP = ["baseline", "loss_h1", "loss_h1_masked"]


def dataset_path(res, data_dir=DATA_DIR):
    return os.path.join(data_dir, f"dataset_g{res}.npz")


INFO_PATH = os.path.join(DATA_DIR, "dataset_info.npz")
SPLIT_PATH = os.path.join(DATA_DIR, "split.npz")
