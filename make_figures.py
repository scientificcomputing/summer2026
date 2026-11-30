"""
Makes every FNO figure and table for the Results section from runs/ and results/.

Run on the host after training and evaluating all runs:
    python make_figures.py

Figures go to figures/, LaTeX table rows and numbers for the text to
results/latex_tables.txt. A figure whose runs are missing is skipped with a message.
(Fig. 1 comes from emi_passive.py and Fig. 2 from verify_dataset.py.)
"""
import csv
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
from dataset import get_split

SUMMARY = os.path.join(C.RESULTS_DIR, "summary.csv")
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_summary() -> list:
    with open(SUMMARY, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("tag", "loss"):
                r[k] = float(v)
    return rows


def row(rows, tag, res) -> dict:
    for r in rows:
        if r["tag"] == tag and int(r["test_res"]) == res:
            return r
    raise KeyError(f"no result for run '{tag}' at {res} x {res} (run: python evaluate.py --tag {tag})")


def test_arrays(res: int) -> tuple:
    """Masks, targets and ids of the test cells at resolution res (numpy)."""
    d = np.load(C.dataset_path(res))
    _, _, test = get_split(len(d["ids"]))
    return d["inputs"][test, 0], d["targets"][test, 0], d["ids"][test]


def run_test(tag: str, res: int) -> dict:
    """Per-sample test results of a run (loaded into memory once)."""
    with np.load(os.path.join(C.RUNS_DIR, tag, f"test_g{res}.npz")) as d:
        return {k: d[k] for k in d.files}


def savefig(fig, name: str) -> None:
    os.makedirs(C.FIG_DIR, exist_ok=True)
    path = os.path.join(C.FIG_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def show(fig, ax, img, title, cmap, vmin=None, vmax=None):
    im = ax.imshow(img.T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def pct(r, key):
    return f"{100 * r[key + '_mean']:.2f} $\\pm$ {100 * r[key + '_std']:.2f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_examples(rows):
    """Fig. 3: median and worst test cell of the baseline."""
    res = C.TRAIN_RES
    t = run_test("baseline", res)
    masks, targets, ids = test_arrays(res)
    assert np.array_equal(ids, t["ids"]), "test cells do not match; re-run evaluate.py"
    order = np.argsort(t["rel_l2"])
    picks = [("Median", order[len(order) // 2]), ("Worst", order[-1])]

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for k, (label, i) in enumerate(picks):
        u, p = targets[i], t["pred"][i, 0]
        vmin, vmax = min(u.min(), p.min()), max(u.max(), p.max())
        show(fig, axes[k, 0], masks[i], r"Geometry mask $\phi$", "gray", 0, 1)
        show(fig, axes[k, 1], u, r"FEniCSx $u$", "viridis", vmin, vmax)
        show(fig, axes[k, 2], p, r"FNO $\hat{u}$", "viridis", vmin, vmax)
        show(fig, axes[k, 3], np.abs(p - u), r"$|u - \hat{u}|$", "magma")
        axes[k, 0].set_ylabel(f"{label}: rel. $L^2$ = {100 * t['rel_l2'][i]:.2f} %", fontsize=12)
    plt.tight_layout()
    savefig(fig, "baseline_examples.png")


def fig_training_curves(rows):
    """Fig. 4: training history of the baseline."""
    run_dir = os.path.join(C.RUNS_DIR, "baseline")
    with open(os.path.join(run_dir, "history.csv"), newline="") as fh:
        hist = list(csv.DictReader(fh))
    with open(os.path.join(run_dir, "summary.json")) as fh:
        best = json.load(fh)["best_epoch"]
    ep = [int(h["epoch"]) for h in hist]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(ep, [float(h["train_loss"]) for h in hist], label=r"Training loss (rel. $L^2$)")
    ax.semilogy(ep, [float(h["val_rel_l2"]) for h in hist], label=r"Validation rel. $L^2$ error")
    ax.axvline(best, color="gray", ls=":", label=f"Best epoch ({best})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Relative error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    savefig(fig, "training_curves.png")


def fig_resolution(rows):
    """Fig. 5 (E1): baseline trained at 64, evaluated at 64, 128, 256."""
    grids = [g for g in C.TEST_GRIDS if g >= C.TRAIN_RES]
    tests = {g: run_test("baseline", g) for g in grids}
    i = int(np.argsort(tests[grids[0]]["rel_l2"])[len(tests[grids[0]]["rel_l2"]) // 2])

    errs = {}
    for g in grids:
        masks, targets, ids = test_arrays(g)
        assert np.array_equal(ids, tests[g]["ids"]), "test cells do not match; re-run evaluate.py"
        errs[g] = (masks[i], np.abs(tests[g]["pred"][i, 0] - targets[i]))
    vmax = max(e.max() for _, e in errs.values())

    fig = plt.figure(figsize=(5 * len(grids) + 6, 4.6))
    gs = fig.add_gridspec(1, len(grids) + 1, width_ratios=[1] * len(grids) + [1.2], wspace=0.35)
    for k, g in enumerate(grids):
        ax = fig.add_subplot(gs[0, k])
        m, e = errs[g]
        im = ax.imshow(e.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma", vmin=0, vmax=vmax)
        lin = np.linspace(0, 1, g)
        ax.contour(lin, lin, m.T, levels=[0.5], colors="cyan", linewidths=0.6)
        ax.set_title(f"{g} x {g}")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax = fig.add_subplot(gs[0, -1])
    for key, label, marker in [("rel_l2", r"rel. $L^2$", "o"), ("rel_h1", r"rel. $H^1$", "s"),
                               ("rel_l2_band", r"rel. $L^2$, membrane band", "^")]:
        rs = [row(rows, "baseline", g) for g in grids]
        ax.errorbar(grids, [100 * r[key + "_mean"] for r in rs], yerr=[100 * r[key + "_std"] for r in rs],
                    marker=marker, capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(grids)
    ax.set_xticklabels([str(g) for g in grids])
    ax.set_xlabel(f"Evaluation resolution (trained at {C.TRAIN_RES})")
    ax.set_ylabel("Test error (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.text(0.01, 0.95, "(a)", fontsize=14, weight="bold")
    fig.text(0.70, 0.95, "(b)", fontsize=14, weight="bold")
    savefig(fig, "e1_resolution.png")

    say("E1 (baseline trained at %d), mean test errors:" % C.TRAIN_RES)
    for g in grids:
        r = row(rows, "baseline", g)
        say(f"  {g:>3} x {g:<3}: rel L2 {pct(r, 'rel_l2')} %, rel H1 {pct(r, 'rel_h1')} %, "
            f"band L2 {pct(r, 'rel_l2_band')} %")
    error_distance(grids)


def error_distance(grids):
    """
    Colleague's question: do membrane errors stay pixel-sized, or move closer to the membrane on finer grids?
    Error-weighted mean distance from the membrane, sum(e^2 d) / sum(e^2), in physical units.
    """
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError:
        say("  (scipy not installed: error-distance numbers skipped; pip install scipy)")
        return
    say("  Error-weighted mean distance from the membrane:")
    h_train = 1.0 / (C.TRAIN_RES - 1)
    for g in grids:
        masks, targets, _ = test_arrays(g)
        t = run_test("baseline", g)
        h = 1.0 / (g - 1)
        dist = []
        for i in range(len(masks)):
            m = masks[i] > 0.5
            d = (distance_transform_edt(m) + distance_transform_edt(~m)) * h
            e2 = (t["pred"][i, 0] - targets[i]) ** 2
            dist.append((e2 * d).sum() / e2.sum())
        dist = np.array(dist)
        say(f"    {g:>3} x {g:<3}: {dist.mean():.4f} +- {dist.std():.4f}  "
            f"(= {dist.mean() / h_train:.2f} pixels of the {C.TRAIN_RES}-grid)")


def fig_network_size(rows, test_grids, name):
    """Fig. 6 (E2a, one grid) and Fig. 7 (E2b, several grids)."""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    plotted = False
    for ci, g in enumerate(test_grids):
        for sweep, ls, marker, lab, field in [(C.WIDTH_SWEEP, "-", "o", "width sweep", "width"),
                                              (C.MODES_SWEEP, "--", "s", "modes sweep", "modes")]:
            pts = []
            for tag in sweep:
                try:
                    pts.append(row(rows, tag, g))
                except KeyError:
                    pass
            if not pts:
                continue
            plotted = True
            pts.sort(key=lambda r: r["n_params"])
            label = lab if len(test_grids) == 1 else f"{lab}, {g} x {g}"
            for ax, key in zip(axes, ["rel_l2", "rel_h1"]):
                x = [r["n_params"] for r in pts]
                y = [100 * r[key + "_mean"] for r in pts]
                ax.errorbar(x, y, yerr=[100 * r[key + "_std"] for r in pts], ls=ls, marker=marker,
                            color=colors[ci % len(colors)] if len(test_grids) > 1 else None, capsize=3, label=label)
                if len(test_grids) == 1:
                    for r, xx, yy in zip(pts, x, y):
                        ax.annotate(f"{field[0]}={int(r[field])}", (xx, yy), textcoords="offset points",
                                    xytext=(4, 4), fontsize=8)
    if not plotted:
        raise KeyError("no network-size runs evaluated yet")
    axes[0].set_ylabel(r"Relative $L^2$ test error (%)")
    axes[1].set_ylabel(r"Relative $H^1$ test error (%)")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Trainable parameters")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    savefig(fig, name)


def fig_training_resolution(rows, test_res=None):
    """Fig. 8 (E2c): same architecture trained at 32, 64, 128; tested on the finest grid."""
    test_res = test_res or max(C.TEST_GRIDS)
    pts = []
    for tag in C.RES_SWEEP:
        try:
            pts.append(row(rows, tag, test_res))
        except KeyError:
            pass
    if not pts:
        raise KeyError("no training-resolution runs evaluated yet")
    pts.sort(key=lambda r: r["train_res"])
    x = [int(r["train_res"]) for r in pts]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for key, label, marker in [("rel_l2", r"rel. $L^2$", "o"), ("rel_h1", r"rel. $H^1$", "s")]:
        ax.errorbar(x, [100 * r[key + "_mean"] for r in pts], yerr=[100 * r[key + "_std"] for r in pts],
                    marker=marker, capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in x])
    ax.set_yscale("log")
    ax.set_xlabel("Training resolution")
    ax.set_ylabel(f"Test error at {test_res} x {test_res} (%)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    savefig(fig, "e2c_training_resolution.png")

    say(f"E2c (tested at {test_res}):")
    for r in pts:
        say(f"  trained at {int(r['train_res']):>3}: rel L2 {pct(r, 'rel_l2')} %, rel H1 {pct(r, 'rel_h1')} %")


# ---------------------------------------------------------------------------
# Tables and numbers for the text
# ---------------------------------------------------------------------------
def table_accuracy(rows):
    r = row(rows, "baseline", C.TRAIN_RES)
    say(f"\nTable 1 (baseline, {int(r['n_test'])} test cells, {C.TRAIN_RES} x {C.TRAIN_RES}, "
        f"{int(r['n_params']):,} parameters):")
    for region, label in [("", "Whole domain"), ("_inside", "Intracellular"),
                          ("_band", "Membrane band"), ("_outside", "Extracellular")]:
        say(f"{label:<16}& {pct(r, 'rel_l2' + region)} & {pct(r, 'rel_h1' + region)} \\\\")


def table_loss(rows):
    say("\nTable 2 (loss variants, test set at %d):" % C.TRAIN_RES)
    for tag, label in [("baseline", r"Relative $L^2$ (baseline)"), ("loss_h1", r"Relative $H^1$"),
                       ("loss_h1_masked", r"Relative $H^1$, membrane masked")]:
        try:
            r = row(rows, tag, C.TRAIN_RES)
        except KeyError as e:
            say(f"  {label}: missing ({e})")
            continue
        say(f"{label} & {pct(r, 'rel_l2')} & {pct(r, 'rel_l2_band')} & {pct(r, 'rel_h1')} \\\\")


def text_numbers(rows):
    say("\nNumbers for the text:")
    if os.path.exists(C.INFO_PATH):
        info = np.load(C.INFO_PATH)
        total = info["times"][:, 3]
        say(f"  Dataset: N = {len(info['ids'])} OK, {len(info['failed'])} failed, "
            f"mesh density M = {int(info['mesh_density'])}, grids {info['grids'].tolist()}")
        say(f"  Time per sample (one core): {total.mean():.2f} +- {total.std():.2f} s; "
            f"total {total.sum() / 3600:.2f} core-hours")
    if os.path.exists(C.SPLIT_PATH):
        s = np.load(C.SPLIT_PATH)
        say(f"  Split: {len(s['train'])} train / {len(s['val'])} val / {len(s['test'])} test")
    gt = os.path.join(C.RESULTS_DIR, "ground_truth_check.json")
    if os.path.exists(gt):
        with open(gt) as fh:
            g = json.load(fh)
        say(f"  Ground truth vs M = {g['reference_M']} (on {g['grid']} grid):")
        for r in g["rows"]:
            if "rel_diff_mean" in r:
                say(f"    M = {r['M']}: {100 * r['rel_diff_mean']:.3f} % (max {100 * r['rel_diff_max']:.3f} %)")
    path = os.path.join(C.RUNS_DIR, "baseline", "summary.json")
    if os.path.exists(path):
        with open(path) as fh:
            s = json.load(fh)
        say(f"  Baseline: {s['n_params']:,} parameters, best epoch {s['best_epoch']}, "
            f"training time {s['train_time_s'] / 60:.1f} min on {s['device']}")


def attempt(fn, *args):
    try:
        fn(*args)
    except (OSError, KeyError, AssertionError) as e:
        print(f"Skipped {fn.__name__}: {e}")


def main():
    rows = load_summary()
    attempt(fig_examples, rows)
    attempt(fig_training_curves, rows)
    attempt(fig_resolution, rows)
    attempt(fig_network_size, rows, [C.TRAIN_RES], "e2a_network_size.png")
    attempt(fig_network_size, rows, [g for g in C.TEST_GRIDS if g >= C.TRAIN_RES], "e2b_network_size_finer_grids.png")
    attempt(fig_training_resolution, rows)
    attempt(table_accuracy, rows)
    attempt(table_loss, rows)
    attempt(text_numbers, rows)

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    path = os.path.join(C.RESULTS_DIR, "latex_tables.txt")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LINES) + "\n")
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
