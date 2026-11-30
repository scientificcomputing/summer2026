"""
Evaluates a trained run on the TEST set at several grid resolutions.

    python evaluate.py --tag baseline                 (all grids in config.TEST_GRIDS)
    python evaluate.py --tag baseline --res 64 256

Writes:
    runs/<tag>/test_g<res>.npz   per-sample metrics, predictions and cell ids
    results/summary.csv          one row per (run, test resolution); re-running replaces the row
"""
import argparse
import csv
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from dataset import get_test_set
from fno_model import EMI_FNO
from metrics import METRICS, compute_metrics

SUMMARY_PATH = os.path.join(C.RESULTS_DIR, "summary.csv")


def load_run(tag: str, device: torch.device) -> tuple:
    ckpt = torch.load(os.path.join(C.RUNS_DIR, tag, "model.pth"), map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = EMI_FNO(cfg["modes"], cfg["modes"], cfg["width"], cfg["pad_frac"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt["n_params"]


def run_test(model, res: int, device, batch_size: int = 8) -> tuple:
    test_set, ids = get_test_set(res)
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    values = {k: [] for k in METRICS}
    preds = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            p = model(x)
            m = compute_metrics(p, y, x[:, 0:1])
            for k in METRICS:
                values[k].append(m[k].cpu())
            preds.append(p.cpu())
    values = {k: torch.cat(v).numpy() for k, v in values.items()}
    return values, torch.cat(preds).numpy().astype(np.float32), ids


def update_summary(new_rows: list) -> None:
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    rows = []
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH, newline="") as fh:
            rows = list(csv.DictReader(fh))
    keys = {(r["tag"], str(r["test_res"])) for r in new_rows}
    rows = [r for r in rows if (r["tag"], str(r["test_res"])) not in keys] + new_rows
    rows.sort(key=lambda r: (r["tag"], int(r["test_res"])))
    fields = list(new_rows[0].keys())
    with open(SUMMARY_PATH, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--res", type=int, nargs="+", default=C.TEST_GRIDS)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, n_params = load_run(args.tag, device)
    print(f"Evaluating '{args.tag}' (trained at {cfg['res']}, width {cfg['width']}, "
          f"modes {cfg['modes']}, loss {cfg['loss']}) on {device}")

    new_rows = []
    for res in args.res:
        try:
            values, preds, ids = run_test(model, res, device)
        except ValueError as e:
            print(f"  {res} x {res}: skipped ({e})")
            continue

        np.savez(os.path.join(C.RUNS_DIR, args.tag, f"test_g{res}.npz"), ids=ids, pred=preds, **values)

        row = {"tag": args.tag, "train_res": cfg["res"], "width": cfg["width"], "modes": cfg["modes"],
               "loss": cfg["loss"], "n_params": n_params, "test_res": res, "n_test": len(ids)}
        for k in METRICS:
            row[f"{k}_mean"] = float(np.mean(values[k]))
            row[f"{k}_std"] = float(np.std(values[k]))
        new_rows.append(row)
        print(f"  {res:>3} x {res:<3}: rel L2 {100 * row['rel_l2_mean']:.3f} +- {100 * row['rel_l2_std']:.3f} %, "
              f"rel H1 {100 * row['rel_h1_mean']:.3f} +- {100 * row['rel_h1_std']:.3f} %, "
              f"band L2 {100 * row['rel_l2_band_mean']:.3f} %")

    if new_rows:
        update_summary(new_rows)
        print(f"Updated {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
