"""
Times the trained FNO and prints the speedup table (Table 3) and the break-even point.

Run on the host (GPU), AFTER benchmark_fenicsx.py has written results/fenicsx_timing.json:
    python benchmark.py --tag baseline
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import config as C
from dataset import get_test_set
from evaluate import load_run


def time_model(model, x, device, n_runs=100, n_warmup=10) -> np.ndarray:
    """Seconds per forward pass, after warm-up."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(n_warmup):
            model(x)
            sync()
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(x)
            sync()
            times.append(time.perf_counter() - t0)
    return np.array(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()

    cpu = torch.device("cpu")
    model_cpu, cfg, _ = load_run(args.tag, cpu)
    test_set, _ = get_test_set(cfg["res"])
    x1 = test_set[0][0].unsqueeze(0)
    xb = torch.stack([test_set[i][0] for i in range(min(args.batch, len(test_set)))])
    nb = len(xb)

    rows = []  # (method, hardware, ms per sample, std)

    # CPU, one thread: same resources as the FEniCSx timing
    torch.set_num_threads(1)
    t = time_model(model_cpu, x1, cpu, n_runs=50)
    rows.append(("FNO, batch 1", "CPU, 1 thread", 1000 * t.mean(), 1000 * t.std()))

    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        model_gpu, _, _ = load_run(args.tag, gpu)
        t = time_model(model_gpu, x1.to(gpu), gpu)
        rows.append(("FNO, batch 1", f"GPU ({gpu_name})", 1000 * t.mean(), 1000 * t.std()))
        t = time_model(model_gpu, xb.to(gpu), gpu)
        rows.append((f"FNO, batch {nb}", f"GPU ({gpu_name})", 1000 * t.mean() / nb, 1000 * t.std() / nb))
    else:
        print("Warning: no GPU found, GPU rows skipped.")

    fen_path = os.path.join(C.RESULTS_DIR, "fenicsx_timing.json")
    fen = None
    if os.path.exists(fen_path):
        with open(fen_path) as fh:
            fen = json.load(fh)
        rows = [("FEniCSx, assembly + solve", "CPU, 1 core", fen["solve_ms_mean"], fen["solve_ms_std"]),
                ("FEniCSx, end-to-end", "CPU, 1 core", fen["total_ms_mean"], fen["total_ms_std"])] + rows
    else:
        print(f"Warning: {fen_path} not found; run benchmark_fenicsx.py first for the speedup column.")

    ref = fen["total_ms_mean"] if fen else None
    print("\n" + "=" * 78)
    print(f"{'Method':<28}{'Hardware':<30}{'ms / sample':>12}{'speedup':>8}")
    print("-" * 78)
    latex = []
    for method, hw, ms, sd in rows:
        sp = f"{ref / ms:,.0f}" if ref and not method.startswith("FEniCSx") else ("1" if method.endswith("end-to-end") else "--")
        print(f"{method:<28}{hw:<30}{ms:>12.3f}{sp:>8}")
        latex.append(f"{method} & {hw} & {ms:.4g} $\\pm$ {sd:.2g} & {sp} \\\\")
    print("=" * 78)
    print("\nLaTeX rows for Table 3:")
    print("\n".join(latex))

    # Break-even: data generation + training vs. time saved per evaluation
    out = {"rows": [dict(method=m, hardware=h, ms=ms, std=sd) for m, h, ms, sd in rows]}
    summary_path = os.path.join(C.RUNS_DIR, args.tag, "summary.json")
    if fen and os.path.exists(C.INFO_PATH) and os.path.exists(summary_path):
        info = np.load(C.INFO_PATH)
        gen_cpu_s = float(info["times"][:, 3].sum())
        with open(summary_path) as fh:
            train_s = json.load(fh)["train_time_s"]
        fno_ms = rows[-1][2]  # fastest row (GPU batched if available)
        saved_s = (ref - fno_ms) / 1000
        break_even = (gen_cpu_s + train_s) / saved_s
        print(f"\nData generation: {gen_cpu_s / 3600:.2f} core-hours; training: {train_s / 3600:.2f} h")
        print(f"The FNO pays off after about {break_even:,.0f} evaluations "
              f"(one-off cost / time saved per evaluation).")
        out.update(gen_core_hours=gen_cpu_s / 3600, train_hours=train_s / 3600, break_even=break_even)

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "speedup.json"), "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
