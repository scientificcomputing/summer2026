"""
Trains one FNO run defined in config.RUNS.

    python train.py --tag baseline
    python train.py --tag w64
    python train.py --tag baseline --epochs 5      (quick test)

Writes, in runs/<tag>/:
    model.pth     best checkpoint (lowest validation error) + its settings
    history.csv   train loss and validation rel. L2 per epoch
    summary.json  settings, number of parameters, best epoch, training time
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

import config as C
from dataset import get_loaders
from fno_model import EMI_FNO, count_parameters
from loss import get_loss, rel_l2_per_sample


def mean_rel_l2(model, loader, device) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            total += rel_l2_per_sample(model(x), y).sum().item()
            n += len(y)
    return total / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, choices=list(C.RUNS))
    parser.add_argument("--epochs", type=int, default=C.EPOCHS)
    args = parser.parse_args()

    cfg = dict(C.RUNS[args.tag])
    cfg.update(epochs=args.epochs, batch_size=C.BATCH_SIZE, lr=C.LR,
               weight_decay=C.WEIGHT_DECAY, pad_frac=C.PAD_FRAC, seed=C.SEED)

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Run '{args.tag}': {cfg}")
    print(f"Device: {device_name}")

    run_dir = os.path.join(C.RUNS_DIR, args.tag)
    os.makedirs(run_dir, exist_ok=True)
    model_path = os.path.join(run_dir, "model.pth")

    train_loader, val_loader, _ = get_loaders(cfg["res"], C.BATCH_SIZE)

    model = EMI_FNO(cfg["modes"], cfg["modes"], cfg["width"], cfg["pad_frac"]).to(device)
    n_params = count_parameters(model)
    print(f"Trainable parameters: {n_params:,}")

    criterion = get_loss(cfg["loss"])
    optimizer = AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=10)

    best_val, best_epoch = float("inf"), 0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        train_loss, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y, x[:, 0:1])
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y)
            n += len(y)
        train_loss /= n

        # Model selection always uses the same metric (val rel. L2), whatever the loss
        val = mean_rel_l2(model, val_loader, device)
        scheduler.step(val)
        lr = optimizer.param_groups[0]["lr"]
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "train_loss": train_loss, "val_rel_l2": val, "lr": lr, "time_s": dt})

        flag = ""
        if val < best_val:
            best_val, best_epoch = val, epoch
            torch.save({"state_dict": model.state_dict(), "config": cfg, "n_params": n_params}, model_path)
            flag = "  <- best"
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss {train_loss:.4e} | "
              f"val rel L2 {100 * val:.3f} % | lr {lr:.1e} | {dt:.1f} s{flag}")

    train_time = time.perf_counter() - t_start

    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    summary = {"tag": args.tag, "config": cfg, "n_params": n_params, "best_epoch": best_epoch,
               "best_val_rel_l2": best_val, "train_time_s": train_time, "device": device_name}
    with open(os.path.join(run_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nDone. Best val rel. L2 {100 * best_val:.3f} % at epoch {best_epoch}. "
          f"Training time {train_time / 60:.1f} min. Saved to {run_dir}")


if __name__ == "__main__":
    main()
