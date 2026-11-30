"""
Loads the generated datasets for PyTorch.

- Inputs: 3 channels [mask, x, y]. The mask is 0/1, x and y run from 0 to 1,
  with array axis 0 = x and axis 1 = y (same convention as generate_dataset.py).
- Targets: the potential u, already in [0, 1], so no normalization is used.
- ONE fixed train/val/test split (80/10/10, seeded), saved to data/split.npz and
  shared by every script and every resolution. Sample k is the same cell in
  every dataset_g<res>.npz, so the test cells are the same at every resolution.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset

import config as C


class DigiCellsDataset(Dataset):
    def __init__(self, res: int):
        path = C.dataset_path(res)
        print(f"Loading {path} ...")
        data = np.load(path)
        self.masks = torch.from_numpy(data["inputs"].astype(np.float32))     # (N, 1, res, res)
        self.targets = torch.from_numpy(data["targets"].astype(np.float32))  # (N, 1, res, res)
        self.ids = data["ids"]
        self.res = res

        lin = torch.linspace(0.0, 1.0, res)
        grid_x, grid_y = torch.meshgrid(lin, lin, indexing="ij")  # grid_x varies along axis 0
        self.coords = torch.stack([grid_x, grid_y])                # (2, res, res)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        x = torch.cat([self.masks[idx], self.coords], dim=0)  # (3, res, res)
        return x, self.targets[idx]


def get_split(n: int) -> tuple:
    """Returns (train, val, test) index arrays. Made once, then loaded from data/split.npz."""
    if os.path.exists(C.SPLIT_PATH):
        s = np.load(C.SPLIT_PATH)
        if int(s["n"]) != n:
            raise RuntimeError(
                f"{C.SPLIT_PATH} was made for {int(s['n'])} samples, but the dataset has {n}. "
                f"Delete {C.SPLIT_PATH} if you regenerated the dataset on purpose."
            )
        return s["train"], s["val"], s["test"]

    rng = np.random.default_rng(C.SEED)
    perm = rng.permutation(n)
    n_train = int(C.SPLIT[0] * n)
    n_val = int(C.SPLIT[1] * n)
    train = np.sort(perm[:n_train])
    val = np.sort(perm[n_train:n_train + n_val])
    test = np.sort(perm[n_train + n_val:])
    os.makedirs(C.DATA_DIR, exist_ok=True)
    np.savez(C.SPLIT_PATH, n=n, train=train, val=val, test=test)
    print(f"Created split {len(train)}/{len(val)}/{len(test)} -> {C.SPLIT_PATH}")
    return train, val, test


def get_loaders(res: int, batch_size: int = C.BATCH_SIZE) -> tuple:
    """Train, validation and test loaders at grid resolution `res`."""
    ds = DigiCellsDataset(res)
    train, val, test = get_split(len(ds))
    g = torch.Generator().manual_seed(C.SEED)
    train_loader = DataLoader(Subset(ds, train), batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(Subset(ds, val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(Subset(ds, test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def get_test_set(res: int) -> tuple:
    """(test Subset, sample ids of the test cells) at grid resolution `res`."""
    ds = DigiCellsDataset(res)
    _, _, test = get_split(len(ds))
    return Subset(ds, test), ds.ids[test]


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_loaders(C.TRAIN_RES)
    x, y = next(iter(train_loader))
    print(f"Inputs {tuple(x.shape)}, targets {tuple(y.shape)}")
    print(f"Mask values: {torch.unique(x[:, 0]).tolist()}")
    print(f"x channel range [{x[:, 1].min():.2f}, {x[:, 1].max():.2f}], "
          f"y channel range [{x[:, 2].min():.2f}, {x[:, 2].max():.2f}]")
    print(f"u range [{y.min():.3f}, {y.max():.3f}]")
    print(f"Train/val/test: {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")
