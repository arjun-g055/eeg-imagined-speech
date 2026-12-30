"""Plain PyTorch training loop with early stopping on validation loss."""

import copy
import random

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.nn.functional import cross_entropy

from src.models.networks import build

# Fixed in documentation/methodology.md.
SETTINGS = {
    "within": {"batch_size": 16, "max_epochs": 200, "patience": 30},
    "loso": {"batch_size": 64, "max_epochs": 60, "patience": 10},
}
LEARNING_RATE = 1e-3


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def channel_stats(X):
    """Per-channel mean and standard deviation. Call it with training rows only."""
    mean = X.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
    std = X.std(axis=(0, 2), keepdims=True, dtype=np.float64)
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


@torch.no_grad()
def logits(net, X, batch_size=256):
    net.eval()
    return torch.cat([net(X[i : i + batch_size]) for i in range(0, len(X), batch_size)])


def fit(name, X, y, train, val, seed, device, batch_size, max_epochs, patience):
    """Return (net with best validation loss, (mean, std), per-epoch history)."""
    seed_everything(seed)
    mean, std = channel_stats(X[train])
    data = {p: torch.from_numpy((X[i] - mean) / std).to(device) for p, i in (("train", train), ("val", val))}
    target = {p: torch.from_numpy(y[i].astype(np.int64)).to(device) for p, i in (("train", train), ("val", val))}
    net = build(name, X.shape[1], X.shape[2]).to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=LEARNING_RATE)
    best_loss, best_state, best_epoch, history = np.inf, None, 0, []
    for epoch in range(1, max_epochs + 1):
        net.train()
        total = 0.0
        for batch in torch.randperm(len(train)).to(device).split(batch_size):
            optimiser.zero_grad()
            loss = cross_entropy(net(data["train"][batch]), target["train"][batch])
            loss.backward()
            optimiser.step()
            total += loss.detach() * len(batch)  # read once per epoch: each read waits for the GPU
        out = logits(net, data["val"])
        val_loss = cross_entropy(out, target["val"]).item()
        val_bacc = balanced_accuracy_score(y[val], out.argmax(1).cpu().numpy())
        history.append((epoch, float(total) / len(train), val_loss, val_bacc))
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(net.state_dict())
        elif epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"{name}: validation loss was never finite")
    net.load_state_dict(best_state)
    return net, (mean, std), pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss", "val_bacc"])


def predict_proba(net, stats, X, device):
    mean, std = stats
    return logits(net, torch.from_numpy((X - mean) / std).to(device)).softmax(1).cpu().numpy()
