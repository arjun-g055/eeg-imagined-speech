"""Time one training epoch per network, batch size and device on random input of the real shape.

Updates experiments/device_timing.csv and keeps its rows for the original Braindecode layers. Random input is used only for speed; nothing is decoded here.
"""

import time

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from src.models.networks import NETWORKS, build

SHAPE = (128, 320)  # channels, samples in the 2.5 s action window at 128 Hz


def seconds_per_batch(name, batch_size, device, steps=25, warmup=5):
    X = torch.randn(batch_size, *SHAPE, device=device)
    y = torch.randint(0, 4, (batch_size,), device=device)
    net = build(name, *SHAPE).to(device)
    optimiser = torch.optim.Adam(net.parameters())
    times = []
    for _ in range(steps + warmup):
        start = time.perf_counter()
        optimiser.zero_grad()
        loss = cross_entropy(net(X), y)
        loss.backward()
        optimiser.step()
        loss.item()  # forces MPS to finish
        times.append(time.perf_counter() - start)
    return np.median(times[warmup:])


if __name__ == "__main__":
    rows = [
        {"model": m, "batch_size": b, "device": d, "ms_per_batch": round(1000 * seconds_per_batch(m, b, d), 2)}
        for m in NETWORKS
        for b in (16, 64)
        for d in ("cpu", "mps")
    ]
    table = pd.DataFrame(rows).assign(torch=torch.__version__, cpu_threads=torch.get_num_threads())
    table = table.assign(layers="matmul")
    old = pd.read_csv("experiments/device_timing.csv")
    table = pd.concat([old[old["layers"] == "original"], table])
    table.to_csv("experiments/device_timing.csv", index=False)
    print(table.to_string(index=False))
