"""Tensor printouts for reading the code. Off unless the environment has TRACE=1.

  show("train/z", z)   prints   [trace] train/z   (128, 1, 28, 28)  float32  min ... mean ... max ...

Each name prints only the first time it is reached, so a loop prints once.
`./run.sh trace` turns it on for one tiny MNIST run through every file.
"""
import os

import numpy as np
import torch

ON = os.environ.get("TRACE") == "1"
_seen = set()


def show(name, x, note=""):
    if not ON or name in _seen:
        return
    _seen.add(name)
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if torch.is_tensor(x):
        try:
            f = x.detach().float()
            stats = f"min {f.min().item():+.4f}  mean {f.mean().item():+.4f}  max {f.max().item():+.4f}"
        except Exception:  # inside torch.func.jvp the values cannot be read out
            stats = "(values not readable inside the JVP)"
        desc = f"{str(tuple(x.shape)):<22} {str(x.dtype).replace('torch.', ''):<9} {stats}"
    else:
        desc = str(x)
    print(f"[trace] {name:<34} {desc}   {note}".rstrip(), flush=True)


def section(title):
    if ON and title not in _seen:
        _seen.add(title)
        print(f"\n[trace] ===== {title} =====", flush=True)
