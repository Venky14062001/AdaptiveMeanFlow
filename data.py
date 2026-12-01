"""MNIST and CIFAR-10, cached as uint8 tensors in data/<name>_{train,test}.pt.

  python data.py mnist
  python data.py cifar10
"""
import sys

import torch

SHAPES = {"mnist": (1, 28), "cifar10": (3, 32)}  # (channels, resolution)


def load(name, split="train", device="cuda"):
    """All images of a split, scaled to [-1, 1]."""
    x = torch.load(f"data/{name}_{split}.pt")
    return x.to(device).float().div(127.5).sub(1)


def prepare(name):
    """Download with torchvision once and save the uint8 tensors."""
    import torchvision as tv
    for split in ("train", "test"):
        if name == "mnist":
            x = tv.datasets.MNIST("data", train=split == "train", download=True).data.unsqueeze(1)
        else:
            x = torch.from_numpy(tv.datasets.CIFAR10("data", train=split == "train", download=True).data)
            x = x.permute(0, 3, 1, 2)
        torch.save(x.contiguous(), f"data/{name}_{split}.pt")
        print(name, split, tuple(x.shape))


if __name__ == "__main__":
    prepare(sys.argv[1])
