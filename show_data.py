"""Look at a downloaded dataset: a few train and test images, and how training adds noise.

Saves three pictures next to the data and prints the size and value range of each split:
  data/<name>_train.png     64 random training images
  data/<name>_test.png      64 random test images
  data/<name>_noising.png   8 training images (rows) along the training path
                            z_t = (1 - t) x + t eps for t = 0, 0.25, 0.5, 0.75, 1 (columns)

  python show_data.py mnist
"""
import sys

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from data import load


def save_grid(x, path, nrow):
    x = (x.clamp(-1, 1) + 1) / 2                                   # [-1, 1] -> [0, 1] for saving
    x = F.interpolate(x, scale_factor=3, mode="nearest")           # bigger, so small images are easy to see
    save_image(x, path, nrow=nrow, padding=4, pad_value=1)
    print("  saved", path)


def main(name):
    g = torch.Generator().manual_seed(0)
    for split in ("train", "test"):
        x = load(name, split, device="cpu")
        print(f"{name} {split}: {len(x)} images, shape {tuple(x.shape[1:])}, values in [{x.min():.1f}, {x.max():.1f}]")
        save_grid(x[torch.randint(len(x), (64,), generator=g)], f"data/{name}_{split}.png", nrow=8)

    x = load(name, "train", device="cpu")[:8]
    eps = torch.randn(x.shape, generator=g)
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    z = torch.stack([(1 - t) * x + t * eps for t in ts], 1)       # (8 images, 5 times, C, H, W)
    print(f"noising path: rows = images, columns = t = {ts}  (t = 0 is data, t = 1 is noise)")
    save_grid(z.flatten(0, 1), f"data/{name}_noising.png", nrow=len(ts))


if __name__ == "__main__":
    main(sys.argv[1])
