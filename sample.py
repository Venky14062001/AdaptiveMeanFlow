"""Generate images with 1, 2 and 4 MeanFlow steps; save a grid and, for CIFAR-10, the FID.

A step from t to r is the jump  z_r = z_t - (t - r) u_0(z_t, r, t), starting from noise at t = 1.
FID compares 5000 samples with the 50000 CIFAR-10 training images (torch-fidelity).

  python sample.py --run runs/cifar10
"""
import argparse
import json

import torch
import torchvision

from data import SHAPES
from debug import section, show
from nets import load_model


@torch.no_grad()
def generate(net, eps, steps):
    section(f"sample.generate, {steps} step(s)")
    ts = torch.linspace(1, 0, steps + 1).tolist()
    z = eps
    show(f"sample/{steps} start: noise z_1", z)
    for t, r in zip(ts[:-1], ts[1:]):
        tt, rr = torch.full((len(z),), t, device=z.device), torch.full((len(z),), r, device=z.device)
        z = z - (t - r) * net(z, rr, tt)[:, 0]
        show(f"sample/{steps} after jump {t:.2f} -> {r:.2f}", z, "images should end in about [-1, 1]" if r == 0 else "")
    return z


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).cpu()


class Images(torch.utils.data.Dataset):
    def __init__(self, x):
        self.x = x

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i]


def fid(samples):
    import torch_fidelity
    train = torch.load("data/cifar10_train.pt")
    return torch_fidelity.calculate_metrics(input1=Images(samples), input2=Images(train), cache_input2_name="cifar10_train_local",
                                            fid=True, verbose=False, cuda=True)["frechet_inception_distance"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--bs", type=int, default=500)
    a = p.parse_args()
    net, cfg = load_model(a.run)
    c, res = SHAPES[cfg["data"]]
    eps = torch.randn(a.n, c, res, res, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))
    out = {}
    for steps in (1, 2, 4):
        x = torch.cat([to_uint8(generate(net, e, steps)) for e in eps.split(a.bs)])
        torchvision.utils.save_image(x[:64].float() / 255, f"{a.run}/samples_{steps}step.png", nrow=8)
        if cfg["data"] == "cifar10":
            out[f"fid_{steps}step"] = fid(x)
            print(steps, "steps: FID", round(out[f"fid_{steps}step"], 2), flush=True)
    json.dump(out, open(f"{a.run}/samples.json", "w"), indent=1)


if __name__ == "__main__":
    main()
