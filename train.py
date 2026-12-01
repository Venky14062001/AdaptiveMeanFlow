"""Train the U-Net to output the moments u_0, u_1, u_2. Can be generalized to higher order
moments as well.

Path (MeanFlow convention): z_t = (1 - t) x + t eps, so t = 0 is data and t = 1 is noise,
and the velocity of one training pair is v = eps - x.

The moment identity  h D_t u_k = v - (k+1) u_k  gives each head a regression target
    u_k  <-  (v - h D_t u_k) / (k + 1),        h = t - r,
where D_t u_k is the change of the network output along the flow. It is one
Jacobian-vector product (JVP) of the network in the direction (dz, dr, dt) = (v, 0, 1),
and one JVP returns it for all heads at once. With K = 0 this is plain MeanFlow.

  python train.py --data cifar10 --steps 150000 --out runs/cifar10
"""
import argparse
import copy
import json
import os
import time

import torch
from torch.func import jvp

from data import SHAPES, load
import debug
from debug import section, show
from nets import UNet

CFG = dict(
    K=2, ch=64,                  # heads u_0..u_K; U-Net width
    batch=128, lr=2e-4, warmup=5000, ema=0.9999,
    frac_diag=0.5,               # share of the batch with r = t (anchors each head at h = 0)
    rt_mu=-0.4, rt_sigma=1.0,    # logit-normal times, as in MeanFlow
    adp_p=0.5, adp_c=1e-3,       # MeanFlow's adaptive loss weight
)


def sample_rt(B, device):
    """Two logit-normal times, sorted so that r <= t; then r = t for half of the batch."""
    s = torch.sigmoid(CFG["rt_mu"] + CFG["rt_sigma"] * torch.randn(2, B, device=device))
    t, r = s.max(0).values, s.min(0).values
    diag = torch.rand(B, device=device) < CFG["frac_diag"]
    return torch.where(diag, t, r), t


def moment_loss(net, x):
    section("train.moment_loss (first step only)")
    B, K = len(x), CFG["K"]
    eps = torch.randn_like(x)
    r, t = sample_rt(B, x.device)
    z = (1 - t.view(B, 1, 1, 1)) * x + t.view(B, 1, 1, 1) * eps
    v = eps - x
    show("train/x (data batch)", x, "images in [-1, 1]")
    show("train/eps (noise)", eps)
    show("train/r", r)
    show("train/t", t)
    if debug.ON:
        show("train/share with r = t", (r == t).float().mean().item(), "about CFG frac_diag = 0.5")
    show("train/z = (1-t) x + t eps", z)
    show("train/v = eps - x", v, "velocity of this pair")

    # D_t u_k by one JVP. The target is not differentiated, so the JVP runs under no_grad
    # (much less memory). It is only needed where h > 0; on r = t the term h D_t u_k is zero.
    dU = torch.zeros((B, K + 1) + x.shape[1:], device=x.device)
    on = t > r
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if on.any():
            with torch.no_grad():
                _, dU_on = jvp(net, (z[on], r[on], t[on]), (v[on], torch.zeros_like(r[on]), torch.ones_like(t[on])))
            dU[on] = dU_on.float()
        U = net(z, r, t).float()
    section("train.moment_loss, continued")
    show("train/dU = D_t u_k (JVP)", dU, "zero where r = t")
    show("train/U = net(z, r, t)", U, "U[:, k] is u_k")

    h = (t - r).view(B, 1, 1, 1, 1)
    k1 = torch.arange(1, K + 2, device=x.device, dtype=x.dtype).view(1, K + 1, 1, 1, 1)  # k + 1
    target = ((v.unsqueeze(1) - h * dU) / k1).detach()
    sq = ((U - target) * k1).flatten(2).pow(2).sum(2)  # (B, K+1); weight (k+1)^2 evens out head scales
    loss = (sq / (sq.detach() + CFG["adp_c"]).pow(CFG["adp_p"])).mean()
    show("train/h = t - r", h)
    show("train/k1 = k + 1", k1.flatten())
    show("train/target (v - h dU)/(k+1)", target)
    for k in range(K + 1):
        show(f"train/target head {k}", target[:, k], f"at r = t this is v/{k + 1}")
    show("train/sq per sample, per head", sq)
    show("train/loss", loss, "adaptive weight sq / (sq + c)^p")
    return loss, (U - target).flatten(2).pow(2).mean(2).median(0).values  # per-head error, for the log


def batches(name, batch, device):
    x = load(name, "train", device)
    while True:
        for idx in torch.randperm(len(x), device=device).split(batch)[:-1]:
            b = x[idx]
            if name == "cifar10":  # random horizontal flips
                flip = torch.rand(len(b), device=device) < 0.5
                b = torch.where(flip.view(-1, 1, 1, 1), b.flip(3), b)
            yield b


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=list(SHAPES), required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--cfg", nargs="*", default=[], help="override CFG, e.g. --cfg warmup=50 ema=0.99")
    a = p.parse_args()
    CFG.update({k: type(CFG[k])(v) for k, v in (s.split("=") for s in a.cfg)})
    cfg = dict(CFG, data=a.data, steps=a.steps, seed=a.seed, in_ch=SHAPES[a.data][0])
    section("train.main")
    show("train/config", cfg)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(f"{a.out}/config.json", "w"), indent=2)

    net = UNet(cfg["in_ch"], cfg["K"], cfg["ch"]).to(dev)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    start, ckpt = 0, f"{a.out}/ckpt.pt"
    if os.path.exists(ckpt):  # resume
        s = torch.load(ckpt, map_location=dev)
        net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"])
        start = s["step"]
    print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.1f}M parameters, starting at step {start}", flush=True)

    data, log, t0 = batches(a.data, cfg["batch"], dev), open(f"{a.out}/log.jsonl", "a"), time.time()
    for step in range(start, a.steps):
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup"])
        loss, head_err = moment_loss(net, next(data))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.lerp_(pn, 1 - cfg["ema"])
        if (step + 1) % a.log_every == 0:
            rec = {"step": step + 1, "loss": round(loss.item(), 4), "head_err": [round(e, 5) for e in head_err.tolist()],
                   "it/s": round(a.log_every / (time.time() - t0), 2)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            t0 = time.time()
        if (step + 1) % 5000 == 0 or step + 1 == a.steps:
            torch.save({"net": net.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step + 1, "cfg": cfg}, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)


if __name__ == "__main__":
    main()
