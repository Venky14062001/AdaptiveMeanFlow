"""The network: a U-Net that maps (z, r, t) to K+1 images, the moments u_0, ..., u_K.

u_0 is the usual MeanFlow average velocity; u_1, u_2 are the extra heads.
All heads share the U-Net and differ only in the output channels.
Attention is written out by hand (no fused kernel) so that forward-mode
differentiation (the JVP in train.py) works through it.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from debug import section, show


def sinusoidal(x, dim, scale=10.0):
    # max frequency 10, not the usual 1000: with 1000 the time derivative in the
    # training target is huge at initialization and training diverges
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
    a = scale * x[:, None].float() * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)


class TimeEmbed(nn.Module):
    """Embeds the time t and the interval length h = t - r, as in MeanFlow."""

    def __init__(self, dim, out):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(2 * dim, out), nn.SiLU(), nn.Linear(out, out))

    def forward(self, r, t):
        return self.mlp(torch.cat([sinusoidal(t, self.dim), sinusoidal(t - r, self.dim)], 1))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout)
        self.n2 = nn.GroupNorm(32, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(F.silu(e))[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.heads = heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        a = torch.softmax(torch.einsum("bhcn,bhcm->bhnm", q, k) / math.sqrt(C // self.heads), -1)
        o = torch.einsum("bhnm,bhcm->bhcn", a, v).reshape(B, C, H, W)
        return x + self.proj(o)


class UNet(nn.Module):
    """Returns a tensor of shape (B, K+1, C, H, W): out[:, k] is u_k(z, r, t)."""

    def __init__(self, in_ch, K=2, ch=64, mults=(1, 2, 2), n_res=2):
        super().__init__()
        self.K, self.in_ch = K, in_ch
        temb = 4 * ch
        self.temb = TimeEmbed(ch, temb)
        self.inp = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.down, chans, c = nn.ModuleList(), [ch], ch
        for i, m in enumerate(mults):
            for _ in range(n_res):
                self.down.append(ResBlock(c, ch * m, temb))
                c = ch * m
                chans.append(c)
            if i < len(mults) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                chans.append(c)
        self.mid = nn.ModuleList([ResBlock(c, c, temb), Attn(c), ResBlock(c, c, temb)])
        self.up = nn.ModuleList()
        for i, m in reversed(list(enumerate(mults))):
            for _ in range(n_res + 1):
                self.up.append(ResBlock(c + chans.pop(), ch * m, temb))
                c = ch * m
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
        self.out_n = nn.GroupNorm(32, c)
        self.out = nn.Conv2d(c, in_ch * (K + 1), 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z, r, t):
        section("nets.UNet.forward (first call only)")
        show("net/in z", z)
        show("net/in r", r)
        show("net/in t", t)
        e = self.temb(r, t)
        show("net/time embedding e", e, "embeds t and h = t - r")
        h = self.inp(z)
        show("net/after input conv", h)
        skips = [h]
        for i, blk in enumerate(self.down):
            h = blk(h, e) if isinstance(blk, ResBlock) else blk(h)
            show(f"net/down {i:2d} {type(blk).__name__}", h)
            skips.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, e)), e)
        show("net/middle (res, attn, res)", h)
        for i, blk in enumerate(self.up):
            h = blk(torch.cat([h, skips.pop()], 1), e) if isinstance(blk, ResBlock) else blk(h)
            show(f"net/up {i:2d} {type(blk).__name__}", h, "input = h concatenated with a skip" if i == 0 else "")
        out = self.out(F.silu(self.out_n(h)))
        show("net/out conv", out, "C*(K+1) channels")
        B, _, H, W = out.shape
        return out.view(B, self.K + 1, self.in_ch, H, W)


def load_model(run, device="cuda"):
    """The EMA weights of a trained run, ready for evaluation."""
    s = torch.load(f"{run}/ckpt.pt", map_location=device)
    net = UNet(s["cfg"]["in_ch"], s["cfg"]["K"], s["cfg"]["ch"]).to(device)
    net.load_state_dict(s["ema"])
    return net.eval().requires_grad_(False), s["cfg"]
