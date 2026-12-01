# Temporal Moments and a Legendre View of MeanFlow

MeanFlow learns the *average* velocity `u_0` over a time interval `[r, t]`, so a generative model
can jump across the interval in one step. The average is the 0th temporal moment of the velocity.
Here the network also learns the moments `u_1, u_2`, rewrites them as Legendre coefficients
`c_0, c_1, c_2`, and summarises them as `rho_2`: how much the trajectory bends inside the interval
(0 = straight). The setup is generic and can be expanded to higher order moment heads. 

**Question:** does `rho_2` tell us where a one-step jump is wrong?

## Files

| File | What it does |
|---|---|
| `data.py` | downloads MNIST / CIFAR-10 once, saves them as tensors, loads them scaled to `[-1, 1]` |
| `show_data.py` | pictures of the train and test images, and of the noising path used in training |
| `moments.py` | moments -> Legendre coefficients -> `rho_2`, `kappa`; moments of a velocity curve by Simpson's rule |
| `nets.py` | the U-Net: `(z, r, t)` -> `u_0, u_1, u_2`, output shape `(B, 3, C, H, W)` |
| `train.py` | the moment loss: one JVP gives the training targets of all the moment heads |
| `sample.py` | generates images with 1, 2 and 4 jumps (and FID for CIFAR-10) |
| `ground_truth.py` | on random test intervals: runs the model's own ODE with RK4 -> one-step error and true moments |
| `compare.py` | which quantity predicts the one-step error; how close the heads are to the truth |
| `debug.py` | `show(name, tensor)` printouts, only active with `TRACE=1` |
| `run.sh` | one command per step (below) |

## Setup (once)

```bash
python3 -m venv .venv                                  # or: uv venv .venv --python 3.10
.venv/bin/pip install -r requirements.txt              # or: uv pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # expect True
```

`requirements.txt` pins torch 2.14.1 with CUDA 12.6 (about 3 GB of downloads). The paper is built
with `tectonic`.

## Running, step by step (MNIST)

Replace `mnist` by `cifar10` for the second dataset. Every result of a run goes to `runs/mnist/`.

| Step | Command | Time | Writes |
|---|---|---|---|
| 1. Download the data | `./run.sh data mnist` | 1 min | `data/mnist_train.pt`, `data/mnist_test.pt` |
| 2. Look at the data | `./run.sh show mnist` | seconds | `data/mnist_train.png`, `mnist_test.png`, `mnist_noising.png` |
| 3. Train | `./run.sh train mnist` | ~1.2 h (cifar10 ~11 h) | `runs/mnist/ckpt.pt` (every 5000 steps and at the end), `log.jsonl` (loss every 500 steps), `config.json` |
| 4. Sample images | `./run.sh sample mnist` | 1 min | `runs/mnist/samples_1step.png`, `_2step`, `_4step`, `samples.json` (FID, CIFAR-10 only) |
| 5. Ground truth | `./run.sh gt mnist` | ~10 min | `runs/mnist/intervals.npz` (one row per test interval) |
| 6. Compare | `./run.sh compare mnist` | 1 min | `runs/mnist/results.json`, `paper/tables/predictors.tex`, `heads_vs_truth.tex` |
| 7. Build the paper | `./run.sh paper` | 1 min | `paper/main.pdf` |

**What to look at.**
- `log.jsonl`: `loss` should fall; `head_err` is the error of each head `u_0, u_1, u_2`.
- `samples_*step.png`: digits should be recognisable already with 1 step.
- `results.json`: `partial_spearman` holds, for each quantity, `[value, 95% low, 95% high]`, its
  correlation with the one-step error after removing the effect of `h` and `t`. The question is whether
  the learned `rho2` is positive (its 95% interval above 0). `median_relerr` and
  `median_c_size` show how close the heads are to the ground truth and how small `c_1, c_2` are.

## Tracing the code

`./run.sh trace` runs a tiny version of steps 3-6 (400 training steps, 64 test intervals, ~4 min) and
prints the shape, dtype and min/mean/max of every tensor on the way, into `runs/trace/trace.log`.

## Conventions

`z_t = (1 - t) x + t eps`: data at `t = 0`, noise at `t = 1`. `h = t - r`. One-step jump
`z_r = z_t - h * u_0(z_t, r, t)`. The model's own velocity is `u_0(z, tau, tau)`.
