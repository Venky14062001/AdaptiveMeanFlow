"""Compare learned moments with the ground truth, and ask which quantity predicts one-step error.

Reads <run>/intervals.npz from ground_truth.py for each run, writes <run>/results.json and
two LaTeX tables for the paper.

Why "partial" Spearman: the one-step error grows with the interval length h, so almost any
quantity correlates with it through h. We rank everything, regress out the ranks of h and t,
and correlate what is left. 95% intervals come from 500 bootstrap resamples.

  python compare.py runs/mnist runs/cifar10            (tables into paper/tables/)
  python compare.py --tables runs/trace runs/trace     (tables somewhere else)
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata

import debug
from debug import section, show

SIGNALS = [  # (key in intervals.npz, label in the table)
    ("h", r"interval length $h$"),
    ("kappa", r"naive deviation $\kappa$"),
    ("rho2", r"learned $\rho_2$"),
    ("gt_kappa", r"ground-truth $\kappa$"),
    ("gt_rho2", r"ground-truth $\rho_2$"),
]
NAMES = {"mnist": "MNIST", "cifar10": "CIFAR-10"}


def partial_spearman(x, y, h, t):
    rank = lambda a: rankdata(a) / len(a)
    A = np.column_stack([np.ones(len(x)), rank(h), rank(t)])
    resid = lambda a: rank(a) - A @ np.linalg.lstsq(A, rank(a), rcond=None)[0]
    return float(np.corrcoef(resid(x), resid(y))[0, 1])


def bootstrap(stat, n, n_boot=500, seed=0):
    """Estimate on all data, plus a 95% interval from resampling the intervals."""
    rng = np.random.default_rng(seed)
    boots = [stat(rng.integers(0, n, n)) for _ in range(n_boot)]
    return [stat(np.arange(n)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]


def analyse(R):
    err, h, t, n = R["err"], R["h"], R["t"], len(R["err"])
    section("compare.analyse")
    show("compare/intervals", n)
    show("compare/err (one-step error)", err)
    for key, _ in (SIGNALS if debug.ON else []):
        show(f"compare/partial Spearman {key}", round(partial_spearman(R[key], err, h, t), 3), "with err, h and t regressed out")
    ps = lambda key: (lambda i: partial_spearman(R[key][i], err[i], h[i], t[i]))
    out = {"n": n, "n_ref": int(R["n_ref"]),
           "partial_spearman": {key: bootstrap(ps(key), n) for key, _ in SIGNALS},
           "median_relerr": {key: float(np.median(R[key])) for key in R if key.endswith("relerr")},
           "median_c_size": {key: float(np.median(R[key])) for key in ("c1_size", "c2_size")}}
    return out


def fmt(v):
    return f"${v[0]:+.2f}$ {{\\scriptsize $[{v[1]:+.2f}, {v[2]:+.2f}]$}}"


def main(runs, tables="paper/tables"):
    os.makedirs(tables, exist_ok=True)
    res = {}
    for run in runs:
        R = dict(np.load(f"{run}/intervals.npz"))
        res[run] = analyse(R)
        json.dump(res[run], open(f"{run}/results.json", "w"), indent=1)
    names = [NAMES.get(json.load(open(f"{run}/config.json"))["data"], run) for run in runs]

    # Table 1: which quantity predicts the one-step error
    L = [r"\begin{tabular}{@{}l" + "c" * len(runs) + "@{}}", r"\toprule", "Signal & " + " & ".join(names) + r" \\", r"\midrule"]
    for key, label in SIGNALS:
        if key == "gt_kappa":
            L.append(r"\midrule")
        L.append(label + " & " + " & ".join(fmt(res[r]["partial_spearman"][key]) for r in runs) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{tables}/predictors.tex", "w").write("\n".join(L) + "\n")

    # Table 2: how close the learned heads are to the ground truth
    rows = [("u0_relerr", r"$\vu_0$"), ("u1_relerr", r"$\vu_1$"), ("u2_relerr", r"$\vu_2$"),
            ("c1_relerr", r"$\vc_1$"), ("c2_relerr", r"$\vc_2$")]
    L = [r"\begin{tabular}{@{}l" + "cc" * len(runs) + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in names) + r" \\",
         "Quantity" + r" & rel.\ error & size" * len(runs) + r" \\", r"\midrule"]
    for key, label in rows:
        cells = []
        for r in runs:
            size = res[r]["median_c_size"].get(key.replace("relerr", "size"))
            cells += [f"{100 * res[r]['median_relerr'][key]:.0f}\\%", "--" if size is None else f"{100 * size:.0f}\\%"]
        L.append(label + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{tables}/heads_vs_truth.tex", "w").write("\n".join(L) + "\n")

    for run in runs:
        print(run, json.dumps(res[run]["partial_spearman"]))
        print("   median rel. err", json.dumps(res[run]["median_relerr"]), "c sizes", json.dumps(res[run]["median_c_size"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--tables", default="paper/tables", help="folder for the two .tex tables")
    a = p.parse_args()
    main(a.runs, a.tables)
