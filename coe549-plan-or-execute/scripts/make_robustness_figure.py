# %% [markdown]
# # Robustness of the two primary results
# python make_robustness_figure.py <path/to/coe549> [output_dir]
# Each row recomputes D_exec - D_plan and S on a subset; 95% CIs from a paired bootstrap
# (10,000 resamples, seed 0). The "all problems" and "without flagged plans" rows use results_stage4.json.

# %%
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.edgecolor": "#3a3a3a",
    "axes.spines.top": False,
    "axes.spines.right": False,
})
INK, MUTED, GRID, BAND = "#222222", "#555555", "#e6e6e6", "#f1f3f6"
Q_DARK = "#e0773b"

rep = json.load(open(os.path.join(RES, "results_stage4.json")))


def load(name):
    with open(os.path.join(RES, "runs", name + ".jsonl")) as f:
        return {r["id"]: r for r in map(json.loads, f)}


R = {k: load(v) for k, v in dict(dfp="main_dir_fp", dq="main_dir_q", ff="main_exec_fp_fp", qf="main_exec_q_fp",
                                   fq="main_exec_fp_q", qq="main_exec_q_q").items()}
ids = np.array(sorted(R["ff"]))
n = len(ids)
C = {k: np.array([v[i]["correct"] for i in ids], float) for k, v in R.items()}
T = {k: np.array([v[i]["truncated"] for i in ids]) for k, v in R.items()}


def derive(a):
    d_plan, d_exec = a["ff"] - a["qf"], a["ff"] - a["fq"]
    return {"diff": d_exec - d_plan, "S": (a["qq"] - a["dq"]) - (a["ff"] - a["dfp"])}


def subset(mask):
    idx = np.flatnonzero(mask)
    b = np.random.default_rng(0).integers(0, len(idx), (10_000, len(idx)))
    pt = derive({k: 100 * v[idx].mean() for k, v in C.items()})
    dr = derive({k: 100 * v[idx][b].mean(axis=1) for k, v in C.items()})
    return {k: (pt[k], *np.percentile(dr[k], [2.5, 97.5])) for k in pt}, len(idx)


pilot = set(json.load(open(os.path.join(RES, "pilot_ids.json"))))
no_pilot, n_np = subset(np.array([i not in pilot for i in ids]))
any_cut = np.zeros(n, bool)
for t in T.values():
    any_cut |= t
no_cut_common, n_nc = subset(~any_cut)

boot = np.random.default_rng(0).integers(0, n, (10_000, n))


def pairwise(a, b, idx):
    keep = ~(T[a][idx] | T[b][idx])
    return 100 * ((C[a][idx] - C[b][idx]) * keep).sum(axis=-1) / keep.sum(axis=-1)


full = np.arange(n)
pw = pairwise("ff", "fq", full) - pairwise("ff", "qf", full)
pw_b = pairwise("ff", "fq", boot) - pairwise("ff", "qf", boot)
no_cut_pair = (float(pw), *np.percentile(pw_b, [2.5, 97.5]))

rows = [
    (f"All problems ($n$ = {n:,})", rep["main"]["D_exec - D_plan"], rep["main"]["S"], True),
    (f"Without pilot problems ($n$ = {n_np:,})", no_pilot["diff"], no_pilot["S"], False),
    (f"Without flagged plans ($n$ = {rep['n_clean']:,})", rep["sensitivity"]["D_exec - D_plan"],
     rep["sensitivity"]["S"], False),
    ("Without cut-offs, per comparison", no_cut_pair, None, False),
    (f"Without cut-offs in any condition ($n$ = {n_nc})", no_cut_common["diff"], no_cut_common["S"], False),
]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True, gridspec_kw={"wspace": 0.06})
y = np.arange(len(rows))[::-1]
for ax, col, title, xlim in [(a1, 1, "RQ1:  $D_{exec} - D_{plan}$", (-1, 24)), (a2, 2, "RQ2:  $S$", (-9, 6))]:
    ax.axhspan(y[0] - 0.45, y[0] + 0.45, color=BAND, zorder=0)
    ax.axvline(0, color=MUTED, lw=1)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for yi, row in zip(y, rows):
        est = row[col]
        if est is None:
            ax.text(np.mean(xlim) * 0 + (xlim[0] + xlim[1]) / 2, yi, "not defined", ha="center", va="center",
                    fontsize=8.5, color=MUTED, style="italic", bbox=dict(fc="white", ec="none", pad=1.5))
            continue
        p, lo, hi = est
        ax.plot([lo, hi], [yi, yi], color=INK, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(p, yi, "o", ms=7, mfc=Q_DARK if col == 1 else "white", mec=INK, mew=1.2, zorder=3)
        txt = f"{p:+.1f}  [{lo:.1f}, {hi:.1f}]".replace("-", "−")
        ax.text(p, yi + 0.2, txt, ha="center", va="bottom", fontsize=8,
                bbox=dict(fc="white" if not row[3] else BAND, ec="none", pad=0.6))
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left", fontsize=9.8, weight="bold")
    ax.set_xlabel("Accuracy points (95% CI)")
    ax.tick_params(axis="y", length=0)
a1.set_yticks(y, [r[0] for r in rows], fontsize=8.8)
a1.set_ylim(-0.6, len(rows) - 0.35)
fig.savefig(os.path.join(OUT, "fig_robustness.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_robustness.png")
