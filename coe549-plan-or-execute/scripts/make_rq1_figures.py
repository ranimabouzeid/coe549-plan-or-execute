# %% [markdown]
# # RQ1 figures: accuracy, role costs and overlap of lost problems
# python make_rq1_figures.py <path/to/coe549> [output_dir]
# Blue = FP16, orange = 3-bit. Point estimates and CIs come from results_stage4.json
# (paired bootstrap, 10,000 resamples, seed 0); the rest is computed from the run logs.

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
INK, MUTED, GRID = "#222222", "#555555", "#e6e6e6"
FP_FILL, FP_EDGE = "#cfe3fb", "#1f6fc9"
Q_FILL, Q_EDGE = "#fcdcc8", "#d9601f"
Q_DARK = "#f2a77a"

main = json.load(open(os.path.join(RES, "results_stage4.json")))["main"]


def load(name):
    with open(os.path.join(RES, "runs", name + ".jsonl")) as f:
        rows = [json.loads(line) for line in f]
    return {r["id"]: r["correct"] for r in rows}


runs = {k: load(v) for k, v in dict(ff="main_exec_fp_fp", qf="main_exec_q_fp",
                                       fq="main_exec_fp_q", qq="main_exec_q_q").items()}
ids = sorted(runs["ff"])
C = {k: np.array([v[i] for i in ids]) for k, v in runs.items()}
n = len(ids)
boot = np.random.default_rng(0).integers(0, n, size=(10_000, n))


def est(diff):
    d = 100 * diff[boot].mean(axis=1)
    return 100 * diff.mean(), *np.percentile(d, [2.5, 97.5])


# =====================================================================
# Accuracy of the six conditions
# =====================================================================
groups = ["Direct (no plan)", "FP16 planner", "3-bit planner"]
fp_keys = ["A_dir(FP)", "A(FP,FP)", "A(Q,FP)"]
q_keys = ["A_dir(Q)", "A(FP,Q)", "A(Q,Q)"]
x = np.arange(3)
w = 0.34
fig, ax = plt.subplots(figsize=(6.6, 3.4))
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for keys, off, fc, ec, lab in [(fp_keys, -w / 2 - 0.015, FP_FILL, FP_EDGE, "FP16 executor / model"),
                               (q_keys, w / 2 + 0.015, Q_FILL, Q_EDGE, "3-bit executor / model")]:
    v = np.array([main[k][0] for k in keys])
    lo = v - np.array([main[k][1] for k in keys])
    hi = np.array([main[k][2] for k in keys]) - v
    ax.bar(x + off, v, w, color=fc, edgecolor=ec, lw=1.3, label=lab, zorder=2)
    ax.errorbar(x + off, v, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    for xi, vi, h in zip(x + off, v, hi):
        ax.text(xi, vi + h + 1.6, f"{vi:.1f}", ha="center", va="bottom", fontsize=9)
ax.axvline(0.5, color="#bbbbbb", lw=0.9, ls=(0, (2, 2)))
ax.set_xticks(x, groups)
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 100)
ax.set_ylabel("Accuracy on GSM8K test (%)")
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8.5)
fig.savefig(os.path.join(OUT, "fig_accuracy.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_accuracy.png")


# =====================================================================
# (a) each role's cost with the other role at FP16 or 3-bit; (b) main contrasts
# =====================================================================
cost = {
    ("planner", "FP"): (main["D_plan"][0], main["D_plan"][1], main["D_plan"][2]),
    ("executor", "FP"): (main["D_exec"][0], main["D_exec"][1], main["D_exec"][2]),
    ("planner", "Q"): est(C["fq"] - C["qq"]),
    ("executor", "Q"): est(C["qf"] - C["qq"]),
}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.42})
xx = np.arange(2)
for j, (other, fc, ec, lab) in enumerate([("FP", FP_FILL, FP_EDGE, "other role at FP16"),
                                          ("Q", Q_FILL, Q_EDGE, "other role at 3-bit")]):
    vals = [cost[(r, other)] for r in ("planner", "executor")]
    v = np.array([t[0] for t in vals])
    err = [v - np.array([t[1] for t in vals]), np.array([t[2] for t in vals]) - v]
    off = (j - 0.5) * 0.36
    a1.bar(xx + off, v, 0.34, color=fc, edgecolor=ec, lw=1.3, label=lab, zorder=2)
    a1.errorbar(xx + off, v, yerr=err, fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
    for xi, vi, h in zip(xx + off, v, err[1]):
        a1.text(xi, vi + h + 0.8, f"{vi:.1f}", ha="center", fontsize=8.5)
a1.set_xticks(xx, ["Quantize the planner", "Quantize the executor"])
a1.tick_params(axis="x", length=0)
a1.set_ylabel("Accuracy lost (points)")
a1.set_ylim(0, 36)
a1.yaxis.grid(True, color=GRID, lw=0.8)
a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=8.5, loc="upper left")
a1.set_title("(a) Cost of quantizing one role", loc="left", fontsize=9.5, weight="bold")

rows = [("$D_{exec}-D_{plan}$", main["D_exec - D_plan"]), ("$I$", main["I"])]
y = np.array([1, 0])
a2.axvline(0, color=MUTED, lw=1)
a2.xaxis.grid(True, color=GRID, lw=0.8)
a2.set_axisbelow(True)
for yi, (lab, (p, lo, hi)) in zip(y, rows):
    a2.plot([lo, hi], [yi, yi], color=INK, lw=2, solid_capstyle="round", zorder=2)
    a2.plot(p, yi, "o", ms=7, mfc=Q_DARK if lab != "$I$" else "white", mec=INK, mew=1.2, zorder=3)
    txt = f"{p:+.1f}  [{lo:.1f}, {hi:.1f}]".replace("-", "\u2212")
    a2.text(p, yi + 0.2, txt, ha="center", fontsize=8.5, bbox=dict(fc="white", ec="none", pad=1))
a2.set_yticks(y, [r[0] for r in rows], fontsize=11)
a2.tick_params(axis="y", length=0)
a2.set_ylim(-0.6, 1.6)
a2.set_xlim(-6, 22)
a2.set_xlabel("Accuracy points (95% CI)")
a2.set_title("(b) Difference and interaction", loc="left", fontsize=9.5, weight="bold")
fig.savefig(os.path.join(OUT, "fig_rq1.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_rq1.png")


# =====================================================================
# Which solved problems are lost
# =====================================================================
solved = C["ff"] == 1
lp = solved & (C["qf"] == 0)
le = solved & (C["fq"] == 0)
lq = solved & (C["qq"] == 0)
only_e = int((le & ~lp).sum())
both = int((le & lp).sum())
only_p = int((lp & ~le).sum())
joint_only = int((lq & ~(lp | le)).sum())
expected = lp.sum() * le.sum() / solved.sum()

labels = ["lost with 3-bit\nexecutor only", "lost in both\nsingle-role conditions",
          "lost with 3-bit\nplanner only", "lost only when\nboth roles are 3-bit"]
counts = [only_e, both, only_p, joint_only]
fcs = [Q_FILL, Q_DARK, Q_FILL, "#e9e9e9"]
ecs = [Q_EDGE, Q_EDGE, Q_EDGE, "#555555"]
hatch = [None, None, None, "////"]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.yaxis.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for i, (c, fc, ec, h) in enumerate(zip(counts, fcs, ecs, hatch)):
    ax.bar(i, c, 0.58, color=fc, edgecolor=ec, lw=1.3, hatch=h, zorder=2)
    ax.text(i, c + 5, str(c), ha="center", fontsize=9.5)
line, = ax.plot([0.68, 1.32], [expected, expected], color=INK, lw=1.4, ls=(0, (4, 3)), zorder=3)
ax.legend([line], [f"overlap expected if the two losses were independent ({expected:.0f})"],
          frameon=False, fontsize=8.5, loc="upper right")
ax.set_xticks(range(4), labels, fontsize=8.8)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("Problems")
ax.set_ylim(0, 280)
fig.savefig(os.path.join(OUT, "fig_overlap.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_overlap.png", counts, round(expected, 1))
