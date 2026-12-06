# %% [markdown]
# # Figures 2 and 3 (Sections IV-B and IV-C)
# python make_sec67_figures.py <path/to/coe549> [output_dir]
# Blue = FP16, orange = 3-bit. CIs: paired bootstrap, 10,000 resamples, seed 0.

# %%
import json
import os
import re
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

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
FP, FP_FILL, FP_EDGE = "#2f7fd8", "#cfe3fb", "#1f6fc9"
Q, Q_FILL, Q_EDGE = "#ec7a3c", "#fcdcc8", "#d9601f"

main = json.load(open(os.path.join(RES, "results_stage4.json")))["main"]


def load(name):
    with open(os.path.join(RES, "runs", name + ".jsonl")) as f:
        return {r["id"]: r for r in map(json.loads, f)}


R = {k: load(v) for k, v in dict(dfp="main_dir_fp", dq="main_dir_q", ff="main_exec_fp_fp", qf="main_exec_q_fp",
                                   fq="main_exec_fp_q", qq="main_exec_q_q", pf="main_plan_fp",
                                   pq="main_plan_q").items()}
ids = sorted(R["ff"])
n = len(ids)
C = {k: np.array([R[k][i]["correct"] for i in ids]) for k in ("dfp", "dq", "ff", "qf", "fq", "qq")}
boot = np.random.default_rng(0).integers(0, n, size=(10_000, n))


def est(diff):
    d = 100 * diff[boot].mean(axis=1)
    return 100 * diff.mean(), *np.percentile(d, [2.5, 97.5])


def fmt(p, lo, hi):
    return f"{p:+.1f}  [{lo:.1f}, {hi:.1f}]".replace("-", "−")


# =====================================================================
# RQ2: decomposition and the quantization gap
# =====================================================================
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.45})
xs = [0, 1]
for keys, col, lab in [(("A_dir(FP)", "A(FP,FP)"), FP, "FP16"), (("A_dir(Q)", "A(Q,Q)"), Q, "3-bit")]:
    v = [main[k][0] for k in keys]
    err = [[v[j] - main[k][1] for j, k in enumerate(keys)], [main[k][2] - v[j] for j, k in enumerate(keys)]]
    a1.plot(xs, v, "-", color=col, lw=2, zorder=2)
    a1.errorbar(xs, v, yerr=err, fmt="o", color=col, ms=7, mec="white", mew=1.2, capsize=3, elinewidth=1, zorder=3)
    for x, vi in zip(xs, v):
        a1.text(x + (-0.1 if x == 0 else 0.1), vi, f"{vi:.1f}", ha="right" if x == 0 else "left",
                va="center", fontsize=9, color=INK)
    a1.text(1.47, v[1], lab, color=col, fontsize=9, va="center", weight="bold")
for x, (top, bot), lab in [(0.22, ("A_dir(FP)", "A_dir(Q)"), "$\\Delta_{dir}$ = 34.6"),
                           (0.78, ("A(FP,FP)", "A(Q,Q)"), "$\\Delta_{dec}$ = 35.1")]:
    t, b = main[top][0], main[bot][0]
    a1.add_patch(FancyArrowPatch((x, t - 1.5), (x, b + 1.5), arrowstyle="<|-|>", mutation_scale=9,
                                 color=MUTED, lw=1))
    a1.text(x, (t + b) / 2, lab, ha="center", va="center", fontsize=9, rotation=90,
            bbox=dict(fc="white", ec="none", pad=1))
a1.set_xticks(xs, ["Direct", "Plan-then-\nexecute"])
a1.set_xlim(-0.45, 1.85)
a1.set_ylim(35, 92)
a1.set_ylabel("Accuracy (%)")
a1.yaxis.grid(True, color=GRID, lw=0.8)
a1.set_axisbelow(True)
a1.set_title("(a) The gap stays the same", loc="left", fontsize=9.5, weight="bold")

rows = [("$G_{FP}$", main["G_FP"], FP), ("$G_{Q}$", main["G_Q"], Q), ("$S$", main["S"], INK),
        ("$B$", est(C["fq"] - C["dq"]), Q)]
y = np.arange(len(rows))[::-1]
a2.axvline(0, color=MUTED, lw=1)
a2.xaxis.grid(True, color=GRID, lw=0.8)
a2.set_axisbelow(True)
for yi, (lab, (p, lo, hi), col) in zip(y, rows):
    a2.plot([lo, hi], [yi, yi], color=col, lw=2, solid_capstyle="round", zorder=2)
    a2.plot(p, yi, "o", ms=7, mfc=col if lab != "$S$" else "white", mec=INK if lab == "$S$" else "white",
            mew=1.2, zorder=3)
    a2.text(p, yi + 0.24, fmt(p, lo, hi), ha="center", fontsize=8.3, bbox=dict(fc="white", ec="none", pad=0.8))
a2.set_yticks(y, [r[0] for r in rows], fontsize=11)
a2.tick_params(axis="y", length=0)
a2.set_ylim(-0.6, len(rows) - 0.25)
a2.set_xlim(-10, 11)
a2.set_xlabel("Accuracy points (95% CI)")
a2.set_title("(b) Gains, gap change and plan benefit", loc="left", fontsize=9.5, weight="bold")
fig.savefig(os.path.join(OUT, "fig_rq2.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_rq2.png")


# =====================================================================
# Why execution is more sensitive
# =====================================================================
num = r"-?\d[\d,]*(?:\.\d+)?"
OPS = r"[\d.,%)\]}+\-*/×x÷^{]"
pre = (r"(?<!" + OPS + r")(?<!" + OPS + r"\s)(?<!" + OPS + r"\$)(?<!" + OPS + r"\s\$)"
       r"(?<!times )(?<!times)(?<!cdot )(?<!cdot)(?<!div )(?<!frac{)")
post = r"(?![\d.]*\s*(?:[+\-*/×x÷^%(}]|\\times|\\cdot|\\div))"
EQ = re.compile(pre + r"\$?(" + num + r")\s*([+\-*/×÷]|\\times|\\div)\s*\$?(" + num + r")\s*=\s*\$?(" + num + r")" + post)


def wrong_equations(text):
    """Count simple 'a op b = c' equations (not part of a chain) and how many are wrong."""
    tot = bad = 0
    for m in EQ.finditer(text):
        a, op, b, c = (float(m.group(1).replace(",", "")), m.group(2),
                       float(m.group(3).replace(",", "")), float(m.group(4).replace(",", "")))
        if op in ("*", "×", "\\times"):
            v = a * b
        elif op in ("/", "÷", "\\div"):
            if b == 0:
                continue
            v = a / b
        elif op == "+":
            v = a + b
        else:
            v = a - b
        tot += 1
        ok = abs(v - c) <= 0.011 or abs(v - c) <= 1e-6 * abs(v) or (op in ("/", "÷", "\\div") and round(v) == c)
        bad += not ok
    return tot, bad


stats = {}
for k in ("dfp", "dq", "ff", "fq", "qf", "qq"):
    rows = [R[k][i] for i in ids]
    cut = np.array([r["truncated"] for r in rows])
    cor = np.array([r["correct"] for r in rows])
    tot = bad = 0
    for r in rows:
        if not r["truncated"]:
            t, b = wrong_equations(r["output"])
            tot += t
            bad += b
    stats[k] = dict(cut=100 * cut.mean(), fin=100 * cor[~cut].mean(), eq=100 * bad / tot, eq_n=(bad, tot))
json.dump(stats, open(os.path.join(OUT, "mechanism_stats.json"), "w"), indent=1)

groups = ["Direct", "FP16 plan", "3-bit plan"]
fp_k, q_k = ["dfp", "ff", "qf"], ["dq", "fq", "qq"]
panels = [("cut", "Answers cut off (%)", "(a) Runaway answers", 25, "{:.1f}"),
          ("fin", "Accuracy of finished answers (%)", "(b) Finished answers", 100, "{:.1f}"),
          ("eq", "Wrong simple equations (%)", "(c) Arithmetic slips", 6, "{:.2f}")]
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9), gridspec_kw={"wspace": 0.42})
x = np.arange(3)
w = 0.36
for ax, (key, ylab, title, ymax, f) in zip(axs, panels):
    for keys, off, fc, ec, lab in [(fp_k, -w / 2, FP_FILL, FP_EDGE, "FP16 executor / model"),
                                   (q_k, w / 2, Q_FILL, Q_EDGE, "3-bit executor / model")]:
        v = [stats[k][key] for k in keys]
        ax.bar(x + off, v, w, color=fc, edgecolor=ec, lw=1.2, label=lab, zorder=2)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi + ymax * 0.015, f.format(vi), ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x, groups, fontsize=8.3)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylab, fontsize=8.8)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=9.3, weight="bold")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.1), fontsize=8.5)
fig.savefig(os.path.join(OUT, "fig_mechanism.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_mechanism.png", {k: (round(v["cut"], 1), round(v["fin"], 1), round(v["eq"], 2), v["eq_n"]) for k, v in stats.items()})


# =====================================================================
# One problem, two plans, the same FP16 executor
# =====================================================================
PID = 294
probs = {p["id"]: p for p in json.load(open(os.path.join(RES, "problems.json")))}
q = probs[PID]["question"]
plan_fp = R["pf"][PID]["output"].strip()
plan_q = R["pq"][PID]["output"].strip().replace("Plan:\n", "")
ans_fp, ans_q = R["ff"][PID]["pred"], R["qf"][PID]["pred"]


def wrap(t, width):
    return "\n".join(textwrap.fill(line, width) for line in t.split("\n"))


fig, ax = plt.subplots(figsize=(7.2, 3.9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")


def panel(x, y, w, h, fc, ec, title, body, tcol=INK, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=1.1))
    ax.text(x + 1.5, y + h - 1.6, title, ha="left", va="top", fontsize=8.8, weight="bold", color=tcol)
    ax.text(x + 1.5, y + h - 5.6, body, ha="left", va="top", fontsize=fs, color=INK, linespacing=1.3)


panel(0.5, 49, 99, 12.5, "#eeeeee", "#777777", f"GSM8K problem {PID}  (gold answer: 3)", wrap(q, 112))
panel(0.5, 10, 49, 36, FP_FILL, FP_EDGE, "FP16 plan", wrap(plan_fp, 50), tcol="#0e3d7e")
panel(50.5, 10, 49, 36, Q_FILL, Q_EDGE, "3-bit plan", wrap(plan_q, 50), tcol="#7a300c")
for x0, ans, ok in [(25, ans_fp, True), (75, ans_q, False)]:
    ax.add_patch(FancyArrowPatch((x0, 10), (x0, 6.4), arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.1))
    ax.text(x0, 3.2, f"FP16 executor answers {ans:g}  " + ("(correct)" if ok else "(wrong)"),
            ha="center", va="center", fontsize=9, weight="bold", color="#1b6e2e" if ok else "#a12a12")
fig.savefig(os.path.join(OUT, "fig_example.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_example.png", ans_fp, ans_q)
