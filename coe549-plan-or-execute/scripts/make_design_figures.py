# %% [markdown]
# # Pipeline diagram and 2 x 2 design diagram
# python make_design_figures.py [output_dir]
# Blue = FP16 weights, orange = 3-bit GPTQ weights, gray = no model involved.

# %%
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
})

# palette
INK = "#222222"
EDGE = "#3a3a3a"
FP_FILL, FP_EDGE, FP_TEXT = "#d6e8fc", "#1f6fc9", "#0e3d7e"      # FP16
Q_FILL, Q_EDGE, Q_TEXT = "#fde2d2", "#d9601f", "#7a300c"          # 3-bit
NEUTRAL = "#eeeeee"
PANEL = "#f6f7f9"


def rbox(ax, x, y, w, h, fc="white", ec=EDGE, lw=1.1, ls="-", r=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def label(ax, x, y, text, fs=9.5, color=INK, **kw):
    ax.text(x, y, text, ha=kw.pop("ha", "center"), va=kw.pop("va", "center"), fontsize=fs,
            color=color, zorder=5, linespacing=1.3, **kw)


def arrow(ax, x1, y1, x2, y2, rad=0.0, ls="-", lw=1.2, color=INK, ms=11):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
                                 lw=lw, ls=ls, color=color, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def precision_pill(ax, cx, y, w=13, h=3.6):
    """Two-part tag showing the call can run at either precision."""
    half = w / 2
    ax.add_patch(FancyBboxPatch((cx - half, y), half, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=FP_FILL, ec=FP_EDGE, lw=0.9, zorder=4))
    ax.add_patch(FancyBboxPatch((cx, y), half, h, boxstyle="round,pad=0,rounding_size=0.9",
                                fc=Q_FILL, ec=Q_EDGE, lw=0.9, zorder=4))
    label(ax, cx - half / 2, y + h / 2, "FP16", fs=7.5, color=FP_TEXT)
    label(ax, cx + half / 2, y + h / 2, "3-bit", fs=7.5, color=Q_TEXT)


# =====================================================================
# Figure 1: pipeline and the six conditions
# =====================================================================
fig, ax = plt.subplots(figsize=(7.2, 3.45))
ax.set_xlim(0, 100)
ax.set_ylim(0, 52)
ax.axis("off")

# background panels for the two answering modes
rbox(ax, 19.5, 30.5, 49, 20.5, fc=PANEL, ec="none", r=1.5, z=0)
rbox(ax, 16.5, 0.5, 63, 27, fc=PANEL, ec="none", r=1.5, z=0)
label(ax, 21, 48.6, "Direct answering  (2 conditions)", fs=8.5, ha="left", style="italic", color="#555555")
label(ax, 18, 25.2, "Plan-then-execute  (4 conditions)", fs=8.5, ha="left", style="italic", color="#555555")

# input and scorer
rbox(ax, 1, 19, 14, 12, fc=NEUTRAL)
label(ax, 8, 25, "GSM8K\nproblem $x$")
rbox(ax, 82, 18, 17, 14, fc=NEUTRAL)
label(ax, 90.5, 25, "Answer\nextraction\n$c(y,x)\\in\\{0,1\\}$", fs=8.5)

# direct path
rbox(ax, 29, 36, 31, 9.5)
label(ax, 44.5, 40.8, "Model $M$\none call, chain of thought", fs=9)
precision_pill(ax, 44.5, 32.3)
arrow(ax, 15, 29, 29, 40.5)
arrow(ax, 60, 40.5, 85, 32)

# pipeline path
rbox(ax, 19, 7.5, 18, 10.5)
label(ax, 28, 12.75, "Planner $M_P$\nwrites the steps", fs=9)
precision_pill(ax, 28, 3.6)
rbox(ax, 41, 7.5, 15, 10.5, fc="white", ls=(0, (3, 2)), r=0.3)
label(ax, 48.5, 12.75, "Plan $p$\ntext only,\nno numbers", fs=8.5)
label(ax, 48.5, 4.6, "leakage check", fs=7.5, style="italic", color="#555555")
rbox(ax, 60, 7.5, 17.5, 10.5)
label(ax, 68.75, 12.75, "Executor $M_E$\nnew call,\nsees $x$ and $p$", fs=9)
precision_pill(ax, 68.75, 3.6)

arrow(ax, 8, 19, 19, 12.75, rad=0.3)
arrow(ax, 37, 12.75, 41, 12.75)
arrow(ax, 56, 12.75, 60, 12.75)
ax.plot([15, 68.75], [21.8, 21.8], color="#666666", lw=1.0, ls=(0, (3, 2)), zorder=1)
arrow(ax, 68.75, 21.8, 68.75, 18, ls=(0, (3, 2)), color="#666666", lw=1.0)
label(ax, 42, 20.0, "problem $x$ is also given to the executor", fs=7.5, style="italic", color="#555555")
arrow(ax, 77.5, 12.75, 85, 18)

fig.savefig(os.path.join(OUT, "fig_pipeline.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_pipeline.png")


# =====================================================================
# Figure 2: the two 2x2 designs
# =====================================================================
def chip(ax, cx, cy, text, precise):
    fc, ec, tc = (FP_FILL, FP_EDGE, FP_TEXT) if precise else (Q_FILL, Q_EDGE, Q_TEXT)
    ax.add_patch(FancyBboxPatch((cx - 3.2, cy - 2.4), 6.4, 4.8, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=fc, ec=ec, lw=0.9, zorder=4))
    label(ax, cx, cy, text, fs=8.5, color=tc, weight="bold")


def grid_cell(ax, x, y, w, h, formula, fill="white", edge=EDGE, chips=None):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=1.2, zorder=2))
    label(ax, x + w / 2, y + h / 2 + (3.2 if chips else 0), formula, fs=12)
    if chips:
        (t1, p1), (t2, p2) = chips
        chip(ax, x + w / 2 - 4.2, y + 4.8, t1, p1)
        chip(ax, x + w / 2 + 4.2, y + 4.8, t2, p2)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.5), gridspec_kw={"wspace": 0.06})
for a in (a1, a2):
    a.set_xlim(0, 100)
    a.set_ylim(0, 92)
    a.axis("off")

W, H = 27, 24
X0, X1 = 29, 69
Y0, Y1 = 48, 11

# (a) RQ1
label(a1, 2, 89, "(a) RQ1: where does the damage land?", fs=10, ha="left", weight="bold")
label(a1, X0 + W / 2, 76.5, "Executor FP16", fs=9, color=FP_TEXT)
label(a1, X1 + W / 2, 76.5, "Executor 3-bit", fs=9, color=Q_TEXT)
label(a1, 26, Y0 + H / 2, "Planner\nFP16", fs=9, ha="right", color=FP_TEXT)
label(a1, 26, Y1 + H / 2, "Planner\n3-bit", fs=9, ha="right", color=Q_TEXT)
grid_cell(a1, X0, Y0, W, H, "$A(\\mathrm{FP},\\mathrm{FP})$", chips=[("P", True), ("E", True)])
grid_cell(a1, X1, Y0, W, H, "$A(\\mathrm{FP},\\mathrm{Q})$", chips=[("P", True), ("E", False)])
grid_cell(a1, X0, Y1, W, H, "$A(\\mathrm{Q},\\mathrm{FP})$", chips=[("P", False), ("E", True)])
grid_cell(a1, X1, Y1, W, H, "$A(\\mathrm{Q},\\mathrm{Q})$", chips=[("P", False), ("E", False)])
arrow(a1, X0 + W, Y0 + H / 2 + 3.2, X1, Y0 + H / 2 + 3.2, lw=1.5)
label(a1, (X0 + W + X1) / 2, Y0 + H / 2 + 7.5, "$D_{exec}$", fs=11)
arrow(a1, X0 + W / 2, Y0, X0 + W / 2, Y1 + H, lw=1.5)
label(a1, X0 + W / 2 - 6.5, (Y0 + Y1 + H) / 2, "$D_{plan}$", fs=11)
arrow(a1, X0 + W, Y0, X1, Y1 + H, lw=1.0, ls=(0, (3, 2)), color="#555555")
label(a1, 69, 41.5, "joint loss", fs=8, ha="left", style="italic", color="#555555")
label(a1, 57, 3.2, "$I = \\mathrm{joint\\ loss} - D_{plan} - D_{exec}$", fs=11)

# (b) RQ2
label(a2, 2, 89, "(b) RQ2: does decomposition shrink the gap?", fs=10, ha="left", weight="bold")
label(a2, X0 + W / 2, 76.5, "Direct", fs=9)
label(a2, X1 + W / 2, 76.5, "Plan-then-execute", fs=9)
label(a2, 26, Y0 + H / 2, "FP16", fs=9, ha="right", color=FP_TEXT)
label(a2, 26, Y1 + H / 2, "3-bit", fs=9, ha="right", color=Q_TEXT)
grid_cell(a2, X0, Y0, W, H, "$A_{dir}(\\mathrm{FP})$", fill=FP_FILL, edge=FP_EDGE)
grid_cell(a2, X1, Y0, W, H, "$A(\\mathrm{FP},\\mathrm{FP})$", fill=FP_FILL, edge=FP_EDGE)
grid_cell(a2, X0, Y1, W, H, "$A_{dir}(\\mathrm{Q})$", fill=Q_FILL, edge=Q_EDGE)
grid_cell(a2, X1, Y1, W, H, "$A(\\mathrm{Q},\\mathrm{Q})$", fill=Q_FILL, edge=Q_EDGE)
for yy, lab in [(Y0, "$G_{FP}$"), (Y1, "$G_{Q}$")]:
    arrow(a2, X0 + W, yy + H / 2, X1, yy + H / 2, lw=1.5)
    label(a2, (X0 + W + X1) / 2, yy + H / 2 + 4.5, lab, fs=11)
for xx, lab in [(X0, "$\\Delta_{dir}$"), (X1, "$\\Delta_{dec}$")]:
    arrow(a2, xx + W / 2, Y0, xx + W / 2, Y1 + H, lw=1.5)
    label(a2, xx + W / 2 - 6, (Y0 + Y1 + H) / 2, lab, fs=11)
label(a2, 57, 3.2, "$S = \\Delta_{dir} - \\Delta_{dec} = G_{Q} - G_{FP}$", fs=11)

# shared legend
fig.text(0.16, 0.017, "P = planner,  E = executor", fontsize=8.5, va="center", color=INK)
for i, (fc, ec, lab) in enumerate([(FP_FILL, FP_EDGE, "FP16 weights"), (Q_FILL, Q_EDGE, "3-bit GPTQ weights")]):
    x = 0.45 + i * 0.17
    fig.patches.append(Rectangle((x, 0.0), 0.02, 0.035, transform=fig.transFigure, fc=fc, ec=ec, lw=0.9))
    fig.text(x + 0.027, 0.017, lab, fontsize=8.5, va="center", color=INK)

fig.savefig(os.path.join(OUT, "fig_design.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved fig_design.png")
