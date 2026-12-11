"""Appendix figures for the CS546 report. Data copied from the report's tables
(Table 1, Table 11 / E3) and part1 results n0_density.json.

Usage: python3 figures/appendix_figures.py [output dir]   (default: this folder)"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.5, "lines.markersize": 4.5, "pdf.fonttype": 42,
})
W = 3.03  # ACL column width in inches


# ---------------------------------------------------------------- N0 density
def fig_n0():
    rows = [  # (group, label, median share)
        ("LongMemEval", "of its turn", 0.402),
        ("LongMemEval", "of its round", 0.057),
        ("LongMemEval", "of its session", 0.011),
        ("MuSiQue-mix", "of its round, $m=1$", 0.316),
        ("MuSiQue-mix", "of its round, $m=2$", 0.148),
        ("MuSiQue-mix", "of its round, $m=4$", 0.071),
    ]
    fig, ax = plt.subplots(figsize=(W, 1.9))
    ys = [0, 1, 2, 3.6, 4.6, 5.6]
    for y, (_, lab, v) in zip(ys, rows):
        ax.barh(y, v * 100, height=0.62, color=BLUE)
        ax.text(v * 100 + 0.8, y, f"{v*100:.0f}%" if v >= 0.02 else f"{v*100:.1f}%",
                va="center", fontsize=7, color=TEXT)
    ax.set_yticks(ys, [r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 46)
    ax.set_xlabel("Median share of the unit (%)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    for y, g in ((-0.75, "LongMemEval-S"), (2.85, "MuSiQue-mix")):
        ax.text(-0.02, y, g, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7.5, fontweight="bold", color=TEXT)
    ax.set_ylim(6.1, -1.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/n0_density.pdf")


# ----------------------------------------------------- recall vs topic mixing
def fig_mix():
    ms = [1, 2, 4]
    series = [  # label, values, color, marker, label y-offset at m=4
        ("G3 sentence", [.68, .66, .65], BLUE, "o", 0.0),
        ("Oracle block", [.60, .60, .58], MUTED, None, 0.0),
        ("G4 LLM span", [.62, .56, .52], ORANGE, "s", 0.022),
        ("TextTiling", [.60, .49, .52], AQUA, "^", -0.022),
        ("G2 fixed128", [.61, .45, .38], YELLOW, "D", 0.0),
        ("G1 round", [.60, .37, .19], MAGENTA, "v", 0.0),
    ]
    fig, ax = plt.subplots(figsize=(W, 2.1))
    for lab, v, c, mk, dy in series:
        ls = "--" if mk is None else "-"
        ax.plot(ms, v, color=c, marker=mk, linestyle=ls, lw=1.5 if mk else 1.0,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.text(4.45, v[-1] + dy, f"{lab}  {v[-1]:.2f}".replace("0.", "."), va="center",
                fontsize=7, color=TEXT)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ms, ["1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.9, 4.3)
    ax.set_ylim(0.1, 0.75)
    ax.set_xlabel("Questions mixed into each round ($m$)")
    ax.set_ylabel("Evidence recall ($B = 512$)")
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.14, right=0.64, bottom=0.19, top=0.97)
    fig.savefig(f"{OUT}/mix_recall.pdf")


# ---------------------------------------------------------------- E3 noise
def fig_e3():
    xs = [0, 10, 30, 50]
    data = {
        "drop": {"ConPath": [.69, .69, .66, .63], "PPR": [.72, .70, .67, .63]},
        "add": {"ConPath": [.69, .69, .68, .68], "PPR": [.72, .71, .71, .70]},
    }
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True)
    for ax, (key, title) in zip(axes, (("drop", "Gold edges removed"), ("add", "Wrong edges added"))):
        ax.axhline(0.58, color=MUTED, lw=1.0, ls="--", zorder=2)
        for name, c, mk in (("PPR", BLUE, "o"), ("ConPath", ORANGE, "s")):
            ax.plot(xs, data[key][name], color=c, marker=mk, markeredgecolor="white",
                    markeredgewidth=0.8, zorder=3, label=name)
        ax.set_title(title, color=TEXT)
        ax.set_xticks(xs, ["0", "10", "30", "50"])
        ax.set_xlabel("Share of oracle edges (%)")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0.55, 0.75)
    axes[0].set_ylabel("Evidence recall ($B = 512$)")
    axes[0].text(50, 0.585, "flat dense", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0.0, 0.3), frameon=False, fontsize=7, handlelength=1.6)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(f"{OUT}/e3_noise.pdf")


fig_n0(); fig_mix(); fig_e3()
