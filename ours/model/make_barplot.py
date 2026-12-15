"""Grouped bar figure: compile-time DVFS policy against the profiling baseline.

Two stacked sub-panels sharing one x-axis (energy on top, performance cost below), grouped by
workload with dashed separators, colour + hatch per method, a dashed reference line, per-metric
y-label colours, y-only dotted grid and one shared legend on top.

Produces two variants so they can be compared:
  fig_bar_abs.pdf   absolute percentages, reference line at 0
  fig_bar_rel.pdf   normalised to the profiling baseline, reference line at 1.0

usage: python3 make_barplot.py [outdir]
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.ticker import MaxNLocator

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "report")
RES = os.path.join(ROOT, "ours", "results")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

WORKLOADS = [("BERT prefill\n(b4, s512)", "final_bert.txt"),
             ("GPT-2 decode\n(b1, s512)", "final_gpt2decode.txt"),
             ("ResNet-50\n(b8)",          "final_resnet.txt")]

METHODS = ["baseline", "ours"]
LABELS  = {"baseline": "Runtime DVFS (Wang et al.), 2-3 profiling runs",
           "ours":     "Compile-time DVFS (this work), 0 profiling runs"}
COLORS  = {"baseline": "#8c8c8c", "ours": "#2a78d6"}
HATCHES = {"baseline": "//",      "ours": "xx"}

C_ENERGY, C_LOSS = "#007555", "#b03a2e"


def read_results():
    """(workload, method) -> dict of the measured columns, straight from the result files."""
    out = {}
    for wl, fn in WORKLOADS:
        p = os.path.join(RES, fn)
        if not os.path.exists(p):
            print(f"  missing {fn}, skipping {wl}")
            continue
        t = open(p).read()
        for meth, key in (("baseline", "baseline"), ("ours", "OURS")):
            m = re.search(rf"^{key}[^\n]*?\s+([-+]?[\d.]+)%\s+([-+]?[\d.]+)%\s+([-+]?[\d.]+)%\s+"
                          rf"([-+]?[\d.]+)%\s+([-+]?[\d.]+)%", t, re.M)
            if not m:
                continue
            out[(wl, meth)] = dict(loss=float(m.group(1)), aicore_w=float(m.group(2)),
                                   aicore_e=float(m.group(3)), soc_e=float(m.group(4)),
                                   ppw=float(m.group(5)))
    return out


def draw(data, relative, path):
    """Single panel: performance-per-watt improvement over the all-1800 MHz reference.

    PPW already prices the trade -- it is (1/time) x (1/power) -- so energy and the time it
    costs do not need separate panels.  The per-workload loss and SoC columns stay in the
    results table, where the cost is stated explicitly.
    """
    fig, ax = plt.subplots(figsize=(6.6, 2.9))

    bar_w, bar_gap, group_gap = 0.8, 0.22, 1.5
    x = 0.0
    ticks, tick_labels, seps, vals = [], [], [], []

    wl_names = [w for w, _ in WORKLOADS if (w, "baseline") in data]
    for gi, wl in enumerate(wl_names):
        xs = []
        base = data[(wl, "baseline")]
        for meth in METHODS:
            d = data.get((wl, meth))
            if d is None:
                continue
            v = d["ppw"] / max(base["ppw"], 1e-9) if relative else d["ppw"]
            ax.bar(x, v, width=bar_w, color=COLORS[meth], hatch=HATCHES[meth],
                   edgecolor="black", linewidth=0.5, zorder=3)
            ax.text(x, v + 0.025 * max(1.0, v), f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.5, zorder=4)
            vals.append(v)
            xs.append(x)
            x += bar_w + bar_gap
        ticks.append(float(np.mean(xs)))
        tick_labels.append(wl)
        if gi < len(wl_names) - 1:
            seps.append(x - bar_gap - bar_w / 2 + group_gap / 2)
        x += group_gap

    for sx in seps:
        ax.axvline(sx, color="black", linestyle="--", linewidth=1.6, clip_on=False, zorder=2)
    ax.axhline(1.0 if relative else 0.0, color="#666666", linestyle="--", linewidth=0.9,
               alpha=0.9, zorder=2)
    ax.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax.margins(x=0.03)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_ylim(0, max(vals) * 1.22)

    ax.set_ylabel(("PPW gain\n(x the baseline)" if relative
                   else "Performance per watt\nimprovement (%)"),
                  fontweight="bold", fontsize=10, color=C_ENERGY)
    ax.tick_params(axis="y", colors=C_ENERGY, labelsize=9)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontweight="bold", fontsize=9.5)
    ax.tick_params(axis="x", pad=6, length=0)

    if "GPT-2 decode\n(b1, s512)" in wl_names:
        gi = wl_names.index("GPT-2 decode\n(b1, s512)")
        ax.annotate("identical policy", xy=(ticks[gi], max(vals) * 1.09), ha="center",
                    fontsize=8, color="#333333", style="italic")

    handles = [mpatches.Rectangle((0, 0), 1, 1, facecolor=COLORS[m], edgecolor="black",
                                  linewidth=0.5, hatch=HATCHES[m]) for m in METHODS]
    fig.legend(handles=handles, labels=[LABELS[m] for m in METHODS], loc="upper center",
               bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=8.5, frameon=True,
               borderpad=0.4, handletextpad=0.5, columnspacing=1.5)

    plt.subplots_adjust(top=0.82, bottom=0.18, left=0.13, right=0.985)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  {os.path.basename(path)}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    d = read_results()
    if not d:
        sys.exit("no result files found")
    print(f"writing to {OUT}")
    draw(d, relative=False, path=os.path.join(OUT, "fig_ppw_abs.pdf"))
    draw(d, relative=True,  path=os.path.join(OUT, "fig_ppw_rel.pdf"))
    print("\n  values used:")
    for (wl, m), v in sorted(d.items()):
        print(f"    {wl.splitlines()[0]:14s} {m:8s} loss {v['loss']:5.2f}%  "
              f"AICore E {v['aicore_e']:6.2f}%  SoC E {v['soc_e']:6.2f}%  PPW {v['ppw']:6.2f}%")
