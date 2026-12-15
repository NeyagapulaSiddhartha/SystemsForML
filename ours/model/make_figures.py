"""Figures for the report.

fig1  model validation: predicted vs measured cycles, every kernel at every frequency
fig2  the DVFS trade: AICore energy saved against performance lost, both methods
fig3  the measured DRAM ceiling, flat across the core frequency range

usage: python3 make_figures.py [outdir]
"""
import glob, json, math, os, re, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "report")
os.makedirs(OUT, exist_ok=True)
FREQS = list(range(1000, 1900, 100))

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linewidth": 0.4, "figure.dpi": 200,
    "axes.spines.top": False, "axes.spines.right": False,
})
BASE, OURS = "#555555", "#0b6fa4"


# ---------------------------------------------------------------- fig 1
def fig_model():
    ds = os.path.join(HERE, "dataset2.json")
    if not os.path.exists(ds):
        print("  skip fig1: dataset2.json missing"); return
    D = json.load(open(ds))
    import importlib.util
    spec = importlib.util.spec_from_file_location("pmm", os.path.join(HERE, "perf_model_mlir.py"))
    BW, R0, N0 = 1845e9, 60.0, 0.0
    xs, ys = [], []
    for r in D:
        cyc = {int(k): v for k, v in r["cyc"].items()}
        for f in FREQS:
            m = cyc.get(f, 0)
            if m <= 0: continue
            B = r["totB"] * r["rounds"]
            eff = BW * (r["wrun"] / (r["wrun"] + R0))
            p = max(r["c_core"], B / max(eff, 1e9) * 1e6 * f, 1.0)
            xs.append(m); ys.append(p)
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    ax.loglog(xs, ys, ".", ms=2.0, alpha=0.35, color=OURS, mew=0)
    lo, hi = min(xs + ys) * 0.7, max(xs + ys) * 1.4
    ax.plot([lo, hi], [lo, hi], "-", lw=0.8, color="black", label="exact")
    for k, st in ((2.0, "--"), (0.5, "--")):
        ax.plot([lo, hi], [lo * k, hi * k], st, lw=0.6, color="#aa3333")
    ax.text(hi * 0.42, hi * 0.95, r"$2\times$", fontsize=6, color="#aa3333")
    ax.text(hi * 0.90, hi * 0.26, r"$0.5\times$", fontsize=6, color="#aa3333")
    err = [abs(math.log(p / m)) for m, p in zip(xs, ys)]
    ax.set_xlabel("measured cycles"); ax.set_ylabel("predicted cycles")
    ax.set_title(f"95 kernels $\\times$ 9 frequencies\ntypical error {math.exp(sum(err)/len(err)):.2f}$\\times$",
                 fontsize=8)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_model.pdf"); plt.close(fig)
    print(f"  fig_model.pdf  ({len(xs)} points)")


# ---------------------------------------------------------------- fig 2
def fig_trade():
    """read the measured end-to-end results straight out of the result files"""
    rows = []
    for wl, fn in (("BERT prefill", "final_bert.txt"),
                   ("GPT-2 decode", "final_gpt2decode.txt"),
                   ("ResNet-50", "final_resnet.txt")):
        p = os.path.join(ROOT, "ours", "results", fn)
        if not os.path.exists(p): continue
        t = open(p).read()
        for tag, key in (("baseline", "baseline"), ("ours", "OURS")):
            m = re.search(rf"^{key}[^\n]*?\s+(-?[\d.]+)%\s+(-?[\d.]+)%\s+(-?[\d.]+)%",
                          t, re.M)
            if m:
                rows.append((wl, tag, float(m.group(1)), float(m.group(3))))
    if not rows:
        print("  skip fig2: no result files"); return
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    marks = {"BERT prefill": "o", "GPT-2 decode": "s", "ResNet-50": "^"}
    for wl, tag, loss, en in rows:
        ax.scatter(loss, -en, marker=marks.get(wl, "o"), s=38,
                   facecolor=(BASE if tag == "baseline" else OURS),
                   edgecolor="white", linewidth=0.6, zorder=3)
    # join the pair for each workload
    for wl in marks:
        pair = [(l, -e) for w, t, l, e in rows if w == wl]
        if len(pair) == 2:
            ax.plot([pair[0][0], pair[1][0]], [pair[0][1], pair[1][1]],
                    "-", lw=0.7, color="#bbbbbb", zorder=1)
            ax.annotate(wl, xy=pair[1], xytext=(3, -8), textcoords="offset points",
                        fontsize=6.5, color="#333333")
    h = [plt.Line2D([], [], ls="", marker="o", ms=5, color=BASE, label="baseline (2--3 profiling runs)"),
         plt.Line2D([], [], ls="", marker="o", ms=5, color=OURS, label="ours (compile time, 0 runs)")]
    ax.legend(handles=h, loc="lower right", frameon=False)
    ax.set_xlabel("performance loss (%)")
    ax.set_ylabel("AICore energy saved (%)")
    ax.set_title("higher and further left is better", fontsize=8)
    ax.set_xlim(left=0)
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_trade.pdf"); plt.close(fig)
    print(f"  fig_trade.pdf  ({len(rows)} points)")


# ---------------------------------------------------------------- fig 3
def fig_bw():
    RESP = re.compile(r"Core \[(\d+)\] : DMA active_cycles: (\d+), DMA idle_cycles: (\d+), "
                      r"DRAM BW: [\d.]+ GB/s \((\d+) responses\)")
    P = 10000
    runs = os.environ.get("SYSML_RUNS", os.path.join(os.path.dirname(ROOT), "runs"))
    peaks = []
    for f in FREQS:
        us, agg = P / f, []
        for wl in ("baseline_bert_b4s512", "baseline_resnet50_b8"):
            for log in glob.glob(f"{runs}/{wl}/sweep/f{f}/*.log"):
                cur, out = {}, []
                for m in RESP.finditer(open(log).read()):
                    c, a, i, r = (int(m.group(k)) for k in (1, 2, 3, 4))
                    if a + i != P: continue
                    if c in cur: out.append(cur); cur = {}
                    cur[c] = r
                if cur: out.append(cur)
                for pr in out:
                    g = sum(pr.values()) * 32 / (us * 1e-6) / 1e9
                    if g > 0: agg.append(g)
        peaks.append(max(agg) if agg else float("nan"))
    if all(math.isnan(x) for x in peaks):
        print("  skip fig3: no sweep logs (needs SYSML_RUNS)"); return
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    ax.plot(FREQS, peaks, "o-", ms=3.5, lw=1.2, color=OURS, label="measured peak")
    ax.axhline(1228.8, ls="--", lw=0.9, color="#aa3333", label="config nominal (1228.8)")
    ax.set_ylim(0, 2100)
    ax.set_xlabel("core frequency (MHz)"); ax.set_ylabel("peak DRAM bandwidth (GB/s)")
    ax.set_title("the ceiling does not follow the core clock", fontsize=8)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/fig_bw.pdf"); plt.close(fig)
    print(f"  fig_bw.pdf  (peak {max(peaks):.0f} GB/s)")


if __name__ == "__main__":
    print(f"writing figures to {OUT}")
    fig_model(); fig_trade(); fig_bw()
