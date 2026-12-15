#!/usr/bin/env python3
"""Sensitivity of the DVFS result to the power-model assumptions (one-at-a-time around the defaults).

Each variant re-runs dvfs_pipeline.py (re-calibration to the paper anchors + GA) with one assumption changed and
reports the simulated (TOGSim) perf loss / AICore / SoC reduction. GA seeds are also varied at the defaults so
that assumption effects can be told apart from GA noise.

usage: sweep_power.py --profile P.json --out-dir DIR [--layers 12] [--interval-us 148] [--loss-target 0.02]
"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (group, label, extra args); defaults: idle 20 W, dyn share 0.5, w = 1/0.5/0.25, V 0.74-0.82, P_dT 5.5 W, k 0.175
VARIANTS = [
    ("default", "defaults", []),
    ("idle_w", "idle 10 W", ["--idle-w", "10"]),
    ("idle_w", "idle 30 W", ["--idle-w", "30"]),
    ("idle_dyn_share", "idle dyn share 0.25", ["--idle-dyn-share", "0.25"]),
    ("idle_dyn_share", "idle dyn share 0.75", ["--idle-dyn-share", "0.75"]),
    ("unit_weights", "w SA/VU/DMA 1/1/1", ["--w-vu", "1", "--w-dma", "1"]),
    ("unit_weights", "w SA/VU/DMA 1/0.5/0.5", ["--w-dma", "0.5"]),
    ("unit_weights", "w SA/VU/DMA 1/0.25/0.1", ["--w-vu", "0.25", "--w-dma", "0.1"]),
    ("voltage", "V 0.70-0.82", ["--v-lo", "0.70"]),
    ("voltage", "V 0.76-0.80", ["--v-lo", "0.76", "--v-hi", "0.80"]),
    ("p_dt", "P_dT 3 W", ["--p-dt-w", "3"]),
    ("p_dt", "P_dT 8 W", ["--p-dt-w", "8"]),
    ("k", "k 0.10 C/W", ["--k-c-per-w", "0.10"]),
    ("k", "k 0.25 C/W", ["--k-c-per-w", "0.25"]),
    ("ga_seed", "GA seed 1", ["--seed", "1"]),
    ("ga_seed", "GA seed 2", ["--seed", "2"]),
    ("ga_seed", "GA seed 3", ["--seed", "3"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="12")
    ap.add_argument("--interval-us", default="148")
    ap.add_argument("--loss-target", default="0.02")
    ap.add_argument("--classifier", default="slope")
    ap.add_argument("--anchors", nargs=2, metavar=("AICORE_W", "OTHER_W"),
                    help="paper baseline anchors for this workload (default: dvfs_pipeline's BERT anchors)")
    a = ap.parse_args()
    anchors = ["--aicore-anchor-w", a.anchors[0], "--p-other-w", a.anchors[1]] if a.anchors else []
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for alpha in ("interp", "mean"):
        for grp, label, extra in VARIANTS:
            js = out / f"{alpha}_{label.replace(' ', '_').replace('/', '-')}.json"
            cmd = [sys.executable, str(HERE / "dvfs_pipeline.py"), "--profile", a.profile, "--layers", a.layers,
                   "--classifier", a.classifier, "--interval-us", a.interval_us, "--loss-target", a.loss_target,
                   "--alpha-mode", alpha, "--quiet", "--json-out", str(js)] + anchors + extra
            subprocess.run(cmd, check=True)
            d = json.loads(js.read_text())
            s, m = d["result"]["sim"], d["result"]["model"]
            rows.append(dict(alpha=alpha, group=grp, label=label, power_err=d["power_model"]["mean_err"],
                             loss=s["loss"], aicore_red=s["aicore_red"], soc_red=s["soc_red"],
                             energy_red=s["energy_red"], model_loss=m["loss"], model_aicore_red=m["aicore_red"],
                             changes=d["setfreq_changes"]))
    (out / "summary.json").write_text(json.dumps(rows, indent=1))

    print(f"{'alpha':<7}{'variant':<24}{'pwr err':>8}{'loss':>8}{'AICore':>9}{'SoC':>8}{'energy':>8}"
          f"{'| model loss':>13}{'AICore':>9}{'chg':>5}")
    for r in rows:
        print(f"{r['alpha']:<7}{r['label']:<24}{100*r['power_err']:>7.2f}%{100*r['loss']:>7.2f}%"
              f"{-100*r['aicore_red']:>8.2f}%{-100*r['soc_red']:>7.2f}%{-100*r['energy_red']:>7.2f}%"
              f"{100*r['model_loss']:>12.2f}%{-100*r['model_aicore_red']:>8.2f}%{r['changes']:>5}")
    for alpha in ("interp", "mean"):
        rr = [r for r in rows if r["alpha"] == alpha]
        ai = [r["aicore_red"] for r in rr]
        so = [r["soc_red"] for r in rr]
        lo = [r["loss"] for r in rr]
        print(f"\n{alpha}: simulated AICore -{100*min(ai):.2f}% .. -{100*max(ai):.2f}%, "
              f"SoC -{100*min(so):.2f}% .. -{100*max(so):.2f}%, loss {100*min(lo):.2f}% .. {100*max(lo):.2f}%")
        seeds = [r["aicore_red"] for r in rr if r["group"] in ("default", "ga_seed")]
        print(f"  GA-seed spread at defaults: AICore -{100*min(seeds):.2f}% .. -{100*max(seeds):.2f}%")


if __name__ == "__main__":
    main()
