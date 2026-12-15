"""Build a DVFS profile using ONLY the MLIR cost-model pass (no regex, no TOG reader).

The pass runs once per kernel inside the real mlir-opt pipeline; the model is then
evaluated at each frequency.  Identity fields (label/trace/idx) come from the measured
profile; every number the DVFS pipeline consumes is computed here.
"""
import glob, json, os, re, sys
import ir_extract as ie, perf_model_mlir as pmm

FREQS = [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800]


def build(run_dir, measured_profile, out_path):
    meas = json.load(open(measured_profile))
    mach = {f: ie.Machine(f"{run_dir}/sweep/asc_f{f}.yml") for f in FREQS}
    out, miss, cache = [], 0, {}
    for r in meas:
        tr = f"{run_dir}/log/{r['trace']}"
        if not os.path.exists(tr): miss += 1; continue
        m = re.search(r"dump/([a-z0-9]+)", open(tr).read())
        if not m: miss += 1; continue
        kd = f"{run_dir}/dump/{m.group(1)}"
        mls = [x for x in glob.glob(kd + "/*.mlir") if "_sample" not in x]
        if not mls: miss += 1; continue
        key = m.group(1)
        if key not in cache:
            try: cache[key] = pmm.characterize(mls[0], mach[1800])
            except Exception as e: miss += 1; cache[key] = None
        j = cache[key]
        if j is None: continue
        cyc, rbf = {}, {}
        for f in FREQS:
            p = pmm.model(j, mach[f])
            cyc[str(f)] = int(round(p["T"])); rbf[str(f)] = p["ratios"]
        out.append({"idx": r["idx"], "label": r["label"], "kernel": r.get("kernel", ""),
                    "origins": r.get("origins", []), "trace": r["trace"],
                    "ratios": rbf["1800"], "class": "no-pipeline", "ratios_by_f": rbf,
                    "cycles": cyc,
                    "active_cores": {str(f): min(j["subgraphs"], 32) for f in FREQS},
                    "time_us": {str(f): cyc[str(f)]/f for f in FREQS},
                    "slowdown_at_min": (cyc["1000"]/1000)/(cyc["1800"]/1800),
                    "sensitivity": ((cyc["1000"]/1000)/(cyc["1800"]/1800)-1)/0.8,
                    "core_imbalance": 0.0, "dram_bw_gbs": {}})
    json.dump(out, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}: {len(out)} entries ({miss} skipped), {len(cache)} pass invocations")
    return out


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
