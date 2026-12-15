"""Validate the MLIR cost-model pass against TOGSim ground truth."""

import os
_E = os.environ.get
SYSML_ROOT  = _E("SYSML_ROOT",  os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SYSML_RUNS  = _E("SYSML_RUNS",  os.path.join(SYSML_ROOT, "runs"))
PYTORCHSIM  = _E("PYTORCHSIM",  os.path.join(SYSML_ROOT, "PytorchSim"))
LLVM_SRC    = _E("LLVM_SRC",    os.path.join(SYSML_ROOT, "llvm_src"))
import glob, json, os, re, subprocess, sys, statistics as st

RUN = os.path.dirname(os.path.abspath(__file__)) + "/run_pass.sh"
PAT = {k: re.compile(rf"Core \[0\] : {k}\s+inst_count: (\d+)") for k in ("MOVIN","MOVOUT","BAR")}
CMP = re.compile(r"Core \[0\] : COMP\s+inst_count: (\d+) \(GEMM: (\d+), Vector: (\d+)\)")

def measured(d):
    logs = glob.glob(os.path.join(d, "togsim_result", "*.log"))
    if not logs: return None
    t = open(logs[0]).read(); c = CMP.search(t)
    if not c: return None
    g = lambda p: (lambda m: int(m[-1]) if m else 0)(p.findall(t))
    return dict(movin=g(PAT["MOVIN"]), movout=g(PAT["MOVOUT"]), bar=g(PAT["BAR"]),
                comp=int(c.group(1)), gemm=int(c.group(2)), vec=int(c.group(3)))

def run(mlir):
    try:
        out = subprocess.run([RUN, mlir], capture_output=True, text=True, timeout=180).stdout
        i = out.find("{")
        return json.loads(out[i:]) if i >= 0 else None
    except Exception:
        return None

def main(dirs, limit=None):
    rows, errs = [], 0
    for d in dirs[:limit] if limit else dirs:
        mls = [f for f in glob.glob(d + "/*.mlir") if "_sample" not in f]
        m = measured(d)
        if not mls or not m: continue
        j = run(mls[0])
        if j is None: errs += 1; continue
        rounds = max(1, -(-j["subgraphs"] // 32))
        rows.append((j, m, rounds, os.path.basename(d)))
    print(f"kernels: {len(rows)}   pass failures: {errs}")
    checks = [("COMP",  lambda j,r: (j["n_matmul"]+j["n_preload"])*r, lambda m: m["gemm"]),
              ("BAR",   lambda j,r: j["n_bar"]*r,                     lambda m: m["bar"]),
              ("MOVIN", lambda j,r: j["n_movin"]*r,                   lambda m: m["movin"]),
              ("MOVOUT",lambda j,r: j["n_movout"]*r,                  lambda m: m["movout"])]
    for name, pf, mf in checks:
        nz = [(pf(j,r), mf(m)) for j,m,r,_ in rows if mf(m) > 0]
        if not nz: continue
        ex = sum(1 for p,s in nz if p == s)
        e  = [100*(p-s)/s for p,s in nz]
        print(f"  {name:7s} exact {ex:4d}/{len(nz):4d}   median err {st.median(e):+7.2f}%")
    return rows

if __name__ == "__main__":
    dirs = sorted(sum((glob.glob(fSYSML_RUNS + "/{r}/dump/*") for r in sys.argv[1:-1]), []))
    main([d for d in dirs if os.path.isdir(d)], int(sys.argv[-1]) or None)
