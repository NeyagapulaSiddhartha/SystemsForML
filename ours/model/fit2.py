"""Refit on TOTAL CYCLES across ALL 95 kernels and all 9 frequencies.

Previous attempt fitted |log(b_pred/b)| on the 45 memory-dominated kernels only; applied to
the whole set it over-predicted memory time on the core-dominated half, flipped them to
"memory-bound", and the GA dropped their clocks -> 7-9% perf loss.  T = max(c_core, b_mem*f)
is what the decision consumes, so that is what must be fitted.
"""
import json, math, os, statistics as st
D = json.load(open(os.path.dirname(os.path.abspath(__file__))+"/dataset2.json"))
for _r in D: _r["cyc"] = {int(k): v for k, v in _r["cyc"].items()}
FREQS = list(range(1000, 1900, 100))

def T(r, f, BW, R0, N0, byts):
    B = r[byts]*r["rounds"]
    eff = BW*(r["wrun"]/(r["wrun"]+R0) if R0 else 1.0)*(min(1.0, r["ncore"]/N0) if N0 else 1.0)
    return max(r["c_core"], B/max(eff,1e9)*1e6*f, 1.0)

def score(BW, R0, N0, byts="totB"):
    e = []
    for r in D:
        for f in FREQS:
            m = r["cyc"][f]
            if m > 0: e.append(abs(math.log(T(r,f,BW,R0,N0,byts)/m)))
    return st.mean(e)

print(f"objective: mean |log(T_pred/T_meas)| over {len(D)} kernels x 9 frequencies\n")
print(f"  CURRENT  (BW 2600, R0 25, N0 off, +size term)  ", end="")
# reproduce the shipped-before formula exactly, incl. its size term
def Told(r, f):
    B = r["totB"]*r["rounds"]; w = r["wrun"]
    eff = 2600e9*(w/(w+25.0))*(r["totB"]/(r["totB"]+5e5))
    return max(r["c_core"], B/max(eff,1e9)*1e6*f, 1.0)
e = [abs(math.log(Told(r,f)/r["cyc"][f])) for r in D for f in FREQS if r["cyc"][f] > 0]
print(f"mean|log| {st.mean(e):.4f}  ({math.exp(st.mean(e)):.3f}x)")
print(f"  LAST FIT (BW 1845, R0 50, N0 32)              ", end="")
s = score(1845e9, 50, 32); print(f"mean|log| {s:.4f}  ({math.exp(s):.3f}x)")

best = None
for BW in (1845e9,):
    for R0 in [0,2,5,10,15,25,40,60,100]:
        for N0 in [0,2,4,8,12,16,24,32,48]:
            for byts in ("totB","capB"):
                s = score(BW,R0,N0,byts)
                if best is None or s < best[0]: best = (s,BW,R0,N0,byts)
s,BW,R0,N0,byts = best
print(f"\n  BEST with BWMAX pinned at the measured 1845: R0={R0} N0={N0} bytes={byts}")
print(f"           mean|log| {s:.4f}  ({math.exp(s):.3f}x)")
# let BWMAX float, as a check on whether 1845 is really the right scale here
bf = None
for _BW in [1.0e12,1.3e12,1.6e12,1845e9,2.1e12,2.4e12,2.6e12,3.0e12,3.6e12]:
    for _R0 in [0,5,10,25,50,100]:
        for _N0 in [0,4,8,16,32]:
            for _bt in ("totB","capB"):
                sc = score(_BW,_R0,_N0,_bt)
                if bf is None or sc < bf[0]: bf = (sc,_BW,_R0,_N0,_bt)
print(f"  BEST with BWMAX free:  BW={bf[1]/1e9:.0f} GB/s R0={bf[2]} N0={bf[3]} bytes={bf[4]}"
      f"  mean|log| {bf[0]:.4f}  ({math.exp(bf[0]):.3f}x)")
print("\n  ablation at the pinned-1845 optimum:")
for nm,(r0,n0,bt) in (("full",(R0,N0,byts)),("no contiguity",(0,N0,byts)),
                      ("no ncore",(R0,0,byts)),("neither",(0,0,byts)),
                      ("other byte model",(R0,N0,"capB" if byts=="totB" else "totB"))):
    sc = score(1845e9,r0,n0,bt); print(f"    {nm:18s} {sc:.4f}  ({math.exp(sc):.3f}x)")
json.dump(dict(BW=BW,R0=R0,N0=N0,byts=byts), open(
    os.path.dirname(os.path.abspath(__file__))+"/fit2.json","w"), indent=1)
