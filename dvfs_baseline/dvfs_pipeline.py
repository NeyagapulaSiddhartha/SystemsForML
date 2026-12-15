#!/usr/bin/env python3
"""Wang et al. ASPLOS'25 DVFS pipeline on PyTorchSim/TOGSim results (Parts B, C, D, E of the baseline plan).

Input: the JSON written by togsim_profile.py for one layer (per-launch cycles and unit ratios at every swept
core frequency). The layer is repeated --layers times to form one iteration (BERT-base: 12 identical layers).

  Part B  performance model: Func 2, Cycle(f) = a*f^2 + c (i.e. T(f) = (a f^2 + c)/f), fitted per operator from
          the two fit frequencies (paper: 1000 and 1800 MHz); validated against every other simulated frequency.
  Part C  AICore power model, Eq. 11: P = alpha f V^2 + beta f V^2 + gamma dT V + theta V, with
          dT = k * P_SoC (Eq. 15) solved by fixed-point iteration (paper: <= 4 iterations).
          alpha per operator from its unit activity; constants calibrated to the paper's BERT numbers (see --help).
  Part D  classification (Fig. 12 ratio rule, or measured slope), LFC/HFC stages, merging of stages shorter than
          the frequency-adjustment interval.
  Part E  GA: population 200, mutation 0.15, 600 iterations, score Eq. 17, baseline = all-1800 MHz,
          prior individual LFC=1600 / HFC=1800, the rest random over 1000..1800 step 100.

"Simulated" results evaluate a policy with the cycle counts TOGSim actually produced at the chosen frequencies
and the power function evaluated with the activity measured at those frequencies (ground truth of this setup).
"""
import argparse, json, math, random
from pathlib import Path

FREQS = list(range(1000, 1801, 100))


# ----------------------------------------------------------------------------- voltage (Fig. 9)
def volt(f, v_lo, v_hi, f_knee=1300, f_max=1800):
    """Fig. 9: constant below 1300 MHz, linear above. Axis range 740-820 mV; endpoints are read off the axis."""
    return v_lo if f <= f_knee else v_lo + (v_hi - v_lo) * (f - f_knee) / (f_max - f_knee)


# ----------------------------------------------------------------------------- Part B
def fit_func2(c1, f1, c2, f2):
    """Cycle(f) = a f^2 + c through two points."""
    a = (c2 - c1) / (f2 ** 2 - f1 ** 2)
    return a, c1 - a * f1 ** 2


def pred_cycles(m, f):
    return m[0] * f * f + m[1]


# ----------------------------------------------------------------------------- Part C
class PowerModel:
    def __init__(self, a):
        self.a = a
        self.V = lambda f: volt(f, a.v_lo, a.v_hi)
        f, V = 1800.0, self.V(1800)
        # load-independent AICore power (Eq. 12): split idle power at 1800 MHz into beta f V^2 and theta V
        self.beta = a.idle_w * a.idle_dyn_share / (f * V * V)
        self.theta = a.idle_w * (1 - a.idle_dyn_share) / V
        self.k = a.k_c_per_w
        self.alpha_unit = None      # set by calibrate()
        self.gamma = None

    def activity(self, r):
        a = self.a
        return a.w_sa * r["systolic"] + a.w_vu * r["vector"] + a.w_dma * r["dma"]

    def aicore_no_temp(self, act, f):
        V = self.V(f)
        return self.alpha_unit * act * f * V * V + self.beta * f * V * V + self.theta * V

    def solve(self, segments):
        """segments: list of (activity, f, duration). Returns (avg AICore W, avg SoC W, dT, iterations).
        Temperature is a slow quantity (seconds) vs operators (us), so dT is driven by the time-averaged SoC power."""
        T = sum(d for _, _, d in segments)
        dT, it = 0.0, 0
        for it in range(1, 21):
            p_aic = sum((self.aicore_no_temp(act, f) + self.gamma * dT * self.V(f)) * d for act, f, d in segments) / T
            p_soc = p_aic + self.a.p_other_w
            new = self.k * p_soc
            if abs(new - dT) < 1e-6:
                dT = new
                break
            dT = new
        return p_aic, p_soc, dT, it

    def calibrate(self, segments_1800):
        """alpha_unit and gamma so that the baseline (all ops at 1800 MHz) reproduces the paper's BERT anchors:
        AICore 56.2 W total, of which P_dT ~ 5.5 W (paper: 3-8 W), SoC = AICore + other (261.8 W total)."""
        a = self.a
        T = sum(d for _, _, d in segments_1800)
        V = self.V(1800)
        dT = self.k * (a.aicore_anchor_w + a.p_other_w)
        self.gamma = a.p_dt_w / (dT * V)
        idle = self.beta * 1800 * V * V + self.theta * V
        mean_act = sum(act * d for act, _, d in segments_1800) / T
        self.alpha_unit = (a.aicore_anchor_w - idle - a.p_dt_w) / (mean_act * 1800 * V * V)
        return dict(beta=self.beta, theta=self.theta, gamma=self.gamma, k=self.k, alpha_unit=self.alpha_unit,
                    idle_w=idle, mean_activity=mean_act, dT=dT)


# ----------------------------------------------------------------------------- Part D
def sens_from_model(m):
    t_lo, t_hi = pred_cycles(m, 1000) / 1000, pred_cycles(m, 1800) / 1800
    return (t_lo / t_hi - 1) / (1800 / 1000 - 1)


def group_of(op, classifier, slope_thresh):
    if classifier == "fig12":
        return "HFC" if op["class"] in ("core", "latency") else "LFC"   # uncore & no-pipeline -> insensitive
    return "HFC" if op["sens_model"] >= slope_thresh else "LFC"


def make_stages(ops, interval_us):
    """consecutive same-group ops -> stages; stages shorter than the interval are merged into a neighbour."""
    stages = []
    for i, op in enumerate(ops):
        if stages and stages[-1]["grp"] == op["grp"]:
            stages[-1]["ops"].append(i)
        else:
            stages.append({"grp": op["grp"], "ops": [i]})
    dur = lambda s: sum(ops[i]["t1800"] for i in s["ops"])
    while interval_us > 0 and len(stages) > 1:
        j = min(range(len(stages)), key=lambda k: dur(stages[k]))
        if dur(stages[j]) >= interval_us:
            break
        # merge into the shorter neighbour; label = group holding most baseline time
        nb = [k for k in (j - 1, j + 1) if 0 <= k < len(stages)]
        k = min(nb, key=lambda k: dur(stages[k]))
        lo, hi = sorted((j, k))
        ops_m = stages[lo]["ops"] + stages[hi]["ops"]
        t_h = sum(ops[i]["t1800"] for i in ops_m if ops[i]["grp"] == "HFC")
        grp = "HFC" if t_h >= sum(ops[i]["t1800"] for i in ops_m) / 2 else "LFC"
        stages[lo:hi + 1] = [{"grp": grp, "ops": ops_m}]
    return stages


# ----------------------------------------------------------------------------- evaluation
def evaluate(policy, stages, ops, pm, mode):
    """mode 'model': Func 2 cycles + activity averaged over the fit frequencies (paper: alpha fitted once per op).
       mode 'sim'  : TOGSim cycles and activity at the chosen frequency."""
    segs, T = [], 0.0
    for f, st in zip(policy, stages):
        for i in st["ops"]:
            op = ops[i]
            if mode == "model":
                d = pred_cycles(op["model"], f) / f
                act = op["act_model_f"][f]
            else:
                d = op["cycles"][f] / f
                act = op["act"][f]
            segs.append((act, f, d))
            T += d
    p_aic, p_soc, dT, it = pm.solve(segs)
    return T, p_aic, p_soc, dT, it


# ----------------------------------------------------------------------------- Part F (paper Sect. 7.1 / 7.4)
def op_time_act(op, f, mode):
    if mode == "model":
        return pred_cycles(op["model"], f) / f, op["act_model_f"][f]
    return op["cycles"][f] / f, op["act"][f]


def change_points(policy, stages, ops, mode):
    """Intended timeline (no delay), steady state of repeated iterations: start times of every op and the times
    at which the frequency changes, including the wrap-around change last stage -> first stage."""
    starts, t, chg = [], 0.0, []
    for k, (f, st) in enumerate(zip(policy, stages)):
        if policy[k - 1] != f:          # k = 0 compares with the last stage of the previous iteration
            chg.append(t)
        for i in st["ops"]:
            starts.append(t)
            t += op_time_act(ops[i], f, mode)[0]
    return starts, chg, t


def setfreq_feasibility(policy, stages, ops, latency_us, mode="sim"):
    """Paper Fig. 14: SetFreq for the change at time t_k is triggered at the start of the last operator before
    t_k - latency, on one dedicated SetFreq stream. Realizable iff such an operator start exists after the previous
    change t_{k-1} completed, i.e. some op start lies in [t_{k-1}, t_k - latency] (cyclic over iterations)."""
    starts, chg, T = change_points(policy, stages, ops, mode)
    if not chg:
        return dict(n_changes=0, latency_us=latency_us, infeasible=0, min_gap_us=None, max_early_us=None)
    ext = [s - T for s in starts] + starts                  # previous iteration too, for the wrap-around
    gaps, early, bad = [], [], 0
    for k, tk in enumerate(chg):
        prev = chg[k - 1] if k > 0 else chg[-1] - T          # previous change (previous iteration for k = 0)
        lo, hi = prev, tk - latency_us
        cand = [s for s in ext if lo - 1e-9 <= s <= hi + 1e-9]
        gaps.append(tk - prev)
        if cand:
            early.append(hi - max(cand))     # trigger fires this much earlier than strictly needed (op granularity)
        else:
            bad += 1
    return dict(n_changes=len(chg), latency_us=latency_us, infeasible=bad, min_gap_us=min(gaps),
                max_early_us=max(early) if early else None)


def evaluate_delayed(policy, stages, ops, pm, mode, delay_us):
    """Paper Sect. 7.4 '14 ms delay' experiment: the same policy, but each frequency change takes effect delay_us
    after the point where it should (the start of its stage), so the head of a stage runs at the previous
    frequency. Event-driven over two iterations (steady state); the second iteration is measured.
    Operators straddling an effective-change time are split in proportion to completed work."""
    seq = [(ops[i], f) for _ in range(2) for f, st in zip(policy, stages) for i in st["ops"]]
    stage_first = []                                         # (op index in seq, target f) where a stage starts
    n = 0
    for _ in range(2):
        for f, st in zip(policy, stages):
            stage_first.append((n, f)); n += len(st["ops"])
    first_of = {j: f for j, f in stage_first}
    cur, t, pending, segs, T2 = policy[-1], 0.0, [], [], 0.0
    half = len(seq) // 2
    for j, (op, _) in enumerate(seq):
        if j in first_of and first_of[j] != (pending[-1][1] if pending else cur):
            pending.append((t + delay_us, first_of[j]))      # SetFreq issued for this stage, effective delay_us later
        work = 1.0                                           # remaining fraction of this op
        while work > 1e-12:
            while pending and pending[0][0] <= t + 1e-12:
                cur = pending.pop(0)[1]
            d_full, act = op_time_act(op, cur, mode)
            d_rest = work * d_full
            if pending and pending[0][0] < t + d_rest:
                dt = pending[0][0] - t
                done = dt / d_full
                if j >= half:
                    segs.append((act, cur, dt)); T2 += dt
                t += dt; work -= done
            else:
                if j >= half:
                    segs.append((act, cur, d_rest)); T2 += d_rest
                t += d_rest; work = 0.0
    p_aic, p_soc, dT, it = pm.solve(segs)
    return T2, p_aic, p_soc, dT, it


# ----------------------------------------------------------------------------- Part E
def model_tables(stages, ops, pm):
    """per stage, per frequency: duration D and temperature-free AICore energy E (model mode)."""
    tab = []
    for st in stages:
        row = {}
        for f in FREQS:
            V = pm.V(f)
            D = E = 0.0
            for i in st["ops"]:
                d = pred_cycles(ops[i]["model"], f) / f
                D += d
                E += pm.aicore_no_temp(ops[i]["act_model_f"][f], f) * d
            row[f] = (D, E, V * D)
        tab.append(row)
    return tab


def fast_eval(ind, tab, pm):
    """same as evaluate(..., 'model') but O(stages); dT fixed point solved in closed form (linear in dT)."""
    T = E = VD = 0.0
    for f, row in zip(ind, tab):
        d, e, vd = row[f]
        T += d; E += e; VD += vd
    # P_aic = (E + gamma dT VD)/T ; dT = k (P_aic + P_other)  ->  dT = k (E/T + P_other) / (1 - k gamma VD/T)
    dT = pm.k * (E / T + pm.a.p_other_w) / (1 - pm.k * pm.gamma * VD / T)
    return T, (E + pm.gamma * dT * VD) / T


def run_ga(stages, ops, pm, a, rng):
    n = len(stages)
    base = [1800] * n
    tab = model_tables(stages, ops, pm)
    T0, P0 = fast_eval(base, tab, pm)
    per_base = 1.0 / T0
    per_lb = per_base * (1 - a.loss_target)
    cache = {}

    def score(ind):
        key = tuple(ind)
        if key not in cache:
            T, P = fast_eval(ind, tab, pm)
            per = 1.0 / T
            cache[key] = ((2 if per >= per_lb else 1) * per * per / P, T, P)
        return cache[key]

    prior = [1600 if s["grp"] == "LFC" else 1800 for s in stages]
    pop = [base, prior] + [[rng.choice(FREQS) for _ in range(n)] for _ in range(a.pop - 2)]
    best, best_s, hist = None, -1, []
    for it in range(a.iters):
        scored = [(score(ind)[0], ind) for ind in pop]
        scored.sort(key=lambda x: -x[0])
        if scored[0][0] > best_s:
            best_s, best = scored[0][0], list(scored[0][1])
        hist.append(best_s)
        # score-proportional selection, elitism of the best individual
        tot = sum(s for s, _ in scored)
        def pick():
            r, acc = rng.random() * tot, 0.0
            for s, ind in scored:
                acc += s
                if acc >= r:
                    return ind
            return scored[-1][1]
        nxt = [list(best)]
        while len(nxt) < a.pop:
            p1, p2 = list(pick()), list(pick())
            if n > 1 and rng.random() < a.crossover:          # swap the last k genes
                k = rng.randint(1, n - 1)
                p1[n - k:], p2[n - k:] = p2[n - k:], p1[n - k:]
            for c in (p1, p2):
                if rng.random() < a.mutation:                   # change one random gene to a random frequency
                    c[rng.randrange(n)] = rng.choice(FREQS)
                nxt.append(c)
        pop = nxt[:a.pop]
    return best, hist, (T0, P0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="JSON from togsim_profile.py (sweep must include 1000..1800)")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--classifier", choices=["fig12", "slope"], default="fig12")
    ap.add_argument("--slope-thresh", type=float, default=0.5)
    ap.add_argument("--interval-us", type=float, default=0.0, help="frequency-adjustment interval (0 = per operator)")
    ap.add_argument("--loss-target", type=float, default=0.02)
    ap.add_argument("--pop", type=int, default=200)
    ap.add_argument("--mutation", type=float, default=0.15)
    ap.add_argument("--crossover", type=float, default=0.8, help="not given in the paper (assumption)")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    # power-model constants (paper anchors + labelled assumptions)
    ap.add_argument("--v-lo", type=float, default=0.74, help="V below 1300 MHz (Fig. 9 axis min)")
    ap.add_argument("--v-hi", type=float, default=0.82, help="V at 1800 MHz (Fig. 9 axis max)")
    ap.add_argument("--aicore-anchor-w", type=float, default=56.2, help="paper Table 3: BERT AICore W at 1800")
    ap.add_argument("--p-other-w", type=float, default=205.6, help="paper Table 3: BERT SoC 261.8 W - AICore 56.2 W")
    ap.add_argument("--p-dt-w", type=float, default=5.5, help="paper Sect. 7.3: P_dT 3-8 W (midpoint)")
    ap.add_argument("--k-c-per-w", type=float, default=0.175, help="Fig. 10 axis slope (35 C / 200 W), assumption")
    ap.add_argument("--idle-w", type=float, default=20.0, help="AICore idle power at 1800 MHz (assumption)")
    ap.add_argument("--idle-dyn-share", type=float, default=0.5, help="share of idle power that is beta f V^2 (assumption)")
    ap.add_argument("--w-sa", type=float, default=1.0)
    ap.add_argument("--w-vu", type=float, default=0.5)
    ap.add_argument("--w-dma", type=float, default=0.25)
    ap.add_argument("--alpha-mode", choices=["mean", "interp"], default="interp",
                    help="alpha per op: one value (mean of 1000/1800) or linear in f between them")
    ap.add_argument("--setfreq-latency-us", type=float, default=0.0,
                    help="SetFreq latency hidden by early trigger (paper Sect. 7.1: 1 ms; scale to the iteration) "
                         "-> feasibility check only, no time cost")
    ap.add_argument("--setfreq-delay-us", type=float, default=0.0,
                    help="extra delay before a frequency change takes effect (paper Sect. 7.4: 14 ms, V100-like); "
                         "the same GA policy is re-evaluated with it")
    ap.add_argument("--json-out")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    layer = json.load(open(a.profile))
    pm = PowerModel(a)
    # ---- build the iteration: layer repeated; per-op data keyed by int frequency
    ops = []
    for L in range(a.layers):
        for r in layer:
            cyc = {int(f): v for f, v in r["cycles"].items()}
            rbf = {int(f): v for f, v in r["ratios_by_f"].items()}
            op = {"label": f"L{L}.{r['label']}", "class": r["class"], "cycles": cyc,
                  "act": {f: pm.activity(rbf[f]) for f in FREQS},
                  "act_fit": (pm.activity(rbf[1000]), pm.activity(rbf[1800])),
                  "model": fit_func2(cyc[1000], 1000, cyc[1800], 1800),
                  "t1800": cyc[1800] / 1800}
            lo, hi = op["act_fit"]
            if a.alpha_mode == "mean":      # one alpha per operator (averaged over the two fit frequencies)
                op["act_model_f"] = {f: (lo + hi) / 2 for f in FREQS}
            else:                           # two-point: alpha linear in f between 1000 and 1800 MHz
                op["act_model_f"] = {f: lo + (hi - lo) * (f - 1000) / 800 for f in FREQS}
            op["sens_model"] = sens_from_model(op["model"])
            op["sens_sim"] = ((cyc[1000] / 1000) / (cyc[1800] / 1800) - 1) / 0.8
            op["grp"] = group_of(op, a.classifier, a.slope_thresh)
            ops.append(op)

    # ---- Part B validation (one layer is enough; layers are identical)
    errs = []
    for r in ops[:len(layer)]:
        for f in FREQS:
            if f in (1000, 1800):
                continue
            p, s = pred_cycles(r["model"], f) / f, r["cycles"][f] / f
            errs.append(abs(p - s) / s)
    perf = dict(n=len(errs), mean_err=sum(errs) / len(errs), max_err=max(errs),
                within5=sum(e <= 0.05 for e in errs) / len(errs))

    # ---- Part C calibration on the all-1800 baseline (simulated activity)
    calib = pm.calibrate([(op["act"][1800], 1800, op["t1800"]) for op in ops])

    # ---- Part C validation (paper Table 2 analogue): per-op AICore power, model vs simulated activity,
    #      at the frequencies not used for fitting; temperature term evaluated at the baseline dT.
    dT0 = calib["dT"]
    perr = []
    for op in ops[:len(layer)]:
        for f in FREQS:
            if f in (1000, 1800):
                continue
            V = pm.V(f)
            pmod = pm.aicore_no_temp(op["act_model_f"][f], f) + pm.gamma * dT0 * V
            psim = pm.aicore_no_temp(op["act"][f], f) + pm.gamma * dT0 * V
            perr.append(abs(pmod - psim) / psim)
    power_err = dict(n=len(perr), mean_err=sum(perr) / len(perr), max_err=max(perr),
                     within5=sum(e <= 0.05 for e in perr) / len(perr))

    # ---- Part D
    stages = make_stages(ops, a.interval_us)
    t_iter = sum(op["t1800"] for op in ops)
    lfc_t = sum(op["t1800"] for op in ops if op["grp"] == "LFC")

    # ---- Part E
    best, hist, (T0m, P0m) = run_ga(stages, ops, pm, a, rng)
    base = [1800] * len(stages)
    # consistency check: closed-form GA evaluator == iterative solver
    Tf, Pf = fast_eval(best, model_tables(stages, ops, pm), pm)
    Ts, Ps, *_ = evaluate(best, stages, ops, pm, "model")
    assert abs(Tf - Ts) / Ts < 1e-9 and abs(Pf - Ps) / Ps < 1e-6, (Tf, Ts, Pf, Ps)
    res = {}
    for mode in ("model", "sim"):
        Tb, Pb, Sb, dTb, _ = evaluate(base, stages, ops, pm, mode)
        Tp, Pp, Sp, dTp, it = evaluate(best, stages, ops, pm, mode)
        res[mode] = dict(T_base_us=Tb, T_us=Tp, loss=Tp / Tb - 1, aicore_base_w=Pb, aicore_w=Pp,
                         aicore_red=1 - Pp / Pb, soc_base_w=Sb, soc_w=Sp, soc_red=1 - Sp / Sb,
                         energy_red=1 - (Pp * Tp) / (Pb * Tb), dT_base=dTb, dT=dTp, solver_iters=it)
    changes = sum(1 for i in range(1, len(best)) if best[i] != best[i - 1])
    # ---- Part F: SetFreq timing (paper Sect. 7.1 early trigger, Sect. 7.4 delayed SetFreq)
    feas = setfreq_feasibility(best, stages, ops, a.setfreq_latency_us, "sim")
    # zero delay must reproduce the plain evaluation exactly
    for mode in ("model", "sim"):
        T0d, P0d, *_ = evaluate_delayed(best, stages, ops, pm, mode, 0.0)
        assert abs(T0d - res[mode]["T_us"]) / res[mode]["T_us"] < 1e-9 and abs(P0d - res[mode]["aicore_w"]) < 1e-6
    delayed = {}
    if a.setfreq_delay_us > 0:
        for mode in ("model", "sim"):
            Tb, Pb, Sb = res[mode]["T_base_us"], res[mode]["aicore_base_w"], res[mode]["soc_base_w"]
            Tp, Pp, Sp, dTp, it = evaluate_delayed(best, stages, ops, pm, mode, a.setfreq_delay_us)
            delayed[mode] = dict(T_us=Tp, loss=Tp / Tb - 1, aicore_w=Pp, aicore_red=1 - Pp / Pb, soc_w=Sp,
                                 soc_red=1 - Sp / Sb, energy_red=1 - (Pp * Tp) / (Pb * Tb), dT=dTp)
    out = dict(args=vars(a), perf_model=perf, power_model=power_err, power_calib=calib, iteration_us=t_iter,
               lfc_share=lfc_t / t_iter, n_stages=len(stages), setfreq_changes=changes,
               setfreq_feasibility=feas, result_delayed=delayed,
               policy=[dict(grp=s["grp"], f=f, n_ops=len(s["ops"]),
                            dur_us=sum(ops[i]["t1800"] for i in s["ops"])) for s, f in zip(stages, best)],
               result=res, ga_best_score_first_last=(hist[0], hist[-1]))
    if not a.quiet:
        print(f"iteration ({a.layers} layers) @1800: {t_iter:.1f} us; classifier={a.classifier}; "
              f"LFC share {100*lfc_t/t_iter:.1f}%; interval {a.interval_us} us -> {len(stages)} stages")
        print(f"Func 2 (fit 1000/1800) on {perf['n']} points: mean err {100*perf['mean_err']:.2f}%, "
              f"max {100*perf['max_err']:.2f}%, within 5%: {100*perf['within5']:.1f}%")
        print("power calib:", {k: round(v, 6) for k, v in calib.items()})
        print(f"power model ({a.alpha_mode}) vs simulated activity on {power_err['n']} points: mean err "
              f"{100*power_err['mean_err']:.2f}%, max {100*power_err['max_err']:.2f}%, within 5%: {100*power_err['within5']:.1f}%")
        for mode in ("model", "sim"):
            r = res[mode]
            print(f"[{mode:5}] perf loss {100*r['loss']:5.2f}%  AICore {r['aicore_base_w']:.1f}->{r['aicore_w']:.1f} W "
                  f"(-{100*r['aicore_red']:.2f}%)  SoC {r['soc_base_w']:.1f}->{r['soc_w']:.1f} W (-{100*r['soc_red']:.2f}%)  "
                  f"AICore energy -{100*r['energy_red']:.2f}%  dT {r['dT_base']:.1f}->{r['dT']:.1f} C ({r['solver_iters']} it)")
        from collections import Counter
        print("stage frequencies (MHz, LFC/HFC):", dict(Counter((s['grp'], f) for s, f in zip(stages, best))),
              f"| frequency changes: {changes}")
        print(f"SetFreq early trigger @ latency {a.setfreq_latency_us} us: {feas['n_changes']} changes/iteration "
              f"(incl. wrap-around), infeasible {feas['infeasible']}, min gap between changes {feas['min_gap_us']} us")
        for mode, r in delayed.items():
            print(f"[{mode:5}] SetFreq delayed {a.setfreq_delay_us} us: perf loss {100*r['loss']:5.2f}%  "
                  f"AICore -{100*r['aicore_red']:.2f}%  SoC -{100*r['soc_red']:.2f}%")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
