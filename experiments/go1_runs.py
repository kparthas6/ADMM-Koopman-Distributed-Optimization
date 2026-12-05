"""The Go1 results table (README): every run of harness.RUNS once with the controller as configured (KA.CFG), its
outcome and its time per tick, on one core. meta records the versions, the CPU and a fresh fit of the Koopman
operators (its time, and whether it equals the operators the runs used, bit for bit).

    taskset -c 0 python go1_runs.py                 # -> ../results/go1_runs.json"""
import _repro
import os, json, time, argparse
import numpy as np
import harness as H
import koopman_admm as KA
from torque_sim import TorqueSim


def fit_check(legs):
    t0 = time.perf_counter(); A, B = KA._fit_operators(TorqueSim(control_dt=0.005, view=False), 9000)
    dt = time.perf_counter() - t0
    same = all(np.array_equal(A[i], legs[i].A) and np.array_equal(B[i], legs[i].B) for i in range(4))
    return dict(fit_seconds=round(dt, 1), fresh_fit_equals_operators_used=bool(same))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="any of: " + ", ".join(H.RUNS) + " (default: all)")
    ap.add_argument("--out", default=os.path.join(H.RESULTS, "go1_runs.json"))
    a = ap.parse_args()
    a.runs = a.runs or list(H.RUNS)
    legs = KA.learn_operators()
    fit = fit_check(legs)
    for name in a.runs:                                           # build every compiled program first
        H.run_one(name, legs)
    out = []
    for name in a.runs:
        r = H.run_one(name, legs); out.append(r)
        print(f"{name:13s} | {'UP  ' if r['upright'] else 'FELL'} {r['seconds']:5.2f} s | {r['speed']:.3f} m/s | tilt "
              f"{r['tilt_max']:5.2f} deg | yaw {r['yaw_deg']:+.0f} | solve {r['solve_ms_mean']:.2f} ms | controller "
              f"{r['controller_ms_mean']:.2f} ms | {r['ticks_per_s']:.0f} ticks/s", flush=True)
    json.dump(dict(meta=_repro.meta(script="go1_runs.py", cfg=KA.CFG, **fit), runs=out,
                   boot_id=open("/proc/sys/kernel/random/boot_id").read().strip()), open(a.out, "w"), indent=1)
