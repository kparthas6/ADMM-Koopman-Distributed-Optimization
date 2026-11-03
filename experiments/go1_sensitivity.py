"""How much the Go1 results table moves under a floating-point-sized change: every go1_results.py run again
with the Koopman operators multiplied elementwise by (1 + 1e-9 n), n standard normal (seed 0), the size of
the difference between two fits of the same data with different BLAS thread counts. Compares against
results/go1_results.json.

    python go1_sensitivity.py                    # -> ../results/go1_sensitivity.json"""
import _repro  # noqa: F401  (single-threaded BLAS before numpy loads)
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import koopman_admm as KA, leg_kinematics as kin
import go1_results as R

KEYS = ("speed", "tilt_max", "yaw_deg")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rel", type=float, default=1e-9)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "go1_sensitivity.json"))
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    legs = [KA.KoopmanLeg(l.A*(1 + a.rel*rng.standard_normal(l.A.shape)), l.B*(1 + a.rel*rng.standard_normal(l.B.shape)),
                          kin.HIP_OFFSETS[i], kin.THIGH_Y[i]) for i, l in enumerate(KA.learn_operators())]
    base = {(r["run"], r["body"]): r for r in json.load(open(os.path.join(ROOT, "results", "go1_results.json")))["runs"]}
    out = []
    for name, (_, _, bodies) in R.RUNS.items():
        for body in bodies:
            r = R.run_one(name, body, legs); b = base[(name, body)]
            d = dict(run=name, body=body, upright=r["upright"], upright_base=b["upright"],
                     **{k: r[k] for k in KEYS}, **{k + "_base": b[k] for k in KEYS})
            out.append(d)
            print(name, body, {k: (round(d[k], 4), round(d[k + "_base"], 4)) for k in KEYS}, flush=True)
    diff = {k: max(abs(d[k] - d[k + "_base"]) for d in out) for k in KEYS}
    flips = [f"{d['run']} {d['body']}" for d in out if d["upright"] != d["upright_base"]]
    json.dump(dict(meta=_repro.meta(script="go1_sensitivity.py", rel=a.rel), max_abs_difference=diff, upright_flips=flips, runs=out),
              open(a.out, "w"), indent=1)
    print("max |difference|:", diff, "| upright flips:", flips)
