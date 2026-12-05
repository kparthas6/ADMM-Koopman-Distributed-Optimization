"""Speed and push limits on the Go1 (harness.limit_run): forward speed stepped from standstill and ramped over 2 s
(harness.SPEEDS), and a sideways push for 0.15 s at t = 3 s while walking at 0.3 m/s (harness.PUSHES), at trot
half-periods 0.10 s (run()'s default) and 0.25 s (the Go2 benchmarks'). Two variants: the controller, and the same
with the original controller's swing feet and gait timing (harness.ORIGINAL_FEET: touchdown at the home pose's
height, horizontal progress linear to touchdown, fixed gait timing). Each margin is the most severe level at which the
robot, and at every milder level, stays upright. Runs are not timed, so they go side by side (harness.side_by_side).

    python limits.py [--workers 4]               # -> ../results/limits.json"""
import _repro
import os, json, argparse
import harness as H
import koopman_admm as KA

VARIANTS = {"controller": {}, "original swing feet and gait timing": H.ORIGINAL_FEET}


def one(job):
    name, (kind, value, T) = job
    return dict(H.limit_run(kind, value, T, KA.learn_operators(), VARIANTS[name]), variant=name)


def margins(rows, names):
    return {name: {f"{kind} T{T}": H.margin([r for r in rows if r["variant"] == name and r["kind"] == kind
                                             and r["gait_T"] == T]) for T in H.LIMIT_GAITS for kind in ("step", "ramp", "push")}
            for name in names}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(H.RESULTS, "limits.json")); a = ap.parse_args()
    KA.learn_operators()                                             # fit once (cached) before the workers start
    rows = H.side_by_side(one, [(name, j) for name in VARIANTS for j in H.limit_jobs()], a.workers)
    m = margins(rows, VARIANTS)
    json.dump(dict(meta=_repro.meta(script="limits.py"), runs=rows, margins=m), open(a.out, "w"), indent=1)
    for name, mm in m.items():
        print(f"{name:38s}", "  ".join(f"{k}: {v}" for k, v in mm.items()), flush=True)
