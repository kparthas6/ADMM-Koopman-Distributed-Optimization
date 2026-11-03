"""Rough ground for the Go1 (controller/koopman_admm.py): random layouts of 16 flat boxes (bumps 1, 2 or 3 cm
high, 6 to 14 cm across) on 0.25 < x < 1.75 m, |y| < 0.25 m, which the controller does not know about;
trot 0.2 m/s (half-period 0.10 s) for 10 s with the horizon body (dhmpc) and the instantaneous one (dist),
each with and without contact gating. A run is held if the trunk stays above 12 cm and the tilt below 45
degrees for the 10 s; bump_ticks is the fraction of control ticks with a foot on a bump.

    python go1_rough.py                          # 5 layouts x {1, 2, 3} cm x 4 variants -> ../results/go1_rough.json
    python go1_rough.py --heights 0.01 --variants dist+gate"""
import _repro  # noqa: F401  (single-threaded BLAS before numpy loads)
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import koopman_admm as KA
from torque_sim import TorqueSim
from go1_results import rpy_of

VARIANTS = {"dhmpc": dict(body="dhmpc"), "dhmpc+gate": dict(body="dhmpc", contact_gate=True),
            "dist": dict(body="dist"), "dist+gate": dict(body="dist", contact_gate=True)}


def layout(seed, h, n=16):
    """n boxes (x, y, hx, hy, h) on 0.25 < x < 1.75, |y| < 0.25, random sizes; seeded."""
    r = np.random.default_rng(seed)
    return [(float(r.uniform(0.25, 1.75)), float(r.uniform(-0.25, 0.25)), float(r.uniform(0.03, 0.07)),
             float(r.uniform(0.03, 0.07)), h) for _ in range(n)]


def run_case(seed, h, variant, legs, vx=0.2, seconds=10.0):
    sim = TorqueSim(control_dt=0.005, terrain=layout(seed, h))
    bumps, feet = sim.ground_gids - {sim.floor_gid}, set(sim.foot_gids)
    on, n, step = [0], [0], sim.step
    def counted(tau):
        out = step(tau); n[0] += 1
        on[0] += any((c.geom1 in bumps and c.geom2 in feet) or (c.geom2 in bumps and c.geom1 in feet)
                     for c in sim.d.contact[:sim.d.ncon])
        return out
    sim.step = counted
    L, up = KA.run(sim, legs, "trot", seconds=seconds, vx=vx, verbose=False, **VARIANTS[variant])
    q = np.asarray(L["qpos"]); r = rpy_of(q); tilt = float(np.degrees(np.abs(r[:, :2]).max()))
    return dict(layout=seed, height=h, variant=variant, upright=bool(up and tilt < 45.0), seconds=len(q)*0.005,
                tilt_max=tilt, walked=float(q[-1, 0] - q[0, 0]), bump_ticks=on[0]/max(1, n[0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--heights", nargs="*", type=float, default=[0.01, 0.02, 0.03])
    ap.add_argument("--layouts", type=int, default=5)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "go1_rough.json"))
    a = ap.parse_args()
    legs = KA.learn_operators()
    out = []
    for h in a.heights:
        for v in a.variants:
            for seed in range(a.layouts):
                r = run_case(seed, h, v, legs); out.append(r)
                print(f"{100*h:.0f} cm layout {seed} {v:10s} | {'UP  ' if r['upright'] else 'FELL'} {r['seconds']:5.2f} s | "
                      f"tilt max {r['tilt_max']:5.2f} deg | walked {r['walked']:+.2f} m", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=_repro.meta(script="go1_rough.py", args=vars(a)), runs=out), open(a.out, "w"), indent=1)
