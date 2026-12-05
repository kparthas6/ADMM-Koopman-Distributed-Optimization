"""Rough ground the controller does not know about: random layouts of 16 flat boxes (bumps 1, 2 or 3 cm high, 6 to 14 cm
across) on 0.25 < x < 1.75 m, |y| < 0.25 m; trot 0.2 m/s (half-period 0.10 s) for 10 s. A run is held if the trunk
stays above 12 cm and its tilt below 45 degrees; bump_ticks is the fraction of control ticks with a foot on a bump.
40 layouts per height, with the controller and with the original controller's swing feet and gait timing
(harness.ORIGINAL_FEET), the same layouts for both. Runs are not timed, so they go side by side (harness.side_by_side).

    python go1_rough.py [--workers 4]            # -> ../results/go1_rough.json"""
import _repro
import os, json, argparse
import numpy as np
import harness as H
import koopman_admm as KA
from torque_sim import TorqueSim

HEIGHTS, LAYOUTS = (0.01, 0.02, 0.03), 40
VARIANTS = {"controller": {}, "original swing feet and gait timing": H.ORIGINAL_FEET}


def layout(seed, h, n=16):
    """n boxes (x, y, hx, hy, h) on 0.25 < x < 1.75, |y| < 0.25, random sizes; seeded."""
    r = np.random.default_rng(seed)
    return [(float(r.uniform(0.25, 1.75)), float(r.uniform(-0.25, 0.25)), float(r.uniform(0.03, 0.07)),
             float(r.uniform(0.03, 0.07)), h) for _ in range(n)]


def run_case(seed, h, legs, vx=0.2, seconds=10.0, run_kw=None):
    sim = TorqueSim(control_dt=0.005, terrain=layout(seed, h))
    bumps, feet = sim.ground_gids - {sim.floor_gid}, set(sim.foot_gids)
    on, n, step = [0], [0], sim.step
    def counted(tau):
        out = step(tau); n[0] += 1
        on[0] += any((c.geom1 in bumps and c.geom2 in feet) or (c.geom2 in bumps and c.geom1 in feet)
                     for c in sim.d.contact[:sim.d.ncon])
        return out
    sim.step = counted
    L, up = KA.run(sim, legs, "trot", seconds=seconds, vx=vx, verbose=False, **(run_kw or {}))
    q = np.asarray(L["qpos"]); r = H.rpy_of(q); tilt = float(np.degrees(np.abs(r[:, :2]).max()))
    return dict(layout=seed, height=h, upright=bool(up and tilt < 45.0), seconds=len(q)*0.005, tilt_max=tilt,
                walked=float(q[-1, 0] - q[0, 0]), bump_ticks=on[0]/max(1, n[0]))


def one(job):
    name, seed, h = job
    return dict(run_case(seed, h, KA.learn_operators(), run_kw=VARIANTS[name]), variant=name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(H.RESULTS, "go1_rough.json")); a = ap.parse_args()
    KA.learn_operators()                                             # fit once (cached) before the workers start
    out = H.side_by_side(one, [(name, seed, h) for name in VARIANTS for h in HEIGHTS for seed in range(LAYOUTS)], a.workers)
    json.dump(dict(meta=_repro.meta(script="go1_rough.py"), layouts=LAYOUTS, runs=out), open(a.out, "w"), indent=1)
    for name in VARIANTS:
        for h in HEIGHTS:
            rs = [r for r in out if r["variant"] == name and r["height"] == h]
            print(f"{name:38s} {100*h:.0f} cm | held {sum(r['upright'] for r in rs)}/{len(rs)} | fell: "
                  f"{[r['layout'] for r in rs if not r['upright']]}", flush=True)
