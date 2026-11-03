"""The Go1 design notes in the README that the current code can reproduce, each against its alternative:
heading independence (initial headings 0 to 180 degrees), the foothold capture gain, the horizon length,
ADMM iterations per tick, and the stance thighs' torque demand at full speed. One run per entry.

    python go1_ablations.py                      # every entry -> ../results/go1_ablations.json
    python go1_ablations.py heading k_cap"""
import _repro  # noqa: F401  (single-threaded BLAS before numpy loads)
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import mujoco
import koopman_admm as KA
from torque_sim import TorqueSim
import go1_results as GR

HEADINGS = (0, 45, 90, 135, 180)


class Yawed(TorqueSim):
    """TorqueSim that starts, and resets, at the home pose rotated to an initial heading (deg). It is reset on
    construction too: run() reads the heading reference before it resets the simulator."""
    def __init__(self, yaw_deg=0.0, **kw):
        self.yaw0 = np.radians(yaw_deg); super().__init__(**kw); self.reset()

    def reset(self):
        super().reset()
        self.d.qpos[3:7] = [np.cos(self.yaw0/2), 0.0, 0.0, np.sin(self.yaw0/2)]
        mujoco.mj_forward(self.m, self.d)


def run(kw, body="dhmpc", sim=None, cfg=None, torque_log=None):
    old = dict(KA.DHMPC_CFG); KA.DHMPC_CFG.update(cfg or {})
    try:
        sim = sim or TorqueSim(control_dt=0.005)
        if torque_log is not None:                            # the requested torques, before clipping
            step = sim.step
            def logged(tau):
                torque_log.append(np.asarray(tau, float).copy()); return step(tau)
            sim.step = logged
        L, up = KA.run(sim, LEGS, body=body, verbose=False, **kw)
    finally:
        KA.DHMPC_CFG.clear(); KA.DHMPC_CFG.update(old)
    return GR.summarize(L, up, kw["seconds"], kw)


def heading():
    out = []
    for body in ("dhmpc", "dist"):
        for mode, kw in (("stand", dict(mode="stand", seconds=4.0)), ("trot", dict(mode="trot", seconds=4.0, vx=0.3))):
            tilts = [run(kw, body, Yawed(h, control_dt=0.005))["tilt_max"] for h in HEADINGS]
            out.append(dict(body=body, mode=mode, headings_deg=list(HEADINGS), tilt_max=tilts,
                            spread=float(max(tilts) - min(tilts))))
    return out


def k_cap():
    out = []
    for body in ("dhmpc", "dist"):
        for k in (0.10, 0.166):
            out.append(dict(body=body, case="trot 0.36 m/s, T = 0.30 s, 6 s", k_cap=k,
                            **run(dict(mode="trot", seconds=6.0, vx=0.36, gait_T=0.30, k_cap=k), body)))
        for k in (0.10, 0.0):
            out.append(dict(body=body, case="strafe 0.15 m/s, 4 s", k_cap=k,
                            **run(dict(mode="trot", seconds=4.0, vy=0.15, k_cap=k), body)))
    return out


def horizon():
    return [dict(N=n, horizon_ms=int(1000*n*KA.DHMPC_CFG["dt"]), vx=v,
                 **run(dict(mode="trot", seconds=10.0, vx=v, gait_T=0.30), cfg=dict(N=n)))
            for v in (0.36, 0.40) for n in (4, 8, 16)]


def iterations():
    """Every dhmpc results-table run at 8 (used) and 40 iterations per tick, with the solve time."""
    out = []
    for name, (title, kw, bodies) in GR.RUNS.items():
        if "dhmpc" not in bodies:
            continue
        for it in (8, 40):
            old = dict(KA.DHMPC_CFG); KA.DHMPC_CFG["iters"] = it
            try:
                r = GR.run_one(name, "dhmpc", LEGS)
            finally:
                KA.DHMPC_CFG.clear(); KA.DHMPC_CFG.update(old)
            out.append(dict(run=name, iters=it, **{k: r[k] for k in ("speed", "tilt_max", "yaw_deg", "solve_ms_mean",
                                                                   "solve_ms_p99", "upright")}))
    return out


def thigh_torque():
    tl = []
    r = run(dict(mode="trot", seconds=10.0, vx=0.45, gait_T=0.30), torque_log=tl)
    tau = np.array(tl[200:]); lim = TorqueSim(control_dt=0.005).tau_hi
    ratio = np.abs(tau)/lim
    thighs = [1, 4, 7, 10]
    return dict(case="trot 0.45 m/s, T = 0.30 s, full duty, 10 s, dhmpc", **r,
                thigh_peak_over_limit=float(ratio[:, thighs].max()),
                thigh_ticks_over_limit=float((ratio[:, thighs] > 1.0).any(1).mean()))


ENTRIES = dict(heading=heading, k_cap=k_cap, horizon=horizon, iterations=iterations, thigh_torque=thigh_torque)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="any of: " + ", ".join(ENTRIES) + " (default: all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "go1_ablations.json"))
    a = ap.parse_args()
    a.names = a.names or list(ENTRIES)
    if set(a.names) - set(ENTRIES):
        ap.error(f"unknown: {sorted(set(a.names) - set(ENTRIES))}")
    LEGS = KA.learn_operators()
    res = {}
    for name in a.names:
        res[name] = ENTRIES[name]()
        print(name, json.dumps(res[name], default=float)[:2000], flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=_repro.meta(script="go1_ablations.py", args=vars(a)), **res), open(a.out, "w"), indent=1)
