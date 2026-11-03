"""The Go1 results table in the README: every run, one each, on CPU MuJoCo (1 ms physics, 5 ms control),
with the horizon body (dhmpc) and the instantaneous one (dist). Speed is the trunk's displacement over the
run's duration (after run()'s 1 s settle); turn is the yaw reached over the yaw commanded; tilt is the
largest |roll| or |pitch|. A run is upright if the trunk stays above 12 cm and the tilt below 45 degrees.
Per control tick (wall clock, ms, mean and 99th percentile, after the settle and 20 ticks): solve, the
layer-1 force solve; controller, everything but the physics; physics, the five 1 ms MuJoCo steps and the
kinematics update. meta records the versions, the CPU, and a fresh operator fit (its time, and whether it
equals the operators the runs used, bit for bit).

    python go1_results.py                        # every run -> ../results/go1_results.json
    python go1_results.py trot03"""
import _repro  # noqa: F401  (single-threaded BLAS before numpy loads)
import os, sys, json, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import koopman_admm as KA
from torque_sim import TorqueSim

SETTLE = 200                                                  # run()'s settle ticks before the controller starts
RUNS = {   # name: (title, run() keywords, bodies)
    "stand":      ("Stand, 4 s", dict(mode="stand", seconds=4.0), ("dist", "dhmpc")),
    "trot02":     ("Trot 0.2 m/s, 4 s", dict(mode="trot", seconds=4.0, vx=0.2), ("dist", "dhmpc")),
    "trot03":     ("Trot 0.3 m/s, 4 s", dict(mode="trot", seconds=4.0, vx=0.3), ("dist", "dhmpc")),
    "trot_T025":  ("Trot 0.30 m/s, T = 0.25 s, 6 s", dict(mode="trot", seconds=6.0, vx=0.30, gait_T=0.25), ("dist", "dhmpc")),
    "trot_T030":  ("Trot 0.35 m/s, T = 0.30 s, 6 s", dict(mode="trot", seconds=6.0, vx=0.35, gait_T=0.30), ("dist", "dhmpc")),
    "trot_T030_10s": ("Trot 0.40 m/s, T = 0.30 s, 10 s", dict(mode="trot", seconds=10.0, vx=0.40, gait_T=0.30), ("dist", "dhmpc")),
    "flying":     ("Flying trot 0.45 m/s, T = 0.30 s, duty 0.8, 10 s",
                   dict(mode="trot", seconds=10.0, vx=0.45, gait_T=0.30, duty=0.8), ("dist", "dhmpc")),
    "turn":       ("Turn 0.3 rad/s, 12 s", dict(mode="trot", seconds=12.0, wz=0.3), ("dist", "dhmpc")),
    "strafe":     ("Strafe 0.2 m/s, 4 s", dict(mode="trot", seconds=4.0, vy=0.2), ("dist", "dhmpc")),
}


def timed(fn, store):
    def f(*a, **k):
        t0 = time.perf_counter(); out = fn(*a, **k); store.append(time.perf_counter() - t0); return out
    return f


def _stats(x):
    x = 1e3*np.asarray(x[20:] if len(x) > 40 else x)
    return float(x.mean()), float(np.percentile(x, 99))


def rpy_of(qpos):
    """Roll, pitch, yaw (rad) of each trunk quaternion in qpos rows."""
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    return np.c_[np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)), np.arcsin(np.clip(2*(w*y - z*x), -1, 1)),
                 np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))]


def summarize(L, up, seconds, kw):
    """Speed, turn and tilt from the true trunk state (log qpos)."""
    q = np.asarray(L["qpos"]); r = rpy_of(q); tilt = float(np.degrees(np.abs(r[:, :2]).max()))
    d = q[-1, :2] - q[0, :2]; yaw = np.unwrap(r[:, 2]); dur = len(q)*0.005
    out = dict(upright=bool(up and tilt < 45.0), seconds=dur, tilt_max=tilt, dx=float(d[0]), dy=float(d[1]),
               speed=float(np.linalg.norm(d)/dur), yaw_deg=float(np.degrees(yaw[-1] - yaw[0])))
    if kw.get("wz"):
        out["turn_fraction"] = float((yaw[-1] - yaw[0])/(kw["wz"]*dur))
    return out


def run_one(name, body, legs, iters=None):
    title, kw, _ = RUNS[name]; kw = dict(kw)
    ts, tp, marks = [], [], []
    dh, dw = KA.DH.distributed_horizon, KA.DW.distributed_body_track
    KA.DH.distributed_horizon, KA.DW.distributed_body_track = timed(dh, ts), timed(dw, ts)
    try:
        sim = TorqueSim(control_dt=0.005)
        step = sim.step
        def stepped(tau):
            t0 = time.perf_counter(); out = step(tau); t1 = time.perf_counter()
            tp.append(t1 - t0); marks.append(t1); return out
        sim.step = stepped
        L, up = KA.run(sim, legs, body=body, verbose=False, **kw)
    finally:
        KA.DH.distributed_horizon, KA.DW.distributed_body_track = dh, dw
    tick = np.diff(marks[SETTLE:]); ctrl = tick - np.asarray(tp[SETTLE + 1:])
    (s_m, s_p), (c_m, c_p), (p_m, p_p) = _stats(ts), _stats(ctrl), _stats(tp[SETTLE:])
    return dict(run=name, title=title, body=body, **summarize(L, up, kw["seconds"], kw), solve_ms_mean=s_m,
                solve_ms_p99=s_p, controller_ms_mean=c_m, controller_ms_p99=c_p, physics_ms_mean=p_m,
                physics_ms_p99=p_p, ticks_per_s=float(1.0/tick[20:].mean()))


def fit_check(legs):
    t0 = time.perf_counter(); A, B = KA._fit_operators(TorqueSim(control_dt=0.005, view=False), 9000)
    dt = time.perf_counter() - t0
    same = all(np.array_equal(A[i], legs[i].A) and np.array_equal(B[i], legs[i].B) for i in range(4))
    return dict(fit_seconds=round(dt, 1), fresh_fit_equals_operators_used=bool(same))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="any of: " + ", ".join(RUNS) + " (default: all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "go1_results.json"))
    a = ap.parse_args()
    a.runs = a.runs or list(RUNS)
    if set(a.runs) - set(RUNS):
        ap.error(f"unknown: {sorted(set(a.runs) - set(RUNS))}")
    legs = KA.learn_operators()
    fit = fit_check(legs)
    out = []
    for name in a.runs:
        for body in RUNS[name][2]:
            r = run_one(name, body, legs); out.append(r)
            print(f"{name:13s} {body:5s} | {'UP  ' if r['upright'] else 'FELL'} {r['seconds']:5.2f} s | {r['speed']:.3f} m/s | "
                  f"tilt {r['tilt_max']:5.2f} deg | yaw {r['yaw_deg']:+.0f} | solve {r['solve_ms_mean']:.2f} / "
                  f"{r['solve_ms_p99']:.2f} ms | controller {r['controller_ms_mean']:.2f} ms | {r['ticks_per_s']:.0f} ticks/s",
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=_repro.meta(script="go1_results.py", args=vars(a), **fit), runs=out), open(a.out, "w"), indent=1)
