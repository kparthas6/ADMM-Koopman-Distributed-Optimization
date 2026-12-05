"""What the experiments share: the closed-loop runs of the results table, a run timed per tick, the summary of a run,
the obstacle scenarios, and disturbances applied by the harness (the controller is not told of them).

Every run is koopman_admm.run on common/torque_sim.TorqueSim (MuJoCo, 1 ms physics, 5 ms control), after run()'s
1 s settle at the home pose. Speed is the trunk's displacement over the run's duration; turn the yaw reached over the
yaw commanded; tilt the largest |roll| or |pitch|. A run is upright if the trunk stays above 12 cm and its tilt below
45 degrees."""
import _repro  # noqa: F401  (single-threaded BLAS and XLA before numpy and jax load)
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import koopman_admm as KA, consensus_admm as CA, compiled_tick as CT
from torque_sim import TorqueSim

SETTLE = 200                                                  # run()'s settle ticks before the controller starts
RUNS = {   # name: (title, run() keywords)
    "stand":      ("Stand, 4 s", dict(mode="stand", seconds=4.0)),
    "trot02":     ("Trot 0.2 m/s, 4 s", dict(mode="trot", seconds=4.0, vx=0.2)),
    "trot03":     ("Trot 0.3 m/s, 4 s", dict(mode="trot", seconds=4.0, vx=0.3)),
    "trot_T025":  ("Trot 0.30 m/s, T = 0.25 s, 6 s", dict(mode="trot", seconds=6.0, vx=0.30, gait_T=0.25)),
    "trot_T030":  ("Trot 0.35 m/s, T = 0.30 s, 6 s", dict(mode="trot", seconds=6.0, vx=0.35, gait_T=0.30)),
    "trot_T030_10s": ("Trot 0.40 m/s, T = 0.30 s, 10 s", dict(mode="trot", seconds=10.0, vx=0.40, gait_T=0.30)),
    "flying":     ("Flying trot 0.45 m/s, T = 0.30 s, duty 0.8, 10 s",
                   dict(mode="trot", seconds=10.0, vx=0.45, gait_T=0.30, duty=0.8)),
    "turn":       ("Turn 0.3 rad/s, 12 s", dict(mode="trot", seconds=12.0, wz=0.3)),
    "strafe":     ("Strafe 0.2 m/s, 4 s", dict(mode="trot", seconds=4.0, vy=0.2)),
}
WALL = [(1.2, y, 0.15) for y in (-1.05, -0.75, -0.45, -0.15, 0.15, 0.45, 0.75, 1.05)]
SCENARIOS = {   # obstacles: (x, y, r) vertical cylinders 0.5 m tall, (x, y, z, r) spheres; trot commands
    "headon":   dict(title="Cylinder head-on, 0.3 m/s", obst=[(1.2, 0.0, 0.15)], vx=0.3, gait_T=0.25, seconds=9),
    "fast":     dict(title="Cylinder head-on, 0.4 m/s, gait_T 0.30", obst=[(1.2, 0.0, 0.15)], vx=0.4, gait_T=0.30, seconds=8),
    "sphere":   dict(title="Sphere at trunk height", obst=[(1.2, 0.0, 0.32, 0.18)], vx=0.3, gait_T=0.25, seconds=9),
    "gap":      dict(title="50 cm gap", obst=[(1.2, 0.36, 0.10), (1.2, -0.36, 0.10)], vx=0.3, gait_T=0.25, seconds=9),
    "wall":     dict(title="8-cylinder wall", obst=WALL, vx=0.3, gait_T=0.25, seconds=12),
    "staggered": dict(title="Three staggered cylinders", obst=[(1.0, 0.08, 0.12), (2.0, -0.12, 0.12), (3.0, 0.08, 0.12)],
                      vx=0.3, gait_T=0.25, seconds=14),
    "diagonal": dict(title="Diagonal walk (vy 0.2) past a cylinder", obst=[(1.30, 0.62, 0.10)], vx=0.3, vy=0.2,
                     gait_T=0.25, seconds=8),
}
VARIANTS = ("none", "rows", "rows+steer")                     # obstacles ignored; keep-out rows; rows and steering
SPEEDS = (0.5, 0.75, 1.0, 1.25, 1.5)       # m/s forward, a step from standstill and the same ramped over 2 s (limits)
PUSHES = (80, 120, 160, 200, 240)          # N sideways on the trunk for 0.15 s at t = 3 s, walking at 0.3 m/s (limits)
LIMIT_GAITS = (0.10, 0.25)                 # trot half-periods: run()'s default and the Go2 benchmarks'
ORIGINAL_FEET = dict(touchdown="home", land=1.0, t_adapt=0.0)   # the original controller's swing feet and gait timing


def rpy_of(qpos):
    """Roll, pitch, yaw (rad) of each trunk quaternion in qpos rows."""
    w, x, y, z = qpos[:, 3], qpos[:, 4], qpos[:, 5], qpos[:, 6]
    return np.c_[np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y)), np.arcsin(np.clip(2*(w*y - z*x), -1, 1)),
                 np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))]


def summarize(L, up, kw):
    """Speed, turn and tilt from the true trunk state (the log's qpos)."""
    q = np.asarray(L["qpos"]); r = rpy_of(q); tilt = float(np.degrees(np.abs(r[:, :2]).max()))
    d = q[-1, :2] - q[0, :2]; yaw = np.unwrap(r[:, 2]); dur = len(q)*0.005
    out = dict(upright=bool(up and tilt < 45.0), seconds=dur, tilt_max=tilt, dx=float(d[0]), dy=float(d[1]),
               speed=float(np.linalg.norm(d)/dur), yaw_deg=float(np.degrees(yaw[-1] - yaw[0])))
    if kw.get("wz"):
        out["turn_fraction"] = float((yaw[-1] - yaw[0])/(kw["wz"]*dur))
    return out


def _timed(fn, store):
    def f(*a, **k):
        t0 = time.perf_counter(); out = fn(*a, **k); store.append(time.perf_counter() - t0); return out
    return f


def _stats(x):
    x = 1e3*np.asarray(x[20:] if len(x) > 40 else x)
    return float(x.mean()), float(np.percentile(x, 99))


def run_timed(sim, kw, legs, cfg=None):
    """One closed-loop run of run(sim, legs, **kw) with the controller's settings changed by cfg, timed per tick.
    Returns (log, upright, timing): solve, the compiled tick's call (on the reference path, the ADMM call);
    controller, everything per tick but the physics; physics, the five 1 ms MuJoCo steps and the kinematics update
    (ms, mean and 99th percentile after the settle and 20 ticks)."""
    ts, tp, marks = [], [], []
    so, ct = CA.solve, CT.run_program
    CA.solve, CT.run_program = _timed(so, ts), _timed(ct, ts)
    try:
        step = sim.step
        def stepped(tau):
            t0 = time.perf_counter(); out = step(tau); t1 = time.perf_counter()
            tp.append(t1 - t0); marks.append(t1); return out
        sim.step = stepped
        L, up = KA.run(sim, legs, verbose=False, cfg=cfg, **kw)
    finally:
        CA.solve, CT.run_program = so, ct
    tick = np.diff(marks[SETTLE:]); ctrl = tick - np.asarray(tp[SETTLE + 1:])
    (s_m, s_p), (c_m, c_p), (p_m, p_p) = _stats(ts), _stats(ctrl), _stats(tp[SETTLE:])
    return L, up, dict(solve_ms_mean=s_m, solve_ms_p99=s_p, controller_ms_mean=c_m, controller_ms_p99=c_p,
                       physics_ms_mean=p_m, physics_ms_p99=p_p, ticks_per_s=float(1.0/tick[20:].mean()))


def run_one(name, legs, cfg=None):
    """One run of RUNS, timed."""
    title, kw = RUNS[name]
    L, up, tm = run_timed(TorqueSim(control_dt=0.005), dict(kw), legs, cfg)
    return dict(run=name, title=title, **summarize(L, up, kw), **tm)


def scenario_kw(name, variant):
    sc = SCENARIOS[name]
    kw = dict(mode="trot", seconds=sc["seconds"], vx=sc["vx"], vy=sc.get("vy", 0.0), gait_T=sc["gait_T"])
    if variant != "none":
        kw.update(obstacles=sc["obst"], steer=(variant == "rows+steer"))
    return kw


def run_scenario(name, variant, legs, sim=None, cfg=None, timed=False, run_kw=None):
    """One obstacle scenario. variant 'none' runs the controller without the obstacles (their clearance and contacts
    are measured here); run_kw: more run() arguments. Returns (summary, log); with timed, also the timing (run_timed)."""
    sc = SCENARIOS[name]
    sim = TorqueSim(control_dt=0.005, obstacles=sc["obst"]) if sim is None else sim
    kw = dict(scenario_kw(name, variant), **(run_kw or {}))
    hits, tm = [0], None
    if variant == "none":
        step = sim.step
        def counted(tau):
            out = step(tau); hits[0] += sim.obstacle_contacts() > 0; return out
        sim.step = counted
    if timed:
        L, up, tm = run_timed(sim, kw, legs, cfg)
    else:
        L, up = KA.run(sim, legs, verbose=False, cfg=cfg, **kw)
    if variant == "none":
        obs, bod = KA.obstacle_array(sc["obst"]), np.asarray(KA.KEEPOUT_CFG["bodies"], float)
        L["clear"] = np.array([KA.keepout_clearance(q[None, :3] + bod[:, :3] @ KA.quat2R(q[3:7]).T, obs, bod)
                               for q in L["qpos"]])
        L["xy"] = L["qpos"][:, :2]
        contact = hits[0]
    else:
        contact = int((L["hits"] > 0).sum())
    tilt = np.maximum(np.abs(L["roll"]), np.abs(L["pitch"]))
    s = dict(scenario=name, title=sc["title"], variant=variant, upright=bool(up and tilt.max() < 45),
             min_clearance=float(L["clear"].min()), contact_ticks=int(contact), max_tilt=float(tilt.max()),
             end_xy=[float(v) for v in L["xy"][-1]], max_abs_y=float(np.abs(L["xy"][:, 1]).max()), ticks=int(len(L["roll"])),
             max_multiplier=float(np.max(L["lam"])) if variant != "none" and len(L["lam"]) else 0.0,
             max_rows=int(np.max(L["rows"])) if variant != "none" and len(L["rows"]) else 0)
    return (s, L, tm) if timed else (s, L)


class Push:
    """A force on the trunk applied by the harness for `dur` s from `t0` s of control (after the settle), in world
    axes: wrap a TorqueSim's step. The controller is not told."""
    def __init__(self, sim, force, t0=1.0, dur=0.15):
        self.sim, self.f, self.t0, self.dur, self.n, self._step = sim, np.asarray(force, float), t0, dur, 0, sim.step
        sim.step = self.step

    def step(self, tau):
        t = (self.n - SETTLE)*self.sim.control_dt; self.n += 1
        on = self.t0 <= t < self.t0 + self.dur
        self.sim.d.xfrc_applied[self.sim.trunk_bid, :3] = self.f if on else 0.0
        return self._step(tau)


def limit_run(kind, value, gait_T, legs, run_kw=None):
    """One run of the limits sweeps, 8 s of trot at half-period gait_T: kind 'step' (forward speed value from
    standstill), 'ramp' (the same, ramped over 2 s) or 'push' (value N sideways on the trunk for 0.15 s at t = 3 s,
    walking at 0.3 m/s). Returns whether it stayed upright, when it fell (the trunk below 12 cm or tilted beyond
    45 degrees), its peak tilt and, upright, its speed over the last 2 s."""
    sim = TorqueSim(control_dt=0.005)
    kw = dict(mode="trot", seconds=8.0, vx=0.3, gait_T=gait_T, **(run_kw or {}))
    if kind == "step":
        kw["vx"] = value
    elif kind == "ramp":
        kw["vx"] = lambda t, v=value: v*min(1.0, t/2.0)
    elif kind == "push":
        Push(sim, [0.0, value, 0.0], t0=3.0, dur=0.15)
    L, up = KA.run(sim, legs, verbose=False, **kw)
    q = np.asarray(L["qpos"]); tilt = np.degrees(np.abs(rpy_of(q)[:, :2]).max(1))
    bad = np.flatnonzero((tilt > 45.0) | (q[:, 2] < 0.12)); fell = float((bad[0] + 1)*0.005) if len(bad) else None
    n2 = int(round(2.0/0.005))
    return dict(kind=kind, value=value, gait_T=gait_T, upright=fell is None, fell_at=fell, tilt_max=float(tilt.max()),
                speed_last_2s=float(np.linalg.norm(q[-1, :2] - q[-n2, :2])/2.0) if fell is None else None)


def limit_jobs():
    """Every (kind, value, gait_T) of the limits sweeps."""
    return [(k, v, T) for T in LIMIT_GAITS for k, vals in (("step", SPEEDS), ("ramp", SPEEDS), ("push", PUSHES))
            for v in vals]


def margin(rows):
    """The most severe level at which the robot, and at every milder level, stays upright (None if the mildest
    fails)."""
    best = None
    for r in sorted(rows, key=lambda r: r["value"]):
        if not r["upright"]:
            break
        best = r["value"]
    return best


def _pin(counter):
    with counter.get_lock():
        k = counter.value; counter.value += 1
    os.sched_setaffinity(0, {k % os.cpu_count()})


def side_by_side(fn, jobs, workers=4):
    """fn over jobs in worker processes (spawned, one core each), in order: for runs that are not timed (each loop
    waits for its controller, so outcomes do not depend on the load)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    ctx = mp.get_context("spawn"); counter = ctx.Value("i", 0)
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_pin, initargs=(counter,)) as ex:
        return list(ex.map(fn, jobs))
