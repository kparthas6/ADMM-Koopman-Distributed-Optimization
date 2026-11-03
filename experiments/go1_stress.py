"""Stress tests of the Go1 controller (controller/koopman_admm.py) under perturbations it does not know
about: actuation delay, estimator noise, a payload, low friction, a push. Trot 0.2 m/s (half-period
0.10 s) for 8 s, with the horizon body (dhmpc) and the instantaneous one (dist).

    python go1_stress.py                         # every case, both bodies -> ../results/go1_stress.json
    python go1_stress.py --cases noise2x --bodies dist

The controller never reads the simulator's state. Once per control tick StressSim forms a state estimate,
the true joint and floating-base state plus Gaussian noise, on the nominal model (the robot without any
payload), and everything the controller reads comes from it: joint states, trunk pose and velocity,
attitude, foot positions and the gravity torques. The reported tilt and distance are measured on the
true state.

Cases: base; delay5, delay10 (torques applied 5 or 10 ms late); noise1x, noise2x (noise standard
deviations, 1x: trunk position 2 mm, attitude 3 mrad, joints 1 mrad, trunk velocity 0.02 m/s, trunk rate
0.02 rad/s, joint rates 0.02 rad/s; three seeds each); payload2 (2 kg on the trunk, 5 cm above its origin,
absent from the controller's model); friction04 (floor friction 0.4, the planner keeping its 0.7); push80
(80 N on the trunk at 1.0 s of control for 0.15 s, half of it sideways). A run is upright if the trunk
stays above 12 cm and the tilt below 45 degrees."""
import _repro  # noqa: F401  (single-threaded BLAS before numpy loads)
import os, sys, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import mujoco
import koopman_admm as KA
import torque_sim as TS
from go1_results import rpy_of

NOISE = dict(pos=0.002, att=0.003, q=0.001, v=0.02, w=0.02, qd=0.02)
SEEDS = {"noise1x": (0, 1, 2), "noise2x": (0, 1, 2)}
CASES = {"base": {}, "delay5": dict(delay=1), "delay10": dict(delay=2), "noise1x": dict(noise=1.0),
         "noise2x": dict(noise=2.0), "payload2": dict(payload=2.0), "friction04": dict(friction=0.4),
         "push80": dict(push=80.0)}
_ESTIMATED = ("leg_state", "trunk_pose", "trunk_rpy", "foot_pos_world", "bias_torque")


class StressSim(TS.TorqueSim):
    """TorqueSim with perturbations the controller does not see: delay (control ticks), noise (scale of
    NOISE), payload (kg on the trunk), friction (floor). The controller's queries (_ESTIMATED) read the
    per-tick state estimate on the nominal model; the physics runs on the perturbed model."""
    def __init__(self, delay=0, noise=0.0, payload=0.0, friction=None, seed=0, **kw):
        super().__init__(**kw)
        self.mn, self.dn = self.m, mujoco.MjData(self.m)
        if payload or friction is not None:
            spec = mujoco.MjSpec.from_file(os.path.abspath(TS._SCENE))
            if payload:
                b = spec.body("trunk").add_body(); b.name = "payload"; b.pos = [0.0, 0.0, 0.05]
                g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = [0.05, 0.04, 0.02]
                g.mass = payload; g.contype = 0; g.conaffinity = 0
            mt = spec.compile(); mt.opt.timestep = self.m.opt.timestep
            if friction is not None:
                mt.geom_friction[mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_GEOM, "floor"), 0] = friction
            self.m, self.d = mt, mujoco.MjData(mt)
        self.delay, self.noise, self.rng = int(delay), float(noise), np.random.default_rng(seed)
        self._queue = []
        self._estimate()

    def _estimate(self):
        d, dn = self.d, self.dn
        dn.qpos[:] = d.qpos; dn.qvel[:] = d.qvel
        if self.noise:
            n = lambda k, size: self.rng.normal(0.0, self.noise*NOISE[k], size)
            dn.qpos[0:3] += n("pos", 3)
            quat = dn.qpos[3:7].copy(); mujoco.mju_quatIntegrate(quat, n("att", 3), 1.0); dn.qpos[3:7] = quat
            dn.qpos[7:] += n("q", self.mn.nq - 7)
            dn.qvel[0:3] += n("v", 3); dn.qvel[3:6] += n("w", 3); dn.qvel[6:] += n("qd", self.mn.nv - 6)
        mujoco.mj_forward(self.mn, dn)

    def reset(self):
        super().reset(); self._queue = []; self._estimate()

    def step(self, tau):
        self._queue.append(np.asarray(tau, float))
        applied = self._queue.pop(0) if len(self._queue) > self.delay else np.zeros_like(tau)
        super().step(applied)
        self._estimate()
        return np.clip(np.asarray(tau, float), self.tau_lo, self.tau_hi)


def _on_estimate(name):
    base = getattr(TS.TorqueSim, name)
    def f(self, *a, **k):
        m, d = self.m, self.d
        self.m, self.d = self.mn, self.dn
        try:
            return base(self, *a, **k)
        finally:
            self.m, self.d = m, d
    f.__name__, f.__doc__ = name, base.__doc__
    return f


for _name in _ESTIMATED:
    setattr(StressSim, _name, _on_estimate(_name))


def run_case(name, body, legs, vx=0.2, seconds=8.0, seed=0):
    kw = dict(CASES[name]); push = kw.pop("push", 0.0)
    sim = StressSim(control_dt=0.005, seed=seed, **kw)
    L, up = KA.run(sim, legs, "trot", seconds=seconds, vx=vx, push=push, body=body, verbose=False)
    q = np.asarray(L["qpos"]); r = rpy_of(q); tilt = float(np.degrees(np.abs(r[:, :2]).max()))   # true state
    return dict(case=name, body=body, seed=seed, vx=vx, seconds=seconds, upright=bool(up and tilt < 45.0),
                duration=len(q)*0.005, tilt_max=tilt, walked=float(q[-1, 0] - q[0, 0]), lateral_end=float(q[-1, 1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(CASES), choices=list(CASES))
    ap.add_argument("--bodies", nargs="*", default=["dhmpc", "dist"], choices=["dhmpc", "dist"])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "go1_stress.json"))
    a = ap.parse_args()
    legs = KA.learn_operators()
    out = []
    for body in a.bodies:
        for name in a.cases:
            for seed in SEEDS.get(name, (0,)):
                r = run_case(name, body, legs, seed=seed); out.append(r)
                print(f"{body:5s} {name:10s} seed {seed} | {'UP  ' if r['upright'] else 'FELL'} {r['duration']:5.2f} s | "
                      f"tilt max {r['tilt_max']:5.2f} deg | walked {r['walked']:+.2f} m", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta=_repro.meta(script="go1_stress.py", args=vars(a)), runs=out), open(a.out, "w"), indent=1)
