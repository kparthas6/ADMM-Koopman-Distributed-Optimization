"""The swing legs' model: the learned Koopman model (koopman_admm.learn_operators) against the analytic rigid-body model
of the same leg, both linear and time-invariant, in the same interface (KoopmanLeg), so the controller uses either
unchanged.

The analytic model is the leg's rigid-body dynamics under the same conditions as the Koopman fit (trunk pinned 30 cm
up, the torque on top of the bias torque): M qdd = u - D qd, with M the leg's block of MuJoCo's joint-space inertia
(armature included) at the home pose and D its joints' damping, discretized exactly (zero-order hold) over the 5 ms
tick. It acts on the lifted state's q and qd (the rows the controller reads); the other lifted coordinates are held.
Neither model has the joints' Coulomb friction (frictionloss 0.2 N m).

    python swing_model.py predict        # open-loop prediction errors -> ../results/swing_model_prediction.json
    python swing_model.py closedloop     # the controller with each model -> ../results/swing_model_closedloop.json

predict: N-step open-loop predictions (N = 6 model steps, the swing plans' horizon, 30 ms; and 12) from recorded
torques, on (1) held-out swing motion of the fit's kind (koopman_admm.swing_data, seed 1, trunk pinned) and (2) the
swing legs of closed-loop trot runs (the trunk moving; the legs' torques as applied, clipped, minus the bias torque;
windows in which the foot stays off the ground). closedloop: every walking run of the results table (harness.RUNS)
and the speed and push sweeps (harness.limit_run), with each model, side by side (not timed)."""
import _repro
import os, sys, json, argparse
import numpy as np
import mujoco
from scipy.linalg import expm
import harness as H
import koopman_admm as KA
import leg_kinematics as kin
from torque_sim import TorqueSim

STEPS = (1, 2, 3, 6, 12)


def analytic_operators(sim):
    """Per leg (A, B) in the lifted coordinates (koopman_admm.NZ): the rigid-body model at the home pose with the trunk
    pinned as in the Koopman fit, exact zero-order hold over sim.control_dt."""
    d = mujoco.MjData(sim.m)
    d.qpos[:] = sim.m.key_qpos[0]; d.qpos[0:7] = [0., 0., 0.30, 1., 0., 0., 0.]; d.qvel[:] = 0.0
    mujoco.mj_forward(sim.m, d)
    M = np.zeros((sim.m.nv, sim.m.nv))
    try:
        mujoco.mj_fullM(sim.m, d, M)                                # newer MuJoCo: (m, d, dst)
    except TypeError:
        mujoco.mj_fullM(sim.m, M, d.qM)                             # older: (m, dst, qM)
    out = []
    for i in range(4):
        v = sim.vadr[3*i:3*i+3]
        Mi = M[np.ix_(v, v)]; Di = np.diag(sim.m.dof_damping[v]); Mi_inv = np.linalg.inv(Mi)
        F = np.zeros((9, 9)); F[0:3, 3:6] = np.eye(3); F[3:6, 3:6] = -Mi_inv @ Di; F[3:6, 6:9] = Mi_inv
        E = expm(F*sim.control_dt)
        A = np.eye(KA.NZ); B = np.zeros((KA.NZ, 3))
        A[0:6, 0:6] = E[0:6, 0:6]; B[0:6, :] = E[0:6, 6:9]
        out.append((A, B, Mi, np.diag(Di)))
    return out


def analytic_legs(sim=None):
    """The four legs with the analytic model, as KA.learn_operators() gives them with the Koopman model."""
    sim = TorqueSim(control_dt=0.005) if sim is None else sim
    return [KA.KoopmanLeg(A, B, kin.HIP_OFFSETS[i], kin.THIGH_Y[i]) for i, (A, B, _, _) in enumerate(analytic_operators(sim))]


def predict_errors(A, B, Z, U, steps=STEPS, starts=None):
    """Open-loop predictions of the joint angles and rates from z_t with the recorded torques: per step count n, the
    RMS error over windows and joints of q (rad) and qd (rad/s), and the largest angle error."""
    Z, U = np.asarray(Z), np.asarray(U); nmax = max(steps)
    starts = range(0, len(Z) - nmax) if starts is None else starts
    eq = {n: [] for n in steps}; ed = {n: [] for n in steps}
    for t in starts:
        z = Z[t].copy()
        for k in range(nmax):
            z = A @ z + B @ U[t + k]
            if k + 1 in eq:
                eq[k + 1].append(z[0:3] - Z[t + k + 1][0:3]); ed[k + 1].append(z[3:6] - Z[t + k + 1][3:6])
    return {n: dict(q_rms=float(np.sqrt(np.mean(np.square(eq[n])))), qd_rms=float(np.sqrt(np.mean(np.square(ed[n])))),
                    q_max=float(np.abs(eq[n]).max()), windows=len(eq[n])) for n in steps}


def closed_loop_swing_data(legs, kw):
    """A closed-loop run with the controller (these legs), recording every leg's state before and after each tick,
    the torque applied on top of the bias torque, and whether its foot touched the ground. Returns per leg the
    lifted states Z (one more than ticks), the torques U and the contact flags."""
    sim = TorqueSim(control_dt=0.005)
    rec = dict(z=[], u=[], c=[]); step = sim.step; n = [0]
    def recorded(tau):
        q, qd = sim.leg_state(); bias = sim.bias_torque(); c = sim.contacts()
        tau_c = step(tau)                                          # TorqueSim.step returns the clipped torque applied
        if n[0] >= H.SETTLE:
            rec["z"].append([KA.phi(q[3*i:3*i+3], qd[3*i:3*i+3]) for i in range(4)])
            rec["u"].append((tau_c - bias).reshape(4, 3)); rec["c"].append(np.asarray(c) > 0.5)
        n[0] += 1
        return tau_c
    sim.step = recorded
    KA.run(sim, legs, verbose=False, **kw)
    return np.asarray(rec["z"]), np.asarray(rec["u"]), np.asarray(rec["c"])


def predict(out_path):
    legs_k = KA.learn_operators(); sim = TorqueSim(control_dt=0.005)
    an = analytic_operators(sim)
    res = dict(meta=_repro.meta(script="swing_model.py predict"), analytic=[dict(M=a[2].tolist(), damping=a[3].tolist())
                                                                             for a in an], held_out={}, closed_loop={})
    Z, U, Zp = KA.swing_data(TorqueSim(control_dt=0.005), 3000, seed=1)   # held out: the fit is seed 0
    for i in range(4):
        Zi = Z[i] + [Zp[i][-1]]                                              # states, then the one after the last
        res["held_out"][f"leg{i}"] = dict(koopman=predict_errors(legs_k[i].A, legs_k[i].B, Zi, U[i]),
                                          analytic=predict_errors(an[i][0], an[i][1], Zi, U[i]))
    for name in ("trot03", "flying"):
        kw = dict(H.RUNS[name][1]); kw["seconds"] = min(kw["seconds"], 6.0)
        Zc, Uc, Cc = closed_loop_swing_data(legs_k, kw)
        nmax = max(STEPS); r = {}
        for i in range(4):
            starts = [t for t in range(len(Uc) - nmax) if not Cc[t:t + nmax + 1, i].any()]   # foot off the ground
            r[f"leg{i}"] = dict(koopman=predict_errors(legs_k[i].A, legs_k[i].B, Zc[:, i], Uc[:, i], starts=starts),
                                analytic=predict_errors(an[i][0], an[i][1], Zc[:, i], Uc[:, i], starts=starts))
        res["closed_loop"][name] = r
    json.dump(res, open(out_path, "w"), indent=1)
    for part in ("held_out", "closed_loop"):
        blocks = [res[part]] if part == "held_out" else list(res[part].values())
        for b in blocks:
            for m in ("koopman", "analytic"):
                q6 = np.sqrt(np.mean([b[f"leg{i}"][m][6]["q_rms"]**2 for i in range(4)]))
                d6 = np.sqrt(np.mean([b[f"leg{i}"][m][6]["qd_rms"]**2 for i in range(4)]))
                print(f"{part:12s} {m:9s} 6 steps: q RMS {q6:.2e} rad, qd RMS {d6:.2e} rad/s", flush=True)


MODELS = ("koopman", "analytic")


def legs_of(model):
    return KA.learn_operators() if model == "koopman" else analytic_legs()


def closed_loop_one(job):
    """One closed-loop run with one swing model: a walking run of the results table (harness.RUNS) or a run of the
    limits sweeps (harness.limit_run)."""
    model, spec = job
    legs = legs_of(model)
    if spec[0] == "run":
        kw = dict(H.RUNS[spec[1]][1])
        L, up = KA.run(TorqueSim(control_dt=0.005), legs, verbose=False, **kw)
        return dict(model=model, run=spec[1], title=H.RUNS[spec[1]][0], **H.summarize(L, up, kw))
    return dict(H.limit_run(*spec, legs), model=model)


def closed_loop(out_path, workers):
    KA.learn_operators()
    jobs = [(m, ("run", n)) for m in MODELS for n in H.RUNS] + [(m, j) for m in MODELS for j in H.limit_jobs()]
    rows = H.side_by_side(closed_loop_one, jobs, workers)
    runs = [r for r in rows if "run" in r]; lim = [r for r in rows if "kind" in r]
    margins = {m: {f"{kind} T{T}": H.margin([r for r in lim if r["model"] == m and r["kind"] == kind and r["gait_T"] == T])
                   for T in H.LIMIT_GAITS for kind in ("step", "ramp", "push")} for m in MODELS}
    json.dump(dict(meta=_repro.meta(script="swing_model.py closedloop"), runs=runs, limits=lim, margins=margins),
              open(out_path, "w"), indent=1)
    for r in runs:
        print(f"{r['model']:9s} {r['run']:14s} | {'UP' if r['upright'] else 'FELL'} | speed {r['speed']:.3f} | tilt {r['tilt_max']:.2f}")
    for m, mm in margins.items():
        print(f"{m:9s}", "  ".join(f"{k}: {v}" for k, v in mm.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part", choices=["predict", "closedloop"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.part == "predict":
        predict(os.path.join(H.RESULTS, "swing_model_prediction.json"))
    else:
        closed_loop(os.path.join(H.RESULTS, "swing_model_closedloop.json"), a.workers)
