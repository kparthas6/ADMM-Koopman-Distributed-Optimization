"""An independent reference for the one optimization the controller solves each tick (consensus_admm.solve): the joint
QP over every decision at once, built here from the tick's inputs by brute force and solved by a general interior-point
QP solver (qpax, float64). The ADMM's fixed point must be its optimum (tests/test_joint_qp.py, convergence.py).

The joint QP, for the stance forces f_ik (foot i in stance at step k) and the swing legs' torque plans U_i:
    min  1/2 sum_k ||x_k - ref_k||_Q^2 + lam/2 sum_ik ||f_ik - f_nom,i||^2 + sum_i (1/2 U_i'H_iU_i + c_i'U_i)
    s.t. f_ik in the friction pyramid (|f_x|, |f_y| <= mu f_z, 0 <= f_z <= f_z,max); |U_i| <= lim_i;
         |b_i - M_i f_ik| <= tlim_i on the stance torque rows; the active keep-out rows (hard)
where the trunk's twist follows single-rigid-body dynamics, x_{k+1} = x_k + B_d (W_k + E_k) + c_d from the measured x_0,
with W_k the net wrench of the forces and, at steps 0 and 1, plus and minus the coupled swing legs' reaction G_i U_i,
and E the swing legs' free response (g at step 0, -g at step 1). The keep-out rows are rebuilt from a rollout of
that model (pose by the trapezoid of the twist), linearized at the solver's guess and tightened by the open-loop tube.

capture() records a closed-loop run's solve() inputs on the reference path (KA.CFG["compiled"] False)."""
import _repro  # noqa: F401
import os, sys, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "controller"), os.path.join(ROOT, "common")]
import numpy as np
import jax.numpy as jnp, qpax
import koopman_admm as KA, consensus_admm as CA
from torque_sim import TorqueSim

NAMES = ("x0", "vd", "wd", "Gs", "f_nom", "Q", "m", "I_body", "dt", "N", "lam", "mu", "fz_max", "torque", "swing_agents")


def capture(kw, ticks, cfg=None, obstacles=None, legs=None):
    """solve()'s inputs at the given control ticks of one closed-loop run on the reference path: a list of
    dict(args (by NAMES), keepout, state (the warm start it was given, a copy), tick)."""
    legs = KA.learn_operators() if legs is None else legs
    kw = dict(kw); obstacles = kw.pop("obstacles", obstacles)
    got, n, so = [], [0], CA.solve
    def rec(*a, **k):
        if n[0] in ticks:
            args = dict(zip(NAMES, a)); args.update({k_: k[k_] for k_ in ("torque", "swing_agents") if k_ in k})
            got.append(dict(args=copy.deepcopy(args), keepout=copy.deepcopy(k.get("keepout")),
                            state=copy.deepcopy(k.get("state")), shift=k.get("shift", 0.0), tick=n[0],
                            cache=copy.deepcopy(k.get("cache"))))
        n[0] += 1
        return so(*a, **k)
    CA.solve = rec
    try:
        KA.run(TorqueSim(control_dt=0.005, obstacles=obstacles), legs, verbose=False,
               cfg=dict(cfg or {}, compiled=False), obstacles=obstacles, **kw)
    finally:
        CA.solve = so
    return got


def admm(c, iters, warm=False):
    """solve() on a captured tick, as the controller calls it: cold (no warm start; keep-out rows linearized at the
    constant-twist guess) or warm (the warm start the controller had). Returns (W_traj (N, 6), state['h'])."""
    a = c["args"]; st = copy.deepcopy(c["state"]) if warm else {}
    W, _ = CA.solve(a["x0"], a["vd"], a["wd"], a["Gs"], a["f_nom"], a["Q"], a["m"], a["I_body"], a["dt"], a["N"],
                    a["lam"], a["mu"], a["fz_max"], a["torque"], a["swing_agents"], iters=iters, state=st,
                    shift=c["shift"], keepout=c["keepout"], cache=c["cache"])
    return W, st["h"]


def guess(c, warm=False):
    """The keep-out rows' linearization point solve() uses: the constant twist from the measured state (cold), or the
    previous plan moved on by `shift` steps (warm)."""
    a, ko = c["args"], c["keepout"]; N, dt = a["N"], a["dt"]
    pose0, x0 = np.asarray(ko["pose0"], float), np.asarray(a["x0"], float)
    xp = c["state"].get("h", {}).get("xp") if warm and c["state"] else None
    if xp is not None and xp.shape == (N, 12):
        ext = np.vstack([xp, 2*xp[-1] - xp[-2]])
        t_ = np.minimum(np.arange(N) + c["shift"], N); i0 = np.minimum(np.floor(t_).astype(int), N - 1)
        fr = (t_ - i0)[:, None]
        return (1 - fr)*ext[i0] + fr*ext[i0 + 1]
    return np.hstack([pose0[None] + dt*np.arange(1, N + 1)[:, None]*x0[None], np.tile(x0, (N, 1))])


def rollout_maps(a):
    """The trunk's [pose, twist] after each step as an affine map of the stacked net wrench W (6N): (Sx (N, 12, 6N),
    xb (N, 12)) with the free response included, by rolling the model forward step by step."""
    N, dt, m = a["N"], a["dt"], a["m"]; L = 4
    Bd = np.zeros((6, 6)); Bd[:3, :3] = dt/m*np.eye(3); Bd[3:, 3:] = dt*np.linalg.inv(a["I_body"])
    cd = np.r_[0.0, 0.0, -dt*9.81, 0.0, 0.0, 0.0]
    sa = a["swing_agents"]; shm = np.asarray(sa["mask"], float)*np.broadcast_to(np.asarray(sa.get("share", 1.0), float), (L,))
    E = np.zeros((N, 6)); eg = (shm[:, None]*np.asarray(sa["g"], float)).sum(0); E[0] += eg; E[1] -= eg
    return Bd, cd, E, shm


def joint_qp(c, warm_rows=False, tol=1e-11):
    """The joint QP's optimum for a captured tick (rows, if any, linearized at guess(c, warm_rows)). Returns dict(f
    (L, N, 3), U (L, n), W (N, 6) the net wrench including the free response, rows (number active), obj)."""
    a = c["args"]; N, L = a["N"], 4
    Bd, cd, E, shm = rollout_maps(a)
    sa = a["swing_agents"]; swm = np.asarray(sa["mask"], float)
    Hs, cs, lims = np.asarray(sa["H"], float), np.asarray(sa["c"], float), np.asarray(sa["lim"], float)
    Gsw = np.asarray(sa["G"], float); n_u = Hs.shape[-1]
    idx = [(i, k) for k in range(N) for i in sorted(a["Gs"][k])]            # stance (foot, step)
    sw = [i for i in range(L) if swm[i] > 0]
    nf, nv = 3*len(idx), 3*len(idx) + n_u*len(sw)
    Wz = np.zeros((6*N, nv))                                               # stacked net wrench = Wz z + E
    for c_, (i, k) in enumerate(idx):
        Wz[6*k:6*k+6, 3*c_:3*c_+3] = a["Gs"][k][i]
    for j, i in enumerate(sw):
        col = slice(nf + n_u*j, nf + n_u*(j + 1))
        Wz[0:6, col] += shm[i]*Gsw[i]; Wz[6:12, col] -= shm[i]*Gsw[i]
    # twists x_1..x_N (after each step) = Tw @ (W + E) + tb
    Tw = np.kron(np.tril(np.ones((N, N))), Bd); tb = np.tile(np.asarray(a["x0"], float), N) + np.kron(np.arange(1, N + 1), cd)
    ref = np.concatenate([np.c_[np.asarray(a["vd"], float), np.asarray(a["wd"], float)]]).reshape(-1)
    Qb = np.kron(np.eye(N), a["Q"])
    off = Tw @ E.reshape(-1) + tb - ref
    P = Wz.T @ Tw.T @ Qb @ Tw @ Wz; q = Wz.T @ Tw.T @ Qb @ off
    fn = np.zeros(nv)
    for c_, (i, k) in enumerate(idx):
        fn[3*c_:3*c_+3] = a["f_nom"][i]
    P[:nf, :nf] += a["lam"]*np.eye(nf); q[:nf] -= a["lam"]*fn[:nf]
    for j, i in enumerate(sw):
        col = slice(nf + n_u*j, nf + n_u*(j + 1))
        P[col, col] += Hs[i]; q[col] += cs[i]
    Gi, hi = [], []
    mu = a["mu"]; Ap = np.array([[1, 0, -mu], [-1, 0, -mu], [0, 1, -mu], [0, -1, -mu], [0, 0, 1.], [0, 0, -1.]])
    for c_, (i, k) in enumerate(idx):
        row = np.zeros((6, nv)); row[:, 3*c_:3*c_+3] = Ap; Gi.append(row); hi += [0, 0, 0, 0, a["fz_max"], 0]
    for j, i in enumerate(sw):
        col = slice(nf + n_u*j, nf + n_u*(j + 1)); row = np.zeros((2*n_u, nv))
        row[:n_u, col] = np.eye(n_u); row[n_u:, col] = -np.eye(n_u); Gi.append(row); hi += list(lims[i]) + list(lims[i])
    tq = a["torque"]; act = np.zeros((L, N))
    for k in range(N):
        for i in a["Gs"][k]:
            act[i, k] = 1.0
    tmask = np.asarray(tq["mask"], float).reshape(L, N)*act
    Mt, bt = np.asarray(tq["M"], float), np.asarray(tq["b"], float)
    tlim = np.broadcast_to(np.asarray(tq["lim"], float), (L, 3))
    for c_, (i, k) in enumerate(idx):
        if tmask[i, k] > 0:                                               # -tlim <= b - M f <= tlim
            row = np.zeros((6, nv)); row[:3, 3*c_:3*c_+3] = -Mt[i]; row[3:, 3*c_:3*c_+3] = Mt[i]
            Gi.append(row); hi += list(tlim[i] - bt[i]) + list(tlim[i] + bt[i])
    n_rows = 0
    if c["keepout"] is not None:
        for (k, coef, lim, on) in reference_rows(c, warm_rows):
            if on:                                    # on Wz z, the wrench without the free response (lim has it)
                Gi.append((coef @ Wz)[None]); hi.append(lim); n_rows += 1
    Gm, hv = np.vstack(Gi), np.asarray(hi, float)
    x = qpax.solve_qp(jnp.asarray(0.5*(P + P.T)), jnp.asarray(q), jnp.zeros((0, nv)), jnp.zeros(0), jnp.asarray(Gm),
                      jnp.asarray(hv), solver_tol=tol)[0]
    z = np.asarray(x)
    f = np.zeros((L, N, 3)); U = np.zeros((L, n_u))
    for c_, (i, k) in enumerate(idx):
        f[i, k] = z[3*c_:3*c_+3]
    for j, i in enumerate(sw):
        U[i] = z[nf + n_u*j:nf + n_u*(j + 1)]
    W = (Wz @ z).reshape(N, 6) + E
    return dict(f=f, U=U, W=W, rows=n_rows, obj=float(0.5*z @ P @ z + q @ z), max_violation=float((Gm @ z - hv).max()))


def reference_rows(c, warm=False):
    """The keep-out rows (step k, coefficient on the stacked net wrench without the free response, limit, active),
    rebuilt by brute force: the rollout of the trapezoid pose map, the tangent half-space of each obstacle and body
    sphere at the guess, the open-loop tube of the wrench disturbance and initial-state error, the activation rule."""
    a, ko = c["args"], {**CA.KEEPOUT_DEFAULTS, **c["keepout"]}; N, dt = a["N"], a["dt"]
    Bd, cd, E, _ = rollout_maps(a)
    x0 = np.asarray(a["x0"], float)
    Sx, xb = np.zeros((N, 12, 6*N)), np.zeros((N, 12))
    tw_b, tw_S, po_b, po_S = x0.copy(), np.zeros((6, 6*N)), np.asarray(ko["pose0"], float).copy(), np.zeros((6, 6*N))
    for k in range(N):
        tw_S1 = tw_S.copy(); tw_S1[:, 6*k:6*k+6] += Bd; tw_b1 = tw_b + cd + Bd @ E[k]
        po_S, po_b = po_S + dt*0.5*(tw_S + tw_S1), po_b + dt*0.5*(tw_b + tw_b1)
        tw_S, tw_b = tw_S1, tw_b1
        Sx[k, :6], Sx[k, 6:], xb[k, :6], xb[k, 6:] = po_S, tw_S, po_b, tw_b
    xbar = guess(c, warm)
    EW = np.r_[ko["sigma_f"]*np.ones(3), ko["sigma_t"]*np.ones(3)]
    E0 = np.r_[ko["sigma_p0"]*np.ones(6), ko["sigma_v0"]*np.ones(6)]
    obs, bod = np.asarray(ko["obstacles"], float).reshape(-1, 5), np.asarray(ko["bodies"], float).reshape(-1, 4)
    rows = []
    for k in range(N):
        psi = xbar[k, 5]; Rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1.]])
        Psi0 = np.zeros((12, 12)); Psi0[:6, :6] = np.eye(6); Psi0[:6, 6:] = dt*(k + 1)*np.eye(6); Psi0[6:, 6:] = np.eye(6)
        for o in obs:
            for b in bod:
                rw = Rz @ b[:3]; msk = np.array([1, 1, 0.]) if o[4] > 0.5 else np.ones(3)
                dv = (xbar[k, :3] + rw - o[:3])*msk; nrm = dv/(np.linalg.norm(dv) + 1e-9)
                arm = np.cross(rw, nrm)*np.array([1., 1., 0.])
                cr = np.r_[-nrm, -arm, np.zeros(6)]
                h = -nrm @ o[:3] - o[3] - b[3] + nrm @ rw
                tube = sum(np.linalg.norm((cr @ Sx[k][:, 6*j:6*j+6])*EW) for j in range(N))
                tube += np.linalg.norm((cr @ Psi0)*E0) + ko["margin"]
                on = bool((h - tube - cr @ xbar[k]) < ko["act_dist"]) and (k > 0 or bool(ko["k0"]))
                rows.append((k, cr @ Sx[k], h - tube - cr @ xb[k], on))
    return rows


def srb_plan(W, a, pose0):
    """The single-rigid-body rollout of the net wrench W (N, 6) from the measured twist and pose: (N, 12) [pose,
    twist] after each step, the pose by the trapezoid of the twist."""
    N, dt = a["N"], a["dt"]; Bd, cd, _, _ = rollout_maps(a)
    tw, po, out = np.asarray(a["x0"], float).copy(), np.asarray(pose0, float).copy(), []
    for k in range(N):
        tw1 = tw + Bd @ W[k] + cd; po = po + dt*0.5*(tw + tw1); tw = tw1
        out.append(np.r_[po, tw])
    return np.array(out)
