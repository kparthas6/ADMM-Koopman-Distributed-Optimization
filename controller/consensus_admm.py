"""The one optimization the controller solves every tick (koopman_admm.run, compiled_tick.Program; MATH.md): a
consensus ADMM over every leg and the trunk across an N-step horizon.

Agents:
  stance feet   for each foot i and step k in its stance, the force f_ik in its friction pyramid, and while the leg is
                in stance now (rows gated per tick), the joint-torque box |b_i - M_i f_ik| <= tlim_i through a torque
                copy t_ik (M_i = J_i' R', b_i the leg's feedforward torque, so t is the stance torque the force needs)
  swing legs    for each swing leg i, its torque plan U_i (on top of the bias torque) on its Koopman model under its
                own cost 1/2 U'H_iU + c_i'U, |U| <= lim_i; the reaction its planned joint accelerations put on the
                trunk, the equivalent wrench G_i U_i + g_i, enters the shared sum at step 0 and its negative at step 1
                (the legs' momentum is returned); share_i = 0 leaves a leg's plan out of the sum (solved alone)
  trunk         the tracking cost on the trunk's twist predicted by single-rigid-body dynamics from the net wrench
                at each step (the shared sum of the agents' copies), and, with obstacles, keep-out rows on its
                predicted pose (linearized, tightened, soft with an exact penalty; their copies are updated with the
                agents, so the iteration keeps two blocks)

Each agent's update is exact: the pyramid by active-set enumeration (pyramid.py), with the torque copies beside the
shared update; a swing plan through its fixed Hessian K_i = H_i + 2 rho share_i G_i'G_i, by K_i^-1 when inside the
box and box_qp.exact_box otherwise. The shared update is one linear solve per iteration, its factorization from a
cache (yaw_factor: in the trunk's yaw frame the matrix depends only on how many agents share each step); keep-out rows
change the matrix every tick, so with them it is factored once per tick. The fixed point is the joint QP's optimum
(tests/test_joint_qp.py). The call returns every leg's joint torque: stance b_i - M_i f_i0, swing b_i + U_i[:3].

solve() is the NumPy entry (the reference path around the call); compiled_tick.py builds the same packed input
inside one compiled program."""
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from functools import partial
import pyramid as PY
import box_qp as BQ


KEEPOUT_DEFAULTS = dict(sigma_f=20.0, sigma_t=3.0, sigma_p0=0.0, sigma_v0=0.0, margin=0.0, act_dist=0.30,
                        k0=False, lmax=1e5)


@jax.jit
def _yaw_factorization(n_k, I_body, Q, m, dt, rho_in):
    """The shared step's factorization in the trunk's yaw frame (cache; _h_core), a function of the agents per step
    n_k alone, everything else being constant: there B_d = blockdiag(dt/m I, dt I_body^-1) does not turn with the
    trunk, and Q (yaw-invariant, yaw_factor) neither. (Q_W N_k + rho I)^-1, with rho (tr(Q_W) in closed form) and B_d,
    which the tick uses with it."""
    N = n_k.shape[0]
    Bd = jnp.zeros((6, 6)).at[0:3, 0:3].set(dt/m*jnp.eye(3)).at[3:6, 3:6].set(dt*jnp.linalg.inv(I_body))
    rho = jnp.where(rho_in > 0, rho_in, 0.1*(0.5*N*(N + 1))*jnp.trace(Bd.T @ Q @ Bd)/(6*N))
    S_w = jnp.kron(jnp.tril(jnp.ones((N, N))), Bd)
    QW = S_w.T @ jnp.kron(jnp.eye(N), Q) @ S_w
    Md = jnp.linalg.inv(QW @ jnp.kron(jnp.diag(n_k), jnp.eye(6)) + rho*jnp.eye(6*N))
    return dict(n_k=n_k, rho=rho, Bd=Bd, Md=Md)


_FACTORS = {}                                                  # yaw_factor's cache: settings and n_k -> factorization


def yaw_invariant(Q):
    """Whether the tracking weight Q (6 x 6, on [v, w] in world axes) is unchanged by every rotation about z, as the
    yaw frame needs: Ty Q Ty' = Q for Ty = blockdiag(Rz, Rz) (e.g. equal x and y weights, equal roll and pitch)."""
    Q = np.asarray(Q, float)
    for a in (0.3, 1.1, 2.0):
        c, s_ = np.cos(a), np.sin(a); Rz = np.array([[c, -s_, 0.], [s_, c, 0.], [0., 0., 1.]])
        Ty = np.kron(np.eye(2), Rz)
        if np.abs(Ty @ Q @ Ty.T - Q).max() > 1e-12*np.abs(Q).max():
            return False
    return True


def yaw_factor(const, n_k):
    """The shared step's factorization for the agents per step n_k (N,), from the cache, built on a miss:
    const as returned by factor_settings. Deterministic: the same n_k gives the same arrays, cached or not."""
    n_k = np.asarray(n_k, float)
    key = (const[0], n_k.tobytes())
    f = _FACTORS.get(key)
    if f is None:
        Ib, Qa, m, dt, rho_in = const[1]
        f = _FACTORS[key] = _yaw_factorization(jnp.asarray(n_k), Ib, Qa, m, dt, rho_in)
    return f


def factor_settings(I_body, Q, m, dt, rho_in=-1.0):
    """yaw_factor's constant part (a hashable key and the arrays), checked once: Q must be yaw-invariant."""
    if not yaw_invariant(Q):
        raise ValueError("the cached factorization needs a tracking weight Q unchanged by rotations about z "
                         "(yaw_invariant)")
    Ib, Qa = np.asarray(I_body, float), np.asarray(Q, float)
    key = (Ib.tobytes(), Qa.tobytes(), float(m), float(dt), float(rho_in))
    return (key, (jnp.asarray(Ib), jnp.asarray(Qa), jnp.float64(m), jnp.float64(dt), jnp.float64(rho_in)))


def agents_per_step(act, swm, share):
    """n_k: the agents sharing each step's wrench, the stance feet (act (L, N)) and, at steps 0 and 1, the coupled
    swing legs (swm * share), as _h_core counts them."""
    act = np.asarray(act, float); s = (np.asarray(swm, float)*np.broadcast_to(np.asarray(share, float), swm.shape)).sum()
    n = act.sum(0); n[0] += s; n[1] += s
    return n


@partial(jax.jit, static_argnums=(2, 3, 4, 5, 6))
def _h_core(packed, iters, N, L, NO, NB, nsw, fac=None, Rz=None):
    """The ADMM on a packed input (layout: solve()); N horizon steps, L legs, NO obstacles x NB body spheres of
    keep-out rows, nsw = 3 x the swing model's steps (a swing plan's length). Runs `iters` iterations (or until no
    part of the iterate moves more than tol) from the given warm start.

    Without keep-out rows the shared step is solved in the trunk's yaw frame (Rz: the yaw rotation, world =
    blockdiag(Rz, Rz) @ yaw frame), where its matrix depends on the agents per step n_k alone, with its factorization
    (Q_W N_k + rho I)^-1 from the cache (fac, yaw_factor). Per tick only the linear terms are formed, in O(N); per
    iteration the step is one (6N)^2 product. With keep-out rows (fac None) the matrix is built and factored here."""
    if bool(NO*NB) == (fac is not None) or (fac is not None and Rz is None):
        raise ValueError("ticks without keep-out rows take the cached factorization (fac, Rz); with rows it is built")
    o = [0]
    def take(k, shape=None):
        v = jax.lax.dynamic_slice(packed, (o[0],), (k,)); o[0] += k
        return v.reshape(shape) if shape else v
    x0 = take(6); vref = take(3*N, (N, 3)); wref = take(3*N, (N, 3))
    I_body = take(9, (3, 3)); Q = take(36, (6, 6)); caps = take(L)
    fnom = take(3*L, (L, 3)); act = take(L*N, (L, N)); G = take(18*L*N, (L, N, 6, 3))
    f0 = take(3*L*N, (L, N, 3)); l0 = take(6*L*N, (L, N, 6))
    m, dt, lam, mu, fz_max, rho_in, relax, tol = [take(1)[0] for _ in range(8)]
    swm = take(L); share = take(L); Hs = take(L*nsw*nsw, (L, nsw, nsw)); cs = take(L*nsw, (L, nsw))   # swing agents
    lims = take(L*nsw, (L, nsw)); Gsw = take(L*6*nsw, (L, 6, nsw)); gsw = take(L*6, (L, 6))
    Usw0 = take(L*nsw, (L, nsw)); lsw0 = take(L*12, (L, 2, 6))
    shm = swm*share                                               # agents in the shared sum (share per leg)
    g = jnp.array([0., 0., 9.81])
    Bd = jnp.zeros((6, 6)).at[0:3, 0:3].set(dt/m*jnp.eye(3)).at[3:6, 3:6].set(dt*jnp.linalg.inv(I_body))
    cd = jnp.concatenate([-dt*g, jnp.zeros(3)])
    if not NO*NB:                                                 # the shared step in the yaw frame, cached
        if N == 1:
            raise ValueError("the swing agents' reaction needs N >= 2")
        Ty = jnp.zeros((6, 6), packed.dtype).at[0:3, 0:3].set(Rz).at[3:6, 3:6].set(Rz)   # world = Ty @ yaw frame
        rho, Bd, Md = fac["rho"], fac["Bd"], fac["Md"]           # rows of row arrays: world V = V_y Ty'
        R = 0
        kk = jnp.arange(N)
        x0y = x0 @ Ty; egy = (shm[:, None]*gsw).sum(0) @ Ty       # cd is along z: the same in both frames
        refy = jnp.concatenate([vref, wref], axis=1) @ Ty
        basey = (x0y[None] + (kk[:, None] + 1.0)*cd[None]).at[0].add(Bd @ egy)   # twists with no copies
        rcum = lambda x: jnp.cumsum(x[::-1], 0)[::-1]
        qWy = rcum((basey - refy) @ Q.T) @ Bd                     # S_w' Qbar (base - ref), by a reverse running sum

        def shared(A_):                                           # d = Ty Md (Q_W A + q_W), Q_W A by running sums
            Ay = A_ @ Ty
            rhs = rcum(jnp.cumsum(Ay @ Bd.T, 0) @ Q.T) @ Bd + qWy
            return (Md @ rhs.reshape(-1)).reshape(N, 6) @ Ty.T
    else:
        S_w = jnp.kron(jnp.tril(jnp.ones((N, N))), Bd)
        base = (x0[None] + (jnp.arange(1, N+1)[:, None])*cd[None]).reshape(-1)
        base = base.at[0:6].add(Bd @ (shm[:, None]*gsw).sum(0))       # the free-response reaction: step 0, returned at 1
        if N == 1:
            raise ValueError("the swing agents' reaction needs N >= 2")
        ref = jnp.concatenate([vref, wref], axis=1).reshape(-1)
        Qbar = jnp.kron(jnp.eye(N), Q)
        QW = S_w.T @ Qbar @ S_w; qW = S_w.T @ Qbar @ (base - ref)
        rho = jnp.where(rho_in > 0, rho_in, 0.1*jnp.trace(QW)/(6*N))
        R = NO*NB                                                     # keep-out rows (NO obstacles x NB body spheres)
        pose0 = take(6); xbar = take(12*N, (N, 12)); obs = take(5*NO, (NO, 5)); bod = take(4*NB, (NB, 4))
        sF, sT, sp0, sv0, margin, act_d, k0, lmax = [take(1)[0] for _ in range(8)]
        lamc0 = take(N*R, (N, R))
        kk = jnp.arange(N)
        S_p = dt*jnp.kron(jnp.tril(kk[:, None] - kk[None, :] + 0.5), Bd)   # pose = trapezoid of the ZOH twist
        tri = jnp.kron(jnp.tril(jnp.ones((N, N))) - 0.5*jnp.eye(N), jnp.eye(6))
        pb = jnp.tile(pose0, N) + dt*(0.5*jnp.tile(x0, N) + tri @ base)
        S_x = jnp.concatenate([S_p.reshape(N, 6, 6*N), S_w.reshape(N, 6, 6*N)], axis=1)   # x_{k+1} = S_x[k] W + xb[k]
        xb = jnp.concatenate([pb.reshape(N, 6), base.reshape(N, 6)], axis=1)
        # g = r_obs + r_body - ||p + R r_body - c|| <= 0, linearized at the predicted pose xbar (tangent
        # half-space: conservative for any normal, in body-point space). Roll and pitch enter through
        # R ~ (I + skew([Theta_x, Theta_y, 0])) Rz(yaw_bar), about zero; yaw is held at the predicted
        # yaw_bar, so the plan cannot turn the trunk to creep closer (it did, and fell, held at a wall).
        cps, sps, z_ = jnp.cos(xbar[:, 5]), jnp.sin(xbar[:, 5]), jnp.zeros(N)
        Rz = jnp.stack([jnp.stack([cps, -sps, z_], -1), jnp.stack([sps, cps, z_], -1),
                        jnp.stack([z_, z_, z_ + 1.0], -1)], -2)
        r_w = jnp.einsum('kab,jb->kja', Rz, bod[:, 0:3])[:, None]           # (N, 1, NB, 3) body sphere offsets
        mask = jnp.where(obs[:, 4:5] > 0.5, jnp.array([1., 1., 0.]), 1.0)[None, :, None]   # cylinders: xy only
        dvec = (xbar[:, None, None, 0:3] + r_w - obs[None, :, None, 0:3])*mask
        n = dvec/(jnp.sqrt((dvec*dvec).sum(-1)) + 1e-9)[..., None]
        arm = jnp.cross(r_w, n)*jnp.array([1., 1., 0.])                   # roll/pitch lever arms only
        Crow = jnp.concatenate([-n, -arm, jnp.zeros(n.shape[:-1] + (6,))], -1).reshape(N, R, 12)
        hrow = (-(n*obs[None, :, None, 0:3]).sum(-1) - obs[None, :, None, 3] - bod[None, None, :, 3]
                + (n*r_w).sum(-1)).reshape(N, R)
        # GPU-SLS tightening (get_betas / get_constraint_tightenings) with the open-loop response:
        # h = sum_j ||row . dx_{k+1}/dW_j . E_W||_2 + ||row . dx_{k+1}/dx_0 . E_0||_2, ||w_j||_2 <= 1
        EW = jnp.concatenate([sF*jnp.ones(3), sT*jnp.ones(3)])
        CS = jnp.einsum('krx,kxjw->krjw', Crow, S_x.reshape(N, 12, N, 6))*EW
        Cp, Cv = Crow[..., 0:6], Crow[..., 6:12]
        C0 = jnp.concatenate([sp0*Cp, sv0*(dt*(kk[:, None, None] + 1.0)*Cp + Cv)], -1)
        h_ct = jnp.sqrt((CS*CS).sum(-1)).sum(-1) + jnp.sqrt((C0*C0).sum(-1)) + margin
        slack = hrow - h_ct - (Crow*xbar[:, None, :]).sum(-1)
        on = (slack < act_d).astype(packed.dtype).at[0].multiply(k0)       # far rows and (by default) k = 0 off
        C_W = jnp.einsum('krx,kxw->krw', Crow, S_x).reshape(N*R, 6*N)
        hW = (hrow - h_ct - jnp.einsum('krx,kx->kr', Crow, xb)).reshape(-1)
        onv = on.reshape(-1)
        rc = onv*rho/jnp.maximum((C_W*C_W).sum(1), 1e-30)                # row penalties at the curvature's scale
        rcs = jnp.where(rc > 0, rc, 1.0); kap = lmax/rcs
        CtR = C_W.T*rc[None, :]
        QWc = QW + C_W.T @ (rc[:, None]*C_W)
        n_k = act.sum(0)
        n_k = n_k.at[0].add(shm.sum()).at[1].add(shm.sum())
        Nk = jnp.kron(jnp.diag(n_k), jnp.eye(6))
        Md = jnp.linalg.inv(QWc @ Nk + rho*jnp.eye(6*N))                # QW Nk, not Nk QW
    GtG = jnp.einsum('lkab,lkac->lkbc', G, G)
    P = lam*jnp.eye(3)[None, None] + rho*GtG
    Mt = take(9*L, (L, 3, 3)); bt = take(3*L, (L, 3)); tlim = take(3*L, (L, 3)); tmask = take(L*N, (L, N))   # torque box
    t0 = take(3*L*N, (L, N, 3)); u0 = take(3*L*N, (L, N, 3)); tscale = take(1)[0]
    MtM = jnp.einsum('lab,lac->lbc', Mt, Mt)
    rt = tmask*act*tscale*rho*jnp.trace(GtG, axis1=2, axis2=3)/jnp.maximum(jnp.trace(MtM, axis1=1, axis2=2), 1e-12)[:, None]
    P = P + rt[:, :, None, None]*MtM[:, None]
    tm_ = (rt > 0)[:, :, None]
    P = jnp.where(act[:, :, None, None] > 0, P, jnp.eye(3)[None, None])
    GtGs = jnp.einsum('lan,lam->lnm', Gsw, Gsw)                   # swing agents' fixed operators, per tick
    Ks = Hs + ((2.0*rho)*share)[:, None, None]*GtGs
    Ks = jnp.where(swm[:, None, None] > 0, Ks, jnp.eye(nsw)[None])
    Ksinv = jnp.linalg.inv(Ks)

    def swing_update(gl):                                         # argmin 1/2 U'KU + gl'U, |U| <= lim, per leg:
        U0 = -jnp.einsum('lnm,lm->ln', Ksinv, gl)                 # K^-1 when inside the box, else qpax (float64)
        viol = (swm > 0) & jnp.any(jnp.abs(U0) > lims, axis=1)
        U = jax.lax.cond(jnp.any(viol),                           # the exact solve only when some leg needs it
                         lambda: jnp.where(viol[:, None], jax.vmap(BQ.exact_box)(Ks, gl, lims), U0),
                         lambda: U0)
        return U*swm[:, None]

    def swing_contrib(U):                                         # (L, 2, 6): + at step 0, - at step 1
        w = jnp.einsum('lan,ln->la', Gsw, U)
        return jnp.stack([w, -w], 1)

    capsSN = jnp.repeat(caps[:, None], N, axis=1).reshape(-1)
    pre = PY.factor(P.reshape(-1, 3, 3), mu, capsSN)
    m_ = act[:, :, None]

    def body(_, carry):
        f, l, s = carry[:3]
        gv = (lam*fnom[:, None, :] + rho*jnp.einsum('lkab,lka->lkb', G, s - l)) * m_
        Usw, ssw, lsw = carry[-5:-2]
        v_sw = ssw - lsw
        Usw = swing_update(cs - (rho*share)[:, None]*jnp.einsum('lan,la->ln', Gsw, v_sw[:, 0] - v_sw[:, 1]))
        c_sw = (relax*swing_contrib(Usw) + (1.0 - relax)*ssw)*shm[:, None, None]
        a_sw = (c_sw + lsw)*shm[:, None, None]
        tq, uq = carry[-2:]
        gv = gv + rt[:, :, None]*jnp.einsum('lba,lkb->lka', Mt, bt[:, None] - tq - uq)
        f = PY.solve(pre, gv.reshape(-1, 3)).reshape(f.shape) * m_
        Mf_r = relax*jnp.einsum('lab,lkb->lka', Mt, f) + (1.0 - relax)*(bt[:, None] - tq)   # torque copies, the
        tq = jnp.where(tm_, jnp.clip(bt[:, None] - Mf_r - uq, -tlim[:, None], tlim[:, None]), 0.0)   # same relaxation
        uq = jnp.where(tm_, uq + Mf_r + tq - bt[:, None], 0.0)
        tqu = (tq, uq)
        Gf = jnp.einsum('lkab,lkb->lka', G, f)
        Gf_r = (relax*Gf + (1.0 - relax)*s) * m_                     # over-relaxation, same fixed point
        a = (Gf_r + l) * m_
        A_ = a.sum(0)
        A_ = A_.at[0].add(a_sw[:, 0].sum(0)).at[1].add(a_sw[:, 1].sum(0))
        if not R:
            d = shared(A_)
        else:                                                     # row copies y, updated with f (one block)
            rhs = QWc @ A_.reshape(-1) + qW
            muc, zc = carry[3:5]
            v_ = zc + muc
            y = jnp.minimum(v_, hW) + jnp.maximum(v_ - hW - kap, 0.0)      # prox of the exact penalty lmax*max(0, .)
            y_r = relax*y + (1.0 - relax)*zc
            rhs = rhs + CtR @ (muc - y_r)
            d = (Md @ rhs).reshape(N, 6)
        s = (a - d[None]) * m_
        l = (l + Gf_r - s) * m_
        ssw = (a_sw - d[None, 0:2])*shm[:, None, None]
        lsw = (lsw + c_sw - ssw)*shm[:, None, None]
        swu = (Usw, ssw, lsw)
        if R:
            S_ = s.sum(0)
            S_ = S_.at[0].add(ssw[:, 0].sum(0)).at[1].add(ssw[:, 1].sum(0))
            zc = C_W @ S_.reshape(-1)
            return (f, l, s, (muc + zc - y_r)*onv, zc) + swu + tqu
        return (f, l, s) + swu + tqu

    def moving(c):
        return (c[0] < iters) & (c[-1] > tol)

    def step(c):
        n, inner = c[0], c[1:-1]
        new = body(n, inner)
        (f, l, s), (f1, l1, s1) = inner[:3], new[:3]
        res = jnp.maximum(jnp.abs(f1 - f).max(), jnp.maximum(jnp.abs(s1 - s).max(), jnp.abs(l1 - l).max()))
        if R:
            res = jnp.maximum(res, jnp.abs(CtR @ (new[3] - inner[3])).max()/rho)
        res = jnp.maximum(res, jnp.maximum(jnp.abs(new[-2] - inner[-2]).max(), jnp.abs(new[-1] - inner[-1]).max()))
        for j in range(-5, -2):
            res = jnp.maximum(res, jnp.abs(new[j] - inner[j]).max())
        return (n + 1, *new, res)

    s0 = jnp.einsum('lkab,lkb->lka', G, f0) * m_
    ssw0 = swing_contrib(Usw0*swm[:, None])*shm[:, None, None]
    S0_ = lambda: s0.sum(0).at[0].add(ssw0[:, 0].sum(0)).at[1].add(ssw0[:, 1].sum(0))
    extra = (jnp.where(rc > 0, lamc0.reshape(-1)/rcs, 0.0), C_W @ S0_().reshape(-1)) if R else ()
    extra = extra + (Usw0*swm[:, None], ssw0, lsw0*shm[:, None, None])
    extra = extra + (jnp.where(tm_, jnp.clip(t0, -tlim[:, None], tlim[:, None]), 0.0), jnp.where(tm_, u0, 0.0))
    n, f, l, s, *rest = jax.lax.while_loop(moving, step, (jnp.int32(0), f0, l0, s0, *extra,
                                                          jnp.asarray(jnp.inf, packed.dtype)))
    W_traj = (jnp.einsum('lkab,lkb->lka', G, f) * m_).sum(0)
    tq_out = [rest[-3].reshape(-1), rest[-2].reshape(-1)]            # rest ends with the residual
    Usw, ssw, lsw = rest[-6], rest[-5], rest[-4]
    wsw = swing_contrib(Usw)*shm[:, None, None]
    W_traj = W_traj.at[0].add(wsw[:, 0].sum(0) + (shm[:, None]*gsw).sum(0)).at[1].add(
        wsw[:, 1].sum(0) - (shm[:, None]*gsw).sum(0))
    st0 = act[:, 0][:, None]
    tau = st0*(bt - jnp.einsum('lab,lb->la', Mt, f[:, 0])) + swm[:, None]*(bt + Usw[:, :3]) \
        + (1.0 - st0 - swm[:, None])*bt
    tq_out = tq_out + [Usw.reshape(-1), ssw.reshape(-1), lsw.reshape(-1), tau.reshape(-1)]
    if R:                                                         # the plan: xb already holds the free response
        Wc = W_traj.at[0].add(-(shm[:, None]*gsw).sum(0)).at[1].add((shm[:, None]*gsw).sum(0))   # (base), so the
        xp = jnp.einsum('kxw,w->kx', S_x, Wc.reshape(-1)) + xb    # copies' sum goes through S_x, not W_traj
        return jnp.concatenate([W_traj.reshape(-1), f.reshape(-1), l.reshape(-1), rc*rest[0], onv,
                                xp.reshape(-1)] + tq_out + [n.astype(packed.dtype)[None]])
    return jnp.concatenate([W_traj.reshape(-1), f.reshape(-1), l.reshape(-1)] + tq_out + [n.astype(packed.dtype)[None]])


def solve(x0, v_des_seq, w_des_seq, Gs_seq, f_nom, Q, m, I_body, dt, N, lam, mu, fz_max, torque, swing_agents,
          rho=None, iters=40, state=None, relax=1.6, shift=0.0, tol=0.0, n_legs=4, keepout=None, cache=None):
    """One solve from NumPy inputs. Gs_seq[k] = {i: G_ik}, the grasp maps of the feet in stance at step k; f_nom the
    force regularization's target; Q the trunk tracking weight on the predicted twist [v, w] (world axes) against
    [v_des, w_des]; m, I_body the single rigid body; dt, N the horizon; lam the force regularization; mu and fz_max
    the pyramid. Returns the net wrench trajectory (N, 6) and {i: force trajectory (N, 3)}.

    torque: dict(M (L, 3, 3), b (L, 3), lim (L, 3), mask (L, N), scale): the stance joint-torque box for the steps
    with mask 1 (and in stance); `scale` sets its penalty relative to the force block's.
    swing_agents: dict(mask (L,), H (L, n, n), c (L, n), lim (L, n), G (L, 6, n), g (L, 6), share (a number or (L,))):
    the swing legs (mask 1) as agents (module docstring).
    keepout (optional): dict(pose0, obstacles, bodies, ...): for every step, obstacle (rows [cx, cy, cz, r,
    cylinder]) and body sphere (rows [bx, by, bz, r_b], trunk frame) the constraint ||p_k + R_k b - c|| >= r_obs + r_b,
    linearized at the previous tick's predicted pose and tightened by the open-loop tube of a wrench disturbance
    (sigma_f N, sigma_t N m per step) and an initial-state error (sigma_p0, sigma_v0), plus `margin`; rows clear of
    their tube by more than act_dist m, and the k = 0 rows unless k0, are off; soft with the exact penalty lmax.
    pose0 = [p, Theta] (world position, small-angle attitude with absolute yaw).
    cache (needed without keep-out rows): dict(Rz, I_body), the trunk's yaw rotation and body-frame inertia (I_body
    above is in world axes), for the shared step's factorization from yaw_factor's cache.

    `state` (a dict the caller keeps) carries the primal and dual iterates across ticks: each step warm-starts from
    the same step of the previous solve if the contact pattern there is unchanged, else from the next old step
    (`shift` > 0: time since the previous solve, in horizon steps) if that one matches; a swing plan from the last
    one moved on by a model step. state['h'] then holds f, l, act, iters; t, u, tmask (torque copies, duals); Usw,
    ssw, lsw, swm (the plans, their copies and duals); tau (L, 3), every leg's joint torque (the controller's output);
    with keep-out rows also lamc (row multipliers), on (active rows), xp (N, 12) the predicted [p, Theta, v, w]."""
    L = n_legs
    legs = sorted({i for k in range(N) for i in Gs_seq[k]})
    act = np.zeros((L, N)); G = np.zeros((L, N, 6, 3)); fn = np.zeros((L, 3))
    for k in range(N):
        for i in Gs_seq[k]:
            act[i, k] = 1.0; G[i, k] = Gs_seq[k][i]
    for i in legs:
        fn[i] = f_nom[i]
    prev = state.get('h') if isinstance(state, dict) else None
    fnT = np.repeat(fn[:, None, :], N, axis=1)
    src = None
    if prev is not None and prev['f'].shape == (L, N, 3):
        pa, k = prev['act'], np.arange(N)
        nx = np.minimum(k + int(np.ceil(shift)), N - 1)
        src = np.where((pa == act).all(0), k, np.where((pa[:, nx] == act).all(0), nx, k))
        keep = (act*pa[:, src])[:, :, None]
        f0 = act[:, :, None]*(keep*prev['f'][:, src] + (1 - keep)*fnT)
        l0 = keep*prev['l'][:, src]
    else:
        f0 = act[:, :, None]*fnT
        l0 = np.zeros((L, N, 6))
    packed = np.concatenate([np.asarray(x0, float).ravel(), np.asarray(v_des_seq, float).ravel(),
                             np.asarray(w_des_seq, float).ravel(), np.asarray(I_body, float).ravel(),
                             np.asarray(Q, float).ravel(), np.full(L, float(fz_max)), fn.ravel(), act.ravel(),
                             G.ravel(), f0.ravel(), l0.ravel(),
                             [m, dt, lam, mu, fz_max, rho if rho is not None else -1.0, relax, tol]])
    sa = swing_agents; swm = np.asarray(sa['mask'], float).reshape(L); Hs = np.asarray(sa['H'], float)
    SW = Hs.shape[-1]
    U0, l0s = np.zeros((L, SW)), np.zeros((L, 2, 6))
    if prev is not None and prev.get('Usw') is not None and prev['Usw'].shape == (L, SW):
        was = prev['swm'] > 0                                    # a swing agent last tick: its plan one step on
        U0[was] = np.concatenate([prev['Usw'][was, 3:], prev['Usw'][was, -3:]], 1)
        l0s[was] = prev['lsw'][was]
    U0 *= swm[:, None]; l0s *= swm[:, None, None]
    share = np.broadcast_to(np.asarray(sa.get('share', 1.0), float), (L,))   # a number, or one per leg
    packed = np.concatenate([packed, swm, share, Hs.ravel(), np.asarray(sa['c'], float).ravel(),
                             np.asarray(sa['lim'], float).ravel(), np.asarray(sa['G'], float).ravel(),
                             np.asarray(sa['g'], float).ravel(), U0.ravel(), l0s.ravel()])
    NO = NB = 0
    if keepout is not None:
        ko = {**KEEPOUT_DEFAULTS, **keepout}
        obs = np.asarray(ko['obstacles'], float).reshape(-1, 5); bod = np.asarray(ko['bodies'], float).reshape(-1, 4)
        NO, NB = len(obs), len(bod); R = NO*NB
        pose0 = np.asarray(ko['pose0'], float); x0f = np.asarray(x0, float)
        xp = prev.get('xp') if prev is not None else None
        if xp is not None and xp.shape == (N, 12):               # previous plan, moved on by `shift` steps
            ext = np.vstack([xp, 2*xp[-1] - xp[-2]]) if N > 1 else np.vstack([xp, xp])
            t_ = np.minimum(np.arange(N) + shift, N); i0 = np.minimum(np.floor(t_).astype(int), N - 1)
            fr = (t_ - i0)[:, None]
            xbar = (1 - fr)*ext[i0] + fr*ext[i0 + 1]
        else:                                                    # constant twist from the measured state
            xbar = np.hstack([pose0[None] + dt*np.arange(1, N + 1)[:, None]*x0f[None], np.tile(x0f, (N, 1))])
        lamc0 = np.zeros((N, R))
        if src is not None and prev.get('lamc') is not None and prev['lamc'].shape == (N, R):
            lamc0 = prev['lamc'][src]
        packed = np.concatenate([packed, pose0, xbar.ravel(), obs.ravel(), bod.ravel(),
                                 [ko['sigma_f'], ko['sigma_t'], ko['sigma_p0'], ko['sigma_v0'], ko['margin'],
                                  ko['act_dist'], float(ko['k0']), ko['lmax']], lamc0.ravel()])
    tmask = np.asarray(torque['mask'], float).reshape(L, N)*act
    t0 = np.asarray(torque['b'], float)[:, None] - np.einsum('lab,lkb->lka', np.asarray(torque['M'], float), f0)
    u0 = np.zeros((L, N, 3))                                     # cold: the torques the initial forces need
    if src is not None and prev.get('t') is not None and prev['t'].shape == (L, N, 3):
        keep = (tmask*prev['tmask'][:, src])[:, :, None]       # steps whose torque copy was held last tick
        t0, u0 = keep*prev['t'][:, src] + (1 - keep)*t0, keep*prev['u'][:, src]
    packed = np.concatenate([packed, np.asarray(torque['M'], float).ravel(), np.asarray(torque['b'], float).ravel(),
                             np.broadcast_to(np.asarray(torque['lim'], float), (L, 3)).ravel(), tmask.ravel(),
                             t0.ravel(), u0.ravel(), [float(torque.get('scale', 1.0))]])
    if not NO*NB:                                               # the factorization for this tick's agents per step
        if cache is None:
            raise ValueError("without keep-out rows solve() needs cache=dict(Rz, I_body) (the trunk's yaw frame)")
        const = factor_settings(cache["I_body"], Q, m, dt, rho if rho is not None else -1.0)
        fac = yaw_factor(const, agents_per_step(act, swm, share))
        out = np.asarray(_h_core(packed, np.int32(iters), N, L, NO, NB, SW, fac, jnp.asarray(cache["Rz"], float)))
    else:
        out = np.asarray(_h_core(packed, np.int32(iters), N, L, NO, NB, SW))   # NumPy inputs go straight to the call
    nf = 6*N + 3*L*N; nl = nf + 6*L*N
    W = out[:6*N].reshape(N, 6); f = out[6*N:nf].reshape(L, N, 3); l = out[nf:nl].reshape(L, N, 6)
    if isinstance(state, dict):
        state['h'] = dict(f=f, l=l, act=act, iters=int(out[-1]))
        o = nl
        if NO*NB:
            R = NO*NB
            state['h'].update(lamc=out[nl:nl + N*R].reshape(N, R), on=out[nl + N*R:nl + 2*N*R].reshape(N, R),
                              xp=out[nl + 2*N*R:nl + 2*N*R + 12*N].reshape(N, 12))
            o = nl + 2*N*R + 12*N
        state['h'].update(t=out[o:o + 3*L*N].reshape(L, N, 3), u=out[o + 3*L*N:o + 6*L*N].reshape(L, N, 3),
                          tmask=tmask)
        o += 6*L*N
        state['h'].update(Usw=out[o:o + L*SW].reshape(L, SW), ssw=out[o + L*SW:o + L*SW + 12*L].reshape(L, 2, 6),
                          lsw=out[o + L*SW + 12*L:o + L*SW + 24*L].reshape(L, 2, 6),
                          tau=out[o + L*SW + 24*L:o + L*SW + 27*L].reshape(L, 3), swm=swm)
    return W, {i: f[i] for i in legs}
