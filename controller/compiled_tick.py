"""The controller's tick as one compiled program: from the state estimate, the gait schedule and the references to the
twelve joint torques, in one call.

koopman_admm.run computes the same tick in Python around consensus_admm._h_core when CFG["compiled"] is off (the
reference path): swing targets by IK and their per-step preview, the horizon's grasp maps, the stance legs' torque
maps and gated torque rows, the swing agents' cost and reaction terms, the warm start aligned by contact pattern, then
the ADMM, then the torques. Here those stages are traced into one XLA program in front of the same ADMM core
(_h_core, the same packed layout), with the same formulas in the same order, so the two paths agree to round-off
(tests/test_compiled_tick.py). What stays in Python is what reads the simulator or is a few scalars: the state
queries, the gait clock and contact gating, the steering and the trunk references.

Program(legs, cfg, ...) holds one compiled program and its warm-start state; step(...) is one tick."""
import numpy as np
import jax, jax.numpy as jnp
import leg_kinematics as kin
import consensus_admm as CA

NZ = 17


def _fk(q, hip, ty):
    """leg_kinematics.fk_leg."""
    q1, q2, q3 = q[0], q[1], q[2]
    c1, s1 = jnp.cos(q1), jnp.sin(q1)
    s2, c2 = jnp.sin(q2), jnp.cos(q2)
    s23, c23 = jnp.sin(q2 + q3), jnp.cos(q2 + q3)
    p_thigh = jnp.stack([jnp.zeros_like(c1), ty*c1, ty*s1])
    p_calf = jnp.stack([-kin.LINK*s2, kin.LINK*c2*s1, -kin.LINK*c2*c1])
    p_foot = jnp.stack([-kin.LINK*s23, kin.LINK*c23*s1, -kin.LINK*c23*c1])
    return hip + p_thigh + p_calf + p_foot


def _jac(q, hip, ty, eps=1e-6):
    """leg_kinematics.jac_leg: forward differences, the same step."""
    f0 = _fk(q, hip, ty)
    cols = [(_fk(q + eps*jnp.eye(3)[k], hip, ty) - f0)/eps for k in range(3)]
    return jnp.stack(cols, axis=1)


def _ik(target, q0, hip, ty, iters=10):
    """koopman_admm.ik_leg: Newton steps clipped to 0.4 rad, stopping once the foot error is under 1e-5 m."""
    def body(carry, _):
        q, done = carry
        e = target - _fk(q, hip, ty)
        done = done | (e @ e < 1e-10)
        step = jnp.clip(jnp.linalg.solve(_jac(q, hip, ty) + 1e-8*jnp.eye(3), e), -0.4, 0.4)
        return (jnp.where(done, q, q + step), done), None
    (q, _), _ = jax.lax.scan(body, (q0, jnp.asarray(False)), None, length=iters)
    return q


def _phi(q, qd):
    """koopman_admm.phi."""
    sh = q[1] + q[2]
    return jnp.concatenate([q, qd, jnp.sin(q), jnp.cos(q), jnp.stack([jnp.sin(sh), jnp.cos(sh)]), qd*qd])


def _arc(s, clr):
    """koopman_admm.arc_height."""
    return 0.5*clr*(1.0 - jnp.cos(2*jnp.pi*s)), clr*jnp.pi*jnp.sin(2*jnp.pi*s)


def _skew(r):
    z = jnp.zeros_like(r[0])
    return jnp.stack([jnp.stack([z, -r[2], r[1]]), jnp.stack([r[2], z, -r[0]]), jnp.stack([-r[1], r[0], z])])


class _Layout:
    """Named slices of a flat vector."""
    def __init__(self, fields):
        self.sl, self.shape, o = {}, {}, 0
        for name, shape in fields:
            n = int(np.prod(shape)) if shape else 1
            self.sl[name] = slice(o, o + n); self.shape[name] = shape; o += n
        self.size = o

    def get(self, v, name):
        x = v[self.sl[name]]
        return x.reshape(self.shape[name]) if self.shape[name] else x[0]


_COMPILED = {}                                                 # settings -> (compiled function, layouts): built once


def _leg_key(l):
    """A leg's operators and swing weights, as a hashable key (cached on the leg)."""
    if getattr(l, "_ct_key", None) is None:
        l._ct_key = hash((l.A.tobytes(), l.B.tobytes(), l.H.tobytes(), l.tau_lim.tobytes(), l.N))
    return l._ct_key


class Program:
    """One compiled tick for a set of legs and settings, with its own input buffer and warm-start state (one per run;
    the compiled function is shared by every Program with the same settings). cfg: koopman_admm.CFG's keys (those
    read here: w_swing, gate, tscale). N horizon steps of dth s; dt the control tick; NO obstacles, NB body
    spheres (keep-out rows; 0 for none); ko the keep-out settings (consensus_admm.KEEPOUT_DEFAULTS' keys); I_body the
    body-frame inertia (for the cached factorization, used without keep-out rows). The swing legs' shares are an
    input of each tick (fill)."""
    def __init__(self, legs, cfg, N, dth, dt, m, mg, mu, lam, tol, Q, clr, NO=0, NB=0, ko=None, I_body=None):
        kos = {**CA.KEEPOUT_DEFAULTS, **(ko or {})}
        cache = not NO*NB                                        # consensus_admm.yaw_factor; rows: built per tick
        key = (tuple(_leg_key(l) for l in legs), float(cfg["w_swing"]), float(cfg["gate"]), float(cfg["tscale"]),
               N, dth, dt, m, mg, mu, lam, tol, np.asarray(Q, float).tobytes(), clr, NO, NB,
               tuple(sorted((k, float(v)) for k, v in kos.items())) if NO*NB else ())
        if key not in _COMPILED:
            _COMPILED[key] = self._build(legs, cfg, N, dth, dt, m, mg, mu, lam, tol, Q, clr, NO, NB, kos, cache)
        self._prog, self.D, self.S, self.aux, st0 = _COMPILED[key]
        self.buf = np.zeros(self.D.size); self.state = jnp.asarray(st0)
        self.cache, self.factor = cache, None
        if cache:                                                # each tick's factorization from the cache
            if I_body is None:
                raise ValueError("without keep-out rows the tick needs the body-frame inertia I_body (the cache)")
            const = CA.factor_settings(I_body, Q, m, dth)
            sa, ss, L = self.D.sl["act"], self.D.sl["share"], 4
            def factor(buf):
                act = buf[sa].reshape(L, N)
                return CA.yaw_factor(const, CA.agents_per_step(act, 1.0 - act[:, 0], buf[ss]))
            self.factor = factor

    @staticmethod
    def _build(legs, cfg, N, dth, dt, m, mg, mu, lam, tol, Q, clr, NO, NB, kos, cache):
        L = 4; nsw = legs[0].N; n = 3*nsw; R = NO*NB
        w = float(cfg["w_swing"])
        steps = int(round(dth/dt)); shift = dt/dth
        maps = [l.reaction_maps(steps) for l in legs]
        C = dict(H=jnp.asarray(np.stack([w*l.H for l in legs])), lim=jnp.asarray(np.stack([np.tile(l.tau_lim, l.N) for l in legs])),
                 tlim=jnp.asarray(np.stack([l.tau_lim for l in legs])), QSz=jnp.asarray(np.stack([l.SuTQSz for l in legs])),
                 SRk=jnp.asarray(np.stack([l.SuTRk for l in legs])),
                 SRdk=jnp.asarray(np.stack([l.SuTRdk for l in legs])), CA=jnp.asarray(np.stack([a for a, _ in maps])),
                 CS=jnp.asarray(np.stack([s for _, s in maps])), hip=jnp.asarray(kin.HIP_OFFSETS), ty=jnp.asarray(kin.THIGH_Y),
                 home=jnp.asarray(np.stack([kin.fk_leg(kin.HOME_LEG, kin.HIP_OFFSETS[i], kin.THIGH_Y[i]) for i in range(L)])),
                 Q=jnp.asarray(Q))
        D = _Layout([("x0", (6,)), ("vd", (3,)), ("wd", (3,)), ("I_W", (3, 3)), ("act", (L, N)), ("tdo", (N,)), ("com", (3,)),
                     ("adv", (3,)), ("feet", (L, 3)), ("gz", ()), ("q", (L, 3)), ("qd", (L, 3)), ("bias", (L, 3)),
                     ("bias_st", (L, 3)), ("Rb", (3, 3)), ("Mbj", (6, 3*L)), ("share", (L,)), ("lifted", (L,)), ("reach", (L,)),
                     ("s_ph", ()), ("T", ()), ("wzt", ()), ("stride", ()), ("stride_y", ()), ("cap_x", ()), ("kcy", ()),
                     ("zt", (L,)), ("land", ())] +
                    ([("pose0", (6,)), ("obs", (NO, 5)), ("bod", (NB, 4))] if R else []) + ([("Rz", (3, 3))] if cache else []))
        S = _Layout([("have", ()), ("f", (L, N, 3)), ("l", (L, N, 6)), ("act", (L, N)), ("t", (L, N, 3)), ("u", (L, N, 3)),
                     ("tmask", (L, N)), ("Usw", (L, n)), ("lsw", (L, 2, 6)), ("swm", (L,)), ("swing_q", (L, 3))] +
                    ([("xp", (N, 12)), ("lamc", (N, R))] if R else []))
        st0 = np.zeros(S.size); st0[S.sl["swing_q"]] = np.tile(kin.HOME_LEG, L)
        gate, tscale = float(cfg["gate"]), float(cfg["tscale"])
        fz_nom = mg/4; nxs = np.minimum(np.arange(N) + int(np.ceil(shift)), N - 1)
        nf = 6*N + 3*L*N; nl = nf + 6*L*N
        A = _Layout([("tau", (L, 3)), ("f0", (L, 3)), ("iters", ())] + ([("xp", (N, 12)), ("on", (N, R)), ("lamc", (N, R))] if R else []))

        def prog(dyn, st, iters, fac=None):
            g = lambda name: D.get(dyn, name)
            p = lambda name: S.get(st, name)
            act, q, qd, Rb = g("act"), g("q"), g("qd"), g("Rb")
            have = p("have")
            # --- swing targets (run()'s loop over the legs not in stance), IK from each leg's last target
            swm = 1.0 - act[:, 0]
            s_ph, T, wzt, stride, stride_y, cap_x, kcy = (g(k) for k in ("s_ph", "T", "wzt", "stride", "stride_y", "cap_x", "kcy"))
            zt, land = g("zt"), g("land")                                     # touchdown heights; at the foothold by
            pr0 = jnp.minimum(s_ph/land, 1.0)                                  # the phase land (horizontal progress)
            dpsi = wzt*(2*T)*(pr0 - 0.5); cz, sz = jnp.cos(dpsi), jnp.sin(dpsi)
            home = C["home"].at[:, 2].set(zt)
            fr = jnp.stack([cz*home[:, 0] - sz*home[:, 1], sz*home[:, 0] + cz*home[:, 1], home[:, 2]], 1)
            z1 = jnp.zeros(())
            ft_l = fr + jnp.stack([-0.45*stride, kcy, 0.04 + z1])
            ft_r = fr + jnp.stack([stride*0.5, stride_y*0.5 + kcy, -0.03 + z1])
            ft_s = fr + jnp.stack([stride*(pr0 - 0.5) + cap_x, stride_y*(pr0 - 0.5) + kcy, _arc(s_ph, clr)[0]])
            lifted, reach = g("lifted")[:, None], g("reach")[:, None]
            ft = jnp.where(lifted > 0, ft_l, jnp.where(reach > 0, ft_r, ft_s))
            sq_old = p("swing_q")
            sq_ik = jax.vmap(_ik)(ft, sq_old, C["hip"], C["ty"])
            sq = jnp.where(swm[:, None] > 0, sq_ik, sq_old)
            zl = jax.vmap(_phi)(q, qd)                                        # (L, NZ)
            # koopman_admm.swing_preview: per-step targets and rates on the arc
            ks = jnp.arange(1, nsw + 1)
            sk = s_ph + ks*dt/T; moving = (sk < 1.0).astype(dyn.dtype); s = jnp.minimum(sk, 1.0)
            pr = jnp.minimum(s/land, 1.0); dpr = (s < land).astype(dyn.dtype)/land
            a = wzt*(2*T); czk, szk = jnp.cos(a*(pr - 0.5)), jnp.sin(a*(pr - 0.5))
            zh, dzh = _arc(s, clr)
            def one_leg(hm, q0, ft0, hip, ty):
                hx, hy, hz = hm[0], hm[1], hm[2]
                ftk = jnp.stack([czk*hx - szk*hy + stride*(pr - 0.5) + cap_x, szk*hx + czk*hy + stride_y*(pr - 0.5) + kcy,
                                 hz + zh], 1)
                dft = jnp.stack([(a*(-szk*hx - czk*hy) + stride)*dpr, (a*(czk*hx - szk*hy) + stride_y)*dpr, dzh], 1)
                Ji = jnp.linalg.inv(_jac(q0, hip, ty))
                qdk = (dft*(moving/T)[:, None]) @ Ji.T
                return q0 + (ftk - ft0) @ Ji.T, qdk
            qk_s, qdk_s = jax.vmap(one_leg)(home, sq, ft, C["hip"], C["ty"])
            held = ((lifted > 0) | (reach > 0))[:, :, None]                # held targets: every step the same
            qk = jnp.where(held, jnp.broadcast_to(sq[:, None, :], (L, nsw, 3)), qk_s)
            qdk = jnp.where(held, 0.0, qdk_s)
            cs = jnp.einsum('lnz,lz->ln', C["QSz"], zl) - jnp.einsum('lnm,lm->ln', C["SRk"], qk.reshape(L, n)) \
                - jnp.einsum('lnm,lm->ln', C["SRdk"], qdk.reshape(L, n))
            cs = (w*cs)*swm[:, None]
            # --- the swing legs' reaction on the trunk (koopman_admm._tick_inputs)
            Mbj = g("Mbj"); TM = jnp.concatenate([Mbj[:3], Rb @ Mbj[3:]], 0).reshape(6, L, 3).transpose(1, 0, 2)   # (L, 6, 3)
            Gsw = (-(jnp.einsum('laj,ljn->lan', TM, C["CS"]))/dth)*swm[:, None, None]
            gsw = (-(jnp.einsum('laj,lj->la', TM, jnp.einsum('ljz,lz->lj', C["CA"], zl) - qd))/dth)*swm[:, None]
            # --- stance legs: torque maps, feedforward, gated torque rows
            st0m = act[:, 0]
            J = jax.vmap(_jac)(q, C["hip"], C["ty"])                           # (L, 3, 3)
            Mt = jnp.einsum('lba,cb->lac', J, Rb)*st0m[:, None, None]           # J' R' for the legs in stance now
            bt = jnp.where(st0m[:, None] > 0, g("bias_st"), g("bias"))
            fnom = jnp.stack([z1, z1, fz_nom + z1])
            pf = p("f")
            fp = jnp.where(have > 0, pf, jnp.broadcast_to(fnom, (L, N, 3)))    # last tick's plan
            need = (jnp.abs(bt[:, None] - jnp.einsum('lkb,lab->lka', fp, Mt))/C["tlim"][:, None]).max(axis=(1, 2))
            rows = st0m*((need > gate) if gate > 0 else 1.0)
            tmask = rows[:, None]*jnp.cumprod(act, axis=1)                     # each leg's current stance phase
            # --- grasp maps over the horizon: feet due to land advance with the command until touchdown
            tdo, com, adv, feet, gz = g("tdo"), g("com"), g("adv"), g("feet"), g("gz")
            kk = jnp.arange(N)
            com_k = com[None] + adv[None]*(kk*dth)[:, None]                    # (N, 3)
            moved = feet[:, None, :] + adv[None, None, :]*tdo[None, :, None]   # (L, N, 3)
            fk_ = jnp.where(tdo[None, :, None] > 0.0,
                            jnp.concatenate([moved[..., :2], jnp.broadcast_to(gz, (L, N, 1))], -1),
                            jnp.broadcast_to(feet[:, None, :], (L, N, 3)))
            r = fk_ - com_k[None]
            sk_ = jax.vmap(jax.vmap(_skew))(r)                                 # (L, N, 3, 3)
            G = jnp.concatenate([jnp.broadcast_to(jnp.eye(3), (L, N, 3, 3)), sk_], 2)*act[:, :, None, None]
            # --- warm start: last tick's plan aligned by contact pattern (consensus_admm.solve)
            fn = fnom[None]*(act.sum(1) > 0)[:, None]
            fnT = jnp.broadcast_to(fn[:, None, :], (L, N, 3))
            pa = p("act")
            same = (pa == act).all(0); same_nx = (pa[:, nxs] == act).all(0)
            src = jnp.where(same, kk, jnp.where(same_nx, nxs, kk))
            keep = (act*pa[:, src])[:, :, None]
            f0 = act[:, :, None]*(keep*pf[:, src] + (1 - keep)*fnT)
            l0 = keep*p("l")[:, src]
            tm = tmask*act
            t0c = bt[:, None] - jnp.einsum('lab,lkb->lka', Mt, f0)
            keep_t = (tm*p("tmask")[:, src])[:, :, None]
            t0 = keep_t*p("t")[:, src] + (1 - keep_t)*t0c
            u0 = keep_t*p("u")[:, src]
            was = (p("swm") > 0)
            pU = p("Usw")
            U0 = jnp.where(was[:, None], jnp.concatenate([pU[:, 3:], pU[:, -3:]], 1), 0.0)*swm[:, None]
            l0s = jnp.where(was[:, None, None], p("lsw"), 0.0)*swm[:, None, None]
            x0 = g("x0")
            parts = [x0, jnp.tile(g("vd"), N), jnp.tile(g("wd"), N), g("I_W").reshape(-1), C["Q"].reshape(-1),
                     jnp.full((L,), mg, dyn.dtype), fn.reshape(-1), act.reshape(-1), G.reshape(-1), f0.reshape(-1),
                     l0.reshape(-1), jnp.asarray([m, dth, lam, mu, mg, -1.0, 1.6, tol], dyn.dtype),
                     swm, g("share"), C["H"].reshape(-1), cs.reshape(-1), C["lim"].reshape(-1), Gsw.reshape(-1),
                     gsw.reshape(-1), U0.reshape(-1), l0s.reshape(-1)]
            if R:                                                             # keep-out rows: linearized at the last plan
                pose0 = g("pose0"); xp = p("xp")
                ext = jnp.concatenate([xp, (2*xp[-1] - xp[-2])[None]], 0) if N > 1 else jnp.concatenate([xp, xp], 0)
                t_ = jnp.minimum(jnp.arange(N) + shift, N); i0 = jnp.minimum(jnp.floor(t_).astype(jnp.int32), N - 1)
                frc = (t_ - i0)[:, None]
                xbar_w = (1 - frc)*ext[i0] + frc*ext[i0 + 1]
                xbar_c = jnp.concatenate([pose0[None] + dth*jnp.arange(1, N + 1)[:, None]*x0[None], jnp.tile(x0, (N, 1))], 1)
                xbar = jnp.where(have > 0, xbar_w, xbar_c)
                lamc0 = p("lamc")[src]
                parts += [pose0, xbar.reshape(-1), g("obs").reshape(-1), g("bod").reshape(-1),
                          jnp.asarray([kos['sigma_f'], kos['sigma_t'], kos['sigma_p0'], kos['sigma_v0'], kos['margin'],
                                       kos['act_dist'], float(kos['k0']), kos['lmax']], dyn.dtype), lamc0.reshape(-1)]
            parts += [Mt.reshape(-1), bt.reshape(-1), C["tlim"].reshape(-1), tm.reshape(-1), t0.reshape(-1), u0.reshape(-1),
                      jnp.asarray([tscale], dyn.dtype)]
            out = (CA._h_core(jnp.concatenate(parts), iters, N, L, NO, NB, n, fac, g("Rz")) if cache
                   else CA._h_core(jnp.concatenate(parts), iters, N, L, NO, NB, n))
            f = out[6*N:nf].reshape(L, N, 3); l = out[nf:nl].reshape(L, N, 6); o = nl
            extra_s, extra_a = [], []
            if R:
                lamc = out[o:o + N*R]; on = out[o + N*R:o + 2*N*R]; xp_n = out[o + 2*N*R:o + 2*N*R + 12*N]
                o += 2*N*R + 12*N; extra_s = [xp_n, lamc]; extra_a = [xp_n, on, lamc]
            t = out[o:o + 3*L*N]; u = out[o + 3*L*N:o + 6*L*N]; o += 6*L*N
            Usw = out[o:o + L*n]; lsw = out[o + L*n + 12*L:o + L*n + 24*L]; tau = out[o + L*n + 24*L:o + L*n + 27*L]
            st_new = jnp.concatenate([jnp.ones((1,), dyn.dtype), f.reshape(-1), l.reshape(-1), act.reshape(-1), t, u,
                                      tm.reshape(-1), Usw, lsw, swm, sq.reshape(-1)] + extra_s)
            aux = jnp.concatenate([tau, f[:, 0].reshape(-1), out[-1:]] + extra_a)
            return aux, st_new

        return jax.jit(prog), D, S, A, st0

    def fill(self, **kw):
        """Write this tick's inputs into the program's buffer (names as in the layout)."""
        b, sl = self.buf, self.D.sl
        for k, v in kw.items():
            b[sl[k]] = np.ravel(v)

    def step(self, iters):
        """Run the tick on the buffer: returns the aux dict (tau (4, 3), f0 (4, 3) the first step's forces, iters, and
        with keep-out rows xp, on, lamc) and advances the warm-start state."""
        aux, self.state = run_program(self._prog, self.buf, self.state, np.int32(iters), self.factor)
        A = self.aux
        return {k: A.get(aux, k) for k in A.sl}


def run_program(prog, buf, state, iters, factor=None):
    """The compiled call itself, its outputs fetched (a module-level function so that timers and counters can wrap
    it), with the cached factorization's lookup (factor) when given: returns (aux as a NumPy array, the new warm-start
    state)."""
    aux, state = prog(buf, state, iters) if factor is None else prog(buf, state, iters, factor(buf))
    return np.asarray(aux), state
