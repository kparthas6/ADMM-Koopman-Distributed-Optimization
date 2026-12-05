"""The controller (README "How it works", MATH.md). Every 5 ms one consensus ADMM (consensus_admm.py) solves over a
160 ms horizon, together: the stance feet's contact forces within their friction pyramids and their legs' joint-torque
limits, each swing leg's torque plan on its learned Koopman model (KoopmanLeg), and the trunk's tracking, with the
freely swinging legs' reaction on the trunk coupling them. Its output is all twelve joint torques. The whole tick is
one compiled program (compiled_tick.py); run() also holds the same tick in Python around the ADMM call
(CFG["compiled"] False), the reference the compiled program is checked against. Also here: the Koopman operator fit,
the swing references, the obstacle steering and keep-out helpers, and the command line."""
import os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")                             # single-threaded BLAS: results do not depend on
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")  # threads
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import mujoco
from torque_sim import TorqueSim
import leg_kinematics as kin
import consensus_admm as CA
import compiled_tick as CT

DIAG = {0: [0, 3], 1: [1, 2]}                                  # trot diagonals
CFG = {"N": 8, "dt": 0.020, "iters": 8, "tol": 0.0,           # horizon steps and step length (s), ADMM iterations
                                                               # per tick, early-stop tolerance (0: always iters)
       "w_swing": 100.0, "share": 1.0,                         # swing agents: w_swing weighs each swing leg's own cost
                                                               # against the trunk's; share 0 leaves the swing legs
                                                               # out of the shared sum (no coupling). A swing leg
                                                               # whose foot is on the ground leaves the coupling for
                                                               # that tick (its reaction model is a free leg's)
       "gate": 0.8, "tscale": 1.0,                             # stance torque box: a leg's rows only while the torque
                                                               # its planned force needs (last tick's plan) exceeds
                                                               # gate x limit (0: always); tscale its penalty scale
       "compiled": True}                                       # the whole tick as one compiled program (compiled_tick);
                                                               # False: the same tick in Python around the ADMM call
                                                               # (the reference path)
KEEPOUT_CFG = {"bodies": [[0.19, 0., 0., 0.17], [0., 0., 0., 0.17], [-0.19, 0., 0., 0.17]],   # trunk-frame spheres [x, y, z, r]
               "rows": dict(sigma_f=20.0, sigma_t=3.0, margin=0.02, act_dist=0.30),   # tube, see CA.KEEPOUT_DEFAULTS
               "steer": dict(look=0.8, clear=0.06, max_off=1.2, n_cand=49, hyst=0.5, rate=0.8)}
NZ = 17
C_Q = np.zeros((3, NZ)); C_Q[:, 0:3] = np.eye(3)
C_QD = np.zeros((3, NZ)); C_QD[:, 3:6] = np.eye(3)


def phi(q, qd):
    """Koopman lift of one leg's joint state; the state itself is kept linearly."""
    s, c = np.sin(q), np.cos(q)
    sh = q[1] + q[2]
    return np.concatenate([q, qd, s, c, [np.sin(sh), np.cos(sh)], qd*qd])


class KoopmanLeg:
    """A leg's lifted model z+ = A z + B tau (z = phi(q, qd), tau on top of the bias torque) and its swing cost over
    N = 6 model steps: stage weights joint angle 1 (wterm on the last step), joint rate wd, torque wr, and the torque
    box |tau| <= tau_lim. With U the stacked torques (3N), the cost is 1/2 U'HU + c'U: H fixed, c from the leg's state
    and references (swing_c). The ADMM solves it as one of its agents (consensus_admm); reaction_maps gives the joint
    rates a plan produces, for the plan's reaction on the trunk."""
    def __init__(self, A, B, hip, ty, N=6, tau_lim=(23.7, 23.7, 35.55), wd=0.01, wterm=8.0, wr=5e-5):
        self.A, self.B, self.hip, self.ty, self.N = A, B, hip, ty, N
        Apow = [np.eye(NZ)]
        for _ in range(N):
            Apow.append(Apow[-1] @ A)
        Sz = np.vstack([Apow[k] for k in range(1, N+1)])
        AB = [Apow[p] @ B for p in range(N)]
        Su = np.zeros((NZ*N, 3*N))
        for k in range(N):
            for j in range(k+1):
                Su[NZ*k:NZ*(k+1), 3*j:3*j+3] = AB[k-j]
        wq = np.ones(N); wq[-1] = wterm
        Qbar = np.zeros((NZ*N, NZ*N))
        for k in range(N):
            Qbar[NZ*k:NZ*(k+1), NZ*k:NZ*(k+1)] = wq[k]*C_Q.T@C_Q + wd*C_QD.T@C_QD
        H = Su.T @ Qbar @ Su + wr*np.eye(3*N)
        self.SuTQSz = Su.T @ Qbar @ Sz
        Rk, Rdk = np.zeros((NZ*N, 3*N)), np.zeros((NZ*N, 3*N))   # a target and a rate reference per step (preview)
        for k in range(N):
            Rk[NZ*k:NZ*(k+1), 3*k:3*k+3] = wq[k]*C_Q.T
            Rdk[NZ*k:NZ*(k+1), 3*k:3*k+3] = wd*C_QD.T
        self.SuTRk, self.SuTRdk = Su.T @ Rk, Su.T @ Rdk
        self.tau_lim = np.asarray(tau_lim, float)
        self.H = 0.5*(H + H.T)
        self._react = {}

    def reaction_maps(self, steps):
        """The joint rates after `steps` model steps from z, C_qd z_steps = CA z + CS U: (CA (3, NZ), CS (3, 3N)),
        for the reaction of the swing legs on the trunk."""
        if steps not in self._react:
            if not 1 <= steps <= self.N:
                raise ValueError(f"steps must be 1..{self.N}")
            Ap = [np.linalg.matrix_power(self.A, j) for j in range(steps + 1)]
            CS = np.zeros((3, 3*self.N))
            for j in range(steps):
                CS[:, 3*j:3*j+3] = C_QD @ Ap[steps - 1 - j] @ self.B
            self._react[steps] = (C_QD @ Ap[steps], CS)
        return self._react[steps]

    def swing_c(self, q, qd, preview, z=None):
        """Linear term c of the swing cost at the joint state (q, qd) with preview = (q_k, qd_k), each (N, 3), a joint
        target and a joint-rate reference for each horizon step (swing_preview). z: phi(q, qd), if already formed."""
        z = phi(q, qd) if z is None else z
        return self.SuTQSz @ z - self.SuTRk @ np.ravel(preview[0]) - self.SuTRdk @ np.ravel(preview[1])


_SWING_CONST = {}                                              # per (legs' operators, w_swing): stacked Hessians, boxes


def _tick_inputs(legs, sim, q_all, qd_all, bias, R, sched, stance, swing_q, f_nom, hp, NH, DTH, dt, prev, bias_st,
                 cfg, contact=None):
    """The reference path's per-tick inputs to CA.solve besides the grasp maps: the stance torque box (the stance legs'
    M_i = J_i' R' and feedforward b_i; rows gated by cfg["gate"]) and the swing agents. Swing leg i plans its torques
    U_i under w (1/2 U'H_iU + c_i'U) and puts on the trunk the reaction of its joint accelerations over the first
    horizon step: the generalized force -M_bj qdd on the base, qdd = (C_qd z_s - qd)/DTH with z_s the leg's lifted
    state after s = DTH/dt model steps, as a wrench in world axes about the trunk origin: G_i U_i + g_i.
    M_i is needed only for the legs in stance at the first step (the others' torque rows are off and their torque
    is b_i + U_i), so only theirs are formed. With the feet's sensed contacts (contact, 4 flags), a swing leg whose
    foot is on the ground is left out of the sharing for this tick (its share 0)."""
    c = cfg; w = c["w_swing"]; key = (tuple(CT._leg_key(L) for L in legs), w)
    if key not in _SWING_CONST:
        _SWING_CONST.clear()
        _SWING_CONST[key] = (np.stack([w*L.H for L in legs]), np.stack([np.tile(L.tau_lim, L.N) for L in legs]),
                             np.stack([L.tau_lim for L in legs]))
    H, lim, tlim = _SWING_CONST[key]
    Mt, bt, tmask = np.zeros((4, 3, 3)), bias.reshape(4, 3).copy(), np.zeros((4, NH))
    swm = np.ones(4)
    for i in sched[0]:
        swm[i] = 0.0
        bt[i] = bias_st[3*i:3*i+3]                            # stance legs' feedforward
        Mt[i] = kin.jac_leg(q_all[3*i:3*i+3], kin.HIP_OFFSETS[i], kin.THIGH_Y[i]).T @ R.T
        if c["gate"] > 0:                                     # rows only near the limit
            fp = hp["f"][i] if hp is not None else np.tile(f_nom[i], (NH, 1))
            if (np.abs(bt[i][None] - fp @ Mt[i].T)/legs[i].tau_lim).max() <= c["gate"]:
                continue
        for k in range(NH):
            if i not in sched[k]:
                break
            tmask[i, k] = 1.0
    n = H.shape[-1]
    cc, G, g = np.zeros((4, n)), np.zeros((4, 6, n)), np.zeros((4, 6))
    sw = [i for i in range(4) if swm[i]]
    if sw:
        steps = int(round(DTH/dt)); Mbj = sim.base_leg_inertia()
        TM = Mbj.copy(); TM[3:] = R @ Mbj[3:]                 # T M_bj, T = diag(I, R): body to world angular axes
        for i in sw:
            L = legs[i]; qi, qdi = q_all[3*i:3*i+3], qd_all[3*i:3*i+3]; z = phi(qi, qdi)
            cc[i] = w*L.swing_c(qi, qdi, prev[i], z=z)
            CAi, CS = L.reaction_maps(steps); TMi = TM[:, 3*i:3*i+3]
            G[i] = -(TMi @ CS)/DTH; g[i] = -(TMi @ (CAi @ z - qdi))/DTH
    share = c["share"]
    if contact is not None:                                   # a swing leg whose foot is down is not coupled
        share = c["share"]*(np.asarray(contact) < 0.5)
    return dict(torque=dict(M=Mt, b=bt, lim=tlim, mask=tmask, scale=c["tscale"]),
                swing_agents=dict(mask=swm, H=H, c=cc, lim=lim, G=G, g=g, share=share))


def arc_height(s, clr):
    """Swing-foot height above its standing height at phase s, clr (1 - cos 2 pi s)/2 (zero vertical speed at lift-off
    and touchdown), and its derivative d/ds."""
    return 0.5*clr*(1.0 - np.cos(2*np.pi*s)), clr*np.pi*np.sin(2*np.pi*s)


def swing_preview(q0, ft0, home, hip, ty, s_ph, T, dt, N, wz_tot, stride, stride_y, cap_x, y_off, clr, land=1.0):
    """Per-step references of a swing leg on its arc (run()'s swing target, as a function of the phase s):
        ft(s) = R_z((wz_tot)(2T)(p - 1/2)) home + [stride (p - 1/2) + cap_x, stride_y (p - 1/2) + y_off, arc_height(s)]
    with the horizontal progress p = min(s/land, 1) (at the foothold by s = land; home's height is the touchdown
    height), at s_k = s_ph + k dt/T, k = 1..N (held at touchdown, s = 1), and its rate dft/dt, mapped to joint space
    through the leg Jacobian at the current target q0 = IK(ft0): q_k = q0 + J^-1 (ft(s_k) - ft0), qd_k = J^-1 dft/dt.
    Returns (q_k, qd_k), each (N, 3)."""
    sk = s_ph + np.arange(1, N + 1)*dt/T; moving = (sk < 1.0).astype(float); s = np.minimum(sk, 1.0)
    pr = np.minimum(s/land, 1.0); dpr = (s < land)/land
    a = wz_tot*(2*T); cz, sz = np.cos(a*(pr - 0.5)), np.sin(a*(pr - 0.5)); hx, hy, hz = home
    zh, dzh = arc_height(s, clr)
    ft = np.stack([cz*hx - sz*hy + stride*(pr - 0.5) + cap_x, sz*hx + cz*hy + stride_y*(pr - 0.5) + y_off, hz + zh], 1)
    dft = np.stack([(a*(-sz*hx - cz*hy) + stride)*dpr, (a*(cz*hx - sz*hy) + stride_y)*dpr, dzh], 1)
    Ji = np.linalg.inv(kin.jac_leg(q0, hip, ty))
    qd = (dft*(moving/T)[:, None]) @ Ji.T
    return q0 + (ft - ft0) @ Ji.T, qd


def learn_operators(samples=9000, cache="leg_ops.npz"):
    """Per-leg Koopman operators: fit once on simulated swing data, then loaded from the cache."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), cache)
    if not os.path.exists(path):
        print("  [operators] no cache: fitting per-leg Koopman operators on %d ticks of swing data" % samples)
        A, B = _fit_operators(TorqueSim(control_dt=0.005, view=False), samples)
        np.savez(path, **{f"A{i}": A[i] for i in range(4)}, **{f"B{i}": B[i] for i in range(4)})
    d = np.load(path)
    return [KoopmanLeg(d[f"A{i}"], d[f"B{i}"], kin.HIP_OFFSETS[i], kin.THIGH_Y[i]) for i in range(4)]


def _fit_operators(sim, samples):
    """Ridge regression z+ = A z + B tau per leg on randomized, torque-excited swing motion (swing_data)
    with the trunk pinned in the air; tau is the torque on top of gravity compensation."""
    Z, U, Zp = swing_data(sim, samples)
    A, B = [], []
    for i in range(4):
        P = np.vstack([np.array(Z[i]).T, np.array(U[i]).T])
        AB = np.array(Zp[i]).T @ P.T @ np.linalg.inv(P @ P.T + 1e-5*np.eye(NZ+3))
        A.append(AB[:, :NZ]); B.append(AB[:, NZ:])
    return A, B


def swing_data(sim, samples, seed=0):
    """Randomized, torque-excited swing motion with the trunk pinned 30 cm up, samples ticks after 200 of warm-up:
    per leg the lifted states z (phi), the torques tau on top of the bias torque, and the next lifted states, in time
    order (Zp[t] is Z[t + 1]). seed 0 is the operators' fit; other seeds give held-out motion of the same kind."""
    Z, U, Zp = [[] for _ in range(4)], [[] for _ in range(4)], [[] for _ in range(4)]
    sim.reset()
    pin = np.array([0., 0., 0.30, 1., 0., 0., 0.])             # feet ~3.5 cm above the floor
    home = [kin.fk_leg(kin.HOME_LEG, kin.HIP_OFFSETS[i], kin.THIGH_Y[i]) for i in range(4)]
    qsw = [kin.HOME_LEG.copy() for _ in range(4)]
    noise = np.zeros(12); rng = np.random.default_rng(seed)
    amp = rng.uniform([0.05, 0.02, 0.04], [0.18, 0.08, 0.09], (4, 3)); per = float(rng.choice([0.20, 0.74]))
    for t in range(samples + 200):
        ph = t * sim.control_dt
        if t % 100 == 0:                                        # new random swing every 0.5 s
            amp = rng.uniform([0.05, 0.02, 0.04], [0.24, 0.10, 0.11], (4, 3))
            per = float(rng.uniform(0.15, 0.80))
            if rng.random() < 0.4:
                amp[:, 0] = rng.uniform(0.16, 0.26, 4)
        q_all, qd_all = sim.leg_state(); bias = sim.bias_torque()
        u = np.zeros(12)
        for i in range(4):
            s = (ph / per + 0.25*i) % 1.0
            ax, ay, az = amp[i]
            ft = home[i] + np.array([ax*(s-0.5), ay*(s-0.5), az*np.sin(np.pi*s)])
            qsw[i] = ik_leg(ft, qsw[i], kin.HIP_OFFSETS[i], kin.THIGH_Y[i])
            u[3*i:3*i+3] = 60.0*(qsw[i]-q_all[3*i:3*i+3]) - 2.0*qd_all[3*i:3*i+3]
        noise += 0.2*(rng.standard_normal(12)*3.0 - noise)
        u = np.clip(u + noise, -20, 20)
        sim.step(u + bias)
        sim.d.qpos[0:7] = pin; sim.d.qvel[0:6] = 0.0
        mujoco.mj_forward(sim.m, sim.d)
        qn, qdn = sim.leg_state()
        if t >= 200:
            for i in range(4):
                Z[i].append(phi(q_all[3*i:3*i+3], qd_all[3*i:3*i+3]))
                U[i].append(u[3*i:3*i+3]); Zp[i].append(phi(qn[3*i:3*i+3], qdn[3*i:3*i+3]))
    return Z, U, Zp


def skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


def grasp_maps(feet, com, stance):
    """Per-foot wrench maps G_i = [I3; skew(r_i)] for the stance feet."""
    return {i: np.vstack([np.eye(3), skew(feet[i] - com)]) for i in stance}


def quat2R(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def obstacle_array(obstacles):
    """(x, y, r) vertical cylinders and (x, y, z, r) spheres -> rows [cx, cy, cz, r, cylinder]."""
    return np.array([[o[0], o[1], 0.0, o[2], 1.0] if len(o) == 3 else [o[0], o[1], o[2], o[3], 0.0]
                     for o in obstacles], float).reshape(-1, 5)


def _seg_dist(c, a, b):
    """Distance from points c (..., 2) to segments [a, b] (..., 2)."""
    ab = b - a
    t = np.clip(((c - a)*ab).sum(-1)/np.maximum((ab*ab).sum(-1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(a + t[..., None]*ab - c, axis=-1)


def steer_offset(pos, yaw_cmd, v_cmd, obs, prev=0.0, cfg=None, bodies=None):
    """Heading offset (rad) from the commanded walking direction: of n_cand headings within +-max_off,
    the one closest to the command (plus a hysteresis pull to `prev`) along which the trunk's body
    segment (rear to front sphere centre, on the body axis), swept `look` m along the direction of
    travel, clears every obstacle by r_b + `clear`; spheres count where they cross a body sphere.
    0 when the command is clear; with no heading clear, the least-blocked one. A reference shaper, not
    a planner: the keep-out rows in the ADMM are what keep the trunk out. bodies: the body spheres
    (default KEEPOUT_CFG's, the Go1 trunk's); a sphere obstacle is sliced at each body sphere's height."""
    c = KEEPOUT_CFG["steer"] if cfg is None else cfg
    cy, sy = np.cos(yaw_cmd), np.sin(yaw_cmd)
    vc = np.array([cy*v_cmd[0] - sy*v_cmd[1], sy*v_cmd[0] + cy*v_cmd[1]])
    if np.linalg.norm(vc) < 1e-3:
        return 0.0
    bod = np.asarray(KEEPOUT_CFG["bodies"] if bodies is None else bodies, float)
    xf, xr = bod[:, 0].max(), bod[:, 0].min()
    off = np.linspace(-c["max_off"], c["max_off"], c["n_cand"])
    a = np.arctan2(vc[1], vc[0]) + off                        # travel directions
    ab = a - np.arctan2(v_cmd[1], v_cmd[0])                    # body headings that walk them
    u = np.stack([np.cos(a), np.sin(a)], -1)[:, None]          # (n_cand, 1, 2)
    e = np.stack([np.cos(ab), np.sin(ab)], -1)[:, None]
    p0, p1, du = pos[:2] + xr*e, pos[:2] + xf*e, c["look"]*u   # swept parallelogram p0, p1, p1 + du, p0 + du
    o = obs[None, :, :2]
    dist = np.minimum(np.minimum(_seg_dist(o, p0, p1), _seg_dist(o, p0 + du, p1 + du)),
                      np.minimum(_seg_dist(o, p0, p0 + du), _seg_dist(o, p1, p1 + du)))
    m1, m2, q = p1 - p0, du, o - p0                            # inside: q = al m1 + be m2, 0 <= al, be <= 1
    det = m1[..., 0]*m2[..., 1] - m1[..., 1]*m2[..., 0]
    ok = np.abs(det) > 1e-9; dd = np.where(ok, det, 1.0)
    al = (q[..., 0]*m2[..., 1] - q[..., 1]*m2[..., 0])/dd; be = (m1[..., 0]*q[..., 1] - m1[..., 1]*q[..., 0])/dd
    dist = np.where(ok & (al >= 0) & (al <= 1) & (be >= 0) & (be <= 1), 0.0, dist)
    dz = np.where(obs[:, 4:5] > 0.5, 0.0, obs[:, 2:3] - pos[2] - bod[:, 2])     # per body sphere (NO, NB)
    reach = ((obs[:, 3:4] + bod[:, 3] + c["clear"])**2 - dz**2).max(1)   # spheres: slice at each body height
    rr = np.where(reach > 0.0, np.sqrt(np.maximum(reach, 0.0)), -np.inf)      # needed clearance in the plane
    score = (dist - rr[None]).min(1)
    if score[c["n_cand"]//2] > 0.0:
        return 0.0
    ok = score > 0.0 if score.max() > 0.0 else score >= score.max() - 1e-3
    cost = np.abs(off) + c["hyst"]*np.abs(off - prev)
    return float(off[np.argmin(np.where(ok, cost, np.inf))])


def keepout_clearance(pts, obs, bod):
    """Smallest surface distance between body spheres centred at pts (..., NB, 3) and the obstacles."""
    dv = (pts[..., :, None, :] - obs[:, :3])*np.where(obs[:, 4:5] > 0.5, [1., 1., 0.], 1.)
    return float((np.linalg.norm(dv, axis=-1) - obs[:, 3] - bod[:, None, 3]).min())


def ik_leg(target, q0, hip, ty, iters=10):
    q = np.array(q0, float)
    for _ in range(iters):
        e = target - kin.fk_leg(q, hip, ty)
        if e@e < 1e-10:
            break
        q = q + np.clip(np.linalg.solve(kin.jac_leg(q, hip, ty)+1e-8*np.eye(3), e), -0.4, 0.4)
    return q


def run(sim, legs, mode="stand", seconds=10.0, vx=0.0, wz=0.0, vy=0.0, verbose=True, gait_T=0.10, duty=1.0,
        k_cap=0.10, obstacles=None, steer=True, cfg=None, touchdown="ground", land=0.85, t_adapt=2.0, T_min=0.08, t_dead=0.1):
    """Closed loop. mode 'stand' | 'trot' (diagonal pairs swap every gait_T, duty < 1 adds flight);
    k_cap is the foothold capture gain (0 disables capture). cfg: changes to CFG for this run.
    vx, vy, wz may be callables of time. Returns (log, upright).
    The swing feet: touchdown 'ground' lands each on the ground plane under it (the stance feet's height, seen from
    the tilted trunk), 'home' at the home pose's height; their horizontal progress reaches the foothold by the phase
    land. t_adapt: the gait steps faster when the measured velocity departs from the command by more than t_dead,
    half-period gait_T/(1 + t_adapt max(0, |v - v_cmd| - t_dead)), at least T_min (0: gait_T always).
    touchdown='home', land=1, t_adapt=0 is the original controller.
    obstacles: (x, y, r) cylinders and (x, y, z, r) spheres kept clear of the trunk's body spheres
    (KEEPOUT_CFG) by keep-out rows in the ADMM; steer bends the walking direction around them. The log
    then also holds per tick the trunk xy, the body-sphere clearance (m), obstacle contacts, the plan's
    smallest clearance over the horizon, the active keep-out rows, the largest row multiplier and the
    steering heading offset (rad)."""
    C = dict(CFG, **(cfg or {}))
    if set(C) != set(CFG):
        raise ValueError(f"unknown settings: {sorted(set(C) - set(CFG))}")
    compiled = bool(C["compiled"])
    obs = obstacle_array(obstacles) if obstacles is not None and len(obstacles) else None
    NH, DTH, NIT, TOL = C["N"], C["dt"], C["iters"], C["tol"]
    yaw_ref = float(sim.trunk_rpy()[2]); I_yaw = 0.0
    m_tot = sim.mass
    I_BODY = np.diag([0.1268, 0.394, 0.4229])                 # composite inertia at home stance (roll, pitch, yaw)
    if legs is None:
        legs = learn_operators()
    sim.reset(); dt = sim.control_dt
    mg = sim.mass*9.81; MU = 0.7; z0 = 0.27; T = float(gait_T); CLR = 0.06
    home = {i: kin.fk_leg(kin.HOME_LEG, kin.HIP_OFFSETS[i], kin.THIGH_Y[i]) for i in range(4)}
    f_nom = {i: np.array([0., 0., mg/4]) for i in range(4)}
    Q_trk = np.diag([400., 400., 400., 30., 30., 15.])
    for _ in range(200):                                      # settle at the home pose
        q, qd = sim.leg_state(); sim.step(80*(sim.q_home-q) - 2*qd + sim.bias_torque())
    nst = int(seconds/dt); cmd = (vx, vy, wz); live = any(callable(c) for c in cmd)
    h_state = {}
    log = {k: [] for k in ["roll", "pitch", "yaw", "z", "wz", "vx", "qpos"] +
           (["xy", "clear", "hits", "plan_clear", "rows", "lam", "steer"] if obs is not None else [])}
    swing_q = {i: kin.HOME_LEG.copy() for i in range(4)}; t0 = time.time()
    gz_meas, gphase = None, 0.0                               # the stance feet's height (world); the gait phase
    yaw_off, yaw_un = 0.0, yaw_ref
    bod = np.asarray(KEEPOUT_CFG["bodies"], float)
    prog = None; python_path = not compiled                   # the reference path: the tick in Python
    if compiled:
        prog = CT.Program(legs, C, NH, DTH, dt, m_tot, mg, MU, 0.005, TOL, Q_trk, CLR, NO=0 if obs is None else len(obs),
                          NB=0 if obs is None else len(bod), ko=KEEPOUT_CFG["rows"], I_body=I_BODY)
    for stp in range(nst):
        t = stp*dt
        if live:
            vx, vy, wz = (c(t) if callable(c) else c for c in cmd)
        q_all, qd_all = sim.leg_state(); pos, tw = sim.trunk_pose()[0][:3], sim.trunk_pose()[1]
        rpy = sim.trunk_rpy(); R = quat2R(sim.trunk_pose()[0][3:7]); com = pos.copy()
        feet = sim.foot_pos_world(); bias = sim.bias_torque()
        bias_st = bias - sim.passive_torque()                 # stance feedforward: also cancels the joints' damping
        Tc = T                                                # this tick's half-period
        if t_adapt > 0:                                       # step faster when the velocity departs from the command
            vb0 = R.T @ tw[0:3]
            Tc = max(T_min, T/(1.0 + t_adapt*max(0.0, float(np.hypot(vb0[0] - vx, vb0[1] - vy)) - t_dead)))
            phi_now = gphase; gphase = gphase + dt/Tc
        if mode == "trot":
            if t_adapt > 0:
                ph = int(phi_now) % 2; s_ph = phi_now % 1.0
            else:
                ph = int(t/T) % 2; s_ph = (t % T)/T
            stance = DIAG[ph] if s_ph < duty else []
            lifted = DIAG[ph] if (duty < 1.0 and s_ph >= duty) else []
        else:
            stance = [0, 1, 2, 3]; s_ph = 0.0; lifted = []
        reach = set(); cvec = None
        if mode == "trot":                                    # force only to feet that are down:
            cvec = sim.contacts(); sched_now = set(stance)    # late feet reach, early feet join
            reach = {i for i in sched_now if cvec[i] < 0.5}
            early = {i for i in range(4) if i not in sched_now and cvec[i] > 0.5 and s_ph > 0.6}
            gated = sorted((sched_now - reach) | early)
            stance = gated if gated else sorted(sched_now)
            if not gated: reach = set()
        ez_ = z0 - pos[2]
        yaw_ref += wz*dt
        wz_ff = 0.0
        if obs is not None and steer:                         # walk around: offset the heading reference
            lim = KEEPOUT_CFG["steer"]["rate"]*dt
            wz_ff = float(np.clip(steer_offset(pos, yaw_ref, (vx, vy), obs, yaw_off) - yaw_off, -lim, lim))/dt
            yaw_off += wz_ff*dt
        e_yaw = (rpy[2] - yaw_ref - yaw_off + np.pi) % (2*np.pi) - np.pi
        I_yaw = np.clip(I_yaw + e_yaw*dt, -0.4, 0.4)
        e_yaw = e_yaw + 1.5*I_yaw
        cy_, sy_ = np.cos(rpy[2]), np.sin(rpy[2])            # world axes throughout: grasp-map moments are world-frame
        Rz = np.array([[cy_, -sy_, 0.], [sy_, cy_, 0.], [0., 0., 1.]])
        w_w = R @ tw[3:6]
        e_th_w = Rz @ np.array([rpy[0], rpy[1], 0.]) + np.array([0., 0., e_yaw])
        v_ref_w = Rz @ np.array([vx, vy, 0.])
        I_W = Rz @ I_BODY @ Rz.T
        v_b = R.T @ tw[0:3]
        v_fwd = float(np.clip(v_b[0], -0.2, 1.2))            # Raibert footholds from MEASURED speed
        stride = v_fwd*(2*Tc)*0.5; stride_y = vy*(2*Tc)*0.5
        cap_x = float(np.clip(k_cap*(v_fwd - vx), -0.06, 0.06))
        if touchdown == "ground":                             # the ground plane under each foot, from the trunk
            st_now = [i for i in range(4) if (cvec[i] > 0.5 if cvec is not None else i in stance)]
            if st_now:
                gz_meas = float(np.mean([feet[i][2] for i in st_now]))
        if touchdown == "ground" and gz_meas is not None:
            zt = [(gz_meas - pos[2] - R[2, 0]*home[i][0] - R[2, 1]*home[i][1])/R[2, 2] for i in range(4)]
        else:                                                 # (or before any foot has touched the ground)
            zt = [home[i][2] for i in range(4)]
        prev = {}                                             # per-step swing references (preview)
        for i in (range(4) if python_path else ()):           # swing targets (they do not depend on the solve)
            if i not in stance:
                pr = min(s_ph/land, 1.0)                      # horizontal progress: at the foothold by s = land
                dpsi = (wz + wz_ff)*(2*Tc)*(pr-0.5); cz, sz = np.cos(dpsi), np.sin(dpsi); hf = np.r_[home[i][:2], zt[i]]
                fr = np.array([cz*hf[0]-sz*hf[1], sz*hf[0]+cz*hf[1], hf[2]])
                if i in lifted:                               # flight: tuck back, ready to sweep
                    ft = fr + np.array([-0.45*stride, k_cap*v_b[1], 0.04])
                elif i in reach:                              # late touchdown: reach down at the foothold
                    ft = fr + np.array([stride*0.5, stride_y*0.5 + k_cap*v_b[1], -0.03])
                else:
                    ft = fr + np.array([stride*(pr-0.5) + cap_x, stride_y*(pr-0.5) + k_cap*v_b[1],
                                        arc_height(s_ph, CLR)[0]])
                swing_q[i] = ik_leg(ft, swing_q[i], kin.HIP_OFFSETS[i], kin.THIGH_Y[i])
                Nsw = legs[i].N
                if i in lifted or i in reach:                 # held targets: the same reference at every step
                    prev[i] = (np.tile(swing_q[i], (Nsw, 1)), np.zeros((Nsw, 3)))
                else:
                    prev[i] = swing_preview(swing_q[i], ft, hf, kin.HIP_OFFSETS[i], kin.THIGH_Y[i], s_ph, Tc,
                                            dt, Nsw, wz + wz_ff, stride, stride_y, cap_x, k_cap*v_b[1], CLR, land)
        sched = ([[0, 1, 2, 3]]*NH if mode != "trot"
                 else [DIAG[int((t + k*DTH)/T) % 2] if ((t + k*DTH) % T)/T < duty else [] for k in range(NH)]
                 if t_adapt <= 0 else
                 [DIAG[int(phi_now + k*DTH/Tc) % 2] if (phi_now + k*DTH/Tc) % 1.0 < duty else [] for k in range(NH)])
        tdo_k = ([max(0.0, int((t + k*DTH)/T)*T - t) for k in range(NH)] if t_adapt <= 0 else   # time to touchdown
                 [max(0.0, (int(phi_now + k*DTH/Tc) - phi_now)*Tc) for k in range(NH)])
        if mode == "trot":
            sched[0] = list(stance)                           # the feet sensed down now
            gz = float(np.mean([feet[i][2] for i in stance])) if stance else 0.0
            v_cmd_w = Rz @ np.array([vx, vy, 0.])
            Gs_seq = []
            for k, st in (enumerate(sched) if python_path else ()):   # feet due to land advance with the command
                com_k = com + v_cmd_w*(k*DTH)                 # until their touchdown, then hold
                fk = {}
                for i in st:
                    tdo = tdo_k[k]
                    fk[i] = np.r_[(feet[i] + v_cmd_w*tdo)[:2], gz] if tdo > 0.0 else feet[i]
                Gs_seq.append(grasp_maps(fk, com_k, st))
        elif python_path:
            Gs_seq = [grasp_maps(feet, com, st) for st in sched]
        vd = [v_ref_w - 25.0*np.array([0., 0., -ez_]) for _ in range(NH)]
        wd = [np.array([0., 0., wz + wz_ff]) - np.array([40., 40., 3.5])*e_th_w for _ in range(NH)]
        ko = None
        if obs is not None:                                   # pose [p, Theta] with unwrapped yaw
            yaw_un += (rpy[2] - yaw_un + np.pi) % (2*np.pi) - np.pi
            ko = dict(KEEPOUT_CFG["rows"], obstacles=obs, bodies=bod,
                      pose0=np.r_[pos, Rz @ np.array([rpy[0], rpy[1], 0.]) + np.array([0., 0., yaw_un])])
        aux = None
        if compiled:                                          # the whole tick as one compiled program (compiled_tick)
            trot = mode == "trot"; act_ = np.zeros((4, NH))
            for k, st in enumerate(sched):
                act_[st, k] = 1.0
            inp = dict(x0=np.concatenate([tw[0:3], w_w]), vd=vd[0], wd=wd[0], I_W=I_W, act=act_, com=com, feet=feet,
                       q=q_all, qd=qd_all, bias=bias, bias_st=bias_st, Rb=R, s_ph=s_ph, T=Tc, wzt=wz + wz_ff,
                       stride=stride, stride_y=stride_y, cap_x=cap_x, kcy=k_cap*v_b[1],
                       tdo=tdo_k if trot else 0.0, zt=zt, land=land,
                       adv=v_cmd_w if trot else 0.0, gz=gz if trot else 0.0,
                       lifted=[float(i in lifted) for i in range(4)], reach=[float(i in reach) for i in range(4)])
            if len(sched[0]) < 4:                             # swing legs: their reaction on the trunk
                inp["Mbj"] = sim.base_leg_inertia()
            share = C["share"]*np.ones(4)                     # only freely swinging legs are coupled
            share = share*((cvec if cvec is not None else sim.contacts()) < 0.5)
            if obs is not None:
                inp.update(pose0=ko["pose0"], obs=obs, bod=bod)
            if prog.cache:                                    # the yaw frame of the cached factorization
                inp["Rz"] = Rz
            prog.fill(share=share, **inp)
            aux = prog.step(NIT)
        if python_path:                                       # the reference path: the same tick around the call
            mkw = _tick_inputs(legs, sim, q_all, qd_all, bias, R, sched, stance, swing_q, f_nom, h_state.get("h"), NH,
                               DTH, dt, prev, bias_st, C, cvec if cvec is not None else sim.contacts())
            CA.solve(np.concatenate([tw[0:3], w_w]), vd, wd, Gs_seq, f_nom, Q_trk, m_tot, I_W, DTH, NH, 0.005, MU, mg,
                     iters=NIT, state=h_state, shift=dt/DTH, tol=TOL, keepout=ko,
                     cache=dict(Rz=Rz, I_body=I_BODY) if ko is None else None, **mkw)
            tau = h_state["h"]["tau"].reshape(12).copy()      # the optimization's own output
        elif obs is not None:                                 # the plan's pose, rows and multipliers, for the log
            h_state["h"] = dict(xp=aux["xp"], on=aux["on"], lamc=aux["lamc"])
        if compiled:
            tau = aux["tau"].reshape(12).copy()
        sim.step(tau)
        for k, v in (("roll", rpy[0]), ("pitch", rpy[1]), ("yaw", rpy[2])):
            log[k].append(np.degrees(v))
        log["z"].append(sim.trunk_z()); log["wz"].append(tw[5]); log["vx"].append(tw[0])
        log["qpos"].append(sim.d.qpos.copy())
        if obs is not None:
            hh = h_state["h"]; cp, sp = np.cos(hh["xp"][:, 5:6]), np.sin(hh["xp"][:, 5:6])
            plan = hh["xp"][:, None, :3] + np.stack([cp*bod[:, 0] - sp*bod[:, 1], sp*bod[:, 0] + cp*bod[:, 1],
                                                     np.broadcast_to(bod[:, 2], cp.shape[:1] + bod[:, 2].shape)], -1)
            log["xy"].append(pos[:2].copy()); log["hits"].append(sim.obstacle_contacts())
            log["clear"].append(keepout_clearance(pos[None] + bod[:, :3] @ R.T, obs, bod))   # before this tick's step
            log["plan_clear"].append(keepout_clearance(plan, obs, bod)); log["rows"].append(int(hh["on"].sum()))
            log["lam"].append(float(hh["lamc"].max())); log["steer"].append(yaw_off)
        if sim.trunk_z() < 0.12:
            if verbose: print(f"  FELL at t={t:.2f}s")
            break
    L = {k: np.array(v) for k, v in log.items()}; up = sim.trunk_z() > 0.12
    if verbose:
        tilt = np.maximum(np.abs(L["roll"]), np.abs(L["pitch"])).max()
        turn = f" | turn {L['yaw'][-1] - L['yaw'][0]:+.0f} deg" if wz else ""
        keep = (f" | clearance min {100*L['clear'].min():+.1f} cm | obstacle contacts {int((L['hits'] > 0).sum())} ticks"
                if obs is not None else "")
        print(f"  {mode} | tilt max {tilt:.1f} deg | z {L['z'][-1]:.3f}{turn}{keep} | "
              f"{nst/(time.time() - t0):.0f} steps/s | {'UP' if up else 'FELL'}")
    return L, up


if __name__ == "__main__":
    env = os.environ.get
    legs = learn_operators()
    obstacles = [tuple(float(v) for v in o.split(",")) for o in env("OBST", "").split(";") if o.strip()] or None
    sim = TorqueSim(control_dt=0.005, obstacles=obstacles)
    run(sim, legs, env("MODE", "trot"), float(env("SECONDS", "6")), vx=float(env("VX", "0")),
        wz=float(env("WZ", "0")), vy=float(env("VY", "0")), gait_T=float(env("GAIT_T", "0.10")), obstacles=obstacles,
        steer=env("STEER", "1") != "0")
    sim.hold()
