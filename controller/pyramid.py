"""The stance agents' subproblem in the ADMM (consensus_admm): for each (foot, horizon step), exactly,

    min 1/2 f'Pf - g'f   s.t.  |f_x|, |f_y| <= mu f_z,  0 <= f_z <= f_z,max      (the friction pyramid)

P is fixed for a tick, so factor() inverts the KKT matrix of every candidate active set once, and solve() then
evaluates all 19 candidates (unconstrained, 5 single bounds, 8 edges, 4 cap vertices, the apex) per iteration and
keeps the feasible, KKT-consistent one with the lowest cost."""
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)

_SETS1 = [[0], [1], [2], [3], [4]]                     # one active bound
_SETS2 = [[0, 2], [0, 3], [1, 2], [1, 3],              # two facets, or facet + cap
          [0, 4], [1, 4], [2, 4], [3, 4]]
_SETS3 = [[0, 2, 4], [0, 3, 4], [1, 2, 4], [1, 3, 4]]  # cap-face vertices


def _inv1(M):
    return 1.0/M


def _inv2(M):
    a, b = M[..., 0, 0], M[..., 0, 1]
    c, d = M[..., 1, 0], M[..., 1, 1]
    det = a*d - b*c
    return jnp.stack([jnp.stack([d, -b], -1), jnp.stack([-c, a], -1)], -2)/det[..., None, None]


def _inv3(M):
    """Batched 3x3 adjugate inverse; unlike a LAPACK call it fuses into the XLA graph."""
    a, b, c = M[..., 0, 0], M[..., 0, 1], M[..., 0, 2]
    d, e, f = M[..., 1, 0], M[..., 1, 1], M[..., 1, 2]
    g, h, i = M[..., 2, 0], M[..., 2, 1], M[..., 2, 2]
    det = a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)
    r0 = jnp.stack([e*i - f*h, c*h - b*i, b*f - c*e], -1)
    r1 = jnp.stack([f*g - d*i, a*i - c*g, c*d - a*f], -1)
    r2 = jnp.stack([d*h - e*g, b*g - a*h, a*e - b*d], -1)
    return jnp.stack([r0, r1, r2], -2)/det[..., None, None]


def factor(P, mu, fz_max):
    """Every candidate active set's KKT inverse for the subproblems with Hessians P (S, 3, 3), once per tick (P is
    fixed across the ADMM's iterations). fz_max: a scalar or one per subproblem (S,)."""
    A = jnp.array([[1., 0., -mu], [-1., 0., -mu], [0., 1., -mu], [0., -1., -mu],
                   [0., 0., 1.], [0., 0., -1.]])
    S = P.shape[0]
    fzv = jnp.broadcast_to(jnp.asarray(fz_max, P.dtype), (S,))
    hS = jnp.zeros((S, 6)).at[:, 4].set(fzv)                     # only the cap row varies
    Pinv = _inv3(P)
    pre = dict(P=P, Pinv=Pinv, A=A, h=hS, K=[], Ah=[])
    for sets in (_SETS1, _SETS2, _SETS3):
        r = len(sets[0])
        Ag = jnp.stack([A[jnp.array(cs)] for cs in sets])            # (C, r, 3)
        hg = jnp.stack([hS[:, jnp.array(cs)] for cs in sets], axis=1)  # (S, C, r)
        PiAt = jnp.einsum('sjk,crk->scjr', Pinv, Ag)                 # P^-1 A'
        Sc = jnp.einsum('crj,scjq->scrq', Ag, PiAt)                  # A P^-1 A' (Schur)
        Sinv = {1: _inv1, 2: _inv2, 3: _inv3}[r](Sc)
        TR = jnp.einsum('scjr,scrq->scjq', PiAt, Sinv)               # P^-1 A' S^-1
        TL = Pinv[:, None] - jnp.einsum('scjq,sckq->scjk', TR, PiAt)
        Kinv = jnp.zeros((S, len(sets), 3 + r, 3 + r))
        Kinv = Kinv.at[:, :, :3, :3].set(TL)
        Kinv = Kinv.at[:, :, :3, 3:].set(TR)
        Kinv = Kinv.at[:, :, 3:, :3].set(jnp.swapaxes(TR, 2, 3))
        Kinv = Kinv.at[:, :, 3:, 3:].set(-Sinv)
        pre['K'].append(Kinv); pre['Ah'].append((Ag, hg))
    return pre


def solve(pre, g):
    """The exact minimizer for every row of g (S, 3): of the 19 candidates, the feasible, KKT-consistent one with the
    lowest objective."""
    A, hS = pre['A'], pre['h']
    S = g.shape[0]
    fs = [jnp.einsum('sab,sb->sa', pre['Pinv'], g)[:, None]]         # unconstrained
    ok = [jnp.ones((S, 1), bool)]
    for Kinv, (Ag, hg) in zip(pre['K'], pre['Ah']):
        C, r = Ag.shape[0], Ag.shape[1]
        rhs = jnp.concatenate([jnp.broadcast_to(g[:, None], (S, C, 3)), hg], axis=2)
        x = jnp.einsum('scab,scb->sca', Kinv, rhs)
        fs.append(x[..., :3]); ok.append((x[..., 3:] >= -1e-7).all(-1))
    fs.append(jnp.zeros((S, 1, 3))); ok.append(jnp.ones((S, 1), bool))   # pyramid apex
    F = jnp.concatenate(fs, axis=1)                                   # (S, 19, 3)
    OK = jnp.concatenate(ok, axis=1)
    feas = (jnp.einsum('ab,scb->sca', A, F) <= hS[:, None] + 1e-7).all(-1)
    J = 0.5*jnp.einsum('sca,sab,scb->sc', F, pre['P'], F) - jnp.einsum('sca,sa->sc', F, g)
    J = jnp.where(OK & feas, J, jnp.inf)
    best = jnp.argmin(J, axis=1)
    return jnp.take_along_axis(F, best[:, None, None], axis=1)[:, 0]
