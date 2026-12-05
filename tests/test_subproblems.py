"""The ADMM's agents are solved exactly: the stance feet's friction pyramid (pyramid.py, active-set enumeration) and
the swing plans' torque box (box_qp.py), against a general QP solver and the KKT conditions."""
import numpy as np
import jax.numpy as jnp, qpax
import pyramid as PY
import box_qp as BQ


def _pyramid_reference(P, g, mu, fz_max):
    A = np.array([[1, 0, -mu], [-1, 0, -mu], [0, 1, -mu], [0, -1, -mu], [0, 0, 1.], [0, 0, -1.]])
    h = np.array([0, 0, 0, 0, fz_max, 0.])
    return np.asarray(qpax.solve_qp(jnp.asarray(P), jnp.asarray(-g), jnp.zeros((0, 3)), jnp.zeros(0), jnp.asarray(A),
                                    jnp.asarray(h), solver_tol=1e-12)[0])


def test_pyramid_is_exact():
    """Random Hessians and linear terms, cases inside the pyramid, on its faces, edges, the cap and the apex."""
    rng = np.random.default_rng(0)
    S = 400
    Ms = rng.normal(size=(S, 3, 3)); P = np.einsum('sab,scb->sac', Ms, Ms) + 0.1*np.eye(3)
    g = rng.normal(0, 60, (S, 3)); g[:, 2] += rng.uniform(-80, 200, S)
    mu, fz_max = 0.7, 120.0
    f = np.asarray(PY.solve(PY.factor(jnp.asarray(P), mu, fz_max), jnp.asarray(g)))
    worst = 0.0
    for s in range(S):
        ref = _pyramid_reference(P[s], g[s], mu, fz_max)
        worst = max(worst, np.abs(f[s] - ref).max()/max(1.0, np.abs(ref).max()))
    assert worst < 1e-8, worst


def test_box_qp_kkt():
    """exact_box on random, some ill-conditioned, Hessians: the KKT conditions of min 1/2 U'KU + c'U, |U| <= lim."""
    rng = np.random.default_rng(1)
    for trial in range(30):
        n = 18
        Q_, _ = np.linalg.qr(rng.normal(size=(n, n)))
        ev = np.logspace(-3 if trial % 3 == 0 else 0, 3, n)
        K = Q_ @ np.diag(ev) @ Q_.T; K = 0.5*(K + K.T)
        c = rng.normal(0, 50, n); lim = rng.uniform(0.5, 5.0, n)
        U = np.asarray(BQ.exact_box(jnp.asarray(K), jnp.asarray(c), jnp.asarray(lim)))
        grad = K @ U + c; tol = 1e-6*max(1.0, np.abs(grad).max())
        assert np.all(np.abs(U) <= lim + 1e-12)
        inside = np.abs(U) < lim - 1e-9
        assert np.all(np.abs(grad[inside]) < tol), (trial, np.abs(grad[inside]).max())
        up, lo = U >= lim - 1e-9, U <= -lim + 1e-9
        assert np.all(grad[up] < tol) and np.all(grad[lo] > -tol), trial
