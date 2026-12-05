"""The swing agents' box QP inside the ADMM (consensus_admm), solved exactly when the unconstrained step leaves the
box: min 1/2 U'KU + c'U, |U| <= lim, for any symmetric positive definite K (an agent's K = H + 2 rho G'G can be
ill-conditioned), by qpax's interior point in float64 to 1e-12. Traceable: it runs inside the compiled tick."""
import jax.numpy as jnp, qpax


def exact_box(K, c, lim):
    n = c.shape[0]; M = jnp.concatenate([jnp.eye(n), -jnp.eye(n)])
    return jnp.clip(qpax.solve_qp(K, c, jnp.zeros((0, n)), jnp.zeros(0), M, jnp.concatenate([lim, lim]),
                                  solver_tol=1e-12)[0], -lim, lim)
