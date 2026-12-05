"""The cached factorization of the shared step is the world frame's, and the controller's two paths agree: the whole
tick as one compiled program and the same tick in Python (the reference path)."""
import numpy as np
import pytest
import koopman_admm as KA, consensus_admm as CA
import reference_qp as RQ, harness as H
from torque_sim import TorqueSim


@pytest.fixture(scope="module")
def legs():
    return KA.learn_operators()


def _run(legs, kw, cfg, obstacles=None):
    return KA.run(TorqueSim(control_dt=0.005, obstacles=obstacles), legs, verbose=False, cfg=cfg, **kw)[0]["qpos"]


def test_the_cached_factorization_is_the_world_frames():
    """The cache's premise: in the trunk's yaw frame the shared step's matrix Q_W N_k + rho I depends only on the agents
    per step n_k. Its cached inverse, turned to world axes, is the inverse of the world-frame matrix built from
    I_W = Rz I_body Rz', at any yaw and agent pattern, with the same rho."""
    I_body, Q, m, dt, N = np.diag([0.1268, 0.394, 0.4229]), np.diag([400., 400., 400., 30., 30., 15.]), 12.0, 0.02, 8
    const = CA.factor_settings(I_body, Q, m, dt)
    rng = np.random.default_rng(0)
    for yaw in (0.0, 0.7, -2.4, 3.1):
        c, s = np.cos(yaw), np.sin(yaw); Rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        Bd = np.zeros((6, 6)); Bd[:3, :3] = dt/m*np.eye(3); Bd[3:, 3:] = dt*np.linalg.inv(Rz @ I_body @ Rz.T)
        S_w = np.kron(np.tril(np.ones((N, N))), Bd)
        QW = S_w.T @ np.kron(np.eye(N), Q) @ S_w
        rho = 0.1*np.trace(QW)/(6*N)
        T = np.kron(np.eye(2*N), Rz)                              # world = T @ yaw frame, per step [v; w]
        for _ in range(5):
            n_k = rng.integers(0, 5, N).astype(float); n_k[:2] += rng.integers(0, 3)   # swing legs at steps 0, 1
            fac = CA.yaw_factor(const, n_k)
            Md = np.linalg.inv(QW @ np.kron(np.diag(n_k), np.eye(6)) + rho*np.eye(6*N))
            assert abs(float(fac["rho"]) - rho) < 1e-12*rho
            assert np.abs(T @ np.asarray(fac["Md"]) @ T.T - Md).max() < 1e-9*np.abs(Md).max(), (yaw, n_k)


def test_the_cache_needs_a_yaw_invariant_weight():
    Q = np.diag([400., 300., 400., 30., 30., 15.])                # x and y weighted differently
    assert not CA.yaw_invariant(Q) and CA.yaw_invariant(np.diag([400., 400., 400., 30., 30., 15.]))
    with pytest.raises(ValueError):
        CA.factor_settings(np.diag([0.1, 0.4, 0.4]), Q, 12.0, 0.02)


@pytest.mark.parametrize("case", ["trot", "flying", "headon rows+steer"])
def test_compiled_tick_equals_the_python_path(legs, case):
    if case == "trot":
        kw, obs = dict(mode="trot", seconds=1.5, vx=0.3), None
    elif case == "flying":
        kw, obs = dict(mode="trot", seconds=1.5, vx=0.45, gait_T=0.30, duty=0.8), None
    else:
        kw = H.scenario_kw("headon", "rows+steer") | dict(seconds=4.0); obs = kw.pop("obstacles")
        kw["obstacles"] = obs
    a = _run(legs, kw, dict(compiled=True), obs)
    b = _run(legs, kw, dict(compiled=False), obs)
    assert a.shape == b.shape and np.abs(a - b).max() < 1e-7
