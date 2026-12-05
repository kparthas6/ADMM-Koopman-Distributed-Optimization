"""The method: the consensus ADMM's fixed point is the optimum of the joint QP over every decision at once
(experiments/reference_qp.py, built independently from the tick's inputs and solved by an interior-point method), on
ticks captured from closed-loop runs: standing, trotting and flying trot with coupled swing legs, keep-out rows, and the
same ticks with constraints made binding (stance torque limits, swing torque box, normal-force cap, rows at a wall).
Also: the predicted plan is the single-rigid-body rollout of the net wrench; a converged state is a fixed point; far
obstacles change nothing."""
import copy
import numpy as np
import pytest
import reference_qp as RQ, harness as H

ITERS = 1500


@pytest.fixture(scope="module")
def ticks():
    legs = RQ.KA.learn_operators()
    t = {}
    c = RQ.capture(dict(mode="trot", seconds=1.0, vx=0.3), {60, 133}, legs=legs)
    t["trot, two legs swinging"], t["trot, all feet down"] = c
    sw = lambda name: np.asarray(t[name]["args"]["swing_agents"]["mask"])
    assert sw("trot, two legs swinging").sum() == 2 and not sw("trot, all feet down").any()   # what the names say
    assert len(t["trot, all feet down"]["args"]["Gs"][0]) == 4
    t["flying trot, flight"] = RQ.capture(dict(mode="trot", seconds=1.0, vx=0.45, gait_T=0.30, duty=0.8), {85}, legs=legs,
                                          cfg=dict(gate=0.0))[0]
    assert sw("flying trot, flight").sum() == 2 and min(len(g) for g in t["flying trot, flight"]["args"]["Gs"]) == 0
    t["stand"] = RQ.capture(dict(mode="stand", seconds=0.3), {40}, legs=legs)[0]
    t["head-on cylinder, rows + steering"] = RQ.capture(H.scenario_kw("headon", "rows+steer") | dict(seconds=2.7), {520},
                                                        legs=legs)[0]
    t["wall, rows binding"] = RQ.capture(H.scenario_kw("wall", "rows") | dict(seconds=5.0), {800}, legs=legs)[0]
    return t


def _tight(c, tl=None, ul=None, fz=None):
    c = copy.deepcopy(c); a = c["args"]
    if tl:
        a["torque"]["lim"] = np.broadcast_to(np.asarray(a["torque"]["lim"], float), (4, 3))*tl
    if ul:
        a["swing_agents"]["lim"] = np.asarray(a["swing_agents"]["lim"])*ul
    if fz:
        a["fz_max"] = fz
    return c


CASES = ["trot, all feet down", "trot, two legs swinging", "flying trot, flight", "stand",
         "head-on cylinder, rows + steering", "wall, rows binding",
         ("flying trot, flight", dict(tl=0.25)), ("flying trot, flight", dict(ul=0.1)), ("flying trot, flight", dict(fz=40.0))]


@pytest.mark.parametrize("case", CASES, ids=lambda c: c if isinstance(c, str) else f"{c[0]}, {c[1]}")
def test_fixed_point_is_the_joint_qp_optimum(ticks, case):
    c = ticks[case] if isinstance(case, str) else _tight(ticks[case[0]], **case[1])
    ref = RQ.joint_qp(c)
    W, h = RQ.admm(c, ITERS)
    scale = max(1.0, np.abs(ref["W"]).max())
    assert np.abs(W - ref["W"]).max() < 1e-9*scale
    assert np.abs(h["f"] - ref["f"]).max() < 1e-9*scale
    assert np.abs(h["Usw"] - ref["U"]).max() < 1e-9*max(1.0, np.abs(ref["U"]).max())


def test_the_binding_cases_bind(ticks):
    """The tightened cases have a constraint at its bound at the optimum, so they test the constrained solve."""
    for name, kw in [("flying trot, flight", dict(tl=0.25)), ("flying trot, flight", dict(ul=0.1)),
                     ("flying trot, flight", dict(fz=40.0)), ("wall, rows binding", {})]:
        c = _tight(ticks[name], **kw) if kw else ticks[name]
        assert RQ.joint_qp(c)["max_violation"] > -1e-7, (name, kw)
    c = ticks["wall, rows binding"]; ref = RQ.joint_qp(c); E = RQ.rollout_maps(c["args"])[2]
    assert ref["rows"] > 0 and np.any(c["args"]["swing_agents"]["mask"])     # with the swing legs' free response E
    assert max(coef @ (ref["W"] - E).reshape(-1) - lim for _, coef, lim, on in RQ.reference_rows(c) if on) > -1e-7


@pytest.mark.parametrize("name", ["head-on cylinder, rows + steering", "wall, rows binding"])
def test_the_plan_is_the_rollout_of_the_net_wrench(ticks, name):
    c = ticks[name]
    W, h = RQ.admm(c, 400, warm=True)
    plan = RQ.srb_plan(W, c["args"], c["keepout"]["pose0"])
    assert np.abs(plan - h["xp"]).max() < 1e-10


@pytest.mark.parametrize("name", ["stand", "trot, all feet down"])
def test_a_converged_state_stays_put(ticks, name):
    """Warm-started from its own converged state with no time passed (shift 0; with swing legs the warm start moves
    their plans on by a model step, as time has passed), one iteration leaves it where it is."""
    c = ticks[name]
    assert not np.any(c["args"]["swing_agents"]["mask"])
    W, h = RQ.admm(c, 3000)
    c2 = copy.deepcopy(c); c2["state"] = {"h": h}; c2["shift"] = 0.0
    W1, _ = RQ.admm(c2, 1, warm=True)
    assert np.abs(W1 - W).max() < 1e-10


def test_far_obstacles_change_nothing(ticks):
    """Also the shared step's two factorizations: cached without keep-out rows, built with them (none active here)."""
    c = copy.deepcopy(ticks["trot, two legs swinging"])
    W0, h0 = RQ.admm(c, 8)
    c["keepout"] = dict(RQ.KA.KEEPOUT_CFG["rows"], obstacles=RQ.KA.obstacle_array([(9.0, 9.0, 0.2)]),
                        bodies=np.asarray(RQ.KA.KEEPOUT_CFG["bodies"], float), pose0=np.r_[0.0, 0.0, 0.27, 0, 0, 0])
    W1, h1 = RQ.admm(c, 8)
    assert h1["on"].sum() == 0 and np.abs(W1 - W0).max() < 1e-9
