"""Closed-loop checks (slow: --runslow).

The rebuild: the original ADMM-Koopman-Quadruped's recorded runs (results/time_controller.json of 2026-11-11, MuJoCo
3.15.0, JAX 0.11.2, NumPy 2.5.4) are reproduced to within 1e-9. The original built the shared step's factorization
every tick; this controller takes it from the cache, the same equation to round-off. The original placed its swing
feet and timed its gait differently (harness.ORIGINAL_FEET), so these runs pass its settings; those settings are now
inputs of the compiled tick, which moves it by round-off too (the largest difference in these runs is 5.2e-10). With other versions the numbers can differ beyond that, so the comparison is skipped there.

The limits: at the Go2 benchmarks' trot half-period, 0.25 s, the robot walks a 1.0 m/s command, stepped from standstill
or ramped, and stays up after a 120 N sideways push (limits.py has the sweeps).

The obstacle scenarios: with keep-out rows and steering the robot passes every course upright without touching; rows
alone hold it at the wall; without the keep-out it walks into the cylinder."""
import importlib.metadata as md
import numpy as np
import pytest
import koopman_admm as KA
import harness as H
from torque_sim import TorqueSim

pytestmark = pytest.mark.slow
LOCK = dict(mujoco="3.15.0", jax="0.11.2", jaxlib="0.11.2", numpy="2.5.4")
ORIGINAL = {   # run: (speed, peak tilt) for the controller, the same without coupling, the Python reference path
    "trot03": [(0.23894383903953997, 0.6635183937110892), (0.2358304194519436, 0.6094807070006485),
               (0.23894383903651667, 0.6635183937988479)],
    "trot_T030_10s": [(0.38018819659622727, 0.8011457227448748), (0.38048509273382425, 0.7956703629561065),
                      (0.380188196594872, 0.8011457225790376)],
    "flying": [(0.4437350978331936, 1.1878750913577336), (0.4426687838139661, 1.1825819590239857),
               (0.4437350978298478, 1.1878750914532699)],
    "turn": [(0.010778796976032854, 0.3768779393653744), (0.012178003335223645, 0.38626466217505173),
             (0.010778796977042404, 0.37687793946088244)],
    "headon": [(0.26587624759276607, 0.6256178658190135), (0.2641599028196889, 0.6002567171505703),
               (0.26587624759120054, 0.625617865888867)],
    "wall": [(0.2466793771172112, 0.6555072482826856), (0.24650168853023088, 0.6535394104317697),
             (0.2466793771100033, 0.6555072481627788)],
}
CONFIGS = [{}, dict(share=0.0), dict(compiled=False)]


@pytest.fixture(scope="module")
def legs():
    return KA.learn_operators()


@pytest.mark.parametrize("run", list(ORIGINAL))
def test_reproduces_the_original(legs, run):
    off = {k: v for k, v in LOCK.items() if md.version(k) != v}
    if off:
        pytest.skip(f"versions differ from the original's ({off}): not comparable to the last digit")
    for cfg, (speed, tilt) in zip(CONFIGS, ORIGINAL[run]):
        if run in H.SCENARIOS:
            kw = H.scenario_kw(run, "rows+steer"); sim = TorqueSim(control_dt=0.005, obstacles=kw["obstacles"])
        else:
            kw = dict(H.RUNS[run][1]); sim = TorqueSim(control_dt=0.005)
        L, up = KA.run(sim, legs, verbose=False, cfg=cfg, **H.ORIGINAL_FEET, **kw)
        r = H.summarize(L, up, kw)
        assert abs(r["speed"] - speed) < 1e-9 and abs(r["tilt_max"] - tilt) < 1e-9, (run, cfg, r["speed"] - speed,
                                                                                   r["tilt_max"] - tilt)


@pytest.mark.parametrize("name", list(H.SCENARIOS))
def test_rows_and_steering(legs, name):
    s, _ = H.run_scenario(name, "rows+steer", legs)
    assert s["upright"] and s["contact_ticks"] == 0 and s["min_clearance"] > 0.0, s
    assert s["end_xy"][0] > max(o[0] for o in H.SCENARIOS[name]["obst"]) + 0.3, s       # got past them


def test_rows_alone_hold_at_the_wall(legs):
    s, _ = H.run_scenario("wall", "rows", legs)
    assert s["upright"] and s["contact_ticks"] == 0 and s["min_clearance"] > 0.0 and s["end_xy"][0] < 1.0, s


def test_without_keepout_the_robot_hits_the_cylinder(legs):
    s, _ = H.run_scenario("headon", "none", legs)
    assert s["contact_ticks"] > 0 and s["min_clearance"] < 0.0, s


@pytest.mark.parametrize("kind, value", [("step", 1.0), ("ramp", 1.0), ("push", 120.0)])
def test_limits_at_the_benchmarks_gait(legs, kind, value):
    r = H.limit_run(kind, value, 0.25, legs)
    assert r["upright"], r
