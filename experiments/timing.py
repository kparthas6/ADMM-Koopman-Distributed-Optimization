"""The controller's time per tick on one host, one core, run alone: closed-loop runs and two obstacle scenarios (keep-out
rows and steering) under three configurations, interleaved run by run, every compiled program built before the timed
runs and JAX's compile events counted during them (reported; they should be none). Then the horizon: the trot at
N = 8, 12, 16 and 25 steps.

Configurations: the controller (KA.CFG: the compiled tick); the controller on its Python reference path (the same tick
in Python around the ADMM call); without the swing legs' coupling (share 0).

    taskset -c 0 python timing.py                   # -> ../results/timing.json"""
import _repro
import os, json, argparse
import numpy as np
import jax, jax.monitoring
import harness as H
import koopman_admm as KA
from torque_sim import TorqueSim

CONFIGS = {"controller": {}, "Python reference path": dict(compiled=False), "without coupling": dict(share=0.0)}
RUNS = ("trot03", "trot_T030_10s", "flying", "turn", "headon", "wall")
HORIZONS = (8, 12, 16, 25)
compiles = []
jax.monitoring.register_event_duration_secs_listener(
    lambda ev, dur, **k: compiles.append(float(dur)) if ev == "/jax/core/compile/backend_compile_duration" else None)


def timed(run, cfg, legs):
    """(summary, timing) of one run: a results-table run, or an obstacle scenario with rows and steering."""
    if run in H.SCENARIOS:
        s, L, tm = H.run_scenario(run, "rows+steer", legs, cfg=cfg, timed=True)
        return H.summarize(L, s["upright"], H.scenario_kw(run, "rows+steer")), tm
    r = H.run_one(run, legs, cfg)
    return r, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(H.RESULTS, "timing.json"))
    a = ap.parse_args()
    legs = KA.learn_operators()
    for cfg in CONFIGS.values():                                  # build every compiled program first
        for run in RUNS:
            timed(run, cfg, legs)
    for N in HORIZONS:
        timed("trot03", dict(N=N), legs)
    res, hres = [], []
    for run in RUNS:
        for name, cfg in CONFIGS.items():
            compiles.clear()
            r, tm = timed(run, cfg, legs)
            res.append(dict(run=run, title=H.SCENARIOS[run]["title"] + ", rows + steering" if run in H.SCENARIOS
                            else H.RUNS[run][0], config=name, upright=r["upright"], speed=r["speed"], tilt_max=r["tilt_max"],
                            controller_ms_mean=tm["controller_ms_mean"], controller_ms_p99=tm["controller_ms_p99"],
                            call_ms_mean=tm["solve_ms_mean"], call_ms_p99=tm["solve_ms_p99"],
                            physics_ms_mean=tm["physics_ms_mean"], compiles_during_run=len(compiles)))
            print(f"{run:14s} {name:32s} | controller {tm['controller_ms_mean']:.3f} ms (p99 {tm['controller_ms_p99']:.2f}) | "
                  f"call {tm['solve_ms_mean']:.3f} ms | compiles {len(compiles)}", flush=True)
    for N in HORIZONS:
        compiles.clear()
        r, tm = timed("trot03", dict(N=N), legs)
        hres.append(dict(N=N, upright=r["upright"], speed=r["speed"], tilt_max=r["tilt_max"],
                         controller_ms_mean=tm["controller_ms_mean"], controller_ms_p99=tm["controller_ms_p99"],
                         call_ms_mean=tm["solve_ms_mean"], call_ms_p99=tm["solve_ms_p99"], compiles_during_run=len(compiles)))
        print(f"N {N:3d} | controller {tm['controller_ms_mean']:.3f} ms | call {tm['solve_ms_mean']:.3f} ms | "
              f"speed {r['speed']:.3f} | compiles {len(compiles)}", flush=True)
    json.dump(dict(meta=_repro.meta(script="timing.py"), runs=res, horizons=hres,
                   boot_id=open("/proc/sys/kernel/random/boot_id").read().strip()), open(a.out, "w"), indent=1)
