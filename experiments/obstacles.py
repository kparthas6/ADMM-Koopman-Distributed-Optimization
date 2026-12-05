"""The obstacle scenarios (harness.SCENARIOS) with the controller ignoring the obstacles, with keep-out rows only, and
with rows and steering: per run the summary (upright, smallest clearance of the trunk's body spheres, contact ticks,
peak tilt, where it ended, the most rows active, the largest row multiplier) and its traces every 25 ms for the
figures (trunk xy, clearance, rows active, largest multiplier, steering offset).

    python obstacles.py                          # every scenario and variant -> ../results/obstacles.json
    python obstacles.py headon wall --variants rows+steer
    python obstacles.py --original-feet          # with the original's swing feet and gait timing (harness.ORIGINAL_FEET),
                                                 # summaries only -> ../results/obstacles_original_feet.json"""
import _repro
import os, json, argparse
import numpy as np
import harness as H
import koopman_admm as KA

EVERY = 5                                                      # trace decimation: every 5 ticks (25 ms)


def traces(L, variant):
    t = {"t": (np.arange(len(L["roll"]))*0.005)[::EVERY].round(4).tolist(),
         "x": np.asarray(L["xy"])[::EVERY, 0].round(4).tolist(), "y": np.asarray(L["xy"])[::EVERY, 1].round(4).tolist(),
         "clear": np.asarray(L["clear"])[::EVERY].round(5).tolist()}
    if variant != "none":
        t.update(rows=np.asarray(L["rows"])[::EVERY].tolist(), lam=np.asarray(L["lam"])[::EVERY].round(3).tolist(),
                 steer=np.degrees(np.asarray(L["steer"]))[::EVERY].round(3).tolist(),
                 plan_clear=np.asarray(L["plan_clear"])[::EVERY].round(5).tolist())
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scenarios", nargs="*", default=list(H.SCENARIOS))
    ap.add_argument("--variants", nargs="*", default=list(H.VARIANTS))
    ap.add_argument("--original-feet", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run_kw = H.ORIGINAL_FEET if a.original_feet else None
    out_path = a.out or os.path.join(H.RESULTS, "obstacles_original_feet.json" if a.original_feet else "obstacles.json")
    legs = KA.learn_operators()
    out = []
    for name in a.scenarios:
        for v in a.variants:
            s, L = H.run_scenario(name, v, legs, run_kw=run_kw)
            out.append(dict(s, obstacles=[list(o) for o in H.SCENARIOS[name]["obst"]],
                            **({} if a.original_feet else dict(trace=traces(L, v)))))
            print(f"{name:9s} {v:11s} | up {s['upright']!s:5s} | min clearance {100*s['min_clearance']:+6.1f} cm | "
                  f"contact ticks {s['contact_ticks']:5d} | tilt {s['max_tilt']:5.1f} deg | end ({s['end_xy'][0]:+.2f}, "
                  f"{s['end_xy'][1]:+.2f}) | rows {s['max_rows']:3d}", flush=True)
    json.dump(dict(meta=_repro.meta(script="obstacles.py", keepout=KA.KEEPOUT_CFG, run_kw=run_kw), runs=out),
              open(out_path, "w"))
