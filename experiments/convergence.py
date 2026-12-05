"""How fast the ADMM reaches the joint QP's optimum (reference_qp.py) on ticks captured from closed-loop runs: the
largest error of the net wrench (N, N m) and of the swing torque plans (N m) after a given number of iterations, from a
cold start and from the warm start the controller had. The controller runs 8 iterations per tick, warm.

    python convergence.py                        # -> ../results/convergence.json"""
import _repro
import os, json, argparse
import numpy as np
import harness as H
import reference_qp as RQ

ITERS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def cases(legs):
    out = []
    for name, kw, ticks, cfg in (("trot 0.3 m/s", dict(mode="trot", seconds=2.0, vx=0.3), (150, 233, 310), None),
                                 ("flying trot 0.45 m/s", dict(mode="trot", seconds=2.0, vx=0.45, gait_T=0.30, duty=0.8),
                                  (200, 270, 345), None),
                                 ("turn 0.3 rad/s", dict(mode="trot", seconds=2.0, wz=0.3), (150, 233, 310), None),
                                 ("head-on cylinder, rows + steering", H.scenario_kw("headon", "rows+steer") | dict(seconds=3.0),
                                  (420, 470, 520), None),
                                 ("wall, rows", H.scenario_kw("wall", "rows") | dict(seconds=5.0), (700, 800, 900), None)):
        for c in RQ.capture(kw, set(ticks), cfg=cfg, legs=legs):
            out.append((name, c))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(H.RESULTS, "convergence.json"))
    a = ap.parse_args()
    legs = RQ.KA.learn_operators()
    res = []
    for name, c in cases(legs):
        ref = RQ.joint_qp(c, warm_rows=True)
        row = dict(case=name, tick=c["tick"], swing_legs=int(np.sum(c["args"]["swing_agents"]["mask"])), rows=ref["rows"],
                   W_scale=float(np.abs(ref["W"]).max()), cold=[], warm=[])
        for mode in ("cold", "warm"):
            if mode == "cold" and c["keepout"] is not None:      # cold: rows at another linearization point
                ref_m = RQ.joint_qp(c, warm_rows=False)
            else:
                ref_m = ref
            for it in ITERS:
                W, h = RQ.admm(c, it, warm=(mode == "warm"))
                row[mode].append(dict(iters=it, W_err=float(np.abs(W - ref_m["W"]).max()),
                                      U_err=float(np.abs(h["Usw"] - ref_m["U"]).max())))
        res.append(row)
        print(f"{name:34s} tick {c['tick']:4d} | warm 8 it: W err {row['warm'][3]['W_err']:.2e} | cold {ITERS[-1]} it: "
              f"W err {row['cold'][-1]['W_err']:.2e}", flush=True)
    json.dump(dict(meta=_repro.meta(script="convergence.py"), iters=list(ITERS), cases=res), open(a.out, "w"), indent=1)
