"""The README's tables, generated from the result files (results/*.json), so the README cannot drift from the results.
Each table sits in README.md between <!-- table:NAME --> and <!-- /table:NAME -->.

    python tables.py                       # print every table
    python tables.py --update-readme       # rewrite the tables in ../README.md
    python tables.py --check               # exit 1 if README.md differs (tests/test_readme_tables.py)"""
import os, re, sys, json, argparse
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _outcome(r):
    return "up" if r["upright"] else f"fell ({r['seconds']:.2f} s)"


def t_runs():
    d = load("go1_runs.json")
    out = ["| Run | Outcome | Speed (m/s) | Turn | Peak tilt | Controller per tick, mean / p99 | Compiled call, mean |",
           "|---|---|---|---|---|---|---|"]
    for r in d["runs"]:
        turn = f"{100*r['turn_fraction']:.0f}% of the command" if "turn_fraction" in r else "-"
        out.append(f"| {r['title']} | {_outcome(r)} | {r['speed']:.3f} | {turn} | {r['tilt_max']:.2f}° | "
                   f"{r['controller_ms_mean']:.2f} / {r['controller_ms_p99']:.2f} ms | {r['solve_ms_mean']:.2f} ms |")
    return "\n".join(out)


def t_meta():
    m = load("go1_runs.json")["meta"]
    return ("| Python | mujoco | jax | qpax | numpy | CPU | operator fit | fresh fit equals the operators used |\n"
            "|---|---|---|---|---|---|---|---|\n"
            f"| {m['python']} | {m['mujoco']} | {m['jax']} | {m['qpax']} | {m['numpy']} | {m['cpu']} | {m['fit_seconds']} s | "
            f"{'yes' if m['fresh_fit_equals_operators_used'] else 'NO'} |")


def t_timing():
    d = load("timing.json"); cfgs = list(dict.fromkeys(r["config"] for r in d["runs"]))
    runs = list(dict.fromkeys(r["run"] for r in d["runs"]))
    by = {(r["run"], r["config"]): r for r in d["runs"]}
    out = ["| Run | " + " | ".join(cfgs) + " |", "|---|" + "---|"*len(cfgs)]
    for run in runs:
        cells = [f"{by[(run, c)]['controller_ms_mean']:.2f} ms ({by[(run, c)]['controller_ms_p99']:.2f}) / "
                 f"{by[(run, c)]['call_ms_mean']:.2f} ms" for c in cfgs]
        out.append(f"| {by[(run, cfgs[0])]['title']} | " + " | ".join(cells) + " |")
    n_c = sum(r["compiles_during_run"] for r in d["runs"])
    out += ["", f"Each cell: the controller's time per tick, mean (p99), and its compiled call's (on the Python path, the "
            f"ADMM call's). One core, run alone, the configurations interleaved run by run, every program built before "
            f"the timed runs (JAX compiles during them: {n_c}). CPU: {d['meta']['cpu']}."]
    return "\n".join(out)


def t_horizon():
    d = load("timing.json")["horizons"]
    out = ["| Horizon N (steps of 20 ms) | Controller per tick, mean / p99 | Compiled call, mean | Speed | Peak tilt |",
           "|---|---|---|---|---|"]
    for a in sorted(d, key=lambda r: r["N"]):
        out.append(f"| {a['N']} ({20*a['N']} ms) | {a['controller_ms_mean']:.2f} / {a['controller_ms_p99']:.2f} ms | "
                   f"{a['call_ms_mean']:.2f} ms | {a['speed']:.3f} m/s | {a['tilt_max']:.2f}° |")
    out += ["", "The trot at 0.3 m/s for 4 s (the walking table's), timed as above."]
    return "\n".join(out)


def t_obstacles(fname="obstacles.json"):
    d = load(fname); variants = ("none", "rows", "rows+steer")
    by = {(r["scenario"], r["variant"]): r for r in d["runs"]}
    titles = {r["scenario"]: r["title"] for r in d["runs"]}
    out = ["| Scenario | " + " | ".join({"none": "not given the obstacles", "rows": "keep-out rows", "rows+steer": "rows + steering"}[v]
                                      for v in variants) + " |", "|---|" + "---|"*len(variants)]
    for name in titles:
        cells = []
        for v in variants:
            r = by.get((name, v))
            if r is None:
                cells.append("missing"); continue
            hit = "no contact" if r["contact_ticks"] == 0 else f"{r['contact_ticks']} contact ticks"
            cells.append(f"{'up' if r['upright'] else 'FELL'}, {hit}, clearance {100*r['min_clearance']:+.1f} cm, "
                         f"ended at x {r['end_xy'][0]:.2f} m")
        out.append(f"| {titles[name]} | " + " | ".join(cells) + " |")
    lam = max(r["max_multiplier"] for r in d["runs"]); rows = max(r["max_rows"] for r in d["runs"])
    out += ["", f"Clearance: the smallest surface distance between the trunk's three body spheres and the obstacles. "
            f"Largest keep-out multiplier in these runs: {lam:.2e}; most rows active at once: {rows}."]
    return "\n".join(out)


def t_obstacles_original():
    return t_obstacles("obstacles_original_feet.json").split("\n\n")[0]


def t_stress():
    d = load("go1_stress.json")
    groups = {}
    for r in d["runs"]:
        groups.setdefault(r["case"], []).append(r)
    out = ["| Case | Upright | Peak tilt | Walked in 8 s | Sideways at the end |", "|---|---|---|---|---|"]
    for case, rs in groups.items():
        up = sum(r["upright"] for r in rs)
        out.append(f"| {case}{f' ({len(rs)} seeds)' if len(rs) > 1 else ''} | {up}/{len(rs)} | "
                   f"{max(r['tilt_max'] for r in rs):.2f}° | {np.mean([r['walked'] for r in rs]):+.2f} m | "
                   f"{np.mean([r['lateral_end'] for r in rs]):+.2f} m |")
    return "\n".join(out)


def t_rough():
    d = load("go1_rough.json"); n = d["layouts"]
    out = [f"| Bump height | Swing feet and gait timing | Held (of {n} layouts) | Peak tilt, worst held layout | "
           "Walked, mean of the held | Ticks with a foot on a bump |", "|---|---|---|---|---|---|"]
    for h in sorted({r["height"] for r in d["runs"]}):
        for v in dict.fromkeys(r["variant"] for r in d["runs"]):
            rs = [r for r in d["runs"] if r["height"] == h and r["variant"] == v]; up = [r for r in rs if r["upright"]]
            fell = [r["layout"] for r in rs if not r["upright"]]
            lab = "the controller's" if v == "controller" else "the original's"
            out.append(f"| {100*h:.0f} cm | {lab} | {len(up)}" + (f" (fell: layouts {', '.join(map(str, fell))})" if fell else "")
                       + f" | {max(r['tilt_max'] for r in up):.2f}° | {np.mean([r['walked'] for r in up]):+.2f} m | "
                       f"{100*np.mean([r['bump_ticks'] for r in rs]):.0f}% |")
    return "\n".join(out)


def t_convergence():
    d = load("convergence.json"); it = d["iters"]
    groups = {}
    for c in d["cases"]:
        groups.setdefault(c["case"], []).append(c)
    out = ["| Ticks (3 each) | Rows active | Warm, 8 iterations (the controller) | Cold, 8 | Cold, 64 | Cold, 256 | Cold, 1024 | Cold, 4096 |",
           "|---|---|---|---|---|---|---|---|"]
    for name, cs in groups.items():
        g = lambda mode, n: max(c[mode][it.index(n)]["W_err"]/max(1.0, c["W_scale"]) for c in cs)
        out.append(f"| {name} | {max(c['rows'] for c in cs)} | {g('warm', 8):.1e} | {g('cold', 8):.1e} | {g('cold', 64):.1e} | "
                   f"{g('cold', 256):.1e} | {g('cold', 1024):.1e} | {g('cold', 4096):.1e} |")
    out += ["", "Each cell: the largest error of the net wrench against the joint QP's optimum (reference_qp.py), relative "
            "to its largest entry, over the case's ticks. Warm: from the warm start the controller had; cold: from "
            "solve()'s own initialization."]
    return "\n".join(out)


def t_videos():
    d = load(os.path.join("videos", "clips.json"))
    out = ["| Clip | Run | Outcome |", "|---|---|---|"]
    for clip, c in d.items():
        if "variant" in c:
            what = (f"{c['contact_ticks']} contact ticks, clearance {100*c['min_clearance_m']:+.1f} cm" if c["contact_ticks"]
                    else f"no contact, clearance {100*c['min_clearance_m']:+.1f} cm")
        else:
            what = f"{c['speed']:.3f} m/s" + (f", turned {c['yaw_deg']:.0f}°" if abs(c["yaw_deg"]) > 10 else "")
        out.append(f"| [{clip}](results/videos/{clip}) | {c['title']} | {'up' if c['upright'] else 'fell'}, {what}, "
                   f"peak tilt {c['max_tilt_deg']:.2f}° |")
    return "\n".join(out)


def _margin_cell(v, unit):
    return "fell at the mildest" if v is None else f"{v:g} {unit}"


def _margin_cols():
    return [(f"{k} T{T}", f"{lab}, T {T:.2f} s", unit) for T in (0.10, 0.25)
            for k, lab, unit in (("step", "speed step", "m/s"), ("ramp", "speed ramp", "m/s"), ("push", "push", "N"))]


def t_limits():
    d = load("limits.json")
    cols = _margin_cols()
    out = ["| Variant | " + " | ".join(lab for _, lab, _ in cols) + " |", "|---|" + "---|"*len(cols)]
    for name, m in d["margins"].items():
        out.append(f"| {name} | " + " | ".join(_margin_cell(m[k], u) for k, _, u in cols) + " |")
    out += ["", "Each cell: the most severe level at which the robot, and at every milder level, stays upright (8 s runs; "
            "speed stepped from standstill or ramped over 2 s, 0.5 to 1.5 m/s; a sideways push for 0.15 s at t = 3 s "
            "while walking at 0.3 m/s, 80 to 240 N; T the trot half-period)."]
    return "\n".join(out)


def t_swing_prediction():
    d = load("swing_model_prediction.json")
    rms = lambda b, m, n, k: np.sqrt(np.mean([b[f"leg{i}"][m][str(n)][k]**2 for i in range(4)]))
    sets = [("Held-out swing motion of the fit's kind (trunk pinned)", d["held_out"])] + \
           [(f"Swing legs in closed loop: {name}", b) for name, b in d["closed_loop"].items()]
    out = ["| Data | Model | Joint angle RMS, 1 / 6 / 12 steps (mrad) | Joint rate RMS, 6 steps (rad/s) |", "|---|---|---|---|"]
    for lab, b in sets:
        for m in ("koopman", "analytic"):
            out.append(f"| {lab} | {m} | {1e3*rms(b, m, 1, 'q_rms'):.2f} / {1e3*rms(b, m, 6, 'q_rms'):.2f} / "
                       f"{1e3*rms(b, m, 12, 'q_rms'):.2f} | {rms(b, m, 6, 'qd_rms'):.3f} |")
    out += ["", "Open-loop predictions from the recorded torques (a step is 5 ms; the swing plans look 6 steps ahead), RMS "
            "over the windows, joints and legs."]
    return "\n".join(out)


def t_swing_closedloop():
    d = load("swing_model_closedloop.json")
    by = {(r["model"], r["run"]): r for r in d["runs"]}
    out = ["| Run | Koopman: outcome, speed, peak tilt | Analytic: outcome, speed, peak tilt |", "|---|---|---|"]
    for run in dict.fromkeys(r["run"] for r in d["runs"]):
        cells = [f"{'up' if by[(m, run)]['upright'] else 'fell'}, {by[(m, run)]['speed']:.3f} m/s, "
                 f"{by[(m, run)]['tilt_max']:.2f}°" for m in ("koopman", "analytic")]
        out.append(f"| {by[('koopman', run)]['title']} | " + " | ".join(cells) + " |")
    cols = _margin_cols()
    out += ["", "| Margins | " + " | ".join(lab for _, lab, _ in cols) + " |", "|---|" + "---|"*len(cols)]
    for m in ("koopman", "analytic"):
        out.append(f"| {m} | " + " | ".join(_margin_cell(d["margins"][m][k], u) for k, _, u in cols) + " |")
    return "\n".join(out)


TABLES = dict(go1_runs=t_runs, go1_meta=t_meta, timing=t_timing, horizon=t_horizon, obstacles=t_obstacles,
              stress=t_stress, rough=t_rough, convergence=t_convergence, videos=t_videos,
              obstacles_original=t_obstacles_original, limits=t_limits, swing_prediction=t_swing_prediction, swing_closedloop=t_swing_closedloop)


def render(readme):
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n)(?:.*?\n)?(<!-- /table:{name} -->)", re.S)
        if not pat.search(readme):
            raise SystemExit(f"README.md has no <!-- table:{name} --> block")
        readme = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), readme)
    return readme


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group()
    g.add_argument("--update-readme", action="store_true"); g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    path = os.path.join(ROOT, "README.md")
    if a.update_readme or a.check:
        cur = open(path).read(); new = render(cur)
        if a.check:
            if cur != new:
                print("README.md tables differ from the results: run tables.py --update-readme"); sys.exit(1)
            print("README.md tables match the results")
        else:
            open(path, "w").write(new); print("README.md tables updated")
    else:
        for name, fn in TABLES.items():
            print(f"### {name}\n\n{fn()}\n")
