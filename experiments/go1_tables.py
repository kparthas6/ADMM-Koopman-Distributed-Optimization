"""The README's Go1 tables, generated from the result files (results/*.json), so the README cannot drift from
the results. Each table sits in README.md between <!-- table:NAME --> and <!-- /table:NAME -->.

    python go1_tables.py                         # print every table
    python go1_tables.py --update-readme         # rewrite the tables in ../README.md
    python go1_tables.py --check                 # exit 1 if README.md differs (tests/test_readme_tables.py)"""
import os, sys, re, json, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def deg(x):
    return f"{x:.2f}°"


def fell(r, planned=None, key="seconds"):
    """A run that did not stay upright (trunk below 12 cm or tilt past 45 degrees): its peak tilt and when it ended."""
    return f"fell (tilt {r['tilt_max']:.0f}°, ended at {r[key]:.2f} s)"


def run_cell(r, planned=None):
    if r is None:
        return ""
    if not r["upright"]:
        return fell(r)
    if "turn_fraction" in r:
        return f"{100*r['turn_fraction']:.0f}% of the turn @ {deg(r['tilt_max'])}"
    if r["speed"] < 0.02:
        return deg(r["tilt_max"])
    return f"{r['speed']:.2f} m/s @ {deg(r['tilt_max'])}"


def t_results():
    d = {(r["run"], r["body"]): r for r in load("go1_results.json")["runs"]}
    rows = [("Stand, 4 s", "", "stand", 4), ("Trot, 4 s", "0.2 m/s", "trot02", 4), ("Trot, 4 s", "0.3 m/s", "trot03", 4),
            ("Trot, T = 0.25 s, 6 s", "0.30 m/s", "trot_T025", 6), ("Trot, T = 0.30 s, 6 s", "0.35 m/s", "trot_T030", 6),
            ("Trot, T = 0.30 s, 10 s", "0.40 m/s", "trot_T030_10s", 10),
            ("Flying trot, T = 0.30 s, duty 0.8, 10 s", "0.45 m/s", "flying", 10), ("Turn, 12 s", "0.3 rad/s", "turn", 12),
            ("Strafe, 4 s", "0.2 m/s", "strafe", 4)]
    out = ["| Motion | Command | dist | dhmpc |", "|---|---|---|---|"]
    for title, cmd, name, sec in rows:
        out.append(f"| {title} | {cmd} | {run_cell(d.get((name, 'dist')), sec)} | {run_cell(d.get((name, 'dhmpc')), sec)} |")
    return "\n".join(out)


def t_timing():
    d = {(r["run"], r["body"]): r for r in load("go1_results.json")["runs"]}
    out = ["| Run | body | layer-1 solve (mean / p99) | controller (mean / p99) | physics (mean) | ticks/s |",
           "|---|---|---|---|---|---|"]
    for name, title in (("stand", "Stand"), ("trot03", "Trot 0.3 m/s"), ("trot_T030_10s", "Trot 0.40 m/s, T = 0.30 s")):
        for body in ("dhmpc", "dist"):
            r = d[(name, body)]
            out.append(f"| {title} | {body} | {r['solve_ms_mean']:.2f} / {r['solve_ms_p99']:.2f} ms | {r['controller_ms_mean']:.2f} / "
                       f"{r['controller_ms_p99']:.2f} ms | {r['physics_ms_mean']:.2f} ms | {r['ticks_per_s']:.0f} |")
    return "\n".join(out)


def t_meta():
    m = load("go1_results.json")["meta"]
    return (f"| Python | mujoco | jax | qpax | numpy | CPU | operator fit | fresh fit equals the operators used |\n"
            f"|---|---|---|---|---|---|---|---|\n"
            f"| {m['python']} | {m['mujoco']} | {m['jax']} | {m['qpax']} | {m['numpy']} | {m['cpu']} | {m['fit_seconds']:.1f} s | "
            f"{'yes' if m['fresh_fit_equals_operators_used'] else 'no'} |")


def t_scenarios():
    runs = load("scenarios.json")
    order = ["headon", "fast", "sphere", "gap", "wall", "staggered", "diagonal"]
    by = {(r["scenario"], r["variant"]): r for r in runs}
    titles = {r["scenario"]: r["title"] for r in runs}
    def cell(r):
        if r is None:
            return ""
        s = "up" if r["upright"] else "fell"
        touch = f"{r['contact_ticks']} contact ticks" if r["contact_ticks"] else "no contact"
        return f"{s}, {touch}, clearance {100*r['min_clearance']:.1f} cm, ended at x {r['end_xy'][0]:.2f} m"
    out = ["| Scenario | rows + steering | rows only | no keep-out |", "|---|---|---|---|"]
    for name in order:
        if name in titles:
            out.append(f"| {titles[name]} | " + " | ".join(cell(by.get((name, v))) for v in ("rows+steer", "rows", "none")) + " |")
    mult = max(r.get("max_multiplier", 0.0) for r in runs)
    rows = max(r.get("max_rows", 0) for r in runs)
    out += ["", f"Largest keep-out multiplier in these runs: {mult:.3g}; most rows active at once: {rows}."]
    return "\n".join(out)


def t_bench():
    b = load("bench.json"); ms = {k: float(np.median(v)) for k, v in b["ms"].items()}
    base = next(v for k, v in ms.items() if k.startswith("current code, no obstacles"))
    out = ["| Layer-1 solve on 60 captured wall ticks | median | relative to no obstacles |", "|---|---|---|"]
    for k, v in ms.items():
        out.append(f"| {k} | {v:.3f} ms | {100*(v/base - 1):+.0f}% |")
    out.append(f"\nActive keep-out rows at the wall (median over those ticks): {b['active_rows']}.")
    return "\n".join(out)


def t_rough():
    runs = load("go1_rough.json")["runs"]
    hs = sorted({r["height"] for r in runs}); vs = ["dhmpc", "dhmpc+gate", "dist", "dist+gate"]
    out = ["| Bumps | dhmpc | dhmpc + gating | dist | dist + gating | feet on bumps |", "|---|---|---|---|---|---|"]
    for h in hs:
        cells = []
        for v in vs:
            rs = [r for r in runs if r["height"] == h and r["variant"] == v]
            held = [r for r in rs if r["upright"]]
            worst = f", worst {deg(max(r['tilt_max'] for r in held))}" if held else ""
            cells.append(f"{len(held)} of {len(rs)}{worst}")
        bt = [r["bump_ticks"] for r in runs if r["height"] == h]
        out.append(f"| {100*h:.0f} cm | " + " | ".join(cells) + f" | {100*min(bt):.0f} to {100*max(bt):.0f}% of ticks |")
    return "\n".join(out)


def t_stress():
    runs = load("go1_stress.json")["runs"]
    names = [("base", "Nominal"), ("delay5", "Actuation delay 5 ms"), ("delay10", "Actuation delay 10 ms"),
             ("noise1x", "Noise 1x (3 seeds)"), ("noise2x", "Noise 2x (3 seeds)"), ("payload2", "Payload 2 kg"),
             ("friction04", "Floor friction 0.4 (planner keeps 0.7)"), ("push80", "Push 80 N")]
    def cell(case, body):
        rs = [r for r in runs if r["case"] == case and r["body"] == body]
        if not rs:
            return ""
        up = [r for r in rs if r["upright"]]
        if len(rs) == 1:
            r = rs[0]
            return deg(r["tilt_max"]) if r["upright"] else fell(r, 8.0, "duration")
        s = f"{len(up)} of {len(rs)} up"
        if up:
            s += f", worst {deg(max(r['tilt_max'] for r in up))}"
        down = [r for r in rs if not r["upright"]]
        if down:
            s += "; " + ", ".join(fell(r, 8.0, "duration") for r in down)
        return s
    out = ["| Case (trot 0.2 m/s, 8 s) | dhmpc | dist |", "|---|---|---|"]
    for case, title in names:
        out.append(f"| {title} | {cell(case, 'dhmpc')} | {cell(case, 'dist')} |")
    return "\n".join(out)


def t_ablations():
    a = load("go1_ablations.json"); out = []
    if "heading" in a:
        out += ["| Initial heading 0, 45, 90, 135, 180° | peak tilt at each heading | spread |", "|---|---|---|"]
        for e in a["heading"]:
            out.append(f"| {e['body']}, {e['mode']} | " + ", ".join(f"{t:.2f}°" for t in e["tilt_max"]) + f" | {e['spread']:.2f}° |")
        out.append("")
    if "k_cap" in a:
        out += ["| Capture gain | case | body | result |", "|---|---|---|---|"]
        for e in a["k_cap"]:
            out.append(f"| {e['k_cap']:g} | {e['case']} | {e['body']} | {run_cell(e)} |")
        out.append("")
    if "horizon" in a:
        out += ["| Horizon (dhmpc, trot T = 0.30 s, 10 s) | command | result |", "|---|---|---|"]
        for e in a["horizon"]:
            out.append(f"| {e['N']} steps, {e['horizon_ms']} ms | {e['vx']:.2f} m/s | {run_cell(e)} |")
        out.append("")
    if "iterations" in a:
        it = {(e["run"], e["iters"]): e for e in a["iterations"]}
        names = sorted({e["run"] for e in a["iterations"]}, key=[e["run"] for e in a["iterations"]].index)
        dv = max(abs(it[(n, 8)]["speed"] - it[(n, 40)]["speed"]) for n in names)
        dt = max(abs(it[(n, 8)]["tilt_max"] - it[(n, 40)]["tilt_max"]) for n in names)
        s8 = np.mean([it[(n, 8)]["solve_ms_mean"] for n in names]); s40 = np.mean([it[(n, 40)]["solve_ms_mean"] for n in names])
        same_up = all(it[(n, 8)]["upright"] == it[(n, 40)]["upright"] for n in names)
        out += ["| ADMM iterations per tick (dhmpc, every results-table run) | value |", "|---|---|",
                f"| largest speed difference, 8 vs 40 iterations | {dv:.3f} m/s |",
                f"| largest peak-tilt difference | {dt:.2f}° |", f"| same runs upright | {'yes' if same_up else 'no'} |",
                f"| mean solve time, 8 / 40 iterations | {s8:.2f} / {s40:.2f} ms |", ""]
    if "thigh_torque" in a:
        e = a["thigh_torque"]
        out += ["| Stance thigh torque demand | value |", "|---|---|", f"| case | {e['case']}: {run_cell(e)} |",
                f"| peak requested thigh torque over its 23.7 N m limit | {e['thigh_peak_over_limit']:.2f}x |",
                f"| ticks with a thigh above its limit | {100*e['thigh_ticks_over_limit']:.0f}% |"]
    return "\n".join(out).rstrip()


def t_sensitivity():
    d = load("go1_sensitivity.json"); m = d["max_abs_difference"]
    return ("| Every results-table run, operators perturbed by a relative 1e-9 | largest change |\n|---|---|\n"
            f"| speed | {m['speed']:.1e} m/s |\n| peak tilt | {m['tilt_max']:.1e}° |\n| yaw reached | {m['yaw_deg']:.1e}° |\n"
            f"| runs whose upright outcome changed | {', '.join(d['upright_flips']) if d['upright_flips'] else 'none'} |")


TABLES = dict(go1_results=t_results, go1_sensitivity=t_sensitivity, go1_timing=t_timing, go1_meta=t_meta, go1_scenarios=t_scenarios, go1_bench=t_bench,
              go1_rough=t_rough, go1_stress=t_stress, go1_ablations=t_ablations)


def render_readme(text):
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n).*?(\n<!-- /table:{name} -->)", re.S)
        if not pat.search(text):
            raise KeyError(f"README has no table:{name} markers")
        text = pat.sub(lambda m: m.group(1) + fn() + m.group(2), text)
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--update-readme", action="store_true"); g.add_argument("--check", action="store_true")
    a = ap.parse_args()
    path = os.path.join(ROOT, "README.md")
    if a.update_readme or a.check:
        old = open(path).read(); new = render_readme(old)
        if a.check:
            sys.exit(0 if new == old else 1)
        open(path, "w").write(new); print("README.md tables updated")
    else:
        for name, fn in TABLES.items():
            print(f"<!-- table:{name} -->\n{fn()}\n")
