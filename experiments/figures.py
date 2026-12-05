"""The README's figures (docs/figures/*.png) from the result files, with figure_data.csv (every plotted summary number
and its source file).

    python figures.py"""
import os, sys, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.transforms import offset_copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)
J = lambda n: json.load(open(os.path.join(RES, n))) if os.path.exists(os.path.join(RES, n)) else None
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]          # categorical, fixed order (validated)
VAR = {"rows+steer": CAT[0], "none": CAT[1], "rows": CAT[2]}
VLAB = {"rows+steer": "keep-out rows + steering", "rows": "keep-out rows only", "none": "obstacles not given to the controller"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "savefig.facecolor": SURF, "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False})
rows_csv = []


def note(fig, series, x, value, unit, source):
    rows_csv.append([fig, series, x, value, unit, source])


def finish(fig, name, title, sub):
    top = max(a.get_position().y1 for a in fig.axes if a.get_visible()); n = sub.count("\n") + 1
    fig.text(0.01, top, sub, ha="left", va="bottom", fontsize=9, color=INK2, linespacing=1.4,
             transform=offset_copy(fig.transFigure, fig=fig, y=14, units="points"))
    fig.text(0.01, top, title, ha="left", va="bottom", fontsize=13, color=INK,
             transform=offset_copy(fig.transFigure, fig=fig, y=14 + 13*n + 8, units="points"))
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.25); plt.close(fig)


def _obstacles(ax, obst):
    for o in obst:
        if len(o) == 3:
            ax.add_patch(Circle((o[0], o[1]), o[2], color="#b4b2a8", zorder=1))
        else:                                                    # a sphere: its footprint, dashed
            ax.add_patch(Circle((o[0], o[1]), o[3], facecolor="none", edgecolor="#8a887f", ls="--", lw=1.2, zorder=1))


def fig_paths(d):
    names = list(dict.fromkeys(r["scenario"] for r in d["runs"]))
    by = {(r["scenario"], r["variant"]): r for r in d["runs"]}
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4)); axes = axes.ravel()
    for ax, name in zip(axes, names):
        _obstacles(ax, by[(name, "rows+steer")]["obstacles"])
        for v in ("none", "rows", "rows+steer"):
            r = by.get((name, v))
            if r is None:
                continue
            tr = r["trace"]; ax.plot(tr["x"], tr["y"], color=VAR[v], lw=1.8, zorder=3)
            if r["contact_ticks"] > 0:
                ax.scatter(tr["x"][-1], tr["y"][-1], marker="x", color=INK, s=40, linewidths=2, zorder=5)
            note("paths", f"{name} {v}", "end_xy", f"{r['end_xy'][0]:.3f},{r['end_xy'][1]:.3f}", "m", "obstacles.json")
        ax.set_title(by[(name, "rows+steer")]["title"], loc="left", fontsize=9, color=INK)
        ax.set_aspect("equal"); ax.set_xlim(-0.2, 4.0); ax.set_ylim(-1.3, 1.9); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[-1].axis("off")
    h = [Line2D([], [], color=VAR[v], lw=2, label=VLAB[v]) for v in ("rows+steer", "rows", "none")] + \
        [Line2D([], [], marker="x", ls="", color=INK, markeredgewidth=2, label="touched an obstacle (where it ended)")]
    axes[-1].legend(handles=h, loc="center", frameon=False, fontsize=9)
    fig.tight_layout()
    finish(fig, "01_paths_top_down.png", "Walking past obstacles: where the trunk went",
           "Go1 in MuJoCo, top-down trunk paths. Grey: vertical cylinders 0.5 m tall; dashed: a sphere's footprint (at trunk height).\n"
           "The controller ignoring the obstacles, with its keep-out rows only, and with rows and steering.")


def fig_clearance(d):
    names = list(dict.fromkeys(r["scenario"] for r in d["runs"]))
    by = {(r["scenario"], r["variant"]): r for r in d["runs"]}
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6), sharey=True); axes = axes.ravel()
    for ax, name in zip(axes, names):
        for v in ("none", "rows", "rows+steer"):
            r = by.get((name, v))
            if r is None:
                continue
            tr = r["trace"]; ax.plot(tr["t"], 100*np.asarray(tr["clear"]), color=VAR[v], lw=1.6)
            note("clearance", f"{name} {v}", "min", 100*r["min_clearance"], "cm", "obstacles.json")
        ax.axhline(0, color=INK2, lw=1); ax.set_ylim(-12, 60)
        ax.set_title(by[(name, "rows+steer")]["title"], loc="left", fontsize=9, color=INK)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlabel("time (s)", fontsize=8)
    axes[0].set_ylabel("clearance (cm)"); axes[4].set_ylabel("clearance (cm)")
    axes[-1].axis("off")
    axes[-1].legend(handles=[Line2D([], [], color=VAR[v], lw=2, label=VLAB[v]) for v in ("rows+steer", "rows", "none")],
                    loc="center", frameon=False, fontsize=9)
    fig.tight_layout()
    finish(fig, "02_clearance_vs_time.png", "Clearance between the trunk and the obstacles over time",
           "The smallest surface distance between the trunk's three body spheres (the controller's model of the trunk) and the\n"
           "obstacles; below zero the spheres overlap an obstacle.")


def fig_internals(d):
    by = {(r["scenario"], r["variant"]): r for r in d["runs"]}
    cases = [("headon", "rows+steer"), ("wall", "rows+steer"), ("wall", "rows")]
    fig, axes = plt.subplots(3, len(cases), figsize=(13, 7.4), sharex="col")
    for j, (name, v) in enumerate(cases):
        tr = by[(name, v)]["trace"]; t = tr["t"]
        axes[0, j].step(t, tr["rows"], where="post", color=VAR[v], lw=1.4)
        axes[1, j].semilogy(t, np.maximum(tr["lam"], 1e-3), color=VAR[v], lw=1.4)
        axes[2, j].plot(t, tr["steer"], color=VAR[v], lw=1.6)
        axes[0, j].set_title(f"{by[(name, v)]['title']}: {VLAB[v]}", loc="left", fontsize=9, color=INK)
        axes[2, j].set_xlabel("time (s)")
        note("internals", f"{name} {v}", "max rows", by[(name, v)]["max_rows"], "rows", "obstacles.json")
        for i in range(3):
            axes[i, j].grid(color=GRID, lw=0.6); axes[i, j].set_axisbelow(True)
    axes[0, 0].set_ylabel("keep-out rows active"); axes[1, 0].set_ylabel("largest row multiplier"); axes[2, 0].set_ylabel("steering offset (deg)")
    fig.tight_layout()
    finish(fig, "03_controller_internals.png", "Inside the controller near obstacles",
           "Per 5 ms tick: how many keep-out rows (obstacle x body sphere x horizon step) are active in the ADMM, the largest\n"
           "row multiplier (how hard a row pushes; zero drawn at 10^-3), and the steering rule's heading offset.")


def fig_convergence(d):
    it = np.asarray(d["iters"]); groups = {}
    for c in d["cases"]:
        groups.setdefault(c["case"], []).append(c)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, mode in zip(axes, ("cold", "warm")):
        for k, (name, cs) in enumerate(groups.items()):
            err = np.array([[e["W_err"]/max(1.0, c["W_scale"]) for e in c[mode]] for c in cs]).max(0)
            ax.loglog(it, np.maximum(err, 1e-16), color=CAT[k % len(CAT)], lw=1.8, marker="o", markersize=4, label=name)
            note("convergence", f"{name} {mode}", "8 iters", err[list(it).index(8)], "relative", "convergence.json")
        ax.axvline(8, color=MUTED, ls="--", lw=1); ax.text(8.6, 1e-6 if mode == "cold" else 1e-14, "8: the controller", fontsize=8, color=MUTED)
        ax.set_title({"cold": "from a cold start", "warm": "from the controller's warm start"}[mode], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("ADMM iterations"); ax.grid(color=GRID, lw=0.6, which="both"); ax.set_axisbelow(True)
    axes[0].set_ylabel("net wrench error vs the joint QP optimum\n(relative to its largest entry)")
    axes[0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.tight_layout()
    finish(fig, "04_convergence.png", "The ADMM converges to the joint QP's optimum",
           "On ticks captured from closed-loop runs, the worst of each case's three: the error of the net wrench trajectory against the\n"
           "joint QP solved by an interior-point method (experiments/reference_qp.py).")


def fig_timing(d):
    cfgs = list(dict.fromkeys(r["config"] for r in d["runs"])); runs = list(dict.fromkeys(r["run"] for r in d["runs"]))
    by = {(r["run"], r["config"]): r for r in d["runs"]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    w = 0.8/len(cfgs); x = np.arange(len(runs))
    for k, c in enumerate(cfgs):
        v = [by[(r, c)]["controller_ms_mean"] for r in runs]
        a1.bar(x - 0.4 + (k + 0.5)*w, v, w*0.92, color=CAT[k], label=c)
        for r in runs:
            note("timing", f"{r} {c}", "controller ms", by[(r, c)]["controller_ms_mean"], "ms", "timing.json")
    a1.axhline(5.0, color=INK2, ls="--", lw=1); a1.text(len(runs) - 0.55, 5.1, "5 ms tick", fontsize=8, color=INK2, ha="right")
    a1.set_xticks(x); a1.set_xticklabels([by[(r, cfgs[0])]["title"].replace(", ", ",\n", 1) for r in runs], fontsize=7.5)
    a1.set_ylabel("controller time per tick, mean (ms)"); a1.grid(axis="y", color=GRID, lw=0.6); a1.set_axisbelow(True)
    a1.set_ylim(0, 6.3); a1.legend(loc="upper left", frameon=False, fontsize=8, ncol=4)
    hz = sorted(d["horizons"], key=lambda r: r["N"])
    for key, ls, lab in (("controller_ms_mean", "-", "mean"), ("controller_ms_p99", "--", "p99")):
        a2.plot([r["N"] for r in hz], [r[key] for r in hz], color=CAT[0], ls=ls, marker="o", lw=1.8, label=lab)
        for r in hz:
            note("timing", f"N {r['N']}", f"controller ms, {lab}", r[key], "ms", "timing.json")
    a2.axhline(5.0, color=INK2, ls="--", lw=1); a2.set_ylim(0, 6.3); a2.set_xticks(sorted({r["N"] for r in hz}))
    a2.set_xlabel("horizon N (steps of 20 ms)"); a2.set_ylabel("controller time per tick (ms)")
    a2.grid(color=GRID, lw=0.6); a2.set_axisbelow(True); a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    finish(fig, "05_time_per_tick.png", "The controller's time per 5 ms tick",
           f"One core, run alone ({d['meta']['cpu']}); everything per tick but the physics. Left: three configurations of the same\n"
           "controller. Right: the controller on the trot at longer horizons.")


def fig_runs(d):
    rs = d["runs"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    y = np.arange(len(rs))[::-1]
    cmd = []
    for r in rs:
        kw = r["title"]
        cmd.append(float(kw.split(" m/s")[0].split()[-1]) if " m/s" in kw else (0.0))
    a1.barh(y, [r["speed"] for r in rs], height=0.55, color=CAT[0])
    a1.scatter(cmd, y, marker="|", s=220, color=INK, linewidths=2, zorder=3)
    a2.barh(y, [r["tilt_max"] for r in rs], height=0.55, color=CAT[2])
    for a in (a1, a2):
        a.set_yticks(y); a.set_yticklabels([r["title"] for r in rs], fontsize=8.5); a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
    a2.set_yticklabels([])
    for r in rs:
        note("runs", r["run"], "speed", r["speed"], "m/s", "go1_runs.json"); note("runs", r["run"], "tilt", r["tilt_max"], "deg", "go1_runs.json")
    a1.set_xlabel("speed: trunk displacement / duration (m/s); bar = commanded"); a2.set_xlabel("peak tilt (deg)")
    fig.tight_layout()
    finish(fig, "go1_01_speed_and_tilt.png", "The Go1 walking: speed reached and peak tilt",
           "Every run of the results table once, the controller as configured (the compiled tick). The turn's\n"
           "speed is its drift; the strafe's command is sideways.")


def fig_stress(d):
    groups = {}
    for r in d["runs"]:
        groups.setdefault(r["case"], []).append(r)
    names = list(groups)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(names))
    tilt = [max(r["tilt_max"] for r in groups[n]) for n in names]
    walked = [np.mean([r["walked"] for r in groups[n]]) for n in names]
    up = [all(r["upright"] for r in groups[n]) for n in names]
    a1.bar(x, tilt, 0.6, color=[CAT[0] if u else CAT[1] for u in up])
    a2.bar(x, walked, 0.6, color=CAT[2])
    for a in (a1, a2):
        a.set_xticks(x); a.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    for n, t_, w_ in zip(names, tilt, walked):
        note("stress", n, "tilt", t_, "deg", "go1_stress.json"); note("stress", n, "walked", w_, "m", "go1_stress.json")
    a1.set_ylabel("peak tilt (deg), worst seed"); a2.set_ylabel("walked in 8 s (m), mean")
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CAT[0], label="upright, every seed"),
                       plt.Rectangle((0, 0), 1, 1, color=CAT[1], label="fell (some seed)")], frameon=False, fontsize=8)
    fig.tight_layout()
    finish(fig, "go1_02_stress.png", "Perturbations the controller does not know about",
           "Trot 0.2 m/s for 8 s: actuation delay, estimator noise (3 seeds), a payload on the trunk, a low-friction floor, a push.\n"
           "The controller reads a state estimate on the nominal model; tilt and distance are the true state's.")


def fig_rough(d):
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    hs = sorted({r["height"] for r in d["runs"]}); vs = list(dict.fromkeys(r["variant"] for r in d["runs"]))
    rng = np.random.default_rng(0)                                   # horizontal jitter only, to separate the dots
    for h in hs:
        for k, v in enumerate(vs):
            rs = [r for r in d["runs"] if r["height"] == h and r["variant"] == v]
            x0 = 100*h + (k - 0.5)*0.3
            ax.scatter(x0 + rng.uniform(-0.1, 0.1, len(rs)), [min(r["tilt_max"], 12.0) for r in rs], s=18, zorder=3,
                       facecolor=[(CAT[0] if k == 0 else CAT[2]) if r["upright"] else "none" for r in rs],
                       edgecolor=[(CAT[0] if k == 0 else CAT[2]) if r["upright"] else CAT[1] for r in rs], lw=1.0)
            note("rough", f"{100*h:.0f} cm, {v}", "held", sum(r["upright"] for r in rs), f"of {len(rs)}", "go1_rough.json")
    ax.set_xticks([100*h for h in hs]); ax.set_xticklabels([f"{100*h:.0f} cm" for h in hs])
    ax.set_ylim(0, 12.5); ax.set_xlabel("bump height"); ax.set_ylabel("peak tilt (deg); falls drawn at 12")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CAT[0], label="the controller, held"),
                       Line2D([], [], marker="o", ls="", color=CAT[2], label="original swing feet and gait timing, held"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec=CAT[1], label="fell")], frameon=False, fontsize=8,
              loc="upper left")
    fig.tight_layout()
    finish(fig, "go1_03_rough_ground.png", "Rough ground the controller does not know about",
           f"16 flat bumps on the first 1.75 m, {d['layouts']} random layouts per height; trot 0.2 m/s for 10 s. One dot per run.")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ob = J("obstacles.json")
    if ob:
        fig_paths(ob); fig_clearance(ob); fig_internals(ob)
    for name, fn in (("convergence.json", fig_convergence), ("timing.json", fig_timing), ("go1_runs.json", fig_runs),
                     ("go1_stress.json", fig_stress), ("go1_rough.json", fig_rough)):
        d = J(name)
        if d:
            fn(d)
        else:
            print("missing", name)
    with open(os.path.join(OUT, "figure_data.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["figure", "series", "x", "value", "unit", "source"]); w.writerows(rows_csv)
    print("figures written to", os.path.relpath(OUT, ROOT))
