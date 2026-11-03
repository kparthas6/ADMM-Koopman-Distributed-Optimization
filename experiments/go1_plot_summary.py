"""Figures of the Go1 results table, stress tests, rough ground and per-tick cost, from the result files
(results/go1_*.json); each with a CSV of the numbers it plots. The obstacle figures are plot_results.py's.

    python go1_plot_summary.py                   # -> ../docs/figures/go1_*.png and *.csv"""
import _repro  # noqa: F401  (single-threaded BLAS before numpy loads)
import os, sys, csv, json, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.join(ROOT, "results")
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]                # validated categorical slots 1-4, fixed order
BODY = {"dhmpc": CAT[0], "dist": CAT[1]}
plt.rcParams.update({"font.size": 10, "axes.facecolor": SURF, "figure.facecolor": SURF, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
                     "text.color": INK, "lines.linewidth": 2, "lines.solid_capstyle": "round", "axes.axisbelow": True})


def load(name):
    with open(os.path.join(RES, name)) as f:
        return json.load(f)


def save(fig, out, name, rows, header):
    fig.savefig(os.path.join(out, name + ".png"), dpi=150); plt.close(fig)
    with open(os.path.join(out, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def fig_results(out):
    runs = load("go1_results.json")["runs"]; d = {(r["run"], r["body"]): r for r in runs}
    rows_ = [("trot02", "trot 0.2", 0.2), ("trot03", "trot 0.3", 0.3), ("trot_T025", "T 0.25, 0.30", 0.30),
             ("trot_T030", "T 0.30, 0.35", 0.35), ("trot_T030_10s", "T 0.30, 0.40, 10 s", 0.40),
             ("flying", "flying, 0.45", 0.45), ("strafe", "strafe 0.2", 0.2)]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.4)); y = np.arange(len(rows_))[::-1]; h = 0.36; rows = []
    for k, body in enumerate(("dhmpc", "dist")):
        sp = [d[(n, body)]["speed"] if d[(n, body)]["upright"] else 0.0 for n, _, _ in rows_]
        tl = [d[(n, body)]["tilt_max"] if d[(n, body)]["upright"] else np.nan for n, _, _ in rows_]
        axs[0].barh(y + (0.5 - k)*h, sp, height=h*0.9, color=BODY[body], label=body)
        axs[1].barh(y + (0.5 - k)*h, np.nan_to_num(tl), height=h*0.9, color=BODY[body], label=body)
        rows += [[n, body, c, d[(n, body)]["upright"], round(d[(n, body)]["speed"], 4), round(d[(n, body)]["tilt_max"], 3)]
                 for n, _, c in rows_]
        for yy, (n, _, _) in zip(y + (0.5 - k)*h, rows_):
            if not d[(n, body)]["upright"]:
                axs[0].annotate("fell", (0, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    axs[0].plot([c for _, _, c in rows_], y, "|", ms=18, mew=2.5, color=INK2, label="command")
    axs[0].set_yticks(y, [l for _, l, _ in rows_]); axs[0].set_xlabel("speed (m/s)"); axs[0].set_title("Speed", loc="left")
    axs[1].set_yticks(y, [""]*len(y)); axs[1].set_xlabel("peak tilt (deg)"); axs[1].set_title("Peak tilt", loc="left")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); save(fig, out, "go1_01_speed_and_tilt", rows, ["run", "body", "command_m_s", "upright", "speed_m_s", "tilt_deg"])


def fig_stress(out):
    runs = load("go1_stress.json")["runs"]
    cases = ["base", "delay5", "delay10", "noise1x", "noise2x", "payload2", "friction04", "push80"]
    fig, ax = plt.subplots(figsize=(11, 4.2)); w = 0.38; x = np.arange(len(cases)); rows = []
    for k, body in enumerate(("dhmpc", "dist")):
        vals, fell = [], []
        for c in cases:
            rs = [r for r in runs if r["case"] == c and r["body"] == body]
            vals.append(max((r["tilt_max"] for r in rs if r["upright"]), default=np.nan)); fell.append(sum(not r["upright"] for r in rs))
            rows += [[c, body, r["seed"], r["upright"], round(r["tilt_max"], 3)] for r in rs]
        ax.bar(x + (k - 0.5)*w, np.nan_to_num(vals), width=w*0.9, color=BODY[body], label=f"{body}: worst tilt of runs that stayed up")
        for xx, f, v in zip(x + (k - 0.5)*w, fell, np.nan_to_num(vals)):
            if f:                                             # above the bar of the runs that stayed up
                ax.annotate(f"{f} fell", (xx, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(x, cases); ax.set_ylabel("peak tilt (deg)"); ax.legend(loc="upper left")
    ax.set_title("Trot 0.2 m/s under perturbations the controller does not know about", loc="left")
    fig.tight_layout(); save(fig, out, "go1_02_stress", rows, ["case", "body", "seed", "upright", "tilt_max_deg"])


def fig_rough(out):
    runs = load("go1_rough.json")["runs"]; hs = sorted({r["height"] for r in runs})
    vs = ["dhmpc", "dhmpc+gate", "dist", "dist+gate"]; w = 0.2; x = np.arange(len(hs)); rows = []
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, v in enumerate(vs):
        held = [sum(r["upright"] for r in runs if r["height"] == h and r["variant"] == v) for h in hs]
        b = ax.bar(x + (k - 1.5)*w, held, width=w*0.9, color=CAT[k], label=v.replace("+gate", " + gating"))
        for bb, hv in zip(b, held):
            ax.annotate(str(hv), (bb.get_x() + bb.get_width()/2, bb.get_height()), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=8, color=INK2)
        rows += [[100*h, v, hv] for h, hv in zip(hs, held)]
    ax.set_xticks(x, [f"{100*h:.0f} cm" for h in hs]); ax.set_ylabel("layouts held (of 5)"); ax.set_ylim(0, 5.6)
    ax.set_title("Random bump layouts, trot 0.2 m/s for 10 s", loc="left"); ax.legend(loc="upper right", ncol=2)
    fig.tight_layout(); save(fig, out, "go1_03_rough_ground", rows, ["bump_cm", "variant", "held"])


def fig_timing(out):
    d = {(r["run"], r["body"]): r for r in load("go1_results.json")["runs"]}
    names = [("stand", "dhmpc"), ("stand", "dist"), ("trot03", "dhmpc"), ("trot03", "dist"), ("trot_T030_10s", "dhmpc"),
             ("trot_T030_10s", "dist")]
    fig, ax = plt.subplots(figsize=(10, 3.8)); y = np.arange(len(names))[::-1]; rows = []
    s = np.array([d[k]["solve_ms_mean"] for k in names]); c = np.array([d[k]["controller_ms_mean"] for k in names])
    p = np.array([d[k]["physics_ms_mean"] for k in names])
    ax.barh(y, s, height=0.55, color=CAT[0], label="layer-1 force solve")
    ax.barh(y, c - s, left=s, height=0.55, color=CAT[1], label="rest of the controller")
    ax.barh(y, p, left=c, height=0.55, color=AXIS, label="physics (5 x 1 ms)")
    for yy, tot, k in zip(y, c + p, names):
        ax.annotate(f"{tot:.1f} ms, {d[k]['ticks_per_s']:.0f} ticks/s", (tot, yy), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
    ax.axvline(5.0, color=INK2, lw=1)
    ax.set_yticks(y, [f"{n}, {b}" for n, b in names]); ax.set_xlabel("wall time per 5 ms control tick (ms, mean)")
    ax.set_title("Per-tick cost, one CPU core", loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    rows = [[n, b, round(a, 3), round(bb, 3), round(cc, 3), round(d[(n, b)]["ticks_per_s"], 1)] for (n, b), a, bb, cc in zip(names, s, c, p)]
    save(fig, out, "go1_04_per_tick_cost", rows, ["run", "body", "solve_ms", "controller_ms", "physics_ms", "ticks_per_s"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for fn in (fig_results, fig_stress, fig_rough, fig_timing):
        fn(a.out); print("done", fn.__name__, flush=True)
