"""Videos of closed-loop runs (results/videos/*.mp4, real time, 25 frames per second), rendered offscreen by MuJoCo
(MUJOCO_GL=osmesa or egl) and encoded by ffmpeg. With obstacles the overlay shows the controller's model of the trunk
(its three body spheres, translucent) and its predicted trunk path over the horizon (dots). clips.json records each
clip's run and outcome.

    python record_video.py trot03                     # a results-table run (harness.RUNS), the camera following
    python record_video.py headon rows+steer          # an obstacle scenario (harness.SCENARIOS) and variant
    python record_video.py --all                      # the README's set"""
import _repro
import os, sys, json, subprocess, argparse
os.environ.setdefault("MUJOCO_GL", "osmesa")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont
import matplotlib
FONT = ImageFont.truetype(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf", "DejaVuSans.ttf"), 15)
import harness as H
import koopman_admm as KA, compiled_tick as CT
from torque_sim import TorqueSim

W_, H_, EVERY, FPS = 640, 360, 8, 25                          # one frame per 8 ticks of 5 ms: real time
LABEL = {"none": "obstacles not given to the controller", "rows": "keep-out rows only", "rows+steer": "keep-out rows + steering"}
SET = [("trot03", None), ("flying", None), ("turn", None), ("headon", "rows+steer"), ("headon", "none"),
       ("wall", "rows+steer"), ("wall", "rows"), ("staggered", "rows+steer"), ("sphere", "rows+steer")]
_LAST = {}
_step = CT.Program.step


def _grab(self, iters):                                       # keep the latest predicted trunk path for the overlay
    aux = _step(self, iters); _LAST["xp"] = aux.get("xp"); return aux


CT.Program.step = _grab


def _sphere(scn, pos, r, rgba):
    if scn.ngeom < scn.maxgeom:
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, 0, 0]), np.asarray(pos, float),
                            np.eye(3).ravel(), np.asarray(rgba, np.float32))
        scn.ngeom += 1


def record(name, variant, path, legs):
    """One clip; returns its summary."""
    scen = name in H.SCENARIOS
    obst = H.SCENARIOS[name]["obst"] if scen else None
    sim = TorqueSim(control_dt=0.005, obstacles=obst)
    sim.m.vis.global_.offwidth, sim.m.vis.global_.offheight = W_, H_
    ren = mujoco.Renderer(sim.m, H_, W_)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if scen:
        track = False; cam.lookat[:] = [1.4, 0.0, 0.0]; cam.distance, cam.azimuth, cam.elevation = 3.6, 90.0, -55.0
    else:
        track = True; cam.distance, cam.azimuth, cam.elevation = 1.9, 135.0, -20.0
    bod = np.asarray(KA.KEEPOUT_CFG["bodies"], float)
    title = (H.SCENARIOS[name]["title"] + ": " + LABEL[variant]) if scen else H.RUNS[name][0]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W_}x{H_}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                           "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    n, step = [0], sim.step
    def stepped(tau):
        out = step(tau); n[0] += 1
        if n[0] > H.SETTLE and n[0] % EVERY == 0:              # skip run()'s 1 s settle
            q = sim.d.qpos
            if track:
                cam.lookat[:] = [q[0], q[1], 0.2]
            ren.update_scene(sim.d, camera=cam); scn = ren.scene
            scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0; scn.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            if scen and variant != "none":
                for p, b in zip(q[None, :3] + bod[:, :3] @ KA.quat2R(q[3:7]).T, bod):
                    _sphere(scn, p, b[3], [0.23, 0.53, 0.90, 0.22])
                for xk in (_LAST.get("xp") if _LAST.get("xp") is not None else []):
                    _sphere(scn, xk[:3], 0.012, [0.10, 0.36, 0.75, 0.9])
            img = Image.fromarray(ren.render()); dr = ImageDraw.Draw(img)
            dr.rectangle([0, 0, W_, 26], fill=(252, 252, 251))
            dr.text((8, 4), f"{title}   t {(n[0] - H.SETTLE)*0.005:4.2f} s", fill=(11, 11, 11), font=FONT)
            ff.stdin.write(np.asarray(img, np.uint8).tobytes())
        return out
    sim.step = stepped
    _LAST.clear()
    try:
        if scen:
            s, _ = H.run_scenario(name, variant, legs, sim=sim)
            summ = dict(clip=os.path.basename(path), run=name, variant=variant, title=title, upright=s["upright"],
                        min_clearance_m=s["min_clearance"], contact_ticks=s["contact_ticks"], max_tilt_deg=s["max_tilt"],
                        seconds=s["ticks"]*0.005)
        else:
            kw = dict(H.RUNS[name][1])
            L, up = KA.run(sim, legs, verbose=False, **kw)
            r = H.summarize(L, up, kw)
            summ = dict(clip=os.path.basename(path), run=name, title=title, upright=r["upright"], speed=r["speed"],
                        max_tilt_deg=r["tilt_max"], yaw_deg=r["yaw_deg"], seconds=r["seconds"])
    finally:
        ff.stdin.close(); ff.wait(); ren.close()
    return summ


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?"); ap.add_argument("variant", nargs="?", default=None)
    ap.add_argument("--all", action="store_true"); ap.add_argument("--out", default=os.path.join(H.RESULTS, "videos"))
    a = ap.parse_args()
    todo = SET if a.all else [(a.run, a.variant)]
    legs = KA.learn_operators()
    clips_path = os.path.join(a.out, "clips.json")
    clips = json.load(open(clips_path)) if os.path.exists(clips_path) else {}
    for name, variant in todo:
        fn = f"{name}.mp4" if variant is None else f"{name}_{variant.replace('+', '_')}.mp4"
        s = record(name, variant, os.path.join(a.out, fn), legs)
        clips[fn] = s; print(json.dumps(s), flush=True)
        json.dump(dict(sorted(clips.items())), open(clips_path, "w"), indent=1)
