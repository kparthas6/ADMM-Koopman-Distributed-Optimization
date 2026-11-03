# Go1 torque-native locomotion: consensus-ADMM contact forces + Koopman legs

A torque-controlled Unitree Go1 in MuJoCo. Every 5 ms the stance legs agree on their contact
forces by consensus ADMM (layer 1), and each leg turns its share into joint torques (layer 2):
the Jacobian transpose in stance, a learned Koopman-operator MPC in swing. There is no planner,
no whole-body controller and no joint PD in the loop, and the total push and twist on the trunk
is never a target: it is whatever the agreed foot forces add up to. The same two layers on a
humanoid (Unitree H1, six sole points as the contributors) are a separate repository,
ADMM-Koopman-Humanoid, whose layer-1 files are this repository's `controller/dist_horizon.py` and
`controller/dist_wrench.py`, byte for byte.

Every number in this README's tables is generated from the result files in `results/` by
`experiments/go1_tables.py`, and `tests/test_readme_tables.py` fails if the README and the results
disagree. How to regenerate them is under Reproducing the results.

## How it works

**Layer 1, foot forces** (`controller/dist_horizon.py`, body `dhmpc`, the default). Each tick looks
160 ms ahead in 8 steps of 20 ms. The gait clock says which feet are down at each step, and feet
due to land are predicted to advance with the command until their touchdown. The forces for every
(foot, step) solve

```
min   sum_k 1/2 ||x_k - x_ref||^2_Q  +  lam/2 sum_{i,k} ||f_ik - f_nom||^2
s.t.  |f_x|, |f_y| <= 0.7 f_z,   0 <= f_z <= m g,   f_ik = 0 while foot i is in the air
```

where x_k is the trunk's linear and angular velocity predicted by single-rigid-body dynamics
(world frame), Q = diag(400, 400, 400, 30, 30, 15), lam = 0.005 and f_nom = (0, 0, mg/4). Height,
attitude and heading enter through x_ref: the commanded velocity plus a pull back to 27 cm, to
level, and to the integrated turn command.

ADMM splits the problem into one tiny subproblem per (foot, step), each solved exactly by
checking the 19 active-set cases of its friction pyramid, plus one 6N x 6N linear solve for the
correction the feet share at each step, plus scaled duals that price the mismatch. Every iterate
is feasible and the fixed point is the exact optimum. The controller runs 8 iterations per tick,
starting from the previous tick's solution aligned by contact pattern, and applies the first
step's forces. The `dist` body (`controller/dist_wrench.py`) is the same negotiation for the current
instant only.

**Layer 2, torques** (`controller/koopman_admm.py`). Stance: tau = bias - J^T R^T f. Swing: a
Raibert foothold from the measured speed with a 6 cm clearance arc, inverse kinematics, then a
6-step MPC per leg (qpax, float32, motor limits 23.7 / 23.7 / 35.55 N m) on a learned lifted
model z+ = A z + B tau with 17 features z = [q, qd, sin q, cos q, sin(q2+q3), cos(q2+q3), qd^2].
A and B are fit by ridge regression on 9,000 transitions of randomized, torque-excited swing
motion with the trunk pinned in the air.

## Files

```
model/scene_flat.xml        scene the simulator loads (floor + robot)
model/go1.xml               Unitree Go1 with torque motors
model/assets/               the five meshes go1.xml loads
model/LICENSE               license of the Go1 model and meshes (BSD-3-Clause, Unitree Robotics)
common/torque_sim.py        MuJoCo wrapper: joint torques in, state out, optional viewer, obstacles, terrain
common/leg_kinematics.py    leg forward kinematics and Jacobian
controller/koopman_admm.py  Koopman legs, operator fitting, run() closed loop, command line
controller/dist_horizon.py  layer 1, horizon form (dhmpc, the default)
controller/dist_wrench.py   layer 1, instantaneous form (dist) and the exact per-leg force solver
controller/jumps.py         jumping: crouch, push, flight and landing on top of layer 1
MATH.md                     the formulation: costs, constraints, keep-out, ADMM, steering, Koopman legs
tests/                      pytest: keep-out against a dense QP, steering, obstacle geoms (fast);
                            closed-loop runs (--runslow); README tables against results/
experiments/                every result in this README, its tables and figures (Reproducing the results)
results/                    the result files the README's tables are generated from (JSON)
docs/figures/               figures made from results/ (plot_results.py, go1_plot_summary.py), with CSVs
```

`model/`, `common/` and `controller/` must stay side by side: the code finds the model and the
shared modules by relative path. The first run fits the leg operators once, deterministically,
and caches them in `controller/leg_ops.npz`.

## Setup

```
pip install -r requirements.txt
pip install -r requirements-dev.txt     # tests and experiments: pytest, matplotlib, pillow
pip install -r requirements-lock.txt    # the exact versions the results were produced with
```

The results in this README were produced with:

<!-- table:go1_meta -->
| Python | mujoco | jax | qpax | numpy | CPU | operator fit | fresh fit equals the operators used |
|---|---|---|---|---|---|---|---|
| 3.13.16 | 3.15.0 | 0.11.2 | 0.1.4 | 2.5.4 | Intel(R) Xeon(R) Processor @ 2.10GHz | 5.6 s | yes |
<!-- /table:go1_meta -->

## Running

From `controller/`:

```
python koopman_admm.py                            # trot in place for 6 s, horizon body
VX=0.3 SECONDS=10 VIEW=1 python koopman_admm.py   # walk, in the viewer
VX=0.4 GAIT_T=0.30 python koopman_admm.py         # long strides
MODE=stand BODY=dist python koopman_admm.py
```

## Commands

### What a command is

The robot is driven by three velocity commands: `vx` and `vy` (m/s), forward and leftward in
the robot's current heading frame, and `wz` (rad/s), the yaw rate, positive counterclockwise.
Every tick the forward and lateral commands are rotated into world axes with the measured
heading. The turn command is not tracked as a rate: it is integrated into a heading reference,
and the controller tracks that heading with integral action, so rotation lost to slip is made
up. Height (27 cm) and a level trunk are held automatically and are not commands. Velocity
commands are meant for `trot`; in `stand` all four feet stay planted. In the swing footholds,
stride length follows the measured forward speed, lateral stride the commanded `vy`, and `wz`
rotates the footholds.

Commands are constants or functions of time, given either as environment variables to
`koopman_admm.py` or as keyword arguments to `run()` from Python.

### Command line: `koopman_admm.py`

| Variable | Meaning | Default |
|---|---|---|
| `MODE` | `stand` or `trot` | `trot` |
| `BODY` | `dhmpc` (horizon) or `dist` (instantaneous) | `dhmpc` |
| `VX`, `VY` | forward and leftward speed (m/s) | 0 |
| `WZ` | yaw rate (rad/s) | 0 |
| `SECONDS` | run length (s) | 6 |
| `GAIT_T` | trot half-period (s): each diagonal pair stands for `GAIT_T` | 0.10 |
| `PUSH` | shove on the trunk (N): world-frame force (PUSH, PUSH/2, 0) from t = 1.00 to 1.15 s | 0 |
| `ITERS` | ADMM iterations per tick for `dist` | 30 |
| `VIEW`, `VIEW_SPEED` | `VIEW=1` opens the viewer; `VIEW_SPEED` scales playback | off, 1.0 |
| `OBST` | obstacles, `;`-separated: `x,y,r` a vertical cylinder, `x,y,z,r` a sphere (m), added to the scene and kept out (see Obstacles) | none |
| `STEER` | `STEER=0` keeps the obstacles out without steering around them | 1 |

The flight phase, contact gating and the capture gain are set from Python.

### Python: `run()`

```python
import koopman_admm as KA                     # from controller/; puts ../common on the path
from torque_sim import TorqueSim
legs = KA.learn_operators()
log, upright = KA.run(TorqueSim(), legs, "trot", seconds=5, vx=0.3)
```

For time-varying commands pass functions of t, the time in seconds since the controller
started; they are evaluated every tick:

```python
vx = lambda t: min(0.1*t, 0.3) if t < 8 else 0.0   # ramp to 0.3 m/s over 3 s, stop at 8 s
wz = lambda t: 0.3 if 4 <= t < 6 else 0.0          # turn for 2 s
log, upright = KA.run(TorqueSim(), legs, "trot", seconds=10, vx=vx, wz=wz)
```

For live input, have the functions read a shared value. The viewer calls `key_callback` with
the GLFW key code of every key press:

```python
cmd = {"vx": 0.0}
def on_key(code):                                  # 265 = Up, 264 = Down
    if code in (265, 264):
        cmd["vx"] = min(max(cmd["vx"] + (0.05 if code == 265 else -0.05), -0.20), 0.45)
sim = TorqueSim(view=True, key_callback=on_key)    # needs a display
KA.run(sim, legs, "trot", seconds=600, vx=lambda t: cmd["vx"])
```

| Keyword | Meaning | Default |
|---|---|---|
| `mode` | `"stand"` or `"trot"` | `"stand"` |
| `seconds` | run length (s) | 10 |
| `vx`, `vy`, `wz` | commands: numbers or functions of t | 0 |
| `body` | `"dhmpc"` or `"dist"` | `"dhmpc"` |
| `gait_T` | trot half-period (s); stride length scales with it | 0.10 |
| `duty` | stance fraction of each half-period; below 1 adds a flight phase | 1.0 |
| `contact_gate` | force only to feet in sensed contact; late feet reach down, early feet join | False |
| `k_cap` | foothold capture gain; 0 disables capture | 0.10 |
| `push` | shove (N), as `PUSH` | 0 |
| `iters` | ADMM iterations per tick for `dist` | 30 |
| `stop` | function polled every tick; returning True ends the run | None |
| `verbose` | print a one-line summary | True |
| `obstacles` | list of `(x, y, r)` cylinders and `(x, y, z, r)` spheres to keep out (dhmpc only) | None |
| `steer` | bend the walking direction around the obstacles | True |

Horizon settings live in `KA.DHMPC_CFG = {"N": 8, "dt": 0.020, "iters": 8, "tol": 0.0}`: steps,
step length (s), ADMM iterations per tick, and an early-stop tolerance (`tol > 0` ends a tick's
iterations once no part of the iterate moves more than `tol`). The returned log holds, per tick,
roll, pitch and yaw (deg), height `z` (m), yaw rate `wz` (rad/s), world-frame x velocity `vx`
(m/s) and the full `qpos`; `upright` is False if the trunk dropped below 12 cm.

### What the commands reach

At the default half-period the trot takes short steps and realizes part of the forward command;
for speed, lengthen the period (`GAIT_T`), and `duty` below 1 adds a flight phase. What each command
reached is in the Results table.

## Obstacles

```
OBST="1.2,0,0.15" VX=0.3 GAIT_T=0.25 SECONDS=9 VIEW=1 python koopman_admm.py
```

```python
obst = [(1.2, 0.0, 0.15), (2.0, 0.4, 0.32, 0.18)]       # a cylinder and a sphere at trunk height
log, upright = KA.run(TorqueSim(obstacles=obst), legs, "trot", seconds=9, vx=0.3, gait_T=0.25, obstacles=obst)
```

`TorqueSim(obstacles=...)` adds the obstacles as solid geoms; `run(obstacles=...)` keeps them out.
The trunk is covered by three body spheres (`KA.KEEPOUT_CFG["bodies"]`, radius 17 cm, at the trunk
origin and 19 cm ahead of and behind it), and every step k of the dhmpc horizon gets, per obstacle
and body sphere, the constraint

```
r_obs + r_b - || p_k + R_k b - c || + h_k <= 0          (cylinders: xy distance only)
```

the circle keep-out of GPU-SLS (Fang and Chou, arXiv 2604.07644). To carry it, the horizon also
predicts trunk position and attitude, p_{k+1} = p_k + dt (v_k + v_{k+1})/2, exact for the
piecewise-constant wrench. Each constraint is linearized at the previous tick's predicted pose,
so it is the tangent half-space, which is inside the safe set whatever the linearization point (for
the body-sphere centres; the rotation of the spheres with roll and pitch is linearized about level,
and the 2 cm margin covers the rest). The heading is held at its predicted value in the rows: given
the heading as a free variable, the plan turned the trunk to creep closer to a wall it was held at
and fell.

h_k is the GPU-SLS tightening (`get_betas`, `get_constraint_tightenings`): the sum over steps of
the 2-norm of the row's response to a per-step wrench disturbance of 20 N and 3 N m, for the
open-loop response, since only the first step's forces are applied before the next solve; 2 cm
is added on top.

In the ADMM each linearized row gets a scalar copy, updated in the same block as the per-foot
force solves, so it stays two-block ADMM with the same fixed point as the constrained QP; the shared
solve becomes `((QW + C' Rc C) Nk + rho I) d = (QW + C' Rc C) A + qW + C' Rc (nu - y_r)`, y_r the
over-relaxed row copies (MATH.md). Forces stay
inside the friction pyramid at every iterate; the keep-out holds at convergence, and the rows are
soft (exact penalty) so the solve stays defined if one cannot be met. Rows more than 30 cm clear of
their tube, and the step-0 rows, which this tick's forces can move by only dt^2/2m (1.6 mm per 100 N),
are left out. Without obstacles the
controller is bit-for-bit unchanged.

The rows only keep the trunk out; on their own they stop the robot at the obstacle or slide it
sideways, and the slide can tip it over (rows only, below). Steering bends the
commanded walking direction: of 49 headings within 69 degrees of the command, it takes the closest
one (with hysteresis) along which the trunk, its body axis set by the commanded walking direction
and swept 0.8 m along the heading, clears every obstacle by 6 cm, turning at up to 0.8 rad/s; with
no heading clear it takes the least-blocked one. It is a reference shaper, not a planner: a dead end
still traps it, and the rows then hold the robot in front of the obstacle.

Results (`experiments/scenarios.py`; trot, gait_T 0.25 unless the title says otherwise; clearance is
the smallest body-sphere surface distance, contact counts ticks with any robot geom touching an
obstacle):

<!-- table:go1_scenarios -->
| Scenario | rows + steering | rows only | no keep-out |
|---|---|---|---|
| Cylinder head-on, 0.3 m/s | up, no contact, clearance 5.8 cm, ended at x 2.51 m | up, no contact, clearance 3.1 cm, ended at x 1.98 m | up, 1120 contact ticks, clearance -8.3 cm, ended at x 0.77 m |
| Cylinder head-on, 0.4 m/s, gait_T 0.30 | up, no contact, clearance 6.4 cm, ended at x 3.19 m | fell, no contact, clearance 3.6 cm, ended at x 0.55 m | fell, 444 contact ticks, clearance -8.2 cm, ended at x 0.87 m |
| Sphere at trunk height | up, no contact, clearance 5.7 cm, ended at x 2.47 m | up, no contact, clearance 3.3 cm, ended at x 2.01 m | up, 1169 contact ticks, clearance -7.8 cm, ended at x 0.74 m |
| 50 cm gap | up, no contact, clearance 7.3 cm, ended at x 2.62 m | up, no contact, clearance 4.5 cm, ended at x 2.65 m | up, no contact, clearance 4.3 cm, ended at x 2.64 m |
| 8-cylinder wall | up, no contact, clearance 5.3 cm, ended at x 2.61 m | up, no contact, clearance 3.4 cm, ended at x 0.67 m | up, 1667 contact ticks, clearance -6.9 cm, ended at x 0.80 m |
| Three staggered cylinders | up, no contact, clearance 5.6 cm, ended at x 4.02 m | up, no contact, clearance 3.1 cm, ended at x 3.59 m | up, 1994 contact ticks, clearance -6.8 cm, ended at x 0.68 m |
| Diagonal walk (vy 0.2) past a cylinder | up, no contact, clearance 5.0 cm, ended at x 1.94 m | up, no contact, clearance 3.0 cm, ended at x 2.45 m | up, 417 contact ticks, clearance -4.5 cm, ended at x 1.49 m |

Largest keep-out multiplier in these runs: 3.91e+04; most rows active at once: 44.
<!-- /table:go1_scenarios -->

Layer-1 solve time with the keep-out (`experiments/bench_solve.py`, the same 60 captured solver calls
at the wall, each timed 15 times, median per call):

<!-- table:go1_bench -->
| Layer-1 solve on 60 captured wall ticks | median | relative to no obstacles |
|---|---|---|
| current code, no obstacles | 1.028 ms | +0% |
| current code, 1 obstacle (3 rows/step) | 1.149 ms | +12% |
| current code, 8 obstacles (24 rows/step) | 1.283 ms | +25% |

Active keep-out rows at the wall (median over those ticks): 42.
<!-- /table:go1_bench -->

![Trunk paths in the obstacle scenarios](docs/figures/01_paths_top_down.png)

`docs/figures/` also holds the clearance over time (`02`), the controller's internals in the head-on
run (`03`: heading offset, active rows, row multipliers, planned against realized clearance), the ADMM
error against an exact QP solve with the tightening per step (`04`) and the solve-time cost (`05`).


## Results

One run each on CPU MuJoCo (1 ms physics, 5 ms control, float64). Tilt is the peak |roll| or |pitch|;
speed is the trunk's displacement over the run's duration (after run()'s 1 s settle, so the gait's
startup is included); turn is the yaw reached over the yaw commanded. A run counts as upright if the
trunk stays above 12 cm and the tilt below 45 degrees (`experiments/go1_results.py`).

<!-- table:go1_results -->
| Motion | Command | dist | dhmpc |
|---|---|---|---|
| Stand, 4 s |  | 0.35° | 0.34° |
| Trot, 4 s | 0.2 m/s | 0.15 m/s @ 2.16° | 0.14 m/s @ 0.68° |
| Trot, 4 s | 0.3 m/s | 0.25 m/s @ 3.18° | 0.22 m/s @ 0.95° |
| Trot, T = 0.25 s, 6 s | 0.30 m/s | 0.28 m/s @ 2.63° | 0.29 m/s @ 1.43° |
| Trot, T = 0.30 s, 6 s | 0.35 m/s | 0.36 m/s @ 5.13° | 0.36 m/s @ 1.62° |
| Trot, T = 0.30 s, 10 s | 0.40 m/s | fell (tilt 132°, ended at 8.35 s) | 0.44 m/s @ 2.05° |
| Flying trot, T = 0.30 s, duty 0.8, 10 s | 0.45 m/s | fell (tilt 46°, ended at 10.00 s) | 0.44 m/s @ 3.12° |
| Turn, 12 s | 0.3 rad/s | 100% of the turn @ 0.97° | 100% of the turn @ 0.34° |
| Strafe, 4 s | 0.2 m/s | 0.12 m/s @ 2.33° | 0.11 m/s @ 0.70° |
<!-- /table:go1_results -->

Per control tick, wall clock on one CPU core (the machine in the Setup table; timings depend on the
machine): the layer-1 force solve; the whole controller, everything but the physics; and the
physics, five 1 ms MuJoCo steps and the kinematics update. Real time is 200 ticks/s.

<!-- table:go1_timing -->
| Run | body | layer-1 solve (mean / p99) | controller (mean / p99) | physics (mean) | ticks/s |
|---|---|---|---|---|---|
| Stand | dhmpc | 1.23 / 1.83 ms | 1.98 / 3.02 ms | 0.23 ms | 452 |
| Stand | dist | 1.18 / 1.90 ms | 1.70 / 2.71 ms | 0.21 ms | 525 |
| Trot 0.3 m/s | dhmpc | 1.22 / 2.05 ms | 4.11 / 6.31 ms | 0.24 ms | 230 |
| Trot 0.3 m/s | dist | 1.26 / 2.38 ms | 3.83 / 6.60 ms | 0.23 ms | 246 |
| Trot 0.40 m/s, T = 0.30 s | dhmpc | 1.16 / 1.73 ms | 3.93 / 5.75 ms | 0.21 ms | 241 |
| Trot 0.40 m/s, T = 0.30 s | dist | 1.21 / 1.86 ms | 3.61 / 5.29 ms | 0.24 ms | 260 |
<!-- /table:go1_timing -->

![Speed and tilt](docs/figures/go1_01_speed_and_tilt.png)

## Robustness and limits

Stress tests (`experiments/go1_stress.py`): perturbations the controller does not know about. The
controller reads a state estimate formed once per tick, the true state plus Gaussian noise on the
nominal model (no payload), for everything it reads; tilt and distance are measured on the true state.

<!-- table:go1_stress -->
| Case (trot 0.2 m/s, 8 s) | dhmpc | dist |
|---|---|---|
| Nominal | 0.70° | 2.20° |
| Actuation delay 5 ms | 0.66° | 2.01° |
| Actuation delay 10 ms | 3.28° | 1.93° |
| Noise 1x (3 seeds) | 3 of 3 up, worst 0.80° | 3 of 3 up, worst 2.24° |
| Noise 2x (3 seeds) | 3 of 3 up, worst 0.92° | 3 of 3 up, worst 2.37° |
| Payload 2 kg | 0.77° | 2.76° |
| Floor friction 0.4 (planner keeps 0.7) | 0.70° | 2.20° |
| Push 80 N | 2.63° | 4.30° |
<!-- /table:go1_stress -->

Rough ground (`experiments/go1_rough.py`): five random layouts of 16 flat boxes, 6 to 14 cm across, on
the first 1.75 m, unknown to the controller; trot 0.2 m/s for 10 s. Layouts held out of five:

<!-- table:go1_rough -->
| Bumps | dhmpc | dhmpc + gating | dist | dist + gating | feet on bumps |
|---|---|---|---|---|---|
| 1 cm | 0 of 5 | 0 of 5 | 3 of 5, worst 36.14° | 0 of 5 | 7 to 42% of ticks |
| 2 cm | 0 of 5 | 0 of 5 | 2 of 5, worst 38.97° | 0 of 5 | 8 to 49% of ticks |
| 3 cm | 0 of 5 | 0 of 5 | 3 of 5, worst 33.75° | 0 of 5 | 8 to 48% of ticks |
<!-- /table:go1_rough -->

Rough ground is the open problem: on these layouts no variant holds all five even at 1 cm, and the runs
the instantaneous body held reached over 30 degrees of tilt (the table's worst values).

## Design notes

Measured here (`experiments/go1_ablations.py`, one run per entry):

<!-- table:go1_ablations -->
| Initial heading 0, 45, 90, 135, 180° | peak tilt at each heading | spread |
|---|---|---|
| dhmpc, stand | 0.34°, 0.34°, 0.34°, 0.34°, 0.34° | 0.00° |
| dhmpc, trot | 0.95°, 0.85°, 0.95°, 0.85°, 0.95° | 0.10° |
| dist, stand | 0.35°, 0.35°, 0.35°, 0.35°, 0.35° | 0.00° |
| dist, trot | 3.18°, 2.66°, 3.18°, 2.66°, 3.18° | 0.52° |

| Capture gain | case | body | result |
|---|---|---|---|
| 0.1 | trot 0.36 m/s, T = 0.30 s, 6 s | dhmpc | 0.38 m/s @ 1.64° |
| 0.166 | trot 0.36 m/s, T = 0.30 s, 6 s | dhmpc | 0.40 m/s @ 1.84° |
| 0.1 | strafe 0.15 m/s, 4 s | dhmpc | 0.09 m/s @ 0.53° |
| 0 | strafe 0.15 m/s, 4 s | dhmpc | 0.10 m/s @ 0.64° |
| 0.1 | trot 0.36 m/s, T = 0.30 s, 6 s | dist | fell (tilt 51°, ended at 6.00 s) |
| 0.166 | trot 0.36 m/s, T = 0.30 s, 6 s | dist | fell (tilt 104°, ended at 6.00 s) |
| 0.1 | strafe 0.15 m/s, 4 s | dist | 0.09 m/s @ 1.81° |
| 0 | strafe 0.15 m/s, 4 s | dist | fell (tilt 129°, ended at 3.81 s) |

| Horizon (dhmpc, trot T = 0.30 s, 10 s) | command | result |
|---|---|---|
| 4 steps, 80 ms | 0.36 m/s | 0.41 m/s @ 1.94° |
| 8 steps, 160 ms | 0.36 m/s | 0.39 m/s @ 1.80° |
| 16 steps, 320 ms | 0.36 m/s | 0.29 m/s @ 1.27° |
| 4 steps, 80 ms | 0.40 m/s | fell (tilt 133°, ended at 6.15 s) |
| 8 steps, 160 ms | 0.40 m/s | 0.44 m/s @ 2.05° |
| 16 steps, 320 ms | 0.40 m/s | 0.33 m/s @ 1.28° |

| ADMM iterations per tick (dhmpc, every results-table run) | value |
|---|---|
| largest speed difference, 8 vs 40 iterations | 0.004 m/s |
| largest peak-tilt difference | 0.09° |
| same runs upright | yes |
| mean solve time, 8 / 40 iterations | 1.09 / 1.76 ms |

| Stance thigh torque demand | value |
|---|---|
| case | trot 0.45 m/s, T = 0.30 s, full duty, 10 s, dhmpc: 0.18 m/s @ 43.74° |
| peak requested thigh torque over its 23.7 N m limit | 1.53x |
| ticks with a thigh above its limit | 26% |
<!-- /table:go1_ablations -->

- **One frame.** Everything is rotated into world axes, because grasp-map moments are
  world-frame. The first table above starts the robot at headings from 0 to 180 degrees: standing
  is the same at every heading, and the trot's peak tilt varies by the spread shown.
- **Exact subproblems.** Each (foot, step) force subproblem is solved exactly by checking the 19
  active-set cases of its friction pyramid. During development a clipped closed-form update stalled
  short of the optimum whenever the normal-force cap bound, while its consensus residual still
  vanished (not reproduced by the scripts here).
- **Aggregate update order.** The shared solve is `(QW Nk + rho I) d = QW A + qW`; the reversed
  product did not converge to the QP solution when stance counts differed across the horizon
  (development observation, not reproduced here).
- **Footholds from measured speed.** Strides follow the measured forward speed, with the capture
  gain at 0.10 (second table above: the LIP value 0.166 on long strides, and no capture on a strafe).
- **Predicted contact geometry.** Feet due to land are predicted to advance with the command until
  touchdown; predicting them at the Raibert target, or freezing them, was worse in development (not
  reproduced here).
- **Horizon length** and **iterations per tick**: third and fourth tables above.
- **Warm start by contact pattern.** A step starts from its own old index away from contact switches
  and from the next old step at them.
- **Torque-aware force caps.** Not used: capping each foot's normal force by its joint-torque limits
  starved transient support in development (not reproduced here). The speed ceiling is leg capability
  (last table above: requested stance-thigh torque at 0.45 m/s and full duty, before clipping).
- **Operator data.** Swing excitation over periods of 0.15 to 0.8 s and sweeps up to 26 cm.
- **Leg QPs in float32,** the precision the operators were identified at.

## Reproducing the results

From `experiments/`, in this order (the results tables first, alone on the machine, so the timings
are not disturbed; every script pins BLAS and XLA to one thread, `_repro.py`):

```
python go1_results.py           # the Results table and per-tick timing -> results/go1_results.json
python go1_sensitivity.py       # the same runs with the operators perturbed by 1e-9 -> results/go1_sensitivity.json
python scenarios.py             # obstacle scenarios -> results/scenarios/*.npz
python plot_results.py --out ../docs/figures      # obstacle figures 01-05 and results/scenarios.json
python convergence.py           # ADMM error against the dense QP -> results/convergence.json
python bench_solve.py           # layer-1 solve time with obstacles -> results/bench.json
python go1_stress.py            # -> results/go1_stress.json
python go1_rough.py             # -> results/go1_rough.json
python go1_ablations.py         # -> results/go1_ablations.json
python go1_plot_summary.py      # figures go1_01-04
python go1_tables.py --update-readme              # this README's tables from results/
```

The simulation is deterministic: the same code, versions (`requirements-lock.txt`) and CPU
reproduce the result files exactly, and a fresh operator fit reproduces the operators bit for bit
(Setup table). On another CPU or with other versions, floating-point results differ slightly. How
much the Results table moves for an operator change of that size:

<!-- table:go1_sensitivity -->
| Every results-table run, operators perturbed by a relative 1e-9 | largest change |
|---|---|
| speed | 3.1e-05 m/s |
| peak tilt | 1.1e-01° |
| yaw reached | 2.1e-01° |
| runs whose upright outcome changed | none |
<!-- /table:go1_sensitivity -->

Timings depend on the machine.

## Tests

From the repository root:

```
pytest tests                    # keep-out against an independent dense QP, steering geometry, obstacle
                                # geoms, README tables against results/
pytest tests --runslow          # also: no-obstacle runs bit-identical to the controller before the
                                # keep-out (taken from git history; skipped without it), and every
                                # obstacle scenario in MuJoCo
```

## Model

The Go1 model is adapted from the Unitree Go1 (`unitree_go1`) in
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), released by Unitree
Robotics under the BSD-3-Clause license kept in `model/LICENSE`. The meshes are unchanged; the
position servos are replaced by torque motors at the Go1's limits (23.7, 23.7 and 35.55 N m),
the friction cone is pyramidal instead of elliptic, and default contacts carry tangential
friction (condim 3).
