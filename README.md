# ADMM-Koopman-Quadruped: one optimization per tick for a torque-controlled Go1

A Unitree Go1 in MuJoCo, torque-controlled at 200 Hz by a single optimization per tick. It solves one consensus ADMM
over a 160 ms horizon, together, for:

- the stance feet's contact forces, within their friction pyramids and their legs' torque limits;
- each swing leg's torque plan, on its learned Koopman model;
- the trunk's tracking, with the swinging legs' reaction on the trunk coupling them.

Its output is all twelve joint torques: no separate planner, whole-body controller or joint PD. With obstacles,
keep-out rows on the trunk's predicted pose join the same optimization, and a steering rule bends the walking direction
around them. The whole tick is one compiled XLA program.

The method, as the code solves it, is in [MATH.md](MATH.md).

## This version: rebuilt, cleaned up and re-tested

The original one-layer repository was lost with a cloud workspace. This version is rebuilt from what survived:

- **The controller is the original's, recovered exactly.** `controller/` and `common/` come from the copy embedded in
  the GPU-SLS benchmark (its Go2 constants reversed), plus the original's last change, which that copy predates: the
  predicted plan is the rollout of the sum of the agents' wrench copies. Recovered, and again after the cleanup below,
  it reproduced the original's recorded runs to the last digit, all 18 of them:
  - six runs: trot 0.3 m/s; trot 0.4 m/s at T 0.30; flying trot; turn; head-on cylinder; wall;
  - three configurations each: the controller, without coupling, the Python reference path.

  It also reproduced the original README's obstacle table, all 21 runs, to the digits it printed.
- **The cleanup** (`controller/`, every change an exact text edit):
  - six study switches that were always on are removed with their off branches (damping feedforward, per-step swing
    references, rate reference, arc shape, contact gating, free-leg-only coupling), in the Python path and the
    compiled tick;
  - the "shadow" mode is gone, and the run loop's push and stop hooks (disturbances are applied by the experiment
    harness);
  - duplicated docstrings are trimmed.
- **The factorization cache replaces the per-tick rebuild.** The original built the shared step's factorization every
  tick. This controller takes it from a cache (below) on every tick without keep-out rows, as the Go2 benchmarks ran
  it. It is the same equation, so the results move only by round-off:
  - the 18 recorded runs are within 2.1·10⁻¹⁰ of the original's, and within 5.2·10⁻¹⁰ since the swing feet's
    settings became inputs of the compiled tick (below), run with the original's settings
    (`tests/test_closed_loop.py::test_reproduces_the_original` checks 10⁻⁹ with the versions in
    `requirements-lock.txt`);
  - with the original's swing feet and gait timing, 20 of the 21 obstacle runs are the same as the original's table
    to the digits printed. The exception is under Obstacles.
- **Swing feet and gait timing, fixed for speed and pushes.** The swing feet now land on the ground plane under them,
  reach their footholds by 85% of the swing, and the gait steps faster when the trunk's velocity departs from the
  command (MATH.md, "The gait and the swing feet"). The original's settings remain run() arguments
  (`touchdown="home", land=1, t_adapt=0`), which the reproduction test uses. Results under "Speed and push limits":
  higher speed and push limits, at a cost of 5 to 6 % of walking speed at the 0.30 s half-period; rough ground is
  held as often as before (within one layout of 40).
- **A bug in the test reference, fixed.** The joint QP that checks the ADMM (`experiments/reference_qp.py`) counted
  the swing legs' free response twice in the keep-out rows. It showed only where a row binds while legs swing (the
  wall ticks in this run), as a 10⁻³ gap the ADMM never closed; the ADMM itself was right. Fixed, and
  `tests/test_joint_qp.py` now asserts its wall tick has a binding row and swinging legs.
- **Rewritten:** the experiments, tests, figures, videos, this README and MATH.md. Their earlier versions could not be
  recovered, so they are new code, leaner than before (one shared harness, one script per result).

## How it works, in brief

- **The tick.** Every 5 ms (`controller/koopman_admm.py` run()), the gait clock and the sensed contacts fix which feet
  are down at each of N = 8 horizon steps of 20 ms. The ADMM (`controller/consensus_admm.py`) then runs 8 iterations
  from the last tick's solution. Its agents are the subproblems sharing the trunk's net wrench, and each is solved
  exactly:
  - one per stance foot and step: the force in its friction pyramid, by active-set enumeration;
  - one per swing leg: its torque plan in its torque box.

  The shared step is one linear solve.
- **The fixed point** is the joint QP's optimum (checked to about 10⁻¹², below).
- **Keep-out rows** keep the trunk's three body spheres off the obstacles, on its predicted pose, linearized and
  tightened by a GPU-SLS-style tube.
- **The cache.** The shared step's matrix depends, in the trunk's yaw frame, only on how many agents share each step,
  so its factorization is cached per pattern and reused. Ticks with keep-out rows, which change the matrix, build it.

## Results

All numbers below are generated from `results/*.json` by `experiments/tables.py` (`tests/test_readme_tables.py` keeps
them in sync), produced by `experiments/run_all.sh` on one host in one session (`results/logs/boot_id.txt`).

### Walking

<!-- table:go1_runs -->
| Run | Outcome | Speed (m/s) | Turn | Peak tilt | Controller per tick, mean / p99 | Compiled call, mean |
|---|---|---|---|---|---|---|
| Stand, 4 s | up | 0.000 | - | 0.34° | 1.13 / 1.87 ms | 0.74 ms |
| Trot 0.2 m/s, 4 s | up | 0.159 | - | 0.59° | 1.32 / 1.85 ms | 0.83 ms |
| Trot 0.3 m/s, 4 s | up | 0.246 | - | 0.73° | 1.29 / 3.06 ms | 0.82 ms |
| Trot 0.30 m/s, T = 0.25 s, 6 s | up | 0.263 | - | 0.62° | 1.27 / 1.86 ms | 0.82 ms |
| Trot 0.35 m/s, T = 0.30 s, 6 s | up | 0.313 | - | 0.69° | 1.31 / 1.79 ms | 0.84 ms |
| Trot 0.40 m/s, T = 0.30 s, 10 s | up | 0.362 | - | 0.83° | 1.24 / 1.79 ms | 0.79 ms |
| Flying trot 0.45 m/s, T = 0.30 s, duty 0.8, 10 s | up | 0.416 | - | 1.17° | 1.31 / 2.28 ms | 0.84 ms |
| Turn 0.3 rad/s, 12 s | up | 0.011 | 100% of the command | 0.38° | 1.45 / 1.89 ms | 0.93 ms |
| Strafe 0.2 m/s, 4 s | up | 0.154 | - | 0.73° | 1.18 / 1.75 ms | 0.75 ms |
<!-- /table:go1_runs -->

<!-- table:go1_meta -->
| Python | mujoco | jax | qpax | numpy | CPU | operator fit | fresh fit equals the operators used |
|---|---|---|---|---|---|---|---|
| 3.13.18 | 3.15.0 | 0.11.2 | 0.1.4 | 2.5.4 | Intel(R) Xeon(R) Processor @ 2.10GHz | 7.3 s | yes |
<!-- /table:go1_meta -->

- All nine runs stay upright, with a peak tilt of 1.2° at most. The speed is the displacement over the whole run, the
  start from standing included, so it sits below the command. The turn turns the commanded 206° in 12 s.
- The controller takes 1.1 to 1.5 ms per 5 ms tick on average, on one core, and 3.1 ms at the 99th percentile at most.
  Its compiled call is 0.7 to 0.9 ms of that; the rest is Python around it (MuJoCo state queries, the gait clock, the
  references).
- The same runs differ by up to 0.18 ms, either way, in the timing table below, measured minutes earlier on the same
  core: that is how much the timings vary between runs on this host.

![](docs/figures/go1_01_speed_and_tilt.png)

### Obstacles

<!-- table:obstacles -->
| Scenario | not given the obstacles | keep-out rows | rows + steering |
|---|---|---|---|
| Cylinder head-on, 0.3 m/s | up, 1179 contact ticks, clearance -7.6 cm, ended at x 0.77 m | up, no contact, clearance +3.9 cm, ended at x 1.85 m | up, no contact, clearance +6.5 cm, ended at x 2.30 m |
| Cylinder head-on, 0.4 m/s, gait_T 0.30 | up, 70 contact ticks, clearance -6.8 cm, ended at x 2.68 m | up, no contact, clearance +3.8 cm, ended at x 2.66 m | up, no contact, clearance +3.8 cm, ended at x 2.78 m |
| Sphere at trunk height | up, 1186 contact ticks, clearance -7.3 cm, ended at x 0.75 m | up, no contact, clearance +3.9 cm, ended at x 2.02 m | up, no contact, clearance +6.1 cm, ended at x 2.27 m |
| 50 cm gap | up, no contact, clearance +2.0 cm, ended at x 2.37 m | up, no contact, clearance +3.9 cm, ended at x 2.35 m | up, no contact, clearance +6.3 cm, ended at x 2.34 m |
| 8-cylinder wall | up, 1767 contact ticks, clearance -7.4 cm, ended at x 0.78 m | up, no contact, clearance +4.2 cm, ended at x 0.68 m | up, no contact, clearance +6.2 cm, ended at x 2.36 m |
| Three staggered cylinders | up, 371 contact ticks, clearance -6.7 cm, ended at x 2.97 m | up, no contact, clearance +3.8 cm, ended at x 3.49 m | up, no contact, clearance +5.6 cm, ended at x 3.62 m |
| Diagonal walk (vy 0.2) past a cylinder | up, no contact, clearance +3.2 cm, ended at x 2.12 m | up, no contact, clearance +8.5 cm, ended at x 2.10 m | up, no contact, clearance +4.8 cm, ended at x 1.72 m |

Clearance: the smallest surface distance between the trunk's three body spheres and the obstacles. Largest keep-out multiplier in these runs: 3.31e+04; most rows active at once: 49.
<!-- /table:obstacles -->

- **Not given the obstacles**, the controller walks into the cylinder at 0.3 m/s, the sphere and the wall, and stays
  pressed against them, the trunk overlapping them by up to 7.6 cm. At 0.4 m/s it scrapes past the cylinder
  (70 contact ticks) and walks on, and it scrapes along the staggered cylinders (371 contact ticks). The 50 cm gap and
  the diagonal walk it passes without contact (2.0 and 3.2 cm clear).
- **Keep-out rows alone** keep every course contact-free, at least 3.8 cm clear. At the wall there is no way through
  straight ahead, so the rows stop the robot in front of it (x 0.68 m), upright.
- **With the steering rule** as well, it passes every course, 3.8 to 6.5 cm clear.
- The largest keep-out multiplier, 3.3·10⁴, stays well under the exact penalty's cap of 10⁵. No row reached the cap,
  where the penalty would trade clearance for cost.

With the original's swing feet and gait timing (`obstacles.py --original-feet`):

<!-- table:obstacles_original -->
| Scenario | not given the obstacles | keep-out rows | rows + steering |
|---|---|---|---|
| Cylinder head-on, 0.3 m/s | up, 1174 contact ticks, clearance -7.6 cm, ended at x 0.77 m | up, no contact, clearance +3.7 cm, ended at x 1.93 m | up, no contact, clearance +6.3 cm, ended at x 2.33 m |
| Cylinder head-on, 0.4 m/s, gait_T 0.30 | up, 1113 contact ticks, clearance -7.2 cm, ended at x 0.78 m | up, no contact, clearance +3.8 cm, ended at x 2.42 m | up, no contact, clearance +5.0 cm, ended at x 2.92 m |
| Sphere at trunk height | up, 1203 contact ticks, clearance -7.4 cm, ended at x 0.74 m | up, no contact, clearance +3.7 cm, ended at x 2.07 m | up, no contact, clearance +5.8 cm, ended at x 2.31 m |
| 50 cm gap | up, no contact, clearance +2.0 cm, ended at x 2.41 m | up, no contact, clearance +4.1 cm, ended at x 2.40 m | up, no contact, clearance +6.4 cm, ended at x 2.39 m |
| 8-cylinder wall | up, 1756 contact ticks, clearance -7.3 cm, ended at x 0.78 m | up, no contact, clearance +4.3 cm, ended at x 0.68 m | up, no contact, clearance +4.2 cm, ended at x 2.45 m |
| Three staggered cylinders | up, 731 contact ticks, clearance -7.0 cm, ended at x 2.51 m | up, no contact, clearance +3.8 cm, ended at x 3.56 m | up, no contact, clearance +6.1 cm, ended at x 3.69 m |
| Diagonal walk (vy 0.2) past a cylinder | up, 79 contact ticks, clearance -3.7 cm, ended at x 2.09 m | up, no contact, clearance +3.6 cm, ended at x 2.16 m | up, no contact, clearance +4.8 cm, ended at x 1.77 m |
<!-- /table:obstacles_original -->

- **20 of these 21 runs are the original's**, to the digits its README printed. The exception is the staggered
  cylinders, not given the obstacles: the original recorded 722 contact ticks and an end at x 2.51 m; this table has
  731 and 2.51 m.
  - The original built the shared step's factorization every tick. Built that way, the recovered controller gave 722
    and 2.51 m.
  - The cache moves the iterates only by round-off (about 10⁻¹⁰), and so do the swing feet's settings as inputs
    of the compiled tick, but 14 s of the trunk scraping along cylinders amplifies it. The cache-only controller
    shipped before this change gave 684 and 2.54 m.

![](docs/figures/01_paths_top_down.png)
![](docs/figures/02_clearance_vs_time.png)
![](docs/figures/03_controller_internals.png)

### Perturbations it does not know about

Trot 0.2 m/s for 8 s (`experiments/go1_stress.py`). The controller reads a state estimate on the nominal model, and
the physics carries the perturbation.

<!-- table:stress -->
| Case | Upright | Peak tilt | Walked in 8 s | Sideways at the end |
|---|---|---|---|---|
| base | 1/1 | 0.59° | +1.28 m | +0.02 m |
| delay5 | 1/1 | 0.64° | +1.33 m | +0.02 m |
| delay10 | 1/1 | 1.22° | +1.10 m | +0.03 m |
| noise1x (3 seeds) | 3/3 | 0.62° | +1.28 m | +0.03 m |
| noise2x (3 seeds) | 3/3 | 0.65° | +1.28 m | +0.02 m |
| payload2 | 1/1 | 0.69° | +1.26 m | +0.02 m |
| payload4 | 1/1 | 0.81° | +1.27 m | +0.03 m |
| friction04 | 1/1 | 0.59° | +1.28 m | +0.02 m |
| push80 | 1/1 | 1.63° | +1.39 m | +0.07 m |
| push120 | 1/1 | 3.38° | +1.45 m | +0.20 m |
<!-- /table:stress -->

Rough ground (`experiments/go1_rough.py`): 16 flat bumps on the first 1.75 m, 40 random layouts per height, with the
controller and with the original's swing feet and gait timing on the same layouts.

<!-- table:rough -->
| Bump height | Swing feet and gait timing | Held (of 40 layouts) | Peak tilt, worst held layout | Walked, mean of the held | Ticks with a foot on a bump |
|---|---|---|---|---|---|
| 1 cm | the controller's | 40 | 0.81° | +1.59 m | 51% |
| 1 cm | the original's | 40 | 0.68° | +1.53 m | 52% |
| 2 cm | the controller's | 40 | 2.30° | +1.57 m | 46% |
| 2 cm | the original's | 40 | 3.01° | +1.52 m | 47% |
| 3 cm | the controller's | 37 (fell: layouts 3, 10, 38) | 9.56° | +1.55 m | 41% |
| 3 cm | the original's | 38 (fell: layouts 10, 38) | 3.10° | +1.49 m | 42% |
<!-- /table:rough -->

- **Every perturbed run stays upright and walks on.** The cases include a 10 ms delay (two ticks), a 4 kg payload,
  friction 0.4 under a controller that assumes 0.7, and a push of 120 N forward and 60 N sideways for 0.15 s. The push
  costs the most: 3.4° of tilt and 20 cm of sideways drift. None of these cases finds where the controller fails;
  the limits below do.
- **On rough ground, both settings hold every layout up to 2 cm bumps.** At 3 cm the controller falls on 3 of 40
  layouts, the original's settings on 2, both on layouts 10 and 38; that difference is one layout. The controller's
  worst held run tilts 9.6°, the original's 3.1°.

![](docs/figures/go1_02_stress.png)
![](docs/figures/go1_03_rough_ground.png)

### Speed and push limits

`experiments/limits.py`: forward speed stepped from standstill and ramped over 2 s, and a sideways push for 0.15 s at
t = 3 s while walking at 0.3 m/s, at the default trot half-period (0.10 s) and the Go2 benchmarks' (0.25 s). The same
sweeps with the original controller's swing feet and gait timing show what the fix changed.

<!-- table:limits -->
| Variant | speed step, T 0.10 s | speed ramp, T 0.10 s | push, T 0.10 s | speed step, T 0.25 s | speed ramp, T 0.25 s | push, T 0.25 s |
|---|---|---|---|---|---|---|
| controller | 1.25 m/s | 1.25 m/s | 120 N | 1 m/s | 1 m/s | 120 N |
| original swing feet and gait timing | 1 m/s | 1 m/s | 120 N | 0.5 m/s | 0.5 m/s | 80 N |

Each cell: the most severe level at which the robot, and at every milder level, stays upright (8 s runs; speed stepped from standstill or ramped over 2 s, 0.5 to 1.5 m/s; a sideways push for 0.15 s at t = 3 s while walking at 0.3 m/s, 80 to 240 N; T the trot half-period).
<!-- /table:limits -->

- **Faster.** At the default half-period (0.10 s) the controller walks a 1.25 m/s command, stepped from standstill
  or ramped, and makes 1.09 to 1.10 m/s over the last 2 s; the original's settings fall at 1.25 m/s. At the Go2
  benchmarks' 0.25 s it holds 1.0 m/s, where the original's fell at 0.75 m/s.
- **Pushes.** At 0.25 s it now stays up after a 120 N sideways push (the original's, 80 N). At 0.10 s both hold
  120 N.
- **Where it still fails:** 1.5 m/s at 0.10 s, 1.25 m/s at 0.25 s, and a 160 N push at either.
- **The cost, at long half-periods.** At T = 0.30 s the walking table's runs are slower than the original's
  recorded ones (`tests/test_closed_loop.py`): 0.362 against 0.380 m/s for the trot at 0.40 m/s, 0.416 against
  0.444 m/s for the flying trot (each over the whole run, the start included). At 0.10 s the trot at 0.3 m/s is
  faster than the original's, 0.246 against 0.239 m/s.
- **How the settings were chosen.** The gait timing's gain and deadband (κ = 2, e₀ = 0.1 m/s) were picked from a
  small grid against cases of the Go2 robustness benchmark: its 10 ms delay, 120 and 160 N pushes, and 1.0 m/s speed
  step and ramp (a gain without the deadband failed its 10 ms delay case). So that benchmark's delay, push and speed
  margins are not independent of the choice.

### The swing legs' model: Koopman against analytic

`experiments/swing_model.py` compares the learned Koopman model with the leg's analytic rigid-body model, under the
same conditions and in the same interface (MATH.md, "The Koopman legs"). First, open-loop prediction from recorded
torques:

<!-- table:swing_prediction -->
| Data | Model | Joint angle RMS, 1 / 6 / 12 steps (mrad) | Joint rate RMS, 6 steps (rad/s) |
|---|---|---|---|
| Held-out swing motion of the fit's kind (trunk pinned) | koopman | 0.18 / 2.02 / 3.62 | 0.102 |
| Held-out swing motion of the fit's kind (trunk pinned) | analytic | 0.44 / 6.48 / 17.66 | 0.345 |
| Swing legs in closed loop: trot03 | koopman | 0.41 / 6.17 / 13.07 | 0.261 |
| Swing legs in closed loop: trot03 | analytic | 0.35 / 2.51 / 5.81 | 0.279 |
| Swing legs in closed loop: flying | koopman | 0.29 / 6.44 / 18.29 | 0.342 |
| Swing legs in closed loop: flying | analytic | 0.13 / 2.58 / 6.60 | 0.132 |

Open-loop predictions from the recorded torques (a step is 5 ms; the swing plans look 6 steps ahead), RMS over the windows, joints and legs.
<!-- /table:swing_prediction -->

Then the controller in closed loop with each model: every walking run, and the speed and push sweeps.

<!-- table:swing_closedloop -->
| Run | Koopman: outcome, speed, peak tilt | Analytic: outcome, speed, peak tilt |
|---|---|---|
| Stand, 4 s | up, 0.000 m/s, 0.34° | up, 0.000 m/s, 0.34° |
| Trot 0.2 m/s, 4 s | up, 0.159 m/s, 0.59° | up, 0.160 m/s, 0.60° |
| Trot 0.3 m/s, 4 s | up, 0.246 m/s, 0.73° | up, 0.250 m/s, 0.73° |
| Trot 0.30 m/s, T = 0.25 s, 6 s | up, 0.263 m/s, 0.62° | up, 0.263 m/s, 0.61° |
| Trot 0.35 m/s, T = 0.30 s, 6 s | up, 0.313 m/s, 0.69° | up, 0.315 m/s, 0.73° |
| Trot 0.40 m/s, T = 0.30 s, 10 s | up, 0.362 m/s, 0.83° | up, 0.364 m/s, 0.84° |
| Flying trot 0.45 m/s, T = 0.30 s, duty 0.8, 10 s | up, 0.416 m/s, 1.17° | up, 0.415 m/s, 1.48° |
| Turn 0.3 rad/s, 12 s | up, 0.011 m/s, 0.38° | up, 0.005 m/s, 0.52° |
| Strafe 0.2 m/s, 4 s | up, 0.154 m/s, 0.73° | up, 0.165 m/s, 0.75° |

| Margins | speed step, T 0.10 s | speed ramp, T 0.10 s | push, T 0.10 s | speed step, T 0.25 s | speed ramp, T 0.25 s | push, T 0.25 s |
|---|---|---|---|---|---|---|
| koopman | 1.25 m/s | 1.25 m/s | 120 N | 1 m/s | 1 m/s | 120 N |
| analytic | 1.25 m/s | 1.25 m/s | 160 N | 1 m/s | 1.25 m/s | 160 N |
<!-- /table:swing_closedloop -->

- **Open loop, the Koopman model wins where it was fitted and loses where the controller uses it.** On held-out
  swing motion of the fit's kind (trunk pinned, torque-excited), it predicts the joint angles 3.2 times better than
  the analytic model at 6 steps (2.0 against 6.5 mrad). On the swing legs of the closed-loop trot and flying trot,
  the analytic model is 2.5 times better (2.5 to 2.6 against 6.2 to 6.4 mrad). Likely because the fit's data is
  not walking: there the trunk is pinned and the torques are random excitation.
- **Closed loop, the analytic model holds the same or higher margins.** Every walking run stays up with either
  model, with speeds within 0.011 m/s; the analytic model's peak tilt is higher on the flying trot (1.48° against
  1.17°) and the turn (0.52° against 0.38°). Its margins are the same or better: it holds a 160 N push at both half-periods (the
  Koopman model, 120 N) and a 1.25 m/s ramp at 0.25 s (Koopman, 1.0 m/s).
- **So the learned lift is not what makes the controller work.** What the method needs from the swing legs is a
  linear model in the ADMM's swing agents; the rigid-body model at the home pose serves at least as well as the
  Koopman fit here. The controller keeps the Koopman model, as the original did; `swing_model.analytic_legs()`
  gives the other.

### Convergence to the joint QP

<!-- table:convergence -->
| Ticks (3 each) | Rows active | Warm, 8 iterations (the controller) | Cold, 8 | Cold, 64 | Cold, 256 | Cold, 1024 | Cold, 4096 |
|---|---|---|---|---|---|---|---|
| trot 0.3 m/s | 0 | 1.3e-02 | 5.6e-02 | 1.2e-05 | 7.5e-14 | 6.6e-15 | 6.8e-15 |
| flying trot 0.45 m/s | 0 | 2.0e-02 | 1.3e-01 | 7.2e-04 | 2.0e-10 | 1.4e-14 | 1.6e-14 |
| turn 0.3 rad/s | 0 | 2.8e-02 | 4.9e-02 | 1.8e-05 | 2.2e-13 | 6.9e-15 | 7.1e-15 |
| head-on cylinder, rows + steering | 14 | 5.0e-03 | 4.1e-02 | 9.5e-03 | 2.3e-05 | 1.0e-14 | 1.0e-14 |
| wall, rows | 42 | 6.1e-02 | 9.9e-02 | 4.1e-02 | 1.1e-02 | 2.9e-09 | 5.2e-14 |

Each cell: the largest error of the net wrench against the joint QP's optimum (reference_qp.py), relative to its largest entry, over the case's ticks. Warm: from the warm start the controller had; cold: from solve()'s own initialization.
<!-- /table:convergence -->

- **The method holds.** Run long enough, the ADMM reaches the joint QP's optimum to round-off (10⁻¹⁴) on every case.
  The wall, with 42 keep-out rows active, is the slowest: 3·10⁻⁹ after 1024 iterations, 5·10⁻¹⁴ after 4096.
- **The controller does not run it that long.** With its 8 iterations per tick, the net wrench it applies is 0.5 to
  6 % (of its largest entry) from that tick's optimum. Each tick's torques are an approximate solution of that tick's
  QP, and the closed-loop results above are with that approximation.
- **The warm start helps.** At 8 iterations it beats a cold start on every case, by 1.6 times at the wall
  (6.1·10⁻² against 9.9·10⁻²) to 8 times at the cylinder (5.0·10⁻³ against 4.1·10⁻²). These are other ticks than
  the previous version's (the gait clock moved them), where on the trot and the turn the warm start was slightly
  worse; how much it helps depends on the tick.

![](docs/figures/04_convergence.png)

### Time per tick

<!-- table:timing -->
| Run | controller | Python reference path | without coupling |
|---|---|---|---|
| Trot 0.3 m/s, 4 s | 1.15 ms (1.68) / 0.72 ms | 3.05 ms (5.16) / 1.70 ms | 1.24 ms (1.82) / 0.78 ms |
| Trot 0.40 m/s, T = 0.30 s, 10 s | 1.42 ms (2.17) / 0.90 ms | 3.02 ms (4.66) / 1.69 ms | 1.29 ms (1.84) / 0.82 ms |
| Flying trot 0.45 m/s, T = 0.30 s, duty 0.8, 10 s | 1.25 ms (1.80) / 0.79 ms | 2.80 ms (4.20) / 1.58 ms | 1.15 ms (1.73) / 0.73 ms |
| Turn 0.3 rad/s, 12 s | 1.37 ms (2.29) / 0.88 ms | 2.79 ms (4.23) / 1.57 ms | 1.25 ms (1.78) / 0.80 ms |
| Cylinder head-on, 0.3 m/s, rows + steering | 1.89 ms (2.65) / 0.97 ms | 2.82 ms (4.12) / 1.16 ms | 2.02 ms (2.66) / 1.05 ms |
| 8-cylinder wall, rows + steering | 2.23 ms (3.34) / 1.09 ms | 3.36 ms (4.84) / 1.36 ms | 2.34 ms (3.15) / 1.14 ms |

Each cell: the controller's time per tick, mean (p99), and its compiled call's (on the Python path, the ADMM call's). One core, run alone, the configurations interleaved run by run, every program built before the timed runs (JAX compiles during them: 0). CPU: Intel(R) Xeon(R) Processor @ 2.10GHz.
<!-- /table:timing -->

<!-- table:horizon -->
| Horizon N (steps of 20 ms) | Controller per tick, mean / p99 | Compiled call, mean | Speed | Peak tilt |
|---|---|---|---|---|
| 8 (160 ms) | 1.31 / 1.86 ms | 0.83 ms | 0.246 m/s | 0.73° |
| 12 (240 ms) | 1.37 / 1.98 ms | 0.90 ms | 0.242 m/s | 0.71° |
| 16 (320 ms) | 1.56 / 2.24 ms | 1.05 ms | 0.241 m/s | 0.71° |
| 25 (500 ms) | 1.87 / 3.28 ms | 1.33 ms | 0.241 m/s | 0.70° |

The trot at 0.3 m/s for 4 s (the walking table's), timed as above.
<!-- /table:horizon -->

- **Per tick**, the controller takes 1.15 to 1.42 ms walking and 1.89 to 2.23 ms with keep-out rows: under half of
  the 5 ms tick, on one core. Its 99th percentile is 3.3 ms at most (the wall).
- **The compiled tick** takes 38 to 49 % of the Python reference path's time walking (1.15 to 1.42 ms against 2.79 to
  3.05 ms), and about two thirds with keep-out rows (1.89 against 2.82 ms, 2.23 against 3.36 ms).
- **The coupling's cost is within run-to-run variation.** Without it the tick is up to 0.13 ms faster in some runs and
  up to 0.13 ms slower in others.
- **Longer horizons cost little.** From N = 8 to N = 25 (500 ms) the tick grows from 1.31 to 1.87 ms; the trot's speed
  and tilt barely change.

![](docs/figures/05_time_per_tick.png)

### Videos

`results/videos/`, real time, 640 × 360 at 25 frames per second (`experiments/record_video.py`). The trunk's three
body spheres are drawn in blue when there are obstacles. Each outcome is from the recorded run itself
(`results/videos/clips.json`), and equals the tables' runs.

<!-- table:videos -->
| Clip | Run | Outcome |
|---|---|---|
| [flying.mp4](results/videos/flying.mp4) | Flying trot 0.45 m/s, T = 0.30 s, duty 0.8, 10 s | up, 0.416 m/s, peak tilt 1.17° |
| [headon_none.mp4](results/videos/headon_none.mp4) | Cylinder head-on, 0.3 m/s: obstacles not given to the controller | up, 1179 contact ticks, clearance -7.6 cm, peak tilt 0.68° |
| [headon_rows_steer.mp4](results/videos/headon_rows_steer.mp4) | Cylinder head-on, 0.3 m/s: keep-out rows + steering | up, no contact, clearance +6.5 cm, peak tilt 0.73° |
| [sphere_rows_steer.mp4](results/videos/sphere_rows_steer.mp4) | Sphere at trunk height: keep-out rows + steering | up, no contact, clearance +6.1 cm, peak tilt 0.73° |
| [staggered_rows_steer.mp4](results/videos/staggered_rows_steer.mp4) | Three staggered cylinders: keep-out rows + steering | up, no contact, clearance +5.6 cm, peak tilt 0.60° |
| [trot03.mp4](results/videos/trot03.mp4) | Trot 0.3 m/s, 4 s | up, 0.246 m/s, peak tilt 0.73° |
| [turn.mp4](results/videos/turn.mp4) | Turn 0.3 rad/s, 12 s | up, 0.011 m/s, turned 206°, peak tilt 0.38° |
| [wall_rows.mp4](results/videos/wall_rows.mp4) | 8-cylinder wall: keep-out rows only | up, no contact, clearance +4.2 cm, peak tilt 1.17° |
| [wall_rows_steer.mp4](results/videos/wall_rows_steer.mp4) | 8-cylinder wall: keep-out rows + steering | up, no contact, clearance +6.2 cm, peak tilt 0.80° |
<!-- /table:videos -->

## Tests

`pytest tests` runs the fast checks (35 tests, about 7 minutes on one core); `pytest tests --runslow` adds the 18
closed-loop ones (about 3 minutes more). All pass with `requirements-lock.txt`.

| File | What it checks |
|---|---|
| `test_subproblems.py` | The agents are exact: the friction-pyramid solve against an interior-point QP solver on 400 random problems, and the swing torque box against its KKT conditions. |
| `test_joint_qp.py` | The ADMM's fixed point is the joint QP's optimum (`experiments/reference_qp.py`, built independently and solved by qpax). The ticks are captured from closed-loop runs (stand, trot with swing legs, flying trot with flight in the horizon, keep-out rows, a wall tick with a keep-out row binding while two legs swing), plus the same ticks with constraints made binding; each fixture asserts it has the property its name says. Also: the predicted plan is the rollout of the net wrench; a converged state is a fixed point; far obstacles change nothing (which also checks the cached factorization against the built one). |
| `test_paths.py` | The cached factorization, turned to world axes, is the world frame's at any heading and agent pattern; the cache refuses a weight that is not yaw-invariant; the compiled tick equals the Python reference path in closed loop. |
| `test_steering.py`, `test_sim_obstacles.py` | The steering rule's choices; obstacles in the simulator. |
| `test_readme_tables.py` | The README's tables equal the results. |
| `test_closed_loop.py` (slow) | The original's 18 recorded runs are reproduced to within 10⁻⁹ (with its swing-foot and gait settings); every obstacle course is passed with rows and steering; rows alone hold at the wall; without the keep-out the robot hits the cylinder; at the 0.25 s trot half-period the robot walks a 1.0 m/s command, stepped or ramped, and stays up after a 120 N sideways push. |

## Settings (`KA.CFG`)

| Key | Meaning | Default |
|---|---|---|
| `N`, `dt` | horizon steps and their length | 8, 0.020 s |
| `iters`, `tol` | ADMM iterations per tick; early stop when no part of the iterate moves more than tol (0: never) | 8, 0 |
| `w_swing` | weight of each swing leg's own cost against the trunk's | 100 |
| `share` | the swing legs' reaction in the shared sum (0: no coupling) | 1 |
| `gate`, `tscale` | stance torque rows only when the planned force needs more than gate × limit; their penalty scale | 0.8, 1 |
| `compiled` | the whole tick as one compiled program (False: the same tick in Python around the ADMM, the reference) | True |

The swing feet and the gait clock are run() arguments: `touchdown` ("ground"), `land` (0.85), `t_adapt` (2),
`t_dead` (0.1 m/s) and `T_min` (0.08 s), as MATH.md defines them.

## Reproduce

```bash
python3.13 -m venv venv && venv/bin/pip install -r requirements-lock.txt   # the exact versions used
venv/bin/python -m pytest tests                                            # add --runslow for the closed-loop tests
cd experiments && PYTHON=../venv/bin/python ./run_all.sh                   # results, figures, videos, tables: ~17 min
```

`MUJOCO_GL=osmesa` (or `egl`) renders the videos offscreen; ffmpeg encodes them. Watching live: `VIEW=1 MODE=trot
VX=0.3 python controller/koopman_admm.py`. Timings depend on the CPU, so compare them only within one run of
`run_all.sh`.

## Files

| Path | What it is |
|---|---|
| `controller/koopman_admm.py` | The run loop: gait, contacts, references, steering, the tick's inputs; the Koopman legs and their fit |
| `controller/consensus_admm.py` | The ADMM (`_h_core`), its NumPy entry `solve`, the factorization cache |
| `controller/compiled_tick.py` | The whole tick as one compiled program |
| `controller/pyramid.py`, `controller/box_qp.py` | The exact agent updates |
| `common/torque_sim.py`, `common/leg_kinematics.py` | The Go1 in MuJoCo; leg kinematics |
| `model/` | The Go1 model (MuJoCo Menagerie, its licence in `model/LICENSE`) |
| `experiments/harness.py` | What the experiments share: runs, timing, scenarios, pushes |
| `experiments/*.py` | One script per result (go1_runs, obstacles, go1_stress, go1_rough, limits, swing_model, convergence, timing), the reference QP, figures, tables, videos |
| `experiments/swing_model.py` | The analytic swing-leg model (`analytic_legs()`), the open-loop prediction and closed-loop comparisons |
| `results/` | The result files, the videos and `logs/` (each step's output, the console, the boot id of the session) |
