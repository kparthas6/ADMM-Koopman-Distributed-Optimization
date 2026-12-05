# The optimization, as the code solves it

Every 5 ms the controller solves one optimization over a horizon of N = 8 steps of Δ = 20 ms (160 ms) and applies the
first step of its solution as twelve joint torques. This file states that problem and the algorithm, with the code's
names in brackets (`controller/koopman_admm.py` run(), `controller/consensus_admm.py` `_h_core`).

## The decisions

- **Stance forces.** For every foot i in stance at step k (the gait schedule; the first step's stance is the feet
  sensed on the ground): its ground force f_ik ∈ R³ (world axes).
- **Swing plans.** For every swing leg i: its torque plan U_i ∈ R^18, six torques u_0 … u_5 of 5 ms each on top of
  its bias torque, planned on the leg's learned Koopman model.

## The trunk model

The trunk is a single rigid body with twist x = [v; ω] (world axes). Step k's net wrench W_k moves it,

    x_{k+1} = x_k + B_d W_k + c_d,    B_d = blockdiag(Δ/m I₃, Δ I_W⁻¹),    c_d = [−Δ g e_z; 0],

from the measured twist x_0, with I_W = R_z I_body R_zᵀ the composite inertia at the home stance turned to the
trunk's heading. The net wrench is

    W_k = Σ_{i in stance at k} G_ik f_ik  +  [k = 0] Σ_i s_i (G_i U_i + g_i)  −  [k = 1] Σ_i s_i (G_i U_i + g_i),

with G_ik = [I₃; [r_ik]×] the grasp map of foot i about the centre of mass (feet due to land advance with the
command until their touchdown, the centre of mass with the command). G_i U_i + g_i is swing leg i's reaction on the
trunk: its planned joint accelerations over the first step, (q̇ after Δ/dt = 4 model steps − q̇)/Δ, as the
generalized force −M_bj q̈ on the floating base, in world axes. It acts at step 0 and is returned at step 1 (the legs'
momentum comes back). s_i = 1 for a freely swinging leg and 0 for a swing leg whose foot is on the ground (its
reaction model is a free leg's) [`share`, `free_only`].

## The cost

    J = ½ Σ_k ‖x_{k+1} − x_ref‖²_Q  +  λ/2 Σ_ik ‖f_ik − f_nom‖²  +  w Σ_i (½ U_iᵀ H_i U_i + c_iᵀ U_i)

- Trunk tracking: Q = diag(400, 400, 400, 30, 30, 15); x_ref = [R_z (v_x, v_y, 0) + 25 (0, 0, z_0 − z);
  (0, 0, ω_z + ω_ff) − (40, 40, 3.5) ∘ e_θ], the commanded velocity with a pull back to the standing height z_0 =
  27 cm, to level, and to the heading reference (e_θ: roll, pitch and yaw error with a yaw integral).
- Force regularization: λ = 0.005, f_nom = (0, 0, mg/4).
- Swing legs, w = 100 [`w_swing`]: each leg's lifted state z = φ(q, q̇) evolves as z⁺ = A z + B u. Its cost over
  the six model steps is Σ_k w_q,k ‖q_k − q*_k‖² + 0.01 ‖q̇_k − q̇*_k‖² + 5·10⁻⁵ ‖u_k‖² (w_q = 1, 8 on the last
  step), giving H_i = S_uᵀ Q̄ S_u + w_r I (fixed) and c_i = S_uᵀ Q̄ S_z z − S_uᵀ R_k q* − S_uᵀ R_dk q̇*.
  - The references q*_k and q̇*_k are each step's point on the swing path and its rate [`swing_preview`]; the path,
    the footholds and the gait clock are under "The gait and the swing feet" below.

## The constraints

- **Friction pyramid**, every stance force: |f_x|, |f_y| ≤ μ f_z, 0 ≤ f_z ≤ mg, μ = 0.7.
- **Swing torque box**: |U_i| ≤ τ_lim = (23.7, 23.7, 35.55) N·m per joint.
- **Stance torque box**: |b_i − M_i f_ik| ≤ τ_lim with M_i = J_iᵀ R_bᵀ and b_i the leg's bias torque minus its
  passive torque, for a leg in stance now whose planned force needed more than 0.8 τ_lim last tick [`gate`].
- **Keep-out** (with obstacles): for every obstacle o (vertical cylinder or sphere), body sphere b of the trunk
  (three spheres of 0.17 m) and step k, ‖p_k + R_k b − c_o‖ ≥ r_o + r_b. Each is handled as follows:
  - **Linearized** at the predicted pose x̄ (the last tick's plan moved on by 5 ms) as a tangent half-space, which
    is conservative for any normal. Roll and pitch enter through lever arms; the yaw is held at the plan's, so the
    plan cannot turn the trunk to creep closer.
  - **Tightened** by the open-loop tube of a wrench disturbance, h = Σ_j ‖row · ∂x_{k+1}/∂W_j · E‖ + margin, with
    E = diag(20 N ×3, 3 N·m ×3) per step and a 2 cm margin. This is GPU-SLS's tightening on this model.
  - **Activated** only within 0.30 m of its tube, and never at k = 0.
  - **Soft**, with the exact penalty 10⁵ · max(0, ·): the hard constraint whenever it is feasible.

  The pose after each step is the trapezoid of the twist.

## The algorithm: one consensus ADMM

The problem is a QP (`experiments/reference_qp.py` builds it whole). The controller solves it by consensus ADMM, in
the sharing form.

**The agents** are the subproblems that share the net wrench, each owning a decision:

- one per stance foot and step (decision f_ik);
- one per swing leg (decision U_i).

An agent is the decision, not the Koopman operator: the operator is part of a swing agent's cost.

Each agent keeps a copy s_a of its contribution to the net wrench and a scaled dual l_a. The trunk's cost sees only
the sum of the copies. One iteration, with relaxation α = 1.6:

1. **Agents, exactly**:
   - Stance: f_ik = argmin λ/2 ‖f − f_nom‖² + ρ/2 ‖G_ik f − (s_ik − l_ik)‖² over the pyramid. The Hessian is fixed
     for the tick, so `pyramid.factor` inverts the KKT matrix of each of the 19 candidate active sets once (5 single
     bounds, 8 edges, 4 cap vertices, the apex and the unconstrained point). `pyramid.solve` then keeps the feasible,
     KKT-consistent candidate of lowest cost.
   - Stance torque box: a torque copy t_ik of b_i − M_i f_ik, clipped to the box, with its own dual, enters the
     force update.
   - Swing: U_i = argmin w(½ UᵀHU + cᵀU) + ρ s_i/2 (‖G_i U − v_0‖² + ‖−G_i U − v_1‖²) over the box, through the
     fixed K_i = wH_i + 2ρ s_i G_iᵀG_i. When K_i⁻¹ g lands inside the box it is the answer; otherwise
     `box_qp.exact_box` (an interior point in float64 to 10⁻¹²).
2. **Shared step**: with a_a = (relaxed contribution + l_a) and A_k = Σ_a a_ak, the copies are s_a = a_a − d_k,
   where d = (Q_W N_k + ρ I)⁻¹ (Q_W A + q_W).
   - Q_W = S_wᵀ Q̄ S_w is the tracking cost on the stacked wrench (S_w lower block-triangular in B_d).
   - N_k = n_k I₆, with n_k the number of agents sharing step k.
   - With keep-out rows, their copies join this step as a second block, and their prox is the exact penalty's.
3. **Duals**: l_a ← l_a + (relaxed contribution − s_a).

ρ = 0.1 tr(Q_W)/(6N). The controller runs 8 iterations per tick, warm-started:

- forces and duals from the last tick, aligned by contact pattern (the same step, or the next one if the pattern
  moved);
- swing plans moved on by one model step;
- keep-out multipliers from the last tick.

**Exactness.** The fixed point is the joint QP's optimum: `tests/test_joint_qp.py` checks it to about 10⁻¹² on
captured ticks. These include ticks where the torque limits, the swing box or the force cap bind, and one with 42
keep-out rows active (some binding) at a wall.

**Output torques**:

- stance leg (in stance at step 0): τ_i = b_i − M_i f_i0;
- swing leg: τ_i = b_i + u_0;
- a leg in flight: b_i.

**The whole tick is one compiled XLA program** (`controller/compiled_tick.py`): swing targets by inverse kinematics,
their previews, grasp maps, torque maps, the warm start, the ADMM and the torques. `KA.CFG["compiled"] = False` runs
the same tick in Python around the same ADMM core, as the reference; the two agree to round-off.

## The factorization cache

The shared step's matrix Q_W N_k + ρI changes with the trunk's heading, because B_d turns with it (I_W = R_z I_body
R_zᵀ). In the trunk's yaw frame, though, B_d is constant, and Q is unchanged by any rotation about z (equal x and y
weights, equal roll and pitch weights; checked by `yaw_invariant`). So in that frame the matrix depends only on the
agents per step n_k, which take a handful of patterns in a gait.

`consensus_admm.yaw_factor` caches (Q_W N_k + ρI)⁻¹ per pattern, built once. Each tick forms only the linear terms, in
O(N) by running sums, and solves the shared step in the yaw frame. `tests/test_paths.py` checks that the cached
inverse, turned to world axes, is the world frame's. Keep-out rows change the matrix every tick, so ticks with rows
build and factor it.

The original built the matrix every tick. The cache solves the same equation, so it changes the results only by
round-off: the original's recorded runs move by at most 2.1·10⁻¹⁰ in speed and tilt. Round-off can still grow where
the closed loop is chaotic: of the 21 obstacle runs, the one with 14 s of the trunk scraping along cylinders ends 3 cm
elsewhere (README, Obstacles).

## The Koopman legs

- **Lift**: φ(q, q̇) = [q, q̇, sin q, cos q, sin(q₂+q₃), cos(q₂+q₃), q̇²] ∈ R¹⁷.
- **Model**: z⁺ = A z + B u per leg, u on top of the bias torque. Fitted by ridge regression (10⁻⁵) on 9,000 ticks
  of randomized, torque-excited swing motion with the trunk pinned 30 cm up [`_fit_operators`]. The fit is seeded, so
  deterministic: a fresh fit equals the operators used, bit for bit.

An analytic alternative, the leg's rigid-body model under the same conditions (the trunk pinned, the torque on top of
the bias torque: M q̈ = u − D q̇ with M the leg's inertia at the home pose, armature included, and D its joint damping,
held exactly over 5 ms), fits the same interface (`experiments/swing_model.py`). The README compares the two.

## The gait and the swing feet

- **Gait clock.** The trot swaps its diagonal pairs every half-period T_c = T/(1 + κ max(0, ‖v − v_cmd‖ − e₀)),
  κ = 2 [`t_adapt`], e₀ = 0.1 m/s [`t_dead`], at least 0.08 s [`T_min`], with v the trunk's measured horizontal
  velocity: when it departs from the command, after a push or while accelerating, the robot steps faster. The deadband
  keeps the clock steady under ordinary tracking error (without it, the Go2 benchmark's 10 ms actuation delay made the
  timing jitter and the robot fall). The phase φ advances by dt/T_c each tick; the horizon's contact schedule and each
  foot's touchdown time are read from φ + kΔ/T_c.
- **Footholds.** From the measured speed, with a capture term: at touchdown, v_x T_c/2 + clip(0.1 (v_x − v_x,cmd),
  ±6 cm) ahead of the foot's home position and v_y,cmd T_c/2 + 0.1 v_y beside it.
- **Swing path.** Horizontally, the foot goes from lift-off to its foothold with progress min(s/0.85, 1) in the swing
  phase s [`land`]: it is over the foothold by s = 0.85, so a foot that meets the ground early still lands on it.
  Vertically, a 6 cm arc with zero vertical speed at lift-off and touchdown [`arc_height`], down to the ground plane
  under the foot: the stance feet's height, seen from the trunk's current attitude [`touchdown="ground"`].
- **Why.** The original controller brought the arc down to the home pose's foot height, about 1.1 cm below the
  ground at the standing height, and its feet progressed linearly to s = 1. They met the ground at about s = 0.8,
  short of their footholds, and joined stance there. The faster the walk, the shorter the step against the
  foothold, until the robot could not brake. Its gait clock was fixed, so after a sideways push it drifted for up to
  a half-period before stepping. `run(touchdown="home", land=1, t_adapt=0)` is the original (README, Limits).

## Steering

`steer_offset` is a reference shaper, not a planner. It takes the heading offset nearest the command, within ±1.2 rad
with a hysteresis pull, along which the trunk's body segment, swept 0.8 m ahead, clears every obstacle by its body
sphere's radius plus 6 cm. The offset moves at most 0.8 rad/s; the heading reference and the yaw-rate feedforward
follow it. The keep-out rows are what keep the trunk out.
