# Phase 1 design: physics core (awaiting approval)

Assumes the three fixes proposed in [log.md](log.md).

## State (first axis is the environment, N)

| Name | Shape | Frame and meaning |
| --- | --- | --- |
| `pos`, `vel` | N×3 | World. Booster centre of mass |
| `quat` | N×4 | Body to world, (w, x, y, z) |
| `omega` | N×3 | Body |
| `fuel` | N | kg |
| `cable_pos`, `cable_vel` | N×4 | Deck. Distance from centre, positive outward |
| `engaged` | N×4 | bool |
| `engine_on`, `outcome`, `t` | N | |

The deck pose is a function of time, not integrated. It stays level and still
until ship motion is added in Phase 2.

## Sign convention

Cables are ordered +x, −x, +y, −y, with outward unit vectors `n_i` in the deck
frame. Cable `i` sits at `cable_pos[i] * n_i`. A positive action accelerates it
outward. Hook `i` points along `n_i` at zero roll.

With `c` the point where the booster axis crosses the cable plane,
`d_i = cable_pos[i] − n_i·c`.

## One physics step (5 ms)

1. Every 10th step, latch a new action.
2. Move the cables: apply acceleration, then speed and travel limits.
3. Autopilot sets thrust and gimbal from the state at `t`.
4. Sum gravity, thrust, drag, hook contact and body contact at `t`.
5. Integrate with a constant-acceleration update (exact in free fall), then
   normalise the quaternion and burn fuel.
6. Detect hook crossings between `t` and `t + dt`.
7. Check end conditions.

## Hook engagement without missed crossings

Take each hook tip's height above the cable plane, in the deck frame, at both
ends of the step. A sign change from above to below is a crossing. Interpolate
to the crossing instant, then test `body radius ≤ d_i ≤ n_i·(tip − c)`. This is
the spec's window, and it handles tilt and roll without a separate formula.

- Pass: engaged. Fail: miss, and the attempt ends.
- An engaged hook is released if the cable moves outboard of its tip.
- A hook that bounces above the plane is tested again when it comes back down.

## Contact forces

- **Hook:** `max(0, k·δ + c·δ̇)` along deck z, applied at the tip, plus sideways
  friction capped at μ times that force.
- **Body:** penalty on `radius − d_i`, pushing the booster away from the cable,
  only while the booster spans the cable plane.

## Values the spec does not give (assumptions)

| Value | Assumed |
| --- | --- |
| Centre of mass above base | 15 m (below the hooks, so it hangs stably) |
| Inertia | Solid cylinder |
| Thrust range, gimbal limit | 200 to 900 kN, ±5° |
| Specific impulse | 300 s |
| Drag coefficient, side area | 1.0, 200 m² |
| Hook friction μ | 0.3 |
| Body contact stiffness | 1 MN/m |
| Descent profile | √(v_f² + 2·0.5·h), with v_f from 1.0 to 2.5 m/s |
| Aim error (standard deviation), small / large | 0.3 m / 1.5 m |
| Roll error, small / large | ±5° / ±20° |

## Build order and checks

Quaternions, rigid body (free fall), thrust (hover), autopilot, cables (limits),
contact (static hang, energy), batching (matches single runs), 3D replay view,
then Pyodide. Also tested: symmetry, same seed, half time step.

## The speed gate

Both targets are for the M2. Timings from the cloud workspace only indicate
whether we are close, so the Phase 1 gate closes when you run the benchmark
script on your Mac.
