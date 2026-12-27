"""Scripted booster guidance. It steers to a fixed world point and ignores
ship motion."""

import numpy as np


def _cap_norm(vec, limit):
    """Scale rows of `vec` whose Euclidean norm exceeds `limit` down to `limit`."""
    size = np.sqrt(np.sum(vec * vec, axis=1))
    return vec * np.minimum(1.0, limit / np.maximum(size, 1e-9))[:, None]


def command(state, mass, inertia, rot, cfg):
    """Return (thrust (N,), gimbal (N, 2)) from the current state."""
    a = cfg["autopilot"]
    b = cfg["booster"]
    g = cfg["world"]["gravity"]
    plane = cfg["cables"]["plane_height"]

    axis = rot[:, :, 2]
    hook_above_com = b["hook_height"] - b["com_height"]
    hook_centre = state.pos + hook_above_com * axis

    # Vertical: follow v(h) = sqrt(v_final^2 + 2 * decel * h).
    height = np.maximum(hook_centre[:, 2] - plane, 0.0)
    target = np.sqrt(state.final_speed**2 + 2.0 * a["decel"] * height)
    feedforward = np.where(height > 0.0, a["decel"], 0.0)
    accel_z = feedforward + a["vertical_gain"] * (-target - state.vel[:, 2])

    # Wind compensation: cancel drag torque with gimbal trim, lean into the
    # combined drag and trim force, shift the steered point downwind so hooks
    # stay near aim, and straighten up before touchdown to share hook loads.
    drag_lever = 0.5 * b["length"] - b["com_height"]
    drag_body = np.einsum("nij,ni->nj", rot, state.drag_est)
    drag_torque_est = np.stack(
        [-drag_lever * drag_body[:, 1], drag_lever * drag_body[:, 0], np.zeros(state.num_envs)],
        axis=1,
    )
    trim_world = np.einsum("nij,nj->ni", rot[:, :, :2], (drag_lever / b["com_height"]) * drag_body[:, :2])
    wind_force_xy = state.drag_est[:, :2] + trim_world[:, :2]

    span = a["straighten_start_height"] - a["straighten_end_height"]
    keep = a["straighten_keep_fraction"]
    straighten = keep + (1.0 - keep) * np.clip((height - a["straighten_end_height"]) / span, 0.0, 1.0)
    lean_wind = -wind_force_xy / (mass[:, None] * g)

    # Sideways: PD on position, turned into a small tilt. The point steered is
    # the centre of percussion, where the gimbal's side force and the rotation it
    # causes cancel. Steering the centre of mass or the hooks directly makes the
    # loop non-minimum-phase and it oscillates.
    lever = inertia[:, 0] / (mass * b["com_height"])
    aim = state.aim - (hook_above_com - lever)[:, None] * (keep * lean_wind)
    point = state.pos[:, :2] + lever[:, None] * axis[:, :2]
    omega_world = np.einsum("nij,nj->ni", rot, state.omega)
    axis_rate = np.stack(
        [
            omega_world[:, 1] * axis[:, 2] - omega_world[:, 2] * axis[:, 1],
            omega_world[:, 2] * axis[:, 0] - omega_world[:, 0] * axis[:, 2],
        ],
        axis=1,
    )
    point_vel = state.vel[:, :2] + lever[:, None] * axis_rate
    wp, zp = a["position_frequency"], a["position_damping"]
    accel_xy = -wp * wp * (point - aim) - 2 * zp * wp * point_vel
    lean_pd = _cap_norm(accel_xy / g, np.sin(np.radians(a["steering_tilt_limit_deg"])))
    lean = _cap_norm(straighten[:, None] * (lean_pd + lean_wind), np.sin(np.radians(a["tilt_limit_deg"])))
    want = np.stack([lean[:, 0], lean[:, 1], np.sqrt(1.0 - np.sum(lean * lean, axis=1))], axis=1)

    # Attitude: rotate the body axis towards the wanted direction.
    error_world = np.stack(
        [
            axis[:, 1] * want[:, 2] - axis[:, 2] * want[:, 1],
            axis[:, 2] * want[:, 0] - axis[:, 0] * want[:, 2],
            axis[:, 0] * want[:, 1] - axis[:, 1] * want[:, 0],
        ],
        axis=1,
    )
    error = np.einsum("nij,ni->nj", rot, error_world)
    wa, za = a["attitude_frequency"], a["attitude_damping"]
    torque = inertia * (wa * wa * error - 2 * za * wa * state.omega) - drag_torque_est

    thrust = mass * (g + accel_z) / np.maximum(axis[:, 2], 0.9)
    thrust = np.clip(thrust, b["thrust_min"], b["thrust_max"])

    g_max = np.sin(np.radians(b["gimbal_limit_deg"]))
    gimbal = np.stack([-torque[:, 1], torque[:, 0]], axis=1) / (b["com_height"] * thrust)[:, None]
    return thrust, np.clip(gimbal, -g_max, g_max)
