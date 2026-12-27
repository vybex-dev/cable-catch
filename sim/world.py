"""One physics step, batched across environments.

Order: cables, autopilot, forces at the half step, integrate (drift-kick-drift,
exact for constant acceleration), hook crossings, end conditions.
"""

import numpy as np

from sim import autopilot, booster, cables, contact, deck as deck_module, quat
from sim.state import BODY_STRIKE, CAUGHT, MISS, NOT_SETTLED, OVERLOAD, RUNNING, State


class Simulator:
    def __init__(self, cfg: dict, deck=deck_module.still):
        self.cfg = cfg
        self.deck = deck
        self.dt = 1.0 / cfg["time"]["physics_rate_hz"]
        self.substeps = cfg["time"]["physics_rate_hz"] // cfg["time"]["control_rate_hz"]
        self.offsets = contact.hook_offsets_body(cfg)

    def hook_tips_deck(self, pos, rotation, pose):
        tips = pos[:, None, :] + np.einsum("nij,kj->nki", rotation, self.offsets)
        return contact.to_deck(tips, pose, quat.to_matrix(pose.quat))

    def control_step(self, state: State, action, wind=None, cable_speed_scale=1.0) -> dict:
        """Hold one action for a control period. Info covers the whole period."""
        peak_load = np.zeros((state.num_envs, 4))
        for _ in range(self.substeps):
            info = self.step(state, action, wind=wind, cable_speed_scale=cable_speed_scale)
            peak_load = np.maximum(peak_load, info["hook_load"])
        info["peak_load"] = peak_load
        return info

    def step(self, state: State, action, wind=None, command=None, cable_speed_scale=1.0) -> dict:
        """Advance `state` in place by one physics step.

        command, if given, is (thrust, gimbal) and replaces the autopilot.
        Environments with a finished outcome are left unchanged.
        """
        cfg, dt = self.cfg, self.dt
        b = cfg["booster"]
        g = cfg["world"]["gravity"]
        n = state.num_envs
        alive = state.outcome == RUNNING
        was_free = ~state.engaged.any(axis=1)
        wind = np.zeros((n, 3)) if wind is None else wind

        total_speed_scale = state.cable_speed_scale[:, None] * cable_speed_scale
        cable_pos, cable_vel = cables.step(
            state.cable_pos, state.cable_vel, action, dt, cfg,
            speed_scale=total_speed_scale, accel_scale=state.cable_accel_scale[:, None],
        )

        rot = quat.to_matrix(state.quat)
        pose0 = self.deck(state.t)
        tips0 = self.hook_tips_deck(state.pos, rot, pose0)

        # Engine cut-off, measured to the moving cable plane.
        lowest = tips0[:, :, 2].min(axis=1) - cfg["cables"]["plane_height"]
        engine_on = state.engine_on & (lowest > b["engine_cutoff_height"]) & (state.fuel > 0.0)

        mass = state.mass_scale * b["dry_mass"] + state.fuel
        moments = booster.inertia(mass, b["radius"], b["length"])
        if command is None:
            command = autopilot.command(state, mass, moments, rot, cfg)
        thrust = np.where(engine_on, command[0], 0.0)

        # Drift to the half step, evaluate forces there, kick, drift again.
        half = 0.5 * dt
        pos_half = state.pos + state.vel * half
        quat_half = quat.integrate(state.quat, state.omega, half)
        rot_half = quat.to_matrix(quat_half)
        pose = self.deck(state.t + half)
        deck_rot = quat.to_matrix(pose.quat)
        cable_half = 0.5 * (state.cable_pos + cable_pos)
        cable_vel_half = 0.5 * (state.cable_vel + cable_vel)
        omega_world = np.einsum("nij,nj->ni", rot_half, state.omega)

        hook_force, hook_arm, load, _ = contact.hook_forces(
            pos_half, state.vel, omega_world, rot_half, self.offsets,
            cable_half, cable_vel_half, state.engaged, pose, deck_rot, cfg,
            stiffness_scale=state.stiffness_scale[:, None],
            damping_scale=state.damping_scale[:, None],
        )
        body_force, body_arm, penetration = contact.body_contact(
            pos_half, rot_half, cable_half, pose, deck_rot, cfg
        )
        thrust_force, thrust_torque = booster.thrust_wrench(thrust, command[1], rot_half, b["com_height"])
        drag_force, drag_torque = booster.drag_wrench(
            state.vel, wind, rot_half, cfg, drag_scale=state.drag_scale
        )

        force = thrust_force + drag_force + hook_force.sum(axis=1) + body_force.sum(axis=1)
        force[:, 2] -= mass * g
        contact_torque = quat.cross(hook_arm, hook_force).sum(axis=1) + quat.cross(body_arm, body_force).sum(axis=1)
        torque = thrust_torque + drag_torque + np.einsum("nij,ni->nj", rot_half, contact_torque)

        vel = state.vel + force / mass[:, None] * dt
        gyro = quat.cross(state.omega, moments * state.omega)
        omega = state.omega + (torque - gyro) / moments * dt
        pos = pos_half + vel * half
        rotation = quat.integrate(quat_half, omega, half)
        fuel = np.maximum(state.fuel - thrust / (b["specific_impulse"] * g) * dt, 0.0)
        t = state.t + dt

        # Catch rule.
        rot1 = quat.to_matrix(rotation)
        pose1 = self.deck(t)
        tips1 = self.hook_tips_deck(pos, rot1, pose1)
        crossed, landed = contact.crossings(tips0, tips1, state.cable_pos, cable_pos, cfg)
        # A cable that has moved outboard of an engaged hook lets go of it.
        outside = cable_pos > contact.outward_component(tips1)
        below = tips1[:, :, 2] < cfg["cables"]["plane_height"]
        slipped = (state.engaged | landed) & outside
        missed = (crossed & ~landed) | (slipped & below)
        engaged = (state.engaged | landed) & ~outside
        new_contact = (landed & ~state.engaged).any(axis=1)
        # Sink rate of each landing hook relative to the plane it crossed.
        landing_speed = np.where(landed, (tips0[:, :, 2] - tips1[:, :, 2]) / dt, np.nan)

        # Settling. Speed is how fast the hooks move relative to the frame. The
        # rotation rate limit stops a booster swinging below still hooks counting.
        c = cfg["catch"]
        arm = (b["hook_height"] - b["com_height"]) * rot1[:, :, 2]
        centre = pos + arm
        hook_vel = vel + quat.cross(np.einsum("nij,nj->ni", rot1, omega), arm)
        frame_vel = pose1.vel + quat.cross(pose1.omega, centre - pose1.pos)
        speed = np.sqrt(np.sum((hook_vel - frame_vel) ** 2, axis=1))
        upright = rot1[:, 2, 2] >= np.cos(np.radians(c["settle_tilt_deg"]))
        steady = np.sqrt(np.sum(omega * omega, axis=1)) < np.radians(c["settle_rate_deg_s"])
        all_on = engaged.all(axis=1)
        calm = all_on & (speed < c["settle_speed"]) & upright & steady
        settled_for = np.where(calm, state.settled_for + dt, 0.0)
        settle_clock = np.where(new_contact, 0.0, state.settle_clock + dt)

        # Causal disturbance observer: infer aerodynamic drag from velocity change
        # minus thrust and gravity while clear of cable contact.
        free = was_free & ~engaged.any(axis=1) & (penetration <= 0.0).all(axis=1)
        tau = cfg["autopilot"]["wind_filter_time"]
        alpha = 1.0 - np.exp(-dt / tau) if tau > 0.0 else 1.0
        accel_meas = (vel - state.vel) / dt
        accel_meas[:, 2] += g
        drag_meas = mass[:, None] * accel_meas - thrust_force
        drag_est = np.where(free[:, None], (1.0 - alpha) * state.drag_est + alpha * drag_meas, state.drag_est)

        # End conditions. Later lines take priority.
        outcome = np.full(n, RUNNING)
        waiting = engaged.any(axis=1) & (settle_clock > c["settle_timeout"])
        outcome[waiting] = NOT_SETTLED
        outcome[settled_for >= c["settle_dwell"]] = CAUGHT
        outcome[(load > cfg["contact"]["hook_load_limit"]).any(axis=1)] = OVERLOAD
        outcome[missed.any(axis=1)] = MISS
        outcome[(penetration > cfg["contact"]["body_penetration_limit"]).any(axis=1)] = BODY_STRIKE

        updates = {
            "pos": pos, "vel": vel, "quat": rotation, "omega": omega, "fuel": fuel,
            "cable_pos": cable_pos, "cable_vel": cable_vel, "engaged": engaged,
            "engine_on": engine_on, "outcome": outcome, "t": t,
            "settle_clock": settle_clock, "settled_for": settled_for,
            "drag_est": drag_est,
        }
        for name, new in updates.items():
            old = getattr(state, name)
            mask = alive.reshape((n,) + (1,) * (old.ndim - 1))
            setattr(state, name, np.where(mask, new, old))

        return {
            "hook_load": np.where(alive[:, None], load, 0.0),
            "penetration": penetration,
            "thrust": thrust,
            "landed": landed & alive[:, None],
            "landing_speed": np.where(alive[:, None], landing_speed, np.nan),
        }
