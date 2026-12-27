"""Oracle controller with noise-free, zero-delay true state and deck lookahead."""

import numpy as np

from sim import quat
from sim.state import OUTWARD


class OracleController:
    """Perfect-information reference ceiling using true booster and future ship states."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        b = cfg["booster"]
        self.middle = 0.5 * (b["radius"] + b["hook_tip_radius"])
        self.hook_above_com = b["hook_height"] - b["com_height"]

    def act(self, env) -> np.ndarray:
        """Compute cable acceleration commands from `env.state` and `env.deck`."""
        state = env.state
        b = self.cfg["booster"]
        c = self.cfg["cables"]
        plane = c["plane_height"]

        rot = quat.to_matrix(state.quat)
        axis_world = rot[:, :, 2]
        hook_now = state.pos + self.hook_above_com * axis_world
        pose_now = env.deck(state.t)
        deck_rot_now = quat.to_matrix(pose_now.quat)
        hook_deck_now = np.einsum("nij,ni->nj", deck_rot_now, hook_now - pose_now.pos)
        z_now = hook_deck_now[:, 2] - plane

        omega_world = np.einsum("nij,nj->ni", rot, state.omega)
        hook_vel_world = state.vel + quat.cross(omega_world, self.hook_above_com * axis_world)
        frame_vel_now = pose_now.vel + quat.cross(pose_now.omega, hook_now - pose_now.pos)
        rel_vel = np.einsum("nij,ni->nj", deck_rot_now, hook_vel_world - frame_vel_now)

        # Predict short horizon ahead (accounts for cable acceleration lag).
        vz = -rel_vel[:, 2]
        t_lead = np.clip(z_now / np.maximum(vz, 0.5), 0.0, 0.20)
        pose_fut = env.deck(state.t + t_lead)
        deck_rot_fut = quat.to_matrix(pose_fut.quat)

        # Booster CoM and axis at t + t_lead (linear + attitude propagation).
        pos_fut = state.pos + state.vel * t_lead[:, None]
        axis_rate = quat.cross(omega_world, axis_world)
        axis_fut = axis_world + axis_rate * t_lead[:, None]
        axis_fut = axis_fut / np.maximum(np.linalg.norm(axis_fut, axis=1, keepdims=True), 1e-9)

        base_world = pos_fut - b["com_height"] * axis_fut
        base_deck = np.einsum("nij,ni->nj", deck_rot_fut, base_world - pose_fut.pos)
        axis_deck = np.einsum("nij,ni->nj", deck_rot_fut, axis_fut)
        along = (plane - base_deck[:, 2]) / np.maximum(axis_deck[:, 2], 0.5)
        along = np.clip(along, 0.0, b["length"])
        centre_xy = base_deck[:, :2] + along[:, None] * axis_deck[:, :2]

        # Relative velocity of the crossing point in the deck frame.
        cross_world = base_world + along[:, None] * axis_fut
        cross_vel_world = state.vel + quat.cross(omega_world, cross_world - state.pos)
        frame_vel_cross = pose_now.vel + quat.cross(pose_now.omega, cross_world - pose_now.pos)
        cross_vel_deck = np.einsum("nij,ni->nj", deck_rot_now, cross_vel_world - frame_vel_cross)

        # Stay clear while descending high; close smoothly to window middle by 5 m above plane.
        gap = self.middle + np.clip((z_now - 5.0) * 0.28, 0.0, 3.0)
        target = gap[:, None] + centre_xy @ OUTWARD.T
        target_vel = cross_vel_deck[:, :2] @ OUTWARD.T

        # Hold engaged hooks still so cables never slide out from under them.
        target = np.where(state.engaged, state.cable_pos, target)
        target_vel = np.where(state.engaged, 0.0, target_vel)
        return np.clip(5.0 * (target - state.cable_pos) + 3.2 * (target_vel - state.cable_vel), -1.0, 1.0)
