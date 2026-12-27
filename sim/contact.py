"""Hook geometry, the catch rule, and hook and body contact forces.

Positions named *_deck are in the deck frame, where the cable plane is
z = plane_height.
"""

import numpy as np

from sim import quat
from sim.state import OUTWARD


def hook_offsets_body(cfg) -> np.ndarray:
    """(4, 3) hook tips from the centre of mass, body frame."""
    b = cfg["booster"]
    out = np.empty((4, 3))
    out[:, :2] = OUTWARD * b["hook_tip_radius"]
    out[:, 2] = b["hook_height"] - b["com_height"]
    return out


def to_deck(points_world, deck, deck_rot):
    """(N, K, 3) world points into the deck frame."""
    return np.einsum("nij,nki->nkj", deck_rot, points_world - deck.pos[:, None, :])


def outward_component(points_deck):
    """(N, 4): for hook i, its deck-frame position along cable i's outward axis."""
    return np.sum(points_deck[:, :, :2] * OUTWARD, axis=2)


def hook_forces(
    pos, vel, omega_world, rot, offsets, cable_pos, cable_vel, engaged, deck, deck_rot, cfg,
    stiffness_scale=1.0, damping_scale=1.0,
):
    """Forces on the four hooks.

    Returns (force_world (N, 4, 3), arm_world (N, 4, 3), load (N, 4), depth (N, 4)).
    load is the vertical spring-damper force along deck z.
    """
    c = cfg["contact"]
    plane = cfg["cables"]["plane_height"]
    arm = np.einsum("nij,kj->nki", rot, offsets)
    tip = pos[:, None, :] + arm
    tip_deck = to_deck(tip, deck, deck_rot)

    # Velocity of the hook relative to the point of the cable under it.
    tip_vel = vel[:, None, :] + quat.cross(omega_world[:, None, :], arm)
    frame_vel = deck.vel[:, None, :] + quat.cross(deck.omega[:, None, :], tip - deck.pos[:, None, :])
    rel = np.einsum("nij,nki->nkj", deck_rot, tip_vel - frame_vel)
    rel[:, :, :2] -= cable_vel[:, :, None] * OUTWARD

    depth = plane - tip_deck[:, :, 2]
    stiff = c["vertical_stiffness"] * stiffness_scale
    damp = c["damping"] * damping_scale
    spring = stiff * depth - damp * rel[:, :, 2]
    load = np.where(engaged & (depth > 0.0), np.maximum(spring, 0.0), 0.0)

    slip = np.sqrt(np.sum(rel[:, :, :2] ** 2, axis=2) + c["friction_smoothing_speed"] ** 2)
    force_deck = np.empty_like(rel)
    force_deck[:, :, :2] = -(c["friction_coefficient"] * load / slip)[:, :, None] * rel[:, :, :2]
    force_deck[:, :, 2] = load
    force_world = np.einsum("nij,nkj->nki", deck_rot, force_deck)
    return force_world, arm, load, depth


def body_contact(pos, rot, cable_pos, deck, deck_rot, cfg):
    """Penalty forces where a cable presses into the booster body.

    Returns (force_world (N, 4, 3), arm_world (N, 4, 3), penetration (N, 4)).
    """
    b = cfg["booster"]
    plane = cfg["cables"]["plane_height"]
    axis_world = rot[:, :, 2]
    base_world = pos - b["com_height"] * axis_world
    base = np.einsum("nij,ni->nj", deck_rot, base_world - deck.pos)
    axis = np.einsum("nij,ni->nj", deck_rot, axis_world)

    along = (plane - base[:, 2]) / np.maximum(axis[:, 2], 0.5)
    spans = (along >= 0.0) & (along <= b["length"])
    centre = base[:, :2] + along[:, None] * axis[:, :2]

    # d: sideways distance from the booster axis to each cable, towards its side.
    d = cable_pos - centre @ OUTWARD.T
    penetration = np.where(spans[:, None], np.maximum(b["radius"] - d, 0.0), 0.0)

    force_deck = np.zeros(cable_pos.shape + (3,))
    force_deck[:, :, :2] = -(cfg["contact"]["body_stiffness"] * penetration)[:, :, None] * OUTWARD
    force_world = np.einsum("nij,nkj->nki", deck_rot, force_deck)
    arm = (base_world + along[:, None] * axis_world - pos)[:, None, :]
    return force_world, np.broadcast_to(arm, force_world.shape), penetration


def crossings(tip0, tip1, cable0, cable1, cfg):
    """Find hooks that crossed the cable plane downwards during one step.

    tip0 and tip1 are (N, 4, 3) deck-frame tips at the start and end of the
    step. Returns (crossed, landed): landed means the cable was inboard of the
    tip at the crossing instant, so the hook catches it.
    """
    plane = cfg["cables"]["plane_height"]
    h0 = tip0[:, :, 2] - plane
    h1 = tip1[:, :, 2] - plane
    crossed = (h0 > 0.0) & (h1 <= 0.0)
    tau = np.where(crossed, h0 / np.where(crossed, h0 - h1, 1.0), 0.0)
    tip = tip0 + tau[:, :, None] * (tip1 - tip0)
    cable = cable0 + tau * (cable1 - cable0)
    landed = crossed & (cable <= outward_component(tip))
    return crossed, landed
