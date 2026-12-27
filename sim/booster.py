"""Booster rigid body: mass properties, thrust, drag and integration."""

import numpy as np

from sim import quat


def inertia(mass: np.ndarray, radius: float, length: float) -> np.ndarray:
    """Principal moments (N, 3) about the centre of mass, as a solid cylinder."""
    transverse = mass * (3.0 * radius**2 + length**2) / 12.0
    out = np.empty(mass.shape + (3,))
    out[..., 0] = transverse
    out[..., 1] = transverse
    out[..., 2] = 0.5 * mass * radius**2
    return out


def thrust_wrench(thrust, gimbal, rot, com_height):
    """World force and body torque from a gimballed engine at the base.

    gimbal is (N, 2): the sideways components of the thrust direction in the
    body frame.
    """
    gx, gy = gimbal[:, 0], gimbal[:, 1]
    gz = np.sqrt(1.0 - gx * gx - gy * gy)
    force_body = thrust[:, None] * np.stack([gx, gy, gz], axis=1)
    torque_body = np.zeros_like(force_body)
    torque_body[:, 0] = com_height * force_body[:, 1]
    torque_body[:, 1] = -com_height * force_body[:, 0]
    force_world = np.einsum("nij,nj->ni", rot, force_body)
    return force_world, torque_body


def drag_wrench(vel, wind, rot, cfg, drag_scale=1.0):
    """World force and body torque from air drag, applied at mid-length."""
    b = cfg["booster"]
    rel_body = np.einsum("nij,ni->nj", rot, wind - vel)
    half_rho_cd = 0.5 * cfg["world"]["air_density"] * b["drag_coefficient"] * drag_scale
    if np.ndim(half_rho_cd) > 0:
        half_rho_cd = half_rho_cd[:, None]
        side_coeff = half_rho_cd
        end_coeff = half_rho_cd[:, 0]
    else:
        side_coeff = half_rho_cd
        end_coeff = half_rho_cd
    force_body = np.empty_like(rel_body)
    side_speed = np.sqrt(rel_body[:, 0] ** 2 + rel_body[:, 1] ** 2)
    force_body[:, :2] = side_coeff * b["side_area"] * side_speed[:, None] * rel_body[:, :2]
    force_body[:, 2] = end_coeff * b["end_area"] * np.abs(rel_body[:, 2]) * rel_body[:, 2]
    lever = np.array([0.0, 0.0, 0.5 * b["length"] - b["com_height"]])
    torque_body = quat.cross(np.broadcast_to(lever, force_body.shape), force_body)
    return np.einsum("nij,nj->ni", rot, force_body), torque_body
