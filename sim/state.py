"""Simulation state. The first axis of every array is the environment."""

from dataclasses import dataclass, fields

import numpy as np

# Outcomes. Anything other than RUNNING freezes that environment.
RUNNING = 0
CAUGHT = 1
BODY_STRIKE = 2
MISS = 3
OVERLOAD = 4
NOT_SETTLED = 5
OUTCOME_NAMES = ("running", "caught", "body strike", "miss", "overload", "not settled")

# Cable and hook order: +x, -x, +y, -y, as outward unit vectors in the deck frame.
OUTWARD = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])


@dataclass
class State:
    pos: np.ndarray            # (N, 3) world, booster centre of mass
    vel: np.ndarray            # (N, 3) world
    quat: np.ndarray           # (N, 4) body to world
    omega: np.ndarray          # (N, 3) body
    fuel: np.ndarray           # (N,) kg
    cable_pos: np.ndarray      # (N, 4) deck, distance from centre, positive outward
    cable_vel: np.ndarray      # (N, 4) deck
    engaged: np.ndarray        # (N, 4) bool
    engine_on: np.ndarray      # (N,) bool
    outcome: np.ndarray        # (N,) int
    t: np.ndarray              # (N,) s
    settle_clock: np.ndarray   # (N,) s since the last new hook contact
    settled_for: np.ndarray    # (N,) s the settle limits have held
    drag_est: np.ndarray       # (N, 3) world, estimated aerodynamic drag force (N)
    # Set at reset, then constant.
    aim: np.ndarray            # (N, 2) world x, y the autopilot steers to
    final_speed: np.ndarray    # (N,) m/s planned at the cable plane
    mass_scale: np.ndarray     # (N,) multiplier on booster dry mass and initial fuel
    drag_scale: np.ndarray     # (N,) multiplier on aerodynamic drag
    stiffness_scale: np.ndarray     # (N,) multiplier on hook contact stiffness
    damping_scale: np.ndarray       # (N,) multiplier on hook contact damping
    cable_speed_scale: np.ndarray   # (N,) multiplier on cable max speed
    cable_accel_scale: np.ndarray   # (N,) multiplier on cable max accel

    @property
    def num_envs(self) -> int:
        return self.pos.shape[0]

    def copy(self) -> "State":
        return State(**{f.name: getattr(self, f.name).copy() for f in fields(self)})

    def select(self, index) -> "State":
        """A new State holding only the chosen environments."""
        index = np.atleast_1d(index)
        return State(**{f.name: getattr(self, f.name)[index].copy() for f in fields(self)})
