"""Batched CableCatch environment with observations, rewards, disturbances, and resets."""

from dataclasses import fields

import numpy as np

from sim import deck as deck_module, quat, scenarios, sensors, wind as wind_module
from sim.config import load_config
from sim.state import BODY_STRIKE, CAUGHT, MISS, NOT_SETTLED, OUTWARD, OVERLOAD, RUNNING, State

OBS_DIM = 35
ACT_DIM = 4

# Slices inside a single 35-value observation frame.
SLICE_REL_POS = slice(0, 3)
SLICE_REL_VEL = slice(3, 6)
SLICE_TILT = slice(6, 8)
SLICE_ROLL = slice(8, 10)
SLICE_OMEGA = slice(10, 13)
SLICE_SHIP = slice(13, 19)
SLICE_CABLE_POS = slice(19, 23)
SLICE_CABLE_VEL = slice(23, 27)
SLICE_PREV_ACTION = slice(27, 31)
SLICE_ENGAGED = slice(31, 35)

FAIL_OUTCOMES = (BODY_STRIKE, MISS, OVERLOAD, NOT_SETTLED)


def condition_kwargs(condition: str) -> dict:
    """Standard evaluation settings for a named condition from docs/spec.md."""
    if condition == "calm":
        return dict(
            preset="calm", large_error=True, ship_motion=False, wind_enabled=False,
            gusts_enabled=False, noise_enabled=True, delay_enabled=True,
            dropout_enabled=False, faults_enabled=False,
        )
    if condition in ("moderate", "rough", "extreme"):
        return dict(
            preset=condition, large_error=True, ship_motion=True, wind_enabled=True,
            gusts_enabled=True, noise_enabled=True, delay_enabled=True,
            dropout_enabled=False, faults_enabled=False,
        )
    if condition == "faults":
        return dict(
            preset="moderate", large_error=True, ship_motion=True, wind_enabled=True,
            gusts_enabled=True, noise_enabled=True, delay_enabled=True,
            dropout_enabled=True, faults_enabled=True,
        )
    raise ValueError(f"unknown condition: {condition!r}")


class CableCatchVecEnv:
    """Vectorized simulation environment for batched stepping and RL rollouts."""

    def __init__(
        self,
        num_envs: int = 1,
        cfg: dict | None = None,
        seed: int | None = None,
        rng: np.random.Generator | None = None,
        preset: str = "calm",
        large_error: bool = False,
        ship_motion: bool = False,
        wind_enabled: bool = False,
        gusts_enabled: bool = True,
        noise_enabled: bool = False,
        delay_enabled: bool = False,
        dropout_enabled: bool = False,
        faults_enabled: bool = False,
        history_len: int = 1,
        shaping_enabled: bool = True,
        auto_reset: bool = True,
    ):
        self.num_envs = num_envs
        self.cfg = cfg if cfg is not None else load_config()
        self.rng = rng if rng is not None else np.random.default_rng(seed)

        self.preset_name = preset
        self.preset = self.cfg["presets"][preset]
        self.large_error = large_error
        self.ship_motion = ship_motion
        self.wind_enabled = wind_enabled
        self.gusts_enabled = gusts_enabled
        self.history_len = max(int(history_len), 1)
        self.shaping_enabled = shaping_enabled
        self.auto_reset = auto_reset

        self.deck = deck_module.make_deck(num_envs, self.rng, self.cfg, self.preset, enabled=ship_motion)
        self.sim = self._make_simulator()
        self.wind = wind_module.WindField(
            num_envs, self.rng, self.cfg, self.preset["mean_wind"],
            enabled=wind_enabled, gusts_enabled=gusts_enabled,
        )
        self.sensors = sensors.SensorModel(
            num_envs, self.rng, self.cfg,
            noise_enabled=noise_enabled, delay_enabled=delay_enabled, dropout_enabled=dropout_enabled,
        )
        self.faults = sensors.FaultModel(num_envs, self.rng, self.cfg, enabled=faults_enabled)

        self.dt_ctrl = 1.0 / self.cfg["time"]["control_rate_hz"]
        self.state: State | None = None
        self.prev_action = np.zeros((num_envs, ACT_DIM))
        self.prev_engaged_count = np.zeros(num_envs, dtype=int)
        self.prev_potential = np.zeros(num_envs)
        self.obs_history = np.zeros((num_envs, self.history_len, OBS_DIM), dtype=np.float32)
        self.ep_peak_load = np.zeros(num_envs)
        self.ep_cable_effort = np.zeros(num_envs)
        self.ep_settle_time = np.full(num_envs, np.nan)
        self.first_contact_t = np.full(num_envs, np.nan)

    def _make_simulator(self):
        from sim.world import Simulator

        return Simulator(self.cfg, deck=self.deck)

    def _true_sensed_19(self, state: State) -> np.ndarray:
        """Compute the 19 noise-free, zero-delay booster and ship channels."""
        b = self.cfg["booster"]
        plane = self.cfg["cables"]["plane_height"]
        pose = self.deck(state.t)
        deck_rot = quat.to_matrix(pose.quat)
        rot = quat.to_matrix(state.quat)

        axis_world = rot[:, :, 2]
        hook_world = state.pos + (b["hook_height"] - b["com_height"]) * axis_world
        rel_pos = np.einsum("nij,ni->nj", deck_rot, hook_world - pose.pos)
        rel_pos[:, 2] -= plane

        hook_vel_world = state.vel + quat.cross(
            np.einsum("nij,nj->ni", rot, state.omega),
            (b["hook_height"] - b["com_height"]) * axis_world,
        )
        frame_vel_world = pose.vel + quat.cross(pose.omega, hook_world - pose.pos)
        rel_vel = np.einsum("nij,ni->nj", deck_rot, hook_vel_world - frame_vel_world)

        axis_deck = np.einsum("nij,ni->nj", deck_rot, axis_world)
        rot_deck = np.einsum("nji,njk->nik", deck_rot, rot)
        roll = np.arctan2(rot_deck[:, 1, 0] - rot_deck[:, 0, 1], rot_deck[:, 0, 0] + rot_deck[:, 1, 1])

        if hasattr(self.deck, "angles_and_rates"):
            pos_d, vel_d, euler_d, euler_rate_d = self.deck.angles_and_rates(state.t)
            ship_6 = np.stack(
                [euler_d[:, 0], euler_d[:, 1], pos_d[:, 2], euler_rate_d[:, 0], euler_rate_d[:, 1], vel_d[:, 2]],
                axis=1,
            )
        else:
            ship_6 = np.zeros((state.num_envs, 6))

        return np.concatenate(
            [
                rel_pos,
                rel_vel,
                axis_deck[:, :2],
                np.stack([np.sin(roll), np.cos(roll)], axis=1),
                state.omega,
                ship_6,
            ],
            axis=1,
        )

    def _assemble_obs(self, state: State, sensed_19: np.ndarray) -> np.ndarray:
        """Combine the 19 sensed channels with the 16 exact cable/action/hook channels."""
        return np.concatenate(
            [
                sensed_19,
                state.cable_pos,
                state.cable_vel,
                self.prev_action,
                state.engaged.astype(np.float64),
            ],
            axis=1,
        ).astype(np.float32)

    def _potential(self, state: State) -> np.ndarray:
        """Potential function Phi(s) in (0, 1] measuring cable centering in the catch window."""
        b = self.cfg["booster"]
        plane = self.cfg["cables"]["plane_height"]
        pose = self.deck(state.t)
        deck_rot = quat.to_matrix(pose.quat)
        rot = quat.to_matrix(state.quat)
        axis_world = rot[:, :, 2]
        base_world = state.pos - b["com_height"] * axis_world
        base = np.einsum("nij,ni->nj", deck_rot, base_world - pose.pos)
        axis = np.einsum("nij,ni->nj", deck_rot, axis_world)
        along = (plane - base[:, 2]) / np.maximum(axis[:, 2], 0.5)
        centre = base[:, :2] + along[:, None] * axis[:, :2]
        middle = 0.5 * (b["radius"] + b["hook_tip_radius"])
        target = middle + centre @ OUTWARD.T
        return np.mean(np.exp(-0.5 * np.abs(state.cable_pos - target)), axis=1)

    def _hook_offset_xy(self, state: State) -> np.ndarray:
        """Distance (m) of hook ring centre from cable plane centre in the deck xy plane."""
        b = self.cfg["booster"]
        pose = self.deck(state.t)
        deck_rot = quat.to_matrix(pose.quat)
        rot = quat.to_matrix(state.quat)
        hook_world = state.pos + (b["hook_height"] - b["com_height"]) * rot[:, :, 2]
        rel = np.einsum("nij,ni->nj", deck_rot, hook_world - pose.pos)
        return np.linalg.norm(rel[:, :2], axis=1)

    def _reset_subset(self, mask: np.ndarray):
        """Reset environments where `mask` is True."""
        count = int(np.sum(mask))
        if count == 0:
            return
        if hasattr(self.deck, "reset"):
            self.deck.reset(mask)
        self.wind.reset(mask)
        self.sensors.reset(mask)
        self.faults.reset(mask)

        fresh = scenarios.sample(self.cfg, self.rng, count, large_error=self.large_error)
        if self.state is None:
            self.state = fresh
        else:
            for f in fields(State):
                arr = getattr(self.state, f.name)
                arr[mask] = getattr(fresh, f.name)

        self.prev_action[mask] = 0.0
        self.prev_engaged_count[mask] = 0
        self.ep_peak_load[mask] = 0.0
        self.ep_cable_effort[mask] = 0.0
        self.ep_settle_time[mask] = np.nan
        self.first_contact_t[mask] = np.nan

        phi = self._potential(self.state)
        self.prev_potential[mask] = phi[mask]

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.deck = deck_module.make_deck(
                self.num_envs, self.rng, self.cfg, self.preset, enabled=self.ship_motion
            )
            self.sim = self._make_simulator()
            self.wind = wind_module.WindField(
                self.num_envs, self.rng, self.cfg, self.preset["mean_wind"],
                enabled=self.wind_enabled, gusts_enabled=self.gusts_enabled,
            )
            self.sensors.rng = self.rng
            self.faults.rng = self.rng

        mask = np.ones(self.num_envs, dtype=bool)
        self._reset_subset(mask)
        sensed = self.sensors.observe(self._true_sensed_19(self.state))
        frame = self._assemble_obs(self.state, sensed)
        self.obs_history[:] = frame[:, None, :]
        return self.obs_history.reshape(self.num_envs, -1).copy(), {"state": self.state}

    def step(self, action: np.ndarray):
        """Advance all environments by one control step (50 ms at 20 Hz)."""
        action = np.asarray(action, dtype=np.float64)
        if action.ndim == 1:
            action = action[None, :]
        raw_action = np.clip(action, -1.0, 1.0)
        eff_action, speed_scale = self.faults.apply(raw_action)
        wind_vec = self.wind.step(self.dt_ctrl)

        sim_info = self.sim.control_step(
            self.state, eff_action, wind=wind_vec, cable_speed_scale=speed_scale
        )

        e = self.cfg["env"]
        outcome = self.state.outcome
        terminated = outcome != RUNNING
        truncated = (outcome == RUNNING) & (self.state.t >= e["episode_time_limit"])
        done = terminated | truncated

        # Track episode metrics.
        engaged_count = self.state.engaged.sum(axis=1)
        newly_engaged = np.isnan(self.first_contact_t) & (engaged_count > 0)
        self.first_contact_t = np.where(newly_engaged, self.state.t, self.first_contact_t)
        self.ep_peak_load = np.maximum(self.ep_peak_load, sim_info["peak_load"].max(axis=1))
        self.ep_cable_effort += np.mean(np.abs(raw_action), axis=1) * self.dt_ctrl
        settled_now = (outcome == CAUGHT) & np.isnan(self.ep_settle_time)
        self.ep_settle_time = np.where(
            settled_now,
            np.maximum(self.state.t - np.where(np.isnan(self.first_contact_t), self.state.t, self.first_contact_t), 0.0),
            self.ep_settle_time,
        )

        # Reward terms (Part 4 of docs/spec.md).
        phi_next = np.where(terminated, 0.0, self._potential(self.state))
        if self.shaping_enabled:
            r_shaping = e["shaping_weight"] * (e["gamma"] * phi_next - self.prev_potential)
        else:
            r_shaping = np.zeros(self.num_envs)
        self.prev_potential = phi_next

        r_hook = e["hook_weight"] * (engaged_count - self.prev_engaged_count)
        self.prev_engaged_count = engaged_count

        r_end = np.zeros(self.num_envs)
        r_end[outcome == CAUGHT] = e["catch_reward"]
        fail = np.isin(outcome, FAIL_OUTCOMES)
        r_end[fail] = e["fail_penalty"]

        load_frac = sim_info["peak_load"] / self.cfg["contact"]["hook_load_limit"]
        thresh = e["overload_threshold"]
        excess = np.maximum(load_frac - thresh, 0.0) / (1.0 - thresh)
        r_overload = -e["overload_weight"] * np.sum(excess, axis=1)
        r_action = -e["action_smooth_weight"] * np.sum((raw_action - self.prev_action) ** 2, axis=1)

        reward = (r_shaping + r_hook + r_end + r_overload + r_action).astype(np.float32)

        final_outcome = outcome.copy()
        final_offset = self._hook_offset_xy(self.state)
        final_peak_load = self.ep_peak_load.copy()
        final_settle_time = self.ep_settle_time.copy()
        final_cable_effort = self.ep_cable_effort.copy()
        final_t = self.state.t.copy()

        self.prev_action = raw_action.copy()

        info = {
            "reward_terms": {
                "shaping": r_shaping,
                "hook_event": r_hook,
                "end": r_end,
                "overload": r_overload,
                "action_smooth": r_action,
            },
            "outcome": final_outcome,
            "peak_load": final_peak_load,
            "final_offset": final_offset,
            "settle_time": final_settle_time,
            "cable_effort": final_cable_effort,
            "episode_time": final_t,
            "state": self.state,
        }

        sensed = self.sensors.observe(self._true_sensed_19(self.state))
        frame = self._assemble_obs(self.state, sensed)
        if self.history_len > 1:
            self.obs_history[:, :-1, :] = self.obs_history[:, 1:, :]
        self.obs_history[:, -1, :] = frame

        if self.auto_reset and done.any():
            info["final_observation"] = self.obs_history.reshape(self.num_envs, -1).copy()
            self._reset_subset(done)
            reset_sensed = self.sensors.observe(self._true_sensed_19(self.state), mask=done)
            reset_frame = self._assemble_obs(self.state, reset_sensed)
            self.obs_history[done] = reset_frame[done, None, :]

        return (
            self.obs_history.reshape(self.num_envs, -1).copy(),
            reward,
            terminated,
            truncated,
            info,
        )
