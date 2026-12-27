# CableCatch

Four ship-mounted cables learn, through reinforcement learning, to catch a
descending rocket booster. A software-only simulator, inspired by a real net
recovery but not a replica. "CableCatch" is a working name.

**Status:** Phase 0 (setup). There is no physics or learning code yet.

## Setup (macOS 14 or later, Apple Silicon)

```sh
brew install uv          # once
uv sync --locked         # installs Python 3.14 and the pinned dependencies
uv run pytest
```

## Layout

| Folder | Contents |
| --- | --- |
| `sim/` | Booster, cables, contact, ship, wind, sensors, scenarios |
| `env/` | Observations, actions, rewards, resets |
| `baselines/` | Static, predictive and oracle controllers |
| `ppo/` | Networks, rollout buffer, update step |
| `train/`, `eval/` | Configs and runnable scripts |
| `web/` | Scene, UI, worker, graphs |
| `configs/` | Physics parameters |
| `tests/`, `docs/` | Tests, [spec](docs/spec.md) and [project log](docs/log.md) |
