# CableCatch

Four ship-mounted cables learn, through reinforcement learning, to catch a
descending rocket booster. A software-only simulator, inspired by a real net
recovery but not a replica. "CableCatch" is a working name.

**Status:** Phase 1 (physics core) is built. Its speed checks still need to be
run on the M2, and Phase 2 waits for them. There is no learning code yet.

## Setup (macOS 14 or later, Apple Silicon)

```sh
brew install uv          # once
uv sync --locked         # installs Python 3.14 and the pinned dependencies
uv run pytest
```

## Physics

```sh
uv run python -m eval.record     # writes results/replay.html; open it in a browser
uv run python -m eval.reach      # how often the booster is beyond cable reach
```

## Speed checks (the Phase 1 gate)

```sh
uv run python -m eval.bench      # native throughput; saves a reference trajectory
python3 -m http.server 8000      # then open http://localhost:8000/web/bench.html
```

The page needs network access to load Pyodide. It should report PASS twice.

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
