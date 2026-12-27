# CableCatch: PRD, TRD and Build Specs

Draft v0.3 · 27 December 2026 · “CableCatch” is a working name

## Changes from v0.1

Every value or rule changed or added since v0.1. Measurements are in [log.md](log.md).

| Item | v0.1 | Now | Reason |
| --- | --- | --- | --- |
| Cable plane height above deck (v0.2) | 30 m | 45 m | Hooks are 38 m above the base, so at rest (0.49 m sag) the base would have been 8.5 m below the deck. Now about 6.5 m clear |
| Engine cut-off above the moving cable plane (v0.2) | 0.5 m | 0.1 m | Free fall from 0.5 m made contact at least 3.1 m/s, above the 1.5 to 3 m/s range |
| Planned speed at the cable plane (v0.2) | not given | 1.0 to 2.5 m/s | Gives about 1.7 to 2.9 m/s at hook contact |
| Hook load above 300 kN (v0.2) | no consequence | attempt fails, reward −10 | The limit had no effect |
| Minimum cable travel | 1 m, each on its own side | −4 m (4 m past the centre) | With 1 m, 17 to 25% of attempts had the booster out of reach: about 19% from aim error even in calm, and the 45 m plane makes ship roll shift the cables further |
| Gap between opposite cables | not given | at least 2 m | Needed once cables can cross the centre, so parallel cables do not pass through each other |
| Settle speed, measured at | not said (code used the centre of mass) | the hooks | The centre of mass is 23 m below the hooks. Comparing it with the deck's velocity at the hooks failed boosters whose hooks were still |
| Settle rotation rate | none | below 2°/s | So that a swinging booster does not count. It is checked at each instant, so it does not yet fully do this (see log) |
| Attempt not settled within 5 s | reward not given | ends the episode, reward −10 | The reward table had no entry for it |
| Episode time limit | not given | 30 s, truncation | Needed for the environment |
| Large aim error | not given | standard deviation 1.5 m in x and in y; roll error uniform ±20° | Needed to define the scenarios |
| Evaluation conditions | not given | each preset with large aim error, sensor noise and 0 to 300 ms delay; faults tested separately | Needed to define "calm", "moderate" and so on |
| What sensor delay and noise apply to | not given | booster and ship readings, not cable positions or hook flags | Needed for the observation |

Still open: the autopilot cannot hold station in the extreme preset's 20 m/s wind.
The preset is unchanged while wind compensation is decided.

## How to read this

This doc defines a software-only simulator in which four ship-mounted cables learn to catch a descending rocket booster. It is inspired by the Long March 10B net recovery, and is not a replica of it.

| Part | Answers |
| --- | --- |
| 1. Product requirements (PRD) | What are we building, and for whom? |
| 2. Technical requirements (TRD) | How is the software put together? |
| 3. Simulation spec | What are the physics rules? |
| 4. Learning spec | What does the AI see, do and get rewarded for? |
| 5. Test and evaluation plan | How do we know it works? |
| 6. Roadmap and risks | In what order, and what could go wrong? |

All numbers for the booster, cables and ship are **design assumptions**. They are starting values to be tuned, not published specs.

## Part 1: Product requirements

### Problem and idea

A booster descends onto a moving ship. Four cables must close around it, below its hooks, fast enough to catch it despite waves, wind, sensor delay and motor faults. A reinforcement learning (RL) agent learns to move the cables.

### Goals

1. A portfolio project that shows sound physics, RL engineering and honest evaluation.
2. A browser demo that anyone can open from a link.
3. A measured answer to: when does a learned controller beat a hand-written one?

### Non-goals

- Flight-accurate modelling of any real vehicle or ship.
- Training the booster’s guidance. Only the cables learn.
- Real national or company markings.
- Multiplayer, accounts or a server backend.
- Phone-first play. Desktop browsers come first.

### Users

| User | Wants |
| --- | --- |
| Recruiter or reviewer | To understand it within a minute and try it |
| ML engineer | To check the method, baselines and results |
| Casual player | To compete against the AI |
| You, the builder | To change physics or training and rerun experiments |

### Features

P0 is required, P1 is expected, P2 is a stretch.

| ID | Feature | Priority |
| --- | --- | --- |
| F1 | 3D scene with ship, frame, cables, booster and ocean | P0 |
| F2 | Watch the trained AI attempt a catch | P0 |
| F3 | Controls for waves and wind | P0 |
| F4 | Buttons to jam a motor, add delay or drop a sensor | P0 |
| F5 | Play mode: you and the AI get the same scenario | P0 |
| F6 | Compare early, middle and final checkpoints on one scenario | P0 |
| F7 | Live graphs: cable commands, tension, reward parts, value estimate | P1 |
| F8 | Training curves and failure heatmap | P1 |
| F9 | Slow motion, pause, replay, camera presets | P1 |
| F10 | Shareable scenario through a seed in the link | P2 |
| F11 | AI also controls brake damping | P2 |

### Play mode

- The mouse moves the centre of the catch opening. Keys widen or narrow it.
- Your cables have the same speed, acceleration and motor delay limits as the AI’s.
- A “fair view” option delays your picture by the same sensor delay the AI has.
- Scores record whether slow motion or fair view was used.

### Success criteria

- A first-time visitor can start a catch without reading instructions.
- The demo runs at real time or better on an M2 with two simulations side by side.
- Every number shown in the README can be reproduced with one documented command.
- The catch-rate targets in Part 5 are met, or the gap is explained.

## Part 2: Technical requirements

### Stack

| Layer | Choice |
| --- | --- |
| Physics | Python and NumPy only, batched across many environments |
| Environment | Gymnasium-style API plus a vectorised version |
| Learning | Own PPO in PyTorch; Stable-Baselines3 as reference |
| Tracking | TensorBoard, config files, saved seeds |
| Browser physics | Pyodide in a Web Worker, running the same Python files |
| Browser AI | Policy weights exported to `.npz`, forward pass in NumPy |
| 3D and UI | JavaScript, Three.js, a light chart library |
| Models | Procedural shapes first, glTF from Blender later |
| Hosting | Static site, for example GitHub Pages |
| Compute | Mac M2 first; Kaggle for long sweeps if needed |

### Architecture

```
sim/ (NumPy physics)
  |-- env/ --> ppo/ (PyTorch) --> checkpoints --> export .npz
  |-- eval/ --> results JSON
  |-- web worker (Pyodide) --> state messages --> Three.js scene, graphs, controls
```

### Repository layout

| Folder | Contents |
| --- | --- |
| `sim/` | Booster, cables, contact, ship, wind, sensors, scenarios |
| `env/` | Observations, actions, rewards, resets |
| `baselines/` | Static, predictive and oracle controllers |
| `ppo/` | Networks, rollout buffer, update step |
| `train/`, `eval/` | Configs and runnable scripts |
| `web/` | Scene, UI, worker, graphs |
| `tests/`, `docs/` | Tests and write-ups |

### Technical rules

- `sim/` imports nothing except NumPy and the standard library, so it runs in Pyodide.
- No Numba in `sim/`, because Pyodide does not support it.
- All randomness comes from a seeded generator passed in explicitly.
- Physics parameters live in one config file, shared by training and demo.
- The renderer only reads state. It never changes physics.

### Performance requirements

| Measure | Target | Checked in |
| --- | --- | --- |
| Training throughput on M2 | At least 10,000 control steps per second | Stage 1 |
| Browser simulation | At least 2× real time for one environment | Stage 1 |
| Rendering | 60 frames per second on M2 | Stage 5 |
| Initial page load | Show progress; aim under 15 s on broadband | Stage 5 |

Stage 1 is the gate. If browser physics is too slow, we first optimise the single-environment path. If still too slow, we port the physics step to JavaScript and add matching tests.

### Worker messages

| Direction | Message | Contents |
| --- | --- | --- |
| Page to worker | `reset` | Seed, scenario settings, checkpoint |
| Page to worker | `step` | Human cable targets, if playing |
| Page to worker | `fault` | Fault type, cable or sensor |
| Worker to page | `state` | Poses, cables, tensions, flags, actions, reward parts, value |
| Worker to page | `done` | Outcome and failure cause |

## Part 3: Simulation spec

### Coordinates and time

- World frame: x forward, y left, z up, with the origin at the ship’s rest position.
- Deck frame moves with the ship. Cables are defined in it.
- Booster body frame has its z axis along the booster. Attitude is a quaternion.
- Physics runs at 200 Hz (dt = 5 ms). Control runs at 20 Hz.

### Starting parameters

| Parameter | Value |
| --- | --- |
| Booster mass at capture | 50 t |
| Booster length, radius | 40 m, 2.5 m |
| Hooks | 4, at 90° spacing, tips 3.5 m from axis, 38 m above base |
| Cable plane height above deck | 45 m |
| Cable travel from centre | −4 to 12 m, outward positive; opposite cables at least 2 m apart |
| Cable top speed, acceleration | 3 m/s, 3 m/s² |
| Vertical stiffness per hook | 250 kN/m |
| Damping per hook | 67 kN·s/m |
| Load limit per hook | 300 kN |
| Vertical speed at hook contact | 1.5 to 3 m/s |

At rest each hook carries about 123 kN, so the cable deflects about 0.49 m.

### Booster

- Rigid body with 6 degrees of freedom and slow fuel burn.
- Forces: gravity, gimballed thrust, aerodynamic drag, cable contact.
- A simple autopilot follows a descent speed profile and steers toward an aim point with random error.
- The autopilot does not follow ship motion. That is the cables’ job.
- Engine cuts off about 0.1 m above the cable plane, measured to the moving plane.
- A hook load above the load limit ends the attempt as a failure.

### Cables and the catch rule

Each cable is a straight line with one controlled value: its distance from the centre, positive towards its own side and negative past the centre. Two cables move along x and two along y. Opposite cables stay at least 2 m apart.

For cable *i*, let d be the sideways distance from the booster’s axis to the cable, measured at cable height toward that cable’s side.

- d < 2.5 m: the cable is hitting the booster body.
- 2.5 m ≤ d ≤ 3.5·cos(roll error) m: the hook will land on the cable.
- d larger than that: the hook misses.

The usable window is therefore about **1 m**. A hook engages when it crosses the cable plane from above while d is inside the window. An engaged hook gets a spring-damper force that can push but never pull. It disengages if the cable slides out from under it. Sideways friction damps swinging.

Body contact applies a penalty force. Penetration beyond 0.1 m ends the attempt.

Left out in version 1: rope waves, cable sag in physics, engine heat on cables, and the frame’s own flexing.

### Ship, wind and sensors

- Heave, roll, pitch and small drift come from wave spectra (JONSWAP shape) passed through a simplified ship response.
- Wind is a mean speed plus Dryden-style gusts, applied as drag on the booster.
- Sensors add noise, delay of 0 to 300 ms, and occasional dropout.
- Motor faults: reduced speed, extra lag or a jammed cable.

| Preset | Heave | Roll | Pitch | Mean wind |
| --- | --- | --- | --- | --- |
| Calm | 0 m | 0° | 0° | 0 m/s |
| Moderate | 0.5 m | 1° | 0.5° | 6 m/s |
| Rough | 1 m | 2.5° | 1.5° | 12 m/s |
| Extreme | 2 m | 4° | 2.5° | 20 m/s |

Motion values are typical peak amplitudes. They are game presets, not certified sea states.

## Part 4: Learning spec

### Task

One episode covers the final descent, starting with the hooks about 60 m above the cable plane. It lasts roughly 10 to 20 seconds.

### Observation (actor)

| Group | Values |
| --- | --- |
| Booster relative position and velocity | 6 |
| Booster tilt, roll (sin, cos), angular rates | 7 |
| Ship roll, pitch, heave and their rates | 6 |
| Cable positions and velocities | 8 |
| Previous action | 4 |
| Hook engaged flags | 4 |

That is 35 values, stacked over the last 8 control steps. The critic also gets the true noise-free state and hidden settings such as wind, delay, motor health and every randomised physics multiplier (mass, drag, stiffness, damping, cable speed and cable acceleration). The actor never sees these.

### Action

Four numbers in \[-1, 1\], one per cable, read as acceleration commands. The simulator enforces speed, travel and fault limits.

### Reward

| Term | Type | Starting weight |
| --- | --- | --- |
| Progress of each cable toward the middle of its window | Potential-based shaping | 1.0 |
| Each hook engaged (removed if it slips) | Event | +1 |
| All four caught and settled | End | +10 |
| Body strike, miss, hook overload or not settled | End | -10 |
| Peak hook load above 80% of limit | Per step | -0.1, scaled by excess |
| Change in action | Per step | -0.01 |

Potential-based shaping guides learning without changing which policy is best, provided the potential is handled correctly at episode end. We log each term separately to spot reward exploits.

**Settled** means all four hooks engaged, hook speed relative to the frame below 0.2 m/s, booster rotation rate below 2°/s and tilt below 5°, all held for 0.5 s, within 5 s of the last new hook contact. Missing that window ends the episode as a failure. The separate 30 s episode limit is treated as truncation, not failure, when computing returns.

Sensor noise and delay apply to booster and ship readings. Cable positions, the previous action and hook flags are exact.

### PPO starting settings

| Setting | Value |
| --- | --- |
| Parallel environments | 512 |
| Steps per rollout | 128 |
| Minibatch, epochs | 4096, 10 |
| Discount, GAE lambda | 0.995, 0.95 |
| Clip range | 0.2 |
| Learning rate | 3e-4, decaying |
| Entropy bonus | 0.005 |
| Networks | Actor and critic, 2 × 256, tanh |

Observations are normalised, and the normalisation statistics are exported with the weights. Benchmark CPU against Apple’s MPS before choosing. CPU is likely faster for networks this small.

### Curriculum

| Level | Adds |
| --- | --- |
| 0 | Calm, small aim error |
| 1 | Large aim error |
| 2 | Wind and gusts |
| 3 | Ship motion |
| 4 | Sensor noise and delay |
| 5 | Motor faults and dropout |

The agent moves up after a 90% catch rate over the last 2,000 episodes for levels 0–2, and 85% for levels 3 and 4 (because rough ship motion and 0–300 ms sensor delay include harder scenarios where the scripted oracle sits around 94%). About 20% of episodes keep sampling earlier levels. Physics values such as mass, drag, stiffness, damping, cable limits and delay are randomised from level 2.

During training, a decaying safe-clearance dense tracking term (starting at weight 0.12 and decaying linearly to zero before training ends) prevents PPO from collapsing into the 0% miss local optimum observed in Phase 3 while leaving the final policy optimizing the unmodified reward. Early (~5 updates), middle and final checkpoints are saved so the demo shows real improvement.

## Part 5: Test and evaluation plan

### Physics tests

| Test | Pass condition |
| --- | --- |
| Free fall | Matches the analytic solution |
| Thrust equal to weight | Booster hovers |
| Static hang | Deflection equals mg / 4k |
| Engine off, after contact | Total energy of booster and springs does not rise, with cables still |
| Symmetric start | Symmetric result |
| Same seed | Identical trajectory |
| Mac Python vs Pyodide | Trajectories agree within a set tolerance |
| Half the time step | Catch outcomes barely change |

### Learning checks

- Our PPO solves a standard toy control task before touching this environment.
- Our PPO reaches results comparable to Stable-Baselines3 on the calm level.
- An **oracle** controller with perfect information estimates which scenarios are physically catchable.

### Controllers compared

1. Static cables.
2. Hand-written predictive controller, using the same noisy sensors as the AI.
3. Stable-Baselines3 PPO.
4. Our PPO.
5. Oracle, a scripted controller with perfect information used as a reference ceiling (not a proven mathematical upper limit).

### Protocol

- 1,000 held-out scenarios per condition, identical for every controller.
- Each preset condition uses large aim error (standard deviation 1.5 m in x and y, roll ±20°), sensor noise and a delay of 0 to 300 ms. Faults and perturbed physics are separate evaluation conditions (perturbed physics tests out-of-nominal mass, drag, contact stiffness/damping and cable limits so the randomisation ablation is meaningful).
- 5 training seeds for the main model, 3 for each ablation, all trained with the same update budget.
- Report the mean and 95% confidence interval.
- Ablations: no observation history, no privileged critic, no curriculum, no randomisation, no shaping.
- Metrics: catch rate, failure cause, peak load, final offset, settle time, cable effort.

### Provisional targets

| Condition | Our PPO catch rate |
| --- | --- |
| Calm | 99% or more |
| Moderate | 95% or more |
| Rough | 85% or more |
| Extreme | Reported, no target |

We also aim to beat the predictive controller in rough conditions on the same held-out scenarios, with the 95% confidence interval of the paired difference above zero, and report the fraction of the predictive-to-oracle gap closed. (The earlier "+10 points" guess was retired after Phase 2 showed the predictive controller at 87.6% and the scripted oracle at 94.3% on rough.)

## Part 6: Roadmap and risks

### Stages

| Stage | Deliverable | Exit condition |
| --- | --- | --- |
| 1 | Physics core, debug view, speed tests | Physics tests and both speed gates pass |
| 2 | Environment, baselines, oracle | Baseline scores recorded |
| 3 | Own PPO, calm conditions | 99% calm, comparable to Stable-Baselines3 |
| 4 | Curriculum, hard conditions, ablations | Results tables and failure heatmap |
| 5 | Web demo with 3D models and play mode | All P0 features work from a public link |
| 6 | README, video, technical write-up | A stranger can understand and reproduce it |

### Risks

| Risk | Response |
| --- | --- |
| Browser physics too slow | Test in stage 1; port the step to JavaScript if needed |
| Task too easy | Tighten cable limits and add delay until baselines struggle |
| Task impossible in hard presets | Use the oracle to find out, then adjust limits |
| AI exploits a physics bug | Energy tests, replay the best episodes, check smaller time steps |
| Reward gaming | Judge by catch rate, not reward |
| Stiff contact causes instability | Smaller time step or softer contact |
| Visual polish eats the schedule | Keep procedural models until results are done |

### Portfolio checklist

- Live demo link.
- A short video showing early failures and final catches.
- README with results, limits and how to reproduce.
- Write-up covering one thing that failed and how you fixed it.

### Open decisions

1. Final project name.
2. Whether brake damping becomes a fifth action after stage 4.
3. Which hosting service to use for the demo.

## Part 7: Build workflow

Phase 0 is setup. Phases 1 to 6 match the stages in Part 6. Finish each phase gate before starting the next.

```
0 Setup -> 1 Physics -> 2 Environment -> 3 PPO -> 4 Hard conditions -> 5 Web demo -> 6 Publish
```

### The loop for every step

1. Write down what the step should do and how you will check it.
2. Build the smallest version that works.
3. Test it, and look at it in the debug view.
4. Commit, and note anything surprising in a project log. The log feeds your final write-up.

### Phase 0: Setup

Goal: an empty project that runs and tests cleanly.

1. Create the Git repository with the folder layout from Part 2.
2. Set up a Python environment with NumPy, PyTorch, Gymnasium, pytest, TensorBoard and Stable-Baselines3.
3. Add one config file for all physics parameters.
4. Add a test runner and a check that runs the tests on every push.
5. Start the README and the project log.

**Gate:** a fresh clone installs and passes a first test.

### Phase 1: Physics core

Goal: a world you can trust.

1. Define coordinates, quaternion helpers and the fixed time step.
2. Add gravity and the booster rigid body. Test free fall.
3. Add thrust and fuel burn. Test hover.
4. Add the booster autopilot with a random aim error.
5. Add the four cables with speed, acceleration and travel limits.
6. Add the catch rule, hook contact and body contact. Test static deflection and energy.
7. Make the state arrays batched, so many environments step together.
8. Build a plain 3D debug view that replays saved trajectories.
9. Run one environment in Pyodide. Measure speed and compare trajectories with the Mac.

**Gate:** physics tests pass, training speed and browser speed meet the targets in Part 2.

### Phase 2: Environment and baselines

Goal: a clear task and a score to beat.

1. Add reset, step, observations, actions and end conditions.
2. Add the reward, logging each term separately.
3. Add ship motion, wind, sensor noise, delay and faults, each with an on/off switch.
4. Write the scenario generator and freeze the held-out seeds.
5. Build the static and predictive controllers.
6. Build the oracle and map which scenarios it can catch.
7. Write the evaluation script and save baseline results.

**Gate:** one command produces a baseline results table.

### Phase 3: PPO in calm conditions

Goal: your own learner, proven correct.

1. Write the actor, critic, rollout buffer and advantage calculation.
2. Write the PPO update, observation normalisation and checkpoint saving.
3. Solve a toy control task with it.
4. Train Stable-Baselines3 on the calm level as a reference.
5. Train your PPO on the same level and compare learning curves.
6. Watch the best and worst episodes to catch reward or physics exploits.

**Gate:** 99% catch rate in calm conditions, comparable to Stable-Baselines3.

### Phase 4: Hard conditions and experiments

Goal: results worth showing.

1. Add observation history and the privileged critic. Keep switches to turn each off.
2. Train through curriculum levels 1 to 5.
3. Turn on physics randomisation and tune.
4. Run the 5 main seeds, then the ablations with 3 seeds each.
5. Evaluate every controller on the held-out scenarios.
6. Plot training curves, the failure heatmap and results tables.
7. Save early, middle and final checkpoints for the demo.

**Gate:** all results regenerate from saved configs, and any missed target is explained.

### Phase 5: Web demo

Goal: something a stranger can play.

1. Run the simulation in a Web Worker and draw its state with Three.js, using simple shapes.
2. Export the policy weights and check the browser actions match PyTorch.
3. Add watch mode, then wave, wind and fault controls.
4. Add play mode with the same limits as the AI, plus the fair view option.
5. Add checkpoint comparison and live graphs.
6. Add the detailed models, ocean, flame, cameras and slow motion.
7. Deploy to static hosting and test on a machine that has never run it.

**Gate:** every P0 feature works from the public link.

### Phase 6: Publish

Goal: make the work easy to judge.

1. Finish the README: demo link, headline results, limits and reproduction steps.
2. Record a short video from early failures to final catches.
3. Turn the project log into a technical write-up.
4. Ask one or two people to try it, and fix what confuses them.
5. Tag the release.

**Gate:** someone new understands the project and tries it without your help.

### If time runs short

Cut P2 features first, then cosmetic detail in the 3D models. Keep the physics tests, baselines and honest evaluation, because they are what make the project credible.

## Part 8: Build prompts

Use these with a coding assistant such as Claude Code, one phase at a time.

1. Export this doc as Markdown and save it in the repository as `docs/spec.md`.
2. Save the project context below as `CLAUDE.md` in the repository root, so it applies to every session.
3. Paste one phase prompt. Review the plan, approve it, and check the gate yourself before moving on.

### Project context

```text
Project: CableCatch. Four ship-mounted cables learn, through reinforcement
learning, to catch a descending rocket booster. Software only. It is a
portfolio project, inspired by a real net recovery but not a replica.

The full specification is in docs/spec.md. Follow it. If something is missing,
contradictory or physically wrong, tell me before writing code.

Rules:
- Only the cables learn. The booster follows a scripted autopilot.
- sim/ uses only NumPy and the standard library. No Numba. It must run in
  Pyodide.
- Simulation state is batched: the first array axis is the environment.
- All randomness comes from a seeded generator passed in explicitly.
- Physics parameters live in one config file.
- Use SI units. Name the frame of every vector (world, deck or body).
- Every physics or learning feature gets a test.
- I know RL well. Explain design choices briefly and skip the basics.

Way of working: propose a short plan and wait for my approval. Then build in
small steps, run the tests after each step, and stop at the phase gate. Report
what passed, what failed and any assumption you made. Never weaken a test or a
target to make it pass.
```

### Phase 0 prompt: Setup

```text
Set up the repository for Phase 0 in docs/spec.md.

Create the folder layout from Part 2, a Python project with NumPy, PyTorch,
Gymnasium, pytest, TensorBoard and Stable-Baselines3, one physics config file
filled with the starting parameters from Part 3, a test that loads it, a CI
workflow that runs the tests, a README stub and docs/log.md.

Pin dependency versions. The machine is a Mac with an M2 chip.

Gate: a fresh clone installs with documented commands and the tests pass.
```

### Phase 1 prompt: Physics core

```text
Design and build Phase 1: the physics core in sim/.

Before coding, show me the state vector, coordinate conventions, sign convention
for each cable, the update order in one time step, and how hook engagement is
detected without missing a crossing between steps.

Then build in this order, testing each: quaternion helpers; booster rigid body
and gravity; thrust and fuel burn; autopilot with random aim error; cables with
speed, acceleration and travel limits; catch rule, hook contact and body
contact; batched stepping; a plain 3D debug view that replays trajectories.

Tests: every physics test in Part 5 that applies at this stage. Finally, run one
environment in Pyodide inside a Web Worker, measure its speed and compare its
trajectory with native Python.

Gate: tests pass and both speed targets in Part 2 are met. Report the measured
numbers. If a target is missed, show a profile before proposing changes.
```

### Phase 2 prompt: Environment and baselines

```text
Design and build Phase 2: env/, the disturbances, baselines/ and evaluation.

Build a Gymnasium environment and a batched vector version with the actions,
observations, rewards and end conditions from Part 4. Keep termination and
truncation separate. Make history length configurable, default 1. Log each
reward term.

Add ship motion, wind, sensor noise, delay, dropout and motor faults, each with
its own switch. Add a seeded scenario generator and a frozen held-out set.

Build the static, predictive and oracle controllers. The predictive one sees
only what the learned actor will see. Only the oracle sees the true state.

Gate: one command writes a results table for all three, per preset, with
95% confidence intervals and failure causes.
```

### Phase 3 prompt: PPO in calm conditions

```text
Design and build Phase 3: our own PPO in ppo/.

Write the actor, critic, rollout buffer, GAE with correct handling of
termination and truncation, the clipped update, observation normalisation,
learning rate decay, checkpoints with their normalisation statistics, and
TensorBoard logs (KL, clip fraction, explained variance, entropy).

Use the settings in Part 4. First solve a toy control task. Then train
Stable-Baselines3 and our PPO on calm conditions with the same observations,
and compare them over several seeds. Benchmark CPU against MPS.

Gate: 99% catch rate on held-out calm scenarios, comparable to
Stable-Baselines3. Show me replays of the best and worst episodes.
```

### Phase 4 prompt: Hard conditions and experiments

```text
Design and run Phase 4.

Add stacked observation history (8 steps) and a privileged critic, each behind a
switch. Add the curriculum and physics randomisation from Part 4.

Before long runs, give me an experiment plan: run list, seeds, expected compute
based on measured speed, and what each run tests. Then train, run the ablations
and evaluate every controller on the same held-out scenarios.

Produce training curves, a results table with confidence intervals, a catch-rate
heatmap over wind and ship motion, and early, middle and final checkpoints. All
of it must regenerate from saved configs.

Gate: results are reproducible. Explain every missed target, using the oracle to
separate hard scenarios from weak learning.
```

### Phase 5 prompt: Web demo

```text
Design and build Phase 5: the browser demo in web/.

First propose the screen layout and controls for four modes: watch, play against
the AI, compare checkpoints, and break it. It is for desktop browsers. A new
visitor must be able to start a catch without instructions.

Run sim/ in Pyodide in a Web Worker, using the message protocol in Part 2.
Export actor weights and normalisation statistics to .npz, run the policy in
NumPy and test that its actions match PyTorch.

Build with simple shapes first, then watch mode, disturbance controls, play
mode with the AI's actuator limits and a fair view option, checkpoint comparison
and live graphs. Add detailed models, ocean, flame and cameras last. Use our own
designs with no national or company markings.

Gate: every P0 feature works from a public static link. Report frame rate and
load time.
```

### Phase 6 prompt: Publish

```text
Prepare Phase 6: the project for review.

Write a README with the demo link, a short explanation, headline results, how to
reproduce them and honest limitations. Draft a technical write-up from
docs/log.md and the results, including at least one thing that failed and how it
was fixed. Write a shot list for a short video.

Use only numbers that come from saved results. Mark anything you cannot verify.

Gate: every command in the README works from a fresh clone.
```
