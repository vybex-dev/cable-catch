# Project log

## 2026-12-27: Phase 0, setup

- Pinned Python 3.14 and NumPy 2.4.6 to match Pyodide 314.0.8, which will run
  `sim/` in the browser. `uv.lock` pins everything else.
- Built and tested on x86 Linux. Not yet run on the M2 or in CI.

### Spec conflicts found before any physics code

Open until approved. `configs/physics.toml` still holds the spec's values.

1. **Booster base ends up below the deck.** Hooks are 38 m above the base and
   the cable plane is 30 m above deck. At rest (0.49 m sag) the base would be
   8.5 m below deck level.
   Proposed: cable plane height 45 m, leaving about 6.5 m of clearance.
2. **Contact speed cannot be met.** Cutting the engine 0.5 m up adds enough
   free fall that contact is at least 3.1 m/s, against a spec of 1.5 to 3 m/s.
   Proposed: cut off 0.1 m above the moving cable plane, with the autopilot at
   1.0 to 2.5 m/s there, giving about 1.7 to 2.9 m/s at contact.
3. **The hook load limit has no consequence.** 300 kN is listed, but no end
   condition uses it. A one-dimensional estimate gives a peak of 166 to 220 kN
   per hook at 1.5 to 3 m/s with four hooks sharing, and 343 to 387 kN if only
   two take the load.
   Proposed: exceeding 300 kN ends the attempt as a failure.

## 2026-12-27: Phase 1, physics core

The three fixes above were approved and applied.

### Results (x86 Linux, 2 cores, not the M2)

| Check | Result | Target |
| --- | --- | --- |
| Tests | 38 pass | all pass |
| Batched physics, 512 environments | 17,385 control steps/s | 10,000 |
| One environment in a Web Worker, headless Chrome | 4.2x real time | 2x |
| Browser against native trajectory | differs by 9e-16 at most | agree |

The throughput is physics only. Observations, rewards and PPO will lower it.
At 64 environments it was 6,829 steps/s, so training needs large batches.

### What went wrong, and the fix

- **The autopilot oscillated.** A gimbal pushes sideways one way while tipping
  the booster the other way, so steering the centre of mass through the tilt is
  non-minimum-phase. It now steers the centre of percussion, about 9 m higher,
  where the two cancel, with a faster attitude loop.
- **Contact speed depended on the time step** by about 0.05 m/s, because it was
  sampled before the landing step. It is now measured across the crossing.

### Open: cables cannot reach a booster aimed far off centre

A cable stops 1 m from the centre, so a booster more than about 2.3 m off in x
or y cannot be caught. `python -m eval.reach`, 4,000 large-error scenarios:

| Large aim error (std. dev.) | Beyond reach | Caught by the scripted driver |
| --- | --- | --- |
| 1.5 m (current, my assumption) | 20.3% | 79.7% overall, 99.5% within reach |
| 0.8 m | 0.5% | 99.6% overall, 100.0% within reach |

At 1.5 m the curriculum could never pass level 1, which needs 90%, and the 95%
moderate target would be out of reach. Recommended: 0.8 m. Unchanged until
approved.

## 2026-12-27: before Phase 2, two physics fixes

Probing the Phase 2 disturbances found two problems, now fixed. Values and
reasons are in [spec.md](spec.md). This also closes the Phase 1 question of cable
reach: the large aim error stays at 1.5 m.

- Cables may travel to −4 m, with opposite cables at least 2 m apart.
- Settling is judged by hook speed, plus rotation rate below 2°/s.

Phase 2 is on hold until the Phase 1 speed checks pass on the M2.

### Catch rates, before and after

1,000 attempts per preset, large aim error, scripted driver reading the true
state. Ship motion is a stand-in (one sine per axis; periods: roll 10 s, pitch
7 s, heave 8 s), wind is steady, and there is no sensor noise. The scripts were
throwaway, so these are not reproducible from the repository. Phase 2 will
measure again with the real disturbances.

| Preset | Before | After the fixes | With trial wind compensation |
| --- | --- | --- | --- |
| Calm | 80.3% | 100% | 99.5% |
| Moderate | 55.8% | 99.8% | 99.6% |
| Rough | 0.7% | 70.2% | 90.3% |
| Extreme | 0% | 0% | 7% |

In rough, after the fixes: overload 20%, not settled 8%, body strike 2%.

### Open: a swinging booster can still count as settled

The rotation rate of a swinging booster drops to zero at each end of the swing,
and settling only needs 0.5 s. Released 4° off vertical on a still deck, it is
counted as caught at 0.5 s and then swings at up to 2.7°/s. With cables held
still, 93% of moderate catches and all rough catches exceed 2°/s within the next
10 s. In moderate and rough some of that is the ship driving the swing. Whether
moving cables can damp it is untested.

### Why the booster drifts 32 m in 20 m/s wind

- Drag is 49 kN. It acts 5 m above the centre of mass, so the engine's trim
  pushes downwind too, and the lean has to cancel about 65 kN.
- That needs about 7.3° of lean. The autopilot's limit is 4°.
- The autopilot has no disturbance estimate. Raising the limit alone to 10°
  still leaves a 3.2 m median error. Starting already leaned at 4° changes little.

Removing the drag torque alone cuts the median error from 32 m to 17 m.

### Trial wind compensation (not applied)

On a scratch copy:

1. Tilt limit 10° (8° still leaves about 5 m).
2. Add the lean that cancels drag and gimbal trim, and cancel the drag torque.
3. Move the steered point downwind, because leaning puts the hooks upwind of it.
4. Straighten up over hook heights 6 m to 1 m, keeping 30% of the lean.
   Without this, almost every attempt overloaded a hook, because one side landed
   first.

The drag estimate was the true drag lagged by 1 s, which is kinder than a real
estimator. In 20 m/s wind on a still deck it caught 89% with steady wind and 60%
with 15% gusts. With extreme ship motion as well it caught 7%.

