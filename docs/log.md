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
