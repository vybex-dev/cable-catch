# Project context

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
