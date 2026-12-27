"""Evaluate static, predictive, and oracle baselines on held-out scenarios.

    uv run python -m eval.baselines
"""

import json
import math
from pathlib import Path

from baselines import OracleController, PredictiveController, StaticController
from eval.heldout import CONDITIONS, HELD_OUT_COUNT, evaluate_controller
from sim.config import load_config

ROOT = Path(__file__).resolve().parent.parent


def format_markdown(rows: list[dict]) -> str:
    lines = [
        "# Phase 2 Baseline Results",
        "",
        f"{HELD_OUT_COUNT:,} held-out scenarios per condition (large aim error, sensor noise + 0–300 ms delay; faults add dropout + cable faults).",
        "",
        "| Condition | Controller | Catch rate (95% CI) | Body strike | Miss | Overload | Not settled | Peak load (kN) | Final offset (m) | Settle time (s) | Effort |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        fc = r["failure_causes"]
        lo, hi = r["ci_95"]
        settle = f"{r['mean_settle_time_s']:.2f}" if not math.isnan(r["mean_settle_time_s"]) else "—"
        lines.append(
            f"| {r['condition']} | {r['controller']} | "
            f"{r['catch_rate']:.1%} [{lo:.1%}, {hi:.1%}] | "
            f"{fc['body strike']} | {fc['miss']} | {fc['overload']} | {fc['not settled']} | "
            f"{r['mean_peak_load_kn']:.1f} | {r['mean_final_offset_m']:.2f} | {settle} | "
            f"{r['mean_cable_effort']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main(num_scenarios: int = HELD_OUT_COUNT):
    cfg = load_config()
    controllers = [
        ("static", StaticController(cfg).act, False),
        ("predictive", PredictiveController(cfg).act, False),
        ("oracle", OracleController(cfg).act, True),
    ]

    rows = []
    for cond in CONDITIONS:
        for name, fn, uses_env in controllers:
            res = evaluate_controller(
                fn,
                condition=cond,
                num_scenarios=num_scenarios,
                uses_env=uses_env,
                cfg=cfg,
            )
            res["controller"] = name
            rows.append(res)
            lo, hi = res["ci_95"]
            print(
                f"{cond:8s} | {name:10s} | {res['catch_rate']:6.1%} [{lo:5.1%}, {hi:5.1%}] | "
                f"fails={res['failure_causes']}"
            )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "baselines.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    md = format_markdown(rows)
    (out_dir / "baselines.md").write_text(md, encoding="utf-8")
    print(f"\nWrote {(out_dir / 'baselines.json').relative_to(ROOT)} and {(out_dir / 'baselines.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
