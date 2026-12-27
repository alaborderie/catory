#!/usr/bin/env python3
"""Reference Python API client for the damage CLI contract.

Usage:
    python3 -I python_client.py [BINARY] [MODEL_FILE]

It runs the Blood executable, parses its comment-header records into Python
dictionaries with the field names of README.md, and prints one JSON summary
of the steps. A future catory Python wrapper can reuse the parsing helpers
without depending on Blood internals.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = ROOT / "build" / "damage"
DEFAULT_MODEL = ROOT / "examples" / "bar_damage_cycle.txt"


def parse_output(text):
    steps = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        kind = fields[0]
        if kind == "step":
            if len(fields) != 15:
                raise ValueError(f"step record needs 15 tokens: {fields!r}")
            step = {
                "step": int(fields[1]),
                "displacement_m": float(fields[2]),
                "iterations": int(fields[3]),
                "residual_N": float(fields[4]),
                "force_N": float(fields[5]),
                "reaction_left_N": float(fields[6]),
                "opening_m": float(fields[7]),
                "damage": float(fields[8]),
                "tangent_N_m": float(fields[9]),
                "stored_energy_J": float(fields[10]),
                "step_dissipation_J": float(fields[11]),
                "cumulative_dissipation_J": float(fields[12]),
                "exact_work_J": float(fields[13]),
                "regime": fields[14],
                "nodes": [],
                "sections": [],
                "interface": None,
            }
            steps.append(step)
        elif kind == "node":
            if len(fields) != 6:
                raise ValueError(f"node record needs 6 tokens: {fields!r}")
            step = int(fields[1])
            steps[step - 1]["nodes"].append({
                "node": int(fields[2]),
                "x_m": float(fields[3]),
                "u_m": float(fields[4]),
                "residual_N": float(fields[5]),
            })
        elif kind == "section":
            if len(fields) != 10:
                raise ValueError(f"section record needs 10 tokens: {fields!r}")
            step = int(fields[1])
            steps[step - 1]["sections"].append({
                "section": int(fields[2]),
                "x_left_m": float(fields[3]),
                "x_right_m": float(fields[4]),
                "strain": float(fields[5]),
                "stress_Pa": float(fields[6]),
                "force_N": float(fields[7]),
                "stiffness_N_m": float(fields[8]),
                "stored_energy_J": float(fields[9]),
            })
        elif kind == "interface":
            if len(fields) != 13:
                raise ValueError(f"interface record needs 13 tokens: {fields!r}")
            step = int(fields[1])
            steps[step - 1]["interface"] = {
                "x_m": float(fields[2]),
                "opening_m": float(fields[3]),
                "traction_Pa": float(fields[4]),
                "force_N": float(fields[5]),
                "damage": float(fields[6]),
                "secant_stiffness_N_m": float(fields[7]),
                "tangent_N_m": float(fields[8]),
                "stored_energy_J": float(fields[9]),
                "step_dissipation_J": float(fields[10]),
                "cumulative_dissipation_J": float(fields[11]),
                "regime": fields[12],
            }
        else:
            raise ValueError(f"unknown record: {fields!r}")
    return steps


def run(binary, model):
    result = subprocess.run(
        [str(binary), str(model)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"damage exited {result.returncode}: {result.stderr.strip()}"
        )
    return parse_output(result.stdout)


def main(argv):
    binary = argv[1] if len(argv) > 1 else DEFAULT_BINARY
    model = argv[2] if len(argv) > 2 else DEFAULT_MODEL
    steps = run(binary, model)
    summary = {
        "steps": [
            {
                "step": s["step"],
                "displacement_m": s["displacement_m"],
                "force_N": s["force_N"],
                "opening_m": s["opening_m"],
                "damage": s["damage"],
                "cumulative_dissipation_J": s["cumulative_dissipation_J"],
                "exact_work_J": s["exact_work_J"],
                "regime": s["regime"],
            }
            for s in steps
        ]
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
