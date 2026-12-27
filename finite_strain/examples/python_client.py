#!/usr/bin/env python3
"""Reference Python API client for the finite_strain CLI contract.

Usage:
    python3 -I python_client.py [BINARY] [MODEL_FILE]

It runs the Blood executable, parses its comment-header records into Python
dictionaries with the same field names as the contract in README.md, and
prints one JSON summary of the steps. A future catory Python wrapper can reuse
the parsing helpers below without depending on Blood internals.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BINARY = ROOT / "build" / "finite_strain"
DEFAULT_MODEL = ROOT / "examples" / "heterogeneous_bar.txt"


def parse_output(text):
    steps = []
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split()
        kind = fields[0]
        if kind == "step":
            if len(fields) != 10:
                raise ValueError(f"step record needs 10 tokens: {fields!r}")
            step = {
                "step": int(fields[1]),
                "displacement_m": float(fields[2]),
                "iterations": int(fields[3]),
                "residual_N": float(fields[4]),
                "force_N": float(fields[5]),
                "reaction_left_N": float(fields[6]),
                "tangent_stiffness_N_m": float(fields[7]),
                "stored_energy_J": float(fields[8]),
                "trapezoid_work_J": float(fields[9]),
                "nodes": [],
                "elements": [],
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
        elif kind == "element":
            if len(fields) != 12:
                raise ValueError(f"element record needs 12 tokens: {fields!r}")
            step = int(fields[1])
            steps[step - 1]["elements"].append({
                "element": int(fields[2]),
                "stretch": float(fields[3]),
                "strain_F_minus_1": float(fields[4]),
                "nominal_stress_Pa": float(fields[5]),
                "tangent_Pa": float(fields[6]),
                "stiffness_N_m": float(fields[7]),
                "force_N": float(fields[8]),
                "current_length_m": float(fields[9]),
                "energy_density_J_m3": float(fields[10]),
                "energy_J": float(fields[11]),
            })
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
            f"finite_strain exited {result.returncode}: {result.stderr.strip()}"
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
                "iterations": s["iterations"],
                "residual_N": s["residual_N"],
                "force_N": s["force_N"],
                "reaction_left_N": s["reaction_left_N"],
                "stored_energy_J": s["stored_energy_J"],
            }
            for s in steps
        ]
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
