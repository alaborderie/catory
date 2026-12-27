"""Run the exact ten tensile histories against the Blood cohesive bar."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOLVER = ROOT / "damage"
sys.path[:0] = [str(HERE), str(SOLVER / "examples")]
from check import State, check_path
from reference import paths
from python_client import DEFAULT_BINARY, run


def simulate(rows, parts):
    lines = ["material bar 1e11", *([f"element {0.5 / parts} 1e-4 bar"] * (2 * parts)),
             "interface 0.5 1e-4 1e12 1e7 5000"]
    lines.extend(f"displacement {float(row[0] / 1000000)!r}" for row in rows)
    with tempfile.TemporaryDirectory() as folder:
        model = Path(folder) / "model.txt"
        model.write_text("\n".join(lines) + "\n")
        return run(DEFAULT_BINARY, model)


def measure(rows, parts):
    steps = simulate(rows, parts)
    states = []
    previous = 0.
    for i, step in enumerate(steps, 1):
        nodes, sections, face = step["nodes"], step["sections"], step["interface"]
        if (step["step"] != i or not face or face["x_m"] != .5
                or [n["node"] for n in nodes] != list(range(2 * parts + 2))
                or [s["section"] for s in sections] != list(range(2 * parts))):
            raise ValueError(f"step {i}: incomplete or unordered output")
        if not all(math.isfinite(x) for r in [step, face, *nodes, *sections]
                   for x in r.values() if isinstance(x, float)):
            raise ValueError(f"step {i}: nonfinite fields")
        force = step["force_N"]
        loss = step["cumulative_dissipation_J"]
        stored = step["stored_energy_J"]
        if (abs(step["residual_N"]) > 1e-7
                or any(abs(s["force_N"] - force) > 1e-7 for s in sections)
                or abs(face["force_N"] - force) > 1e-7
                or abs(face["traction_Pa"] * 1e-4 - force) > 1e-7
                or abs(face["opening_m"] - step["opening_m"]) > 1e-13
                or abs(face["damage"] - step["damage"]) > 1e-10
                or abs(loss - previous - step["step_dissipation_J"]) > 1e-10
                or abs(loss - face["cumulative_dissipation_J"]) > 1e-10
                or abs(stored - face["stored_energy_J"] -
                       math.fsum(s["stored_energy_J"] for s in sections)) > 1e-10):
            raise ValueError(f"step {i}: inconsistent force or energy records")
        previous = loss
        states.append(State(force, step["reaction_left_N"], step["opening_m"], step["damage"],
                            stored, loss, step["exact_work_J"], tuple(n["u_m"] for n in nodes)))
    maxima = check_path(rows, states, parts)
    summary = dict(steps=len(states), maxima=maxima, final_dissipation_J=previous,
                   final_work_J=states[-1].work_j)
    if len(states) <= 17:
        summary["history"] = [dict(displacement_m=s.displacements_m[-1], opening_m=s.opening_m,
                                   force_N=s.force_n, damage=s.damage, stored_J=s.stored_j,
                                   dissipated_J=s.dissipated_j, work_J=s.work_j) for s in states]
    return summary


def study():
    files = [HERE / name for name in ("measure.py", "check.py", "reference.py")]
    files += [SOLVER / name for name in ("workspace.blood", "examples/python_client.py",
                                         "src/main.blood", "src/package.blood")]
    cases = paths()
    return dict(binary_sha256=hashlib.sha256(DEFAULT_BINARY.read_bytes()).hexdigest(),
                sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(files)},
                levels=[dict(sections=2 * parts,
                             paths={name: measure(rows, parts) for name, rows in cases.items()})
                        for parts in (1, 4, 16)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    args.json.write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
