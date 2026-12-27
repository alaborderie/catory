"""Two frictionless stops under equal nodal loads, with exact branch work."""
import argparse
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_contact import BINARY, build_input, run_ok

# N, micrometres, microjoules. Each metre has stiffness 10 N/µm.
PATH = tuple(map(Q, [0, 2, Q(10, 3), 6, 10, 15, 10, 6, Q(10, 3), 2, 0, -5, 0]))
PARTS = (1, 2, 4, 8, 16, 32, 64, 128)


def reference(load):
    if load <= Q(10, 3):
        a, b = load / 5, 3 * load / 10
    elif load <= 10:
        a, b = (load + 10) / 20, Q(1)
    else:
        a = b = Q(1)
    left = 10 * a
    right = 10 * (b - a)
    return a, b, load - left + right, load - right, -left, 5 * (a*a + (b-a)**2)


def measure(parts):
    elements = [(1 / parts, 1e-4, "m")] * (2 * parts)
    stops = [(parts, 1e-6), (2 * parts, 1e-6)]
    loads = [[(i, float(load)) for i, _ in stops] for load in PATH]
    steps = run_ok(build_input([("m", 1e11)], elements, stops, loads))
    if len(steps) != len(PATH):
        raise ValueError("incomplete contact history")
    errors = dict(displacement_m=0., force_N=0., energy_J=0., work_J=0.,
                  equilibrium_N=0., penetration_m=0., complementarity_J=0.)
    previous = previous_sum = exact_work = Q(0)
    measured_sum = measured_work = 0.
    rows = []
    for load, step in zip(PATH, steps):
        a, b, r1, r2, reaction, energy = reference(load)
        exact_work += (load + previous) * (a + b - previous_sum) / 2
        if exact_work != energy or min(r1, r2, 1-a, 1-b) < 0 or r1*(1-a) or r2*(1-b):
            raise ValueError("invalid exact branch or missing threshold")
        if len(step["nodes"]) != 2 * parts + 1 or len(step["stops"]) != 2:
            raise ValueError("incomplete nodal or contact output")
        if len(step["elements"]) != 2 * parts:
            raise ValueError("incomplete element output")
        if not all(math.isfinite(v) for record in [step, *step["nodes"], *step["elements"], *step["stops"]]
                   for v in record.values() if isinstance(v, float)):
            raise ValueError("nonfinite solver output")
        for i, element in enumerate(step["elements"]):
            expected_force = 10 * (a if i < parts else b - a)
            errors["force_N"] = max(errors["force_N"], abs(element["force"] - float(expected_force)))
        for i, node in enumerate(step["nodes"]):
            expected = (a * min(i, parts) + (b-a) * max(i-parts, 0)) / parts
            errors["displacement_m"] = max(errors["displacement_m"], abs(node["u"] - float(expected)*1e-6))
        for (index, _), stop, force in zip(stops, step["stops"], (r1, r2)):
            if stop["node"] != index or stop["force"] < 0:
                raise ValueError("invalid stop")
            gap = 1e-6 - step["nodes"][index]["u"]
            if (abs(stop["clearance"] - gap) > 1e-15 or
                    (stop["status"] == "open" and stop["force"] > 1e-9) or
                    (stop["status"] == "contact" and abs(gap) > 1e-15)):
                raise ValueError("inconsistent contact state")
            errors["penetration_m"] = max(errors["penetration_m"], -gap)
            errors["complementarity_J"] = max(errors["complementarity_J"], abs(gap * stop["force"]))
            errors["force_N"] = max(errors["force_N"], abs(stop["force"] - float(force)))
        u1, u2 = (step["nodes"][index]["u"] for index, _ in stops)
        measured_work += float(load + previous) * (u1 + u2 - measured_sum) / 2
        measured_sum = u1 + u2
        previous, previous_sum = load, a + b
        errors["force_N"] = max(errors["force_N"], abs(step["reaction_left"] - float(reaction)))
        errors["energy_J"] = max(errors["energy_J"], abs(step["stored_energy"] - float(energy)*1e-6))
        errors["work_J"] = max(errors["work_J"], abs(measured_work - step["stored_energy"]))
        errors["equilibrium_N"] = max(errors["equilibrium_N"], step["max_equilibrium_residual"],
            abs(step["reaction_left"] + 2 * float(load) - sum(s["force"] for s in step["stops"])))
        rows.append(dict(load_each_N=float(load), u_m=[u1, u2],
                         stop_forces_N=[s["force"] for s in step["stops"]],
                         reaction_N=step["reaction_left"], energy_J=step["stored_energy"],
                         integrated_work_J=measured_work))
    for key, value in errors.items():
        limit = 1e-9 if key.endswith("_N") else 1e-15
        if not math.isfinite(value) or value > limit:
            raise ValueError(f"{parts} parts, {key} error {value} exceeds {limit}")
    return dict(elements=2 * parts, steps=rows, maxima=errors)


def study():
    files = [ROOT / "workspace.blood", ROOT / "tests/test_contact.py", Path(__file__).resolve()]
    files.extend(p for p in (ROOT / "src").iterdir() if p.suffix == ".blood" and p.is_file())
    return dict(binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),
                sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(files)}, thresholds_N=[10 / 3, 10],
                levels=[measure(n) for n in PARTS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    args.json.write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
