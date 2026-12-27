"""Prescribe exact displacements derived from a uniform reference force."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
from python_client import DEFAULT_BINARY, run

# Length (m), area (m²), Young modulus (Pa).
BAR = ((1., 2e-4, 100e9), (1.5, 5e-5, 210e9), (.5, 1e-4, 150e9))
LEVELS = (4, 8, 16, 32, 64, 128, 256)


def reference(force):
    u = [0.]
    stretches = []
    energy = compliance = 0.
    for length, area, young in BAR:
        rigidity = area * young
        ratio = force / rigidity
        log_f = math.asinh(ratio)
        f = math.exp(log_f)
        stretches.append(f)
        u.append(u[-1] + length * math.expm1(log_f))
        # F² - 1 = 2 F N/(EA). Differentiate D(N) for bar compliance.
        energy += length * (force * f - rigidity * log_f) / 2
        compliance += length * f / math.hypot(force, rigidity)
    return u, stretches, energy, 1 / compliance


def simulate(displacements):
    lines = []
    for i, (length, area, young) in enumerate(BAR):
        lines.extend([f"material m{i} {young}", f"element {length} {area} m{i}"])
    lines.extend(f"displacement {d!r}" for d in displacements)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.txt"
        path.write_text("\n".join(lines) + "\n")
        return run(DEFAULT_BINARY, path)


def measure(target, n):
    forces = [target * i / n for i in range(n + 1)]
    refs = [reference(force) for force in forces]
    steps = simulate([ref[0][-1] for ref in refs])
    if len(steps) != len(refs):
        raise ValueError("incomplete history")
    errors = dict(force_N=0., residual_N=0., displacement_m=0., stretch=0.,
                  energy_J=0., tangent_N_m=0., work_sum_J=0.)
    work = last_force = last_d = 0.
    for index, (force, (u, stretches, energy, tangent), step) in enumerate(zip(forces, refs, steps), 1):
        nodes, elements = step["nodes"], step["elements"]
        if (step["step"] != index or [e["element"] for e in elements] != list(range(len(BAR)))
                or [node["node"] for node in nodes] != list(range(len(u)))):
            raise ValueError("invalid output layout")
        if not all(math.isfinite(x) for r in [step, *nodes, *elements]
                   for x in r.values() if isinstance(x, float)):
            raise ValueError("nonfinite output")
        work += (step["force_N"] + last_force) * (u[-1] - last_d) / 2
        last_force, last_d = step["force_N"], u[-1]
        errors["work_sum_J"] = max(errors["work_sum_J"], abs(step["trapezoid_work_J"] - work))
        errors["force_N"] = max(errors["force_N"], abs(last_force - force),
            abs(step["reaction_left_N"] + force), *(abs(e["force_N"] - force) for e in elements))
        errors["residual_N"] = max(errors["residual_N"], abs(step["residual_N"]),
            *(abs(node["residual_N"]) for node in nodes[1:-1]))
        errors["displacement_m"] = max(errors["displacement_m"], abs(step["displacement_m"] - u[-1]),
            *(abs(node["u_m"] - d) for node, d in zip(nodes, u)))
        errors["stretch"] = max(errors["stretch"],
            *(abs(e["stretch"] - f) for e, f in zip(elements, stretches)))
        errors["energy_J"] = max(errors["energy_J"], abs(step["stored_energy_J"] - energy))
        errors["tangent_N_m"] = max(errors["tangent_N_m"], abs(step["tangent_stiffness_N_m"] - tangent))
    for key, value in errors.items():
        limit = 1e-10 if key in ("stretch", "displacement_m") else 1e-3
        if not math.isfinite(value) or value > limit:
            raise ValueError(f"{key} error {value} exceeds {limit}")
    return dict(intervals=n, maxima=errors, work_J=work, exact_energy_J=energy,
                end_displacement_m=last_d, relative_work_error=abs(work / energy - 1),
                max_iterations=max(step["iterations"] for step in steps))


def study():
    files = [ROOT / "workspace.blood", ROOT / "examples/python_client.py", Path(__file__).resolve(),
             ROOT / "src/main.blood", ROOT / "src/package.blood"]
    ramps = []
    for target in (-1e7, 2e7):
        levels = [measure(target, n) for n in LEVELS]
        for a, b in zip(levels, levels[1:]):
            b["order"] = math.log2(a["relative_work_error"] / b["relative_work_error"])
            if not 1.95 < b["order"] < 2.05:
                raise ValueError("unexpected work quadrature order")
        ramps.append(dict(target_N=target, levels=levels))
    return dict(binary_sha256=hashlib.sha256(DEFAULT_BINARY.read_bytes()).hexdigest(),
                sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(files)}, ramps=ramps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    args.json.write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
