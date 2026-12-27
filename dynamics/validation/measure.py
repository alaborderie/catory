"""Measure mesh and time dispersion separately from Blood free-vibration histories."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
import mode as m

BINARY = ROOT / "build" / "dynamics"


def measure(n, samples):
    shape, expected_omega, energy = m.mode(n)
    dt = m.PERIOD / samples
    count = samples // 4
    lines = [f"dt {dt}"]
    lines += [f"element {m.LENGTH/n} {m.AREA} {m.YOUNG} {m.DENSITY}"] * n
    lines += [f"initial_displacement {i} {shape[i]}" for i in range(1, n + 1)]
    lines += ["force 0"] * (count + 1)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "mode.txt"
        path.write_text("\n".join(lines) + "\n")
        result = subprocess.run([BINARY, path], capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise RuntimeError(result.stderr)
    records = iter(line.split() for line in result.stdout.splitlines() if not line.startswith("#"))

    def read(prefix, size):
        row = next(records, [])
        if len(row) != size or row[:len(prefix)] != prefix:
            raise ValueError(f"unexpected record {row!r}, expected {prefix}")
        values = tuple(map(float, row[len(prefix):]))
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite modal history")
        return values

    drift = residual = tip_error = 0.
    for step in range(count + 1):
        time, force, reaction, res, kinetic, elastic, work = read(["step", str(step)], 9)
        if time != step * dt or force or work or min(res, kinetic, elastic) < 0:
            raise ValueError("invalid free oscillation history")
        drift = max(drift, abs(kinetic + elastic - energy) / energy)
        residual = max(residual, res)
        for i in range(n + 1):
            x, u, v, a = read(["node", str(step), str(i)], 7)
        if step == 0:
            if u != m.AMPLITUDE or v != 0:
                raise ValueError("incorrect initial mode")
            omega = math.sqrt(-a / u)
        predicted = m.predicted_state(n, dt, step)[0][-1]
        tip_error = max(tip_error, abs(u - predicted) / m.AMPLITUDE)
        for i in range(n):
            read(["element", str(step), str(i)], 5)
    if next(records, None) is not None:
        raise ValueError("unexpected trailing data")
    # Phase stays in the first half turn. Velocity has amplitude omega_h * U.
    numerical = math.atan2(-v / omega, u) / time
    expected_phase_rate = 2 * math.atan(expected_omega * dt / 2) / dt
    if (abs(omega / expected_omega - 1) > 1e-10
            or abs(numerical / expected_phase_rate - 1) > 1e-10
            or drift > 1e-10 or tip_error > 1e-10 or residual > 1e-6):
        raise ValueError(f"modal validation failed at n={n}, samples={samples}")
    return dict(elements=n, steps_per_period=samples, dt_s=dt,
                initial_omega_rad_s=omega, phase_rate_rad_s=numerical,
                space_error=omega / m.OMEGA - 1, time_error=1 - numerical / omega,
                max_energy_error=drift, max_residual_N=residual, max_tip_error=tip_error)


def study():
    rows = {}
    for key, pairs in (("space", [(n, 64) for n in (4, 8, 16, 32, 64)]),
                       ("time", [(16, k) for k in (16, 32, 64, 128, 256)])):
        series = []
        for n, samples in pairs:
            row = measure(n, samples)
            error = row[key + "_error"]
            if error <= 0:
                raise ValueError("unexpected sign of dispersion")
            if series:
                row["order"] = math.log2(series[-1][key + "_error"] / error)
                if abs(row["order"] - 2) > .05:
                    raise ValueError("unexpected convergence order")
            series.append(row)
        rows[key] = series
    files = [ROOT / "workspace.blood", *sorted(p for p in (ROOT / "src").iterdir() if p.suffix == ".blood" and p.is_file()),
             ROOT / "validation/mode.py", ROOT / "validation/measure.py"]
    return dict(period_s=m.PERIOD, omega_rad_s=m.OMEGA,
                model=dict(length_m=m.LENGTH, area_m2=m.AREA, young_Pa=m.YOUNG,
                           density_kg_m3=m.DENSITY, amplitude_m=m.AMPLITUDE),
                binary_sha256=hashlib.sha256(BINARY.read_bytes()).hexdigest(),
                sources={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in files}, **rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    args.json.write_text(json.dumps(study(), indent=2, allow_nan=False) + "\n")
