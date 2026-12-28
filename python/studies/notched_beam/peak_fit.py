"""One-parameter peak fit on Ep134 and frozen checks on Ep235 and Ep121."""

import argparse
import json
import math
from pathlib import Path

import catory
from bending_path import simulate
from comparison import compare
from extract import extract


def run_case(record, gc, travel, *, binary, timeout, direct=True):
    return simulate(record, h=.01, width=.02, travel=travel, steps=20, gc=gc,
                    binary=binary, direct=direct, timeout=timeout,
                    unilateral=True, align_pad=True)


def fit(record, reference):
    """Use only the calibration peak. Keep the same dimensionless load path."""
    if any(item["specimen"] != "Ep134" or item["role"] != "calibration"
           for item in (record, reference)):
        raise ValueError("the peak fit is restricted to Ep134")
    forces = [row["force_N"] for row in reference["history"]]
    measured = [row[0] for row in record["samples"]]
    for series in (forces, measured):
        if (len(series) < 3 or not all(math.isfinite(x) for x in series)
                or max(series) <= max(0., series[0], series[-1])):
            raise ValueError("a positive interior peak is required")
    ratio = max(measured) / max(forces)
    parameters = dict(scale=ratio, gc_J_m2=reference["at2"][0] * ratio * ratio,
                      travel_m=reference["history"][-1]["travel_m"] * ratio)
    if not all(math.isfinite(x) and x > 0. for x in parameters.values()):
        raise ValueError("peak scaling outside the positive finite range")
    return parameters


def summarize(record, case):
    comparison = compare(record, case["history"])
    predicted = comparison["peaks"]["simulated"]
    measured = comparison["peaks"]["experimental"]
    out = dict(specimen=record["specimen"], role=record["role"], method=case["method"],
               solved=True,
               predicted_peak_N=predicted["force_N"], observed_peak_N=measured["force_N"],
               observed_cmod_at_peak_m=measured["cmod_m"],
               predicted_cmod_at_peak_m=predicted["cmod_m"],
               common_cmod_m=comparison["domain"]["cmod_m"],
               observed_peak_in_domain=measured["position_in_common_domain"],
               peak_at_boundary=case["peak_at_boundary"], metrics=comparison["metrics"])
    if not case["peak_at_boundary"]:
        out["relative_peak_error"] = predicted["force_N"] / measured["force_N"] - 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--binary")
    parser.add_argument("--pcg-large", action="store_true",
                        help="use PCG instead of the direct solver for Ep121")
    parser.add_argument("--timeout", type=float, default=900.)
    args = parser.parse_args()
    report = study(args.archive, args.binary, args.timeout, args.pcg_large)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if all(case["solved"] for case in report["cases"]) else 1


def study(archive, binary, timeout, pcg_large):
    settings = dict(binary=binary, timeout=timeout)
    calibration = extract(archive, "Ep134")
    reference = run_case(calibration, 100., .0001, **settings)
    parameters = fit(calibration, reference)
    checks = []
    for specimen in ("Ep134", "Ep235", "Ep121"):
        record = calibration if specimen == "Ep134" else extract(archive, specimen)
        direct = not (pcg_large and specimen == "Ep121")
        try:
            case = run_case(record, parameters["gc_J_m2"], parameters["travel_m"],
                            direct=direct, **settings)
        except catory.SolveFailed as error:
            if specimen == "Ep134":
                raise
            checks.append(dict(specimen=specimen, role=record["role"], solved=False,
                               method="direct" if direct else "pcg", failure=str(error)))
            continue
        checks.append(summarize(record, case))
    return dict(archive_sha256=calibration["archive_sha256"], parameters=parameters,
                cases=checks)


if __name__ == "__main__":
    raise SystemExit(main())
