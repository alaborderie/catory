"""Validate the compact public (24, 32) recovery result. Standard library only."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

SCHEMA = "catory.thermal.stage4_recovery.point_24_32.v1"
ARCHIVE_SHA256 = "3b69646a5ee16b4725e8f57beb0d84b453b834a9f3f1e4f24b3895fba274a087"
STAGE1_ARCHIVE_SHA256 = "cd568b9021d5d5184806667a2df5b6b0d8fcd967e8b22a038dee9eb7ea2b9e0d"
SUPPLEMENT_CHECKPOINT_SHA256 = "4412aca884ed6b849e83ca75be992d2d21aa184d06171ca4eb893c3d1802991a"
HISTORICAL_REFERENCE = dict(
    kind="unpublished_archive",
    label="Stage 4 historical coupled archive (unpublished)",
    sha256=ARCHIVE_SHA256,
)
STAGE1_REFERENCE = dict(
    kind="unpublished_archive",
    label="Stage 1 multi-mode archive (unpublished)",
    sha256=STAGE1_ARCHIVE_SHA256,
)
CHECKPOINT_REFERENCE = dict(
    kind="unpublished_archive",
    label="Supplement raw (24, 32) checkpoint (unpublished)",
    sha256=SUPPLEMENT_CHECKPOINT_SHA256,
)
BINARY_PATH = "thermal/build/thermal"
BINARY_SHA256 = "fd2b41d9518b5b9a99edb0e9a6e6d977b2eeb6dcb9d944e5988931174544afe1"
STAGE4_TREE_SHA256 = "4cb8a736064b1e61032c12b88497413209cecdef14a9a8dc0c4911ffd9c1bcde"
THRESHOLDS = {
    "true_residual_rel": 1e-8,
    "max_energy_err": 1e-8,
    "max_flux_err": 1e-8,
    "max_reaction_err": 1e-8,
    "identity_max_abs_K": 1e-12,
    "cosine_gap": 1e-11,
}
PHYSICS = ("true_residual_rel", "max_energy_err", "max_flux_err", "max_reaction_err")
MODES = [[1, 1, 1, 100.0], [1, 2, 1, 40.0], [2, 1, 3, 25.0]]
POINT = dict(n=24, steps=32, dt=0.00125, t_end=0.04, modes_name="multi",
             modes=MODES, nodes=15625, elements=82944, free=12167)
END = 0.04
THREAD_TOL_K = 1e-10
TEMPORAL_BAND = (0.85, 1.15)
_HEX64 = re.compile(r"[0-9a-f]{64}")
_STEP_KEYS = ("step", "time_s", *PHYSICS, "identity_max_abs_K",
              "cos_space_time", "cos_law", "rel_l2_total", "rel_l2_space",
              "rel_l2_time")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value, label):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"nonfinite or invalid {label}")
    return float(value)


def _hex64(value, label):
    _require(isinstance(value, str) and _HEX64.fullmatch(value) is not None,
             f"invalid {label}")


def _public_safe(value):
    if isinstance(value, dict):
        for key, item in value.items():
            _require(isinstance(key, str), "non-string key")
            _public_safe(key)
            _public_safe(item)
    elif isinstance(value, list):
        for item in value:
            _public_safe(item)
    elif isinstance(value, str):
        _require(not value.startswith(("/home/", "/tmp/", "/Users/"))
                 and "/home/" not in value and "/tmp/" not in value
                 and "/Users/" not in value and "mcp:launch:" not in value
                 and not re.match(r"^t3-", value),
                 "private workspace reference in result")


def _check_step(row, step, dt):
    _require(isinstance(row, dict) and set(row) == set(_STEP_KEYS),
             f"invalid step row {step}")
    _require(type(row["step"]) is int and row["step"] == step, "wrong step index")
    _require(_finite(row["time_s"], "time_s") == step * dt, "wrong step time")
    for key in PHYSICS:
        value = _finite(row[key], key)
        _require(0 <= value <= THRESHOLDS[key], f"{key} threshold exceeded")
    identity = _finite(row["identity_max_abs_K"], "identity")
    _require(0 <= identity <= THRESHOLDS["identity_max_abs_K"],
             "identity threshold exceeded")
    direct = _finite(row["cos_space_time"], "cos_space_time")
    law = _finite(row["cos_law"], "cos_law")
    _require(abs(direct - law) <= THRESHOLDS["cosine_gap"], "cosine gap exceeded")
    for key in ("rel_l2_total", "rel_l2_space", "rel_l2_time"):
        _require(_finite(row[key], key) >= 0, "invalid relative norm")


def _reference(value, expected, *, extra=()):
    _require(isinstance(value, dict) and
             set(value) == {"kind", "label", "sha256", *extra},
             "invalid unpublished archive reference")
    _require(value["kind"] == "unpublished_archive" and
             value["label"] == expected["label"] and
             value["sha256"] == expected["sha256"],
             "wrong unpublished archive reference")


def _endpoint(record):
    _require(isinstance(record, dict) and set(record) == {
        "steps", "dt", "source", "checks", "tot", "space", "time",
        "cos_space_time", "cos_law", "cancellation_ratio",
        "cancellation_detected"}, "invalid temporal endpoint")
    _require(record["steps"] in (8, 32), "unexpected temporal endpoint")
    _require(_finite(record["dt"], "endpoint dt") == END / record["steps"],
             "wrong endpoint dt")
    checks = record["checks"]
    _require(isinstance(checks, dict) and set(checks) == set(PHYSICS),
             "invalid endpoint checks")
    for key in PHYSICS:
        value = _finite(checks[key], f"endpoint {key}")
        _require(0 <= value <= THRESHOLDS[key], "endpoint threshold exceeded")
    for key in ("tot", "space", "time"):
        norm = record[key]
        _require(isinstance(norm, dict) and set(norm) == {
            "rel_l2", "l2_all_K", "l2_interior_K", "max_abs_K"},
            f"invalid endpoint {key} norms")
        for field, value in norm.items():
            _require(_finite(value, f"{key}.{field}") >= 0,
                     "invalid endpoint relative norm")
    for key in ("cos_space_time", "cos_law"):
        _require(-1.0 <= _finite(record[key], key) <= 1.0,
                 "invalid endpoint cosine")
    _require(_finite(record["cancellation_ratio"], "cancellation_ratio") >= 0,
             "invalid cancellation ratio")
    _require(abs(record["cos_space_time"] - record["cos_law"]) <= 1e-11,
             "endpoint cosine gap exceeded")
    _require(isinstance(record["cancellation_detected"], bool),
             "invalid cancellation flag")
    return record


def validate(data):
    _require(isinstance(data, dict), "result must be an object")
    _public_safe(data)
    _require(data.get("schema") == SCHEMA, "wrong schema")
    _require(data.get("status") == "complete", "point is not complete")
    _require(data.get("supplement") == "stage4_recovery", "wrong supplement")

    archive = data.get("historical_archive", {})
    _reference(archive, HISTORICAL_REFERENCE, extra=("status",))
    _require(archive.get("status") == "partial", "historical archive must stay partial")
    campaign = data.get("campaign", {})
    _require(campaign == dict(planned_points=21, historical_archive_points=20,
                              supplement_points=1, complete_points=21,
                              historical_archive_status="partial"),
             "incomplete or inconsistent campaign coverage")

    provenance = data.get("provenance", {})
    _require(provenance.get("git_clean") is True and
             provenance.get("integrity_verified") is True and
             provenance.get("provenance_verified") is True, "provenance not verified")
    _require("git_revision" not in provenance,
             "public result must not carry a private git revision")
    _require(provenance.get("binary") == BINARY_PATH, "wrong binary path")
    for label in ("binary_sha256", "source_sha256"):
        _hex64(provenance.get(label), label)
    _require(provenance["binary_sha256"] == BINARY_SHA256, "wrong binary pin")
    for label in ("archive_sha256_before", "archive_sha256_after"):
        _require(provenance.get(label) == ARCHIVE_SHA256, "wrong archive gate")
    for label in ("stage4_tree_sha256", "stage4_tree_sha256_before",
                  "stage4_tree_sha256_after"):
        _require(provenance.get(label) == STAGE4_TREE_SHA256, "wrong tree gate")
    gates = provenance.get("gates")
    _require(isinstance(gates, dict) and gates and
             all(value is True for value in gates.values()),
             "provenance gate failed")
    _require(set(gates) == {"binary_sha256", "source_sha256", "lock", "git_revision",
                            "git_clean", "resources", "archive_sha256",
                            "stage4_tree", "reap"}, "incomplete provenance gates")

    _require(data.get("point") == POINT, "wrong point identity")
    _require(data.get("thresholds") == THRESHOLDS, "thresholds were altered")
    budgets = data.get("budgets", {})
    _require(budgets.get("total_s") == 120.0 and
             budgets.get("shutdown_reserve_s") == 5.0 and
             budgets.get("solve_s") == 20.0 and
             budgets.get("verify_s") == 60.0 and
             budgets.get("stdout_spool") == "regular_file",
             "unexpected pre-registered budgets")

    rows = data.get("steps")
    _require(isinstance(rows, list) and len(rows) == POINT["steps"],
             "incomplete step history")
    maxima = dict.fromkeys(PHYSICS, 0.0)
    identity_max = 0.0
    cosine_gap = 0.0
    for step, row in enumerate(rows, 1):
        _check_step(row, step, POINT["dt"])
        for key in PHYSICS:
            maxima[key] = max(maxima[key], row[key])
        identity_max = max(identity_max, row["identity_max_abs_K"])
        cosine_gap = max(cosine_gap, abs(row["cos_space_time"] - row["cos_law"]))
    acceptance = data.get("acceptance", {})
    _require(acceptance.get("steps_verified") == POINT["steps"],
             "wrong verified step count")
    _require(type(acceptance.get("iterations")) is int and
             acceptance["iterations"] > 0, "invalid iteration count")
    _require(acceptance.get("maxima") == maxima, "inconsistent maxima")
    _require(acceptance.get("identity_max_abs_K") == identity_max,
             "inconsistent identity maximum")
    _require(acceptance.get("max_cosine_gap") == cosine_gap,
             "inconsistent cosine gap")
    _require(acceptance.get("all_passed") is True, "acceptance not passed")

    final = data.get("final", {})
    last = rows[-1]
    _require(final.get("step") == last["step"] and
             final.get("time_s") == last["time_s"], "wrong final step")
    for key in PHYSICS:
        _require(final.get("checks", {}).get(key) == last[key],
                 "final check mismatch")
    _require(final.get("identity_max_abs_K") == last["identity_max_abs_K"],
             "final identity mismatch")
    _require(final.get("cos_space_time") == last["cos_space_time"] and
             final.get("cos_law") == last["cos_law"], "final cosine mismatch")
    for kind, key in (("tot", "rel_l2_total"), ("space", "rel_l2_space"),
                      ("time", "rel_l2_time")):
        _require(final.get(kind, {}).get("rel_l2") == last[key],
                 "final norm mismatch")
    for key in ("cancellation_ratio", "cancellation_detected"):
        _require(key in final, f"missing final {key}")

    slice_ = data.get("temporal_slice", {})
    _require(slice_.get("n") == 24 and slice_.get("complete") is True and
             slice_.get("grid") == [8, 32], "temporal slice incomplete")
    by_steps = {}
    for record in slice_.get("endpoints", []):
        _endpoint(record)
        _require(record["steps"] not in by_steps, "duplicate temporal endpoint")
        by_steps[record["steps"]] = record
    _require(set(by_steps) == {8, 32}, "missing temporal endpoint")
    coarse, fine = by_steps[8], by_steps[32]
    _reference(coarse.get("source"), STAGE1_REFERENCE)
    _reference(fine.get("source"), CHECKPOINT_REFERENCE)
    for key in PHYSICS:
        _require(fine["checks"][key] == last[key],
                 "fine endpoint check differs from last step")
    _require(fine["checks"]["true_residual_rel"] <=
             acceptance["maxima"]["true_residual_rel"],
             "fine endpoint residual exceeds maximum")
    _require(fine["tot"]["rel_l2"] == last["rel_l2_total"] and
             fine["space"]["rel_l2"] == last["rel_l2_space"] and
             fine["time"]["rel_l2"] == last["rel_l2_time"] and
             fine["cos_space_time"] == last["cos_space_time"] and
             fine["cos_law"] == last["cos_law"] and
             fine["cancellation_detected"] == final["cancellation_detected"] and
             fine["cancellation_ratio"] == final["cancellation_ratio"],
             "temporal endpoint disagrees with verified final step")

    orders = slice_.get("orders", {})
    _require(_finite(orders.get("dt_refinement"), "dt_refinement") == 4.0,
             "wrong dt refinement")
    recomputed = {}
    for kind in ("tot", "space", "time"):
        value = math.log(coarse[kind]["rel_l2"] / fine[kind]["rel_l2"]) / math.log(4.0)
        recomputed[f"{kind}.rel_l2"] = value
        _require(abs(_finite(orders.get(f"{kind}.rel_l2"), f"{kind} order") - value)
                 <= 1e-12, f"{kind} order mismatch")
    _require(orders.get("target_band_time_rel_l2") == list(TEMPORAL_BAND),
             "unexpected temporal target band")
    within = TEMPORAL_BAND[0] <= recomputed["time.rel_l2"] <= TEMPORAL_BAND[1]
    _require(orders.get("time_rel_l2_within_band") is within and within,
             "time order outside target band")

    threads = data.get("thread_invariance", {})
    _require(threads.get("CATORY_PARALLEL_MIN") == "0", "wrong parallel minimum")
    _require(threads.get("tolerance_K") == THREAD_TOL_K, "thread tolerance altered")
    shas = threads.get("stdout_sha256", {})
    _require(set(shas) == {"1", "2", "4"}, "missing thread output digest")
    for value in shas.values():
        _hex64(value, "thread stdout digest")
    max_diffs = threads.get("max_abs_temperature_diff_K", {})
    _require(set(max_diffs) == {"1_vs_2", "1_vs_4"},
             "missing thread temperature difference")
    for value in max_diffs.values():
        _require(0 <= _finite(value, "thread temperature difference") <= THREAD_TOL_K,
                 "thread temperature tolerance exceeded")
    same_12 = shas["1"] == shas["2"]
    same_14 = shas["1"] == shas["4"]
    all_same = shas["1"] == shas["2"] == shas["4"]
    _require(threads.get("stdout_byte_identical_1_2") is same_12 and
             threads.get("stdout_byte_identical_1_4") is same_14 and
             threads.get("stdout_byte_identical_all") is all_same,
             "thread stdout identity flags inconsistent")
    _require(threads.get("passed") is True, "thread invariance not passed")
    return dict(steps=len(rows), iterations=acceptance["iterations"],
                maxima=maxima, identity_max_abs_K=identity_max,
                max_cosine_gap=cosine_gap, orders=recomputed,
                stdout_byte_identical_all=all_same,
                max_thread_temperature_diff_K=max(max_diffs.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path,
                        help="compact result JSON (default: RESULT_24_32.json)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    data = json.loads(args.result.read_text(encoding="utf-8"))
    summary = validate(data)
    if args.json:
        print(json.dumps(summary, indent=2, allow_nan=False))
    else:
        print("OK: (24, 32) complete, 21/21, orders "
              f"time={summary['orders']['time.rel_l2']:.6f} "
              f"total={summary['orders']['tot.rel_l2']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
