"""Offline quantitative confrontation for the notched-beam study.

This script compares preserved Catory simulation outputs with locally
extracted experimental records for Ep121 and Ep235, keeping the Ep134
calibration separate.  It writes only cleaned aggregates: no experimental
samples, no nodal fields, no interpolated series and no raw history arrays.
It never runs a solver, never compiles, never downloads anything and never
modifies the preserved inputs.

Inputs are supplied explicitly on the command line.  The experimental archive
is read locally by ``extract.py`` and must match its pinned SHA-256.  The
reference simulation (Ep134 with Gc = 100 J/m2) is used to recompute the
calibration parameters from the Ep134 peak alone, then checked against the
preserved ``peak_fit.py`` report.  Control histories must use those frozen
parameters; they are never used to refit anything.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PYTHON_ROOT = STUDY.parent.parent
for _path in (STUDY, PYTHON_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from comparison import GRID_POINTS, _validate_record, compare  # noqa: E402
from extract import SHA256, SPECIMENS, extract  # noqa: E402

GEOMETRY_FIELDS = (
    "length", "height", "span", "thickness", "notch_width", "notch_depth")
EXPECTED_ROLES = {
    name: SPECIMENS[name][0] for name in SPECIMENS
}
CONTROL_SPECIMENS = ("Ep235", "Ep121")

ELL_M = 0.01
ETA = 1e-5
REFERENCE_GC_J_M2 = 100.0
REFERENCE_TRAVEL_M = 1e-4
REQUESTED_WIDTH_M = 0.02
PROTOCOL_H_M = 0.01
MECHANICAL_TOLERANCE = 1e-10
DAMAGE_TOLERANCE = 1e-9
PRE_PEAK_GAP_MAX = 1e-3
GLOBAL_GAP_MAX = 5e-2
FORCE_BALANCE_ABS_N = 1e-5
FORCE_BALANCE_REL = 1e-9
UNILATERAL_ABS_N = 1e-5
UNILATERAL_REL = 1e-9
WORK_ABS_TOL_J = 1e-9
WORK_REL_TOL = 1e-9
ELASTIC_ABS_TOL_J = 1e-9
ELASTIC_REL_TOL = 1e-8

FULL_HISTORY_FIELDS = (
    "force_N", "cmod_m", "travel_m", "left_N", "right_N",
    "tensile_pad_N", "max_damage", "pad_gap_m",
    "work_trapezoid_J", "elastic_J", "fracture_J", "work_gap_J",
    "mechanical_residual", "damage_residual", "force_imbalance_N")

GROUP_CONFIGURATIONS = ("Half-notched", "Fifth-notched", "Un-notched")
GROUP_README_MEMBER = "zenodo.24785838/README.md"
GROUP_DATA_PREFIX = "zenodo.24785838/Figures-B1-B2-B3/"
SPECIMEN_GROUP = {
    "Ep134": ("Half-notched", 3),
    "Ep235": ("Half-notched", 3),
    "Ep121": ("Half-notched", 2),
}
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _require_sha256(value, label):
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a full lowercase SHA-256 hex digest")
    return value


def _group_key(configuration, size_index):
    slug = configuration.lower().replace("-", "_")
    return f"{slug}_n{int(size_index)}"


def _distribution(values, label):
    if len(values) < 2:
        raise ValueError(f"{label} requires at least two values for a sample "
                         "standard deviation")
    count = len(values)
    mean = math.fsum(values) / count
    variance = math.fsum((value - mean) ** 2 for value in values) / (
        count - 1)
    standard_deviation = math.sqrt(variance)
    return {
        "count": count,
        "minimum": min(values),
        "maximum": max(values),
        "range": max(values) - min(values),
        "mean": mean,
        "sample_standard_deviation": standard_deviation,
        "sample_standard_deviation_denominator": "n-1",
        "coefficient_of_variation": (
            standard_deviation / mean if mean != 0.0 else None),
    }


def parse_group_members(readme_text):
    """Parse the archive's configuration-by-size correspondence table."""
    configurations = None
    groups = []
    for raw_line in readme_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) < 4:
            continue
        if cells[0].lower().startswith("size index"):
            parsed = [re.match(r"^(Half-notched|Fifth-notched|Un-notched)\b",
                               cell) for cell in cells[1:]]
            if any(match is None for match in parsed):
                continue
            configurations = [match.group(1) for match in parsed]
            if tuple(configurations) != GROUP_CONFIGURATIONS:
                raise ValueError("archive group table configurations differ "
                                 "from the documented order")
            continue
        match = re.match(r"^n\s*=\s*(\d+)$", cells[0])
        if match is None or configurations is None:
            continue
        size_index = int(match.group(1))
        members_by_config = cells[1:1 + len(configurations)]
        for configuration, cell in zip(configurations, members_by_config):
            members = [item.strip() for item in cell.split(",") if item.strip()]
            if len(members) < 2:
                raise ValueError("archive group table has a group with fewer "
                                 "than two members")
            if any(not re.fullmatch(r"Ep\d+", member) for member in members):
                raise ValueError("archive group table has an invalid specimen "
                                 "identifier")
            if len(set(members)) != len(members):
                raise ValueError("archive group table has duplicate members")
            groups.append({
                "key": _group_key(configuration, size_index),
                "configuration": configuration,
                "size_index": size_index,
                "members": members,
            })
    expected = {(configuration, size)
                for configuration in GROUP_CONFIGURATIONS
                for size in (1, 2, 3, 4)}
    actual = {(group["configuration"], group["size_index"])
              for group in groups}
    if configurations is None or actual != expected or len(groups) != 12:
        raise ValueError("archive group table must define the 12 "
                         "configuration-by-size groups")
    all_members = [member for group in groups for member in group["members"]]
    if len(set(all_members)) != len(all_members):
        raise ValueError("archive group table assigns a specimen twice")
    return groups


def _parse_individual_peak(data_text, label):
    rows = []
    for line_number, raw_line in enumerate(data_text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"{label}: malformed acquisition line")
        try:
            force_kn = float(parts[0])
            cmod_mm = float(parts[2])
        except ValueError as exc:
            raise ValueError(f"{label}: non-numeric acquisition line") from exc
        if not (math.isfinite(force_kn) and math.isfinite(cmod_mm)):
            raise ValueError(f"{label}: non-finite acquisition value")
        # Columns are force kN, machine travel mm, CMOD mm, time s.
        rows.append((force_kn * 1000.0, cmod_mm / 1000.0, line_number))
    if len(rows) < 2:
        raise ValueError(f"{label}: fewer than two acquisition rows")
    best = 0
    for index in range(1, len(rows)):
        if rows[index][0] > rows[best][0]:
            best = index
    return rows[best][0], rows[best][1]


def compute_group_dispersion(groups, file_reader):
    """Return (public groups, member-to-group map) from archive contents."""
    public_groups = []
    member_to_group = {}
    for group in groups:
        peaks_force = []
        peaks_cmod = []
        for member in group["members"]:
            member_name = f"{GROUP_DATA_PREFIX}{group['configuration']}_" \
                          f"{member}.txt"
            raw = file_reader(member_name)
            if isinstance(raw, bytes):
                text = raw.decode("ascii")
            else:
                text = raw
            force, cmod = _parse_individual_peak(
                text, f"{group['key']}/{member}")
            peaks_force.append(force)
            peaks_cmod.append(cmod)
            member_to_group[member] = group["key"]
        public_groups.append({
            "key": group["key"],
            "configuration": group["configuration"],
            "size_index": group["size_index"],
            "n_specimens": len(peaks_force),
            "peak_force_N": _distribution(
                peaks_force, f"{group['key']} peak force"),
            "peak_cmod_m": _distribution(
                peaks_cmod, f"{group['key']} peak CMOD"),
        })
    return public_groups, member_to_group


def _dispersion_document(public_groups, member_to_group):
    return {
        "archive_sha256": SHA256,
        "units": {
            "peak_force": "N",
            "peak_cmod": "m",
            "coefficient_of_variation": "1",
        },
        "criteria": {
            "grouping":
                "12 configuration-by-size-index groups from the archive "
                "README section 3 correspondence table; no pooling across "
                "groups",
            "peak_definition":
                "maximum raw observed force in acquisition order, first "
                "occurrence on tie; no self-weight, sign, tare or smoothing "
                "correction",
            "sample_standard_deviation":
                "sqrt(sum((x - mean)^2) / (n - 1)); denominator n-1",
            "coefficient_of_variation":
                "sample_standard_deviation / arithmetic_mean",
            "minimum_count":
                "groups of 2 to 5 specimens; n=2 sample standard deviations "
                "are descriptive only",
            "comparability_limits":
                "Members share the archive group's nominal configuration and "
                "size index, but can differ in batch, measured dimensions, "
                "age and loading rate as documented in the archive README. "
                "This is between-specimen scatter, not same-specimen "
                "repeatability, instrumental uncertainty or pure material "
                "variability.",
            "envelope_interpretation":
                "For the four n=2 groups, minimum and maximum coincide with "
                "the two individual specimen peaks and peak CMODs; for n>2 "
                "groups they are the two extreme individual values. No "
                "individual curves are published and the dispersion block "
                "stores only unlabelled envelopes and group aggregates with "
                "no explicit specimen-to-value table. However, target "
                "specimens Ep134 and Ep235 belong to half_notched_n3 (n=2), "
                "and their nominal peaks appear in the calibration/control "
                "sections of this same report, so those two values are "
                "identifiable there as the group minimum and maximum.",
            "individual_curves_published": False,
            "explicit_specimen_to_value_mapping_table_stored": False,
            "n2_individual_values_published_as_min_max": True,
            "target_n2_values_identifiable_from_calibration_controls": True,
        },
        "groups": public_groups,
        "member_to_group": member_to_group,
    }


def archive_group_dispersion(archive_path):
    """Verify the Zenodo archive and compute aggregate group dispersion."""
    raw = Path(archive_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected Zenodo archive SHA-256")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        readme = archive.read(GROUP_README_MEMBER).decode("utf-8")
        groups = parse_group_members(readme)
        public, member_map = compute_group_dispersion(
            groups, archive.read)
    return _dispersion_document(public, member_map)


PROVENANCE_SCHEMA = "catory-notched-beam-uncertainty-provenance-1"
PROVENANCE_PATH = HERE / "provenance.json"
PROVENANCE_EXTERNAL_KEYS = (
    "Ep134-reference", "fit-report", "Ep134-calibration",
    "Ep235-h10-direct", "Ep121-h10-direct", "Ep121-h10-pcg",
    "Ep121-h20-direct", "Ep121-h15-direct", "Ep121-h12p5-direct",
    "Ep121-h10-refined28-direct",
)
PROVENANCE_COMMITTED_KEYS = ("Ep121-h8-direct",)
PROVENANCE_REQUIRED_KEYS = PROVENANCE_EXTERNAL_KEYS + PROVENANCE_COMMITTED_KEYS


def validate_provenance_manifest(document):
    if not isinstance(document, dict):
        raise ValueError("provenance manifest must be a JSON object")
    if set(document) != {"schema", "note", "archive_sha256", "inputs"}:
        raise ValueError("provenance manifest has unexpected top-level fields")
    if document.get("schema") != PROVENANCE_SCHEMA:
        raise ValueError("provenance manifest schema mismatch")
    if document.get("archive_sha256") != SHA256:
        raise ValueError("provenance manifest archive SHA-256 mismatch")
    if not isinstance(document.get("note"), str) or not document["note"]:
        raise ValueError("provenance manifest note missing")
    inputs = document.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("provenance manifest inputs must be a dict")
    missing = set(PROVENANCE_REQUIRED_KEYS) - set(inputs)
    if missing:
        raise ValueError(
            "provenance manifest missing inputs: "
            + ", ".join(sorted(missing)))
    unknown = set(inputs) - set(PROVENANCE_REQUIRED_KEYS)
    if unknown:
        raise ValueError(
            "provenance manifest has unexpected inputs: "
            + ", ".join(sorted(unknown)))
    for key in PROVENANCE_REQUIRED_KEYS:
        entry = inputs[key]
        if not isinstance(entry, dict):
            raise ValueError(f"provenance input {key} must be a dict")
        expected_kind = ("committed_in_repository"
                         if key in PROVENANCE_COMMITTED_KEYS
                         else "preserved_external")
        allowed = {"role", "kind", "sha256", "solver_sha256"}
        if key in PROVENANCE_COMMITTED_KEYS:
            allowed.add("input_sha256")
        if set(entry) != allowed:
            raise ValueError(
                f"provenance input {key} has unexpected fields")
        if entry.get("kind") != expected_kind:
            raise ValueError(f"provenance input {key} has wrong kind")
        if not isinstance(entry.get("role"), str) or not entry["role"]:
            raise ValueError(f"provenance input {key} role missing")
        _require_sha256(entry.get("sha256"), f"provenance {key}.sha256")
        _require_sha256(entry.get("solver_sha256"),
                        f"provenance {key}.solver_sha256")
        if key in PROVENANCE_COMMITTED_KEYS:
            _require_sha256(entry.get("input_sha256"),
                            f"provenance {key}.input_sha256")
    return document


def load_provenance(path=PROVENANCE_PATH):
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read provenance manifest: {path}") from exc
    return validate_provenance_manifest(document)


def verify_input_provenance(manifest, key, path):
    if not isinstance(manifest, dict) or "inputs" not in manifest:
        raise ValueError("provenance manifest must be validated first")
    entry = manifest["inputs"].get(key)
    if entry is None:
        raise ValueError(f"{key}: input key absent from provenance manifest")
    actual = _sha256_file(path)
    if actual != entry["sha256"]:
        raise ValueError(
            f"{key}: input file SHA-256 differs from provenance manifest")
    return entry


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _close(first, second, abs_tol, rel_tol=0.0):
    scale = max(abs(first), abs(second))
    return abs(first - second) <= max(abs_tol, rel_tol * scale)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record_digest(record):
    """Canonical fingerprint of the extracted SI record, not its samples."""
    key = {
        name: record[name] for name in (
            "source", "archive_sha256", "member", "specimen", "role",
            "self_weight_corrected", "geometry_m", "nominal_dimensions",
            "columns", "samples")
    }
    raw = json.dumps(
        key, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _expected_geometry(specimen):
    _role, length, height, span, thickness, depth, _count = SPECIMENS[specimen]
    return {
        "length": length / 1000.0,
        "height": height / 1000.0,
        "span": span / 1000.0,
        "thickness": thickness / 1000.0,
        "notch_width": 0.002,
        "notch_depth": depth / 1000.0,
    }


def validate_extracted_record(record, specimen):
    """Check metadata identity and geometry without altering the record."""
    metadata, force, _travel, _cmod, _time = _validate_record(record)
    if specimen not in SPECIMENS:
        raise ValueError(f"unsupported specimen: {specimen!r}")
    if metadata["specimen"] != specimen:
        raise ValueError(
            f"record specimen {metadata['specimen']!r} does not match {specimen!r}")
    expected_role = EXPECTED_ROLES[specimen]
    if metadata["role"] != expected_role:
        raise ValueError(
            f"record role {metadata['role']!r} does not match {expected_role!r}")
    if metadata["archive_sha256"] != SHA256:
        raise ValueError("record archive_sha256 does not match pinned archive")
    expected_geometry = _expected_geometry(specimen)
    for key in GEOMETRY_FIELDS:
        actual = metadata["geometry_m"][key]
        if not _close(actual, expected_geometry[key], 0.0, 1e-12):
            raise ValueError(f"record geometry field {key} does not match")
    if not all(math.isfinite(value) for value in force):
        raise ValueError("record forces must be finite")
    return metadata


def _validate_geometry(case_geometry, expected_geometry, label):
    if not isinstance(case_geometry, dict):
        raise ValueError(f"{label}: geometry_m must be a dict")
    for key in GEOMETRY_FIELDS:
        if key not in case_geometry:
            raise ValueError(f"{label}: geometry_m missing {key}")
        actual = _finite(case_geometry[key], f"{label}: geometry_m[{key}]")
        if not _close(actual, expected_geometry[key], 0.0, 1e-12):
            raise ValueError(f"{label}: geometry_m[{key}] does not match record")


def _validate_at2(case, gc, label):
    at2 = case.get("at2")
    if not isinstance(at2, (list, tuple)) or len(at2) != 3:
        raise ValueError(f"{label}: at2 must contain [Gc, ell, eta]")
    values = [_finite(value, f"{label}: at2[{index}]")
              for index, value in enumerate(at2)]
    if any(value <= 0.0 for value in values):
        raise ValueError(f"{label}: at2 values must be positive")
    if not _close(values[0], gc, 0.0, 1e-12):
        raise ValueError(f"{label}: Gc differs from the Ep134 calibration")
    if not _close(values[1], ELL_M, 0.0, 1e-12):
        raise ValueError(f"{label}: ell differs from the frozen protocol")
    if not _close(values[2], ETA, 0.0, 1e-12):
        raise ValueError(f"{label}: eta differs from the frozen protocol")
    return tuple(values)


def _gap_tolerance(*values):
    scale = max((abs(value) for value in values), default=0.0)
    return max(WORK_ABS_TOL_J, WORK_REL_TOL * max(1.0, scale))


def _validate_full_history(case, expected_travel, label):
    history = case.get("history")
    if not isinstance(history, (list, tuple)) or len(history) < 2:
        raise ValueError(f"{label}: history must contain at least two rows")
    rows = []
    previous_travel = None
    previous_damage = None
    cumulative_work = 0.0
    previous_force = 0.0
    previous_step_travel = 0.0
    for index, raw in enumerate(history):
        if not isinstance(raw, dict):
            raise ValueError(f"{label}: history[{index}] must be a dict")
        for field in FULL_HISTORY_FIELDS:
            if field not in raw:
                raise ValueError(
                    f"{label}: history[{index}] missing field {field}")
        row = {}
        for field in ("force_N", "cmod_m", "travel_m", "left_N", "right_N",
                      "tensile_pad_N", "max_damage", "work_trapezoid_J",
                      "elastic_J", "fracture_J", "work_gap_J",
                      "mechanical_residual", "damage_residual",
                      "force_imbalance_N"):
            row[field] = _finite(
                raw[field], f"{label}: history[{index}].{field}")
        travel = row["travel_m"]
        if travel <= 0.0:
            raise ValueError(f"{label}: history[{index}] travel must be positive")
        if previous_travel is not None and travel <= previous_travel:
            raise ValueError(
                f"{label}: history[{index}] travel must strictly increase")
        if row["mechanical_residual"] < 0.0 or row["damage_residual"] < 0.0:
            raise ValueError(f"{label}: history[{index}] residuals must be "
                             "nonnegative")
        for field in ("work_trapezoid_J", "elastic_J", "fracture_J"):
            if row[field] < 0.0:
                raise ValueError(
                    f"{label}: history[{index}].{field} must be nonnegative")
        if not 0.0 <= row["max_damage"] <= 1.0:
            raise ValueError(f"{label}: history[{index}] damage outside [0, 1]")
        if previous_damage is not None and row["max_damage"] + 1e-12 < previous_damage:
            raise ValueError(f"{label}: history[{index}] max_damage decreases")
        if row["tensile_pad_N"] < -1e-9:
            raise ValueError(f"{label}: history[{index}] negative tensile pad")
        gaps = raw["pad_gap_m"]
        if isinstance(gaps, (list, tuple)):
            if not gaps:
                raise ValueError(f"{label}: history[{index}] empty pad_gap_m")
            gap_values = [
                _finite(value, f"{label}: history[{index}].pad_gap_m[{j}]")
                for j, value in enumerate(gaps)]
        else:
            gap_values = [_finite(gaps, f"{label}: history[{index}].pad_gap_m")]
        if min(gap_values) < -1e-9:
            raise ValueError(f"{label}: history[{index}] negative pad gap")
        row["min_pad_gap_m"] = min(gap_values)
        stored = row["elastic_J"] + row["fracture_J"]
        recomputed_gap = (row["work_trapezoid_J"] - row["elastic_J"]
                          - row["fracture_J"])
        tolerance = _gap_tolerance(
            row["work_trapezoid_J"], row["elastic_J"], row["fracture_J"])
        if abs(row["work_gap_J"] - recomputed_gap) > tolerance:
            raise ValueError(
                f"{label}: history[{index}] work_gap identity is inconsistent")
        elastic_reference = 0.5 * row["force_N"] * row["travel_m"]
        elastic_tolerance = max(
            ELASTIC_ABS_TOL_J, ELASTIC_REL_TOL * abs(row["elastic_J"]))
        if abs(row["elastic_J"] - elastic_reference) > elastic_tolerance:
            raise ValueError(
                f"{label}: history[{index}] elastic energy identity is "
                "inconsistent")
        cumulative_work += (previous_force + row["force_N"]) * (
            travel - previous_step_travel) / 2.0
        if abs(cumulative_work - row["work_trapezoid_J"]) > _gap_tolerance(
                cumulative_work, row["work_trapezoid_J"]):
            raise ValueError(
                f"{label}: history[{index}] trapezoidal work is inconsistent")
        if "gap_rel_stored" in raw and stored > 0.0:
            declared = _finite(
                raw["gap_rel_stored"],
                f"{label}: history[{index}].gap_rel_stored")
            if abs(declared - row["work_gap_J"] / stored) > 1e-8:
                raise ValueError(
                    f"{label}: history[{index}] gap_rel_stored is inconsistent")
        row["_stored_J"] = stored
        rows.append(row)
        previous_travel = travel
        previous_force = row["force_N"]
        previous_step_travel = travel
        previous_damage = row["max_damage"]
    if not _close(rows[-1]["travel_m"], expected_travel, 0.0, 1e-12):
        raise ValueError(f"{label}: final travel differs from calibration")
    return rows


def _validate_h8_direct(data, expected_travel, label):
    if data.get("level") != "h-0.008":
        raise ValueError(f"{label}: expected h8 level h-0.008")
    if data.get("solver") != "plane --direct":
        raise ValueError(f"{label}: expected plane --direct solver")
    for field in ("solver_sha256", "input_sha256"):
        _require_sha256(data.get(field), f"{label}.{field}")
    if data.get("fractions_exact_frozen_grid") is not True:
        raise ValueError(f"{label}: h8 fractions are not the frozen grid")
    if data.get("model_roundtrip_exact") is not True:
        raise ValueError(f"{label}: h8 model roundtrip not exact")
    if data.get("strict_at2_parser_and_final_balance") != "PASS":
        raise ValueError(f"{label}: h8 strict parser/balance failed")
    if data.get("mesh_refinement_validate_case") != "PASS":
        raise ValueError(f"{label}: h8 mesh validation failed")
    if data.get("irreversible_node_by_node") is not True:
        raise ValueError(f"{label}: h8 irreversibility not declared")
    final_travel = _finite(data.get("final_travel_m"),
                           f"{label}.final_travel_m")
    if not _close(final_travel, expected_travel, 0.0, 1e-12):
        raise ValueError(f"{label}: h8 final travel differs from calibration")
    fractions = data.get("fractions")
    expected_fractions = [index / 20.0 for index in range(1, 21)]
    if (not isinstance(fractions, list)
            or len(fractions) != 20
            or any(not _close(_finite(value, f"{label}.fractions[{i}]"),
                              expected, 0.0, 1e-12)
                   for i, (value, expected) in enumerate(
                       zip(fractions, expected_fractions)))):
        raise ValueError(f"{label}: h8 fraction grid is not 0.05..1.00")
    steps = data.get("per_step")
    if not isinstance(steps, list) or len(steps) != 20:
        raise ValueError(f"{label}: h8 per_step must contain 20 rows")
    max_tensile = _finite(data.get("max_tensile_pad_N"),
                          f"{label}.max_tensile_pad_N")
    min_gap = _finite(data.get("min_pad_gap_m"), f"{label}.min_pad_gap_m")
    max_imbalance = _finite(data.get("max_abs_force_imbalance_N"),
                            f"{label}.max_abs_force_imbalance_N")
    if max_tensile < 0.0 or min_gap < -1e-9 or max_imbalance < 0.0:
        raise ValueError(f"{label}: invalid h8 unilateral/balance aggregate")
    rows = []
    history = []
    cumulative_work = 0.0
    previous_force = 0.0
    previous_travel = 0.0
    previous_damage = None
    for index, raw in enumerate(steps):
        if not isinstance(raw, dict):
            raise ValueError(f"{label}: per_step[{index}] must be a dict")
        if raw.get("step") != index + 1:
            raise ValueError(f"{label}: per_step[{index}] wrong step index")
        fraction = _finite(raw.get("fraction"),
                           f"{label}: per_step[{index}].fraction")
        if not _close(fraction, expected_fractions[index], 0.0, 1e-12):
            raise ValueError(f"{label}: per_step[{index}] wrong fraction")
        row = {"fraction": fraction}
        for field in ("force_N", "cmod_m", "mechanical_residual",
                      "damage_residual", "elastic_J", "fracture_J",
                      "work_trapezoid_J", "work_gap_J", "max_damage"):
            row[field] = _finite(
                raw.get(field), f"{label}: per_step[{index}].{field}")
        row["travel_m"] = fraction * final_travel
        if row["mechanical_residual"] < 0.0 or row["damage_residual"] < 0.0:
            raise ValueError(f"{label}: per_step[{index}] negative residual")
        for field in ("elastic_J", "fracture_J", "work_trapezoid_J"):
            if row[field] < 0.0:
                raise ValueError(f"{label}: per_step[{index}].{field} negative")
        if not 0.0 <= row["max_damage"] <= 1.0:
            raise ValueError(f"{label}: per_step[{index}] damage outside [0,1]")
        if previous_damage is not None and row["max_damage"] + 1e-12 < previous_damage:
            raise ValueError(f"{label}: per_step[{index}] max_damage decreases")
        recomputed_gap = (row["work_trapezoid_J"] - row["elastic_J"]
                          - row["fracture_J"])
        if abs(row["work_gap_J"] - recomputed_gap) > _gap_tolerance(
                row["work_trapezoid_J"], row["elastic_J"], row["fracture_J"]):
            raise ValueError(f"{label}: per_step[{index}] work_gap inconsistent")
        elastic_reference = 0.5 * row["force_N"] * row["travel_m"]
        elastic_tolerance = max(
            ELASTIC_ABS_TOL_J, ELASTIC_REL_TOL * abs(row["elastic_J"]))
        if abs(row["elastic_J"] - elastic_reference) > elastic_tolerance:
            raise ValueError(
                f"{label}: per_step[{index}] elastic energy inconsistent")
        cumulative_work += (previous_force + row["force_N"]) * (
            row["travel_m"] - previous_travel) / 2.0
        if abs(cumulative_work - row["work_trapezoid_J"]) > _gap_tolerance(
                cumulative_work, row["work_trapezoid_J"]):
            raise ValueError(
                f"{label}: per_step[{index}] trapezoidal work inconsistent")
        stored = row["elastic_J"] + row["fracture_J"]
        if "gap_rel_stored" in raw and stored > 0.0:
            declared = _finite(raw["gap_rel_stored"],
                               f"{label}: per_step[{index}].gap_rel_stored")
            if abs(declared - row["work_gap_J"] / stored) > 1e-8:
                raise ValueError(
                    f"{label}: per_step[{index}] gap_rel_stored inconsistent")
        row["_stored_J"] = stored
        rows.append(row)
        history.append({
            "force_N": row["force_N"], "cmod_m": row["cmod_m"],
            "travel_m": row["travel_m"]})
        previous_force = row["force_N"]
        previous_travel = row["travel_m"]
        previous_damage = row["max_damage"]
    extras = {
        "max_tensile_pad_N": max_tensile,
        "min_pad_gap_m": min_gap,
        "max_abs_force_imbalance_N": max_imbalance,
        "irreversible": True,
        "force_balance_checked_by_source": True,
    }
    return history, rows, extras, final_travel


def _validate_full_case(data, record, calibration, label, method=None, h_m=None):
    metadata = record
    specimen = metadata["specimen"]
    if not isinstance(data, dict):
        raise ValueError(f"{label}: case must be a JSON object")
    if data.get("specimen") != specimen:
        raise ValueError(
            f"{label}: case specimen {data.get('specimen')!r} != {specimen!r}")
    if data.get("role") != metadata["role"]:
        raise ValueError(
            f"{label}: case role {data.get('role')!r} != {metadata['role']!r}")
    _validate_geometry(data.get("geometry_m"), metadata["geometry_m"], label)
    if data.get("spectral") is not True:
        raise ValueError(f"{label}: spectral must be true")
    if data.get("bilateral_loading") is not False:
        raise ValueError(f"{label}: bilateral_loading must be false")
    case_method = data.get("method")
    if case_method not in ("direct", "pcg"):
        raise ValueError(f"{label}: unsupported method {case_method!r}")
    if method is not None and case_method != method:
        raise ValueError(f"{label}: expected method {method!r}")
    width = _finite(data.get("requested_width_m"),
                    f"{label}.requested_width_m")
    if not _close(width, REQUESTED_WIDTH_M, 0.0, 1e-12):
        raise ValueError(f"{label}: requested width differs from frozen protocol")
    case_h = _finite(data.get("h_m"), f"{label}.h_m")
    if case_h <= 0.0:
        raise ValueError(f"{label}: h_m must be positive")
    if h_m is not None and not _close(case_h, h_m, 0.0, 1e-12):
        raise ValueError(f"{label}: h_m differs from expected level")
    _validate_at2(data, calibration["gc_J_m2"], label)
    rows = _validate_full_history(data, calibration["travel_m"], label)
    history = [{"force_N": row["force_N"], "cmod_m": row["cmod_m"],
                "travel_m": row["travel_m"]} for row in rows]
    return {
        "specimen": specimen, "role": data["role"], "method": case_method,
        "h_m": case_h, "n_steps": len(rows), "rows": rows,
        "history": history, "source_format": "full_simulation_json",
        "extras": None,
    }


def _validate_reference(data, record, label="reference"):
    if not isinstance(data, dict):
        raise ValueError(f"{label}: case must be a JSON object")
    if data.get("specimen") != "Ep134" or data.get("role") != "calibration":
        raise ValueError(f"{label}: reference must be the Ep134 calibration")
    _validate_geometry(data.get("geometry_m"), record["geometry_m"], label)
    if data.get("spectral") is not True:
        raise ValueError(f"{label}: spectral must be true")
    if data.get("bilateral_loading") is not False:
        raise ValueError(f"{label}: bilateral_loading must be false")
    if data.get("method") != "direct":
        raise ValueError(f"{label}: reference method must be direct")
    width = _finite(data.get("requested_width_m"),
                    f"{label}.requested_width_m")
    if not _close(width, REQUESTED_WIDTH_M, 0.0, 1e-12):
        raise ValueError(f"{label}: requested width differs from protocol")
    h_value = _finite(data.get("h_m"), f"{label}.h_m")
    if not _close(h_value, PROTOCOL_H_M, 0.0, 1e-12):
        raise ValueError(f"{label}: reference h must be 0.01 m")
    at2 = data.get("at2")
    if not isinstance(at2, (list, tuple)) or len(at2) != 3:
        raise ValueError(f"{label}: at2 must contain [Gc, ell, eta]")
    values = [_finite(value, f"{label}.at2[{index}]")
              for index, value in enumerate(at2)]
    if not _close(values[0], REFERENCE_GC_J_M2, 0.0, 1e-12):
        raise ValueError(f"{label}: reference Gc must be 100 J/m2")
    if not _close(values[1], ELL_M, 0.0, 1e-12):
        raise ValueError(f"{label}: reference ell differs")
    if not _close(values[2], ETA, 0.0, 1e-12):
        raise ValueError(f"{label}: reference eta differs")
    rows = _validate_full_history(data, REFERENCE_TRAVEL_M, label)
    if len(rows) != 20:
        raise ValueError(f"{label}: reference must have 20 load steps")
    for index, row in enumerate(rows):
        expected = REFERENCE_TRAVEL_M * (index + 1) / 20.0
        if not _close(row["travel_m"], expected, 0.0, 1e-12):
            raise ValueError(f"{label}: reference travel grid is not uniform")
    history = [{"force_N": row["force_N"], "cmod_m": row["cmod_m"],
                "travel_m": row["travel_m"]} for row in rows]
    return history


def _recompute_calibration(record, reference_history):
    measured = [row[0] for row in record["samples"]]
    forces = [row["force_N"] for row in reference_history]
    measured_peak = max(measured)
    reference_peak = max(forces)
    if measured_peak <= 0.0 or reference_peak <= 0.0:
        raise ValueError("calibration peaks must be positive")
    scale = measured_peak / reference_peak
    gc = REFERENCE_GC_J_M2 * scale * scale
    travel = reference_history[-1]["travel_m"] * scale
    if not all(math.isfinite(value) and value > 0.0
               for value in (scale, gc, travel)):
        raise ValueError("calibration parameters are not positive finite")
    return {
        "scale": scale, "gc_J_m2": gc, "travel_m": travel,
        "calibration_specimen": "Ep134",
        "measured_peak_N": measured_peak,
        "reference_peak_N": reference_peak,
        "reference_gc_J_m2": REFERENCE_GC_J_M2,
    }


def _validate_fit_report(fit, calibration):
    if not isinstance(fit, dict):
        raise ValueError("fit report must be a JSON object")
    if fit.get("archive_sha256") != SHA256:
        raise ValueError("fit report archive_sha256 does not match archive")
    parameters = fit.get("parameters")
    if not isinstance(parameters, dict):
        raise ValueError("fit report parameters must be a dict")
    for key in ("scale", "gc_J_m2", "travel_m"):
        if key not in parameters:
            raise ValueError(f"fit report missing parameter {key}")
        value = _finite(parameters[key], f"fit.parameters.{key}")
        if value <= 0.0:
            raise ValueError(f"fit parameter {key} must be positive")
        if not _close(value, calibration[key], 0.0, 1e-12):
            raise ValueError(
                f"fit report parameter {key} differs from Ep134 recomputation")
    cases = fit.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("fit report cases must be a non-empty list")
    calibration_cases = [
        case for case in cases
        if isinstance(case, dict) and case.get("specimen") == "Ep134"
    ]
    if len(calibration_cases) != 1:
        raise ValueError("fit report must contain exactly one Ep134 case")
    case = calibration_cases[0]
    if case.get("role") != "calibration" or case.get("solved") is not True:
        raise ValueError("fit report Ep134 case must be solved calibration")
    predicted = _finite(case.get("predicted_peak_N"),
                        "fit Ep134 predicted_peak_N")
    observed = _finite(case.get("observed_peak_N"),
                       "fit Ep134 observed_peak_N")
    if not _close(observed, calibration["measured_peak_N"], 0.0, 1e-12):
        raise ValueError("fit report observed Ep134 peak differs from record")
    if not _close(predicted, observed, 0.0, 1e-9):
        raise ValueError("fit report Ep134 predicted peak differs from fit")


def _peak_index(rows):
    best = 0
    for index in range(1, len(rows)):
        if rows[index]["force_N"] > rows[best]["force_N"]:
            best = index
    return best


def _diagnostics(rows, final_travel, extras):
    peak_index = _peak_index(rows)
    peak_fraction = (rows[peak_index]["travel_m"] / final_travel
                     if final_travel > 0 else 0.0)
    gaps = []
    for row in rows:
        stored = row["elastic_J"] + row["fracture_J"]
        relative = row["work_gap_J"] / stored if stored > 0.0 else 0.0
        gaps.append(relative)
    abs_gaps = [abs(value) for value in gaps]
    pre_abs = abs_gaps[:peak_index + 1]
    max_pre = max(pre_abs)
    pre_index = pre_abs.index(max_pre)
    max_all = max(abs_gaps)
    all_index = abs_gaps.index(max_all)
    max_mechanical = max(row["mechanical_residual"] for row in rows)
    max_damage = max(row["damage_residual"] for row in rows)
    if extras is None:
        max_imbalance = 0.0
        max_tensile = 0.0
        min_gap = 0.0
        force_balance_ok = True
        tensile_ok = True
        min_gap_ok = True
        for row in rows:
            force = row["force_N"]
            imbalance = abs(force - row["left_N"] - row["right_N"])
            max_imbalance = max(max_imbalance, abs(row["force_imbalance_N"]))
            allowed = max(FORCE_BALANCE_ABS_N,
                          FORCE_BALANCE_REL * max(
                              abs(row["force_N"]), abs(row["left_N"]),
                              abs(row["right_N"])))
            if (imbalance > allowed
                    or abs(row["force_imbalance_N"]) > allowed):
                force_balance_ok = False
            allowed_pad = max(UNILATERAL_ABS_N,
                              UNILATERAL_REL * abs(force))
            max_tensile = max(max_tensile, row["tensile_pad_N"])
            if row["tensile_pad_N"] > allowed_pad:
                tensile_ok = False
            min_gap = min(min_gap, row["min_pad_gap_m"])
            if row["min_pad_gap_m"] < -1e-12:
                min_gap_ok = False
    else:
        max_imbalance = extras["max_abs_force_imbalance_N"]
        max_tensile = extras["max_tensile_pad_N"]
        min_gap = extras["min_pad_gap_m"]
        max_force = max(abs(row["force_N"]) for row in rows)
        force_balance_ok = max_imbalance <= max(
            FORCE_BALANCE_ABS_N, FORCE_BALANCE_REL * max_force)
        allowed_pad = max(UNILATERAL_ABS_N, UNILATERAL_REL * max_force)
        tensile_ok = max_tensile <= allowed_pad
        min_gap_ok = min_gap >= -1e-12
    pre_ok = max_pre <= PRE_PEAK_GAP_MAX
    global_ok = max_all <= GLOBAL_GAP_MAX
    mechanical_ok = max_mechanical <= MECHANICAL_TOLERANCE
    damage_ok = max_damage <= DAMAGE_TOLERANCE
    irreversible = extras["irreversible"] if extras else True
    meets = all((pre_ok, global_ok, mechanical_ok, damage_ok,
                 force_balance_ok, tensile_ok, min_gap_ok, irreversible))
    return {
        "peak_step_index_zero_based": peak_index,
        "peak_load_fraction_from_travel": peak_fraction,
        "energy_max_gap_rel_stored_prepeak": max_pre,
        "energy_max_gap_rel_stored_prepeak_signed":
            gaps[pre_index],
        "energy_max_gap_rel_stored_prepeak_fraction": (
            rows[pre_index]["travel_m"] / final_travel),
        "energy_max_gap_rel_stored_over_path": max_all,
        "energy_max_gap_rel_stored_over_path_signed": gaps[all_index],
        "energy_max_gap_rel_stored_over_path_fraction": (
            rows[all_index]["travel_m"] / final_travel),
        "energy_prepeak_gap_within_0_1pct": pre_ok,
        "energy_global_gap_within_5pct": global_ok,
        "max_mechanical_residual": max_mechanical,
        "mechanical_within_1e-10": mechanical_ok,
        "max_damage_residual": max_damage,
        "damage_within_1e-9": damage_ok,
        "max_abs_force_imbalance_N": max_imbalance,
        "force_balance_within_tolerance": force_balance_ok,
        "max_tensile_pad_N": max_tensile,
        "unilateral_no_tension_within_tolerance": tensile_ok,
        "min_pad_gap_m": min_gap,
        "min_pad_gap_within_tolerance": min_gap_ok,
        "irreversibility_checked": irreversible,
        "meets_documented_diagnostics": meets,
    }


def _coverage(comp):
    coverage = comp["series_coverage_cmod_m"]
    common = coverage["common"][0]
    exp_intervals = coverage["experimental"]
    sim_intervals = coverage["simulated"]
    observed_peak = comp["peaks"]["experimental"]
    predicted_peak = comp["peaks"]["simulated"]
    low, high = common
    obs_cmod = observed_peak["cmod_m"]
    pred_cmod = predicted_peak["cmod_m"]
    if obs_cmod < low:
        outside = low - obs_cmod
    elif obs_cmod > high:
        outside = obs_cmod - high
    else:
        outside = 0.0
    return {
        "experimental_increasing_coverage_m": [
            exp_intervals[0][0], exp_intervals[-1][1]],
        "simulated_increasing_coverage_m": [
            sim_intervals[0][0], sim_intervals[-1][1]],
        "common_domain_m": [low, high],
        "common_domain_width_m": high - low,
        "experimental_cmod_reversals": comp["series"]["experimental"][
            "cmod_decreases"],
        "simulated_cmod_reversals": comp["series"]["simulated"][
            "cmod_decreases"],
        "observed_peak_in_common_domain": observed_peak[
            "position_in_common_domain"],
        "predicted_peak_in_common_domain": predicted_peak[
            "position_in_common_domain"],
        "observed_peak_outside_common_m": outside,
        "common_upper_over_observed_peak_cmod": (
            high / obs_cmod if obs_cmod > 0 else None),
        "predicted_peak_in_common": low <= pred_cmod <= high,
    }


def _summarize_case(record, case_info, calibration, source_sha256):
    comp = compare(record, case_info["history"])
    predicted = comp["peaks"]["simulated"]
    observed = comp["peaks"]["experimental"]
    obs_force = observed["force_N"]
    pred_force = predicted["force_N"]
    relative = pred_force / obs_force - 1.0 if obs_force != 0.0 else None
    boundary = predicted["position"] != "interior"
    diagnostics = _diagnostics(
        case_info["rows"], calibration["travel_m"], case_info["extras"])
    coverage = _coverage(comp)
    qualifiers = []
    if boundary:
        qualifiers.append("sampled_peak_at_boundary_is_only_a_lower_bound")
    if not diagnostics["energy_prepeak_gap_within_0_1pct"]:
        qualifiers.append("prepeak_energy_gap_above_inherited_0.1pct_flag")
    if not diagnostics["energy_global_gap_within_5pct"]:
        qualifiers.append("global_energy_gap_above_inherited_5pct_flag")
    if not diagnostics["mechanical_within_1e-10"]:
        qualifiers.append("mechanical_residual_above_inherited_bound")
    if not diagnostics["damage_within_1e-9"]:
        qualifiers.append("damage_residual_above_inherited_bound")
    if not diagnostics["unilateral_no_tension_within_tolerance"]:
        qualifiers.append("tensile_pad_above_inherited_tolerance")
    if not diagnostics["force_balance_within_tolerance"]:
        qualifiers.append("force_balance_above_inherited_tolerance")
    if case_info["method"] != "direct":
        qualifiers.append("alternate_linear_solver_not_a_repeatability_run")
    if case_info["n_steps"] != 20:
        qualifiers.append("non_baseline_load_grid_not_a_repeatability_run")
    if not _close(case_info["h_m"], PROTOCOL_H_M, 0.0, 1e-12):
        qualifiers.append("non_baseline_mesh_not_a_repeatability_run")
    if case_info["source_format"] == "h8_direct_aggregate":
        qualifiers.append(
            "aggregate_per_step_history_without_nodal_fields_from_separate_run")
    summary = {
        "specimen": case_info["specimen"],
        "role": record["role"],
        "source_format": case_info["source_format"],
        "source_sha256": source_sha256,
        "solver_sha256": case_info["solver_sha256"],
        "input_sha256": case_info.get("input_sha256"),
        "comparable_experimental_group": case_info.get("group_key"),
        "method": case_info["method"],
        "h_m": case_info["h_m"],
        "n_steps": case_info["n_steps"],
        "predicted_peak_N": pred_force,
        "predicted_peak_cmod_m": predicted["cmod_m"],
        "predicted_peak_position": predicted["position"],
        "predicted_peak_boundary_end": predicted["boundary_end"],
        "predicted_peak_is_boundary": boundary,
        "observed_peak_N": obs_force,
        "observed_peak_cmod_m": observed["cmod_m"],
        "peak_force_difference_N": pred_force - obs_force,
        "relative_peak_error": relative,
        "relative_peak_error_interior": None if boundary else relative,
        "cmod_at_peak_difference_simulated_minus_observed_m":
            predicted["cmod_m"] - observed["cmod_m"],
        "coverage": coverage,
        "common_domain_metrics": comp["metrics"],
        "diagnostics": diagnostics,
        "qualifiers": qualifiers,
    }
    normalized = {
        "label": case_info["label"],
        "specimen": case_info["specimen"],
        "role": record["role"],
        "method": case_info["method"],
        "solver_sha256": case_info["solver_sha256"],
        "source_format": case_info["source_format"],
        "h_m": case_info["h_m"],
        "at2": tuple(calibration_at2(case_info, calibration)),
        "width": REQUESTED_WIDTH_M,
        "geometry": tuple(record["geometry_m"][key]
                          for key in GEOMETRY_FIELDS),
        "final_travel": case_info["history"][-1]["travel_m"],
        "fraction_grid": tuple(sorted(set(
            round(row["travel_m"] / case_info["history"][-1]["travel_m"], 12)
            for row in case_info["history"]))),
        "n_steps": case_info["n_steps"],
        "predicted_peak_N": pred_force,
        "predicted_peak_cmod_m": predicted["cmod_m"],
        "final_force_N": case_info["history"][-1]["force_N"],
        "final_cmod_m": case_info["history"][-1]["cmod_m"],
        "common_domain_rms_N": comp["metrics"]["rms_N"],
        "common_domain_bias_N": comp["metrics"]["bias_N"],
        "predicted_peak_is_boundary": boundary,
        "meets_documented_diagnostics":
            diagnostics["meets_documented_diagnostics"],
        "diagnostics": diagnostics,
    }
    return summary, normalized


def calibration_at2(case_info, calibration):
    # The frozen protocol values were validated on the raw case; saturated
    # summaries use the calibration Gc and the fixed ell/eta.
    return (calibration["gc_J_m2"], ELL_M, ETA)


def _sensitivity_blocks(infos):
    solver_groups = {}
    for info in infos:
        key = (info["specimen"], round(info["h_m"], 12),
               tuple(round(v, 12) for v in info["at2"]), info["width"],
               info["geometry"], info["final_travel"], info["fraction_grid"],
               info["solver_sha256"])
        solver_groups.setdefault(key, {})[info["method"]] = info
    solver = []
    for key, methods in solver_groups.items():
        if "direct" in methods and "pcg" in methods:
            direct = methods["direct"]
            pcg = methods["pcg"]
            peak_diff = pcg["predicted_peak_N"] - direct["predicted_peak_N"]
            solver.append({
                "specimen": direct["specimen"],
                "h_m": direct["h_m"],
                "n_steps": direct["n_steps"],
                "solver_sha256": direct["solver_sha256"],
                "basis": "same specimen, mesh, parameters, load grid and "
                         "solver fingerprint; direct versus PCG method",
                "direct_label": direct["label"],
                "pcg_label": pcg["label"],
                "direct_predicted_peak_N": direct["predicted_peak_N"],
                "pcg_predicted_peak_N": pcg["predicted_peak_N"],
                "peak_force_difference_pcg_minus_direct_N": peak_diff,
                "peak_force_relative_difference": (
                    peak_diff / direct["predicted_peak_N"]),
                "peak_cmod_difference_pcg_minus_direct_m": (
                    pcg["predicted_peak_cmod_m"]
                    - direct["predicted_peak_cmod_m"]),
                "final_force_difference_pcg_minus_direct_N": (
                    pcg["final_force_N"] - direct["final_force_N"]),
                "final_cmod_difference_pcg_minus_direct_m": (
                    pcg["final_cmod_m"] - direct["final_cmod_m"]),
                "common_domain_rms_difference_pcg_minus_direct_N": (
                    pcg["common_domain_rms_N"]
                    - direct["common_domain_rms_N"]),
                "common_domain_bias_difference_pcg_minus_direct_N": (
                    pcg["common_domain_bias_N"]
                    - direct["common_domain_bias_N"]),
                "interpretation": "numerical solver-method sensitivity, not "
                                  "repeatability or experimental uncertainty",
            })
    mesh_groups = {}
    for info in infos:
        key = (info["specimen"], info["method"],
               tuple(round(v, 12) for v in info["at2"]), info["width"],
               info["geometry"], round(info["final_travel"], 18),
               info["fraction_grid"], info["solver_sha256"])
        mesh_groups.setdefault(key, []).append(info)
    mesh = []
    for key, items in mesh_groups.items():
        levels_by_h = {}
        for item in items:
            levels_by_h.setdefault(round(item["h_m"], 12), item)
        if len(levels_by_h) < 2:
            continue
        levels = []
        for h_value in sorted(levels_by_h, reverse=True):
            item = levels_by_h[h_value]
            levels.append({
                "label": item["label"],
                "h_m": item["h_m"],
                "predicted_peak_N": item["predicted_peak_N"],
                "predicted_peak_cmod_m": item["predicted_peak_cmod_m"],
                "predicted_peak_is_boundary":
                    item["predicted_peak_is_boundary"],
                "common_domain_rms_N": item["common_domain_rms_N"],
                "energy_prepeak_gap_within_0_1pct":
                    item["diagnostics"]["energy_prepeak_gap_within_0_1pct"],
                "energy_global_gap_within_5pct":
                    item["diagnostics"]["energy_global_gap_within_5pct"],
                "meets_documented_diagnostics":
                    item["meets_documented_diagnostics"],
            })
        interiors = [level for level in levels
                     if not level["predicted_peak_is_boundary"]]
        eligible = [level for level in interiors
                    if level["meets_documented_diagnostics"]]
        peaks_all = [level["predicted_peak_N"] for level in levels]
        peaks_interior = [level["predicted_peak_N"] for level in interiors]
        peaks_eligible = [level["predicted_peak_N"] for level in eligible]
        reference_level = next(
            (level for level in levels
             if _close(level["h_m"], PROTOCOL_H_M, 0.0, 1e-12)), None)
        reference_peak = (reference_level["predicted_peak_N"]
                          if reference_level is not None else None)
        mesh.append({
            "specimen": key[0],
            "method": key[1],
            "solver_sha256": key[7],
            "n_steps": items[0]["n_steps"],
            "levels": levels,
            "interior_levels_h_m": [level["h_m"] for level in interiors],
            "levels_meeting_documented_diagnostics_h_m": [
                level["h_m"] for level in eligible],
            "predicted_peak_range_all_levels_N": (
                max(peaks_all) - min(peaks_all)),
            "predicted_peak_range_all_levels_relative_to_h10": (
                (max(peaks_all) - min(peaks_all)) / reference_peak
                if reference_peak else None),
            "predicted_peak_range_interior_levels_N": (
                (max(peaks_interior) - min(peaks_interior))
                if peaks_interior else None),
            "predicted_peak_range_interior_levels_relative_to_h10": (
                (max(peaks_interior) - min(peaks_interior)) / reference_peak
                if peaks_interior and reference_peak else None),
            "predicted_peak_range_diagnostic_pass_interior_N": (
                (max(peaks_eligible) - min(peaks_eligible))
                if len(peaks_eligible) >= 2 else None),
            "interpretation": "same-solver spatial discretization "
                              "sensitivity; not repeatability, convergence "
                              "order or experimental uncertainty",
            "no_convergence_claim": True,
        })
    changed_solver = []
    for changed in infos:
        if changed["source_format"] != "h8_direct_aggregate":
            continue
        candidates = [
            item for item in infos
            if item["label"] != changed["label"]
            and item["specimen"] == changed["specimen"]
            and item["method"] == changed["method"]
            and tuple(round(v, 12) for v in item["at2"])
            == tuple(round(v, 12) for v in changed["at2"])
            and item["width"] == changed["width"]
            and item["geometry"] == changed["geometry"]
            and item["fraction_grid"] == changed["fraction_grid"]
            and _close(item["h_m"], PROTOCOL_H_M, 0.0, 1e-12)
            and item["solver_sha256"] != changed["solver_sha256"]
        ]
        if not candidates:
            continue
        baseline = next(
            (item for item in candidates
             if item["label"].find("h10") >= 0), candidates[0])
        peak_diff = (changed["predicted_peak_N"]
                     - baseline["predicted_peak_N"])
        changed_solver.append({
            "specimen": changed["specimen"],
            "method": changed["method"],
            "n_steps": changed["n_steps"],
            "baseline_label": baseline["label"],
            "baseline_h_m": baseline["h_m"],
            "baseline_solver_sha256": baseline["solver_sha256"],
            "baseline_predicted_peak_N": baseline["predicted_peak_N"],
            "changed_label": changed["label"],
            "changed_h_m": changed["h_m"],
            "changed_solver_sha256": changed["solver_sha256"],
            "changed_predicted_peak_N": changed["predicted_peak_N"],
            "peak_force_difference_changed_minus_baseline_N": peak_diff,
            "peak_force_relative_difference": (
                peak_diff / baseline["predicted_peak_N"]),
            "common_domain_rms_difference_changed_minus_baseline_N": (
                changed["common_domain_rms_N"]
                - baseline["common_domain_rms_N"]),
            "interpretation": "mixed mesh and solver-fingerprint change; "
                              "isolated from same-solver spatial mesh "
                              "sensitivity and from repeatability",
        })
    load_groups = {}
    for info in infos:
        key = (info["specimen"], info["method"], round(info["h_m"], 12),
               tuple(round(v, 12) for v in info["at2"]), info["width"],
               info["geometry"], round(info["final_travel"], 18),
               info["solver_sha256"])
        load_groups.setdefault(key, []).append(info)
    load_step = []
    for key, items in load_groups.items():
        grids = {}
        for item in items:
            grid_key = (item["n_steps"], item["fraction_grid"])
            grids.setdefault(grid_key, item)
        if len(grids) < 2:
            continue
        grid_items = sorted(grids.values(), key=lambda item: item["n_steps"])
        baseline = next((item for item in grid_items
                         if item["n_steps"] == 20), grid_items[0])
        refined = max(grid_items, key=lambda item: item["n_steps"])
        if refined is baseline:
            continue
        load_step.append({
            "specimen": baseline["specimen"],
            "method": baseline["method"],
            "solver_sha256": baseline["solver_sha256"],
            "h_m": baseline["h_m"],
            "grids": [{
                "label": item["label"],
                "n_steps": item["n_steps"],
                "predicted_peak_N": item["predicted_peak_N"],
                "predicted_peak_cmod_m": item["predicted_peak_cmod_m"],
                "final_force_N": item["final_force_N"],
                "final_cmod_m": item["final_cmod_m"],
                "common_domain_rms_N": item["common_domain_rms_N"],
            } for item in grid_items],
            "baseline_label": baseline["label"],
            "refined_label": refined["label"],
            "peak_force_difference_refined_minus_baseline_N": (
                refined["predicted_peak_N"] - baseline["predicted_peak_N"]),
            "peak_force_relative_difference": (
                (refined["predicted_peak_N"] - baseline["predicted_peak_N"])
                / baseline["predicted_peak_N"]),
            "peak_cmod_difference_refined_minus_baseline_m": (
                refined["predicted_peak_cmod_m"]
                - baseline["predicted_peak_cmod_m"]),
            "final_force_difference_refined_minus_baseline_N": (
                refined["final_force_N"] - baseline["final_force_N"]),
            "final_cmod_difference_refined_minus_baseline_m": (
                refined["final_cmod_m"] - baseline["final_cmod_m"]),
            "interpretation": "load-step discretization sensitivity; "
                              "not repeatability or convergence",
        })
    return {
        "solver_method": solver, "mesh": mesh,
        "changed_solver_isolated": changed_solver,
        "load_step": load_step}


def _repeatability(infos):
    groups = {}
    for info in infos:
        key = (info["specimen"], info["role"], info["method"],
               round(info["h_m"], 12),
               tuple(round(v, 12) for v in info["at2"]), info["width"],
               info["geometry"], round(info["final_travel"], 18),
               info["fraction_grid"], info["solver_sha256"])
        groups.setdefault(key, []).append(info)
    repeated = []
    for key, items in groups.items():
        if len(items) < 2:
            continue
        metrics = {}
        for name, field in (
                ("predicted_peak_N", "predicted_peak_N"),
                ("predicted_peak_cmod_m", "predicted_peak_cmod_m"),
                ("common_domain_rms_N", "common_domain_rms_N"),
                ("common_domain_bias_N", "common_domain_bias_N")):
            values = [item[field] for item in items]
            mean = math.fsum(values) / len(values)
            variance = math.fsum(
                (value - mean) ** 2 for value in values) / (len(values) - 1)
            metrics[name] = {
                "values": values,
                "minimum": min(values),
                "maximum": max(values),
                "range": max(values) - min(values),
                "mean": mean,
                "sample_standard_deviation": math.sqrt(variance),
            }
        repeated.append({
            "specimen": items[0]["specimen"],
            "role": items[0]["role"],
            "method": items[0]["method"],
            "solver_sha256": items[0]["solver_sha256"],
            "h_m": items[0]["h_m"],
            "n_steps": items[0]["n_steps"],
            "labels": [item["label"] for item in items],
            "n_runs": len(items),
            "metrics": metrics,
        })
    available = bool(repeated)
    return {
        "comparable_repetitions_available": available,
        "definition": "identical specimen, role, mesh, load-step fraction "
                      "grid, AT2 parameters, geometry, platen width, final "
                      "travel, linear solver method and solver binary "
                      "SHA-256",
        "groups_with_repeats": repeated,
        "reason": (
            "Repeated distinct runs with an identical configuration and "
            "solver fingerprint are documented in the supplied inputs."
            if available else
            "No distinct repeated runs with an identical configuration and "
            "solver fingerprint are documented in the supplied inputs. "
            "Direct versus PCG methods, mesh levels, load-step grids, "
            "different solver fingerprints and different specimens are not "
            "repetitions; no simulation dispersion value is fabricated."),
    }


def _validate_dispersion(document, records):
    if not isinstance(document, dict):
        raise ValueError("experimental dispersion must be a dict")
    if document.get("archive_sha256") != SHA256:
        raise ValueError("experimental dispersion archive SHA-256 mismatch")
    if not isinstance(document.get("criteria"), dict):
        raise ValueError("experimental dispersion criteria missing")
    groups = document.get("groups")
    if not isinstance(groups, list) or len(groups) != 12:
        raise ValueError("experimental dispersion must contain 12 groups")
    seen = set()
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ValueError(f"dispersion group {index} must be a dict")
        for forbidden in ("members", "specimens", "samples", "curves"):
            if forbidden in group:
                raise ValueError(
                    f"dispersion group {index} leaks individual data")
        key = group.get("key")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("dispersion group keys must be unique strings")
        seen.add(key)
        if group.get("configuration") not in GROUP_CONFIGURATIONS:
            raise ValueError("dispersion group has invalid configuration")
        if group.get("size_index") not in (1, 2, 3, 4):
            raise ValueError("dispersion group has invalid size index")
        count = group.get("n_specimens")
        if not isinstance(count, int) or count < 2:
            raise ValueError("dispersion group must have at least 2 specimens")
        for field in ("peak_force_N", "peak_cmod_m"):
            stats = group.get(field)
            if not isinstance(stats, dict):
                raise ValueError(f"dispersion group missing {field} stats")
            if stats.get("count") != count:
                raise ValueError(f"dispersion group {field} count mismatch")
            if stats.get("sample_standard_deviation_denominator") != "n-1":
                raise ValueError("dispersion sample standard deviation must "
                                 "use n-1")
            for name in ("minimum", "maximum", "range", "mean",
                         "sample_standard_deviation",
                         "coefficient_of_variation"):
                if name not in stats:
                    raise ValueError(
                        f"dispersion group {field} missing {name}")
                value = _finite(stats[name],
                                f"dispersion {key}.{field}.{name}")
                if name == "sample_standard_deviation" and value < 0.0:
                    raise ValueError("negative dispersion standard deviation")
    member_map = document.get("member_to_group")
    if not isinstance(member_map, dict):
        raise ValueError("dispersion member map missing")
    for specimen in records:
        if specimen not in member_map:
            raise ValueError(
                f"target specimen {specimen} missing from dispersion groups")
        if member_map[specimen] not in seen:
            raise ValueError("target specimen mapped to unknown group")
    return member_map


def build_report(*, records, reference, fit_report, controls,
                 calibration_case=None, hashes=None,
                 experimental_dispersion=None):
    hashes = hashes or {}
    if set(records) != set(SPECIMENS):
        raise ValueError("records must provide Ep134, Ep235 and Ep121")
    for specimen, record in records.items():
        validate_extracted_record(record, specimen)
    member_to_group = _validate_dispersion(experimental_dispersion, records)
    _require_sha256(hashes.get("provenance_manifest_sha256"),
                    "provenance_manifest_sha256")
    _require_sha256(hashes.get("reference_solver_sha256"),
                    "reference_solver_sha256")
    _require_sha256(hashes.get("fit_report_solver_sha256"),
                    "fit_report_solver_sha256")
    if calibration_case is not None:
        _require_sha256(hashes.get("calibration_case_solver_sha256"),
                        "calibration_case_solver_sha256")
    if not isinstance(fit_report, dict):
        raise ValueError("fit report must be a dict")
    reference_history = _validate_reference(reference, records["Ep134"])
    calibration = _recompute_calibration(records["Ep134"], reference_history)
    _validate_fit_report(fit_report, calibration)
    if not isinstance(controls, list) or not controls:
        raise ValueError("at least one control case is required")
    seen_labels = set()
    prepared = []
    for entry in controls:
        if not isinstance(entry, dict):
            raise ValueError("control entries must be dicts")
        label = entry.get("label")
        data = entry.get("data")
        source_sha = entry.get("sha256")
        solver_sha = entry.get("solver_sha256")
        if not isinstance(label, str) or not label:
            raise ValueError("control label must be a non-empty string")
        if label in seen_labels:
            raise ValueError(f"duplicate control label: {label}")
        seen_labels.add(label)
        _require_sha256(source_sha, f"{label}: source sha256")
        _require_sha256(solver_sha, f"{label}: solver sha256")
        if not isinstance(data, dict):
            raise ValueError(f"{label}: control data must be a dict")
        if "per_step" in data:
            _require_sha256(data.get("solver_sha256"),
                            f"{label}: internal solver sha256")
            if data.get("solver_sha256") != solver_sha:
                raise ValueError(
                    f"{label}: traced solver sha256 differs from h8 metadata")
            specimen = "Ep121"
            history, rows, extras, travel = _validate_h8_direct(
                data, calibration["travel_m"], label)
            prepared.append({
                "label": label, "specimen": specimen, "method": "direct",
                "h_m": 0.008, "n_steps": len(rows), "rows": rows,
                "history": history, "source_format": "h8_direct_aggregate",
                "extras": extras, "sha256": source_sha,
                "solver_sha256": solver_sha,
                "input_sha256": data.get("input_sha256"),
                "group_key": member_to_group[specimen],
            })
            continue
        specimen = data.get("specimen")
        if specimen not in CONTROL_SPECIMENS:
            raise ValueError(
                f"{label}: only Ep235 and Ep121 are controls; "
                f"got {specimen!r}")
        record = records[specimen]
        info = _validate_full_case(data, record, calibration, label)
        info.update({
            "label": label, "sha256": source_sha,
            "solver_sha256": solver_sha,
            "input_sha256": None,
            "extras": None,
            "group_key": member_to_group[specimen],
            "_record": record,
        })
        prepared.append(info)
    control_specimens = {item["specimen"] for item in prepared}
    if control_specimens != set(CONTROL_SPECIMENS):
        raise ValueError(
            "controls must include both Ep235 and Ep121; got "
            f"{sorted(control_specimens)}")
    summaries = {}
    infos = []
    for item in prepared:
        record = records[item["specimen"]]
        summary, normalized = _summarize_case(
            record, item, calibration, item["sha256"])
        label = item["label"]
        summary["label"] = label
        if item["specimen"] == "Ep235":
            thickness_ratio = (
                records["Ep235"]["geometry_m"]["thickness"]
                / records["Ep134"]["geometry_m"]["thickness"])
            scaled = calibration["measured_peak_N"] * thickness_ratio
            summary["thickness_ratio_ep235_over_ep134"] = thickness_ratio
            summary["ep134_thickness_scaled_peak_N"] = scaled
            summary["predicted_peak_relative_to_thickness_scaled_ep134"] = (
                summary["predicted_peak_N"] / scaled - 1.0)
        summaries[label] = summary
        infos.append(normalized)
    solver_fingerprints = {
        "Ep134-reference": hashes["reference_solver_sha256"],
        "fit-report": hashes["fit_report_solver_sha256"],
    }
    if calibration_case is not None:
        solver_fingerprints["Ep134-calibration"] = hashes[
            "calibration_case_solver_sha256"]
    for item in prepared:
        solver_fingerprints[item["label"]] = item["solver_sha256"]
    calibration_block = {
        "role": "calibration",
        "specimen": "Ep134",
        "separate_from_controls": True,
        "comparable_experimental_group": member_to_group["Ep134"],
        "parameters_recomputed_from_ep134_peak_only": {
            "scale": calibration["scale"],
            "gc_J_m2": calibration["gc_J_m2"],
            "travel_m": calibration["travel_m"],
            "reference_gc_J_m2": calibration["reference_gc_J_m2"],
            "measured_peak_N": calibration["measured_peak_N"],
            "reference_peak_N": calibration["reference_peak_N"],
        },
        "matches_preserved_fit_report": True,
        "reference_solver_sha256": hashes["reference_solver_sha256"],
        "fit_report_solver_sha256": hashes["fit_report_solver_sha256"],
        "fit_report_sha256": hashes.get("fit_report_sha256"),
        "reference_case_sha256": hashes.get("reference_sha256"),
        "limitations": [
            "Ep134 is the calibration specimen; no Ep235 or Ep121 result "
            "enters the fit.",
            "The fitted Ep134 peak is imposed by construction and is not an "
            "independent validation.",
            "Only the Ep134 peak is used; openings and post-peak paths are "
            "not fitted.",
            "The half-notched n=3 dispersion group contains only two "
            "specimens (Ep134 and Ep235); its sample standard deviation is "
            "descriptive and Ep134 is not an independent control.",
        ],
    }
    if calibration_case is not None:
        if not isinstance(calibration_case, dict):
            raise ValueError("calibration case must be a dict")
        case_data = calibration_case.get("data")
        case_sha = calibration_case.get("sha256")
        if not isinstance(case_data, dict):
            raise ValueError("calibration case data must be a dict")
        info = _validate_full_case(
            case_data, records["Ep134"], calibration, "Ep134-calibration",
            method="direct", h_m=PROTOCOL_H_M)
        info.update({
            "label": "Ep134-calibration", "sha256": case_sha,
            "solver_sha256": hashes["calibration_case_solver_sha256"],
            "input_sha256": None,
            "extras": None,
            "group_key": member_to_group["Ep134"],
        })
        summary, normalized = _summarize_case(
            records["Ep134"], info, calibration, case_sha)
        predicted = summary["predicted_peak_N"]
        observed = summary["observed_peak_N"]
        if not _close(predicted, observed, 0.0, 1e-9):
            raise ValueError(
                "calibration case predicted peak does not reproduce the "
                "fitted Ep134 peak")
        summary["label"] = "Ep134-calibration"
        summary["calibration_peak_is_imposed_by_fit"] = True
        calibration_block["case"] = summary
    calibration_block["record_digest"] = record_digest(records["Ep134"])
    cleaned_dispersion = {
        name: value for name, value in experimental_dispersion.items()
        if name != "member_to_group"
    }
    cleaned_dispersion["specimen_groups"] = {
        specimen: member_to_group[specimen] for specimen in sorted(records)
    }
    report = {
        "schema": "catory-notched-beam-uncertainty-confrontation-2",
        "study": "python/studies/notched_beam/uncertainty",
        "measurement_status": "offline_aggregate_recomputed_from_"
                              "preserved_outputs",
        "non_blind": True,
        "non_blind_reason":
            "All three measured peaks were inspected before specimens were "
            "assigned to calibration (Ep134), same-size control (Ep235) and "
            "size-transfer control (Ep121). Ep235 and Ep121 are non-blind "
            "checks, not blind validation.",
        "specimen_roles": {
            "Ep134": "calibration only; excluded from control conclusions",
            "Ep235": "same-size control with frozen parameters",
            "Ep121": "size-transfer control with frozen parameters",
        },
        "criteria": {
            "common_domain_metrics": {
                "method": "first strictly increasing CMOD crossing, linear "
                          "interpolation on a uniform inclusive grid",
                "grid_points": GRID_POINTS,
                "extrapolation": False,
                "residual_definition": "simulated minus experimental force_N",
                "aggregation": ["bias_N", "rms_N",
                                "maximum_absolute_residual_N"],
                "domain": "intersection of first-increasing-crossing CMOD "
                          "intervals of both series",
            },
            "peak_metrics": {
                "definition": "maximum sampled force_N; first occurrence on "
                              "tie",
                "relative_error": "predicted/observed - 1",
                "boundary_rule": "a maximum at the first or last sample is "
                                 "reported as a boundary value, not an "
                                 "interior peak; interior relative error is "
                                 "null",
            },
            "documented_diagnostic_flags_inherited": {
                "prepeak_absolute_relative_energy_gap_max": PRE_PEAK_GAP_MAX,
                "global_absolute_relative_energy_gap_max": GLOBAL_GAP_MAX,
                "mechanical_residual_max": MECHANICAL_TOLERANCE,
                "damage_residual_max": DAMAGE_TOLERANCE,
                "force_balance_abs_N": FORCE_BALANCE_ABS_N,
                "force_balance_relative": FORCE_BALANCE_REL,
                "unilateral_tension_abs_N": UNILATERAL_ABS_N,
                "unilateral_tension_relative": UNILATERAL_REL,
                "status": "diagnostic flags only; failing a flag excludes a "
                          "case from claims that require that criterion but "
                          "does not alter or discard its reported numbers",
            },
            "predictive_accuracy_pass_fail_threshold": None,
            "threshold_policy":
                "No predictive accuracy pass/fail cutoff is applied; peak "
                "and common-domain discrepancies are reported directly. "
                "Only the inherited protocol diagnostic thresholds listed "
                "above are evaluated as flags.",
            "repeatability_definition":
                "distinct runs with identical specimen, role, mesh, load-step "
                "fraction grid, AT2 parameters, geometry, platen width, final "
                "travel, linear solver method and solver binary SHA-256",
            "experimental_uncertainty":
                "requires documented replicate acquisitions of the same "
                "specimen or instrumental uncertainty; between-specimen "
                "group dispersion and numerical sensitivity are reported "
                "separately and not substituted",
        },
        "inputs": {
            "archive": {
                "sha256": SHA256,
                "samples_redistributed": False,
                "record_digests": {
                    specimen: record_digest(record)
                    for specimen, record in sorted(records.items())
                },
            },
            "provenance_manifest_sha256":
                hashes.get("provenance_manifest_sha256"),
            "reference_sha256": hashes.get("reference_sha256"),
            "fit_report_sha256": hashes.get("fit_report_sha256"),
            "calibration_case_sha256": hashes.get("calibration_case_sha256"),
            "control_cases": {
                item["label"]: {
                    "sha256": item["sha256"],
                    "solver_sha256": item["solver_sha256"],
                    "input_sha256": item.get("input_sha256"),
                    "format": item["source_format"],
                    "specimen": item["specimen"],
                    "method": item["method"],
                    "h_m": item["h_m"],
                    "n_steps": item["n_steps"],
                }
                for item in prepared
            },
        },
        "solver_fingerprints": solver_fingerprints,
        "calibration_ep134": calibration_block,
        "experimental_group_dispersion": cleaned_dispersion,
        "controls": summaries,
        "numerical_sensitivity": _sensitivity_blocks(infos),
        "repeatability": _repeatability(infos),
        "experimental_uncertainty": {
            "available": False,
            "estimated": False,
            "reason":
                "The archive supplies one force-travel-CMOD acquisition "
                "series per specimen and documents no repeated acquisitions "
                "of the same specimen or measurement uncertainty. "
                "Between-specimen scatter is reported separately in "
                "experimental_group_dispersion; Ep134, Ep235 and Ep121 are "
                "different specimens with different roles and are not "
                "same-specimen repeats. No experimental uncertainty value "
                "was estimated.",
        },
        "instrumental_uncertainty": {
            "available": False,
            "estimated": False,
            "reason":
                "The archive documents no instrument calibration, resolution "
                "or measurement uncertainty. Between-specimen group "
                "dispersion includes material, batch, geometry and "
                "loading-rate variation and is not an instrumental "
                "uncertainty estimate; no value was invented.",
        },
        "limitations": [
            "Offline re-analysis of preserved outputs only; no solver, "
            "compilation, VM or network run was performed.",
            "Raw experimental samples, interpolated series, nodal damage "
            "fields and simulated point/cell arrays are not stored here.",
            "All measured peaks were inspected before role assignment; "
            "Ep235 and Ep121 are non-blind controls.",
            "Peak and common-domain comparisons cover only the retained "
            "paths; no extrapolation beyond the common increasing-crossing "
            "CMOD domain and no physically validated fracture claim.",
            "Experimental group dispersion is between-specimen descriptive "
            "scatter for the archive groups, with 2 to 5 specimens and "
            "within-group batch/dimension/age/rate differences; it is not "
            "same-specimen repeatability or instrumental uncertainty.",
            "Ep121 spatial and load-step cases are numerical sensitivity "
            "studies, not repeats; current inputs contain no comparable "
            "simulated repetitions and no instrumental uncertainty estimate.",
            "The h = 8 mm Ep121 input is an aggregate of 20 per-step rows "
            "from a separate direct run with a different solver binary "
            "SHA-256; it is isolated from same-solver spatial mesh "
            "sensitivity metrics and its nodal fields are absent.",
            "For the homogeneous model, the Ep235 predicted peak follows the "
            "Ep134 measured peak scaled by the measured thickness ratio; "
            "the +8.35 % observed peak difference largely reflects the "
            "Ep134/Ep235 measured peak difference at nearly identical "
            "thickness.",
        ],
    }
    return report


def _load_json(path, label):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {label} JSON: {path}") from exc


def _parse_case_args(items):
    result = []
    for item in items:
        if "=" not in item:
            raise ValueError("--case must be LABEL=PATH")
        label, path = item.split("=", 1)
        if not label or not path:
            raise ValueError("--case must be LABEL=PATH")
        result.append((label, Path(path)))
    return result


def run_cli(args):
    provenance_path = Path(args.provenance)
    manifest = load_provenance(provenance_path)
    archive = Path(args.archive)
    try:
        records = {
            specimen: extract(archive, specimen) for specimen in SPECIMENS
        }
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"cannot read archive: {archive}") from exc
    try:
        dispersion = archive_group_dispersion(archive)
    except OSError as exc:
        raise ValueError(f"cannot read archive: {archive}") from exc
    reference_path = Path(args.reference)
    fit_path = Path(args.fit)
    reference_entry = verify_input_provenance(
        manifest, "Ep134-reference", reference_path)
    fit_entry = verify_input_provenance(
        manifest, "fit-report", fit_path)
    reference = _load_json(reference_path, "reference")
    fit = _load_json(fit_path, "fit")
    controls = []
    for label, path in _parse_case_args(args.case):
        entry = verify_input_provenance(manifest, label, path)
        data = _load_json(path, f"case {label}")
        if "per_step" in data:
            expected_input = entry.get("input_sha256")
            if expected_input is None or data.get("input_sha256") != expected_input:
                raise ValueError(
                    f"{label}: h8 input_sha256 differs from provenance manifest")
        controls.append({
            "label": label, "data": data, "sha256": entry["sha256"],
            "solver_sha256": entry["solver_sha256"],
        })
    calibration_case = None
    calibration_entry = None
    if args.calibration_case:
        path = Path(args.calibration_case)
        calibration_entry = verify_input_provenance(
            manifest, "Ep134-calibration", path)
        calibration_case = {
            "data": _load_json(path, "calibration case"),
            "sha256": calibration_entry["sha256"],
        }
    hashes = {
        "provenance_manifest_sha256": _sha256_file(provenance_path),
        "reference_sha256": reference_entry["sha256"],
        "fit_report_sha256": fit_entry["sha256"],
        "calibration_case_sha256": (
            calibration_entry["sha256"] if calibration_entry else None),
        "reference_solver_sha256": reference_entry["solver_sha256"],
        "fit_report_solver_sha256": fit_entry["solver_sha256"],
        "calibration_case_solver_sha256": (
            calibration_entry["solver_sha256"] if calibration_entry
            else None),
    }
    report = build_report(
        records=records, reference=reference, fit_report=fit,
        controls=controls, calibration_case=calibration_case, hashes=hashes,
        experimental_dispersion=dispersion)
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    Path(args.output).write_text(encoded)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path,
                        help="preserved Ep134 Gc=100 reference simulation")
    parser.add_argument("--fit", required=True, type=Path,
                        help="preserved peak_fit.py report")
    parser.add_argument("--calibration-case", type=Path,
                        help="preserved Ep134 fitted simulation")
    parser.add_argument("--case", action="append", default=[],
                        metavar="LABEL=PATH",
                        help="preserved control simulation or h8 aggregate; "
                             "label must match a provenance manifest input")
    parser.add_argument("--provenance", type=Path, default=PROVENANCE_PATH,
                        help="portable provenance manifest")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if not args.case:
            raise ValueError("at least one --case LABEL=PATH is required")
        return run_cli(args)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"confrontation: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
