"""Sparse CLI harness and raw-output auditor for the Lot 7 red-refined fan mesh.

Strictly separates offline checks (--dry-run, optional pre-solve energy witness)
from the single authorized `solver sparse_elastic_direct` Blood solve (--solve)
under an exclusive flock, Linux MemAvailable preflight (excluding swap), and
bounded wall-clock budget. No trial or witness displacement field is ever
supplied to the Blood solver. Lot 6 is never re-run; it is reused strictly by
SHA-256 provenance.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import exact_eval  # noqa: E402
import refinement_cert  # noqa: E402

TIME_BIN = Path("/usr/bin/time")
APPROVED_BINARY_SHA256 = (
    "e1b8d784180af538cc2ea570533b75bba30a09fd761baeecd3eb14d7008f94c2"
)
LOT6_RESULTS_PATH = HERE.parent / "fan" / "results.json"
LOT6_RESULTS_SHA256 = (
    "bafb81fdc50eaf87f6c9934a3f0b2acb1ca8280c5bf9d119e4a404348c9c1a33"
)
LOT4_RESULTS_PATH = HERE.parent / "linear_bounds" / "results.json"
LOT4_RESULTS_SHA256 = (
    "4dae42385aaf92c68b3fdb4f2dcec5b41feb0ab1af0eac7a915a7311e88ec38e"
)
FREE_RESIDUAL_REL_TOL = 1e-11
NODAL_REACTION_REL_TOL = 1e-10
ENERGY_REL_TOL = 1e-10
WORK_REF_J = 0.504
REACTION_SCALE_N = 25200.0
COMPAT_TOL_N = Fraction(1, 1000)  # 1 mN tolerance for binary64 Blood reaction vs exact enclosure
BLOOD_DEFAULT_FACTOR_LIMIT_BYTES = 64 * 1024 * 1024
REFUSAL_FAULTS = (
    ("dense_cap", 2),
    ("factor_limit_1kib", 1),
    ("omission_gap", 2),
    ("double_count", 2),
)


class AuditError(RuntimeError):
    """Raised immediately on any provenance, solver refusal, mismatch, or audit failure."""


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AuditError(msg)


def protected_paths() -> tuple[Path, ...]:
    root = HERE.parent
    return (
        LOT4_RESULTS_PATH,
        LOT6_RESULTS_PATH,
        HERE / "results.json",
        refinement_cert.COARSE_DATA_PATH,
        root / "shared_edge" / "results.json",
        root / "reference.json",
    )


def validate_out_path(out: Path) -> None:
    """Keep replay output separate from archived results and frozen inputs."""
    resolved = out.resolve()
    for protected in protected_paths():
        if resolved == protected.resolve() or (
            resolved.exists() and protected.exists() and resolved.samefile(protected)
        ):
            raise AuditError(f"--out would overwrite a protected file: {protected}")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def display_binary(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return f"<external>/{resolved.name}"


def check_memory(min_gib: float) -> float:
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            _, amount, unit = line.split()
            if unit == "kB":
                gib = int(amount) / (1024.0 * 1024.0)
                if gib < min_gib:
                    raise AuditError(
                        f"MemAvailable {gib:.3f} GiB < required {min_gib:.3f} GiB"
                    )
                return gib
    raise AuditError("cannot read MemAvailable from /proc/meminfo")


def load_provenance() -> dict:
    """Verify Lot 4 and Lot 6 archived results by SHA-256 without re-running them."""
    lot6_sha = sha256_file(LOT6_RESULTS_PATH)
    require(
        lot6_sha == LOT6_RESULTS_SHA256,
        f"Lot 6 results SHA mismatch: got {lot6_sha}, expected {LOT6_RESULTS_SHA256}",
    )
    lot6 = json.loads(LOT6_RESULTS_PATH.read_text(encoding="ascii"))
    require(lot6.get("status") == "complete", "Lot 6 results status is not complete")
    require(
        lot6.get("binary_sha256") == APPROVED_BINARY_SHA256,
        "Lot 6 binary SHA mismatch",
    )
    require(
        lot6.get("fan_sha256") == refinement_cert.FAN_SHA256,
        "Lot 6 fan SHA mismatch",
    )
    enc6 = lot6["audit"]["exact_enclosure"]
    require(
        enc6["lo_outward_N"] == "14701.740163" and enc6["hi_outward_N"] == "14701.740164",
        f"unexpected Lot 6 enclosure {enc6['lo_outward_N']}..{enc6['hi_outward_N']}",
    )

    lot4_sha = sha256_file(LOT4_RESULTS_PATH)
    require(
        lot4_sha == LOT4_RESULTS_SHA256,
        f"Lot 4 results SHA mismatch: got {lot4_sha}, expected {LOT4_RESULTS_SHA256}",
    )
    lot4 = json.loads(LOT4_RESULTS_PATH.read_text(encoding="ascii"))
    require(
        lot4["lower"]["outward_N"] == "14605.65"
        and lot4["upper"]["outward_N"] == "14665.05",
        "unexpected Lot 4 continuum bracket",
    )

    return dict(
        lot4_results_sha256=lot4_sha,
        lot6_results_sha256=lot6_sha,
        lot6_stdout_sha256=lot6["solve_meta"]["stdout_sha256"],
        lot6_blood_reaction_N=lot6["audit"]["blood"]["reaction_driven_x_N"],
        lot6_enclosure_outward_N=[enc6["lo_outward_N"], enc6["hi_outward_N"]],
    )


def parse_coarse_nodes_from_stdout(stdout_text: str, n_coarse: int) -> tuple[list[str], list[str]]:
    """Extract raw printed (ux_str, uy_str) for coarse nodes 0..n_coarse-1."""
    rows = {}
    for raw in stdout_text.splitlines():
        if not raw.startswith("node "):
            continue
        parts = raw.split()
        require(len(parts) == 11, f"bad coarse node row width: {len(parts)}")
        require(int(parts[1]) == 0, f"unexpected coarse step {parts[1]}")
        idx = int(parts[2])
        require(idx not in rows, f"duplicate coarse node {idx}")
        rows[idx] = (parts[3], parts[4])
    require(len(rows) == n_coarse, f"expected {n_coarse} coarse node rows, got {len(rows)}")
    require(set(rows.keys()) == set(range(n_coarse)), "non-contiguous coarse node ids")
    return [rows[i][0] for i in range(n_coarse)], [rows[i][1] for i in range(n_coarse)]


def parse_blood_stdout(stdout_text: str, n_nodes: int, n_elems: int, n_segs: int) -> dict:
    """Parse raw Blood coupled output without dropping any row or provenance."""
    has_sparse_header = False
    concrete_rows = {}
    steel_rows = {}
    node_rows = {}
    global_row = None

    for raw in stdout_text.splitlines():
        if raw.startswith("# solver sparse_elastic_direct:"):
            has_sparse_header = True
            continue
        if not raw or raw.startswith("#"):
            continue
        parts = raw.split()
        kind = parts[0]
        if kind == "concrete":
            require(len(parts) == 18, f"bad concrete row width: {len(parts)}")
            step = int(parts[1])
            elem = int(parts[2])
            require(step == 0, f"unexpected step {step} in concrete row")
            require(elem not in concrete_rows, f"duplicate concrete element {elem}")
            vals = [float(x) for x in parts[3:]]
            require(all(math.isfinite(v) for v in vals), f"non-finite concrete {elem}")
            concrete_rows[elem] = dict(
                area=vals[0],
                thickness=vals[1],
                volume=vals[2],
                damage=vals[9],
                energy_density=vals[13],
                stored_energy=vals[14],
            )
        elif kind == "steel":
            require(len(parts) == 17, f"bad steel row width: {len(parts)}")
            step = int(parts[1])
            seg = int(parts[2])
            require(step == 0, f"unexpected step {step} in steel row")
            require(seg not in steel_rows, f"duplicate steel segment {seg}")
            regime = parts[13]
            numeric = [float(x) for x in (*parts[3:13], *parts[14:17])]
            require(all(math.isfinite(v) for v in numeric), f"non-finite steel {seg}")
            steel_rows[seg] = dict(
                length=numeric[0],
                strain=numeric[1],
                stress=numeric[2],
                yield_stress=numeric[3],
                plastic_strain=numeric[4],
                alpha=numeric[5],
                dissipation=numeric[7],
                dissipation_step=numeric[8],
                regime=regime,
                axial_force=numeric[10],
                segment_energy=numeric[11],
                segment_diss_step=numeric[12],
            )
        elif kind == "node":
            require(len(parts) == 11, f"bad node row width: {len(parts)}")
            step = int(parts[1])
            node = int(parts[2])
            require(step == 0, f"unexpected step {step} in node row")
            require(node not in node_rows, f"duplicate node {node}")
            ux_str, uy_str = parts[3], parts[4]
            vals = [float(x) for x in parts[3:]]
            require(all(math.isfinite(v) for v in vals), f"non-finite node {node}")
            node_rows[node] = dict(
                ux_str=ux_str,
                uy_str=uy_str,
                ux=vals[0],
                uy=vals[1],
                fxc=vals[2],
                fyc=vals[3],
                fxs=vals[4],
                fys=vals[5],
                fx=vals[6],
                fy=vals[7],
            )
        elif kind == "global":
            require(len(parts) == 25, f"bad global row width: {len(parts)}")
            require(global_row is None, "duplicate global row")
            step = int(parts[1])
            require(step == 0, f"unexpected step {step} in global row")
            vals = [float(x) for x in parts[2:]]
            require(all(math.isfinite(v) for v in vals), "non-finite global row")
            global_row = dict(
                u_bar=vals[0],
                free_dofs=int(parts[3]),
                iterations=int(parts[4]),
                predictor_used=int(parts[5]),
                residual_max=vals[4],
                residual_x=vals[5],
                residual_y=vals[6],
                tangent_condensed=vals[7],
                energy_concrete=vals[8],
                energy_steel=vals[9],
                energy_total=vals[10],
                diss_total_cum=vals[16],
                reaction_fixed_x=vals[17],
                reaction_driven_x=vals[18],
                reaction_fixed_y=vals[19],
                reaction_driven_y=vals[20],
                volume_concrete=vals[21],
                volume_steel=vals[22],
            )
        else:
            raise AuditError(f"unknown output record kind {kind!r}")

    require(has_sparse_header, "missing '# solver sparse_elastic_direct:' header")
    require(len(concrete_rows) == n_elems, f"expected {n_elems} concrete rows, got {len(concrete_rows)}")
    require(len(steel_rows) == n_segs, f"expected {n_segs} steel rows, got {len(steel_rows)}")
    require(len(node_rows) == n_nodes, f"expected {n_nodes} node rows, got {len(node_rows)}")
    require(global_row is not None, "missing global row")
    require(set(node_rows.keys()) == set(range(n_nodes)), "non-contiguous node ids")
    require(set(concrete_rows.keys()) == set(range(n_elems)), "non-contiguous element ids")
    require(set(steel_rows.keys()) == set(range(n_segs)), "non-contiguous segment ids")

    return dict(
        concrete=[concrete_rows[i] for i in range(n_elems)],
        steel=[steel_rows[i] for i in range(n_segs)],
        node=[node_rows[i] for i in range(n_nodes)],
        global_row=global_row,
    )


def format_enclosure_block(
    enc: dict,
    blood_compatible: bool,
    blood_minus_q_n: float,
) -> dict:
    return dict(
        Q_N=float(enc["Q"]),
        Q_exact=str(enc["Q"]),
        B_N=float(enc["B"]),
        lo_N=float(enc["lo"]),
        hi_N=float(enc["hi"]),
        lo_outward_N=enc["lo_outward"],
        hi_outward_N=enc["hi_outward"],
        driven_x_ideal_N=float(enc["driven_x_ideal"]),
        energy_ideal_J=float(enc["energy_J"]),
        max_free_residual_ideal_N=float(enc["max_free_residual_N"]),
        max_abs_steel_stress_MPa=float(enc["max_abs_steel_stress_MPa"]),
        steel_elastic=enc["steel_elastic"],
        drive_adjusted=enc["drive_adjusted"],
        blood_minus_Q_N=blood_minus_q_n,
        blood_compatibility_tol_N=float(COMPAT_TOL_N),
        blood_compatible_within_tol=blood_compatible,
    )


def format_witness_block(witness: dict, lot6_stdout_sha256: str) -> dict:
    return dict(
        lot6_raw_stdout_sha256=lot6_stdout_sha256,
        prolonged_Q_N=float(witness["prolonged_Q_N"]),
        witness_upper_N=float(witness["witness_upper_N"]),
        witness_upper_outward_N=witness["witness_upper_outward"],
        gain_vs_lot6_lo_N=float(witness["gain_vs_lot6_lo_N"]),
        gain_vs_lot6_lo_outward_N=witness["gain_vs_lot6_lo_outward"],
        orthogonal_legs_exact_match=witness["orthogonal_legs_exact_match"],
        matches_target_14668_460957=witness["matches_target_14668_460957"],
    )


def parse_factor_bytes_from_stderr(stderr_text: str) -> int:
    match = re.search(r"sparse elastic LDLt factor requires (\d+) bytes", stderr_text)
    require(match is not None, f"cannot extract factor byte count from stderr: {stderr_text!r}")
    return int(match.group(1))


def audit_blood_output(
    stdout_text: str,
    X: int,
    Y: int,
    P: list,
    T: list,
    cert: dict,
    weights_micro: tuple[int, ...] | list[int],
    witness: dict | None = None,
) -> dict:
    """Audit raw Blood stdout directly on nodal forces, energies, residuals, and exact enclosure."""
    parsed = parse_blood_stdout(stdout_text, len(P), len(T), len(cert["bar_owners"]))
    g = parsed["global_row"]
    require(g["free_dofs"] == 17993, f"expected 17993 free_dofs, got {g['free_dofs']}")
    require(g["diss_total_cum"] == 0.0, f"non-zero dissipation {g['diss_total_cum']}")
    require(
        abs(g["volume_concrete"] - 0.8 * 0.15 * 0.098) <= 1e-12,
        f"unexpected concrete volume {g['volume_concrete']}",
    )
    require(
        abs(g["volume_steel"] - 0.8 * 0.0003) <= 1e-14,
        f"unexpected steel volume {g['volume_steel']}",
    )

    for e, row in enumerate(parsed["concrete"]):
        require(row["damage"] == 0.0, f"non-zero concrete damage on element {e}")
    max_blood_steel_pa = 0.0
    total_steel_len = 0.0
    for s, row in enumerate(parsed["steel"]):
        require(row["regime"] == "elastic", f"non-elastic steel regime on segment {s}")
        require(row["plastic_strain"] == 0.0 and row["alpha"] == 0.0, f"plastic state on segment {s}")
        require(row["dissipation"] == 0.0 and row["dissipation_step"] == 0.0, f"dissipation on segment {s}")
        max_blood_steel_pa = max(max_blood_steel_pa, abs(row["stress"]))
        total_steel_len += row["length"]
    require(max_blood_steel_pa < 500e6, f"Blood steel stress {max_blood_steel_pa} >= 500 MPa")
    require(abs(total_steel_len - 0.8) <= 1e-12, f"steel total length mismatch {total_steel_len}")

    fixed_x = set(cert["fixed_x"])
    fixed_y = set(cert["fixed_y"])
    driven_x = set(cert["driven_x"])

    max_free_res = 0.0
    sum_fx = 0.0
    sum_fy = 0.0
    sum_mz = 0.0
    half_ut_f = 0.0
    nodal_driven_fx = 0.0
    nodal_fixed_fx = 0.0
    nodal_fixed_fy = 0.0
    inv_scale = 1.0 / float(refinement_cert.UNITS_PER_M)
    for i, nrow in enumerate(parsed["node"]):
        x_m = P[i][0] * inv_scale
        y_m = P[i][1] * inv_scale
        sum_fx += nrow["fx"]
        sum_fy += nrow["fy"]
        sum_mz += x_m * nrow["fy"] - y_m * nrow["fx"]
        half_ut_f += 0.5 * (nrow["ux"] * nrow["fx"] + nrow["uy"] * nrow["fy"])
        if i in driven_x:
            nodal_driven_fx += nrow["fx"]
        if i in fixed_x:
            nodal_fixed_fx += nrow["fx"]
        if i in fixed_y:
            nodal_fixed_fy += nrow["fy"]
        if i not in fixed_x and i not in driven_x:
            max_free_res = max(max_free_res, abs(nrow["fx"]))
        if i not in fixed_y:
            max_free_res = max(max_free_res, abs(nrow["fy"]))

    # Direct nodal-force reaction checks (compare global summary against direct nodal sums).
    driven_nodal_diff = abs(nodal_driven_fx - g["reaction_driven_x"])
    fixed_x_nodal_diff = abs(nodal_fixed_fx - g["reaction_fixed_x"])
    fixed_y_nodal_diff = abs(nodal_fixed_fy - g["reaction_fixed_y"])
    require(
        driven_nodal_diff <= NODAL_REACTION_REL_TOL * REACTION_SCALE_N,
        f"direct driven nodal fx sum mismatch {driven_nodal_diff:.3e}",
    )
    require(
        fixed_x_nodal_diff <= NODAL_REACTION_REL_TOL * REACTION_SCALE_N,
        f"direct fixed_x nodal fx sum mismatch {fixed_x_nodal_diff:.3e}",
    )
    require(
        fixed_y_nodal_diff <= NODAL_REACTION_REL_TOL * REACTION_SCALE_N,
        f"direct fixed_y nodal fy sum mismatch {fixed_y_nodal_diff:.3e}",
    )

    scale = max(abs(g["reaction_driven_x"]), abs(g["reaction_fixed_x"]), 1.0)
    rel_free_res = max_free_res / scale
    require(
        rel_free_res <= FREE_RESIDUAL_REL_TOL,
        f"printed relative free residual {rel_free_res:.3e} > {FREE_RESIDUAL_REL_TOL}",
    )
    support_balance_x = abs(g["reaction_fixed_x"] + g["reaction_driven_x"])
    require(
        support_balance_x <= FREE_RESIDUAL_REL_TOL * REACTION_SCALE_N,
        f"support balance x imbalance {support_balance_x:.3e}",
    )
    require(
        abs(g["reaction_fixed_y"]) <= FREE_RESIDUAL_REL_TOL * REACTION_SCALE_N,
        f"support balance y imbalance {g['reaction_fixed_y']:.3e}",
    )
    require(abs(sum_fx) <= 1e-10 * REACTION_SCALE_N, f"global sum_fx imbalance {sum_fx:.3e}")
    require(abs(sum_fy) <= 1e-10 * REACTION_SCALE_N, f"global sum_fy imbalance {sum_fy:.3e}")
    require(abs(sum_mz) <= 1e-10 * 0.8 * REACTION_SCALE_N, f"global sum_mz imbalance {sum_mz:.3e}")
    work_mismatch = abs(half_ut_f - g["energy_total"])
    require(work_mismatch <= ENERGY_REL_TOL * WORK_REF_J, f"work-energy mismatch {work_mismatch:.3e}")
    require(
        abs((g["energy_concrete"] + g["energy_steel"]) - g["energy_total"])
        <= ENERGY_REL_TOL * WORK_REF_J,
        "concrete + steel energy sum mismatch",
    )

    # Exact rational post-evaluation directly from raw printed displacement strings.
    raw_u = [nrow["ux_str"] for nrow in parsed["node"]]
    raw_v = [nrow["uy_str"] for nrow in parsed["node"]]
    enc = exact_eval.enclose_raw_displacements(
        X, Y, P, T, raw_u, raw_v, weights_micro=weights_micro
    )
    require(enc["steel_elastic"], "exact rational steel stress reached yield")

    r_blood_frac = Fraction(str(g["reaction_driven_x"]))
    blood_minus_q_n = float(r_blood_frac - enc["Q"])
    blood_compatible = (enc["lo"] - COMPAT_TOL_N <= r_blood_frac <= enc["hi"] + COMPAT_TOL_N)
    require(
        blood_compatible,
        f"reported Blood reaction {g['reaction_driven_x']} outside certified discrete enclosure "
        f"[{float(enc['lo']):.6f}, {float(enc['hi']):.6f}] N +/- {float(COMPAT_TOL_N)} N",
    )

    # Nested refinement gain vs Lot 6 [14701.740163, 14701.740164] N.
    gain_min_n = exact_eval.LOT6_LO_N - enc["hi"]
    gain_max_n = exact_eval.LOT6_HI_N - enc["lo"]
    require(
        gain_min_n > 0,
        f"refined enclosure did not strictly decrease below Lot 6 lower bound (gain_min={float(gain_min_n)})",
    )
    nested_gain = dict(
        lot6_enclosure_outward_N=["14701.740163", "14701.740164"],
        gain_min_N=float(gain_min_n),
        gain_max_N=float(gain_max_n),
        strict_decrease_verified=True,
    )
    if witness is not None:
        below_witness = enc["lo"] <= witness["witness_upper_N"]
        require(
            below_witness,
            f"refined discrete lower bound {float(enc['lo']):.6f} N exceeds admissible witness "
            f"{float(witness['witness_upper_N']):.6f} N",
        )
        nested_gain["witness_upper_outward_N"] = witness["witness_upper_outward"]
        nested_gain["below_or_equal_witness_upper"] = below_witness
        nested_gain["extra_gain_below_witness_N"] = float(witness["witness_upper_N"] - enc["hi"])

    blood_point_decision = exact_eval.evaluate_decision(
        r_blood_frac, r_blood_frac, exact_eval.LOT4_LOWER_N, exact_eval.LOT4_UPPER_N
    )

    return dict(
        blood=dict(
            reaction_driven_x_N=g["reaction_driven_x"],
            reaction_fixed_x_N=g["reaction_fixed_x"],
            reaction_fixed_y_N=g["reaction_fixed_y"],
            nodal_driven_fx_sum_N=nodal_driven_fx,
            nodal_fixed_fx_sum_N=nodal_fixed_fx,
            nodal_fixed_fy_sum_N=nodal_fixed_fy,
            driven_nodal_diff_N=driven_nodal_diff,
            fixed_x_nodal_diff_N=fixed_x_nodal_diff,
            fixed_y_nodal_diff_N=fixed_y_nodal_diff,
            support_balance_x_N=support_balance_x,
            free_dofs=g["free_dofs"],
            iterations=g["iterations"],
            reported_residual_N=g["residual_max"],
            printed_free_residual_N=max_free_res,
            relative_free_residual=rel_free_res,
            energy_concrete_J=g["energy_concrete"],
            energy_steel_J=g["energy_steel"],
            energy_total_J=g["energy_total"],
            half_ut_f_J=half_ut_f,
            work_mismatch_J=work_mismatch,
            tangent_condensed_N_per_m=g["tangent_condensed"],
            sum_fx_N=sum_fx,
            sum_fy_N=sum_fy,
            sum_mz_Nm=sum_mz,
            max_steel_stress_MPa=max_blood_steel_pa / 1e6,
            steel_total_length_m=total_steel_len,
        ),
        exact_enclosure=format_enclosure_block(enc, blood_compatible, blood_minus_q_n),
        nested_gain=nested_gain,
        lot4_comparison=dict(
            continuum_bracket_N=["14605.65", "14665.05"],
            enclosure_decision=enc["decision"],
            blood_reported_decision=blood_point_decision,
        ),
    )


def invoke_blood(
    binary: Path,
    model_text: str,
    timeout_s: float,
    raw_dir: Path | None,
    case_name: str,
) -> tuple[int, bytes, bytes, dict]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        model_path = tmp_path / f"{case_name}.txt"
        model_path.write_text(model_text, encoding="ascii")
        stats_path = tmp_path / "time.txt"
        timed = os.access(TIME_BIN, os.X_OK)
        cmd = [str(binary), str(model_path)]
        if timed:
            cmd = [str(TIME_BIN), "-v", "-o", str(stats_path), *cmd]
        start = time.perf_counter()
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "LC_ALL": "C"},
            start_new_session=True,
        ) as proc:
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
            except BaseException:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
                raise
        wall_s = time.perf_counter() - start
        peak_rss_kib = None
        if timed and stats_path.exists():
            match = re.search(
                r"Maximum resident set size \(kbytes\):\s*(\d+)",
                stats_path.read_text(encoding="utf-8", errors="replace"),
            )
            if match:
                peak_rss_kib = int(match.group(1))
        if peak_rss_kib is None:
            peak_rss_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        meta = dict(
            case=case_name,
            model_sha256=sha256_bytes(model_text.encode("ascii")),
            exit_code=proc.returncode,
            wall_seconds=wall_s,
            peak_rss_kib=peak_rss_kib,
            rss_source="GNU time" if timed else "RUSAGE_CHILDREN",
            stdout_bytes=len(stdout),
            stdout_sha256=sha256_bytes(stdout),
            stderr_bytes=len(stderr),
        )
        if raw_dir is not None:
            raw_dir.mkdir(parents=True, exist_ok=True)
            out_file = raw_dir / f"{case_name}.stdout"
            out_file.write_bytes(stdout)
            meta["stdout_file"] = out_file.name
        return proc.returncode, stdout, stderr, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline refinement certificate, path weights, optional energy witness, and model check (no Blood call).",
    )
    mode.add_argument(
        "--solve",
        action="store_true",
        help="Execute the single authorized sparse_elastic_direct Blood solve + refusal witnesses.",
    )
    parser.add_argument("--binary", type=Path, default=REPO_ROOT / "reinforced/build/reinforced")
    parser.add_argument("--expected-binary-sha256", default=APPROVED_BINARY_SHA256)
    parser.add_argument(
        "--lot6-raw-stdout",
        type=Path,
        help="Optional Lot 6 raw stdout file (SHA-256 verified) for independent pre-solve energy witness.",
    )
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--min-mem-gib", type=float, default=6.0)
    parser.add_argument("--budget-seconds", type=float, default=90.0)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None:
        validate_out_path(args.out)

    provenance = load_provenance()
    X0, Y0, P0, T0 = refinement_cert.load_coarse_fan()
    X, Y, P, T, midpoint_parents = refinement_cert.refine_red(X0, Y0, P0, T0)
    cert = refinement_cert.certify_refined_geometry(X0, Y0, P0, T0, X, Y, P, T)
    weights = exact_eval.compute_path_weights(X, Y, P, T)
    model_text = refinement_cert.build_blood_model(X, Y, P, T, cert)

    witness = None
    witness_block = None
    if args.lot6_raw_stdout is not None:
        raw_sha = sha256_file(args.lot6_raw_stdout)
        require(
            raw_sha == exact_eval.LOT6_RAW_STDOUT_SHA256,
            f"Lot 6 raw stdout SHA mismatch: got {raw_sha}, expected {exact_eval.LOT6_RAW_STDOUT_SHA256}",
        )
        coarse_u, coarse_v = parse_coarse_nodes_from_stdout(
            args.lot6_raw_stdout.read_text(encoding="ascii"), len(P0)
        )
        witness = exact_eval.verify_coarse_energy_witness(
            X, Y, P, T, len(P0), midpoint_parents, coarse_u, coarse_v, check_lot6_range=True
        )
        require(
            witness["witness_upper_N"] <= exact_eval.WITNESS_UPPER_TARGET_N,
            f"pre-solve energy witness {witness['witness_upper_outward']} N exceeds "
            f"target {float(exact_eval.WITNESS_UPPER_TARGET_N):.6f} N",
        )
        witness_block = format_witness_block(witness, raw_sha)

    report: dict = dict(
        status="incomplete",
        mode="dry_run" if args.dry_run else "solve",
        fan_sha256=refinement_cert.FAN_SHA256,
        refined_mesh_sha256=cert["mesh_sha256"],
        provenance=provenance,
        geometry=dict(
            nodes=cert["node_count"],
            elements=cert["triangle_count"],
            bar_segments=cert["bar_segment_count"],
            free_dofs=cert["free_dofs"],
            fixed_x=len(cert["fixed_x"]),
            fixed_y=len(cert["fixed_y"]),
            driven_x=len(cert["driven_x"]),
            min_edge_m=cert["min_edge_m"],
            min_det=cert["min_det"],
            total_area_m2=cert["total_area_m2"],
            nested_from_coarse=cert["nested_from_coarse"],
            within_sparse_node_cap=cert["within_sparse_node_cap"],
            sparse_node_cap=refinement_cert.BLOOD_SPARSE_MAX_NODES,
            factor_limit_mib=refinement_cert.BLOOD_DEFAULT_FACTOR_LIMIT_MIB,
        ),
        path_weights=dict(
            start_triangle=weights["start_triangle"],
            free_dofs=weights["free_dofs"],
            max_weight_micro=weights["max_weight_micro"],
            sum_weight_micro=weights["sum_weight_micro"],
        ),
        model_lines=len(model_text.splitlines()),
        model_bytes=len(model_text.encode("ascii")),
        model_sha256=sha256_bytes(model_text.encode("ascii")),
        caveats=(
            "Single global 1-to-4 red refinement of the fixed linear-elastic Lot 6 fan mesh. "
            "Nested pair only; no asymptotic convergence order claim, no experimental validation, "
            "no continuum plasticity or Mazars damage claim."
        ),
    )
    if witness_block is not None:
        report["pre_solve_energy_witness"] = witness_block

    if args.dry_run:
        report["status"] = "dry_run_ok"
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.out:
            args.out.write_text(payload, encoding="ascii")
        else:
            print(payload, end="")
        return

    # Stage 2 (--solve): verify binary provenance, mandatory lock and external raw-dir, then run.
    require(args.lock is not None, "--lock is mandatory under --solve")
    require(args.raw_dir is not None, "--raw-dir is mandatory under --solve")
    raw_resolved = args.raw_dir.resolve()
    require(
        not raw_resolved.is_relative_to(REPO_ROOT),
        "--raw-dir must be outside the repository",
    )
    raw_resolved.mkdir(parents=True, exist_ok=True)
    binary_sha = sha256_file(args.binary)
    require(
        binary_sha == args.expected_binary_sha256,
        f"binary SHA mismatch: got {binary_sha}, expected {args.expected_binary_sha256}",
    )
    report["binary"] = display_binary(args.binary)
    report["binary_sha256"] = binary_sha
    report["refusals"] = []

    with ExitStack() as stack:
        lock_file = stack.enter_context(args.lock.open("a"))
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AuditError(f"lock busy: {args.lock}") from exc
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
        try:
            deadline = time.monotonic() + args.budget_seconds
            report["initial_mem_available_gib"] = check_memory(args.min_mem_gib)

            rem = deadline - time.monotonic()
            require(rem > 2.0, "wall-clock budget exhausted before solve")
            code, stdout, stderr, meta = invoke_blood(
                args.binary, model_text, rem, raw_resolved, "fan_refined_sparse_elastic_direct"
            )
            report["solve_meta"] = meta
            if code != 0:
                meta["stderr"] = stderr.decode("utf-8", "replace").strip()
                raise AuditError(f"nominal refined fan solve exited {code}: {meta['stderr']}")
            require(len(stderr) == 0, f"unexpected stderr on nominal solve: {stderr!r}")

            audit = audit_blood_output(
                stdout.decode("ascii"), X, Y, P, T, cert, weights["weights_micro"], witness=witness
            )
            report["audit"] = audit
            require(
                audit["lot4_comparison"]["enclosure_decision"]["conformity"] != "contradiction",
                "Lot 4 conformity contradiction: discrete enclosure lies strictly below proven continuum lower bound",
            )

            # Negative refusal witnesses (no retry, stop on first unexpected outcome).
            for fault, expected_code in REFUSAL_FAULTS:
                check_memory(args.min_mem_gib)
                rem = deadline - time.monotonic()
                require(rem > 2.0, f"wall-clock budget exhausted before refusal {fault}")
                bad_text = refinement_cert.build_blood_model(X, Y, P, T, cert, fault=fault)
                rc, r_out, r_err, r_meta = invoke_blood(
                    args.binary, bad_text, rem, raw_resolved, f"refusal_{fault}"
                )
                r_meta["expected_exit_code"] = expected_code
                r_meta["stderr"] = r_err.decode("utf-8", "replace").strip()
                if fault == "factor_limit_1kib":
                    factor_bytes = parse_factor_bytes_from_stderr(r_meta["stderr"])
                    r_meta["reported_factor_bytes"] = factor_bytes
                    r_meta["within_default_64mib_limit"] = factor_bytes <= BLOOD_DEFAULT_FACTOR_LIMIT_BYTES
                report["refusals"].append(r_meta)
                require(
                    rc == expected_code and not r_out and bool(r_err),
                    f"refusal {fault}: expected exit {expected_code} empty stdout nonempty stderr, "
                    f"got exit {rc}, stdout {len(r_out)}B, stderr={r_meta['stderr']!r}",
                )

            report["status"] = "complete"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = str(exc)
            raise
        finally:
            if args.out:
                args.out.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n",
                    encoding="ascii",
                )


if __name__ == "__main__":
    main()
