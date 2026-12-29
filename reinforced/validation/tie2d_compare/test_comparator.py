#!/usr/bin/env python3
"""Synthetic positive and negative unit tests for the 2D tie FE comparator.

All inputs in these tests are synthetic test fixtures constructed in memory
solely to verify comparator acceptance and rejection rules. No FE computation
is performed and no claim of solver verification is made.
"""

from __future__ import annotations

import ast
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

COMPARE_DIR = Path(__file__).resolve().parent
if str(COMPARE_DIR) not in sys.path:
    sys.path.insert(0, str(COMPARE_DIR))

import comparator as cmp_mod


def _make_synthetic_step(
    reference: dict,
    law: str,
    formulation: str,
    step_index: int,
    *,
    include_right_reactions: bool = True,
    include_optional: bool = True,
) -> dict:
    """Build a synthetic test fixture matching `reference.json` at one step."""
    ref_step = reference["histories"][law]["steps"][step_index]
    strain = float(ref_step["strain"])
    nodes = [
        {
            "node": idx,
            "x_m": x_m,
            "y_m": y_m,
            "ux_m": strain * x_m,
            "uy_m": 0.0,
        }
        for idx, (x_m, y_m) in enumerate(cmp_mod.expected_mesh_nodes(reference))
    ]
    ref_g = ref_step["global"]
    ref_c = ref_step["concrete"]
    ref_s = ref_step["steel"]

    payload: dict = {
        "step": int(ref_step["step"]),
        "u_bar_m": float(ref_step["u_bar_m"]),
        "reaction_left_N": float(ref_g["reaction_left_N"]),
        "reaction_right_N": float(ref_g["reaction_right_N"]),
        "reaction_y_N": float(ref_g["reaction_y_N"]),
        "max_free_residual_N": 0.0,
        "tangent_N_per_m": float(ref_g["tangent_N_per_m"]),
        "secant_N_per_m": float(ref_g["secant_N_per_m"]),
        "nodes": nodes,
        "concrete": {
            "regime": ref_c["regime"],
            "kappa": float(ref_c["kappa"]),
            "damage": float(ref_c["damage"]),
            "stress_Pa": float(ref_c["stress_Pa"]),
            "stored_energy_J": float(ref_c["stored_energy_J"]),
            "dissipation_cum_J": float(ref_c["dissipation_cum_J"]),
        },
        "steel": {
            "regime": ref_s["regime"],
            "stress_Pa": float(ref_s["stress_Pa"]),
            "plastic_strain": float(ref_s["plastic_strain"]),
            "alpha": float(ref_s["alpha"]),
            "stored_energy_J": float(ref_s["stored_energy_J"]),
            "dissipation_cum_J": float(ref_s["dissipation_cum_J"]),
        },
    }
    if include_right_reactions:
        payload["right_nodal_reactions_N"] = cmp_mod.expected_right_nodal_reactions(
            reference, law, formulation, step_index
        )
    if include_optional:
        payload["strain"] = strain
        payload["stored_energy_J"] = float(ref_g["stored_energy_J"])
        payload["dissipation_step_J"] = float(ref_g["dissipation_step_J"])
        payload["dissipation_cum_J"] = float(ref_g["dissipation_cum_J"])
        payload["external_work_step_J"] = float(ref_g["external_work_step_exact_J"])
        payload["external_work_cum_J"] = float(ref_g["external_work_cum_exact_J"])
        payload["concrete"]["force_N"] = float(ref_c["force_N"])
        payload["concrete"]["dissipation_step_J"] = float(ref_c["dissipation_step_J"])
        payload["concrete"]["tangent_Pa"] = float(ref_c["tangent_Pa"])
        payload["concrete"]["secant_Pa"] = float(ref_c["secant_Pa"])
        payload["steel"]["yield_Pa"] = float(ref_s["yield_Pa"])
        payload["steel"]["force_N"] = float(ref_s["force_N"])
        payload["steel"]["dissipation_step_J"] = float(ref_s["dissipation_step_J"])
        payload["steel"]["tangent_Pa"] = float(ref_s["tangent_Pa"])
    return payload


def _make_synthetic_history(
    reference: dict,
    law: str,
    formulation: str,
    *,
    tangent_mode: str = "analytical",
    include_right_reactions_all: bool = True,
) -> dict:
    n_steps = len(reference["histories"][law]["steps"])
    return {
        "schema_version": 1,
        "law": law,
        "formulation": formulation,
        "tangent_mode": tangent_mode,
        "steps": [
            _make_synthetic_step(
                reference,
                law,
                formulation,
                i,
                include_right_reactions=(
                    include_right_reactions_all
                    or cmp_mod._requires_right_nodal_reactions(law, i)
                ),
            )
            for i in range(n_steps)
        ],
    }


class TestTie2DComparator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ref = cmp_mod.load_reference()

    def test_stdlib_only_no_forbidden_imports(self) -> None:
        stdlib = set(sys.stdlib_module_names)
        for py_file in (COMPARE_DIR / "comparator.py", COMPARE_DIR / "__init__.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {py_file.name}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        continue
                    assert node.module is not None
                    top = node.module.split(".")[0]
                    self.assertIn(top, stdlib, f"Non-stdlib import {top!r} in {py_file.name}")

    def test_positive_all_four_law_and_formulation_histories(self) -> None:
        for law in cmp_mod.SUPPORTED_LAWS:
            for formulation in cmp_mod.SUPPORTED_FORMULATIONS:
                with self.subTest(law=law, formulation=formulation):
                    hist = _make_synthetic_history(self.ref, law, formulation)
                    report = cmp_mod.compare_history(
                        hist,
                        reference=self.ref,
                        require_right_nodal_reactions_all_steps=True,
                    )
                    self.assertTrue(report.passed, msg=str(report.failures))
                    self.assertEqual(len(report.steps), 8)
                    self.assertEqual(len(report.failures), 0)

    def test_positive_step_api_and_tangent_modes(self) -> None:
        for mode in cmp_mod.SUPPORTED_TANGENT_MODES:
            with self.subTest(tangent_mode=mode):
                step = _make_synthetic_step(
                    self.ref, "mazars_tension_concrete_ep_steel", "local_net_volume", 2
                )
                if mode == "secant":
                    step.pop("tangent_N_per_m")
                res = cmp_mod.compare_step(
                    step,
                    law="mazars_tension_concrete_ep_steel",
                    formulation="local_net_volume",
                    step_index=2,
                    tangent_mode=mode,
                    reference=self.ref,
                )
                self.assertTrue(res.passed, msg=str(res.failures))

    def test_positive_perturbations_strictly_within_reference_tolerances(self) -> None:
        step = _make_synthetic_step(
            self.ref, "elastic_concrete_ep_steel", "uniform_smeared_net", 3
        )
        tols = self.ref["tolerances"]
        step["u_bar_m"] += 0.5 * tols["displacement_rel"] * abs(step["u_bar_m"])
        step["nodes"][7]["ux_m"] += 0.5 * tols["displacement_rel"] * abs(step["nodes"][7]["ux_m"])
        step["nodes"][7]["uy_m"] += 0.5 * tols["displacement_abs_m"]
        step["reaction_right_N"] += 0.5 * tols["reaction_rel"] * abs(step["reaction_right_N"])
        step["max_free_residual_N"] = (
            0.5 * tols["free_nodal_residual_rel_to_reaction"] * abs(step["reaction_right_N"])
        )
        step["tangent_N_per_m"] += 0.5 * tols["tangent_analytical_rel"] * abs(step["tangent_N_per_m"])
        res = cmp_mod.compare_step(
            step,
            law="elastic_concrete_ep_steel",
            formulation="uniform_smeared_net",
            step_index=3,
            reference=self.ref,
        )
        self.assertTrue(res.passed, msg=str(res.failures))

    def test_negative_no_tolerance_widening_across_all_quantities(self) -> None:
        tols = self.ref["tolerances"]
        base = _make_synthetic_step(
            self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3
        )

        # 1) Displacement above rel tol
        s = copy.deepcopy(base)
        s["u_bar_m"] += 1.1 * tols["displacement_rel"] * abs(s["u_bar_m"])
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        self.assertIn("u_bar_m", {f.name for f in r.failures})

        # 2) Displacement uy above abs tol (1e-15 m)
        s = copy.deepcopy(base)
        s["nodes"][6]["uy_m"] = 1.1 * tols["displacement_abs_m"]
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        self.assertIn("nodes[6].uy_m", {f.name for f in r.failures})

        # 3) Reaction above rel tol
        s = copy.deepcopy(base)
        s["reaction_right_N"] += 1.1 * tols["reaction_rel"] * abs(s["reaction_right_N"])
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        self.assertIn("reaction_right_N", {f.name for f in r.failures})

        # 4) Reaction_y above abs tol (1e-9 N)
        s = copy.deepcopy(base)
        s["reaction_y_N"] = 1.1 * tols["reaction_abs_N"]
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        self.assertIn("reaction_y_N", {f.name for f in r.failures})

        # 5) Analytical tangent fails at 5e-9 rel, passes in fd_f64 mode, fails in fd_f64 at 1.1e-8
        s = copy.deepcopy(base)
        s["tangent_N_per_m"] *= 1.0 + 5e-9
        r_ana = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            tangent_mode="analytical",
            reference=self.ref,
        )
        self.assertFalse(r_ana.passed)
        self.assertIn("tangent_N_per_m", {f.name for f in r_ana.failures})

        r_fd_ok = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            tangent_mode="fd_f64",
            reference=self.ref,
        )
        self.assertTrue(r_fd_ok.passed, msg=str(r_fd_ok.failures))

        s["tangent_N_per_m"] = base["tangent_N_per_m"] * (1.0 + 1.1 * tols["tangent_fd_f64_rel"])
        r_fd_fail = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            tangent_mode="fd_f64",
            reference=self.ref,
        )
        self.assertFalse(r_fd_fail.passed)
        self.assertIn("tangent_N_per_m", {f.name for f in r_fd_fail.failures})

        # 6) Chord ratio R/u_bar rejected as secant_N_per_m after steel plasticization
        s = copy.deepcopy(base)
        s["secant_N_per_m"] = s["reaction_right_N"] / s["u_bar_m"]
        r_sec = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            tangent_mode="secant",
            reference=self.ref,
        )
        self.assertFalse(r_sec.passed)
        self.assertIn("secant_N_per_m", {f.name for f in r_sec.failures})

        # 7) Normalized free residual above 1e-12 * max(|R_x|, 1) and negative residual
        s = copy.deepcopy(base)
        s["max_free_residual_N"] = (
            1.1 * tols["free_nodal_residual_rel_to_reaction"] * abs(base["reaction_right_N"])
        )
        r_res = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r_res.passed)
        self.assertIn("max_free_residual_N", {f.name for f in r_res.failures})

        s["max_free_residual_N"] = -1e-15
        r_neg = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r_neg.passed)
        self.assertIn("max_free_residual_N", {f.name for f in r_neg.failures})

        # 8) Step 0 normalized free residual uses scale = max(|0|, 1 N) = 1 N
        s0 = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 0)
        s0["max_free_residual_N"] = 1.1e-12
        r0 = cmp_mod.compare_step(
            s0, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r0.passed)
        self.assertIn("max_free_residual_N", {f.name for f in r0.failures})

    def test_negative_affine_nodal_field_order_and_coordinates(self) -> None:
        base = _make_synthetic_step(
            self.ref, "elastic_concrete_ep_steel", "local_net_volume", 2
        )

        # Wrong node count (19 nodes)
        s = copy.deepcopy(base)
        s["nodes"].pop()
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        self.assertIn("nodes.count", {f.name for f in r.failures})

        # Swapped node order (node 1 and node 2 swapped)
        s = copy.deepcopy(base)
        s["nodes"][1], s["nodes"][2] = s["nodes"][2], s["nodes"][1]
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        failed = {f.name for f in r.failures}
        self.assertIn("nodes[1].node", failed)
        self.assertIn("nodes[2].node", failed)
        self.assertIn("nodes[1].x_m", failed)

        # Shifted node coordinate (node 7 y_m shifted by 5 mm)
        s = copy.deepcopy(base)
        s["nodes"][7]["y_m"] = 0.055
        r = cmp_mod.compare_step(
            s, law="elastic_concrete_ep_steel", formulation="local_net_volume", reference=self.ref
        )
        self.assertFalse(r.passed)
        self.assertIn("nodes[7].y_m", {f.name for f in r.failures})

    def test_negative_right_nodal_reaction_distribution_and_formulation_swap(self) -> None:
        # Missing right_nodal_reactions_N at elastic step 3 is rejected
        s_missing = _make_synthetic_step(
            self.ref,
            "elastic_concrete_ep_steel",
            "local_net_volume",
            3,
            include_right_reactions=False,
        )
        r_missing = cmp_mod.compare_step(
            s_missing,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            reference=self.ref,
        )
        self.assertFalse(r_missing.passed)
        self.assertIn("right_nodal_reactions_N", {f.name for f in r_missing.failures})

        # Formulation 1 reactions submitted under Formulation 2 are rejected (and vice versa)
        s_f1 = _make_synthetic_step(
            self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3
        )
        r_swap = cmp_mod.compare_step(
            s_f1,
            law="elastic_concrete_ep_steel",
            formulation="uniform_smeared_net",
            reference=self.ref,
        )
        self.assertFalse(r_swap.passed)
        failed = {f.name for f in r_swap.failures}
        self.assertIn("right_nodal_reactions_N[0].Rx_N", failed)
        self.assertIn("right_nodal_reactions_N[1].Rx_N", failed)

        # Asymmetric perturbation creating non-zero moment about y=H/2
        s_asym = copy.deepcopy(s_f1)
        s_asym["right_nodal_reactions_N"][0]["Rx_N"] += 10.0
        s_asym["right_nodal_reactions_N"][3]["Rx_N"] -= 10.0
        r_asym = cmp_mod.compare_step(
            s_asym,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            reference=self.ref,
        )
        self.assertFalse(r_asym.passed)
        self.assertIn("right_nodal_reactions_N.moment_about_mid_Nm", {f.name for f in r_asym.failures})

    def test_negative_energy_balance_and_constitutive_states(self) -> None:
        base = _make_synthetic_step(
            self.ref, "mazars_tension_concrete_ep_steel", "local_net_volume", 4
        )

        # Energy balance broken (steel dissipation shifted)
        s = copy.deepcopy(base)
        s["steel"]["dissipation_cum_J"] += 1e-6
        r = cmp_mod.compare_step(
            s,
            law="mazars_tension_concrete_ep_steel",
            formulation="local_net_volume",
            reference=self.ref,
        )
        self.assertFalse(r.passed)
        failed = {f.name for f in r.failures}
        self.assertIn("steel.dissipation_cum_J", failed)
        self.assertIn("energy.balance_vs_reference_work_J", failed)
        self.assertIn("energy.balance_vs_reported_work_J", failed)

        # Wrong concrete regime & damage
        s = copy.deepcopy(base)
        s["concrete"]["regime"] = "secant"
        s["concrete"]["damage"] = 0.5
        r = cmp_mod.compare_step(
            s,
            law="mazars_tension_concrete_ep_steel",
            formulation="local_net_volume",
            reference=self.ref,
        )
        self.assertFalse(r.passed)
        failed = {f.name for f in r.failures}
        self.assertIn("concrete.regime", failed)
        self.assertIn("concrete.damage", failed)

        # Wrong steel regime & plastic strain
        s = copy.deepcopy(base)
        s["steel"]["regime"] = "elastic"
        s["steel"]["plastic_strain"] = 0.0
        r = cmp_mod.compare_step(
            s,
            law="mazars_tension_concrete_ep_steel",
            formulation="local_net_volume",
            reference=self.ref,
        )
        self.assertFalse(r.passed)
        failed = {f.name for f in r.failures}
        self.assertIn("steel.regime", failed)
        self.assertIn("steel.plastic_strain", failed)

    def test_negative_non_finite_booleans_and_lacunes(self) -> None:
        base = _make_synthetic_step(
            self.ref, "elastic_concrete_ep_steel", "local_net_volume", 1
        )
        for bad in (math.nan, math.inf, -math.inf, None, True, False, "1.0"):
            with self.subTest(bad_value=bad):
                s = copy.deepcopy(base)
                s["reaction_right_N"] = bad
                r = cmp_mod.compare_step(
                    s,
                    law="elastic_concrete_ep_steel",
                    formulation="local_net_volume",
                    reference=self.ref,
                )
                self.assertFalse(r.passed)
                self.assertIn("reaction_right_N", {f.name for f in r.failures})

        # Missing required sections/fields
        for missing_key in ("nodes", "concrete", "steel", "max_free_residual_N", "tangent_N_per_m"):
            with self.subTest(missing_key=missing_key):
                s = copy.deepcopy(base)
                del s[missing_key]
                r = cmp_mod.compare_step(
                    s,
                    law="elastic_concrete_ep_steel",
                    formulation="local_net_volume",
                    reference=self.ref,
                )
                self.assertFalse(r.passed)
                self.assertIn(missing_key, {f.name for f in r.failures})

        # History lacunes: missing step, duplicate step, swapped steps, bool step id
        hist = _make_synthetic_history(self.ref, "elastic_concrete_ep_steel", "local_net_volume")

        h_gap = copy.deepcopy(hist)
        h_gap["steps"].pop(4)
        r_gap = cmp_mod.compare_history(h_gap, reference=self.ref)
        self.assertFalse(r_gap.passed)
        self.assertIn("steps.count", {f.name for f in r_gap.history_checks if not f.passed})

        h_dup = copy.deepcopy(hist)
        h_dup["steps"][4] = copy.deepcopy(h_dup["steps"][3])
        r_dup = cmp_mod.compare_history(h_dup, reference=self.ref)
        self.assertFalse(r_dup.passed)
        self.assertIn("steps.sequence", {f.name for f in r_dup.history_checks if not f.passed})

        h_swap = copy.deepcopy(hist)
        h_swap["steps"][2], h_swap["steps"][3] = h_swap["steps"][3], h_swap["steps"][2]
        r_swap = cmp_mod.compare_history(h_swap, reference=self.ref)
        self.assertFalse(r_swap.passed)
        self.assertIn("steps.sequence", {f.name for f in r_swap.history_checks if not f.passed})

        h_bool = copy.deepcopy(hist)
        h_bool["steps"][1]["step"] = True
        r_bool = cmp_mod.compare_history(h_bool, reference=self.ref)
        self.assertFalse(r_bool.passed)
        self.assertIn("steps.sequence", {f.name for f in r_bool.history_checks if not f.passed})

    def test_negative_mazars_step2_localized_branch_despite_low_residual(self) -> None:
        # Case A: Realistic localized equilibrium at Mazars step 2
        # (R ~ 41128 N instead of 44250.08 N, non-affine interior field, residual << 1e-12)
        s_loc = _make_synthetic_step(
            self.ref, "mazars_tension_concrete_ep_steel", "local_net_volume", 2
        )
        s_loc["max_free_residual_N"] = 1e-13  # well below 1e-12 * 44250.08 N
        s_loc["reaction_right_N"] = 41128.0
        s_loc["reaction_left_N"] = -41128.0
        # Boundary nodes stay on BCs, interior nodes localize (strain concentrates in middle band)
        for rec in s_loc["nodes"]:
            if 0.0 < rec["x_m"] < 0.8:
                rec["ux_m"] += 1.5e-5 * math.sin(math.pi * rec["x_m"] / 0.8)
                rec["uy_m"] += 2.0e-6 * (rec["y_m"] - 0.075)

        r_loc = cmp_mod.compare_step(
            s_loc,
            law="mazars_tension_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=2,
            reference=self.ref,
        )
        self.assertFalse(r_loc.passed)
        checks_by_name = {c.name: c for c in r_loc.checks}
        self.assertTrue(
            checks_by_name["max_free_residual_N"].passed,
            "Residual check should pass on this converged localized branch",
        )
        self.assertFalse(checks_by_name["reaction_right_N"].passed)
        self.assertTrue(
            any(f.name.startswith("nodes[") and f.name.endswith(".ux_m") for f in r_loc.failures),
            "Affine nodal field check must reject localized interior displacements",
        )

        # Case B: Subtle localized interior perturbation alone (even if global scalars matched)
        s_subtle = _make_synthetic_step(
            self.ref, "mazars_tension_concrete_ep_steel", "local_net_volume", 2
        )
        s_subtle["max_free_residual_N"] = 0.0
        s_subtle["nodes"][7]["ux_m"] += 1e-11
        s_subtle["nodes"][7]["uy_m"] -= 1e-11
        r_subtle = cmp_mod.compare_step(
            s_subtle,
            law="mazars_tension_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=2,
            reference=self.ref,
        )
        self.assertFalse(r_subtle.passed)
        failed = {f.name for f in r_subtle.failures}
        self.assertIn("nodes[7].ux_m", failed)
        self.assertIn("nodes[7].uy_m", failed)

    def test_cli_pass_fail_and_error_exit_codes(self) -> None:
        hist = _make_synthetic_history(self.ref, "elastic_concrete_ep_steel", "local_net_volume")
        with tempfile.TemporaryDirectory() as tmpdir:
            ok_path = Path(tmpdir) / "ok_history.json"
            ok_path.write_text(json.dumps(hist), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_ok = cmp_mod.main([str(ok_path), "--json"])
            self.assertEqual(rc_ok, 0)
            parsed = json.loads(buf.getvalue())
            self.assertTrue(parsed["passed"])

            bad_hist = copy.deepcopy(hist)
            bad_hist["steps"][3]["reaction_right_N"] += 1.0
            bad_path = Path(tmpdir) / "bad_history.json"
            bad_path.write_text(json.dumps(bad_hist), encoding="utf-8")

            buf_fail = io.StringIO()
            with redirect_stdout(buf_fail):
                rc_fail = cmp_mod.main([str(bad_path)])
            self.assertEqual(rc_fail, 1)
            self.assertIn("[FAIL]", buf_fail.getvalue())

            step_path = Path(tmpdir) / "step3.json"
            step_path.write_text(json.dumps(hist["steps"][3]), encoding="utf-8")
            buf_step = io.StringIO()
            with redirect_stdout(buf_step):
                rc_step = cmp_mod.main(
                    [
                        str(step_path),
                        "--step",
                        "3",
                        "--law",
                        "elastic_concrete_ep_steel",
                        "--formulation",
                        "local_net_volume",
                    ]
                )
            self.assertEqual(rc_step, 0)

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc_err = cmp_mod.main([str(step_path), "--step", "3"])
            self.assertEqual(rc_err, 2)

    def test_negative_mazars_mandatory_right_reactions_and_formulation_swap(self) -> None:
        # Missing right_nodal_reactions_N at Mazars step 2 is rejected (step and history)
        s_missing = _make_synthetic_step(
            self.ref,
            "mazars_tension_concrete_ep_steel",
            "local_net_volume",
            2,
            include_right_reactions=False,
        )
        r_step = cmp_mod.compare_step(
            s_missing,
            law="mazars_tension_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=2,
            reference=self.ref,
        )
        self.assertFalse(r_step.passed)
        self.assertIn("right_nodal_reactions_N", {f.name for f in r_step.failures})

        # Mazars uniform_smeared_net history declared as local_net_volume is rejected
        h_swap = _make_synthetic_history(
            self.ref,
            "mazars_tension_concrete_ep_steel",
            "uniform_smeared_net",
            include_right_reactions_all=False,
        )
        h_swap["formulation"] = "local_net_volume"
        r_hist = cmp_mod.compare_history(h_swap, reference=self.ref)
        self.assertFalse(r_hist.passed)
        self.assertFalse(r_hist.steps[2].passed)
        self.assertIn("right_nodal_reactions_N[0].Rx_N", {f.name for f in r_hist.steps[2].failures})

    def test_negative_contradictory_labels_duplicate_keys_and_residual_consistency(self) -> None:
        # Step-level contradictory labels vs history
        hist = _make_synthetic_history(self.ref, "elastic_concrete_ep_steel", "local_net_volume")
        hist["steps"][3]["law"] = "mazars_tension_concrete_ep_steel"
        hist["steps"][3]["formulation"] = "uniform_smeared_net"
        hist["steps"][3]["tangent_mode"] = "secant"
        r_hist = cmp_mod.compare_history(hist, reference=self.ref)
        self.assertFalse(r_hist.passed)
        failed = {f.name for f in r_hist.steps[3].failures}
        self.assertIn("step.law", failed)
        self.assertIn("step.formulation", failed)
        self.assertIn("step.tangent_mode", failed)

        # CLI --step with contradictory formulation in step payload
        with tempfile.TemporaryDirectory() as tmpdir:
            st_path = Path(tmpdir) / "bad_step.json"
            st = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3)
            st["formulation"] = "uniform_smeared_net"
            st_path.write_text(json.dumps(st), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cmp_mod.main(
                    [
                        str(st_path),
                        "--step",
                        "3",
                        "--law",
                        "elastic_concrete_ep_steel",
                        "--formulation",
                        "local_net_volume",
                    ]
                )
            self.assertEqual(rc, 1)

            # Duplicate JSON key rejected with exit code 2
            dup_path = Path(tmpdir) / "dup.json"
            raw_txt = json.dumps(
                _make_synthetic_history(self.ref, "elastic_concrete_ep_steel", "local_net_volume")
            ).replace(
                '"formulation": "local_net_volume"',
                '"formulation": "uniform_smeared_net", "formulation": "local_net_volume"',
                1,
            )
            dup_path.write_text(raw_txt, encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                rc_dup = cmp_mod.main([str(dup_path)])
            self.assertEqual(rc_dup, 2)
            self.assertIn("Duplicate JSON key", err.getvalue())

        # Inconsistent max_free_residual_N vs components
        s_res = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3)
        s_res["max_free_residual_N"] = 0.0
        s_res["max_free_residual_x_N"] = 1.4e-6
        r_res = cmp_mod.compare_step(
            s_res,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=3,
            reference=self.ref,
        )
        self.assertFalse(r_res.passed)
        self.assertIn("max_free_residual_N.consistency_max_free_residual_x_N", {f.name for f in r_res.failures})

        s_res2 = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3)
        s_res2["max_free_residual_N"] = 1e-8
        s_res2["max_free_residual_x_N"] = 0.0
        s_res2["max_free_residual_y_N"] = 0.0
        r_res2 = cmp_mod.compare_step(
            s_res2,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=3,
            reference=self.ref,
        )
        self.assertFalse(r_res2.passed)
        self.assertIn("max_free_residual_N.consistency_components", {f.name for f in r_res2.failures})

    def test_negative_explicit_null_optional_fields(self) -> None:
        # Explicit null on optional right_nodal_reactions_N at a non-mandatory step
        s = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 1)
        s["right_nodal_reactions_N"] = None
        r = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=1,
            reference=self.ref,
        )
        self.assertFalse(r.passed)
        self.assertIn("right_nodal_reactions_N", {f.name for f in r.failures})

        # Explicit null on optional history tangent_mode
        h = _make_synthetic_history(self.ref, "elastic_concrete_ep_steel", "local_net_volume")
        h["tangent_mode"] = None
        r_h = cmp_mod.compare_history(h, reference=self.ref)
        self.assertFalse(r_h.passed)
        self.assertIn("tangent_mode", {f.name for f in r_h.history_checks if not f.passed})

    def test_negative_fd_f64_keeps_material_tangents_strict_1e11(self) -> None:
        s = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3)
        s["concrete"]["tangent_Pa"] *= 1.0 + 5e-10
        s["steel"]["tangent_Pa"] *= 1.0 + 5e-10
        r = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=3,
            tangent_mode="fd_f64",
            reference=self.ref,
        )
        self.assertFalse(r.passed)
        failed = {f.name for f in r.failures}
        self.assertIn("concrete.tangent_Pa", failed)
        self.assertIn("steel.tangent_Pa", failed)

    def test_negative_huge_json_integer_no_overflow_error(self) -> None:
        s = _make_synthetic_step(self.ref, "elastic_concrete_ep_steel", "local_net_volume", 3)
        s["reaction_right_N"] = 10**400
        r = cmp_mod.compare_step(
            s,
            law="elastic_concrete_ep_steel",
            formulation="local_net_volume",
            step_index=3,
            reference=self.ref,
        )
        self.assertFalse(r.passed)
        self.assertIn("reaction_right_N", {f.name for f in r.failures})

    def test_reference_copy_and_step_metadata(self) -> None:
        law, form = "elastic_concrete_ep_steel", "local_net_volume"
        hist = _make_synthetic_history(self.ref, law, form)
        self.assertFalse(cmp_mod.compare_history(dict(hist, converged=False)).passed)
        step = dict(hist["steps"][3], tangent_mode="fd_f64")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "data.json"
            path.write_text(json.dumps(self.ref), encoding="utf-8")
            self.assertEqual(cmp_mod.load_reference(path), self.ref)
            truncated = copy.deepcopy(self.ref)
            del truncated["histories"][law]["steps"][4:]
            path.write_text(json.dumps(truncated), encoding="utf-8")
            with self.assertRaises(ValueError):
                cmp_mod.load_reference(path)
            args = [str(path), "--step", "3", "--law", law, "--formulation", form]
            for changes, rc in (({}, 0), ({"converged": False}, 1), ({"schema_version": 99}, 1)):
                path.write_text(json.dumps(dict(step, **changes)), encoding="utf-8")
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(cmp_mod.main(args), rc)
            path.write_text("[" * 200000 + "]" * 200000, encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(cmp_mod.main(args), 2)

    def test_strict_json_output_no_infinity_and_relaxed_reference_rejected(self) -> None:
        hist = _make_synthetic_history(self.ref, "elastic_concrete_ep_steel", "local_net_volume")
        hist["steps"][3]["reaction_y_N"] = 1.0
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = Path(tmpdir) / "bad_y.json"
            bad_path.write_text(json.dumps(hist), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out):
                rc = cmp_mod.main([str(bad_path), "--json"])
            self.assertEqual(rc, 1)
            raw_json = out.getvalue()
            self.assertNotIn("Infinity", raw_json)
            self.assertNotIn("NaN", raw_json)
            parsed = json.loads(raw_json)
            self.assertFalse(parsed["passed"])

            # Relaxed --reference is rejected with exit code 2
            relaxed = copy.deepcopy(self.ref)
            relaxed["tolerances"]["reaction_rel"] = 1e-6
            ref_path = Path(tmpdir) / "relaxed_ref.json"
            ref_path.write_text(json.dumps(relaxed), encoding="utf-8")
            err = io.StringIO()
            with redirect_stderr(err):
                rc_ref = cmp_mod.main([str(bad_path), "--reference", str(ref_path)])
            self.assertEqual(rc_ref, 2)
            self.assertIn("exceeds strict reference bound", err.getvalue())


if __name__ == "__main__":
    unittest.main()
