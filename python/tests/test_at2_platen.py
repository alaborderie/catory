"""Synthetic tests of the spectral AT2 unilateral upper-stop (platen) option.

No Blood solver is executed here. Model validation and emission are checked
directly; parser/history tests build a complete synthetic stdout reply from
the documented spectral response of one T3 triangle.
"""

import math
import sys
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
import catory  # noqa: E402
from catory import results as result_module  # noqa: E402

E = 1000.0
NU = 0.3
THICKNESS = 0.1
AT2 = (1e-5, 0.1, 1e-4)
MESH = catory.Mesh([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], [(0, 1, 2)])


def spectrum_model(fractions=(1.0,), platens=((2, 1e-4),), base_x=0.0,
                   young=E, poisson=NU):
    model = catory.PlaneModel(
        MESH, young, poisson, THICKNESS, at2=AT2,
        fractions=fractions, at2_spectral=True)
    model.fix(0, ux=0.0, uy=0.0)
    model.fix(1, ux=base_x, uy=0.0)
    model.fix(2, ux=0.0)
    for node, uy in platens:
        model.at2_platen(node, uy)
    return model


def synth_reply(model, states, *, fixed, platens):
    """Build a coherent synthetic stdout for the one-element test mesh.

    `states` holds `(fraction, node2_uy)` pairs. All other displacements are
    prescribed values scaled by the fraction, nodal damage is zero and no
    external loads are applied.
    """
    mesh = model.mesh
    eta = AT2[2]
    loads = {}
    lines = [
        result_module._AT2_STEP_HEADER,
        result_module._AT2_NODE_HEADER,
        result_module._AT2_ELEMENT_HEADER,
    ]
    mechanics_nodes = []
    final_stress = None
    final_mean_g = None
    for step, (fraction, top_uy) in enumerate(states, 1):
        displacements = []
        for node in range(3):
            row = []
            for axis in (0, 1):
                raw = fixed.get((node, axis), 0.0)
                row.append(raw if fraction == 1.0 else raw * fraction)
            displacements.append(tuple(row))
        displacements[2] = (displacements[2][0], top_uy)
        damages = [0.0, 0.0, 0.0]
        response = result_module._at2_triangle_response(
            mesh, (0, 1, 2), displacements, E, NU, spectral=True)
        mean_g = result_module._at2_mean_g_value(
            damages[0], damages[1], damages[2], eta)
        stress_plus = response["stress_plus"]
        stress_minus = response["stress_minus"]
        stress = tuple(
            math.fsum((mean_g * stress_plus[i], stress_minus[i]))
            for i in range(3))
        sxx, syy, sxy = stress
        volume = (THICKNESS, *response["area_factors"])
        internal = [[[], []] for _ in range(3)]
        for node, gx, gy in zip(
                (0, 1, 2), response["grad_x"], response["grad_y"]):
            internal[node][0].extend((
                result_module._at2_product(*volume, sxx, gx),
                result_module._at2_product(*volume, sxy, gy),
            ))
            internal[node][1].extend((
                result_module._at2_product(*volume, sxy, gx),
                result_module._at2_product(*volume, syy, gy),
            ))
        reactions = []
        for node in range(3):
            rx = math.fsum(internal[node][0])
            ry = math.fsum(internal[node][1])
            reactions.append((rx, ry))
        elastic = result_module._at2_product(*volume, mean_g,
                                             response["positive"])
        elastic = math.fsum((
            elastic,
            result_module._at2_product(*volume, response["negative"])))
        fracture = 0.0
        total = math.fsum((elastic, fracture))
        lines.append(
            f"at2_step {step} {fraction!r} 1 1 1 0.0 0.0 "
            f"{elastic!r} {fracture!r} {total!r}")
        for node, ((x, y), (ux, uy), (rx, ry)) in enumerate(
                zip(mesh.points, displacements, reactions), 1):
            lines.append(
                f"at2_node {step} {node} {damages[node - 1]!r} "
                f"{ux!r} {uy!r} {rx!r} {ry!r}")
        lines.append(f"at2_element {step} 1 {mean_g!r}")
        mechanics_nodes = list(zip(mesh.points, displacements, reactions))
        final_stress = stress
        final_mean_g = mean_g

    permanent = set(fixed)
    support = set(permanent)
    support.update((node, 1) for node in platens)
    fraction = states[-1][0]
    force_x = [0.0] * 3
    force_y = [0.0] * 3
    for node in range(3):
        for axis in (0, 1):
            external = loads.get((node, axis), 0.0) * fraction
            if (node, axis) in support:
                value = mechanics_nodes[node][2][axis] + external
            else:
                value = external
            if axis == 0:
                force_x[node] = value
            else:
                force_y[node] = value
    sum_fx = math.fsum(force_x)
    sum_fy = math.fsum(force_y)
    sum_mz = math.fsum(
        mesh.points[node][0] * force_y[node]
        - mesh.points[node][1] * force_x[node]
        for node in range(3))
    sxx, syy, sxy = final_stress
    vm = math.sqrt(sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy)
    lines.extend((
        "# catory plane: nodes 3 elements 1 dofs 6",
        f"# dofs total 6 free {6 - len(permanent)}",
        "# solver cg jacobi iterations 1 relative_residual 0.0",
        f"# equilibrium sum_fx_N {sum_fx!r} sum_fy_N {sum_fy!r} "
        f"sum_mz_Nm {sum_mz!r}",
    ))
    for node, ((x, y), (ux, uy), (rx, ry)) in enumerate(
            mechanics_nodes, 1):
        lines.append(
            f"node {node} {x!r} {y!r} {ux!r} {uy!r} {rx!r} {ry!r}")
    lines.append(
        f"element 1 {sxx!r} {syy!r} {sxy!r} {vm!r}")
    return "\n".join(lines) + "\n"


class ModelValidation(unittest.TestCase):
    def setUp(self):
        self.model = spectrum_model(
            fractions=(0.5, 1.0), platens=())
        self.before = self.model.to_text()

    def test_fluent_single_candidate_and_sorted_emission(self):
        model = catory.PlaneModel(
            MESH, E, NU, THICKNESS, at2=AT2,
            fractions=(0.5, 1.0), at2_spectral=True)
        self.assertIs(model.at2_platen(2, -1e-4), model)
        self.assertEqual(model.at2_platens, {2: -1e-4})
        self.assertEqual(model.at2_platen_nodes, (2,))
        self.assertIs(model.at2_platen(1, 2e-5), model)
        lines = model.to_text().splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("at2_platen ")],
            ["at2_platen 2 2e-05", "at2_platen 3 -0.0001"])
        self.assertEqual(model.at2_platens, {1: 2e-5, 2: -1e-4})
        self.assertEqual(model.at2_platen_nodes, (1, 2))

    def test_invalid_inputs_leave_model_unchanged(self):
        model = self.model
        for bad in (math.nan, math.inf, -math.inf, "0.1", True, None, object()):
            with self.subTest(uy=bad), self.assertRaises(catory.ModelError):
                model.at2_platen(2, bad)
            self.assertEqual(model.to_text(), self.before)
        for bad in (-1, 3, True, 1.5, "1", None):
            with self.subTest(node=bad), self.assertRaises(catory.ModelError):
                model.at2_platen(bad, 1e-4)
            self.assertEqual(model.to_text(), self.before)
        model.at2_platen(2, 1e-4)
        after = model.to_text()
        with self.assertRaisesRegex(catory.ModelError, "repeated"):
            model.at2_platen(2, 1e-4)
        with self.assertRaisesRegex(catory.ModelError, "repeated"):
            model.at2_platen(2, -1e-4)
        self.assertEqual(model.to_text(), after)

    def test_spectral_at2_is_required_and_cannot_be_disabled(self):
        isotropic = catory.PlaneModel(
            MESH, E, NU, THICKNESS, at2=AT2, fractions=(1.0,))
        before = isotropic.to_text()
        with self.assertRaisesRegex(catory.ModelError, "at2_spectral"):
            isotropic.at2_platen(2, 1e-4)
        self.assertEqual(isotropic.to_text(), before)
        plain = catory.PlaneModel(MESH, E, NU, THICKNESS)
        before = plain.to_text()
        with self.assertRaisesRegex(catory.ModelError, "at2_spectral"):
            plain.at2_platen(2, 1e-4)
        self.assertEqual(plain.to_text(), before)

        model = spectrum_model(platens=((2, 1e-4),))
        before = model.to_text()
        with self.assertRaisesRegex(catory.ModelError, "at2_spectral"):
            model.at2_spectral = False
        self.assertEqual(model.to_text(), before)
        self.assertIs(model.at2_spectral, True)
        with self.assertRaisesRegex(catory.ModelError, "at2_platen"):
            model.at2 = None
        self.assertEqual(model.to_text(), before)

    def test_no_y_fix_in_either_order_and_x_unrestricted(self):
        for order in ("platen_first", "fix_first"):
            with self.subTest(order=order):
                model = spectrum_model(platens=())
                with self.assertRaisesRegex(catory.ModelError, "at2_platen|fix"):
                    if order == "platen_first":
                        model.at2_platen(2, 1e-4)
                        before = model.to_text()
                        model.fix(2, uy=0.0)
                    else:
                        model.fix(2, uy=0.0)
                        before = model.to_text()
                        model.at2_platen(2, 1e-4)
                    self.assertEqual(model.to_text(), before)
                model = spectrum_model(platens=())
                with self.assertRaisesRegex(catory.ModelError, "at2_platen"):
                    if order == "platen_first":
                        model.at2_platen(2, 1e-4)
                        before = model.to_text()
                        model.clamp(2)
                    else:
                        model.clamp(2)
                        before = model.to_text()
                        model.at2_platen(2, 1e-4)
                    self.assertEqual(model.to_text(), before)

        model = catory.PlaneModel(
            MESH, E, NU, THICKNESS, at2=AT2,
            fractions=(1.0,), at2_spectral=True)
        model.at2_platen(2, 1e-4)
        model.fix(2, ux=3e-5)
        lines = model.to_text().splitlines()
        self.assertIn("fix 3 x 3e-05", lines)
        self.assertIn("at2_platen 3 0.0001", lines)
        model.force(2, fx=2.0)
        self.assertIn("force 3 x 2.0", model.to_text().splitlines())

        model = catory.PlaneModel(
            MESH, E, NU, THICKNESS, at2=AT2,
            fractions=(1.0,), at2_spectral=True)
        model.fix(2, ux=3e-5)
        model.force(2, fx=2.0)
        self.assertIs(model.at2_platen(2, 1e-4), model)

    def test_no_y_force_including_traction_in_either_order(self):
        for order in ("platen_first", "force_first"):
            with self.subTest(order=order):
                model = spectrum_model(platens=())
                if order == "platen_first":
                    model.at2_platen(2, 1e-4)
                    before = model.to_text()
                    with self.assertRaisesRegex(catory.ModelError, "y force"):
                        model.force(2, fy=-1.0)
                else:
                    model.force(2, fy=-1.0)
                    before = model.to_text()
                    with self.assertRaisesRegex(catory.ModelError, "y force"):
                        model.at2_platen(2, 1e-4)
                self.assertEqual(model.to_text(), before)

        rect = catory.rectangle(1.0, 1.0, 1, 1)
        top = rect.nodes("ymax")[-1]
        for order in ("platen_first", "traction_first"):
            with self.subTest(traction_order=order):
                model = catory.PlaneModel(
                    rect, E, NU, THICKNESS, at2=AT2,
                    fractions=(1.0,), at2_spectral=True)
                if order == "platen_first":
                    model.at2_platen(top, 1e-4)
                    before = model.to_text()
                    with self.assertRaisesRegex(catory.ModelError, "y force"):
                        model.traction("ymax", ty=1.0)
                else:
                    model.traction("ymax", ty=1.0)
                    before = model.to_text()
                    with self.assertRaisesRegex(catory.ModelError, "y force"):
                        model.at2_platen(top, 1e-4)
                self.assertEqual(model.to_text(), before)

        model = spectrum_model(platens=())
        model.at2_platen(2, 1e-4)
        with self.assertRaisesRegex(catory.ModelError, "y force"):
            model.force(2, fx=2.0, fy=0.0)
        model.force(2, fx=2.0)
        self.assertIn("force 3 x 2.0", model.to_text().splitlines())

    def test_constructor_platens_and_repeated_node(self):
        model = catory.PlaneModel(
            MESH, E, NU, THICKNESS, at2=AT2, fractions=(1.0,),
            at2_spectral=True, at2_platens={2: -1e-4, 1: 2e-5})
        self.assertEqual(model.at2_platens, {1: 2e-5, 2: -1e-4})
        self.assertEqual(
            [line for line in model.to_text().splitlines()
             if line.startswith("at2_platen ")],
            ["at2_platen 2 2e-05", "at2_platen 3 -0.0001"])
        with self.assertRaisesRegex(catory.ModelError, "repeated"):
            catory.PlaneModel(
                MESH, E, NU, THICKNESS, at2=AT2, fractions=(1.0,),
                at2_spectral=True, at2_platens=[(2, 1e-4), (2, 2e-4)])
        with self.assertRaises(catory.ModelError):
            catory.PlaneModel(
                MESH, E, NU, THICKNESS, at2=AT2, fractions=(1.0,),
                at2_spectral=True, at2_platens=[(2,)])


class SyntheticPlatenDiagnostics(unittest.TestCase):
    def setUp(self):
        self.open_model = spectrum_model(
            fractions=(1.0,), platens=((2, 1e-4),), base_x=0.0)
        self.open_fixed = {
            (0, 0): 0.0, (0, 1): 0.0,
            (1, 0): 0.0, (1, 1): 0.0,
            (2, 0): 0.0,
        }
        self.open_reply = synth_reply(
            self.open_model, [(1.0, 0.0)],
            fixed=self.open_fixed, platens={2: 1e-4})

        self.active_model = spectrum_model(
            fractions=(0.5, 1.0), platens=((2, 2e-4),), base_x=-1e-3)
        self.active_fixed = {
            (0, 0): 0.0, (0, 1): 0.0,
            (1, 0): -1e-3, (1, 1): 0.0,
            (2, 0): 0.0,
        }
        self.active_reply = synth_reply(
            self.active_model, [(0.5, 1e-4), (1.0, 2e-4)],
            fixed=self.active_fixed, platens={2: 2e-4})

    def parse(self, reply, model, *, fixed, platens, spectral=True):
        return result_module.parse_at2_output(
            reply, model.fractions, mesh=model.mesh,
            gc=AT2[0], length=AT2[1], eta=AT2[2],
            thickness=THICKNESS, materials=((E, NU),),
            fixed=fixed, forces=None, spectral=spectral, platens=platens)

    def replace_node(self, reply, step, node, field, value):
        lines = reply.splitlines()
        target = f"at2_node {step} {node} "
        index = next(i for i, line in enumerate(lines)
                     if line.startswith(target))
        fields = lines[index].split()
        fields[field] = repr(value)
        lines[index] = " ".join(fields)
        return "\n".join(lines) + "\n"

    def test_valid_open_and_active_histories_and_model_read(self):
        history, _ = self.parse(
            self.open_reply, self.open_model,
            fixed=self.open_fixed, platens={2: 1e-4})
        self.assertEqual(history[0].nodes[2].uy_m, 0.0)
        self.assertEqual(history[0].nodes[2].ry_N, 0.0)
        result = self.open_model._read(self.open_reply, "cg")
        self.assertEqual(result.displacement[2], (0.0, 0.0))
        self.assertEqual(result.reaction[2], (0.0, 0.0))

        history, _ = self.parse(
            self.active_reply, self.active_model,
            fixed=self.active_fixed, platens={2: 2e-4})
        for step, record in enumerate(history, 1):
            node = record.nodes[2]
            self.assertEqual(node.uy_m, 2e-4 * record.fraction)
            self.assertLessEqual(node.ry_N, 0.0)
            self.assertLess(node.ry_N, -1e-6)
        result = self.active_model._read(self.active_reply, "cg")
        self.assertEqual(result.fraction_history, history)
        self.assertLess(result.reaction[2][1], -1e-6)
        self.assertEqual(result.equilibrium["sum_fx_N"], 0.0)
        self.assertEqual(result.equilibrium["sum_fy_N"], 0.0)
        self.assertEqual(result.equilibrium["sum_mz_Nm"], 0.0)

    def test_final_state_must_preserve_exact_contact(self):
        for direction in (-math.inf, math.inf):
            with self.subTest(direction=direction):
                lines = self.active_reply.splitlines()
                index = next(i for i, line in enumerate(lines) if line.startswith("node 3 "))
                fields = lines[index].split()
                self.assertEqual(float(fields[5]), 2e-4)
                fields[5] = repr(math.nextafter(2e-4, direction))
                lines[index] = " ".join(fields)
                with self.assertRaisesRegex(catory.OutputError, "final platen"):
                    self.active_model._read("\n".join(lines) + "\n", "cg")

    def test_complementary_conditions_reject_each_violation(self):
        # Upper stop violated by a tiny positive excess.
        bad = self.replace_node(
            self.open_reply, 1, 3, 5, 2e-4)
        with self.assertRaisesRegex(catory.OutputError, "upper stop"):
            self.parse(bad, self.open_model, fixed=self.open_fixed,
                       platens={2: 1e-4})
        # Active contact cannot pull upward, even by a tiny amount.
        bad = self.replace_node(
            self.active_reply, 2, 3, 7, 1e-30)
        with self.assertRaisesRegex(catory.OutputError, "positive reaction"):
            self.parse(bad, self.active_model, fixed=self.active_fixed,
                       platens={2: 2e-4})
        # Separated node must have an exactly zero reaction.
        bad = self.replace_node(self.open_reply, 1, 3, 7, -1e-30)
        with self.assertRaisesRegex(catory.OutputError, "separated platen"):
            self.parse(bad, self.open_model, fixed=self.open_fixed,
                       platens={2: 1e-4})
        # Fraction scaling: 1.1e-4 exceeds 0.5 * 2e-4 = 1e-4 at step 1.
        bad = self.replace_node(
            self.active_reply, 1, 3, 5, 1.1e-4)
        with self.assertRaisesRegex(catory.OutputError, "upper stop"):
            self.parse(bad, self.active_model, fixed=self.active_fixed,
                       platens={2: 2e-4})

    def test_reconstructed_forces_checked_for_each_step_and_state(self):
        history, _ = self.parse(
            self.active_reply, self.active_model,
            fixed=self.active_fixed, platens={2: 2e-4})
        ry = history[0].nodes[2].ry_N
        bad = self.replace_node(
            self.active_reply, 1, 3, 7, ry - 1e-3)
        with self.assertRaisesRegex(catory.OutputError, "reaction y"):
            self.parse(bad, self.active_model, fixed=self.active_fixed,
                       platens={2: 2e-4})
        # An open node still needs its reconstructed reaction to match.
        # Horizontal compression creates a nonzero internal y force at node 3
        # while the reported ry is clamped to exact zero and uy < target.
        model = spectrum_model(
            fractions=(1.0,), platens=((2, 1e-4),), base_x=-1e-3)
        fixed = dict(self.open_fixed)
        fixed[(1, 0)] = -1e-3
        reply = synth_reply(
            model, [(1.0, 0.0)], fixed=fixed, platens={2: 1e-4})
        lines = reply.splitlines()
        index = next(i for i, line in enumerate(lines)
                     if line.startswith("at2_node 1 3 "))
        fields = lines[index].split()
        self.assertNotEqual(float(fields[7]), 0.0)
        fields[7] = "0.0"
        lines[index] = " ".join(fields)
        bad = "\n".join(lines) + "\n"
        with self.assertRaisesRegex(catory.OutputError, "reaction y"):
            self.parse(bad, model, fixed=fixed, platens={2: 1e-4})

    def test_dofs_free_count_ignores_platen_candidates(self):
        self.assertEqual(
            [line for line in self.active_reply.splitlines()
             if line.startswith("# dofs ")],
            ["# dofs total 6 free 1"])
        for free in (0, 2, 6):
            with self.subTest(free=free):
                bad = self.active_reply.replace(
                    "# dofs total 6 free 1",
                    f"# dofs total 6 free {free}", 1)
                with self.assertRaisesRegex(
                        catory.OutputError, "free count"):
                    self.parse(bad, self.active_model,
                               fixed=self.active_fixed, platens={2: 2e-4})
        # The existing synthetic replies without this optional line still pass.
        trimmed = "\n".join(
            line for line in self.open_reply.splitlines()
            if not line.startswith("# dofs ")
        ) + "\n"
        self.parse(trimmed, self.open_model, fixed=self.open_fixed,
                   platens={2: 1e-4})

    def test_candidate_validation_in_parser(self):
        with self.assertRaisesRegex(catory.OutputError, "permanent y fix"):
            self.parse(self.open_reply, self.open_model,
                       fixed={**self.open_fixed, (2, 1): 0.0},
                       platens={2: 1e-4})
        with self.assertRaisesRegex(catory.OutputError, "y nodal force"):
            result_module.parse_at2_output(
                self.open_reply, (1.0,), mesh=MESH,
                gc=AT2[0], length=AT2[1], eta=AT2[2],
                thickness=THICKNESS, materials=((E, NU),),
                fixed=self.open_fixed, forces={(2, 1): 1e-6},
                spectral=True, platens={2: 1e-4})
        with self.assertRaisesRegex(catory.OutputError, "spectral"):
            self.parse(self.open_reply, self.open_model,
                       fixed=self.open_fixed, platens={2: 1e-4},
                       spectral=False)
        bad_platens = (
            [(2, 1e-4), (2, 2e-4)],
            {3: 1e-4},
            {-1: 1e-4},
            {True: 1e-4},
            {2: math.nan},
            {2: math.inf},
            {2: "0.1"},
            [(2,)],
            "bad",
        )
        for platens in bad_platens:
            with self.subTest(platens=platens), self.assertRaises(
                    catory.OutputError):
                self.parse(self.open_reply, self.open_model,
                           fixed=self.open_fixed, platens=platens)


if __name__ == "__main__":
    unittest.main()
