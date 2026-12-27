"""Manufactured equilibria for all contact patterns of eight unequal sections."""
import unittest

from test_contact import build_input, parse, run_text


class ContactPatterns(unittest.TestCase):
    def test_every_active_set(self):
        # Integer micrometres, newtons and microjoules keep the reference exact.
        # Each one-metre section has area 1e-4 m² and stiffness k N/µm.
        stiffness = [7, 11, 5, 13, 9, 3, 17, 8]
        gaps = [0, 2, 1, 5, 3, 0, 4, 6]
        materials = [(f"m{i}", k * 10**10) for i, k in enumerate(stiffness)]
        elements = [(1., 1e-4, name) for name, _ in materials]
        stops = [(i + 1, gap * 1e-6) for i, gap in enumerate(gaps)]
        loads, references = [], []
        for mask in range(1 << len(gaps)):
            # Start from admissible displacements and strictly complementary
            # multipliers. Recover loads directly from nodal equilibrium.
            contact = [i + 2 if mask & (1 << i) else 0 for i in range(len(gaps))]
            u = [0] + [gap if force else gap - 3 - i % 4
                       for i, (gap, force) in enumerate(zip(gaps, contact))]
            axial = [k * (u[i+1] - u[i]) for i, k in enumerate(stiffness)]
            energy_twice = sum(f * (u[i+1] - u[i]) for i, f in enumerate(axial))
            loads.append([(0, -7)] + [(i + 1, a - b + r) for i, (a, b, r)
                                      in enumerate(zip(axial, axial[1:] + [0], contact))])
            references.append((u, contact, 7 - axial[0], energy_twice))
        result = run_text(build_input(materials, elements, stops, loads))
        self.assertEqual(result.returncode, 0, result.stderr)
        history = parse(result.stdout)
        self.assertEqual(len(history), len(references))
        for mask, (step, reference) in enumerate(zip(history, references)):
            with self.subTest(mask=mask):
                u, contact, reaction, energy_twice = reference
                self.assertEqual(step["active_stops"], sum(r > 0 for r in contact))
                self.assertAlmostEqual(step["reaction_left"], reaction, delta=1e-10)
                self.assertAlmostEqual(step["stored_energy"], energy_twice * 5e-7, delta=1e-15)
                self.assertEqual(len(step["nodes"]), len(u))
                self.assertEqual(len(step["stops"]), len(contact))
                for node, value in zip(step["nodes"], u):
                    self.assertAlmostEqual(node["u"], value * 1e-6, delta=1e-16)
                for stop, force in zip(step["stops"], contact):
                    self.assertEqual(stop["status"], "contact" if force else "open")
                    self.assertAlmostEqual(stop["force"], force, delta=1e-10)
