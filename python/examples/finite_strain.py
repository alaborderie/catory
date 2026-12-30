"""Finite-strain hyperelastic bar in series, and substitution from PlasticChain.

    python3 finite_strain.py [OUTPUT.vtu]

The first part runs the single-element large-displacement reference
(L = 2 m, A = 100 mm^2, E = 200 GPa) through tension, compression and
unloading, and prints the finite-strain force next to the small-strain
linear value E A D / L. The second part builds a PlasticChain for a
two-section bar, creates a FiniteStrainBar from the same geometry and
elastic moduli with FiniteStrainBar.from_plastic_chain, and replays the
same prescribed displacement history. No plastic state is transferred.
"""

import sys

import catory


def print_history(title, history):
    print(f"\n{title}")
    print("step   D_m     F_0       force_N     reaction_N   stored_J    work_J")
    for step in history:
        print(f"{step.number:>4} {step.displacement_m:>9.5f} "
              f"{step.elements[0].stretch:>8.5f} "
              f"{step.force_n:>11.4f} {step.reaction_left_n:>12.4f} "
              f"{step.stored_energy_j:>9.4f} {step.trapezoid_work_j:>9.4f}")


# Single element with the traction/compression history of finite_strain/README.
YOUNG, LENGTH, AREA = 200e9, 2.0, 1e-4
history = [0.0, 1.0, 2.0, 0.5, -1.0, 0.5, 2.0, 0.0]
single = catory.FiniteStrainBar([(LENGTH, AREA, YOUNG)])
single_history = single.history(history)
print_history("Single element: finite-strain hyperelastic bar", single_history)
print("\nSmall-strain comparison (F > 1 tension, F < 1 compression):")
print("   D_m     stretch   finite_force_N   linear_force_N   ratio")
for step, target in zip(single_history, history):
    linear = YOUNG * AREA * target / LENGTH
    if target == 0.0:
        print(f"{target:>7.3f} {1.0:>9.5f} {step.force_n:>16.4f} "
              f"{linear:>16.4f}      -")
    else:
        print(f"{target:>7.3f} {step.elements[0].stretch:>9.5f} "
              f"{step.force_n:>16.4f} {linear:>16.4f} "
              f"{step.force_n / linear:>8.5f}")

# Same two-section geometry and history as examples/plastic_bar.py.
left = catory.PlasticMaterial(200e9, 200e6, 20e9)
right = catory.PlasticMaterial(100e9, 150e6, 10e9)
chain = catory.PlasticChain([
    catory.ChainElement(0.5, 100e-6, left),
    catory.ChainElement(1.5, 200e-6, right),
])
displacements_um = [0, 2000, 5500, 7700, 4500, 1300, -3100, 500]
displacements_m = [value * 1e-6 for value in displacements_um]
finite_bar = catory.FiniteStrainBar.from_plastic_chain(chain)
finite_history = finite_bar.history(displacements_m)
print_history("Two-section bar: FiniteStrainBar from PlasticChain", finite_history)
print("\nFinal step:")
print(f"  force {finite_history.final_step.force_n:.6f} N, "
      f"stored {finite_history.final_step.stored_energy_j:.6f} J, "
      f"no plastic state")
print("The finite bar copied only reference lengths, areas and material E; "
      "it replays the same displacement history as plastic_bar.py.")

if len(sys.argv) > 1:
    import runpy
    from pathlib import Path

    helper = Path(__file__).resolve().with_name("contact_bar.py")
    write_line_grid = runpy.run_path(str(helper))["write_line_grid"]

    final = finite_history.final_step
    write_line_grid(sys.argv[1], final, [
        ("displacement_m", 3, [v for node in final.nodes
                               for v in (node.displacement_m, 0., 0.)]),
    ], [
        ("stretch", [e.stretch for e in final.elements]),
        ("nominal_stress_Pa", [e.nominal_stress_pa for e in final.elements]),
        ("stored_energy_J", [e.energy_j for e in final.elements]),
    ])
