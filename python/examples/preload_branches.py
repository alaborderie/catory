"""One elastic preload, followed by two independent engineering scenarios."""

import math
import sys

import catory


def compare(preload_m=4.7e-4, output=None):
    chain = catory.PlasticChain([
        catory.ChainElement(.8, 1.2e-4, catory.PlasticMaterial(210e9, 250e6, 2e9)),
        catory.ChainElement(1.1, 2.5e-4, catory.PlasticMaterial(70e9, 120e6, 0.)),
    ])
    history = chain.history([preload_m / 2, preload_m])
    force = history.final_step.force_n
    dynamic = catory.DynamicBar.from_plastic_chain(chain, [7800., 2700.])
    release = dynamic.history_from_preload(history, [0.] * 101, dt_s=2e-5)

    # Reuse the same sections. The stop only exists in the static branch.
    gap = 1.5 * preload_m
    contact = catory.ContactBar.from_dynamic_bar(dynamic, stops=[(2, gap)])
    static = contact.history_from_preload(history, [{2: force}, {2: 2 * force}, None])
    held, closed, unloaded = static

    for a, b in zip(held.nodes, release.initial_step.nodes):
        if not math.isclose(a.displacement_m, b.displacement_m, abs_tol=1e-15):
            raise ArithmeticError("preload fields disagree")
    if not math.isclose(closed.contact_forces_n[0], force / 2, rel_tol=1e-10):
        raise ArithmeticError("unexpected stop force")
    if not math.isclose(closed.nodes[-1].displacement_m, gap, rel_tol=1e-10):
        raise ArithmeticError("incorrect closure displacement")
    if unloaded.stop_statuses != ("open",) or unloaded.stored_energy_j != 0:
        raise ArithmeticError("incomplete unloading")
    drift = max(abs(step.kinetic_energy_j + step.elastic_energy_j - held.stored_energy_j)
                for step in release)
    if drift > 1e-10 * held.stored_energy_j:
        raise ArithmeticError("energy mismatch between static and dynamic branches")
    if output is not None:
        import runpy
        from pathlib import Path

        helper = Path(__file__).resolve().with_name("contact_bar.py")
        write_vtu = runpy.run_path(str(helper))["write_vtu"]
        write_vtu(output, closed)
    return force, closed.contact_forces_n[0], held.stored_energy_j, drift


if __name__ == "__main__":
    force, stop, energy, drift = compare(output=sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Preload {force:.6f} N, initial energy {energy:.9f} J")
    print(f"Static branch at twice the preload, stop force {stop:.6f} N")
    print(f"Free vibration without a stop, maximum energy difference {drift:.3e} J")
