"""One elastic preload, followed by two independent engineering scenarios."""

import math
import sys

import catory


def expected_release(preload_m=4.7e-4):
    """Exact two-mode discrete Newmark (average acceleration) release trajectory.

    Returns 101 tuples (time_s, u1_m, u2_m, v1_m_s, v2_m_s, a1_m_s2, a2_m_s2)
    for the two-section bar released from static preload at dt = 2e-5 s.
    """
    a, b = 210e9 * 1.2e-4 / .8, 70e9 * 2.5e-4 / 1.1
    m, n = 7800. * 1.2e-4 * .8, 2700. * 2.5e-4 * 1.1
    A, B, D = (m + n) / 3., n / 6., n / 3.
    c2 = A * D - B * B
    c1 = (a + b) * D + b * A + 2. * b * B
    high = (c1 + math.sqrt(c1 * c1 - 4. * c2 * a * b)) / (2. * c2)
    low = a * b / (high * c2)
    r, s = ((a + b - w * A) / (b + w * B) for w in (low, high))
    x = preload_m * b / (a + b)
    y = (preload_m - s * x) / (r - s)
    w, z = math.sqrt(low), math.sqrt(high)
    theta, phi = 2. * math.atan(w * 1e-5), 2. * math.atan(z * 1e-5)
    for i in range(101):
        p, q = y * math.cos(i * theta), (x - y) * math.cos(i * phi)
        v, t = -w * y * math.sin(i * theta), -z * (x - y) * math.sin(i * phi)
        yield (
            i * 2e-5,
            p + q, r * p + s * q,
            v + t, r * v + s * t,
            -low * p - high * q, -r * low * p - s * high * q,
        )


def check_release(release, preload_m=4.7e-4):
    """Verify all 101 release steps against the two discrete Newmark modes.

    Absolute tolerances (1e-14 s, 1e-12 m, 1e-8 m/s, 1e-4 m/s^2 at default
    preload_m = 4.7e-4 m) match ~2e-9 relative precision on displacement,
    velocity and acceleration (~5e-12 on time). Python 3.9 compatible.
    """
    steps = list(release)
    refs = list(expected_release(preload_m))
    if len(steps) != len(refs):
        raise ArithmeticError(
            f"expected {len(refs)} dynamic release steps, got {len(steps)}"
        )
    scale = max(1.0, abs(preload_m) / 4.7e-4)
    u_tol, v_tol, a_tol = 1e-12 * scale, 1e-8 * scale, 1e-4 * scale
    tols = (1e-14, u_tol, u_tol, v_tol, v_tol, a_tol, a_tol)
    for i, (step, ref) in enumerate(zip(steps, refs)):
        u = step.node_displacements_m
        v = step.node_velocities_m_s
        acc = step.node_accelerations_m_s2
        if len(u) != 3 or len(v) != 3 or len(acc) != 3:
            raise ArithmeticError(f"release step {i}: expected 3 nodal values")
        for label, got, tol in (("u0", u[0], u_tol), ("v0", v[0], v_tol), ("a0", acc[0], a_tol)):
            if not math.isclose(got, 0.0, rel_tol=0.0, abs_tol=tol):
                raise ArithmeticError(f"release step {i} fixed node {label}: {got} vs 0.0")
        actual = (step.time_s, u[1], u[2], v[1], v[2], acc[1], acc[2])
        for j, (val, target, tol) in enumerate(zip(actual, ref, tols)):
            if not math.isclose(val, target, rel_tol=0.0, abs_tol=tol):
                raise ArithmeticError(f"release step {i}, column {j}: {val} vs {target}")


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
    check_release(release, preload_m)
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
