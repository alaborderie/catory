"""Closed-form fundamental longitudinal mode of a uniform fixed-free bar.

SI units. Free vibration from rest, with a sinusoidal initial displacement.
The consistent linear element and average-acceleration phase formulas are
analytical predictions, independent of any time integration or matrix solve.
"""
from math import atan, cos, pi, sin, sqrt

LENGTH = 2.0
AREA = 1e-4
YOUNG = 200e9
DENSITY = 8000.0
AMPLITUDE = 1e-4
SPEED = sqrt(YOUNG / DENSITY)
OMEGA = pi * SPEED / (2 * LENGTH)
PERIOD = 2 * pi / OMEGA


def mode(n):
    """Nodal amplitudes, angular frequency and initial strain energy."""
    if type(n) is not int or n < 1:
        raise ValueError("positive element count required")
    h = LENGTH / n
    theta = pi / (2 * n)
    shape = tuple(AMPLITUDE * sin(i * theta) for i in range(n + 1))
    # K phi = omega_h^2 M phi. The last row has half the interior weight.
    omega_h = SPEED / h * 2 * sin(theta / 2) * sqrt(3 / (2 + cos(theta)))
    modal_mass = DENSITY * AREA * LENGTH * (2 + cos(theta)) / 6
    energy = 0.5 * modal_mass * (omega_h * AMPLITUDE) ** 2
    return shape, omega_h, energy


def predicted_state(n, dt, step):
    """Exact discrete phase at integer step, with physical velocity and acceleration."""
    shape, omega_h, energy = mode(n)
    phase = step * 2 * atan(omega_h * dt / 2)
    u = tuple(x * cos(phase) for x in shape)
    v = tuple(-omega_h * x * sin(phase) for x in shape)
    a = tuple(-omega_h ** 2 * x for x in u)
    h = LENGTH / n
    reaction = DENSITY * AREA * h * a[1] / 6 - YOUNG * AREA * u[1] / h
    return u, v, a, reaction, energy
