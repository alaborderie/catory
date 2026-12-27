#!/bin/sh
# Steel bar, L = 2 m, A = 1e-4 m2, E = 210 GPa, F = 1 kN in tension, 4 elements.
# Analytic: u(x) = F x / (E A), so u(L) = 2/21000 m and the support reaction is -1000 N.
cd "$(dirname "$0")/.." && make -s bar >/dev/null && ./build/bar 2 1e-4 210e9 1000 4
