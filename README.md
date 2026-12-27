<img src="assets/icon.svg" width="64" height="64" alt="">

# Catory

Catory is a finite element solver under development in Blood. Its first problem is a uniform elastic bar under axial load. The analytical tip displacement is FL/(EA), where F is the applied force, L the length, E Young’s modulus and A the cross-sectional area.

## Development status

The first solver is undergoing numerical review. This repository will publish reviewed milestones with tests and reproducible benchmarks. There is no validated release yet.

## Multicore performance

The serial solver provides a reference for correctness and timing. For parallel workloads, we will report wall time, peak memory, speedup and numerical error across thread counts on the same hardware. Assembly and solution times will be measured separately.

The roadmap includes sparse systems, 2D and 3D mechanics, heat transfer and a Python interface. One million degrees of freedom is a benchmark target.
