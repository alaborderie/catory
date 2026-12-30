# Transient thermal PCG protocol

Frozen before the historical campaign (which required internal P6 GO before
execution and excluded GPU, P4, W2, W3, 10M and Cast3M). External readers can
replay in their own Git clone or from a source archive without `.git` (in that
case `git_head` is recorded as `"no-git"` and provenance rests on
`source_sha256` and `binary_sha256`). Hold an exclusive `/tmp/catory-heavy.lock`
throughout each campaign. Use `--no-lock` only under an already held external
lock. Run one case at a time, with no concurrent jobs. Stop on failure,
diagnose and document the cause before changing anything. Never repeat an
identical failed run.

## Witness

Use a homogeneous cube [0,L]^3 with L = 1.0 m, k = 1.0 W/(m K),
cv = 1.0 J/(m^3 K), alpha = k/cv = 1.0 m^2/s. Divide n^3 cells into
six Kuhn T4s each around the low-to-high diagonal, giving (n+1)^3 nodes
and 6 n^3 elements. Prescribe T_ref = 300.0 K on all six faces, including
at initialization. No source, convection or Neumann load. For A = 100.0 K use

    S = sin(pi*x/L) sin(pi*y/L) sin(pi*z/L)
    T(0) = T_ref + A S
    T_exact(t) = T_ref + A exp(-3 pi^2 alpha t / L^2) S
    T_BE(step) = T_ref + A (1 + 3 pi^2 alpha dt / L^2)^(-step) S

These are exact_temperature and semidiscrete_be_temperature respectively.
For --modes multi, superpose the rises from (1,1,1,100 K), (1,2,1,40 K)
and (2,1,3,25 K). Multiply each sine argument by its corresponding
index and replace 3 in each decay rate with the sum of squared indices.
This asymmetric profile reduces the risk of underestimating iterations
with a nearly pure eigenvector. Use --modes single for convergence.

Use consistent capacity and Backward Euler with dt = 0.005 s for 8 steps
to t_end = 0.04 s. Check every step against independently assembled fluxes,
nodal reactions, storage and free residual relative to ||-K T_previous|| on
free nodes (floor 1e-30). Use 1e-8 for relative residual, scaled energy,
reaction and flux checks and 1e-11 times max(1, |T_ref|) for fixed temperatures.
Report nodal maximum and RMS errors in K and relative L2 against the exact
temperature rise. These measure discretization separately from MT agreement.

## Stage 1

Run profile_seq.py on a clean frozen commit (sources and binary SHA-256 checked
before and after the run, refusing to overwrite an existing `--out` path and
saving incremental `status="partial"` checkpoints after each completed size)
with default --modes multi and sizes 8, 12, 16, 24, 32 (729 to 35,937
nodes and 3,072 to 196,608 T4s), --repeat 3, one thread. Record raw
tasks=1, parse_ns, references_ns, assembly_ns, solve_ns, pcg_ns, post_ns,
write_ns, total_ns (requiring parse+references+assembly+solve+write == total
and pcg+post <= solve), wall time, peak RSS, iterations, true residual, energy
closure, errors and `pcg_ns` shares. Note that `pcg_ns` wraps all of
`fem.solve_with` (including scaling, restarts, or `--direct` when selected), so
it is an upper bound on parallelizable CG kernel time rather than pure parallel
work. Retain median, minimum and maximum, host, CPU, git revision,
source and binary hashes and deterministic stdout hashes. Verify the first
history of each case and require byte-identical repeats.

Use a separate output for --modes single --sizes 8 12 16 --convergence.
Estimate spatial orders from successive log RMS error ratios divided by log
mesh refinement ratios against T_BE at fixed dt (expected order two).
The exponential reference includes time error that can cancel spatial error.
At the center T_BE exceeds T_exact by about 2.54 K at step 8.
Reuse n = 12 at 8 steps and add 4 and 16 steps at dt = 0.01 and 0.0025 s
respectively, three repeats each. Estimate temporal order from log2 of the
ratio of successive RMS field differences at 0.04 s on the same mesh
(expected order one). Keep the continuous error for all cases.

Quantitative decision gate (fixed before measurement): proceed to Stage 2
(wiring `fem.plan()` and `fem.solve_planned()` in `thermal/`) if and only if at
n = 32 (`--modes multi`, 1 thread), median `pcg_ns / solve_ns >= 0.30` AND
median `pcg_ns / total_ns >= 0.15` AND median `solve_ns >= 0.20 s`. Document
both shares and the decision before implementing thermal PCG parallelism.
Otherwise stop.

## Stage 2, conditional

Limit the campaign to n = 24 with CATORY_PARALLEL_MIN=0 to exercise MT,
and n = 36 (50,653 nodes, 279,936 T4s) above the default threshold of
50,000. fem.solve_planned checks plan.tasks(used.len()) on the component
sub-CSR, including boundary nodes coupled to free nodes. At n = 36 there
are 42,875 free DOFs. Kuhn path vertices are coordinatewise ordered.
A node with both a zero and a maximum index cannot share a T4 with any
interior node. This excludes six open edges of 35 nodes and six corners.
The predicted used.len() is 50,653 - 216 = 50,437, above the default
CATORY_PARALLEL_MIN=50000, with ceil(50437/4096) = 13 blocks. The profiler
reports connectivity-based counts for this consistent-capacity witness.
Use CATORY_THREADS = 1, 2, 4, 8 plus the available core count if
distinct, --repeat 3 per setting. Record effective tasks, RSS, assembly,
solve and total times with median/min/max. Compute speedups from same-size
one-thread medians only after full physical verification and comparison
of all steps, nodes, element fluxes, reactions and energy fields. Require
max abs(T_MT - T_seq) <= 1e-10 K across the complete history.
