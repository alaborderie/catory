# Stage 4 recovery result for `(24, 32)`

The missing Stage 4 point `(n = 24, steps = 32, dt = 0.00125 s, t_end = 0.04 s,
modes = "multi")` completed and verified with the pinned binary
(`fd2b41d9518b5b9a99edb0e9a6e6d977b2eeb6dcb9d944e5988931174544afe1`,
built from the clean source tree recorded by its source digest in
`RESULT_24_32.json`). All 32 steps
passed: true relative residual `<= 4.9942e-11`, energy error `<= 1.6851e-12`,
flux error `<= 1.6784e-12`, reaction error `<= 1.3800e-14`,
`identity_max_abs_K = 0.0 K`, and `|cos_direct - cos_law| <= 4.45e-16`, all
within the unchanged acceptance thresholds (`1e-8`, `1e-12`, `1e-11`).
The unpublished historical Stage 4 coupled archive
(`sha256 3b69646a...`) remains byte-identical and `status = "partial"`
(20/21 points); this supplement adds the 21st point without editing it.

The `n = 24` temporal slice is now complete on `steps = 8, 32` (dt refinement
factor 4):

| steps | dt (s) | `tot.rel_l2` | `space.rel_l2` | `time.rel_l2` | `cos(space,time)` |
|---:|---:|---:|---:|---:|---:|
| 8 (Stage 1 archive) | 0.005 | 8.4002 % | 0.9031 % | 9.2811 % | -0.97771 |
| 32 (this recovery) | 0.00125 | 1.5047 % | 0.9244 % | 2.3993 % | -0.97995 |

Orders from `(24, 8)` to `(24, 32)`: temporal relative error
**0.9758** (within the registered `0.85–1.15` band), total relative error
**1.2405**, spatial relative error **-0.0168** (the spatial FE error is
nearly independent of `dt` at fixed mesh). Cancellation remains detected at
both endpoints (`cos < -0.25`, ratio `< 0.98`).

Multi-thread diagnostic on the same point and model with
`CATORY_PARALLEL_MIN=0`: `CATORY_THREADS=1`, `2` and `4` produced
byte-identical stdout (`sha256 4a5e4fe3...`) and maximum absolute temperature
differences `0.0 K` between 1 vs 2 and 1 vs 4 threads (requirement
`<= 1e-10 K`).

The compact machine-readable record is `RESULT_24_32.json`; verify it with
`python3 -I -B check_result_24_32.py RESULT_24_32.json`.


## What the public tree can recompute, and what it must trust

Public files alone can validate the compact record with
`python3 -I -B check_result_24_32.py RESULT_24_32.json` (schema, unchanged
thresholds, all 32 steps, endpoint/order consistency, thread invariance) and
can recompute the endpoint orders from the published `tot`, `space`, `time`
relative L2 values. A public reader can rebuild the thermal binary from the
public `thermal/src/` tree and `witness.py`, rerun the point, compare stdout
byte-for-byte with `sha256 4a5e4fe3...`, and independently check residuals,
energy, flux, reaction and discretization errors with `witness.py`.

The public reader must trust the unpublished provenance records: the
`(24, 8)` endpoint metrics from the Stage 1 multi-mode archive
(`sha256 cd568b90...`), the 20/21 historical status from the partial Stage 4
archive (`sha256 3b69646a...`), the raw supplement checkpoint/manifest
(`sha256 4412aca8...` / `fd6976f8...`), the space/time decomposition and
cosine values (whose reference code is not in the public tree), and the
source/tree digests covering unpublished harness files. The checker validates
internal consistency and pinned hashes, not those unpublished files.

To rerun the point from a public-only extraction (after `make -C thermal thermal`
with Blood and Clang available):

```python
import hashlib, os, subprocess, tempfile
from pathlib import Path
import importlib.util

root = Path.cwd()
spec = importlib.util.spec_from_file_location(
    "witness", root / "thermal/validation/transient_pcg/witness.py")
witness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(witness)
model, meta = witness.generate_cube_model(
    24, 0.04 / 32, 32, modes=witness.MODES["multi"])
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "cube.txt").write_text(model, encoding="utf-8")
    env = {"PATH": os.defpath, "LC_ALL": "C",
           "CATORY_THREADS": "1", "BLOOD_THREADS": "1"}
    with (tmp / "stdout.txt").open("wb") as stream:
        subprocess.run([str(root / "thermal/build/thermal"),
                        str(tmp / "cube.txt")], cwd=tmp, env=env,
                       stdout=stream, check=True)
    raw = (tmp / "stdout.txt").read_bytes()
print("stdout_sha256", hashlib.sha256(raw).hexdigest())
parsed = witness.parse_transient_output(
    raw.decode("utf-8"), len(meta["nodes"]), len(meta["elements"]), 32, 0.04 / 32)
checks = witness.verify_transient_result(parsed, meta)
print("max_checks", {k: checks[k] for k in (
    "true_residual_rel", "max_energy_err", "max_flux_err", "max_reaction_err")})
print("final_max_abs_err_K", checks["final_max_discretization_err_K"])
```
