"""Extract individual half-notched three-point bending records to SI JSON.

Source: Grégoire, Rojas-Solano and Pijaudier-Cabot, doi:10.1002/nag.2180.
Archive and README sections 3–5: https://doi.org/10.5281/zenodo.24785838
Use the original zenodo.24785838.zip. No sign, tare or self-weight
correction is applied. Machine travel is not beam deflection.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

SHA256 = "842e7d8ef03f4ef414460741177a190ee22dfc5f58fd683f4bb2d763b516f859"
# Role, nominal length, measured depth, span, thickness, notch depth (mm),
# acquisition count. The moulded notch width is nominal.
SPECIMENS = {
    "Ep134": ("calibration", 350, 101.0, 250, 50.2, 50.7, 17837),
    "Ep235": ("same_size_check", 350, 101.0, 250, 50.1, 50.7, 13067),
    "Ep121": ("size_transfer_check", 700, 201.1, 500, 53.1, 99.6, 21083),
}


def extract(path, specimen):
    role, length, height, span, width, depth, count = SPECIMENS[specimen]
    with Path(path).open("rb") as stream:
        raw = stream.read(10_000_001)
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("unexpected Zenodo archive SHA-256")
    member = f"zenodo.24785838/Figures-B1-B2-B3/Half-notched_{specimen}.txt"
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        lines = archive.read(member).decode("ascii").splitlines()
    rows = []
    for line in lines[1:]:
        force, travel, opening, time = map(float, line.split())
        row = [force * 1000, travel / 1000, opening / 1000, time]
        if not all(map(math.isfinite, row)) or (rows and time <= rows[-1][-1]):
            raise ValueError(f"invalid acquisition at line {len(rows) + 2}")
        rows.append(row)
    if len(rows) != count:
        raise ValueError("unexpected acquisition count")
    return {
        "source": "https://doi.org/10.5281/zenodo.24785838",
        "archive_sha256": SHA256, "member": member, "specimen": specimen,
        "role": role, "self_weight_corrected": False,
        "geometry_m": {"length": length / 1000, "height": height / 1000,
                       "span": span / 1000, "thickness": width / 1000,
                       "notch_width": 0.002, "notch_depth": depth / 1000},
        "nominal_dimensions": ["length", "notch_width"],
        "columns": ["force_N", "machine_travel_m", "cmod_m", "time_s"],
        "samples": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("specimen", choices=SPECIMENS)
    args = parser.parse_args()
    print(json.dumps(extract(args.archive, args.specimen), allow_nan=False))
