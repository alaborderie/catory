"""Test-only allow-list entry for the harness tests of perf/phase5.

The harnesses refuse to measure sources that no listed campaign identifies,
and the current sources are not a measured campaign.  Their tests still have to
exercise the harness mechanics, so they add a throwaway entry for the current
sources to the in-process allow-list, or run a harness through a wrapper that
adds it.  No production code, option or environment variable reads this file.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench  # noqa: E402

NAME = "test-only"
COMMIT = "f" * 40  # names no commit: provenance stays hash-only


def listed_sources():
    return {entry["sources_sha256"] for entry in bench.SOLVER_VERSIONS.values()}


def current_campaign(plane_binary):
    """(name, entry) of the current sources: the listed one, else a fixture."""
    digest = bench.bending.sources_sha256()
    for name, entry in bench.SOLVER_VERSIONS.items():
        if entry["sources_sha256"] == digest:
            return name, entry
    binary = Path(plane_binary)
    return NAME, {
        "commit": COMMIT,
        "sources_sha256": digest,
        "binary_sha256": (
            bench.file_sha256(binary) if binary.is_file() else "0" * 64
        ),
    }


def patch_line(campaign):
    """Python source adding the entry to a `bench` imported by a child."""
    name, entry = campaign
    return f"bench.SOLVER_VERSIONS.setdefault({name!r}, {entry!r})\n"


def wrapped_command(script, campaign, arguments):
    """Command running the main() of a harness script with the entry added."""
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(script.parent)!r})\n"
        f"import {script.stem} as harness\n"
        "bench = getattr(harness, 'bench', harness)\n"
        + patch_line(campaign)
        + "sys.exit(harness.main(sys.argv[1:]))\n"
    )
    return [sys.executable, "-I", "-c", code, *arguments]


def make_unlisted(snapshot):
    """Keep a source copy off the allow-list, even if current sources get in."""
    if bench.bending.sources_sha256() in listed_sources():
        with open(Path(snapshot) / "workspace.blood", "a") as stream:
            stream.write("# unlisted\n")
