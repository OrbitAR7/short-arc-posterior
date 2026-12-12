#!/usr/bin/env python3
"""Regenerate every result table and figure.

    python scripts/run_all.py

Runs each study script in order and stops at the first one that fails. All
observations are simulated, so no data download is needed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Study scripts, in the order they run. Each writes its own files under results/.
STEPS: list[list[str]] = [
    ["calibrate_samplers.py"],
    ["range_information.py"],
    ["posterior_gallery.py"],
    ["gaussianity_by_coordinates.py"],
    ["two_tracklets.py"],
    ["coverage.py"],
    ["sampler_efficiency.py"],
    ["make_summary.py"],
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.parse_args(argv)
    t_all = time.perf_counter()
    for step in STEPS:
        t0 = time.perf_counter()
        print(f"== {' '.join(step)}", flush=True)
        done = subprocess.run([sys.executable, str(REPO / "scripts" / step[0]), *step[1:]], cwd=REPO,
                              stdout=subprocess.DEVNULL)
        if done.returncode != 0:
            print(f"   failed with status {done.returncode}", file=sys.stderr)
            return done.returncode
        print(f"   {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"{len(STEPS)} steps done in {(time.perf_counter() - t_all) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
