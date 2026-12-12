"""Shared pieces of the study scripts: cached reference posteriors, a process pool, figure style."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import REPO  # noqa: E402

from short_arc_posterior.admissible import CLASSES  # noqa: E402
from short_arc_posterior.constants import ARCSEC  # noqa: E402
from short_arc_posterior.reference import REFERENCE_VERSION, build_reference  # noqa: E402
from short_arc_posterior.scenarios import single_tracklet  # noqa: E402

RESULTS = REPO / "results"
CACHE = RESULTS / "cache"
FIGURES = RESULTS / "figures"

#: Tracklet lengths (s) per orbit class. LEO objects cross the sky in minutes, so their arcs are shorter.
DURATIONS = {"leo": [10.0, 20.0, 40.0, 80.0, 160.0],
             "gto": [30.0, 60.0, 120.0, 300.0, 600.0],
             "geo": [30.0, 60.0, 120.0, 300.0, 600.0]}
CLASS_LABEL = {"leo": "LEO", "gto": "GTO", "geo": "GEO"}

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
MARKERS = ["o", "s", "^", "D", "v"]
SEQ_BLUE = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def single_threaded():
    """Keep each worker process on one core."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"


def pool_map(fn, tasks, workers=None, label=""):
    """fn(*task) for every task in a process pool, results in task order. Exceptions propagate."""
    single_threaded()
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, *t): i for i, t in enumerate(tasks)}
        for k, fut in enumerate(as_completed(futs), 1):
            out[futs[fut]] = fut.result()
            if k % 20 == 0 or k == len(tasks):
                print(f"  {label} {k}/{len(tasks)}", flush=True)
    return out


def problem(name, duration, n=10, sigma_arcsec=1.0, seed=7, region_name=None):
    """Single-tracklet problem; region_name is a key of CLASSES (default: the truth's class)."""
    region = CLASSES[region_name or name]
    return single_tracklet(name, duration, n=n, sigma=sigma_arcsec * ARCSEC, seed=seed, region=region)


def reference_path(name, duration, n=10, sigma_arcsec=1.0, seed=7, region_name=None, version=None):
    key = json.dumps([name, duration, n, sigma_arcsec, seed, region_name or name, version or REFERENCE_VERSION])
    return CACHE / "references" / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".pkl")


def reference(name, duration, n=10, sigma_arcsec=1.0, seed=7, region_name=None):
    """Reference posterior for a problem, cached under results/cache/references/.

    The cache key includes `reference.REFERENCE_VERSION`, so a change to the construction that
    bumps it rebuilds the cache.
    """
    path = reference_path(name, duration, n, sigma_arcsec, seed, region_name)
    if path.exists():
        return pickle.loads(path.read_bytes())
    lik, truth, att4, region, box = problem(name, duration, n, sigma_arcsec, seed, region_name)
    ref = build_reference(lik, region, att4, box)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(ref))
    tmp.replace(path)
    return ref


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_section(study, text):
    """results/<study>/summary.md, collected into results/summary.md by make_summary.py."""
    out = RESULTS / study
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(text)


def fmt(x, digits=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}g}"
