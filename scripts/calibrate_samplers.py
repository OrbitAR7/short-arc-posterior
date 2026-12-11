#!/usr/bin/env python3
"""Simulation-based calibration of the three samplers, per orbit class.

    python scripts/calibrate_samplers.py [--replicates 500] [--workers 11]

For each class (LEO 20 s, GTO 120 s and GEO 120 s tracklets of 10 angles at
1 arcsec) and each sampler, draws states from the class prior, simulates a
tracklet from each, samples the posterior and records the rank of the truth
among 99 evenly spaced draws (Talts et al. 2018). The ranks of each
coordinate are tested for uniformity by a χ² test on 10 bins.

The prior is the class region with |declination| <= 60 deg and geocentric
elevation >= 15 deg, which makes it proper (docs/models.md §6). Per-replicate
results are cached under results/cache/calibration/, so an interrupted run
resumes. Writes results/calibration/ranks.csv and results/calibration/summary.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _provenance import Clock, header  # noqa: E402

from short_arc_posterior.admissible import CLASSES  # noqa: E402
from short_arc_posterior.calibration import rank_chi2, run_replicate, sample_prior  # noqa: E402
from short_arc_posterior.constants import ARCSEC, DEG  # noqa: E402
from short_arc_posterior.posterior import PARAMS, SamplerSettings  # noqa: E402
from short_arc_posterior.site import GENERIC_SITE  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "calibration"
CACHE = REPO / "results" / "cache" / "calibration"

SEED = 20261211
DURATION = {"leo": 20.0, "gto": 120.0, "geo": 120.0}
N_OBS = 10
SIGMA = ARCSEC
DEC_MAX = 60.0 * DEG
EL_MIN = 15.0 * DEG
N_KEEP = 99            # draws ranked per replicate; ranks take N_KEEP + 1 values
N_BINS = 10
ALPHA = 0.01           # test level per class and sampler, Bonferroni-split over the six coordinates
SETTINGS = {
    "dram": SamplerSettings(warmup=4000, draws=12000),
    "stretch": SamplerSettings(warmup=1000, draws=3000),
    "tempering": SamplerSettings(warmup=2000, draws=6000),
}


def region_for(cls):
    return replace(CLASSES[cls], dec_max=DEC_MAX, el_min=EL_MIN)


def prior_draws(cls, n):
    rs, vs = GENERIC_SITE.state(0.0)
    rng = np.random.default_rng([SEED, list(DURATION).index(cls)])
    return sample_prior(region_for(cls), rs, vs, n, rng)


def one(cls, sampler, i, x_true):
    path = CACHE / f"{cls}_{sampler}_{i:04d}.json"
    if path.exists():
        return json.loads(path.read_text())
    rng = np.random.default_rng([SEED, list(DURATION).index(cls), list(SETTINGS).index(sampler), i])
    try:
        out = run_replicate(x_true, region_for(cls), DURATION[cls], N_OBS, SIGMA, sampler,
                            SETTINGS[sampler], rng, n_keep=N_KEEP)
        rec = {"ranks": out["ranks"].tolist(), "rhat_max": out["rhat_max"], "ess_min": out["ess_min"],
               "n_evals": out["n_evals"], "seconds": out["seconds"], "error": ""}
    except Exception as exc:  # noqa: BLE001 - every failure is recorded and reported, not dropped
        rec = {"ranks": None, "rhat_max": None, "ess_min": None, "n_evals": None, "seconds": None,
               "error": f"{type(exc).__name__}: {exc}"}
    rec.update({"cls": cls, "sampler": sampler, "replicate": i})
    path.write_text(json.dumps(rec))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replicates", type=int, default=500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--classes", nargs="+", default=list(DURATION))
    ap.add_argument("--samplers", nargs="+", default=list(SETTINGS))
    args = ap.parse_args(argv)
    clock = Clock()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for cls in args.classes:
            xs = prior_draws(cls, args.replicates)
            for sampler in args.samplers:
                for i, x in enumerate(xs):
                    futures.append(pool.submit(one, cls, sampler, i, x))
        for k, fut in enumerate(as_completed(futures), 1):
            records.append(fut.result())
            if k % 50 == 0 or k == len(futures):
                print(f"{k}/{len(futures)} replicates, {clock.elapsed():.0f} s", flush=True)

    records.sort(key=lambda r: (r["cls"], r["sampler"], r["replicate"]))
    with open(OUT / "ranks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "sampler", "replicate", *[f"rank_{p}" for p in PARAMS],
                    "rhat_max", "ess_min", "n_evals", "seconds", "error"])
        for r in records:
            ranks = r["ranks"] or [""] * 6
            w.writerow([r["cls"], r["sampler"], r["replicate"], *ranks, r["rhat_max"], r["ess_min"],
                        r["n_evals"], r["seconds"], r["error"]])

    lines = ["# Simulation-based calibration of the samplers", "", header("calibrate_samplers.py", clock, SEED),
             f"Ranks of the truth among {N_KEEP} evenly spaced draws, pooled into {N_BINS} bins; "
             f"χ² p-values per coordinate. A sampler passes for a class when every p-value exceeds "
             f"{ALPHA}/6 (Bonferroni over the six coordinates) and no replicate failed. Tracklets of "
             f"{N_OBS} angles at {SIGMA / ARCSEC:g} arcsec; prior: class region with |δ| ≤ 60°, "
             f"elevation ≥ 15°.", "",
             "| Class | Arc (s) | Sampler | Replicates | Failed | ESS < 99 | Max R-hat (median) | "
             + " | ".join(f"p({p})" for p in PARAMS) + " | Passes |",
             "|" + "---|" * (8 + len(PARAMS))]
    summary = {}
    for cls in args.classes:
        for sampler in args.samplers:
            rs = [r for r in records if r["cls"] == cls and r["sampler"] == sampler]
            ok = [r for r in rs if r["ranks"] is not None]
            failed = len(rs) - len(ok)
            if not ok:
                p = np.full(6, np.nan)
                low_ess, rhat_med = 0, np.nan
            else:
                _, _, p = rank_chi2(np.array([r["ranks"] for r in ok]), N_KEEP, N_BINS)
                low_ess = sum(r["ess_min"] < N_KEEP for r in ok)
                rhat_med = float(np.median([r["rhat_max"] for r in ok]))
            passes = failed == 0 and bool(np.all(p > ALPHA / 6))
            summary[f"{cls}/{sampler}"] = {"p": p.tolist(), "failed": failed, "passes": passes}
            lines.append(f"| {cls.upper()} | {DURATION[cls]:g} | {sampler} | {len(rs)} | {failed} | {low_ess} | "
                         f"{rhat_med:.3f} | " + " | ".join(f"{v:.3f}" for v in p)
                         + f" | {'yes' if passes else 'no'} |")
    errors = sorted({r["error"] for r in records if r["error"]})
    if errors:
        lines += ["", "Failures:", ""] + [f"- {e}" for e in errors]
    lines += ["", "Sampler settings: " + "; ".join(f"{k}: {asdict(v)}" for k, v in SETTINGS.items()) + "."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print((OUT / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
