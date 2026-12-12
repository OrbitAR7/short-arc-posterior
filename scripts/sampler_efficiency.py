#!/usr/bin/env python3
"""Sampler efficiency on the study cases.

    python scripts/sampler_efficiency.py

For LEO 20 s, GTO 120 s and GEO 120 s tracklets (10 angles at 1 arcsec, class
prior) and each sampler (DRAM, the affine-invariant ensemble, tempering over
DRAM with four temperatures down to β = 0.1), five independent runs of
10,000 warmup and 20,000 kept iterations. Records the smallest bulk and tail
ESS over the six coordinates, the bulk ESS of range, the largest R-hat, the
likelihood evaluations (warmup included) and the wall time, and checks the
range and range-rate marginals against the reference posterior. All three
samplers passed simulation-based calibration on these classes
(results/calibration/), so their results can be reported.

Writes results/sampler_efficiency/{runs.csv,summary.md} and
results/figures/sampler_efficiency.{png,pdf}.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _study as S  # noqa: E402
from _provenance import Clock, header  # noqa: E402

from short_arc_posterior.diagnostics import summary  # noqa: E402
from short_arc_posterior.posterior import OrbitPosterior, SamplerSettings, marginal_agreement, sample_posterior  # noqa: E402

OUT = S.RESULTS / "sampler_efficiency"
CASES = [("leo", 20.0), ("gto", 120.0), ("geo", 120.0)]
SAMPLERS = {"dram": "DRAM", "stretch": "Ensemble", "tempering": "Tempering"}
SEEDS = range(5)
SETTINGS = SamplerSettings(warmup=10_000, draws=20_000)


def one(name, duration, sampler, seed):
    S.single_threaded()
    ref = S.reference(name, duration)
    lik, truth, att4, region, box = S.problem(name, duration)
    post = OrbitPosterior(lik, region)
    rng = np.random.default_rng([seed, int(duration), len(name), len(sampler)])
    t0 = time.perf_counter()
    ch = sample_posterior(post, att4, sampler, rng, SETTINGS, rho_range=box)
    wall = time.perf_counter() - t0
    s = summary(ch.samples)
    ag = marginal_agreement(ch.samples, ref)
    return {"class": name, "length_s": duration, "sampler": sampler, "seed": seed, "n_evals": ch.n_evals,
            "seconds": wall, "ess_bulk_min": float(s["ess_bulk"].min()), "ess_tail_min": float(s["ess_tail"].min()),
            "ess_bulk_rho": float(s["ess_bulk"][4]), "rhat_max": float(s["rhat"].max()),
            "max_abs_z_vs_reference": ag.max_abs_z}


def figure(rows):
    fig, ax = S.plt.subplots(figsize=(6.5, 3.4))
    width = 0.26
    x = np.arange(len(CASES))
    for k, (s, label) in enumerate(SAMPLERS.items()):
        vals = [[1000 * r["ess_bulk_min"] / r["n_evals"] for r in rows if (r["class"], r["length_s"]) == cs
                 and r["sampler"] == s] for cs in CASES]
        med = [np.median(v) for v in vals]
        ax.bar(x + (k - 1) * width, med, width=width - 0.03, color=S.SERIES[k], label=label)
        for i, v in enumerate(vals):
            ax.plot([x[i] + (k - 1) * width] * len(v), v, ls="none", marker="o", ms=3, mfc="white", mec=S.INK2, mew=0.8)
    ax.set_xticks(x, [f"{S.CLASS_LABEL[n]} {d:g} s" for n, d in CASES], fontsize=8)
    ax.set_ylabel("Smallest bulk ESS per 1000 likelihood evaluations", fontsize=8, color=S.INK2)
    ax.legend(fontsize=7, frameon=False)
    S.style(ax)
    fig.text(0.5, -0.02, "Bars: median of five runs; circles: each run. Evaluations include warmup.",
             ha="center", fontsize=8, color=S.INK2)
    fig.tight_layout()
    S.save(fig, "sampler_efficiency")


def main() -> int:
    clock = Clock()
    for cs in CASES:
        S.reference(*cs)   # build each reference once before the workers need it
    tasks = [(n, d, s, seed) for n, d in CASES for s in SAMPLERS for seed in SEEDS]
    rows = S.pool_map(one, tasks, label="runs")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    figure(rows)
    lines = ["## Sampler efficiency", "", header("sampler_efficiency.py", clock),
             "Medians (range over five runs in brackets) for 10,000 warmup + 20,000 kept iterations; 4 DRAM chains, "
             "32 ensemble walkers, 4 tempering replicas × 4 temperatures. ESS per 1000 likelihood evaluations counts "
             "warmup. Wall time on one core.", "",
             "| Case | Sampler | Min bulk ESS / 1000 evals | Min tail ESS / 1000 evals | Bulk ESS of ρ per s | "
             "Max R-hat | Max |z| vs reference |", "|---|---|---|---|---|---|---|"]
    for n, d in CASES:
        for s, label in SAMPLERS.items():
            sel = [r for r in rows if (r["class"], r["length_s"]) == (n, d) and r["sampler"] == s]

            def rng_(vals, digits=3):
                vals = np.array(vals)
                return f"{np.median(vals):.{digits}g} [{vals.min():.{digits}g}–{vals.max():.{digits}g}]"
            lines.append(f"| {S.CLASS_LABEL[n]} {d:g} s | {label} | "
                         f"{rng_([1000 * r['ess_bulk_min'] / r['n_evals'] for r in sel])} | "
                         f"{rng_([1000 * r['ess_tail_min'] / r['n_evals'] for r in sel])} | "
                         f"{rng_([r['ess_bulk_rho'] / r['seconds'] for r in sel])} | "
                         f"{max(r['rhat_max'] for r in sel):.3f} | {max(r['max_abs_z_vs_reference'] for r in sel):.2f} |")
    lines += ["", "![Sampler efficiency](figures/sampler_efficiency.png)", ""]
    S.write_section("sampler_efficiency", "\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
