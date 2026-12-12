#!/usr/bin/env python3
"""Coverage of the least-squares Laplace and admissible-region mixture approximations.

    python scripts/coverage.py [--replicates 100]

Hypothesis tested: the Laplace approximation from batch least squares
undercovers below a threshold arc length: its nominal 95% region contains the
truth less than 95% of the time.

For each class and tracklet length (10 angles at 1 arcsec, class prior), and
each of 100 noise realizations for the class's fixed truth orbit:
- the least-squares fit (Levenberg–Marquardt from the best point of a profile
  sweep) and its Laplace approximation in attributable, Cartesian and
  equinoctial coordinates. The nominal 95% region is the ellipsoid with squared
  Mahalanobis distance below the 95% point of χ² with 6 degrees of freedom. A fit
  that does not converge, or an approximation that does not exist (an unbound fit
  has no equinoctial elements), counts as not covering, and is reported apart.
- the admissible-region mixture. Its 95% region is the highest-density region:
  the truth is inside if fewer than 95% of 2000 mixture draws have a higher
  density than it.

Coverage here is frequentist (fixed truth, repeated data). An exact posterior
does not promise 95% coverage for a fixed truth; it promises it on average over
the prior, which the calibration study checks for the samplers.

Writes results/coverage/{replicates.csv,summary.md} and
results/figures/coverage.{png,pdf}.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _study as S  # noqa: E402
from _provenance import Clock, header  # noqa: E402

from short_arc_posterior import approximations as A  # noqa: E402

OUT = S.RESULTS / "coverage"
LEVEL = 0.95
CHI2_6 = stats.chi2(6).ppf(LEVEL)
N_HPD = 2000


def one(name, duration, rep):
    lik, truth, att4, region, box = S.problem(name, duration, seed=10_000 + rep)
    rng = np.random.default_rng([rep, int(duration), len(name)])
    row = {"class": name, "length_s": duration, "replicate": rep}
    x0 = None
    try:
        x0 = A.initial_guess(lik, region, att4, n_grid=200)
        fit = A.fit_least_squares(lik, x0)
        row["ls_converged"] = fit.converged
        row["ls_inside"] = bool(region.contains(fit.x, lik.ref_pos, lik.ref_vel))
    except ValueError:
        fit = None
        row["ls_converged"] = False
        row["ls_inside"] = False
    for c in A.COORDINATES:
        m2 = np.nan
        if fit is not None and fit.converged:
            try:
                m2 = float(A.Laplace.from_fit(fit, c, lik.ref_pos, lik.ref_vel).mahalanobis2(truth[None])[0])
            except (ValueError, np.linalg.LinAlgError):
                pass
        row[f"m2_{c}"] = m2
        row[f"covered_{c}"] = bool(np.isfinite(m2) and m2 <= CHI2_6)
    # The mixture's fixed attributable: the one fitted at the best point of the same profile sweep.
    gm = A.admissible_mixture(lik, region, att4 if x0 is None else x0[:4])
    draws = gm.sample_x(N_HPD, rng)
    frac_higher = float(np.mean(gm.log_density(draws) > gm.log_density(truth[None])[0]))
    row["mixture_frac_higher"] = frac_higher
    row["covered_mixture"] = frac_higher <= LEVEL
    return row


def figure(rows, n_rep):
    fig, axes = S.plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    series = [("covered_attributable", "Laplace, attributable"), ("covered_cartesian", "Laplace, Cartesian"),
              ("covered_equinoctial", "Laplace, equinoctial"), ("covered_mixture", "Admissible-region mixture")]
    se = np.sqrt(LEVEL * (1 - LEVEL) / n_rep)
    for ax, name in zip(axes, ("leo", "gto", "geo")):
        taus = S.DURATIONS[name]
        ax.axhspan(LEVEL - 2 * se, LEVEL + 2 * se, color=S.GRID, lw=0)
        ax.axhline(LEVEL, color=S.INK2, lw=0.8, ls="--")
        for k, (key, label) in enumerate(series):
            cov = [np.mean([r[key] for r in rows if r["class"] == name and r["length_s"] == t]) for t in taus]
            ax.plot(taus, cov, color=S.SERIES[k], marker=S.MARKERS[k], ms=5, lw=1.6, label=label)
        ax.set_xscale("log")
        ax.set_xticks(taus, [f"{t:g}" for t in taus])
        ax.xaxis.set_minor_locator(S.matplotlib.ticker.NullLocator())
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{S.CLASS_LABEL[name]}, 10 angles, 1″", fontsize=9, color=S.INK)
        ax.set_xlabel("Tracklet length τ (s)", fontsize=8, color=S.INK2)
        S.style(ax)
    axes[0].set_ylabel(f"Coverage of the nominal {LEVEL:.0%} region", fontsize=8, color=S.INK2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    fig.text(0.5, -0.11, f"{n_rep} noise realizations per point; shaded: {LEVEL:.0%} ± 2 binomial standard errors.",
             ha="center", fontsize=8, color=S.INK2)
    fig.tight_layout()
    S.save(fig, "coverage")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replicates", type=int, default=100)
    ap.add_argument("--figures-only", action="store_true", help="redraw the figure from replicates.csv")
    args = ap.parse_args(argv)
    if args.figures_only:
        with open(OUT / "replicates.csv") as f:
            rows = [{k: (v == "True" if v in ("True", "False") else v) for k, v in r.items()} for r in csv.DictReader(f)]
        for r in rows:
            r["length_s"] = float(r["length_s"])
        figure(rows, len({r["replicate"] for r in rows}))
        return 0
    clock = Clock()
    tasks = [(name, t, k) for name in ("leo", "gto", "geo") for t in S.DURATIONS[name] for k in range(args.replicates)]
    rows = S.pool_map(one, tasks, label="replicates")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "replicates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    figure(rows, args.replicates)
    se = np.sqrt(LEVEL * (1 - LEVEL) / args.replicates)
    lines = ["## Coverage of the Laplace and mixture approximations", "", header("coverage.py", clock),
             f"Share of {args.replicates} noise realizations (fixed truth, 10 angles at 1″, class prior) in which the "
             f"nominal {LEVEL:.0%} region contains the truth (binomial standard error at {LEVEL:.0%}: {se:.3f}). "
             "Least-squares columns count fits that did not converge or have no Gaussian in that set as misses; "
             "the last columns give those counts.", "",
             "| Class | τ (s) | Laplace, attributable | Laplace, Cartesian | Laplace, equinoctial | Mixture | "
             "LS not converged | LS fit outside region | No equinoctial Gaussian |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("leo", "gto", "geo"):
        for t in S.DURATIONS[name]:
            sel = [r for r in rows if r["class"] == name and r["length_s"] == t]
            cov = [np.mean([r[f"covered_{c}"] for r in sel]) for c in A.COORDINATES]
            mix = np.mean([r["covered_mixture"] for r in sel])
            nc = sum(not r["ls_converged"] for r in sel)
            out = sum(r["ls_converged"] and not r["ls_inside"] for r in sel)
            noeq = sum(r["ls_converged"] and not np.isfinite(r["m2_equinoctial"]) for r in sel)
            lines.append(f"| {S.CLASS_LABEL[name]} | {t:g} | " + " | ".join(f"{v:.3f}" for v in cov)
                         + f" | {mix:.3f} | {nc} | {out} | {noeq} |")
    lines += ["", "![Coverage](figures/coverage.png)", ""]
    S.write_section("coverage", "\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
