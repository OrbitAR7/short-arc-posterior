#!/usr/bin/env python3
"""How Gaussian the posterior is in each coordinate set, against tracklet length.

    python scripts/gaussianity_by_coordinates.py

Hypothesis tested: the posterior becomes Gaussian at a much shorter arc in
equinoctial elements, or in attributable-plus-range coordinates, than in
Cartesian coordinates.

Two Gaussians per coordinate set q (attributable, Cartesian, equinoctial), for
each class, tracklet length and noise realization (10 angles at 1 arcsec; the
general region and the class region; references shared with
range_information.py):
- the best Gaussian in q: mean and covariance of 50,000 posterior draws mapped
  to q. Its distance from the posterior measures how Gaussian the posterior is
  in q.
- the Laplace approximation of batch least squares in q, which ignores the
  prior. This is the usual practice, and adds the error of fitting without
  the prior.
Each is compared with the reference by KL(reference ‖ Gaussian) on a 60 × 60
grid in (ρ, ρ̇), minus the Monte Carlo floor of the estimator (the same
estimator applied to the reference's own draws). The threshold length is where
the median excess KL first falls below 0.05 nats.

The (ρ, ρ̇) marginal is a linear projection in attributable coordinates, so it
cannot see errors in the angles. The best Gaussian is therefore also scored by
the six-dimensional KL(posterior ‖ Gaussian), which does not depend on the
chart. It is estimated from a second, independent set of 50,000 posterior
draws (`approximations.kl_six_dimensional`). Also recorded: the share of those
draws inside the least-squares Gaussian's nominal 95% ellipsoid in each set.

Writes results/gaussianity_by_coordinates/{cases.csv,summary.md} and
results/figures/gaussianity_by_coordinates.{png,pdf}.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _study as S  # noqa: E402
from _provenance import Clock, header  # noqa: E402

from scipy import stats  # noqa: E402

from short_arc_posterior import approximations as A  # noqa: E402
from short_arc_posterior.reference import sample_states  # noqa: E402

OUT = S.RESULTS / "gaussianity_by_coordinates"
SEEDS = [7, 8, 9]
N_DRAWS = 400_000
N_STATES = 50_000
THRESHOLD = 0.05
CHI2_6_95 = stats.chi2(6).ppf(0.95)
COORD_LABEL = {"attributable": "Attributable", "cartesian": "Cartesian", "equinoctial": "Equinoctial"}


def one(name, duration, seed, kind):
    region_name = name if kind == "class" else "any"
    ref = S.reference(name, duration, 10, 1.0, seed, region_name)
    lik, truth, att4, region, _ = S.problem(name, duration, 10, 1.0, seed, region_name)
    rng = np.random.default_rng([seed, int(duration), len(name), len(kind)])
    floor = A.binned_kl(ref, ref.sample(N_DRAWS, rng)[0])
    x = sample_states(lik, ref, att4, N_STATES, rng)
    y = sample_states(lik, ref, att4, N_STATES, rng)   # independent draws for the six-dimensional KL
    row = {"class": name, "region": kind, "length_s": duration, "seed": seed, "floor": floor}
    for c in A.COORDINATES:
        try:
            g = A.Laplace.moment_matched(x, c, lik.ref_pos, lik.ref_vel)
            row[f"best_{c}"] = A.binned_kl(ref, g.sample_x(N_DRAWS, rng)[:, 4:]) - floor
            row[f"kl6_{c}"], row[f"kl6_se_{c}"], _ = A.kl_six_dimensional(lik, region, ref.log_z, y, g)
        except (ValueError, np.linalg.LinAlgError):
            row[f"best_{c}"] = row[f"kl6_{c}"] = row[f"kl6_se_{c}"] = np.nan
    fit = A.fit_least_squares(lik, A.initial_guess(lik, region, att4))
    row["ls_converged"] = fit.converged
    row["ls_admissible"] = bool(region.contains(fit.x, lik.ref_pos, lik.ref_vel))
    for c in A.COORDINATES:
        try:
            lap = A.Laplace.from_fit(fit, c, lik.ref_pos, lik.ref_vel)
            row[f"ls_{c}"] = A.binned_kl(ref, lap.sample_x(N_DRAWS, rng)[:, 4:]) - floor
            row[f"ls_share95_{c}"] = float(np.mean(lap.mahalanobis2(y) <= CHI2_6_95))
        except (ValueError, np.linalg.LinAlgError):
            # no such Gaussian: an unbound fit has no equinoctial elements
            row[f"ls_{c}"] = row[f"ls_share95_{c}"] = np.nan
    return row


def threshold(taus, kl):
    """First length at which the excess KL falls below THRESHOLD, interpolated in log τ."""
    kl = np.asarray(kl, float)
    for i, v in enumerate(kl):
        if np.isfinite(v) and v < THRESHOLD:
            if i == 0:
                return f"≤ {taus[0]:g} s"
            a, b = kl[i - 1], v
            if not np.isfinite(a):
                return f"≤ {taus[i]:g} s"
            f = (np.log(a) - np.log(THRESHOLD)) / (np.log(a) - np.log(max(b, 1e-6)))
            return f"{np.exp(np.log(taus[i - 1]) + f * (np.log(taus[i]) - np.log(taus[i - 1]))):.0f} s"
    return f"> {taus[-1]:g} s"


def medians(rows, name, kind, key):
    return [np.nanmedian([r[key] for r in rows if r["class"] == name and r["region"] == kind
                          and r["length_s"] == t] or [np.nan]) for t in S.DURATIONS[name]]


def figure(rows, kind):
    fig, axes = S.plt.subplots(2, 3, figsize=(10.5, 6.2), sharex="col")
    for col, name in enumerate(("leo", "gto", "geo")):
        taus = S.DURATIONS[name]
        for row_i, (prefix, title) in enumerate((("best", "best Gaussian in each set"),
                                                 ("ls", "least-squares Laplace in each set"))):
            ax = axes[row_i, col]
            for k, c in enumerate(A.COORDINATES):
                med = np.clip(medians(rows, name, kind, f"{prefix}_{c}"), 1e-3, None)
                ax.plot(taus, med, color=S.SERIES[k], marker=S.MARKERS[k], ms=5, lw=1.6, label=COORD_LABEL[c])
            ax.axhline(THRESHOLD, color=S.INK2, lw=0.8, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks(taus, [f"{t:g}" for t in taus])
            ax.xaxis.set_minor_locator(S.matplotlib.ticker.NullLocator())
            ax.set_title(f"{S.CLASS_LABEL[name]}: {title}", fontsize=9, color=S.INK)
            S.style(ax)
            if row_i == 1:
                ax.set_xlabel("Tracklet length τ (s)", fontsize=8, color=S.INK2)
        axes[0, 0].set_ylabel("Excess KL (nats)", fontsize=8, color=S.INK2)
        axes[1, 0].set_ylabel("Excess KL (nats)", fontsize=8, color=S.INK2)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="lower left")
    region = "general admissible region" if kind == "any" else "class region"
    fig.text(0.5, -0.03, f"Medians of three noise realizations, 10 angles at 1″, {region}. Dashed: {THRESHOLD} nats. "
             "Values below 10⁻³ (the Monte Carlo floor) are drawn at 10⁻³.\nThe attributable and Cartesian curves "
             "coincide to within the line width.", ha="center", fontsize=8, color=S.INK2)
    fig.tight_layout()
    S.save(fig, f"gaussianity_by_coordinates_{kind}")


def read_cases():
    rows = []
    with open(OUT / "cases.csv") as f:
        for r in csv.DictReader(f):
            row = {k: (float(v) if k not in ("class", "region", "ls_converged", "ls_admissible") else v)
                   for k, v in r.items()}
            row["ls_converged"] = r["ls_converged"] == "True"
            row["ls_admissible"] = r["ls_admissible"] == "True"
            rows.append(row)
    return rows


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--figures-only", action="store_true", help="redraw the figures from cases.csv")
    args = ap.parse_args(argv)
    if args.figures_only:
        rows = read_cases()
        for kind in ("any", "class"):
            figure(rows, kind)
        return 0
    clock = Clock()
    tasks = [(name, t, seed, kind) for name in ("leo", "gto", "geo") for kind in ("any", "class")
             for t in S.DURATIONS[name] for seed in SEEDS]
    rows = S.pool_map(one, tasks, label="cases")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for kind in ("any", "class"):
        figure(rows, kind)

    lines = ["## How Gaussian the posterior is in each coordinate set", "",
             header("gaussianity_by_coordinates.py", clock),
             f"Excess KL divergence (nats) from the reference to a Gaussian in each coordinate set, medians over "
             f"three noise realizations, 10 angles at 1″. Threshold length: where the median first falls below "
             f"{THRESHOLD}.", ""]
    for kind, label in (("any", "general admissible region"), ("class", "class region")):
        lines += [f"Threshold lengths, {label}:", "",
                  "| Class | Gaussian | Attributable | Cartesian | Equinoctial |", "|---|---|---|---|---|"]
        for name in ("leo", "gto", "geo"):
            for prefix, glabel in (("best", "best in the set"), ("ls", "least-squares Laplace")):
                cells = [threshold(S.DURATIONS[name], medians(rows, name, kind, f"{prefix}_{c}"))
                         for c in A.COORDINATES]
                lines.append(f"| {S.CLASS_LABEL[name]} | {glabel} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["Median excess KL of the best Gaussian, general region:", "",
              "| Class | τ (s) | Attributable | Cartesian | Equinoctial | LS converged inside region |",
              "|---|---|---|---|---|---|"]
    for name in ("leo", "gto", "geo"):
        for t in S.DURATIONS[name]:
            sel = [r for r in rows if r["class"] == name and r["region"] == "any" and r["length_s"] == t]
            vals = [S.fmt(np.nanmedian([r[f"best_{c}"] for r in sel]), 2) for c in A.COORDINATES]
            ok = sum(r["ls_converged"] and r["ls_admissible"] for r in sel)
            lines.append(f"| {S.CLASS_LABEL[name]} | {t:g} | " + " | ".join(vals) + f" | {ok}/{len(sel)} |")
    for kind, label in (("any", "general region"), ("class", "class region")):
        lines += ["", f"Six-dimensional KL(posterior ‖ best Gaussian), nats, {label}: medians over three noise "
                  "realizations (largest Monte Carlo standard error in the table: "
                  f"{np.nanmax([r[f'kl6_se_{c}'] for r in rows if r['region'] == kind for c in A.COORDINATES]):.2g}). "
                  "Threshold lengths below 0.05 nats are in the last row of each class.", "",
                  "| Class | τ (s) | Attributable | Cartesian | Equinoctial |", "|---|---|---|---|---|"]
        for name in ("leo", "gto", "geo"):
            for t in S.DURATIONS[name]:
                sel = [r for r in rows if r["class"] == name and r["region"] == kind and r["length_s"] == t]
                vals = [S.fmt(np.nanmedian([r[f"kl6_{c}"] for r in sel]), 2) for c in A.COORDINATES]
                lines.append(f"| {S.CLASS_LABEL[name]} | {t:g} | " + " | ".join(vals) + " |")
            cells = [threshold(S.DURATIONS[name], medians(rows, name, kind, f"kl6_{c}")) for c in A.COORDINATES]
            lines.append(f"| {S.CLASS_LABEL[name]} | threshold | " + " | ".join(cells) + " |")
    for kind, label in (("any", "general region"), ("class", "class region")):
        lines += ["", f"Share of posterior draws inside the least-squares Gaussian's nominal 95% ellipsoid, {label}: "
                  "range over three noise realizations (— where no fit has a Gaussian in that set).", "",
                  "| Class | τ (s) | Attributable | Cartesian | Equinoctial |", "|---|---|---|---|---|"]
        for name in ("leo", "gto", "geo"):
            for t in S.DURATIONS[name]:
                sel = [r for r in rows if r["class"] == name and r["region"] == kind and r["length_s"] == t]
                cells = []
                for c in A.COORDINATES:
                    v = [r[f"ls_share95_{c}"] for r in sel if np.isfinite(r[f"ls_share95_{c}"])]
                    cells.append(f"{min(v):.2f}–{max(v):.2f}" if v else "—")
                lines.append(f"| {S.CLASS_LABEL[name]} | {t:g} | " + " | ".join(cells) + " |")
    lines += ["", "![Gaussianity by coordinates, general region](figures/gaussianity_by_coordinates_any.png)",
              "", "![Gaussianity by coordinates, class region](figures/gaussianity_by_coordinates_class.png)", ""]
    S.write_section("gaussianity_by_coordinates", "\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
