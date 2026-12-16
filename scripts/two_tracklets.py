#!/usr/bin/env python3
"""Two-tracklet posteriors: modes by revolution number, and which samplers find them.

    python scripts/two_tracklets.py [--figures-only]

Hypothesis tested: two tracklets separated by more than about one orbital
period give multimodal posteriors, one mode per feasible number of revolutions;
random-walk and ensemble samplers do not move between modes; parallel
tempering does.

For each case (class, tracklet length, gap between tracklet centres, prior
region, noise), simulates two tracklets of 10 angles from the class's truth
orbit. Most cases use 1 arcsec and the class prior. Three GTO cases use 30 s
tracklets, the shortest the brief allows, because the χ² gap between
revolution numbers shrinks roughly as τ²; one of them uses the general region
and 5 arcsec, where a second revolution number can hold real mass.
- Modes. Each draw is labelled by its number of revolutions between the
  tracklets, round(n Δt / 2π − c), with n the mean motion and c the fractional
  part common to all modes (their circular mean). The feasible labels are those
  whose period lies inside the class's range of semi-major axes.
- Optima. Multistart least squares on both tracklets from 100 draws of the
  first tracklet's posterior; per revolution label, the best converged fit, its
  χ², whether it lies inside the class region, and its Laplace evidence. The
  Laplace weights of the optima inside the region are the reference mode
  weights. A long tempering run was tried as the reference first and rejected:
  it left whole replicas stuck at the region's edge, χ² 10⁵ above the best fit.
- Noise for a second mode. χ² gaps scale as 1/σ², so each case also gives the
  noise at which the second-best optimum would hold 1% of the mass. Optima
  outside the region have no prior mass whatever the noise, so σ* is given
  both over all optima and over the optima inside the region.
- If even the best optimum lies outside the region, the posterior's mass sits
  on the region's edge. Least-squares optima then give no reference weights,
  and the case reports none and no sampler success.
- Sampler success. Eight independent runs of each sampler, started from draws
  of the first tracklet's posterior (which spans all modes). A run succeeds if
  the total-variation distance between its mode weights and the reference's is
  below 0.1. Tempering uses 24 temperatures down to β = 10⁻¹⁰: between optima
  the second tracklet is missed by degrees, a χ² of order 10⁵–10⁷.

The gaps are simulated without checking that the object is above the horizon
at the second tracklet.

Writes results/two_tracklets/{cases.csv,runs.csv,summary.md} and
results/figures/two_tracklet_modes.{png,pdf}.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _study as S  # noqa: E402
from _provenance import Clock, header  # noqa: E402

from short_arc_posterior.admissible import CLASSES, orbit_size_shape  # noqa: E402
from short_arc_posterior.approximations import fit_least_squares  # noqa: E402
from short_arc_posterior.constants import ARCSEC, MU_EARTH  # noqa: E402
from short_arc_posterior.coordinates import attributable_to_cartesian  # noqa: E402
from short_arc_posterior.diagnostics import rhat  # noqa: E402
from short_arc_posterior.likelihood import Likelihood  # noqa: E402
from short_arc_posterior.observations import Observations, fit_attributable, simulate, tracklet_times  # noqa: E402
from short_arc_posterior.posterior import OrbitPosterior, SamplerSettings, sample_posterior, starting_points  # noqa: E402
from short_arc_posterior.scenarios import TRUTHS  # noqa: E402
from short_arc_posterior.site import GENERIC_SITE  # noqa: E402

OUT = S.RESULTS / "two_tracklets"
HOUR = 3600.0
#: (class, tracklet length s, gap s, prior region, noise arcsec)
CASES = [("leo", 20.0, g * HOUR, "leo", 1.0) for g in (1.5, 3.0, 6.0, 12.0)] + \
        [("gto", 120.0, g * HOUR, "gto", 1.0) for g in (12.0, 24.0, 48.0)] + \
        [("geo", 120.0, 24.0 * HOUR, "geo", 1.0)] + \
        [("gto", 30.0, 24.0 * HOUR, "gto", 1.0), ("gto", 30.0, 48.0 * HOUR, "gto", 1.0),
         ("gto", 30.0, 24.0 * HOUR, "any", 5.0)]
REGION_LABEL = {"leo": "class", "gto": "class", "geo": "class", "any": "general"}
N_RUNS = 8
SUCCESS_TV = 0.1
RUN_SETTINGS = {
    "dram": SamplerSettings(warmup=5000, draws=10_000),
    "stretch": SamplerSettings(warmup=2000, draws=5000),
    "tempering": SamplerSettings(warmup=5000, draws=10_000, temps=24, beta_min=1e-10),
}


def build(name, duration, gap, region_name=None, sigma_arcsec=1.0, seed=7):
    r, v = TRUTHS[name].state()
    obs = simulate(r, v, 0.0, [tracklet_times(0.0, duration, 10), tracklet_times(gap, duration, 10)],
                   GENERIC_SITE, sigma_arcsec * ARCSEC, np.random.default_rng(seed))
    first = obs.tracklet == 0
    obs1 = Observations(t=obs.t[first], ra=obs.ra[first], dec=obs.dec[first], sigma=obs.sigma,
                        site=obs.site, t_ref=obs.t_ref, tracklet=obs.tracklet[first])
    region = CLASSES[region_name or name]
    post2 = OrbitPosterior(Likelihood(obs), region)
    post1 = OrbitPosterior(Likelihood(obs1), region)
    return post1, post2, fit_attributable(obs, 0)


def revolutions(x, gap):
    """n Δt / 2π for states x (N, 6), from the two-body mean motion."""
    a, _, _ = orbit_size_shape(*attributable_to_cartesian(x, GENERIC_SITE.state(0.0)[0], GENERIC_SITE.state(0.0)[1]))
    return np.sqrt(MU_EARTH / a ** 3) * gap / (2.0 * np.pi)


def run(name, duration, gap, region_name, sigma_arcsec, sampler, k, settings):
    """One sampler run; returns thinned revolution counts per chain and diagnostics."""
    post1, post2, att4 = build(name, duration, gap, region_name, sigma_arcsec)
    # The seed of the published 1″ class-prior cases is unchanged; new cases add their length,
    # region and noise.
    extra = [] if (region_name == name and sigma_arcsec == 1.0 and duration != 30.0) else \
        [int(duration), len(region_name), int(10 * sigma_arcsec)]
    rng = np.random.default_rng([int(gap), len(name), len(sampler), k] + extra)
    pool = starting_points(post1, att4, 200, rng)
    starts = pool[rng.permutation(pool.shape[0])]
    ch = sample_posterior(post2, att4, sampler, rng, settings, starts=starts)
    revs = revolutions(ch.flat, gap).reshape(ch.samples.shape[:2])
    step = max(1, revs.shape[1] // 2000)
    best = ch.flat[np.argmax(ch.log_prob.ravel())]
    return {"case": (name, duration, gap, region_name, sigma_arcsec), "sampler": sampler, "run": k, "revs": revs[:, ::step],
            "n_evals": ch.n_evals, "best": best, "rhat_revs": float(rhat(revs)),
            "swap": ch.info.get("swap_rate")}


def labels(revs, c):
    return np.round(revs - c).astype(int)


def mode_weights(revs, c):
    lab = labels(np.ravel(revs), c)
    keys, counts = np.unique(lab, return_counts=True)
    return dict(zip(keys.tolist(), (counts / counts.sum()).tolist()))


def same_case(a, b):
    return all(a[k] == b[k] for k in ("class", "length_s", "gap_h", "region", "sigma_arcsec"))


def case_name(r):
    extra = "" if (r["length_s"] != 30.0 and r["region"] == "class" and r["sigma_arcsec"] == 1.0) else \
        f", {r['length_s']:g} s" + ("" if r["region"] == "class" else f", general, {r['sigma_arcsec']:g}″")
    return f"{S.CLASS_LABEL[r['class']]} {r['gap_h']:g} h{extra}"


def tv(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def find_modes(name, duration, gap, region_name=None, sigma_arcsec=1.0, n_starts=100):
    """Local optima of the two-tracklet likelihood by multistart least squares.

    Starts are draws of the first tracklet's posterior, which spans every revolution number the
    class allows. Each converged fit is labelled by its revolution count; per label the best fit
    is kept. Returns, per label: χ², whether the optimum lies inside the class region, and the
    Laplace log evidence log L(x̂) + 3 log 2π − ½ log det JᵀJ (flat prior).
    """
    post1, post2, att4 = build(name, duration, gap, region_name, sigma_arcsec)
    extra = [] if (region_name in (None, name) and sigma_arcsec == 1.0 and duration != 30.0) else \
        [int(duration), len(region_name or name), int(10 * sigma_arcsec)]
    rng = np.random.default_rng([int(gap), len(name), 1] + extra)
    starts = starting_points(post1, att4, n_starts, rng)
    best = {}
    for x0 in starts:
        fit = fit_least_squares(post2.lik, x0, max_iter=2000)
        if not fit.converged:
            continue
        rev = float(revolutions(fit.x[None], gap)[0])
        if not np.isfinite(rev):
            continue   # converged to an unbound orbit: no revolution count
        _, logdet = np.linalg.slogdet(fit.hess)
        rec = {"revs": rev, "chi2": 2.0 * fit.cost, "x": fit.x,
               "inside": bool(post2.region.contains(fit.x, post2.lik.ref_pos, post2.lik.ref_vel)),
               "log_ev": -fit.cost + post2.lik.log_norm + 3.0 * np.log(2.0 * np.pi) - 0.5 * logdet}
        key = int(np.floor(rev + 0.5))
        if key not in best or rec["chi2"] < best[key]["chi2"]:
            best[key] = rec
    return best, len(starts)


def laplace_weights(modes, c):
    """Weights of the modes inside the region, by Laplace evidence, keyed by revolution label."""
    inside = {int(np.round(m["revs"] - c)): m["log_ev"] for m in modes.values() if m["inside"]}
    if not inside:
        return {}
    lw = np.array(list(inside.values()))
    w = np.exp(lw - lw.max())
    return dict(zip(inside, (w / w.sum()).tolist()))


def feasible(region_name, gap, c):
    reg = CLASSES[region_name]
    # A bound orbit has a ≥ its perigee radius, so the perigee floor bounds a where a_min does not.
    p_min = 2 * np.pi * np.sqrt(max(reg.a_min, reg.rp_min) ** 3 / MU_EARTH)
    p_max = 2 * np.pi * np.sqrt(reg.a_max ** 3 / MU_EARTH)
    lo, hi = gap / p_max, gap / p_min
    return list(range(int(np.ceil(lo - c - 0.5)), int(np.floor(hi - c + 0.5)) + 1)), (lo, hi)


def circ_frac(revs):
    return float(np.mod(np.angle(np.mean(np.exp(2j * np.pi * np.ravel(revs)))) / (2 * np.pi), 1.0))


def noise_for_second_mode(chi2_gap, sigma_arcsec=1.0):
    """Noise (arcsec) at which an optimum χ²_gap worse at noise σ₀ would hold 1% of the best one's mass.

    χ² scales as 1/σ², so the weight ratio is about exp(−χ²_gap σ₀² / 2σ²) (the ratio of the
    Laplace volumes is ignored); it reaches 1/100 at σ = σ₀ (χ²_gap / 2 ln 100)^½.
    """
    if not np.isfinite(chi2_gap):
        return float("nan")
    return float(sigma_arcsec * np.sqrt(chi2_gap / (2.0 * np.log(100.0))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--figures-only", action="store_true", help="redraw the figure from the CSV files")
    args = ap.parse_args(argv)
    if args.figures_only:
        figures_only()
        return 0
    clock = Clock()
    found = S.pool_map(find_modes, [cs for cs in CASES], label="multistart fits")
    runs = S.pool_map(run, [(*cs, s, k, RUN_SETTINGS[s]) for cs in CASES for s in RUN_SETTINGS
                            for k in range(N_RUNS)], label="sampler runs")

    OUT.mkdir(parents=True, exist_ok=True)
    case_rows, run_rows = [], []
    for cs, (ls_modes, n_starts) in zip(CASES, found):
        name, duration, gap, region_name, sig = cs
        opt = sorted(ls_modes.values(), key=lambda m: m["chi2"])
        inside = [m for m in opt if m["inside"]]
        anchor = inside[0] if inside else opt[0]
        c = anchor["revs"] - np.round(anchor["revs"])
        w_ref = laplace_weights(ls_modes, c)
        feas, (lo, hi) = feasible(region_name, gap, c)
        gap_any = opt[1]["chi2"] - opt[0]["chi2"] if len(opt) > 1 else float("inf")
        gap_in = inside[1]["chi2"] - inside[0]["chi2"] if len(inside) > 1 else float("inf")
        case_rows.append({
            "class": name, "length_s": duration, "gap_h": gap / HOUR, "region": REGION_LABEL[region_name],
            "sigma_arcsec": sig, "revs_range": f"{lo:.2f}–{hi:.2f}",
            "feasible": len(feas), "optima": len(opt), "optima_inside": len(inside),
            "best_chi2": opt[0]["chi2"], "best_inside": bool(opt[0]["inside"]),
            "second_chi2_gap": gap_any, "second_inside_chi2_gap": gap_in,
            "sigma_star_any": noise_for_second_mode(gap_any, sig),
            "sigma_star_inside": noise_for_second_mode(gap_in, sig),
            "modes_1pct": sum(v >= 0.01 for v in w_ref.values()) if w_ref else 0,
            "has_reference": bool(w_ref),
            "mode_weights": "; ".join(f"{k}: {v:.3f}" for k, v in sorted(w_ref.items()) if v >= 0.001),
            "optima_list": "; ".join(f"{int(np.round(m['revs'] - c))}: χ² {m['chi2']:.3g}"
                                     f"{'' if m['inside'] else ' (outside)'}"
                                     for m in sorted(opt, key=lambda m: m["revs"]))})
        for r in [r for r in runs if r["case"] == cs]:
            w = mode_weights(r["revs"], c)
            off = sum(v for k, v in w.items() if k not in w_ref)
            dist = tv(w, w_ref) if w_ref else float("nan")
            run_rows.append({"class": name, "length_s": duration, "gap_h": gap / HOUR,
                             "region": REGION_LABEL[region_name], "sigma_arcsec": sig,
                             "sampler": r["sampler"], "run": r["run"],
                             "tv": dist, "mass_off_optima": off if w_ref else float("nan"),
                             "labels_seen": sum(v >= 0.01 for v in w.values()), "rhat_revs": r["rhat_revs"],
                             "n_evals": r["n_evals"], "success": bool(w_ref) and dist < SUCCESS_TV,
                             "has_reference": bool(w_ref)})
    for fname, rows in (("cases.csv", case_rows), ("runs.csv", run_rows)):
        with open(OUT / fname, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    figure(case_rows, run_rows)

    lines = ["## Two tracklets: modes and samplers", "", header("two_tracklets.py", clock),
             "Two tracklets of 10 angles each, at the noise and with the prior region given per case. Optima from "
             "multistart least squares on both tracklets (100 starts from the first tracklet's posterior); labels are "
             "revolution numbers between the tracklets. χ² is for 40 scalar residuals at the case's noise. σ* is the "
             "noise at which the second-best optimum would hold 1% of the best one's mass, over all optima and over "
             "those inside the region; an optimum outside the region has no prior mass at any noise. Reference "
             "weights are the Laplace weights of the optima inside the region; none exist when even the best "
             "optimum lies outside it.", "",
             "| Class | Length (s) | Gap (h) | Region | σ (″) | Revolutions allowed | Feasible labels | "
             "Optima found (label: χ²) | Reference weights | σ* any optimum (″) | σ* inside the region (″) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in case_rows:
        weights = r["mode_weights"] or "none: best optimum outside the region"
        lines.append(f"| {S.CLASS_LABEL[r['class']]} | {r['length_s']:g} | {r['gap_h']:g} | {r['region']} | "
                     f"{r['sigma_arcsec']:g} | {r['revs_range']} | {r['feasible']} | "
                     f"{r['optima_list']} | {weights} | {S.fmt(r['sigma_star_any'], 3)} | "
                     f"{S.fmt(r['sigma_star_inside'], 3)} |")
    lines += ["", f"Sampler runs started from the first tracklet's posterior. Success: total variation to the "
              f"optima's Laplace weights below {SUCCESS_TV}. Mass off the optima is draws whose revolution label has no "
              f"least-squares optimum inside the region (stuck at the region's edge or between optima).", "",
              "| Class | Length (s) | Gap (h) | Region | σ (″) | DRAM | Ensemble | Tempering |",
              "|---|---|---|---|---|---|---|---|"]
    for r in case_rows:
        cells = []
        for s_ in RUN_SETTINGS:
            sel = [x for x in run_rows if same_case(x, r) and x["sampler"] == s_]
            if not r["mode_weights"]:
                cells.append("no reference; labels seen in ≥ 1% of draws, median "
                             f"{np.median([x['labels_seen'] for x in sel]):g}")
                continue
            cells.append(f"{sum(x['success'] for x in sel)}/{len(sel)}; median mass off optima "
                         f"{np.median([x['mass_off_optima'] for x in sel]):.2f}")
        lines.append(f"| {S.CLASS_LABEL[r['class']]} | {r['length_s']:g} | {r['gap_h']:g} | {r['region']} | "
                     f"{r['sigma_arcsec']:g} | " + " | ".join(cells) + " |")
    lines += ["", "![Two tracklets](figures/two_tracklet_modes.png)", ""]
    S.write_section("two_tracklets", "\n".join(lines))
    print("\n".join(lines))
    return 0


def figure(case_rows, run_rows):
    fig, axes = S.plt.subplots(1, 2, figsize=(10.5, 4.4))
    names = [case_name(r) for r in case_rows]
    x = np.arange(len(case_rows))
    ax = axes[0]
    vals = [r["sigma_star_any"] for r in case_rows]
    ax.bar(x, [v if np.isfinite(v) else 0.0 for v in vals], width=0.6, color=S.SERIES[0])
    ax.scatter(x, [r["sigma_arcsec"] for r in case_rows], marker="_", s=260, lw=1.6, color=S.INK, zorder=3,
               label="noise used in the case")
    for xi, v in zip(x, vals):
        if not np.isfinite(v):
            ax.text(xi, 1.3, "no second optimum", rotation=90, ha="center", va="bottom", fontsize=6.5,
                    color=S.INK2)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 1000)
    ax.set_xticks(x, names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Noise at which a second optimum\nholds 1% of the mass (arcsec)", fontsize=8, color=S.INK2)
    ax.set_title("Distance from a second revolution mode", fontsize=9, color=S.INK)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    S.style(ax)
    ax = axes[1]
    width = 0.26
    rates_by = {}
    for k, s_ in enumerate(RUN_SETTINGS):
        rates = [np.mean([y["success"] for y in run_rows if same_case(y, r) and y["sampler"] == s_])
                 if r.get("has_reference", True) else np.nan for r in case_rows]
        rates_by[s_] = rates
        ax.bar(x + (k - 1) * width, rates, width=width - 0.03, color=S.SERIES[k],
               label={"dram": "DRAM", "stretch": "Ensemble", "tempering": "Tempering"}[s_])
    for i, r in enumerate(case_rows):
        if not r.get("has_reference", True):
            ax.text(x[i], 0.02, "no reference", rotation=90, ha="center", va="bottom", fontsize=6.5, color=S.INK2)
        elif all(rates_by[s_][i] == 0 for s_ in RUN_SETTINGS):
            ax.text(x[i], 0.02, f"0/{N_RUNS} for all three", rotation=90, ha="center", va="bottom", fontsize=6.5,
                    color=S.INK2)
    ax.set_xticks(x, names, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"Share of {N_RUNS} runs with TV < {SUCCESS_TV}", fontsize=8, color=S.INK2)
    ax.set_title("Samplers started across the first tracklet's posterior", fontsize=9, color=S.INK)
    S.style(ax)
    handles, labels_ = ax.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles, labels_, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.75, 0.0), ncol=3)
    S.save(fig, "two_tracklet_modes")


def figures_only():
    def read(name):
        with open(OUT / name) as f:
            return list(csv.DictReader(f))
    keys = ("class", "length_s", "gap_h", "region", "sigma_arcsec")
    conv = {"length_s": float, "gap_h": float, "sigma_arcsec": float}
    case_rows = [{**{k: conv.get(k, str)(r[k]) for k in keys}, "sigma_star_any": float(r["sigma_star_any"]),
                  "has_reference": bool(r["mode_weights"])} for r in read("cases.csv")]
    run_rows = [{**{k: conv.get(k, str)(r[k]) for k in keys}, "sampler": r["sampler"],
                 "success": r["success"] == "True"} for r in read("runs.csv")]
    figure(case_rows, run_rows)


if __name__ == "__main__":
    raise SystemExit(main())
