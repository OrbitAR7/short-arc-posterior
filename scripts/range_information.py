#!/usr/bin/env python3
"""Range information against tracklet length, number of angles and noise.

    python scripts/range_information.py

Hypothesis tested: for one tracklet the posterior standard deviation of range
falls as τ⁻² n⁻¹ᐟ² (τ the tracklet length, n the number of angles) until the
admissible region bounds it.

For each class (LEO, GTO, GEO), tracklet length (five per class), number of
angles (5, 10, 20, 40) and noise realization (three), computes the reference
posterior with the class region and with the general admissible region, and
records its range standard deviation. Alongside it records two curves that need
no posterior:
- the Cramér–Rao bound at the truth (from the Fisher information JᵀJ of all six
  coordinates), which follows the data alone;
- the range standard deviation of the prior alone at the true attributable
  (uniform on the admissible (ρ, ρ̇) set), which is the level the region caps it at.
A noise sweep (0.5, 1, 2, 5 arcsec) at one length per class completes the grid.

Writes results/range_information/{cases.csv,summary.md} and
results/figures/range_sd_vs_length.{png,pdf}.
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

from short_arc_posterior.admissible import CLASSES  # noqa: E402

OUT = S.RESULTS / "range_information"
N_OBS = [5, 10, 20, 40]
SEEDS = [7, 8, 9]
SIGMAS = [0.5, 1.0, 2.0, 5.0]
SIGMA_LENGTH = {"leo": 40.0, "gto": 120.0, "geo": 120.0}
REGIONS = ["class", "any"]


def prior_range_sd(lik, truth, region, n=800):
    """Range sd of the uniform density on the admissible (ρ, ρ̇) set at the true attributable."""
    from short_arc_posterior.admissible import bounding_box

    box = bounding_box(truth[:4], lik.ref_pos, lik.ref_vel, region)
    rho = np.linspace(box[0], box[1], n)
    rd = np.linspace(box[2], box[3], n)
    gr, gd = np.meshgrid(rho, rd, indexing="ij")
    pts = np.column_stack([np.tile(truth[:4], (gr.size, 1)), gr.ravel(), gd.ravel()])
    w = region.contains(pts, lik.ref_pos, lik.ref_vel).reshape(n, n).sum(axis=1).astype(float)
    w /= w.sum()
    m = w @ rho
    return float(np.sqrt(w @ (rho - m) ** 2))


def one(name, duration, n, sigma, seed, region_kind):
    region_name = name if region_kind == "class" else "any"
    t0 = time.perf_counter()
    try:
        ref = S.reference(name, duration, n, sigma, seed, region_name)
    except Exception as exc:  # noqa: BLE001 - a failed reference is recorded and reported, not dropped
        return {"class": name, "region": region_kind, "length_s": duration, "n_obs": n, "sigma_arcsec": sigma,
                "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
    lik, truth, _, region, _ = S.problem(name, duration, n, sigma, seed, region_name)
    _, jac = lik.residuals_and_jacobian(truth[None])
    crb = np.linalg.inv(jac[0].T @ jac[0])
    cov = ref.cov()
    return {
        "class": name, "region": region_kind, "length_s": duration, "n_obs": n, "sigma_arcsec": sigma,
        "seed": seed, "rho_true": truth[4], "rho_mean": ref.mean()[0], "rho_sd": float(np.sqrt(cov[0, 0])),
        "rhodot_sd": float(np.sqrt(cov[1, 1])), "rho_sd_crb": float(np.sqrt(crb[4, 4])),
        "rho_sd_prior": prior_range_sd(lik, truth, region), "log_z": ref.log_z,
        "seconds": time.perf_counter() - t0, "error": "",
    }


def tasks():
    out = []
    for name in ("leo", "gto", "geo"):
        for kind in REGIONS:
            for seed in SEEDS:
                for tau in S.DURATIONS[name]:
                    for n in N_OBS:
                        out.append((name, tau, n, 1.0, seed, kind))
                for sigma in SIGMAS:
                    if sigma != 1.0:
                        out.append((name, SIGMA_LENGTH[name], 10, sigma, seed, kind))
    return out


def fit_power_law(rows, key):
    """Least-squares fit of log sd = c + p log τ + q log n + s log σ over the given rows."""
    a = np.column_stack([np.ones(len(rows)), np.log([r["length_s"] for r in rows]),
                         np.log([r["n_obs"] for r in rows]), np.log([r["sigma_arcsec"] for r in rows])])
    y = np.log([r[key] for r in rows])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    resid = y - a @ coef
    return coef[1:], float(np.sqrt(np.mean(resid ** 2)))


def figure(rows):
    fig, axes = S.plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=False)
    for ax, name in zip(axes, ("leo", "gto", "geo")):
        sel = [r for r in rows if r["class"] == name and r["n_obs"] == 10 and r["sigma_arcsec"] == 1.0]
        taus = S.DURATIONS[name]
        curves = [("Posterior, general region", "any", "rho_sd", S.SERIES[0], "o"),
                  ("Posterior, class region", "class", "rho_sd", S.SERIES[1], "s"),
                  ("Cramér–Rao bound", "any", "rho_sd_crb", S.SERIES[2], "^")]
        for label, kind, key, color, mk in curves:
            med = [np.median([r[key] for r in sel if r["region"] == kind and r["length_s"] == t]) for t in taus]
            ax.plot(taus, med, color=color, marker=mk, ms=5, lw=1.6, label=label)
        prior = [np.median([r["rho_sd_prior"] for r in sel if r["region"] == "class" and r["length_s"] == t])
                 for t in taus]
        ax.plot(taus, prior, color=S.INK2, lw=1.0, ls="--", label="Prior alone, class region")
        t = np.array(taus, float)
        crb0 = np.median([r["rho_sd_crb"] for r in sel if r["length_s"] == taus[0]])
        ax.plot(t, crb0 * (t / t[0]) ** -2.0, color=S.INK2, lw=0.8, ls=":", label="τ⁻² reference slope")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(taus, [f"{t:g}" for t in taus])
        ax.minorticks_off()
        ax.set_title(f"{S.CLASS_LABEL[name]}, 10 angles, 1″", fontsize=9, color=S.INK)
        ax.set_xlabel("Tracklet length τ (s)", fontsize=8, color=S.INK2)
        S.style(ax)
    axes[0].set_ylabel("Range standard deviation (km)", fontsize=8, color=S.INK2)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout()
    S.save(fig, "range_sd_vs_length")


def main() -> int:
    clock = Clock()
    all_rows = S.pool_map(one, tasks(), label="references")
    failed = [r for r in all_rows if r["error"]]
    rows = [r for r in all_rows if not r["error"]]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), restval="")
        w.writeheader()
        w.writerows(all_rows)
    figure(rows)

    lines = ["## Range information against tracklet length", "", header("range_information.py", clock),
             "Posterior range standard deviation from the reference posterior; medians over three noise "
             "realizations. Power-law fits log sd = c + p log τ + q log n + s log σ.", "",
             "| Class | Quantity | Rows fitted | p (τ) | q (n) | s (σ) | RMS log residual |",
             "|---|---|---|---|---|---|---|"]
    for name in ("leo", "gto", "geo"):
        crb_rows = [r for r in rows if r["class"] == name and r["region"] == "any"]
        p, rms = fit_power_law(crb_rows, "rho_sd_crb")
        lines.append(f"| {S.CLASS_LABEL[name]} | Cramér–Rao bound | {len(crb_rows)} | {p[0]:.2f} | {p[1]:.2f} | "
                     f"{p[2]:.2f} | {rms:.3f} |")
        for kind in REGIONS:
            # Data-dominated: posterior sd below a third of the prior-only sd of the same region.
            sel = [r for r in rows if r["class"] == name and r["region"] == kind
                   and r["rho_sd"] < r["rho_sd_prior"] / 3.0]
            if len(sel) >= 6:
                p, rms = fit_power_law(sel, "rho_sd")
                lines.append(f"| {S.CLASS_LABEL[name]} | Posterior, {kind} region, data-dominated | {len(sel)} | "
                             f"{p[0]:.2f} | {p[1]:.2f} | {p[2]:.2f} | {rms:.3f} |")
            else:
                lines.append(f"| {S.CLASS_LABEL[name]} | Posterior, {kind} region, data-dominated | {len(sel)} | "
                             "— | — | — | too few rows |")
    lines += ["", "Ratio of posterior to prior-only range sd (class region, 10 angles, 1″, median):", "",
              "| Class | " + " | ".join(f"τ{i + 1}" for i in range(5)) + " |", "|---|" + "---|" * 5]
    for name in ("leo", "gto", "geo"):
        cells = []
        for t in S.DURATIONS[name]:
            sel = [r for r in rows if r["class"] == name and r["region"] == "class" and r["n_obs"] == 10
                   and r["sigma_arcsec"] == 1.0 and r["length_s"] == t]
            cells.append(f"{t:g} s: {np.median([r['rho_sd'] / r['rho_sd_prior'] for r in sel]):.2f}")
        lines.append(f"| {S.CLASS_LABEL[name]} | " + " | ".join(cells) + " |")
    lines += ["", f"References that failed to build: {len(failed)} of {len(all_rows)}."]
    lines += [f"- {r['class']} {r['region']} τ={r['length_s']:g} s n={r['n_obs']} σ={r['sigma_arcsec']}″ "
              f"seed {r['seed']}: {r['error']}" for r in failed]
    lines += ["", "![Range sd against tracklet length](figures/range_sd_vs_length.png)", ""]
    S.write_section("range_information", "\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
