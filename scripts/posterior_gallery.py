#!/usr/bin/env python3
"""Gallery of reference posteriors in range and range rate.

    python scripts/posterior_gallery.py

For LEO, GTO and GEO, at five tracklet lengths each (10 angles at 1 arcsec,
class prior), draws the reference posterior density of (ρ, ρ̇) with the true
state marked, and tabulates its moments. Writes
results/posterior_gallery/{cases.csv,summary.md} and
results/figures/posterior_gallery.{png,pdf}.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _study as S  # noqa: E402
from _provenance import Clock, header  # noqa: E402

OUT = S.RESULTS / "posterior_gallery"
CMAP = LinearSegmentedColormap.from_list("seq_blue", S.SEQ_BLUE)


def one(name, duration):
    ref = S.reference(name, duration)
    _, truth, _, _, _ = S.problem(name, duration)
    # Exact draws (uniform within each cell) rather than fixed points per cell, which alias
    # against the image grid where cells and pixels differ in size.
    pts, _ = ref.sample(3_000_000, np.random.default_rng(int(duration)))
    lo = np.quantile(pts, 0.0005, axis=0)
    hi = np.quantile(pts, 0.9995, axis=0)
    pad = 0.15 * (hi - lo)
    lo, hi = np.minimum(lo - pad, truth[4:] - pad), np.maximum(hi + pad, truth[4:] + pad)
    img, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=120, range=[[lo[0], hi[0]], [lo[1], hi[1]]])
    m, c = ref.mean(), ref.cov()
    return {"class": name, "length_s": duration, "rho_true": truth[4], "rhodot_true": truth[5],
            "rho_mean": m[0], "rho_sd": float(np.sqrt(c[0, 0])), "rhodot_mean": m[1],
            "rhodot_sd": float(np.sqrt(c[1, 1])), "corr": float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])),
            "bands": len(ref.bands), "cells": int(ref.cell_lo.shape[0]), "log_z": ref.log_z,
            "_img": img, "_xe": xe, "_ye": ye}


def main() -> int:
    clock = Clock()
    tasks = [(name, t) for name in ("leo", "gto", "geo") for t in S.DURATIONS[name]]
    rows = S.pool_map(one, tasks, label="references")

    fig, axes = S.plt.subplots(3, 5, figsize=(13, 7.6))
    for ax, r in zip(axes.ravel(), rows):
        img = r["_img"].T
        k = 1000.0 if r["_xe"][-1] > 10_000 else 1.0     # thousands of km for GTO and GEO
        ax.imshow(img / img.max(), origin="lower", aspect="auto", cmap=CMAP, interpolation="nearest",
                  extent=[r["_xe"][0] / k, r["_xe"][-1] / k, r["_ye"][0], r["_ye"][-1]])
        ax.plot(r["rho_true"] / k, r["rhodot_true"], marker="o", ms=7, mfc="none", mec=S.SERIES[1], mew=1.6)
        ax.set_title(f"{S.CLASS_LABEL[r['class']]}, {r['length_s']:g} s", fontsize=9, color=S.INK)
        ax.tick_params(colors=S.INK2, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color(S.GRID)
        ax.ticklabel_format(axis="both", style="plain", useOffset=False)
    for ax, r in zip(axes[-1], rows[-5:]):
        ax.set_xlabel("Range ρ (10³ km)", fontsize=8, color=S.INK2)
    for ax, r in zip(axes[1], rows[5:10]):
        ax.set_xlabel("Range ρ (10³ km)", fontsize=8, color=S.INK2)
    for ax in axes[0]:
        ax.set_xlabel("Range ρ (km)", fontsize=8, color=S.INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Range rate ρ̇ (km/s)", fontsize=8, color=S.INK2)
    fig.suptitle("Reference posteriors, 10 angles at 1″, class prior; circle: true state; "
                 "shading: density relative to each panel's peak", fontsize=9, color=S.INK2, y=1.0)
    fig.tight_layout()
    S.save(fig, "posterior_gallery")

    keys = [k for k in rows[0] if not k.startswith("_")]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "cases.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows([{k: r[k] for k in keys} for r in rows])
    lines = ["## Posterior gallery", "", header("posterior_gallery.py", clock),
             "Reference posteriors for 10 angles at 1 arcsec with the class prior (one noise realization).", "",
             "| Class | τ (s) | ρ true (km) | ρ mean ± sd (km) | ρ̇ true (km/s) | ρ̇ mean ± sd (km/s) | corr | Bands |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {S.CLASS_LABEL[r['class']]} | {r['length_s']:g} | {r['rho_true']:.0f} | "
                     f"{r['rho_mean']:.0f} ± {r['rho_sd']:.3g} | {r['rhodot_true']:.4f} | "
                     f"{r['rhodot_mean']:.4f} ± {r['rhodot_sd']:.2g} | {r['corr']:.2f} | {r['bands']} |")
    lines += ["", "![Posterior gallery](figures/posterior_gallery.png)", ""]
    S.write_section("posterior_gallery", "\n".join(lines))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
