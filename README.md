# short-arc-posterior

Exact Bayesian posteriors of Earth orbits seen only as short arcs of angles from one telescope: where they become Gaussian, which approximations cover the truth, and which Markov-chain Monte Carlo samplers can be trusted on them.

## Main results

![Reference posteriors in range and range rate](results/figures/posterior_gallery.png)

*Reference posteriors of range and range rate for LEO, GTO and GEO objects at five tracklet lengths, 10 angles at 1″, with orbit-class priors. Circle: the true state.*

- **On short arcs the prior, not the data, sets the range.** With the GEO class prior the posterior range standard deviation is 144–149 km at every length from 30 s to 600 s, the same as the prior alone (ratio 1.01). The data alone would give 763,000 km at 30 s and 1,900 km at 600 s (Cramér–Rao bound). LEO becomes data-dominated between 20 s and 40 s; GTO is still at 0.55 of its prior spread at 600 s.
- **A longer arc buys far more range information than more angles do.** The Cramér–Rao bound on range falls as τ^−2.00 for GTO and GEO and τ^−2.87 for LEO, with tracklet length τ. With the number of angles n it falls only as n^−0.36 over 5–40 angles, steepening from −0.28 to −0.43 as n grows; n^−½ is only the large-n limit.
- **Equinoctial elements are the worst coordinates for a Gaussian here, against the hypothesis.** The best Gaussian in attributable or Cartesian coordinates comes within 0.05 nats of the posterior at about 40 s on LEO, whether measured on range and range rate or in all six dimensions. In equinoctial elements it does so on the range–range-rate marginal at about 60 s, but in six dimensions it is still 0.3 nats away at 160 s. On GTO and GEO the equinoctial Gaussian is 7–26 nats from the posterior in six dimensions, against 0.06–1.0 for the other two sets. The 95% ellipsoid of least squares in equinoctial elements holds 0–1% of the GEO 600 s posterior; in the other two sets, 87–98%.
- **Least squares undercovers on short arcs.** Its nominal 95% region contains the truth 36% of the time on a 30 s GTO tracklet, 57% on a 30 s GEO tracklet and 77% on a 10 s LEO tracklet. That rises to 92–95% at the longest arcs. The fit usually lies outside the orbit class (GEO: 88–100 of 100 fits at every length).
- **Two tracklets rarely give several modes.** With 10 angles at 1″ per tracklet, tracklets of 20–120 s and gaps of 1.5–48 h, only the true revolution number carries mass; the next-best optimum would need 13″–480″ of noise to reach 1%. Shorter tracklets bring it closer. With 30 s GTO tracklets 24 h apart, 3.5″ would do. At 5″, with only the general admissible region as prior, a second revolution number holds about 1% of the mass.
- **The samplers still get stuck.** Started across the first tracklet's posterior, delayed-rejection adaptive Metropolis (DRAM) and the ensemble sampler find the right revolution number in 0–2 of 8 runs at LEO 6 and 12 h and GTO 48 h. Tempering does in 8/8 at LEO 12 h and 6/8 at GTO 48 h, but only 2/8 at LEO 6 h, where runs stick at a poor local optimum near the region's edge. In the 5″ case with two real modes, no sampler gets the weights right in any of 24 runs.
- **All three samplers pass simulation-based calibration** on all three classes (500 replicates each). DRAM is the most efficient per likelihood evaluation, at 14–17 effective draws per 1000. The ensemble sampler and tempering are 1.3–1.5 times faster per second, because they evaluate many states per call.

## Problems

An optical tracklet of a few seconds to minutes gives the direction of an object and its angular rate. Range and range rate are almost undetermined, and the usual Gaussian tools of orbit determination are not valid. This repository computes the exact posterior and asks four questions:
- How does information about range grow with tracklet length?
- At what arc length does the posterior become Gaussian, and does that depend on the coordinates?
- Do the Gaussian (batch least squares) and admissible-region approximations cover the truth?
- Which samplers can be trusted, including when two tracklets make the posterior multimodal?

The closest published work is the admissible-region Gaussian mixtures of DeMars and Jah (2013), and Durant, Popov and Zanetti's use of MCMC inside a Gaussian-mixture filter (2023, 2024). McCabe and DeMars (2014) and Psiaki (2022) showed that the choice of coordinates matters for Gaussian approximations. Litteri and Vasile (2026) approximate the posterior with normalizing flows. This repository builds no filter and learns no posterior. It computes a reference posterior and measures approximations and samplers against it.

## Methods

Every model, prior and constant, with its source, is in [docs/models.md](docs/models.md); references are in [docs/references.bib](docs/references.bib).

- **Observations.** Topocentric right ascension and declination from a generic site at 30° N, with 1″ Gaussian noise. Truth orbits: LEO at 550 km, a GTO with e = 0.73 near apogee, and GEO.
- **Dynamics.** Two-body propagation by universal variables, with an analytic state transition matrix (tested against finite differences and the variational equations). J2 is available but not used in the studies.
- **Prior.** Uniform in the attributable (α, δ, α̇, δ̇) plus range and range rate, on the admissible region: bound orbit, perigee above 100 km altitude, and the class's bounds on semi-major axis and eccentricity (Milani et al. 2004; Tommei et al. 2007). Without a limit on declination this prior is improper; calibration adds |δ| ≤ 60° and elevation ≥ 15°.
- **Reference posterior.** Range and range rate are integrated on an adaptive quadtree. It follows the posterior's ridge in a band around the profile-likelihood mode, cut to each class branch. The attributable is integrated by a Laplace step with the probability that it is admissible. Checked by grid doubling and by importance sampling in all six dimensions.
- **Samplers**, each written from its paper:
  - delayed-rejection adaptive Metropolis (Haario et al. 2006);
  - the affine-invariant ensemble sampler with the stretch move (Goodman and Weare 2010);
  - parallel tempering over DRAM, with the even-odd swap order (Syed et al. 2022);
  - rank-normalized R-hat, bulk and tail ESS (Vehtari et al. 2021), and simulation-based calibration (Talts et al. 2018).
- **Approximations.**
  - Batch least squares with its Laplace approximation in attributable, Cartesian and equinoctial coordinates.
  - The admissible region as a uniform density, approximated by a Gaussian mixture, with an exact update for later tracklets (after DeMars and Jah 2013).
  - Importance sampling from the region.
  - Their distance from the reference is the KL divergence on a 60 × 60 grid in range and range rate, net of the estimator's Monte Carlo floor, and the six-dimensional KL divergence from the posterior, estimated from its draws with each Gaussian's density carried into attributable coordinates by the Jacobian of its coordinate map.

## Findings

All results are for 10 angles per tracklet at 1″ unless stated, with the truth orbits above; [results/summary.md](results/summary.md) has every table and its provenance.

**Range information** ([script](scripts/range_information.py)). Posterior range standard deviation (km), medians of three noise realizations:

| Tracklet | LEO 10 s | LEO 40 s | LEO 160 s | GTO 30 s | GTO 120 s | GTO 600 s | GEO 30 s | GEO 120 s | GEO 600 s |
|---|---|---|---|---|---|---|---|---|---|
| Class prior | 15 | 4.2 | 0.11 | 1000 | 896 | 552 | 149 | 144 | 144 |
| General admissible region | 60 | 4.2 | 0.11 | 4157 | 2219 | 723 | 4106 | 4310 | 1522 |
| Cramér–Rao bound (data alone) | 299 | 4.9 | 0.11 | 348,610 | 21,780 | 863 | 763,567 | 47,718 | 1904 |

Once the data dominate, the posterior meets the Cramér–Rao bound: LEO from 80 s (within 15% at 40 s). With the general region, GTO and GEO approach it at 600 s (within 16% and 20%). Power-law fits of the bound: τ^−2.00 n^−0.36 σ^1.01 for GTO and GEO, τ^−2.87 n^−0.36 σ^0.97 for LEO.

![Range sd against tracklet length](results/figures/range_sd_vs_length.png)

**Gaussianity by coordinates** ([script](scripts/gaussianity_by_coordinates.py)). The best Gaussian in each coordinate set is moment-matched to 50,000 posterior draws, and measured by KL divergence on the range-range-rate marginal and in all six dimensions. Lengths where it first comes within 0.05 nats, general region:

| Class | Measured on | Attributable | Cartesian | Equinoctial |
|---|---|---|---|---|
| LEO | range and range rate | 40 s | 40 s | 60 s |
| LEO | six dimensions | 41 s | 41 s | > 160 s |
| GTO | either | > 600 s | > 600 s | > 600 s |
| GEO | range and range rate | 566 s | 563 s | > 600 s |
| GEO | six dimensions | > 600 s | > 600 s | > 600 s |

Attributable and Cartesian Gaussians agree to within the line width on the marginal, and to within 0.07 nats in six dimensions. The equinoctial one is worse because the angles stay tight only through cancellation between large element changes, and the curvature of the map undoes it. Shrinking the Gaussian removes the effect, which confirms it is second order ([docs/models.md](docs/models.md) §11).

**Coverage** ([script](scripts/coverage.py)). 100 noise realizations per point:

![Coverage of the nominal 95% regions](results/figures/coverage.png)

- **The admissible-region mixture covers 95–96% at every class and length except LEO 160 s (89%).** Each component lets its attributable co-vary with range and range rate, which DeMars and Jah's construction does not. Without that term the mixture covered 0–4% on LEO, where the data pin both ([docs/models.md](docs/models.md) §11).
- **The equinoctial Laplace region covers 0–7%,** except on LEO from 80 s (33%, and 86% at 160 s), for the reason above.

**Two tracklets** ([script](scripts/two_tracklets.py)). Optima were found by multistart least squares on both tracklets. A long tempering run was tried as the reference first and rejected: it left whole replicas stuck at the region's edge, χ² 10⁵ above the best fit.

| Case | Optima found | Next-best χ² above best | DRAM | Ensemble | Tempering |
|---|---|---|---|---|---|
| LEO, 6 h gap | 4 | 3.7 × 10⁵ | 1/8 | 0/8 | 2/8 |
| LEO, 12 h gap | 8 | 2.1 × 10⁶ | 1/8 | 0/8 | 8/8 |
| GTO, 24 h gap | 3 | 1.5 × 10³ | 5/8 | 7/8 | 8/8 |
| GTO, 48 h gap | 7 | 6.5 × 10³ | 2/8 | 0/8 | 6/8 |
| GTO, 24 h gap, 30 s tracklets | 3 | 111 | 7/8 | 8/8 | 8/8 |
| GTO, 24 h gap, 30 s tracklets, 5″, general region | 8 | 8.1 | 0/8 | 0/8 | 0/8 |

Tracklets are 20 s for LEO and 120 s for GTO and GEO unless stated. LEO 1.5 h and 3 h, GTO 12 h and GEO 24 h: every sampler succeeds in 8/8 runs. With 30 s GTO tracklets 48 h apart even the best fit lies outside the GTO class, so the posterior's mass sits on the region's edge and least squares gives no reference.

- **One mode per feasible revolution number:** refuted at 1″. Under the class priors every other optimum lies outside the region, or would need 200″ of noise to matter. A second mode appears only with short arcs, noisy angles and a loose prior together. With 30 s tracklets at 5″ and the general region, the revolution number one below the truth is a separate optimum inside the region, χ² 8.1 above the best, with 1.3% of the mass by its Laplace weight. Importance sampling around the optima gives 0.5–1.3%, but with an effective sample size of only 3–24 of 100,000 draws.
- **Samplers and other optima:** wherever there are other optima, tempering does at least as well as DRAM and the ensemble. It succeeds in at least 6 of 8 runs at LEO 12 h, GTO 24 h and GTO 48 h; at GTO 24 h the ensemble also mostly succeeds. At LEO 6 h it fails. In the 5″ case all three fail: DRAM leaves whole chains in the 1% mode, and the revolution count's R-hat across tempering's chains is 1.5–4.1.

![Two tracklets](results/figures/two_tracklet_modes.png)

**Samplers** ([calibration](scripts/calibrate_samplers.py), [efficiency](scripts/sampler_efficiency.py)).
- **Calibration.** All nine class-and-sampler pairs pass; the smallest p-value is 0.003, against a threshold of 0.01/6.
- **Agreement with the reference.** On the three study cases (LEO 20 s, GTO 120 s, GEO 120 s), every run's range and range-rate marginals agree with the reference within 3.3 Monte Carlo standard errors.

![Sampler efficiency](results/figures/sampler_efficiency.png)

## Verification

- **Tests.** 184 fast tests (about 2 minutes) and 24 slow ones, with 98% line coverage of `src/`. Statistical tests use fixed seeds and compare against Monte Carlo errors.
- **Dynamics.** Kepler propagation against a high-precision integrator to 10⁻¹⁰. The STM against finite differences and variational equations, symplecticity and composition. Coordinate maps round-trip to 10⁻¹²; Jacobian determinants are checked against numerical ones.
- **Reference posterior.** Stable to 2 × 10⁻⁴ in log evidence under grid doubling. It agrees with six-dimensional importance sampling to 0.003. The Laplace approximation matches it on a long arc to within 0.003 sd and 0.2%.
- **Samplers.**
  - Each recovers a correlated 6-D Gaussian and two banana targets.
  - Tempering recovers mixture weights to 0.006.
  - One kernel step preserves the target from 200,000 exact draws.
  - Delayed rejection satisfies detailed balance to 10⁻¹⁰.
  - The ensemble sampler matches emcee in acceptance and autocorrelation time.
- **Calibration** of all three samplers on the orbit problem (above). Exact prior draws are checked against brute-force rejection.

## Gaps

- **One truth orbit per class and one site.** Noise is the only thing that varies in the coverage and two-tracklet studies.
- **Two-body dynamics only.** Real tracklets separated by hours would need J2 and more.
- **Second tracklets ignore visibility.** They are simulated without checking that the object is above the horizon.
- **The prior is flat in attributable coordinates.** That is standard for admissible regions, but it favours nearby objects. Calibration under the GTO class therefore mostly tests nearby, fast objects whose arcs sweep more than a radian of sky.
- **The two-tracklet mode weights come from least-squares optima.** Mass that piles against the region's edge is not counted. In the one case with two modes inside the region, importance sampling agrees with the Laplace weights but is too degenerate to sharpen them.
- **Hamiltonian Monte Carlo is not implemented.**

## Reproduce

```bash
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m pytest                        # fast tests, about 2 minutes
python -m pytest -m slow                # slow tests, about 20 minutes
python scripts/run_all.py               # every study, about 6 hours on 12 cores
```

All observations are simulated; no data are downloaded. Calibration takes about 3 h and the two-tracklet study about 2 h; the other studies take 5–30 minutes each, with reference posteriors cached under `results/cache/`.

## License

MIT.
