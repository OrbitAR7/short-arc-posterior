# Models

This file states every model, prior and constant used in the package, with its source. Code references are to `src/short_arc_posterior/`. Sections marked *to be written* are filled in as the code is added.

## 1. Units and conventions

| Quantity | Unit |
|---|---|
| Time | s (epochs as seconds from a reference epoch) |
| Position, range | km |
| Velocity, range rate | km s⁻¹ |
| Angles in the library | rad |
| Angles at script input and output | arcsec |
| Gravitational parameter μ | km³ s⁻² |

Frames:
- **Inertial frame.** GCRF, treated as inertial. Precession, nutation and polar motion are ignored, because all observations are simulated with the same model that inverts them.
- **Earth-fixed frame.** WGS 84, related to the inertial frame by a rotation about z through the Earth rotation angle θ(t) = θ₀ + ω⊕ t, with ω⊕ = 7.292115 × 10⁻⁵ rad s⁻¹ (WGS 84). θ₀ is a scenario parameter. No sidereal-time model is needed, because no real epochs are used (`site.py`).
- **Topocentric angles.** Right ascension α and declination δ of the line of sight from the site to the object, in the inertial frame. Light time and aberration are ignored.

## 2. Constants

| Symbol | Value | Source | Code |
|---|---|---|---|
| μ | 398600.4418 km³ s⁻² | WGS 84 (NGA 2014) | `constants.MU_EARTH` |
| R⊕ | 6378.137 km | WGS 84 | `constants.R_EARTH` |
| f | 1/298.257223563 | WGS 84 | `constants.FLATTENING` |
| ω⊕ | 7.292115 × 10⁻⁵ rad s⁻¹ | WGS 84 | `constants.OMEGA_EARTH` |
| J2 | −√5 C̄₂₀ = 1.0826267 × 10⁻³ | EGM96 C̄₂₀ = −0.484165371736 × 10⁻³ (Lemoine et al. 1998) | `constants.J2_EARTH` |

The same constants generate and invert every simulated observation, so their exact values do not affect any result.

## 3. Site and observations

The site is at geodetic latitude φ = 30° N, longitude 0, height 0 (`site.GENERIC_SITE`); it is not a real observatory. Its Earth-fixed position is

  x = (N + h) cos φ cos λ, y = (N + h) cos φ sin λ, z = (N(1 − e²) + h) sin φ, N = R⊕ / √(1 − e² sin² φ),

and its inertial velocity is ω⊕ ẑ × R.

The measurement is the direction of the geometric line of sight ρ = r − R at the same instant (`measurement.py`):

  α = atan2(ρ_y, ρ_x), δ = atan2(ρ_z, √(ρ_x² + ρ_y²)),

with partial derivatives ∂α/∂ρ = (−ρ_y, ρ_x, 0)/(ρ_x² + ρ_y²) and ∂δ/∂ρ = (−ρ_x ρ_z, −ρ_y ρ_z, ρ_x² + ρ_y²)/(|ρ|² √(ρ_x² + ρ_y²)). Light time and aberration are ignored. Residuals in right ascension are wrapped to (−π, π] and multiplied by cos δ, so both residual components are arc lengths.

**Tracklets** (`observations.py`). A tracklet has n equally spaced observations over duration τ, centred on its own time. The reference epoch t_ref of the estimated state is the centre of the first tracklet. Noise is Gaussian with standard deviation σ in declination and in right ascension × cos δ (default σ = 1″), so σ is an arc length in both directions. The starting attributable is a least-squares quadratic fit in time to the first tracklet's α and δ (Milani et al. 2004); the likelihood then refines it.

**Truth orbits** (`scenarios.py`). Each truth orbit passes through a chosen geocentric latitude on the site's meridian at t = 0, with given a, e, i and true anomaly:

| Class | a (km) | e | i | ν | Latitude at t = 0 | Elevation | Range |
|---|---|---|---|---|---|---|---|
| LEO | R⊕ + 550 | 0.001 | 53° | 40° | 29.8° | 89° | 550 km |
| GTO | 24,400 | 0.73 | 27° | 150° | 20° | 78° | 24,732 km |
| GEO | 42,164 | 0.0002 | 0.05° | 0° | 0° | 55° | 36,764 km |

## 4. Dynamics

**Two-body (`kepler.py`).** Universal-variable solution of Kepler's problem (Vallado 2013). With r₀ = |r₀|, σ₀ = r₀·v₀/√μ, α = 2/r₀ − v₀²/μ and ψ = αχ²,

  √μ Δt = χ³ c₃(ψ) + σ₀ χ² c₂(ψ) + r₀ χ (1 − ψ c₃(ψ)),

solved for χ by Newton's method safeguarded by bisection. The bracket uses dT/dχ = r and r ≥ r_p on the conic, so |χ| ≤ √μ |Δt| / r_p. The Stumpff functions c₂, c₃ use closed forms for |ψ| ≥ 1 and a 20-term power series below. The state follows from the Lagrange coefficients f = 1 − χ²c₂/r₀, g = Δt − χ³c₃/√μ, ḟ = √μ χ (ψc₃ − 1)/(r r₀), ġ = 1 − χ²c₂/r.

The state transition matrix is the exact derivative of these expressions. χ depends on q = (r₀, σ₀, α) through Kepler's equation, so ∂χ/∂q = −(∂T/∂q)/r by the implicit function theorem. The q derivatives are then chained to (r₀, v₀) with ∂r₀/∂r₀ = r̂₀ᵀ, ∂σ₀/∂(r₀, v₀) = (v₀ᵀ, r₀ᵀ)/√μ and ∂α/∂(r₀, v₀) = (−2r₀ᵀ/r₀³, −2v₀ᵀ/μ).

**J2 (`j2.py`).** Point mass plus the J2 zonal term, potential U = −μ/r + μJ2R⊕²(3z²/r² − 1)/(2r³), acceleration −∇U with the analytic gradient, integrated with DOP853 (rtol 10⁻¹², atol 10⁻⁹ km and 10⁻¹² km s⁻¹). The variational equations Φ̇ = AΦ are integrated alongside. The Earth's axis is the inertial z axis, as in the site model.

## 5. Coordinates

All three describe the six-dimensional state at the reference epoch (`coordinates.py`).

**Attributable plus range** (Milani et al. 2004), ordered (α, δ, α̇, δ̇, ρ, ρ̇). With the unit line of sight u(α, δ),

  r = R + ρ u, v = Ṙ + ρ̇ u + ρ(α̇ ∂u/∂α + δ̇ ∂u/∂δ).

The Jacobian ∂(r, v)/∂(attributable) is analytic and does not depend on the site. Its determinant is |det| = ρ⁴ cos² δ: the position part is spherical coordinates (ρ² cos δ), and at fixed position the velocity is linear in (α̇, δ̇, ρ̇) with the same determinant.

**Equinoctial elements** (Broucke and Cefola 1972), ordered (a, h, k, p, q, λ), with h = e sin(ω + Ω), k = e cos(ω + Ω), p = tan(i/2) sin Ω, q = tan(i/2) cos Ω and mean longitude λ = M + ω + Ω. They are singular only for unbound orbits and at i = 180°. The conversion to Cartesian solves F + h cos F − k sin F = λ for the eccentric longitude F. Its Jacobian is computed by complex-step differentiation (Squire and Trapp 1998), which is exact to rounding. The determinant has a closed form:

  |det ∂(r, v)/∂(a, h, k, p, q, λ)| = 2 μ^{3/2} √a / (1 + p² + q²)².

Derivation: Delaunay variables are canonical, so ∂(r, v)/∂(l, g, h, L, G, H) has unit determinant. With L = √(μa), G = L√(1 − e²) and H = G cos i, this gives |∂(r, v)/∂(a, e, i, Ω, ω, M)| = μ^{3/2} √a e sin i / 2. The map to equinoctial elements contributes e tan(i/2)/(2 cos²(i/2)). Dividing, and using cos²(i/2) = 1/(1 + p² + q²), gives the expression above.

**Classical elements** are used only to build test and scenario orbits (`keplerian_to_cartesian`) and to give the equinoctial conversion an independent check.

## 6. Prior: the admissible region

The prior is uniform in (α, δ, α̇, δ̇, ρ, ρ̇) on the set of states whose two-body orbit is bound, has perigee radius r_p ≥ R⊕ + 100 km, and has a and e inside the class bounds (`admissible.py`; Milani et al. 2004, Tommei, Milani and Rossi 2007). The attributable directions are not bounded by the prior: the data confine them far inside any reasonable box, so a flat prior on them only adds a constant. A minimum range is not needed, because the perigee floor implies r ≥ R⊕ + 100 km.

| Class | a (km) | e | Note |
|---|---|---|---|
| any | ≤ 1.5 R_GEO = 63,246 | — | general admissible region |
| LEO | R⊕ + 200 to R⊕ + 2000 | — | |
| GTO | 20,000 to 30,000 | 0.6 to 0.8 | |
| GEO | R_GEO ± 1000 | ≤ 0.05 | R_GEO = (μ/ω⊕²)^{1/3} = 42,164.17 km |

The class boxes are choices for this study, wide around the truth orbits. They are not taken from a published classification.

**The prior is improper without a declination limit.** At fixed (α, δ, ρ), the map (α̇, δ̇, ρ̇) → v is linear with determinant ρ² cos δ. The volume of admissible states at fixed (α, δ, ρ) is therefore (volume of admissible velocities) / (ρ² cos δ), and its integral over δ diverges at the celestial poles. The posteriors here are proper because the data fix the direction to arcseconds. Drawing from the prior, which simulation-based calibration needs, requires two optional sky limits (`Region.dec_max`, `Region.el_min`):
- |δ| ≤ 60°;
- geocentric elevation ≥ 15°: the angle between the line of sight and the plane normal to the site's position vector. Above that plane the line of sight cannot pass through the Earth.

These limits constrain (α, δ) only. On the study cases they do not touch the posterior.

Being flat in these coordinates, the prior favours nearby objects. The density in (α, δ, ρ, v) is proportional to 1/(ρ² cos δ), so under the GTO class prior half of the states lie within 563 km of the site, near perigee. The calibration below therefore mostly tests GTO posteriors of nearby, fast objects.

**Closed form of the energy condition** (Milani et al. 2004). With w = α̇ ∂u/∂α + δ̇ ∂u/∂δ,

  2E = (ρ̇ + c₁)² − c₁² + η²ρ² + c₂ρ + c₃ − 2μ/|R + ρu|,

where c₁ = Ṙ·u, η² = α̇² cos²δ + δ̇², c₂ = 2Ṙ·w and c₃ = |Ṙ|². So a ≤ a_max (E ≤ −μ/2a_max) holds exactly when (ρ̇ + c₁)² ≤ W(ρ) = −μ/a_max + c₁² − η²ρ² − c₂ρ − c₃ + 2μ/|R + ρu|. With a lower bound a_min the allowed range rates at each ρ form two branches, one on each side of ρ̇ = −c₁.

## 7. Likelihood

For n observations, with whitened residuals e = ((α_obs − α) cos δ_obs, δ_obs − δ)/σ (right ascension wrapped to (−π, π]),

  log L(x) = −½|e|² − 2n log(σ√(2π))  (`likelihood.py`).

The Jacobian ∂e/∂x chains three analytic pieces: the angle partials, the first three rows of the two-body state transition matrix, and the attributable Jacobian. Propagation is batched over many states at once.

## 8. Reference posterior

The reference marginal posterior on (ρ, ρ̇) integrates out the attributable a = (α, δ, α̇, δ̇) with the Laplace approximation (`reference.py`):

  m(ρ, ρ̇) = L(â) (2π)² det(H)^{−1/2} P(admissible | ρ, ρ̇),

where â is the Gauss–Newton fit of a at fixed (ρ, ρ̇) and H = J_aᵀJ_a.

**P(admissible).** This is the probability that a ~ N(â, H⁻¹) gives an admissible state. Each constraint function (energy for the a bounds, eccentricity, perigee radius) is linearized over the attributable's spread, using central differences with steps of one posterior standard deviation, and the per-constraint probabilities are multiplied. The product is exact when one constraint is near its bound. Using the indicator at â instead gave the same total mass but cut the marginal off sharply at the boundary. Importance sampling with that grid as proposal then missed about 1.7% of the posterior on a GEO-class tracklet.

**Integration frame.** A fixed grid failed in two ways, and the doubling and importance-sampling checks caught both:
- On a 20 s LEO tracklet the posterior is a ridge 0.002 km s⁻¹ wide in ρ̇. A 32 × 32 grid caught it only where a node happened to land, and put the mean 6σ from the truth.
- With the GEO class prior the admissible range rates are two thin strips that cross the data ridge over a short stretch of range. Doubling the grid changed log Z by 4.6%.

The integration therefore follows the posterior's geometry:
1. A sweep of 2000 ranges fits (a, ρ̇) at each ρ by Gauss–Newton. A weak pseudo-observation of ρ̇ with the width of the admissible interval keeps the fit well posed; it positions the band only and does not enter m. The sweep gives the profile log-likelihood ℓ(ρ), the conditional mode ρ̇*(ρ) and its standard deviation s(ρ).
2. For each class branch, the band ρ̇*(ρ) ± 10 s(ρ) is cut to the branch's closed-form interval, widened by 2% in a. Range intervals are kept where the band is non-empty and ℓ is within 50 nats of its best value. Local maxima of ℓ are refined by bounded scalar optimization, so peaks narrower than the sweep spacing are still found (ℓ is smooth in log space even where the density underflows). Interval edges are bisected.
3. On each band, m is integrated over (ρ, z), with ρ̇ = lo(ρ) + z (hi(ρ) − lo(ρ)), z ∈ [0, 1] and Jacobian hi − lo. An adaptive quadtree splits a cell while its midpoint and corner-average mass estimates differ by more than 10⁻⁵ of the total. Cell corners lie on an integer lattice, so neighbouring cells share evaluations.

**Starting attributable.** The class branches and the screen on a both use one attributable. On long arcs of nearby objects the quadratic attributable can be off by degrees. The reference therefore first replaces it with the attributable fitted at the best point of a 200-range profile sweep (`refine_attributable_at_profile`). Without this, a 300 s LEO tracklet screened out every grid point.

**Empty branches.** A class branch can satisfy the bounds on a over a range interval while the eccentricity or perigee bound excludes every point in it. Its band then holds no mass and is skipped, recorded in `info["empty_bands"]`. The build fails only if every band is empty.

**Check by importance sampling.** In all six dimensions, (ρ, ρ̇) is drawn from the reference and a from N(â, H⁻¹). The target is L(x) 1{admissible(x)}, with the same constant as m. The mean weight then estimates the normalizer without the Laplace step, and the weighted moments check the (ρ, ρ̇) marginal.

## 9. Samplers and diagnostics

All samplers take a vectorized log density, so a batch of proposals costs one call (`samplers.py`). A proposal outside the support (log density −∞) is rejected. NaN or +∞ from the density, or a starting point outside the support, raises an error. Adaptation runs only during warmup. The kept draws therefore come from a fixed Markov kernel, so standard MCMC theory applies to them without the conditions that continual adaptation needs.

**Delayed-rejection adaptive Metropolis** (Haario et al. 2006). Several independent chains, each with its own proposal.
- Stage one proposes y₁ ~ N(x, C₁), with C₁ = s_d (C + ε diag C₀), s_d = 2.4²/d, ε = 10⁻⁶. C₀ is the user's guess of the target covariance, and C is the chain's running covariance.
- When stage one rejects, stage two proposes y₂ ~ N(x, γ² C₁) with γ = 0.2, accepted with probability

  α₂ = min{1, π(y₂) q₁(y₂, y₁) [1 − α₁(y₂, y₁)] / (π(x) q₁(x, y₁) [1 − α₁(x, y₁)])}

  (Mira 2001; the second-stage proposal is symmetric, so it cancels).
- Deviations from Haario et al. are this repository's choices:
  - The regularization ε diag C₀ replaces ε I, so that it is invariant to the units of each coordinate.
  - Warmup has two windows. The second restarts the covariance estimate at half warmup, so the transient from the starting point is forgotten. Each window waits for t₀ = max(2d, warmup/20) states before its estimate replaces the proposal.
  - γ = 0.2 is a choice, not taken from the paper.

**Affine-invariant ensemble sampler** (Goodman and Weare 2010).
- The stretch move with a = 2: Y = X_j + z (X_k − X_j), z ~ g(z) ∝ z^{−1/2} on [1/a, a], drawn by inversion as z = ((a − 1)u + 1)²/a. It is accepted with probability min{1, z^{d−1} π(Y)/π(X_k)}.
- Each iteration splits the walkers at random into two halves. Each half moves with partners from the other half, so a half is one batch of evaluations (Foreman-Mackey et al. 2013).
- At least 2d walkers are required, and they must span all d dimensions.

**Parallel tempering** (Geyer 1991; Earl and Deem 2005) over DRAM.
- Targets p(x) L(x)^β for 1 = β₀ > … > β_{K−1} > 0, evenly spaced in log β. Only the likelihood is tempered when the prior is given separately, so every temperature stays inside the prior's support. The likelihood is evaluated only where the prior is finite.
- Each temperature adapts its own proposal. After every local move, neighbours (k, k+1) swap with probability min{1, exp[(β_k − β_{k+1})(log L_{k+1} − log L_k)]}. Even pairs are tried on even iterations and odd pairs on odd ones, the deterministic even-odd order of Syed et al. (2022).
- The log likelihood at every temperature is kept, for later use in evidence estimates.

**Diagnostics** (`diagnostics.py`), after Vehtari et al. (2021).
- R-hat is the larger of the rank-normalized split R-hat and the same computed on |x − median|. The folded value catches chains that agree in location but not in scale.
- Bulk ESS is the ESS of the rank-normalized split chains, and tail ESS the smaller ESS of the 5% and 95% quantile indicators.
- The ESS uses the multi-chain autocorrelation, Geyer's initial positive and monotone sequences, and the capping at S log₁₀ S, as in the Stan implementation the paper describes. The MCSE of a mean uses the ESS of the split chains without rank normalization.
- Walkers of the ensemble sampler are treated as chains. They are not independent, which makes their R-hat run slightly high for a given run length.

**Test targets** (`targets.py`).
- A 6-D Gaussian with standard deviations from 0.01 to 100 and correlations up to 0.95.
- The banana of Haario, Saksman and Tamminen (1999): x ~ N(0, diag(s₁², 1, …)), y₂ = x₂ + b(x₁² − s₁²), with s₁ = 10. The map has unit Jacobian. Mean zero; Var y₁ = s₁², Var y₂ = 1 + 2b²s₁⁴ (since Var x₁² = 2s₁⁴); all covariances zero, because Cov(y₁, y₂) = b E[x₁³] = 0. Here b = 0.03 (Var y₂ = 19) and b = 0.1 (Var y₂ = 201) are this repository's choices.
- A mixture of two unit Gaussians 10 standard deviations apart, with weights 0.3 and 0.7.
- Each target has an exact sampler, and the tests check the stated moments and densities against it.

## 10. Samplers on the orbit posterior, and their calibration

**Target** (`posterior.py`). π(x) ∝ L(x) 1{x admissible}, flat in x. This is the target the reference posterior integrates, with the attributable kept as a sampled variable instead of being integrated by the Laplace step. The likelihood is evaluated only inside the region. Parallel tempering tempers the likelihood only, so every temperature stays inside the region. The samplers work in u = (x − c)/s, with c and s taken from the starting points:
- for the attributable, s comes from its conditional covariance;
- for ρ and ρ̇, s is the spread of the starts.

**Starting points** use no information from the reference posterior.
1. A profile fit on 400 ranges gives the range-rate ridge ρ̇*(ρ), its conditional sd s(ρ) and the profile log-likelihood ℓ(ρ). The band ρ̇* ± 3s is cut to each class branch (as in §8).
2. The sweep runs twice. The second pass places the branches with the attributable fitted at each range. For nearby, fast objects the quadratic attributable is off by degrees: a GTO object near perigee 400 km away can cross more than a radian of sky in 120 s.
3. Grid cells are drawn with probability ∝ exp(0.1 (ℓ − max ℓ)) × band width. ρ is jittered within the cell, ρ̇ is drawn uniformly in the band, and the attributable is fitted there and perturbed by its conditional covariance. Inadmissible points are redrawn.

With the tempering, the starts are wider than the posterior where the data set its width. On the three study cases the class region confines the range, so the starts cover about the same stretch of ridge as the posterior.

**Comparison with the reference.** The draws' ρ and ρ̇ are binned at the reference deciles. In each bin, the sampler's fraction minus the reference probability is divided by the Monte Carlo standard error of that fraction. The MCSE comes from the ESS of the indicator chain. The mean and variance are compared the same way. All 24 z-scores must be below 4.

**Simulation-based calibration** (Talts et al. 2018; `calibration.py`, `scripts/calibrate_samplers.py`).
- Each replicate draws x̃ exactly from the class prior with the sky limits of §6 and simulates one tracklet of 10 angles at 1″: 20 s for LEO, 120 s for GTO and GEO. It runs the sampler from scratch on that posterior and records, for each coordinate, the rank of x̃ among 99 draws spread evenly through the run. Right ascension is compared on the circle.
- If the sampler is exact, each rank is uniform on {0, …, 99}. Ranks are pooled into 10 bins and tested by χ² with 9 degrees of freedom. A sampler passes for a class when all six p-values exceed 0.01/6 (Bonferroni over the coordinates) and no replicate failed.
- Exact prior draws use rejection. Since the prior density in (α, δ, ρ, v) is proportional to 1/(ρ² cos δ):
  - proposals are uniform in α ∈ [0, 2π), |δ| ≤ δ_max and ρ ∈ [r_min − |R|, r_max + |R|];
  - v is uniform in the speed shell [v_lo, v_hi], from vis-viva at the extreme radius and semi-major axis;
  - a proposal is accepted with probability ρ_lo² cos δ_max / (ρ² cos δ), if admissible.
  - A test compares these draws with brute-force rejection from a box in x.

## 11. Approximations

All are compared with the reference through their (ρ, ρ̇) marginals (`approximations.py`). The Gaussians are also compared in all six dimensions.

**Batch least squares and the Laplace approximation.**
- Levenberg–Marquardt on the whitened residuals, in attributable coordinates, with damping relative to diag(JᵀJ). It starts from the best point of a profile sweep over the region's box. A fit that does not converge is reported as such, not raised.
- The maximum-likelihood state does not depend on the coordinates. What does is the set in which the uncertainty is taken to be Gaussian: N(q̂, (J_qᵀJ_q)⁻¹), with J_q = J_x ∂x/∂q, in attributable, Cartesian or equinoctial q. The prior is ignored, as in ordinary batch orbit determination, so on short arcs the fit can lie outside the region. An unbound fit has no equinoctial elements, and then that approximation does not exist.
- Numerics. The variances span about 16 orders of magnitude (km² in range, rad² in angles), and in equinoctial elements the covariance's condition number reaches 10²⁰, beyond double precision.
  - The Gaussian is therefore kept as a factor, L_q = (∂q/∂x) L_x, with L_x L_xᵀ = H⁻¹ obtained from the Cholesky factor of D⁻¹HD⁻¹, D = diag(H)^½.
  - Forming the covariance or factoring it directly lost the small directions. A test that shrinks the Gaussian by 10⁻⁵ came out 4% (attributable) and 11% (equinoctial) off in the angle-rate spreads.
  - With the factor, the shrunk Gaussians agree with N(x̂, H⁻¹) in every coordinate set to within 3%.
- At full size the equinoctial Gaussian is not a numerical artifact but a strongly non-Gaussian density in x. On a 20 s LEO tracklet it spreads the declination to 0.13 rad, against 2 × 10⁻⁶ rad in the other two sets.
  - The angles stay tight only through cancellation between large element changes, and the curvature of the map undoes it.
  - The excess vanishes as the Gaussian is shrunk (ratios 4.9, 1.10, 1.00, 1.00 at scales 10⁻³ to 10⁻⁶), as a second-order effect should.

**Admissible-region Gaussian mixture** (after DeMars and Jah 2013).
- The approximation is a uniform density on the admissible (ρ, ρ̇) set at a fixed attributable (the one from the profile sweep).
- The set's extent is found on a 400 × 400 scan of the region's box. A 40 × 40 lattice of cells then covers the extent, and is scanned 10 times finer to find the admissible fraction of each cell.
- Each cell with admissible area gets a component at its centre, with standard deviations half the cell size; the ripple of such a lattice is about 1%. Its weight is proportional to the admissible area.
- Its attributable part is the conditional fit â at the centre. Inside the cell the attributable moves with (ρ, ρ̇) as the linearized conditional fit says, with B = −(J_aᵀJ_a)⁻¹J_aᵀJ_ρρ̇. The component covariance is therefore [[H⁻¹ + B S Bᵀ, B S], [S Bᵀ, S]], with S the (ρ, ρ̇) block.
- This departs from DeMars and Jah (2013), who use one attributable Gaussian, from the tracklet, for every component.
- The cross term matters. Without it, the truth on a LEO tracklet lies thousands of χ² units outside its own component: the data fix the attributable far more tightly than a 50 km cell implies. An earlier version of this repository left the term out, and its mixture then covered the truth in 0–4% of 100 LEO noise realizations at each length.
- A later tracklet updates each component by Gauss–Newton on the MAP objective ½|e|² + ½(x − m)ᵀP⁻¹(x − m). The posterior covariance is (JᵀJ + P⁻¹)⁻¹, and the weight is multiplied by the Laplace evidence. Both are exact for a linear model, and the test checks them against the Kalman update.

**Importance sampling from the region.**
- (ρ, ρ̇) is drawn uniformly over the region's box, then the attributable from N(â, H⁻¹) of its conditional fit. The target is L(x) 1{admissible}.
- Draws that fail the closed-form screen on a (class bounds widened by 2%, at the starting attributable) get weight zero without a fit, the same cut the reference makes.

**KL divergence on a grid.** KL(reference ‖ approximation) between histograms on a 60 × 60 grid over the reference mean ± 6 sd.
- Reference masses use 4 × 4 points per cell. Approximation masses are the fraction of its draws in each bin.
- Draws without a state, or off the grid, count in the total but in no bin. Every bin gets half a pseudo-draw, so the result is at most about log(2N).
- Binning can only lower a KL divergence. Monte Carlo noise adds a floor, measured by applying the same estimator to the reference's own exact draws: about 0.005–0.01 for 400,000 draws. Results are quoted with that floor.

**KL divergence in six dimensions.** KL(p ‖ g) = E_p[log L(x) − log Z − log g_x(x)], averaged over reference draws x (range and range rate from the reference, the attributable from its conditional fit), with Z the reference's normalizer. Draws outside the region are dropped.
- g_x is the Gaussian's density carried into attributable coordinates: log g_x(x) = log N(q(x); q̂, L_q L_qᵀ) + log |det ∂q/∂x|, using the factor L_q above and the Jacobian determinants of §5. A state with no image in q (an unbound orbit in equinoctial elements) has g_x = 0.
- KL divergence does not depend on the coordinates it is computed in, so this measure does not favour the chart of the (ρ, ρ̇) marginal. A test checks that the three densities agree for a shrunk Gaussian, where the maps are linear.
- The Monte Carlo standard error is reported with each value.

## 12. Studies

Each script in `scripts/` states its design in its docstring and writes `results/<study>/summary.md`; `make_summary.py` joins them into `results/summary.md`. Choices common to several studies:
- **Durations.** 10–160 s for LEO, which crosses the sky in minutes; 30–600 s for GTO and GEO.
- **Shared references.** Reference posteriors are shared between studies through a cache keyed on `reference.REFERENCE_VERSION`.
- **Cramér–Rao bound.** In the range study it is (JᵀJ)⁻¹ at the truth, for all six coordinates.
- **Two-tracklet modes** come from multistart least squares on both tracklets: 100 starts drawn from the first tracklet's posterior, the best converged fit per revolution number, and Laplace weights over the optima inside the region.
  - A long tempering run is not used as the reference. Run with 24 temperatures down to β = 10⁻¹⁰, it left whole replicas at a local optimum near the region's edge, χ² 10⁵ above the best fit. That run is not kept.
  - The noise at which the second-best optimum would hold 1% of the mass is σ* = σ₀ (Δχ²/2 ln 100)^½, with Δχ² computed at the case's noise σ₀. χ² scales as 1/σ², and the ratio of Laplace volumes is ignored.
- **Coverage is frequentist:** a fixed truth with repeated noise. A Laplace approximation that does not exist (no equinoctial elements for an unbound fit) counts as a miss and is reported separately.
