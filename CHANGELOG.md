# Changelog

Since version 0.3 we provide a detailed changelog. The first section summarises what
each minor release adds since the previous one; it is written at `a.b.0` and not revisited
for the patch releases that follow, so anything landing in `a.b.1` and later is picked up
by the highlights of `a.(b+1)`. The second section lists the individual changes that went
into every version.

## Release highlights

### 0.7

The main update is the inclusion of two-point GG covariance matrices that take care of
the footprint. This also required speeding up the NNNN estimators, which is also included here.
Besides, there are a few bug fixes and minor changes in the API.

* `GGCovariance`, computing the Gaussian covariance matrix of shear 2pt-statistics (as well
as integrated statistics thereof such as pure-mode CFs, Map2 and COSEBIs) using the discrete
formalism of [Schneider et al. 2002](https://doi.org/10.1051/0004-6361:20021341). This makes use
of the pairs/triplets/quadruplet counts within the survey footprint.
* Some extensions & speedups to the NNNN estimators: The DoubleTree now also runs on the full
sky, and the Tree accumulates the multipoles for batches of galaxies. We further sped up the
conversion to real space.
* `Direct_Map3Unequal` gained a `Tree` method and now applies `multicountcorr`, which it ignored
before.
* Fixes in the multiple-counting corrections (all Tree/DoubleTree estimators for cells holding
several galaxies, Discrete/Tree for tomographic GGG with z2 != z3), as well as overflow errors 
for finely binned correlation functions
* For multiscale third-order statistics (GGG, NGG), the radii now follow the apertures in the
order of the name: the entry (R1, R2, R3) holds what (R2, R3, R1) held before.
* Removed the `tree_redges` argument, make `multihash_bundle` take the more general `wpowers`
instead of `w2field`.

### 0.6

Mix of new features, optimisations, and test updates. Main new feature includes the 
creation of full-sky aperture mass maps given a shape catalog. Most of the smaller 
commits constitute some minor bugs that were uncovered by the new tests which now 
cover nearly the whole package.

* `SphericalMap`, computing complex-valued aperture mass map on a healpix grid together 
with aperture coverage and normalisation maps.
* The spherical multihash has been ported to C where it has also been parallelised.
* The memory traffic in the same-resolution accumulation stage of the GGG estimator 
has been strongly reduced. While for a coarse binning and no tomography this barely 
matters, this yields a >50% speedup for a stage-IV like setup
* `npcf_norm` now holds the multiplet count of its bin for every multipole-based 
correlator and geometry.
* The fast-tier test suite has been strongly expanded to now cover nearly all of the 
package.

### 0.5

Mainly presentation updates with a few minor code changes covering certain edge cases and 
more graceful error handling. The README was heavily rewritten to reflect the current status 
of the codebase. In particular, it features the main figures from the testsuite and from the 
newly added scaling test.

* Default build does not use `-ffast-math` to be IEEE-safe. Slightly increased performance via 
`-ffast-math` still available behind `ORPHEUS_FAST_MATH=1`
* Allocation failures on the C side raise `MemoryError` rather than segfaulting
* `autoset_tree` and the discrete spatial hash size themselves from the catalog
* Performed benchmarking tests of GGG and added main results to README
* The package root exports only orpheus' own names


### 0.4

Validation and correctness. The estimators are now checked end to end against a shear
field whose correlation functions and aperture statistics are known in closed form, which
turned up a number of bugs and pinned down the accuracy each configuration reaches.

* A two-tier test suite comparing every correlator against closed-form expressions, with
  the error budget setting its tolerances written up in
  `docs/source/notes/analytic_shear_field.pdf`
* `apodization`, which selects the window applied to the multipoles before the transform
  to real space
* Fixes to the third-order edge correction, the multiple-counting corrections of the GGGG
  and GNNN kernels, a data race in discrete GGGG, and the `NGCorrelation` flat2d sign

### 0.3

Estimation of second-, third- and fourth-order correlation functions of scalar
and spin-2 fields, aimed at weak lensing. The N>2 correlators are computed
through a multipole decomposition, where the heavy lifting is carried out by
parallelised C kernels.

* Second order: `NNCorrelation`, `GGCorrelation`, `NGCorrelation`
* Third order: `NNNCorrelation`, `GGGCorrelation`, `GNNCorrelation`,
  `NGGCorrelation`
* Fourth order: `NNNNCorrelation_NoTomo`, `GGGGCorrelation_NoTomo`,
  `GNNNCorrelation_NoTomo`
* Direct aperture-mass statistics: `Direct_MapnEqual`, `Direct_NapnEqual`,
  `Direct_Map3Unequal`
* Flat and curved-sky geometries, tomographic binning, and the `Discrete`,
  `Tree`, `BaseTree` and `DoubleTree` approximation schemes

## Detailed changelog (*mainly updated by claude*)

### 0.7.1 — 2026-12-08

#### Fixed

* **The mixed `'3dbox'` estimators normalised the shape vertices by the position sample**
  ([#10](https://github.com/lporth93/orpheus/issues/10)). `GNNCorrelation` and `NGGCorrelation`
  divide by the random triplet count RRR rescaled to the sample at each vertex, but took the
  position factor `f = W_D/W_R` for the shape vertex of GNN and for both shape legs of NGG as
  well. Whenever shapes and positions are different samples, the GNN result was therefore
  multiplied by `W_S/W_D` of its shape bin and the NGG result by `W_S/W_D` of each of its two
  shape bins, and both depended on the overall scale of the shape and position weights.
  The shape vertices now take `fS = W_S/W_R`, so the normalisation is the expected number of
  shape-position triplets. Results with positions = shapes (`cat_lens=None`) and the 2pt
  `NGCorrelation` were not affected. Rescaling the shape, position or random weights now leaves
  the npcf unchanged (`test_slab_does_not_depend_on_the_weight_scale_of_a_sample`).

### 0.7.0 — 2026-12-07

#### Changed — please read before upgrading

* **`NNCorrelation` defaults to `shuffle_pix=0`**, the centre of mass of each cell, like all
  other correlators; it used random cell centres. A clustering estimate divides the pairs by
  those of the randoms, and with the same cell centres the binning of both shifts alike. Pass
  `shuffle_pix=1` for counts on narrow bins that nothing normalises: on log bins of width 0.025
  the centres of mass put the separations of the cells on the lattice of the pixels, and the
  pair counts of the tutorial catalog scatter by 3.5% from one bin to the next, against 0.07%
  with random centres. The covariance module measures its multiplets with `shuffle_pix=1`.
* **`tree_redges` is no longer an argument** of `BinnedNPCF` or `DirectEstimator`. The radii
  at which the tree changes resolution are always `rmin_pixsize*tree_resos`. A hand-given
  ladder never survived construction anyway (see 0.5.2), so no result changes.
* **Arguments are validated at construction.** `BinnedNPCF` rejects non-positive `min_sep`,
  `binsize`, `nbinsr` or `rmin_pixsize`, `max_sep <= min_sep`, `binsize` and `nbinsr` given
  together, `nmaxs < 0`, `nbinsphi < 1`, `shuffle_pix` outside 0-3, and `tree_resos` that do
  not double from level to level. `GGGCorrelation` requires `n_cfs=4`. `GGGCorrelation` and
  `NNNNCorrelation_NoTomo` refuse an unsupported curved-sky method in `__init__` rather than
  in `process()`. `Catalog` rejects non-finite positions, weights and tracers, a Dec beyond
  ±90 deg and tracers of the wrong length, and accepts positions in `'arcsec'`.
  `gen_cat_patchindices` checks `method` before converting the catalog.
* **`Catalog.multihash_bundle` takes `wpowers` instead of `w2field`.** With `wpowers=2` or `3`
  the bundle holds per object the sums over its galaxies of `w**2` (and `w**3`) as
  `wpow_resos` and, for shear catalogs, of `(we)**2`, `|we|**2` (and `(we)**3`,
  `(we)**2 (we)*`) as `wepow_resos`, which `build_catalog_struct` passes on to C. `w2field`,
  the bundle key `red_weightsq` and `MultiresoCatalog.weightsq_resos` are gone, and
  `NNNCorrelation(base_weightsq=True)` reads the summed squared weights from `wpow_resos`
  through `BinningParams.base_weightsq`. For a shear catalog `w2field` had reduced `weight**2`
  as a field and so held the sum of `w**3` on the reduced levels; no kernel read it.
  `SpinTracerCatalog.reduce` lost its `w2field` for the same reason and returns only the two
  shear components as fields.

#### Added

* **The covariance module, `GGCovariance` and `GGCovarianceNoTomo`.** Gaussian covariance of
  the shear 2PCF from pair, triplet and quadruplet counts (S+02), either measured on a
  catalog, idealised Poisson counts or the continuum limit, with the integrals in
  `orpheus/src/cov_postq.c`. Both classes are exported from the package root, and
  `GGCovariance.get_cov_terms` returns the shape-noise, mixed and sample-variance terms
  of each covariance block. Coming from the `covariance` branch, twenty-seven things changed on
  the way in:
  * The measured pair counts were twice the ordered pair counts. `GGCorrelation.norm`
    already holds both orders of every pair, and the module doubled it again, which halved
    the shape noise and quartered the mixed and cosmic-variance terms of every covariance
    built from measured pairs.
  * The quadruplet density divided out the angular normalisation `2*pi/nbinsphi**2` that
    `NNNNCorrelation_NoTomo.npcf` lost in 0.5.2. On main it would have scaled the measured
    quadruplet density, and with it the cosmic-variance terms, by that factor.
  * The shape noise of a pair of distinct tomographic bins was twice too large: its pairs
    are now double counted like the ordered pairs within one bin.
  * The tomographic xi_+ xi_- sample variance took xi_+ from one link of each Wick contraction
    and xi_- from the other only. Where the links join different bins, e.g. xi^00 and xi^11 for
    the cross pair (0, 1), both assignments enter alike; before, Cov_pm of the cross pairs
    depended on which bin was labelled first, by up to 67% for two bins of different xi. In the
    tutorial the mocks exceeded the noiseless COSEBI B-modes of the pair (0, 1) by 4-29%,
    which now agree as well as those of the auto pairs; their E-modes moved by 0.4% at most.
  * Given `nbar_ref`, the idealised multiplets and the constant quadruplet density of
    `'frompairs'` are built at `nbar_ref` rather than at the first per-bin density, so they
    share the reference the tomographic terms are rescaled from.
  * For a xi given as a plain callable, without the knots of an interpolator, the mixed term
    tabulated xi only from the smallest bin upwards and dropped every triplet whose third
    side is shorter, e.g. to 0.56 of its value in the first of 8 bins over 2-60 arcmin. It
    now starts the table below the shortest third side, 2 theta_min sin(phi_min/2) on the
    diagonal. Starting it where the sample-variance kernels do, as this branch first did,
    still dropped the shortest sides for theta_min below about 2 arcmin with the default
    `phi_grid`, e.g. the diagonal of q_++, q_-- and q_+- 29%, 88% and 67% low for theta_min =
    0.5 arcmin and 128 angular bins. The continuum mixed term, whose angular nodes start at
    phi = 0, had the same floor, e.g. 9%, 46% and 6.5% off for theta_min = 0.5 arcmin and
    still 6% for q_-- at 2 arcmin. Its table now starts below its shortest nonzero third side,
    and the tomographic continuum tabulates xi for the mixed terms apart from the r-terms.
  * The idealised pair and triplet counts and the radial weights of the r-terms took the
    measure of an angular bin as `theta*dtheta` at its centre rather than the annulus
    `(theta_max**2 - theta_min**2)/2`, which put the shape noise 0.55% high for 24 log bins over
    2-300 arcmin. The quadruplet density now divides by the exact annuli as well
    (R. Reischke), which lowers it by cosh(dlnt/2)^-3, 0.4% for the default bins of 0.1 and 6%
    for bins of 0.4 in ln theta.
  * In the continuum limit the sample-variance r-terms were evaluated at the bin centres
    while the mixed term and the shape noise are bin averages, which put the xi+xi- sample
    variance up to 30% off at large theta for 24 log bins over 2-300 arcmin.
    The continuum r-terms of both classes now average them over log sub-bins no
    wider than `dlnt_target=0.05`.
  * The pairs, triplets and quadruplets were measured on flat patches of the catalog,
    although GG, GGG and NNNN all run on the sphere. They are now measured on the full
    sphere in one DoubleTree pass, and the flat patches are gone. For 20k uniform galaxies on
    5x5 deg without tree levels, the quadruplet counts on four flat patches were up to 0.35%
    off brute force, on the sphere they agree to 1e-15. A flat catalog, `geometry='flat2d'`,
    is measured as it is.
  * The `catalog` dict also carried the settings of the measurements. It now holds only
    `ra`, `dec` and `weight`, while `path_save`, `nmaxs`, `geometry`, `rmin_pixsize`,
    `tree_resos`, `tree_method`, `shuffle_pix`, `memory_bound` and `verbosity` are
    parameters of the classes. `set_orpheus_instances` builds the
    catalog and correlators of a run, and `computeDiscrete` measures each multiplet with
    them. The pairs and triplets are counted by `NNCorrelation` and `NNNCorrelation` on the
    scalar catalog of the quadruplets rather than by the norms of `GGCorrelation` and
    `GGGCorrelation`, which also computed the discarded shear multipoles; for unit weights
    the counts are bitwise the same. `area`, and `nbar` for idealised, continuous or
    frompairs multiplets, are checked once at construction instead of in each method.
  * With weights, the galaxy that both pairs of the mixed term share enters with `w**2`, and
    both galaxies of a shape-noise pair do. The measured triplets carried `w_i w_j w_k`, and
    the idealised and continuum mixed terms `<w>**3`, so the mixed term was not even
    invariant under a common scale of the weights, and the discrete shape noise relied on
    `weights_mean` and `weights_std`, which the OneCovariance wrapper set to 1 and 0. The
    triplets are now measured with `NNNCorrelation(base_weightsq=True)`, the pairs of squared
    weights `pairs_wsq` alongside the pairs give the shape noise
    `sigma_eps**4 sum(w_i**2 w_j**2) / N_p**2`, and the idealised triplets and the continuum
    mixed term carry `<w**2> <w>**2`. For weights normalised to a mean of 1 with a spread of
    0.29 the mixed term was about 8% low and the shape noise of the wrapper about 15% low.
  * The file name of a cached multiplet hashes the catalog and the whole correlator setup.
    It used to leave out `area`, on which the cached quadruplet density depends, so a run
    with a different `area` on the same catalog reloaded a stale density. Caches of earlier
    versions are measured again. With
    `store_multiplets=False` nothing is written, and a cache from an earlier run is no longer
    deleted when it is loaded. Its `.npz` file can be passed as `pairs`, `triplets` or
    `quadruplets`, which restores the measured bin centres and `pairs_wsq` as a cache hit
    does; a tensor alone keeps the nominal centres.
  * `triplet_oversample` split each log bin into linear sub-bins, while `NNNCorrelation`
    measures log-uniform ones, so the interior sub-bin edges were up to 0.5% off for 24 bins
    over 2-300 arcmin with 5 sub-bins. This only reached the idealised triplets and the
    fallback centres of empty bins, and the idealised mixed term converges to the same value
    for both subdivisions. The sub-bins are now log-uniform.
  * The mixed term took w xi(r_jk) of each triplet bin at the bin centre, although in the bins
    next to phi = 0 on the diagonal the third side r_jk runs from almost zero to twice its
    value at the centre, where xi is steep. For the 512 bins over 2-300 arcmin and 128 angular
    bins of the tutorial, the COSEBI variance of the idealised mixed term was 0.3-7.7% low for
    n = 1-20 with a spurious B/E of -0.6 to -4.9%, and the B-mode variance of the measured mixed
    term up to 15 times below the mocks at n = 20. `triplet_term_reduce` now integrates w xi
    over 3 sub-nodes of each radial bin and 4096 angles (`TRIPLET_SUBNODES`), which puts the
    idealised term within 0.04% of the continuum limit and the measured one within 4% (E) and
    11% (B) of the mocks. The mixed terms of the
    tutorial take about 40 s for it instead of 3 s, as the tomographic classes reduce the
    triplets once per weight and xi rather than once per pair of bin pairs, 9 instead of 42
    reductions for two bins.
  * The radial bins of a quadruplet density measured on the catalog defaulted to the xi_pm
    bins, and the quadruplet integral, which reads the density out to the largest separation
    between the pairs and sets it to zero above its grid, lost every quadruplet beyond the
    largest xi_pm bin in Cov_pp. The default grid now spans the first xi_pm edge to
    `Catalog.max_separation` in an even number of log bins of width `q_binsize=0.1`, holds the
    density at the first bin below it and warns if a grid starts above the first xi_pm edge or
    ends before `phi_grid`, whose default now ends where the quadruplets end, and otherwise at
    1e4 arcmin. Between its radial bins a measured density is interpolated with Catmull-Rom
    splines in log theta, `q_interpolation='cubic'`, linear in the first and the last
    interval, rather than linearly, between the knot values whose interpolant has the bin
    means m, m_i - c (m_(i+1) - 2 m_i + m_(i-1)) with c = 1/24, or 1/8 for `'linear'`. A radial
    bin with fewer than `q_count_min=1000` idealised quadruplets per angular resolution cell
    takes the density of the smallest aligned block of 2^l bins per radial axis that holds as
    many measured ones (`quadruplets_merge_sparse`). A density tensor that is passed is
    interpolated between its values as they are, and the cached file keeps the measured
    density. In the tutorial the mocks over the prediction of the noiseless COSEBI B-mode
    variance of the auto bin pairs at n >= 12 rise from 0.61-0.72 to 0.84-0.94, with the
    E-modes within 1%.
  * `q_richardson=True` extrapolates a measured density to vanishing radial bin width, as
    (4 q - q_2)/3 of the knot values of q and of the same counts on pairs of merged bins, after
    the `quad_richardson` of R. Reischke in OneCovariance. Its order 2 is empirical and
    overcorrects the B-modes of the tutorial at high n, so it defaults to `False`.
  * Count tensors read from a file are shared by all instances that hold them, so further
    instances on the cached multiplets of the tutorial start in 0.1 s instead of 40-52 s.
  * `method_quadruplets='frompairs'` multiplied the pair-count suppressions of the three legs
    from the base galaxy, s(phi) s(theta1) s(|x_l - x_i|). For two pairs far apart this counts
    the window at their separation twice and misses the deficit of the second pair. The
    density is now s(phi) s(theta1) s(theta2), the suppressions of the two pairs and of their
    separation. Against a Monte Carlo of the exact window on 100 deg^2 footprints the xi_+ xi_+
    cosmic variance at 2 arcmin moved from 6-16% to below 1.5% off, and the xi_- xi_- part
    of Cov_pp from 26-40% to below 0.5% off. Any separable density degrades once theta
    approaches the narrowest extent of the footprint, e.g. 20-50% off at 100 arcmin on a
    2x50 deg strip. Without `spl_suppression_ww`, an instance with a `catalog` measures the
    suppression on its pairs in the radial bins of the quadruplet density, by default those of a
    measured density, instead of raising.
  * `subbin`, which interpolated a covariance to finer xi_pm bins and recomputed a band around
    the diagonal on them, is gone, with `xipm_nbinstarget` of `cov_of_statistic` and the band
    `pair_mask` of `get_all_rterms`. The covariance on the 512 fine bins of the tutorial is
    computed directly. The accessor `get_pairs` is gone as well; the counts are the attributes
    `pairs` and `triplets`.
  * `cov_of_statistic` took the width of a log bin as `theta*(exp(binsize)-1)`, which holds
    only for `theta` at the lower edge. At the bin centre it is `exp(binsize/2)` too wide, so
    the Map2 and COSEBI weights came out that much too large and their covariances
    `exp(binsize)` too large, in both classes, e.g. 28% for 20 log bins over
    2-300 arcmin and still 1.2% for 512 bins over 0.5-250 arcmin. The weights now take the
    widths of the xi_pm bins. The pure-mode correlation functions were not affected.
  * The tomographic bin pairs are `n_tomopairs` and `tomopairs_list` instead of `n_bp` and
    `bp_list`. `smooth_rterms`, which ratio-smoothed the discrete r-terms against their
    continuum limit, is gone, as it shifted the COSEBI covariance by 3-16% rather than only
    removing the stripes. `cov_of_statistic` returns the weights of the statistic with
    `return_weights=True`, formerly the private `_return_weights`.
  * `t_rmin_pixsize`, `t_tree_resos`, `q_rmin_pixsize` and `q_tree_resos` set the tree of the
    triplet and the quadruplet measurement apart from the one of the pairs, to which they
    default except `q_tree_resos`, which defaults to `(0., 0.5, 1., 2., 4., 8., 16.)`. The
    cache hashes the tree of the multiplet it holds, so the pairs and triplets keep their file
    names and the quadruplets of the default setup are measured anew. For unit weights the
    pairs of squared weights are the pairs and no longer counted in a second pass.
  * The continuum mixed term (`continuous_q_tomo`) runs in parallel over theta_1 with
    precomputed trigonometry, bitwise as before and 23-30 times faster on 16 threads. With
    `verbosity >= 1` the classes print numbered steps with the time each one took.
  * The methods of `GGCovariance` carried a `_tomo` suffix, while the names it inherited without
    one computed the covariance of the first bin pair alone. They now share the names of
    `GGCovarianceNoTomo`: `get_cov_xipm`, `get_cov_terms`, `get_cov_pp`, `get_cov_mm`,
    `get_cov_pm`, `getD`, `getqpp`, `getqmm`, `getqpm`, `get_all_rterms` and `cov_of_statistic`.
    In the continuum limit they integrate the terms when these are first needed, so
    `get_continuous_tomo_c` is gone. The getters of a single bin pair, `getrp0` ...
    `getrpm` and the `_continuous` and `_discrete` getters, raise on `GGCovariance`.
  * The triplets and the quadruplet density are kept as the real Fourier coefficients 1,
    cos(n phi), sin(n phi) of their angles up to `t_nmaxs` and `q_nmaxs`, which default to
    `nmaxs`, instead of on angular bins, so `phi_centers`, `phi_edges`, `q_phi_centers` and
    `q_phi_edges` are gone. The measured multipoles become these coefficients directly and
    reproduce the binned 3PCF and 4PCF at the bin centres to 1e-15. A tensor that is passed
    holds coefficients and sets `t_nmaxs` or `q_nmaxs` from its shape, and
    `get_triplets(phis, bins)` and `get_quadruplets(phis, bins)` give them at the angles `phis`.
    The density of the tutorial takes 3.9 GB at `q_nmaxs=20` instead of 37.7 GB on 128 angular
    bins. The sample-variance integral summed xi_a q xi_b times the angular weight over the
    whole (varphi1, varphi2) grid of every pair of radial nodes. As each weight is a sum of
    products of a factor of either pair, `quadruplet_sva_integrate` now projects the varphi sums
    of each pair onto the Fourier modes of the density and the radial knots it reaches and
    contracts them with the density at phi (following R. Reischke), with the idealised
    densities as the constant mode times their separable suppression. It no longer grows with
    the product of the varphi grids, 21x faster for a density tensor with 1024 nodes each and
    1 bin, 47x for 6 bins and 300-390x for the constant and separable densities. Its threads
    share the density slice and split the columns of the outputs, so that the memory no longer
    grows with the threads, 6 GB in all instead of 9 GB per thread for 6 bins on 512 bins, and the
    r-terms are the same to the last bit for any number of threads; `v2_block` and `nr_block`,
    which bounded the memory of the old kernel, are gone. The varphi grids converge as the
    inverse square of their nodes and are now cheap to refine: 2048 nodes each put the sample
    variance of the 6 bins of KiDS-Legacy within 4e-5 of its limit, in units of the variances.
    No angular interpolation enters, whose linear form between angular bins damped multipole n
    by sinc^2(pi n/n_phi), 8% at n = 20 on 128 bins. On the 512 bins of the tutorial the
    integral takes about 450 s on 48 threads at the default `q_nmaxs=30`, where the B-mode
    sample variance of the COSEBIs at n >= 12 is within 1-2% of its value at 40. The mixed term
    integrates the triplets on 4096 angles and agrees with the 512 angular bins times 8
    sub-nodes of before to 6e-6, and sparse radial bins are merged on the count per angular
    resolution cell, (2 pi/(2 q_nmaxs+1))^2.
  * The continuum r-terms evaluated the varphi integrals of either pair on their own, for each
    xi table and with the trigonometric functions at every node. The second pair sits at the
    separation of the first shifted by pi in varphi, so on a varphi grid that this shift maps
    onto itself it takes the same integrals; the sine integrals vanish by symmetry, and the
    separations are now shared by all xi tables. The continuum r-terms of 2 tomographic bins on
    the grids of the tutorial take 0.5 s instead of 8 s at 32 threads and agree to 4e-14 on an
    even varphi grid.
  * The kernels look xi up in tables on log-uniform knots, but the tables took the knots of an
    interpolator as they were, so for `interp1d` on `np.linspace(.1, 300., 3000)` a lookup at 50
    arcmin landed in [1.0, 1.1] arcmin with weight 490, and the mixed and sample-variance terms
    came out wrong without an error. Knots that are not log-uniform are now replaced by 4096
    log-uniform ones within them. The continuum mixed term of `GGCovarianceNoTomo` no longer
    fails for more bins than `nr_target`, `GGCovarianceNoTomo.get_all_rterms` also runs in the
    continuum limit, and the r-terms are rescaled in place, which saves a copy of their output
    of 2.9 GB for 6 tomographic bins on 512 bins.

  `tests/test_fast_covariance.py` checks the measured counts, with and without weights,
  against brute force and against the idealised counts.
* **`NNNCorrelation(base_weightsq=True)` counts `w_i**2 w_j w_k`**, with the squared weight on
  the base galaxy, as the mixed term of the 2PCF covariance needs. The base galaxies and cells
  take the sum of the squared weights, `wpow_resos` of the multihash, in both geometries.
  Without tree levels the counts agree with brute force to 1e-15 on the sphere, on a flat
  catalog and on a flat patch.
* **`Catalog.max_separation` bounds the largest separation in a catalog** from above, in deg on
  the sphere and in the units of the positions for a flat catalog, to within 2%, on the sphere
  for footprints wider than about 1.5 deg.
* **The NNNN `Tree` accumulates the multipoles for a batch of base galaxies at a time**, flat
  and curved sky alike. The moments of a base galaxy are filled per radial bin, with the
  powers of the phases vectorised over the leaves, and only up to the order the 4PCF reads,
  `2*nmax+2`, as `W_{-n} = conj(W_n)` for real weights. Each radial pair then sums over all
  galaxies of the batch at once, one complex matrix product per `n3`, into a single
  accumulator holding half of the needed `(n2,n3)`; the other half follows by conjugation,
  and the orderings of every radial triple are reconstructed once at the end. This replaces
  the per-thread accumulators and the moment cache that every thread streamed through;
  `memory_bound` now caps the moments of a batch. The curved-sky bearing no longer needs
  trigonometric calls. Results agree with the previous kernels to round-off.
* **The NNNN `DoubleTree` runs on the curved sky** (`process_spherical=True`), and the flat and
  curved sky share one implementation (Porth+25, App. F). All threads work on a batch of
  regions together: the moments of the apex objects of every band (galaxies of the discrete
  band, cells of the grid bands) are filled as for the `Tree`, the weighted moments of the
  finer bands are summed into the cells along parent links, and every radial pair goes through
  the `Tree`'s accumulation, its rows summed into the cells of the band of a coarser third
  leg. This drops the per-thread copy of the full multipole array, which capped the threads
  through `memory_bound`, and the reconstruction of all triple orderings in every region. On
  the curved sky the regions are the healpix cells of the coarsest navigation level and the
  parents follow from the nested pixel indices. The flat results agree with the previous
  kernel to round-off; on the curved sky the `DoubleTree` departs from the `Tree` by less than
  the flat one does from its `Tree`.
* **`Direct_Map3Unequal(method="Tree")`.** Around each aperture center, the galaxies beyond
  `rmin_pixsize*tree_resos` are replaced by the cells of size `tree_resos` of the flat
  multihash. Every galaxy enters once, at the coarsest level whose cell around it has its
  center beyond the edge of that level. The multiple-counting corrections take the per-cell
  sums of the weight and shape powers (`wpowers=3`, plus the sums of `w**4` and `w**6` for the
  inverse-shot-noise weights), so cells of a single galaxy reproduce `Discrete` to round-off
  (`test_direct_map3_unequal_tree_is_exact_for_single_galaxy_cells`,
  `test_direct_map3_unequal_tree_uses_every_galaxy_once`). The coverage of the apertures is the
  one of `Discrete`. On a SLICS line of sight (3.1M galaxies, radii 2'-32', apertures every 1',
  shape noise) `tree_resos=[0, .25, .5, 1, 2, 4]` and `shuffle_pix=0` ran 4.7x faster than
  `Discrete` with `rmin_pixsize=20` and 3.4x with 30, and differed from it by at most 0.08 and
  0.05 of the scatter of Map3 between lines of sight.

#### Fixed

* **`Direct_Map3Unequal` ignored `multicountcorr`.** Its kernel always used the full products of
  the per-radius aperture sums, so every Map3 kept the triplets in which a galaxy enters more
  than once. For a noisy catalog this adds the shape-noise variance of one aperture times the
  field mean of another, which does not average away for a large aperture: on SLICS with
  `sigma_eps=0.26` the scatter of (2', 2', 32') over 138 lines of sight was 3-8 times that
  of the GGG estimate and correlated with it at 0.37. With `multicountcorr=True`, the default,
  the kernel now subtracts the pair and triplet sums over each galaxy across the three radii,
  and the weights follow the same distinct-triplet form as in `Direct_MapnEqual`. Single
  apertures match an explicit sum over distinct triplets to 1e-15, and the (R, R, R) entries
  equal `Direct_MapnEqual` on the same aperture grid
  (`test_direct_map3_unequal_counts_distinct_galaxy_triplets`,
  `test_direct_map3_unequal_diagonal_matches_the_equal_scale_estimator`). Apertures without
  any triplet no longer add a NaN, and the coverage loop evaluates the filter only within the
  aperture.
* **The tree estimators dropped the multiplets of distinct galaxies that share a cell.** The
  multiple-counting corrections subtract, for legs ending in one radial bin, the terms in which
  two or three legs land on the same object. For a reduced cell they took the powers of its
  summed weight and shape, e.g. `(sum w)**2`, instead of the sums of the powers over its
  galaxies, `sum w**2`, and so also removed every pair and triplet of distinct galaxies in the
  cell. This affected NNN `DoubleTree`, GGG `Tree` and `DoubleTree`, GNN `DoubleTree`, NGG
  `Tree` and `DoubleTree`, NNNN `Tree` and `DoubleTree`, GGGG `Tree` and the lens leg of GNNN
  `Tree`, on the flat and the curved sky; `Discrete` and GGG `BaseTree` were not affected. The
  bias sits in configurations whose legs share a radial bin at small opening angle, which the
  tests averaged away: on a catalog of clumps of coincident galaxies the multipoles were off by
  1.8% (NNN), 16% (GGG), 1.4% (GNN), 15% (NGG), 5% (NNNN), 31% (GGGG) and 6% (GNNN), and for a
  Poisson catalog with `rmin_pixsize=20` the GGG triplet count at `r1=r2` and the smallest angle
  was 2.8% low. The kernels now take the sums from `wpow_resos` and `wepow_resos`, on the sphere
  after transporting every shape to the cell centre, and reproduce the exact counts of such
  catalogs to 1e-15 (`test_trees_count_clumps_exactly`).
* **Tree leaves in a band below `min_sep` were written outside their arrays.** When
  `rmin_pixsize*tree_resos` put a band below `min_sep`, e.g. `rmin_pixsize=2` and
  `min_sep=10`, GGG `Tree`, NGG `Tree` and the fourth-order `Tree` kernels binned those leaves
  at a negative radial index, which corrupted the heap and segfaulted. They are now skipped
  (`test_tree_bands_below_min_sep_stay_empty`).
* **`nmaxs` and `nbinsphi` given as a list or numpy integer** raised `AttributeError` or
  `AssertionError`. Like `spins`, they are now broadcast from any integer or sequence.
* **A leaf band given out of order was reported but kept.** `maxresoind_leaf <
  minresoind_leaf` now sets `maxresoind_leaf` to `minresoind_leaf`, as the message says.
* **GGG `Discrete` and `Tree` stored Gamma_3 under the wrong z-combination.** Both kernels
  accumulate Gamma_3 and the norm with the two radial bins swapped, but kept the z-combination
  (z1, z2, z3) where it is (z1, z3, z2), so for z2 != z3 these landed under the other
  combination. They also applied the multiple-counting correction only for z1 = z2 = z3
  instead of z2 = z3, and `Tree` took its radial offset from the previous bin, wrong for the
  auto-correlations of every bin but the first. On the lognormal mocks of KP-WL-8 the B-modes
  of the bins 001, 010, 101 and 110 were up to 3.9 sigma off; `DoubleTree` was right. Both
  now give the multipoles and norms of `DoubleTree` for every z-combination
  (`test_ggg_kernels_agree_on_every_z_combination`).
* **Multiscale `computeMap3` and `computeNMM` paired the radii with the wrong apertures.**
  Their filters take the radii of the vertices at theta1 and theta2 first and that of the base
  vertex last, so entry (R1, R2, R3) of `computeMap3(do_multiscale=True)` held
  <M_z1(R3) M_z2(R1) M_z3(R2)> and that of `computeNMM` <N(R3) M(R1) M(R2)>. They now hold
  <M_z1(R1) M_z2(R2) M_z3(R3)> and <N(R1) M(R2) M(R3)>, the apertures in the order of the
  name as `computeNNM` already had them, and new (R1, R2, R3) equals old (R2, R3, R1). The
  equal-scale statistics are unchanged
  (`test_multiscale_radii_follow_the_apertures_of_the_name`).
* **The real-space conversion of the fourth-order multipoles overflowed its 32-bit
  offsets.** `NNNNCorrelation_NoTomo.multipoles2npcf` wrote outside its output and
  segfaulted once `nbinsr**3*nbinsphi**2` exceeded `2**31`, e.g. for 52 radial and 127
  angular bins. The GGGG and GNNN conversions used the same offsets, the GGGG one scaled by
  its eight components. All three now index with 64-bit offsets.
* **The third-order kernels overflowed the 32-bit offsets of their per-thread buffers.** The
  multipoles of every thread sit at `thread*size` in one buffer, which overflowed once
  `nthreads*(nmax+1)*nbinsr**2*nbinsz**3` exceeded `2**31`, e.g. beyond 47 threads for GGG
  with 6 tomographic bins, `nmaxs=50` and 64 radial bins. These offsets and the buffer sizes
  are now 64-bit in all third-order kernels; the results are unchanged, bitwise on one thread.
* **The NNNN conversion to angular bins is separable.** `multipoles2npcf_nnnn` summed all
  (2 nmax+1)^2 multipoles for each pair of angular bins of every radial triple. It now sums
  over n2 first, for each phi13 bin, and then over n1, with the phases tabulated once for all
  triples, which needs nphi13 (2 nmax+1+nphi12) instead of (2 nmax+1) nphi12 nphi13
  operations per n1 and triple. For 127 angular bins and `nmaxs=20` it is 24x faster, about
  20 s instead of 9 min at 32 threads for 49 radial bins, and agrees to 3.5e-15.
* **The curved-sky NNNN ignored `shuffle_pix`.** `NNNNCorrelation_NoTomo` with
  `process_spherical=True` built its multihash with the cell centres at the centre of mass,
  whatever `shuffle_pix` asked for, unlike the flat NNNN and the other curved-sky
  correlators. It now passes `shuffle_pix` on; with `shuffle_pix=0` the counts are unchanged.
* **Curved-sky trees rotated the shapes of galaxies at their cell centre arbitrarily on arm64.**
  The reduction to cells transports each shape to the centre by the difference of the bearings
  from the centre to the galaxy and back. For a galaxy at the centre up to rounding, e.g. the only
  galaxy of a cell with `shuffle_pix=0`, both are `atan2` of rounding noise, which cancels exactly
  on x86 but not where the compiler fuses multiply-adds, as Apple clang does on arm64. There a
  random catalog of 20000 galaxies changed by 0.2% in GG and 5.6% in the GGG `DoubleTree`
  multipoles. The angle now follows from Napier's analogy, which vanishes for a galaxy at the
  centre; on x86 the results are unchanged to 1e-13 (`test_trees_count_clumps_exactly`).
* **Building from source with a universal2 Python on macOS failed at the link**, e.g. with
  the python.org Python 3.12. Such a Python links the extension for arm64 and x86_64, while
  the C sources and libomp are built for the host only. `setup.py` now builds for the host
  architecture unless `ARCHFLAGS` is set, as cibuildwheel does.

### 0.6.0 — 2026-09-08

#### Added

* **`SphericalMap`, aperture mass maps on the celestial sphere.** Evaluates
  `Map + i*Mx = supp(Q)^2 * sum_g w_g Q(d_g^2/R_ap^2) (e_t + i e_x)_g / sum_g w_g`, eqns
  (22) and (23) of arXiv:2106.04594 at first order, on every pixel of a healpix grid.
  Separations are geodesic and the spin-2 projection is taken in the tangent plane of each
  tracer, so no flat-sky approximation enters and the map stays valid over the full sky.
  Alongside the map it returns the two normalisations `sum_g w_g` and `sum_g w_g Q_g` and
  the masked area fraction of every aperture, raw and Q-weighted, which is what selects the
  apertures complete enough to use. `Discrete` and `Tree` are both available; with
  `tree_nsides` left unset the reduction resolution is inferred from the tracer density.
  Maps sharing a grid, aperture radius and filter combine with `+` as a norm-weighted
  co-add, so a survey can be processed in patches and accumulated afterwards. The estimator
  is first order; the `Map^n` ladder remains with `Direct_MapnEqual`.

* **`Catalog` takes a `verbosity` level**, exposing the same 0/1/2/3 scale the correlators
  use, with level 3 reserved for debug output such as the meridian-shift notice below.

#### Changed

* **The spherical multihash is computed in C.** `Catalog.multihash_spherical` previously
  built its bands in numpy and healpy, single-threaded throughout, which made it the larger
  half of a fully spherical two-point run and the dominant cost of an aperture mass map.
  Positions, nested cell ids, the sort and the band reduction now run in `spatialhash.c`,
  with the sort a stable parallel radix sort over the bounded healpix keys rather than a
  comparison sort. The resulting hash layout is bitwise identical to the numpy path
  — `cell_pix`, `cell_redbounds`, `ngal_resos`, `red_zbin` and every `rshift_*` array — and
  the floating-point arrays agree to ~1e-14, the residual being libm against numpy for
  `sin`/`cos`/`atan2`. `multihash_bundle` now forwards `nthreads` to the spherical branch,
  and the correlators pass their own thread count through.

#### Changed — please read before upgrading

* **The random shuffle conventions no longer reproduce their previous cell positions.**
  `shuffle=1` (a uniformly random point of the cell) and `shuffle=3` (a random member) now
  draw from the counter-based generator in `spatialhash.c` instead of a seeded
  `numpy.random.default_rng`. Results stay deterministic and independent of the thread
  count, but they are not bitwise reproducible against earlier versions. This affects
  `NNCorrelation` by default, which sets `shuffle_pix=1` to break up grid artifacts at the
  radial bin boundaries. `shuffle=1` also changed definition slightly for the better: it is
  now uniform in solid angle over the cell, where the previous rejection sampler was
  uniform in `(theta, phi)` and so biased towards the poles.

#### Removed

* **The numpy implementation of the spherical multihash.** All four shuffle conventions run
  in C, so the fallback added while the port was being validated is gone. Its reference
  implementation is retained outside the package, in the private validation script that
  checks the C against it.

#### Fixed

* **A densely sampled full-sky catalog was split across an arbitrary meridian.** The
  contiguity check sorted the right ascensions and treated the largest gap between
  neighbouring values as a hole in the footprint. On a full-sky catalog there is no hole,
  but the largest Poisson spacing between adjacent sorted values still exceeds the gap at
  the 0/360 boundary, so the check fired anyway and shifted every tracer beyond that point
  by -360 degrees: at 1e6 tracers it split the sky at 264.99 degrees, at 1e7 at 220.68.
  `min1`, `max1` and `len1` were left meaningless afterwards, which matters for the
  tangent-plane and patch paths that consume them, and an alarming NOTE was printed. The
  check now bins the right ascension circle into 720 bins and requires at least one empty
  bin before declaring a hole, so a full-sky catalog is correctly left alone. Being a
  histogram rather than a sort it is also O(ngal), which removed about 70% of the cost of
  constructing a spherical catalog.

### 0.5.2 — 2026-09-06

#### Changed

* **`npcf_norm` holds the multiplet count of its bin, for every multipole-based correlator
  and every geometry.** Summing it over `phi` returns the n=0 multipole to machine
  precision, flat-sky and projected-slab alike. `npcf` is unaffected, as numerator and
  denominator share the mode weight; the exception is `NNNNCorrelation_NoTomo`, whose
  `npcf` *is* the count, so it and `N4` change scale and now agree with `NNNCorrelation`.

* **`norm_divisionmask=1e-2` is replaced by `count_floor=0.5`, a number of multiplets per
  resolution element.** Now that the norm is a count, one constant serves every correlator,
  order and geometry, including the random-based denominators of the Landy-Szalay
  estimators: a bin holding fewer multiplets than the floor is ringing around zero rather
  than counting, and is zeroed. The band limit, not the `phi` binning, sets how much data
  backs each sample — the reconstruction carries `2*nmax+1` independent modes however
  finely `phi` is sampled — so the kernels compare against `count_floor*(2*nmax+1)/nbinsphi`,
  one such factor per angle, and refining the `phi` grid does not mask more bins. The
  comparison is on `|Re(N)|` while the divisor keeps its sign, because numerator and
  denominator ring together and dropping the negative lobes would bias the `phi`-integrals
  towards the positive peaks of the ringing. On a sparse catalog at `nmax=20` this takes
  `max|npcf|` from 3.3e3 to 2.5 (GNN in `3dbox`), 8.5e2 to 1.6 (GNN), 1.1e2 to 0.8 (NGG)
  and 54 to 0.5 (GGG). `count_floor_rtol`, the per-tomographic-combination
  `_normcountscale`, the `floor_thr` array and the `floor_use_abs` switch existed only
  because the units were not normalised, and are gone. Note that an absolute floor is
  deliberately not additive across tomographic bins: a bin can clear it in the sum and not
  in the individual bins.

* **`save_divide_npcf` and `save_divide_bins` are now `safe_divide_npcf` and
  `safe_divide_bins`.** They guard a division, they do not save anything.

#### Fixed

* **The fourth-order memory guards overflowed instead of tripping.** `nmaxs`, `nbinsphi`
  and `nthreads` are stored as `int32`, and under NEP 50 (numpy >= 2) a product of a python
  `int` with an `int32` stays `int32` rather than being promoted, so the guards wrapped
  around at `2**31-1` — the very threshold they test against. `GNNNCorrelation_NoTomo` at
  `nbinsr=64, nmaxs=45` needs 2.17e9 elements and reported -2.12e9, passing its own check
  and failing later inside numpy. A configuration wrapping to a small *positive* value
  would have passed the guard and under-allocated a buffer the C kernel then writes into.
  All the size arithmetic is now done in python ints, which cannot overflow. numpy 1.x
  promoted these products to `int64`, which is why this only ever appeared in CI.

* **`NGCorrelation` never reported a normalisation in `3dbox`.** Every other geometry, and
  every other second-order correlator, sets `norm`; the projected-slab branch built its
  denominator `f*wRS` and then kept only private `_wRS`, leaving the public `norm` at
  `None` — so `saveinst` archived a `None` for it. It now reports that denominator, which
  is the data-source pair count the randoms predict and so is in the same count units as
  the other geometries.

* **`NNNNCorrelation_NoTomo` was left out of three conventions its siblings follow.** The
  apodization window is applied on the python side, because the fourth-order kernels carry
  no mode weight — GGGG and GNNN did so, NNNN did not, which made `apodization='fejer'`
  silently a no-op for it alone. It also never set `npcf_norm` or `npcf_multipoles_norm`
  (a scalar correlator normalises by its own counts, so both now mirror the counts the way
  `NNNCorrelation` already did) and never called `set_ringing_sigma`, so it carried no
  `_sigma` and none of the shared empty-bin diagnostics reached it.

* **Empty radial bins leaked garbage into the real-space NPCF.** The multipole transforms
  decided whether a bin could be normalised from the *reconstructed* count, testing
  `|N(phi)| > 0`. In a radial bin combination that holds no multiplet at all the n=0 mode is
  an exact zero but the remaining modes are the roundoff left over from the double-count
  correction, of order `1e-15`, so the test passed and the transform divided noise by noise.
  Third and fourth order now decide on the n=0 mode itself, which counts the multiplets in
  the shell and is phi-independent, and zero the whole shell when it vanishes. This is the
  exact statement — no tolerance enters — and it is orthogonal to the `count_floor` masking
  of bins whose counts ring through zero within a populated shell. On a sparse catalog
  binned below its mean separation the affected bins reached `|Gamma| ~ 10` for GGG and
  `~ 3e4` for GNNN.

* **Empty radial bins came back at zero separation, which the centroid projection turned
  into `NaN`.** The C kernels leave `bin_centers` at zero where they cannot divide by the
  count, and `_x2centroid_ggg` builds its rotations from ratios of those centres, so an empty
  bin gave `0/0` and poisoned every component and every `phi` of that bin — 160 of 1440
  entries on a six-bin GGG run reaching below the mean separation. Empty bins now fall back
  to their arithmetic centre, the same fallback `safe_divide_bins` already applied on the
  patch paths.

* **`NNCorrelation` returned `inf`/`NaN` for radial bins without random pairs.** The
  Landy-Szalay combination divided `DD`, `DR` and `RD` by `RR` unguarded. Those bins now
  come back at zero. The `GGCorrelation` patch combination divided by the summed norm the
  same way and is guarded likewise.

* **Two direct-estimator kernels wrote past the end of their output buffers.**
  `ApertureMassMap_Equal` and `ApertureCountsMap_Equal` reset the per-tomographic-bin blocks
  with a loop running to `max_order+1` over `nextMapn`/`nextNapn`, which are allocated at
  `max_order*nbinsz`. The last bin therefore wrote one `double` past the end on every
  aperture. An even `nbinsz` hid it in the malloc padding, which is why the tomographic path
  looked healthy; `getmap(dotomo=False)` and `getnap(dotomo=False)` set `nbinsz=1` and aborted
  with `free(): invalid pointer`.

* **`GNNNCorrelation_NoTomo` returned zeros for its aperture statistics, and corrupted the
  heap doing it.** `GGGGCorrelation_NoTomo` forces `lowmem=True` when an integrated statistic
  is requested; GNNN had no such line, and its `lowmem` defaults to `None`, i.e. `False`.
  Only the low-memory kernel fills `MN3correlators`, so `MapNap3` came back as exactly zero.
  The same branch also handed `alloc_notomoGammans_tree_gnnn` the ten-element `__lenflag`
  placeholders that stand in for `Upsilon_n` and `N_n` when no 4PCF was requested, and the
  kernel wrote the full multipole array into them.

* **`Catalog` could not be given a mask.** `__init__` called `__checkmask` before `min1`,
  `max1`, `min2` and `max2` were assigned, so any `Catalog(..., mask=...)` raised
  `AttributeError`. The check now runs once the footprint is known.

* **`ScalarTracerCatalog.reduce(ret_inst=True)` raised `TypeError`.** It passed `self.spin`
  as the first positional argument to a constructor whose signature is
  `(pos1, pos2, tracer, **kwargs)`, shifting the whole reduced catalog by one.

* **`zbins_std` was never validated.** The loop checking the per-bin redshift moments read
  `[self.zbins_mean, self.zbins_mean]`, so a mis-shaped `zbins_std` passed silently.

* **`autoset_tree(set_resoshiftleafs=False)` raised `UnboundLocalError`.** The cost model
  (`_areashells`, `_nupdateGn`, `_nupdateUpsN`, `leafresos`) was defined inside the branch
  that flag switches off, while the `set_maxresoindleaf` block below reads all four. The two
  leaf refinements can now be selected independently.

* **`tree_redges` could not be supplied.** `if self.tree_redges != None` raises on an
  `ndarray`, and the length check compared an `int` against `self.tree_resos+1` — the array,
  not its length. Fixed in `BinnedNPCF` and in `DirectEstimator`, along with an `Rmin`/`Rmax`
  swap in the latter's fallback branch. Note that `__init__` still rebuilds the ladder from
  `tree_resos` further down, so a hand-given `tree_redges` is validated but does not yet
  survive construction.

* **`Direct_MapnEqual.genzcombi` crashed unless `nbinsz` was passed explicitly.** It built its
  `MapCombinatorics` from the *argument* before falling back to `self.nbinsz`, so the default
  call reached `MapCombinatorics(None, ...)`. The `Direct_NapnEqual` twin already had the two
  blocks in the right order.

* **Four call sites named methods that do not exist.** `NNNNCorrelation_NoTomo.process`
  called `self.multipoles2npcf_c()` (the method is `multipoles2npcf`), so any `4pcf_real`
  request without `lowmem` raised `AttributeError`; `gauss4pcf_multipolebasis` called
  `self.gauss4pcf_analytic_integrated` (that is the C name, the python method is
  `gauss4pcf_analytic`); `apply_edge_correction=True` called `self.edge_correction`, which no
  fourth-order class defines — there is no fourth-order edge correction, so it now says so
  instead; and GNNN's int32 cache guard formatted two arguments into one `%.2f`, raising
  `TypeError` in place of its own `ValueError`.

#### Added

* **The fast tier now covers every line of the python package.** 390 tests in ~40 s, up from
  145 tests and 61 % at 0.5.0. Both fast-tier modules were regrouped into labelled sections,
  each file opening with a summary of what it checks. Nine `# pragma: no cover` mark branches
  that are provably unreachable — fallbacks behind constructor asserts, the `joblib < 1.2`
  path, best-effort shared-memory cleanup — in place of any blanket `exclude_lines`.

#### Removed

* Dead code found while covering the untested paths: an `elif` in `Direct_NapnEqual.process`
  duplicating the `if` above it, two `_getindex` stubs that were `pass` and unreferenced, the
  `adjust_tree` assignment in `GGGCorrelation.process` that its own docstring calls a no-op,
  the unreachable `LinBias` branch in `FlatDataGrid_2D`, and the `else` branch of the
  fourth-order `lowmem` decision, which re-tested a condition the guard above it had already
  raised on and carried a `nvals`/`_nvals` typo making the real-space test read the multipole
  size.

#### Known issue

* **`NNNNCorrelation_NoTomo` returns exactly zero for `N4`.** Beyond the constant filter in
  `fourpcf2N4correlators` noted under 0.5.1, the low-memory kernel
  `alloc_notomoNap4_tree_nnnn` — which is what NNNN's default `lowmem=True` selects — leaves
  `N4correlators` untouched, while `alloc_notomoNap4_tree_nnnn_highmem` fills it. Both call
  `nnnn_reconstruct_batch` with identical arguments, so the difference lies in how the batch
  multipoles are built. `test_fourth_order_aperture_only_statistics` carries a
  `FOURTH_APERTURE_IS_ZERO` exemption naming this; remove it when the kernel is fixed.

### 0.5.1 — 2026-08-31

#### Added

* **The GGG `DoubleTree` accumulates the multipoles for a batch of base galaxies at a time.**
  Galaxies sharing a resolution band are collected into one `XnBatch` buffer holding their
  `Gn`, `Wn`, `G2n` and `W2n` arrays plus the radial bins that carry a nonzero count, sized
  once at `nbinszr_max` so a single allocation serves the batch. This is now the only GGG
  `DoubleTree` kernel, flat and spherical alike. `batch_membudget_mb` sets the buffer budget
  and defaults to 64, which sits at the knee of the cost curve.

#### Fixed

* **`Direct_NapnEqual` returned zeros, or wrong numbers, for three of its four filters.**
  `getFilterU` implemented only `case 0` and `case 1` and had no `default`, so `res` kept its
  initialiser: `Sch04` and `PolyExp` came back as exactly zero for every aperture, with no
  exception and no warning, because `getFilterSuppU` returns a valid support radius for all
  four and the search therefore ran normally. Worse, `case 0` held the *`Q`* expression,
  `6 x^2 (1-x^2)` -- a copy of `getFilterQ` -- which is not a compensated filter at all
  (`\int_0^1 x U dx = 0.5`, and it must be 0), so `S98` returned plausible-looking wrong
  values. `S98` is now `9/pi (1-x^2)(1/3-x^2)`, and `PolyExp` is
  `1/pi [e^{-150x^2} + 0.5 e^{-30x^2} - 0.0233333 e^{-x^2}]`, derived from the shipped
  `getFilterQ` through `Q = 2/x^2 \int_0^x x' U dx' - U` rather than taken from a paper.
  Schirmer 2004 has no elementary `U` -- that is why the poly-exp form exists -- so
  `Direct_NapnEqual` now raises `ValueError` for it instead of integrating against zero.
  Verified against the compiled extension: `S98` compensation is `-9.5e-18` (relative
  `6.7e-17`), and all three filters reproduce `getFilterQ` to `1e-13` up to the global factor
  of pi by which the `Q` and `U` branches differ. The smoke test now parametrises over the
  supported filters; it previously only ever ran the `C02` default, which is why this
  survived.
* **The error branch of `getFilterQ` fell through into a live computation.** `default:`
  printed a complaint, set `res = 0`, and then fell into `case 4:`, which overwrote it with a
  poly-exp value -- so an unrecognised filter returned a plausible number after announcing
  that it was wrong. Unreachable from the python layer, where nothing maps to 4.

#### Known issue

* **The `N4`/`Nap4` aperture kernel is unfinished.** `fourpcf2N4correlators` sets
  `F_1 = F_2 = F_3 = 1` and computes `nextF = 1/64 * measure * (F_1+F_2+F_3) * exp`, so the
  filter reduces to a constant and the ~40 lines of `q`/`y` algebra above it are computed and
  discarded. It is reached from `nnnn_reconstruct_batch`, and `"N4"`, `"Nap4"`, `"N4c"` and
  `"Nap4c"` are all selectable statistics on `NNNNCorrelation_NoTomo`. The
  `-Wunused-but-set-variable` warnings on its declarations are the symptom and are left
  standing on purpose; the function carries a comment saying so.

#### Changed

* Compiler warnings under `-Wall -Wextra` went from 180 to 52, without suppressing anything.
  The 128 that went were dead struct-field hoists left behind by the argument-struct
  unification and leftover debug scaffolding -- including an `omp_get_wtime()` call per
  galaxy in an inner loop whose result nothing read. Of the 52 that remain, 22 are the
  unfinished kernel above and 30 are parameters fixed by the ctypes ABI, which cannot be
  dropped without shifting every positional argument after them.
* `mymin` and `mymax` were defined in eight translation units, all without the outer
  parentheses, so `2*mymin(a,b)` would not have meant what it reads as. All 80 call sites
  happened to be safe. They are now defined once, correctly, in `utils.h`.
* All 64 `restype` declarations said `ct.c_void_p` for C functions that return `void`. They
  now say `None`.
* The library-loading block was copy-pasted into `catalog.py`, `direct.py` and
  `npcf_base.py`, each with a dead `target_path`, and located the extension with
  `glob.glob(...)[0]` -- a bare `IndexError` on the most likely first failure a new user
  hits. It is now one `_load_clib()` in `utils.py` that raises `ImportError` naming the
  directory it searched.
* The direct estimators wrote progress to stdout on every aperture radius with no way to turn
  it off. `DirectEstimator` now takes `verbosity`, following the `npcf_base.py` convention.
* `joblib` and `threadpoolctl` are declared. `patchutils` imports both at module scope and is
  imported by `__init__.py`, so they were needed to import the package at all; it worked only
  because `scikit-learn` happens to require them.

#### Documentation and CI

* **Coverage is now actually reported.** The CI job installed `pytest-cov` and then never
  passed `--cov`. Adding the flag alone reports 0%: the tests run against the installed wheel
  -- `tests/conftest.py` drops the checkout from `sys.path` -- while `--cov=orpheus` resolves
  to the source directory. `pyproject.toml` now sets `source_pkgs` and maps the two locations
  onto each other, which reproduces the 54% on the direct estimators quoted for 0.5.0.
* `GNNN_tutorial.ipynb` is no longer tracked. It was an 11 MB scratch notebook with execution
  counts out of order, twelve stored tracebacks and 16 hardcoded institute paths, in no
  toctree but named as though it were a tutorial. The README no longer claims every
  correlator has one. The empty `_convergencetests_NN.ipynb` is likewise untracked.
* Seven published notebooks carried stored output streams quoting a local conda prefix or an
  institute data path, which were live on the docs site. The offending streams are stripped;
  the notebook sources never referenced those paths.
* The sanitizer jobs say `(advisory)` in their names. Both carry `continue-on-error` and
  cannot fail, which the changelog admitted but the workflow did not.

### 0.5.0 — 2026-08-25

#### Changed — please read before upgrading

* **`-ffast-math` is no longer used by default.** The 0.4.0 notes observed that no runtime
  guard can be relied on while it is set; this removes the cause. The kernels now build with
  `-O3 -fno-math-errno -fno-trapping-math -fcx-limited-range`, which keeps IEEE semantics for
  `NaN` and `Inf` -- so the `isfinite` guards in the derived-statistics kernels actually run --
  and stops the compiler reassociating OpenMP reductions, which makes results independent of
  the thread count. Measured cost against the old build is 4% on `GGCorrelation` and 9% on
  `GGGCorrelation` with `DoubleTree`; the analytic test tier is unchanged. `-ffast-math` can be
  restored with `ORPHEUS_FAST_MATH=1 pip install .`. Each flag is probed against the selected
  compiler and dropped if it is not accepted -- apple clang rejects `-fcx-limited-range`.
* **`numba` is no longer a dependency.** It was declared but never imported, and its upper pin
  constrained `numpy` in unrelated environments. `mpmath`, which is imported lazily by the
  log-COSEBI construction, is now declared as the `cosebis` extra.
* **The package namespace exports only orpheus' own names.** `orpheus/__init__.py` used star
  imports, which republished whatever its modules had imported: `orpheus.SkyCoord`,
  `orpheus.KMeans`, `orpheus.Parallel` and 32 further third-party names were importable from
  the package root and indistinguishable from API. It now imports by name and declares
  `__all__`. All 37 of orpheus' own names are unchanged, so code that imports estimators,
  catalogs or helpers is unaffected; code that reached through orpheus for a third-party name
  should import it from its own package.

#### Fixed

* **The discrete estimators sized their spatial hash from `max_sep` alone.** `dpix` was
  `max(1., max_sep//10)`, which takes no account of how many galaxies the catalog holds or how
  many threads will walk it. `_discrete_dpix` now bounds `max_sep/10` from above by the cell
  size that yields 64 regions per thread and from below by a crude estimate of the mean
  inter-galaxy separation, falling back to the old rule for catalogs holding fewer galaxies
  than there are regions. `GNNCorrelation` and `NGGCorrelation` take the finer of the source
  and lens values so the two hashes stay aligned.
* **Four variables could be read before being assigned.** `inv_Nbar` in `directestimator.c` is
  declared outside the tomographic loop but assigned inside it, so an `Nbar_policy` outside the
  handled set would silently reuse the previous bin's value; `toadd_Mapn_w` and `Map3_w` are
  likewise only assigned for the `weight_method` values that are handled; and the `zeta`
  interpolation in `corrfunc_fourth_derived.c` ignored the return value of `locate_lin`, which
  leaves its outputs untouched on failure. None is reachable through the python layer today.
  Found by building with `-Wall -Wextra`, which is now on.
* **`autoset_tree` gave sparse catalogs a far too fine cell ladder.** It estimates the number
  density by counting occupied cells on a helper grid, which was fixed at 2 arcmin. Once a
  catalog is sparse enough that most galaxies sit alone in a cell, that count tracks `ngal`
  rather than the footprint and the estimate saturates at one galaxy per cell, i.e. at
  `0.25/arcmin^2`. A lens sample at `0.01/arcmin^2` was therefore read as 25 times denser and
  handed the ladder `[0, 1, 2, 4]` where `[0, 4]` is appropriate -- four levels of tree
  overhead with nothing to group. The grid is now taken from the bounding box and `ngal`, which
  fixes the mean occupancy at nine galaxies per cell whatever the density. Source catalogs, at
  one galaxy per arcmin^2 and above, were never in the saturated regime and are unaffected.
* **`autoset_tree` could hand the kernels a tree that crashed them.** A level's radial edge is
  `rmin_pixsize*reso`, so with the default `rmin_pixsize=20` a ladder reaching the 4 arcmin
  ceiling implies an edge at 80 arcmin. Where `max_sep` was below that, `tree_redges` came out
  non-monotonic -- `[1, 2.5, 5, 10, 20, 40, 80, 15]` for `max_sep=15` -- and the negative shell
  width reached the kernels as a negative `nbinsr_reso`, i.e. as a negative allocation size.
  `GGGCorrelation` died in `Tree` with a double free and in `DoubleTree` on an allocation of
  `2**64-4416` bytes. `__init__` has always trimmed a user-supplied ladder for this reason;
  `autoset_tree` now applies the same trim. Any `max_sep` below `rmin_pixsize` times the
  coarsest cell was affected, which the default settings reach easily.
* The complexity estimate behind the leaf resolutions divided by the discrete level's zero
  cell size. The result was correct, since the infinity it produced lost the `minimum` that
  follows it, but every call raised a `divide by zero` warning. It now uses `np.divide`.

* **Radial bin indices are bounds-checked in the third-order tree kernels.** The shell guard
  there is on squared or geodesic distance while the bin index goes through `sqrt` and `log`;
  the two roundings can disagree by one bin at a shell edge, which the 0.4.0 notes flagged as
  able to corrupt the accumulators silently.
* **The advanced GG/GGG tutorial built its catalog from the Takahashi shear unnegated.** The
  T17 maps store `gamma1` and `gamma2` in the opposite sign convention to the one orpheus
  expects, so the even-order statistics were right but `Map3` came out negative. The notebook
  negates both components and its outputs were re-run from that.

#### Added

* Allocation failures are reported instead of segfaulting. The kernels allocate through
  wrappers that name the size that failed on stderr and set an error flag, the entry points
  return early rather than dereferencing a null pointer, and the python layer raises
  `MemoryError`.
* `tests/test_fast_abi.py` checks the seven `ctypes` mirrors in `multires_structs.py` against
  the layout the compiler produced, comparing field names as well as offsets -- swapping two
  fields of equal type leaves every offset intact and is otherwise invisible.
* Smoke tests for `Direct_MapnEqual` and `Direct_NapnEqual`, which had no tests at all: the
  direct estimators went from 8% statement coverage, all of it import-time, to 54%, and the
  fast tier as a whole from 53% to 60%.
* A sanitizer workflow building the kernels under ASan and UBSan, plus a weekly valgrind run.
  Advisory for now. Coverage is reported by the CI job.
* `pyproject.toml` carries the package metadata (PEP 621); `setup.py` retains only the
  extension build. `CITATION.cff` added.
* The tutorial notebooks download their own input data instead of reading it from a hardcoded
  institute path.
* `benchmarks/scaling.py`, which times the third-order estimators against maximum separation,
  number density and thread count and draws the README performance figure. Timings are cached
  per machine, so the figure can be redrawn without repeating the sweep, and `--legs` selects
  which of the three to measure.
* `figures/workflow/`, the two scripts behind the README workflow figure. They build a masked
  mock catalog from a public Takahashi ray-tracing map, measure the spherical GGG and `Map3`,
  and reduce the result to the small array the figure is drawn from.

### 0.4.0 — 2026-08-19

#### Changed — please read before upgrading

These change the numbers that existing scripts get back.

* **`NGCorrelation.xi` has flipped sign for `flat2d` and `spherical` geometries.**
  It now returns the tangential basis `gamma_t + i*gamma_x`, so a pure tangential
  shear gives a positive real part. This brings `NGCorrelation` in line with
  the general orpheus convention which has been documented in `BinnedNPCF`.
* **`NGCorrelation.computeMapNap` follows**, and now returns `+<Nap Map>` on all
  geometries. Combining `NGCorrelation` output with `GNNCorrelation` or
  `GNNNCorrelation_NoTomo` no longer needs a manual sign flip.
* **`NGGCorrelation.computeNMM(basis='MapMx')` returns four components instead of
  three.** The two complex correlators carry four real degrees of freedom, but
  `<N Map Mx>` was being discarded. It is now returned as the fourth component;
  it agrees with the third only when `do_multiscale=False`. The array is real
  rather than complex, since all four components are.
* **`GGGGCorrelation_NoTomo` with `lowmem=False` returned wrong quadruplet counts and
  `Upsilon`.** It was reached by default for a multipole-only run, so results obtained
  that way carry the error and should be recomputed; see the entry under Fixed for what
  was wrong. Both kernels now agree to machine precision.
* **`multicountcorr=False` is now honoured by every `GNNN` kernel.** The `Discrete` and
  the `lowmem=True` `Tree` kernels applied the multiple-count corrections unconditionally
  while the `lowmem=False` `Tree` one already gated them, so the three disagreed whenever
  the flag was turned off. They now all follow it.
* **`tree_resos` must begin with `0.`, the discrete resolution.** The tree machinery
  already assumed it -- `tree_redges[0]` is anchored at `min_sep` and only
  `tree_resos[1:]` is gridded -- so a list without it was misread and crashed in C.
  It is now rejected on construction. Relatedly, a large `rmin_pixsize` no longer
  drops that entry when selecting resolutions.
* **A spatial hash of more than 1e9 cells raises.** A cell size far finer than the
  footprint asks for an allocation that fails inside C; the number of cells is now
  checked against the extent first, and the message names both.
* **The multipole window is now selectable, and no bin is masked on the strength of its
  reconstructed count.** Reconstructing the counts from a truncated multipole series makes
  them ring, and where the reconstruction passes near zero the division that turns
  `Upsilon` into the NPCF amplifies without bound. Cutting the offending bins treats the
  symptom: it is a one-sided selection on the divisor, so the bins surviving near the
  threshold are biased high and their correlator low, and the noise level being cut
  against is itself overestimated wherever a sharp mask puts real power at high multipole
  order -- that is, in the sparse regime the cut exists for. The window addresses the
  cause instead. `apodization='fejer'` tapers the multipoles before the transform; the
  Fejer kernel is non-negative, so the reconstructed counts inherit the positivity of the
  true ones and cannot cross zero, and the estimator becomes a weighted mean of the
  correlator over the window rather than an unbounded ratio. The default `'rect'` is the
  plain band limit and reproduces the previous reconstruction.
* **`GGGCorrelation` no longer applies a hardcoded count floor of `0.1`.** It was absolute
  rather than relative, so it depended on the weight normalisation: a triplet count scales
  as `w^3`, and rescaling the weights by 0.01 took it from masking nothing to masking three
  quarters of the grid. `GNNNCorrelation_NoTomo.multipoles2npcf` defaults `count_floor` to
  `0.` for the same reason. Neither is replaced by another cut; see `apodization` above.
* **The NPCF is divided by the real part of the reconstructed counts, not by its modulus.**
  A bin whose count reconstructs negative previously had the sign of its correlator
  flipped; it now keeps it, and is identifiable through `npcf_norm`. `GNN` and `NGG`
  already used the real part, so this aligns `GGG` and the fourth-order kernels with them.

#### Added

* `saveinst` and `loadinst` for the direct estimators. `Direct_Map3Unequal`,
  `Direct_MapnEqual` and `Direct_NapnEqual` now serialise their configuration and
  their measured statistics the same way as the correlation function classes do.
* The direct estimators keep their results on the instance instead of only
  returning them, so a reloaded archive carries the aperture statistics.
* A readable error when a direct estimator is handed a catalog without an angular
  mask, which is where the aperture centers are drawn from. This previously failed
  with an `AttributeError` inside the regridding.
* `apodization` on `BinnedNPCF`, together with the helper `mode_window` that builds the
  taper. It is applied to numerator and denominator alike, which leaves the estimator
  intact but halves the angular resolution, so at fixed `nmax` the Fejer window measures a
  known windowed correlator that has to be forward-modelled accordingly.
* `set_ringing_sigma` on `BinnedNPCF`, which records in `_sigma` the noise level of the
  band-limited count reconstruction -- the scale at which the divisor stops being
  informative, and hence the criterion for reaching for `apodization`. It is a diagnostic
  only and masks nothing. Bins carrying no multiplets at all are still set to zero on the
  C side and are reported at `verbosity > 0`; `npcf_norm` is never masked, so both classes
  of bin remain identifiable afterwards.

#### Fixed

* **`computeMap3` returned `NaN` for every odd `nbinsphi`.** The angular bin centres are
  `(k+1/2)*2*pi/nbinsphi`, so `phi = pi` is a bin centre exactly when `nbinsphi` is odd.
  There the filter's `|q_3|^2 = (y1-y2)^2/9` vanishes on the diagonal radial bins, and both
  divisions it appears in evaluate `0/0`. The singularity is removable -- numerator and
  denominator vanish together and the limit is `2*y^2/(27*R^2)` times the exponential --
  so the filters now step `phi` off the degenerate point, which recovers the limit to
  `5e-9` and never triggers otherwise. Affects `map3_filter_singleR_ggg` and
  `map3_filter_multiR_ggg`; the GNN and NGG filters divide only by aperture scales and were
  never exposed. Even values of `nbinsphi`, including every setting used by the test suite,
  were unaffected.
* **The `NaN` guards in the derived-statistics kernels never ran.** Nineteen accumulation
  loops across `corrfunc_third_derived.c`, `corrfunc_fourth_derived.c` and
  `corrfunc_fourth.c` skipped non-finite contributions with `isnan(cabs(...))`, but the
  library is built with `-ffast-math`, which implies `-ffinite-math-only` and folds those
  classifications to constants -- as it does for `isfinite`, for `v == v` and for magnitude
  comparisons. The predicate is now `isfinite`, which is the correct one for a build that
  keeps IEEE semantics, but no runtime guard can be relied on while `-ffast-math` is set;
  the fix above therefore removes the cause rather than trapping the symptom.
* **`GGGCorrelation.multipoles2npcf` ignored `is_edge_corrected`.** It passed a hardcoded
  `0` to the C kernel, so after `edge_correction()` the estimator kept dividing by the
  angle-dependent counts `N(phi)` where it should have used the monopole `N_0`. The result
  was the correctly edge-corrected correlator times `N_0/N(phi)`: unbiased in the median,
  since that factor averages to one, but carrying the full local-to-mean count contrast
  bin by bin. It reproduced across independent catalogs at `r = 0.98`, so it read as a
  large extra scatter rather than as the systematic it was. `GNNCorrelation` and
  `NGGCorrelation` passed the flag correctly and were unaffected. With the flag honoured,
  the edge-corrected estimator agrees with the direct ratio, as it must: in the
  exponential basis the coupling matrix is Toeplitz, so inverting it is the same operation
  as dividing by the angle-dependent counts.
* **`edge_correction` raised `AttributeError` on numpy 1.24 and newer**, for all three
  third-order correlators. It used `np.int` and `np.complex`, removed in that release, so
  the method could not be called at all. Five live call sites in `direct.py` carried the
  same aliases.
* **`edge_correction(ret_matrices=True)` raised `ValueError`.** The returned array was
  allocated with the wrong multipole extent, half the size of the matrices it had to hold
  for `GGG` and `GNN` and a different wrong size for `NGG`.

* **The `GGGG` coincidence corrections for `theta1==theta2` were wrong in both
  `lowmem=False` kernels.** In the `Tree` kernel the correction sat in the `elb2` loop
  rather than the `elb3` one, so it was spent on the single bin triple `(a,a,a)` instead
  of the whole `(a,a,c)` family, and the `theta1==theta3` and `theta2==theta3` blocks
  carried an `elb1!=elb2` guard that suppressed them exactly where they were also needed.
  In both the `Tree` and the `Discrete` kernel, components 6 and 7 of that block were
  copies of component 0. The `lowmem=True` helper `gggg_accum_batchUpsilon` had it right
  all along and is what the corrected blocks now match. This is the miscount that made
  `lowmem=False` disagree with the `NNNN` quadruplet counts: not the "one to two per
  cent" first recorded, which was normalised to the global peak, but up to a factor 18
  in the sparsest radial bins, and it affected the eight `Upsilon` components as well as
  the normalisation.
* **`GNNCorrelation` and `NGGCorrelation` returned arrays of zeros for schemes they never
  implemented, without raising.** Neither narrowed `methods_avail`, so both inherited all
  four schemes from `BinnedNPCF` while `process` dispatches a kernel for fewer: GNN has only
  `Discrete` and `DoubleTree`, NGG only those plus `Tree`. Selecting one of the others ran to
  completion and left the multipoles at zero, which no shape or finiteness check can see.
  They now declare what they dispatch and reject the rest on construction. This is the same
  defect recorded below for `GNNNCorrelation_NoTomo`.
* **`methods_avail` now names exactly the schemes each correlator dispatches**, everywhere.
  An audit of all ten found three further classes advertising more than they implement, none
  of them silently: `NNNCorrelation` declared four and implemented `DoubleTree` alone, raising
  `NotImplementedError` from `process`, which is now refused on construction instead; and
  `NNCorrelation`, `NGCorrelation` and `GGCorrelation` declared four schemes for which
  `method` was never read at all -- second order dispatches its one doubletree kernel
  regardless, and all four settings returned bit-identical results. Those three now declare
  `["DoubleTree"]`, which is the default they already used, so only an explicit
  `method=` naming one of the inert schemes changes behaviour, from silently ignored to
  rejected. Accuracy at second order is set by `tree_resos` and `rmin_pixsize`, as before.
* **Segfault in every third-order tree kernel when the resolution list reduced to a single
  entry.** `NNNCorrelation`, `GGGCorrelation`, `GNNCorrelation` and `NGGCorrelation` crashed
  on `method='DoubleTree'`, and `GGGCorrelation` also on `'BaseTree'`, whenever the *effective*
  `tree_resos` held one resolution. That is reached two ways: by passing `tree_resos=[0.]`, or
  by an ordinary list whose coarse entries the constructor prunes away because `max_sep` is
  small. With `min_sep=1`, `rmin_pixsize=8` and `tree_resos=[0., 2., 4.]` the list keeps two
  entries at `max_sep=60` but collapses to `[0.]` at `max_sep<=40`, so narrowing the separation
  range was enough to trigger it on otherwise unchanged arguments. With no gridded resolution
  the reduced-pixel arrays are empty, and `build_redpix_by_reso2` and the `*_update_*cache`
  helpers indexed them regardless; `setup_region_shifts` additionally read past `ngal_in_pix`,
  which sized the cross-resolution cache to zero and left it NULL for the kernel to write
  through. Those helpers exist only to feed `*_accum_crossreso`, which has no resolution pair
  to visit for a single-resolution tree, so they now return early and the same-resolution path
  carries the full result. `nresos >= 2` is untouched and bit-identical. The repaired path
  agrees with `method='Discrete'` to 1e-15, as it must: a fully discrete tree *is* the exact
  estimator, and on this configuration it reaches it about twice as fast.
* **Intermittent segfault in the `Tree` kernels of `GNNNCorrelation_NoTomo` and
  `GGGGCorrelation_NoTomo`.** Their resolution loop ran `elreso <= nresos`, one
  iteration past the `nresos` entries of the three `rshift_*` offset arrays and past
  the last edge of `reso_redges`. The extra shell spans `[max_sep, garbage]` and so
  holds no valid pair, but the offsets it reads are whatever the heap happens to
  carry, which is why the crash depended on what had run before in the same process
  rather than on the input. Where the garbage did not fault it could still admit
  pairs beyond `max_sep`, whose radial bin is not bounds-checked, so the accumulators
  could be corrupted silently. The loop now runs `elreso < nresos`, matching every
  other kernel in the library.
* `tree_resos=[0.]` crashed with `OverflowError: cannot convert float infinity to
  integer`. The spatial hash takes its cellsize from the coarsest tree resolution,
  which is zero for a fully discrete tree; it now falls back to a fraction of the
  search radius.
* `GNNNCorrelation_NoTomo.process` raised `TypeError` unless `lowmem` was passed
  explicitly. It defaults to `None`, which is used both as a branch and as a 0/1
  multiplier on the verbosity, and the latter fails on `None`. It is now resolved to
  a bool first, selecting the same branches it did before.
* `saveinst` dropped attributes that a reloaded instance needs: the clustering
  three-point function `zeta` of `NNNCorrelation`, the redshift weighting of
  `GNNCorrelation`, and `thetabatchsize_max` of the fourth-order estimators. On
  `loadinst` these silently fell back to their defaults.
* `GNNNCorrelation_NoTomo` returned an array of zeros for `method='BaseTree'` and
  `method='DoubleTree'`, without raising. It never narrowed `methods_avail`, so it
  inherited all four schemes from `BinnedNPCF` while implementing two. It now
  declares `['Discrete', 'Tree']` and defaults to `'Tree'`; the previous default was
  `'DoubleTree'`, one of the two that produced nothing.
* An invalid `statistics` argument to a fourth-order `process` reported the `repr` of
  a lambda rather than the offending value, at six call sites.
* The out-of-bounds handlers for `minresoind_leaf` and `maxresoind_leaf` raised
  `AttributeError` from inside the error path, naming three attributes that do not
  exist. They now clamp and report as intended.
* `computeMap4` printed a progress bar unconditionally from C. It is now gated on
  `verbosity`, like every other kernel.

#### Changed

* `NGCorrelation` no longer defaults to `method='Discrete'`. Second-order statistics
  have a single algorithm, so the approximation schemes never applied there and the
  argument had no effect; the default now matches `NNCorrelation` and
  `GGCorrelation`. The accuracy is set by `tree_resos` and `rmin_pixsize`, and the
  exact estimator corresponds to `tree_resos=[0.]`.
* `BinnedNPCF.loadinst` matches the saved keys against the signature of the
  concrete constructor, so child-specific arguments no longer need to be listed
  by hand.

### 0.3.1 — 2026-08-06

#### Fixed

* Segmentation fault on macOS whenever a kernel ran with `nthreads > 1`. Three
  copies of `libomp.dylib` were mapped into the process, one each from healpy,
  scikit-learn and orpheus. Their weak symbols coalesce into a single definition,
  so a worker thread created by one runtime could suspend itself in the state of
  another. The Apple silicon wheels now bind to the copy healpy already provides
  instead of bundling a third; the x86_64 wheels keep their own, as the copies
  vendored there are older than the symbols the kernels reference. 
  Thanks to [@jooel](https://github.com/jooel) for reporting and verifying.

#### Added

* `orpheus.__version__`.
* A `RuntimeWarning` on macOS naming every OpenMP runtime in the process when
  more than one is found.
* A macOS smoke test in the release workflow that installs the built wheel and
  runs a correlation with worker threads, and a job that builds from source
  against a conda-forge environment. Both gate the upload to PyPI.
* A build workflow running on every push and pull request.
* This changelog.

#### Changed

* `setup.py` resolves `libomp` through `@rpath` and prefers an active conda
  environment's copy over Homebrew's.
* The installation docs gained a macOS troubleshooting section, and the conda
  instructions now pin conda-forge explicitly.
* The README no longer claims that `healpix_cxx` is required or bundled.

Releases before 0.3.1 predate this changelog.
