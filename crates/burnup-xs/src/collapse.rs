//! Spectrum-weighted collapse of pointwise cross sections.
//!
//! Cross sections and spectra are both piecewise linear in energy, so the
//! collapse integrals are evaluated exactly on the union of the two grids.

use std::collections::HashMap;
use std::f64::consts::{EULER_GAMMA, PI};

use burnup_cram::{DepletionChain, ReactionRates, JOULE_PER_EV};

/// Square centimetres per barn.
pub const BARN_TO_CM2: f64 = 1.0e-24;

/// Boltzmann constant \[eV/K\] (exact, 2019 SI).
const BOLTZMANN_EV_PER_K: f64 = 1.380_649e-23 / JOULE_PER_EV;

/// Neutron spectrum tabulated on an energy grid, linear between grid points
/// and zero outside the grid.
#[derive(Debug, Clone)]
pub struct TabulatedSpectrum {
    /// Energies \[eV\], strictly increasing.
    pub energies: Vec<f64>,
    /// Flux per unit energy at each grid point.
    pub flux_per_ev: Vec<f64>,
}

impl TabulatedSpectrum {
    /// # Panics
    /// If the vectors are empty or differ in length, the energies are not
    /// finite and strictly increasing, or a flux is negative or not finite.
    pub fn new(energies: Vec<f64>, flux_per_ev: Vec<f64>) -> Self {
        assert!(!energies.is_empty(), "spectrum grid is empty");
        assert_eq!(
            energies.len(),
            flux_per_ev.len(),
            "energy and flux lengths differ"
        );
        assert!(
            energies.iter().all(|e| e.is_finite()) && energies.windows(2).all(|w| w[0] < w[1]),
            "energies must be finite and strictly increasing"
        );
        assert!(
            flux_per_ev.iter().all(|f| f.is_finite() && *f >= 0.0),
            "flux must be finite and non-negative"
        );
        Self {
            energies,
            flux_per_ev,
        }
    }

    /// Integral of the flux over the whole grid.
    pub fn total_flux(&self) -> f64 {
        self.energies
            .windows(2)
            .zip(self.flux_per_ev.windows(2))
            .map(|(e, f)| 0.5 * (e[1] - e[0]) * (f[0] + f[1]))
            .sum()
    }

    /// Copy scaled to unit total flux. A spectrum with zero total flux is
    /// returned unchanged.
    pub fn normalized(&self) -> Self {
        let total = self.total_flux();
        let mut out = self.clone();
        if total > 0.0 {
            for f in &mut out.flux_per_ev {
                *f /= total;
            }
        }
        out
    }

    /// Linearly interpolated flux at `e` \[eV\]; zero outside the grid.
    pub fn eval(&self, e: f64) -> f64 {
        let upper = self.energies.partition_point(|&x| x <= e);
        if upper == 0 {
            return 0.0;
        }
        let i = upper - 1;
        if self.energies[i] == e {
            self.flux_per_ev[i]
        } else if upper < self.energies.len() {
            interpolate(&self.energies, &self.flux_per_ev, i, e)
        } else {
            0.0
        }
    }

    /// Integral of the flux over `[lo, hi]`.
    fn flux_between(&self, lo: f64, hi: f64) -> f64 {
        let e = &self.energies;
        let mut a = lo.max(e[0]);
        let hi = hi.min(e[e.len() - 1]);
        if a >= hi {
            return 0.0;
        }
        let mut i = e.partition_point(|&x| x <= a) - 1;
        let mut sum = 0.0;
        while a < hi {
            let b = e[i + 1].min(hi);
            let fa = interpolate(e, &self.flux_per_ev, i, a);
            let fb = interpolate(e, &self.flux_per_ev, i, b);
            sum += 0.5 * (b - a) * (fa + fb);
            a = b;
            i += 1;
        }
        sum
    }
}

/// Value at `at` on the segment `[x[i], x[i + 1]]`, exact at both ends.
fn interpolate(x: &[f64], y: &[f64], i: usize, at: f64) -> f64 {
    if at == x[i] {
        y[i]
    } else if at == x[i + 1] {
        y[i + 1]
    } else {
        y[i] + (y[i + 1] - y[i]) * ((at - x[i]) / (x[i + 1] - x[i]))
    }
}

/// Analytical PWR spectrum: a smooth sum of a thermal Maxwellian, a 1/E
/// slowing-down component and a Watt fission spectrum.
///
/// Each component is normalized to unit integral over `0..inf`, so the weights
/// are the shares of the components in the total flux. The 1/E component is
/// switched on by `1 - exp(-(E / e_th)^2)` and off by `exp(-E / e_fast)`. Its
/// closed-form normalization assumes `e_th << e_fast`.
#[derive(Debug, Clone, Copy)]
pub struct PwrSpectrum {
    /// Thermal energy kT of the Maxwellian \[eV\].
    pub kt_ev: f64,
    /// Lower cutoff of the 1/E component \[eV\].
    pub e_th: f64,
    /// Upper cutoff of the 1/E component \[eV\].
    pub e_fast: f64,
    /// Watt parameter `a` \[eV\].
    pub watt_a: f64,
    /// Watt parameter `b` \[1/eV\].
    pub watt_b: f64,
    pub w_thermal: f64,
    pub w_epithermal: f64,
    pub w_fast: f64,
}

impl PwrSpectrum {
    /// Representative PWR spectrum with a Maxwellian at `temp_k`.
    ///
    /// The weights (0.12 thermal, 0.35 epithermal, 0.53 fast) are illustrative
    /// values, not the result of a transport calculation.
    ///
    /// # Panics
    /// If `temp_k` is not finite and positive.
    pub fn typical_pwr(temp_k: f64) -> Self {
        assert!(
            temp_k.is_finite() && temp_k > 0.0,
            "temperature must be finite and positive"
        );
        Self {
            kt_ev: BOLTZMANN_EV_PER_K * temp_k,
            e_th: 0.625,
            e_fast: 1.0e5,
            watt_a: 0.988e6,
            watt_b: 2.249e-6,
            w_thermal: 0.12,
            w_epithermal: 0.35,
            w_fast: 0.53,
        }
    }

    /// Flux per eV at `e_ev`; zero for non-positive energies.
    pub fn eval(&self, e_ev: f64) -> f64 {
        if e_ev.is_nan() || e_ev <= 0.0 {
            return 0.0;
        }
        // exp(-x) underflows to zero beyond this. Returning zero there avoids inf * 0 and
        // inf - inf, which are NaN, at extreme energies.
        const EXP_UNDERFLOW: f64 = 745.0;

        let x = e_ev / self.kt_ev;
        let maxwellian = if x > EXP_UNDERFLOW {
            0.0
        } else {
            x * (-x).exp() / self.kt_ev
        };

        let switch_on = -(-(e_ev / self.e_th).powi(2)).exp_m1();
        let switch_off = (-e_ev / self.e_fast).exp();
        let lethargy_width = (self.e_fast / self.e_th).ln() - 0.5 * EULER_GAMMA;
        let slowing_down = if switch_off == 0.0 {
            0.0
        } else {
            switch_on * switch_off / (e_ev * lethargy_width)
        };

        // exp(-E/a) sinh(s), arranged to avoid overflow and cancellation.
        let (a, b) = (self.watt_a, self.watt_b);
        let s = (b * e_ev).sqrt();
        let exponent = s - e_ev / a;
        let watt_shape = if exponent.is_nan() || exponent < -EXP_UNDERFLOW {
            0.0
        } else {
            -0.5 * exponent.exp() * (-2.0 * s).exp_m1()
        };
        let watt_integral = (0.25 * PI * a.powi(3) * b).sqrt() * (0.25 * a * b).exp();

        self.w_thermal * maxwellian
            + self.w_epithermal * slowing_down
            + self.w_fast * watt_shape / watt_integral
    }

    /// Tabulates the spectrum on `energies`, normalized to unit total flux.
    ///
    /// # Panics
    /// If `energies` is not a valid [`TabulatedSpectrum`] grid.
    pub fn to_tabulated(&self, energies: &[f64]) -> TabulatedSpectrum {
        let flux = energies.iter().map(|&e| self.eval(e)).collect();
        TabulatedSpectrum::new(energies.to_vec(), flux).normalized()
    }

    /// Logarithmic grid that includes both end points and has at least
    /// `points_per_decade` intervals per decade.
    ///
    /// # Panics
    /// If not `0 < e_min < e_max < inf`, or `points_per_decade` is zero.
    pub fn default_log_grid(e_min: f64, e_max: f64, points_per_decade: usize) -> Vec<f64> {
        assert!(
            e_min > 0.0 && e_min < e_max && e_max.is_finite(),
            "energy range must satisfy 0 < e_min < e_max < inf"
        );
        assert!(points_per_decade > 0, "points_per_decade must be positive");
        let decades = (e_max / e_min).log10();
        // The small offset keeps rounding in log10 from adding an interval.
        let intervals = (decades * points_per_decade as f64 - 1e-9).ceil().max(1.0) as usize;
        let mut grid: Vec<f64> = (0..intervals)
            .map(|i| e_min * 10f64.powf(decades * i as f64 / intervals as f64))
            .collect();
        grid.push(e_max);
        grid
    }
}

/// Exact integral of `sigma * phi` over `[lo, hi]`, with `sigma` zero outside `e_xs`.
fn reaction_integral(
    e_xs: &[f64],
    xs: &[f64],
    spectrum: &TabulatedSpectrum,
    lo: f64,
    hi: f64,
) -> f64 {
    let (e_phi, phi) = (&spectrum.energies[..], &spectrum.flux_per_ev[..]);
    if e_xs.len() < 2 || e_phi.len() < 2 {
        return 0.0;
    }
    let mut a = lo.max(e_xs[0]).max(e_phi[0]);
    let hi = hi.min(e_xs[e_xs.len() - 1]).min(e_phi[e_phi.len() - 1]);
    if a >= hi {
        return 0.0;
    }

    // Segments [i, i + 1] and [j, j + 1] contain the current sub-interval.
    let mut i = e_xs.partition_point(|&e| e <= a) - 1;
    let mut j = e_phi.partition_point(|&e| e <= a) - 1;
    let mut sum = 0.0;
    while a < hi {
        let b = e_xs[i + 1].min(e_phi[j + 1]).min(hi);
        let (sa, sb) = (interpolate(e_xs, xs, i, a), interpolate(e_xs, xs, i, b));
        let (pa, pb) = (interpolate(e_phi, phi, j, a), interpolate(e_phi, phi, j, b));
        sum += (b - a) / 6.0 * (2.0 * sa * pa + sa * pb + sb * pa + 2.0 * sb * pb);
        if e_xs[i + 1] <= b {
            i += 1;
        }
        if e_phi[j + 1] <= b {
            j += 1;
        }
        a = b;
    }
    sum
}

/// The part of `e_xs` on which `xs` is tabulated.
fn active_grid<'a>(e_xs: &'a [f64], xs: &[f64], threshold_idx: usize) -> &'a [f64] {
    assert!(
        threshold_idx <= e_xs.len() && xs.len() == e_xs.len() - threshold_idx,
        "xs must align with e_xs[threshold_idx..]"
    );
    &e_xs[threshold_idx..]
}

/// Flux-weighted one-group cross section \[barn\].
///
/// `xs` is tabulated on `e_xs[threshold_idx..]`, an ascending grid, and is zero
/// outside it. The average runs over the full range of `spectrum`; it is zero
/// if the total flux is zero.
///
/// # Panics
/// If `xs.len() != e_xs.len() - threshold_idx`.
pub fn collapse_one_group(
    e_xs: &[f64],
    xs: &[f64],
    threshold_idx: usize,
    spectrum: &TabulatedSpectrum,
) -> f64 {
    let grid = active_grid(e_xs, xs, threshold_idx);
    let flux = spectrum.total_flux();
    if flux == 0.0 {
        return 0.0;
    }
    reaction_integral(grid, xs, spectrum, f64::NEG_INFINITY, f64::INFINITY) / flux
}

/// Flux-weighted cross section \[barn\] and integrated flux of each energy group.
///
/// `group_bounds` holds the `G + 1` ascending group boundaries \[eV\]. Groups
/// without flux get a zero cross section. See [`collapse_one_group`] for the
/// layout of `xs`.
///
/// # Panics
/// If `xs.len() != e_xs.len() - threshold_idx`, or `group_bounds` has fewer
/// than two entries or is not strictly increasing.
pub fn collapse_multigroup(
    e_xs: &[f64],
    xs: &[f64],
    threshold_idx: usize,
    group_bounds: &[f64],
    spectrum: &TabulatedSpectrum,
) -> (Vec<f64>, Vec<f64>) {
    let grid = active_grid(e_xs, xs, threshold_idx);
    assert!(
        group_bounds.len() >= 2 && group_bounds.windows(2).all(|w| w[0] < w[1]),
        "group bounds must be strictly increasing and define at least one group"
    );
    group_bounds
        .windows(2)
        .map(|g| {
            let flux = spectrum.flux_between(g[0], g[1]);
            let sigma = if flux == 0.0 {
                0.0
            } else {
                reaction_integral(grid, xs, spectrum, g[0], g[1]) / flux
            };
            (sigma, flux)
        })
        .unzip()
}

/// Reaction rate per atom \[1/s\].
pub fn reaction_rate_from_micro_xs(sigma_barns: f64, flux_n_cm2_s: f64) -> f64 {
    sigma_barns * BARN_TO_CM2 * flux_n_cm2_s
}

/// One-group microscopic cross sections \[barn\] by nuclide and reaction type.
#[derive(Debug, Clone, Default)]
pub struct MicroXsLibrary {
    data: HashMap<String, HashMap<String, f64>>,
}

impl MicroXsLibrary {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets a cross section, replacing any previous value.
    pub fn set(
        &mut self,
        nuclide: impl Into<String>,
        reaction: impl Into<String>,
        sigma_barns: f64,
    ) {
        self.data
            .entry(nuclide.into())
            .or_default()
            .insert(reaction.into(), sigma_barns);
    }

    /// Returns a cross section, or zero if it is not in the library.
    pub fn get(&self, nuclide: &str, reaction: &str) -> f64 {
        self.data
            .get(nuclide)
            .and_then(|reactions| reactions.get(reaction))
            .copied()
            .unwrap_or(0.0)
    }

    /// Reaction rates at the given flux. Entries whose nuclide or reaction type
    /// is not in `chain` are ignored.
    pub fn to_reaction_rates(&self, chain: &DepletionChain, flux_n_cm2_s: f64) -> ReactionRates {
        let mut rates = ReactionRates::new(chain);
        for (nuclide, reactions) in &self.data {
            for (reaction, &sigma) in reactions {
                rates.set(
                    nuclide,
                    reaction,
                    reaction_rate_from_micro_xs(sigma, flux_n_cm2_s),
                );
            }
        }
        rates
    }

    /// Fission power per unit flux \[W / (n/cm²-s)\] of an inventory in atoms,
    /// from the fission Q values of `chain` (OpenMC `ChainFissionHelper`).
    ///
    /// # Panics
    /// If `atoms.len() != chain.len()`.
    pub fn fission_power_per_unit_flux(&self, chain: &DepletionChain, atoms: &[f64]) -> f64 {
        assert_eq!(
            atoms.len(),
            chain.len(),
            "inventory length must match the number of chain nuclides"
        );
        let ev_per_s: f64 = chain
            .nuclides
            .iter()
            .zip(atoms)
            .filter_map(|(nuc, &n)| {
                let fission = nuc
                    .reactions
                    .iter()
                    .find(|rx| rx.reaction_type == "fission")?;
                let sigma = self.get(&nuc.name, "fission");
                Some(n * (sigma * BARN_TO_CM2) * fission.q_value)
            })
            .sum();
        ev_per_s * JOULE_PER_EV
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_rel(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "got {got:e}, want {want:e}"
        );
    }

    /// Integral of `(a + bE)(c + dE)` over `[lo, hi]`.
    fn product_integral(a: f64, b: f64, c: f64, d: f64, lo: f64, hi: f64) -> f64 {
        let f = |e: f64| a * c * e + (a * d + b * c) * e * e / 2.0 + b * d * e.powi(3) / 3.0;
        f(hi) - f(lo)
    }

    const XS_GRID: [f64; 6] = [0.0, 0.7, 1.9, 3.3, 7.1, 10.0];

    fn linear_xs(skip: usize) -> Vec<f64> {
        XS_GRID[skip..].iter().map(|e| 2.0 + 3.0 * e).collect()
    }

    fn linear_spectrum() -> TabulatedSpectrum {
        let grid = vec![0.0, 1.1, 1.9, 4.2, 6.3, 8.8, 10.0];
        let flux = grid.iter().map(|e| 5.0 + 0.5 * e).collect();
        TabulatedSpectrum::new(grid, flux)
    }

    #[test]
    fn linear_product_is_exact_on_misaligned_grids() {
        let phi = linear_spectrum();
        let want = product_integral(2.0, 3.0, 5.0, 0.5, 0.0, 10.0) / 75.0;
        assert_rel(phi.total_flux(), 75.0, 1e-14);
        assert_rel(
            collapse_one_group(&XS_GRID, &linear_xs(0), 0, &phi),
            want,
            1e-14,
        );
    }

    #[test]
    fn cross_section_is_zero_below_threshold() {
        let want = product_integral(2.0, 3.0, 5.0, 0.5, 1.9, 10.0) / 75.0;
        let got = collapse_one_group(&XS_GRID, &linear_xs(2), 2, &linear_spectrum());
        assert_rel(got, want, 1e-14);
    }

    #[test]
    fn partial_overlap_averages_over_the_whole_spectrum() {
        let phi = linear_spectrum();
        let want = product_integral(1.0, 0.0, 5.0, 0.5, 2.0, 3.0) / 75.0;
        assert_rel(
            collapse_one_group(&[2.0, 3.0], &[1.0, 1.0], 0, &phi),
            want,
            1e-14,
        );
        assert_eq!(collapse_one_group(&[20.0, 30.0], &[1.0, 1.0], 0, &phi), 0.0);
        assert_eq!(collapse_one_group(&[2.0], &[1.0], 0, &phi), 0.0);
        assert_eq!(collapse_one_group(&[2.0], &[], 1, &phi), 0.0);
    }

    #[test]
    fn repeated_energy_is_a_step() {
        let phi = TabulatedSpectrum::new(vec![0.0, 4.0], vec![1.0, 1.0]);
        let got = collapse_one_group(&[0.0, 1.0, 1.0, 4.0], &[2.0, 2.0, 6.0, 6.0], 0, &phi);
        assert_rel(got, (2.0 + 18.0) / 4.0, 1e-15);
    }

    #[test]
    fn multigroup_conserves_flux_and_reaction_rate() {
        let phi = linear_spectrum();
        let xs = linear_xs(1);
        let bounds = [0.0, 0.3, 1.9, 5.0, 10.0];
        let (sigma, flux) = collapse_multigroup(&XS_GRID, &xs, 1, &bounds, &phi);
        assert_eq!((sigma.len(), flux.len()), (4, 4));
        assert_eq!(sigma[0], 0.0);
        assert_rel(
            sigma[2],
            product_integral(2.0, 3.0, 5.0, 0.5, 1.9, 5.0) / flux[2],
            1e-14,
        );
        let total: f64 = flux.iter().sum();
        let rate: f64 = sigma.iter().zip(&flux).map(|(s, f)| s * f).sum();
        assert_rel(total, phi.total_flux(), 1e-14);
        assert_rel(
            rate / total,
            collapse_one_group(&XS_GRID, &xs, 1, &phi),
            1e-14,
        );
    }

    #[test]
    fn groups_outside_the_spectrum_are_empty() {
        let (sigma, flux) = collapse_multigroup(
            &XS_GRID,
            &linear_xs(0),
            0,
            &[-5.0, 0.0, 10.0, 20.0],
            &linear_spectrum(),
        );
        assert_eq!((sigma[0], flux[0]), (0.0, 0.0));
        assert_rel(flux[1], 75.0, 1e-14);
        assert_eq!((sigma[2], flux[2]), (0.0, 0.0));
    }

    #[test]
    fn zero_flux_gives_zero_cross_section() {
        let phi = TabulatedSpectrum::new(vec![0.0, 10.0], vec![0.0, 0.0]);
        assert_eq!(collapse_one_group(&XS_GRID, &linear_xs(0), 0, &phi), 0.0);
        assert_eq!(phi.normalized().total_flux(), 0.0);
    }

    #[test]
    fn spectrum_interpolation() {
        let phi = TabulatedSpectrum::new(vec![1.0, 3.0], vec![2.0, 6.0]);
        assert_eq!(phi.eval(1.0), 2.0);
        assert_eq!(phi.eval(2.0), 4.0);
        assert_eq!(phi.eval(3.0), 6.0);
        assert_eq!(phi.eval(0.999), 0.0);
        assert_eq!(phi.eval(3.001), 0.0);
    }

    #[test]
    #[should_panic(expected = "strictly increasing")]
    fn unsorted_spectrum_is_rejected() {
        TabulatedSpectrum::new(vec![1.0, 1.0], vec![1.0, 1.0]);
    }

    #[test]
    fn log_grid_has_exact_end_points() {
        let grid = PwrSpectrum::default_log_grid(1e-5, 2e7, 50);
        assert_eq!((grid[0], grid[grid.len() - 1]), (1e-5, 2e7));
        assert!(grid.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(PwrSpectrum::default_log_grid(1.0, 1000.0, 10).len(), 31);
    }

    #[test]
    fn pwr_spectrum_is_positive_and_normalized() {
        let spectrum = PwrSpectrum::typical_pwr(600.0);
        let grid = PwrSpectrum::default_log_grid(1e-5, 2e7, 500);
        assert!(grid.iter().all(|&e| spectrum.eval(e) > 0.0));
        assert_eq!(spectrum.eval(0.0), 0.0);
        assert_rel(spectrum.to_tabulated(&grid).total_flux(), 1.0, 1e-13);
    }

    #[test]
    fn pwr_components_integrate_to_their_weights() {
        let base = PwrSpectrum::typical_pwr(600.0);
        let grid = PwrSpectrum::default_log_grid(1e-6, 1e8, 1000);
        for weights in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            let spectrum = PwrSpectrum {
                w_thermal: weights[0],
                w_epithermal: weights[1],
                w_fast: weights[2],
                ..base
            };
            let flux = grid.iter().map(|&e| spectrum.eval(e)).collect();
            let total = TabulatedSpectrum::new(grid.clone(), flux).total_flux();
            assert_rel(total, 1.0, 2e-5);
        }
    }

    #[test]
    fn micro_xs_rates_and_fission_power() {
        let chain = DepletionChain::from_xml_str(
            r#"<depletion_chain>
  <nuclide name="U235" reactions="2">
    <reaction type="(n,gamma)" Q="6.5e6" target="U236"/>
    <reaction type="fission" Q="2.0e8"/>
  </nuclide>
  <nuclide name="U236"/>
  <nuclide name="Pu239" reactions="1"><reaction type="fission" Q="2.1e8"/></nuclide>
</depletion_chain>"#,
        )
        .unwrap();
        let mut lib = MicroXsLibrary::new();
        lib.set("U235", "fission", 40.0);
        lib.set("U235", "(n,gamma)", 10.0);
        lib.set("Pu239", "fission", 100.0);
        lib.set("U236", "fission", 1e6); // Not a reaction of U236 in the chain.
        lib.set("Zz999", "fission", 1e6);

        assert_eq!(lib.get("U235", "(n,2n)"), 0.0);
        let rates = lib.to_reaction_rates(&chain, 1e14);
        assert_rel(rates.get("U235", "fission"), 4e-9, 1e-14);
        assert_rel(rates.get("U235", "(n,gamma)"), 1e-9, 1e-14);

        let got = lib.fission_power_per_unit_flux(&chain, &[1e24, 1e24, 2e23]);
        let want = (40.0 * 2.0e8 + 0.2 * 100.0 * 2.1e8) * JOULE_PER_EV;
        assert_rel(got, want, 1e-14);
    }

    #[test]
    fn pwr_spectrum_vanishes_at_extreme_energies() {
        let spectrum = PwrSpectrum::typical_pwr(600.0);
        for e in [1e10, 1e155, 1e308, 1.7e308, f64::MAX, f64::INFINITY] {
            assert_eq!(spectrum.eval(e), 0.0, "{e:e}");
        }
        for e in [f64::from_bits(1), 1e-308, 1e-100, 38.0, 39.0, 7e7, 8e7, 1e9] {
            let flux = spectrum.eval(e);
            assert!(flux.is_finite() && flux >= 0.0, "{e:e}: {flux:e}");
        }
        let table = spectrum.to_tabulated(&[1.0, 1.7e308]);
        assert!(table.flux_per_ev[0] > 0.0);
        assert_eq!(table.flux_per_ev[1], 0.0);
    }
}
