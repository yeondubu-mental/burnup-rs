//! Chebyshev Rational Approximation Method (CRAM) for the burnup equations.
//!
//! Evaluates `n(t) = exp(A t) n(0)` with the incomplete partial factorization (IPF) form of
//! CRAM-16 and CRAM-48 (M. Pusa, *Nucl. Sci. Eng.* 182:3, 297-318, 2016). Equal substeps reuse
//! one set of LU factors (A. Isotalo and M. Pusa, *Nucl. Sci. Eng.* 183:1, 65-77, 2016).
//! The coefficients are those used by OpenMC.

use crate::complex::Complex64;
use crate::lu::{ComplexSparseLu, SolverError};
use crate::sparse::CscMatrix;

/// One IPF factor; its complex conjugate is accounted for by taking twice the real part.
#[derive(Copy, Clone, Debug)]
struct Pole {
    alpha: Complex64,
    theta: Complex64,
}

const fn pole(alpha_re: f64, alpha_im: f64, theta_re: f64, theta_im: f64) -> Pole {
    Pole {
        alpha: Complex64::new(alpha_re, alpha_im),
        theta: Complex64::new(theta_re, theta_im),
    }
}

const CRAM16_ALPHA0: f64 = 2.124853710495224e-16;

#[rustfmt::skip]
#[allow(clippy::excessive_precision)] // Published digits, including trailing zeros.
static CRAM16_POLES: [Pole; 8] = [
    pole(5.464930576870210e3, -3.797983575308356e4, 3.509103608414918, 8.436198985884374),
    pole(9.045112476907548e1, -1.115537522430261e3, 5.948152268951177, 3.587457362018322),
    pole(2.344818070467641e2, -4.228020157070496e2, -5.264971343442647, 16.22022147316793),
    pole(9.453304067358312e1, -2.951294291446048e2, 1.419375897185666, 10.92536348449672),
    pole(7.283792954673409e2, -1.205646080220011e5, 6.416177699099435, 1.194122393370139),
    pole(3.648229059594851e1, -1.155509621409682e2, 4.993174737717997, 5.996881713603942),
    pole(2.547321630156819e1, -2.639500283021502e1, -1.413928462488886, 13.49772569889275),
    pole(2.394538338734709e1, -5.650522971778156, -10.84391707869699, 19.27744616718165),
];

const CRAM48_ALPHA0: f64 = 2.258038182743983e-47;

#[rustfmt::skip]
#[allow(clippy::excessive_precision)] // Published digits, including trailing zeros.
static CRAM48_POLES: [Pole; 24] = [
    pole(6.387380733878774e2, -6.743912502859256e2, -4.465731934165702e1, 6.233225190695437e1),
    pole(1.909896179065730e2, -3.973203432721332e2, -5.284616241568964, 4.057499381311059e1),
    pole(4.236195226571914e2, -2.041233768918671e3, -8.867715667624458, 4.325515754166724e1),
    pole(4.645770595258726e2, -1.652917287299683e3, 3.493013124279215, 3.281615453173585e1),
    pole(7.765163276752433e2, -1.783617639907328e4, 1.564102508858634e1, 1.558061616372237e1),
    pole(1.907115136768522e3, -5.887068595142284e4, 1.742097597385893e1, 1.076629305714420e1),
    pole(2.909892685603256e3, -9.953255345514560e3, -2.834466755180654e1, 5.492841024648724e1),
    pole(1.944772206620450e2, -1.427131226068449e3, 1.661569367939544e1, 1.316994930024688e1),
    pole(1.382799786972332e5, -3.256885197214938e6, 8.011836167974721, 2.780232111309410e1),
    pole(5.628442079602433e3, -2.924284515884309e4, -2.056267541998229, 3.794824788914354e1),
    pole(2.151681283794220e2, -1.121774011188224e3, 1.449208170441839e1, 1.799988210051809e1),
    pole(1.324720240514420e3, -6.370088443140973e4, 1.853807176907916e1, 5.974332563100539),
    pole(1.617548476343347e4, -1.008798413156542e6, 9.932562704505182, 2.532823409972962e1),
    pole(1.112729040439685e2, -8.837109731680418e1, -2.244223871767187e1, 5.179633600312162e1),
    pole(1.074624783191125e2, -1.457246116408180e2, 8.590014121680897e-1, 3.536456194294350e1),
    pole(8.835727765158191e1, -6.388286188419360e1, -1.286192925744479e1, 4.600304902833652e1),
    pole(9.354078136054179e1, -2.195424319460237e2, 1.164596909542055e1, 2.287153304140217e1),
    pole(9.418142823531573e1, -6.719055740098035e2, 1.806076684783089e1, 8.368200580099821),
    pole(1.040012390717851e2, -1.693747595553868e2, 5.870672154659249, 3.029700159040121e1),
    pole(6.861882624343235e1, -1.177598523430493e1, -3.542938819659747e1, 5.834381701800013e1),
    pole(8.766654491283722e1, -4.596464999363902e3, 1.901323489060250e1, 1.194282058271408),
    pole(1.056007619389650e2, -1.738294585524067e3, 1.885508331552577e1, 3.583428564427879),
    pole(7.738987569039419e1, -4.311715386228984e1, -1.734689708174982e1, 4.883941101108207e1),
    pole(1.041366366475571e2, -2.777743732451969e2, 1.316284237125190e1, 2.042951874827759e1),
];

/// Order of the rational approximation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CramOrder {
    Cram16,
    Cram48,
}

impl CramOrder {
    fn alpha0(self) -> f64 {
        match self {
            Self::Cram16 => CRAM16_ALPHA0,
            Self::Cram48 => CRAM48_ALPHA0,
        }
    }

    fn poles(self) -> &'static [Pole] {
        match self {
            Self::Cram16 => &CRAM16_POLES,
            Self::Cram48 => &CRAM48_POLES,
        }
    }
}

/// CRAM solver of a chosen order.
#[derive(Copy, Clone, Debug)]
pub struct CramSolver {
    order: CramOrder,
}

impl CramSolver {
    pub fn new(order: CramOrder) -> Self {
        Self { order }
    }

    pub fn cram16() -> Self {
        Self::new(CramOrder::Cram16)
    }

    pub fn cram48() -> Self {
        Self::new(CramOrder::Cram48)
    }

    pub fn order(&self) -> CramOrder {
        self.order
    }

    /// Factorizes `step_dt * a - theta * I` for every pole.
    ///
    /// The result advances any number of compositions by any number of steps of length `step_dt`.
    pub fn prepare(&self, a: &CscMatrix, step_dt: f64) -> Result<PreparedCram, SolverError> {
        check_system(a, step_dt)?;
        let factors = if step_dt == 0.0 {
            Vec::new()
        } else {
            self.order
                .poles()
                .iter()
                .map(|pole| {
                    ComplexSparseLu::factorize_shifted(a, step_dt, pole.theta)
                        .map(|lu| (pole.alpha, lu))
                })
                .collect::<Result<_, _>>()?
        };
        Ok(PreparedCram {
            order: self.order,
            dim: a.nrows,
            factors,
        })
    }

    /// Advances `n0` by `dt`, split into `substeps` equal steps.
    pub fn solve(
        &self,
        a: &CscMatrix,
        n0: &[f64],
        dt: f64,
        substeps: usize,
    ) -> Result<Vec<f64>, SolverError> {
        check_system(a, dt)?;
        check_composition(a.nrows, n0, substeps)?;
        if dt == 0.0 {
            return check_finite(n0.to_vec());
        }
        self.prepare(a, dt / substeps as f64)?.apply(n0, substeps)
    }
}

/// LU factors of every CRAM pole for a fixed matrix and step length.
#[derive(Clone, Debug)]
pub struct PreparedCram {
    order: CramOrder,
    dim: usize,
    /// `(alpha, LU of step_dt * A - theta * I)` per pole; empty for a zero-length step.
    factors: Vec<(Complex64, ComplexSparseLu)>,
}

impl PreparedCram {
    /// Advances `n0` by `substeps` steps of the prepared length.
    ///
    /// A result that is not finite, from overflow or a non-finite `n0`, is an error.
    pub fn apply(&self, n0: &[f64], substeps: usize) -> Result<Vec<f64>, SolverError> {
        check_composition(self.dim, n0, substeps)?;
        let mut y = n0.to_vec();
        if self.factors.is_empty() {
            return check_finite(y);
        }
        let alpha0 = self.order.alpha0();
        for _ in 0..substeps {
            for (alpha, lu) in &self.factors {
                let x = lu.solve_real_rhs(&y)?;
                for (yi, &xi) in y.iter_mut().zip(&x) {
                    *yi += 2.0 * (*alpha * xi).re;
                }
            }
            for yi in &mut y {
                *yi *= alpha0;
            }
        }
        check_finite(y)
    }

    /// Number of nuclides.
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn order(&self) -> CramOrder {
        self.order
    }
}

/// Advances `n0` by `dt` with CRAM-16. See [`CramSolver::solve`].
pub fn cram16(
    a: &CscMatrix,
    n0: &[f64],
    dt: f64,
    substeps: usize,
) -> Result<Vec<f64>, SolverError> {
    CramSolver::cram16().solve(a, n0, dt, substeps)
}

/// Advances `n0` by `dt` with CRAM-48. See [`CramSolver::solve`].
pub fn cram48(
    a: &CscMatrix,
    n0: &[f64],
    dt: f64,
    substeps: usize,
) -> Result<Vec<f64>, SolverError> {
    CramSolver::cram48().solve(a, n0, dt, substeps)
}

fn check_system(a: &CscMatrix, dt: f64) -> Result<(), SolverError> {
    if a.nrows != a.ncols {
        return Err(SolverError::DimensionMismatch);
    }
    if !dt.is_finite() || dt < 0.0 {
        return Err(SolverError::InvalidInput(format!(
            "time step must be finite and non-negative, got {dt}"
        )));
    }
    Ok(())
}

fn check_composition(dim: usize, n0: &[f64], substeps: usize) -> Result<(), SolverError> {
    if n0.len() != dim {
        return Err(SolverError::DimensionMismatch);
    }
    if substeps == 0 {
        return Err(SolverError::InvalidInput(
            "substeps must be at least 1".to_string(),
        ));
    }
    Ok(())
}

fn check_finite(y: Vec<f64>) -> Result<Vec<f64>, SolverError> {
    match y.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(SolverError::InvalidInput(format!(
            "resulting amount of nuclide {i} is not finite ({})",
            y[i]
        ))),
        None => Ok(y),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: f64 = 3600.0;
    const YEAR: f64 = 365.25 * 24.0 * HOUR;
    const ORDERS: [CramOrder; 2] = [CramOrder::Cram16, CramOrder::Cram48];

    fn assert_rel(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "got {got:e}, want {want:e}, relative error {:e}",
            (got / want - 1.0).abs()
        );
    }

    /// Linear chain `0 -> 1 -> ...`; a zero rate marks a stable nuclide.
    fn chain(rates: &[f64]) -> CscMatrix {
        let n = rates.len();
        let mut triplets = Vec::new();
        for (i, &rate) in rates.iter().enumerate() {
            triplets.push((i, i, -rate));
            if i + 1 < n {
                triplets.push((i + 1, i, rate));
            }
        }
        CscMatrix::from_triplets(n, n, &triplets)
    }

    #[test]
    fn single_nuclide_decay() {
        for order in ORDERS {
            for x in [1e-6, 1e-3, 0.1, 1.0, 5.0, 10.0] {
                let n = CramSolver::new(order)
                    .solve(&chain(&[x / HOUR]), &[1e24], HOUR, 1)
                    .unwrap();
                // CRAM-16 has a fixed absolute error, so its relative error grows with decay.
                let tol = match order {
                    CramOrder::Cram16 => 1e-13 + 1e-14 / (-x).exp(),
                    CramOrder::Cram48 => 1e-12,
                };
                assert_rel(n[0], 1e24 * (-x).exp(), tol);
            }
        }
    }

    #[test]
    fn cram48_resolves_strong_decay() {
        let n = cram48(&chain(&[1.0]), &[1.0], 50.0, 1).unwrap();
        assert_rel(n[0], (-50.0f64).exp(), 1e-10);
    }

    #[test]
    fn iodine_xenon_cesium_bateman_chain() {
        let ln2 = std::f64::consts::LN_2;
        let (l1, l2, l3) = (
            ln2 / (6.58 * HOUR),
            ln2 / (9.14 * HOUR),
            ln2 / (2.3e6 * YEAR),
        );
        let a = chain(&[l1, l2, l3]);
        let (n1, n2) = (1e20, 3e19);
        for t in [HOUR, 10.0 * HOUR, 48.0 * HOUR] {
            let (e1, e2, e3) = ((-l1 * t).exp(), (-l2 * t).exp(), (-l3 * t).exp());
            let iodine = n1 * e1;
            let xenon = n2 * e2 + n1 * l1 * (e1 - e2) / (l2 - l1);
            let cesium = n2 * l2 * (e2 - e3) / (l3 - l2)
                + n1 * l1
                    * l2
                    * (e1 / ((l2 - l1) * (l3 - l1))
                        + e2 / ((l1 - l2) * (l3 - l2))
                        + e3 / ((l1 - l3) * (l2 - l3)));
            for order in ORDERS {
                let n = CramSolver::new(order)
                    .solve(&a, &[n1, n2, 0.0], t, 1)
                    .unwrap();
                assert_rel(n[0], iodine, 1e-11);
                assert_rel(n[1], xenon, 1e-11);
                assert_rel(n[2], cesium, 1e-11);
            }
        }
    }

    #[test]
    fn stiff_multi_timescale_chain() {
        // lambda * dt = 1e-6 -> 1e10 -> 1 -> stable, over a one-day step.
        let day = 24.0 * HOUR;
        let (x1, x2, x3) = (1e-6f64, 1e10f64, 1.0f64);
        let a = chain(&[x1 / day, x2 / day, x3 / day, 0.0]);
        let (e1, e3) = ((-x1).exp(), (-x3).exp());
        // exp(-x2) vanishes, so its terms drop out of the Bateman solution.
        let n1 = e1;
        let n2 = x1 / (x2 - x1) * e1;
        let n3 = x1 * x2 * (e1 / ((x2 - x1) * (x3 - x1)) + e3 / ((x1 - x3) * (x2 - x3)));
        let n4 = -(-x1).exp_m1() - n2 - n3;
        for order in ORDERS {
            let n = CramSolver::new(order)
                .solve(&a, &[1.0, 0.0, 0.0, 0.0], day, 1)
                .unwrap();
            assert_rel(n[0], n1, 1e-12);
            assert_rel(n[1], n2, 1e-8);
            assert_rel(n[2], n3, 1e-8);
            assert_rel(n[3], n4, 1e-8);
            assert_rel(n.iter().sum(), 1.0, 1e-12);
        }
    }

    #[test]
    fn independent_decays_across_sixteen_decades() {
        let exponents: Vec<i32> = (-6..=10).collect();
        let n = exponents.len();
        let triplets: Vec<_> = exponents
            .iter()
            .enumerate()
            .map(|(i, &e)| (i, i, -(10f64.powi(e))))
            .collect();
        let a = CscMatrix::from_triplets(n, n, &triplets);
        for order in ORDERS {
            let y = CramSolver::new(order)
                .solve(&a, &vec![1.0; n], 1.0, 1)
                .unwrap();
            for (&e, &yi) in exponents.iter().zip(&y) {
                let want = (-(10f64.powi(e))).exp();
                assert!((yi - want).abs() < 1e-13, "1e{e}: {yi:e} vs {want:e}");
            }
        }
    }

    #[test]
    fn production_loop_conserves_atoms() {
        // Closed transmutation loop: every column sums to zero.
        let a = CscMatrix::from_triplets(
            3,
            3,
            &[
                (0, 0, -2.0),
                (1, 0, 1.5),
                (2, 0, 0.5),
                (1, 1, -1e6),
                (2, 1, 1e6),
                (2, 2, -0.1),
                (0, 2, 0.1),
            ],
        );
        for order in ORDERS {
            let y = CramSolver::new(order)
                .solve(&a, &[1.0, 2.0, 3.0], 2.0, 4)
                .unwrap();
            assert_rel(y.iter().sum(), 6.0, 1e-12);
        }
    }

    #[test]
    fn substeps_agree_with_a_single_step() {
        let a = chain(&[0.7, 2.0, 0.05, 0.0]);
        let n0 = [1.0, 0.5, 0.25, 0.0];
        for order in ORDERS {
            let solver = CramSolver::new(order);
            let one = solver.solve(&a, &n0, 3.0, 1).unwrap();
            let ten = solver.solve(&a, &n0, 3.0, 10).unwrap();
            for (&x, &y) in one.iter().zip(&ten) {
                assert_rel(x, y, 1e-11);
            }
        }
    }

    #[test]
    fn substeps_improve_cram16_for_strong_decay() {
        let want = (-30.0f64).exp();
        let error = |substeps| {
            let n = cram16(&chain(&[1.0]), &[1.0], 30.0, substeps).unwrap();
            (n[0] / want - 1.0).abs()
        };
        assert!(error(10) < 1e-11);
        assert!(error(10) < error(1));
    }

    #[test]
    fn prepared_factors_are_reusable() {
        let a = chain(&[0.7, 2.0, 0.0]);
        let solver = CramSolver::cram48();
        assert_eq!(solver.order(), CramOrder::Cram48);
        let prepared = solver.prepare(&a, 0.5).unwrap();
        assert_eq!(prepared.dim(), 3);
        assert_eq!(prepared.order(), CramOrder::Cram48);
        for n0 in [[1.0, 0.0, 0.0], [0.0, 2.0, 1.0]] {
            let direct = solver.solve(&a, &n0, 2.0, 4).unwrap();
            assert_eq!(prepared.apply(&n0, 4).unwrap(), direct);
            // Two calls with two substeps each repeat the same arithmetic.
            let half = prepared.apply(&n0, 2).unwrap();
            assert_eq!(prepared.apply(&half, 2).unwrap(), direct);
        }
    }

    #[test]
    fn zero_time_step_returns_the_input() {
        let a = chain(&[1.0, 0.0]);
        let n0 = [0.1, 0.2];
        assert_eq!(cram16(&a, &n0, 0.0, 1).unwrap(), n0);
        assert_eq!(cram48(&a, &n0, 0.0, 5).unwrap(), n0);
        let prepared = CramSolver::cram16().prepare(&a, 0.0).unwrap();
        assert_eq!(prepared.apply(&n0, 3).unwrap(), n0);
    }

    #[test]
    fn invalid_arguments_are_rejected() {
        let a = chain(&[1.0, 0.0]);
        let n0 = [1.0, 0.0];
        for dt in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                cram48(&a, &n0, dt, 1),
                Err(SolverError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            cram16(&a, &n0, 1.0, 0),
            Err(SolverError::InvalidInput(_))
        ));
        assert_eq!(
            cram16(&a, &[1.0], 1.0, 1),
            Err(SolverError::DimensionMismatch)
        );
        assert_eq!(
            cram16(&CscMatrix::zeros(2, 3), &n0, 1.0, 1),
            Err(SolverError::DimensionMismatch)
        );
        let prepared = CramSolver::cram16().prepare(&a, 1.0).unwrap();
        assert!(matches!(
            prepared.apply(&n0, 0),
            Err(SolverError::InvalidInput(_))
        ));
        assert_eq!(
            prepared.apply(&[1.0; 3], 1),
            Err(SolverError::DimensionMismatch)
        );
    }

    #[test]
    fn non_finite_results_are_rejected() {
        let a = chain(&[1.0, 0.0]);
        for order in ORDERS {
            let solver = CramSolver::new(order);
            // f64::MAX overflows inside the solve; the others are not finite to begin with.
            for bad in [f64::MAX, f64::INFINITY, f64::NAN] {
                assert!(matches!(
                    solver.solve(&a, &[bad, 0.0], 1.0, 1),
                    Err(SolverError::InvalidInput(_))
                ));
            }
            assert!(matches!(
                solver.solve(&a, &[f64::NAN, 0.0], 0.0, 1),
                Err(SolverError::InvalidInput(_))
            ));
        }
    }
}
