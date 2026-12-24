//! Exact Doppler broadening of linearly interpolated cross sections (SIGMA1).
//!
//! Method: D. E. Cullen and C. R. Weisbin, *Nucl. Sci. Eng.* **60**, 199-229 (1976), as in the
//! NJOY `BROADR` module. With `x = sqrt(alpha E')`, `y = sqrt(alpha E)` and `alpha = AWR / dkT`,
//!
//! ```text
//! sigma(y) = 1/(sqrt(pi) y^2) * Int_0^inf x^2 sigma(x) [exp(-(x-y)^2) - exp(-(x+y)^2)] dx
//! ```
//!
//! Every interval is described by `t = x - y`, computed from `E_k - E` rather than from two
//! rounded square roots, and by cross-section values near the output energy. No large
//! `sigma = A + B E` intercepts appear, so steep resonance flanks do not lose precision.
//!
//! - Intervals narrower than 0.05 use Gauss-Legendre rules whose error is at rounding level.
//! - Wider intervals use the analytical moments of `exp(-t^2)`, or for `y < 1`, where the two
//!   exponentials nearly cancel, a composite quadrature of their combined kernel.

#![allow(clippy::excessive_precision)] // published coefficients are kept verbatim

use std::f64::consts::PI;
use std::ops::Range;

/// 1/sqrt(pi)
const FRAC_1_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI / 2.0;

// ---------------------------------------------------------------------------------------------
// Error functions
// ---------------------------------------------------------------------------------------------
//
// Coefficients and argument splitting from FreeBSD msun `s_erf.c`:
//
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this software is freely granted, provided
// that this notice is preserved.

const ERX: f64 = 8.45062911510467529297e-01;
const EFX: f64 = 1.28379167095512586316e-01;

/// Numerator and denominator on |x| < 0.84375.
const PP: [f64; 5] = [
    1.28379167095512558561e-01,
    -3.25042107247001499370e-01,
    -2.84817495755985104766e-02,
    -5.77027029648944159157e-03,
    -2.37630166566501626084e-05,
];
const QQ: [f64; 6] = [
    1.0,
    3.97917223959155352819e-01,
    6.50222499887672944485e-02,
    5.08130628187576562776e-03,
    1.32494738004321644526e-04,
    -3.96022827877536812320e-06,
];
/// On 0.84375 <= |x| < 1.25.
const PA: [f64; 7] = [
    -2.36211856075265944077e-03,
    4.14856118683748331666e-01,
    -3.72207876035701323847e-01,
    3.18346619901161753674e-01,
    -1.10894694282396677476e-01,
    3.54783043256182359371e-02,
    -2.16637559486879084300e-03,
];
const QA: [f64; 7] = [
    1.0,
    1.06420880400844228286e-01,
    5.40397917702171048937e-01,
    7.18286544141962662868e-02,
    1.26171219808761642112e-01,
    1.36370839120290507362e-02,
    1.19844998467991074170e-02,
];
/// On 1.25 <= |x| < 1/0.35.
const RA: [f64; 8] = [
    -9.86494403484714822705e-03,
    -6.93858572707181764372e-01,
    -1.05586262253232909814e+01,
    -6.23753324503260060396e+01,
    -1.62396669462573470355e+02,
    -1.84605092906711035994e+02,
    -8.12874355063065934246e+01,
    -9.81432934416914548592e+00,
];
const SA: [f64; 9] = [
    1.0,
    1.96512716674392571292e+01,
    1.37657754143519042600e+02,
    4.34565877475229228821e+02,
    6.45387271733267880336e+02,
    4.29008140027567833386e+02,
    1.08635005541779435134e+02,
    6.57024977031928170135e+00,
    -6.04244152148580987438e-02,
];
/// On 1/0.35 <= |x| < 28.
const RB: [f64; 7] = [
    -9.86494292470009928597e-03,
    -7.99283237680523006574e-01,
    -1.77579549177547519889e+01,
    -1.60636384855821916062e+02,
    -6.37566443368389627722e+02,
    -1.02509513161107724954e+03,
    -4.83519191608651397019e+02,
];
const SB: [f64; 8] = [
    1.0,
    3.03380607434824582924e+01,
    3.25792512996573918826e+02,
    1.53672958608443695994e+03,
    3.19985821950859553908e+03,
    2.55305040643316442583e+03,
    4.74528541206955367215e+02,
    -2.24409524465858183362e+01,
];

fn poly<const N: usize>(x: f64, c: &[f64; N]) -> f64 {
    c.iter().rev().fold(0.0, |s, &c| s * x + c)
}

/// erfc for x >= 1.25.
fn erfc_tail(x: f64) -> f64 {
    if x >= 28.0 {
        return 0.0;
    }
    let s = 1.0 / (x * x);
    let ratio = if x < 1.0 / 0.35 {
        poly(s, &RA) / poly(s, &SA)
    } else {
        poly(s, &RB) / poly(s, &SB)
    };
    // z*z is exact because z keeps only the upper half of the significand.
    let z = f64::from_bits(x.to_bits() & 0xFFFF_FFFF_0000_0000);
    (-z * z - 0.5625).exp() * ((z - x) * (z + x) + ratio).exp() / x
}

/// Error function.
pub fn erf_f64(x: f64) -> f64 {
    let ax = x.abs();
    if x.is_nan() {
        x
    } else if ax < 3.7e-9 {
        // Written to stay accurate for subnormal arguments.
        if ax < 1e-300 {
            (16.0 * x + 16.0 * EFX * x) / 16.0
        } else {
            x + EFX * x
        }
    } else if ax < 0.84375 {
        let z = x * x;
        x + x * (poly(z, &PP) / poly(z, &QQ))
    } else if ax < 1.25 {
        let s = ax - 1.0;
        (ERX + poly(s, &PA) / poly(s, &QA)).copysign(x)
    } else if ax < 6.0 {
        (1.0 - erfc_tail(ax)).copysign(x)
    } else {
        1.0_f64.copysign(x)
    }
}

/// Complementary error function, accurate in relative terms for large positive `x`.
pub fn erfc_f64(x: f64) -> f64 {
    let ax = x.abs();
    if x.is_nan() {
        x
    } else if ax < 0.84375 {
        let z = x * x;
        let y = poly(z, &PP) / poly(z, &QQ);
        if x < 0.25 {
            1.0 - (x + x * y)
        } else {
            0.5 - (x * y + (x - 0.5))
        }
    } else if ax < 1.25 {
        let s = ax - 1.0;
        let r = poly(s, &PA) / poly(s, &QA);
        if x > 0.0 {
            (1.0 - ERX) - r
        } else {
            1.0 + (ERX + r)
        }
    } else if x > 0.0 {
        erfc_tail(x)
    } else {
        2.0 - erfc_tail(ax)
    }
}

// ---------------------------------------------------------------------------------------------
// Broadening
// ---------------------------------------------------------------------------------------------

/// Shape assumed for the cross section below the first tabulated energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LowEnergyExtrapolation {
    /// `sigma(E) = sigma(E_0)`: potential scattering, or zero below a threshold.
    Constant,
    /// `sigma(E) = sigma(E_0) sqrt(E_0 / E)`: exothermic absorption. NJOY2016 `BROADR` applies
    /// this to every reaction, so select it to reproduce `BROADR` near the lowest energies.
    OneOverV,
}

/// Largest effective window: `exp(-t^2)` underflows to zero beyond it.
const MAX_WINDOW_HALF_WIDTH: f64 = 28.0;

/// Settings of [`broaden_onto_grid`].
#[derive(Debug, Clone, Copy)]
pub struct Sigma1Config {
    /// Contributions with `|x - y|` above this are dropped; `exp(-6.5^2)` is about 4e-19.
    /// Values above 28 act as 28, where `exp(-28^2)` is already zero in `f64`.
    pub window_half_width: f64,
    /// Cross section below the first tabulated energy.
    pub low_energy_extrapolation: LowEnergyExtrapolation,
}

impl Default for Sigma1Config {
    fn default() -> Self {
        Self {
            window_half_width: 6.5,
            low_energy_extrapolation: LowEnergyExtrapolation::Constant,
        }
    }
}

/// Broadens a cross section by a temperature increase and evaluates it at `e_out`.
///
/// `(e_in, xs_in)` is interpolated linearly in energy; repeated energies are discontinuities.
/// Above the last point the cross section is constant, below the first it follows
/// `config.low_energy_extrapolation`. `delta_kt_ev` is `k (T2 - T1)` in eV; if it is not
/// positive, the input is only interpolated. Output energies may be in any order, but sorted
/// ones are faster. Output energies that are not finite and positive give NaN, whatever the
/// sign of `delta_kt_ev`, because the integral diverges at zero.
///
/// # Panics
///
/// If the input is empty or its lengths differ, if `e_in` is not finite, non-negative and
/// ascending, if `awr` or the window is not finite and positive, or if `delta_kt_ev` is not
/// finite.
pub fn broaden_onto_grid(
    e_in: &[f64],
    xs_in: &[f64],
    awr: f64,
    delta_kt_ev: f64,
    e_out: &[f64],
    config: Sigma1Config,
) -> Vec<f64> {
    assert_eq!(e_in.len(), xs_in.len(), "energy and cross-section lengths");
    assert!(!e_in.is_empty(), "empty cross-section table");
    assert!(
        e_in.iter().all(|e| e.is_finite() && *e >= 0.0),
        "input energies must be finite and non-negative"
    );
    assert!(
        e_in.windows(2).all(|w| w[0] <= w[1]),
        "input energies must be ascending"
    );
    assert!(
        awr.is_finite() && awr > 0.0,
        "atomic weight ratio must be finite and positive"
    );
    assert!(delta_kt_ev.is_finite(), "delta_kt_ev must be finite");
    assert!(
        config.window_half_width.is_finite() && config.window_half_width > 0.0,
        "window must be finite and positive"
    );
    let config = Sigma1Config {
        window_half_width: config.window_half_width.min(MAX_WINDOW_HALF_WIDTH),
        ..config
    };

    if delta_kt_ev <= 0.0 {
        let low = config.low_energy_extrapolation;
        return e_out
            .iter()
            .map(|&e| {
                if is_valid_output(e) {
                    interpolate(e_in, xs_in, low, e)
                } else {
                    f64::NAN
                }
            })
            .collect();
    }
    let alpha = awr / delta_kt_ev;
    let table = Table {
        e: e_in,
        xs: xs_in,
        x: e_in.iter().map(|&e| (alpha * e).sqrt()).collect(),
        alpha,
        config,
    };
    if e_out.windows(2).all(|w| w[0] <= w[1]) {
        return table.broaden_sorted(e_out);
    }
    let mut order: Vec<usize> = (0..e_out.len()).collect();
    order.sort_by(|&a, &b| e_out[a].total_cmp(&e_out[b]));
    let sorted: Vec<f64> = order.iter().map(|&i| e_out[i]).collect();
    let mut out = vec![0.0; e_out.len()];
    for (&i, v) in order.iter().zip(table.broaden_sorted(&sorted)) {
        out[i] = v;
    }
    out
}

fn is_valid_output(e: f64) -> bool {
    e.is_finite() && e > 0.0
}

fn interpolate(e: &[f64], xs: &[f64], low: LowEnergyExtrapolation, at: f64) -> f64 {
    let k = e.partition_point(|&v| v <= at);
    if k == 0 {
        match low {
            LowEnergyExtrapolation::Constant => xs[0],
            LowEnergyExtrapolation::OneOverV => xs[0] * (e[0] / at).sqrt(),
        }
    } else if k == e.len() {
        xs[k - 1]
    } else {
        let f = (at - e[k - 1]) / (e[k] - e[k - 1]);
        xs[k - 1] + (xs[k] - xs[k - 1]) * f
    }
}

struct Table<'a> {
    e: &'a [f64],
    xs: &'a [f64],
    /// sqrt(alpha E)
    x: Vec<f64>,
    alpha: f64,
    config: Sigma1Config,
}

impl Table<'_> {
    fn broaden_sorted(&self, e_out: &[f64]) -> Vec<f64> {
        /// Below this many output points a thread costs more than it saves.
        const MIN_POINTS_PER_THREAD: usize = 512;
        let threads = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(e_out.len() / MIN_POINTS_PER_THREAD);
        let mut out = vec![0.0; e_out.len()];
        if threads < 2 {
            self.broaden_chunk(e_out, &mut out);
            return out;
        }
        // Work per point varies strongly with energy, so hand out more chunks than threads.
        let size = e_out.len().div_ceil(threads * 8);
        {
            let jobs = std::sync::Mutex::new(e_out.chunks(size).zip(out.chunks_mut(size)));
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| loop {
                        let job = jobs.lock().expect("job queue").next();
                        let Some((e, out)) = job else { break };
                        self.broaden_chunk(e, out);
                    });
                }
            });
        }
        out
    }

    fn broaden_chunk(&self, e_out: &[f64], out: &mut [f64]) {
        let w = self.config.window_half_width;
        // Points first..end are those strictly inside the window; both ends only move up.
        let start = e_out.first().map_or(0.0, |&e| (self.alpha * e).sqrt());
        let mut first = self.x.partition_point(|&x| x <= start - w);
        let mut end = first;
        for (&e, out) in e_out.iter().zip(out) {
            if !is_valid_output(e) {
                *out = f64::NAN;
                continue;
            }
            let y = (self.alpha * e).sqrt();
            while first < self.x.len() && self.x[first] <= y - w {
                first += 1;
            }
            end = end.max(first);
            while end < self.x.len() && self.x[end] < y + w {
                end += 1;
            }
            *out = self.broaden_point(e, y, first..end);
        }
    }

    fn broaden_point(&self, e: f64, y: f64, inside: Range<usize>) -> f64 {
        let w = self.config.window_half_width;
        let last = self.x.len() - 1;
        let kernel = Kernel { y, w };
        // x_k - y without subtracting two rounded square roots
        let offset = |k: usize| self.alpha * (self.e[k] - e) / (self.x[k] + y);

        let mut sum = 0.0;
        if inside.start == 0 && self.x[0] > 0.0 {
            let (t0, s0) = (offset(0), self.xs[0]);
            sum += match self.config.low_energy_extrapolation {
                LowEnergyExtrapolation::Constant => kernel.linear(-y, t0, s0, s0),
                LowEnergyExtrapolation::OneOverV => kernel.one_over_v(t0, s0 * self.x[0]),
            };
        }
        // Intervals overlapping the window start one point before the first inside point.
        let mut k = inside.start.saturating_sub(1);
        let mut t0 = offset(k);
        while k < last && k < inside.end {
            let t1 = offset(k + 1);
            if self.e[k + 1] > self.e[k] {
                sum += kernel.linear(t0, t1, self.xs[k], self.xs[k + 1]);
            }
            t0 = t1;
            k += 1;
        }
        if inside.end > last {
            let s = self.xs[last];
            sum += kernel.linear(offset(last).max(-w), w, s, s);
        }
        sum * FRAC_1_SQRT_PI
    }
}

/// Integrals over `x = y + t` of `(x/y)^2 sigma [exp(-(x-y)^2) - exp(-(x+y)^2)]`,
/// without the factor 1/sqrt(pi).
struct Kernel {
    y: f64,
    w: f64,
}

impl Kernel {
    /// Below this `y` the two exponentials are combined before integrating.
    const COMBINED_BELOW: f64 = 1.0;

    /// Cross section linear in energy from `s0` at `t0` to `s1` at `t1`.
    #[inline]
    fn linear(&self, t0: f64, t1: f64, s0: f64, s1: f64) -> f64 {
        // Limits chosen so that the error of each rule stays at rounding level.
        let width = t1 - t0;
        if width <= 0.0 {
            0.0
        } else if width < 1e-4 {
            self.narrow(&GAUSS_2, t0, t1, s0, s1)
        } else if width < 5e-3 {
            self.narrow(&GAUSS_3, t0, t1, s0, s1)
        } else if width < 0.05 {
            self.narrow(&GAUSS_4, t0, t1, s0, s1)
        } else {
            self.wide(t0, t1, s0, s1)
        }
    }

    #[inline]
    fn narrow<const N: usize>(
        &self,
        rule: &[(f64, f64); N],
        t0: f64,
        t1: f64,
        s0: f64,
        s1: f64,
    ) -> f64 {
        let y = self.y;
        let half = 0.5 * (t1 - t0);
        let mid = 0.5 * (t0 + t1);
        let base = t0 + 2.0 * y;
        // (E' - E_0) / (E_1 - E_0) = (t - t0)(t + t0 + 2y) / [(t1 - t0)(t1 + t0 + 2y)]
        let slope = (s1 - s0) / (t1 + base);
        let mut sum = 0.0;
        for &(node, weight) in rule {
            let d = half * node;
            let t = mid + d;
            let s = s0 + slope * (0.5 * (1.0 + node)) * (t + base);
            let r = 1.0 + t / y;
            // exp(-t^2) relative to the midpoint: one exponential serves all nodes.
            let mut f = weight * s * r * r * exp_small(-(mid + t) * d);
            let mirror = 4.0 * y * (y + t);
            if mirror < 40.0 {
                f *= -(-mirror).exp_m1();
            }
            sum += f;
        }
        sum * half * (-mid * mid).exp()
    }

    fn wide(&self, t0: f64, t1: f64, s0: f64, s1: f64) -> f64 {
        let y = self.y;
        // sigma = s0 + c (x^2 - x0^2)
        let c = (s1 - s0) / ((t1 - t0) * (t1 + t0 + 2.0 * y));
        if y < Self::COMBINED_BELOW {
            return self.composite(t0, t1, |t| s0 + c * (t - t0) * (t + t0 + 2.0 * y));
        }
        let at_y = s0 - c * t0 * (t0 + 2.0 * y);
        // The mirror term has t = x + y, which is the same polynomial with y negated.
        self.quartic(y, t0, t1, at_y, c) - self.quartic(-y, t0 + 2.0 * y, t1 + 2.0 * y, at_y, c)
    }

    /// Integral of `(1 + t/y)^2 [at_y + c (2 y t + t^2)] exp(-t^2)` inside the window.
    fn quartic(&self, y: f64, t0: f64, t1: f64, at_y: f64, c: f64) -> f64 {
        let (t0, t1) = (t0.max(-self.w), t1.min(self.w));
        if t0 >= t1 {
            return 0.0;
        }
        let m = moments(t0, t1);
        let (q1, q2) = (2.0 / y, 1.0 / (y * y));
        let (s0, s1, s2) = (at_y, 2.0 * y * c, c);
        s0 * m[0]
            + (s1 + q1 * s0) * m[1]
            + (s2 + q1 * s1 + q2 * s0) * m[2]
            + (q1 * s2 + q2 * s1) * m[3]
            + q2 * s2 * m[4]
    }

    /// `sigma = strength / x` from `x = 0` up to `t1`.
    fn one_over_v(&self, t1: f64, strength: f64) -> f64 {
        let y = self.y;
        if y < Self::COMBINED_BELOW {
            return self.composite(-y, t1, |t| strength / (y + t));
        }
        let term = |y: f64, t0: f64, t1: f64| {
            let (t0, t1) = (t0.max(-self.w), t1.min(self.w));
            if t0 >= t1 {
                return 0.0;
            }
            let m = moments(t0, t1);
            strength / y * (m[0] + m[1] / y)
        };
        // As in `wide`, the mirror term is the same polynomial with y negated.
        term(y, -y, t1) - term(-y, y, t1 + 2.0 * y)
    }

    fn composite(&self, t0: f64, t1: f64, sigma: impl Fn(f64) -> f64) -> f64 {
        const MAX_PANEL: f64 = 0.5;
        let y = self.y;
        let t1 = t1.min(self.w);
        if t0 >= t1 {
            return 0.0;
        }
        let panels = ((t1 - t0) / MAX_PANEL).ceil();
        let half = 0.5 * (t1 - t0) / panels;
        let mut sum = 0.0;
        for i in 0..panels as usize {
            let mid = t0 + half * (2 * i + 1) as f64;
            for &(node, weight) in &GAUSS_8 {
                let t = mid + half * node;
                let r = 1.0 + t / y;
                let mirror = -(-4.0 * y * (y + t)).exp_m1();
                sum += weight * sigma(t) * r * r * (-t * t).exp() * mirror;
            }
        }
        sum * half
    }
}

/// `Int_{t0}^{t1} t^n exp(-t^2) dt` for n = 0..=4.
fn moments(t0: f64, t1: f64) -> [f64; 5] {
    // Differences of the small tail function keep precision away from the origin.
    let erf_difference = if t0 >= 0.0 {
        erfc_f64(t0) - erfc_f64(t1)
    } else if t1 <= 0.0 {
        erfc_f64(-t1) - erfc_f64(-t0)
    } else {
        erf_f64(t1) - erf_f64(t0)
    };
    let (g0, g1) = ((-t0 * t0).exp(), (-t1 * t1).exp());
    let m0 = 0.5 * PI.sqrt() * erf_difference;
    let m1 = 0.5 * (g0 - g1);
    let m2 = 0.5 * (t0 * g0 - t1 * g1 + m0);
    let m3 = 0.5 * (t0 * t0 * g0 - t1 * t1 * g1) + m1;
    let m4 = 0.5 * (t0.powi(3) * g0 - t1.powi(3) * g1) + 1.5 * m2;
    [m0, m1, m2, m3, m4]
}

/// `exp(z)`, using a Taylor series for the small arguments of narrow intervals.
#[inline]
fn exp_small(z: f64) -> f64 {
    if z.abs() > 0.02 {
        return z.exp();
    }
    // The first neglected term is below 0.02^8 / 8! = 7e-19.
    const C: [f64; 8] = [
        1.0,
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
    ];
    poly(z, &C)
}

// Gauss-Legendre (node, weight) pairs on [-1, 1].
const GAUSS_2: [(f64, f64); 2] = [(-0.577350269189625765, 1.0), (0.577350269189625765, 1.0)];
const GAUSS_3: [(f64, f64); 3] = [
    (-0.774596669241483377, 5.0 / 9.0),
    (0.0, 8.0 / 9.0),
    (0.774596669241483377, 5.0 / 9.0),
];
const GAUSS_4: [(f64, f64); 4] = [
    (-0.861136311594052575, 0.347854845137453857),
    (-0.339981043584856265, 0.652145154862546143),
    (0.339981043584856265, 0.652145154862546143),
    (0.861136311594052575, 0.347854845137453857),
];
const GAUSS_8: [(f64, f64); 8] = [
    (-0.960289856497536232, 0.101228536290376259),
    (-0.796666477413626740, 0.222381034453374471),
    (-0.525532409916328986, 0.313706645877887287),
    (-0.183434642495649805, 0.362683783378361983),
    (0.183434642495649805, 0.362683783378361983),
    (0.525532409916328986, 0.313706645877887287),
    (0.796666477413626740, 0.222381034453374471),
    (0.960289856497536232, 0.101228536290376259),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdf5::EndfNuclide;

    const AWR: f64 = 236.0058;
    const ONE_OVER_V: Sigma1Config = Sigma1Config {
        window_half_width: 6.5,
        low_energy_extrapolation: LowEnergyExtrapolation::OneOverV,
    };

    fn log_grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
        let step = (hi / lo).ln() / (n - 1) as f64;
        (0..n).map(|i| lo * (step * i as f64).exp()).collect()
    }

    fn max_rel(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(a, b)| (a / b - 1.0).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn error_functions_match_reference() {
        // (x, erf, erfc) from mpmath with 40 digits
        #[rustfmt::skip]
        let reference = [
            (1e-10, 1.1283791670955126e-10, 0.999999999887162),
            (0.001, 0.0011283787909692365, 0.9988716212090307),
            (0.2, 0.22270258921047847, 0.7772974107895215),
            (0.25, 0.27632639016823696, 0.7236736098317631),
            (0.5, 0.5204998778130465, 0.4795001221869535),
            (0.84, 0.7651427114549945, 0.23485728854500548),
            (0.85, 0.7706680576083526, 0.22933194239164748),
            (1.0, 0.8427007929497149, 0.15729920705028513),
            (1.2, 0.9103139782296353, 0.08968602177036464),
            (1.25, 0.9229001282564583, 0.07709987174354177),
            (2.0, 0.9953222650189527, 0.004677734981047266),
            (2.8, 0.9999249868053346, 7.501319466545911e-05),
            (2.9, 0.9999589021219005, 4.109787809945886e-05),
            (4.0, 0.9999999845827421, 1.541725790028002e-08),
            (5.9, 0.9999999999999999, 7.190409783550478e-17),
            (6.5, 1.0, 3.8421483271206475e-20),
            (10.0, 1.0, 2.088487583762545e-45),
            (20.0, 1.0, 5.395865611607901e-176),
            (26.0, 1.0, 5.663192408856143e-296),
        ];
        for (x, erf, erfc) in reference {
            assert!((erf_f64(x) / erf - 1.0).abs() < 1e-15, "erf({x})");
            assert!((erfc_f64(x) / erfc - 1.0).abs() < 1e-15, "erfc({x})");
            assert_eq!(erf_f64(-x), -erf_f64(x));
        }
        assert_eq!((erf_f64(0.0), erfc_f64(0.0)), (0.0, 1.0));
        assert_eq!(
            (erf_f64(f64::INFINITY), erfc_f64(f64::INFINITY)),
            (1.0, 0.0)
        );
        assert_eq!(erfc_f64(f64::NEG_INFINITY), 2.0);
        assert!(erf_f64(f64::NAN).is_nan() && erfc_f64(f64::NAN).is_nan());
    }

    #[test]
    fn constant_cross_section_matches_formula() {
        let e_out = log_grid(1e-5, 2e4, 400);
        let kt = 0.0253;
        let exact: Vec<f64> = e_out
            .iter()
            .map(|e| {
                let y = (AWR * e / kt).sqrt();
                let edge = (-y * y).exp() * FRAC_1_SQRT_PI / y;
                10.0 * ((1.0 + 0.5 / (y * y)) * erf_f64(y) + edge)
            })
            .collect();
        // Coarse, fine and single-point tables exercise the different integration rules.
        for n in [2, 30, 3_000, 100_000] {
            let e_in = log_grid(1e-5, 3e4, n);
            let config = Sigma1Config::default();
            let got = broaden_onto_grid(&e_in, &vec![10.0; n], AWR, kt, &e_out, config);
            let err = max_rel(&got, &exact);
            assert!(err < 1e-13, "{n} points: {err:e}");
        }
        let got = broaden_onto_grid(&[1.0], &[10.0], AWR, kt, &e_out, Sigma1Config::default());
        assert!(max_rel(&got, &exact) < 1e-13);
    }

    #[test]
    fn one_over_v_is_invariant() {
        // The table is linear between points, so resolve 1/v to better than the tolerance.
        let e_in = log_grid(0.5, 2.0, 1_500_000);
        let xs: Vec<f64> = e_in.iter().map(|e| 3.0 / e.sqrt()).collect();
        let e_out = log_grid(1e-4, 1.2, 60);
        let exact: Vec<f64> = e_out.iter().map(|e| 3.0 / e.sqrt()).collect();
        let got = broaden_onto_grid(&e_in, &xs, AWR, 0.0253, &e_out, ONE_OVER_V);
        let err = max_rel(&got, &exact);
        assert!(err < 1e-12, "{err:e}");
    }

    /// Single-level Breit-Wigner capture shape near the first U-238 resonance.
    fn breit_wigner(e: f64) -> f64 {
        let u = (e - 6.674) / (0.5 * 0.0245);
        20_000.0 / (1.0 + u * u)
    }

    fn resonance_grid(n: usize) -> Vec<f64> {
        // Fine at the peak, coarser in the wings
        let limit = 12.0_f64;
        (0..n)
            .map(|i| {
                let u = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
                6.674 + 4.0 * (limit * u).sinh() / limit.sinh()
            })
            .collect()
    }

    #[test]
    fn resonance_broadens_and_conserves_reaction_rate() {
        let e = resonance_grid(20_001);
        let xs: Vec<f64> = e.iter().map(|&e| breit_wigner(e)).collect();
        let kt = 0.0253;
        let hot = broaden_onto_grid(&e, &xs, AWR, kt, &e, Sigma1Config::default());
        let peak = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        assert!(peak(&hot) < 0.5 * peak(&xs));
        // The exact kernel conserves the integral of sigma * sqrt(E) up to edge losses.
        let integral = |v: &[f64]| -> f64 {
            (1..e.len())
                .map(|i| {
                    let f = |j: usize| v[j] * e[j].sqrt();
                    0.5 * (f(i) + f(i - 1)) * (e[i] - e[i - 1])
                })
                .sum()
        };
        let ratio = integral(&hot) / integral(&xs);
        assert!((ratio - 1.0).abs() < 1e-4, "{ratio}");
    }

    #[test]
    fn successive_broadening_equals_one_step() {
        let e = resonance_grid(2_001);
        let xs: Vec<f64> = e.iter().map(|&e| breit_wigner(e)).collect();
        let (kt1, kt2) = (0.021543, 0.10341); // 250 K and 1200 K
        let probe: Vec<f64> = (0..200).map(|i| 6.0 + 0.007 * f64::from(i)).collect();
        let config = Sigma1Config::default();
        let one = broaden_onto_grid(&e, &xs, AWR, kt2, &probe, config);
        let two_steps = |n: u32| {
            let step = 8.0 / f64::from(n);
            let grid: Vec<f64> = (0..=n).map(|i| 3.0 + step * f64::from(i)).collect();
            let warm = broaden_onto_grid(&e, &xs, AWR, kt1, &grid, config);
            broaden_onto_grid(&grid, &warm, AWR, kt2 - kt1, &probe, config)
        };
        // Tabulating the 250 K curve adds an interpolation error proportional to step^2, which
        // is not part of the identity; Richardson extrapolation removes it.
        let (coarse, fine) = (two_steps(16_000), two_steps(32_000));
        let two: Vec<f64> = coarse
            .iter()
            .zip(&fine)
            .map(|(c, f)| f + (f - c) / 3.0)
            .collect();
        let err = max_rel(&two, &one);
        assert!(err < 1e-10, "{err:e}");
    }

    #[test]
    fn steep_narrow_intervals_do_not_cancel() {
        // A step refined to 1e-9 eV at 10 keV: any A + B E form loses about ten digits here.
        let e0 = 1e4;
        let kt = 0.0253;
        let broaden = |width: f64| {
            let e = [9e3, e0 - width, e0 + width, 1.1e4];
            let xs = [1.0, 1.0, 1e4, 1e4];
            broaden_onto_grid(&e, &xs, AWR, kt, &[e0], Sigma1Config::default())[0]
        };
        // Step function: 1/2 (1 + 1e4) (1 + 1/(2 y^2)) plus the first-moment term.
        let y = (AWR * e0 / kt).sqrt();
        let exact = 0.5 * 10_001.0 * (1.0 + 0.5 / (y * y)) + 9_999.0 * FRAC_1_SQRT_PI / y;
        assert!((broaden(1e-9) / exact - 1.0).abs() < 1e-13);
        assert!((broaden(1e-6) / exact - 1.0).abs() < 1e-12);
    }

    #[test]
    fn no_temperature_change_interpolates() {
        let (e, xs) = ([1.0, 2.0, 4.0], [10.0, 20.0, 0.0]);
        let out = [3.0, 0.25, 1.0, 1.5, 9.0];
        let config = Sigma1Config::default();
        let got = broaden_onto_grid(&e, &xs, AWR, 0.0, &out, config);
        assert_eq!(got, [10.0, 10.0, 10.0, 15.0, 0.0]);
        let got = broaden_onto_grid(&e, &xs, AWR, -1.0, &out, ONE_OVER_V);
        assert_eq!(got[1], 20.0);
    }

    #[test]
    fn output_order_does_not_matter() {
        let e = resonance_grid(2_001);
        let xs: Vec<f64> = e.iter().map(|&e| breit_wigner(e)).collect();
        let config = Sigma1Config::default();
        let reversed: Vec<f64> = e.iter().rev().copied().collect();
        let a = broaden_onto_grid(&e, &xs, AWR, 0.0253, &e, config);
        let mut b = broaden_onto_grid(&e, &xs, AWR, 0.0253, &reversed, config);
        b.reverse();
        assert_eq!(a, b);
        assert!(broaden_onto_grid(&e, &xs, AWR, 0.0253, &[0.0], config)[0].is_nan());
    }

    #[test]
    fn u238_elastic_matches_njoy() {
        let Some(home) = std::env::var_os("HOME") else {
            return;
        };
        let path =
            std::path::PathBuf::from(home).join("openmc/data/endfb-viii.0-hdf5/neutron/U238.h5");
        if !path.exists() {
            eprintln!("skipped: {} not found", path.display());
            return;
        }
        let u = EndfNuclide::open(path).unwrap();
        let (e0, xs0) = u.reaction_full_grid(2, "0K").unwrap();
        // The library's "294K" is 293.6 K.
        for (label, kelvin) in [("294K", 293.6), ("1200K", 1200.0)] {
            let (e, njoy) = u.reaction_full_grid(2, label).unwrap();
            let window = e.partition_point(|&e| e < 6.0)..e.partition_point(|&e| e <= 7.5);
            let (e, njoy) = (&e[window.clone()], &njoy[window]);
            assert!(e.len() > 100);
            let error = |kt: f64, config: Sigma1Config| {
                max_rel(&broaden_onto_grid(&e0, &xs0, u.awr, kt, e, config), njoy)
            };
            // The library stores kT to five digits, which alone shifts the flanks by 5e-5.
            let stored = error(u.kt_ev(label).unwrap(), Sigma1Config::default());
            // With the unrounded kT and the cutoff of BROADR (`atop = 4`), only the
            // seven-digit rounding of the NJOY output is left.
            let njoy_settings = Sigma1Config {
                window_half_width: 4.0,
                ..ONE_OVER_V
            };
            let same = error(kelvin * 8.617333262e-5, njoy_settings);
            eprintln!("U238 elastic {label}, 6-7.5 eV: stored kT {stored:.2e}, BROADR settings {same:.2e}");
            assert!(stored < 1e-4, "{label}: {stored:e}");
            assert!(same < 1e-6, "{label}: {same:e}");
        }
    }

    #[test]
    fn huge_window_terminates_and_matches_the_default() {
        let e_in = log_grid(1e-5, 1.0, 50);
        let xs: Vec<f64> = e_in.iter().map(|e| 3.0 / e.sqrt()).collect();
        // y = sqrt(AWR E / kT) is 0.3 to 0.97 for the first three points and 97 for the last.
        let e_out = [1e-5, 3e-5, 1e-4, 1.0];
        assert!((AWR * e_out[2] / 0.0253).sqrt() < 1.0);
        for extrapolation in [
            LowEnergyExtrapolation::Constant,
            LowEnergyExtrapolation::OneOverV,
        ] {
            let broaden = |window_half_width| {
                let config = Sigma1Config {
                    window_half_width,
                    low_energy_extrapolation: extrapolation,
                };
                broaden_onto_grid(&e_in, &xs, AWR, 0.0253, &e_out, config)
            };
            let huge = broaden(1e300);
            assert_eq!(huge, broaden(28.0));
            let err = max_rel(&huge, &broaden(6.5));
            assert!(err < 1e-12, "{err:e}");
        }
    }

    #[test]
    fn invalid_output_energies_give_nan_at_any_temperature_change() {
        let out = [
            0.0,
            -0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.5,
        ];
        for config in [Sigma1Config::default(), ONE_OVER_V] {
            for delta_kt in [0.0, -1.0, 0.0253] {
                let got =
                    broaden_onto_grid(&[1.0, 2.0], &[10.0, 20.0], AWR, delta_kt, &out, config);
                assert!(got[..6].iter().all(|v| v.is_nan()), "{delta_kt}: {got:?}");
                assert!(got[6].is_finite());
            }
        }
    }

    fn broaden_pair(e_in: [f64; 2], awr: f64, delta_kt: f64, window_half_width: f64) {
        let config = Sigma1Config {
            window_half_width,
            ..Sigma1Config::default()
        };
        broaden_onto_grid(&e_in, &[1.0, 1.0], awr, delta_kt, &[1.0], config);
    }

    #[test]
    #[should_panic(expected = "finite and non-negative")]
    fn negative_input_energy_panics() {
        broaden_pair([-1.0, 2.0], AWR, 0.0253, 6.5);
    }

    #[test]
    #[should_panic(expected = "finite and non-negative")]
    fn infinite_input_energy_panics() {
        broaden_pair([1.0, f64::INFINITY], AWR, 0.0253, 6.5);
    }

    #[test]
    #[should_panic(expected = "ascending")]
    fn unsorted_input_energies_panic() {
        broaden_pair([2.0, 1.0], AWR, 0.0253, 6.5);
    }

    #[test]
    #[should_panic(expected = "delta_kt_ev must be finite")]
    fn nan_temperature_change_panics() {
        broaden_pair([1.0, 2.0], AWR, f64::NAN, 6.5);
    }

    #[test]
    #[should_panic(expected = "atomic weight ratio")]
    fn infinite_weight_ratio_panics() {
        broaden_pair([1.0, 2.0], f64::INFINITY, 0.0253, 6.5);
    }

    #[test]
    #[should_panic(expected = "window must be")]
    fn infinite_window_panics() {
        broaden_pair([1.0, 2.0], AWR, 0.0253, f64::INFINITY);
    }
}
