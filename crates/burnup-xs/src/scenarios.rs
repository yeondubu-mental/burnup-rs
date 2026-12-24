//! Analytical benchmarks: Xe-135 and Sm-149 after shutdown, and Way-Wigner decay heat.

/// I-135 and Xe-135 inventories a time `t_s` after shutdown.
///
/// Solves `I-135 -> Xe-135 ->` at zero flux. The result stays accurate as the
/// two decay constants approach each other.
pub fn xe135_shutdown_analytical(
    i0: f64,
    xe0: f64,
    lambda_i: f64,
    lambda_xe: f64,
    t_s: f64,
) -> (f64, f64) {
    let iodine = i0 * (-lambda_i * t_s).exp();
    // (exp(-lambda_i t) - exp(-lambda_xe t)) / (lambda_xe - lambda_i), which is
    // symmetric in the two constants, written without cancellation.
    let x = (lambda_xe - lambda_i).abs() * t_s;
    let ratio = if x == 0.0 { 1.0 } else { -(-x).exp_m1() / x };
    let ingrowth = t_s * (-lambda_i.min(lambda_xe) * t_s).exp() * ratio;
    let xenon = xe0 * (-lambda_xe * t_s).exp() + i0 * lambda_i * ingrowth;
    (iodine, xenon)
}

/// Time after shutdown \[s\] at which Xe-135 peaks, or `None` if it does not
/// rise after shutdown.
pub fn xe135_peak_time_s(i0: f64, xe0: f64, lambda_i: f64, lambda_xe: f64) -> Option<f64> {
    let production = lambda_i * i0;
    let net = production - lambda_xe * xe0;
    if net.is_nan() || net <= 0.0 || production <= 0.0 {
        return None;
    }
    // With u = lambda_xe / lambda_i - 1, the argument of the logarithm in the
    // textbook formula equals 1 + u * net / production.
    let rise = net / production;
    let u = (lambda_xe - lambda_i) / lambda_i;
    let t = if u == 0.0 {
        rise / lambda_i
    } else {
        (u * rise).ln_1p() / (u * lambda_i)
    };
    // A stable daughter grows forever and has no finite peak time.
    t.is_finite().then_some(t)
}

/// Pm-149 and Sm-149 inventories a time `t_s` after shutdown; Sm-149 is stable.
pub fn sm149_shutdown_analytical(pm0: f64, sm0: f64, lambda_pm: f64, t_s: f64) -> (f64, f64) {
    let x = -lambda_pm * t_s;
    (pm0 * x.exp(), sm0 - pm0 * x.exp_m1())
}

/// Way-Wigner (1948) fission-product decay heat as a fraction of the operating
/// power, `t_cool_s` after shutdown following `t_irr_s` of operation.
///
/// Evaluates `0.0622 * (t^-0.2 - (t + T)^-0.2)`. The formula diverges at zero
/// cooling time, where the result is infinite; negative times give NaN.
pub fn way_wigner_decay_heat_ratio(t_cool_s: f64, t_irr_s: f64) -> f64 {
    if t_cool_s < 0.0 || t_irr_s < 0.0 {
        return f64::NAN;
    }
    if t_irr_s == 0.0 {
        return 0.0;
    }
    // Factored to avoid cancellation when t_irr_s << t_cool_s.
    let bracket = -(-0.2 * (t_irr_s / t_cool_s).ln_1p()).exp_m1();
    0.0622 * t_cool_s.powf(-0.2) * bracket
}

/// Way-Wigner decay heat \[W\]. See [`way_wigner_decay_heat_ratio`].
pub fn way_wigner_decay_heat_w(power_w: f64, t_cool_s: f64, t_irr_s: f64) -> f64 {
    power_w * way_wigner_decay_heat_ratio(t_cool_s, t_irr_s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burnup_cram::{cram48, DepletionChain};
    use std::f64::consts::LN_2;

    const HOUR: f64 = 3600.0;
    const LAMBDA_I: f64 = LN_2 / (6.57 * HOUR);
    const LAMBDA_XE: f64 = LN_2 / (9.14 * HOUR);

    fn assert_rel(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "got {got:e}, want {want:e}"
        );
    }

    /// Equilibrium I-135 and Xe-135 per unit fission rate density.
    fn equilibrium(flux: f64) -> (f64, f64) {
        let (yield_i, yield_xe, sigma_xe) = (0.0639, 0.00237, 2.65e-18);
        (
            yield_i / LAMBDA_I,
            (yield_i + yield_xe) / (LAMBDA_XE + sigma_xe * flux),
        )
    }

    #[test]
    fn xenon_peaks_about_ten_hours_after_shutdown() {
        let (i0, xe0) = equilibrium(3e14);
        let t = xe135_peak_time_s(i0, xe0, LAMBDA_I, LAMBDA_XE).unwrap();
        assert!((9.0..11.0).contains(&(t / HOUR)), "{} h", t / HOUR);

        // Textbook form of the same expression.
        let d = LAMBDA_XE - LAMBDA_I;
        let arg = LAMBDA_XE / LAMBDA_I * (1.0 - d / LAMBDA_I * xe0 / i0);
        assert_rel(t, arg.ln() / d, 1e-13);

        // Production and decay balance at the peak.
        let (i, xe) = xe135_shutdown_analytical(i0, xe0, LAMBDA_I, LAMBDA_XE, t);
        assert_rel(LAMBDA_I * i, LAMBDA_XE * xe, 1e-13);
        assert!(xe > xe0);
    }

    #[test]
    fn no_xenon_peak_without_initial_rise() {
        let (i0, xe0) = equilibrium(1e10);
        assert_eq!(xe135_peak_time_s(i0, xe0, LAMBDA_I, LAMBDA_XE), None);
        assert_eq!(xe135_peak_time_s(0.0, 1.0, LAMBDA_I, LAMBDA_XE), None);
        assert_eq!(xe135_peak_time_s(0.0, 0.0, LAMBDA_I, LAMBDA_XE), None);
        assert_eq!(xe135_peak_time_s(1.0, 0.0, LAMBDA_I, 0.0), None);
    }

    #[test]
    fn equal_decay_constants() {
        let (l, t) = (LAMBDA_I, 5.0 * HOUR);
        let limit = (2.0 + 3.0 * l * t) * (-l * t).exp();
        for lambda_xe in [l, l * (1.0 + 1e-14), l * (1.0 - 1e-14)] {
            let (_, xe) = xe135_shutdown_analytical(3.0, 2.0, l, lambda_xe, t);
            assert_rel(xe, limit, 1e-13);
            let peak = xe135_peak_time_s(3.0, 2.0, l, lambda_xe).unwrap();
            assert_rel(peak, (1.0 - 2.0 / 3.0) / l, 1e-13);
        }
    }

    #[test]
    fn bateman_solution_matches_cram48() {
        let xml = format!(
            r#"<depletion_chain>
  <nuclide name="I135" half_life="{}" decay_modes="1">
    <decay type="beta-" target="Xe135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Xe135" half_life="{}" decay_modes="1">
    <decay type="beta-" target="Cs135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Cs135"/>
</depletion_chain>"#,
            6.57 * HOUR,
            9.14 * HOUR
        );
        let chain = DepletionChain::from_xml_str(&xml).unwrap();
        let (lambda_i, lambda_xe) = (
            chain.nuclides[0].decay_constant(),
            chain.nuclides[1].decay_constant(),
        );
        let (i0, xe0) = equilibrium(3e14);
        for hours in [0.1, 1.0, 10.0, 30.0, 72.0] {
            let t = hours * HOUR;
            let n = cram48(&chain.decay_matrix(), &[i0, xe0, 0.0], t, 1).unwrap();
            let (i, xe) = xe135_shutdown_analytical(i0, xe0, lambda_i, lambda_xe, t);
            assert_rel(n[0], i, 1e-13);
            assert_rel(n[1], xe, 1e-13);
        }
    }

    #[test]
    fn samarium_absorbs_all_promethium() {
        let lambda = LN_2 / (53.08 * HOUR);
        assert_eq!(sm149_shutdown_analytical(3.0, 2.0, lambda, 0.0), (3.0, 2.0));
        let (pm, sm) = sm149_shutdown_analytical(3.0, 2.0, lambda, 53.08 * HOUR);
        assert_rel(pm, 1.5, 1e-14);
        assert_rel(sm, 3.5, 1e-14);
        let (pm, sm) = sm149_shutdown_analytical(3.0, 2.0, lambda, 1e9);
        assert!(pm < 1e-300);
        assert_eq!(sm, 5.0);
    }

    #[test]
    fn way_wigner_is_positive_and_decreasing() {
        let year = 365.25 * 24.0 * HOUR;
        let mut previous = f64::INFINITY;
        for k in 0..=80 {
            let t = 10f64.powf(k as f64 / 10.0);
            let ratio = way_wigner_decay_heat_ratio(t, year);
            assert!(ratio > 0.0 && ratio < previous);
            assert_rel(
                ratio,
                0.0622 * (t.powf(-0.2) - (t + year).powf(-0.2)),
                1e-12,
            );
            previous = ratio;
        }
        // Longer operation leaves more decay heat.
        assert!(
            way_wigner_decay_heat_ratio(HOUR, year) > way_wigner_decay_heat_ratio(HOUR, 0.1 * year)
        );
        assert_eq!(
            way_wigner_decay_heat_w(3e9, HOUR, year),
            3e9 * way_wigner_decay_heat_ratio(HOUR, year)
        );
        assert_eq!(way_wigner_decay_heat_ratio(HOUR, 0.0), 0.0);
        assert!(way_wigner_decay_heat_ratio(-1.0, year).is_nan());
    }
}
