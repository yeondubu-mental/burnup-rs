//! Depletion time integration at constant power or constant flux.
//!
//! The schemes and the power normalization follow OpenMC 0.16.0
//! (`IndependentOperator` with `normalization_mode="fission-q"`). One-group
//! cross sections and fission yields are constant in time, so the
//! transmutation matrix is `D + flux * R`, with `D` the decay matrix and `R`
//! the reaction matrix at unit flux.

use burnup_cram::{
    compute_metrics, CramOrder, CramSolver, CscMatrix, DepletionChain, InventoryMetrics,
    SolverError,
};

use crate::collapse::MicroXsLibrary;

/// Quantity held constant over a depletion step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NormalizationMode {
    /// Fission power \[W\]; zero means pure decay.
    ConstantPower { power_w: f64 },
    /// Neutron flux \[n/cm²-s\]; zero means pure decay.
    ConstantFlux { flux_n_cm2_s: f64 },
}

/// Time integration scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeIntegrator {
    /// Constant extrapolation, first order (OpenMC `PredictorIntegrator`).
    Predictor,
    /// Constant extrapolation, constant midpoint, second order (OpenMC `CECMIntegrator`).
    CeCm,
    /// Commutator-free Lie integrator, fourth order (OpenMC `CF4Integrator`).
    Cf4,
}

/// Length \[s\] and normalization of one depletion step.
#[derive(Debug, Clone, Copy)]
pub struct DepletionStep {
    pub dt: f64,
    pub mode: NormalizationMode,
}

/// State at the end of a depletion step, or the initial state.
#[derive(Debug, Clone)]
pub struct StepSnapshot {
    pub time_s: f64,
    /// Flux at the beginning of the step that led here; zero for the initial
    /// state and after decay steps.
    pub flux_n_cm2_s: f64,
    /// Inventory in atoms, ordered as in the chain.
    pub atoms: Vec<f64>,
    pub metrics: InventoryMetrics,
}

/// Depletes an inventory with a fixed chain, cross-section library and scheme.
pub struct DepletionSimulator<'a> {
    chain: &'a DepletionChain,
    micro_xs: &'a MicroXsLibrary,
    integrator: TimeIntegrator,
    cram_order: CramOrder,
    substeps: usize,
    decay_matrix: CscMatrix,
    /// Reaction matrix at a flux of 1 n/cm²-s.
    unit_rxn_matrix: CscMatrix,
}

impl<'a> DepletionSimulator<'a> {
    /// `substeps` is the number of CRAM substeps per matrix exponential.
    pub fn new(
        chain: &'a DepletionChain,
        micro_xs: &'a MicroXsLibrary,
        integrator: TimeIntegrator,
        cram_order: CramOrder,
        substeps: usize,
    ) -> Self {
        Self {
            chain,
            micro_xs,
            integrator,
            cram_order,
            substeps,
            decay_matrix: chain.decay_matrix(),
            unit_rxn_matrix: chain.rxn_matrix(&micro_xs.to_reaction_rates(chain, 1.0), None),
        }
    }

    /// Flux \[n/cm²-s\] that satisfies `mode` for the given inventory.
    pub fn effective_flux(
        &self,
        atoms: &[f64],
        mode: NormalizationMode,
    ) -> Result<f64, SolverError> {
        if atoms.len() != self.chain.len() {
            return Err(SolverError::DimensionMismatch);
        }
        match mode {
            NormalizationMode::ConstantFlux { flux_n_cm2_s } => {
                check_non_negative("flux", flux_n_cm2_s)?;
                Ok(flux_n_cm2_s)
            }
            NormalizationMode::ConstantPower { power_w } => {
                check_non_negative("power", power_w)?;
                if power_w == 0.0 {
                    return Ok(0.0);
                }
                let power_per_flux = self.micro_xs.fission_power_per_unit_flux(self.chain, atoms);
                if power_per_flux.is_nan() || power_per_flux <= 0.0 {
                    return Err(SolverError::InvalidInput(format!(
                        "cannot reach {power_w} W: fission power per unit flux is {power_per_flux}"
                    )));
                }
                Ok(power_w / power_per_flux)
            }
        }
    }

    /// Effective flux and transmutation matrix for the given inventory.
    pub fn form_matrix_at(
        &self,
        atoms: &[f64],
        mode: NormalizationMode,
    ) -> Result<(f64, CscMatrix), SolverError> {
        let flux = self.effective_flux(atoms, mode)?;
        let matrix = if flux == 0.0 {
            self.decay_matrix.clone()
        } else {
            self.decay_matrix.add(&self.unit_rxn_matrix.scale(flux))
        };
        Ok((flux, matrix))
    }

    /// Advances `n0` by one step. Returns the flux at the beginning of the
    /// step and the inventory at its end.
    pub fn step(&self, n0: &[f64], step: DepletionStep) -> Result<(f64, Vec<f64>), SolverError> {
        let DepletionStep { dt, mode } = step;
        let cram = CramSolver::new(self.cram_order);
        let deplete = |a: &CscMatrix, n: &[f64], dt: f64| cram.solve(a, n, dt, self.substeps);

        let (flux, a1) = self.form_matrix_at(n0, mode)?;
        let n1 = match self.integrator {
            TimeIntegrator::Predictor => deplete(&a1, n0, dt)?,
            TimeIntegrator::CeCm => {
                let n_mid = deplete(&a1, n0, 0.5 * dt)?;
                let (_, a_mid) = self.form_matrix_at(&n_mid, mode)?;
                deplete(&a_mid, n0, dt)?
            }
            TimeIntegrator::Cf4 => {
                let n_eos1 = deplete(&a1.scale(0.5), n0, dt)?;
                let (_, a2) = self.form_matrix_at(&n_eos1, mode)?;
                let n_eos2 = deplete(&a2.scale(0.5), n0, dt)?;
                let (_, a3) = self.form_matrix_at(&n_eos2, mode)?;
                let n_eos3 = deplete(&a3.add(&a1.scale(-0.5)), &n_eos1, dt)?;
                let (_, a4) = self.form_matrix_at(&n_eos3, mode)?;

                // The two exponentials do not commute: the one weighted
                // towards the beginning of the step is applied first.
                let middle = a2.scale(1.0 / 6.0).add(&a3.scale(1.0 / 6.0));
                let combine = |w1: f64, w4: f64| a1.scale(w1).add(&middle).add(&a4.scale(w4));
                let n_inter = deplete(&combine(1.0 / 4.0, -1.0 / 12.0), n0, dt)?;
                deplete(&combine(-1.0 / 12.0, 1.0 / 4.0), &n_inter, dt)?
            }
        };
        Ok((flux, n1))
    }

    /// Runs consecutive steps from `n0` at time zero. Returns the initial
    /// state followed by the state after each step.
    pub fn run(
        &self,
        n0: &[f64],
        steps: &[DepletionStep],
    ) -> Result<Vec<StepSnapshot>, SolverError> {
        if n0.len() != self.chain.len() {
            return Err(SolverError::DimensionMismatch);
        }
        let mut snapshots = Vec::with_capacity(steps.len() + 1);
        snapshots.push(self.snapshot(0.0, 0.0, n0.to_vec()));
        for &step in steps {
            let previous = &snapshots[snapshots.len() - 1];
            let time_s = previous.time_s + step.dt;
            let (flux, atoms) = self.step(&previous.atoms, step)?;
            snapshots.push(self.snapshot(time_s, flux, atoms));
        }
        Ok(snapshots)
    }

    fn snapshot(&self, time_s: f64, flux_n_cm2_s: f64, atoms: Vec<f64>) -> StepSnapshot {
        StepSnapshot {
            time_s,
            flux_n_cm2_s,
            metrics: compute_metrics(self.chain, &atoms),
            atoms,
        }
    }
}

fn check_non_negative(what: &str, value: f64) -> Result<(), SolverError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(SolverError::InvalidInput(format!(
            "{what} must be finite and non-negative, got {value}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burnup_cram::JOULE_PER_EV;

    const CHAIN: &str = r#"<depletion_chain>
  <nuclide name="U235" reactions="1">
    <reaction type="fission" Q="2.0e8"/>
    <neutron_fission_yields>
      <energies>0.0253</energies>
      <fission_yields energy="0.0253"><products>I135 Xe135</products><data>0.063 0.003</data></fission_yields>
    </neutron_fission_yields>
  </nuclide>
  <nuclide name="Gd157" reactions="1"><reaction type="(n,gamma)" Q="0.0" target="Gd158"/></nuclide>
  <nuclide name="Gd158"/>
  <nuclide name="I135" half_life="4.0e6" decay_modes="1">
    <decay type="beta-" target="Xe135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Xe135" half_life="6.0e6" decay_modes="1" reactions="1">
    <decay type="beta-" target="Cs135" branching_ratio="1.0"/>
    <reaction type="(n,gamma)" Q="0.0" target="Xe136"/>
  </nuclide>
  <nuclide name="Xe136"/>
  <nuclide name="Cs135"/>
</depletion_chain>"#;

    const N0: [f64; 7] = [1.0e24, 1.0e22, 0.0, 0.0, 0.0, 0.0, 0.0];
    const SIGMA_F: f64 = 500.0;
    const SIGMA_GD: f64 = 1500.0;
    const T_END: f64 = 1.0e7;
    const BURNED: f64 = 0.5;
    const ALL: [TimeIntegrator; 3] = [
        TimeIntegrator::Predictor,
        TimeIntegrator::CeCm,
        TimeIntegrator::Cf4,
    ];

    fn chain() -> DepletionChain {
        DepletionChain::from_xml_str(CHAIN).unwrap()
    }

    fn library() -> MicroXsLibrary {
        let mut lib = MicroXsLibrary::new();
        lib.set("U235", "fission", SIGMA_F);
        lib.set("Gd157", "(n,gamma)", SIGMA_GD);
        lib.set("Xe135", "(n,gamma)", 1000.0);
        lib
    }

    /// Power that fissions the fraction `BURNED` of the fissile atoms by `T_END`.
    fn full_power() -> NormalizationMode {
        NormalizationMode::ConstantPower {
            power_w: BURNED * N0[0] * 2.0e8 * JOULE_PER_EV / T_END,
        }
    }

    fn deplete(integrator: TimeIntegrator, n_steps: usize) -> Vec<f64> {
        let (chain, lib) = (chain(), library());
        let sim = DepletionSimulator::new(&chain, &lib, integrator, CramOrder::Cram48, 1);
        let step = DepletionStep {
            dt: T_END / n_steps as f64,
            mode: full_power(),
        };
        sim.run(&N0, &vec![step; n_steps])
            .unwrap()
            .pop()
            .unwrap()
            .atoms
    }

    fn assert_rel(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "got {got:e}, want {want:e}"
        );
    }

    #[test]
    fn convergence_orders() {
        let reference = deplete(TimeIntegrator::Cf4, 512);

        // At constant power the fissile inventory falls linearly, and the
        // absorber follows it as a power law.
        assert_rel(reference[0], N0[0] * (1.0 - BURNED), 1e-11);
        let absorber = N0[1] * (1.0 - BURNED).powf(SIGMA_GD / SIGMA_F);
        assert_rel(reference[1], absorber, 1e-10);

        let error = |integrator, n_steps| {
            deplete(integrator, n_steps)
                .iter()
                .zip(&reference)
                .map(|(got, want)| (got / want - 1.0).abs())
                .fold(0.0, f64::max)
        };
        for (integrator, order, coarse) in [
            (TimeIntegrator::Predictor, 1.0, 64),
            (TimeIntegrator::CeCm, 2.0, 32),
            (TimeIntegrator::Cf4, 4.0, 16),
        ] {
            let (e1, e2) = (error(integrator, coarse), error(integrator, 2 * coarse));
            let observed = (e1 / e2).log2();
            assert!(
                (observed - order).abs() < 0.15,
                "{integrator:?}: errors {e1:e}, {e2:e}, order {observed}"
            );
        }
    }

    #[test]
    fn decay_step_is_pure_cram() {
        let (chain, lib) = (chain(), library());
        let n0 = [1e24, 1e22, 0.0, 3e20, 2e20, 0.0, 0.0];
        let want = burnup_cram::cram48(&chain.decay_matrix(), &n0, 5e6, 2).unwrap();
        for integrator in ALL {
            let sim = DepletionSimulator::new(&chain, &lib, integrator, CramOrder::Cram48, 2);
            for mode in [
                NormalizationMode::ConstantPower { power_w: 0.0 },
                NormalizationMode::ConstantFlux { flux_n_cm2_s: 0.0 },
            ] {
                let (flux, got) = sim.step(&n0, DepletionStep { dt: 5e6, mode }).unwrap();
                assert_eq!(flux, 0.0);
                if integrator == TimeIntegrator::Cf4 {
                    // CF4 splits the step into two exponentials.
                    for (g, w) in got.iter().zip(&want) {
                        assert_rel(*g, *w, 1e-12);
                    }
                } else {
                    assert_eq!(got, want);
                }
            }
        }
    }

    #[test]
    fn schemes_agree_at_constant_flux() {
        let (chain, lib) = (chain(), library());
        let step = DepletionStep {
            dt: 1e6,
            mode: NormalizationMode::ConstantFlux { flux_n_cm2_s: 1e14 },
        };
        let run = |integrator| {
            DepletionSimulator::new(&chain, &lib, integrator, CramOrder::Cram48, 1)
                .step(&N0, step)
                .unwrap()
        };
        let (flux, want) = run(TimeIntegrator::Predictor);
        assert_eq!(flux, 1e14);
        assert_rel(want[0], N0[0] * (-0.05f64).exp(), 1e-13);
        for integrator in ALL {
            for (g, w) in run(integrator).1.iter().zip(&want) {
                assert_rel(*g, *w, 1e-12);
            }
        }
    }

    #[test]
    fn matrix_matches_direct_assembly() {
        let (chain, lib) = (chain(), library());
        let sim = DepletionSimulator::new(&chain, &lib, TimeIntegrator::Cf4, CramOrder::Cram48, 1);
        let (flux, got) = sim.form_matrix_at(&N0, full_power()).unwrap();
        let want = chain.form_matrix(&lib.to_reaction_rates(&chain, flux), None);
        for row in 0..chain.len() {
            for col in 0..chain.len() {
                assert_rel(got.get(row, col), want.get(row, col), 1e-15);
            }
        }
    }

    #[test]
    fn run_records_time_and_flux() {
        let (chain, lib) = (chain(), library());
        let sim = DepletionSimulator::new(&chain, &lib, TimeIntegrator::CeCm, CramOrder::Cram16, 1);
        let power = DepletionStep {
            dt: 1e6,
            mode: full_power(),
        };
        let decay = DepletionStep {
            dt: 5e5,
            mode: NormalizationMode::ConstantPower { power_w: 0.0 },
        };
        let out = sim.run(&N0, &[power, power, decay]).unwrap();
        let times: Vec<f64> = out.iter().map(|s| s.time_s).collect();
        assert_eq!(times, [0.0, 1e6, 2e6, 2.5e6]);
        assert_eq!(out[0].flux_n_cm2_s, 0.0);
        assert_eq!(out[0].atoms, N0);
        assert!(out[2].flux_n_cm2_s > out[1].flux_n_cm2_s);
        assert_eq!(out[3].flux_n_cm2_s, 0.0);
        assert!(out[3].metrics.total_activity_bq > 0.0);
    }

    #[test]
    fn invalid_input_is_rejected() {
        let (chain, lib) = (chain(), library());
        let sim = DepletionSimulator::new(&chain, &lib, TimeIntegrator::CeCm, CramOrder::Cram48, 1);
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            for mode in [
                NormalizationMode::ConstantPower { power_w: bad },
                NormalizationMode::ConstantFlux { flux_n_cm2_s: bad },
            ] {
                assert!(matches!(
                    sim.effective_flux(&N0, mode),
                    Err(SolverError::InvalidInput(_))
                ));
            }
        }
        assert!(matches!(
            sim.effective_flux(&[0.0; 7], full_power()),
            Err(SolverError::InvalidInput(_))
        ));
        assert!(matches!(
            sim.run(&[1.0], &[]),
            Err(SolverError::DimensionMismatch)
        ));
    }
}
