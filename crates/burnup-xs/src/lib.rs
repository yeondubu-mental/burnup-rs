//! `burnup-xs`: Pure-Rust, zero-dependency ENDF/B-VIII.0 cross-section processing and depletion integrators.
//!
//! Modules:
//! - [`hdf5`]: Minimal pure-Rust HDF5 v0 reader for OpenMC ENDF/B-VIII.0 neutron libraries
//! - [`sigma1`]: Exact Cullen & Weisbin (1976) SIGMA1 Doppler broadening with full-precision `erf`/`erfc`
//! - [`collapse`]: Exact piecewise-linear spectrum collapse (1-group & multi-group) and PWR spectrum models
//! - [`integrator`]: Constant-power / constant-flux normalization and Predictor / CE-CM / CF4 integrators
//! - [`scenarios`]: Analytical Xe-135 / Sm-149 Bateman benchmarks and Way-Wigner decay-heat formula

pub mod collapse;
pub mod hdf5;
pub mod integrator;
pub mod scenarios;
pub mod sigma1;

pub use collapse::{
    collapse_multigroup, collapse_one_group, reaction_rate_from_micro_xs, MicroXsLibrary,
    PwrSpectrum, TabulatedSpectrum,
};
pub use hdf5::{EndfNuclide, Hdf5Error, Hdf5File};
pub use integrator::{
    DepletionSimulator, DepletionStep, NormalizationMode, StepSnapshot, TimeIntegrator,
};
pub use scenarios::{
    sm149_shutdown_analytical, way_wigner_decay_heat_ratio, way_wigner_decay_heat_w,
    xe135_peak_time_s, xe135_shutdown_analytical,
};
pub use sigma1::{broaden_onto_grid, erf_f64, erfc_f64, LowEnergyExtrapolation, Sigma1Config};
