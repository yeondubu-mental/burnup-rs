//! `burnup_rs`: depletion, decay heat and cross-section processing for Python.
//!
//! Heavy calculations run with the interpreter released, so other Python
//! threads continue. Arguments that would make the Rust crates panic are
//! refused here with a `ValueError`.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use burnup_cram as cram;
use burnup_xs as xs;
use pyo3::exceptions::{PyFileNotFoundError, PyKeyError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Table = HashMap<String, HashMap<String, f64>>;

// ---------------------------------------------------------------------------
// Errors and argument checks
// ---------------------------------------------------------------------------

fn chain_error(e: cram::ChainError) -> PyErr {
    match e {
        cram::ChainError::Io(_) => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn solver_error(e: cram::SolverError) -> PyErr {
    match e {
        cram::SolverError::SingularMatrix { .. } => PyRuntimeError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn hdf5_error(e: xs::Hdf5Error) -> PyErr {
    match e {
        xs::Hdf5Error::Io(_) => PyOSError::new_err(e.to_string()),
        xs::Hdf5Error::NotFound(_) => PyKeyError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn require(ok: bool, message: &str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(message.to_string()))
    }
}

fn existing(path: &Path) -> PyResult<()> {
    match std::fs::metadata(path) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Err(PyFileNotFoundError::new_err(format!(
            "no such file: {}",
            path.display()
        ))),
        Err(e) => Err(PyOSError::new_err(format!("{}: {e}", path.display()))),
    }
}

fn cram_order(order: u32) -> PyResult<cram::CramOrder> {
    match order {
        16 => Ok(cram::CramOrder::Cram16),
        48 => Ok(cram::CramOrder::Cram48),
        _ => Err(PyValueError::new_err(format!(
            "order must be 16 or 48, not {order}"
        ))),
    }
}

fn check_ascending(name: &str, grid: &[f64]) -> PyResult<()> {
    require(
        grid.iter().all(|e| e.is_finite()) && grid.windows(2).all(|w| w[0] <= w[1]),
        &format!("{name} must be finite and ascending"),
    )
}

fn check_non_negative_energies(name: &str, energies: &[f64]) -> PyResult<()> {
    require(
        energies.iter().all(|e| e.is_finite() && *e >= 0.0),
        &format!("{name} must be finite and non-negative"),
    )
}

fn check_strictly_increasing(name: &str, grid: &[f64], min_len: usize) -> PyResult<()> {
    require(
        grid.len() >= min_len
            && grid.iter().all(|e| e.is_finite())
            && grid.windows(2).all(|w| w[0] < w[1]),
        &format!("{name} must be finite, strictly increasing and have at least {min_len} entries"),
    )
}

fn check_pointwise(e_xs: &[f64], xs: &[f64], threshold_idx: usize) -> PyResult<()> {
    check_ascending("e_xs", e_xs)?;
    require(
        threshold_idx.checked_add(xs.len()) == Some(e_xs.len()),
        "xs must align with e_xs[threshold_idx:]",
    )
}

fn check_non_negative(table: &Table, what: &str) -> PyResult<()> {
    for (nuclide, reactions) in table {
        for (reaction, value) in reactions {
            require(
                value.is_finite() && *value >= 0.0,
                &format!("{what} of {nuclide} {reaction} must be finite and non-negative"),
            )?;
        }
    }
    Ok(())
}

fn tabulated_spectrum(energies: Vec<f64>, flux: Vec<f64>) -> PyResult<xs::TabulatedSpectrum> {
    check_strictly_increasing("spec_energies", &energies, 1)?;
    require(
        energies.len() == flux.len(),
        "spec_energies and spec_flux must have the same length",
    )?;
    require(
        flux.iter().all(|f| f.is_finite() && *f >= 0.0),
        "spec_flux must be finite and non-negative",
    )?;
    Ok(xs::TabulatedSpectrum::new(energies, flux))
}

/// Inventory as a vector in chain order; missing nuclides are zero.
fn atoms_from_dict(
    chain: &cram::DepletionChain,
    inventory: &HashMap<String, f64>,
) -> PyResult<Vec<f64>> {
    let mut atoms = vec![0.0; chain.len()];
    for (name, &n) in inventory {
        let i = chain
            .nuclide_index(name)
            .ok_or_else(|| PyValueError::new_err(format!("nuclide {name} is not in the chain")))?;
        require(n.is_finite(), &format!("atoms of {name} must be finite"))?;
        atoms[i] = n;
    }
    Ok(atoms)
}

/// Inventory of every chain nuclide, in chain order.
fn atoms_to_dict<'py>(
    py: Python<'py>,
    chain: &cram::DepletionChain,
    atoms: &[f64],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (nuclide, n) in chain.nuclides.iter().zip(atoms) {
        dict.set_item(&nuclide.name, n)?;
    }
    Ok(dict)
}

// ---------------------------------------------------------------------------
// Chain, metrics and CRAM
// ---------------------------------------------------------------------------

/// An OpenMC depletion chain.
#[pyclass(frozen, module = "burnup_rs")]
struct DepletionChain {
    inner: Arc<cram::DepletionChain>,
}

#[pymethods]
impl DepletionChain {
    /// Read an OpenMC depletion chain XML file.
    #[staticmethod]
    fn from_xml_file(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        existing(&path)?;
        let chain = py
            .detach(|| cram::DepletionChain::from_xml_file(&path))
            .map_err(chain_error)?;
        Ok(Self {
            inner: Arc::new(chain),
        })
    }

    /// Parse an OpenMC depletion chain XML document.
    #[staticmethod]
    fn from_xml_str(py: Python<'_>, xml: &str) -> PyResult<Self> {
        let chain = py
            .detach(|| cram::DepletionChain::from_xml_str(xml))
            .map_err(chain_error)?;
        Ok(Self {
            inner: Arc::new(chain),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("<DepletionChain with {} nuclides>", self.inner.len())
    }

    /// Nuclide names in matrix order.
    fn nuclide_names(&self) -> Vec<String> {
        self.inner.nuclides.iter().map(|n| n.name.clone()).collect()
    }

    /// Reaction types in order of first appearance.
    fn reaction_types(&self) -> Vec<String> {
        self.inner.reaction_types.clone()
    }

    /// Matrix index of a nuclide, or None if it is not in the chain.
    fn nuclide_index(&self, name: &str) -> Option<usize> {
        self.inner.nuclide_index(name)
    }

    /// Half-life in s, or None if the nuclide is stable or not in the chain.
    fn half_life(&self, name: &str) -> Option<f64> {
        self.inner.get_nuclide(name)?.half_life
    }

    /// Mean energy per decay in eV, or None if the nuclide is not in the chain.
    fn decay_energy_ev(&self, name: &str) -> Option<f64> {
        Some(self.inner.get_nuclide(name)?.decay_energy_ev)
    }

    /// Number of stored entries of the decay matrix.
    fn decay_matrix_nnz(&self, py: Python<'_>) -> usize {
        py.detach(|| self.inner.decay_matrix().nnz())
    }
}

/// Activity, decay heat and solution quality of an inventory.
///
/// Negative atom counts, which CRAM can produce for trace nuclides, enter all
/// sums and are reported by the `negative_*` properties.
#[pyclass(frozen, module = "burnup_rs")]
#[derive(Clone)]
struct InventoryMetrics {
    chain: Arc<cram::DepletionChain>,
    inner: Arc<cram::InventoryMetrics>,
}

impl InventoryMetrics {
    fn new(chain: &Arc<cram::DepletionChain>, metrics: cram::InventoryMetrics) -> Self {
        Self {
            chain: Arc::clone(chain),
            inner: Arc::new(metrics),
        }
    }
}

#[pymethods]
impl InventoryMetrics {
    #[getter]
    fn total_atoms(&self) -> f64 {
        self.inner.total_atoms
    }

    #[getter]
    fn total_activity_bq(&self) -> f64 {
        self.inner.total_activity_bq
    }

    #[getter]
    fn total_decay_heat_w(&self) -> f64 {
        self.inner.total_decay_heat_w
    }

    #[getter]
    fn actinide_activity_bq(&self) -> f64 {
        self.inner.actinide_activity_bq
    }

    #[getter]
    fn fp_activity_bq(&self) -> f64 {
        self.inner.fp_activity_bq
    }

    #[getter]
    fn other_activity_bq(&self) -> f64 {
        self.inner.other_activity_bq
    }

    #[getter]
    fn actinide_decay_heat_w(&self) -> f64 {
        self.inner.actinide_decay_heat_w
    }

    #[getter]
    fn fp_decay_heat_w(&self) -> f64 {
        self.inner.fp_decay_heat_w
    }

    #[getter]
    fn other_decay_heat_w(&self) -> f64 {
        self.inner.other_decay_heat_w
    }

    /// Smallest atom count of the inventory.
    #[getter]
    fn min_concentration(&self) -> f64 {
        self.inner.min_concentration
    }

    #[getter]
    fn negative_count(&self) -> usize {
        self.inner.negative_count
    }

    /// Sum of the magnitudes of the negative atom counts.
    #[getter]
    fn negative_l1_norm(&self) -> f64 {
        self.inner.negative_l1_norm
    }

    /// The `k` nuclides with the highest decay heat in W, in descending order.
    #[pyo3(signature = (k=10))]
    fn top_decay_heat(&self, k: usize) -> Vec<(String, f64)> {
        self.inner.top_decay_heat(&self.chain, k)
    }

    /// The `k` nuclides with the highest activity in Bq, in descending order.
    #[pyo3(signature = (k=10))]
    fn top_activity(&self, k: usize) -> Vec<(String, f64)> {
        self.inner.top_activity(&self.chain, k)
    }

    fn __repr__(&self) -> String {
        format!(
            "<InventoryMetrics: {:e} atoms, {:e} Bq, {:e} W>",
            self.inner.total_atoms, self.inner.total_activity_bq, self.inner.total_decay_heat_w
        )
    }
}

type Solution<'py> = (Bound<'py, PyDict>, InventoryMetrics);

/// Advances `initial` by `dt`; without rates the step is pure decay.
fn solve<'py>(
    py: Python<'py>,
    chain: &Arc<cram::DepletionChain>,
    initial: &HashMap<String, f64>,
    rates: Option<&cram::ReactionRates>,
    dt: f64,
    order: u32,
    substeps: usize,
) -> PyResult<Solution<'py>> {
    let solver = cram::CramSolver::new(cram_order(order)?);
    let n0 = atoms_from_dict(chain, initial)?;
    let (atoms, metrics) = py
        .detach(|| {
            let matrix = match rates {
                Some(rates) => chain.form_matrix(rates, None),
                None => chain.decay_matrix(),
            };
            let atoms = solver.solve(&matrix, &n0, dt, substeps)?;
            let metrics = cram::compute_metrics(chain, &atoms);
            Ok((atoms, metrics))
        })
        .map_err(solver_error)?;
    Ok((
        atoms_to_dict(py, chain, &atoms)?,
        InventoryMetrics::new(chain, metrics),
    ))
}

/// Decay an inventory, given in atoms, for `dt` seconds.
///
/// Returns the atoms of every chain nuclide and their metrics.
#[pyfunction]
#[pyo3(signature = (chain, initial, dt, order=48, substeps=1))]
fn solve_decay<'py>(
    py: Python<'py>,
    chain: &DepletionChain,
    initial: HashMap<String, f64>,
    dt: f64,
    order: u32,
    substeps: usize,
) -> PyResult<Solution<'py>> {
    solve(py, &chain.inner, &initial, None, dt, order, substeps)
}

/// Deplete an inventory for `dt` seconds at constant reaction rates.
///
/// `rates[nuclide][reaction]` is in 1/s per atom. Fission products follow the
/// yields of the lowest tabulated energy. Unknown nuclides and reactions raise
/// ValueError.
#[pyfunction]
#[pyo3(signature = (chain, initial, rates, dt, order=48, substeps=1))]
fn solve_cram<'py>(
    py: Python<'py>,
    chain: &DepletionChain,
    initial: HashMap<String, f64>,
    rates: Table,
    dt: f64,
    order: u32,
    substeps: usize,
) -> PyResult<Solution<'py>> {
    check_non_negative(&rates, "rate")?;
    let mut table = cram::ReactionRates::new(&chain.inner);
    for (nuclide, reactions) in &rates {
        for (reaction, &rate) in reactions {
            require(
                table.set(nuclide, reaction, rate),
                &format!("nuclide {nuclide} or reaction {reaction} is not in the chain"),
            )?;
        }
    }
    solve(
        py,
        &chain.inner,
        &initial,
        Some(&table),
        dt,
        order,
        substeps,
    )
}

/// Metrics of an inventory given in atoms.
#[pyfunction]
fn compute_metrics(
    chain: &DepletionChain,
    inventory: HashMap<String, f64>,
) -> PyResult<InventoryMetrics> {
    let atoms = atoms_from_dict(&chain.inner, &inventory)?;
    Ok(InventoryMetrics::new(
        &chain.inner,
        cram::compute_metrics(&chain.inner, &atoms),
    ))
}

// ---------------------------------------------------------------------------
// ENDF HDF5 and SIGMA1
// ---------------------------------------------------------------------------

/// One nuclide of an OpenMC neutron HDF5 library. Data are read on demand.
#[pyclass(frozen, module = "burnup_rs")]
struct EndfNuclide {
    inner: xs::EndfNuclide,
}

#[pymethods]
impl EndfNuclide {
    /// Open a library file that holds a single nuclide.
    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        existing(&path)?;
        let inner = py
            .detach(|| xs::EndfNuclide::open(&path))
            .map_err(hdf5_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Mass number.
    #[getter]
    fn a(&self) -> u32 {
        self.inner.a
    }

    /// Atomic number.
    #[getter]
    fn z(&self) -> u32 {
        self.inner.z
    }

    /// Metastable state; 0 is the ground state.
    #[getter]
    fn metastable(&self) -> u32 {
        self.inner.metastable
    }

    /// Nuclide mass over neutron mass.
    #[getter]
    fn awr(&self) -> f64 {
        self.inner.awr
    }

    /// Temperature labels such as `294K`, sorted by temperature.
    fn available_temperatures(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        py.detach(|| self.inner.available_temperatures())
            .map_err(hdf5_error)
    }

    /// Thermal energy kT in eV.
    fn kt_ev(&self, py: Python<'_>, temp: &str) -> PyResult<f64> {
        py.detach(|| self.inner.kt_ev(temp)).map_err(hdf5_error)
    }

    /// Energy grid in eV shared by all reactions at a temperature.
    fn energy_grid(&self, py: Python<'_>, temp: &str) -> PyResult<Vec<f64>> {
        py.detach(|| self.inner.energy_grid(temp))
            .map_err(hdf5_error)
    }

    /// Sorted MT numbers of the stored reactions.
    fn list_reaction_mts(&self, py: Python<'_>) -> PyResult<Vec<u32>> {
        py.detach(|| self.inner.list_reaction_mts())
            .map_err(hdf5_error)
    }

    /// Threshold index into the energy grid, and cross sections in barns from there on.
    fn reaction_xs(&self, py: Python<'_>, mt: u32, temp: &str) -> PyResult<(usize, Vec<f64>)> {
        py.detach(|| self.inner.reaction_xs(mt, temp))
            .map_err(hdf5_error)
    }

    /// Energies in eV and matching cross sections in barns, starting at the threshold.
    fn reaction_full_grid(
        &self,
        py: Python<'_>,
        mt: u32,
        temp: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        py.detach(|| self.inner.reaction_full_grid(mt, temp))
            .map_err(hdf5_error)
    }

    /// Reaction Q value in eV.
    fn reaction_q_value(&self, py: Python<'_>, mt: u32) -> PyResult<f64> {
        py.detach(|| self.inner.reaction_q_value(mt))
            .map_err(hdf5_error)
    }

    fn __repr__(&self) -> String {
        format!("<EndfNuclide {}>", self.inner.name)
    }
}

/// Doppler-broaden a cross section with the SIGMA1 kernel and evaluate it at `e_out`.
///
/// `delta_kt_ev` is k (T2 - T1) in eV; at zero the input is only interpolated.
/// `low_energy` is the shape below the first point: `one_over_v` or `constant`.
/// `window_half_width` cuts off the kernel exp(-t^2), which is zero beyond the
/// largest accepted value of 28. An output energy of zero gives NaN.
#[pyfunction]
#[pyo3(signature = (e_in, xs_in, awr, delta_kt_ev, e_out, low_energy="one_over_v", window_half_width=6.5))]
#[allow(clippy::too_many_arguments)]
fn broaden(
    py: Python<'_>,
    e_in: Vec<f64>,
    xs_in: Vec<f64>,
    awr: f64,
    delta_kt_ev: f64,
    e_out: Vec<f64>,
    low_energy: &str,
    window_half_width: f64,
) -> PyResult<Vec<f64>> {
    let low_energy_extrapolation = match low_energy {
        "one_over_v" => xs::LowEnergyExtrapolation::OneOverV,
        "constant" => xs::LowEnergyExtrapolation::Constant,
        other => {
            return Err(PyValueError::new_err(format!(
                "low_energy must be 'one_over_v' or 'constant', not {other:?}"
            )))
        }
    };
    require(!e_in.is_empty(), "e_in must not be empty")?;
    require(
        e_in.len() == xs_in.len(),
        "e_in and xs_in must have the same length",
    )?;
    check_non_negative_energies("e_in", &e_in)?;
    check_non_negative_energies("e_out", &e_out)?;
    check_ascending("e_in", &e_in)?;
    require(
        awr.is_finite() && awr > 0.0,
        "awr must be finite and positive",
    )?;
    require(
        delta_kt_ev.is_finite() && delta_kt_ev >= 0.0,
        "delta_kt_ev must be finite and non-negative",
    )?;
    require(
        window_half_width.is_finite() && window_half_width > 0.0 && window_half_width <= 28.0,
        "window_half_width must be positive and at most 28",
    )?;
    let config = xs::Sigma1Config {
        window_half_width,
        low_energy_extrapolation,
    };
    Ok(py.detach(|| xs::broaden_onto_grid(&e_in, &xs_in, awr, delta_kt_ev, &e_out, config)))
}

/// Error function.
#[pyfunction]
fn erf(x: f64) -> f64 {
    xs::erf_f64(x)
}

/// Complementary error function.
#[pyfunction]
fn erfc(x: f64) -> f64 {
    xs::erfc_f64(x)
}

// ---------------------------------------------------------------------------
// Spectrum collapse and depletion
// ---------------------------------------------------------------------------

/// Illustrative PWR spectrum per eV on `energies`, normalized to unit total flux.
#[pyfunction]
fn pwr_spectrum(py: Python<'_>, temp_k: f64, energies: Vec<f64>) -> PyResult<Vec<f64>> {
    require(
        temp_k.is_finite() && temp_k > 0.0,
        "temp_k must be finite and positive",
    )?;
    check_strictly_increasing("energies", &energies, 1)?;
    Ok(py.detach(|| {
        xs::PwrSpectrum::typical_pwr(temp_k)
            .to_tabulated(&energies)
            .flux_per_ev
    }))
}

/// Flux-weighted one-group cross section in barns.
///
/// `xs` is tabulated on `e_xs[threshold_idx:]` and is zero elsewhere.
#[pyfunction]
fn collapse_one_group(
    py: Python<'_>,
    e_xs: Vec<f64>,
    xs: Vec<f64>,
    threshold_idx: usize,
    spec_energies: Vec<f64>,
    spec_flux: Vec<f64>,
) -> PyResult<f64> {
    check_pointwise(&e_xs, &xs, threshold_idx)?;
    let spectrum = tabulated_spectrum(spec_energies, spec_flux)?;
    Ok(py.detach(|| burnup_xs::collapse_one_group(&e_xs, &xs, threshold_idx, &spectrum)))
}

/// Flux-weighted cross section in barns and integrated flux of every group.
///
/// `group_bounds` holds the ascending group boundaries in eV.
#[pyfunction]
fn collapse_multigroup(
    py: Python<'_>,
    e_xs: Vec<f64>,
    xs: Vec<f64>,
    threshold_idx: usize,
    group_bounds: Vec<f64>,
    spec_energies: Vec<f64>,
    spec_flux: Vec<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    check_pointwise(&e_xs, &xs, threshold_idx)?;
    check_strictly_increasing("group_bounds", &group_bounds, 2)?;
    let spectrum = tabulated_spectrum(spec_energies, spec_flux)?;
    Ok(py.detach(|| {
        burnup_xs::collapse_multigroup(&e_xs, &xs, threshold_idx, &group_bounds, &spectrum)
    }))
}

/// Initial state, or state at the end of a depletion step.
#[pyclass(frozen, module = "burnup_rs")]
struct StepSnapshot {
    #[pyo3(get)]
    time_s: f64,
    /// Flux at the beginning of the step that led here; zero for the initial state.
    #[pyo3(get)]
    flux_n_cm2_s: f64,
    atoms: Vec<f64>,
    #[pyo3(get)]
    metrics: InventoryMetrics,
}

#[pymethods]
impl StepSnapshot {
    /// Atoms of every chain nuclide. Each access builds a new dict.
    #[getter]
    fn atoms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        atoms_to_dict(py, &self.metrics.chain, &self.atoms)
    }

    fn __repr__(&self) -> String {
        format!(
            "<StepSnapshot at {} s, flux {:e} n/cm2-s>",
            self.time_s, self.flux_n_cm2_s
        )
    }
}

/// Deplete an inventory over `steps`, a list of `(dt in s, power or flux)`.
///
/// `mode` is `power` (fission power in W) or `flux` (n/cm2-s); `integrator` is
/// `predictor`, `cecm` or `cf4`. `micro_xs[nuclide][reaction]` holds one-group
/// cross sections in barns; entries that are not in the chain are ignored.
/// Returns the initial state followed by the state after each step.
#[pyfunction]
#[pyo3(signature = (chain, micro_xs, initial, steps, mode="power", integrator="cecm", order=48, substeps=1))]
#[allow(clippy::too_many_arguments)]
fn deplete(
    py: Python<'_>,
    chain: &DepletionChain,
    micro_xs: Table,
    initial: HashMap<String, f64>,
    steps: Vec<(f64, f64)>,
    mode: &str,
    integrator: &str,
    order: u32,
    substeps: usize,
) -> PyResult<Vec<StepSnapshot>> {
    let normalization: fn(f64) -> xs::NormalizationMode = match mode {
        "power" => |power_w| xs::NormalizationMode::ConstantPower { power_w },
        "flux" => |flux_n_cm2_s| xs::NormalizationMode::ConstantFlux { flux_n_cm2_s },
        other => {
            return Err(PyValueError::new_err(format!(
                "mode must be 'power' or 'flux', not {other:?}"
            )))
        }
    };
    let integrator = match integrator {
        "predictor" => xs::TimeIntegrator::Predictor,
        "cecm" => xs::TimeIntegrator::CeCm,
        "cf4" => xs::TimeIntegrator::Cf4,
        other => {
            return Err(PyValueError::new_err(format!(
                "integrator must be 'predictor', 'cecm' or 'cf4', not {other:?}"
            )))
        }
    };
    let order = cram_order(order)?;
    require(substeps > 0, "substeps must be at least 1")?;
    check_non_negative(&micro_xs, "cross section")?;

    let chain = &chain.inner;
    let n0 = atoms_from_dict(chain, &initial)?;
    let steps: Vec<xs::DepletionStep> = steps
        .into_iter()
        .map(|(dt, value)| xs::DepletionStep {
            dt,
            mode: normalization(value),
        })
        .collect();
    let mut library = xs::MicroXsLibrary::new();
    for (nuclide, reactions) in micro_xs {
        for (reaction, sigma) in reactions {
            library.set(nuclide.as_str(), reaction, sigma);
        }
    }

    let snapshots = py
        .detach(|| {
            xs::DepletionSimulator::new(chain, &library, integrator, order, substeps)
                .run(&n0, &steps)
        })
        .map_err(solver_error)?;
    Ok(snapshots
        .into_iter()
        .map(|s| StepSnapshot {
            time_s: s.time_s,
            flux_n_cm2_s: s.flux_n_cm2_s,
            atoms: s.atoms,
            metrics: InventoryMetrics::new(chain, s.metrics),
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Analytical scenarios
// ---------------------------------------------------------------------------

/// I-135 and Xe-135 inventories `t_s` seconds after shutdown.
#[pyfunction]
fn xe135_shutdown_analytical(
    i0: f64,
    xe0: f64,
    lambda_i: f64,
    lambda_xe: f64,
    t_s: f64,
) -> (f64, f64) {
    xs::xe135_shutdown_analytical(i0, xe0, lambda_i, lambda_xe, t_s)
}

/// Time in s after shutdown at which Xe-135 peaks, or None if it does not rise.
#[pyfunction]
fn xe135_peak_time_s(i0: f64, xe0: f64, lambda_i: f64, lambda_xe: f64) -> Option<f64> {
    xs::xe135_peak_time_s(i0, xe0, lambda_i, lambda_xe)
}

/// Pm-149 and Sm-149 inventories `t_s` seconds after shutdown.
#[pyfunction]
fn sm149_shutdown_analytical(pm0: f64, sm0: f64, lambda_pm: f64, t_s: f64) -> (f64, f64) {
    xs::sm149_shutdown_analytical(pm0, sm0, lambda_pm, t_s)
}

/// Way-Wigner decay heat as a fraction of the operating power.
///
/// Infinite at zero cooling time; NaN for negative times.
#[pyfunction]
fn way_wigner_decay_heat_ratio(t_cool_s: f64, t_irr_s: f64) -> f64 {
    xs::way_wigner_decay_heat_ratio(t_cool_s, t_irr_s)
}

/// Depletion, decay heat and cross-section processing.
#[pymodule]
fn burnup_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<DepletionChain>()?;
    m.add_class::<InventoryMetrics>()?;
    m.add_class::<EndfNuclide>()?;
    m.add_class::<StepSnapshot>()?;
    m.add_function(wrap_pyfunction!(solve_decay, m)?)?;
    m.add_function(wrap_pyfunction!(solve_cram, m)?)?;
    m.add_function(wrap_pyfunction!(compute_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(broaden, m)?)?;
    m.add_function(wrap_pyfunction!(erf, m)?)?;
    m.add_function(wrap_pyfunction!(erfc, m)?)?;
    m.add_function(wrap_pyfunction!(pwr_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(collapse_one_group, m)?)?;
    m.add_function(wrap_pyfunction!(collapse_multigroup, m)?)?;
    m.add_function(wrap_pyfunction!(deplete, m)?)?;
    m.add_function(wrap_pyfunction!(xe135_shutdown_analytical, m)?)?;
    m.add_function(wrap_pyfunction!(xe135_peak_time_s, m)?)?;
    m.add_function(wrap_pyfunction!(sm149_shutdown_analytical, m)?)?;
    m.add_function(wrap_pyfunction!(way_wigner_decay_heat_ratio, m)?)?;
    Ok(())
}
