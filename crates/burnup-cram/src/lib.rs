//! `burnup-cram`: Pure-Rust, zero-dependency CRAM-16/48 depletion and decay-heat core.
//!
//! Implements:
//! - Deterministic `Complex64` arithmetic and CSC sparse matrices
//! - Left-looking sparse complex LU factorization with threshold partial pivoting
//! - Pusa (2016) Incomplete Partial Factorization (IPF) CRAM-16 and CRAM-48 with substep reuse
//! - OpenMC depletion chain XML parser (`chain_casl_pwr.xml` and compatible schemas)
//! - Exact OpenMC-compatible transmutation matrix assembly (decay + reactions + FPY)
//! - Radioactivity, decay heat, and actinide/fission-product breakdown metrics

pub mod chain;
pub mod complex;
pub mod cram;
pub mod lu;
pub mod matrix;
pub mod physics;
pub mod sparse;

pub use chain::{
    ChainError, DecayMode, DepletionChain, FissionYieldTable, NuclideData, ReactionPath,
};
pub use complex::Complex64;
pub use cram::{cram16, cram48, CramOrder, CramSolver, PreparedCram};
pub use lu::{ComplexSparseLu, SolverError};
pub use matrix::ReactionRates;
pub use physics::{
    compute_metrics, parse_nuclide_zam, InventoryMetrics, NuclideCategory, JOULE_PER_EV,
};
pub use sparse::CscMatrix;
