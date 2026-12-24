# burnup-rs

Nuclear fuel depletion, decay heat and cross-section processing in pure Rust, with a command line and Python bindings.

- **Depletion and decay**: CRAM-16 and CRAM-48 in incomplete partial factorization (IPF) form, on OpenMC depletion chains
- **Cross sections**: ENDF/B-VIII.0 HDF5 reader, SIGMA1 Doppler broadening, spectrum collapse
- **Time integration**: Predictor, CE-CM and CF4 at constant power or constant flux

The core workspace has **zero external Rust or C dependencies**: no BLAS, SuiteSparse, SuperLU or libhdf5. It builds and tests with `cargo --offline` on a new machine.

## Architecture

| Crate | Contents |
|---|---|
| `burnup-cram` | OpenMC chain XML parser, transmutation matrix assembly, CSC sparse complex LU with threshold diagonal pivoting, IPF CRAM-16/48 with substeps and LU reuse, activity and decay heat |
| `burnup-xs` | HDF5 v0 reader for ENDF/B-VIII.0 neutron data, exact Cullen–Weisbin SIGMA1 kernel, exact union-grid spectrum collapse (one-group and multigroup), Predictor / CE-CM / CF4 integrators, Xe-135, Sm-149 and Way–Wigner formulas |
| `burnup-cli` | The `burnup` command |
| `burnup-py` | The `burnup_rs` Python module (PyO3, abi3, Python 3.9+). It is outside the core workspace, and PyO3 is its only external direct dependency |

## Quickstart

Requires **Rust 1.94+**.

```sh
cargo test --offline --locked --workspace
cargo build --offline --locked --release --bin burnup

target/release/burnup verify   # self-contained checks, exit code 0 if all pass
target/release/burnup bench    # CRAM-16/48 timing on a synthetic 228-nuclide matrix
```

Neither command needs data files. The others read an OpenMC depletion chain (such as `chain_casl_pwr.xml`) and the OpenMC HDF5 build of ENDF/B-VIII.0, which are not included.

### Command line

```sh
# Decay of an inventory: activity, decay heat, top contributors and all nuclides as JSON
burnup decay --chain chain_casl_pwr.xml --init inventory.tsv --dt 86400

# Three 10-day steps at 150 W, then one day of cooling
burnup deplete --chain chain_casl_pwr.xml --micro-xs xs.tsv --init fuel.tsv \
    --integrator cecm --order 48 --steps 864000:150,864000:150,864000:150,86400:0

# Doppler broadening of U-238 elastic scattering, compared with the NJOY data in the file
burnup broaden --h5 neutron/U238.h5 --mt 2 --from 0K --to 600K

# Xe-135 peak, Sm-149 buildup and decay heat after PWR irradiation
burnup scenarios --chain chain_casl_pwr.xml --h5-dir neutron --temp 900K

# Additional checks and timing on real data
burnup verify --chain chain_casl_pwr.xml --h5-dir neutron
burnup bench --chain chain_casl_pwr.xml --rates rates.tsv --order 48 --dt 2592000 --iters 100
```

Passing `--rates` benchmarks the full transmutation matrix (2508 nonzeros in the performance table below); omitting it benchmarks the 278-nonzero decay matrix.

Input files are whitespace-separated, and `#` starts a comment line:

| File | Columns | Example |
|---|---|---|
| `--init` | nuclide, atoms | `U235 1.0e21` |
| `--micro-xs` | nuclide, reaction, one-group cross section [barn] | `U235 fission 45.0` |
| `--rates` (`run`, `bench`, `matrix-dump`) | nuclide, reaction, rate [1/s] | `U238 (n,gamma) 2.8e-10` |

### Python

```sh
python -m pip install .   # needs a Rust toolchain
```

```python
import burnup_rs

chain = burnup_rs.DepletionChain.from_xml_file("chain_casl_pwr.xml")

# One day of decay
atoms, metrics = burnup_rs.solve_decay(chain, {"I135": 1e18, "Cs137": 2e19}, dt=86400.0)
print(atoms["Xe135"], metrics.total_decay_heat_w, metrics.top_decay_heat(3))

# Ten 30-day steps at 150 W with one-group cross sections in barns
xs = {
    "U235": {"fission": 45.0, "(n,gamma)": 10.5},
    "U238": {"fission": 0.10, "(n,gamma)": 0.92},
    "Pu239": {"fission": 108.0, "(n,gamma)": 58.0},
}
steps = [(30 * 86400.0, 150.0)] * 10
snapshots = burnup_rs.deplete(chain, xs, {"U235": 1e21, "U238": 2.2e22}, steps, integrator="cf4")
print(snapshots[-1].flux_n_cm2_s, snapshots[-1].atoms["Pu239"])
```

## Accuracy

All errors are relative.

### Depletion vs OpenMC 0.16.0

`chain_casl_pwr.xml`, 228 nuclides, CRAM-16 and CRAM-48:

| Quantity | Largest error |
|---|---|
| Decay matrix (278 nonzeros) | 0.0 |
| Transmutation matrix (2508 nonzeros) | 1.99e-16 |
| One-group burnup, 1 d to 1000 d, and shutdown decay, 1 s to 10⁸ s | 6.9e-16 to 5.0e-15, depending on the case |
| Atom conservation, closed chain | 4.1e-16 to 6.1e-16 |

Constant-power integrators vs OpenMC `IndependentOperator`, ten 30-day steps at 150 W, key nuclides:

| Integrator | Largest error |
|---|---|
| Predictor | 5.1e-15 |
| CE-CM | 4.1e-15 |
| CF4 | 3.3e-15 |

These numbers show agreement between two implementations of the same methods. They do not measure the error of the nuclear data, the one-group approximation or the time step.

### SIGMA1 vs NJOY `BROADR`

ENDF/B-VIII.0:

| Reaction | Temperatures | Energy window | Peak cross section | Integral |
|---|---|---|---|---|
| U-238 elastic | 0 K → 600 K | 1–100 eV | 6.6e-8 | 2.8e-10 |
| U-238 capture | 250 K → 1200 K | 1–100 eV | 1.3e-4 | 8.3e-5 |
| Pu-239 elastic | 0 K → 900 K | 0.1–50 eV | 4.1e-7 | 7.5e-10 (resonance integral) |

The capture case starts from the 250 K table, because the library has 0 K data only for elastic scattering.

The HDF5 reader was verified bit for bit on all 556 ENDF/B-VIII.0 neutron files (176,536 tables).

### Physics scenarios

UO₂ fuel at 950 W/cm³ with cross sections collapsed on a model PWR spectrum:

| Scenario | Result | Reference |
|---|---|---|
| Xe-135 peak after shutdown | 9.00 h (10-minute output steps), 2.31 × equilibrium | 8.90 h, analytical I-135/Xe-135 solution |
| Sm-149 after 500 h | 1.97 × the value at shutdown | |

Decay heat after 365 days of irradiation, total 228-nuclide chain (fission products + actinides) over Way–Wigner (fission products only):

| Cooling time [s] | 1 | 10 | 10² | 10³ | 10⁴ | 10⁵ | 10⁶ | 10⁷ | 10⁸ |
|---|---|---|---|---|---|---|---|---|---|
| Ratio | 0.19 | 0.31 | 0.48 | 0.70 | 0.92 | 1.27 | 1.00 | 0.81 | 0.45 |

The match at 10⁶ s is a crossing of the two curves. The numerator includes actinide decay heat (mainly U-239 and Np-239, which contribute 36–51% of the 228-nuclide total through 10⁵ s), whereas Way–Wigner is an approximate fission-product-only correlation. Meanwhile, the reduced CASL chain leaves out most short-lived fission products, so **it underestimates decay heat in the first hours after shutdown**; use a full chain for that range.

## Performance

One 228-nuclide solve with 2508 nonzeros on an Apple M5, compared with the SciPy/SuperLU solver of OpenMC 0.16.0:

| Method | OpenMC | burnup-rs | Speedup | burnup-rs, LU reused | Speedup |
|---|---|---|---|---|---|
| CRAM-16 | 2012 µs | 362 µs | 5.6× | 16.8 µs | 120× |
| CRAM-48 | 5566 µs | 1062 µs | 5.2× | 52.4 µs | 106× |

LU reuse applies when the matrix and the step length do not change, as in decay steps of equal length and CRAM substeps. OpenMC factorizes in every solve, so the last column compares different amounts of work.

## Reproducing the results

`burnup verify` checks the numerics against analytical solutions: a Bateman chain, atom conservation, SIGMA1 identities, spectrum collapse, integrator orders, and Xe-135 and Sm-149 after shutdown.

The comparisons with OpenMC and NJOY need a Python environment with OpenMC 0.16.0 and h5py. They expect the chain at `~/openmc/data/chain_casl_pwr.xml` and the neutron data in `~/openmc/data/endfb-viii.0-hdf5/neutron`:

```sh
cargo build --offline --locked --release --bin burnup
python validation/oracle_cram.py
python validation/oracle_xs.py
```

## References

- M. Pusa, "Higher-Order Chebyshev Rational Approximation Method and Application to Burnup Equations", *Nucl. Sci. Eng.* 182, 297–318 (2016). [doi:10.13182/NSE15-26](https://doi.org/10.13182/NSE15-26)
- A. Isotalo, M. Pusa, "Improving the Accuracy of the Chebyshev Rational Approximation Method Using Substeps", *Nucl. Sci. Eng.* 183, 65–77 (2016). [doi:10.13182/NSE15-67](https://doi.org/10.13182/NSE15-67)
- D. E. Cullen, C. R. Weisbin, "Exact Doppler Broadening of Tabulated Cross Sections", *Nucl. Sci. Eng.* 60, 199–229 (1976). [doi:10.13182/NSE76-1](https://doi.org/10.13182/NSE76-1)
- K. Way, E. P. Wigner, "The Rate of Decay of Fission Products", *Phys. Rev.* 73, 1318–1330 (1948). [doi:10.1103/PhysRev.73.1318](https://doi.org/10.1103/PhysRev.73.1318)
- P. K. Romano et al., "OpenMC: A state-of-the-art Monte Carlo code for research and development", *Ann. Nucl. Energy* 82, 90–97 (2015). [doi:10.1016/j.anucene.2014.07.048](https://doi.org/10.1016/j.anucene.2014.07.048)
- D. A. Brown et al., "ENDF/B-VIII.0: The 8th Major Release of the Nuclear Reaction Data Library", *Nucl. Data Sheets* 148, 1–142 (2018). [doi:10.1016/j.nds.2018.02.001](https://doi.org/10.1016/j.nds.2018.02.001)

## License

Licensed under either the [Apache License, Version 2.0](LICENSE-APACHE) or the [MIT license](LICENSE-MIT), at your option.
