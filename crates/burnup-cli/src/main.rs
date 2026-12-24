use std::env;
use std::fmt::Display;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use burnup_cram::{
    compute_metrics, CramOrder, CramSolver, CscMatrix, DepletionChain, ReactionRates, SolverError,
    JOULE_PER_EV,
};
use burnup_xs::{
    broaden_onto_grid, collapse_multigroup, collapse_one_group, erf_f64, sm149_shutdown_analytical,
    way_wigner_decay_heat_ratio, xe135_peak_time_s, xe135_shutdown_analytical, DepletionSimulator,
    DepletionStep, EndfNuclide, LowEnergyExtrapolation, MicroXsLibrary, NormalizationMode,
    PwrSpectrum, Sigma1Config, TimeIntegrator,
};

const USAGE: &str = "\
burnup — pure-Rust CRAM-16/48 depletion, decay heat and SIGMA1 Doppler broadening

USAGE:
  burnup decay --chain <xml> --init <tsv> --dt <sec> [--order <16|48>] [--substeps <N>]
  burnup run --chain <xml> --order <16|48> --dt <sec> [--substeps <N>] --init <tsv> [--rates <tsv>]
  burnup deplete --chain <xml> --micro-xs <tsv> --init <tsv> --integrator <predictor|cecm|cf4> --order <16|48> [--substeps <N>] --steps <dt:power_w,...>
  burnup broaden --h5 <file.h5> --mt <MT> --from <T1> --to <T2> [--e-lo <eV>] [--e-hi <eV>] [--full-grid]
  burnup scenarios --chain <xml> --h5-dir <neutron_dir> [--temp <T>]
  burnup verify [--chain <xml>] [--h5-dir <neutron_dir>]
  burnup bench [--chain <xml>] [--rates <tsv>] [--order <16|48>] [--dt <sec>] [--substeps <N>] [--iters <K>]
  burnup matrix-dump --chain <xml> [--rates <tsv>]

`broaden` needs T2 above T1. It compares with the library data at T2 from --e-lo (default
1.0 eV) to --e-hi (default 100.0 eV), or on the whole energy grid with --full-grid.

`verify` and `bench` need no data files. Without --chain, `bench` uses a synthetic
228-nuclide matrix. Without --order, it runs both CRAM-16 and CRAM-48.";

const HOUR: f64 = 3600.0;
const DAY: f64 = 24.0 * HOUR;

/// Prints an error and exits: code 2 for a wrong command line, 1 for everything else.
fn fail(code: i32, message: impl Display) -> ! {
    eprintln!("{message}");
    process::exit(code);
}

fn usage() -> ! {
    fail(2, USAGE)
}

/// Exits unless `args` consists of the given flags, each used at most once and
/// each value flag followed by its value.
fn validate_flags(args: &[String], value_flags: &[&str], bool_flags: &[&str]) {
    if let Err(message) = check_flags(args, value_flags, bool_flags) {
        fail(2, message);
    }
}

fn check_flags(args: &[String], value_flags: &[&str], bool_flags: &[&str]) -> Result<(), String> {
    let mut seen: Vec<&str> = Vec::new();
    let mut rest = args.iter().map(String::as_str);
    while let Some(arg) = rest.next() {
        if value_flags.contains(&arg) {
            // No valid value starts with `--`, so that is already the next flag.
            if rest
                .next()
                .is_none_or(|value| value.is_empty() || value.starts_with("--"))
            {
                return Err(format!("Missing value for flag: {arg}"));
            }
        } else if !bool_flags.contains(&arg) {
            let problem = if arg.starts_with('-') {
                "Unknown flag"
            } else {
                "Unexpected argument"
            };
            let known = [value_flags, bool_flags].concat().join(", ");
            return Err(format!("{problem}: {arg} (this command takes {known})"));
        }
        if seen.contains(&arg) {
            return Err(format!("Flag given more than once: {arg}"));
        }
        seen.push(arg);
    }
    Ok(())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Value of an optional flag; `validate_flags` has checked that there is one.
fn get_arg(args: &[String], flag: &str) -> Option<String> {
    let i = args.iter().position(|a| a == flag)?;
    args.get(i + 1).cloned()
}

fn require_arg(args: &[String], flag: &str) -> String {
    get_arg(args, flag).unwrap_or_else(|| {
        eprintln!("Missing required flag: {flag}");
        usage();
    })
}

/// Parsed value of an optional flag. Exits unless it satisfies `valid`.
fn parse_arg<T: std::str::FromStr>(
    args: &[String],
    flag: &str,
    expected: &str,
    valid: impl FnOnce(&T) -> bool,
) -> Option<T> {
    get_arg(args, flag).map(|s| {
        s.parse().ok().filter(valid).unwrap_or_else(|| {
            fail(
                2,
                format!("Invalid {flag} value: {s} (expected {expected})"),
            )
        })
    })
}

/// Optional time or energy.
fn parse_quantity(args: &[String], flag: &str) -> Option<f64> {
    parse_arg(args, flag, "a finite number >= 0", is_quantity)
}

/// Optional number of repetitions.
fn parse_count(args: &[String], flag: &str) -> Option<usize> {
    parse_arg(args, flag, "a positive integer", |n| *n > 0)
}

/// Whether `v` can be a time, energy, power, reaction rate or cross section.
fn is_quantity(v: &f64) -> bool {
    v.is_finite() && *v >= 0.0
}

fn parse_order(s: &str) -> CramOrder {
    match s {
        "16" | "cram16" | "CRAM16" => CramOrder::Cram16,
        "48" | "cram48" | "CRAM48" => CramOrder::Cram48,
        other => fail(
            2,
            format!("Unsupported CRAM order '{other}' (expected 16 or 48)"),
        ),
    }
}

fn parse_integrator(s: &str) -> TimeIntegrator {
    match s.to_ascii_lowercase().as_str() {
        "predictor" => TimeIntegrator::Predictor,
        "cecm" | "ce-cm" => TimeIntegrator::CeCm,
        "cf4" => TimeIntegrator::Cf4,
        other => fail(
            2,
            format!("Unsupported integrator '{other}' (expected predictor, cecm, cf4)"),
        ),
    }
}

/// Parses constant-power steps written as `dt:power_w,...`.
fn parse_steps(spec: &str) -> Result<Vec<DepletionStep>, String> {
    let quantity = |text: &str| text.parse().ok().filter(is_quantity);
    spec.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| {
            item.split_once(':')
                .and_then(|(dt, power_w)| {
                    Some(DepletionStep {
                        dt: quantity(dt)?,
                        mode: NormalizationMode::ConstantPower {
                            power_w: quantity(power_w)?,
                        },
                    })
                })
                .ok_or_else(|| {
                    format!("Invalid step '{item}' (expected dt:power_w, both finite and >= 0)")
                })
        })
        .collect()
}

fn read_input(what: &str, path: &str) -> String {
    fs::read_to_string(path)
        .unwrap_or_else(|e| fail(1, format!("Failed to read {what} file '{path}': {e}")))
}

/// Numbered lines of an input file without blank lines and `#` comments.
fn data_lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(i, line)| (i + 1, line.trim()))
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
}

/// Parses `nuclide atoms` lines into an inventory in chain order; repeated
/// nuclides add up. Atoms may be negative, as in CRAM results for trace nuclides.
fn parse_inventory(chain: &DepletionChain, text: &str) -> Result<Vec<f64>, String> {
    let mut n0 = vec![0.0_f64; chain.len()];
    for (lineno, line) in data_lines(text) {
        let mut columns = line.split_whitespace();
        let name = columns.next().unwrap_or_default();
        let atoms: f64 = columns
            .next()
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| format!("line {lineno}: expected `nuclide atoms`, got: {line}"))?;
        let idx = chain
            .nuclide_index(name)
            .ok_or_else(|| format!("line {lineno}: nuclide '{name}' is not in the chain"))?;
        n0[idx] += atoms;
        if !n0[idx].is_finite() {
            return Err(format!("line {lineno}: atoms of {name} are not finite"));
        }
    }
    Ok(n0)
}

/// Line number, nuclide, reaction type and value.
type ReactionRow<'a> = (usize, &'a str, &'a str, f64);

/// Parses `nuclide reaction value` lines.
fn parse_reactions(text: &str) -> Result<Vec<ReactionRow<'_>>, String> {
    data_lines(text)
        .map(|(lineno, line)| {
            let mut columns = line.split_whitespace();
            let mut row = || {
                let (nuclide, reaction) = (columns.next()?, columns.next()?);
                let value = columns.next()?.parse().ok().filter(is_quantity)?;
                Some((lineno, nuclide, reaction, value))
            };
            row().ok_or_else(|| {
                format!("line {lineno}: expected `nuclide reaction value` with a finite value >= 0, got: {line}")
            })
        })
        .collect()
}

fn load_init_vector(chain: &DepletionChain, path: &str) -> Vec<f64> {
    parse_inventory(chain, &read_input("init", path))
        .unwrap_or_else(|e| fail(1, format!("Invalid init file '{path}', {e}")))
}

/// Reads a table of reaction values and passes its entries to `set`, which returns
/// `false` if the chain does not have the nuclide or the reaction type.
fn load_reactions(what: &str, path: &str, mut set: impl FnMut(&str, &str, f64) -> bool) {
    let text = read_input(what, path);
    let rows = parse_reactions(&text)
        .unwrap_or_else(|e| fail(1, format!("Invalid {what} file '{path}', {e}")));
    for (lineno, nuclide, reaction, value) in rows {
        if !set(nuclide, reaction, value) {
            eprintln!(
                "Warning: ignored unknown nuclide/reaction ({nuclide}, {reaction}) on line {lineno} of {what} file '{path}'"
            );
        }
    }
}

fn load_rates(chain: &DepletionChain, path: &str) -> ReactionRates {
    let mut rates = ReactionRates::new(chain);
    load_reactions("rates", path, |nuclide, reaction, rate| {
        rates.set(nuclide, reaction, rate)
    });
    rates
}

fn load_micro_xs(chain: &DepletionChain, path: &str) -> MicroXsLibrary {
    let mut lib = MicroXsLibrary::new();
    load_reactions("micro-xs", path, |nuclide, reaction, sigma_barns| {
        lib.set(nuclide, reaction, sigma_barns);
        chain.nuclide_index(nuclide).is_some()
            && chain.reaction_types.iter().any(|known| known == reaction)
    });
    lib
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\x1f' => out.push_str(&format!("\\u{:04x}", u32::from(c))),
            _ => out.push(c),
        }
    }
    out
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.17e}")
    } else {
        "null".to_string()
    }
}

fn cmd_matrix_dump(args: &[String]) {
    validate_flags(args, &["--chain", "--rates"], &[]);
    let chain = load_chain(&require_arg(args, "--chain"));
    let mat = load_matrix(args, &chain);

    println!(
        "# nrows={} ncols={} nnz={}",
        mat.nrows,
        mat.ncols,
        mat.nnz()
    );
    for col in 0..mat.ncols {
        let start = mat.col_ptr[col];
        let end = mat.col_ptr[col + 1];
        for idx in start..end {
            let row = mat.row_idx[idx];
            let val = mat.values[idx];
            println!("{row}\t{col}\t{val:.17e}");
        }
    }
}

/// Reads a depletion chain with at least one nuclide.
fn load_chain(path: &str) -> DepletionChain {
    let chain = DepletionChain::from_xml_file(path)
        .unwrap_or_else(|e| fail(1, format!("Failed to parse chain XML: {e}")));
    if chain.is_empty() {
        fail(1, format!("Chain '{path}' has no nuclides"));
    }
    chain
}

/// Result of a CRAM solve or factorization.
fn solved<T>(result: Result<T, SolverError>) -> T {
    result.unwrap_or_else(|e| fail(1, format!("CRAM solve failed: {e}")))
}

/// Transmutation matrix with the optional `--rates`, or the decay matrix.
fn load_matrix(args: &[String], chain: &DepletionChain) -> CscMatrix {
    match get_arg(args, "--rates") {
        Some(path) => chain.form_matrix(&load_rates(chain, &path), None),
        None => chain.decay_matrix(),
    }
}

fn cmd_run(args: &[String]) {
    validate_flags(
        args,
        &[
            "--chain",
            "--order",
            "--dt",
            "--substeps",
            "--init",
            "--rates",
        ],
        &[],
    );
    let chain = load_chain(&require_arg(args, "--chain"));
    let order = parse_order(&require_arg(args, "--order"));
    let mat = load_matrix(args, &chain);
    solve_and_print(args, &chain, &mat, order, 0);
}

fn cmd_decay(args: &[String]) {
    if has_flag(args, "--rates") {
        fail(2, "`decay` has no reactions; use `run` with --rates");
    }
    validate_flags(
        args,
        &["--chain", "--init", "--dt", "--order", "--substeps"],
        &[],
    );
    let chain = load_chain(&require_arg(args, "--chain"));
    let order = get_arg(args, "--order").map_or(CramOrder::Cram48, |s| parse_order(&s));
    solve_and_print(args, &chain, &chain.decay_matrix(), order, 10);
}

/// Solves one step and prints the inventory as JSON, with the `top` largest
/// decay-heat contributors if `top > 0`.
fn solve_and_print(
    args: &[String],
    chain: &DepletionChain,
    mat: &CscMatrix,
    order: CramOrder,
    top: usize,
) {
    require_arg(args, "--dt");
    let dt = parse_quantity(args, "--dt").unwrap_or_default();
    let substeps = parse_count(args, "--substeps").unwrap_or(1);
    let n0 = load_init_vector(chain, &require_arg(args, "--init"));

    let solver = CramSolver::new(order);
    let t0 = Instant::now();
    let n_end = solved(solver.solve(mat, &n0, dt, substeps));
    let elapsed_us = t0.elapsed().as_secs_f64() * 1e6;

    let metrics = compute_metrics(chain, &n_end);

    let mut out = String::with_capacity(16384);
    out.push_str("{\n");
    out.push_str(&format!("  \"order\": {},\n", order_number(order)));
    out.push_str(&format!("  \"dt\": {},\n", json_f64(dt)));
    out.push_str(&format!("  \"substeps\": {substeps},\n"));
    out.push_str(&format!("  \"elapsed_us\": {},\n", json_f64(elapsed_us)));
    out.push_str(&format!(
        "  \"total_atoms\": {},\n",
        json_f64(metrics.total_atoms)
    ));
    out.push_str(&format!(
        "  \"total_activity_bq\": {},\n",
        json_f64(metrics.total_activity_bq)
    ));
    out.push_str(&format!(
        "  \"total_decay_heat_w\": {},\n",
        json_f64(metrics.total_decay_heat_w)
    ));
    out.push_str(&format!(
        "  \"actinide_decay_heat_w\": {},\n",
        json_f64(metrics.actinide_decay_heat_w)
    ));
    out.push_str(&format!(
        "  \"fp_decay_heat_w\": {},\n",
        json_f64(metrics.fp_decay_heat_w)
    ));
    out.push_str(&format!(
        "  \"other_decay_heat_w\": {},\n",
        json_f64(metrics.other_decay_heat_w)
    ));
    out.push_str(&format!(
        "  \"min_concentration\": {},\n",
        json_f64(metrics.min_concentration)
    ));
    out.push_str(&format!(
        "  \"negative_count\": {},\n",
        metrics.negative_count
    ));
    out.push_str(&format!(
        "  \"negative_l1_norm\": {},\n",
        json_f64(metrics.negative_l1_norm)
    ));
    if top > 0 {
        let entries: Vec<String> = metrics
            .top_decay_heat(chain, top)
            .iter()
            .filter(|(_, w)| *w > 0.0)
            .map(|(name, w)| {
                format!(
                    "    {{\"nuclide\": \"{}\", \"decay_heat_w\": {}, \"percent\": {}}}",
                    json_escape(name),
                    json_f64(*w),
                    json_f64(100.0 * w / metrics.total_decay_heat_w)
                )
            })
            .collect();
        out.push_str(&format!(
            "  \"top_decay_heat\": [\n{}\n  ],\n",
            entries.join(",\n")
        ));
    }
    out.push_str("  \"nuclides\": {\n");
    for (i, nuc) in chain.nuclides.iter().enumerate() {
        let comma = if i + 1 < chain.nuclides.len() {
            ","
        } else {
            ""
        };
        out.push_str(&format!(
            "    \"{}\": {}{comma}\n",
            json_escape(&nuc.name),
            json_f64(n_end[i])
        ));
    }
    out.push_str("  }\n");
    out.push_str("}\n");
    print!("{out}");
}

fn order_number(order: CramOrder) -> u32 {
    match order {
        CramOrder::Cram16 => 16,
        CramOrder::Cram48 => 48,
    }
}

fn cmd_bench(args: &[String]) {
    validate_flags(
        args,
        &[
            "--chain",
            "--rates",
            "--order",
            "--dt",
            "--substeps",
            "--iters",
        ],
        &[],
    );
    let orders = match get_arg(args, "--order") {
        Some(s) => vec![parse_order(&s)],
        None => vec![CramOrder::Cram16, CramOrder::Cram48],
    };
    let dt = parse_quantity(args, "--dt").unwrap_or(30.0 * DAY);
    let substeps = parse_count(args, "--substeps").unwrap_or(1);
    let iters = parse_count(args, "--iters").unwrap_or(50);

    let (mat, n0) = match get_arg(args, "--chain") {
        Some(path) => {
            let chain = load_chain(&path);
            let mat = load_matrix(args, &chain);
            let mut n0 = vec![0.0_f64; chain.len()];
            if let Some(i) = chain.nuclide_index("U235") {
                n0[i] = 1.0e21;
            }
            if let Some(i) = chain.nuclide_index("U238") {
                n0[i] = 2.2e22;
            }
            (mat, n0)
        }
        None => {
            if has_flag(args, "--rates") {
                fail(2, "--rates needs --chain");
            }
            let mat = synthetic_matrix(true);
            eprintln!(
                "No --chain given: synthetic PWR-like matrix, {} nuclides, nnz = {}",
                mat.nrows,
                mat.nnz()
            );
            (mat, synthetic_inventory())
        }
    };
    for order in orders {
        bench_order(&mat, &n0, order, dt, substeps, iters);
    }
}

/// Times full solves and solves with reused LU factors; prints one JSON line.
fn bench_order(
    mat: &CscMatrix,
    n0: &[f64],
    order: CramOrder,
    dt: f64,
    substeps: usize,
    iters: usize,
) {
    let solver = CramSolver::new(order);

    let mut acc = 0.0_f64;
    let res = solved(solver.solve(mat, n0, dt, substeps));
    acc += res[0];

    let t0 = Instant::now();
    for _ in 0..iters {
        let out = solved(solver.solve(mat, n0, dt, substeps));
        acc += out[0];
    }
    let full_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    let step_dt = dt / (substeps as f64);
    let prepared = solved(solver.prepare(mat, step_dt));
    let t1 = Instant::now();
    for _ in 0..iters {
        let out = solved(prepared.apply(n0, substeps));
        acc += out[0];
    }
    let reuse_us = t1.elapsed().as_secs_f64() * 1e6 / (iters as f64);

    println!(
        "{{\"order\": {}, \"nnz\": {}, \"substeps\": {}, \"iters\": {}, \"full_solve_us\": {}, \"reuse_solve_us\": {}, \"checksum\": {}}}",
        order_number(order),
        mat.nnz(),
        substeps,
        iters,
        json_f64(full_us),
        json_f64(reuse_us),
        json_f64(acc)
    );
}

// Layout of the synthetic problem: 3 light nuclides, 48 fission-product mass
// chains of 4 isobars, 33 actinides.
const N_LIGHT: usize = 3;
const N_MASS_CHAINS: usize = 48;
const ISOBARS: usize = 4;
const N_FP: usize = N_MASS_CHAINS * ISOBARS;
const N_ACTINIDES: usize = 33;
const N_SYNTHETIC: usize = N_LIGHT + N_FP + N_ACTINIDES;

/// Deterministic 228-nuclide matrix [1/s] with the structure of a PWR depletion
/// problem: beta-decay chains, neutron capture, alpha decay with helium
/// production, and dense fission-yield columns.
///
/// The values are illustrative, not evaluated data. Without `fission` the
/// system is closed: helium production is left out and every column sums to zero.
fn synthetic_matrix(fission: bool) -> CscMatrix {
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    let transfer = |t: &mut Vec<(usize, usize, f64)>, from: usize, to: usize, rate: f64| {
        t.push((from, from, -rate));
        t.push((to, from, rate));
    };
    let actinide = |k: usize| N_LIGHT + N_FP + k;

    // Light nuclides: He-4 is a sink, the other two capture into each other.
    transfer(&mut triplets, 1, 2, 1.0e-9);
    transfer(&mut triplets, 2, 1, 1.0e-13);

    for chain in 0..N_MASS_CHAINS {
        for z in 0..ISOBARS {
            let i = N_LIGHT + ISOBARS * chain + z;
            if z + 1 < ISOBARS {
                // Half-lives grow along the isobar, from seconds to years.
                let spread = ((7 * chain + 3 * z) % 11) as f64 / 11.0;
                let half_life = 10f64.powf(1.0 + 2.2 * z as f64 + 2.0 * spread);
                transfer(&mut triplets, i, i + 1, std::f64::consts::LN_2 / half_life);
            }
            if chain + 1 < N_MASS_CHAINS {
                let sigma_barns = 10f64.powf(((5 * chain + 2 * z) % 13) as f64 / 3.0 - 1.0);
                transfer(&mut triplets, i, i + ISOBARS, sigma_barns * 3.0e-10);
            }
        }
    }

    for k in 0..N_ACTINIDES {
        let i = actinide(k);
        if k + 1 < N_ACTINIDES {
            transfer(
                &mut triplets,
                i,
                actinide(k + 1),
                (1 + (3 * k) % 7) as f64 * 3.0e-9,
            );
        }
        if k % 3 == 1 && k + 4 < N_ACTINIDES {
            let half_life = 10f64.powf(3.0 + (k % 5) as f64);
            transfer(
                &mut triplets,
                i,
                actinide(k + 4),
                std::f64::consts::LN_2 / half_life,
            );
        }
        if k % 2 == 0 && k >= 5 {
            let half_life = 10f64.powf(8.0 + (k % 7) as f64);
            let lambda = std::f64::consts::LN_2 / half_life;
            transfer(&mut triplets, i, actinide(k - 5), lambda);
            if fission {
                triplets.push((0, i, lambda));
            }
        }
        if fission && k > 0 && k % 3 == 0 {
            let rate = (1 + k % 4) as f64 * 5.0e-9;
            triplets.push((i, i, -rate));
            // Two mass peaks that shift with the parent; the yields sum to two.
            let weight = |j: usize| {
                let a = (j / ISOBARS) as f64;
                let light = (a - 12.0 - 0.1 * k as f64) / 5.0;
                let heavy = (a - 35.0) / 5.0;
                let share = [0.35, 0.4, 0.2, 0.05][j % ISOBARS];
                share * ((-0.5 * light * light).exp() + (-0.5 * heavy * heavy).exp() + 1e-4)
            };
            let total: f64 = (0..N_FP).map(weight).sum();
            for j in 0..N_FP {
                triplets.push((N_LIGHT + j, i, 2.0 * rate * weight(j) / total));
            }
        }
    }
    CscMatrix::from_triplets(N_SYNTHETIC, N_SYNTHETIC, &triplets)
}

/// Fresh fuel for [`synthetic_matrix`]: two heavy nuclides and a light absorber.
fn synthetic_inventory() -> Vec<f64> {
    let mut n0 = vec![0.0; N_SYNTHETIC];
    n0[1] = 1.0e19;
    n0[N_LIGHT + N_FP + 6] = 1.0e21;
    n0[N_LIGHT + N_FP + 9] = 2.2e22;
    n0
}

fn trapz_integral(e: &[f64], y: &[f64]) -> f64 {
    e.windows(2)
        .zip(y.windows(2))
        .map(|(ew, yw)| 0.5 * (ew[1] - ew[0]) * (yw[0] + yw[1]))
        .sum()
}

fn resonance_integral(e: &[f64], y: &[f64]) -> f64 {
    e.windows(2)
        .zip(y.windows(2))
        .map(|(ew, yw)| {
            let (e0, e1) = (ew[0], ew[1]);
            let (y0, y1) = (yw[0], yw[1]);
            if e0 <= 0.0 || e1 <= e0 {
                return 0.0;
            }
            // Exact integral of linear y(E) / E over [e0, e1]:
            // y(E) = y0 + m*(E - e0) => int (y0 - m*e0)/E + m dE
            let m = (y1 - y0) / (e1 - e0);
            (y0 - m * e0) * (e1 / e0).ln() + m * (e1 - e0)
        })
        .sum()
}

/// Range of the comparison [eV] from `--e-lo`, `--e-hi` and `--full-grid`.
fn energy_range(args: &[String]) -> (f64, f64) {
    let e_lo = parse_quantity(args, "--e-lo");
    let e_hi = parse_quantity(args, "--e-hi");
    if has_flag(args, "--full-grid") {
        if e_lo.or(e_hi).is_some() {
            fail(2, "--full-grid cannot be combined with --e-lo or --e-hi");
        }
        return (0.0, f64::INFINITY);
    }
    let (e_lo, e_hi) = (e_lo.unwrap_or(1.0), e_hi.unwrap_or(100.0));
    if e_lo >= e_hi {
        fail(
            2,
            format!("--e-lo ({e_lo} eV) must be below --e-hi ({e_hi} eV)"),
        );
    }
    (e_lo, e_hi)
}

fn cmd_broaden(args: &[String]) {
    validate_flags(
        args,
        &["--h5", "--mt", "--from", "--to", "--e-lo", "--e-hi"],
        &["--full-grid"],
    );
    let h5_path = require_arg(args, "--h5");
    let mt: u32 = require_arg(args, "--mt")
        .parse()
        .unwrap_or_else(|_| fail(2, "Invalid --mt"));
    let from_t = require_arg(args, "--from");
    let to_t = require_arg(args, "--to");
    let (e_lo, e_hi) = energy_range(args);

    let r = compare_broadening(&h5_path, mt, &from_t, &to_t, e_lo, e_hi)
        .unwrap_or_else(|(code, message)| fail(code, message));

    println!(
        "{{\n  \"nuclide\": \"{}\",\n  \"mt\": {},\n  \"from\": \"{}\",\n  \"to\": \"{}\",\n  \"n_eval\": {},\n  \"elapsed_ms\": {},\n  \"peak_energy_ev\": {},\n  \"peak_rust\": {},\n  \"peak_njoy\": {},\n  \"peak_rel_err\": {},\n  \"integral_rel_err\": {},\n  \"res_integral_rel_err\": {},\n  \"p50_rel_err\": {},\n  \"p99_rel_err\": {},\n  \"max_rel_err\": {}\n}}",
        json_escape(&r.nuclide),
        mt,
        json_escape(&from_t),
        json_escape(&to_t),
        r.n_eval,
        json_f64(r.elapsed_ms),
        json_f64(r.peak_energy_ev),
        json_f64(r.peak_rust),
        json_f64(r.peak_njoy),
        json_f64(r.peak_rel_err),
        json_f64(r.integral_rel_err),
        json_f64(r.res_integral_rel_err),
        json_f64(r.p50_rel_err),
        json_f64(r.p99_rel_err),
        json_f64(r.max_rel_err)
    );
}

/// SIGMA1 result against the NJOY data of the library at the target temperature.
struct BroadeningComparison {
    nuclide: String,
    n_eval: usize,
    elapsed_ms: f64,
    peak_energy_ev: f64,
    peak_rust: f64,
    peak_njoy: f64,
    peak_rel_err: f64,
    integral_rel_err: f64,
    res_integral_rel_err: f64,
    p50_rel_err: f64,
    p99_rel_err: f64,
    max_rel_err: f64,
}

/// Broadens reaction `mt` from `from_t` to `to_t` and compares it with the
/// library on `[e_lo, e_hi]`. Errors carry the exit code of the command.
fn compare_broadening(
    h5_path: impl AsRef<Path>,
    mt: u32,
    from_t: &str,
    to_t: &str,
    e_lo: f64,
    e_hi: f64,
) -> Result<BroadeningComparison, (i32, String)> {
    let h5_path = h5_path.as_ref();
    let nuc = EndfNuclide::open(h5_path).map_err(|e| {
        (
            1,
            format!("Failed to open HDF5 '{}': {e}", h5_path.display()),
        )
    })?;
    let kt = |t: &str| {
        nuc.kt_ev(t)
            .map_err(|e| (1, format!("Failed to read kT({t}): {e}")))
    };
    let table = |t: &str| {
        nuc.reaction_full_grid(mt, t)
            .map_err(|e| (1, format!("Failed to read MT={mt} at {t}: {e}")))
    };
    let delta_kt = kt(to_t)? - kt(from_t)?;
    if delta_kt <= 0.0 {
        return Err((
            2,
            format!("Cannot broaden from {from_t} to {to_t}: --to must be the higher temperature"),
        ));
    }
    let (e_in, xs_in) = table(from_t)?;
    let (e_ref_full, xs_ref_full) = table(to_t)?;

    // Only a damaged file fails here, and the kernel would panic on it.
    if !(delta_kt.is_finite()
        && nuc.awr.is_finite()
        && nuc.awr > 0.0
        && !e_in.is_empty()
        && e_in.iter().all(is_quantity)
        && e_in.windows(2).all(|w| w[0] <= w[1]))
    {
        return Err((
            1,
            format!("Invalid kT, mass or energy grid for MT={mt} at {from_t}"),
        ));
    }

    let (e_eval, xs_ref): (Vec<f64>, Vec<f64>) = e_ref_full
        .into_iter()
        .zip(xs_ref_full)
        .filter(|&(e, _)| e >= e_lo && e <= e_hi)
        .unzip();

    if e_eval.is_empty() {
        return Err((1, format!("No grid points in [{e_lo}, {e_hi}] eV")));
    }

    let config = Sigma1Config {
        low_energy_extrapolation: LowEnergyExtrapolation::OneOverV,
        ..Sigma1Config::default()
    };

    let t0 = Instant::now();
    let xs_rust = broaden_onto_grid(&e_in, &xs_in, nuc.awr, delta_kt, &e_eval, config);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Peak comparison inside [e_lo, e_hi]
    let mut peak_idx = 0usize;
    let mut peak_njoy = -1.0_f64;
    for (i, &v) in xs_ref.iter().enumerate() {
        if v > peak_njoy {
            peak_njoy = v;
            peak_idx = i;
        }
    }
    let peak_rust = xs_rust[peak_idx];
    let peak_energy_ev = e_eval[peak_idx];
    let peak_rel_err = (peak_rust - peak_njoy).abs() / peak_njoy.max(1e-300);

    let int_rust = trapz_integral(&e_eval, &xs_rust);
    let int_njoy = trapz_integral(&e_eval, &xs_ref);
    let integral_rel_err = (int_rust - int_njoy).abs() / int_njoy.max(1e-300);

    let ri_rust = resonance_integral(&e_eval, &xs_rust);
    let ri_njoy = resonance_integral(&e_eval, &xs_ref);
    let res_integral_rel_err = (ri_rust - ri_njoy).abs() / ri_njoy.max(1e-300);

    let mut rel_errs: Vec<f64> = xs_rust
        .iter()
        .zip(xs_ref.iter())
        .filter(|(_, &r)| r > 1e-12)
        .map(|(&a, &r)| (a - r).abs() / r)
        .collect();
    rel_errs.sort_by(|a, b| a.total_cmp(b));
    let p50_rel_err = if rel_errs.is_empty() {
        0.0
    } else {
        rel_errs[rel_errs.len() / 2]
    };
    let p99_rel_err = if rel_errs.is_empty() {
        0.0
    } else {
        rel_errs[((rel_errs.len() - 1) * 99) / 100]
    };
    let max_rel_err = rel_errs.last().copied().unwrap_or(0.0);

    Ok(BroadeningComparison {
        nuclide: nuc.name.clone(),
        n_eval: e_eval.len(),
        elapsed_ms,
        peak_energy_ev,
        peak_rust,
        peak_njoy,
        peak_rel_err,
        integral_rel_err,
        res_integral_rel_err,
        p50_rel_err,
        p99_rel_err,
        max_rel_err,
    })
}

fn cmd_deplete(args: &[String]) {
    validate_flags(
        args,
        &[
            "--chain",
            "--micro-xs",
            "--init",
            "--integrator",
            "--order",
            "--substeps",
            "--steps",
        ],
        &[],
    );
    let chain_path = require_arg(args, "--chain");
    let xs_path = require_arg(args, "--micro-xs");
    let init_path = require_arg(args, "--init");
    let integrator = parse_integrator(&require_arg(args, "--integrator"));
    let order = parse_order(&require_arg(args, "--order"));
    let substeps = parse_count(args, "--substeps").unwrap_or(1);
    let steps = parse_steps(&require_arg(args, "--steps")).unwrap_or_else(|e| fail(2, e));

    let chain = load_chain(&chain_path);
    let micro_xs = load_micro_xs(&chain, &xs_path);
    let n0 = load_init_vector(&chain, &init_path);

    let sim = DepletionSimulator::new(&chain, &micro_xs, integrator, order, substeps);
    let t0 = Instant::now();
    let snaps = sim
        .run(&n0, &steps)
        .unwrap_or_else(|e| fail(1, format!("Depletion simulation failed: {e}")));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut out = String::with_capacity(65536);
    out.push_str("{\n");
    out.push_str(&format!("  \"elapsed_ms\": {},\n", json_f64(elapsed_ms)));
    out.push_str("  \"snapshots\": [\n");
    for (si, snap) in snaps.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str(&format!("      \"time_s\": {},\n", json_f64(snap.time_s)));
        out.push_str(&format!(
            "      \"flux_n_cm2_s\": {},\n",
            json_f64(snap.flux_n_cm2_s)
        ));
        out.push_str(&format!(
            "      \"total_atoms\": {},\n",
            json_f64(snap.metrics.total_atoms)
        ));
        out.push_str(&format!(
            "      \"total_activity_bq\": {},\n",
            json_f64(snap.metrics.total_activity_bq)
        ));
        out.push_str(&format!(
            "      \"total_decay_heat_w\": {},\n",
            json_f64(snap.metrics.total_decay_heat_w)
        ));
        out.push_str("      \"nuclides\": {\n");
        for (i, nuc) in chain.nuclides.iter().enumerate() {
            let comma = if i + 1 < chain.nuclides.len() {
                ","
            } else {
                ""
            };
            out.push_str(&format!(
                "        \"{}\": {}{comma}\n",
                json_escape(&nuc.name),
                json_f64(snap.atoms[i])
            ));
        }
        out.push_str("      }\n");
        let scomma = if si + 1 < snaps.len() { "," } else { "" };
        out.push_str(&format!("    }}{scomma}\n"));
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    print!("{out}");
}

fn reaction_to_mt(rx: &str) -> Option<u32> {
    match rx {
        "(n,gamma)" => Some(102),
        "fission" => Some(18),
        "(n,2n)" => Some(16),
        "(n,3n)" => Some(17),
        "(n,4n)" => Some(37),
        "(n,p)" => Some(103),
        "(n,a)" => Some(107),
        _ => None,
    }
}

fn build_collapsed_pwr_library(
    chain: &DepletionChain,
    h5_dir: &Path,
    temp_label: &str,
) -> (MicroXsLibrary, usize) {
    // Thermal neutron spectrum is thermalized by the PWR moderator (~600 K),
    // while fuel cross sections are evaluated at the fuel temperature (e.g. 900 K).
    let pwr = PwrSpectrum::typical_pwr(600.0);
    let grid = PwrSpectrum::default_log_grid(1.0e-5, 2.0e7, 150);
    let spec = pwr.to_tabulated(&grid);

    let mut lib = MicroXsLibrary::new();
    let mut loaded_nuclides = 0usize;

    for nuc in &chain.nuclides {
        let h5_path = h5_dir.join(format!("{}.h5", nuc.name));
        if !h5_path.exists() {
            continue;
        }
        let Ok(endf) = EndfNuclide::open(&h5_path) else {
            continue;
        };
        let Ok(e_grid) = endf.energy_grid(temp_label) else {
            continue;
        };
        loaded_nuclides += 1;
        let mut seen = std::collections::HashSet::new();
        for rx in &nuc.reactions {
            if !seen.insert(rx.reaction_type.as_str()) {
                continue;
            }
            let Some(mt) = reaction_to_mt(&rx.reaction_type) else {
                continue;
            };
            if let Ok((thresh, xs)) = endf.reaction_xs(mt, temp_label) {
                let sigma_1g = collapse_one_group(&e_grid, &xs, thresh, &spec);
                if sigma_1g > 0.0 {
                    lib.set(&nuc.name, &rx.reaction_type, sigma_1g);
                }
            }
        }
    }
    (lib, loaded_nuclides)
}

fn cmd_scenarios(args: &[String]) {
    validate_flags(args, &["--chain", "--h5-dir", "--temp"], &[]);
    let chain_path = require_arg(args, "--chain");
    let h5_dir = require_arg(args, "--h5-dir");
    let temp_label = get_arg(args, "--temp").unwrap_or_else(|| "900K".to_string());

    let chain = load_chain(&chain_path);
    let index = |name: &str| {
        chain.nuclide_index(name).unwrap_or_else(|| {
            fail(
                1,
                format!("`scenarios` needs {name}, which is not in chain '{chain_path}'"),
            )
        })
    };

    // Fresh PWR UO2 fuel (1 cm^3 equivalent)
    let mut n_fresh = vec![0.0_f64; chain.len()];
    n_fresh[index("U235")] = 9.5e20;
    n_fresh[index("U238")] = 2.18e22;
    n_fresh[index("U234")] = 7.5e18;
    let i135_idx = index("I135");
    let xe135_idx = index("Xe135");
    let pm149_idx = index("Pm149");
    let sm149_idx = index("Sm149");

    if !Path::new(&h5_dir).is_dir() {
        fail(1, format!("--h5-dir '{h5_dir}' is not a directory"));
    }
    let (micro_xs, loaded_nuclides) =
        build_collapsed_pwr_library(&chain, Path::new(&h5_dir), &temp_label);
    if loaded_nuclides == 0 {
        fail(
            1,
            format!("No chain nuclide has data at '{temp_label}' in '{h5_dir}' (temperatures are written like 900K)"),
        );
    }

    // Representative PWR high-power / peak-rated UO2 fuel pellet (~100 W/gU -> ~950 W/cm^3
    // -> total flux ~5.5e14 n/cm^2-s, thermal flux ~6.6e13 n/cm^2-s, classic ~9-10 hr Xe-135 peak).
    let power_w = 950.0;
    let day = 86400.0;

    // --- Scenario A & B: 30-day PWR irradiation -> shutdown Xe-135 peak & Sm-149 buildup ---
    let sim = DepletionSimulator::new(
        &chain,
        &micro_xs,
        TimeIntegrator::CeCm,
        CramOrder::Cram48,
        1,
    );
    let irradiate = |steps: &[DepletionStep]| {
        sim.run(&n_fresh, steps)
            .unwrap_or_else(|e| fail(1, format!("Irradiation failed: {e}")))
    };
    let irr_30d = vec![
        DepletionStep {
            dt: 10.0 * day,
            mode: NormalizationMode::ConstantPower { power_w },
        };
        3
    ];
    let snaps_30d = irradiate(&irr_30d);
    let shutdown = &snaps_30d[irr_30d.len()];
    let n_eq = &shutdown.atoms;

    let lam_i = chain.nuclides[i135_idx].decay_constant();
    let lam_xe = chain.nuclides[xe135_idx].decay_constant();
    let lam_pm = chain.nuclides[pm149_idx].decay_constant();

    // Wait 1 hour or start directly at shutdown? Check if Te135 / Xe135_m1 exist; start at t=0
    // and compare CRAM-48 on full 228-nuclide decay chain vs 2-stage Bateman.
    let decay_mat = chain.decay_matrix();
    let cram = CramSolver::cram48();

    // Xe-135: 0 to 48 hours in 600s (10 min) increments
    let dt_xe = 600.0;
    let prep_xe = solved(cram.prepare(&decay_mat, dt_xe));
    let mut y_xe = n_eq.clone();
    let i0 = n_eq[i135_idx];
    let xe0 = n_eq[xe135_idx];
    let mut peak_xe = xe0;
    let mut peak_t_s = 0.0_f64;
    let mut xe_bateman_max_rel = 0.0_f64;

    // Also include short-lived Xe135_m1 (t1/2 = 15.3 min) if present in chain: compare strictly
    // against 2-stage Bateman from t=0 and also note exact match once Xe135_m1 decays.
    let xe_m1_0 = chain
        .nuclide_index("Xe135_m1")
        .map(|k| n_eq[k])
        .unwrap_or(0.0);
    let i_eff_0 = i0;
    let xe_eff_0 = xe0 + xe_m1_0;

    for step in 1..=(48 * 6) {
        y_xe = solved(prep_xe.apply(&y_xe, 1));
        let t_s = (step as f64) * dt_xe;
        let xe_val = y_xe[xe135_idx];
        if xe_val > peak_xe {
            peak_xe = xe_val;
            peak_t_s = t_s;
        }
        // Compare after 2 hours (once 15-min Xe135_m1 has completely decayed into Xe135)
        if t_s >= 7200.0 {
            let (_, xe_ana) = xe135_shutdown_analytical(i_eff_0, xe_eff_0, lam_i, lam_xe, t_s);
            let rel = (xe_val - xe_ana).abs() / xe_ana.max(1e-300);
            if rel > xe_bateman_max_rel {
                xe_bateman_max_rel = rel;
            }
        }
    }
    let ana_peak_s = xe135_peak_time_s(i_eff_0, xe_eff_0, lam_i, lam_xe).unwrap_or(0.0);

    // Sm-149: 0 to 500 hours in 1-hour increments
    let dt_sm = 3600.0;
    let prep_sm = solved(cram.prepare(&decay_mat, dt_sm));
    let mut y_sm = n_eq.clone();
    let pm0 = n_eq[pm149_idx];
    let sm0 = n_eq[sm149_idx];
    // Include short-lived Nd149 (1.73 h) if present when comparing long-term Sm149 buildup
    let nd149_0 = chain.nuclide_index("Nd149").map(|k| n_eq[k]).unwrap_or(0.0);
    let pm_eff_0 = pm0 + nd149_0;
    let mut sm_bateman_max_rel = 0.0_f64;
    for step in 1..=500 {
        y_sm = solved(prep_sm.apply(&y_sm, 1));
        let t_s = (step as f64) * dt_sm;
        if t_s >= 20.0 * 3600.0 {
            let (_, sm_ana) = sm149_shutdown_analytical(pm_eff_0, sm0, lam_pm, t_s);
            let rel = (y_sm[sm149_idx] - sm_ana).abs() / sm_ana.max(1e-300);
            if rel > sm_bateman_max_rel {
                sm_bateman_max_rel = rel;
            }
        }
    }
    let sm_500h = y_sm[sm149_idx];
    let sm_inf_ana = sm0 + pm_eff_0;

    // --- Scenario C: 365-day irradiation -> Way-Wigner vs 228-nuclide decay heat (1s .. 1e8s) ---
    let t_irr_s = 365.0 * day;
    let irr_365d = vec![
        DepletionStep {
            dt: t_irr_s / 12.0,
            mode: NormalizationMode::ConstantPower { power_w },
        };
        12
    ];
    let snaps_365d = irradiate(&irr_365d);
    let n_eol = &snaps_365d[irr_365d.len()].atoms;

    let cool_times = [1.0, 10.0, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
    let mut curve_json = String::new();
    for (ci, &t_cool) in cool_times.iter().enumerate() {
        let n_cool = solved(cram.solve(&decay_mat, n_eol, t_cool, 1));
        let m = compute_metrics(&chain, &n_cool);
        let dh_ratio_cram = m.total_decay_heat_w / power_w;
        let dh_ratio_ww = way_wigner_decay_heat_ratio(t_cool, t_irr_s);
        let cram_over_ww = dh_ratio_cram / dh_ratio_ww;
        let fp_frac = m.fp_decay_heat_w / m.total_decay_heat_w.max(1e-300);
        let act_frac = m.actinide_decay_heat_w / m.total_decay_heat_w.max(1e-300);
        let top3 = m.top_decay_heat(&chain, 3);
        let top3_str: Vec<String> = top3
            .iter()
            .map(|(name, w)| {
                format!(
                    "[\"{}\", {}]",
                    json_escape(name),
                    json_f64(100.0 * w / m.total_decay_heat_w.max(1e-300))
                )
            })
            .collect();
        let comma = if ci + 1 < cool_times.len() { "," } else { "" };
        curve_json.push_str(&format!(
            "    {{\"t_s\": {}, \"dh_w\": {}, \"dh_ratio_cram\": {}, \"dh_ratio_ww\": {}, \"cram_over_ww\": {}, \"fp_frac\": {}, \"act_frac\": {}, \"top3\": [{}]}}{comma}\n",
            json_f64(t_cool),
            json_f64(m.total_decay_heat_w),
            json_f64(dh_ratio_cram),
            json_f64(dh_ratio_ww),
            json_f64(cram_over_ww),
            json_f64(fp_frac),
            json_f64(act_frac),
            top3_str.join(", ")
        ));
    }

    println!(
        "{{\n  \"loaded_endf_nuclides\": {loaded_nuclides},\n  \"temp\": \"{}\",\n  \"power_w\": {},\n  \"eq_flux_n_cm2_s\": {},\n  \"xe135\": {{\n    \"peak_time_hr\": {},\n    \"analytical_peak_time_hr\": {},\n    \"peak_to_eq_ratio\": {},\n    \"bateman_max_rel_err\": {}\n  }},\n  \"sm149\": {{\n    \"sm0\": {},\n    \"sm_500h\": {},\n    \"sm_inf_analytical\": {},\n    \"buildup_ratio\": {},\n    \"bateman_max_rel_err\": {}\n  }},\n  \"decay_heat_curve\": [\n{curve_json}  ]\n}}",
        json_escape(&temp_label),
        json_f64(power_w),
        json_f64(shutdown.flux_n_cm2_s),
        json_f64(peak_t_s / 3600.0),
        json_f64(ana_peak_s / 3600.0),
        json_f64(peak_xe / xe0.max(1e-300)),
        json_f64(xe_bateman_max_rel),
        json_f64(sm0),
        json_f64(sm_500h),
        json_f64(sm_inf_ana),
        json_f64(sm_500h / sm0.max(1e-300)),
        json_f64(sm_bateman_max_rel)
    );
}

// ---------------------------------------------------------------------------
// verify
// ---------------------------------------------------------------------------

/// Collects check results and prints one line per check.
#[derive(Default)]
struct Report {
    passed: usize,
    failed: usize,
}

impl Report {
    fn section(&self, title: &str) {
        println!("\n{title}");
    }

    fn check(&mut self, ok: bool, name: &str, detail: &str) {
        let tag = if ok { "PASS" } else { "FAIL" };
        println!("  [{tag}] {name}: {detail}");
        if ok {
            self.passed += 1;
        } else {
            self.failed += 1;
        }
    }

    /// Passes if `err < limit`; NaN fails.
    fn below(&mut self, name: &str, err: f64, limit: f64) {
        self.check(err < limit, name, &format!("{err:.2e} (limit {limit:.0e})"));
    }
}

fn rel_err(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

/// Largest relative difference; NaN if any element is NaN or the lengths differ.
fn max_rel_err(got: &[f64], want: &[f64]) -> f64 {
    if got.len() != want.len() || got.is_empty() {
        return f64::NAN;
    }
    got.iter().zip(want).fold(0.0, |worst, (&g, &w)| {
        let err = rel_err(g, w);
        if err.is_nan() || err > worst {
            err
        } else {
            worst
        }
    })
}

fn log_grid(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let step = (hi / lo).ln() / (n - 1) as f64;
    (0..n).map(|i| lo * (step * i as f64).exp()).collect()
}

const ORDERS: [CramOrder; 2] = [CramOrder::Cram16, CramOrder::Cram48];

fn cmd_verify(args: &[String]) {
    validate_flags(args, &["--chain", "--h5-dir"], &[]);
    let chain_path = get_arg(args, "--chain");
    let h5_dir = get_arg(args, "--h5-dir");

    println!("burnup verify {}", env!("CARGO_PKG_VERSION"));
    let mut report = Report::default();
    verify_bateman(&mut report);
    verify_conservation(&mut report);
    verify_sigma1(&mut report);
    verify_collapse(&mut report);
    verify_integrators(&mut report);
    verify_poisons(&mut report);
    if let Some(path) = &chain_path {
        verify_casl_chain(&mut report, path);
    }
    if let Some(dir) = &h5_dir {
        verify_njoy(&mut report, Path::new(dir));
    }

    let total = report.passed + report.failed;
    if report.failed > 0 {
        println!("\nFAIL: {} of {total} checks failed", report.failed);
        process::exit(1);
    }
    println!("\nPASS: all {total} checks passed");
}

fn verify_bateman(report: &mut Report) {
    report.section("1. Bateman chain I-135 -> Xe-135 -> Cs-135");
    let ln2 = std::f64::consts::LN_2;
    let l1 = ln2 / (6.57 * HOUR);
    let l2 = ln2 / (9.14 * HOUR);
    let l3 = ln2 / (2.3e6 * 365.25 * DAY);
    let a = CscMatrix::from_triplets(
        3,
        3,
        &[
            (0, 0, -l1),
            (1, 0, l1),
            (1, 1, -l2),
            (2, 1, l2),
            (2, 2, -l3),
        ],
    );
    let n1 = 1.0e20;
    for order in ORDERS {
        let mut worst = 0.0_f64;
        for t in [6.0 * HOUR, 12.0 * HOUR, 24.0 * HOUR] {
            let (e1, e2, e3) = ((-l1 * t).exp(), (-l2 * t).exp(), (-l3 * t).exp());
            let exact = [
                n1 * e1,
                n1 * l1 * (e1 - e2) / (l2 - l1),
                n1 * l1
                    * l2
                    * (e1 / ((l2 - l1) * (l3 - l1))
                        + e2 / ((l1 - l2) * (l3 - l2))
                        + e3 / ((l1 - l3) * (l2 - l3))),
            ];
            let err = CramSolver::new(order)
                .solve(&a, &[n1, 0.0, 0.0], t, 1)
                .map_or(f64::NAN, |n| max_rel_err(&n, &exact));
            // f64::max would drop a NaN.
            worst = if err.is_nan() { err } else { worst.max(err) };
        }
        let name = format!("CRAM-{} vs analytical, 6-24 h", order_number(order));
        report.below(&name, worst, 1e-13);
    }
}

fn verify_conservation(report: &mut Report) {
    report.section("2. Atom conservation, closed 228-nuclide decay and capture system");
    let a = synthetic_matrix(false);
    let n0 = synthetic_inventory();
    let before: f64 = n0.iter().sum();
    for order in ORDERS {
        let err = CramSolver::new(order)
            .solve(&a, &n0, 30.0 * DAY, 1)
            .map_or(f64::NAN, |n| rel_err(n.iter().sum(), before));
        let name = format!("CRAM-{} total atoms, 30 d", order_number(order));
        report.below(&name, err, 1e-14);
    }
}

fn verify_sigma1(report: &mut Report) {
    report.section("3. SIGMA1 Doppler broadening");
    const AWR: f64 = 236.0058;
    let kt = 0.0253;

    let e_out = log_grid(1e-5, 2e4, 400);
    let exact: Vec<f64> = e_out
        .iter()
        .map(|e| {
            let y2 = AWR * e / kt;
            let y = y2.sqrt();
            let edge = (-y2).exp() / (std::f64::consts::PI.sqrt() * y);
            10.0 * ((1.0 + 0.5 / y2) * erf_f64(y) + edge)
        })
        .collect();
    let e_in = log_grid(1e-5, 3e4, 3_000);
    let xs = vec![10.0; e_in.len()];
    let got = broaden_onto_grid(&e_in, &xs, AWR, kt, &e_out, Sigma1Config::default());
    report.below(
        "constant cross section vs exact formula",
        max_rel_err(&got, &exact),
        1e-12,
    );

    // The table is linear between points, so it must resolve 1/v to the limit.
    let one_over_v = |e: &f64| 3.0 / e.sqrt();
    let e_in = log_grid(0.5, 2.0, 1_500_000);
    let xs: Vec<f64> = e_in.iter().map(one_over_v).collect();
    let e_out = log_grid(1e-4, 1.2, 60);
    let exact: Vec<f64> = e_out.iter().map(one_over_v).collect();
    let config = Sigma1Config {
        low_energy_extrapolation: LowEnergyExtrapolation::OneOverV,
        ..Sigma1Config::default()
    };
    let got = broaden_onto_grid(&e_in, &xs, AWR, kt, &e_out, config);
    report.below("1/v invariance", max_rel_err(&got, &exact), 1e-12);

    // Breit-Wigner line like the 6.67 eV resonance of U-238, on a grid that is
    // fine at the peak.
    let e: Vec<f64> = (0..2_001)
        .map(|i| 6.674 + 4.0 * (12.0 * (f64::from(i) / 1000.0 - 1.0)).sinh() / 12f64.sinh())
        .collect();
    let xs: Vec<f64> = e
        .iter()
        .map(|e| 20_000.0 / (1.0 + ((e - 6.674) / 0.01225).powi(2)))
        .collect();
    let (kt_250, kt_1200) = (0.021543, 0.10341);
    let probe: Vec<f64> = (0..200).map(|i| 6.0 + 0.007 * f64::from(i)).collect();
    let config = Sigma1Config::default();
    let direct = broaden_onto_grid(&e, &xs, AWR, kt_1200, &probe, config);
    let bootstrap = |n: u32| {
        let grid: Vec<f64> = (0..=n)
            .map(|i| 3.0 + 8.0 * f64::from(i) / f64::from(n))
            .collect();
        let warm = broaden_onto_grid(&e, &xs, AWR, kt_250, &grid, config);
        broaden_onto_grid(&grid, &warm, AWR, kt_1200 - kt_250, &probe, config)
    };
    // Tabulating the 250 K curve adds an interpolation error proportional to the
    // square of the spacing. It is not part of the identity, so extrapolate it away.
    let (coarse, fine) = (bootstrap(16_000), bootstrap(32_000));
    let two_steps: Vec<f64> = coarse
        .iter()
        .zip(&fine)
        .map(|(c, f)| f + (f - c) / 3.0)
        .collect();
    report.below(
        "0K->250K->1200K equals 0K->1200K",
        max_rel_err(&two_steps, &direct),
        1e-10,
    );
}

fn verify_collapse(report: &mut Report) {
    report.section("4. Spectrum collapse, PWR spectrum, 8 groups vs 1 group");
    let grid = PwrSpectrum::default_log_grid(1e-5, 2e7, 100);
    let spectrum = PwrSpectrum::typical_pwr(600.0).to_tabulated(&grid);
    // 1/v plus a resonance, on a grid that does not match the spectrum grid.
    let e_xs = log_grid(1e-5, 2e7, 3_001);
    let xs: Vec<f64> = e_xs
        .iter()
        .map(|e| 2.0 / e.sqrt() + 500.0 / (1.0 + ((e - 6.674) / 0.5).powi(2)))
        .collect();
    let bounds = [1e-5, 0.058, 0.14, 0.28, 0.625, 4.0, 5.53e3, 8.21e5, 2e7];
    let (sigma, flux) = collapse_multigroup(&e_xs, &xs, 0, &bounds, &spectrum);
    report.below(
        "group fluxes sum to the total flux",
        rel_err(flux.iter().sum(), spectrum.total_flux()),
        1e-14,
    );
    let group_rate: f64 = sigma.iter().zip(&flux).map(|(s, f)| s * f).sum();
    let one_group = collapse_one_group(&e_xs, &xs, 0, &spectrum) * spectrum.total_flux();
    report.below(
        "group reaction rates sum to the total rate",
        rel_err(group_rate, one_group),
        1e-14,
    );
}

/// Fissile nuclide, burnable absorber and slow fission-product chain. The
/// half-lives are stretched so that all time scales are comparable.
const INTEGRATOR_CHAIN: &str = r#"<depletion_chain>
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
  <nuclide name="Xe135" half_life="6.0e6" decay_modes="1">
    <decay type="beta-" target="Cs135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Cs135"/>
</depletion_chain>"#;

fn verify_integrators(report: &mut Report) {
    report.section("5. Constant-power integrators vs analytical burnout, 50% burnup");
    let chain = match DepletionChain::from_xml_str(INTEGRATOR_CHAIN) {
        Ok(chain) => chain,
        Err(e) => return report.check(false, "chain", &e.to_string()),
    };
    let (sigma_f, sigma_gd) = (500.0, 1500.0);
    let mut lib = MicroXsLibrary::new();
    lib.set("U235", "fission", sigma_f);
    lib.set("Gd157", "(n,gamma)", sigma_gd);
    let n0 = [1.0e24, 1.0e22, 0.0, 0.0, 0.0, 0.0];
    let (t_end, burned) = (1.0e7, 0.5);
    let power_w = burned * n0[0] * 2.0e8 * JOULE_PER_EV / t_end;
    // The fissile inventory falls linearly at constant power, and the absorber
    // follows it as a power law.
    let exact = [
        n0[0] * (1.0 - burned),
        n0[1] * f64::powf(1.0 - burned, sigma_gd / sigma_f),
    ];
    let error = |integrator, n_steps: usize| {
        let step = DepletionStep {
            dt: t_end / n_steps as f64,
            mode: NormalizationMode::ConstantPower { power_w },
        };
        DepletionSimulator::new(&chain, &lib, integrator, CramOrder::Cram48, 1)
            .run(&n0, &vec![step; n_steps])
            .map_or(f64::NAN, |snaps| {
                max_rel_err(&snaps[n_steps].atoms[..2], &exact)
            })
    };

    let mut at_32 = Vec::new();
    for (name, integrator, order) in [
        ("Predictor", TimeIntegrator::Predictor, 1.0),
        ("CE-CM", TimeIntegrator::CeCm, 2.0),
        ("CF4", TimeIntegrator::Cf4, 4.0),
    ] {
        let (e16, e32) = (error(integrator, 16), error(integrator, 32));
        let observed = (e16 / e32).log2();
        report.check(
            (observed - order).abs() < 0.25,
            &format!("{name} is O(h^{order})"),
            &format!("errors {e16:.2e} -> {e32:.2e}, observed order {observed:.2}"),
        );
        at_32.push(e32);
    }
    report.check(
        at_32[0] > at_32[1] && at_32[1] > at_32[2],
        "error hierarchy at 32 steps",
        "Predictor > CE-CM > CF4",
    );
}

fn verify_poisons(report: &mut Report) {
    report.section("6. Xe-135 and Sm-149 after shutdown from equilibrium, 3e14 n/cm2-s");
    let ln2 = std::f64::consts::LN_2;
    let flux = 3.0e14;
    let (l_i, l_xe, l_pm) = (
        ln2 / (6.57 * HOUR),
        ln2 / (9.14 * HOUR),
        ln2 / (53.08 * HOUR),
    );
    // Equilibrium inventories per unit fission rate.
    let (y_i, y_xe, y_pm) = (0.0639, 0.00237, 0.0108);
    let (sigma_xe, sigma_sm) = (2.65e-18, 4.0e-20);
    let (i0, xe0) = (y_i / l_i, (y_i + y_xe) / (l_xe + sigma_xe * flux));
    let (pm0, sm0) = (y_pm / l_pm, y_pm / (sigma_sm * flux));

    // I-135, Xe-135, Cs-135 (stable here), Pm-149, Sm-149
    let a = CscMatrix::from_triplets(
        5,
        5,
        &[
            (0, 0, -l_i),
            (1, 0, l_i),
            (1, 1, -l_xe),
            (2, 1, l_xe),
            (3, 3, -l_pm),
            (4, 3, l_pm),
        ],
    );
    let dt = 60.0;
    let prepared = match CramSolver::cram48().prepare(&a, dt) {
        Ok(prepared) => prepared,
        Err(e) => return report.check(false, "CRAM-48", &e.to_string()),
    };
    let mut n = vec![i0, xe0, 0.0, pm0, sm0];
    let (mut peak, mut t_peak) = (xe0, 0.0);
    let (mut xe_err, mut sm_err) = (0.0_f64, 0.0_f64);
    for step in 1..=(500 * 60) {
        n = match prepared.apply(&n, 1) {
            Ok(next) if next.iter().all(|x| x.is_finite()) => next,
            _ => return report.check(false, "CRAM-48", "solve failed"),
        };
        let t = f64::from(step) * dt;
        if n[1] > peak {
            (peak, t_peak) = (n[1], t);
        }
        // Xe-135 has decayed to nothing by the end; compare the first 48 h.
        if t <= 48.0 * HOUR {
            let (_, xe) = xe135_shutdown_analytical(i0, xe0, l_i, l_xe, t);
            xe_err = xe_err.max(rel_err(n[1], xe));
        }
        let (_, sm) = sm149_shutdown_analytical(pm0, sm0, l_pm, t);
        sm_err = sm_err.max(rel_err(n[4], sm));
    }
    let t_exact = xe135_peak_time_s(i0, xe0, l_i, l_xe).unwrap_or(f64::NAN);
    report.check(
        (t_peak - t_exact).abs() <= dt && (9.0..11.0).contains(&(t_exact / HOUR)),
        "Xe-135 peak time",
        &format!(
            "CRAM {:.2} h, analytical {:.2} h, peak/equilibrium {:.2}",
            t_peak / HOUR,
            t_exact / HOUR,
            peak / xe0
        ),
    );
    report.below("Xe-135 vs analytical, 0-48 h", xe_err, 1e-11);
    report.below("Sm-149 vs analytical, 0-500 h", sm_err, 1e-11);
    report.check(
        n[4] > sm0 && rel_err(n[4] + n[3], sm0 + pm0) < 1e-11,
        "Sm-149 buildup",
        &format!(
            "{:.4}x after 500 h, limit 1 + Pm0/Sm0 = {:.4}x",
            n[4] / sm0,
            1.0 + pm0 / sm0
        ),
    );
}

fn verify_casl_chain(report: &mut Report, path: &str) {
    report.section("7. CASL PWR depletion chain");
    match DepletionChain::from_xml_file(path) {
        Ok(chain) => {
            let n = chain.len();
            report.check(n == 228, "nuclides", &format!("{n} (expected 228)"));
            let nnz = chain.decay_matrix().nnz();
            report.check(
                nnz == 278,
                "decay matrix nnz",
                &format!("{nnz} (expected 278)"),
            );
        }
        Err(e) => report.check(false, "parse", &e.to_string()),
    }
}

fn verify_njoy(report: &mut Report, dir: &Path) {
    report.section("8. HDF5 reader and SIGMA1 vs NJOY BROADR, U-238 elastic 0K->600K");
    match compare_broadening(dir.join("U238.h5"), 2, "0K", "600K", 1.0, 100.0) {
        Ok(r) => {
            report.check(
                (r.peak_energy_ev - 36.69).abs() < 0.05,
                "peak energy",
                &format!("{:.3} eV (expected 36.69)", r.peak_energy_ev),
            );
            report.below("peak cross section", r.peak_rel_err, 1e-4);
        }
        Err((_, e)) => report.check(false, "U238.h5", &e),
    }
}

fn main() {
    let args: Vec<String> = env::args_os()
        .map(|arg| {
            arg.into_string()
                .unwrap_or_else(|arg| fail(2, format!("Argument is not valid Unicode: {arg:?}")))
        })
        .collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "matrix-dump" => cmd_matrix_dump(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "decay" => cmd_decay(&args[2..]),
        "verify" => cmd_verify(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        "broaden" => cmd_broaden(&args[2..]),
        "deplete" => cmd_deplete(&args[2..]),
        "scenarios" => cmd_scenarios(&args[2..]),
        "help" | "--help" | "-h" => println!("{USAGE}"),
        "--version" | "-V" => println!("burnup {}", env!("CARGO_PKG_VERSION")),
        other => {
            eprintln!("Unknown command: {other}\n");
            usage();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain() -> DepletionChain {
        DepletionChain::from_xml_str(INTEGRATOR_CHAIN).unwrap()
    }

    #[test]
    fn flags_are_checked() {
        let check = |line: &str| {
            let args: Vec<String> = line.split_whitespace().map(str::to_string).collect();
            check_flags(&args, &["--rates", "--dt"], &["--full-grid"])
        };
        // Whether a value makes sense is checked when it is parsed.
        for line in ["", "--dt -1", "--full-grid --dt 1 --rates r.tsv"] {
            assert_eq!(check(line), Ok(()), "{line}");
        }
        for (line, problem) in [
            ("--rate r.tsv", "Unknown flag: --rate "),
            ("--dt=1", "Unknown flag: --dt=1 "),
            ("r.tsv", "Unexpected argument: r.tsv "),
            ("--full-grid 1", "Unexpected argument: 1 "),
            ("--rates", "Missing value for flag: --rates"),
            ("--rates --dt 1", "Missing value for flag: --rates"),
            ("--dt 1 --dt 2", "Flag given more than once: --dt"),
        ] {
            assert!(check(line).unwrap_err().starts_with(problem), "{line}");
        }
        let empty = ["--rates".to_string(), String::new()];
        assert!(check_flags(&empty, &["--rates"], &[]).is_err());
    }

    #[test]
    fn steps_are_checked() {
        let steps = parse_steps("86400:150, 3600:0,").unwrap();
        let got: Vec<_> = steps.iter().map(|s| (s.dt, s.mode)).collect();
        let power = |power_w| NormalizationMode::ConstantPower { power_w };
        assert_eq!(got, [(86400.0, power(150.0)), (3600.0, power(0.0))]);
        for bad in [
            "1", "x:1", "1:x", ":", "1:2:3", "nan:1", "1:nan", "inf:1", "1:inf", "1e999:1", "-1:1",
            "1:-1",
        ] {
            assert!(parse_steps(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn inventories_are_checked() {
        let text = "# fuel\nU235 1e20\n\n  Xe135\t-2.5 ignored\nU235 2e20\n";
        let n0 = parse_inventory(&chain(), text).unwrap();
        assert_eq!(n0, [3e20, 0.0, 0.0, 0.0, -2.5, 0.0]);
        for bad in [
            "U235",
            "U235 many",
            "U235 NaN",
            "U235 -inf",
            "U235 1e308\nU235 1e308",
            "U236 1",
        ] {
            assert!(parse_inventory(&chain(), bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn reaction_tables_are_checked() {
        let rows = parse_reactions("# barns\nU235 fission 45.0\n\nU238 (n,gamma) 0\n").unwrap();
        assert_eq!(
            rows,
            [(2, "U235", "fission", 45.0), (4, "U238", "(n,gamma)", 0.0)]
        );
        for value in ["", "x", "nan", "inf", "-1"] {
            let error = parse_reactions(&format!("\nU235 fission {value}")).unwrap_err();
            assert!(error.starts_with("line 2: "), "{error}");
        }
    }

    #[test]
    fn json_is_valid_for_any_value() {
        assert_eq!(
            json_escape("\"\\\n\r\t\0\u{8}\u{1f} µ\u{7f}"),
            "\\\"\\\\\\n\\r\\t\\u0000\\u0008\\u001f µ\u{7f}"
        );
        assert_eq!(json_f64(-1.5), "-1.50000000000000000e0");
        for v in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(json_f64(v), "null");
        }
    }
}
