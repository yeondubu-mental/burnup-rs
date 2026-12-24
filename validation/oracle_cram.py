#!/usr/bin/env python3
"""Cross-validation oracle comparing burnup-rs (burnup-cram) against OpenMC 0.16.0."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import openmc.data
import openmc.deplete as dep
from openmc.deplete.cram import CRAM16, CRAM48

CHAIN_PATH = Path.home() / "openmc" / "data" / "chain_casl_pwr.xml"
REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "target" / "release" / "burnup"

JOULE_PER_EV = openmc.data.JOULE_PER_EV  # 1.602176634e-19

KEY_NUCLIDES = [
    "U235", "U238", "U236",
    "Np237", "Np239",
    "Pu238", "Pu239", "Pu240", "Pu241", "Pu242",
    "Am241", "Am242", "Am242_m1", "Cm242", "Cm244",
    "I135", "Xe135", "Cs135",
    "Pm149", "Sm149",
    "Cs137", "Sr90", "Zr95", "Mo99", "Ba140", "La140",
]


def build_pwr_one_group_rates(chain: dep.Chain) -> tuple[dep.ReactionRates, list[tuple[str, str, float]]]:
    """Construct representative PWR 1-group microscopic reaction rates [1/s] (flux ~ 3e14 n/cm^2/s)."""
    flux = 3.0e14  # n / (cm^2 s)
    barn_to_cm2 = 1.0e-24

    # Representative 1-group spectrum-averaged cross sections [barns]
    xs_barns: dict[str, dict[str, float]] = {
        "U235": {"fission": 45.0, "(n,gamma)": 10.5, "(n,2n)": 0.004},
        "U236": {"fission": 0.35, "(n,gamma)": 6.2},
        "U238": {"fission": 0.10, "(n,gamma)": 0.92, "(n,2n)": 0.005},
        "Np237": {"fission": 0.55, "(n,gamma)": 35.0},
        "Np239": {"(n,gamma)": 15.0},
        "Pu238": {"fission": 2.4, "(n,gamma)": 32.0},
        "Pu239": {"fission": 108.0, "(n,gamma)": 58.0, "(n,2n)": 0.002},
        "Pu240": {"fission": 0.65, "(n,gamma)": 145.0},
        "Pu241": {"fission": 118.0, "(n,gamma)": 41.0},
        "Pu242": {"fission": 0.45, "(n,gamma)": 28.0},
        "Am241": {"fission": 1.1, "(n,gamma)": 110.0},
        "Am242": {"fission": 250.0, "(n,gamma)": 400.0},
        "Am242_m1": {"fission": 520.0, "(n,gamma)": 120.0},
        "Am243": {"fission": 0.42, "(n,gamma)": 48.0},
        "Cm242": {"fission": 1.2, "(n,gamma)": 5.0},
        "Cm244": {"fission": 1.0, "(n,gamma)": 15.0},
        "Xe134": {"(n,gamma)": 0.26},
        "Xe135": {"(n,gamma)": 2.4e5},
        "I135": {"(n,gamma)": 0.02},
        "Pm147": {"(n,gamma)": 95.0},
        "Pm148": {"(n,gamma)": 1200.0},
        "Pm148_m1": {"(n,gamma)": 4500.0},
        "Pm149": {"(n,gamma)": 800.0},
        "Sm149": {"(n,gamma)": 6.2e3},
        "Sm150": {"(n,gamma)": 18.0},
        "Sm151": {"(n,gamma)": 850.0},
        "Rh105": {"(n,gamma)": 1800.0},
        "Ag109": {"(n,gamma)": 25.0},
        "Cs133": {"(n,gamma)": 12.0},
        "Cs135": {"(n,gamma)": 3.2},
        "Cs137": {"(n,gamma)": 0.11},
        "Sr90": {"(n,gamma)": 0.08},
    }

    nuclides = list(chain.nuclide_dict.keys())
    reactions = list(chain.reactions)
    rates = dep.ReactionRates(["1"], nuclides, reactions)
    triples: list[tuple[str, str, float]] = []
    for nuc, rx_map in xs_barns.items():
        if nuc not in chain.nuclide_dict:
            continue
        for rx, sigma_b in rx_map.items():
            if rx in rates.index_rx:
                r = sigma_b * barn_to_cm2 * flux
                rates.set("1", nuc, rx, r)
                triples.append((nuc, rx, r))
    return rates, triples


def compute_chain_metrics(chain: dep.Chain, n_vec: np.ndarray) -> tuple[float, float, float]:
    total_atoms = float(np.sum(n_vec))
    total_act = 0.0
    total_dh = 0.0
    for i, nuc in enumerate(chain.nuclides):
        if nuc.half_life is not None and nuc.half_life > 0.0:
            lam = math.log(2.0) / nuc.half_life
            act = lam * n_vec[i]
            total_act += act
            total_dh += act * nuc.decay_energy * JOULE_PER_EV
    return total_atoms, total_act, total_dh


def verify_matrix(chain: dep.Chain, openmc_mat, rates_tsv: Path | None, label: str) -> None:
    cmd = [str(CLI_BIN), "matrix-dump", "--chain", str(CHAIN_PATH)]
    if rates_tsv is not None:
        cmd += ["--rates", str(rates_tsv)]
    out = subprocess.check_output(cmd, text=True)

    rust_entries: dict[tuple[int, int], float] = {}
    for line in out.splitlines():
        if not line or line.startswith("#"):
            continue
        r_s, c_s, v_s = line.split("\t")
        rust_entries[(int(r_s), int(c_s))] = float(v_s)

    coo = openmc_mat.tocoo()
    omc_entries: dict[tuple[int, int], float] = {}
    for r, c, v in zip(coo.row, coo.col, coo.data):
        if v != 0.0:
            omc_entries[(int(r), int(c))] = omc_entries.get((int(r), int(c)), 0.0) + float(v)
    omc_entries = {k: v for k, v in omc_entries.items() if v != 0.0}

    all_keys = set(rust_entries.keys()) | set(omc_entries.keys())
    max_rel = 0.0
    max_abs = 0.0
    missing_in_rust = len(set(omc_entries.keys()) - set(rust_entries.keys()))
    extra_in_rust = len(set(rust_entries.keys()) - set(omc_entries.keys()))

    for k in all_keys:
        vr = rust_entries.get(k, 0.0)
        vo = omc_entries.get(k, 0.0)
        diff = abs(vr - vo)
        max_abs = max(max_abs, diff)
        denom = max(abs(vo), abs(vr), 1e-300)
        max_rel = max(max_rel, diff / denom)

    print(
        f"[Matrix {label}] openmc_nnz={len(omc_entries)}, rust_nnz={len(rust_entries)}, "
        f"missing={missing_in_rust}, extra={extra_in_rust}, "
        f"max_rel_err={max_rel:.3e}, max_abs_err={max_abs:.3e}"
    )
    assert missing_in_rust == 0 and extra_in_rust == 0, f"Sparsity mismatch in {label}"
    assert max_rel < 1e-14, f"Matrix relative error too large: {max_rel}"


def run_rust_cram(
    order: int,
    dt: float,
    substeps: int,
    init_tsv: Path,
    rates_tsv: Path | None,
) -> dict:
    cmd = [
        str(CLI_BIN),
        "run",
        "--chain", str(CHAIN_PATH),
        "--order", str(order),
        "--dt", f"{dt:.17e}",
        "--substeps", str(substeps),
        "--init", str(init_tsv),
    ]
    if rates_tsv is not None:
        cmd += ["--rates", str(rates_tsv)]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def compare_solution(
    chain: dep.Chain,
    omc_vec: np.ndarray,
    rust_json: dict,
    label: str,
    rel_tol: float = 1e-10,
) -> None:
    rust_map = rust_json["nuclides"]
    rust_vec = np.array([rust_map[nuc.name] for nuc in chain.nuclides], dtype=np.float64)

    omc_atoms, omc_act, omc_dh = compute_chain_metrics(chain, omc_vec)
    rust_atoms = rust_json["total_atoms"]
    rust_act = rust_json["total_activity_bq"]
    rust_dh = rust_json["total_decay_heat_w"]

    rel_atoms = abs(rust_atoms - omc_atoms) / max(abs(omc_atoms), 1e-300)
    rel_act = abs(rust_act - omc_act) / max(abs(omc_act), 1e-300)
    rel_dh = abs(rust_dh - omc_dh) / max(abs(omc_dh), 1e-300)

    # Significant nuclides (> 1e-12 * max(n)) and KEY_NUCLIDES
    max_n = float(np.max(np.abs(omc_vec)))
    sig_thresh = max_n * 1e-12
    worst_key_rel = 0.0
    worst_key_name = ""
    for name in KEY_NUCLIDES:
        if name not in chain.nuclide_dict:
            continue
        idx = chain.nuclide_dict[name]
        vo = float(omc_vec[idx])
        vr = float(rust_vec[idx])
        if abs(vo) > sig_thresh:
            rel = abs(vr - vo) / abs(vo)
            if rel > worst_key_rel:
                worst_key_rel = rel
                worst_key_name = name

    worst_sig_rel = 0.0
    worst_sig_name = ""
    for i, nuc in enumerate(chain.nuclides):
        vo = float(omc_vec[i])
        vr = float(rust_vec[i])
        if abs(vo) > sig_thresh:
            rel = abs(vr - vo) / abs(vo)
            if rel > worst_sig_rel:
                worst_sig_rel = rel
                worst_sig_name = nuc.name

    omc_min = float(np.min(omc_vec))
    rust_min = rust_json["min_concentration"]

    print(
        f"[{label}] "
        f"key_max_rel={worst_key_rel:.3e} ({worst_key_name}), "
        f"all_sig_max_rel={worst_sig_rel:.3e} ({worst_sig_name}), "
        f"dh_rel={rel_dh:.3e}, act_rel={rel_act:.3e}, atoms_rel={rel_atoms:.3e}, "
        f"min_n(rust/omc)={rust_min:.2e}/{omc_min:.2e}"
    )

    assert worst_key_rel < rel_tol, f"Key nuclide error {worst_key_rel} >= {rel_tol} ({worst_key_name})"
    assert rel_dh < rel_tol, f"Decay heat rel error {rel_dh} >= {rel_tol}"
    assert rel_act < rel_tol, f"Activity rel error {rel_act} >= {rel_tol}"


def main() -> None:
    if not CLI_BIN.exists():
        print(f"ERROR: {CLI_BIN} not found. Build with `cargo build --release` first.", file=sys.stderr)
        sys.exit(1)

    chain = dep.Chain.from_xml(str(CHAIN_PATH))
    rates_obj, rate_triples = build_pwr_one_group_rates(chain)

    D = chain.decay_matrix
    A_full = chain.form_matrix(rates_obj[0])

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rates_tsv = tmp / "rates.tsv"
        with rates_tsv.open("w") as f:
            for nuc, rx, r in rate_triples:
                f.write(f"{nuc}\t{rx}\t{r:.17e}\n")

        print("=== 1. Transmutation Matrix Element-by-Element Check ===")
        verify_matrix(chain, D, None, "decay")
        verify_matrix(chain, A_full, rates_tsv, "full_1g")

        # Initial fresh PWR UO2 fuel (~4.2 wt% enriched U-235, 1 cm^3 equivalent scaled to 1e24 atoms scale)
        n_fresh = np.zeros(len(chain), dtype=np.float64)
        n_fresh[chain.nuclide_dict["U235"]] = 9.5e20
        n_fresh[chain.nuclide_dict["U238"]] = 2.18e22
        n_fresh[chain.nuclide_dict["U234"]] = 7.5e18

        fresh_tsv = tmp / "fresh.tsv"
        with fresh_tsv.open("w") as f:
            for i, nuc in enumerate(chain.nuclides):
                if n_fresh[i] != 0.0:
                    f.write(f"{nuc.name}\t{n_fresh[i]:.17e}\n")

        print("\n=== 2. Fixed 1-Group Irradiation (Burnup) Cross-Validation ===")
        burn_cases = [
            (16, 86400.0, 1, "CRAM16 burn 1d sub=1"),
            (48, 86400.0, 1, "CRAM48 burn 1d sub=1"),
            (16, 30.0 * 86400.0, 1, "CRAM16 burn 30d sub=1"),
            (48, 30.0 * 86400.0, 1, "CRAM48 burn 30d sub=1"),
            (16, 365.0 * 86400.0, 1, "CRAM16 burn 365d sub=1"),
            (48, 365.0 * 86400.0, 1, "CRAM48 burn 365d sub=1"),
            (16, 1000.0 * 86400.0, 10, "CRAM16 burn 1000d sub=10"),
            (48, 1000.0 * 86400.0, 10, "CRAM48 burn 1000d sub=10"),
        ]
        n_spent = None
        for order, dt, sub, label in burn_cases:
            omc_solver = CRAM16 if order == 16 else CRAM48
            omc_n = omc_solver(A_full, n_fresh, dt, substeps=sub)
            rust_res = run_rust_cram(order, dt, sub, fresh_tsv, rates_tsv)
            compare_solution(chain, omc_n, rust_res, label, rel_tol=1e-10)
            if order == 48 and dt == 1000.0 * 86400.0:
                n_spent = omc_n

        assert n_spent is not None
        spent_tsv = tmp / "spent.tsv"
        with spent_tsv.open("w") as f:
            for i, nuc in enumerate(chain.nuclides):
                if n_spent[i] > 0.0:
                    f.write(f"{nuc.name}\t{n_spent[i]:.17e}\n")

        print("\n=== 3. Pure Shutdown Decay Cross-Validation (1 s .. 1e8 s) ===")
        spent_total_0 = float(np.sum(np.maximum(n_spent, 0.0)))
        for dt in [1.0, 100.0, 3600.0, 10.0 * 3600.0, 86400.0, 30.0 * 86400.0, 365.0 * 86400.0, 1.0e8]:
            for order in (16, 48):
                omc_solver = CRAM16 if order == 16 else CRAM48
                omc_n = omc_solver(D, np.maximum(n_spent, 0.0), dt, substeps=1)
                rust_res = run_rust_cram(order, dt, 1, spent_tsv, None)
                compare_solution(chain, omc_n, rust_res, f"CRAM{order} decay t={dt:.0e}s", rel_tol=1e-10)
                if order == 48:
                    # Conservation check (note: spontaneous fission removes small fraction of heavy actinides)
                    atom_drift = abs(rust_res["total_atoms"] - spent_total_0) / spent_total_0
                    if dt in (1.0, 3600.0, 1.0e8):
                        print(
                            f"    [Conservation t={dt:.0e}s] atom_drift={atom_drift:.3e}, "
                            f"DH={rust_res['total_decay_heat_w']:.4e} W "
                            f"(Act={rust_res['actinide_decay_heat_w']:.3e} W, FP={rust_res['fp_decay_heat_w']:.3e} W)"
                        )

        # Closed-chain FP-only decay conservation check (all daughters terminate on stable
        # nuclides present inside chain_casl_pwr.xml -> exact column sum == 0 -> exact atom conservation)
        n_fp = np.zeros(len(chain), dtype=np.float64)
        for name in ("Pm149", "Cs137", "Sr90", "Zr95", "Ba140"):
            if name in chain.nuclide_dict:
                n_fp[chain.nuclide_dict[name]] = 1.0e18
        fp_tsv = tmp / "fp_only.tsv"
        with fp_tsv.open("w") as f:
            for i, nuc in enumerate(chain.nuclides):
                if n_fp[i] > 0.0:
                    f.write(f"{nuc.name}\t{n_fp[i]:.17e}\n")
        fp_total_0 = float(np.sum(n_fp))
        for dt_c in (3600.0, 86400.0, 1.0e8):
            r_fp = run_rust_cram(48, dt_c, 1, fp_tsv, None)
            fp_drift = abs(r_fp["total_atoms"] - fp_total_0) / fp_total_0
            print(
                f"    [Closed-Chain Exact Conservation t={dt_c:.0e}s] "
                f"atom_drift={fp_drift:.3e}, min_n={r_fp['min_concentration']:.2e}, neg_count={r_fp['negative_count']}"
            )
            assert fp_drift < 1e-14, f"Closed-chain conservation drift too large: {fp_drift}"

        print("\n=== 4. OpenMC vs burnup-rs CRAM Speed Benchmark ===")
        iters = 100
        dt_bench = 30.0 * 86400.0
        for order in (16, 48):
            omc_solver = CRAM16 if order == 16 else CRAM48
            # Warmup
            _ = omc_solver(A_full, n_fresh, dt_bench, substeps=1)
            t0 = time.perf_counter()
            for _ in range(iters):
                _ = omc_solver(A_full, n_fresh, dt_bench, substeps=1)
            omc_us = (time.perf_counter() - t0) * 1e6 / iters

            bench_out = subprocess.check_output(
                [
                    str(CLI_BIN), "bench",
                    "--chain", str(CHAIN_PATH),
                    "--order", str(order),
                    "--dt", f"{dt_bench:.17e}",
                    "--substeps", "1",
                    "--iters", str(iters),
                    "--rates", str(rates_tsv),
                ],
                text=True,
            )
            r_bench = json.loads(bench_out)
            speedup = omc_us / r_bench["full_solve_us"]
            reuse_speedup = omc_us / r_bench["reuse_solve_us"]
            print(
                f"[Bench CRAM-{order}, nnz={r_bench['nnz']}] "
                f"OpenMC={omc_us:.1f} us | Rust(full)={r_bench['full_solve_us']:.1f} us ({speedup:.1f}x) | "
                f"Rust(LU-reuse)={r_bench['reuse_solve_us']:.1f} us ({reuse_speedup:.1f}x)"
            )

    print("\nALL ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
