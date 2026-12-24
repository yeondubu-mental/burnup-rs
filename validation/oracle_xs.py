#!/usr/bin/env python3
"""Phase 2 Cross-validation oracle:
1. SIGMA1 Doppler Broadening (burnup-xs) vs NJOY BROADR tables inside ENDF/B-VIII.0 HDF5
2. Constant-power depletion integrators (Predictor / CE-CM / CF4) vs OpenMC 0.16.0 IndependentOperator
3. Physics scenarios: Xe-135 poisoning peak, Sm-149 buildup, Way-Wigner vs 228-nuclide decay heat
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import openmc
import openmc.deplete as dep

CHAIN_PATH = Path.home() / "openmc" / "data" / "chain_casl_pwr.xml"
ENDF_NEUTRON_DIR = Path.home() / "openmc" / "data" / "endfb-viii.0-hdf5" / "neutron"
REPO_ROOT = Path(__file__).resolve().parent.parent
CLI_BIN = REPO_ROOT / "target" / "release" / "burnup"

KEY_NUCLIDES = [
    "U235", "U238", "U236",
    "Np237", "Np239",
    "Pu238", "Pu239", "Pu240", "Pu241", "Pu242",
    "Am241", "Cm242", "Cm244",
    "I135", "Xe135", "Pm149", "Sm149",
    "Cs137", "Sr90",
]


def test_sigma1_vs_njoy() -> None:
    print("=== 1. SIGMA1 Doppler Broadening vs NJOY BROADR (ENDF/B-VIII.0 HDF5) ===")
    cases = [
        # (nuclide, mt, label, from_T, to_T, res_e_lo, res_e_hi)
        ("U238", 2, "(n,elastic)", "0K", "294K", 1.0, 100.0),
        ("U238", 2, "(n,elastic)", "0K", "600K", 1.0, 100.0),
        ("U238", 2, "(n,elastic)", "0K", "900K", 1.0, 100.0),
        ("U238", 2, "(n,elastic)", "0K", "1200K", 1.0, 100.0),
        ("U238", 2, "(n,elastic)", "0K", "2500K", 1.0, 100.0),
        ("U238", 102, "(n,gamma)", "250K", "294K", 1.0, 100.0),
        ("U238", 102, "(n,gamma)", "250K", "600K", 1.0, 100.0),
        ("U238", 102, "(n,gamma)", "250K", "900K", 1.0, 100.0),
        ("U238", 102, "(n,gamma)", "250K", "1200K", 1.0, 100.0),
        ("U238", 102, "(n,gamma)", "250K", "2500K", 1.0, 100.0),
        ("U235", 2, "(n,elastic)", "0K", "600K", 0.5, 50.0),
        ("U235", 18, "(n,fission)", "250K", "1200K", 0.5, 50.0),
        ("U235", 102, "(n,gamma)", "250K", "1200K", 0.5, 50.0),
        ("Pu239", 2, "(n,elastic)", "0K", "900K", 0.1, 50.0),
        ("Pu239", 18, "(n,fission)", "250K", "1200K", 0.1, 50.0),
    ]

    for nuc, mt, rx_label, t_from, t_to, e_lo, e_hi in cases:
        h5_path = ENDF_NEUTRON_DIR / f"{nuc}.h5"
        cmd = [
            str(CLI_BIN), "broaden",
            "--h5", str(h5_path),
            "--mt", str(mt),
            "--from", t_from,
            "--to", t_to,
            "--e-lo", str(e_lo),
            "--e-hi", str(e_hi),
        ]
        res = json.loads(subprocess.check_output(cmd, text=True))
        print(
            f"  [{nuc:5s} MT={mt:3d} {rx_label:11s} {t_from:4s}->{t_to:5s}] "
            f"peak_rel={res['peak_rel_err']:.3e} (@{res['peak_energy_ev']:.3f} eV, "
            f"rust={res['peak_rust']:.2f} vs njoy={res['peak_njoy']:.2f} b), "
            f"int_rel={res['integral_rel_err']:.3e}, "
            f"ri_rel={res['res_integral_rel_err']:.3e}, "
            f"p99_rel={res['p99_rel_err']:.3e}, "
            f"time={res['elapsed_ms']:.1f} ms"
        )
        # Tight quantitative gates against NJOY BROADR
        assert res["integral_rel_err"] < 1e-3, f"Integral error too large: {res['integral_rel_err']}"
        assert res["res_integral_rel_err"] < 1e-3, f"Resonance integral error too large: {res['res_integral_rel_err']}"
        assert res["peak_rel_err"] < 5e-3, f"Peak error too large: {res['peak_rel_err']}"


def test_integrators_vs_openmc() -> None:
    print("\n=== 2. Constant-Power Time Integrators vs OpenMC IndependentOperator ===")
    chain = dep.Chain.from_xml(str(CHAIN_PATH))

    # Representative 1-group microscopic cross sections [barns]
    xs_barns: dict[str, dict[str, float]] = {
        "U234": {"fission": 0.5, "(n,gamma)": 18.0},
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
        "Xe135": {"(n,gamma)": 2.4e5},
        "I135": {"(n,gamma)": 0.02},
        "Pm147": {"(n,gamma)": 95.0},
        "Pm149": {"(n,gamma)": 800.0},
        "Sm149": {"(n,gamma)": 6.2e3},
        "Cs137": {"(n,gamma)": 0.11},
        "Sr90": {"(n,gamma)": 0.08},
    }

    reactions = list(chain.reactions)
    nuclides = list(xs_barns.keys())
    data = np.zeros((len(nuclides), len(reactions), 1), dtype=np.float64)
    for i, nuc in enumerate(nuclides):
        for j, rx in enumerate(reactions):
            data[i, j, 0] = xs_barns[nuc].get(rx, 0.0)
    micro_xs = dep.MicroXS(data, nuclides, reactions)

    # Fresh UO2 pin-cell equivalent material (1 cm^3, ~100 W/cm^3 power density)
    volume_cm3 = 1.0
    # Atom densities in atoms / (b-cm) -> * 1e24 * volume = total atoms
    u235_abc = 9.5e-4
    u238_abc = 2.18e-2
    u234_abc = 7.5e-6

    power_w = 150.0  # W in 1 cm^3 -> high burnup so flux changes significantly across steps!
    dt_day = 86400.0
    timesteps = [30.0 * dt_day] * 10  # 300 days

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        init_tsv = tmp / "init.tsv"
        with init_tsv.open("w") as f:
            f.write(f"U235\t{u235_abc * 1e24 * volume_cm3:.17e}\n")
            f.write(f"U238\t{u238_abc * 1e24 * volume_cm3:.17e}\n")
            f.write(f"U234\t{u234_abc * 1e24 * volume_cm3:.17e}\n")

        xs_tsv = tmp / "micro_xs.tsv"
        with xs_tsv.open("w") as f:
            for nuc, rx_map in xs_barns.items():
                for rx, val in rx_map.items():
                    f.write(f"{nuc}\t{rx}\t{val:.17e}\n")

        step_spec = ",".join(f"{dt:.17e}:{power_w:.17e}" for dt in timesteps)

        for integ_name, omc_cls in [
            ("predictor", dep.PredictorIntegrator),
            ("cecm", dep.CECMIntegrator),
            ("cf4", dep.CF4Integrator),
        ]:
            mat = openmc.Material(name="UO2")
            mat.add_nuclide("U235", u235_abc, "ao")
            mat.add_nuclide("U238", u238_abc, "ao")
            mat.add_nuclide("U234", u234_abc, "ao")
            mat.set_density("sum")
            mat.volume = volume_cm3
            mat.depletable = True

            # OpenMC IndependentOperator writes depletion_results.h5 in CWD
            run_dir = tmp / f"omc_{integ_name}"
            run_dir.mkdir()
            old_cwd = Path.cwd()
            try:
                import os
                os.chdir(run_dir)
                op = dep.IndependentOperator(
                    [mat],
                    [1.0],  # flux gets renormalized by power in fission-q mode
                    [micro_xs],
                    chain_file=str(CHAIN_PATH),
                    normalization_mode="fission-q",
                )
                integrator = omc_cls(op, timesteps, power=power_w, solver="cram48")
                integrator.integrate()
                results = dep.Results(str(run_dir / "depletion_results.h5"))
            finally:
                os.chdir(old_cwd)

            # Extract final step atom numbers from OpenMC
            omc_final_atoms = {}
            for name in KEY_NUCLIDES:
                _, vals = results.get_atoms(mat, name)
                omc_final_atoms[name] = float(vals[-1])

            # Run Rust burnup deplete
            cmd = [
                str(CLI_BIN), "deplete",
                "--chain", str(CHAIN_PATH),
                "--micro-xs", str(xs_tsv),
                "--init", str(init_tsv),
                "--integrator", integ_name,
                "--order", "48",
                "--substeps", "1",
                "--steps", step_spec,
            ]
            rust_out = json.loads(subprocess.check_output(cmd, text=True))
            rust_final = rust_out["snapshots"][-1]["nuclides"]

            worst_rel = 0.0
            worst_name = ""
            for name in KEY_NUCLIDES:
                vo = omc_final_atoms[name]
                vr = rust_final[name]
                if abs(vo) > 1e10:
                    rel = abs(vr - vo) / abs(vo)
                    if rel > worst_rel:
                        worst_rel = rel
                        worst_name = name

            u235_rel = abs(rust_final["U235"] - omc_final_atoms["U235"]) / omc_final_atoms["U235"]
            pu239_rel = abs(rust_final["Pu239"] - omc_final_atoms["Pu239"]) / omc_final_atoms["Pu239"]
            xe135_rel = abs(rust_final["Xe135"] - omc_final_atoms["Xe135"]) / omc_final_atoms["Xe135"]

            print(
                f"  [{integ_name:9s} 10x30d @ {power_w:.0f}W] "
                f"key_max_rel={worst_rel:.3e} ({worst_name}), "
                f"U235={u235_rel:.2e}, Pu239={pu239_rel:.2e}, Xe135={xe135_rel:.2e}, "
                f"flux_end={rust_out['snapshots'][-1]['flux_n_cm2_s']:.3e} n/cm2-s"
            )
            assert worst_rel < 1e-10, f"{integ_name} integrator error too large: {worst_rel} ({worst_name})"


def test_physics_scenarios() -> None:
    print("\n=== 3. Physics Scenarios (Xe-135 Peak, Sm-149 Buildup, Way-Wigner Decay Heat) ===")
    cmd = [
        str(CLI_BIN), "scenarios",
        "--chain", str(CHAIN_PATH),
        "--h5-dir", str(ENDF_NEUTRON_DIR),
        "--temp", "900K",
    ]
    res = json.loads(subprocess.check_output(cmd, text=True))

    xe = res["xe135"]
    print(
        f"  [Xe-135 Poisoning] t_peak_cram={xe['peak_time_hr']:.3f} hr "
        f"(analytical={xe['analytical_peak_time_hr']:.3f} hr), "
        f"peak/eq_ratio={xe['peak_to_eq_ratio']:.3f}x, "
        f"bateman_max_rel_err={xe['bateman_max_rel_err']:.3e}"
    )
    assert 8.5 <= xe["peak_time_hr"] <= 11.5, f"Unexpected Xe-135 peak time: {xe['peak_time_hr']} hr"
    assert abs(xe["peak_time_hr"] - xe["analytical_peak_time_hr"]) < 0.5, (
        f"Xe-135 peak time mismatch vs analytical: {xe['peak_time_hr']} vs {xe['analytical_peak_time_hr']}"
    )
    # 228-nuclide chain includes 16.5% I135 -> Xe135_m1 (15.3 min) -> Xe135 branch, causing ~1% delay vs pure 2-stage Bateman
    assert xe["bateman_max_rel_err"] < 2e-2, f"Xe-135 vs 2-stage Bateman diff: {xe['bateman_max_rel_err']}"

    sm = res["sm149"]
    print(
        f"  [Sm-149 Buildup  ] Sm(0)={sm['sm0']:.3e}, Sm(500h)={sm['sm_500h']:.3e}, "
        f"Sm(inf)_analytical={sm['sm_inf_analytical']:.3e}, "
        f"buildup_ratio={sm['buildup_ratio']:.3f}x, "
        f"bateman_max_rel_err={sm['bateman_max_rel_err']:.3e}"
    )
    assert sm["buildup_ratio"] > 1.5, f"Expected substantial Sm-149 buildup, got {sm['buildup_ratio']}"
    assert sm["bateman_max_rel_err"] < 1e-3, f"Sm-149 vs 2-stage Bateman diff: {sm['bateman_max_rel_err']}"

    print("  [Way-Wigner vs 228-Nuclide Decay Heat (365d irradiation)]")
    for pt in res["decay_heat_curve"]:
        top_str = ", ".join(f"{n}({pct:.1f}%)" for n, pct in pt["top3"])
        print(
            f"    t={pt['t_s']:8.1e}s | 228-nuc={pt['dh_ratio_cram']*100:6.3f}% P0 | "
            f"Way-Wigner={pt['dh_ratio_ww']*100:6.3f}% P0 | "
            f"ratio(cram/ww)={pt['cram_over_ww']:.2f} | "
            f"FP={pt['fp_frac']*100:4.1f}% Act={pt['act_frac']*100:4.1f}% | Top3: {top_str}"
        )


if __name__ == "__main__":
    if not CLI_BIN.exists():
        print(f"ERROR: {CLI_BIN} not found. Run `cargo build --release` first.", file=sys.stderr)
        sys.exit(1)
    test_sigma1_vs_njoy()
    test_integrators_vs_openmc()
    test_physics_scenarios()
    print("\nALL PHASE 2 ORACLE & PHYSICS CHECKS PASSED!")
