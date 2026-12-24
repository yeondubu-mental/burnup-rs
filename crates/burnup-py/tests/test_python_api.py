"""Tests of the installed `burnup_rs` module; needs only the standard library."""

import math
import os
import tempfile
import unittest
from pathlib import Path

import burnup_rs as b

HOUR = 3600.0
DAY = 24 * HOUR
EV = 1.602176634e-19
Q_FISSION = 2.0e8
DATA = Path.home() / "openmc" / "data"

CHAIN = """<?xml version="1.0"?>
<depletion_chain>
  <nuclide name="U235" reactions="1">
    <reaction type="fission" Q="2.0e8"/>
    <neutron_fission_yields>
      <energies>0.0253</energies>
      <fission_yields energy="0.0253">
        <products>I135 Xe135</products>
        <data>0.06 0.003</data>
      </fission_yields>
    </neutron_fission_yields>
  </nuclide>
  <nuclide name="I135" half_life="23652.0" decay_modes="1" decay_energy="1.5e6">
    <decay type="beta-" target="Xe135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Xe135" half_life="32904.0" decay_modes="1" decay_energy="5.0e5" reactions="1">
    <decay type="beta-" target="Cs135" branching_ratio="1.0"/>
    <reaction type="(n,gamma)" Q="0.0" target="Xe136"/>
  </nuclide>
  <nuclide name="Xe136"/>
  <nuclide name="Cs135"/>
  <nuclide name="Pu238" half_life="2.7e9" decay_modes="1" decay_energy="5.6e6">
    <decay type="alpha" target="U234" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="U234"/>
  <nuclide name="He4"/>
</depletion_chain>
"""
LAMBDA_I = math.log(2) / 23652.0
LAMBDA_XE = math.log(2) / 32904.0
LAMBDA_PU = math.log(2) / 2.7e9


def log_grid(lo, hi, n):
    return [lo * (hi / lo) ** (i / n) for i in range(n)] + [hi]


def trapezoid(x, y):
    return sum((x[i + 1] - x[i]) * (y[i] + y[i + 1]) / 2 for i in range(len(x) - 1))


class Base(unittest.TestCase):
    def setUp(self):
        self.chain = b.DepletionChain.from_xml_str(CHAIN)

    def assertRel(self, got, want, tol):
        self.assertLessEqual(abs(got - want), tol * abs(want), f"got {got!r}, want {want!r}")


class ChainTest(Base):
    def test_contents(self):
        c = self.chain
        names = ["U235", "I135", "Xe135", "Xe136", "Cs135", "Pu238", "U234", "He4"]
        self.assertEqual(len(c), 8)
        self.assertEqual(c.nuclide_names(), names)
        self.assertEqual(c.reaction_types(), ["fission", "(n,gamma)"])
        self.assertEqual([c.nuclide_index(n) for n in names], list(range(8)))
        self.assertIsNone(c.nuclide_index("Fe56"))
        self.assertEqual(c.half_life("I135"), 23652.0)
        self.assertIsNone(c.half_life("Cs135"))
        self.assertEqual(c.decay_energy_ev("I135"), 1.5e6)
        self.assertEqual(c.decay_energy_ev("Cs135"), 0.0)
        self.assertIsNone(c.decay_energy_ev("Fe56"))
        # Three losses, three daughters and the helium of the alpha decay.
        self.assertEqual(c.decay_matrix_nnz(), 7)

    def test_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "chain.xml"
            path.write_text(CHAIN)
            for p in (path, str(path)):
                self.assertEqual(b.DepletionChain.from_xml_file(p).nuclide_names(), self.chain.nuclide_names())
            with self.assertRaises(FileNotFoundError):
                b.DepletionChain.from_xml_file(os.path.join(d, "missing.xml"))

    def test_malformed_xml(self):
        with self.assertRaises(ValueError):
            b.DepletionChain.from_xml_str("<depletion_chain><nuclide")
        with self.assertRaises(ValueError):
            b.DepletionChain.from_xml_str(
                '<depletion_chain><nuclide name="I135" half_life="1.0">'
                '<decay type="beta-" target="Xe135" branching_ratio="1.0"/></nuclide></depletion_chain>'
            )

    def test_invalid_chains(self):
        def document(half_life, levels, root="depletion_chain"):
            nested = "<x>" * levels + "</x>" * levels
            return f'<{root}><nuclide name="I135" half_life="{half_life}"/>{nested}</{root}>'

        self.assertEqual(b.DepletionChain.from_xml_str(document(23652, 10)).nuclide_names(), ["I135"])
        for name, xml in {
            "no chain": "<other/>",
            "wrong root element": document(23652, 0, root="other"),
            "no nuclides": "<depletion_chain/>",
            "zero half-life": document(0, 0),
            "nesting beyond 64 levels": document(23652, 100),
        }.items():
            with self.subTest(name), self.assertRaises(ValueError):
                b.DepletionChain.from_xml_str(xml)

    @unittest.skipIf(os.name == "nt" or os.geteuid() == 0, "directory permissions are not enforced")
    def test_permission_error(self):
        with tempfile.TemporaryDirectory() as d:
            locked = Path(d) / "locked"
            locked.mkdir()
            (locked / "data").write_text(CHAIN)
            locked.chmod(0)
            try:
                for read in (b.DepletionChain.from_xml_file, b.EndfNuclide.open):
                    with self.assertRaises(OSError) as caught:
                        read(locked / "data")
                    self.assertNotIsInstance(caught.exception, FileNotFoundError)
            finally:
                locked.chmod(0o700)


class CramTest(Base):
    def test_two_nuclide_decay(self):
        for order in (16, 48):
            for substeps in (1, 4):
                n, _ = b.solve_decay(self.chain, {"Pu238": 1e20}, 2.7e9, order, substeps)
                self.assertEqual(list(n), self.chain.nuclide_names())
                for name in ("Pu238", "U234", "He4"):
                    self.assertRel(n[name], 5e19, 1e-11)

    def test_three_nuclide_bateman(self):
        i0, xe0, t = 1e20, 3e19, 10 * HOUR
        ei, ex = math.exp(-LAMBDA_I * t), math.exp(-LAMBDA_XE * t)
        xe = xe0 * ex + i0 * LAMBDA_I * (ei - ex) / (LAMBDA_XE - LAMBDA_I)
        for order in (16, 48):
            n, m = b.solve_decay(self.chain, {"I135": i0, "Xe135": xe0}, t, order=order)
            self.assertRel(n["I135"], i0 * ei, 1e-11)
            self.assertRel(n["Xe135"], xe, 1e-11)
            self.assertRel(n["Cs135"], i0 + xe0 - i0 * ei - xe, 1e-11)
            self.assertRel(m.total_atoms, i0 + xe0, 1e-11)

    def test_capture_competes_with_decay(self):
        rate, t = 5e-5, 5 * HOUR
        total = LAMBDA_XE + rate
        gone = 1e20 * -math.expm1(-total * t)
        for order in (16, 48):
            n, _ = b.solve_cram(self.chain, {"Xe135": 1e20}, {"Xe135": {"(n,gamma)": rate}}, t, order)
            self.assertRel(n["Xe135"], 1e20 - gone, 1e-11)
            self.assertRel(n["Xe136"], gone * rate / total, 1e-11)
            self.assertRel(n["Cs135"], gone * LAMBDA_XE / total, 1e-11)

    def test_fission_yields(self):
        rate, t = 1e-6, 5 * HOUR
        n, _ = b.solve_cram(self.chain, {"U235": 1e24}, {"U235": {"fission": rate}}, t)
        eu, ei = math.exp(-rate * t), math.exp(-LAMBDA_I * t)
        self.assertRel(n["U235"], 1e24 * eu, 1e-11)
        self.assertRel(n["I135"], 0.06 * 1e24 * rate * (eu - ei) / (LAMBDA_I - rate), 1e-10)

    def test_no_rates_is_decay(self):
        initial = {"I135": 1e20}
        self.assertEqual(
            b.solve_cram(self.chain, initial, {}, HOUR)[0], b.solve_decay(self.chain, initial, HOUR)[0]
        )

    def test_errors(self):
        c, n = self.chain, {"I135": 1.0}
        for call in (
            lambda: b.solve_decay(c, n, 1.0, order=32),
            lambda: b.solve_decay(c, n, 1.0, substeps=0),
            lambda: b.solve_decay(c, n, -1.0),
            lambda: b.solve_decay(c, n, math.nan),
            lambda: b.solve_decay(c, {"Fe56": 1.0}, 1.0),
            lambda: b.solve_decay(c, {"I135": math.inf}, 1.0),
            lambda: b.solve_cram(c, n, {"Fe56": {"fission": 1.0}}, 1.0),
            lambda: b.solve_cram(c, n, {"U235": {"(n,2n)": 1.0}}, 1.0),
            lambda: b.solve_cram(c, n, {"U235": {"fission": math.nan}}, 1.0),
        ):
            with self.assertRaises(ValueError):
                call()


class MetricsTest(Base):
    def test_values(self):
        m = b.compute_metrics(self.chain, {"I135": 1e20, "Pu238": 1e22, "He4": 5.0})
        ai, ap = 1e20 * LAMBDA_I, 1e22 * LAMBDA_PU
        hi, hp = ai * 1.5e6 * EV, ap * 5.6e6 * EV
        self.assertRel(m.total_atoms, 1.01e22, 1e-14)
        self.assertRel(m.fp_activity_bq, ai, 1e-14)
        self.assertRel(m.actinide_activity_bq, ap, 1e-14)
        self.assertRel(m.total_activity_bq, ai + ap, 1e-14)
        self.assertRel(m.fp_decay_heat_w, hi, 1e-14)
        self.assertRel(m.actinide_decay_heat_w, hp, 1e-14)
        self.assertRel(m.total_decay_heat_w, hi + hp, 1e-14)
        self.assertEqual((m.other_activity_bq, m.other_decay_heat_w), (0.0, 0.0))
        self.assertEqual((m.min_concentration, m.negative_count, m.negative_l1_norm), (0.0, 0, 0.0))

        self.assertEqual([name for name, _ in m.top_decay_heat(2)], ["I135", "Pu238"])
        self.assertEqual(m.top_activity(1), [("I135", m.fp_activity_bq)])
        self.assertEqual(len(m.top_activity()), 8)
        with self.assertRaises(AttributeError):
            m.total_atoms = 1.0

    def test_negative_atoms(self):
        m = b.compute_metrics(self.chain, {"I135": -2.0, "Xe135": -3.0, "He4": 10.0})
        self.assertEqual((m.min_concentration, m.negative_count, m.negative_l1_norm), (-3.0, 2, 5.0))
        self.assertEqual(m.total_atoms, 5.0)


class Sigma1Test(Base):
    AWR, DKT = 236.0, 0.0253

    def test_erf(self):
        for x in (-3.0, -0.5, 0.0, 1e-8, 0.3, 1.0, 2.5, 5.0):
            self.assertAlmostEqual(b.erf(x), math.erf(x), delta=1e-15)
            self.assertRel(b.erfc(x), math.erfc(x), 1e-14)

    def test_constant_cross_section(self):
        """A constant cross section broadens to the closed free-gas form."""
        e_out = [1e-5, 1e-4, 1e-3, 1.0, 100.0]
        got = b.broaden([1e-5, 1e3], [10.0, 10.0], self.AWR, self.DKT, e_out, low_energy="constant")
        for e, xs in zip(e_out, got):
            y2 = self.AWR * e / self.DKT
            y = math.sqrt(y2)
            want = 10 * ((1 + 0.5 / y2) * math.erf(y) + math.exp(-y2) / (y * math.sqrt(math.pi)))
            self.assertRel(xs, want, 1e-11)
        self.assertRel(got[-1], 10.0, 1e-5)

    def test_one_over_v_is_invariant(self):
        e = log_grid(1e-5, 1e3, 8000)
        xs = [1 / math.sqrt(x) for x in e]
        e_out = [1e-5, 1e-3, 0.0253, 1.0, 100.0]
        for x, got in zip(e_out, b.broaden(e, xs, self.AWR, self.DKT, e_out)):
            self.assertRel(got, 1 / math.sqrt(x), 1e-5)

    def test_zero_temperature_change_interpolates(self):
        self.assertEqual(b.broaden([1.0, 3.0], [2.0, 4.0], 1.0, 0.0, [2.0]), [3.0])

    def test_widest_window(self):
        args = ([1e-5, 1e3], [10.0, 20.0], self.AWR, self.DKT, [1e-4, 1.0, 100.0])
        for got, want in zip(b.broaden(*args, window_half_width=28.0), b.broaden(*args)):
            self.assertRel(got, want, 1e-12)

    def test_errors(self):
        e, xs = [1.0, 2.0], [1.0, 1.0]
        for call in (
            lambda: b.broaden([], [], 1.0, 0.1, [1.0]),
            lambda: b.broaden(e, [1.0], 1.0, 0.1, [1.0]),
            lambda: b.broaden([2.0, 1.0], xs, 1.0, 0.1, [1.0]),
            lambda: b.broaden([-1.0, 1.0], xs, 1.0, 0.1, [1.0]),
            lambda: b.broaden([1.0, math.inf], xs, 1.0, 0.1, [1.0]),
            lambda: b.broaden(e, xs, 0.0, 0.1, [1.0]),
            lambda: b.broaden(e, xs, 1.0, -0.1, [1.0]),
            lambda: b.broaden(e, xs, 1.0, math.nan, [1.0]),
            lambda: b.broaden(e, xs, 1.0, 0.1, [-1.0, 1.0]),
            lambda: b.broaden(e, xs, 1.0, 0.1, [1.0, math.nan]),
            lambda: b.broaden(e, xs, 1.0, 0.1, [1.0], low_energy="linear"),
            lambda: b.broaden(e, xs, 1.0, 0.1, [1.0], window_half_width=0.0),
            lambda: b.broaden(e, xs, 1.0, 0.1, [1.0], window_half_width=28.5),
            lambda: b.broaden(e, xs, 1.0, 0.1, [1.0], window_half_width=1e300),
            lambda: b.broaden(e, xs, 1.0, 0.1, [1.0], window_half_width=math.nan),
        ):
            with self.assertRaises(ValueError):
                call()


class CollapseTest(Base):
    def test_pwr_spectrum(self):
        e = log_grid(1e-5, 2e7, 1200)
        flux = b.pwr_spectrum(600.0, e)
        self.assertEqual(len(flux), len(e))
        self.assertTrue(all(f >= 0 for f in flux))
        self.assertRel(trapezoid(e, flux), 1.0, 1e-12)
        self.assertRel(b.collapse_one_group([1e-5, 2e7], [7.0, 7.0], 0, e, flux), 7.0, 1e-12)

    def test_pwr_spectrum_at_extreme_energy(self):
        e = [1.0, 1.7e308]
        flux = b.pwr_spectrum(600.0, e)
        self.assertTrue(all(math.isfinite(f) and f >= 0 for f in flux), flux)
        self.assertRel(trapezoid(e, flux), 1.0, 1e-12)

    def test_linear_times_linear(self):
        # Integral of E * E over 0..2, divided by the integral of E.
        self.assertRel(b.collapse_one_group([0.0, 2.0], [0.0, 2.0], 0, [0.0, 2.0], [0.0, 2.0]), 4 / 3, 1e-14)

    def test_threshold(self):
        # The reaction covers the upper half of a flat spectrum.
        args = ([0.0, 1.0, 2.0], [3.0, 3.0], 1)
        self.assertRel(b.collapse_one_group(*args, [0.0, 2.0], [1.0, 1.0]), 1.5, 1e-14)
        sigma, flux = b.collapse_multigroup(*args, [0.0, 1.0, 2.0], [0.0, 2.0], [1.0, 1.0])
        self.assertEqual((sigma, flux), ([0.0, 3.0], [1.0, 1.0]))

    def test_groups_add_up(self):
        e = log_grid(1e-5, 2e7, 600)
        spectrum = b.pwr_spectrum(600.0, e)
        grid = log_grid(1e-5, 2e7, 250)
        xs = [1 / math.sqrt(x) for x in grid]
        sigma, flux = b.collapse_multigroup(grid, xs, 0, [1e-5, 0.625, 1e5, 2e7], e, spectrum)
        self.assertRel(sum(flux), 1.0, 1e-12)
        one = b.collapse_one_group(grid, xs, 0, e, spectrum)
        self.assertRel(sum(s * f for s, f in zip(sigma, flux)), one, 1e-12)

    def test_errors(self):
        e, f = [0.0, 1.0], [1.0, 1.0]
        for call in (
            lambda: b.pwr_spectrum(0.0, e),
            lambda: b.pwr_spectrum(600.0, []),
            lambda: b.pwr_spectrum(600.0, [1.0, 1.0]),
            lambda: b.collapse_one_group(e, f, 1, e, f),
            lambda: b.collapse_one_group([0.0, math.nan], f, 0, e, f),
            lambda: b.collapse_one_group(e, f, 0, [1.0, 0.0], f),
            lambda: b.collapse_one_group(e, f, 0, e, [1.0]),
            lambda: b.collapse_one_group(e, f, 0, e, [1.0, -1.0]),
            lambda: b.collapse_multigroup(e, f, 0, [1.0], e, f),
            lambda: b.collapse_multigroup(e, f, 0, [1.0, 0.5], e, f),
        ):
            with self.assertRaises(ValueError):
                call()


class DepleteTest(Base):
    XS = {"U235": {"fission": 500.0}, "Xe135": {"(n,gamma)": 1000.0}}
    N0 = {"U235": 1e24}

    def test_constant_power(self):
        # Fissions half of the U235 atoms, which therefore fall linearly.
        t_end, n_steps = 1e7, 20
        power = 0.5 * 1e24 * Q_FISSION * EV / t_end
        steps = [(t_end / n_steps, power)] * n_steps
        flux0 = power / (1e24 * 500e-24 * Q_FISSION * EV)
        errors = {}
        for integrator in ("predictor", "cecm", "cf4"):
            result = b.deplete(self.chain, self.XS, self.N0, steps, integrator=integrator)
            self.assertEqual(len(result), n_steps + 1)
            self.assertEqual((result[0].time_s, result[0].flux_n_cm2_s), (0.0, 0.0))
            self.assertEqual(result[0].atoms["U235"], 1e24)
            self.assertRel(result[1].flux_n_cm2_s, flux0, 1e-13)
            self.assertRel(result[-1].time_s, t_end, 1e-12)
            self.assertRel(result[-1].metrics.total_atoms, sum(result[-1].atoms.values()), 1e-12)
            errors[integrator] = abs(result[-1].atoms["U235"] / 0.5e24 - 1)
        self.assertLess(errors["predictor"], 3e-2)
        self.assertLess(errors["cecm"], 1e-3)
        self.assertLess(errors["cf4"], 1e-6)
        self.assertLess(errors["cf4"], errors["cecm"])
        self.assertLess(errors["cecm"], errors["predictor"])

    def test_constant_flux_matches_solve_cram(self):
        flux = 3e14
        rates = {n: {r: s * 1e-24 * flux for r, s in rx.items()} for n, rx in self.XS.items()}
        want, _ = b.solve_cram(self.chain, self.N0, rates, DAY)
        for integrator in ("predictor", "cecm", "cf4"):
            last = b.deplete(self.chain, self.XS, self.N0, [(DAY, flux)], "flux", integrator)[-1]
            self.assertEqual(last.flux_n_cm2_s, flux)
            for name in ("U235", "I135", "Xe135", "Xe136"):
                self.assertRel(last.atoms[name], want[name], 1e-10)

    def test_zero_power_is_decay(self):
        want, _ = b.solve_decay(self.chain, {"I135": 1e20}, HOUR)
        got = b.deplete(self.chain, self.XS, {"I135": 1e20}, [(HOUR, 0.0)])[-1].atoms
        self.assertRel(got["Xe135"], want["Xe135"], 1e-12)

    def test_errors(self):
        c, xs, n0, steps = self.chain, self.XS, self.N0, [(1.0, 1.0)]
        for call in (
            lambda: b.deplete(c, xs, n0, steps, integrator="rk4"),
            lambda: b.deplete(c, xs, n0, steps, mode="energy"),
            lambda: b.deplete(c, xs, n0, steps, order=14),
            lambda: b.deplete(c, xs, n0, steps, substeps=0),
            lambda: b.deplete(c, xs, n0, [(-1.0, 1.0)]),
            lambda: b.deplete(c, xs, n0, [(1.0, -1.0)]),
            lambda: b.deplete(c, {"U235": {"fission": -1.0}}, n0, steps),
            # No fissile atoms, so the power cannot be reached.
            lambda: b.deplete(c, xs, {"I135": 1.0}, steps),
        ):
            with self.assertRaises(ValueError):
                call()


class ScenarioTest(Base):
    def test_xenon(self):
        i0, xe0 = 1e20, 1e19
        t = b.xe135_peak_time_s(i0, xe0, LAMBDA_I, LAMBDA_XE)
        i, xe = b.xe135_shutdown_analytical(i0, xe0, LAMBDA_I, LAMBDA_XE, t)
        self.assertRel(LAMBDA_I * i, LAMBDA_XE * xe, 1e-12)
        self.assertGreater(xe, xe0)
        n, _ = b.solve_decay(self.chain, {"I135": i0, "Xe135": xe0}, t)
        self.assertRel(n["I135"], i, 1e-11)
        self.assertRel(n["Xe135"], xe, 1e-11)
        self.assertIsNone(b.xe135_peak_time_s(0.0, 1.0, LAMBDA_I, LAMBDA_XE))

    def test_samarium(self):
        pm, sm = b.sm149_shutdown_analytical(4.0, 1.0, math.log(2) / 100.0, 200.0)
        self.assertRel(pm, 1.0, 1e-14)
        self.assertRel(sm, 4.0, 1e-14)

    def test_way_wigner(self):
        t, irr = DAY, 365 * DAY
        self.assertRel(b.way_wigner_decay_heat_ratio(t, irr), 0.0622 * (t**-0.2 - (t + irr) ** -0.2), 1e-13)
        self.assertEqual(b.way_wigner_decay_heat_ratio(0.0, irr), math.inf)
        self.assertTrue(math.isnan(b.way_wigner_decay_heat_ratio(-1.0, irr)))


class EndfErrorTest(unittest.TestCase):
    def test_open(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.h5"
            with self.assertRaises(FileNotFoundError):
                b.EndfNuclide.open(path)
            path.write_bytes(b"not an HDF5 file" * 100)
            with self.assertRaises((ValueError, OSError)):
                b.EndfNuclide.open(str(path))


@unittest.skipUnless(DATA.is_dir(), "no OpenMC data in ~/openmc/data")
class OpenmcDataTest(Base):
    def test_casl_chain(self):
        path = DATA / "chain_casl_pwr.xml"
        if not path.is_file():
            self.skipTest(f"{path} is missing")
        chain = b.DepletionChain.from_xml_file(path)
        self.assertEqual(len(chain), len(chain.nuclide_names()))
        self.assertIn("fission", chain.reaction_types())
        half_life = chain.half_life("I135")
        n, _ = b.solve_decay(chain, {"I135": 1e20}, half_life)
        self.assertRel(n["I135"], 5e19, 1e-11)

    def test_u238(self):
        path = DATA / "endfb-viii.0-hdf5" / "neutron" / "U238.h5"
        if not path.is_file():
            self.skipTest(f"{path} is missing")
        u = b.EndfNuclide.open(path)
        self.assertEqual((u.name, u.z, u.a, u.metastable), ("U238", 92, 238, 0))
        self.assertRel(u.awr, 236.0, 1e-2)
        self.assertIn("294K", u.available_temperatures())
        self.assertRel(u.kt_ev("294K"), 0.02533, 1e-2)
        self.assertTrue({2, 18, 102} <= set(u.list_reaction_mts()))
        self.assertGreater(u.reaction_q_value(102), 4e6)

        grid = u.energy_grid("294K")
        threshold, xs = u.reaction_xs(16, "294K")
        self.assertGreater(threshold, 0)
        self.assertEqual(u.reaction_full_grid(16, "294K"), (grid[threshold:], xs))
        with self.assertRaises(KeyError):
            u.energy_grid("1K")
        with self.assertRaises(KeyError):
            u.reaction_xs(999, "294K")

        # Broadening the 294 K capture data reproduces the stored 600 K data.
        # The probes are the 1/v region and the peak and wings of the 6.67 eV resonance.
        self.assertIn("600K", u.available_temperatures())
        e1, xs1 = u.reaction_full_grid(102, "294K")
        e2, xs2 = u.reaction_full_grid(102, "600K")
        probes = [min(range(len(e2)), key=lambda i: abs(e2[i] - e)) for e in (0.0253, 1.0, 6.5, 6.67, 6.9)]
        delta_kt = u.kt_ev("600K") - u.kt_ev("294K")
        for i, got in zip(probes, b.broaden(e1, xs1, u.awr, delta_kt, [e2[i] for i in probes])):
            self.assertRel(got, xs2[i], 5e-3)


if __name__ == "__main__":
    unittest.main()
