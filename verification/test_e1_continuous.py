"""Conservation checks and a fresh 176-mode coupled bounce, without CAMB/CLASS."""
import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from likelihood import e1_continuous as c  # noqa: E402


class TestContinuous(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(c.OUTPUT.read_text())
        cls.source = json.loads(c.modes.OUTPUT.read_text())
        cls.anchor = json.loads(c.modes.fitted.OUTPUT.read_text())
        cls.hbar = (cls.data["E_b_GeV"]/c.modes.v7.v6.M_PL_GEV)**4

    def test_matching_and_incoming(self):
        self.assertEqual(hashlib.sha256(c.modes.OUTPUT.read_bytes()).hexdigest(), self.data["input_sha256"])
        self.assertEqual(self.source["delta"], self.anchor["delta"])
        rows = self.source["modes"]
        self.assertEqual(len(rows), 176)
        self.assertLess(max(r["start"] for r in rows), c.LEFT)
        for name, grid in c.modes.grid().items():
            self.assertEqual([r["k"] for r in rows if r["channel"] == name], grid)
        self.assertLess(np.ptp([r["N"] for r in rows]), 1e-6)
        band = c.Band(self.source, self.hbar)
        np.testing.assert_allclose(c.wronskian(band.initial), 1, atol=1e-8)
        for start, end in (self.data["entry_window"], self.data["handoff_window"]):
            self.assertEqual(c.ramp(start, start, end), (0., 0.))
            self.assertEqual(c.ramp(end, start, end), (1., 0.))
            x = (start+end)/2
            value, deriv = c.ramp(x, start, end)
            self.assertAlmostEqual(value, 0.5)
            self.assertAlmostEqual(deriv*(end-start), 1.875)

    def test_stress_identity_and_subtraction(self):
        # d(a^4 rho)/dt = H a^4 (rho-3p) + v J, including the mass counterterm.
        # Independent directional finite difference, no integrator involved.
        a, v, H = 1.4, 0.63, -0.17
        wave = np.random.default_rng(17).normal(size=(4, 176))
        for subtract in (False, True):
            band = c.Band(self.source, self.hbar, mass_subtraction=subtract)
            for x in (-0.81, -0.24, 0.35, 1.8):
                derivative = band.rates(x, a, H, v, wave)
                energy, pressure, J = band.stress(x, a, wave)
                rhs = H*(energy.sum()-3*pressure.sum()) + v*J
                step = 1e-5
                values = [band.stress(x+v*dt, a*math.exp(H*dt), wave+dt*derivative)[0].sum()
                          for dt in (step, -step)]
                lhs = (values[0]-values[1])/(2*step)
                self.assertAlmostEqual(lhs, rhs, delta=max(abs(rhs)*1e-7, 1e-15))
                m2, m3 = c.modes.mass(x)
                self.assertAlmostEqual(c.modes.v7.potential_derivatives(x)[0], m2, delta=1e-6)
                self.assertAlmostEqual((c.modes.mass(x+step)[0]-c.modes.mass(x-step)[0])/(2*step),
                                       m3, delta=1e-6)

    def test_direct_coupled_bounce(self):
        row = self.anchor["initial_background"]
        reference = self.data["bounces"][0]
        ref = dict(params=row, x_s=1e-114, c_de=row["c_de"])
        base = c.feedback.closure.ThermalCycle(ref, None)
        band = c.Band(self.source, self.hbar)
        v = band.v_in*(1+reference["incident_v_shift"])
        # The omitted incident fluid remnants are below 1e-127.
        rho = v**2/2 + base.potential(c.LEFT)[0]
        H = -math.sqrt(rho*(1-rho)/3)
        result, out = c.bounce(base, band, (v, H, 0., 0.))
        self.assertLess(abs(result["relative_balance"]), 1e-5)
        self.assertLess(result["max_constraint"], 1e-11)
        self.assertGreater(out[4], 0.)
        self.assertAlmostEqual(result["phase"], reference["phase"], delta=1e-7)
        self.assertAlmostEqual(result["Q"]/reference["Q"], 1, delta=1e-5)
        with self.assertRaises(ValueError):
            c.Band(dict(self.source, modes=[]), self.hbar)

    def test_work_and_dilution(self):
        rows = self.data["bounces"]
        self.assertEqual([r["bounce"] for r in rows], list(range(51)))
        self.assertEqual(self.data["intervals"], 50)
        self.assertNotIn("dN", rows[-1])
        for i, row in enumerate(rows):
            self.assertAlmostEqual(sum(row["components"].values())/row["Q"], 1)
            work = row["entry_Q"]+row["scalar_exchange"]+row["geometry_work"]
            self.assertAlmostEqual(1-work/row["Q"], row["relative_balance"], delta=1e-12)
            self.assertLess(abs(row["relative_balance"]), 1e-5)
            self.assertLess(row["max_constraint"], 1e-11)
            self.assertLess(row["scaled_norm_error"], 1e-6)
            if i:
                prev = rows[i-1]
                old = (prev["Q"]+prev["carried_Q"])*math.exp(-4*prev["dN"])
                self.assertAlmostEqual(row["carried_Q"]/old, 1)
                self.assertAlmostEqual(row["Q"]/prev["Q"], 1, delta=1e-6)
                self.assertLess(abs(row["phase"]-prev["phase"]), 1e-6)
        history = rows[0]["history"]
        self.assertEqual(history[0]["Q"], 0)
        self.assertLess(min(p["Q"] for p in history), 0)  # subtracted stress is not a particle count
        self.assertGreater(history[-1]["Q"], 0)
        self.assertAlmostEqual(history[-1]["Q"]/rows[0]["Q"], 1)
        self.assertAlmostEqual(history[-1]["pressure_a4"]/rows[0]["Q"], 1/3)

    def test_sensitivity_controls(self):
        main = self.data["bounces"][0]
        controls = self.data["controls"]
        self.assertEqual(controls["fine"]["modes"], 349)
        self.assertEqual(controls["extended"]["modes"], 185)
        self.assertLess(abs(main["Q"]/sum(self.data["independent_passive_asymptotic"].values())-1), 0.002)
        for row in controls.values():
            self.assertLess(abs(row["Q"]/main["Q"]-1), 0.002)
            self.assertLess(abs(row["relative_balance"]), 1e-5)
            self.assertEqual("relative_H0_error" in row, row["options"].get("coupling", 1.) == 1.)
        self.assertGreater(controls["zero_point_only"]["max_abs_wave_fraction"], main["max_abs_wave_fraction"])
        self.assertGreater(self.data["discrete_pair_Q"]/main["Q"], 1.02)


if __name__ == "__main__":
    unittest.main()
