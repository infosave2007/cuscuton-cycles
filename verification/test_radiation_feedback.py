"""Offline checks of the weak E1_1 radiation map; no CAMB or wave scan needed."""

import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood import radiation_feedback as feedback  # noqa: E402


class TestBounceTransfer(unittest.TestCase):
    def test_only_new_energy_is_debited(self):
        # Make the carried components large enough to see individually in double precision.
        before = np.array([41.25, 1.25, 0.07, 0.001, -1e-16, 75.0])
        after, error = feedback.inject(before, 0.02)
        self.assertAlmostEqual(after[1]**2 / 2 + after[2], before[1]**2 / 2 + before[2])
        self.assertAlmostEqual(after[2], 0.09)
        self.assertLess(abs(error), 1e-14)
        self.assertEqual(after[[0, 3, 4, 5]].tolist(), [1.25, 0.001, 0.0, 0.0])
        self.assertEqual(before[2], 0.07)
        for bad in (-0.01, before[1]**2 / 2, math.nan):
            with self.assertRaises(ValueError):
                feedback.inject(before, bad)

    @staticmethod
    def early_setup():
        class EarlyBath:
            start, log_gain, rel, tail = -35, 0.0, 1.0, 0.0

            @staticmethod
            def rate(n):
                return 0.0

            mass = rate

        point = json.loads(feedback.bridge.OUTPUT.read_text())["points"]["E1_1"]
        archive = json.loads(feedback.closure.OUTPUT.read_text())
        row, = (r for r in archive["rows"] if r["model"] == "benchmark" and r["mnu_eV"] == 0.06
                and r["release_start_ln_a"] == -35)
        ref = dict(params=row, x_s=1e-114, c_de=row["c_de"], N_today=row["N_today"], phi=archive["phase_start"],
                   E_b_GeV=point["E_b_GeV"], rho_r0=point["charge_injected_each_bounce"])
        return feedback.closure.ThermalCycle(ref, EarlyBath()), point

    def test_incoming_gate_and_reheating(self):
        base, point = self.early_setup()
        before = base.bounce_background(base.ref["phi"])
        q = point["charge_injected_each_bounce"]
        initial, _ = feedback.inject(before, q)
        model, thermal, dust = feedback.reheat(base, initial, q, point["thermal_charge"])
        self.assertAlmostEqual(thermal / point["thermal_charge"], 1, delta=1e-8)
        self.assertAlmostEqual(model.ref["N_today"], base.ref["N_today"], delta=1e-8)
        # A positive-H trial step can lie across the event during contraction.
        stage = initial.copy()
        stage[4] = 0.01
        for cycle in (model, feedback.WaveWindow(model, 75)):
            self.assertEqual(cycle.background(stage, "bounce", -1)["Fr"], 0)
            self.assertGreater(cycle.background(stage, "bounce", 1)["Fr"], 0)
        initial[3] = 0.1 * dust
        _, _, dust_with_remnant = feedback.reheat(base, initial, q, point["thermal_charge"])
        self.assertAlmostEqual(dust_with_remnant / dust, 1.1, delta=1e-7)

    def test_two_steps_use_fresh_charge_and_recompute_background(self):
        # Short substitute for the expensive wave solver; both backgrounds are integrated.
        base, point = self.early_setup()
        q = base.ref["rho_r0"]
        calls = []

        def production(_grav, _chi, settings, window, trace, _end):
            calls.append((window.ref["rho_r0"], trace[0][2].copy(), settings))
            return {"components": {"test": {"charge": (1 + len(calls)) * q}}}

        with patch.object(feedback.bridge, "integrate_wave_trace", production), patch("builtins.print"):
            rows = feedback.sequence(1.0, setup=(base, point, 0.007), cycles=2)["cycles"]
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][0], 2 * q)
        self.assertEqual(rows[-1]["Q_next"], 3 * q)
        self.assertEqual(calls[1][1][0], rows[0]["next_phase"])
        self.assertEqual(calls[1][1][2], 2 * q)
        self.assertEqual(calls[1][1][3], rows[0]["rho_dust_end"])
        self.assertEqual(calls[1][2]["thermal_charge"], rows[0]["next_thermal_charge"])
        self.assertNotEqual(calls[1][2]["thermal_charge"], calls[0][2]["thermal_charge"])
        self.assertEqual(base.ref["rho_r0"], q)


class TestRecordedFeedback(unittest.TestCase):
    def test_fixed_inputs_and_feedback(self):
        record = json.loads(feedback.OUTPUT.read_text())
        closure = json.loads(feedback.closure.OUTPUT.read_text())
        pivot = json.loads(feedback.pivot.OUTPUT.read_text())
        self.assertEqual((record["point"], record["model"], record["mnu_eV"], record["release_start_ln_a"]),
                         ("E1_1", "benchmark", 0.06, -35))
        row, = (r for r in closure["rows"] if r["model"] == record["model"] and r["mnu_eV"] == record["mnu_eV"]
                and r["release_start_ln_a"] == record["release_start_ln_a"])
        self.assertEqual(record["params"], {k: row[k] for k in ("V_DE", "c_gam_r", "f_mat")})
        spectrum, = (r for r in pivot["rows"] if r["model"] == record["model"])
        self.assertEqual(record["kinetic_exponent_shift_delta"], spectrum["kinetic_exponent_shift_delta"])
        self.assertEqual([r["seed_factor"] for r in record["runs"]], [1.0, 2.0])
        for run in record["runs"]:
            cycles = run["cycles"]
            self.assertEqual(len(cycles), 4)
            self.assertEqual(cycles[0]["Q"], run["seed_factor"] * record["Q_reference"])
            self.assertEqual(cycles[0]["phase"], closure["phase_start"])
            for i, cycle in enumerate(cycles):
                self.assertEqual(cycle["cycle"], i + 1)
                if i:
                    for key in ("phase", "thermal_charge", "delta_N_eff"):
                        self.assertEqual(cycle[key], cycles[i - 1]["next_" + key])
                    self.assertEqual(cycle["Q"], cycles[i - 1]["Q_next"])
                parts = cycle["components"]
                self.assertEqual({k: r["modes"] for k, r in parts.items()}, {"phi": 39, "chi": 93, "gravitons": 44})
                self.assertLess(max(abs(r["coarse_over_full"] - 1) for r in parts.values()), 0.01)
                self.assertAlmostEqual(sum(r["charge"] for r in parts.values()) / cycle["Q_produced"], 1)
                redshifted = cycle["Q"] * math.exp(-4 * cycle["dN_total"])
                self.assertAlmostEqual(cycle["Q_diluted"] / redshifted, 1)
                self.assertAlmostEqual((cycle["Q_produced"] + redshifted) / cycle["Q_next"], 1)
                self.assertAlmostEqual(cycle["Q_next"] / cycle["Q"] - 1, cycle["relative_Q_step"])
                expected = feedback.pivot.v8.DNEFF_PER_RATIO * cycle["Q_next"] / cycle["next_thermal_charge"]
                self.assertAlmostEqual(cycle["next_delta_N_eff"], expected, places=14)
                debit = cycle["kinetic_before"] - cycle["kinetic_after"]
                self.assertAlmostEqual(debit, cycle["Q_produced"], delta=1e-14)
                self.assertLess(abs(cycle["transfer_error"]), 1e-14)
                self.assertLess(abs(cycle["bounce_density_error"]), 1e-12)
                self.assertGreater(min(cycle["rho_bath_end"], cycle["rho_dust_end"]), 0)
                self.assertLess(abs(cycle["bath_dilution_error"]), 1e-5)
                self.assertLess(abs(cycle["dust_dilution_error"]), 1e-7)
                self.assertTrue(0 < cycle["max_wave_N"] < cycle["N_today"] + record["release_start_ln_a"])
                self.assertLess(abs(cycle["phase"] - cycle["next_phase"]), feedback.pivot.v4.RETURN_PHASE_TOL)
            self.assertLess(max(abs(c["relative_Q_step"]) for c in cycles[1:]), 1e-6)
            self.assertAlmostEqual(cycles[-1]["dN_total"], cycles[-2]["dN_total"], delta=1e-5)
        baseline, control = (r["cycles"] for r in record["runs"])
        self.assertGreater(abs(baseline[0]["dN_total"] - control[0]["dN_total"]), 1e-3)
        self.assertAlmostEqual(baseline[-1]["Q_next"] / control[-1]["Q_next"], 1, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
