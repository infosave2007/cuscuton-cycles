"""Offline accounting for the long E1_1 return-map experiment."""

import hashlib
import json
import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from likelihood import e1_long as long_run  # noqa: E402


class TestE1Long(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(long_run.OUTPUT.read_text())
        cls.source = json.loads(long_run.SOURCE.read_text())
        cls.baseline, cls.control = cls.record["runs"]

    def test_profile_and_first_cycles(self):
        self.assertEqual(self.record["source_sha256"], hashlib.sha256(long_run.SOURCE.read_bytes()).hexdigest())
        self.assertEqual((self.record["point"], self.record["model"], self.record["data"]),
                         ("E1_1", "benchmark", "planck_desi"))
        self.assertEqual([(r["seed_factor"], r["phase_displacement"]) for r in self.record["runs"]],
                         [(1.0, 0.0), (2.0, 1e-3)])
        # The previous three-cycle calculation evaluated every production integral.
        for ref, row in zip(self.source["cycles"], self.baseline["cycles"][:3], strict=True):
            for key in ("phase", "dN_total", "thermal_charge", "Q", "Q_next", "delta_N_eff"):
                self.assertAlmostEqual(row[key] / ref[key], 1, delta=1e-6)

    def test_checkpoints_and_charge_transfer(self):
        for run in self.record["runs"]:
            checks = run["checks"]
            self.assertEqual([c["cycle"] for c in checks], [1, 2, 10, 25, 40, 50])
            direct = {}
            held = None
            for check in checks:
                parts = check["components"]
                self.assertEqual({k: c["modes"] for k, c in parts.items()}, {"phi": 39, "gravitons": 44, "chi": 93})
                self.assertLess(max(abs(c["coarse_over_full"] - 1) for c in parts.values()), 0.01)
                charge = sum(c["charge"] for c in parts.values())
                miss = check["direct_over_held_minus_one"]
                if held is None:
                    self.assertIsNone(miss)
                else:
                    self.assertAlmostEqual(miss, charge / held - 1, places=14)
                    self.assertLess(abs(miss), 1e-6)
                direct[check["cycle"]] = held = charge
            initial = self.source["cycles"][0]
            q = initial["Q"] * run["seed_factor"]
            phase = initial["phase"] + run["phase_displacement"]
            anchor = None
            self.assertEqual(len(run["cycles"]), 50)
            for i, row in enumerate(run["cycles"], 1):
                self.assertEqual(row["cycle"], i)
                if i in direct:
                    anchor = i
                self.assertEqual(row["production_from_cycle"], anchor)
                self.assertEqual(row["Q_produced"], direct[anchor])
                self.assertEqual(row["Q"], q)
                self.assertEqual(row["phase"], phase)
                old = q * math.exp(-4 * row["dN_total"])
                self.assertAlmostEqual(row["Q_diluted"] / old, 1)
                self.assertAlmostEqual((direct[anchor] + old) / row["Q_next"], 1, places=13)
                ratio = long_run.pivot.v8.DNEFF_PER_RATIO * q / row["thermal_charge"]
                self.assertAlmostEqual(row["delta_N_eff"], ratio, places=13)
                q, phase = row["Q_next"], row["next_phase"]
            final = run["after_last_transfer"]
            self.assertEqual((final["Q"], final["phase"]), (q, phase))
            self.assertAlmostEqual(final["delta_N_eff"], long_run.pivot.v8.DNEFF_PER_RATIO * q / final["thermal_charge"])

    def test_constraints_and_clock(self):
        par = self.source["parameters"]
        for run in self.record["runs"]:
            rows = run["cycles"]
            self.assertAlmostEqual(run["total_log_growth"], math.fsum(r["dN_total"] for r in rows))
            for r in rows:
                self.assertGreater(r["dN_total"], r["N_today"])
                self.assertLess(max(abs(r[k]) for k in ("incoming_error", "outgoing_error")), 1e-12)
                self.assertLess(abs(r["transfer_error"]), 1e-14)
                self.assertLess(abs(r["bath_dilution_error"]), 1e-5)
                self.assertLess(abs(r["dust_dilution_error"]), 1e-7)
            # The displaced seed need not match the fitted photon clock on its first passage.
            for r in rows[1:] + [run["after_last_transfer"]]:
                hubble_error = r["H0"] / par["H0"] - 1
                matter_error = r["omega_cb_h2"] / (par["omega_b_h2"] + par["omega_c_h2"]) - 1
                self.assertAlmostEqual(hubble_error, r["relative_H0_error"], places=14)
                self.assertAlmostEqual(matter_error, r["relative_omega_cb_error"], places=14)
                self.assertLess(max(abs(hubble_error), abs(matter_error)), 1e-5)

    def test_displaced_seed_returns(self):
        a, b = self.baseline["cycles"], self.control["cycles"]
        self.assertGreater(abs(a[0]["dN_total"] - b[0]["dN_total"]), 1e-3)
        for rows in (a, b):
            self.assertLess(max(abs(r["phase"] - r["next_phase"]) for r in rows[1:]), 1e-6)
            self.assertLess(max(abs(r["dN_total"] - rows[1]["dN_total"]) for r in rows[1:]), 1e-5)
        for key in ("phase", "Q", "delta_N_eff", "H0", "omega_cb_h2"):
            self.assertAlmostEqual(self.baseline["after_last_transfer"][key] /
                                   self.control["after_last_transfer"][key], 1, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
