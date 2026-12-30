"""Check the archived SN comparison offline, without CAMB or the external covariances."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

VERIFICATION_DIR = Path(__file__).resolve().parent
if str(VERIFICATION_DIR) not in sys.path:
    sys.path.insert(0, str(VERIFICATION_DIR))

from likelihood import supernova_holdout as sn  # noqa: E402


class TestSupernovaHoldout(unittest.TestCase):
    def test_profile_only_the_magnitude_offset(self):
        z, zh = np.array([0.02, 0.5, 1.2]), np.array([0.021, 0.499, 1.21])
        weight = np.array([[4, 1, 0], [1, 2, -0.1], [0, -0.1, 1]])
        residual = np.array([0.04, -0.1, 0.2])
        mag = 5 * np.log10((1 + zh) * z) - residual
        centered = residual - np.sum(weight @ residual) / np.sum(weight)
        expected = centered @ weight @ centered
        with patch.dict(sn.fit.SUPERNOVAE, clear=True):
            for i, name in enumerate(sn.SAMPLES):
                sn.fit.add_supernovae(name, z, zh, mag + i, weight)
            for value in sn.scores(lambda x: 3000 * x).values():
                self.assertAlmostEqual(value, expected, places=12)

    def test_fixed_mixed_models_not_sn_refits(self):
        source = sn.joint.OUTPUT.read_bytes()
        record = json.loads(source)
        saved = json.loads(sn.OUTPUT.read_text())
        self.assertEqual(saved["joint_radiation_sha256"], hashlib.sha256(source).hexdigest())
        self.assertEqual(saved["sha256"], {k: v[1] for k, v in sn.fit.SOURCES.items()})
        self.assertEqual((saved["point"], saved["mnu_eV"], saved["camb"]), ("E1_1", 0.06, "1.6.0"))
        rows = sn.fixed_fits(record)
        self.assertIs(rows["lcdm"], record["lcdm"])
        for p in record["pairs"]:
            if p["point"] == "E1_1" and p["mnu_eV"] == 0.06:
                self.assertIs(rows[p["model"]], p["mixed"])
        with self.assertRaises(RuntimeError):
            sn.fixed_fits(dict(record, pairs=record["pairs"] * 2))
        rows["benchmark"]["chi2_parts"]["supernovae"] = 0
        with self.assertRaises(RuntimeError):
            sn.fixed_fits(record)

    def test_separate_scores_and_signs(self):
        samples = json.loads(sn.OUTPUT.read_text())["samples"]
        reference = {"pantheonplus": (1590, -2.978, 38.991), "union3": (22, -3.344, -0.825),
                     "desy5": (1829, -7.359, 15.456), "dovekie": (1820, -4.222, 38.593)}
        self.assertEqual(set(samples), set(reference))
        for name, (count, weak, strong) in reference.items():
            row = samples[name]
            self.assertEqual(row["n"], count)
            for model, expected in (("benchmark", weak), ("strong_screening", strong)):
                delta = row["delta_chi2_vs_lcdm"][model]
                self.assertAlmostEqual(delta, row["chi2"][model] - row["chi2"]["lcdm"])
                self.assertAlmostEqual(delta, expected, delta=0.002)


if __name__ == "__main__":
    unittest.main()
