"""Weak V9 sampler and replay tests. No CLASS or raw data needed in CI."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.stats import multivariate_normal

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from likelihood import e1_posterior as post  # noqa: E402

engine = post.engine


def start_point():
    record = json.loads(engine.cr.OUTPUT.read_text())
    return engine.centre({"start": record["models"]["benchmark"]["parameters"]})


class TestE1Sampler(unittest.TestCase):
    def test_acoustic_coordinate_and_amplitude(self):
        q = start_point()
        original = json.loads(engine.cr.OUTPUT.read_text())["models"]["benchmark"]["parameters"]
        actual = engine.parameters(q)
        for name, value in original.items():
            self.assertAlmostEqual(actual[name], value, delta=1e-5)
        self.assertAlmostEqual(float(post.amplitude(q)), original["A_gamma_1e9"])
        self.assertTrue(post.allowed(q))
        q[3] += 0.002
        self.assertFalse(post.allowed(q))

    def test_surrogate_reconstructs_quadratic_residuals_per_sample(self):
        start = start_point()
        q = engine.design(start)
        x = (q - start) / post.v9.WIDTH
        sizes = np.arange(1, len(post.v9.BLOCKS) + 1)
        vectors = post.features(x) @ np.random.default_rng(12).normal(size=(36, sum(sizes)))
        models = post.residual_models(q, vectors, sizes)
        self.assertEqual(set(models), set(post.fit.COMBINATIONS))
        for name in post.fit.COMBINATIONS:
            expected = post.v9.block_chi2(vectors, sizes, name)
            np.testing.assert_allclose(post.score(x, models[name]), expected, rtol=1e-10)

    def test_shared_proposal_density_and_extension(self):
        start = start_point()
        dist = [multivariate_normal(np.zeros(7), np.eye(7)), multivariate_normal(np.ones(7) / 3, np.eye(7))]
        a, logp = post.importance_draws(start, dist, 128)
        b, _ = post.importance_draws(start, dist, 700)
        np.testing.assert_array_equal(a, b[:128])
        z = (a - start) / post.v9.WIDTH
        expected = sum(d.pdf(z) for d in dist) / len(dist)
        valid = post.allowed(a)
        self.assertTrue(valid.any() and not valid.all())
        expected[~valid] *= post.CUT_RETENTION
        np.testing.assert_allclose(np.exp(logp), expected, rtol=1e-10)
        # Equal target and proposal densities give uniform weights on support.
        w = post.weights(-2 * logp, logp, valid)
        np.testing.assert_allclose(w, valid / valid.sum())
        with self.assertRaises(RuntimeError):
            post.weights(-2 * logp, logp, np.zeros_like(valid))

    def test_independence_sampler_truncated_gaussian(self):
        start = start_point()
        model = np.zeros((36, 7))
        model[1:8] = np.eye(7)
        # Surrogate centre beyond g=1: constrained optimum must be on the surface.
        model[0, 3] = -1
        mode, cov, best = post.profile(start, model)
        self.assertFalse(post.allowed(start + mode * post.v9.WIDTH))
        self.assertTrue(post.allowed(start + best * post.v9.WIDTH))
        with patch.object(post, "STEPS", 1600), patch.object(post, "WARMUP", 250):
            draws, stats = post.simulate(start, model, mode, cov, np.random.default_rng(75))
        self.assertTrue(post.allowed(start + draws * post.v9.WIDTH).all())
        self.assertLess(draws[..., 3].mean(), 0.1)
        self.assertAlmostEqual(draws[..., 1].mean(), 0, delta=0.2)
        self.assertGreater(stats["acceptance"], 0.05)

    def test_checkpoint_resume_and_invalidation(self):
        class FakePool:
            def imap(self, fn, points):
                for p in points:
                    yield p[:2], p[-2:], [1, 1]

        points = np.arange(21.0).reshape(-1, 7)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "batch.npz"
            engine.evaluate(FakePool(), file, points[:1], "one")
            engine.evaluate(FakePool(), file, points, "one")
            vector, aux, _ = engine.evaluate(None, file, points, "one")
            np.testing.assert_array_equal(vector, points[:, :2])
            np.testing.assert_array_equal(aux, points[:, -2:])
            for invalid, tag in ((points, "other"), (points + 1, "one")):
                with self.assertRaises(RuntimeError):
                    engine.evaluate(None, file, invalid, tag)


class TestE1Record(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = json.loads(engine.OUTPUT.read_text())
        cls.path = engine.OUTPUT.with_suffix(".npz")
        with np.load(cls.path, allow_pickle=False) as samples:
            cls.samples = dict(samples)

    def test_inputs_and_support(self):
        r, s = self.record, self.samples
        self.assertEqual(hashlib.sha256(self.path.read_bytes()).hexdigest(), r["samples_sha256"])
        self.assertEqual(hashlib.sha256(post.calibration.OUTPUT.read_bytes()).hexdigest(), r["calibration_sha256"])
        self.assertEqual(r["data_sha256"], {k: v[1] for k, v in post.fit.SOURCES.items()})
        self.assertEqual(tuple(r["block_order"]), post.v9.BLOCKS)
        self.assertEqual(tuple(r["bounds"]), engine.NAMES)
        self.assertEqual(s["points"].shape, (r["shared_draws"], 7))
        self.assertEqual(s["profile_points"].shape, (2 * len(post.fit.COMBINATIONS), 7))
        self.assertTrue(all(np.isfinite(v).all() for v in s.values()))
        self.assertTrue((s["blocks"] >= 0).all())
        lo, hi = np.array(list(r["bounds"].values())).T
        self.assertTrue(((s["points"] >= lo) & (s["points"] <= hi)).all())
        self.assertTrue(post.allowed(s["profile_points"][1::2]).all())
        self.assertFalse(post.allowed(s["points"]).all())
        self.assertEqual(tuple(r["fixed"][k] for k in ("c_de", "x_s_over_x0", "delta0")), engine.FIXED)

    def test_replay_all_five_posteriors(self):
        rows, s = self.record["results"], self.samples
        self.assertEqual(tuple(r["data"] for r in rows), post.fit.COMBINATIONS)
        for i, row in enumerate(rows):
            name = row["data"]
            with self.subTest(data=name):
                replay = post.summarize(name, i, s, row["diagnostics"])
                self.assertEqual(row["n_valid"], replay["n_valid"])
                self.assertTrue(row["diagnostics_ok"] and replay["diagnostics_ok"])
                self.assertEqual(set(row["chi2_parts"]), set(post.v9.used_blocks(name)))
                self.assertAlmostEqual(sum(row["chi2_parts"].values()), row["chi2_best_evaluated"])
                for key in ("effective_samples", "uncut_ess", "max_weight", "uncut_probability_allowed",
                            "chi2_best_evaluated", "constrained_profile_chi2"):
                    self.assertAlmostEqual(row[key], replay[key])
                for key, values in row["posterior"].items():
                    for stat, value in values.items():
                        self.assertAlmostEqual(value, replay["posterior"][key][stat], delta=1e-8)
                self.assertLessEqual(row["posterior"]["g"]["q975"], 1)
                self.assertGreaterEqual(row["posterior"]["delta"]["q025"], 0)


if __name__ == "__main__":
    unittest.main()
