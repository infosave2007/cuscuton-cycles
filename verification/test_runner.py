"""Regression policy and artifact routing; no physics integrations required."""

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import run_verification as runner
else:
    import run_verification as runner


class TestComparisonPolicy(unittest.TestCase):
    def test_non_finite_inputs_fail_even_in_diagnostics(self):
        for key in ("r", "wronskian_err", "elapsed_seconds"):
            for bad in (math.inf, -math.inf, math.nan):
                for a, b in ((1e-9, bad), (bad, 1e-9), (bad, bad)):
                    with self.subTest(key=key, a=a, b=b):
                        self.assertTrue(runner.compare_with_reference({key: a}, {key: b}))

    def test_exact_types_and_counters(self):
        for a, b in ((85, 84), (1, True), (85, 85.0), (None, 1.0)):
            self.assertTrue(runner.compare_with_reference([a], [b]))
        self.assertTrue(
            runner.compare_with_reference({"step_convergence_diff": None}, {"step_convergence_diff": 1e-8})
        )

    def test_diagnostics_are_bounded_not_ignored(self):
        ref = {"modes": [{"wronskian_err": 1e-12}]}
        self.assertFalse(runner.compare_with_reference(ref, {"modes": [{"wronskian_err": 5e-7}]}))
        for val in (-1e-12, 1e-6, 1.0, None, "bad"):
            diffs = runner.compare_with_reference(ref, {"modes": [{"wronskian_err": val}]})
            self.assertIn("modes[0].wronskian_err", diffs[0])
        self.assertTrue(runner.compare_with_reference({"other_err": 1e-12}, {"other_err": 1e-5}))
        self.assertFalse(runner.compare_with_reference({"elapsed_seconds": 10.0}, {"elapsed_seconds": 20.0}))

    def test_invalid_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "artifact.json"
            for literal in ("Infinity", "-Infinity", "NaN", "1e400", '{"x": 1, "x": 2}'):
                p.write_text('{"data": ' + literal + "}", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "Invalid JSON"):
                    runner.read_json(p)


class TestRunner(unittest.TestCase):
    def test_registry_pairings_and_order(self):
        for field in ("id", "order", "script", "output_json", "report_ru"):
            data = runner.read_json(runner.REGISTRY_PATH)
            modules = data["modules"]
            modules[1][field] = modules[0][field]
            with (
                self.subTest(field=field),
                patch.object(runner, "read_json", return_value=data),
                self.assertRaises(RuntimeError),
            ):
                runner.load_registry()

    def test_missing_tests_are_an_error(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "VERIFICATION_DIR", Path(tmp)),
            self.assertRaisesRegex(RuntimeError, "Missing unit tests"),
        ):
            runner.run_unit_tests({})

    def test_missing_upstream_is_an_error(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "VERIFICATION_DIR", Path(tmp)),
            self.assertRaisesRegex(RuntimeError, "v2_complete"),
        ):
            runner.run_modules([runner.load_registry()[4]], Path(tmp), {}, check_regression=False)

    def test_v8_requires_both_upstreams(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, "VERIFICATION_DIR", Path(tmp)):
            v4 = Path(tmp) / "research_lqc_cuscuton_v4_hot_big_bang.json"
            v4.write_text(json.dumps({"model_status": "fixture", runner.MODULE_SECTIONS["v4_hot_big_bang"]: {"n": 1}}))
            with self.assertRaisesRegex(RuntimeError, "v7_origin_structure"):
                runner.run_modules([runner.load_registry()[9]], Path(tmp), {}, check_regression=False)


class TestStagedPublication(unittest.TestCase):
    """Run tiny stand-in subprocesses with the same routing contract as the solvers."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.destination = root / "external"
        self.destination.mkdir()
        self.modules = runner.load_registry()[:2]
        self.scripts = []
        self.refs = []
        self.outputs = []
        for module in self.modules:
            script = root / module["script"]
            report = root / module["report_ru"]
            for file in (script, report):
                file.parent.mkdir(exist_ok=True)
                file.touch()
            ref = root / module["output_json"]
            section = runner.MODULE_SECTIONS[module["id"]]
            data = json.dumps({"model_status": "fixture", section: {"num_bounces": 85}})
            ref.write_text(data, encoding="utf-8")
            script.write_text(
                "import os, sys, pathlib\n"
                f"if sys.flags.optimize != {sys.flags.optimize}: raise RuntimeError('lost -O')\n"
                f"(pathlib.Path(os.environ['CUSCUTON_OUTPUT_DIR']) / {ref.name!r}).write_text({data!r})\n",
                encoding="utf-8",
            )
            result = self.destination / ref.name
            result.write_text("stale", encoding="utf-8")
            self.outputs.append(result)
            self.refs.append(ref)
            self.scripts.append(script)
        contexts = contextlib.ExitStack()
        self.addCleanup(contexts.close)
        contexts.enter_context(patch.object(runner, "ROOT", root))
        contexts.enter_context(patch.object(runner, "load_registry", return_value=self.modules))
        contexts.enter_context(patch.dict(os.environ, CUSCUTON_OUTPUT_DIR=str(self.destination)))
        contexts.enter_context(contextlib.redirect_stdout(io.StringIO()))

    def invoke(self, *args):
        with patch.object(sys, "argv", ["run_verification.py", "--only", "v1", *args]):
            runner.main()

    def test_check_does_not_publish(self):
        self.invoke("--check")
        self.assertEqual([p.read_text() for p in self.outputs], ["stale", "stale"])

    def test_write_reads_fresh_outputs_and_honors_destination(self):
        self.invoke()
        for ref, output in zip(self.refs, self.outputs):
            self.assertEqual(output.read_text(), ref.read_text())

    def test_no_partial_publication_after_missing_output(self):
        self.scripts[1].write_text("# success without output\n")
        with self.assertRaisesRegex(RuntimeError, "artifact"):
            self.invoke()
        self.assertEqual([p.read_text() for p in self.outputs], ["stale", "stale"])

    def test_wrong_module_artifact_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Missing v1b"):
            runner.read_artifact(self.refs[0], self.modules[1]["id"])
