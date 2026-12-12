#!/usr/bin/env python3
"""Canonical verification front door for cuscuton-cycles (V1-V4).

Runs all six self-contained LQC-Cuscuton verification modules in dependency
order, checks exit codes, parses every output JSON artifact, validates
verification/registry.json, and prints a concise summary table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
VERIFICATION_DIR = ROOT / "verification"
REGISTRY_PATH = VERIFICATION_DIR / "registry.json"


def load_registry() -> list[dict]:
    data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    modules = data.get("modules", [])
    assert len(modules) == 6, f"Expected 6 modules in registry.json, found {len(modules)}"
    orders = [m["order"] for m in modules]
    assert orders == sorted(orders) and orders == [1, 2, 3, 4, 5, 6], f"Bad module order: {orders}"
    return modules


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cuscuton-cycles verification suite.")
    parser.add_argument(
        "--only",
        type=str,
        default=None,
        help="Optional substring filter on module id or script filename.",
    )
    args = parser.parse_args()

    modules = load_registry()
    if args.only:
        modules = [
            m for m in modules
            if args.only in m["id"] or args.only in m["script"]
        ]
        assert modules, f"No modules matched filter --only={args.only!r}"

    results = []
    t_total_start = time.time()

    for m in modules:
        script_path = ROOT / m["script"]
        json_path = ROOT / m["output_json"]
        report_path = ROOT / m["report_ru"]

        assert script_path.exists(), f"Missing script: {script_path}"
        assert report_path.exists(), f"Missing report: {report_path}"

        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        dt = time.time() - t0
        if proc.returncode != 0:
            print(f"[FAIL] {m['id']} ({script_path.name}) exited with {proc.returncode}")
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            sys.exit(proc.returncode)

        assert json_path.exists(), f"Expected JSON output missing: {json_path}"
        parsed = json.loads(json_path.read_text(encoding="utf-8"))
        assert "model_status" in parsed, f"Invalid schema in {json_path.name}"

        results.append(
            {
                "id": m["id"],
                "script": script_path.name,
                "elapsed_s": round(dt, 2),
                "model_status": parsed["model_status"],
            }
        )
        print(f"[PASS] {m['id']:<26} {dt:6.2f}s  ({parsed['model_status']})")

    total_dt = time.time() - t_total_start
    print(f"\nVerified {len(results)}/{len(modules)} modules in {total_dt:.2f}s cleanly.")


if __name__ == "__main__":
    main()
