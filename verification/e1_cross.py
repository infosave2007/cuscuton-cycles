#!/usr/bin/env python3
"""Change the physical screening scale in the V4 calibration and all E1 gates.

Independent ideal-fluid screen, not the temperature-matched V9 likelihood.
"""
import argparse
import json
from multiprocessing import get_context

import e1_region as region
from cuscuton_common import require

OUTPUT = region.OUTPUT.with_name("e1_cross.json")
SCALE = 0.08
NODES = [(15., 3., s) for s in (0.07, SCALE, 0.095)] + [(e, c, SCALE) for e, c in region.CORE]


def solve(coords):
    energy, coupling, s = coords
    grav, chi, _ = region.bridge.inputs()
    point, ref, settled = region.v8.solve_radiation_point(grav, chi, energy*1e15, coupling*1e-7,
                                                        x_s_over_xtoday=s)
    model = region.v7.Background(ref)
    trace, _ = model.full()
    row = region.local(point, ref, settled, model, trace)
    actual = float(ref["x_s"]/settled["x_today"])
    require(abs(actual/s-1) < 1e-5, "Missed the requested physical scale")
    base = region.turnaround(region.cycle_two(ref, s))
    # Re-initialize the canonical V5 ensemble on a different surface.
    other = region.turnaround(region.model_entry(model, 5.))
    row.update(scale=s, measured_scale=actual, V5=base, V5_at_5xs=other,
               passes=not row["local_failures"] and base["within_V5_limits"])
    print(coords, row["local_failures"], base["max_rms"], other["max_rms"], flush=True)
    return row


def compute(jobs):
    with get_context("spawn").Pool(jobs) as pool:
        rows = pool.map(solve, NODES, chunksize=1)
    return {"nodes": len(rows), "local_and_V5": sum(row["passes"] for row in rows),
            "also_at_5xs": sum(r["passes"] and r["V5_at_5xs"]["within_V5_limits"] for r in rows),
            "k_over_H_in": region.K_V5, "rows": rows,
            "scope": "Retuned V4 ideal-fluid nodes and V5 tests. Production integrals rescaled as in V8. "
                     "Not a posterior, not a continuum of allowed models."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    OUTPUT.write_text(json.dumps(compute(args.jobs), indent=2, allow_nan=False) + "\n")
