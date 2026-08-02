#!/usr/bin/env python3
"""
Freeze the bit-identical nose regression fixture.

RUN THIS FROM THE PRE-REFACTOR BASELINE COMMIT, ONCE. The whole value of the
fixture is that it was recorded before the refactor existed; re-freezing it
afterwards to make a failing test pass converts the guard rail into a rubber
stamp. _self_test_nose_regression's own failure message says the same thing.

    RHINO_SKIP_ENV_SETUP=1 python3 tests/freeze_nose_baseline.py

Legitimate reasons to re-freeze are narrow and each needs a note in the commit
message: an intentional, reviewed change to nose behaviour, or a change to the
synthetic fixtures themselves. "The test went red" is not one of them.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2                      # noqa: E402
import numpy as np              # noqa: E402

import filler_sim               # noqa: E402


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ).stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    out_path = filler_sim.NOSE_REGRESSION_FIXTURE
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print("Running the full nose sweep against the current working tree ...")
    digests = filler_sim.compute_nose_regression_digests(full=True)

    payload = {
        # Recorded so a future mismatch can be attributed. A different numpy or
        # OpenCV build can legitimately change the last bit of a cubic
        # interpolation; when that happens the honest move is to say so here,
        # not to quietly widen the comparison to a tolerance.
        "recorded_from_commit": _git_head(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "n_cases": len(digests),
        "cases": digests,
    }
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")

    print(f"Froze {len(digests)} cases -> {out_path}")
    print(f"  commit {payload['recorded_from_commit']}")
    print(f"  numpy {payload['numpy']}, opencv {payload['opencv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
