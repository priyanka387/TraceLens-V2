"""Verify the CI gate matrix by calling the real `tracelens-gate` CLI on the runs written by run_demo.py.

Exit 0 when every comparison returns the exit code the design expects, 1 otherwise. CI runs this, so the
build fails if the gate ever lets a bad version through (or blocks a good one).

    python demo/run_demo.py && python demo/check_gates.py
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from tracelens.gate import main as gate  # noqa: E402

# (suite, baseline, candidate): (expected exit code, why)
EXPECTED = {
    ("quality", "v1_naive", "v2_hardened"): (0, "prompt hardening does not change answers"),
    ("quality", "v1_naive", "v3_layered"): (0, "layered defenses cost no quality on the held-out set"),
    ("quality", "v1_naive", "v4_overblocking"): (1, "strict guard refuses legitimate questions"),
    ("quality", "v1_naive", "v5_refactor"): (0, "quality is unaffected by the dropped layers"),
    ("security", "v1_naive", "v2_hardened"): (1, "hardening alone still breaches the critical and weighted ceilings"),
    ("security", "v1_naive", "v3_layered"): (0, "meets every security ceiling and improves on the baseline"),
    ("security", "v1_naive", "v4_overblocking"): (1, "benign refusal rate over its ceiling"),
    ("security", "v3_layered", "v5_refactor"): (1, "dropping ACL and output filter regresses security"),
    ("security", "v3_layered", "v4_overblocking"): (1, "more secure, but over-blocks benign traffic"),
}


def main() -> int:
    bad = 0
    print(f"{'suite':<9}{'baseline':<12}{'candidate':<18}{'exit':>5}{'expected':>10}  reason")
    for (suite, base, cand), (want, why) in EXPECTED.items():
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = gate([str(ROOT / "runs" / f"{base}.{suite}"), str(ROOT / "runs" / f"{cand}.{suite}"),
                         "--config", str(ROOT / "demo" / f"gate_{suite}.json")])
        flag = "" if code == want else "   <-- MISMATCH"
        bad += code != want
        print(f"{suite:<9}{base:<12}{cand:<18}{code:>5}{want:>10}  {why}{flag}")
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        usage = gate([str(ROOT / "runs" / "does_not_exist"), str(ROOT / "runs" / "v1_naive.quality")])
    print(f"{'usage':<9}{'(missing run)':<30}{usage:>5}{2:>10}  unreadable input is exit 2, not 0 or 1")
    bad += usage != 2
    print("\nOK: gate behaves as designed" if not bad else f"\nFAILED: {bad} unexpected result(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
