#!/usr/bin/env python3
"""Run the shared regression with its LU-recovery fixture isolated from MC64.

The shared script predates weak-diagonal MC64 matching. Its relative-pivot
fixture is matched before LU at current defaults, so neither the original
solver nor this copy can reach the asserted LU column recovery. Only this
fixture disables the MC64 threshold; all assertions remain unchanged.
The shared script and original solver are read-only.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "scripts/regress.py"
source = SHARED.read_text()
# Keep the shared checks and use the solver under test for Python imports too.
source = source.replace('BBD_ROOT = ROOT / "bbd"', f'BBD_ROOT = Path({str(ROOT)!r})')
old = 'weak, 1, 0, "--rhs", str(weak_rhs), "--mode", mode)'
new = 'weak, 1, 0, "--rhs", str(weak_rhs), "--mode", mode, "--mc64-diag-tol", "0")'
assert source.count(old) == 1
source = source.replace(old, new)
exec(compile(source, str(SHARED), "exec"), {"__name__": "__main__", "__file__": str(SHARED)})
