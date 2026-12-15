"""Offline permissions smoke test using synthetic values only; no teacher or task data."""

import runpy
import sys
from pathlib import Path

d = runpy.run_path(str(Path(__file__).resolve().parent / "worker.py"))
source = """import numpy as np
import math, statistics
class Check:
    def __init__(self):
        self.data = np.ones((3,2))
    def numerical_test(self):
        g = np.random.default_rng(101)
        x = g.normal(0,1,(4,4))
        x = x.T @ x + 0.1*np.eye(4)
        return np.linalg.solve(x,np.ones(4)), np.mean(x), np.percentile(x, 20), np.linalg.lstsq(x,np.ones(4),rcond=None)[0], statistics.mean([3,4])
check = Check().numerical_test()
"""
for invalid in [
    "import os",
    "open('foo')",
    "x.__class__",
    "import pathlib",
    "import sys",
    "from numpy import load",
]:
    try:
        d["validate"](invalid)
    except (ImportError, ValueError):
        continue
    raise ValueError("Bad static acceptance")
compiled = compile(d["validate"](source), "numeric_fixture", "exec", dont_inherit=True)
ns = {
    "__name__": "numeric_fixture",
    "__builtins__": {n: getattr(d["builtins"], n) for n in d["PRIMITIVES"]},
}
ns["__builtins__"]["__import__"] = d["safe_import"]


def audit(event, args):
    if event == "exec" and args[0] is compiled:
        return
    try:
        d["restrict"](event, args)
    except PermissionError:
        print("Blocked event", event, str(args[0])[:80])
        raise


d["restrict_process"](audit)
try:
    exec(compiled, ns)
    assert ns["check"][-1] == 3.5
    print("Numerical primitives OK; six forbidden operations rejected")
except Exception as exc:
    print("Numeric failure", type(exc).__name__, str(exc)[:150])
    sys.exit(1)
