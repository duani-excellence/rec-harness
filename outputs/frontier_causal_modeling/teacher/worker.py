"""Review-gated, one-shot numeric worker. The child has no experiment archive or scores in scope."""

from __future__ import annotations

import ast
import builtins
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import statistics
import sys
from time import perf_counter
from types import SimpleNamespace

if __name__ == "__main__":
    os.environ.clear()
    os.environ.update(VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np

ROOT = Path(__file__).resolve().parent
MEMORY = 1536 * 1024 * 1024
NUMERIC = """
    abs absolute add all allclose amax amin any append arange argmax argmin argpartition argsort argwhere
    around array array_equal asarray ascontiguousarray atleast_1d atleast_2d average bool_ broadcast_to
    c_ ceil clip column_stack concatenate convolve copy corrcoef count_nonzero cov cross cumprod cumsum
    deg2rad diag diagflat diagonal diff divide dot e einsum empty empty_like exp exp2 expand_dims expm1
    eye finfo flatnonzero float16 float32 float64 floor floor_divide full full_like geomspace
    gradient greater hstack hypot identity inf inner int32 int64 interp isclose isfinite isinf isnan
    lexsort linspace log log10 log1p log2 logaddexp logspace logical_and logical_not logical_or
    matmul max maximum mean median meshgrid min minimum multiply nan nan_to_num nanmax nanmean nanmedian
    nanmin nanpercentile nanstd ndarray newaxis nonzero number ones ones_like outer pad partition
    percentile pi polyfit polyval power prod ptp quantile r_ rad2deg ravel repeat reshape roll round
    searchsorted select setdiff1d shape sign size sort split sqrt square squeeze stack std subtract sum
    take take_along_axis tanh tensordot tile transpose tril triu unique var vstack weighted where zeros
    zeros_like arccos arcsin arctan arctan2 cos sin tan sinh cosh logaddexp2
""".split()
LINALG = "solve lstsq pinv inv cholesky det slogdet norm matrix_rank eig eigvals eigh eigvalsh svd qr LinAlgError".split()
PRIMITIVES = """
    __build_class__ abs all any bool callable classmethod dict divmod enumerate Exception AssertionError
    ArithmeticError FloatingPointError IndexError KeyError NotImplementedError OverflowError RuntimeError
    StopIteration TypeError ValueError ZeroDivisionError filter float frozenset int isinstance iter len
    list map max min next pow range reversed round set slice sorted staticmethod str sum tuple zip
""".split()
FORBIDDEN = {
    "eval",
    "exec",
    "open",
    "input",
    "compile",
    "breakpoint",
    "print",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "type",
    "dir",
    "help",
    "object",
    "builtins",
    "memoryview",
    "super",
    "ctypes",
    "tofile",
    "dump",
    "dumps",
    "data",
    "base",
    "format",
    "format_map",
    "fromfile",
    "frombuffer",
    "load",
    "save",
    "savez",
    "savetxt",
    "memmap",
    "to_device",
    "setflags",
    "view",
    "strides",
    "resize",
    "byteswap",
    "tobytes",
    "f_globals",
    "f_locals",
    "gi_frame",
    "ag_frame",
    "cr_frame",
    "tb_frame",
    "f_back",
    "gi_code",
    "cr_code",
    "mro",
}


def seeded_rng(seed):
    if not isinstance(seed, (int, np.integer)):
        raise TypeError("Explicit integer seed required")
    return np.random.default_rng(int(seed))


def exports(module, words):
    return SimpleNamespace(**{w: getattr(module, w) for w in words if hasattr(module, w)})


def modules():
    arrays = exports(np, NUMERIC)
    arrays.linalg = exports(np.linalg, LINALG)
    arrays.random = SimpleNamespace(default_rng=seeded_rng)
    return {
        "numpy": arrays,
        "statistics": exports(statistics, statistics.__all__),
        "math": exports(math, [s for s in dir(math) if not s.startswith("_")]),
    }


ALLOWED = modules()
# Resolve NumPy lazy imports before the audit hook closes the process.
np.random.default_rng(0).random()
np.percentile(np.array([0.0, 1.0]), 20)
np.linalg.lstsq(np.eye(2), np.ones(2), rcond=None)


def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if (
        level
        or name not in ALLOWED
        or any(not isinstance(s, str) or s.startswith("_") for s in (fromlist or ()))
    ):
        raise ImportError("Module outside numeric import set")
    return ALLOWED[name]


def validate(source):
    if not source or len(source.encode()) > 128000:
        raise ValueError("Unexpected source length")
    tree = ast.parse(source, filename="teacher_model.py")
    if sum(1 for _ in ast.walk(tree)) > 40000:
        raise ValueError("Source node limit exceeded")
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.With,
                ast.AsyncWith,
                ast.AsyncFor,
                ast.AsyncFunctionDef,
                ast.Await,
                ast.Global,
                ast.Nonlocal,
                ast.Match,
            ),
        ):
            raise ValueError(f"Unsupported syntax at line {node.lineno}")
        if isinstance(node, ast.Name) and (
            "__" in node.id
            or node.id in FORBIDDEN - {"data", "base", "view", "type", "format", "load", "save"}
        ):
            raise ValueError(f"Unavailable name at line {node.lineno}")
        if (
            isinstance(node, ast.Attribute)
            and ("__" in node.attr or node.attr in FORBIDDEN)
            and not (
                isinstance(node.value, ast.Name)
                and node.value.id == "self"
                and node.attr in {"data", "base", "view"}
            )
        ):
            raise ValueError(f"Unavailable attribute at line {node.lineno}: {node.attr}")
        if isinstance(node, ast.ClassDef) and (node.bases or node.keywords):
            raise ValueError("Class inheritance is not supported")
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if ("__" in node.name and node.name != "__init__") or any(
                not isinstance(d, ast.Name) or d.id not in ("classmethod", "staticmethod")
                for d in node.decorator_list
            ):
                raise ValueError(f"Unsupported declaration on line {node.lineno}")
        if isinstance(node, ast.Import):
            if any(a.name not in ALLOWED for a in node.names):
                raise ImportError("Only numeric imports are enabled")
        if isinstance(node, ast.ImportFrom):
            if (
                node.level
                or node.module not in ALLOWED
                or any(
                    a.name.startswith("_") or not hasattr(ALLOWED[node.module], a.name)
                    for a in node.names
                )
            ):
                raise ImportError("Unavailable numeric member")
    return tree


def restrict(event, args):
    # CPython audit hook supplements the reviewed, hash-locked source and capability namespace.
    if event in {
        "open",
        "compile",
        "exec",
        "import",
        "builtins.input",
        "sys.settrace",
        "sys.setprofile",
        "sys._getframe",
        "resource.setrlimit",
        "sys.addaudithook",
    } or event.startswith(
        ("socket.", "os.", "subprocess.", "ctypes.", "shutil.", "pathlib.", "winreg.", "pickle.")
    ):
        raise PermissionError("External operation is unavailable in the numeric worker")


def enforce_rss(signum, frame):
    scale = 1 if sys.platform == "darwin" else 1024
    if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale > MEMORY:
        os._exit(79)


def restrict_process(audit):
    for key, threshold in [
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_CPU, 60),
        (resource.RLIMIT_FSIZE, 0),
    ]:
        resource.setrlimit(key, (threshold, threshold))
    # Darwin does not honor RLIMIT_DATA. Poll resident memory on user CPU time as a fallback.
    if sys.platform != "darwin":
        resource.setrlimit(resource.RLIMIT_DATA, (MEMORY, MEMORY))
    signal.signal(signal.SIGVTALRM, enforce_rss)
    signal.setitimer(signal.ITIMER_VIRTUAL, 0.1, 0.1)
    signal.alarm(120)
    sys.addaudithook(audit)


def as_float(value, minimum):
    if isinstance(value, (str, bytes, list, dict, type(None))):
        raise TypeError("Numeric output required")
    result = float(value)
    if not math.isfinite(result) or not minimum <= result <= 1:
        raise ValueError("Prediction out of range")
    return result


def diagnostic(model, state, plan):
    """Trace a numerical teacher's internal sample predictions without changing its code."""
    f = model._roll(deepcopy(state), deepcopy(plan))
    if f.shape != (32, 10) or not np.all(np.isfinite(f)):
        raise ValueError("Unexpected reduced-order prediction dimensions")
    s, t = model._gates(f)
    if s.shape != (32, 192) or t.shape != (32, 192):
        raise ValueError("Unexpected threshold-hypothesis dimensions")
    w = model.weight
    p = as_float(model.predict(deepcopy(state), deepcopy(plan)), 0)
    return {
        "p": p,
        "features_median": np.median(f, axis=0).tolist(),
        "features_samples": f.tolist(),
        "survival": as_float(np.mean(s, axis=0) @ w, 0),
        "finish": as_float(np.mean(t, axis=0) @ w, 0),
        "joint_before_probability_floor": as_float(np.mean(s * t, axis=0) @ w, 0),
    }


def evaluate(env, request):
    mode = request["mode"]
    training = request["training_data"]
    candidates = request["candidates"]
    if mode == "select":
        start = perf_counter()
        count = request["count"]
        indices = list(env["select_experiments"](training, candidates, count))
        if (
            len(indices) != count
            or any(
                not isinstance(i, (int, np.integer))
                or isinstance(i, bool)
                or not 0 <= i < len(candidates)
                for i in indices
            )
            or len(set(indices)) != count
        ):
            raise ValueError("Invalid experiment index list")
        return dict(
            result=[int(i) for i in indices], fit_seconds=0.0, infer_seconds=perf_counter() - start
        )
    if mode not in {"predict", "diagnostic"}:
        raise ValueError("Unknown operation")
    start = perf_counter()
    model = env["TaskModel"]()
    model.fit(training)
    fit = perf_counter() - start
    start = perf_counter()
    rows = []
    for candidate in candidates:
        state, plans = candidate["state"], candidate["plans"]
        if len(plans) < 2:
            raise ValueError("At least a reference and an alternative are required")
        if mode == "diagnostic":
            rows.append([diagnostic(model, state, plan) for plan in plans])
            continue
        p = [as_float(model.predict(deepcopy(state), deepcopy(plan)), 0) for plan in plans]
        effects = [0.0] + [
            as_float(model.predict_effect(deepcopy(state), deepcopy(plans[0]), deepcopy(plan)), -1)
            for plan in plans[1:]
        ]
        rows.append(dict(p=p, effect=effects))
    return dict(result=rows, fit_seconds=fit, infer_seconds=perf_counter() - start)


def main():
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise RuntimeError("Use project Python -I -B worker.py")
    raw = sys.stdin.buffer.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("Request cannot exceed 32 MiB")
    request = json.loads(raw)
    bundle = ROOT / "bundle"
    review = json.loads((ROOT / "review.json").read_bytes())
    source = (bundle / "model.py").read_bytes()
    if (
        review.get("approved") is not True
        or review["source_sha256"] != hashlib.sha256(source).hexdigest()
    ):
        raise RuntimeError("Reviewed candidate required")
    encoded = json.loads((bundle / "output.json").read_bytes())["model_source"]
    if encoded.encode() != source:
        raise ValueError("Source and raw teacher output differ")
    program = compile(validate(encoded), "teacher_model.py", "exec", dont_inherit=True)
    ns = {
        "__name__": "teacher_model",
        "__builtins__": {n: getattr(builtins, n) for n in PRIMITIVES},
    }
    ns["__builtins__"]["__import__"] = safe_import

    # The initial vetted code object may execute exactly once, then dynamic code remains denied.
    def audit(event, args):
        if event == "exec" and len(args) == 1 and args[0] is program:
            return
        restrict(event, args)

    restrict_process(audit)
    exec(program, ns)
    answer = evaluate(ns, request)
    print(json.dumps(answer, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        tb = exc.__traceback__
        sites = []
        while tb:
            sites.append([tb.tb_frame.f_code.co_name, tb.tb_lineno])
            tb = tb.tb_next
        print(
            json.dumps(dict(error=type(exc).__name__, problem=str(exc)[:300], locations=sites)),
            file=sys.stderr,
        )
        sys.exit(1)
