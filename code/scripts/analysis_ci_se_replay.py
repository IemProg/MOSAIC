"""Bootstrap SE for CIs stored by another workstream's script, by replaying it (lead request 2026-11-04; CPU). Workstream A.

python scripts/analysis_ci_se_replay.py --module mosaic.metrics.modes_robustness --name modes_robustness_geneval -- --B 1000 --verifier geneval

Runs the module's main() unchanged (its own --out is redirected to results/se_sidecars/replay/<name>/, so the owner's files are never
written) with numpy.quantile / numpy.nanquantile wrapped: every time a 2.5% (or [2.5%, 97.5%]) quantile of a 1-D vector is taken,
the wrapper also stores (lo, hi, SD of the same vector, ddof = 1). Afterwards every [*, lo, hi] / [lo, hi] CI in the replayed summary is
matched exactly (same draws -> same floats) to a stored vector, and the replayed summary is compared with the owner's summary: they must
be identical (except provenance fields), else nothing is written. Output: results/se_sidecars/<name>.json = {json path of the CI: se}.
"""
import argparse
import importlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic.paths import RESULTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--module", default="", help="importable module with main(argv)")
ap.add_argument("--script", default="", help="or: a script path run as __main__ (sys.argv set)")
ap.add_argument("--name", required=True)
ap.add_argument("--owner_summary", required=True, help="the owner's summary json to compare with (path)")
ap.add_argument("--summary_name", default="summary.json", help="file name the module writes into --out")
a_, rest = ap.parse_known_args()
rest = [x for x in rest if x != "--"]
STASH = {}
_q, _nq = np.quantile, np.nanquantile


def _rec(fn):
    def w(a, q, *args, **kw):
        r = fn(a, q, *args, **kw)
        try:
            x = np.asarray(a, float)
            qq = np.atleast_1d(np.asarray(q, float))
            if x.ndim == 1 and x.size > 1 and np.any(np.isclose(qq, 0.025)) or (x.ndim == 1 and x.size > 1 and np.any(np.isclose(qq, 0.975))):
                lo, hi = float(fn(x, 0.025)), float(fn(x, 0.975))
                xs = x[~np.isnan(x)] if fn is _nq else x
                STASH[(lo, hi)] = float(np.std(xs, ddof=1))
        except Exception:
            pass
        return r
    return w


np.quantile, np.nanquantile = _rec(_q), _rec(_nq)
od = os.path.join(RESULTS, "se_sidecars", "replay", a_.name)
os.makedirs(od, exist_ok=True)
mod = importlib.import_module(a_.module) if a_.module else None


class _Fut:
    def __init__(self, v):
        self._v = v

    def result(self):
        return self._v


class SerialExec:   # in-process executor so the wrapped quantiles see every bootstrap vector (results do not depend on the pool)
    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, *its, **kw):
        return [fn(*x) for x in zip(*its)]

    def submit(self, fn, *a, **k):
        return _Fut(fn(*a, **k))


if mod is not None and hasattr(mod, "ProcessPoolExecutor"):
    mod.ProcessPoolExecutor = SerialExec
argv = rest + ["--out", od]
if mod is None:
    import runpy
    import concurrent.futures as _cf
    _cf.ProcessPoolExecutor = SerialExec
    sys.argv = [a_.script] + argv
    runpy.run_path(a_.script, run_name="__main__")
else:
    try:
        mod.main(argv)
    except TypeError:
        sys.argv = [a_.module] + argv
        mod.main()
np.quantile, np.nanquantile = _q, _nq
R = json.load(open(os.path.join(od, a_.summary_name)))
O = json.load(open(a_.owner_summary))
SKIP = {"code_sha", "code_files", "command", "created", "provenance", "git_head", "workers"}


def same(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        ks = (set(x) | set(y)) - SKIP
        return all(same(x.get(k), y.get(k), f"{path}/{k}") for k in ks)
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(same(a, b, f"{path}[{i}]") for i, (a, b) in enumerate(zip(x, y)))
    if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
        return True
    if x != y:
        DIFF.append(path)
    return x == y


DIFF = []
ok = same(R, O)
if not ok:
    print(f"[se_replay] {a_.name}: replay differs from the owner's summary at {DIFF[:10]} ... ({len(DIFF)} paths): NOT written")
    sys.exit(1)
SE, miss = {}, []


def walk(x, path):
    if isinstance(x, dict):
        for k, v in x.items():
            walk(v, f"{path}/{k}")
    elif isinstance(x, list):
        nums = [v for v in x if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(x) in (2, 3) and len(nums) == len(x):
            lo, hi = (x[0], x[1]) if len(x) == 2 else (x[1], x[2])
            if (lo, hi) in STASH:
                SE[path] = STASH[(lo, hi)]
            elif path.endswith("_ci") or len(x) == 3:
                miss.append(path)
        else:
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")


walk(O, "")
out = dict(name=a_.name, module=a_.module or a_.script, owner_summary=os.path.relpath(a_.owner_summary, RESULTS), args=rest, se=SE, unmatched_ci_like=miss)
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(RESULTS, "se_sidecars", f"{a_.name}.json"), "w"), indent=1)
print(f"[se_replay] {a_.name}: replay identical to the owner's summary; {len(SE)} CIs with SE; {len(miss)} CI-like vectors unmatched")
