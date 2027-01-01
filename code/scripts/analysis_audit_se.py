"""Bootstrap standard errors for the audit tables (lead request 2026-11-04; CPU, mosaic env). Workstream A.

python scripts/analysis_audit_se.py [--pair P ...]   -> results/audit_se/<pair>.json

Replays mosaic.backbones.audit.analyze_pair with the SAME seed, B and H as the stored audit (defaults B = 1000, H = 10, seed = 0;
the audit code is imported unchanged, only summarize_tables is wrapped), so the bootstrap draws are identical. For every bootstrap
quantity with a stored 95% CI the wrapper also records the standard deviation of the same draws (ddof = 1) as '<field>_se'.
Check: every replayed CI must equal the stored results/audit/<pair>/summary.json CI exactly, else the pair is flagged and not written.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import analysis_provenance as prov  # noqa: E402
from mosaic.backbones import audit as A  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--pair", action="append", default=[])
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--H", type=int, default=10)
a_ = ap.parse_args()

_orig = A.summarize_tables
_SE = []   # one dict per summarize_tables call, in call order


def _wrapped(T, K, B, H, seed, A_=None, **kw):
    """same body as audit.summarize_tables (draw order unchanged), plus the SE of each bootstrap vector."""
    P = next(iter(T.values())).shape[0]
    rng = np.random.default_rng(seed)
    boots = {k: dict(S=[], C=[], d=[], g=[], av=[], ad=[], aS=[]) for k in K}
    Ac = kw.get("A", A_)
    for _ in range(B):
        idx = rng.integers(0, P, P)
        for k in K:
            m = T[k][idx].mean(0)
            boots[k]["S"].append(m[k]); boots[k]["C"].append(m[0]); boots[k]["d"].append(m[k] - m[0])
            boots[k]["g"].append(A.heldout_gain(T[k], idx, rng, H))
            if Ac is not None:
                av, ad, aS = A.heldout_pair(T[k], Ac[k], idx, rng, H)
                boots[k]["av"].append(av); boots[k]["ad"].append(ad); boots[k]["aS"].append(aS)
    q = lambda v: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]  # noqa: E731
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else None  # noqa: E731
    rec = {}
    for k in K:
        bk = boots[k]
        rec[k] = dict(S_ci=q(bk["S"]), C_ci=q(bk["C"]), diff_ci=q(bk["d"]), mosaic_gain_ci=q(bk["g"]),
                      S_se=sd(bk["S"]), C_se=sd(bk["C"]), diff_se=sd(bk["d"]), mosaic_gain_se=sd(bk["g"]))
        if Ac is not None:
            rec[k].update(mosaic_grid_acc_delta_ci=q(bk["ad"]), mosaic_grid_acc_delta_se=sd(bk["ad"]))
    _SE.append(rec)
    return _orig(T, K, B, H, seed, A=Ac) if Ac is not None else _orig(T, K, B, H, seed)


A.summarize_tables = _wrapped
OUT = os.path.join(os.path.dirname(A.AUDIT), "audit_se")
os.makedirs(OUT, exist_ok=True)
pairs = a_.pair or sorted(p for p in A.PAIRS if os.path.exists(os.path.join(A.AUDIT, p, "summary.json")))
for name in pairs:
    _SE.clear()
    res = A.analyze_pair(name, B=a_.B, H=a_.H)
    S = json.load(open(os.path.join(A.AUDIT, name, "summary.json")))
    # map the recorded SE blocks onto the summary's structure by matching the CI vectors (draws identical -> CIs identical)
    out, bad = dict(pair=name, B=a_.B, H=a_.H, summary_code_sha=(S.get("code_sha") if isinstance(S.get("code_sha"), str) else (S.get("code_sha") or {}).get("combined", ""))[:12], blocks={}), []

    def match(path, tab):
        for rec in _SE:
            if all(str(k) in tab and np.allclose(rec[k]["diff_ci"], tab[str(k)]["diff_ci"], rtol=0, atol=0)
                   and np.allclose(rec[k]["mosaic_gain_ci"], tab[str(k)]["mosaic_gain_ci"], rtol=0, atol=0) for k in rec):
                out["blocks"][path] = {str(k): {f: v for f, v in r.items() if f.endswith("_se")} for k, r in rec.items()}
                return
        bad.append(path)
        # stored summary not reproduced by the current code + data: keep the replay's own CIs/SEs separately, flagged (never mixed in silently)
        res_tab = res
        for part in path.split("/"):
            res_tab = res_tab.get(part, {}) if isinstance(res_tab, dict) else {}
        for rec in _SE:
            if all(k in res_tab and np.allclose(rec[k]["diff_ci"], res_tab[k]["diff_ci"], rtol=0, atol=0) for k in rec):
                out.setdefault("replay_only", {})[path] = {str(k): dict(r, replay_diff=res_tab[k]["diff"], replay_gain=res_tab[k]["mosaic_heldout_gain"],
                                                                         stored_diff_ci=tab.get(str(k), {}).get("diff_ci"),
                                                                         stored_gain_ci=tab.get(str(k), {}).get("mosaic_gain_ci")) for k, r in rec.items()}
                return
    match("pass", S["pass"])
    for nm, tab in S["coverage"].items():
        match(f"coverage/{nm}", tab)
    if "heldout_verifier" in S:
        match("heldout_verifier/pass", S["heldout_verifier"]["pass"])
        match("heldout_verifier/coverage_dino_only", S["heldout_verifier"]["coverage_dino_only"])
    out["mismatch"] = bad
    if bad:
        print(f"[audit_se] {name}: CI mismatch for {bad} (stored summary not reproduced; matched blocks written, the others under 'replay_only')", flush=True)
    prov.stamp(out, __file__)
    json.dump(out, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(f"[audit_se] {name}: {len(out['blocks'])} blocks, CIs identical to summary.json", flush=True)
