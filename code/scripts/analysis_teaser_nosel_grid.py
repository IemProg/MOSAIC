"""Teaser left grid for the no-SEL menu (lead, 2026-10-30): the boat prompt (rule v3 candidate #6), shares = the held-out choice of the
1x menu (19 settings + prompt rewrites) on the OTHER fold of rule v2's cross-fit (fold seed 2026, 115 restricted prompts), tuned-accuracy
target. Tiles: plain settings seeds j = 0, 1, ... in menu order. Lists the (member, seed) tiles not yet rendered at 1024 px.
python scripts/analysis_teaser_nosel_grid.py [--id geneval_0064]  -> MOSAIC/figures/teaser_nosel_grid.json"""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--id", default="geneval_0064"); ap.add_argument("--extra", default=""); ap.add_argument("--out", default="teaser_nosel_grid.json")
a_ = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "analysis_teaser_rule_v2.py")).read()
argv0 = list(sys.argv); sys.argv = [os.path.join(HERE, "analysis_teaser_rule_v2.py"), "--k", "8"]
g = {"__file__": os.path.join(HERE, "analysis_teaser_rule_v2.py"), "__name__": "rule_lib"}
src = src.replace('"--ks", str(k)]', '"--ks", str(k)] + ["--extra", EXTRA_] * bool(EXTRA_)', 1); g["EXTRA_"] = a_.extra   # 1x menu members beyond pv1 (M5/M6)
exec(compile(src.split("rows = []")[0], "rule_v2(defs)", "exec"), g); sys.argv = argv0
gg = g["g"]
ids, acc1, rule_choose, L, k, folds, prov = g["ids"], g["acc1"], g["rule_choose"], g["L"], g["k"], g["folds"], g["prov"]
MENU1, fam_points = gg["MENU1"], gg["fam_points"]
p = ids.index(a_.id)
f = 0 if p in set(folds[0].tolist()) else 1
tr = folds[1 - f]
F = fam_points(MENU1, k, tr)
c, a, (mm, bb) = F[rule_choose(F, tr, acc1[L][tr].mean() - 0.02)]
shares = {m: int(b) for m, b in zip(mm, bb) if b}
tiles = [dict(member=m, j=j) for m in MENU1 for j in range(shares.get(m, 0))]
_ROOT = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(HERE, "..", "..")))
QT = json.load(open(os.path.join(gg.get("ROOT", _ROOT), "MOSAIC", "figures", "q1024_tiles.json")))
have = {(t["member"], t["id"], t.get("j")) for t in QT["tiles"]}
from mosaic.analyze import load_scores  # noqa
missing = [t for t in tiles if (t["member"], a_.id, t["j"]) not in have]
out = dict(id=a_.id, fold=f, shares=shares, expected_cov=float(c[p]), expected_acc=float(a[p]), tiles=tiles, missing_1024=missing,
           nfe_grid=1.0, extra=a_.extra, menu1=MENU1)
prov.stamp(out, __file__)
json.dump(out, open(os.path.join(_ROOT, "MOSAIC", "figures", a_.out), "w"), indent=1)
print(json.dumps(dict(shares=shares, missing=missing), indent=0))
