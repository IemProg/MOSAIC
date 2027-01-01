"""Provenance + supersession checks for workstream A generators (PLAN_v3 §6 correctness rule).

stamp(d, script_file)       -> adds d["code_sha"] (sha256 of the script + every mosaic/*.py, and a combined sha) and
                               d["command"] (exact argv) to a summary dict.
superseded_paths()          -> set of path fragments listed in results/SUPERSEDED.md (any token containing 'results/').
check_summary(path)         -> (ok, reasons): flags a summary.json that has no code_sha or whose path is superseded.
guard(paths, strict=False)  -> prints a flag per bad input; raises SystemExit if strict and any input is bad.
"""
import glob
import hashlib
import json
import os
import re
import sys

ROOT = os.environ.get("MOSAIC_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CODE = os.path.join(ROOT, "code")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def code_sha(script_file, extra=()):
    files = [os.path.abspath(script_file)] + sorted(glob.glob(os.path.join(CODE, "mosaic", "*.py"))) + list(extra)
    per = {os.path.relpath(f, ROOT): _sha(f) for f in files if os.path.exists(f)}
    comb = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(per.items())).encode()).hexdigest()
    return dict(combined=comb, files=per)


def stamp(d, script_file, extra=()):
    d["code_sha"] = code_sha(script_file, extra)
    d["command"] = " ".join([os.path.basename(sys.executable)] + sys.argv)
    return d


def _expand(tok):
    """results/a/{x,y}/b_{p,q} -> all combinations (any number of brace groups)."""
    m = re.match(r"(.*?)\{([^}]*)\}(.*)", tok)
    if not m:
        return [tok]
    return [x for part in m.group(2).split(",") for x in _expand(m.group(1) + part.strip() + m.group(3))]


def superseded_entries():
    """-> list of (path pattern, entry time as epoch or None). Patterns may contain shell wildcards. A line without its own
    timestamp inherits the latest '## ... YYYY-MM-DD HH:MM' heading above it. A file is superseded only if it is OLDER than its
    entry (re-runs on fixed code keep the same name but postdate the entry)."""
    import datetime
    p = os.path.join(ROOT, "results", "SUPERSEDED.md")
    if not os.path.exists(p):
        return []
    out, section_when = [], None

    def when_of(line):
        tm = re.search(r"(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2})", line)
        return datetime.datetime.strptime(" ".join(tm.groups()), "%Y-%m-%d %H:%M").timestamp() if tm else None
    for line in open(p):
        if line.startswith("#"):
            section_when = when_of(line) or section_when
            continue
        when = when_of(line) or section_when
        for tok in re.findall(r"`?(results/[^\s`|;)]+)`?", line):
            for t in _expand(tok.rstrip(".,")):
                out.append((t.rstrip("/."), when))
    return out


def superseded_paths():
    return {t for t, _ in superseded_entries()}


def is_superseded(path):
    import fnmatch
    rel = os.path.relpath(os.path.abspath(path), ROOT)
    mt = os.path.getmtime(path) if os.path.exists(path) else None
    for pat, when in superseded_entries():
        if os.path.isdir(path) and fnmatch.fnmatch(rel, os.path.dirname(pat)):
            # directory given (analysis scripts pass run dirs): judge the listed file inside it by its own age
            f = os.path.join(path, os.path.basename(pat))
            if os.path.exists(f) and (when is None or os.path.getmtime(f) < when):
                return True
            continue
        hit = rel.startswith(pat) or pat in rel or fnmatch.fnmatch(rel, pat)
        if hit and (when is None or mt is None or mt < when):
            return True
    return False


def check_summary(path, need_sha=True):
    reasons = []
    if is_superseded(path):
        reasons.append("listed in results/SUPERSEDED.md")
    if need_sha and path.endswith(".json") and os.path.exists(path):
        try:
            d = json.load(open(path))
            if "code_sha" not in d:
                reasons.append("no code_sha")
        except Exception as e:  # noqa: BLE001
            reasons.append(f"unreadable ({e})")
    return (not reasons), reasons


def guard(paths, strict=False, need_sha=True):
    bad = {}
    for p in paths:
        ok, why = check_summary(p, need_sha)
        if not ok:
            bad[p] = why
            print(f"[provenance] FLAG {os.path.relpath(p, ROOT)}: {'; '.join(why)}", flush=True)
    if strict and bad:
        raise SystemExit(f"[provenance] refusing: {len(bad)} flagged input(s)")
    return bad
