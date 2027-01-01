import numpy as np
def relpos(a, b, thr=0.1):
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2]); cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    da = np.array([abs(a[2] - a[0]), abs(a[3] - a[1])]); db = np.array([abs(b[2] - b[0]), abs(b[3] - b[1])])
    off = ca - cb
    rev = np.maximum(np.abs(off) - thr * (da + db), 0) * np.sign(off)
    if np.all(np.abs(rev) < 1e-3):
        return "overlap"
    dx, dy = rev / np.linalg.norm(off)
    s = []
    if dx < -0.5: s.append("left of")
    if dx > 0.5: s.append("right of")
    if dy < -0.5: s.append("above")
    if dy > 0.5: s.append("below")
    return "+".join(sorted(s)) or "overlap"


def area(b):
    return max(b[2] - b[0], 0) * max(b[3] - b[1], 0)


def my_layout(meta, row):
    named = list(dict.fromkeys(r["class"] for r in meta.get("include", [])))
    dets = row.get("dets", {})
    if not named or not all(c in dets and dets[c] for c in named):
        return None
    if len(named) >= 2:
        a, b = dets[named[0]][0], dets[named[1]][0]
        r = area(a) / max(area(b), 1e-6)
        return relpos(a, b) + "|" + ("<0.5" if r < 0.5 else (">2" if r > 2 else "0.5-2"))
    a = dets[named[0]][0]
    cx, cy = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    fr = area(a) / (512 * 512)
    return f"{min(int(3 * cx / 512), 2)}{min(int(3 * cy / 512), 2)}|" + ("<0.1" if fr < 0.1 else (">0.35" if fr > 0.35 else "0.1-0.35"))


