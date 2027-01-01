"""End-to-end CPU unit tests for `mosaic` CLI (`mosaic.cli`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mosaic import cli


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return path


def _make_synthetic_menu(tmp_path: Path, n_prompts: int = 20, n_samples: int = 16):
    """Build synthetic per-setting verdict/mode JSONLs exhibiting clear variety debt and mixing gains.

    Settings:
      - base  : 75% accuracy, 4 balanced modes (high variety, lower accuracy, quality 0.0)
      - tuned : 95% accuracy, collapsed to mode m0 only (high accuracy, low variety, quality 1.0)
      - rw    : 94% accuracy, 4 balanced modes, lower quality (0.20) -> wins on accuracy-only targets,
                fails >=75% quality retention (floor = 0.75)
      - mix_candidate: when quality retention >= 0.75 is active, mixing tuned + rw or tuned + base
                       beats every feasible single setting!
    """
    rng = np.random.default_rng(42)
    modes = ["m0", "m1", "m2", "m3"]

    def build_rows(acc_prob: float, mode_probs: list[float], quality_mean: float):
        rows = []
        for p in range(n_prompts):
            pid = f"p{p:03d}"
            for j in range(n_samples):
                ok = bool(rng.random() < acc_prob)
                mode = str(rng.choice(modes, p=mode_probs)) if ok else None
                rows.append(
                    {
                        "id": pid,
                        "j": j,
                        "correct": ok,
                        "mode": mode,
                        "pickscore": float(quality_mean + rng.normal(0.0, 0.02)),
                    }
                )
        return rows

    menu_dir = tmp_path / "menu"
    menu_dir.mkdir()
    _write_jsonl(menu_dir / "base.jsonl", build_rows(0.75, [0.25, 0.25, 0.25, 0.25], 20.0))
    _write_jsonl(menu_dir / "tuned.jsonl", build_rows(0.95, [0.97, 0.01, 0.01, 0.01], 21.0))
    _write_jsonl(menu_dir / "rw075.jsonl", build_rows(0.95, [0.25, 0.25, 0.25, 0.25], 20.2))
    return menu_dir


def test_mosaic_audit_paired_and_debt(tmp_path: Path):
    menu_dir = _make_synthetic_menu(tmp_path)
    out_json = tmp_path / "audit.json"
    rc = cli.main(
        [
            "audit",
            "--tuned",
            str(menu_dir / "tuned.jsonl"),
            "--base",
            str(menu_dir / "base.jsonl"),
            "--ks",
            "1,4,8",
            "--bootstrap",
            "200",
            "--seed",
            "0",
            "--out",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["n_prompts"] == 20
    assert report["ks"] == [1, 4, 8]
    # Tuned model is collapsed to 1 mode while base covers ~3.5+ modes at k=8 -> positive debt & collapse_k detected
    k8 = report["per_k"]["8"]
    assert k8["cov_at_k"]["tuned"] < k8["cov_at_k"]["base"]
    assert k8["variety_debt"]["all_prompts"]["debt"]["mean"] > 1.5
    assert k8["variety_debt"]["all_prompts"]["debt_pct"] > 40.0
    assert report["collapse_k"] is not None and report["collapse_k"] <= 4
    # Single-model audit also works cleanly
    rc_single = cli.main(["audit", "--tuned", str(menu_dir / "tuned.jsonl"), "--ks", "4,8", "--bootstrap", "0"])
    assert rc_single == 0


def test_mosaic_calibrate_accuracy_and_quality_constraints(tmp_path: Path):
    menu_dir = _make_synthetic_menu(tmp_path)
    out_acc = tmp_path / "recipe_acc.json"
    rc = cli.main(
        [
            "calibrate",
            "--menu-dir",
            str(menu_dir),
            "--tuned",
            "tuned",
            "--base",
            "base",
            "--k",
            "8",
            "--target-drop",
            "0.02",
            "--margin",
            "0.005",
            "--eval-halvings",
            "10",
            "--out",
            str(out_acc),
        ]
    )
    assert rc == 0
    rec_acc = json.loads(out_acc.read_text(encoding="utf-8"))
    assert rec_acc["feasible"] is True
    assert sum(rec_acc["recipe"]["shares"].values()) == 8
    # On accuracy-only target, rw075 meets accuracy floor and dramatically lifts Cov_8 over tuned
    assert rec_acc["recipe"]["cov_k"] > rec_acc["baselines"]["tuned"]["cov_k"] + 1.5
    assert rec_acc["heldout"]["n_halvings"] == 10
    assert rec_acc["heldout"]["cov_k"] > 2.5

    # Now enforce >=75% PickScore retention: rw075 alone (20.2 < 20.75) and base alone (20.0 < 20.75) are infeasible,
    # so MOSAIC must mix tuned with rw075/base and strictly beat the best feasible single setting (tuned alone)!
    out_qual = tmp_path / "recipe_qual.json"
    rc_q = cli.main(
        [
            "calibrate",
            "--setting",
            f"tuned={menu_dir / 'tuned.jsonl'}",
            "--setting",
            f"base={menu_dir / 'base.jsonl'}",
            "--setting",
            f"rw075={menu_dir / 'rw075.jsonl'}",
            "--k",
            "8",
            "--target-drop",
            "0.05",
            "--quality-retention",
            "0.75",
            "--out",
            str(out_qual),
        ]
    )
    assert rc_q == 0
    rec_q = json.loads(out_qual.read_text(encoding="utf-8"))
    assert rec_q["feasible"] is True
    assert len(rec_q["recipe"]["shares"]) >= 2, "Expected a multi-setting mix under >=75% quality retention"
    assert rec_q["recipe"]["cov_k"] > rec_q["baselines"]["best_single"]["cov_k"] + 0.5
    assert rec_q["recipe"]["quality"] >= rec_q["target_quality"] - 1e-9
