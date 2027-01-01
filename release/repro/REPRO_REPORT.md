# Audit reproducibility check (tolerance 0) — 2026-10-26 11:02

Package code_sha f1eff9ba4509, vendored core code_sha 19deadaca4c0, modes.yaml 38979f68c961, audit PROTOCOL.md b74a44dc2941.
Command: `MOSAIC_ROOT=<project> python tools/reproduce_audit.py` (B, H from each summary's recorded command).

| pair | B / H | summary created | (a) vendored audit code: leaves / mismatches | (b) public API: leaves / mismatches | code changed since summary |
|---|---|---|---|---|---|
| sd35-geneval-kl | 1000 / 10 | 2026-10-26 10:51 | 1694 / 0 (EXACT) | 1642 / 0 (EXACT) | no |
| sd35-geneval-nokl | 1000 / 10 | 2026-10-26 10:53 | 1694 / 0 (EXACT) | 1642 / 0 (EXACT) | no |
| sd35-ocr-kl | 1000 / 10 | 2026-10-26 10:56 | 1177 / 0 (EXACT) | 1126 / 0 (EXACT) | no |
