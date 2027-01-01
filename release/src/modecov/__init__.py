"""ModeCov: correct-mode coverage@k, a benchmark for diversity collapse of reward-tuned text-to-image models.

    from modecov import evaluate, evaluate_verdicts
    res = evaluate({"geneval_0005": ["a.png", ...], ...}, prompts="geneval150", verifier="softtifa")

See README.md for the protocol, the verifiers and the leaderboard.
"""
__version__ = "0.1.0"

from .api import TAU_DINO, TAU_OCR, evaluate, evaluate_verdicts, mode_counts_per_prompt  # noqa: E402,F401
