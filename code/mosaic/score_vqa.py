"""VLM scorers with Qwen3-VL-8B-Instruct (the GenEval2 official judge), mosaic env.

python -m mosaic.score_vqa --family sd35m --members base,geneval_kl --bench geneval2 --task soft_tifa
python -m mosaic.score_vqa ... --bench geneval200 --task background
python -m mosaic.score_vqa ... --bench drawbench_flowgrpo --task vqascore

soft_tifa : logic of facebookresearch/GenEval2 evaluation.py `soft_tifa` (one-token answer probability summed
            over the accepted answer spellings). Writes atoms (P per atom), soft_tifa_am, soft_tifa_gm and
            correct = every atom P > 0.5 (memo: binary GenEval2 verifier) -> scores_vqa_soft_tifa.jsonl
vqascore  : P(Yes) to 'Does this image show "<prompt>"? Answer the question with Yes or No.'; correct = P >= 0.7
background: modes.yaml background question; answer in {indoor, outdoor, plain} -> scores_vlmbg.jsonl
The answer probabilities come from the logits of the first generated token (== generate(max_new_tokens=1)
scores in the official code), computed with a single forward pass.
"""
from __future__ import annotations

import argparse
import os

import numpy as np

from .io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob
from .paths import run_dir
from .tags import member_tag

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
       "nine": "9", "ten": "10"}
YES = ["Yes", "yes", " yes", " Yes"]
BG_Q = ("Is the background of this image indoor, outdoor, or a plain/studio backdrop? "
        "Answer with one word: indoor, outdoor, or plain.")


class QwenJudge:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(MODEL)
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device).eval()
        self.device = device

    def first_token_probs(self, image, questions):
        """Softmax over the vocabulary of the first answer token, one row per question (same image)."""
        t = self.torch
        msgs = [[{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": q}]}]
                for q in questions]
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt", padding=True).to(self.device)
        with t.no_grad():
            logits = self.model(**inp).logits[:, -1].float()
        return t.softmax(logits, -1)

    def prob_of(self, probs_row, answers):
        tok = self.proc.tokenizer
        ids = {tok.encode(a, add_special_tokens=False)[0] for a in answers}   # official code sums per spelling;
        return float(sum(probs_row[i].item() for i in ids))                    # duplicates collapsed here

    def argmax_token(self, probs_row):
        return self.proc.tokenizer.decode([int(probs_row.argmax())])


def answers_for(question, answer):
    if question.startswith("How many"):
        return [answer, answer.capitalize(), " " + answer, " " + answer.capitalize(), NUM.get(answer, "other"),
                " " + NUM.get(answer, "other")]
    return YES


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--members", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--task", required=True, choices=["soft_tifa", "vqascore", "background"])
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    judge = QwenJudge()
    out_name = {"soft_tifa": "scores_vqa_soft_tifa.jsonl", "vqascore": "scores_vqascore.jsonl",
                "background": "scores_vlmbg.jsonl"}[args.task]
    sep = ";" if ";" in args.members else ","
    for m in args.members.split(sep):
        rd = run_dir(args.family, member_tag(m), args.bench, args.tag)
        idx = read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
        outp = os.path.join(rd, out_name)
        done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
        todo = [r for r in {(r["id"], r["j"]): r for r in idx}.values() if (r["id"], r["j"]) not in done]
        print(f"[vqa:{args.task}] {m}: {len(todo)} to score", flush=True)
        buf = []
        for r in todo:
            im = Image.open(r["path"]).convert("RGB")
            p = meta[r["id"]]
            if args.task == "soft_tifa":
                qs = [q for q, _ in p["vqa_list"]]
                P = judge.first_token_probs(im, [f"{q} Answer in one word." for q in qs])
                atoms = [judge.prob_of(P[i], answers_for(q, a)) for i, (q, a) in enumerate(p["vqa_list"])]
                from scipy.stats import gmean
                row = dict(atoms=atoms, soft_tifa_am=float(np.mean(atoms)), soft_tifa_gm=float(gmean(np.maximum(atoms, 1e-12))),
                           correct=bool(all(x > 0.5 for x in atoms)))
            elif args.task == "vqascore":
                P = judge.first_token_probs(im, [f'Does this image show "{p["prompt"]}"? Answer the question with Yes or No.'])
                s = judge.prob_of(P[0], YES)
                row = dict(vqascore=s, correct=bool(s >= 0.7))
            else:
                P = judge.first_token_probs(im, [BG_Q])[0]
                probs = {c: judge.prob_of(P, [c, c.capitalize(), " " + c, " " + c.capitalize()]) for c in ("indoor", "outdoor", "plain")}
                row = dict(bg=max(probs, key=probs.get), bg_probs=probs)
            buf.append(dict(id=r["id"], j=r["j"], **row))
            if len(buf) >= 64:
                append_jsonl(outp, buf); buf = []
        if buf:
            append_jsonl(outp, buf)
    print(f"[vqa:{args.task}] DONE", flush=True)


if __name__ == "__main__":
    main()
