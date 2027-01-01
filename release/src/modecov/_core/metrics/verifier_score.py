"""Held-out verifiers for GenEval pools (workstream M, review R4-i). mosaic env, 1 GPU.

The GenEval LoRAs were trained on the GenEval detector reward, so correctness judged by that detector is not
independent. This module re-scores existing image pools with verifiers that the LoRAs never saw:

  softtifa_qwen3vl : GenEval2-style Soft-TIFA with Qwen3-VL-8B-Instruct (the GenEval2 official judge). Prompts with
                     a "vqa_list" (GenEval2, diversity_v3) use it verbatim; otherwise the atoms of a GenEval prompt are
                     built from its metadata (object presence, count for counting prompts, colour,
                     relative position), phrased like GenEval2's vqa_list; the probability of each atom is the first
                     answer token probability summed over accepted spellings (same code path as mosaic.score_vqa).
                     Binary verdict (pre-registered): every atom P > 0.5.
  vqascore_qwen3vl : P(Yes) to 'Does this image show "<prompt>"? Answer the question with Yes or No.' (Qwen3-VL-8B).
  vqascore_blip2   : VQAScore (Lin et al. 2024) with BLIP-2 FlanT5-XL, an independent model family:
                     P(first answer token = "yes") to 'Question: Does this figure show "<prompt>"? Please answer yes or
                     no. Answer:'.
Thresholds for the VQAScore verdicts are applied at analysis time (mosaic.metrics.verifier_analysis); this module
stores probabilities only.

Outputs (resume-safe, append-only):
  results/metrics/verifier/scores/<family>/<member_tag>/<bench>[__tag]/scores_<verifier>.jsonl  {id, j, ...}

python -m mosaic.metrics.verifier_score --family sd35m --bench geneval200 --members base,geneval_kl,geneval_nokl \
       --verifiers softtifa_qwen3vl,vqascore_qwen3vl,vqascore_blip2 [--limit_prompts 2] [--bs 24]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from ..io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob
from ..paths import RESULTS, run_dir
from ..tags import member_tag

QWEN = "Qwen/Qwen3-VL-8B-Instruct"
BLIP2 = "Salesforce/blip2-flan-t5-xl"
NUMW = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
NUMD = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}
YES = ["Yes", "yes", " yes", " Yes"]
PLURAL_ONLY = {"skis", "scissors"}
REL_Q = {"left of": "to the left of", "right of": "to the right of", "above": "above", "below": "below"}


def out_dir(family, member, bench, tag=""):
    b = bench + (f"__{tag}" if tag else "")
    return os.path.join(RESULTS, "metrics", "verifier", "scores", family, member_tag(member), b)


def _art(c):
    return "an" if c[0] in "aeiou" else "a"


def _plural_from_prompt(prompt, cls, count):
    """Counting prompts read 'a photo of four handbags': take the words after the number word."""
    w = NUMW.get(count)
    if w and f" {w} " in f" {prompt} ":
        return prompt.split(f" {w} ", 1)[1].strip().rstrip(".")
    return cls + ("" if cls.endswith("s") else "s")


def geneval_atoms(meta):
    """Prompt metadata -> list of (question, answer) in GenEval2 vqa_list style.
    A prompt that carries its own "vqa_list" (GenEval2, diversity_v3) uses it verbatim; otherwise the atoms are built
    from the GenEval "include" metadata."""
    if meta.get("vqa_list"):
        return [(q, a) for q, a in meta["vqa_list"]]
    inc = meta["include"]
    qa = []
    for it in inc:
        c, n = it["class"], it.get("count", 1)
        if meta["tag"] == "counting" or n > 1:
            pl = _plural_from_prompt(meta["prompt"], c, n)
            qa.append((f"How many {pl} are in the image?", NUMW.get(n, str(n))))
            qa.append((f"Are there any {pl} in the image?", "Yes"))
        elif c in PLURAL_ONLY:
            qa.append((f"Are there any {c} in the image?", "Yes"))
        else:
            qa.append((f"Is there {_art(c)} {c} in the image?", "Yes"))
        if "color" in it:
            qa.append((f"Is the {c} {it['color']}?", "Yes"))
        if "position" in it:
            rel, ref = it["position"]
            qa.append((f"Is the {c} {REL_Q[rel]} the {inc[ref]['class']}?", "Yes"))
    return qa


def answers_for(question, answer):
    if question.startswith("How many"):
        return [answer, answer.capitalize(), " " + answer, " " + answer.capitalize(), NUMD.get(answer, "other"),
                " " + NUMD.get(answer, "other")]
    return YES


class Qwen:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.t = torch
        self.proc = AutoProcessor.from_pretrained(QWEN)
        self.proc.tokenizer.padding_side = "left"
        self.model = AutoModelForImageTextToText.from_pretrained(QWEN, dtype=torch.bfloat16, device_map=device).eval()
        self.device = device
        self._ids = {}

    def ids(self, answers):
        key = tuple(answers)
        if key not in self._ids:
            tok = self.proc.tokenizer
            self._ids[key] = sorted({tok.encode(a, add_special_tokens=False)[0] for a in answers})
        return self._ids[key]

    def probs(self, pairs):
        """pairs: list of (PIL image, question text) -> (N, V) first-token softmax."""
        msgs = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": q}]}]
                for im, q in pairs]
        inp = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                            return_tensors="pt", padding=True).to(self.device)
        with self.t.no_grad():
            logits = self.model(**inp).logits[:, -1].float()
        return self.t.softmax(logits, -1)


class Blip2:
    def __init__(self, device="cuda"):
        import torch
        from transformers import Blip2ForConditionalGeneration, Blip2Processor
        self.t = torch
        self.proc = Blip2Processor.from_pretrained(BLIP2)
        self.model = Blip2ForConditionalGeneration.from_pretrained(BLIP2, dtype=torch.float16).to(device).eval()
        self.device = device
        tok = self.proc.tokenizer
        # the hub processor/config predate in-sequence image tokens (transformers >= 4.47): register them so the
        # 32 Q-Former outputs are placed in front of the text, as in the original BLIP-2 forward
        self.proc.num_query_tokens = self.model.config.num_query_tokens
        if self.model.config.image_token_index is None:
            self.model.config.image_token_index = tok.convert_tokens_to_ids("<image>")
        assert self.model.config.image_token_index < self.model.get_input_embeddings().num_embeddings
        self.yes = sorted({tok.encode(a, add_special_tokens=False)[0] for a in ["yes", "Yes"]})

    def p_yes(self, ims, prompts):
        t = self.t
        qs = [f'Question: Does this figure show "{p}"? Please answer yes or no. Answer:' for p in prompts]
        inp = self.proc(images=ims, text=qs, return_tensors="pt", padding=True).to(self.device, t.float16)
        start = self.model.config.text_config.decoder_start_token_id
        dec = t.full((len(ims), 1), start, dtype=t.long, device=self.device)
        with t.no_grad():
            out = self.model(**inp, decoder_input_ids=dec)
        P = t.softmax(out.logits[:, -1].float(), -1)
        return P[:, self.yes].sum(1).tolist()


def todo_rows(family, member, bench, tag, name, limit_prompts=0):
    rd = run_dir(family, member_tag(member), bench, tag)
    idx = {(r["id"], r["j"]): r for r in read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))}
    outp = os.path.join(out_dir(family, member, bench, tag), f"scores_{name}.jsonl")
    done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
    rows = sorted(idx.values(), key=lambda r: (r["id"], r["j"]))
    if limit_prompts:
        keep = sorted({r["id"] for r in rows})[:limit_prompts]
        rows = [r for r in rows if r["id"] in keep]
    return [r for r in rows if (r["id"], r["j"]) not in done], outp


def run_qwen(judge, rows, meta, outp, bs, do_tifa, do_vqa, out_vqa):
    from PIL import Image
    t0 = time.time()
    # group images so that one forward batch holds ~bs (image, question) sequences
    i = 0
    nimg = 0
    while i < len(rows):
        chunk, nseq = [], 0
        while i < len(rows) and (not chunk or nseq < bs):
            r = rows[i]
            nq = (len(geneval_atoms(meta[r["id"]])) if do_tifa else 0) + (1 if do_vqa else 0)
            chunk.append(r); nseq += nq; i += 1
        pairs, spans = [], []
        for r in chunk:
            im = Image.open(r["path"]).convert("RGB")
            m = meta[r["id"]]
            s0 = len(pairs)
            qa = geneval_atoms(m) if do_tifa else []
            pairs += [(im, f"{q} Answer in one word.") for q, _ in qa]
            if do_vqa:
                pairs.append((im, f'Does this image show "{m["prompt"]}"? Answer the question with Yes or No.'))
            spans.append((s0, qa))
        P = judge.probs(pairs)
        tifa_out, vqa_out = [], []
        for r, (s0, qa) in zip(chunk, spans):
            if do_tifa:
                atoms = [float(P[s0 + q, judge.ids(answers_for(qq, a))].sum()) for q, (qq, a) in enumerate(qa)]
                gm = float(np.exp(np.mean(np.log(np.maximum(atoms, 1e-12)))))
                tifa_out.append(dict(id=r["id"], j=r["j"], atoms=atoms, questions=[q for q, _ in qa],
                                     soft_tifa_am=float(np.mean(atoms)), soft_tifa_gm=gm,
                                     correct=bool(all(x > 0.5 for x in atoms))))
            if do_vqa:
                s = float(P[s0 + len(qa), judge.ids(YES)].sum())
                vqa_out.append(dict(id=r["id"], j=r["j"], vqascore=s))
        if tifa_out:
            append_jsonl(outp, tifa_out)
        if vqa_out:
            append_jsonl(out_vqa, vqa_out)
        nimg += len(chunk)
        if nimg % 512 < len(chunk):
            print(f"  {nimg}/{len(rows)} images, {nimg / (time.time() - t0):.2f} img/s", flush=True)


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--tag", default="")
    ap.add_argument("--members", required=True, help="comma or ; separated member specs")
    ap.add_argument("--verifiers", default="softtifa_qwen3vl,vqascore_qwen3vl,vqascore_blip2")
    ap.add_argument("--bs", type=int, default=24, help="sequences per Qwen forward / images per BLIP-2 forward")
    ap.add_argument("--limit_prompts", type=int, default=0)
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    V = args.verifiers.split(",")
    sep = ";" if ";" in args.members else ","
    members = args.members.split(sep)
    if "softtifa_qwen3vl" in V or "vqascore_qwen3vl" in V:
        judge = Qwen()
        for m in members:
            do_t, do_v = "softtifa_qwen3vl" in V, "vqascore_qwen3vl" in V
            # resume each output separately: score the union of what is missing, write only what was missing
            rt, pt = todo_rows(args.family, m, args.bench, args.tag, "softtifa_qwen3vl", args.limit_prompts)
            rv, pv = todo_rows(args.family, m, args.bench, args.tag, "vqascore_qwen3vl", args.limit_prompts)
            st, sv = {(r["id"], r["j"]) for r in rt}, {(r["id"], r["j"]) for r in rv}
            if do_t and do_v:
                both = [r for r in rt if (r["id"], r["j"]) in sv]
                only_t = [r for r in rt if (r["id"], r["j"]) not in sv]
                only_v = [r for r in rv if (r["id"], r["j"]) not in st]
            else:
                both, only_t, only_v = [], (rt if do_t else []), (rv if do_v else [])
            print(f"[verifier:qwen] {m}: both {len(both)} tifa-only {len(only_t)} vqa-only {len(only_v)}", flush=True)
            if both:
                run_qwen(judge, both, meta, pt, args.bs, True, True, pv)
            if only_t:
                run_qwen(judge, only_t, meta, pt, args.bs, True, False, pv)
            if only_v:
                run_qwen(judge, only_v, meta, pt, args.bs, False, True, pv)
        del judge
        import torch
        torch.cuda.empty_cache()
    if "vqascore_blip2" in V:
        bl = Blip2()
        for m in members:
            rows, outp = todo_rows(args.family, m, args.bench, args.tag, "vqascore_blip2", args.limit_prompts)
            print(f"[verifier:blip2] {m}: {len(rows)} to score", flush=True)
            t0 = time.time()
            for s in range(0, len(rows), args.bs):
                ch = rows[s:s + args.bs]
                ims = [Image.open(r["path"]).convert("RGB") for r in ch]
                ps = bl.p_yes(ims, [meta[r["id"]]["prompt"] for r in ch])
                append_jsonl(outp, [dict(id=r["id"], j=r["j"], vqascore=float(p)) for r, p in zip(ch, ps)])
                if (s // args.bs) % 40 == 0:
                    print(f"  {s + len(ch)}/{len(rows)} {(s + len(ch)) / (time.time() - t0):.1f} img/s", flush=True)
    print("[verifier] DONE", flush=True)


if __name__ == "__main__":
    main()
