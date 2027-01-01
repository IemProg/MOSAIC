"""Independent correctness filter for GenEval prompts: OWLv2 open-vocabulary detection + SigLIP colour check
(mosaic env, 1 GPU). Used ONLY to choose among candidates at sampling time (best-of-m), never to evaluate.

Why these models (circularity argument, see results/highacc/REPORT.md):
  evaluation verifiers in this project = GenEval detector (Mask2Former Swin-S + OpenAI CLIP ViT-L/14 colour classifier;
  also the reward the GenEval LoRAs were trained on), Soft-TIFA / VQAScore with Qwen3-VL-8B (held-out judge), VQAScore
  BLIP-2 FlanT5-XL (secondary), Qwen2.5-VL-7B (background mode question). The filter uses google/owlv2-base-patch16-ensemble
  (OWL-ViT v2 detector, Google) and google/siglip-so400m-patch14-384 (SigLIP, Google, WebLI) - no weights, architecture
  family or training reward shared with any of them. All filter settings are fixed a priori (not tuned on any verdict):
  detection threshold 0.2, class-wise NMS IoU 0.3, colour = SigLIP argmax over the 10 GenEval colours on the top box crop.

Checks per GenEval tag (mirroring the task, not the evaluator's code):
  single_object / two_object : every named class detected; counting: count of the class == N;
  colors / color_attr : + colour of each colour-specified class == the asked colour;
  position : both detected and the asked relation holds between the top boxes (GenEval relative-position rule).
Score written: correct (bool), soft = correct + 0.1 * mean top detection score + 0.1 * mean P(asked colour) (tie-breaking).

python -m mosaic.highacc.verifier_owl --members "geneval_nokl;base" [--tag ha] [--bs 16]
-> results/highacc/verifier_owl/sd35m/<member_tag>/<bench>[__tag]/scores_owl.jsonl
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from ..io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob
from ..modes import _relative_position
from ..paths import DATA, RESULTS, run_dir
from ..tags import member_tag

OWL = os.path.join(DATA, "models", "google--owlv2-base-patch16-ensemble")
SIGLIP = "google/siglip-so400m-patch14-384"
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
DET_THR, NMS_IOU = 0.2, 0.3


def out_path(family, member, bench, tag=""):
    b = bench + (f"__{tag}" if tag else "")
    return os.path.join(RESULTS, "highacc", "verifier_owl", family, member_tag(member), b, "scores_owl.jsonl")


def load_owl(family, member, bench, tag=""):
    p = out_path(family, member, bench, tag)
    return {(r["id"], r["j"]): r for r in read_jsonl(p)} if os.path.exists(p) else {}


def judge(meta, dets, colour_of):
    """meta: GenEval prompt; dets: class -> list of [x1,y1,x2,y2,score] (desc. score, after NMS/threshold);
    colour_of(cls, asked) -> (colour, P(asked colour)). Returns (correct, soft)."""
    tag = meta["tag"]
    inc = meta["include"]
    ok = True
    confs, cprobs = [], []
    for r in inc:
        c = r["class"]
        n = len(dets.get(c, []))
        confs.append(dets[c][0][4] if n else 0.0)
        if tag == "counting":
            ok &= n == r["count"]
        else:
            ok &= n >= 1
        if "color" in r and n:
            col, pr = colour_of(c, r["color"])
            cprobs.append(pr)
            ok &= col == r["color"]
        elif "color" in r:
            cprobs.append(0.0)
    if tag == "position" and ok:
        for r in inc:
            if "position" in r:
                rel, idx = r["position"]
                other = inc[idx]["class"]
                ok &= rel in _relative_position(dets[r["class"]][0], dets[other][0])
    soft = float(ok) + 0.1 * float(np.mean(confs)) + (0.1 * float(np.mean(cprobs)) if cprobs else 0.0)
    return bool(ok), soft


class OwlSiglipJudge:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, AutoProcessor, Owlv2ForObjectDetection, Owlv2Processor
        self.device = device
        self.dt = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.op = Owlv2Processor.from_pretrained(OWL)
        self.om = Owlv2ForObjectDetection.from_pretrained(OWL, torch_dtype=self.dt).to(device).eval()
        self.sp = AutoProcessor.from_pretrained(SIGLIP)
        self.sm = AutoModel.from_pretrained(SIGLIP, torch_dtype=self.dt).to(device).eval()
        self._txt = {}

    def detect(self, pils, classes):
        """One query set (the prompt's classes) for a batch of images of the same prompt."""
        import torch
        from torchvision.ops import nms
        q = [[f"a photo of a {c}" for c in classes]] * len(pils)
        inp = self.op(text=q, images=pils, return_tensors="pt").to(self.device)
        inp["pixel_values"] = inp["pixel_values"].to(self.dt)
        with torch.no_grad():
            out = self.om(**inp)
        W, H = pils[0].size
        S = max(W, H)                                  # OWLv2 pads to a square: boxes are relative to the padded image
        res = self.op.image_processor.post_process_object_detection(out, threshold=DET_THR, target_sizes=torch.tensor([[S, S]] * len(pils)))
        allv = []
        for r in res:
            d = {}
            for li, c in enumerate(classes):
                m = r["labels"] == li
                if m.sum() == 0:
                    continue
                b, s = r["boxes"][m].float(), r["scores"][m].float()
                keep = nms(b, s, NMS_IOU)
                b, s = b[keep], s[keep]
                o = torch.argsort(s, descending=True)
                d[c] = [[float(x) for x in b[i].tolist()] + [float(s[i])] for i in o]
            allv.append(d)
        return allv

    def colour(self, pil, box, cls):
        """SigLIP probabilities of the 10 GenEval colours for the crop of box."""
        import torch
        x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
        W, H = pil.size
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, max(x2, x1 + 2)), min(H, max(y2, y1 + 2))
        crop = pil.crop((x1, y1, x2, y2))
        texts = [f"a photo of a {c} {cls}" for c in COLORS]
        inp = self.sp(text=texts, images=crop, padding="max_length", return_tensors="pt").to(self.device)
        inp["pixel_values"] = inp["pixel_values"].to(self.dt)
        with torch.no_grad():
            lg = self.sm(**inp).logits_per_image[0].float()
        return torch.softmax(lg, -1).cpu().numpy()

    def score(self, pils, meta):
        classes = list(dict.fromkeys(r["class"] for r in meta["include"]))
        dets = self.detect(pils, classes)
        out = []
        for pil, d in zip(pils, dets):
            cols = {c: self.colour(pil, d[c][0], c) for c in d}
            ok, soft = judge(meta, d, lambda c, asked: (COLORS[int(np.argmax(cols[c]))], float(cols[c][COLORS.index(asked)])))
            out.append(dict(correct=ok, soft=soft, counts={c: len(d.get(c, [])) for c in classes},
                            top={c: d[c][0] for c in d}, colp={c: [round(float(x), 4) for x in cols[c]] for c in cols}))
        return out


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="sd35m")
    ap.add_argument("--members", required=True)
    ap.add_argument("--bench", default="geneval200")
    ap.add_argument("--tag", default="")
    ap.add_argument("--ids", default="", help="restrict to these prompt ids (comma-separated)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--previews", default="", help="score the stored preview images at these p (e.g. 4,8) instead of pools")
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    ap_dev = os.environ.get("OWL_DEVICE", "cuda")
    J = OwlSiglipJudge(ap_dev)
    want = set(args.ids.split(",")) if args.ids else None
    sep = ";" if ";" in args.members else ","
    if args.previews:
        from .preview import PREVIEW_IMG
        from ..compose.splits import split_ids
        ids = [i for i in split_ids()["all"] if not want or i in want]
        for m in [x for x in args.members.split(sep) if x.strip()]:
            mt = member_tag(m)
            for p in [int(x) for x in args.previews.split(",")]:
                outp = os.path.join(RESULTS, "highacc", "verifier_owl", "previews", mt, args.bench, f"scores_owl_p{p}.jsonl")
                have = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
                for pi, pid in enumerate(ids):
                    d = os.path.join(PREVIEW_IMG, mt, args.bench, pid)
                    if not os.path.isdir(d):
                        continue
                    js = sorted(int(f.split("_")[0]) for f in os.listdir(d) if f.endswith(f"_p{p}.jpg"))
                    js = [j for j in js if (pid, j) not in have]
                    for b0 in range(0, len(js), args.bs):
                        jb = js[b0:b0 + args.bs]
                        pils = [Image.open(os.path.join(d, f"{j:03d}_p{p}.jpg")).convert("RGB") for j in jb]
                        res = J.score(pils, meta[pid])
                        append_jsonl(outp, [dict(id=pid, j=j, p=p, **s) for j, s in zip(jb, res)])
                    if pi % 25 == 0:
                        print(f"[owl] previews {mt} p={p} {pi + 1}/{len(ids)}", flush=True)
        print("[owl] DONE", flush=True)
        return
    for m in [x for x in args.members.split(sep) if x.strip()]:
        idx = read_jsonl_glob(os.path.join(run_dir(args.family, member_tag(m), args.bench, args.tag), "index", "*.jsonl"))
        outp = out_path(args.family, m, args.bench, args.tag)
        have = set(load_owl(args.family, m, args.bench, args.tag))
        by = {}
        for r in idx:
            if (r["id"], r["j"]) in have or (want and r["id"] not in want) or not os.path.exists(r["path"]):
                continue
            by.setdefault(r["id"], {})[r["j"]] = r
        print(f"[owl] {m}: {len(have)} cached, {sum(len(v) for v in by.values())} to score", flush=True)
        for pi, (pid, rows) in enumerate(sorted(by.items())):
            rows = [rows[j] for j in sorted(rows)]
            for b0 in range(0, len(rows), args.bs):
                rb = rows[b0:b0 + args.bs]
                pils = [Image.open(r["path"]).convert("RGB") for r in rb]
                res = J.score(pils, meta[pid])
                append_jsonl(outp, [dict(id=pid, j=r["j"], tag=meta[pid]["tag"], **s) for r, s in zip(rb, res)])
            if pi % 20 == 0:
                print(f"[owl] {m} {pi + 1}/{len(by)} prompts", flush=True)
    print("[owl] DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
