"""GenEval scorer (run in the `geneval` env: torch 2.1.2, mmcv-full 1.7.2, mmdet 2.x).

python -m mosaic.score_geneval --family sd35m --members base,geneval_kl --bench geneval200

Logic copied from yifan123/reward-server reward_server/gen_eval.py (= djghosh13/geneval
evaluation/evaluate_images.py): Mask2Former swin-s COCO detector, thresholds 0.3 (0.9 for counting),
CLIP ViT-L/14 colour classification, POSITION_THRESHOLD 0.1. Per image we write
  correct        official GenEval binary (counts >=, exclude clauses)          <- pass@k uses this
  strict_correct Flow-GRPO strict (exact counts)
  score          Flow-GRPO soft reward
  sig            prompt-agnostic scene signature: for every COCO class with a detection >= 0.3,
                 class:count(@0.9, min 1):colour-of-top-object, sorted; plus the relation of the two
                 most confident objects of different classes. Used as a discrete mode / novelty key.
  dets           all detections >= 0.3 (class -> [[x1,y1,x2,y2,score], ...], max 16 per class)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from mosaic.io import append_jsonl, load_prompts, read_jsonl, read_jsonl_glob  # noqa: E402
from mosaic.paths import EXT, WEIGHTS, run_dir  # noqa: E402

THRESHOLD = 0.3
COUNTING_THRESHOLD = 0.9
MAX_OBJECTS = 16
NMS_THRESHOLD = 1.0
POSITION_THRESHOLD = 0.1
COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
CONFIG = os.path.join(EXT, "mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py")
CKPT = os.path.join(WEIGHTS, "mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth")


class GenEvalScorer:
    def __init__(self, device="cuda"):
        import open_clip
        import torch
        from clip_benchmark.metrics import zeroshot_classification as zsc
        from mmdet.apis import init_detector
        if str(device).startswith("cuda") and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
            # the mmdet deformable-attention op has no sm_90 kernel: on H100 it silently returns no detections
            raise RuntimeError("GenEvalScorer: unsupported GPU (compute capability >= 9.0, e.g. H100); use A40/L40S/A100")
        zsc.tqdm = lambda it, *a, **k: it
        self.zsc = zsc
        self.torch = torch
        self.device = device
        self.detector = init_detector(CONFIG, CKPT, device=device)
        self.clip, _, self.transform = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=device)
        self.tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.classnames = [l.strip() for l in open(os.path.join(HERE, "assets", "object_names.txt"))]
        self.color_clf = {}

    # ---------------- copied evaluation logic ----------------
    def color_classification(self, image, bboxes, classname):
        import torch
        from PIL import Image
        if classname not in self.color_clf:
            self.color_clf[classname] = self.zsc.zero_shot_classifier(
                self.clip, self.tokenizer, COLORS,
                [f"a photo of a {{c}} {classname}", f"a photo of a {{c}}-colored {classname}", "a photo of a {c} object"],
                self.device)
        clf = self.color_clf[classname]
        blank = Image.new("RGB", image.size, color="#999")
        crops = []
        for box, mask in bboxes:
            im = Image.composite(image, blank, Image.fromarray(mask)) if mask is not None else image
            crops.append(self.transform(im.crop(box[:4])))
        x = torch.stack(crops).to(self.device)
        with torch.no_grad():
            f = self.clip.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
            logits = 100.0 * f @ clf
        return [COLORS[i] for i in logits.argmax(1).tolist()]

    @staticmethod
    def relative_position(obj_a, obj_b):
        boxes = np.array([obj_a[0], obj_b[0]])[:, :4].reshape(2, 2, 2)
        center_a, center_b = boxes.mean(axis=-2)
        dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
        offset = center_a - center_b
        revised = np.maximum(np.abs(offset) - POSITION_THRESHOLD * (dim_a + dim_b), 0) * np.sign(offset)
        if np.all(np.abs(revised) < 1e-3):
            return set()
        dx, dy = revised / np.linalg.norm(offset)
        rel = set()
        if dx < -0.5: rel.add("left of")
        if dx > 0.5: rel.add("right of")
        if dy < -0.5: rel.add("above")
        if dy > 0.5: rel.add("below")
        return rel

    def evaluate(self, image, objects, metadata):
        correct = True
        reason, matched_groups = [], []
        for req in metadata.get("include", []):
            classname = req["class"]
            matched = True
            found = objects.get(classname, [])[: req["count"]]
            if len(found) < req["count"]:
                correct = matched = False
                reason.append(f"expected {classname}>={req['count']}, found {len(found)}")
            else:
                if "color" in req:
                    colors = self.color_classification(image, found, classname)
                    if colors.count(req["color"]) < req["count"]:
                        correct = matched = False
                        reason.append(f"expected {req['color']} {classname}>={req['count']}, found {colors.count(req['color'])}")
                if "position" in req and matched:
                    expected_rel, target_group = req["position"]
                    if matched_groups[target_group] is None:
                        correct = matched = False
                        reason.append(f"no target for {classname} to be {expected_rel}")
                    else:
                        for obj in found:
                            for tobj in matched_groups[target_group]:
                                true_rels = self.relative_position(obj, tobj)
                                if expected_rel not in true_rels:
                                    correct = matched = False
                                    reason.append(f"expected {classname} {expected_rel} target, found {' and '.join(true_rels)}")
                                    break
                            if not matched:
                                break
            matched_groups.append(found if matched else None)
        for req in metadata.get("exclude", []):
            classname = req["class"]
            if len(objects.get(classname, [])) >= req["count"]:
                correct = False
                reason.append(f"expected {classname}<{req['count']}, found {len(objects[classname])}")
        return correct, "; ".join(reason)

    def evaluate_reward(self, image, objects, metadata):
        correct = True
        rewards, matched_groups = [], []
        for req in metadata.get("include", []):
            classname = req["class"]
            matched = True
            found = objects.get(classname, [])
            rewards.append(1 - abs(req["count"] - len(found)) / req["count"])
            if len(found) != req["count"]:
                correct = matched = False
                if "color" in req or "position" in req:
                    rewards.append(0.0)
            else:
                if "color" in req:
                    colors = self.color_classification(image, found, classname)
                    rewards.append(1 - abs(req["count"] - colors.count(req["color"])) / req["count"])
                    if colors.count(req["color"]) != req["count"]:
                        correct = matched = False
                if "position" in req and matched:
                    expected_rel, target_group = req["position"]
                    if matched_groups[target_group] is None:
                        correct = matched = False
                        rewards.append(0.0)
                    else:
                        for obj in found:
                            for tobj in matched_groups[target_group]:
                                if expected_rel not in self.relative_position(obj, tobj):
                                    correct = matched = False
                                    rewards.append(0.0)
                                    break
                            if not matched:
                                break
                        rewards.append(1.0)
            matched_groups.append(found if matched else None)
        return correct, (sum(rewards) / len(rewards) if rewards else 0.0)

    def detect(self, bbox, segm, thr):
        detected = {}
        for index, classname in enumerate(self.classnames):
            ordering = np.argsort(bbox[index][:, 4])[::-1]
            ordering = ordering[bbox[index][ordering, 4] > thr][:MAX_OBJECTS].tolist()
            if ordering:
                detected[classname] = [(bbox[index][o], None if segm is None else segm[index][o]) for o in ordering]
        return detected

    def signature(self, image, det03, det09):
        parts, tops = [], []
        for cls, objs in det03.items():
            cnt = max(1, len(det09.get(cls, [])))
            col = self.color_classification(image, objs[:1], cls)[0]
            parts.append(f"{cls}:{min(cnt, 5)}:{col}")
            tops.append((float(objs[0][0][4]), cls, objs[0]))
        tops.sort(key=lambda t: -t[0])
        rel = ""
        if len(tops) >= 2:
            (_, ca, oa), (_, cb, ob) = tops[:2]
            if ca > cb:
                (ca, oa), (cb, ob) = (cb, ob), (ca, oa)
            r = sorted(self.relative_position(oa, ob))
            rel = f"{ca}|{'+'.join(r) or 'overlap'}|{cb}"
        return ";".join(sorted(parts)) + ("#" + rel if rel else "")

    def score(self, pils, metas):
        from mmdet.apis import inference_detector
        from PIL import ImageOps
        results = inference_detector(self.detector, [np.array(p) for p in pils])
        out = []
        for result, pil, meta in zip(results, pils, metas):
            bbox = result[0] if isinstance(result, tuple) else result
            segm = result[1] if isinstance(result, tuple) and len(result) > 1 else None
            image = ImageOps.exif_transpose(pil).convert("RGB")
            thr = THRESHOLD if meta["tag"] != "counting" else COUNTING_THRESHOLD
            det = self.detect(bbox, segm, thr)
            strict, soft = self.evaluate_reward(image, det, meta)
            correct, reason = self.evaluate(image, det, meta)
            det03 = det if thr == THRESHOLD else self.detect(bbox, segm, THRESHOLD)
            det09 = self.detect(bbox, segm, COUNTING_THRESHOLD)
            sig = self.signature(image, det03, det09)
            dets = {c: [np.round(o[0], 3).tolist() for o in v] for c, v in det03.items()}
            out.append(dict(correct=bool(correct), strict_correct=bool(strict), score=float(soft), reason=reason,
                            sig=sig, dets=dets))
        return out


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--members", required=True, help="comma/semicolon-separated member tags or specs")
    ap.add_argument("--bench", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args(argv)
    meta = {p["id"]: p for p in load_prompts(args.bench)}
    bench = os.path.basename(args.bench).replace(".jsonl", "")
    scorer = GenEvalScorer()
    sep = ";" if ";" in args.members else ","
    from mosaic.tags import member_tag
    for m in args.members.split(sep):
        tag = member_tag(m)
        rd = run_dir(args.family, tag, bench, args.tag)
        idx = read_jsonl_glob(os.path.join(rd, "index", "*.jsonl"))
        outp = os.path.join(rd, "scores_geneval.jsonl")
        done = {(r["id"], r["j"]) for r in read_jsonl(outp)} if os.path.exists(outp) else set()
        todo = []
        seen = set()
        for r in idx:
            key = (r["id"], r["j"])
            if key in done or key in seen:
                continue
            seen.add(key)
            todo.append(r)
        print(f"[geneval] {tag}: {len(idx)} indexed, {len(done)} scored, {len(todo)} to score", flush=True)
        t0 = time.time()
        for b0 in range(0, len(todo), args.batch):
            rows = todo[b0: b0 + args.batch]
            pils = [Image.open(r["path"]).convert("RGB") for r in rows]
            res = scorer.score(pils, [meta[r["id"]] for r in rows])
            append_jsonl(outp, [dict(id=r["id"], j=r["j"], tag=meta[r["id"]]["tag"], **s) for r, s in zip(rows, res)])
            if b0 % (args.batch * 50) == 0:
                print(f"  {b0 + len(rows)}/{len(todo)} {(time.time() - t0) / (b0 + len(rows)):.3f}s/img", flush=True)
    print("[geneval] DONE", flush=True)


if __name__ == "__main__":
    main()
