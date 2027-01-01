"""Workstream H: closing the high-accuracy gap (methods that add correct modes at the reward LoRA's accuracy).

select.py   diverse seed selection (farthest-point / greedy DPP over preview embeddings), block-prefix layout, NFE
preview.py  GPU: SD3.5 generation with preview capture (x0-prediction after p steps) and the online diverse sampler
early.py    early-window diversity injection on the LoRA (CADS / particle guidance / SDE noise only in the first w of steps)
verifier_owl.py  independent correctness filter: OWLv2 detection + SigLIP colours (disjoint from every evaluation verifier)
variants.py prompt diversification for open attributes (local Qwen2.5-7B-Instruct) + rule validation
sim.py      CPU Monte-Carlo evaluation of selection / filtering from extended paired-seed pools (+ held-out rule)
evaluate.py held-out evaluation of sampled members (early injection, prompt variants) on the shared rule
"""
