# Local patches to upstream flow_grpo (879042c)
1. scripts/train_sd3.py: env FLOWGRPO_MAX_EPOCHS (stop after N epochs), FLOWGRPO_SKIP_EVAL0 (skip the epoch-0
   evaluation), and a "[mosaic] epoch N start t=..." line per epoch for step timing.
2. config/grpo.py: mosaic_ocr_sd3_1gpu_from_lora (lora_path from env FLOWGRPO_LORA_PATH, save_dir from FLOWGRPO_SAVE_DIR).
3. Trained corridor (PLAN.md §5): flow_grpo/mosaic_alpha.py + hooks in scripts/train_sd3.py, active only when env
   FLOWGRPO_ALPHA_GRID is set (e.g. "0.25,0.5,0.75,1.0"; FLOWGRPO_ALPHA_LAMBDA "1.0,0.5,0,0"). Per group alpha ~ U(grid),
   half of the group at scale alpha, half at 1 (per-sample LoRA scale via (B,1,1) scaling tensors, also during the
   log-prob recomputation); reward = OCR reward + lambda(alpha) * singleton-new-correct-mode indicator (modes v1:
   placement x case); policy loss of scale-alpha images weighted by 1/alpha. Eval runs at scale 1. OCR task only;
   requires one prompt group per sampling batch (true for the 1-GPU config: batch 8 = 8 images per prompt).
4. scripts/train_sd3.py: env FLOWGRPO_GRAD_CKPT=1 enables gradient checkpointing on the SD3 transformer (LoRA grads identical on a tiny model; needed on 48 GB A40/L40S: the 1-GPU OCR recipe OOMs at the first training forward otherwise).
5. E6 trained corridor on GenEval (PLAN.md §5, REVIEW R6), new files only (train_sd3.py untouched):
   scripts/train_sd3_e6.py (copy of train_sd3.py, E6 loop), flow_grpo/mosaic_geneval.py (paired-seed alpha assignment,
   GenEval reward client + modes-v1 novelty bonus, sub-group advantages, 1/alpha policy loss), config/grpo_e6.py
   (e6_geneval_sd3_1gpu: group 16 = 8 at alpha + 8 at 1, 4 prompts/epoch, micro-batch 8, 2 optimizer steps/epoch,
   ckpt every 25 epochs as checkpoint-epochEEEE/{lora (EMA), resume.pt}). Reward server: code/scripts/e6_geneval_server.py
   (geneval env, upstream reward-server wire protocol + correct/sig/dets). Asserts: all trainable LoRA tensors fp32;
   lora_A and lora_B tensors change after the first optimizer step. Tests: code/scripts/e6_test_loss.py.
