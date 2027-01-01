"""E6 trained-corridor configs (patch #5, PATCHES.md). Loaded as config/grpo_e6.py:<name>."""
import imp
import os

grpo = imp.load_source("grpo", os.path.join(os.path.dirname(__file__), "grpo.py"))


def e6_geneval_sd3_1gpu():
    """1-GPU GenEval GRPO continuing from the released KL LoRA (env FLOWGRPO_LORA_PATH), alpha corridor.

    Released geneval_sd3 recipe (10 sampling steps, CFG 4.5, 512 px, noise 0.7, KL beta 0.04, lr 3e-4, EMA,
    global std, 2 optimizer steps per epoch) scaled to one GPU: group G = 16 images per prompt (8 at alpha + 8
    at 1 for alpha < 1), 4 prompts per epoch (64 images, the compute of the 1-GPU OCR recipe), training in
    micro-batches of 8 with 4 micro-batches per optimizer step.
    """
    config = grpo.geneval_sd3()
    config.dataset = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset/geneval")
    config.sample.train_batch_size = 16
    config.sample.num_image_per_prompt = 16
    config.sample.num_batches_per_epoch = 4
    config.sample.test_batch_size = 16
    config.train.batch_size = 8                     # micro-batch (images) per backward
    config.train.gradient_accumulation_steps = 4    # micro-batches per optimizer step -> 2 steps per epoch
    config.train.lora_path = os.environ.get("FLOWGRPO_LORA_PATH")
    config.save_dir = os.environ.get("FLOWGRPO_SAVE_DIR", "logs/mosaic/e6_geneval")
    config.save_freq = int(os.environ.get("E6_SAVE_FREQ", 25))   # epochs
    config.eval_freq = 10 ** 9                      # evaluation is done offline (code/scripts/e6_eval.sh)
    config.num_epochs = int(os.environ.get("FLOWGRPO_MAX_EPOCHS", 300))
    return config


def get_config(name):
    """ml_collections config_flags entry point (config/grpo_e6.py:<name>)."""
    return globals()[name]()
