"""E7 complement-adapter configs (patch #6). Loaded as config/grpo_e7.py:<name>."""
import imp
import os

e6 = imp.load_source("grpo_e6", os.path.join(os.path.dirname(__file__), "grpo_e6.py"))


def e7_geneval_sd3_1gpu():
    """New rank-E7_RANK adapter on the base or corridor anchor; GenEval training prompts with ids (results/e7/dataset);
    16 images per prompt, 8 prompts per epoch (128 images), micro-batch 8, 2 micro-batches per optimizer step
    (8 optimizer steps per epoch, 4x run E6, against vanishing updates); lr E7_LR (default 3e-4, released value);
    KL to the anchor E7_BETA (default 0.01)."""
    config = e6.e6_geneval_sd3_1gpu()
    _root = os.environ.get("MOSAIC_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
    config.dataset = os.path.join(_root, "results", "e7", "dataset")
    config.sample.train_batch_size = 16
    config.sample.num_image_per_prompt = 16
    config.sample.num_batches_per_epoch = 8
    config.train.batch_size = 8
    config.train.gradient_accumulation_steps = 2
    config.train.lora_path = None
    config.train.learning_rate = float(os.environ.get("E7_LR", 3e-4))
    config.train.beta = float(os.environ.get("E7_BETA", 0.01))
    config.save_dir = os.environ.get("FLOWGRPO_SAVE_DIR", "logs/mosaic/e7")
    config.save_freq = int(os.environ.get("E6_SAVE_FREQ", 25))
    config.num_epochs = int(os.environ.get("FLOWGRPO_MAX_EPOCHS", 100))
    return config


def get_config(name):
    return globals()[name]()
