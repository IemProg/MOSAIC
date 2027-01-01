from collections import defaultdict
import contextlib
import os
import datetime
from concurrent import futures
import time
import json
import hashlib
from absl import app, flags
from accelerate import Accelerator
from ml_collections import config_flags
from accelerate.utils import set_seed, ProjectConfiguration
from accelerate.logging import get_logger
from diffusers import StableDiffusion3Pipeline
from diffusers.utils.torch_utils import is_compiled_module
import numpy as np
import flow_grpo.prompts
import flow_grpo.rewards
from flow_grpo import mosaic_geneval as e6  # mosaic patch 5 (E6 trained corridor, GenEval)
from flow_grpo.stat_tracking import PerPromptStatTracker
from flow_grpo.diffusers_patch.sd3_pipeline_with_logprob import pipeline_with_logprob
from flow_grpo.diffusers_patch.sd3_sde_with_logprob import sde_step_with_logprob
from flow_grpo.diffusers_patch.train_dreambooth_lora_sd3 import encode_prompt
import torch
import wandb
from functools import partial
import tqdm
import tempfile
from PIL import Image
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict, PeftModel
import random
from torch.utils.data import Dataset, DataLoader, Sampler
from flow_grpo.ema import EMAModuleWrapper

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)

class TextPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}.txt')
        with open(self.file_path, 'r') as f:
            self.prompts = [line.strip() for line in f.readlines()]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = os.path.join(dataset, f'{split}_metadata.jsonl')
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]
        
    def __len__(self):
        return len(self.prompts)
    
    def __getitem__(self, idx):
        return {"prompt": self.prompts[idx], "metadata": self.metadatas[idx]}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas

class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size  # Batch size per replica
        self.k = k                    # Number of repetitions per sample
        self.num_replicas = num_replicas  # Total number of replicas
        self.rank = rank              # Current replica rank
        self.seed = seed              # Random seed for synchronization
        
        # Compute the number of unique samples needed per iteration
        self.total_samples = self.num_replicas * self.batch_size
        assert self.total_samples % self.k == 0, f"k can not divide n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        self.m = self.total_samples // self.k  # Number of unique samples
        self.epoch = 0

    def __iter__(self):
        while True:
            # Generate a deterministic random sequence to ensure all replicas are synchronized
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            
            # Randomly select m unique samples
            indices = torch.randperm(len(self.dataset), generator=g)[:self.m].tolist()
            
            # Repeat each sample k times to generate n*b total samples
            repeated_indices = [idx for idx in indices for _ in range(self.k)]
            
            # Shuffle to ensure uniform distribution
            shuffled_indices = torch.randperm(len(repeated_indices), generator=g).tolist()
            shuffled_samples = [repeated_indices[i] for i in shuffled_indices]
            
            # Split samples to each replica
            per_card_samples = []
            for i in range(self.num_replicas):
                start = i * self.batch_size
                end = start + self.batch_size
                per_card_samples.append(shuffled_samples[start:end])
            
            # Return current replica's sample indices
            yield per_card_samples[self.rank]
    
    def set_epoch(self, epoch):
        self.epoch = epoch  # Used to synchronize random state across epochs


def compute_text_embeddings(prompt, text_encoders, tokenizers, max_sequence_length, device):
    with torch.no_grad():
        prompt_embeds, pooled_prompt_embeds = encode_prompt(
            text_encoders, tokenizers, prompt, max_sequence_length
        )
        prompt_embeds = prompt_embeds.to(device)
        pooled_prompt_embeds = pooled_prompt_embeds.to(device)
    return prompt_embeds, pooled_prompt_embeds

def calculate_zero_std_ratio(prompts, gathered_rewards):
    """
    Calculate the proportion of unique prompts whose reward standard deviation is zero.
    
    Args:
        prompts: List of prompts.
        gathered_rewards: Dictionary containing rewards, must include the key 'ori_avg'.
        
    Returns:
        zero_std_ratio: Proportion of prompts with zero standard deviation.
        prompt_std_devs: Mean standard deviation across all unique prompts.
    """
    # Convert prompt list to NumPy array
    prompt_array = np.array(prompts)
    
    # Get unique prompts and their group information
    unique_prompts, inverse_indices, counts = np.unique(
        prompt_array, 
        return_inverse=True,
        return_counts=True
    )
    
    # Group rewards for each prompt
    grouped_rewards = gathered_rewards['ori_avg'][np.argsort(inverse_indices)]
    split_indices = np.cumsum(counts)[:-1]
    reward_groups = np.split(grouped_rewards, split_indices)
    
    # Calculate standard deviation for each group
    prompt_std_devs = np.array([np.std(group) for group in reward_groups])
    
    # Calculate the ratio of zero standard deviation
    zero_std_count = np.count_nonzero(prompt_std_devs == 0)
    zero_std_ratio = zero_std_count / len(prompt_std_devs)
    
    return zero_std_ratio, prompt_std_devs.mean()

def create_generator(prompts, base_seed):
    generators = []
    for prompt in prompts:
        # Use a stable hash (SHA256), then convert it to an integer seed
        hash_digest = hashlib.sha256(prompt.encode()).digest()
        prompt_hash_int = int.from_bytes(hash_digest[:4], 'big')  # Take the first 4 bytes as part of the seed
        seed = (base_seed + prompt_hash_int) % (2**31) # Ensure the number is within a valid range
        gen = torch.Generator().manual_seed(seed)
        generators.append(gen)
    return generators

        
def compute_log_prob(transformer, pipeline, sample, j, embeds, pooled_embeds, config):
    if config.train.cfg:
        noise_pred = transformer(
            hidden_states=torch.cat([sample["latents"][:, j]] * 2),
            timestep=torch.cat([sample["timesteps"][:, j]] * 2),
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        noise_pred = (
            noise_pred_uncond
            + config.sample.guidance_scale
            * (noise_pred_text - noise_pred_uncond)
        )
    else:
        noise_pred = transformer(
            hidden_states=sample["latents"][:, j],
            timestep=sample["timesteps"][:, j],
            encoder_hidden_states=embeds,
            pooled_projections=pooled_embeds,
            return_dict=False,
        )[0]
    
    # compute the log prob of next_latents given latents under the current model
    prev_sample, log_prob, prev_sample_mean, std_dev_t = sde_step_with_logprob(
        pipeline.scheduler,
        noise_pred.float(),
        sample["timesteps"][:, j],
        sample["latents"][:, j].float(),
        prev_sample=sample["next_latents"][:, j].float(),
        noise_level=config.sample.noise_level,
    )

    return prev_sample, log_prob, prev_sample_mean, std_dev_t

def eval(pipeline, test_dataloader, text_encoders, tokenizers, config, accelerator, global_step, reward_fn, executor, autocast, num_train_timesteps, ema, transformer_trainable_parameters):
    if config.train.ema:
        ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.test_batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.test_batch_size, 1)

    # test_dataloader = itertools.islice(test_dataloader, 2)
    all_rewards = defaultdict(list)
    for test_batch in tqdm(
            test_dataloader,
            desc="Eval: ",
            disable=not accelerator.is_local_main_process,
            position=0,
        ):
        prompts, prompt_metadata = test_batch
        prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
            prompts, 
            text_encoders, 
            tokenizers, 
            max_sequence_length=128, 
            device=accelerator.device
        )
        # The last batch may not be full batch_size
        if len(prompt_embeds)<len(sample_neg_prompt_embeds):
            sample_neg_prompt_embeds = sample_neg_prompt_embeds[:len(prompt_embeds)]
            sample_neg_pooled_prompt_embeds = sample_neg_pooled_prompt_embeds[:len(prompt_embeds)]
        with autocast():
            with torch.no_grad():
                images, _, _ = pipeline_with_logprob(
                    pipeline,
                    prompt_embeds=prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_prompt_embeds=sample_neg_prompt_embeds,
                    negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds,
                    num_inference_steps=config.sample.eval_num_steps,
                    guidance_scale=config.sample.guidance_scale,
                    output_type="pt",
                    height=config.resolution,
                    width=config.resolution, 
                    noise_level=0,
                )
        rewards = executor.submit(reward_fn, images, prompts, prompt_metadata, only_strict=False)
        # yield to to make sure reward computation starts
        time.sleep(0)
        rewards, reward_metadata = rewards.result()

        for key, value in rewards.items():
            rewards_gather = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()
            all_rewards[key].append(rewards_gather)
    
    last_batch_images_gather = accelerator.gather(torch.as_tensor(images, device=accelerator.device)).cpu().numpy()
    last_batch_prompt_ids = tokenizers[0](
        prompts,
        padding="max_length",
        max_length=256,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(accelerator.device)
    last_batch_prompt_ids_gather = accelerator.gather(last_batch_prompt_ids).cpu().numpy()
    last_batch_prompts_gather = pipeline.tokenizer.batch_decode(
        last_batch_prompt_ids_gather, skip_special_tokens=True
    )
    last_batch_rewards_gather = {}
    for key, value in rewards.items():
        last_batch_rewards_gather[key] = accelerator.gather(torch.as_tensor(value, device=accelerator.device)).cpu().numpy()

    all_rewards = {key: np.concatenate(value) for key, value in all_rewards.items()}
    if accelerator.is_main_process:
        with tempfile.TemporaryDirectory() as tmpdir:
            num_samples = min(15, len(last_batch_images_gather))
            # sample_indices = random.sample(range(len(images)), num_samples)
            sample_indices = range(num_samples)
            for idx, index in enumerate(sample_indices):
                image = last_batch_images_gather[index]
                pil = Image.fromarray(
                    (image.transpose(1, 2, 0) * 255).astype(np.uint8)
                )
                pil = pil.resize((config.resolution, config.resolution))
                pil.save(os.path.join(tmpdir, f"{idx}.jpg"))
            sampled_prompts = [last_batch_prompts_gather[index] for index in sample_indices]
            sampled_rewards = [{k: last_batch_rewards_gather[k][index] for k in last_batch_rewards_gather} for index in sample_indices]
            for key, value in all_rewards.items():
                print(key, value.shape)
            wandb.log(
                {
                    "eval_images": [
                        wandb.Image(
                            os.path.join(tmpdir, f"{idx}.jpg"),
                            caption=f"{prompt:.1000} | " + " | ".join(f"{k}: {v:.2f}" for k, v in reward.items() if v != -10),
                        )
                        for idx, (prompt, reward) in enumerate(zip(sampled_prompts, sampled_rewards))
                    ],
                    **{f"eval_reward_{key}": np.mean(value[value != -10]) for key, value in all_rewards.items()},
                },
                step=global_step,
            )
    if config.train.ema:
        ema.copy_temp_to(transformer_trainable_parameters)

def unwrap_model(model, accelerator):
    model = accelerator.unwrap_model(model)
    model = model._orig_mod if is_compiled_module(model) else model
    return model

def save_ckpt(save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters, config,
              epoch=None, optimizer=None, extra=None):
    """E6: checkpoint-epoch{E}/lora = EMA LoRA (as upstream, used for evaluation) + resume.pt (raw LoRA params,
    optimizer, EMA, epoch, global_step, alpha rng) for chained jobs."""
    name = f"checkpoint-epoch{epoch:04d}" if epoch is not None else f"checkpoint-{global_step}"
    save_root = os.path.join(save_dir, "checkpoints", name)
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        raw = [p.detach().cpu().clone() for p in transformer_trainable_parameters]
        if config.train.ema:
            ema.copy_ema_to(transformer_trainable_parameters, store_temp=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora)
        if config.train.ema:
            ema.copy_temp_to(transformer_trainable_parameters)
        if optimizer is not None:
            state = dict(epoch=epoch, global_step=global_step, raw=raw,
                         ema=[p.detach().cpu() for p in ema.ema_parameters],
                         optimizer=optimizer.state_dict(), extra=extra or {})
            torch.save(state, os.path.join(save_root, "resume.pt.tmp"))
            os.replace(os.path.join(save_root, "resume.pt.tmp"), os.path.join(save_root, "resume.pt"))
        with open(os.path.join(save_root, "DONE"), "w") as f:
            f.write(f"epoch={epoch} global_step={global_step} t={time.time():.0f}\n")
        print(f"[e6] saved {save_root}", flush=True)


def latest_resume(save_dir):
    d = os.path.join(save_dir, "checkpoints")
    if not os.path.isdir(d):
        return None
    c = sorted(x for x in os.listdir(d) if x.startswith("checkpoint-epoch")
               and os.path.exists(os.path.join(d, x, "resume.pt")))
    return os.path.join(d, c[-1]) if c else None


def main(_):
    # basic Accelerate and logging setup
    config = FLAGS.config

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    if not config.run_name:
        config.run_name = unique_id
    else:
        config.run_name += "_" + unique_id

    # number of timesteps within each trajectory to train on
    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )

    accelerator = Accelerator(
        # log_with="wandb",
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        # we always accumulate gradients across timesteps; we want config.train.gradient_accumulation_steps to be the
        # number of *samples* we accumulate across, so we need to multiply by the number of training timesteps to get
        # the total number of optimizer steps to accumulate across.
        gradient_accumulation_steps=config.train.gradient_accumulation_steps * num_train_timesteps,
    )
    if accelerator.is_main_process:
        wandb.init(
            project="flow_grpo",
        )
        # accelerator.init_trackers(
        #     project_name="flow-grpo",
        #     config=config.to_dict(),
        #     init_kwargs={"wandb": {"name": config.run_name}},
        # )
    logger.info(f"\n{config}")

    # set seed (device_specific is very important to get different prompts on different devices)
    # E6 seeds (env E6_SEED, default 0 = the original run): prompt order, initial noise, alpha draws, torch rng
    e6_seed = int(os.environ.get("E6_SEED", 0))
    config.seed = config.seed + e6_seed
    print(f"[e6] E6_SEED={e6_seed} config.seed={config.seed}", flush=True)
    set_seed(config.seed, device_specific=True)

    # load scheduler, tokenizer and models.
    pipeline = StableDiffusion3Pipeline.from_pretrained(
        config.pretrained.model
    )
    # freeze parameters of models to save more memory
    pipeline.vae.requires_grad_(False)
    pipeline.text_encoder.requires_grad_(False)
    pipeline.text_encoder_2.requires_grad_(False)
    pipeline.text_encoder_3.requires_grad_(False)
    pipeline.transformer.requires_grad_(not config.use_lora)

    text_encoders = [pipeline.text_encoder, pipeline.text_encoder_2, pipeline.text_encoder_3]
    tokenizers = [pipeline.tokenizer, pipeline.tokenizer_2, pipeline.tokenizer_3]

    # disable safety checker
    pipeline.safety_checker = None
    # make the progress bar nicer
    pipeline.set_progress_bar_config(
        position=1,
        disable=not accelerator.is_local_main_process,
        leave=False,
        desc="Timestep",
        dynamic_ncols=True,
    )

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    inference_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        inference_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        inference_dtype = torch.bfloat16

    # Move vae and text_encoder to device and cast to inference_dtype
    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_2.to(accelerator.device, dtype=inference_dtype)
    pipeline.text_encoder_3.to(accelerator.device, dtype=inference_dtype)
    
    pipeline.transformer.to(accelerator.device)

    if config.use_lora:
        # Set correct lora layers
        target_modules = [
            "attn.add_k_proj",
            "attn.add_q_proj",
            "attn.add_v_proj",
            "attn.to_add_out",
            "attn.to_k",
            "attn.to_out.0",
            "attn.to_q",
            "attn.to_v",
        ]
        transformer_lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        if config.train.lora_path:
            pipeline.transformer = PeftModel.from_pretrained(pipeline.transformer, config.train.lora_path)
            # After loading with PeftModel.from_pretrained, all parameters have requires_grad set to False. You need to call set_adapter to enable gradients for the adapter parameters.
            pipeline.transformer.set_adapter("default")
        else:
            pipeline.transformer = get_peft_model(pipeline.transformer, transformer_lora_config)
        # mosaic patch 4: gradient checkpointing (env FLOWGRPO_GRAD_CKPT=1) to fit 48 GB GPUs; LoRA grads unchanged
        if os.environ.get("FLOWGRPO_GRAD_CKPT"):
            pipeline.transformer.get_base_model().enable_gradient_checkpointing()
            print("[mosaic] gradient checkpointing ON", flush=True)
    
    transformer = pipeline.transformer
    transformer_trainable_parameters = list(filter(lambda p: p.requires_grad, transformer.parameters()))
    # This ema setting affects the previous 20 × 8 = 160 steps on average.
    ema = EMAModuleWrapper(transformer_trainable_parameters, decay=0.9, update_step_interval=8, device=accelerator.device)
    
    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    # Initialize the optimizer
    if config.train.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    # prepare prompt and reward fn
    reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)
    eval_reward_fn = getattr(flow_grpo.rewards, 'multi_score')(accelerator.device, config.reward_fn)

    if config.prompt_fn == "general_ocr":
        train_dataset = TextPromptDataset(config.dataset, 'train')
        test_dataset = TextPromptDataset(config.dataset, 'test')

        # Create an infinite-loop DataLoader
        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42 + e6_seed
        )

        # Create a DataLoader; note that shuffling is not needed here because it’s controlled by the Sampler.
        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=1,
            collate_fn=TextPromptDataset.collate_fn,
            # persistent_workers=True
        )

        # Create a regular DataLoader
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=TextPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    
    elif config.prompt_fn == "geneval":
        train_dataset = GenevalPromptDataset(config.dataset, 'train')
        test_dataset = GenevalPromptDataset(config.dataset, 'test')

        train_sampler = DistributedKRepeatSampler( 
            dataset=train_dataset,
            batch_size=config.sample.train_batch_size,
            k=config.sample.num_image_per_prompt,
            num_replicas=accelerator.num_processes,
            rank=accelerator.process_index,
            seed=42 + e6_seed
        )

        train_dataloader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=1,
            collate_fn=GenevalPromptDataset.collate_fn,
            # persistent_workers=True
        )
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=config.sample.test_batch_size,
            collate_fn=GenevalPromptDataset.collate_fn,
            shuffle=False,
            num_workers=8,
        )
    else:
        raise NotImplementedError("Only general_ocr is supported with dataset")


    neg_prompt_embed, neg_pooled_prompt_embed = compute_text_embeddings([""], text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)

    sample_neg_prompt_embeds = neg_prompt_embed.repeat(config.sample.train_batch_size, 1, 1)
    train_neg_prompt_embeds = neg_prompt_embed.repeat(config.train.batch_size, 1, 1)
    sample_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.sample.train_batch_size, 1)
    train_neg_pooled_prompt_embeds = neg_pooled_prompt_embed.repeat(config.train.batch_size, 1)

    if config.sample.num_image_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    # initialize stat tracker
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    # for some reason, autocast is necessary for non-lora training but for lora training it isn't necessary and it uses
    # more memory
    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast
    # autocast = accelerator.autocast

    # Prepare everything with our `accelerator`.
    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(transformer, optimizer, train_dataloader, test_dataloader)

    # ------------------------------------------------------------------ mosaic patch 5: E6 trained corridor
    executor = futures.ThreadPoolExecutor(max_workers=2)
    assert config.prompt_fn == "geneval", "train_sd3_e6.py is the GenEval trained corridor"
    assert config.sample.train_batch_size == config.sample.num_image_per_prompt, "one prompt group per sampling batch"
    alpha_scaler = __import__("flow_grpo.mosaic_alpha", fromlist=["LoraScaler"]).LoraScaler(pipeline.transformer)
    alpha_reward_fn = e6.GenevalModeReward()
    alpha_rng = np.random.default_rng(config.seed)
    alpha_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(accelerator.mixed_precision, torch.float32)
    A, LAM = e6.grid()
    print(f"[e6] alpha grid={A} lambda={LAM} lora layers={len(alpha_scaler.layers)} reward={alpha_reward_fn.url}", flush=True)
    os.makedirs(config.save_dir, exist_ok=True)
    log_path = os.path.join(config.save_dir, "e6_log.jsonl")
    mb = config.train.batch_size

    epoch = 0
    global_step = 0
    resume = os.environ.get("E6_RESUME_DIR") or (latest_resume(config.save_dir) if os.environ.get("E6_AUTO_RESUME") else None)
    if resume:
        st = torch.load(os.path.join(resume, "resume.pt"), map_location="cpu", weights_only=False)
        with torch.no_grad():
            for p, r in zip(transformer_trainable_parameters, st["raw"], strict=True):
                p.data.copy_(r.to(p.device, p.dtype))
            for e_, r in zip(ema.ema_parameters, st["ema"], strict=True):
                e_.data.copy_(r.to(e_.device, e_.dtype))
        optimizer.load_state_dict(st["optimizer"])
        epoch, global_step = st["epoch"], st["global_step"]
        if "rng" in st["extra"]:
            alpha_rng.bit_generator.state = st["extra"]["rng"]
        print(f"[e6] resumed from {resume}: epoch={epoch} global_step={global_step}", flush=True)
    # correctness rule (PLAN_v3 §6): every trainable LoRA parameter must be fp32, and both lora_A and lora_B must
    # actually change after the first optimizer step (checked below, epoch 0)
    named_trainable = [(n, p) for n, p in unwrap_model(transformer, accelerator).named_parameters() if p.requires_grad]
    dtypes = {}
    for n, p in named_trainable:
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + 1
    n_A = sum("lora_A" in n for n, _ in named_trainable)
    n_B = sum("lora_B" in n for n, _ in named_trainable)
    print(f"[e6] trainable tensors={len(named_trainable)} lora_A={n_A} lora_B={n_B} dtypes={dtypes}", flush=True)
    assert set(dtypes) == {"torch.float32"}, f"non-fp32 trainable LoRA parameters: {dtypes}"
    assert n_A == n_B > 0 and n_A + n_B == len(named_trainable), "unexpected trainable set"
    snap = {n: p.detach().clone() for n, p in named_trainable}
    change_checked = False
    snap_step = global_step   # after a resume global_step is already > 0
    resumed_epoch = epoch
    train_iter = iter(train_dataloader)
    max_epochs = int(os.environ.get("FLOWGRPO_MAX_EPOCHS", config.num_epochs))

    while True:
        if epoch % config.save_freq == 0 and epoch > 0 and accelerator.is_main_process and not (resume and epoch == resumed_epoch):
            save_ckpt(config.save_dir, transformer, global_step, accelerator, ema, transformer_trainable_parameters,
                      config, epoch=epoch, optimizer=optimizer, extra={"rng": alpha_rng.bit_generator.state})
        if epoch >= max_epochs:
            break
        t_epoch = time.time()
        print(f"[mosaic] epoch {epoch} start t={t_epoch:.1f}", flush=True)
        torch.cuda.reset_peak_memory_stats()

        #################### SAMPLING ####################
        pipeline.transformer.eval()
        samples = []
        for i in range(config.sample.num_batches_per_epoch):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata = next(train_iter)
            prompt_embeds, pooled_prompt_embeds = compute_text_embeddings(
                prompts, text_encoders, tokenizers, max_sequence_length=128, device=accelerator.device)
            batch_alphas, batch_seeds = e6.assign_alphas_paired(prompts, alpha_rng, base_seed=epoch * 10000 + i + 1000003 * e6_seed, A=A)
            # sample the group in chunks (E6_SAMPLE_CHUNK, default 8) so that the trainer leaves room on the GPU for the
            # reward server (a 16-image CFG batch with the fp32 transformer takes ~39 GB on an A40)
            chunk = int(os.environ.get("E6_SAMPLE_CHUNK", 8))
            gens = e6.generators(batch_seeds)
            im_l, lat_l, lp_l = [], [], []
            for c0 in range(0, len(prompts), chunk):
                c1 = min(c0 + chunk, len(prompts))
                alpha_scaler.set(batch_alphas[c0:c1], repeat=2 if config.sample.guidance_scale > 1.0 else 1,
                                 device=accelerator.device, dtype=alpha_dtype)
                with autocast():
                    with torch.no_grad():
                        im_c, lat_c, lp_c = pipeline_with_logprob(
                            pipeline,
                            prompt_embeds=prompt_embeds[c0:c1],
                            pooled_prompt_embeds=pooled_prompt_embeds[c0:c1],
                            negative_prompt_embeds=sample_neg_prompt_embeds[: c1 - c0],
                            negative_pooled_prompt_embeds=sample_neg_pooled_prompt_embeds[: c1 - c0],
                            num_inference_steps=config.sample.num_steps,
                            guidance_scale=config.sample.guidance_scale,
                            output_type="pt",
                            height=config.resolution,
                            width=config.resolution,
                            noise_level=config.sample.noise_level,
                            generator=gens[c0:c1],
                        )
                im_l.append(im_c); lat_l.append(lat_c); lp_l.append(lp_c)
            images = torch.cat(im_l, 0)
            latents = [torch.cat([l[t] for l in lat_l], 0) for t in range(len(lat_l[0]))]
            log_probs = [torch.cat([l[t] for l in lp_l], 0) for t in range(len(lp_l[0]))]
            alpha_scaler.reset()
            latents = torch.stack(latents, dim=1)
            log_probs = torch.stack(log_probs, dim=1)
            timesteps = pipeline.scheduler.timesteps.repeat(config.sample.train_batch_size, 1)
            rewards = executor.submit(alpha_reward_fn, images, prompts, prompt_metadata, batch_alphas)
            time.sleep(0)
            samples.append({
                "prompts": list(prompts),
                "timesteps": timesteps,
                "prompt_embeds": prompt_embeds,
                "pooled_prompt_embeds": pooled_prompt_embeds,
                "latents": latents[:, :-1],
                "next_latents": latents[:, 1:],
                "log_probs": log_probs,
                "rewards": rewards,
                "alphas": torch.as_tensor(batch_alphas, device=accelerator.device).float(),
            })
        t_sample = time.time() - t_epoch
        torch.cuda.empty_cache()

        n_keys = []
        for sample in samples:
            rewards, meta = sample["rewards"].result()
            n_keys += meta["keys"]
            sample["rewards"] = {k: torch.as_tensor(v, device=accelerator.device).float() for k, v in rewards.items()}
        t_reward_wait = time.time() - t_epoch - t_sample
        all_prompts = [p for s in samples for p in s.pop("prompts")]
        samples = {
            k: torch.cat([s[k] for s in samples], dim=0) if not isinstance(samples[0][k], dict)
            else {sk: torch.cat([s[k][sk] for s in samples], dim=0) for sk in samples[0][k]}
            for k in samples[0].keys()
        }
        R = {k: v.cpu().numpy() for k, v in samples["rewards"].items()}
        alphas_np = samples["alphas"].cpu().numpy()
        adv = e6.subgroup_advantages(all_prompts, alphas_np, R["avg"], global_std=config.sample.global_std)
        samples["advantages"] = torch.as_tensor(adv, device=accelerator.device).float().unsqueeze(1).repeat(1, num_train_timesteps)
        del samples["rewards"]

        # drop zero-advantage images; keep a multiple of the micro-batch (as upstream, refill with dropped ones)
        mask = samples["advantages"].abs().sum(dim=1) != 0
        true_count = int(mask.sum())
        if true_count % mb != 0:
            false_idx = torch.where(~mask)[0]
            need = mb - true_count % mb
            if len(false_idx) >= need:
                mask[false_idx[torch.randperm(len(false_idx))[:need]]] = True
            else:   # not enough dropped images: drop the remainder instead
                keep = torch.where(mask)[0]
                mask[keep[torch.randperm(len(keep))[: true_count % mb]]] = False
        samples = {k: v[mask] for k, v in samples.items()}
        total_batch_size, num_timesteps = samples["timesteps"].shape
        assert num_timesteps == config.sample.num_steps

        #################### TRAINING ####################
        info = defaultdict(list)
        n_micro = total_batch_size // mb
        if n_micro > 0:
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}
            samples_batched = [{k: v[b * mb:(b + 1) * mb] for k, v in samples.items()} for b in range(n_micro)]
            pipeline.transformer.train()
            for i, sample in enumerate(samples_batched):
                if config.train.cfg:
                    embeds = torch.cat([train_neg_prompt_embeds[:len(sample["prompt_embeds"])], sample["prompt_embeds"]])
                    pooled_embeds = torch.cat([train_neg_pooled_prompt_embeds[:len(sample["pooled_prompt_embeds"])], sample["pooled_prompt_embeds"]])
                else:
                    embeds = sample["prompt_embeds"]
                    pooled_embeds = sample["pooled_prompt_embeds"]
                for j in range(num_train_timesteps):
                    with accelerator.accumulate(transformer):
                        with autocast():
                            alpha_scaler.set(sample["alphas"].cpu().numpy(), repeat=2 if config.train.cfg else 1,
                                             device=accelerator.device, dtype=alpha_dtype)
                            prev_sample, log_prob, prev_sample_mean, std_dev_t = compute_log_prob(transformer, pipeline, sample, j, embeds, pooled_embeds, config)
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    with transformer.module.disable_adapter() if hasattr(transformer, "module") else transformer.disable_adapter():
                                        _, _, prev_sample_mean_ref, _ = compute_log_prob(transformer, pipeline, sample, j, embeds, pooled_embeds, config)
                        advantages = torch.clamp(sample["advantages"][:, j], -config.train.adv_clip_max, config.train.adv_clip_max)
                        ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                        policy_loss = e6.policy_loss(advantages, ratio, config.train.clip_range, sample["alphas"])
                        if config.train.beta > 0:
                            kl_loss = ((prev_sample_mean - prev_sample_mean_ref) ** 2).mean(dim=(1, 2, 3), keepdim=True) / (2 * std_dev_t ** 2)
                            kl_loss = torch.mean(kl_loss)
                            loss = policy_loss + config.train.beta * kl_loss
                            info["kl_loss"].append(kl_loss.detach())
                        else:
                            loss = policy_loss
                        info["approx_kl"].append(0.5 * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2).detach())
                        info["clipfrac"].append(torch.mean((torch.abs(ratio - 1.0) > config.train.clip_range).float()))
                        info["policy_loss"].append(policy_loss.detach())
                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(transformer.parameters(), config.train.max_grad_norm)
                        optimizer.step()
                        optimizer.zero_grad()
                    if accelerator.sync_gradients:
                        global_step += 1
                if config.train.ema and i % 2 == 1:   # 2 EMA calls per optimizer step, as upstream (2 sample batches/step)
                    ema.step(transformer_trainable_parameters, global_step)
            alpha_scaler.reset()
        torch.cuda.empty_cache()

        if not change_checked and global_step > snap_step:
            ch = {"lora_A": [], "lora_B": []}
            for n, p in named_trainable:
                ch["lora_A" if "lora_A" in n else "lora_B"].append(bool((p.detach() != snap[n]).any()))
            frac = {k: float(np.mean(v)) for k, v in ch.items()}
            print(f"[e6] param-change check after first optimizer step: fraction of tensors changed {frac}", flush=True)
            # 190/191 lora_B is expected: the last SD3.5 joint block is context_pre_only, so its attn.add_q_proj output
            # (context queries) is discarded and that LoRA gets exactly zero gradient (lora_A still moves by weight decay)
            assert frac["lora_A"] > 0.99 and frac["lora_B"] > 0.99, f"LoRA parameters not updated: {frac}"
            unchanged = [n for n, p in named_trainable if "lora_B" in n and not bool((p.detach() != snap[n]).any())]
            print(f"[e6] unchanged lora_B tensors: {unchanged}", flush=True)
            change_checked = True
            del snap
        # per-epoch log line (rewards by alpha, bonus rate, losses, timing, memory)
        rec = dict(epoch=epoch, global_step=global_step, t=time.time(), sec=time.time() - t_epoch, sec_sampling=t_sample,
                   sec_reward_wait=t_reward_wait, n_train=int(total_batch_size), n_micro=int(n_micro),
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   prompts=sorted(set(all_prompts)), modes=n_keys)
        for a in sorted(set(alphas_np.tolist())):
            m = alphas_np == a
            rec[f"a{a}"] = dict(n=int(m.sum()), J=float(R["geneval"][m].mean()), correct=float(R["correct"][m].mean()),
                                bonus=float((R["bonus"][m] > 0).mean()))
        for k, v in info.items():
            rec[k] = float(torch.stack(v).float().mean())
        if accelerator.is_main_process:
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[e6] epoch {epoch} {rec['sec']:.0f}s (sampling {t_sample:.0f}s, reward wait {t_reward_wait:.0f}s) "
                  f"n_train={total_batch_size} peak={rec['peak_mem_gb']:.1f}GB "
                  + " ".join(f"a{a}: J={rec[f'a{a}']['J']:.3f} c={rec[f'a{a}']['correct']:.2f} b={rec[f'a{a}']['bonus']:.2f}"
                             for a in sorted(set(alphas_np.tolist()))), flush=True)
        epoch += 1


if __name__ == "__main__":
    app.run(main)

