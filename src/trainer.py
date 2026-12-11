import contextlib
import copy
import gc
import logging
import os
import shutil
from typing import Dict, List, Optional

import numpy as np
import torch
import yaml
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration
from diffusers.optimization import get_scheduler
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.models import inception_v3
from torchvision.utils import save_image
from tqdm.auto import tqdm

# Enable TF32 for faster matrix multiplication on Ampere/Ada GPUs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

try:
    import bitsandbytes as bnb
    _BNB_AVAILABLE = getattr(bnb.cextension, "lib", None) is not None
except Exception:
    bnb = None
    _BNB_AVAILABLE = False

try:
    import optuna
except ImportError:
    optuna = None

from .dataset import (
    RadarCameraDataset,
    build_tj4d_splits,
    compute_frame_sampling_weights,
    load_sample_conditions,
)
from .models import get_model

logger = logging.getLogger(__name__)


class FlexibleEMAModel:
    """
    Lightweight Exponential Moving Average tracker supporting BOTH ControlNet and
    PhysicsAdapter parameters, with optional CPU shadow storage (`on_cpu=True`) to
    save ~1.4 GB GPU VRAM on 6GB GPUs.
    """

    def __init__(self, parameters, decay: float = 0.9999, on_cpu: bool = False):
        self.decay = float(decay)
        self.on_cpu = bool(on_cpu)
        self.num_updates = 0
        self.shadow_params: List[torch.Tensor] = [
            p.detach()
            .to(
                device="cpu" if on_cpu else p.device,
                dtype=torch.float32 if on_cpu else p.dtype,
            )
            .clone()
            for p in parameters
        ]
        self._backup_params: Optional[List[torch.Tensor]] = None

    @torch.no_grad()
    def step(self, parameters):
        self.num_updates += 1
        effective_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus_decay = 1.0 - effective_decay
        for s_param, param in zip(self.shadow_params, parameters):
            if not param.requires_grad:
                continue
            p_data = param.detach().to(device=s_param.device, dtype=s_param.dtype)
            s_param.lerp_(p_data, one_minus_decay)

    @torch.no_grad()
    def store(self, parameters):
        self._backup_params = [p.detach().cpu().clone() for p in parameters]

    @torch.no_grad()
    def copy_to(self, parameters):
        for s_param, param in zip(self.shadow_params, parameters):
            param.data.copy_(s_param.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def restore(self, parameters):
        if self._backup_params is None:
            return
        for b_param, param in zip(self._backup_params, parameters):
            param.data.copy_(b_param.to(device=param.device, dtype=param.dtype))
        self._backup_params = None

    def state_dict(self) -> Dict:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow_params": [p.cpu() for p in self.shadow_params],
        }

    def load_state_dict(self, state_dict: Dict):
        self.decay = float(state_dict.get("decay", self.decay))
        self.num_updates = int(state_dict.get("num_updates", 0))
        loaded = state_dict["shadow_params"]
        if len(loaded) != len(self.shadow_params):
            raise ValueError(
                f"EMA parameter count mismatch: expected {len(self.shadow_params)}, got {len(loaded)}"
            )
        target_dev = "cpu" if self.on_cpu else self.shadow_params[0].device
        target_dtype = torch.float32 if self.on_cpu else self.shadow_params[0].dtype
        self.shadow_params = [p.to(device=target_dev, dtype=target_dtype).clone() for p in loaded]


@contextlib.contextmanager
def ema_scope(ema: FlexibleEMAModel, parameters):
    parameters = list(parameters)
    ema.store(parameters)
    ema.copy_to(parameters)
    try:
        yield
    finally:
        ema.restore(parameters)


def load_config(config_path: str) -> dict:
    if config_path is None:
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_update(base: dict, override: dict) -> dict:
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _get_proj_params(data_cfg: dict) -> dict:
    proj = dict(data_cfg.get("projection", {}) or {})
    proj["raw_width"] = data_cfg.get("rgb_raw_width", 1280)
    proj["raw_height"] = data_cfg.get("rgb_raw_height", 960)
    proj["target_res"] = data_cfg.get("rgb_target_resolution", 512)
    if data_cfg.get("rgb_target_width") is not None:
        proj["target_width"] = int(data_cfg["rgb_target_width"])
    if data_cfg.get("rgb_target_height") is not None:
        proj["target_height"] = int(data_cfg["rgb_target_height"])
    return proj


def _save_checkpoint_bundle(unwrapped, ema_model: FlexibleEMAModel, save_dir: str) -> None:
    os.makedirs(save_dir, exist_ok=True)
    unwrapped.controlnet.save_pretrained(os.path.join(save_dir, "controlnet"))
    torch.save(unwrapped.physics_adapter.state_dict(), os.path.join(save_dir, "physics_adapter.pt"))
    if getattr(unwrapped, "domain_prompt_delta", None) is not None:
        torch.save(unwrapped.domain_prompt_delta.detach().cpu(), os.path.join(save_dir, "domain_prompt.pt"))
    if getattr(unwrapped, "global_3d_encoder", None) is not None:
        torch.save(unwrapped.global_3d_encoder.state_dict(), os.path.join(save_dir, "global_3d_encoder.pt"))
    torch.save(ema_model.state_dict(), os.path.join(save_dir, "ema_model.bin"))


def calculate_is(features, num_splits=10):
    probs = torch.nn.functional.softmax(torch.from_numpy(features), dim=1).numpy()
    scores = []
    split_size = max(len(probs) // num_splits, 1)
    for i in range(num_splits):
        part = probs[i * split_size : (i + 1) * split_size, :]
        if len(part) == 0:
            continue
        py = np.mean(part, axis=0)
        scores.append(np.exp(np.mean([np.sum(p * np.log(np.clip(p / py, 1e-10, None))) for p in part])))
    return float(np.mean(scores)) if scores else 0.0


def get_inception_features(dataloader_or_tensor, device, num_samples=100):
    try:
        from torchvision.models import Inception_V3_Weights
        inception = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=True).to(device)
    except Exception:
        inception = inception_v3(pretrained=True, transform_input=True).to(device)
    inception.eval()
    features = []
    with torch.inference_mode():
        if isinstance(dataloader_or_tensor, torch.Tensor):
            for i in range(0, len(dataloader_or_tensor), 8):
                imgs = dataloader_or_tensor[i : i + 8].to(device).to(torch.float32)
                imgs = torch.nn.functional.interpolate(imgs, size=(299, 299), mode="bilinear", align_corners=False)
                feat = inception(imgs)
                features.append(feat.cpu().numpy())
        else:
            count = 0
            pbar = tqdm(total=num_samples, desc="Extracting features", leave=False)
            for batch in dataloader_or_tensor:
                if count >= num_samples:
                    break
                imgs = batch["pixel_values"].to(device).to(torch.float32)
                imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
                imgs = torch.nn.functional.interpolate(imgs, size=(299, 299), mode="bilinear", align_corners=False)
                feat = inception(imgs)
                features.append(feat.cpu().numpy())
                count += imgs.shape[0]
                pbar.update(imgs.shape[0])
            pbar.close()
    return np.concatenate(features, axis=0)[:num_samples]


@torch.inference_mode()
def generate_and_save_eval_samples(
    model,
    sample_ids: List[str],
    sample_conds: torch.Tensor,
    samples_output_dir: str,
    trial_output_dir: Optional[str] = None,
    global_step: int = 0,
    num_inference_steps: int = 25,
    chunk_size: int = 2,
    consistency_seeds: Optional[List[int]] = None,
    save_consistency: bool = False,
    guidance_scale: float = 1.0,
    cfg_rescale: float = 0.0,
    scheduler_type: str = "ddim",
    sample_pts3d: Optional[torch.Tensor] = None,
    sample_mask3d: Optional[torch.Tensor] = None,
    sample_stats3d: Optional[torch.Tensor] = None,
) -> None:
    if len(sample_ids) == 0 or sample_conds.numel() == 0:
        return

    os.makedirs(samples_output_dir, exist_ok=True)
    conds_vis = sample_conds[:, :3].detach().cpu().float().clamp(0.0, 1.0)
    cond_grid_path = os.path.join(samples_output_dir, "conditions_grid.png")
    if not os.path.exists(cond_grid_path):
        save_image(conds_vis, cond_grid_path, nrow=4)

    device = next(model.parameters()).device
    seeds = list(consistency_seeds) if (save_consistency and consistency_seeds) else [42]

    per_seed_imgs: List[torch.Tensor] = []
    for seed in seeds:
        gen_chunks = []
        for idx_start in range(0, len(sample_ids), chunk_size):
            idx_end = idx_start + chunk_size
            chunk = sample_conds[idx_start:idx_end].to(device=device)
            extra_kw = {}
            if sample_pts3d is not None and sample_pts3d.numel() > 0:
                extra_kw["radar_points"] = sample_pts3d[idx_start:idx_end].to(device=device)
                extra_kw["radar_mask"] = sample_mask3d[idx_start:idx_end].to(device=device)
                extra_kw["radar_stats"] = sample_stats3d[idx_start:idx_end].to(device=device)
            imgs = model.generate(
                chunk,
                num_inference_steps=num_inference_steps,
                seed=int(seed) + idx_start,
                use_ddim=(scheduler_type == "ddim"),
                guidance_scale=guidance_scale,
                cfg_rescale=cfg_rescale,
                scheduler_type=scheduler_type,
                **extra_kw,
            )
            gen_chunks.append(imgs.cpu())
        per_seed_imgs.append(torch.cat(gen_chunks, dim=0))

    primary_imgs = per_seed_imgs[0]
    save_image(primary_imgs, os.path.join(samples_output_dir, f"step_{global_step:06d}_grid.png"), nrow=4)
    save_image(primary_imgs, os.path.join(samples_output_dir, "latest_grid.png"), nrow=4)
    if trial_output_dir:
        os.makedirs(trial_output_dir, exist_ok=True)
        save_image(primary_imgs, os.path.join(trial_output_dir, f"sample_{global_step}.png"), nrow=4)

    for i, fid in enumerate(sample_ids):
        save_image(primary_imgs[i], os.path.join(samples_output_dir, f"{fid}.png"))

    if save_consistency and len(per_seed_imgs) >= 2:
        all_rows = []
        for i, fid in enumerate(sample_ids):
            row_tensors = [conds_vis[i]] + [imgs[i] for imgs in per_seed_imgs]
            row_batch = torch.stack(row_tensors, dim=0)
            save_image(
                row_batch,
                os.path.join(samples_output_dir, f"{fid}_consistency.png"),
                nrow=len(row_tensors),
            )
            all_rows.append(row_batch)
        full_consistency = torch.cat(all_rows, dim=0)
        save_image(
            full_consistency,
            os.path.join(samples_output_dir, "consistency_grid.png"),
            nrow=1 + len(per_seed_imgs),
        )


def calculate_is_for_best_model(trial, config_path: str):
    config = load_config(config_path)
    for k, v in trial.params.items():
        if k in config["training"]:
            config["training"][k] = v
        elif k in config["model"]:
            config["model"][k] = v

    data_cfg = config.get("data", {})
    hw_cfg = config.get("hardware", {})
    train_cfg = config.get("training", {})
    num_workers = int(hw_cfg.get("dataloader_num_workers", 4))
    data_dir = data_cfg.get("data_dir", "dataset")
    target_res = int(data_cfg.get("rgb_target_resolution", 512))
    proj_params = _get_proj_params(data_cfg)
    eval_chunk_size = int(train_cfg.get("eval_chunk_size", 8))
    is_batch_size = int(train_cfg.get("is_batch_size", 8))

    output_root = config["model"].get("output_dir", "outputs")
    model_name = f"{config['model']['backbone']}_{config['model']['encoder']}"
    best_path = os.path.join(output_root, model_name, f"trial_{trial.number}", "checkpoint-best")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and hw_cfg.get("mixed_precision") == "bf16")
        else torch.float32
    )

    model = get_model(config["model"]["backbone"], config["model"]["encoder"], config)
    if device.type == "cuda" and weight_dtype != torch.float32:
        model.cast_frozen_to(device, weight_dtype)
    else:
        model.cast_frozen_to(device, torch.float32)
    cn_dtype = weight_dtype if (device.type == "cuda" and hw_cfg.get("bf16_weights", False)) else torch.float32
    model.controlnet.to(device=device, dtype=cn_dtype)
    model.physics_adapter.to(device=device, dtype=cn_dtype)
    if getattr(model, "domain_prompt_delta", None) is not None:
        model.domain_prompt_delta.data = model.domain_prompt_delta.data.to(device=device, dtype=cn_dtype)

    ema_path = os.path.join(best_path, "ema_model.bin")
    if os.path.isfile(ema_path):
        ema_model = FlexibleEMAModel(model.get_trainable_parameters(), on_cpu=True)
        ema_model.load_state_dict(torch.load(ema_path, map_location="cpu"))
        ema_model.copy_to(model.get_trainable_parameters())

    model.eval()

    # Refresh outputs/samples with final best model multi-seed consistency grids
    sample_ids, sample_conds = load_sample_conditions(
        samples_dir=os.path.join(data_dir, "samples"),
        target_res=target_res,
        proj_params=proj_params,
        max_samples=8,
    )
    if len(sample_ids) > 0:
        generate_and_save_eval_samples(
            model=model,
            sample_ids=sample_ids,
            sample_conds=sample_conds,
            samples_output_dir=os.path.join(output_root, "samples"),
            trial_output_dir=best_path,
            global_step=0,
            num_inference_steps=int(train_cfg.get("num_inference_steps", 25)),
            chunk_size=eval_chunk_size,
            consistency_seeds=train_cfg.get("consistency_seeds", [42, 123, 777]),
            save_consistency=True,
            guidance_scale=float(train_cfg.get("guidance_scale", 1.0)),
            cfg_rescale=float(train_cfg.get("cfg_rescale", 0.0)),
            scheduler_type=str(train_cfg.get("scheduler_type", "ddim")),
        )

    val_dataset = RadarCameraDataset(
        data_dir=data_dir,
        target_res=target_res,
        split="val",
        holdout_sequences=data_cfg.get("holdout_sequences"),
        cache_dir=data_cfg.get("cache_dir"),
        proj_params=proj_params,
    )
    dl_kwargs = {"num_workers": num_workers, "pin_memory": (device.type == "cuda")}
    if num_workers > 0:
        dl_kwargs["prefetch_factor"] = int(hw_cfg.get("prefetch_factor", 4))
    val_dataloader = DataLoader(val_dataset, batch_size=is_batch_size, shuffle=False, **dl_kwargs)

    fake_images = []
    num_is = int(config["training"].get("is_sample_count", 500))
    num_steps = int(config["training"].get("num_inference_steps", 25))
    with torch.inference_mode():
        collected = 0
        for batch in tqdm(val_dataloader, desc="IS Generation"):
            if collected >= num_is:
                break
            imgs = model.generate(
                batch["radar_condition"].to(device),
                num_inference_steps=num_steps,
                use_ddim=(str(train_cfg.get("scheduler_type", "ddim")) == "ddim"),
                guidance_scale=float(train_cfg.get("guidance_scale", 1.0)),
                cfg_rescale=float(train_cfg.get("cfg_rescale", 0.0)),
                scheduler_type=str(train_cfg.get("scheduler_type", "ddim")),
            ).cpu()
            fake_images.append(imgs)
            collected += imgs.shape[0]

    features = get_inception_features(torch.cat(fake_images, dim=0), device, num_samples=num_is)
    return calculate_is(features)


def sanitize_config(config, prefix=""):
    sanitized = {}
    for k, v in config.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            sanitized.update(sanitize_config(v, prefix=f"{key}/"))
        elif isinstance(v, (int, float, str, bool)):
            sanitized[key] = v
        else:
            sanitized[key] = str(v)
    return sanitized


def train(config_path: str = None, config_override: dict = None, trial=None):
    config = copy.deepcopy(load_config(config_path))
    if config_override:
        deep_update(config, config_override)

    output_root = config["model"].get("output_dir", "outputs")
    samples_output_dir = os.path.join(output_root, "samples")
    model_name = f"{config['model']['backbone']}_{config['model']['encoder']}"
    output_dir = os.path.join(output_root, model_name)
    if trial is not None:
        output_dir = os.path.join(output_dir, f"trial_{trial.number}")

    hw_cfg = config.get("hardware", {})
    train_cfg = config.get("training", {})
    data_cfg = config.get("data", {})

    mixed_precision = hw_cfg.get("mixed_precision", "bf16")
    if not torch.cuda.is_available():
        mixed_precision = "no"

    project_config = ProjectConfiguration(
        project_dir=output_dir, logging_dir=os.path.join(output_dir, "logs")
    )
    is_distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    acc_kwargs = {
        "mixed_precision": mixed_precision,
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 1)),
        "log_with": "tensorboard",
        "project_config": project_config,
    }
    if is_distributed:
        acc_kwargs["kwargs_handlers"] = [DistributedDataParallelKwargs(find_unused_parameters=True)]
    accelerator = Accelerator(**acc_kwargs)

    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(samples_output_dir, exist_ok=True)
        accelerator.init_trackers(
            "diffusion_4dr_hpo" if trial else "diffusion_4dr",
            config=sanitize_config(config),
        )

    num_workers = int(hw_cfg.get("dataloader_num_workers", 4))
    prefetch_factor = int(hw_cfg.get("prefetch_factor", 4))
    data_dir = data_cfg.get("data_dir", "dataset")
    target_res = int(data_cfg.get("rgb_target_resolution", 512))
    proj_params = _get_proj_params(data_cfg)

    train_ids, val_ids, _ = build_tj4d_splits(
        data_dir=data_dir,
        holdout_sequences=data_cfg.get("holdout_sequences"),
        splits_output_dir=data_cfg.get("splits_dir"),
        include_unlabeled_train_frames=bool(data_cfg.get("include_unlabeled_train_frames", False)),
    )

    aug_cfg = data_cfg.get("augmentation", {}) or {}
    use_aug = bool(aug_cfg.get("enabled", False))
    use_3d = bool(config.get("model", {}).get("use_global_3d_encoder", False))
    max_3d_points = int(data_cfg.get("max_3d_points", 2048))
    multiframe_k = int(data_cfg.get("multiframe_k", 0))

    train_dataset = RadarCameraDataset(
        data_dir=data_dir,
        target_res=target_res,
        split="train",
        holdout_sequences=data_cfg.get("holdout_sequences"),
        cache_dir=data_cfg.get("cache_dir"),
        proj_params=proj_params,
        frame_ids=train_ids,
        max_samples=train_cfg.get("max_train_samples"),
        use_augmentation=use_aug,
        aug_params=aug_cfg,
        return_3d_features=use_3d,
        max_3d_points=max_3d_points,
        multiframe_k=multiframe_k,
    )
    val_dataset = RadarCameraDataset(
        data_dir=data_dir,
        target_res=target_res,
        split="val",
        holdout_sequences=data_cfg.get("holdout_sequences"),
        cache_dir=data_cfg.get("cache_dir"),
        proj_params=proj_params,
        frame_ids=val_ids,
        max_samples=train_cfg.get("max_val_samples"),
        use_augmentation=False,
        return_3d_features=use_3d,
        max_3d_points=max_3d_points,
        multiframe_k=multiframe_k,
    )

    micro_bs = int(train_cfg.get("micro_batch_size", 1))
    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))

    dl_common = {
        "num_workers": num_workers,
        "pin_memory": (accelerator.device.type == "cuda"),
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        dl_common["prefetch_factor"] = prefetch_factor

    # Phase 2 S6: Optional WeightedRandomSampler to counteract stationary/redundant sequences
    use_weighted_sampler = bool(data_cfg.get("use_weighted_sampler", False))
    if use_weighted_sampler and len(train_dataset) > 0:
        sample_weights = compute_frame_sampling_weights(
            train_dataset.frame_ids,
            stationary_weight=float(data_cfg.get("stationary_weight", 0.30)),
            duplicate_png_weight=float(data_cfg.get("duplicate_png_weight", 0.50)),
        )
        train_sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_dataset),
            replacement=True,
        )
        logger.info(
            f"[S6 WeightedRandomSampler] Enabled (stationary_weight={data_cfg.get('stationary_weight', 0.30)}, "
            f"min_w={min(sample_weights):.3f}, max_w={max(sample_weights):.3f})"
        )
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=micro_bs,
            sampler=train_sampler,
            shuffle=False,
            **dl_common,
        )
    else:
        train_dataloader = DataLoader(
            train_dataset,
            batch_size=micro_bs,
            shuffle=True,
            **dl_common,
        )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=micro_bs,
        shuffle=False,
        **dl_common,
    )

    # Determine step budget (supports both max_train_steps and max_epochs)
    steps_per_epoch = max(1, (len(train_dataloader) + grad_accum - 1) // grad_accum)
    max_epochs = train_cfg.get("max_epochs")
    max_train_steps = int(train_cfg.get("max_train_steps", 7000))
    if max_epochs is not None:
        epoch_steps = max(1, int(max_epochs) * steps_per_epoch)
        max_train_steps = min(max_train_steps, epoch_steps)

    logger.info(
        f"Training setup: device={accelerator.device}, mixed_precision={mixed_precision}, "
        f"train_samples={len(train_dataset)}, val_samples={len(val_dataset)}, "
        f"micro_bs={micro_bs}, grad_accum={grad_accum}, steps_per_epoch={steps_per_epoch}, "
        f"max_train_steps={max_train_steps}"
    )

    model = get_model(config["model"]["backbone"], config["model"]["encoder"], config)
    trainable_module = model.controlnet if hasattr(model, "controlnet") else model.unet

    # Cast weights directly to target dtype BEFORE moving to GPU to prevent fp32 VRAM spikes
    use_bf16_weights = bool(hw_cfg.get("bf16_weights", False)) and accelerator.device.type == "cuda" and mixed_precision == "bf16"
    if use_bf16_weights:
        model.to(device=accelerator.device, dtype=torch.bfloat16)
    else:
        if accelerator.device.type == "cuda" and mixed_precision == "bf16":
            model.cast_frozen_to(accelerator.device, torch.bfloat16)
        elif accelerator.device.type == "cuda" and mixed_precision == "fp16":
            model.cast_frozen_to(accelerator.device, torch.float16)
        else:
            model.cast_frozen_to(accelerator.device, torch.float32)
        model.controlnet.to(device=accelerator.device, dtype=torch.float32)
        model.physics_adapter.to(device=accelerator.device, dtype=torch.float32)
        if getattr(model, "domain_prompt_delta", None) is not None:
            model.domain_prompt_delta.data = model.domain_prompt_delta.data.to(
                device=accelerator.device, dtype=torch.float32
            )
        if getattr(model, "global_3d_encoder", None) is not None:
            model.global_3d_encoder.to(device=accelerator.device, dtype=torch.float32)

    if hw_cfg.get("gradient_checkpointing", False):
        if hasattr(trainable_module, "enable_gradient_checkpointing"):
            trainable_module.enable_gradient_checkpointing()
        if hasattr(model, "unet") and hasattr(model.unet, "enable_gradient_checkpointing"):
            model.unet.enable_gradient_checkpointing()
    elif hw_cfg.get("unet_gradient_checkpointing", False):
        if hasattr(model, "unet") and hasattr(model.unet, "enable_gradient_checkpointing"):
            model.unet.enable_gradient_checkpointing()

    if hw_cfg.get("enable_sdpa", True):
        from diffusers.models.attention_processor import AttnProcessor2_0
        if hasattr(model, "unet") and hasattr(model.unet, "set_attn_processor"):
            model.unet.set_attn_processor(AttnProcessor2_0())
        if hasattr(trainable_module, "set_attn_processor"):
            trainable_module.set_attn_processor(AttnProcessor2_0())

    use_8bit = hw_cfg.get("use_8bit_adam", False) and accelerator.device.type == "cuda" and _BNB_AVAILABLE
    lr_val = float(train_cfg.get("learning_rate", 2e-5))
    wd_val = float(train_cfg.get("weight_decay", 1e-2))
    domain_lr_mult = float(train_cfg.get("domain_prompt_lr_mult", 5.0))
    global_3d_lr_mult = float(train_cfg.get("global_3d_lr_mult", 2.5))

    base_params = [p for p in model.controlnet.parameters() if p.requires_grad]
    base_params += [p for p in model.physics_adapter.parameters() if p.requires_grad]
    param_groups = [{"params": base_params, "lr": lr_val, "weight_decay": wd_val}]
    if getattr(model, "domain_prompt_delta", None) is not None and model.domain_prompt_delta.requires_grad:
        param_groups.append(
            {
                "params": [model.domain_prompt_delta],
                "lr": lr_val * domain_lr_mult,
                "weight_decay": 0.0,
            }
        )
    if getattr(model, "global_3d_encoder", None) is not None:
        g3d_params = [p for p in model.global_3d_encoder.parameters() if p.requires_grad]
        if g3d_params:
            param_groups.append(
                {
                    "params": g3d_params,
                    "lr": lr_val * global_3d_lr_mult,
                    "weight_decay": wd_val,
                }
            )

    if use_8bit:
        optimizer = bnb.optim.AdamW8bit(param_groups, lr=lr_val, weight_decay=wd_val)
    else:
        use_fused = bool(hw_cfg.get("fused_adamw", True)) and accelerator.device.type == "cuda"
        try:
            optimizer = torch.optim.AdamW(param_groups, lr=lr_val, weight_decay=wd_val, fused=use_fused)
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups, lr=lr_val, weight_decay=wd_val)

    warmup_steps = min(int(train_cfg.get("warmup_steps", 200)), max(1, max_train_steps // 4))
    sched_name = str(train_cfg.get("lr_scheduler", "cosine"))
    if sched_name == "cosine_with_warmup":
        sched_name = "cosine"
    lr_scheduler = get_scheduler(
        sched_name,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_train_steps,
    )

    ema_on_cpu = bool(hw_cfg.get("ema_on_cpu", False))
    ema_model = FlexibleEMAModel(
        model.get_trainable_parameters(),
        decay=float(train_cfg.get("ema_decay", 0.999)),
        on_cpu=ema_on_cpu,
    )

    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )

    # Load 8 isolated evaluation RPC samples from dataset/samples (never in train/val)
    if use_3d:
        sample_ids, fixed_sample_conds, fixed_sample_pts3d, fixed_sample_mask3d, fixed_sample_stats3d = (
            load_sample_conditions(
                samples_dir=os.path.join(data_dir, "samples"),
                target_res=target_res,
                proj_params=proj_params,
                max_samples=8,
                return_3d=True,
                max_3d_points=max_3d_points,
                multiframe_k=multiframe_k,
                data_dir=data_dir,
            )
        )
    else:
        sample_ids, fixed_sample_conds = load_sample_conditions(
            samples_dir=os.path.join(data_dir, "samples"),
            target_res=target_res,
            proj_params=proj_params,
            max_samples=8,
            multiframe_k=multiframe_k,
            data_dir=data_dir,
        )
        fixed_sample_pts3d = None
        fixed_sample_mask3d = None
        fixed_sample_stats3d = None
    if accelerator.is_main_process and len(sample_ids) > 0:
        save_image(
            fixed_sample_conds[:, :3].clamp(0.0, 1.0),
            os.path.join(samples_output_dir, "conditions_grid.png"),
            nrow=4,
        )
        logger.info(f"Loaded {len(sample_ids)} isolated evaluation RPC samples: {sample_ids}")

    val_freq = int(train_cfg.get("val_loss_frequency", 250))
    max_val_batches = train_cfg.get("max_val_batches")
    eval_chunk_size = int(train_cfg.get("eval_chunk_size", 4))
    empty_cache_on_val = bool(hw_cfg.get("empty_cache_on_val", True))
    num_inference_steps = int(train_cfg.get("num_inference_steps", 25))
    guidance_scale = float(train_cfg.get("guidance_scale", 1.0))
    cfg_rescale = float(train_cfg.get("cfg_rescale", 0.0))
    scheduler_type = str(train_cfg.get("scheduler_type", "ddim"))
    consistency_seeds = train_cfg.get("consistency_seeds", [42, 123, 777])
    log_freq = max(1, min(10, val_freq // 2))

    global_step = 0
    best_val_loss = float("inf")
    val_loss = float("inf")
    epoch_idx = 0

    def _run_validation(is_final: bool = False) -> float:
        nonlocal best_val_loss
        model.eval()
        unwrapped = accelerator.unwrap_model(model)
        trainable_params = unwrapped.get_trainable_parameters()

        if empty_cache_on_val and torch.cuda.is_available():
            torch.cuda.empty_cache()

        with ema_scope(ema_model, trainable_params), torch.inference_mode(), accelerator.autocast():
            # Deterministic RNG scope for low-variance apples-to-apples val_loss across steps
            fork_devices = [accelerator.device] if accelerator.device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(2026)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(2026)
                val_loss_gpu = torch.zeros((), device=accelerator.device, dtype=torch.float32)
                val_count = 0
                for v_idx, v_batch in enumerate(val_dataloader):
                    if max_val_batches is not None and v_idx >= int(max_val_batches):
                        break
                    val_loss_gpu += (
                        unwrapped(
                            v_batch["pixel_values"],
                            v_batch["radar_condition"],
                            radar_points=v_batch.get("radar_points"),
                            radar_mask=v_batch.get("radar_mask"),
                            radar_stats=v_batch.get("radar_stats"),
                            global_step=global_step,
                        )["loss"]
                        .detach()
                        .float()
                    )
                    val_count += 1
                cur_val_loss = float((val_loss_gpu / max(val_count, 1)).item())

            if accelerator.is_main_process:
                logger.info(f"[Step {global_step}/{max_train_steps}] val_loss={cur_val_loss:.5f}")
                accelerator.log({"val_loss": cur_val_loss}, step=global_step)

                if len(sample_ids) > 0 and (global_step > 0 or is_final):
                    generate_and_save_eval_samples(
                        model=unwrapped,
                        sample_ids=sample_ids,
                        sample_conds=fixed_sample_conds,
                        samples_output_dir=samples_output_dir,
                        trial_output_dir=output_dir,
                        global_step=global_step,
                        num_inference_steps=num_inference_steps,
                        chunk_size=eval_chunk_size,
                        consistency_seeds=consistency_seeds,
                        save_consistency=is_final,
                        guidance_scale=guidance_scale,
                        cfg_rescale=cfg_rescale,
                        scheduler_type=scheduler_type,
                        sample_pts3d=fixed_sample_pts3d,
                        sample_mask3d=fixed_sample_mask3d,
                        sample_stats3d=fixed_sample_stats3d,
                    )

            if global_step > 0 and cur_val_loss < best_val_loss:
                best_val_loss = cur_val_loss
                b_path = os.path.join(output_dir, "checkpoint-best")
                if accelerator.is_main_process:
                    _save_checkpoint_bundle(unwrapped, ema_model, b_path)
                    logger.info(f"Saved new best checkpoint (val_loss={best_val_loss:.5f}) -> '{b_path}'")

            if is_final and global_step > 0 and accelerator.is_main_process:
                f_path = os.path.join(output_dir, "checkpoint-final")
                _save_checkpoint_bundle(unwrapped, ema_model, f_path)
                logger.info(f"Saved final EMA checkpoint (step={global_step}, val_loss={cur_val_loss:.5f}) -> '{f_path}'")

        if empty_cache_on_val and torch.cuda.is_available():
            torch.cuda.empty_cache()
        model.train()
        return cur_val_loss

    progress_bar = tqdm(
        total=max_train_steps,
        desc="Training ControlNet (TJ4DRadSet)",
        disable=not accelerator.is_local_main_process,
    )

    try:
        # Optional step-0 baseline validation loss to verify monotonic improvement during training
        if train_cfg.get("eval_step_zero", False):
            _run_validation(is_final=False)

        model.train()
        log_loss_gpu = torch.zeros((), device=accelerator.device, dtype=torch.float32)
        log_loss_count = 0

        while global_step < max_train_steps:
            epoch_idx += 1
            epoch_loss_gpu = torch.zeros((), device=accelerator.device, dtype=torch.float32)
            epoch_loss_count = 0

            for batch in train_dataloader:
                with accelerator.accumulate(model):
                    out_dict = model(
                        batch["pixel_values"],
                        batch["radar_condition"],
                        radar_points=batch.get("radar_points"),
                        radar_mask=batch.get("radar_mask"),
                        radar_stats=batch.get("radar_stats"),
                        global_step=global_step,
                    )
                    loss = out_dict["loss"]
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                # Accumulate loss on GPU without per-micro-step CPU-GPU sync bubbles
                detached_loss = loss.detach().float()
                log_loss_gpu += detached_loss
                log_loss_count += 1
                epoch_loss_gpu += detached_loss
                epoch_loss_count += 1

                if accelerator.sync_gradients:
                    lr_scheduler.step()
                    unwrapped = accelerator.unwrap_model(model)
                    ema_model.step(unwrapped.get_trainable_parameters())
                    global_step += 1
                    progress_bar.update(1)

                    if accelerator.is_main_process and (global_step % log_freq == 0 or global_step == 1):
                        avg_loss = float((log_loss_gpu / max(log_loss_count, 1)).item())
                        log_loss_gpu.zero_()
                        log_loss_count = 0
                        cur_lr = float(lr_scheduler.get_last_lr()[0])
                        progress_bar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{cur_lr:.2e}")
                        accelerator.log({"train_loss": avg_loss, "lr": cur_lr}, step=global_step)
                        if global_step == 1 or global_step % max(log_freq * 2, 10) == 0:
                            vram_mb = (
                                torch.cuda.max_memory_allocated() / (1024 ** 2)
                                if torch.cuda.is_available()
                                else 0.0
                            )
                            logger.info(
                                f"[Epoch {epoch_idx} | Step {global_step}/{max_train_steps}] "
                                f"train_loss={avg_loss:.5f}, lr={cur_lr:.2e}, peak_vram={vram_mb:.0f} MB"
                            )

                    if global_step % val_freq == 0 and global_step < max_train_steps:
                        val_loss = _run_validation(is_final=False)
                        if trial is not None:
                            trial.report(float(val_loss), global_step)
                            if trial.should_prune():
                                if accelerator.is_main_process:
                                    accelerator.end_training()
                                    shutil.rmtree(output_dir, ignore_errors=True)
                                raise optuna.exceptions.TrialPruned()

                if global_step >= max_train_steps:
                    break

            if accelerator.is_main_process and epoch_loss_count > 0:
                mean_ep_loss = float((epoch_loss_gpu / epoch_loss_count).item())
                logger.info(
                    f"[Epoch {epoch_idx} complete] mean_train_loss={mean_ep_loss:.5f} "
                    f"(global_step={global_step}/{max_train_steps})"
                )

        # Always run final validation + multi-seed consistency generation into outputs/samples
        val_loss = _run_validation(is_final=True)
        if trial is not None:
            trial.report(float(val_loss), global_step)

    finally:
        progress_bar.close()
        if accelerator.is_main_process:
            accelerator.end_training()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return best_val_loss
