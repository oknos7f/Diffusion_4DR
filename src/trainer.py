import os
import yaml
import torch
import shutil
from torch.utils.data import DataLoader

# Enable TF32 for faster matrix multiplication on RTX 4080 SUPER
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, ProjectConfiguration
from tqdm.auto import tqdm
from diffusers.training_utils import EMAModel
from diffusers.optimization import get_scheduler
try:
    import bitsandbytes as bnb
    _BNB_AVAILABLE = getattr(bnb.cextension, "lib", None) is not None
except Exception:
    bnb = None
    _BNB_AVAILABLE = False
from torchvision.utils import save_image
import numpy as np
from torchvision.models import inception_v3
import contextlib
try:
    import optuna
except ImportError:
    optuna = None

from .dataset import RadarCameraDataset, radar_to_condition_tensor
from .models import get_model


@contextlib.contextmanager
def ema_scope(ema, parameters):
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
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def calculate_is(features, num_splits=10):
    probs = torch.nn.functional.softmax(torch.from_numpy(features), dim=1).numpy()
    scores = []
    for i in range(num_splits):
        part = probs[i * (len(probs) // num_splits) : (i + 1) * (len(probs) // num_splits), :]
        if len(part) == 0:
            continue
        py = np.mean(part, axis=0)
        scores.append(np.exp(np.mean([np.sum(p * np.log(np.clip(p / py, 1e-10, None))) for p in part])))
    return np.mean(scores) if scores else 0.0


def get_inception_features(dataloader_or_tensor, device, num_samples=100):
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


def calculate_is_for_best_model(trial, config_path):
    config = load_config(config_path)
    for k, v in trial.params.items():
        if k in config["training"]:
            config["training"][k] = v
        elif k in config["model"]:
            config["model"][k] = v

    data_cfg = config.get("data", {})
    num_workers = int(config.get("hardware", {}).get("dataloader_num_workers", 4))

    model_name = f"{config['model']['backbone']}_{config['model']['encoder']}"
    best_path = os.path.join(
        config["model"].get("output_dir", "outputs"),
        model_name,
        f"trial_{trial.number}",
        "checkpoint-best",
    )
    device = torch.device("cuda")
    model = get_model(config["model"]["backbone"], config["model"]["encoder"], config).to(device)
    ema_path = os.path.join(best_path, "ema_model.bin")
    if os.path.exists(ema_path):
        trainable_module = model.controlnet if hasattr(model, "controlnet") else model.unet
        ema_model = EMAModel(
            trainable_module.parameters(),
            model_cls=type(trainable_module),
            model_config=trainable_module.config,
        )
        ema_model.load_state_dict(torch.load(ema_path, map_location="cpu"))
        ema_model.to(device)
        ema_model.copy_to(trainable_module.parameters())

    model.eval()
    val_dataset = RadarCameraDataset(
        data_dir="dataset",
        num_points=data_cfg.get("rpc_num_points", 4096),
        target_res=data_cfg.get("rgb_target_resolution", 512),
        split="val",
        indices_path=data_cfg.get("val_idx_path"),
        raw_width=data_cfg.get("rgb_raw_width", 2560),
        raw_height=data_cfg.get("rgb_raw_height", 720),
    )
    val_dataloader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=num_workers)

    # Also generate final visual validation images on dataset/samples
    samples_dir = os.path.join("dataset", "samples")
    if os.path.exists(samples_dir):
        sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".npy")])[:8]
        if len(sample_files) > 0:
            calib_params = {
                "rgb_raw_width": data_cfg.get("rgb_raw_width", 2560),
                "rgb_raw_height": data_cfg.get("rgb_raw_height", 720),
            }
            sample_conds = []
            for f in sample_files:
                raw = np.load(os.path.join(samples_dir, f))
                cond_t = radar_to_condition_tensor(
                    raw,
                    target_res=data_cfg.get("rgb_target_resolution", 512),
                    num_points=data_cfg.get("rpc_num_points", 4096),
                    calib_params=calib_params,
                )
                sample_conds.append(cond_t)
            sample_conds = torch.stack(sample_conds).to(device)
            with torch.inference_mode():
                sample_imgs = torch.cat([model.generate(c) for c in torch.split(sample_conds, 4)], dim=0)
            save_image(sample_imgs, os.path.join(best_path, "final_samples.png"), nrow=4)

    fake_images = []
    num_is = config["training"].get("is_sample_count", 1000)
    with torch.inference_mode():
        for i, batch in enumerate(tqdm(val_dataloader, desc="IS Generation")):
            if i * 4 >= num_is:
                break
            fake_images.append(model.generate(batch["radar_condition"].to(device)).cpu())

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
        elif isinstance(v, (list, tuple)):
            sanitized[key] = str(v)
        else:
            sanitized[key] = str(v)
    return sanitized


def train(config_path: str = None, config_override: dict = None, trial=None):
    config = load_config(config_path)
    if config_override:
        for k, v in config_override.items():
            if isinstance(v, dict) and k in config:
                config[k].update(v)
            else:
                config[k] = v

    output_dir = config["model"].get("output_dir", "outputs")
    model_name = f"{config['model']['backbone']}_{config['model']['encoder']}"
    output_dir = os.path.join(output_dir, model_name)
    if trial is not None:
        output_dir = os.path.join(output_dir, f"trial_{trial.number}")

    project_config = ProjectConfiguration(project_dir=output_dir, logging_dir=os.path.join(output_dir, "logs"))
    accelerator = Accelerator(
        mixed_precision=config["hardware"]["mixed_precision"],
        gradient_accumulation_steps=config["training"].get("gradient_accumulation_steps", 1),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        log_with="tensorboard",
        project_config=project_config,
    )

    if accelerator.is_main_process:
        os.makedirs(output_dir, exist_ok=True)
        accelerator.init_trackers("diffusion_4dr_hpo" if trial else "diffusion_4dr", config=sanitize_config(config))

    data_cfg = config.get("data", {})
    num_workers = int(config.get("hardware", {}).get("dataloader_num_workers", 4))

    train_dataset = RadarCameraDataset(
        data_dir="dataset",
        num_points=data_cfg.get("rpc_num_points", 4096),
        target_res=data_cfg.get("rgb_target_resolution", 512),
        split="train",
        indices_path=data_cfg.get("train_idx_path"),
        raw_width=data_cfg.get("rgb_raw_width", 2560),
        raw_height=data_cfg.get("rgb_raw_height", 720),
    )
    val_dataset = RadarCameraDataset(
        data_dir="dataset",
        num_points=data_cfg.get("rpc_num_points", 4096),
        target_res=data_cfg.get("rgb_target_resolution", 512),
        split="val",
        indices_path=data_cfg.get("val_idx_path"),
        raw_width=data_cfg.get("rgb_raw_width", 2560),
        raw_height=data_cfg.get("rgb_raw_height", 720),
    )

    micro_bs = config["training"].get("micro_batch_size", 1)
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=micro_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(accelerator.device.type == "cuda"),
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=micro_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(accelerator.device.type == "cuda"),
    )

    model = get_model(config["model"]["backbone"], config["model"]["encoder"], config).to(accelerator.device)
    trainable_module = model.controlnet if hasattr(model, "controlnet") else model.unet

    if config["hardware"].get("gradient_checkpointing"):
        trainable_module.enable_gradient_checkpointing()
    if config["hardware"].get("enable_sdpa"):
        from diffusers.models.attention_processor import AttnProcessor2_0
        if hasattr(model, "unet") and hasattr(model.unet, "set_attn_processor"):
            model.unet.set_attn_processor(AttnProcessor2_0())
        if hasattr(trainable_module, "set_attn_processor"):
            trainable_module.set_attn_processor(AttnProcessor2_0())

    use_8bit = config["hardware"].get("use_8bit_adam") and accelerator.device.type == "cuda" and _BNB_AVAILABLE
    optim_cls = bnb.optim.AdamW8bit if use_8bit else torch.optim.AdamW
    optimizer = optim_cls(
        model.get_trainable_parameters(),
        lr=float(config["training"].get("learning_rate", 2e-5)),
        weight_decay=float(config["training"].get("weight_decay", 1e-2)),
    )

    lr_scheduler = get_scheduler(
        config["training"].get("lr_scheduler", "cosine_with_warmup"),
        optimizer=optimizer,
        num_warmup_steps=config["training"].get("warmup_steps", 500)
        * config["training"].get("gradient_accumulation_steps", 1),
        num_training_steps=config["training"]["max_train_steps"]
        * config["training"].get("gradient_accumulation_steps", 1),
    )

    ema_model = EMAModel(
        trainable_module.parameters(),
        model_cls=type(trainable_module),
        model_config=trainable_module.config,
    )
    model, optimizer, train_dataloader, val_dataloader, lr_scheduler = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader, lr_scheduler
    )
    ema_model.to(accelerator.device)

    # Load fixed validation samples from dataset/samples for periodic visual validation
    fixed_sample_batch = []
    samples_dir = os.path.join("dataset", "samples")
    if os.path.exists(samples_dir):
        calib_params = {
            "rgb_raw_width": data_cfg.get("rgb_raw_width", 2560),
            "rgb_raw_height": data_cfg.get("rgb_raw_height", 720),
        }
        sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".npy")])[:8]
        for f in sample_files:
            raw = np.load(os.path.join(samples_dir, f))
            cond_tensor = radar_to_condition_tensor(
                raw,
                target_res=data_cfg.get("rgb_target_resolution", 512),
                num_points=data_cfg.get("rpc_num_points", 4096),
                calib_params=calib_params,
            )
            fixed_sample_batch.append(cond_tensor)
        if len(fixed_sample_batch) > 0:
            fixed_sample_batch = torch.stack(fixed_sample_batch).to(accelerator.device)

    global_step, best_val_loss, val_loss, last_checkpoint_path = 0, float("inf"), float("inf"), None
    progress_bar = tqdm(total=config["training"]["max_train_steps"], disable=not accelerator.is_local_main_process)

    try:
        while global_step < config["training"]["max_train_steps"]:
            for batch in train_dataloader:
                model.train()
                with accelerator.accumulate(model):
                    loss = model(batch["pixel_values"], batch["radar_condition"])["loss"]
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                if accelerator.sync_gradients:
                    unwrapped = accelerator.unwrap_model(model)
                    target_mod = unwrapped.controlnet if hasattr(unwrapped, "controlnet") else unwrapped.unet
                    ema_model.step(target_mod.parameters())
                    progress_bar.update(1)
                    global_step += 1

                    if global_step % config["training"].get("val_loss_frequency", 250) == 0:
                        model.eval()
                        with ema_scope(ema_model, target_mod.parameters()), torch.inference_mode(), accelerator.autocast():
                            val_loss = sum(
                                model(b["pixel_values"], b["radar_condition"])["loss"].item()
                                for b in val_dataloader
                            ) / len(val_dataloader)
                            if len(fixed_sample_batch) > 0:
                                imgs = torch.cat(
                                    [
                                        unwrapped.generate(c)
                                        for c in torch.split(
                                            fixed_sample_batch, config["training"].get("micro_batch_size", 4)
                                        )
                                    ],
                                    dim=0,
                                )
                                if accelerator.is_main_process:
                                    save_image(imgs, os.path.join(output_dir, f"sample_{global_step}.png"), nrow=4)
                                    accelerator.log({"val_loss": val_loss}, step=global_step)

                            if val_loss < best_val_loss:
                                best_val_loss = val_loss
                                ckpt_path = os.path.join(output_dir, f"checkpoint-{global_step}")
                                accelerator.save_state(ckpt_path)
                                if accelerator.is_main_process:
                                    torch.save(ema_model.state_dict(), os.path.join(ckpt_path, "ema_model.bin"))
                                    b_path = os.path.join(output_dir, "checkpoint-best")
                                    if os.path.exists(b_path):
                                        shutil.rmtree(b_path)
                                    shutil.copytree(ckpt_path, b_path)
                                    if (
                                        last_checkpoint_path
                                        and os.path.exists(last_checkpoint_path)
                                        and "best" not in last_checkpoint_path
                                    ):
                                        shutil.rmtree(last_checkpoint_path)
                                    last_checkpoint_path = ckpt_path

                            if trial:
                                trial.report(float(val_loss), global_step)
                                if trial.should_prune():
                                    if accelerator.is_main_process:
                                        accelerator.end_training()
                                        shutil.rmtree(output_dir, ignore_errors=True)
                                    raise optuna.exceptions.TrialPruned()

                if global_step >= config["training"]["max_train_steps"]:
                    break
    finally:
        if accelerator.is_main_process:
            accelerator.end_training()
    return best_val_loss
