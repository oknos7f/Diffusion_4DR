import os
import yaml
import torch
from torch.utils.data import DataLoader
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from tqdm.auto import tqdm
from diffusers.training_utils import EMAModel
import bitsandbytes as bnb

from .dataset import RadarCameraDataset
from .models import get_model

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train(config_path: str):
    """
    Main training loop utilizing Accelerate for DDP, AMP, and abstraction of CUDA runtimes.
    Supports modular switching between SD1.5/SD3 and PointNet++/PointPillars.
    """
    config = load_config(config_path)
    
    # Setup Accelerator
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision=config["hardware"]["mixed_precision"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        kwargs_handlers=[ddp_kwargs]
    )

    # Initialize Dataset and DataLoader
    train_dataset = RadarCameraDataset(
        data_dir="dataset",
        num_points=config["data"]["rpc_num_points"],
        target_res=config["data"]["rgb_target_resolution"],
        split="train"
    )
    val_dataset = RadarCameraDataset(
        data_dir="dataset",
        num_points=config["data"]["rpc_num_points"],
        target_res=config["data"]["rgb_target_resolution"],
        split="val"
    )
    
    train_dataloader = DataLoader(
        train_dataset, 
        batch_size=config["training"]["micro_batch_size"], 
        shuffle=True, 
        num_workers=config["hardware"]["dataloader_num_workers"]
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config["training"]["micro_batch_size"],
        shuffle=False,
        num_workers=config["hardware"]["dataloader_num_workers"]
    )

    model = get_model(config)
    
    # 2. 최적화 대상 파라미터 분리 및 Optimizer 초기화 (메모리 효율을 위한 8-bit AdamW 채택)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.AdamW8bit(
        trainable_params,
        lr=float(config["training"].get("learning_rate", 1e-4)),
        weight_decay=float(config["training"].get("weight_decay", 1e-2))
    )

    # SD 아키텍처에 따라 타겟 파라미터 동적 매핑
    current_model_params = model.unet.parameters() if hasattr(model, "unet") else model.transformer.parameters()
    ema_model = EMAModel(current_model_params, model_cls=type(model), model_config=config)

    # Prepare for DDP and AMP
    model, optimizer, train_dataloader, val_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader, val_dataloader
    )
    
    ema_model.to(accelerator.device)

    # Train loop
    global_step = 0
    max_train_steps = config["training"]["max_train_steps"]
    progress_bar = tqdm(total=max_train_steps, disable=not accelerator.is_local_main_process)
    
    model.train()
    
    while global_step < max_train_steps:
        for batch in train_dataloader:
            with accelerator.accumulate(model):
                pixel_values = batch["pixel_values"]
                radar_condition = batch["radar_condition"]
                
                loss_dict = model(pixel_values, radar_condition)
                loss = loss_dict["loss"]
                
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)
                
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                current_model_params = model.unet.parameters() if hasattr(model, "unet") else model.transformer.parameters()
                ema_model.step(current_model_params)
                progress_bar.update(1)
                global_step += 1
                
                # Evaluation every N steps (e.g., 500)
                if global_step % 500 == 0:
                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for val_batch in val_dataloader:
                            v_pixel = val_batch["pixel_values"]
                            v_radar = val_batch["radar_condition"]
                            v_loss = model(v_pixel, v_radar)["loss"]
                            val_loss += v_loss.item()
                    
                    avg_val_loss = val_loss / len(val_dataloader)
                    accelerator.print(f"Step {global_step}: Val Loss = {avg_val_loss:.4f}")
                    model.train()

            if global_step >= max_train_steps:
                break
                
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print("Training completed. Ready for inference deployment.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config yaml")
    args = parser.parse_args()
    train(args.config)
