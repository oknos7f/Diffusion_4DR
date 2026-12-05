import argparse
import os
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.utils import save_image

from src.dataset import (
    build_tj4d_splits,
    get_default_calib_for_frame,
    load_kitti_calib,
    load_radar_point_cloud,
    project_radar_to_2d,
    radar_to_condition_tensor,
)
from src.models import get_model
from src.trainer import deep_update


def parse_args():
    parser = argparse.ArgumentParser(
        description="TJ4DRadSet E2E Pipeline Verification (Default: RTX 4080 SUPER 16GB; --local: RTX 4050 6GB)"
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use local RTX 4050 (6GB VRAM) memory-saving profile (bf16 weights, grad checkpointing, VAE slicing).",
    )
    return parser.parse_args()


def run_e2e_verification(local_mode: bool = False):
    profile_name = "LOCAL (RTX 4050 6GB)" if local_mode else "DEFAULT (RTX 4080 SUPER 16GB)"
    print("=" * 70)
    print(f"[E2E Verification] TJ4DRadSet 4D Radar -> ControlNet SD 1.5 [{profile_name}]")
    print("=" * 70)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if local_mode and "local_profile" in config:
        deep_update(config["hardware"], config["local_profile"].get("hardware", {}))
        deep_update(config["training"], config["local_profile"].get("training", {}))

    hw_cfg = config["hardware"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    data_dir = data_cfg.get("data_dir", "dataset")
    target_res = int(data_cfg.get("rgb_target_resolution", 512))
    proj_params = dict(data_cfg.get("projection", {}) or {})
    proj_params["raw_width"] = data_cfg.get("rgb_raw_width", 1280)
    proj_params["raw_height"] = data_cfg.get("rgb_raw_height", 960)
    proj_params["target_res"] = target_res

    # 1. Verify leak-free sequence splits
    train_ids, val_ids, excluded_seqs = build_tj4d_splits(
        data_dir=data_dir,
        holdout_sequences=data_cfg.get("holdout_sequences"),
    )
    train_seqs = {fid[:2] for fid in train_ids}
    val_seqs = {fid[:2] for fid in val_ids}
    assert len(train_seqs & val_seqs) == 0, "Train/Val sequence overlap!"
    assert len((train_seqs | val_seqs) & set(excluded_seqs)) == 0, "Holdout sequence leaked!"
    print(
        f"[1/4] Leak-free splits verified: train={len(train_ids)} ({len(train_seqs)} seqs), "
        f"val={len(val_ids)} ({len(val_seqs)} seqs), excluded={excluded_seqs}"
    )

    # 2. Verify isolated dataset/samples projection (zero-drop policy)
    samples_dir = os.path.join(data_dir, "samples")
    sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".bin")])[:8]
    if len(sample_files) != 8:
        raise RuntimeError(f"Expected 8 isolated .bin RPC samples in '{samples_dir}', found {len(sample_files)}")

    out_cond_dir = os.path.join("outputs", "e2e_verification", "conditions_2d")
    out_gen_dir = os.path.join("outputs", "e2e_verification", "generated_rgb")
    os.makedirs(out_cond_dir, exist_ok=True)
    os.makedirs(out_gen_dir, exist_ok=True)

    condition_tensors = []
    for fname in sample_files:
        fid = os.path.splitext(fname)[0]
        bin_path = os.path.join(samples_dir, fname)
        calib_path = os.path.join(samples_dir, f"{fid}.txt")
        pts = load_radar_point_cloud(bin_path)
        calib = load_kitti_calib(calib_path) if os.path.isfile(calib_path) else get_default_calib_for_frame(fid)
        assert pts.ndim == 2 and pts.shape[1] == 8, f"Expected (N, 8) TJ4D radar points, got {pts.shape}"

        cond_map_uint8 = project_radar_to_2d(pts, calib=calib, target_res=target_res, proj_params=proj_params)
        assert cond_map_uint8.shape == (target_res, target_res, 3)
        assert cond_map_uint8.dtype == np.uint8

        active_mask = np.any(cond_map_uint8 > 0, axis=-1)
        print(
            f"  - {fid}: pts={pts.shape[0]:4d}, active={active_mask.mean()*100:5.2f}%, "
            f"R(Power)={cond_map_uint8[:,:,0][active_mask].mean():5.1f}, "
            f"G(Near)={cond_map_uint8[:,:,1][active_mask].mean():5.1f}, "
            f"B(Vr)={cond_map_uint8[:,:,2][active_mask].mean():5.1f}"
        )

        Image.fromarray(cond_map_uint8).save(os.path.join(out_cond_dir, f"{fid}_cond.png"))
        cond_t = radar_to_condition_tensor(pts, calib=calib, target_res=target_res, proj_params=proj_params)
        condition_tensors.append(cond_t)

    batch_conditions = torch.stack(condition_tensors, dim=0)
    print(f"[2/4] Batch Condition Tensor: shape={tuple(batch_conditions.shape)}, range=[{batch_conditions.min():.3f}, {batch_conditions.max():.3f}]")

    # 3. Verify Frozen SD 1.5 + ControlNet + Pinhole PhysicsAdapter on CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_bf16_weights = bool(hw_cfg.get("bf16_weights", False)) and device.type == "cuda" and weight_dtype == torch.bfloat16
    print(
        f"[3/4] Loading SD 1.5 ControlNet on device={device}, frozen_dtype={weight_dtype}, "
        f"bf16_weights={use_bf16_weights}, grad_ckpt={hw_cfg.get('gradient_checkpointing')}, "
        f"vae_slicing={hw_cfg.get('vae_slicing')}..."
    )

    model = get_model(config["model"]["backbone"], config["model"]["encoder"], config)
    if use_bf16_weights:
        model.to(device=device, dtype=torch.bfloat16)
    else:
        model.cast_frozen_to(device, weight_dtype)
        model.controlnet.to(device=device, dtype=torch.float32)
        model.physics_adapter.to(device=device, dtype=torch.float32)

    if hw_cfg.get("gradient_checkpointing", False):
        model.controlnet.enable_gradient_checkpointing()
        model.unet.enable_gradient_checkpointing()

    if hw_cfg.get("enable_sdpa", True):
        from diffusers.models.attention_processor import AttnProcessor2_0
        model.unet.set_attn_processor(AttnProcessor2_0())
        model.controlnet.set_attn_processor(AttnProcessor2_0())

    unet_trainable = sum(p.numel() for p in model.unet.parameters() if p.requires_grad)
    vae_trainable = sum(p.numel() for p in model.vae.parameters() if p.requires_grad)
    controlnet_trainable = sum(p.numel() for p in model.controlnet.parameters() if p.requires_grad)
    adapter_trainable = sum(p.numel() for p in model.physics_adapter.parameters() if p.requires_grad)
    assert unet_trainable == 0 and vae_trainable == 0
    assert controlnet_trainable > 0 and adapter_trainable > 0

    zero_conv_max_abs = max(
        model.controlnet.controlnet_cond_embedding.conv_out.weight.abs().max().item(),
        model.controlnet.controlnet_mid_block.weight.abs().max().item(),
        max(b.weight.abs().max().item() for b in model.controlnet.controlnet_down_blocks),
        model.physics_adapter.proj_out.weight.abs().max().item(),
    )
    assert zero_conv_max_abs == 0.0, f"Zero-Convolutions not zero-initialized! max_abs={zero_conv_max_abs}"
    print(
        f"  - Frozen U-Net={unet_trainable}, Frozen VAE={vae_trainable}, "
        f"ControlNet={controlnet_trainable:,}, PhysicsAdapter={adapter_trainable:,}, ZeroConv={zero_conv_max_abs:.1f}"
    )

    # 4. Run 2-step batched inference + 1-step training forward/backward
    eval_chunk = int(train_cfg.get("eval_chunk_size", 8))
    train_bs = 1 if local_mode else 2
    print(f"[4/4] Verifying CUDA inference (chunk={eval_chunk}) & training forward/backward (bs={train_bs})...")
    model.eval()
    with torch.inference_mode():
        gen_chunks = [
            model.generate(
                batch_conditions[i : i + eval_chunk].to(device),
                num_inference_steps=2,
                seed=42 + i,
            ).cpu()
            for i in range(0, len(sample_files), eval_chunk)
        ]
        gen_imgs = torch.cat(gen_chunks, dim=0)
    assert gen_imgs.shape == (8, 3, target_res, target_res) and not torch.isnan(gen_imgs).any()
    for i, fname in enumerate(sample_files):
        fid = os.path.splitext(fname)[0]
        save_image(gen_imgs[i], os.path.join(out_gen_dir, f"{fid}_gen_2step.png"))

    model.train()
    dummy_rgb = torch.randn((train_bs, 3, target_res, target_res), device=device).clamp(-1.0, 1.0)
    with torch.amp.autocast("cuda", dtype=weight_dtype, enabled=(device.type == "cuda")):
        loss = model(dummy_rgb, batch_conditions[:train_bs].to(device))["loss"]
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.get_trainable_parameters() if p.grad is not None)
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"  - 1-Step Forward/Backward Loss={loss.item():.4f}, GradNormSum={grad_norm:.4f}, PeakVRAM={vram_mb:.0f} MB")
    print("=" * 70)
    print(f"[SUCCESS] All TJ4DRadSet E2E checks passed ({profile_name})!")
    print("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    run_e2e_verification(local_mode=args.local)
