import argparse
import os
import numpy as np
import torch
import yaml
from PIL import Image
from torchvision.utils import save_image

from src.dataset import (
    accumulate_multiframe_radar,
    build_tj4d_splits,
    extract_global_3d_radar_features,
    get_default_calib_for_frame,
    load_kitti_calib,
    load_radar_point_cloud,
    radar_to_condition_tensor,
    resolve_target_hw,
    resolve_tj4d_paths,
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
    parser.add_argument(
        "--override-json",
        type=str,
        default="{}",
        help="Optional JSON dict of config overrides for testing specific Phase 3+ modules.",
    )
    return parser.parse_args()


def run_e2e_verification(local_mode: bool = False, override_json: str = "{}"):
    import json
    profile_name = "LOCAL (RTX 4050 6GB)" if local_mode else "DEFAULT (RTX 4080 SUPER 16GB)"
    print("=" * 70)
    print(f"[E2E Verification] TJ4DRadSet 4D Radar -> ControlNet SD 1.5 [{profile_name}]")
    print("=" * 70)

    with open("config.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if override_json and override_json != "{}":
        deep_update(config, json.loads(override_json))

    if local_mode and "local_profile" in config:
        deep_update(config["hardware"], config["local_profile"].get("hardware", {}))
        deep_update(config["training"], config["local_profile"].get("training", {}))

    hw_cfg = config["hardware"]
    train_cfg = config["training"]
    data_cfg = config["data"]
    model_cfg = config["model"]
    data_dir = data_cfg.get("data_dir", "dataset")
    target_res = int(data_cfg.get("rgb_target_resolution", 512))
    proj_params = dict(data_cfg.get("projection", {}) or {})
    proj_params["raw_width"] = data_cfg.get("rgb_raw_width", 1280)
    proj_params["raw_height"] = data_cfg.get("rgb_raw_height", 960)
    proj_params["target_res"] = target_res
    if data_cfg.get("rgb_target_width") is not None:
        proj_params["target_width"] = int(data_cfg["rgb_target_width"])
    if data_cfg.get("rgb_target_height") is not None:
        proj_params["target_height"] = int(data_cfg["rgb_target_height"])

    target_h, target_w = resolve_target_hw(target_res, proj_params)
    cond_ch = int(model_cfg.get("conditioning_channels", 6))

    # 1. Verify leak-free sequence splits
    train_ids, val_ids, excluded_seqs = build_tj4d_splits(
        data_dir=data_dir,
        holdout_sequences=data_cfg.get("holdout_sequences"),
        include_unlabeled_train_frames=bool(data_cfg.get("include_unlabeled_train_frames", False)),
    )
    train_seqs = {fid[:2] for fid in train_ids}
    val_seqs = {fid[:2] for fid in val_ids}
    assert len(train_seqs & val_seqs) == 0, "Train/Val sequence overlap!"
    assert len((train_seqs | val_seqs) & set(excluded_seqs)) == 0, "Holdout sequence leaked!"
    print(
        f"[1/4] Leak-free splits verified: train={len(train_ids)} ({len(train_seqs)} seqs), "
        f"val={len(val_ids)} ({len(val_seqs)} seqs), excluded={excluded_seqs}"
    )

    # 2. Verify isolated dataset/samples projection (Zero-Drop, S1/S2/S3)
    samples_dir = os.path.join(data_dir, "samples")
    sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".bin")])[:8]
    if len(sample_files) != 8:
        raise RuntimeError(f"Expected 8 isolated .bin RPC samples in '{samples_dir}', found {len(sample_files)}")

    out_cond_dir = os.path.join("outputs", "e2e_verification", "conditions_2d")
    out_gen_dir = os.path.join("outputs", "e2e_verification", "generated_rgb")
    os.makedirs(out_cond_dir, exist_ok=True)
    os.makedirs(out_gen_dir, exist_ok=True)

    use_3d = bool(model_cfg.get("use_global_3d_encoder", False))
    max_3d_pts = int(data_cfg.get("max_3d_points", 2048))
    multiframe_k = int(data_cfg.get("multiframe_k", 0))
    velo_dir = resolve_tj4d_paths(data_dir)["velodyne_dir"] if multiframe_k > 0 else None
    condition_tensors = []
    pts3d_list, mask3d_list, stats3d_list = [], [], []
    for fname in sample_files:
        fid = os.path.splitext(fname)[0]
        bin_path = os.path.join(samples_dir, fname)
        calib_path = os.path.join(samples_dir, f"{fid}.txt")
        if multiframe_k > 0 and velo_dir:
            pts, dt_norm = accumulate_multiframe_radar(fid, velo_dir, num_past_frames=multiframe_k)
        else:
            pts = load_radar_point_cloud(bin_path)
            dt_norm = None
        calib = load_kitti_calib(calib_path) if os.path.isfile(calib_path) else get_default_calib_for_frame(fid)
        assert pts.ndim == 2 and pts.shape[1] == 8, f"Expected (N, 8) TJ4D radar points, got {pts.shape}"

        cond_t = radar_to_condition_tensor(pts, calib=calib, target_res=target_res, proj_params=proj_params, dt_norm=dt_norm)
        assert cond_t.shape == (cond_ch, target_h, target_w), f"Expected {(cond_ch, target_h, target_w)}, got {tuple(cond_t.shape)}"
        assert not torch.isnan(cond_t).any(), f"NaN found in condition tensor for {fid}"

        if use_3d:
            p3, m3, s3 = extract_global_3d_radar_features(pts, max_points=max_3d_pts, proj_params=proj_params, dt_norm=dt_norm)
            assert p3.shape == (max_3d_pts, 9) and m3.shape == (max_3d_pts,) and s3.shape == (16,)
            assert not torch.isnan(p3).any() and not torch.isnan(s3).any()
            pts3d_list.append(p3)
            mask3d_list.append(m3)
            stats3d_list.append(s3)

        conf_idx = 3 if cond_ch == 6 else (4 if cond_ch == 8 else 0)
        active = cond_t[conf_idx] > 0.004
        print(
            f"  - {fid}: pts={pts.shape[0]:4d}, shape={tuple(cond_t.shape)}, active={active.float().mean()*100:5.2f}%, "
            f"Pwr={cond_t[0][active].mean():.3f}, Near={cond_t[1][active].mean():.3f}, Vel={cond_t[2][active].mean():.3f}"
        )

        vis_rgb = (cond_t[:3].permute(1, 2, 0).numpy().clip(0, 1) * 255.0).round().astype(np.uint8)
        Image.fromarray(vis_rgb).save(os.path.join(out_cond_dir, f"{fid}_cond.png"))
        condition_tensors.append(cond_t)

    batch_conditions = torch.stack(condition_tensors, dim=0)
    batch_pts3d = torch.stack(pts3d_list, dim=0) if use_3d else None
    batch_mask3d = torch.stack(mask3d_list, dim=0) if use_3d else None
    batch_stats3d = torch.stack(stats3d_list, dim=0) if use_3d else None
    print(f"[2/4] Batch Condition Tensor: shape={tuple(batch_conditions.shape)}, range=[{batch_conditions.min():.3f}, {batch_conditions.max():.3f}]")

    # 3. Verify Strict Frozen SD 1.5 + ControlNet + Multi-Channel PhysicsAdapter + S4 Domain Tokens
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    use_bf16_weights = bool(hw_cfg.get("bf16_weights", False)) and device.type == "cuda" and weight_dtype == torch.bfloat16
    print(
        f"[3/4] Loading SD 1.5 ControlNet ({cond_ch}ch, {target_w}x{target_h}) on device={device}, "
        f"frozen_dtype={weight_dtype}, domain_prompt={model_cfg.get('use_learnable_domain_prompt', False)}..."
    )

    model = get_model(model_cfg["backbone"], model_cfg["encoder"], config)
    if use_bf16_weights:
        model.to(device=device, dtype=torch.bfloat16)
    else:
        model.cast_frozen_to(device, weight_dtype)
        model.controlnet.to(device=device, dtype=torch.float32)
        model.physics_adapter.to(device=device, dtype=torch.float32)
        if getattr(model, "domain_prompt_delta", None) is not None:
            model.domain_prompt_delta.data = model.domain_prompt_delta.data.to(device=device, dtype=torch.float32)
        if getattr(model, "global_3d_encoder", None) is not None:
            model.global_3d_encoder.to(device=device, dtype=torch.float32)

    if hw_cfg.get("gradient_checkpointing", False):
        model.controlnet.enable_gradient_checkpointing()
        model.unet.enable_gradient_checkpointing()
    elif hw_cfg.get("unet_gradient_checkpointing", False):
        model.unet.enable_gradient_checkpointing()

    if hw_cfg.get("enable_sdpa", True):
        from diffusers.models.attention_processor import AttnProcessor2_0
        model.unet.set_attn_processor(AttnProcessor2_0())
        model.controlnet.set_attn_processor(AttnProcessor2_0())

    unet_trainable = sum(p.numel() for p in model.unet.parameters() if p.requires_grad)
    vae_trainable = sum(p.numel() for p in model.vae.parameters() if p.requires_grad)
    controlnet_trainable = sum(p.numel() for p in model.controlnet.parameters() if p.requires_grad)
    adapter_trainable = sum(p.numel() for p in model.physics_adapter.parameters() if p.requires_grad)
    domain_trainable = (
        model.domain_prompt_delta.numel()
        if getattr(model, "domain_prompt_delta", None) is not None and model.domain_prompt_delta.requires_grad
        else 0
    )
    g3d_trainable = (
        sum(p.numel() for p in model.global_3d_encoder.parameters() if p.requires_grad)
        if getattr(model, "global_3d_encoder", None) is not None
        else 0
    )
    assert unet_trainable == 0 and vae_trainable == 0, "Strict Frozen Base Model violated!"
    assert controlnet_trainable > 0 and adapter_trainable > 0

    zero_checks = [
        model.controlnet.controlnet_cond_embedding.conv_out.weight.abs().max().item(),
        model.controlnet.controlnet_mid_block.weight.abs().max().item(),
        max(b.weight.abs().max().item() for b in model.controlnet.controlnet_down_blocks),
        model.physics_adapter.proj_out.weight.abs().max().item(),
    ]
    if getattr(model, "domain_prompt_delta", None) is not None:
        zero_checks.append(model.domain_prompt_delta.abs().max().item())
    if getattr(model, "global_3d_encoder", None) is not None:
        zero_checks.append(model.global_3d_encoder.out_proj.weight.abs().max().item())
    zero_conv_max_abs = max(zero_checks)
    assert zero_conv_max_abs == 0.0, f"Zero-init modules not zero-initialized! max_abs={zero_conv_max_abs}"
    print(
        f"  - Frozen U-Net={unet_trainable}, Frozen VAE={vae_trainable}, "
        f"ControlNet={controlnet_trainable:,}, PhysicsAdapter={adapter_trainable:,}, "
        f"DomainTokens={domain_trainable:,}, Global3D={g3d_trainable:,}, ZeroInit={zero_conv_max_abs:.1f}"
    )

    # 4. Run 2-step Control-CFG batched inference + 1-step training forward/backward
    eval_chunk = int(train_cfg.get("eval_chunk_size", 4))
    train_bs = 1 if local_mode else 4
    g_scale = float(train_cfg.get("guidance_scale", 3.0))
    cfg_res = float(train_cfg.get("cfg_rescale", 0.7))
    print(
        f"[4/4] Verifying CUDA inference (chunk={eval_chunk}, CFG={g_scale}, rescale={cfg_res}) "
        f"& training forward/backward (bs={train_bs})..."
    )
    model.eval()
    with torch.inference_mode():
        gen_chunks = []
        for i in range(0, len(sample_files), eval_chunk):
            kw = {}
            if use_3d:
                kw["radar_points"] = batch_pts3d[i : i + eval_chunk].to(device)
                kw["radar_mask"] = batch_mask3d[i : i + eval_chunk].to(device)
                kw["radar_stats"] = batch_stats3d[i : i + eval_chunk].to(device)
            gen_chunks.append(
                model.generate(
                    batch_conditions[i : i + eval_chunk].to(device),
                    num_inference_steps=2,
                    seed=42 + i,
                    guidance_scale=g_scale,
                    cfg_rescale=cfg_res,
                    scheduler_type=str(train_cfg.get("scheduler_type", "ddim")),
                    **kw,
                ).cpu()
            )
        gen_imgs = torch.cat(gen_chunks, dim=0)
    assert gen_imgs.shape == (8, 3, target_h, target_w) and not torch.isnan(gen_imgs).any()
    for i, fname in enumerate(sample_files):
        fid = os.path.splitext(fname)[0]
        save_image(gen_imgs[i], os.path.join(out_gen_dir, f"{fid}_gen_2step.png"))

    model.train()
    dummy_rgb = torch.randn((train_bs, 3, target_h, target_w), device=device).clamp(-1.0, 1.0)
    fwd_kw = {}
    if use_3d:
        fwd_kw["radar_points"] = batch_pts3d[:train_bs].to(device)
        fwd_kw["radar_mask"] = batch_mask3d[:train_bs].to(device)
        fwd_kw["radar_stats"] = batch_stats3d[:train_bs].to(device)
    with torch.amp.autocast("cuda", dtype=weight_dtype, enabled=(device.type == "cuda")):
        out_dict = model(dummy_rgb, batch_conditions[:train_bs].to(device), **fwd_kw)
        loss = out_dict["loss"]
    loss.backward()
    grad_norm = sum(p.grad.norm().item() for p in model.get_trainable_parameters() if p.grad is not None)
    if getattr(model, "domain_prompt_delta", None) is not None:
        assert model.domain_prompt_delta.grad is not None and model.domain_prompt_delta.grad.abs().max().item() > 0.0, \
            "Domain prompt tokens received zero gradient!"
    if getattr(model, "global_3d_encoder", None) is not None:
        g3d_out_grad = model.global_3d_encoder.out_proj.weight.grad
        assert g3d_out_grad is not None and g3d_out_grad.abs().max().item() > 0.0, \
            "Global3DRadarEncoder out_proj received zero gradient!"
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"  - 1-Step Forward/Backward Loss={loss.item():.4f}, GradNormSum={grad_norm:.4f}, PeakVRAM={vram_mb:.0f} MB")
    print("=" * 70)
    print(f"[SUCCESS] All TJ4DRadSet E2E checks passed ({profile_name})!")
    print("=" * 70)


if __name__ == "__main__":
    args = parse_args()
    run_e2e_verification(local_mode=args.local, override_json=args.override_json)
