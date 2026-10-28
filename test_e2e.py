import os
import yaml
import torch
import numpy as np
from PIL import Image
from torchvision.utils import save_image

from src.dataset import (
    extract_radar_point_cloud,
    project_radar_to_2d,
    radar_to_condition_tensor,
)
from src.models import get_model


def run_e2e_verification():
    print("=" * 70)
    print("[E2E Verification] 4D Radar 2D Projection + ControlNet SD 1.5 Pipeline")
    print("=" * 70)

    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    target_res = config["data"].get("rgb_target_resolution", 512)
    num_points = config["data"].get("rpc_num_points", 4096)
    samples_dir = os.path.join("dataset", "samples")

    sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".npy")])
    if not sample_files:
        raise FileNotFoundError(f"No .npy files found in {samples_dir}")

    print(f"[1/4] Found {len(sample_files)} radar samples in '{samples_dir}': {sample_files}")

    out_cond_dir = os.path.join("outputs", "e2e_verification", "conditions_2d")
    out_gen_dir = os.path.join("outputs", "e2e_verification", "generated_rgb")
    os.makedirs(out_cond_dir, exist_ok=True)
    os.makedirs(out_gen_dir, exist_ok=True)

    condition_tensors = []
    for fname in sample_files:
        fpath = os.path.join(samples_dir, fname)
        raw_radar = np.load(fpath)
        pts = extract_radar_point_cloud(raw_radar, num_points=num_points)
        assert pts.shape == (num_points, 5), f"Unexpected point cloud shape: {pts.shape}"

        cond_map_uint8 = project_radar_to_2d(raw_radar, target_res=target_res, num_points=num_points)
        assert cond_map_uint8.shape == (target_res, target_res, 3), f"Unexpected cond map shape: {cond_map_uint8.shape}"
        assert cond_map_uint8.dtype == np.uint8, f"Expected uint8, got {cond_map_uint8.dtype}"

        non_zero_pixels = int(np.any(cond_map_uint8 > 0, axis=-1).sum())
        r_vals = cond_map_uint8[:, :, 0][cond_map_uint8[:, :, 0] > 0]
        g_vals = cond_map_uint8[:, :, 1][cond_map_uint8[:, :, 1] > 0]
        b_vals = cond_map_uint8[:, :, 2][cond_map_uint8[:, :, 2] > 0]

        print(
            f"  - {fname}: raw={raw_radar.shape} -> pts={pts.shape} (Az,El,R,D,P) -> "
            f"2D Map={cond_map_uint8.shape}, active_pixels={non_zero_pixels}, "
            f"R(Doppler)=[{r_vals.min()},{r_vals.max()}], "
            f"G(Range)=[{g_vals.min()},{g_vals.max()}], "
            f"B(Power)=[{b_vals.min()},{b_vals.max()}]"
        )

        stem = os.path.splitext(fname)[0]
        Image.fromarray(cond_map_uint8).save(os.path.join(out_cond_dir, f"{stem}_cond.png"))
        cond_tensor = radar_to_condition_tensor(raw_radar, target_res=target_res, num_points=num_points)
        condition_tensors.append(cond_tensor)

    batch_conditions = torch.stack(condition_tensors, dim=0)
    print(f"[2/4] Batch Condition Tensor prepared: shape={batch_conditions.shape}, range=[{batch_conditions.min():.3f}, {batch_conditions.max():.3f}]")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"[3/4] Initializing ControlNet + Frozen SD 1.5 Model on device={device}, dtype={dtype}...")

    model = get_model(config["model"]["backbone"], config["model"]["encoder"], config).to(device=device, dtype=dtype)

    # Verify Base U-Net & VAE are frozen and ControlNet is trainable
    unet_trainable = sum(p.numel() for p in model.unet.parameters() if p.requires_grad)
    vae_trainable = sum(p.numel() for p in model.vae.parameters() if p.requires_grad)
    controlnet_trainable = sum(p.numel() for p in model.controlnet.parameters() if p.requires_grad)
    assert unet_trainable == 0, f"Base U-Net must be frozen, but has {unet_trainable} trainable params!"
    assert vae_trainable == 0, f"VAE must be frozen, but has {vae_trainable} trainable params!"
    assert controlnet_trainable > 0, "ControlNet must have trainable parameters!"

    # Verify Zero-Convolution weights are initialized to zero
    zero_conv_max_abs = max(
        model.controlnet.controlnet_cond_embedding.conv_out.weight.abs().max().item(),
        model.controlnet.controlnet_mid_block.weight.abs().max().item(),
        max(b.weight.abs().max().item() for b in model.controlnet.controlnet_down_blocks),
    )
    assert zero_conv_max_abs == 0.0, f"Zero-Convolutions not zero-initialized! max_abs={zero_conv_max_abs}"
    print(
        f"  - Architecture verified: U-Net trainable={unet_trainable} (Frozen), "
        f"VAE trainable={vae_trainable} (Frozen), ControlNet trainable={controlnet_trainable:,}, "
        f"Zero-Conv max|w|={zero_conv_max_abs:.1f}, Empty Prompt Embeds={tuple(model.empty_prompt_embeds.shape)}"
    )

    # 4. Run 1-Step Training Forward/Backward & 1-Step Inference Generation on dataset/samples
    print("[4/4] Running 1-Step E2E Inference & Training Forward-Pass Check on dataset/samples...")
    batch_conditions_dev = batch_conditions.to(device=device, dtype=dtype)

    # 1-Step Inference Generation across all 8 samples in dataset/samples
    model.eval()
    with torch.inference_mode():
        generated_imgs = model.generate(batch_conditions_dev, num_inference_steps=1)
    assert generated_imgs.shape == (len(sample_files), 3, target_res, target_res), f"Unexpected output shape: {generated_imgs.shape}"
    assert not torch.isnan(generated_imgs).any(), "NaN detected in generated images!"

    for idx, fname in enumerate(sample_files):
        stem = os.path.splitext(fname)[0]
        save_image(generated_imgs[idx], os.path.join(out_gen_dir, f"{stem}_gen_1step.png"))

    # Also test 1-Step Training Forward/Backward pass with dummy target RGB to verify gradient flow through ControlNet
    model.train()
    dummy_target_rgb = torch.randn((2, 3, target_res, target_res), device=device, dtype=dtype).clamp(-1.0, 1.0)
    out_dict = model(dummy_target_rgb, batch_conditions_dev[:2])
    loss = out_dict["loss"]
    loss.backward()
    grad_norm = sum(
        p.grad.norm().item() for p in model.controlnet.parameters() if p.grad is not None
    )
    print(
        f"  - 1-Step Inference Output: shape={tuple(generated_imgs.shape)}, "
        f"range=[{generated_imgs.min():.3f}, {generated_imgs.max():.3f}]"
    )
    print(
        f"  - 1-Step Training Forward/Backward Loss={loss.item():.4f}, "
        f"ControlNet Grad Norm Sum={grad_norm:.4f}"
    )
    print("=" * 70)
    print("[SUCCESS] All E2E checks completed without errors!")
    print("=" * 70)


if __name__ == "__main__":
    run_e2e_verification()
