import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    DDPMScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer


# TJ4DRadSet Camera Intrinsic Constants (DATASET.md Sec. 4 — identical across all 7,757 frames)
TJ4D_FX: float = 1110.42
TJ4D_FY: float = 1110.32
TJ4D_CX: float = 625.197
TJ4D_CY: float = 462.072
TJ4D_RAW_W: float = 1280.0
TJ4D_RAW_H: float = 960.0
TJ4D_DEPTH_MIN_REF: float = 0.0
TJ4D_DEPTH_MAX_REF: float = 405.0


def zero_init_module(module: nn.Module) -> nn.Module:
    """
    Explicitly zero-initializes all parameters of a Zero-Convolution module
    as specified in the ControlNet architecture (Zhang et al., 2023).
    """
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


def _load_pretrained_with_local_priority(cls, model_id: str, **kwargs):
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except Exception:
        return cls.from_pretrained(model_id, **kwargs)


class RadarPhysicsConditioningAdapter(nn.Module):
    """
    Physics-Informed Pinhole Conditioning Adapter for TJ4DRadSet 4D Radar 2D Condition Maps.

    Given the perspective-projected 3-channel (Power, Log-Nearness, Relative Doppler)
    condition image (B, 3, H, W) aligned 1:1 with the resized 1280x960 TJ4DRadSet camera:
      - Ch 0..2: Normalized (Power, Log-Nearness, Doppler) in [0, 1]
      - Ch 3..5: Normalized camera-frame 3D geometry (X_c, Y_c, Z_c) reconstructed from
                 Log-Nearness and exact TJ4DRadSet pinhole camera rays (P2), masked by occupancy
      - Ch 6..7: Radial velocity directional cues (vx_ray, vy_ray) from Doppler & camera rays
      - Ch 8..9: Spatial depth/nearness Sobel gradients (dNear/du, dNear/dv) for object silhouettes
      - Ch 10..11: Spatial Power gradient magnitude + active radar occupancy mask

    Projects these 12 physical channels into a residual correction added to the 3-channel
    condition image via a Zero-Initialized 1x1 Convolution, preserving exact ControlNet
    initialization at step 0 while providing rich pinhole-aligned geometric cues during training.
    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channels: int = 3,
        hidden_channels: int = 32,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.proj_out = zero_init_module(nn.Conv2d(hidden_channels, out_channels, kernel_size=1))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)

    def _extract_physics_channels(self, cond_rgb: torch.Tensor) -> torch.Tensor:
        bsz, _, h, w = cond_rgb.shape
        device = cond_rgb.device
        dtype = cond_rgb.dtype

        power = cond_rgb[:, 0:1]                               # [0, 1] (0 = empty)
        nearness = cond_rgb[:, 1:2]                            # [0, 1] (bright = close, 0 = empty)
        doppler_signed = (cond_rgb[:, 2:3] - 0.5) * 2.0        # [-1, 1] centered at 0 m/s

        # Active radar occupancy mask (empty pixels are strictly 0; retain even faint halo pixels > 1/255)
        occupancy = ((power > 0.004) | (nearness > 0.004)).to(dtype=dtype)

        # Exact TJ4DRadSet pinhole camera rays for resized (H, W) canvas
        u_coords = (torch.arange(w, device=device, dtype=dtype) + 0.5) * (TJ4D_RAW_W / float(w)) - 0.5
        v_coords = (torch.arange(h, device=device, dtype=dtype) + 0.5) * (TJ4D_RAW_H / float(h)) - 0.5
        x_ray_1d = (u_coords - TJ4D_CX) / TJ4D_FX  # ~[-0.563, +0.590]
        y_ray_1d = (v_coords - TJ4D_CY) / TJ4D_FY  # ~[-0.416, +0.448]
        y_ray, x_ray = torch.meshgrid(y_ray_1d, x_ray_1d, indexing="ij")
        x_ray = x_ray.unsqueeze(0).unsqueeze(0).expand(bsz, 1, h, w)
        y_ray = y_ray.unsqueeze(0).unsqueeze(0).expand(bsz, 1, h, w)

        # Invert Log-Nearness [0.10, 1.0] -> normalized log depth [0, 1] for active pixels
        near_unit = ((nearness - 0.10) / 0.90).clamp(0.0, 1.0)
        z_norm = (1.0 - near_unit) * occupancy  # 0 at close/empty, 1 at far horizon
        x_cam = x_ray * (0.2 + 0.8 * z_norm) * occupancy
        y_cam = y_ray * (0.2 + 0.8 * z_norm) * occupancy

        # Decompose relative radial velocity along camera ray direction
        ray_norm = torch.sqrt(x_ray * x_ray + y_ray * y_ray + 1.0)
        v_active = doppler_signed * occupancy
        vx_ray = v_active * (x_ray / ray_norm)
        vz_ray = v_active * (1.0 / ray_norm)

        # Spatial gradients of Nearness and Power (vehicle silhouettes & depth edges)
        sx = self.sobel_x.to(device=device, dtype=dtype)
        sy = self.sobel_y.to(device=device, dtype=dtype)
        dn_du = F.conv2d(nearness, sx, padding=1)
        dn_dv = F.conv2d(nearness, sy, padding=1)
        dp_mag = torch.sqrt(
            F.conv2d(power, sx, padding=1) ** 2 + F.conv2d(power, sy, padding=1) ** 2 + 1e-6
        )

        return torch.cat(
            [
                cond_rgb,   # 3: (Power, Log-Nearness, Doppler)
                x_cam,      # 1: Pinhole camera-frame lateral X_c cue
                y_cam,      # 1: Pinhole camera-frame vertical Y_c cue
                z_norm,     # 1: Normalized log depth Z_c
                vx_ray,     # 1: Lateral radial velocity component
                vz_ray,     # 1: Forward radial velocity component
                dn_du,      # 1: Horizontal depth boundary gradient
                dn_dv,      # 1: Vertical depth boundary gradient
                dp_mag,     # 1: Reflectivity boundary gradient
                occupancy,  # 1: Binary radar return occupancy mask
            ],
            dim=1,
        )

    def forward(self, cond_rgb: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj_out.weight.dtype
        x = cond_rgb.to(dtype=target_dtype)
        phys_feats = self._extract_physics_channels(x)
        delta = self.proj_out(self.stem(phys_feats))
        return x + delta


class StableDiffusionControlNetRadarConditioned(nn.Module):
    """
    4D Radar-Conditioned Stable Diffusion 1.5 Model using ControlNet (TJ4DRadSet).
    - Base Model: Stable Diffusion 1.5 U-Net (Frozen / Locked) & VAE (Frozen / Locked).
    - Text Prompt: Fixed to empty string "" (no text prompt conditioning).
    - Physics Conditioning Adapter: Expands 3-channel (Power, Log-Nearness, Doppler) map into
      12 pinhole-aligned geometric, velocity, and boundary channels via a zero-initialized
      residual stem before feeding ControlNet.
    - ControlNet: Trainable copy of SD 1.5 U-Net encoder + middle block, injecting multi-scale
      spatial residuals into the frozen Base U-Net via Zero-Convolutions.
    """

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        unet_frozen: bool = True,
        vae_frozen: bool = True,
        conditioning_channels: int = 3,
        vae_slicing: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.model_id = model_id
        self.unet_frozen = True
        self.vae_frozen = vae_frozen

        # 1. Load Base SD 1.5 Components (preferring local cache first)
        self.vae = _load_pretrained_with_local_priority(AutoencoderKL, model_id, subfolder="vae")
        self.unet = _load_pretrained_with_local_priority(UNet2DConditionModel, model_id, subfolder="unet")
        self.noise_scheduler = _load_pretrained_with_local_priority(DDPMScheduler, model_id, subfolder="scheduler")

        # Enable VAE slicing only when explicitly requested (e.g. --local 6GB VRAM mode)
        if vae_slicing and hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()
        elif not vae_slicing and hasattr(self.vae, "disable_slicing"):
            self.vae.disable_slicing()

        # 2. Fixed Empty Prompt ("") Embeddings (zero text prompt interference)
        cross_attn_dim = getattr(self.unet.config, "cross_attention_dim", 768)
        empty_embeds = self._build_empty_prompt_embeds(model_id, cross_attn_dim)
        self.register_buffer("empty_prompt_embeds", empty_embeds, persistent=False)

        # 3. Trainable ControlNet + Pinhole Physics Conditioning Adapter
        self.controlnet = ControlNetModel.from_unet(
            self.unet,
            conditioning_channels=conditioning_channels,
            load_weights_from_unet=True,
        )
        self.physics_adapter = RadarPhysicsConditioningAdapter(
            in_channels=12,
            out_channels=conditioning_channels,
            hidden_channels=32,
        )
        self._verify_and_enforce_zero_convolutions()

        # 4. Freeze Base U-Net and VAE completely
        self.freeze_vae()
        self.freeze_unet_entirely()
        self.controlnet.train()
        self.physics_adapter.train()

    @staticmethod
    def _build_empty_prompt_embeds(model_id: str, cross_attn_dim: int = 768) -> torch.Tensor:
        try:
            tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer", local_files_only=True)
            text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", local_files_only=True)
            text_encoder.eval()
            with torch.no_grad():
                empty_tokens = tokenizer(
                    [""],
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                empty_embeds = text_encoder(empty_tokens.input_ids)[0]
            del text_encoder, tokenizer
            return empty_embeds
        except Exception:
            return torch.zeros((1, 77, cross_attn_dim), dtype=torch.float32)

    def _verify_and_enforce_zero_convolutions(self):
        if hasattr(self.controlnet, "controlnet_cond_embedding") and hasattr(
            self.controlnet.controlnet_cond_embedding, "conv_out"
        ):
            zero_init_module(self.controlnet.controlnet_cond_embedding.conv_out)

        if hasattr(self.controlnet, "controlnet_down_blocks"):
            for block in self.controlnet.controlnet_down_blocks:
                zero_init_module(block)

        if hasattr(self.controlnet, "controlnet_mid_block"):
            zero_init_module(self.controlnet.controlnet_mid_block)

        if hasattr(self, "physics_adapter") and hasattr(self.physics_adapter, "proj_out"):
            zero_init_module(self.physics_adapter.proj_out)

    def freeze_vae(self):
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False

    def freeze_unet_entirely(self):
        self.unet.eval()
        for param in self.unet.parameters():
            param.requires_grad = False

    def cast_frozen_to(self, device: torch.device, dtype: torch.dtype):
        """
        Casts frozen VAE and U-Net weights to `dtype` (e.g. bfloat16) to save VRAM while
        keeping trainable ControlNet & PhysicsAdapter weights in float32 for optimizer stability.
        """
        self.vae.to(device=device, dtype=dtype)
        self.unet.to(device=device, dtype=dtype)
        self.empty_prompt_embeds = self.empty_prompt_embeds.to(device=device, dtype=dtype)

    def get_trainable_parameters(self) -> list:
        params = [p for p in self.controlnet.parameters() if p.requires_grad]
        params += [p for p in self.physics_adapter.parameters() if p.requires_grad]
        return params

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        self.unet.eval()
        self.controlnet.train(mode)
        self.physics_adapter.train(mode)
        return self

    def _prepare_condition_image(self, radar_condition: torch.Tensor) -> torch.Tensor:
        if radar_condition.ndim == 4 and radar_condition.shape[-1] == 3 and radar_condition.shape[1] != 3:
            radar_condition = radar_condition.permute(0, 3, 1, 2).contiguous()
        if radar_condition.max() > 1.0:
            radar_condition = radar_condition.float() / 255.0
        return self.physics_adapter(radar_condition)

    def _get_empty_prompt_embeds(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.empty_prompt_embeds.to(device=device, dtype=dtype).expand(batch_size, -1, -1)

    @torch.inference_mode()
    def generate(
        self,
        radar_condition: torch.Tensor,
        num_inference_steps: int = 25,
        seed: Optional[int] = None,
        use_ddim: bool = True,
    ) -> torch.Tensor:
        """
        Inference pipeline (RPC-only):
        2D Radar Condition Map -> Physics Adapter -> ControlNet -> Frozen SD 1.5 U-Net -> VAE Decode -> RGB [0, 1].
        """
        device = radar_condition.device
        unet_dtype = self.unet.dtype
        cn_dtype = next(self.controlnet.parameters()).dtype

        use_amp = device.type == "cuda" and unet_dtype in (torch.bfloat16, torch.float16)
        with torch.amp.autocast("cuda", dtype=unet_dtype, enabled=use_amp):
            cond_image = self._prepare_condition_image(radar_condition).to(device=device, dtype=cn_dtype)
            bsz, _, height, width = cond_image.shape
            latent_h, latent_w = height // 8, width // 8

            cn_prompt = self._get_empty_prompt_embeds(bsz, device, cn_dtype)
            unet_prompt = self._get_empty_prompt_embeds(bsz, device, unet_dtype)

            if use_ddim:
                val_scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)
            else:
                val_scheduler = DDPMScheduler.from_config(self.noise_scheduler.config)

            if seed is not None:
                latents_list = []
                for idx in range(bsz):
                    gen = torch.Generator(device=device).manual_seed(int(seed) + idx)
                    latents_list.append(
                        torch.randn((1, 4, latent_h, latent_w), generator=gen, device=device, dtype=unet_dtype)
                    )
                latents = torch.cat(latents_list, dim=0)
            else:
                latents = torch.randn(
                    (bsz, 4, latent_h, latent_w),
                    device=device,
                    dtype=unet_dtype,
                )
            val_scheduler.set_timesteps(num_inference_steps, device=device)

            for t in val_scheduler.timesteps:
                t_batch = t.expand(bsz).to(device=device)

                down_block_res_samples, mid_block_res_sample = self.controlnet(
                    latents.to(dtype=cn_dtype),
                    t_batch,
                    encoder_hidden_states=cn_prompt,
                    controlnet_cond=cond_image,
                    return_dict=False,
                )

                noise_pred = self.unet(
                    latents.to(dtype=unet_dtype),
                    t_batch,
                    encoder_hidden_states=unet_prompt,
                    down_block_additional_residuals=[s.to(dtype=unet_dtype) for s in down_block_res_samples],
                    mid_block_additional_residual=mid_block_res_sample.to(dtype=unet_dtype),
                ).sample

                latents = val_scheduler.step(noise_pred, t, latents).prev_sample

            latents = (1.0 / self.vae.config.scaling_factor) * latents
            image = self.vae.decode(latents.to(self.vae.dtype)).sample
            image = (image / 2.0 + 0.5).clamp(0.0, 1.0)
        return image.float()

    def forward(self, pixel_values: torch.Tensor, radar_condition: torch.Tensor) -> dict:
        """
        ControlNet MSE Denoising Training Step with Frozen Base SD 1.5 U-Net and Empty Text Prompt ("").
        """
        unet_dtype = self.unet.dtype
        cn_dtype = next(self.controlnet.parameters()).dtype
        device = pixel_values.device

        with torch.no_grad():
            latents = self.vae.encode(pixel_values.to(self.vae.dtype)).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor

        noise = torch.randn_like(latents)
        bsz = latents.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=device
        ).long()

        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        cond_image = self._prepare_condition_image(radar_condition)

        cn_prompt = self._get_empty_prompt_embeds(bsz, device, cn_dtype)
        unet_prompt = self._get_empty_prompt_embeds(bsz, device, unet_dtype)

        down_block_res_samples, mid_block_res_sample = self.controlnet(
            noisy_latents.to(dtype=cn_dtype),
            timesteps,
            encoder_hidden_states=cn_prompt,
            controlnet_cond=cond_image.to(dtype=cn_dtype),
            return_dict=False,
        )

        model_pred = self.unet(
            noisy_latents.to(dtype=unet_dtype),
            timesteps,
            encoder_hidden_states=unet_prompt,
            down_block_additional_residuals=[s.to(dtype=unet_dtype) for s in down_block_res_samples],
            mid_block_additional_residual=mid_block_res_sample.to(dtype=unet_dtype),
        ).sample

        loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
        return {"loss": loss}


# Alias for backward compatibility across the codebase
StableDiffusionRadarConditioned = StableDiffusionControlNetRadarConditioned
