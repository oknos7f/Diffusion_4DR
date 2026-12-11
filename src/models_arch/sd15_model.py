import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt_utils
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer

from ..encoders.global_3d_radar import Global3DRadarEncoder
from ..losses import CycleConsistencyLossModule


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
    Physics-Informed Pinhole Conditioning Adapter for TJ4DRadSet 4D Radar Multi-Channel Maps.

    Supports BOTH:
      - Legacy 3-channel input (`cond_channels=3`): `[Power, Log-Nearness, V_r]`
      - Phase 1 S1 6-channel lossless float input (`cond_channels=6`):
        `[Power, Log-Nearness, V_r, Splat_Confidence, Point_Density, Z_zero_flag]`
      - Phase 2 S2 8-channel lossless float input (`cond_channels=8`):
        `[Power, Log-Nearness, V_abs, Dynamic_Prob, Splat_Confidence, Point_Density, Z_zero_flag, V_r]`

    Constructs dynamic 4:3/arbitrary-resolution TJ4DRadSet pinhole ray geometry `(X_c, Y_c, Z_norm)`,
    ray-decomposed velocity cues `(vx_ray, vz_ray)`, and spatial Sobel edges `(dn_du, dn_dv, dp_mag)`
    (+ occupancy mask for 3ch legacy), and predicts a Zero-Initialized residual directly at
    `out_channels == cond_channels` (eliminating the legacy 12ch -> 3ch compression bottleneck!).
    """

    def __init__(
        self,
        cond_channels: int = 6,
        hidden_channels: int = 48,
    ):
        super().__init__()
        self.cond_channels = int(cond_channels)
        # 8 derived pinhole/gradient channels + (1 occupancy channel if legacy 3ch)
        derived_ch = 9 if self.cond_channels == 3 else 8
        in_channels = self.cond_channels + derived_ch

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.proj_out = zero_init_module(nn.Conv2d(hidden_channels, self.cond_channels, kernel_size=1))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8.0
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]) / 8.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)

    def _extract_physics_channels(self, cond: torch.Tensor) -> torch.Tensor:
        bsz, c, h, w = cond.shape
        device = cond.device
        dtype = cond.dtype

        power = cond[:, 0:1]
        nearness = cond[:, 1:2]
        doppler_signed = (cond[:, 2:3] - 0.5) * 2.0

        # Active occupancy mask: use Splat_Confidence channel directly when available (zero halo bug)
        if c == 3:
            occupancy = ((power > 0.004) | (nearness > 0.004)).to(dtype=dtype)
        elif c == 6:
            conf = cond[:, 3:4]
            occupancy = (conf > 0.004).to(dtype=dtype)
        else:
            conf = cond[:, 4:5]
            occupancy = (conf > 0.004).to(dtype=dtype)

        # Exact TJ4DRadSet pinhole camera rays for arbitrary (H, W) (e.g. 384x512 native 4:3)
        u_coords = (torch.arange(w, device=device, dtype=dtype) + 0.5) * (TJ4D_RAW_W / float(w)) - 0.5
        v_coords = (torch.arange(h, device=device, dtype=dtype) + 0.5) * (TJ4D_RAW_H / float(h)) - 0.5
        x_ray_1d = (u_coords - TJ4D_CX) / TJ4D_FX
        y_ray_1d = (v_coords - TJ4D_CY) / TJ4D_FY
        y_ray, x_ray = torch.meshgrid(y_ray_1d, x_ray_1d, indexing="ij")
        x_ray = x_ray.unsqueeze(0).unsqueeze(0).expand(bsz, 1, h, w)
        y_ray = y_ray.unsqueeze(0).unsqueeze(0).expand(bsz, 1, h, w)

        near_unit = ((nearness - 0.10) / 0.90).clamp(0.0, 1.0)
        z_norm = (1.0 - near_unit) * occupancy
        x_cam = x_ray * (0.2 + 0.8 * z_norm) * occupancy
        y_cam = y_ray * (0.2 + 0.8 * z_norm) * occupancy

        ray_norm = torch.sqrt(x_ray * x_ray + y_ray * y_ray + 1.0)
        v_active = doppler_signed * occupancy
        vx_ray = v_active * (x_ray / ray_norm)
        vz_ray = v_active * (1.0 / ray_norm)

        sx = self.sobel_x.to(device=device, dtype=dtype)
        sy = self.sobel_y.to(device=device, dtype=dtype)
        dn_du = F.conv2d(nearness, sx, padding=1)
        dn_dv = F.conv2d(nearness, sy, padding=1)
        dp_mag = torch.sqrt(
            F.conv2d(power, sx, padding=1) ** 2 + F.conv2d(power, sy, padding=1) ** 2 + 1e-6
        )

        feats = [cond, x_cam, y_cam, z_norm, vx_ray, vz_ray, dn_du, dn_dv, dp_mag]
        if c == 3:
            feats.append(occupancy)
        return torch.cat(feats, dim=1)

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj_out.weight.dtype
        x = cond.to(dtype=target_dtype)
        phys_feats = self._extract_physics_channels(x)
        delta = self.proj_out(self.stem(phys_feats))
        return x + delta


class StableDiffusionControlNetRadarConditioned(nn.Module):
    """
    4D Radar-Conditioned Stable Diffusion 1.5 Model using ControlNet (TJ4DRadSet).

    Strict Research Invariants:
      - Base Model: Stable Diffusion 1.5 U-Net (100% Frozen, 0 trainable params, NO U-Net LoRA)
        and VAE (100% Frozen, 0 trainable params).
      - RPC-Only Inference: Zero text prompt input at inference.
      - Optional S4 Learnable Domain Prompt Tokens: Zero-initialized dataset-level soft prompt
        residual added to empty CLIP embeddings (only `num_domain_tokens * 768` params) to bridge
        the LAION-5B -> TJ4DRadSet dashcam domain gap while keeping Base U-Net strictly frozen.
      - S1 Multi-Channel Direct Conditioning: `conditioning_channels` (6ch / 8ch) passed directly
        into ControlNet without 3ch bottleneck.
      - S5 Training & Inference Objectives: Min-SNR-gamma weighting, Offset Noise, Condition Dropout
        with Control-CFG + CFG Rescale, Radar-Aware Spatial Loss Weighting, and DPM-Solver++ / DDIM.
    """

    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        unet_frozen: bool = True,
        vae_frozen: bool = True,
        conditioning_channels: int = 6,
        vae_slicing: bool = False,
        use_learnable_domain_prompt: bool = False,
        num_domain_tokens: int = 16,
        use_global_3d_encoder: bool = False,
        global_3d_embed_dim: int = 384,
        global_3d_bev_size: int = 32,
        global_3d_num_global_tokens: int = 8,
        use_cycle_loss: bool = False,
        cycle_t_thresh: int = 250,
        cycle_depth_weight: float = 0.05,
        cycle_percep_weight: float = 0.05,
        cycle_max_samples: int = 1,
        cycle_warmup_steps: int = 500,
        min_snr_gamma: float = 0.0,
        offset_noise_strength: float = 0.0,
        cond_drop_prob: float = 0.0,
        spatial_loss_lambda: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.model_id = model_id
        self.unet_frozen = True
        self.vae_frozen = vae_frozen
        self.conditioning_channels = int(conditioning_channels)
        self.use_learnable_domain_prompt = bool(use_learnable_domain_prompt)
        self.num_domain_tokens = int(num_domain_tokens)
        self.use_global_3d_encoder = bool(use_global_3d_encoder)
        self.use_cycle_loss = bool(use_cycle_loss)
        self.cycle_t_thresh = int(cycle_t_thresh)
        self.cycle_max_samples = int(cycle_max_samples)
        self.cycle_warmup_steps = int(cycle_warmup_steps)
        self.min_snr_gamma = float(min_snr_gamma)
        self.offset_noise_strength = float(offset_noise_strength)
        self.cond_drop_prob = float(cond_drop_prob)
        self.spatial_loss_lambda = float(spatial_loss_lambda)

        # 1. Load Base SD 1.5 Components (preferring local cache first)
        self.vae = _load_pretrained_with_local_priority(AutoencoderKL, model_id, subfolder="vae")
        self.unet = _load_pretrained_with_local_priority(UNet2DConditionModel, model_id, subfolder="unet")
        self.noise_scheduler = _load_pretrained_with_local_priority(DDPMScheduler, model_id, subfolder="scheduler")

        if vae_slicing and hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()
        elif not vae_slicing and hasattr(self.vae, "disable_slicing"):
            self.vae.disable_slicing()

        # 2. Empty Prompt ("") Base Embeddings + Optional S4 Learnable Domain Prompt Residual
        cross_attn_dim = getattr(self.unet.config, "cross_attention_dim", 768)
        empty_embeds = self._build_empty_prompt_embeds(model_id, cross_attn_dim)
        self.register_buffer("empty_prompt_embeds", empty_embeds, persistent=False)

        if self.use_learnable_domain_prompt:
            # Zero-initialized residual over tokens [1 : 1 + num_domain_tokens] so step 0 == exact ""
            n_tok = max(1, min(self.num_domain_tokens, 75))
            self.domain_prompt_delta = nn.Parameter(torch.zeros((1, n_tok, cross_attn_dim), dtype=torch.float32))
        else:
            self.domain_prompt_delta = None

        # 3. Trainable ControlNet + Multi-Channel Pinhole Physics Adapter
        self.controlnet = ControlNetModel.from_unet(
            self.unet,
            conditioning_channels=self.conditioning_channels,
            load_weights_from_unet=True,
        )
        self.physics_adapter = RadarPhysicsConditioningAdapter(
            cond_channels=self.conditioning_channels,
            hidden_channels=32 if self.conditioning_channels == 3 else 48,
        )
        if self.use_global_3d_encoder:
            self.global_3d_encoder = Global3DRadarEncoder(
                point_dim=9,
                stats_dim=16,
                bev_size=int(global_3d_bev_size),
                pfn_dim=64,
                embed_dim=int(global_3d_embed_dim),
                num_global_tokens=int(global_3d_num_global_tokens),
                cross_attn_dim=cross_attn_dim,
            )
        else:
            self.global_3d_encoder = None

        if self.use_cycle_loss:
            self.cycle_loss_fn = CycleConsistencyLossModule(
                depth_weight=float(cycle_depth_weight),
                percep_weight=float(cycle_percep_weight),
            )
            if hasattr(self.vae, "enable_gradient_checkpointing"):
                self.vae.enable_gradient_checkpointing()
        else:
            self.cycle_loss_fn = None
        self._verify_and_enforce_zero_convolutions()

        # 4. Freeze Base U-Net and VAE completely (Strict Frozen Base Invariant)
        self.freeze_vae()
        self.freeze_unet_entirely()
        self.controlnet.train()
        self.physics_adapter.train()
        if self.global_3d_encoder is not None:
            self.global_3d_encoder.train()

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

        if getattr(self, "global_3d_encoder", None) is not None:
            zero_init_module(self.global_3d_encoder.out_proj)

    def freeze_vae(self):
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False

    def freeze_unet_entirely(self):
        self.unet.eval()
        for param in self.unet.parameters():
            param.requires_grad = False

    def cast_frozen_to(self, device: torch.device, dtype: torch.dtype):
        self.vae.to(device=device, dtype=dtype)
        self.unet.to(device=device, dtype=dtype)
        self.empty_prompt_embeds = self.empty_prompt_embeds.to(device=device, dtype=dtype)
        if getattr(self, "cycle_loss_fn", None) is not None:
            self.cycle_loss_fn.cast_teachers(device=device, dtype=dtype)

    def get_trainable_parameters(self) -> list:
        params = [p for p in self.controlnet.parameters() if p.requires_grad]
        params += [p for p in self.physics_adapter.parameters() if p.requires_grad]
        if self.domain_prompt_delta is not None and self.domain_prompt_delta.requires_grad:
            params.append(self.domain_prompt_delta)
        if self.global_3d_encoder is not None:
            params += [p for p in self.global_3d_encoder.parameters() if p.requires_grad]
        return params

    def train(self, mode: bool = True):
        super().train(mode)
        self.vae.eval()
        self.unet.eval()
        self.controlnet.train(mode)
        self.physics_adapter.train(mode)
        if self.global_3d_encoder is not None:
            self.global_3d_encoder.train(mode)
        if getattr(self, "cycle_loss_fn", None) is not None:
            self.cycle_loss_fn.eval()
        return self

    def _prepare_condition_image(self, radar_condition: torch.Tensor) -> torch.Tensor:
        if (
            radar_condition.ndim == 4
            and radar_condition.shape[-1] == self.conditioning_channels
            and radar_condition.shape[1] != self.conditioning_channels
        ):
            radar_condition = radar_condition.permute(0, 3, 1, 2).contiguous()
        if radar_condition.max() > 1.0:
            radar_condition = radar_condition.float() / 255.0
        return self.physics_adapter(radar_condition)

    def _get_prompt_embeds(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        global_3d_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base = self.empty_prompt_embeds.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
        if self.domain_prompt_delta is None and global_3d_embeds is None:
            return base

        parts = [base[:, :1, :]]
        cursor = 1

        if self.domain_prompt_delta is not None:
            n_dom = self.domain_prompt_delta.shape[1]
            delta = self.domain_prompt_delta.to(device=device, dtype=dtype).expand(batch_size, -1, -1)
            parts.append(base[:, cursor : cursor + n_dom, :] + delta)
            cursor += n_dom

        if global_3d_embeds is not None:
            n_3d = global_3d_embeds.shape[1]
            g3d = global_3d_embeds.to(device=device, dtype=dtype)
            parts.append(base[:, cursor : cursor + n_3d, :] + g3d)
            cursor += n_3d

        if cursor < base.shape[1]:
            parts.append(base[:, cursor:, :])
        return torch.cat(parts, dim=1)

    def _compute_spatial_weight(
        self,
        raw_radar_cond: torch.Tensor,
        latent_h: int,
        latent_w: int,
        drop_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        S5 Radar-Aware Spatial Loss Weighting:
        Downsamples active radar confidence weighted by log-nearness (focusing gradient on
        foreground vehicles/VRUs/structures) to `(latent_h, latent_w)` and normalizes per-sample
        mean weight to 1.0. Dropped-condition samples receive uniform weight 1.0.
        """
        c = raw_radar_cond.shape[1]
        nearness = raw_radar_cond[:, 1:2].float()
        if c == 3:
            conf = ((raw_radar_cond[:, 0:1] > 0.004) | (nearness > 0.004)).float()
        elif c == 6:
            conf = raw_radar_cond[:, 3:4].float().clamp(0.0, 1.0)
        else:
            conf = raw_radar_cond[:, 4:5].float().clamp(0.0, 1.0)

        # Emphasize closer radar returns and dynamic targets (cars/cyclists/pedestrians in S2 8ch)
        if c >= 8:
            dyn_prob = raw_radar_cond[:, 3:4].float().clamp(0.0, 1.0)
            salience = conf * (0.30 + 0.50 * nearness + 0.20 * dyn_prob)
        else:
            salience = conf * (0.35 + 0.65 * nearness)
        m_lat = F.adaptive_avg_pool2d(salience, output_size=(latent_h, latent_w))
        # Normalize local salience gently into [0, 1] without collapsing empty scenes
        m_lat = (m_lat * 2.5).clamp(0.0, 1.0)

        weights = 1.0 + self.spatial_loss_lambda * m_lat  # (B, 1, latent_h, latent_w)
        if drop_mask is not None and torch.any(drop_mask):
            weights = torch.where(drop_mask.view(-1, 1, 1, 1), torch.ones_like(weights), weights)

        # Normalize per-sample mean weight to 1.0 so loss magnitude remains consistent
        weights = weights / weights.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        return weights

    def _compute_min_snr_weights(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Min-SNR-gamma loss weighting (Hang et al., ICCV 2023) for epsilon-prediction."""
        alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
        alpha_t = alphas_cumprod[timesteps]
        snr = alpha_t / (1.0 - alpha_t).clamp(min=1e-6)
        gamma = torch.full_like(snr, self.min_snr_gamma)
        return torch.minimum(snr, gamma) / snr.clamp(min=1e-6)

    @torch.inference_mode()
    def generate(
        self,
        radar_condition: torch.Tensor,
        num_inference_steps: int = 25,
        seed: Optional[int] = None,
        use_ddim: bool = True,
        guidance_scale: float = 1.0,
        cfg_rescale: float = 0.0,
        scheduler_type: Optional[str] = None,
        radar_points: Optional[torch.Tensor] = None,
        radar_mask: Optional[torch.Tensor] = None,
        radar_stats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Inference pipeline (100% RPC-Only):
        Multi-Channel Radar Condition (+ Optional Wide-FOV 113-deg 3D Radar Tokens) ->
        Physics Adapter + Global 3D Encoder -> ControlNet -> Frozen SD 1.5 U-Net -> VAE Decode -> RGB [0, 1].
        """
        device = radar_condition.device
        unet_dtype = self.unet.dtype
        cn_dtype = next(self.controlnet.parameters()).dtype
        do_cfg = float(guidance_scale) > 1.001

        use_amp = device.type == "cuda" and unet_dtype in (torch.bfloat16, torch.float16)
        with torch.amp.autocast("cuda", dtype=unet_dtype, enabled=use_amp):
            cond_image = self._prepare_condition_image(radar_condition).to(device=device, dtype=cn_dtype)
            bsz, _, height, width = cond_image.shape
            latent_h, latent_w = height // 8, width // 8

            g3d_cond = None
            if self.global_3d_encoder is not None and radar_points is not None and radar_mask is not None:
                g3d_cond = self.global_3d_encoder(
                    radar_points.to(device=device),
                    radar_mask.to(device=device),
                    radar_stats.to(device=device) if radar_stats is not None else None,
                )

            if do_cfg:
                zero_raw = torch.zeros_like(radar_condition)
                uncond_image = self._prepare_condition_image(zero_raw).to(device=device, dtype=cn_dtype)
                cond_input = torch.cat([uncond_image, cond_image], dim=0)
                g3d_in = torch.cat([torch.zeros_like(g3d_cond), g3d_cond], dim=0) if g3d_cond is not None else None
                cn_prompt = self._get_prompt_embeds(bsz * 2, device, cn_dtype, global_3d_embeds=g3d_in)
                unet_prompt = self._get_prompt_embeds(bsz * 2, device, unet_dtype, global_3d_embeds=g3d_in)
            else:
                cond_input = cond_image
                cn_prompt = self._get_prompt_embeds(bsz, device, cn_dtype, global_3d_embeds=g3d_cond)
                unet_prompt = self._get_prompt_embeds(bsz, device, unet_dtype, global_3d_embeds=g3d_cond)

            sched_kind = scheduler_type if scheduler_type is not None else ("ddim" if use_ddim else "ddpm")
            if sched_kind == "dpm_solver":
                val_scheduler = DPMSolverMultistepScheduler.from_config(
                    self.noise_scheduler.config,
                    algorithm_type="dpmsolver++",
                    use_karras_sigmas=True,
                )
            elif sched_kind == "ddim":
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
                if do_cfg:
                    latents_in = torch.cat([latents, latents], dim=0)
                    t_batch = t.expand(bsz * 2).to(device=device)
                else:
                    latents_in = latents
                    t_batch = t.expand(bsz).to(device=device)

                down_block_res_samples, mid_block_res_sample = self.controlnet(
                    latents_in.to(dtype=cn_dtype),
                    t_batch,
                    encoder_hidden_states=cn_prompt,
                    controlnet_cond=cond_input,
                    return_dict=False,
                )

                noise_pred = self.unet(
                    latents_in.to(dtype=unet_dtype),
                    t_batch,
                    encoder_hidden_states=unet_prompt,
                    down_block_additional_residuals=[s.to(dtype=unet_dtype) for s in down_block_res_samples],
                    mid_block_additional_residual=mid_block_res_sample.to(dtype=unet_dtype),
                ).sample

                if do_cfg:
                    noise_uncond, noise_cond = noise_pred.chunk(2, dim=0)
                    noise_cfg = noise_uncond + float(guidance_scale) * (noise_cond - noise_uncond)
                    if float(cfg_rescale) > 0.0:
                        std_cond = noise_cond.float().std(dim=(1, 2, 3), keepdim=True)
                        std_cfg = noise_cfg.float().std(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
                        noise_rescaled = noise_cfg.float() * (std_cond / std_cfg)
                        noise_pred = (
                            float(cfg_rescale) * noise_rescaled + (1.0 - float(cfg_rescale)) * noise_cfg.float()
                        ).to(dtype=unet_dtype)
                    else:
                        noise_pred = noise_cfg

                latents = val_scheduler.step(noise_pred, t, latents).prev_sample

            latents = (1.0 / self.vae.config.scaling_factor) * latents
            image = self.vae.decode(latents.to(self.vae.dtype)).sample
            image = (image / 2.0 + 0.5).clamp(0.0, 1.0)
        return image.float()

    def forward(
        self,
        pixel_values: torch.Tensor,
        radar_condition: torch.Tensor,
        radar_points: Optional[torch.Tensor] = None,
        radar_mask: Optional[torch.Tensor] = None,
        radar_stats: Optional[torch.Tensor] = None,
        global_step: int = 0,
    ) -> dict:
        """
        ControlNet Denoising Training Step with Strict Frozen Base SD 1.5 U-Net.
        Applies S5 enhancements (Offset Noise, Condition Dropout, Min-SNR-gamma, Radar Spatial Weighting)
        and optional Phase 3 M1 (Dual-Path Wide-FOV Global 3D Cross-Attn Conditioning).
        """
        unet_dtype = self.unet.dtype
        cn_dtype = next(self.controlnet.parameters()).dtype
        device = pixel_values.device

        with torch.no_grad():
            latents = self.vae.encode(pixel_values.to(self.vae.dtype)).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor

        bsz, _, latent_h, latent_w = latents.shape
        noise = torch.randn_like(latents)
        if self.training and self.offset_noise_strength > 0.0:
            noise = noise + self.offset_noise_strength * torch.randn(
                (bsz, latents.shape[1], 1, 1), device=device, dtype=latents.dtype
            )

        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=device
        ).long()
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # S5 + M1 Joint Condition Dropout for Control-CFG (drops BOTH 2D & 3D radar simultaneously)
        raw_cond = radar_condition
        raw_mask = radar_mask
        raw_stats = radar_stats
        drop_mask = None
        if self.training and self.cond_drop_prob > 0.0:
            drop_mask = torch.rand(bsz, device=device) < self.cond_drop_prob
            if torch.any(drop_mask):
                raw_cond = radar_condition.clone()
                raw_cond[drop_mask] = 0.0
                if raw_mask is not None:
                    raw_mask = radar_mask.clone()
                    raw_mask[drop_mask] = 0.0
                if raw_stats is not None:
                    raw_stats = radar_stats.clone()
                    raw_stats[drop_mask] = 0.0

        cond_image = self._prepare_condition_image(raw_cond)
        g3d_embeds = None
        if self.global_3d_encoder is not None and radar_points is not None and raw_mask is not None:
            g3d_embeds = self.global_3d_encoder(
                radar_points,
                raw_mask,
                raw_stats,
            )

        cn_prompt = self._get_prompt_embeds(bsz, device, cn_dtype, global_3d_embeds=g3d_embeds)
        unet_prompt = self._get_prompt_embeds(bsz, device, unet_dtype, global_3d_embeds=g3d_embeds)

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

        per_pixel_mse = F.mse_loss(model_pred.float(), noise.float(), reduction="none")
        raw_mse = per_pixel_mse.mean()

        out_metrics = {"raw_mse": raw_mse.detach()}
        if self.training:
            if self.spatial_loss_lambda > 0.0:
                sp_w = self._compute_spatial_weight(raw_cond, latent_h, latent_w, drop_mask=drop_mask)
                per_sample_loss = (per_pixel_mse * sp_w).mean(dim=(1, 2, 3))
            else:
                per_sample_loss = per_pixel_mse.mean(dim=(1, 2, 3))

            if self.min_snr_gamma > 0.0:
                snr_w = self._compute_min_snr_weights(timesteps)
                loss = (per_sample_loss * snr_w).mean()
            else:
                loss = per_sample_loss.mean()

            # Phase 3 (M3): ControlNet++ Style Depth + Perceptual Cycle-Consistency Aux Loss
            if self.cycle_loss_fn is not None:
                eligible = timesteps <= self.cycle_t_thresh
                if drop_mask is not None:
                    eligible = eligible & (~drop_mask)
                if torch.any(eligible):
                    sel_idx = torch.nonzero(eligible, as_tuple=False).squeeze(1)[: self.cycle_max_samples]
                    alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
                    a_t = alphas_cumprod[timesteps[sel_idx]].view(-1, 1, 1, 1)
                    sqrt_a = torch.sqrt(a_t).clamp(min=0.1)
                    sqrt_1ma = torch.sqrt((1.0 - a_t).clamp(min=0.0))
                    x0_hat = (
                        (noisy_latents[sel_idx].float() - sqrt_1ma * model_pred[sel_idx].float()) / sqrt_a
                    ).clamp(-6.0, 6.0)

                    def _vae_dec(z_in: torch.Tensor) -> torch.Tensor:
                        return self.vae.decode(
                            (z_in / self.vae.config.scaling_factor).to(dtype=self.vae.dtype)
                        ).sample

                    decoded = ckpt_utils.checkpoint(_vae_dec, x0_hat, use_reentrant=False)
                    pred_img01 = (decoded.float() / 2.0 + 0.5).clamp(0.0, 1.0)
                    real_img01 = (pixel_values[sel_idx].float() / 2.0 + 0.5).clamp(0.0, 1.0)
                    t_w = (1.0 - timesteps[sel_idx].float() / float(max(self.cycle_t_thresh, 1))).clamp(0.25, 1.0)
                    warm = min(1.0, float(global_step + 1) / float(max(self.cycle_warmup_steps, 1)))
                    aux_loss, aux_m = self.cycle_loss_fn(pred_img01, real_img01, raw_cond[sel_idx], t_w)
                    loss = loss + warm * aux_loss
                    out_metrics.update(aux_m)
        else:
            loss = raw_mse

        out_metrics["loss"] = loss
        return out_metrics


# Alias for backward compatibility across the codebase
StableDiffusionRadarConditioned = StableDiffusionControlNetRadarConditioned
