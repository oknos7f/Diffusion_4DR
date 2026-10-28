import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler, ControlNetModel
from transformers import CLIPTokenizer, CLIPTextModel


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


class StableDiffusionControlNetRadarConditioned(nn.Module):
    """
    4D Radar-Conditioned Stable Diffusion 1.5 Model using ControlNet.
    - Base Model: Stable Diffusion 1.5 U-Net (Frozen / Locked) & VAE (Frozen / Locked).
    - Text Prompt: Fixed to empty string "" (no text prompt interference).
    - ControlNet: Trainable copy of SD 1.5 U-Net encoder + middle block, receiving the
      2D projected radar condition map via Zero-Convolution and injecting multi-scale
      spatial residuals into the Base U-Net skip-connections and middle block via Zero-Convolutions.
    """
    def __init__(
        self,
        model_id: str = "runwayml/stable-diffusion-v1-5",
        unet_frozen: bool = True,
        vae_frozen: bool = True,
        conditioning_channels: int = 3,
        **kwargs,
    ):
        super().__init__()
        self.model_id = model_id
        self.unet_frozen = True  # Enforce frozen Base SD 1.5 U-Net per ControlNet specification
        self.vae_frozen = vae_frozen

        # 1. Load Base SD 1.5 Components (preferring local cache first)
        self.vae = _load_pretrained_with_local_priority(AutoencoderKL, model_id, subfolder="vae")
        self.unet = _load_pretrained_with_local_priority(UNet2DConditionModel, model_id, subfolder="unet")
        self.noise_scheduler = _load_pretrained_with_local_priority(DDPMScheduler, model_id, subfolder="scheduler")

        # 2. Fixed Empty Prompt ("") Embeddings to eliminate text prompt interference
        cross_attn_dim = getattr(self.unet.config, "cross_attention_dim", 768)
        empty_embeds = self._build_empty_prompt_embeds(model_id, cross_attn_dim)
        self.register_buffer("empty_prompt_embeds", empty_embeds, persistent=False)

        # 3. Build ControlNet as a Trainable Copy of Base SD 1.5 U-Net Encoder + Middle Block
        self.controlnet = ControlNetModel.from_unet(
            self.unet,
            conditioning_channels=conditioning_channels,
            load_weights_from_unet=True,
        )
        self._verify_and_enforce_zero_convolutions()

        # 4. Freeze Base U-Net and VAE completely
        self.freeze_vae()
        self.freeze_unet_entirely()
        self.controlnet.train()

    @staticmethod
    def _build_empty_prompt_embeds(model_id: str, cross_attn_dim: int = 768) -> torch.Tensor:
        """
        Constructs the fixed empty string ("") text conditioning tensor of shape (1, 77, cross_attn_dim).
        Uses locally cached CLIPTextModel if available; otherwise uses a fixed zero-embedding tensor
        representing the unconditional empty prompt "".
        """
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
        """
        Ensures that all Zero-Convolution layers in ControlNet (input conditioning embedding
        output projection, down-block skip connections, and mid-block connection) are strictly
        zero-initialized.
        """
        if hasattr(self.controlnet, "controlnet_cond_embedding") and hasattr(
            self.controlnet.controlnet_cond_embedding, "conv_out"
        ):
            zero_init_module(self.controlnet.controlnet_cond_embedding.conv_out)

        if hasattr(self.controlnet, "controlnet_down_blocks"):
            for block in self.controlnet.controlnet_down_blocks:
                zero_init_module(block)

        if hasattr(self.controlnet, "controlnet_mid_block"):
            zero_init_module(self.controlnet.controlnet_mid_block)

    def freeze_vae(self):
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False

    def freeze_unet_entirely(self):
        self.unet.eval()
        for param in self.unet.parameters():
            param.requires_grad = False

    def get_trainable_parameters(self) -> list:
        return [p for p in self.controlnet.parameters() if p.requires_grad]

    def train(self, mode: bool = True):
        super().train(mode)
        # Base U-Net and VAE must always remain in eval mode (locked)
        self.vae.eval()
        self.unet.eval()
        self.controlnet.train(mode)
        return self

    def _prepare_condition_image(self, radar_condition: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
        """
        Ensures the 2D radar condition image has shape (B, 3, H, W) in [0, 1] and matches target_dtype.
        """
        if radar_condition.ndim == 4 and radar_condition.shape[-1] == 3 and radar_condition.shape[1] != 3:
            # Convert (B, H, W, 3) -> (B, 3, H, W)
            radar_condition = radar_condition.permute(0, 3, 1, 2).contiguous()
        if radar_condition.max() > 1.0:
            radar_condition = radar_condition.float() / 255.0
        return radar_condition.to(dtype=target_dtype)

    def _get_empty_prompt_embeds(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return self.empty_prompt_embeds.to(device=device, dtype=dtype).expand(batch_size, -1, -1)

    @torch.inference_mode()
    def generate(self, radar_condition: torch.Tensor, num_inference_steps: int = 50) -> torch.Tensor:
        """
        Inference pipeline:
        2D Radar Condition Map -> ControlNet (Zero-Convolutions) -> Frozen SD 1.5 U-Net -> VAE Decode -> RGB Image [0, 1].
        """
        device = radar_condition.device
        weight_dtype = self.unet.dtype

        cond_image = self._prepare_condition_image(radar_condition, weight_dtype)
        bsz, _, height, width = cond_image.shape
        latent_h, latent_w = height // 8, width // 8

        encoder_hidden_states = self._get_empty_prompt_embeds(bsz, device, weight_dtype)

        val_scheduler = copy.deepcopy(self.noise_scheduler)
        latents = torch.randn((bsz, 4, latent_h, latent_w), device=device, dtype=weight_dtype)
        val_scheduler.set_timesteps(num_inference_steps, device=device)

        for t in val_scheduler.timesteps:
            t_batch = t.expand(bsz).to(device=device)

            down_block_res_samples, mid_block_res_sample = self.controlnet(
                latents,
                t_batch,
                encoder_hidden_states=encoder_hidden_states,
                controlnet_cond=cond_image,
                return_dict=False,
            )

            noise_pred = self.unet(
                latents,
                t_batch,
                encoder_hidden_states=encoder_hidden_states,
                down_block_additional_residuals=[s.to(dtype=weight_dtype) for s in down_block_res_samples],
                mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype),
            ).sample

            latents = val_scheduler.step(noise_pred, t, latents).prev_sample

        latents = (1.0 / self.vae.config.scaling_factor) * latents
        image = self.vae.decode(latents.to(self.vae.dtype)).sample
        image = (image / 2.0 + 0.5).clamp(0.0, 1.0)
        return image

    def forward(self, pixel_values: torch.Tensor, radar_condition: torch.Tensor) -> dict:
        """
        ControlNet MSE Denoising Training Step with Frozen Base SD 1.5 U-Net and Empty Text Prompt ("").
        """
        weight_dtype = self.unet.dtype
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
        cond_image = self._prepare_condition_image(radar_condition, weight_dtype)
        encoder_hidden_states = self._get_empty_prompt_embeds(bsz, device, weight_dtype)

        down_block_res_samples, mid_block_res_sample = self.controlnet(
            noisy_latents.to(weight_dtype),
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=cond_image,
            return_dict=False,
        )

        model_pred = self.unet(
            noisy_latents.to(weight_dtype),
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=[s.to(dtype=weight_dtype) for s in down_block_res_samples],
            mid_block_additional_residual=mid_block_res_sample.to(dtype=weight_dtype),
        ).sample

        loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
        return {"loss": loss}


# Alias for backward compatibility across the codebase
StableDiffusionRadarConditioned = StableDiffusionControlNetRadarConditioned
