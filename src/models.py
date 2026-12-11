from .models_arch.sd15_model import (
    StableDiffusionControlNetRadarConditioned,
    StableDiffusionRadarConditioned,
)


def get_model(backbone: str, encoder: str = "controlnet", config: dict = None):
    """
    Factory function to retrieve the 4D Radar-Conditioned ControlNet Diffusion Model.
    - backbone: 'sd15'
    - encoder: 'controlnet' (Multi-channel 2D projected radar map + ControlNet with 100% Frozen SD 1.5 U-Net)
    """
    config = config or {}
    model_cfg = config.get("model", {})
    hw_cfg = config.get("hardware", {})
    train_cfg = config.get("training", {})

    if encoder not in ("controlnet", "pointnet", None):
        raise ValueError(f"Unsupported encoder/conditioning type: '{encoder}'. Expected 'controlnet'.")

    model_kwargs = {
        "unet_frozen": True,
        "vae_frozen": model_cfg.get("vae_frozen", True),
        "conditioning_channels": int(model_cfg.get("conditioning_channels", 6)),
        "vae_slicing": bool(hw_cfg.get("vae_slicing", False)),
        "use_learnable_domain_prompt": bool(model_cfg.get("use_learnable_domain_prompt", False)),
        "num_domain_tokens": int(model_cfg.get("num_domain_tokens", 16)),
        "use_global_3d_encoder": bool(model_cfg.get("use_global_3d_encoder", False)),
        "global_3d_embed_dim": int(model_cfg.get("global_3d_embed_dim", 384)),
        "global_3d_bev_size": int(model_cfg.get("global_3d_bev_size", 32)),
        "global_3d_num_global_tokens": int(model_cfg.get("global_3d_num_global_tokens", 8)),
        "use_cycle_loss": bool(train_cfg.get("use_cycle_loss", False)),
        "cycle_t_thresh": int(train_cfg.get("cycle_t_thresh", 250)),
        "cycle_depth_weight": float(train_cfg.get("cycle_depth_weight", 0.05)),
        "cycle_percep_weight": float(train_cfg.get("cycle_percep_weight", 0.05)),
        "cycle_max_samples": int(train_cfg.get("cycle_max_samples", 1)),
        "cycle_warmup_steps": int(train_cfg.get("cycle_warmup_steps", 500)),
        "min_snr_gamma": float(train_cfg.get("min_snr_gamma", 0.0)),
        "offset_noise_strength": float(train_cfg.get("offset_noise_strength", 0.0)),
        "cond_drop_prob": float(train_cfg.get("cond_drop_prob", 0.0)),
        "spatial_loss_lambda": float(train_cfg.get("spatial_loss_lambda", 0.0)),
    }
    if "model_id" in model_cfg:
        model_kwargs["model_id"] = model_cfg["model_id"]

    if backbone == "sd15":
        return StableDiffusionControlNetRadarConditioned(**model_kwargs)
    else:
        raise ValueError(f"Unsupported backbone: '{backbone}'. Expected 'sd15'.")
