from .models_arch.sd15_model import (
    StableDiffusionControlNetRadarConditioned,
    StableDiffusionRadarConditioned,
)


def get_model(backbone: str, encoder: str = "controlnet", config: dict = None):
    """
    Factory function to retrieve the 4D Radar-Conditioned ControlNet Diffusion Model.
    - backbone: 'sd15'
    - encoder: 'controlnet' (2D projected radar map + ControlNet with frozen SD 1.5 U-Net)
    """
    config = config or {}
    model_cfg = config.get("model", {})
    hw_cfg = config.get("hardware", {})

    if encoder not in ("controlnet", "pointnet", None):
        raise ValueError(f"Unsupported encoder/conditioning type: '{encoder}'. Expected 'controlnet'.")

    model_kwargs = {
        "unet_frozen": True,
        "vae_frozen": model_cfg.get("vae_frozen", True),
        "conditioning_channels": model_cfg.get("conditioning_channels", 3),
        "vae_slicing": bool(hw_cfg.get("vae_slicing", False)),
    }
    if "model_id" in model_cfg:
        model_kwargs["model_id"] = model_cfg["model_id"]

    if backbone == "sd15":
        return StableDiffusionControlNetRadarConditioned(**model_kwargs)
    else:
        raise ValueError(f"Unsupported backbone: '{backbone}'. Expected 'sd15'.")
