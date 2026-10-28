from .models_arch.sd15_model import StableDiffusionRadarConditioned
from .models_arch.sd3_model import StableDiffusion3RadarConditioned

def get_model(backbone: str, encoder: str):
    """
    Factory function to retrieve the specific configuration for performance comparison.
    backbone: 'sd15' or 'sd3'
    encoder: 'pointnet' or 'pointpillars'
    """
    if backbone == "sd15":
        return StableDiffusionRadarConditioned(encoder_type=encoder)
    elif backbone == "sd3":
        return StableDiffusion3RadarConditioned(encoder_type=encoder)
    else:
        raise ValueError(f"Unknown backbone: {backbone}")
