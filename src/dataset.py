import os
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from typing import Optional, Dict, Any


# ==============================================================================
# Sensor Bin Specifications: (Power/Doppler, Range, Azimuth, Elevation)
# Tensor Shape: (2, 256, 107, 37)
# ==============================================================================
SENSOR_RANGE_BINS: int = 256        # Dim 1: Range bins [0, 255]
SENSOR_AZIMUTH_BINS: int = 107      # Dim 2: Azimuth bins [0, 106] (Horizontal)
SENSOR_ELEVATION_BINS: int = 37     # Dim 3: Elevation bins [0, 36] (Vertical)

# Feature physical limits for reference and normalization
SENSOR_RANGE_MIN, SENSOR_RANGE_MAX = 0.0, 255.0
SENSOR_DOPPLER_MAX = 20.0           # Physical velocity bounds [-20, 20] m/s

DEFAULT_CALIB_PARAMS: Dict[str, Any] = {
    "target_res": 512,
    "point_radius": 1,
    "agg_mode": "depth_max",
    "doppler_max": SENSOR_DOPPLER_MAX,
    "range_max": SENSOR_RANGE_MAX,
}


def extract_radar_point_cloud(
    data: np.ndarray,
    num_points: int = 4096,
) -> np.ndarray:
    """
    Extracts top `num_points` reflections by power from the 4D Radar tensor (2, 256, 107, 37).
    Directly extracts Sensor Bin coordinates:
      - Col 0: Azimuth bin [0, 106]
      - Col 1: Elevation bin [0, 36]
      - Col 2: Range bin [0, 255]
      - Col 3: Doppler in m/s (physical range [-20.0, 20.0])
      - Col 4: Power in dB (10 * log10(clip(raw_power, 1e-6, None)))

    Returns:
      (N, 5) point cloud array with columns:
      (Azimuth_bin, Elevation_bin, Range_bin, Doppler, Power)
    """
    if data.ndim == 2 and data.shape[1] == 5:
        return data.astype(np.float32)

    if data.ndim != 4 or data.shape[0] != 2:
        raise ValueError(f"Expected data shape (2, D, T, H) or (N, 5), got {data.shape}")

    # data[0] is power, data[1] is doppler
    raw_power = data[0]
    raw_doppler = data[1]

    epsilon = 1e-6
    power_db = 10.0 * np.log10(np.clip(raw_power, epsilon, None))

    # Correct horizontal flip inherent in the raw sensor measurements
    power_db = np.flip(power_db, axis=1)
    raw_doppler = np.flip(raw_doppler, axis=1)

    flat_power = power_db.ravel()
    total_elements = flat_power.size

    target_k = min(num_points, total_elements)
    if target_k <= 0:
        return np.zeros((num_points, 5), dtype=np.float32)

    # Extract top K points by power dB
    top_indices_flat = np.argpartition(flat_power, -target_k)[-target_k:]
    sorted_args = np.argsort(flat_power[top_indices_flat])[::-1]
    top_indices_flat = top_indices_flat[sorted_args]

    idx_d, idx_t, idx_h = np.unravel_index(top_indices_flat, power_db.shape)

    valid_power = flat_power[top_indices_flat].astype(np.float32)
    valid_doppler = raw_doppler[idx_d, idx_t, idx_h].astype(np.float32)

    # Sensor Bin coordinates
    a_vec = idx_t.astype(np.float32)  # Azimuth bin [0, 106]
    p_vec = idx_h.astype(np.float32)  # Elevation bin [0, 36]
    r_vec = idx_d.astype(np.float32)  # Range bin [0, 255]

    # Stack as (Azimuth_bin, Elevation_bin, Range_bin, Doppler, Power)
    points = np.stack([a_vec, p_vec, r_vec, valid_doppler, valid_power], axis=-1)

    # Padding if needed to guarantee (num_points, 5)
    if points.shape[0] < num_points:
        num_to_pad = num_points - points.shape[0]
        if points.shape[0] > 0:
            replace_indices = np.random.choice(points.shape[0], num_to_pad, replace=True)
            points = np.concatenate([points, points[replace_indices]], axis=0)
        else:
            points = np.zeros((num_points, 5), dtype=np.float32)

    return points.astype(np.float32)


def project_radar_to_2d(
    data: np.ndarray,
    target_res: int = 512,
    num_points: int = 4096,
    calib_params: Optional[Dict[str, Any]] = None,
    agg_mode: str = "depth_max",
    point_radius: int = 1,
) -> np.ndarray:
    """
    Directly projects 4D Radar (2, 256, 107, 37) onto 2D image plane (target_res, target_res, 3)
    using 1:1 Sensor Bin mapping and optimal RGB color representations:
      - X axis (Horizontal) <= Azimuth bin [0, 106] mapped linearly to [0, target_res - 1]
      - Y axis (Vertical)   <= Elevation bin [0, 36] mapped linearly to [0, target_res - 1]
      - Channel R (Power)   <= Power dB with per-frame adaptive min/max normalized to [0, 255]
      - Channel G (Range)   <= Range bin [0, 255] normalized linearly to [0, 255]
      - Channel B (Doppler) <= Doppler velocity with signed square-root companding (vmax=20.0 m/s)
                               to provide high color contrast in low-speed ranges without high-speed clipping.

    Returns:
      condition_map: np.ndarray of shape (target_res, target_res, 3), dtype=np.uint8 in [0, 255].
    """
    if data.ndim == 3 and data.shape[-1] == 3:
        return data.astype(np.uint8)

    params = dict(DEFAULT_CALIB_PARAMS)
    if calib_params is not None:
        params.update(calib_params)

    pt_radius = int(params.get("point_radius", point_radius))
    aggregation = params.get("agg_mode", agg_mode)
    vmax = float(params.get("doppler_max", SENSOR_DOPPLER_MAX))
    rmax = float(params.get("range_max", SENSOR_RANGE_MAX))

    # 1. Extract (N, 5) points: (Azimuth_bin, Elevation_bin, Range_bin, Doppler, Power)
    points = extract_radar_point_cloud(data, num_points=num_points)
    if points.shape[0] == 0:
        return np.zeros((target_res, target_res, 3), dtype=np.uint8)

    azimuth_bin = points[:, 0]    # [0, 106]
    elevation_bin = points[:, 1]  # [0, 36]
    range_bin = points[:, 2]      # [0, 255]
    valid_doppler = points[:, 3]
    valid_power = points[:, 4]

    # 2. 1:1 Bin Mapping to 2D Pixel Coordinates (u, v)
    max_az_bin = float(SENSOR_AZIMUTH_BINS - 1)      # 106.0
    max_el_bin = float(SENSOR_ELEVATION_BINS - 1)    # 36.0

    u_proj = (azimuth_bin / max_az_bin) * float(target_res - 1)
    v_proj = (elevation_bin / max_el_bin) * float(target_res - 1)

    u_pix = np.clip(np.rint(u_proj).astype(np.int32), 0, target_res - 1)
    v_pix = np.clip(np.rint(v_proj).astype(np.int32), 0, target_res - 1)

    # 3. Optimized Feature Mapping to RGB [0, 255]:
    #    - R Channel: Power dB (Per-frame Adaptive min/max)
    p_min, p_max = float(valid_power.min()), float(valid_power.max())
    if p_max - p_min > 1e-6:
        power_norm = (valid_power - p_min) / (p_max - p_min)
    else:
        power_norm = np.zeros_like(valid_power)
    r_channel = np.clip(power_norm, 0.0, 1.0) * 255.0

    #    - G Channel: Range bin [0, 255]
    range_norm = np.clip(range_bin / max(rmax, 1e-6), 0.0, 1.0)
    g_channel = range_norm * 255.0

    #    - B Channel: Doppler with Signed Square-Root Companding (vmax = 20.0 m/s)
    #      v = 0 -> 127.5 (neutral)
    #      v in [-2, 2] -> high contrast expansion (~90 to ~165)
    #      v up to +/- 20.0 -> smooth convergence to 0 and 255 without clipping loss
    doppler_clipped = np.clip(valid_doppler, -vmax, vmax)
    doppler_norm = 0.5 + 0.5 * np.sign(doppler_clipped) * (np.sqrt(np.abs(doppler_clipped) / vmax))
    b_channel = np.clip(doppler_norm, 0.0, 1.0) * 255.0

    point_rgb = np.stack([r_channel, g_channel, b_channel], axis=-1)  # (N, 3)

    # 4. Canvas Rendering & Collision Aggregation
    canvas = np.zeros((target_res, target_res, 3), dtype=np.float32)

    if aggregation == "accumulate":
        count_map = np.zeros((target_res, target_res, 1), dtype=np.float32)
        np.add.at(canvas, (v_pix, u_pix), point_rgb)
        np.add.at(count_map, (v_pix, u_pix, 0), 1.0)
        valid = count_map > 0
        canvas = np.where(valid, canvas / np.maximum(count_map, 1.0), 0.0)
    elif aggregation == "max":
        np.maximum.at(canvas, (v_pix, u_pix), point_rgb)
    else:
        # "depth_max": Depth ordering (Painter's algorithm: far-to-near, smaller range rendered on top)
        # Tie-breaker: higher power
        order = np.lexsort((valid_power, -range_bin))
        u_sorted = u_pix[order]
        v_sorted = v_pix[order]
        rgb_sorted = point_rgb[order]

        if pt_radius <= 0:
            canvas[v_sorted, u_sorted] = rgb_sorted
        else:
            for dy in range(-pt_radius, pt_radius + 1):
                for dx in range(-pt_radius, pt_radius + 1):
                    if dx * dx + dy * dy > pt_radius * pt_radius + 1:
                        continue
                    vv = np.clip(v_sorted + dy, 0, target_res - 1)
                    uu = np.clip(u_sorted + dx, 0, target_res - 1)
                    canvas[vv, uu] = rgb_sorted

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def radar_to_condition_tensor(
    data: np.ndarray,
    target_res: int = 512,
    num_points: int = 4096,
    calib_params: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Converts 4D radar tensor (2, 256, 107, 37) or (N, 5) point cloud into a
    normalized 3-channel 2D Condition Tensor of shape (3, target_res, target_res) in [0.0, 1.0].
    """
    cond_uint8 = project_radar_to_2d(
        data,
        target_res=target_res,
        num_points=num_points,
        calib_params=calib_params,
    )
    return torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0


def polar_to_cartesian(
    data: np.ndarray,
    num_points: int = 4096,
    coord_normalize: bool = True,
    target_res: int = 512,
) -> np.ndarray:
    """
    Backward-compatible wrapper: Projects 4D Radar grid data onto a 2D RGB Condition Map (H, W, 3)
    in [0, 255] uint8 using direct sensor bin coordinates.
    """
    return project_radar_to_2d(data, target_res=target_res, num_points=num_points)


class RadarCameraDataset(Dataset):
    """
    Dataset class handling paired 4D Radar Tensors and Monocular RGB frames.
    Directly uses sensor bin coordinates for radar 2D projection.
    """
    def __init__(
        self,
        data_dir: str,
        num_points: int = 4096,
        target_res: int = 512,
        split: str = "train",
        indices_path: Optional[str] = None,
        raw_width: int = 2560,
        raw_height: int = 720,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.num_points = num_points
        self.target_res = target_res
        self.raw_width = raw_width
        self.raw_height = raw_height
        self.calib_params = {
            "target_res": target_res,
        }

        # Discovery of paired images & radar conditions
        rgb_files = sorted([f for f in os.listdir(os.path.join(data_dir, "images")) if f.endswith(".png")])
        rpc_files = sorted([f for f in os.listdir(os.path.join(data_dir, "conditions")) if f.endswith(".npy")])

        rgb_names = {os.path.splitext(f)[0] for f in rgb_files}
        rpc_names = {os.path.splitext(f)[0] for f in rpc_files}
        common_names = sorted(list(rgb_names.intersection(rpc_names)))

        if len(common_names) == 0:
            raise RuntimeError(f"No paired data found in {data_dir}.")

        # Load pre-defined train/val split indices
        if indices_path is not None and os.path.exists(indices_path):
            indices = np.load(indices_path)
            self.file_names = [common_names[i] for i in indices]
        else:
            np.random.seed(42)
            indices = np.arange(len(common_names))
            np.random.shuffle(indices)

            split_idx = int(len(common_names) * 8 / 9)
            if split == "train":
                self.file_names = [common_names[i] for i in indices[:split_idx]]
            else:
                self.file_names = [common_names[i] for i in indices[split_idx:]]

            if indices_path is not None:
                os.makedirs(os.path.dirname(indices_path), exist_ok=True)
                np.save(indices_path, indices[:split_idx] if split == "train" else indices[split_idx:])

        print(f"[{split}] dataset initialized with {len(self.file_names)} samples.")

        self.rgb_transforms = transforms.Compose([
            transforms.Resize((self.target_res, self.target_res)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.file_names)

    def __getitem__(self, idx: int) -> dict:
        base_name = self.file_names[idx]

        # 1. Process RGB: Stereo (2560x720) -> Left Crop (1280x720) -> Resize (512x512) -> [-1, 1]
        img_path = os.path.join(self.data_dir, "images", f"{base_name}.png")
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        left_half = img.crop((0, 0, w // 2, h))
        rgb_tensor = self.rgb_transforms(left_half)

        # 2. Process Radar: 4D radar tensor -> Direct bin 2D condition map
        cached_cond_png = os.path.join(self.data_dir, "conditions_2d", f"{base_name}.png")
        cached_cond_npy = os.path.join(self.data_dir, "conditions_2d", f"{base_name}.npy")

        if os.path.exists(cached_cond_png):
            cond_img = Image.open(cached_cond_png).convert("RGB")
            if cond_img.size != (self.target_res, self.target_res):
                cond_img = cond_img.resize((self.target_res, self.target_res), Image.NEAREST)
            cond_uint8 = np.array(cond_img, dtype=np.uint8)
            radar_condition = torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0
        elif os.path.exists(cached_cond_npy):
            cond_uint8 = np.load(cached_cond_npy)
            radar_condition = torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0
        else:
            rpc_path = os.path.join(self.data_dir, "conditions", f"{base_name}.npy")
            rpc_4d = np.load(rpc_path)  # (2, 256, 107, 37)
            radar_condition = radar_to_condition_tensor(
                rpc_4d,
                target_res=self.target_res,
                num_points=self.num_points,
                calib_params=self.calib_params,
            )

        return {
            "pixel_values": rgb_tensor,
            "radar_condition": radar_condition,
        }
