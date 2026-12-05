import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ==============================================================================
# TJ4DRadSet Sensor & Camera Specifications (verified from dataset/DATASET.md)
# ==============================================================================
TJ4D_RAW_WIDTH: int = 1280
TJ4D_RAW_HEIGHT: int = 960
TJ4D_RADAR_DIM: int = 8  # [X, Y, Z, V_r, Range, Power, Alpha, Beta]

# Camera intrinsic matrix P2 (identical across all 7,757 frames in TJ4DRadSet)
TJ4D_DEFAULT_P2: np.ndarray = np.array(
    [
        [1110.42, 0.0, 625.197, 0.0],
        [0.0, 1110.32, 462.072, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# 4D Radar -> Camera extrinsic matrices for the two calibration groups (DATASET.md Sec. 4)
# NOTE: Strictly 4D Radar -> Camera (NEVER LiDAR).
TJ4D_DEFAULT_TR_SEQ_00_26: np.ndarray = np.array(
    [
        [0.01307991, -0.9998881, -0.00723589, 0.00368563],
        [-0.0598935, 0.00644008, -0.998184, 1.3341627],
        [0.9981189, 0.01348954, -0.0598025, 2.8750224],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

TJ4D_DEFAULT_TR_SEQ_27_43: np.ndarray = np.array(
    [
        [-0.00968298, -0.99992637, -0.00723589, -0.07209287],
        [-0.05973137, 0.00780171, -0.998184, 1.331309],
        [0.99816737, -0.0092332, -0.0598025, 2.93182059],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Physical normalization constants covering the FULL TJ4DRadSet range without clipping
# (DATASET.md Sec. 3: Range 0.57~402.55 m, Power 0~37.38 dB, V_r -32.90~25.80 m/s)
TJ4D_DEPTH_MIN: float = 0.0       # Lower reference depth (m) for log-nearness
TJ4D_DEPTH_MAX: float = 405.0     # Upper reference depth (m) covering full >400 m radar range
TJ4D_POWER_KNEE_DB: float = 22.0  # Core linear power knee (dB) (~p99 is 21.48 dB)
TJ4D_POWER_MAX_DB: float = 38.0   # Full max power bound (dB) (dataset max is 37.38 dB)
TJ4D_VR_KNEE: float = 12.0        # Core linear relative radial velocity range (m/s)
TJ4D_VR_MAX: float = 35.0         # Full max relative radial velocity bound (m/s)

DEFAULT_HOLDOUT_SEQUENCES: Tuple[str, ...] = ("05", "37")

DEFAULT_PROJ_PARAMS: Dict[str, Any] = {
    "target_res": 512,
    "raw_width": TJ4D_RAW_WIDTH,
    "raw_height": TJ4D_RAW_HEIGHT,
    "depth_min_ref": TJ4D_DEPTH_MIN,
    "depth_max_ref": TJ4D_DEPTH_MAX,
    "power_knee_db": TJ4D_POWER_KNEE_DB,
    "power_max_db": TJ4D_POWER_MAX_DB,
    "vr_knee": TJ4D_VR_KNEE,
    "vr_max": TJ4D_VR_MAX,
    "radius_near": 4,   # Z_cam < 25m
    "radius_mid": 3,    # 25m <= Z_cam < 65m
    "radius_far": 2,    # Z_cam >= 65m
}


def resolve_tj4d_paths(data_dir: str = "dataset") -> Dict[str, str]:
    """
    Resolves TJ4DRadSet asset directories strictly using 4D Radar data and Camera images.
    LiDAR point clouds and LiDAR calibration files are NEVER accessed.

    Note on Camera PNG path (per dataset/TJ4DRadSet_Public1/TJ4DRadSet_Non_Public/NOTE.md):
    `TJ4DRadSet_Non_Public/training/image_2` (7,757 RGB PNGs) is byte-identical to
    `TJ4DRadSet_LiDAR/training/image_2` and was deduplicated on disk. We check
    `TJ4DRadSet_Non_Public/training/image_2` first and fall back to the shared
    camera `image_2` folder (RGB camera PNGs only).
    """
    radar_root = os.path.join(data_dir, "TJ4DRadSet_Public1", "TJ4DRadSet_4DRadar")
    velodyne_dir = os.path.join(radar_root, "training", "velodyne")
    calib_dir = os.path.join(radar_root, "training", "calib")
    imagesets_dir = os.path.join(radar_root, "ImageSets")

    non_public_img_dir = os.path.join(
        data_dir, "TJ4DRadSet_Public1", "TJ4DRadSet_Non_Public", "training", "image_2"
    )
    shared_img_dir = os.path.join(data_dir, "TJ4DRadSet_LiDAR", "training", "image_2")
    if os.path.isdir(non_public_img_dir) and len(os.listdir(non_public_img_dir)) > 1:
        image_dir = non_public_img_dir
    elif os.path.isdir(shared_img_dir):
        image_dir = shared_img_dir
    else:
        raise FileNotFoundError(
            f"Could not locate TJ4DRadSet camera image_2 directory under '{data_dir}'."
        )

    for label, path in [
        ("4D Radar velodyne", velodyne_dir),
        ("4D Radar calib", calib_dir),
        ("ImageSets", imagesets_dir),
    ]:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"TJ4DRadSet {label} directory not found: '{path}'")

    # Guardrail: ensure radar velodyne & calib strictly point to 4DRadar, never LiDAR
    if "TJ4DRadSet_LiDAR" in os.path.normpath(velodyne_dir) or "TJ4DRadSet_LiDAR" in os.path.normpath(calib_dir):
        raise RuntimeError("LiDAR point cloud or LiDAR calibration must NEVER be used.")

    return {
        "radar_root": radar_root,
        "velodyne_dir": velodyne_dir,
        "calib_dir": calib_dir,
        "imagesets_dir": imagesets_dir,
        "image_dir": image_dir,
        "samples_dir": os.path.join(data_dir, "samples"),
    }


def load_holdout_sequences(
    data_dir: str = "dataset",
    configured_holdout: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Returns the sorted union of holdout sequence IDs (2-digit strings like '05', '37')
    from config and `dataset/samples/manifest.json` (plus any `.bin` files in `dataset/samples`).
    """
    seqs = set()
    if configured_holdout:
        for s in configured_holdout:
            seqs.add(str(s).zfill(2))

    samples_dir = os.path.join(data_dir, "samples")
    manifest_path = os.path.join(samples_dir, "manifest.json")
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for s in manifest.get("holdout_sequences", []):
            seqs.add(str(s).zfill(2))
        for fid in manifest.get("sample_frame_ids", []):
            if len(str(fid)) >= 2:
                seqs.add(str(fid)[:2])

    if os.path.isdir(samples_dir):
        for fname in os.listdir(samples_dir):
            if fname.endswith(".bin"):
                stem = os.path.splitext(fname)[0]
                if len(stem) >= 2 and stem[:2].isdigit():
                    seqs.add(stem[:2])

    if not seqs:
        seqs.update(DEFAULT_HOLDOUT_SEQUENCES)

    return sorted(seqs)


def load_kitti_calib(calib_path: str) -> Dict[str, np.ndarray]:
    """
    Parses a TJ4DRadSet KITTI-format 4D Radar -> Camera calibration file.
    Returns:
      - P2: (3, 4) camera projection matrix
      - R0_rect: (4, 4) rectification matrix
      - Tr_velo_to_cam: (4, 4) 4D Radar -> Camera extrinsic matrix
    """
    raw: Dict[str, np.ndarray] = {}
    with open(calib_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, val = line.split(":", 1)
            raw[key.strip()] = np.fromstring(val.strip(), sep=" ", dtype=np.float64)

    P2 = raw["P2"].reshape(3, 4)
    R0 = np.eye(4, dtype=np.float64)
    R0[:3, :3] = raw["R0_rect"].reshape(3, 3)
    Tr = np.eye(4, dtype=np.float64)
    Tr[:3, :4] = raw["Tr_velo_to_cam"].reshape(3, 4)
    return {"P2": P2, "R0_rect": R0, "Tr_velo_to_cam": Tr}


def get_default_calib_for_frame(frame_id: str) -> Dict[str, np.ndarray]:
    """
    Fallback calibration lookup by TJ4DRadSet sequence group (00~26 vs 27~43).
    """
    seq_num = int(frame_id[:2]) if len(frame_id) >= 2 and frame_id[:2].isdigit() else 0
    Tr = TJ4D_DEFAULT_TR_SEQ_00_26 if seq_num <= 26 else TJ4D_DEFAULT_TR_SEQ_27_43
    return {
        "P2": TJ4D_DEFAULT_P2.copy(),
        "R0_rect": np.eye(4, dtype=np.float64),
        "Tr_velo_to_cam": Tr.copy(),
    }


def load_radar_point_cloud(bin_path: str) -> np.ndarray:
    """
    Loads a TJ4DRadSet 4D Radar `.bin` file of shape (N, 8) float32:
      [0: X, 1: Y, 2: Z, 3: V_r, 4: Range, 5: Power, 6: Alpha, 7: Beta]
    """
    pts = np.fromfile(bin_path, dtype=np.float32)
    if pts.size == 0:
        return np.zeros((0, TJ4D_RADAR_DIM), dtype=np.float32)
    if pts.size % TJ4D_RADAR_DIM != 0:
        raise ValueError(
            f"Expected 8-float TJ4DRadSet radar point cloud in '{bin_path}', got {pts.size} floats."
        )
    pts = pts.reshape(-1, TJ4D_RADAR_DIM)
    valid = np.all(np.isfinite(pts), axis=1)
    return pts[valid]


def _map_power_physical(
    power_db: np.ndarray,
    power_knee_db: float = TJ4D_POWER_KNEE_DB,
    power_max_db: float = TJ4D_POWER_MAX_DB,
) -> np.ndarray:
    """
    Piecewise-linear + soft-companded mapping for Radar SNR Power (dB) -> [0.15, 1.0]
    (0.0 reserved for empty pixels). Allocates 85% of active dynamic range to [0, 22 dB]
    (~99% of returns) while preserving extreme strong returns up to 38 dB without clipping.
    """
    p = np.clip(power_db, 0.0, power_max_db)
    knee = max(min(power_knee_db, power_max_db - 1e-3), 1e-3)
    norm = np.where(
        p <= knee,
        (p / knee) * 0.85,
        0.85 + 0.15 * np.sqrt(np.clip((p - knee) / max(power_max_db - knee, 1e-6), 0.0, 1.0)),
    )
    return 0.15 + 0.85 * np.clip(norm, 0.0, 1.0)


def _map_depth_log_nearness(
    z_cam: np.ndarray,
    depth_min_ref: float = TJ4D_DEPTH_MIN,
    depth_max_ref: float = TJ4D_DEPTH_MAX,
) -> np.ndarray:
    """
    Maps Camera Depth Z_cam (m) -> Log-Nearness in [0.10, 1.0] (close = bright, far = dim,
    empty background = 0.0). Logarithmic compression dedicates high dynamic range to the
    2~70m traffic zone while preserving 70~250m structural context (buildings, trees, bridges).
    """
    log_min = np.log1p(depth_min_ref)
    log_max = np.log1p(max(depth_max_ref, depth_min_ref + 1.0))
    log_z = np.log1p(np.clip(z_cam, depth_min_ref, depth_max_ref))
    nearness = 1.0 - np.clip((log_z - log_min) / max(log_max - log_min, 1e-6), 0.0, 1.0)
    return 0.10 + 0.90 * nearness


def _map_doppler_symmetric(
    vr: np.ndarray,
    v_knee: float = TJ4D_VR_KNEE,
    v_max: float = TJ4D_VR_MAX,
) -> np.ndarray:
    """
    Maps Relative Radial Velocity V_r (m/s) -> [0.05, 0.95] centered at 0.5 (127.5 for V_r = 0).
    Empty pixels remain 0.0 so velocity sign and static vs moving targets stay clearly separable.
    """
    v_clipped = np.clip(vr, -v_max, v_max)
    v_abs = np.abs(v_clipped)
    v_sign = np.sign(v_clipped)
    v_knee = max(min(v_knee, v_max - 1e-3), 1e-3)
    mag = np.where(
        v_abs <= v_knee,
        (v_abs / v_knee) * 0.75,
        0.75 + 0.25 * np.sqrt(np.clip((v_abs - v_knee) / max(v_max - v_knee, 1e-6), 0.0, 1.0)),
    )
    return np.clip(0.5 + 0.45 * v_sign * mag, 0.05, 0.95)


def _splat_tier_painter(
    canvas: np.ndarray,
    u_pix: np.ndarray,
    v_pix: np.ndarray,
    rgb: np.ndarray,
    radius: int,
    target_res: int,
) -> None:
    """
    Vectorized depth-ordered Gaussian circular splatting onto `canvas` (H, W, 3) in-place.
    Points are already ordered far-to-near so nearer objects paint over farther ones.
    The Gaussian center pixel (dx=0, dy=0) has alpha=1.0 to keep exact foreground features.
    """
    if u_pix.size == 0:
        return
    if radius <= 0:
        canvas[v_pix, u_pix] = rgb
        return

    # Paint outer ring pixels first, center pixel last so foreground centers are crisp
    offsets: List[Tuple[float, int, int]] = []
    denom = float(radius + 0.5) ** 2
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            dist2 = float(dx * dx + dy * dy) / denom
            if dist2 <= 1.0:
                offsets.append((dist2, dy, dx))
    offsets.sort(key=lambda x: x[0], reverse=True)

    for dist2, dy, dx in offsets:
        alpha = float(np.exp(-1.5 * dist2))
        uu = u_pix + dx
        vv = v_pix + dy
        valid = (uu >= 0) & (uu < target_res) & (vv >= 0) & (vv < target_res)
        if not np.any(valid):
            continue
        uu_v = uu[valid]
        vv_v = vv[valid]
        rgb_v = rgb[valid]
        if alpha >= 0.999:
            canvas[vv_v, uu_v] = rgb_v
        else:
            canvas[vv_v, uu_v] = (1.0 - alpha) * canvas[vv_v, uu_v] + alpha * rgb_v


def project_radar_to_2d(
    points: np.ndarray,
    calib: Dict[str, np.ndarray],
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Projects ALL camera-visible TJ4DRadSet 4D Radar points (N, 8) — including weak returns,
    far-range (>350 m) reflections, border-overlapping points, and multipath returns — onto a
    square 2D RGB condition map (target_res, target_res, 3) aligned 1:1 with the resized CAM:
      1. Camera-frame transform: P_cam = R0_rect @ Tr_velo_to_cam @ [X, Y, Z, 1]^T
         No depth/SNR/power/CFAR/multipath filtering is applied (only z_cam > 1e-6 to avoid
         pinhole division by zero / behind-camera inversion).
      2. Perspective projection: p_img = P2 @ P_cam -> (u_raw, v_raw) in 1280x960
      3. Pixel-center aligned scaling to (target_res, target_res) matching PIL/torchvision Resize,
         retaining every point whose splat footprint touches [0, target_res - 1] without edge piling.
      4. Physical RGB encoding (0 = no return):
           - R: Power / SNR (dB, 0~38 dB) -> [0.15, 1.0] * 255
           - G: Log-Nearness from Z_cam (0~405 m) -> [0.10, 1.0] * 255 (bright = close)
           - B: Symmetric Relative Radial Velocity V_r (-35~+35 m/s) -> [0.05, 0.95] * 255
      5. Far-to-near Painter's algorithm with perspective-aware Gaussian splat radius
         (near <25m: r=4, mid 25~65m: r=3, far >=65m: r=2) for sparse 4D radar density.

    Returns:
      condition_map: np.ndarray of shape (target_res, target_res, 3), dtype=np.uint8.
    """
    if points.ndim == 3 and points.shape[-1] == 3:
        return points.astype(np.uint8)

    params = dict(DEFAULT_PROJ_PARAMS)
    if proj_params:
        params.update(proj_params)

    raw_w = float(params.get("raw_width", TJ4D_RAW_WIDTH))
    raw_h = float(params.get("raw_height", TJ4D_RAW_HEIGHT))
    r_far = int(params.get("radius_far", 2))
    r_mid = int(params.get("radius_mid", 3))
    r_near = int(params.get("radius_near", 4))
    max_radius = max(r_far, r_mid, r_near, 0)

    canvas = np.zeros((target_res, target_res, 3), dtype=np.float32)
    if points.size == 0:
        return canvas.astype(np.uint8)

    xyz = points[:, :3].astype(np.float64)
    vr = points[:, 3].astype(np.float32)
    power = points[:, 5].astype(np.float32)

    # 1. Transform 4D Radar -> Rectified Camera coordinates
    # Retain ALL forward points (no min_depth / max_depth / SNR / multipath drop)
    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    xyz_h = np.hstack([xyz, ones])  # (N, 4)
    cam_mat = calib["R0_rect"] @ calib["Tr_velo_to_cam"]  # (4, 4)
    pts_cam = (cam_mat @ xyz_h.T).T  # (N, 4)
    z_cam = pts_cam[:, 2]

    in_front = z_cam > 1e-6
    if not np.any(in_front):
        return canvas.astype(np.uint8)

    pts_cam = pts_cam[in_front]
    z_cam = z_cam[in_front].astype(np.float32)
    vr = vr[in_front]
    power = power[in_front]

    # 2. Perspective projection via P2 -> (u_raw, v_raw) in 1280x960
    proj = (calib["P2"] @ pts_cam.T).T  # (M, 3)
    u_raw = proj[:, 0] / proj[:, 2]
    v_raw = proj[:, 1] / proj[:, 2]

    # 3. Scale coordinates to (target_res, target_res) matching PIL/torchvision Resize
    # Keep every point whose Gaussian splat footprint touches the [0, target_res - 1] canvas
    u_scaled = (u_raw + 0.5) * (float(target_res) / raw_w) - 0.5
    v_scaled = (v_raw + 0.5) * (float(target_res) / raw_h) - 0.5
    u_pix = np.rint(u_scaled).astype(np.int32)
    v_pix = np.rint(v_scaled).astype(np.int32)

    touches_canvas = (
        (u_pix >= -max_radius)
        & (u_pix < target_res + max_radius)
        & (v_pix >= -max_radius)
        & (v_pix < target_res + max_radius)
    )
    if not np.any(touches_canvas):
        return canvas.astype(np.uint8)

    u_pix = u_pix[touches_canvas]
    v_pix = v_pix[touches_canvas]
    z_cam = z_cam[touches_canvas]
    vr = vr[touches_canvas]
    power = power[touches_canvas]

    # 4. Physical RGB encoding (unclipped across full TJ4DRadSet physical bounds)
    r_ch = _map_power_physical(
        power,
        power_knee_db=float(params.get("power_knee_db", TJ4D_POWER_KNEE_DB)),
        power_max_db=float(params.get("power_max_db", TJ4D_POWER_MAX_DB)),
    ) * 255.0
    g_ch = _map_depth_log_nearness(
        z_cam,
        depth_min_ref=float(params.get("depth_min_ref", TJ4D_DEPTH_MIN)),
        depth_max_ref=float(params.get("depth_max_ref", TJ4D_DEPTH_MAX)),
    ) * 255.0
    b_ch = _map_doppler_symmetric(
        vr,
        v_knee=float(params.get("vr_knee", TJ4D_VR_KNEE)),
        v_max=float(params.get("vr_max", TJ4D_VR_MAX)),
    ) * 255.0
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.float32)

    # 5. Perspective-aware far-to-near splatting
    tiers = [
        (z_cam >= 65.0, r_far),
        ((z_cam >= 25.0) & (z_cam < 65.0), r_mid),
        (z_cam < 25.0, r_near),
    ]
    for mask, rad in tiers:
        if not np.any(mask):
            continue
        sub_z = z_cam[mask]
        sub_p = power[mask]
        order = np.lexsort((sub_p, -sub_z))  # far -> near; tie-break by stronger power on top
        _splat_tier_painter(
            canvas,
            u_pix[mask][order],
            v_pix[mask][order],
            rgb[mask][order],
            radius=rad,
            target_res=target_res,
        )

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def radar_to_condition_tensor(
    points: np.ndarray,
    calib: Dict[str, np.ndarray],
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    Converts a TJ4DRadSet (N, 8) 4D Radar point cloud + calibration dict into a
    normalized 3-channel 2D Condition Tensor of shape (3, target_res, target_res) in [0.0, 1.0].
    """
    cond_uint8 = project_radar_to_2d(
        points,
        calib=calib,
        target_res=target_res,
        proj_params=proj_params,
    )
    return torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0


def load_sample_conditions(
    samples_dir: str = os.path.join("dataset", "samples"),
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
    max_samples: int = 8,
) -> Tuple[List[str], torch.Tensor]:
    """
    Loads isolated evaluation RPC `.bin` + `.txt` calib pairs from `dataset/samples`
    and converts them into (frame_ids, condition_tensor [B, 3, target_res, target_res]).
    """
    if not os.path.isdir(samples_dir):
        return [], torch.empty(0)

    bin_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".bin")])[:max_samples]
    frame_ids: List[str] = []
    cond_tensors: List[torch.Tensor] = []

    for fname in bin_files:
        fid = os.path.splitext(fname)[0]
        bin_path = os.path.join(samples_dir, fname)
        calib_path = os.path.join(samples_dir, f"{fid}.txt")
        pts = load_radar_point_cloud(bin_path)
        calib = load_kitti_calib(calib_path) if os.path.isfile(calib_path) else get_default_calib_for_frame(fid)
        cond_t = radar_to_condition_tensor(
            pts, calib=calib, target_res=target_res, proj_params=proj_params
        )
        frame_ids.append(fid)
        cond_tensors.append(cond_t)

    if not cond_tensors:
        return [], torch.empty(0)
    return frame_ids, torch.stack(cond_tensors, dim=0)


def build_tj4d_splits(
    data_dir: str = "dataset",
    holdout_sequences: Optional[Sequence[str]] = None,
    splits_output_dir: Optional[str] = None,
    include_unlabeled_train_frames: bool = False,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Builds leak-free sequence-level Train / Val frame ID lists from official TJ4DRadSet
    `ImageSets/{train,val}.txt`, strictly excluding all frames belonging to `holdout_sequences`.

    Returns:
      (train_ids, val_ids, excluded_sequences)
    """
    paths = resolve_tj4d_paths(data_dir)
    excluded_seqs = set(load_holdout_sequences(data_dir, holdout_sequences))

    def _read_ids(txt_name: str) -> List[str]:
        p = os.path.join(paths["imagesets_dir"], txt_name)
        with open(p, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    raw_train = _read_ids("train.txt")
    raw_val = _read_ids("val.txt")

    # Fast directory listing check instead of 23k+ per-file stat syscalls
    velo_set = {os.path.splitext(f)[0] for f in os.listdir(paths["velodyne_dir"]) if f.endswith(".bin")}
    calib_set = {os.path.splitext(f)[0] for f in os.listdir(paths["calib_dir"]) if f.endswith(".txt")}
    img_set = {os.path.splitext(f)[0] for f in os.listdir(paths["image_dir"]) if f.endswith(".png")}
    paired_set = velo_set & calib_set & img_set

    if include_unlabeled_train_frames:
        # 11 valid object-less frames in train sequences 06 & 38 (DATASET.md Sec. 5)
        known = set(raw_train) | set(raw_val)
        extra_train = sorted(fid for fid in paired_set if fid not in known)
        raw_train = sorted(raw_train + extra_train)

    # Filter out held-out evaluation sequences & verify file pairing
    def _filter_valid(ids: List[str]) -> List[str]:
        return [fid for fid in ids if fid[:2] not in excluded_seqs and fid in paired_set]

    train_ids = _filter_valid(raw_train)
    val_ids = _filter_valid(raw_val)

    # Strict zero-leakage assertion at sequence level
    train_seqs = {fid[:2] for fid in train_ids}
    val_seqs = {fid[:2] for fid in val_ids}
    if train_seqs & val_seqs:
        raise RuntimeError(f"Sequence overlap between train and val: {train_seqs & val_seqs}")
    if (train_seqs | val_seqs) & excluded_seqs:
        raise RuntimeError(f"Holdout sequences leaked into train/val: {(train_seqs | val_seqs) & excluded_seqs}")

    if splits_output_dir:
        os.makedirs(splits_output_dir, exist_ok=True)
        with open(os.path.join(splits_output_dir, "train_ids.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(train_ids) + "\n")
        with open(os.path.join(splits_output_dir, "val_ids.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(val_ids) + "\n")
        with open(os.path.join(splits_output_dir, "split_summary.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "train_frames": len(train_ids),
                    "train_sequences": sorted(train_seqs),
                    "val_frames": len(val_ids),
                    "val_sequences": sorted(val_seqs),
                    "holdout_sequences": sorted(excluded_seqs),
                },
                f,
                indent=2,
            )

    return train_ids, val_ids, sorted(excluded_seqs)


class RadarCameraDataset(Dataset):
    """
    PyTorch Dataset for paired TJ4DRadSet 4D Radar Point Clouds (RPC) and
    Monocular Camera Images (CAM), with exact 4D Radar -> Camera calibration
    projection and strict sequence-level holdout isolation.
    """

    def __init__(
        self,
        data_dir: str = "dataset",
        target_res: int = 512,
        split: str = "train",
        holdout_sequences: Optional[Sequence[str]] = None,
        cache_dir: Optional[str] = None,
        proj_params: Optional[Dict[str, Any]] = None,
        frame_ids: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        include_unlabeled_train_frames: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.target_res = int(target_res)
        self.split = split
        self.cache_dir = cache_dir
        self.proj_params = dict(DEFAULT_PROJ_PARAMS)
        self.proj_params["target_res"] = self.target_res
        if proj_params:
            self.proj_params.update(proj_params)

        self.paths = resolve_tj4d_paths(data_dir)
        self.holdout_sequences = load_holdout_sequences(data_dir, holdout_sequences)

        if frame_ids is not None:
            # Still strictly enforce holdout exclusion
            excluded = set(self.holdout_sequences)
            self.frame_ids = [fid for fid in frame_ids if fid[:2] not in excluded]
        else:
            train_ids, val_ids, _ = build_tj4d_splits(
                data_dir=data_dir,
                holdout_sequences=self.holdout_sequences,
                include_unlabeled_train_frames=include_unlabeled_train_frames,
            )
            if split == "train":
                self.frame_ids = train_ids
            elif split in ("val", "test"):
                self.frame_ids = val_ids
            else:
                raise ValueError(f"Unsupported split '{split}'. Expected 'train' or 'val'.")

        if max_samples is not None and max_samples > 0 and len(self.frame_ids) > max_samples:
            # Uniformly stride across sequences to keep scene diversity when subsampling
            step = max(len(self.frame_ids) // max_samples, 1)
            self.frame_ids = self.frame_ids[::step][:max_samples]

        if len(self.frame_ids) == 0:
            raise RuntimeError(f"No paired TJ4DRadSet frames found for split='{split}' in '{data_dir}'.")

        # Cache parsed calib matrices (only 2 distinct sets in TJ4DRadSet, tiny dict)
        self._calib_cache: Dict[str, Dict[str, np.ndarray]] = {}

        self.rgb_transforms = transforms.Compose(
            [
                transforms.Resize(
                    (self.target_res, self.target_res),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        n_seqs = len({fid[:2] for fid in self.frame_ids})
        print(
            f"[TJ4DRadSet:{split}] {len(self.frame_ids)} frames across {n_seqs} sequences "
            f"(excluded holdout sequences: {self.holdout_sequences})."
        )

    def _get_calib(self, frame_id: str) -> Dict[str, np.ndarray]:
        seq = frame_id[:2]
        if seq not in self._calib_cache:
            calib_path = os.path.join(self.paths["calib_dir"], f"{frame_id}.txt")
            self._calib_cache[seq] = load_kitti_calib(calib_path)
        return self._calib_cache[seq]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        fid = self.frame_ids[idx]

        # 1. Load Monocular Camera Image (1280x960 RGB) -> Resize to (512, 512) -> [-1, 1]
        img_path = os.path.join(self.paths["image_dir"], f"{fid}.png")
        with Image.open(img_path) as img:
            rgb_tensor = self.rgb_transforms(img.convert("RGB"))

        # 2. Load cached 2D projected Radar condition map, or project on-the-fly from .bin + calib
        radar_condition: Optional[torch.Tensor] = None
        if self.cache_dir:
            cached_png = os.path.join(self.cache_dir, f"{fid}.png")
            if os.path.isfile(cached_png):
                with Image.open(cached_png) as cond_img:
                    cond_img = cond_img.convert("RGB")
                    if cond_img.size != (self.target_res, self.target_res):
                        cond_img = cond_img.resize((self.target_res, self.target_res), Image.NEAREST)
                    cond_uint8 = np.array(cond_img, dtype=np.uint8)
                radar_condition = torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0

        if radar_condition is None:
            bin_path = os.path.join(self.paths["velodyne_dir"], f"{fid}.bin")
            pts = load_radar_point_cloud(bin_path)
            calib = self._get_calib(fid)
            radar_condition = radar_to_condition_tensor(
                pts,
                calib=calib,
                target_res=self.target_res,
                proj_params=self.proj_params,
            )

        return {
            "pixel_values": rgb_tensor,
            "radar_condition": radar_condition,
            "frame_id": fid,
        }
