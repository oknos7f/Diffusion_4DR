import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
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
TJ4D_DEPTH_MIN: float = 0.0
TJ4D_DEPTH_MAX: float = 405.0
TJ4D_POWER_KNEE_DB: float = 22.0
TJ4D_POWER_MAX_DB: float = 38.0
TJ4D_VR_KNEE: float = 12.0
TJ4D_VR_MAX: float = 35.0

# Verified stationary/high-redundancy sequences & byte-identical PNG neighbors (DATASET.md Sec. 3)
TJ4D_STATIONARY_SEQUENCES: Tuple[str, ...] = ("02", "04", "08", "41", "42", "43")
TJ4D_DUPLICATE_PNG_FRAMES: Tuple[str, ...] = ("000059", "290022", "290057", "290071", "310137")

DEFAULT_HOLDOUT_SEQUENCES: Tuple[str, ...] = ("05", "37")

DEFAULT_PROJ_PARAMS: Dict[str, Any] = {
    "target_res": 512,
    "target_width": None,
    "target_height": None,
    "raw_width": TJ4D_RAW_WIDTH,
    "raw_height": TJ4D_RAW_HEIGHT,
    # "legacy" (3ch uint8), "normalized_float" (6ch float32, S1), or "normalized_ego_float" (8ch float32, S1+S2)
    "splatting_mode": "normalized_ego_float",
    "depth_min_ref": TJ4D_DEPTH_MIN,
    "depth_max_ref": TJ4D_DEPTH_MAX,
    "power_knee_db": TJ4D_POWER_KNEE_DB,
    "power_max_db": TJ4D_POWER_MAX_DB,
    "vr_knee": TJ4D_VR_KNEE,
    "vr_max": TJ4D_VR_MAX,
    "dynamic_sigma_v": 0.5,
    "radius_near": 4,   # Z_cam < 25m
    "radius_mid": 3,    # 25m <= Z_cam < 65m
    "radius_far": 2,    # Z_cam >= 65m
}


def resolve_target_hw(
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int]:
    """Resolves (target_height, target_width) supporting both 4:3 native (384, 512) and legacy square (512, 512)."""
    params = proj_params or {}
    tw = params.get("target_width")
    th = params.get("target_height")
    w = int(tw) if tw is not None else int(target_res)
    h = int(th) if th is not None else int(target_res)
    return h, w


def resolve_conditioning_channels(splatting_mode: str) -> int:
    if splatting_mode == "legacy":
        return 3
    if splatting_mode == "normalized_float":
        return 6
    if splatting_mode == "normalized_ego_float":
        return 8
    raise ValueError(f"Unsupported splatting_mode: '{splatting_mode}'")


def resolve_tj4d_paths(data_dir: str = "dataset") -> Dict[str, str]:
    """
    Resolves TJ4DRadSet asset directories strictly using 4D Radar data and Camera images.
    LiDAR point clouds and LiDAR calibration files are NEVER accessed.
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
    seq_num = int(frame_id[:2]) if len(frame_id) >= 2 and frame_id[:2].isdigit() else 0
    Tr = TJ4D_DEFAULT_TR_SEQ_00_26 if seq_num <= 26 else TJ4D_DEFAULT_TR_SEQ_27_43
    return {
        "P2": TJ4D_DEFAULT_P2.copy(),
        "R0_rect": np.eye(4, dtype=np.float64),
        "Tr_velo_to_cam": Tr.copy(),
    }


def load_radar_point_cloud(bin_path: str) -> np.ndarray:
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


# ==============================================================================
# Phase 2 (S2): 4D Radar-Only RANSAC Ego-Motion Estimation (No LiDAR/GNSS/IMU)
# ==============================================================================

def estimate_radar_ego_velocity(
    points: np.ndarray,
    inlier_thresh: float = 0.45,
    max_iters: int = 80,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    4D Radar-Only RANSAC Ego-Velocity Estimator (100% RPC-Only, No LiDAR/GNSS/IMU).

    Physics model (verified on TJ4DRadSet DATASET.md Sec. 3):
      Static background points satisfy: V_r_i + u_i^T v_ego = 0  <=>  u_i^T v_ego = -V_r_i,
      where u_i = [X_i, Y_i, Z_i] / Range_i is the unit line-of-sight vector in radar coordinates.

    Uses 2-point planar RANSAC (vx, vy) with power-weighted inlier scoring followed by
    power-weighted 3D IRLS refinement (ridge-damped vertical vz) to recover:
      - v_ego: (3,) float32 estimated ego velocity [vx, vy, vz] (m/s)
      - v_abs: (N,) float32 ego-compensated absolute radial velocity V_abs = V_r + u^T v_ego (m/s)
      - static_inliers: (N,) bool mask of static scene points (|V_abs| < inlier_thresh)
    """
    n = points.shape[0]
    if n < 6:
        return np.zeros(3, dtype=np.float32), np.zeros(n, dtype=np.float32), np.ones(n, dtype=bool)

    xyz = points[:, :3].astype(np.float64)
    vr = points[:, 3].astype(np.float64)
    rng = np.linalg.norm(xyz, axis=1)
    valid = rng > 0.5
    if np.sum(valid) < 6:
        return np.zeros(3, dtype=np.float32), vr.astype(np.float32), np.abs(vr) < inlier_thresh

    # Stationary shortcut: TJ4DRadSet stationary sequences (02, 04, 08, 41, 42, 43) have ~98.7% V_r == 0
    if np.mean(np.abs(vr[valid]) < 0.15) > 0.60:
        v_ego = np.zeros(3, dtype=np.float32)
        v_abs = vr.astype(np.float32)
        return v_ego, v_abs, np.abs(v_abs) < inlier_thresh

    u_all = xyz / np.maximum(rng[:, None], 1e-6)
    u = u_all[valid, :2]
    y = -vr[valid]
    pwr = np.clip(points[valid, 5].astype(np.float64), 1.0, 40.0)
    m = u.shape[0]

    gen = np.random.default_rng(seed + n)
    idx_a = gen.integers(0, m, size=max_iters)
    idx_b = gen.integers(0, m, size=max_iters)

    best_score = float(np.sum(pwr[np.abs(y) < inlier_thresh]))
    best_v2 = np.zeros(2, dtype=np.float64)

    for k in range(max_iters):
        ia, ib = idx_a[k], idx_b[k]
        if ia == ib:
            continue
        a00, a01 = u[ia, 0], u[ia, 1]
        a10, a11 = u[ib, 0], u[ib, 1]
        det = a00 * a11 - a01 * a10
        if abs(det) < 0.08:
            continue
        y0, y1 = y[ia], y[ib]
        vx = (y0 * a11 - a01 * y1) / det
        vy = (a00 * y1 - y0 * a10) / det
        if abs(vx) > 40.0 or abs(vy) > 15.0:
            continue
        resid = np.abs(u[:, 0] * vx + u[:, 1] * vy - y)
        score = float(np.sum(pwr[resid < inlier_thresh]))
        if score > best_score:
            best_score = score
            best_v2[0] = vx
            best_v2[1] = vy

    # Power-weighted 3D least-squares refinement on RANSAC inliers (strong ridge prior on vz ≈ 0)
    resid = np.abs(u[:, 0] * best_v2[0] + u[:, 1] * best_v2[1] - y)
    in_m = resid < inlier_thresh
    if np.sum(in_m) >= 5:
        U3 = u_all[valid][in_m]
        y_in = y[in_m]
        w_in = pwr[in_m]
        UW = U3 * w_in[:, None]
        H = UW.T @ U3 + np.diag([1e-3, 1e-3, 5.0])
        g = UW.T @ y_in
        v_ego = np.linalg.solve(H, g)
    else:
        v_ego = np.array([best_v2[0], best_v2[1], 0.0], dtype=np.float64)

    v_abs = vr + (u_all @ v_ego)
    inliers = np.abs(v_abs) < inlier_thresh
    return v_ego.astype(np.float32), v_abs.astype(np.float32), inliers


# ==============================================================================
# Phase 3 (M2): 4D Radar-Only Causal Multi-Frame Temporal Accumulation (Doppler-ICP)
# ==============================================================================

def _align_static_pair_2d_icp(
    x_prev: np.ndarray,
    x_curr: np.ndarray,
    v_mid: np.ndarray,
    max_icp_iters: int = 3,
    inlier_gate: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    100% RPC-Only causal registration from frame (t-1) static points to frame (t) static points.
    Automatically selects TJ4DRadSet's true radar arrival-time multiple dt in {0, 1/15, 2/15, 3/15}s
    via RANSAC ego-velocity prediction, then refines planar SE(2) (R, t) via trimmed point-to-point ICP.
    Returns (R_3x3, t_3) mapping p_prev -> R @ p_prev + t in frame (t) radar coordinates.
    """
    R_id = np.eye(3, dtype=np.float64)
    v_norm = float(np.linalg.norm(v_mid))
    if v_norm < 0.20 or x_prev.shape[0] < 20 or x_curr.shape[0] < 20:
        return R_id, np.zeros(3, dtype=np.float64)

    tree = cKDTree(x_curr[:, :2])
    best_dt = 1.0 / 15.0
    best_med = float("inf")
    for dt_c in (0.0, 1.0 / 15.0, 2.0 / 15.0, 3.0 / 15.0):
        pred_xy = (x_prev[:, :2] - v_mid[None, :2] * dt_c)
        d, _ = tree.query(pred_xy, k=1)
        med = float(np.median(d))
        if med < best_med:
            best_med = med
            best_dt = dt_c

    t_init = (-v_mid * best_dt).astype(np.float64)
    R_tot = np.eye(2, dtype=np.float64)
    t_tot = t_init[:2].copy()
    pts2d = x_prev[:, :2] + t_tot[None, :]

    for _ in range(max_icp_iters):
        d, idx = tree.query(pts2d, k=1)
        inl = d < inlier_gate
        if int(np.sum(inl)) < 20:
            break
        A = pts2d[inl]
        B = x_curr[idx[inl], :2]
        ma = A.mean(axis=0)
        mb = B.mean(axis=0)
        Ac = A - ma
        Bc = B - mb
        H = Ac.T @ Bc
        U, _, Vt = np.linalg.svd(H)
        R_step = Vt.T @ U.T
        if np.linalg.det(R_step) < 0:
            Vt[-1, :] *= -1
            R_step = Vt.T @ U.T
        t_step = mb - R_step @ ma
        R_tot = R_step @ R_tot
        t_tot = R_step @ t_tot + t_step
        pts2d = (x_prev[:, :2] @ R_tot.T) + t_tot[None, :]

    # Accept ICP refinement ONLY if strictly better than Doppler-only & physically plausible (<8 deg yaw)
    yaw_rad = abs(float(np.arctan2(R_tot[1, 0], R_tot[0, 0])))
    d_post, _ = tree.query(pts2d, k=1)
    med_post = float(np.median(d_post))
    delta_t_resid = float(np.linalg.norm(t_tot - t_init[:2]))

    R3 = np.eye(3, dtype=np.float64)
    if med_post < best_med and yaw_rad < np.deg2rad(8.0) and delta_t_resid < 1.2:
        R3[:2, :2] = R_tot
        t3 = np.array([t_tot[0], t_tot[1], t_init[2]], dtype=np.float64)
        return R3, t3
    return R3, t_init


def accumulate_multiframe_radar(
    frame_id: str,
    velodyne_dir: str,
    num_past_frames: int = 3,
    static_inlier_thresh: float = 0.45,
    power_decay: float = 0.92,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase 3 (M2): 4D Radar-Only Causal Multi-Frame Static Accumulation (No LiDAR/GNSS/IMU).
    Accumulates strictly STATIC background points from past frames `[t-1, ..., t-K]` within the
    SAME sequence into frame `t` coordinates via RANSAC Doppler-ICP, while keeping ALL dynamic
    targets exclusively from current frame `t` (zero ghosting/trails).

    Returns:
      - accum_points: (N_total, 8) float32 combined 4D radar point cloud in frame `t` coordinates
      - dt_norm:      (N_total,) float32 temporal age tag (0.0 for current frame t, k/K for past static)
    """
    curr_path = os.path.join(velodyne_dir, f"{frame_id}.bin")
    pts_curr = load_radar_point_cloud(curr_path)
    n_curr = pts_curr.shape[0]
    if num_past_frames <= 0 or n_curr == 0 or len(frame_id) < 6 or not frame_id.isdigit():
        return pts_curr, np.zeros((n_curr,), dtype=np.float32)

    seq = frame_id[:2]
    fnum = int(frame_id[2:])

    v_curr, _, static_curr = estimate_radar_ego_velocity(pts_curr, inlier_thresh=static_inlier_thresh)
    v_ego_t = v_curr.astype(np.float64)

    all_pts = [pts_curr]
    all_dt = [np.zeros((n_curr,), dtype=np.float32)]

    # Compose transforms backward: T_{step -> t}
    R_to_t = np.eye(3, dtype=np.float64)
    t_to_t = np.zeros(3, dtype=np.float64)

    step_pts = pts_curr
    step_v = v_curr
    step_static = static_curr

    for k in range(1, int(num_past_frames) + 1):
        prev_num = fnum - k
        if prev_num < 0:
            break
        prev_fid = f"{seq}{prev_num:04d}"
        prev_path = os.path.join(velodyne_dir, f"{prev_fid}.bin")
        if not os.path.isfile(prev_path):
            break

        pts_prev = load_radar_point_cloud(prev_path)
        if pts_prev.shape[0] < 16:
            break

        v_prev, _, static_prev = estimate_radar_ego_velocity(pts_prev, inlier_thresh=static_inlier_thresh)
        v_mid = 0.5 * (step_v.astype(np.float64) + v_prev.astype(np.float64))

        R_step, t_step = _align_static_pair_2d_icp(
            pts_prev[static_prev, :3].astype(np.float64),
            step_pts[step_static, :3].astype(np.float64),
            v_mid,
        )
        # Compose: p_t = R_to_t @ (R_step @ p_prev + t_step) + t_to_t
        t_to_t = R_to_t @ t_step + t_to_t
        R_to_t = R_to_t @ R_step

        # Warp ONLY strictly static points from t-k into frame t
        if np.any(static_prev):
            warped = pts_prev[static_prev].copy()
            xyz_w = (warped[:, :3].astype(np.float64) @ R_to_t.T) + t_to_t[None, :]
            rng_w = np.linalg.norm(xyz_w, axis=1)
            keep_r = rng_w > 0.5
            if np.any(keep_r):
                warped = warped[keep_r]
                xyz_w = xyz_w[keep_r]
                rng_w = rng_w[keep_r]
                u_w = xyz_w / np.maximum(rng_w[:, None], 1e-6)
                warped[:, :3] = xyz_w.astype(np.float32)
                # Set V_r consistent with static background at frame t (so V_abs == 0 & dyn_prob == 0)
                warped[:, 3] = (-(u_w @ v_ego_t)).astype(np.float32)
                warped[:, 4] = rng_w.astype(np.float32)
                warped[:, 5] = (warped[:, 5] * (float(power_decay) ** k)).astype(np.float32)
                all_pts.append(warped)
                all_dt.append(np.full((warped.shape[0],), float(k) / float(num_past_frames), dtype=np.float32))

        step_pts = pts_prev
        step_v = v_prev
        step_static = static_prev

    return np.concatenate(all_pts, axis=0), np.concatenate(all_dt, axis=0)


def compute_frame_sampling_weights(
    frame_ids: Sequence[str],
    stationary_weight: float = 0.30,
    duplicate_png_weight: float = 0.50,
    inv_sqrt_seq_len: bool = True,
) -> List[float]:
    """
    Phase 2 (S6): Computes per-frame sampling weights for `WeightedRandomSampler` to prevent
    stationary/high-redundancy sequences (`02, 04, 08, 41, 42, 43`) and byte-identical PNG
    neighbors from biasing diffusion training toward repetitive under-overpass scenes.
    """
    seq_counts: Dict[str, int] = {}
    for fid in frame_ids:
        seq = fid[:2]
        seq_counts[seq] = seq_counts.get(seq, 0) + 1

    stat_set = set(TJ4D_STATIONARY_SEQUENCES)
    dup_set = set(TJ4D_DUPLICATE_PNG_FRAMES)
    weights: List[float] = []
    for fid in frame_ids:
        seq = fid[:2]
        w = 1.0
        if inv_sqrt_seq_len:
            w /= float(np.sqrt(max(seq_counts[seq], 1)))
        if seq in stat_set:
            w *= float(stationary_weight)
        if fid in dup_set:
            w *= float(duplicate_png_weight)
        weights.append(w)

    mean_w = float(np.mean(weights)) if weights else 1.0
    return [w / max(mean_w, 1e-8) for w in weights]


def _map_power_physical(
    power_db: np.ndarray,
    power_knee_db: float = TJ4D_POWER_KNEE_DB,
    power_max_db: float = TJ4D_POWER_MAX_DB,
) -> np.ndarray:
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
    target_w: int,
    target_h: int,
) -> None:
    if u_pix.size == 0:
        return
    if radius <= 0:
        valid = (u_pix >= 0) & (u_pix < target_w) & (v_pix >= 0) & (v_pix < target_h)
        canvas[v_pix[valid], u_pix[valid]] = rgb[valid]
        return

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
        valid = (uu >= 0) & (uu < target_w) & (vv >= 0) & (vv < target_h)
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
    """Legacy Phase 0 3-channel uint8 projection."""
    if points.ndim == 3 and points.shape[-1] == 3:
        return points.astype(np.uint8)

    params = dict(DEFAULT_PROJ_PARAMS)
    if proj_params:
        params.update(proj_params)

    target_h, target_w = resolve_target_hw(target_res, params)
    raw_w = float(params.get("raw_width", TJ4D_RAW_WIDTH))
    raw_h = float(params.get("raw_height", TJ4D_RAW_HEIGHT))
    r_far = int(params.get("radius_far", 2))
    r_mid = int(params.get("radius_mid", 3))
    r_near = int(params.get("radius_near", 4))
    max_radius = max(r_far, r_mid, r_near, 0)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
    if points.size == 0:
        return canvas.astype(np.uint8)

    xyz = points[:, :3].astype(np.float64)
    vr = points[:, 3].astype(np.float32)
    power = points[:, 5].astype(np.float32)

    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    cam_mat = calib["R0_rect"] @ calib["Tr_velo_to_cam"]
    pts_cam = (cam_mat @ np.hstack([xyz, ones]).T).T
    z_cam = pts_cam[:, 2]

    in_front = z_cam > 1e-6
    if not np.any(in_front):
        return canvas.astype(np.uint8)

    pts_cam = pts_cam[in_front]
    z_cam = z_cam[in_front].astype(np.float32)
    vr = vr[in_front]
    power = power[in_front]

    proj = (calib["P2"] @ pts_cam.T).T
    u_raw = proj[:, 0] / proj[:, 2]
    v_raw = proj[:, 1] / proj[:, 2]

    u_pix = np.rint((u_raw + 0.5) * (float(target_w) / raw_w) - 0.5).astype(np.int32)
    v_pix = np.rint((v_raw + 0.5) * (float(target_h) / raw_h) - 0.5).astype(np.int32)

    touches_canvas = (
        (u_pix >= -max_radius)
        & (u_pix < target_w + max_radius)
        & (v_pix >= -max_radius)
        & (v_pix < target_h + max_radius)
    )
    if not np.any(touches_canvas):
        return canvas.astype(np.uint8)

    u_pix = u_pix[touches_canvas]
    v_pix = v_pix[touches_canvas]
    z_cam = z_cam[touches_canvas]
    vr = vr[touches_canvas]
    power = power[touches_canvas]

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
        order = np.lexsort((sub_p, -sub_z))
        _splat_tier_painter(
            canvas,
            u_pix[mask][order],
            v_pix[mask][order],
            rgb[mask][order],
            radius=rad,
            target_w=target_w,
            target_h=target_h,
        )

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def project_radar_to_multichannel(
    points: np.ndarray,
    calib: Dict[str, np.ndarray],
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
    dt_norm: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Normalized Weight-Accumulated Porter-Duff Splatting (Zero Halo Contamination):
      - `splatting_mode == "normalized_float"` (Phase 1 S1, 6ch):
        [0: Power, 1: Log-Nearness, 2: V_r, 3: Splat_Confidence, 4: Point_Density, 5: Z_zero_flag]
      - `splatting_mode == "normalized_ego_float"` (Phase 2 S1+S2, 8ch):
        [0: Power, 1: Log-Nearness, 2: V_abs (RANSAC ego-compensated), 3: Dynamic_Prob,
         4: Splat_Confidence, 5: Point_Density, 6: Z_zero_flag, 7: V_r (raw ego cue)]
    """
    params = dict(DEFAULT_PROJ_PARAMS)
    if proj_params:
        params.update(proj_params)

    mode = str(params.get("splatting_mode", "normalized_ego_float"))
    use_ego = (mode == "normalized_ego_float")
    out_c = 8 if use_ego else 6

    target_h, target_w = resolve_target_hw(target_res, params)
    raw_w = float(params.get("raw_width", TJ4D_RAW_WIDTH))
    raw_h = float(params.get("raw_height", TJ4D_RAW_HEIGHT))
    r_far = int(params.get("radius_far", 2))
    r_mid = int(params.get("radius_mid", 3))
    r_near = int(params.get("radius_near", 4))
    max_radius = max(r_far, r_mid, r_near, 0)

    out = np.zeros((out_c, target_h, target_w), dtype=np.float32)
    if points.size == 0:
        return out

    # Phase 2 S2: 4D Radar-Only RANSAC Ego-Velocity Estimation on ALL 113-deg FOV points
    if dt_norm is not None and dt_norm.shape[0] == points.shape[0]:
        pt_recency = (0.65 ** (dt_norm.astype(np.float32) * 3.0)).astype(np.float32)
    else:
        pt_recency = np.ones((points.shape[0],), dtype=np.float32)

    if use_ego:
        _, v_abs_all, _ = estimate_radar_ego_velocity(points)
        sigma_v = float(params.get("dynamic_sigma_v", 0.5))
        dyn_prob_all = (1.0 - np.exp(-(v_abs_all ** 2) / max(2.0 * sigma_v * sigma_v, 1e-6))).astype(np.float32)
    else:
        v_abs_all = None
        dyn_prob_all = None

    xyz = points[:, :3].astype(np.float64)
    vr = points[:, 3].astype(np.float32)
    power = points[:, 5].astype(np.float32)
    z_zero_flag = ((np.abs(points[:, 2]) < 1e-6) & (np.abs(points[:, 7]) < 1e-6)).astype(np.float32)

    ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
    cam_mat = calib["R0_rect"] @ calib["Tr_velo_to_cam"]
    pts_cam = (cam_mat @ np.hstack([xyz, ones]).T).T
    z_cam = pts_cam[:, 2]
    in_front = z_cam > 1e-6
    if not np.any(in_front):
        return out

    pts_cam = pts_cam[in_front]
    z_cam = z_cam[in_front].astype(np.float32)
    vr = vr[in_front]
    power = power[in_front]
    z_zero_flag = z_zero_flag[in_front]
    pt_recency = pt_recency[in_front]
    if use_ego:
        v_abs = v_abs_all[in_front]
        dyn_prob = dyn_prob_all[in_front]

    proj = (calib["P2"] @ pts_cam.T).T
    u_raw = proj[:, 0] / proj[:, 2]
    v_raw = proj[:, 1] / proj[:, 2]

    u_pix = np.rint((u_raw + 0.5) * (float(target_w) / raw_w) - 0.5).astype(np.int32)
    v_pix = np.rint((v_raw + 0.5) * (float(target_h) / raw_h) - 0.5).astype(np.int32)

    touches = (
        (u_pix >= -max_radius)
        & (u_pix < target_w + max_radius)
        & (v_pix >= -max_radius)
        & (v_pix < target_h + max_radius)
    )
    if not np.any(touches):
        return out

    u_pix = u_pix[touches]
    v_pix = v_pix[touches]
    z_cam = z_cam[touches]
    vr = vr[touches]
    power = power[touches]
    z_zero_flag = z_zero_flag[touches]
    pt_recency = pt_recency[touches]
    if use_ego:
        v_abs = v_abs[touches]
        dyn_prob = dyn_prob[touches]

    n_pix = target_h * target_w

    in_img = (u_pix >= 0) & (u_pix < target_w) & (v_pix >= 0) & (v_pix < target_h)
    if np.any(in_img):
        flat_c = v_pix[in_img] * target_w + u_pix[in_img]
        hits = np.bincount(flat_c, minlength=n_pix).astype(np.float32)
        density_flat = np.clip(np.log1p(hits) / np.log1p(10.0), 0.0, 1.0)
    else:
        density_flat = np.zeros(n_pix, dtype=np.float32)

    p_ch = _map_power_physical(
        power,
        power_knee_db=float(params.get("power_knee_db", TJ4D_POWER_KNEE_DB)),
        power_max_db=float(params.get("power_max_db", TJ4D_POWER_MAX_DB)),
    ).astype(np.float32)
    g_ch = _map_depth_log_nearness(
        z_cam,
        depth_min_ref=float(params.get("depth_min_ref", TJ4D_DEPTH_MIN)),
        depth_max_ref=float(params.get("depth_max_ref", TJ4D_DEPTH_MAX)),
    ).astype(np.float32)
    vr_ch = _map_doppler_symmetric(
        vr,
        v_knee=float(params.get("vr_knee", TJ4D_VR_KNEE)),
        v_max=float(params.get("vr_max", TJ4D_VR_MAX)),
    ).astype(np.float32)

    if use_ego:
        vabs_ch = _map_doppler_symmetric(
            v_abs,
            v_knee=float(params.get("vr_knee", TJ4D_VR_KNEE)),
            v_max=float(params.get("vr_max", TJ4D_VR_MAX)),
        ).astype(np.float32)
        splat_feats = [p_ch, g_ch, vabs_ch, dyn_prob, z_zero_flag, vr_ch]
    else:
        splat_feats = [p_ch, g_ch, vr_ch, z_zero_flag]

    n_sf = len(splat_feats)
    accum_f = np.zeros((n_sf, n_pix), dtype=np.float32)
    accum_a = np.zeros(n_pix, dtype=np.float32)

    tiers = [
        (z_cam >= 65.0, r_far),
        ((z_cam >= 25.0) & (z_cam < 65.0), r_mid),
        (z_cam < 25.0, r_near),
    ]
    for mask, rad in tiers:
        if not np.any(mask):
            continue
        tu = u_pix[mask]
        tv = v_pix[mask]
        t_rec = pt_recency[mask]
        t_feats = [sf[mask] for sf in splat_feats]

        den = np.zeros(n_pix, dtype=np.float32)
        nums = [np.zeros(n_pix, dtype=np.float32) for _ in range(n_sf)]

        if rad <= 0:
            ok = (tu >= 0) & (tu < target_w) & (tv >= 0) & (tv < target_h)
            if np.any(ok):
                fidx = tv[ok] * target_w + tu[ok]
                w_ok = t_rec[ok]
                den += np.bincount(fidx, weights=w_ok, minlength=n_pix)
                for c_i in range(n_sf):
                    nums[c_i] += np.bincount(fidx, weights=t_feats[c_i][ok] * w_ok, minlength=n_pix)
        else:
            denom = float(rad + 0.5) ** 2
            for dy in range(-rad, rad + 1):
                vv = tv + dy
                v_ok = (vv >= 0) & (vv < target_h)
                if not np.any(v_ok):
                    continue
                for dx in range(-rad, rad + 1):
                    dist2 = float(dx * dx + dy * dy) / denom
                    if dist2 > 1.0:
                        continue
                    w = float(np.exp(-1.5 * dist2))
                    uu = tu + dx
                    ok = v_ok & (uu >= 0) & (uu < target_w)
                    if not np.any(ok):
                        continue
                    fidx = vv[ok] * target_w + uu[ok]
                    w_ok = t_rec[ok] * w
                    den += np.bincount(fidx, weights=w_ok, minlength=n_pix)
                    for c_i in range(n_sf):
                        nums[c_i] += np.bincount(fidx, weights=t_feats[c_i][ok] * w_ok, minlength=n_pix)

        has_t = den > 1e-6
        if not np.any(has_t):
            continue

        tier_a = np.clip(den, 0.0, 1.0)
        bg_w = accum_a * (1.0 - tier_a)
        a_out = tier_a + bg_w
        nz = a_out > 1e-6

        inv_den_t = np.zeros_like(den)
        inv_den_t[has_t] = 1.0 / den[has_t]
        inv_a_out = np.zeros_like(a_out)
        inv_a_out[nz] = 1.0 / a_out[nz]

        for c_i in range(n_sf):
            tier_fc = nums[c_i] * inv_den_t
            accum_f[c_i] = (tier_fc * tier_a + accum_f[c_i] * bg_w) * inv_a_out
        accum_a = a_out

    if use_ego:
        out[0] = accum_f[0].reshape(target_h, target_w)   # Power
        out[1] = accum_f[1].reshape(target_h, target_w)   # Log-Nearness
        out[2] = accum_f[2].reshape(target_h, target_w)   # V_abs (ego-compensated)
        out[3] = accum_f[3].reshape(target_h, target_w)   # Dynamic_Prob
        out[4] = accum_a.reshape(target_h, target_w)      # Splat_Confidence
        out[5] = density_flat.reshape(target_h, target_w) # Point_Density
        out[6] = accum_f[4].reshape(target_h, target_w)   # Z_zero_flag
        out[7] = accum_f[5].reshape(target_h, target_w)   # V_r (raw relative velocity)
    else:
        out[0] = accum_f[0].reshape(target_h, target_w)   # Power
        out[1] = accum_f[1].reshape(target_h, target_w)   # Log-Nearness
        out[2] = accum_f[2].reshape(target_h, target_w)   # V_r
        out[3] = accum_a.reshape(target_h, target_w)      # Splat_Confidence
        out[4] = density_flat.reshape(target_h, target_w) # Point_Density
        out[5] = accum_f[3].reshape(target_h, target_w)   # Z_zero_flag
    return out


def radar_to_condition_tensor(
    points: np.ndarray,
    calib: Dict[str, np.ndarray],
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
    dt_norm: Optional[np.ndarray] = None,
) -> torch.Tensor:
    params = dict(DEFAULT_PROJ_PARAMS)
    if proj_params:
        params.update(proj_params)
    mode = str(params.get("splatting_mode", "normalized_ego_float"))

    if mode == "legacy":
        cond_uint8 = project_radar_to_2d(
            points,
            calib=calib,
            target_res=target_res,
            proj_params=params,
        )
        return torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0

    cond_float = project_radar_to_multichannel(
        points,
        calib=calib,
        target_res=target_res,
        proj_params=params,
        dt_norm=dt_norm,
    )
    return torch.from_numpy(cond_float).float()


def extract_global_3d_radar_features(
    points: np.ndarray,
    max_points: int = 2048,
    proj_params: Optional[Dict[str, Any]] = None,
    dt_norm: Optional[np.ndarray] = None,
    v_ego: Optional[np.ndarray] = None,
    v_abs: Optional[np.ndarray] = None,
    random_subsample: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Phase 3 (M1): Extracts wide-FOV (full 113-deg) 3D 4D-Radar point features + 16-d scene physics
    statistics for `Global3DRadarEncoder` (100% RPC-Only, No LiDAR).

    Returns:
      - radar_points: (max_points, 9) float32
        [x_norm, y_norm, z_norm, log_range, power_norm, v_abs_signed, dyn_prob, sin_az, dt_norm]
      - radar_mask:   (max_points,) float32 (1.0=valid, 0.0=padding)
      - radar_stats:  (16,) float32 scene-level wide-FOV statistics
    """
    params = dict(DEFAULT_PROJ_PARAMS)
    if proj_params:
        params.update(proj_params)

    pts_out = np.zeros((max_points, 9), dtype=np.float32)
    mask_out = np.zeros((max_points,), dtype=np.float32)
    stats_out = np.zeros((16,), dtype=np.float32)

    n = int(points.shape[0]) if points.ndim == 2 else 0
    if n == 0:
        return (
            torch.from_numpy(pts_out),
            torch.from_numpy(mask_out),
            torch.from_numpy(stats_out),
        )

    if v_ego is None or v_abs is None:
        v_ego, v_abs, _ = estimate_radar_ego_velocity(points)

    sigma_v = float(params.get("dynamic_sigma_v", 0.5))
    dyn_prob = (1.0 - np.exp(-(v_abs ** 2) / max(2.0 * sigma_v * sigma_v, 1e-6))).astype(np.float32)

    x = points[:, 0].astype(np.float32)
    y = points[:, 1].astype(np.float32)
    z = points[:, 2].astype(np.float32)
    rng = np.sqrt(x * x + y * y + z * z)
    pwr = points[:, 5].astype(np.float32)
    z_zero = ((np.abs(z) < 1e-6) & (np.abs(points[:, 7]) < 1e-6)).astype(np.float32)

    pwr_n = _map_power_physical(
        pwr,
        power_knee_db=float(params.get("power_knee_db", TJ4D_POWER_KNEE_DB)),
        power_max_db=float(params.get("power_max_db", TJ4D_POWER_MAX_DB)),
    ).astype(np.float32)
    vabs_signed = (
        _map_doppler_symmetric(
            v_abs,
            v_knee=float(params.get("vr_knee", TJ4D_VR_KNEE)),
            v_max=float(params.get("vr_max", TJ4D_VR_MAX)),
        ).astype(np.float32)
        - 0.5
    ) * 2.0
    log_r = np.clip(np.log1p(np.maximum(rng, 0.0)) / np.log1p(TJ4D_DEPTH_MAX), 0.0, 1.0).astype(np.float32)

    xy_norm = np.maximum(np.hypot(x, y), 1e-6)
    sin_az = np.clip(y / xy_norm, -1.0, 1.0).astype(np.float32)
    az_deg = np.rad2deg(np.arctan2(y, np.maximum(x, 1e-6)))

    # Scene-level 113-deg physics stats (computed over ALL points before subsampling)
    v_ego_f = np.asarray(v_ego, dtype=np.float32)
    ego_speed = float(np.linalg.norm(v_ego_f))
    in_cam_fov = (x > 0.1) & (np.abs(az_deg) <= 30.0)
    left_wing = (x > 0.1) & (az_deg > 30.0)
    right_wing = (x > 0.1) & (az_deg < -30.0)

    stats_out[0:3] = np.clip(v_ego_f / 20.0, -1.0, 1.0)
    stats_out[3] = float(np.clip(ego_speed / 20.0, 0.0, 1.0))
    stats_out[4] = float(np.clip(np.log1p(n) / np.log1p(8000.0), 0.0, 1.0))
    stats_out[5] = float(np.mean(in_cam_fov))
    stats_out[6] = float(np.mean(dyn_prob > 0.5))
    stats_out[7] = float(np.mean(z_zero))
    stats_out[8] = float(np.mean(pwr_n))
    stats_out[9] = float(np.percentile(pwr_n, 90))
    stats_out[10] = float(np.median(log_r))
    stats_out[11] = float(np.percentile(log_r, 90))
    stats_out[12] = float(np.mean(left_wing))
    stats_out[13] = float(np.mean(in_cam_fov))
    stats_out[14] = float(np.mean(right_wing))
    stats_out[15] = float(np.mean(rng < 25.0))

    if dt_norm is None:
        dt_arr = np.zeros((n,), dtype=np.float32)
    else:
        dt_arr = np.asarray(dt_norm, dtype=np.float32)

    feats = np.stack(
        [
            np.clip(x / 100.0, 0.0, 1.0),
            np.clip(y / 50.0, -1.0, 1.0),
            np.clip(z / 10.0, -1.0, 1.0),
            log_r,
            pwr_n,
            vabs_signed,
            dyn_prob,
            sin_az,
            np.clip(dt_arr, 0.0, 1.0),
        ],
        axis=1,
    ).astype(np.float32)

    if n > max_points:
        if random_subsample:
            sel = np.random.choice(n, size=max_points, replace=False)
        else:
            # Deterministic priority + coverage: keep top 50% dynamic/high-SNR/current + strided 50% rest
            n_top = max_points // 2
            n_rest = max_points - n_top
            score = 2.0 * dyn_prob + pwr_n - 0.3 * log_r - 0.5 * dt_arr
            order = np.argsort(-score)
            top_idx = order[:n_top]
            rem_idx = order[n_top:]
            stride_pos = np.linspace(0, len(rem_idx) - 1, n_rest, dtype=np.int64)
            sel = np.concatenate([top_idx, rem_idx[stride_pos]], axis=0)
        feats = feats[sel]
        n_use = max_points
    else:
        n_use = n

    pts_out[:n_use] = feats
    mask_out[:n_use] = 1.0
    return (
        torch.from_numpy(pts_out),
        torch.from_numpy(mask_out),
        torch.from_numpy(stats_out),
    )


def load_sample_conditions(
    samples_dir: str = os.path.join("dataset", "samples"),
    target_res: int = 512,
    proj_params: Optional[Dict[str, Any]] = None,
    max_samples: int = 8,
    return_3d: bool = False,
    max_3d_points: int = 2048,
    multiframe_k: int = 0,
    data_dir: str = "dataset",
):
    if not os.path.isdir(samples_dir):
        if return_3d:
            return [], torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)
        return [], torch.empty(0)

    velodyne_dir = None
    if multiframe_k > 0:
        try:
            velodyne_dir = resolve_tj4d_paths(data_dir)["velodyne_dir"]
        except Exception:
            velodyne_dir = None

    bin_files = sorted([f for f in os.listdir(samples_dir) if f.endswith(".bin")])[:max_samples]
    frame_ids: List[str] = []
    cond_tensors: List[torch.Tensor] = []
    pts3d_list: List[torch.Tensor] = []
    mask3d_list: List[torch.Tensor] = []
    stats3d_list: List[torch.Tensor] = []

    for fname in bin_files:
        fid = os.path.splitext(fname)[0]
        bin_path = os.path.join(samples_dir, fname)
        calib_path = os.path.join(samples_dir, f"{fid}.txt")
        if multiframe_k > 0 and velodyne_dir and os.path.isfile(os.path.join(velodyne_dir, f"{fid}.bin")):
            pts, dt_norm = accumulate_multiframe_radar(fid, velodyne_dir, num_past_frames=multiframe_k)
        else:
            pts = load_radar_point_cloud(bin_path)
            dt_norm = None
        calib = load_kitti_calib(calib_path) if os.path.isfile(calib_path) else get_default_calib_for_frame(fid)
        cond_t = radar_to_condition_tensor(
            pts, calib=calib, target_res=target_res, proj_params=proj_params, dt_norm=dt_norm
        )
        frame_ids.append(fid)
        cond_tensors.append(cond_t)
        if return_3d:
            p3, m3, s3 = extract_global_3d_radar_features(
                pts, max_points=max_3d_points, proj_params=proj_params, dt_norm=dt_norm, random_subsample=False
            )
            pts3d_list.append(p3)
            mask3d_list.append(m3)
            stats3d_list.append(s3)

    if not cond_tensors:
        if return_3d:
            return [], torch.empty(0), torch.empty(0), torch.empty(0), torch.empty(0)
        return [], torch.empty(0)
    if return_3d:
        return (
            frame_ids,
            torch.stack(cond_tensors, dim=0),
            torch.stack(pts3d_list, dim=0),
            torch.stack(mask3d_list, dim=0),
            torch.stack(stats3d_list, dim=0),
        )
    return frame_ids, torch.stack(cond_tensors, dim=0)


def build_tj4d_splits(
    data_dir: str = "dataset",
    holdout_sequences: Optional[Sequence[str]] = None,
    splits_output_dir: Optional[str] = None,
    include_unlabeled_train_frames: bool = False,
) -> Tuple[List[str], List[str], List[str]]:
    paths = resolve_tj4d_paths(data_dir)
    excluded_seqs = set(load_holdout_sequences(data_dir, holdout_sequences))

    def _read_ids(txt_name: str) -> List[str]:
        p = os.path.join(paths["imagesets_dir"], txt_name)
        with open(p, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    raw_train = _read_ids("train.txt")
    raw_val = _read_ids("val.txt")

    velo_set = {os.path.splitext(f)[0] for f in os.listdir(paths["velodyne_dir"]) if f.endswith(".bin")}
    calib_set = {os.path.splitext(f)[0] for f in os.listdir(paths["calib_dir"]) if f.endswith(".txt")}
    img_set = {os.path.splitext(f)[0] for f in os.listdir(paths["image_dir"]) if f.endswith(".png")}
    paired_set = velo_set & calib_set & img_set

    if include_unlabeled_train_frames:
        known = set(raw_train) | set(raw_val)
        extra_train = sorted(fid for fid in paired_set if fid not in known)
        raw_train = sorted(raw_train + extra_train)

    def _filter_valid(ids: List[str]) -> List[str]:
        return [fid for fid in ids if fid[:2] not in excluded_seqs and fid in paired_set]

    train_ids = _filter_valid(raw_train)
    val_ids = _filter_valid(raw_val)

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
    PyTorch Dataset for paired TJ4DRadSet 4D Radar Point Clouds (RPC) and Monocular Camera Images (CAM).
    Supports:
      - Phase 1 S1: Normalized Porter-Duff float splatting (6ch)
      - Phase 1 S3: 4:3 native aspect ratio (512x384 / 640x480)
      - Phase 2 S2: 4D Radar-only RANSAC Ego-Motion V_abs & Dynamic_Prob (8ch)
      - Phase 2 S6: Synchronized 4:3 Random Resized Crop (exact P2 adjustment) & Radar physical perturbation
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
        use_augmentation: bool = False,
        aug_params: Optional[Dict[str, Any]] = None,
        return_3d_features: bool = False,
        max_3d_points: int = 2048,
        multiframe_k: int = 0,
        **kwargs,
    ):
        super().__init__()
        self.data_dir = data_dir
        self.target_res = int(target_res)
        self.split = split
        self.cache_dir = cache_dir
        self.return_3d_features = bool(return_3d_features)
        self.max_3d_points = int(max_3d_points)
        self.multiframe_k = int(multiframe_k)
        self.proj_params = dict(DEFAULT_PROJ_PARAMS)
        self.proj_params["target_res"] = self.target_res
        if proj_params:
            self.proj_params.update(proj_params)

        self.target_h, self.target_w = resolve_target_hw(self.target_res, self.proj_params)
        self.splatting_mode = str(self.proj_params.get("splatting_mode", "normalized_ego_float"))
        self.expected_channels = resolve_conditioning_channels(self.splatting_mode)

        # Synchronized augmentation is strictly limited to the training split
        self.use_augmentation = bool(use_augmentation and split == "train")
        ap = dict(aug_params or {})
        self.aug_crop_prob = float(ap.get("crop_prob", 0.65))
        self.aug_crop_scale_min = float(ap.get("crop_scale_min", 0.85))
        self.aug_radar_drop_max = float(ap.get("radar_point_drop_max", 0.15))
        self.aug_power_jitter_db = float(ap.get("radar_power_jitter_db", 1.0))
        self.aug_vr_jitter = float(ap.get("radar_vr_jitter", 0.2))

        self.paths = resolve_tj4d_paths(data_dir)
        self.holdout_sequences = load_holdout_sequences(data_dir, holdout_sequences)

        if frame_ids is not None:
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
            step = max(len(self.frame_ids) // max_samples, 1)
            self.frame_ids = self.frame_ids[::step][:max_samples]

        if len(self.frame_ids) == 0:
            raise RuntimeError(f"No paired TJ4DRadSet frames found for split='{split}' in '{data_dir}'.")

        self._calib_cache: Dict[str, Dict[str, np.ndarray]] = {}

        self.rgb_transforms = transforms.Compose(
            [
                transforms.Resize(
                    (self.target_h, self.target_w),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

        n_seqs = len({fid[:2] for fid in self.frame_ids})
        print(
            f"[TJ4DRadSet:{split}] {len(self.frame_ids)} frames across {n_seqs} seqs | "
            f"res={self.target_w}x{self.target_h} | mode={self.splatting_mode} ({self.expected_channels}ch) | "
            f"aug={self.use_augmentation} (excluded holdout: {self.holdout_sequences})."
        )

    def _get_calib(self, frame_id: str) -> Dict[str, np.ndarray]:
        seq = frame_id[:2]
        if seq not in self._calib_cache:
            calib_path = os.path.join(self.paths["calib_dir"], f"{frame_id}.txt")
            self._calib_cache[seq] = load_kitti_calib(calib_path)
        return self._calib_cache[seq]

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _apply_synchronized_augmentation(
        self,
        img: Image.Image,
        pts: np.ndarray,
        calib: Dict[str, np.ndarray],
        dt_norm: Optional[np.ndarray] = None,
    ) -> Tuple[Image.Image, np.ndarray, Dict[str, np.ndarray], Optional[np.ndarray]]:
        """
        Phase 2 (S6): Physics-consistent synchronized RPC-CAM augmentation:
          1. Aspect-preserving 4:3 Random Resized Crop (`scale in [0.85, 1.0]`) with EXACT
             camera intrinsic matrix `P2` adjustment so projected RPC aligns pixel-for-pixel with cropped CAM.
          2. Radar physical perturbation: random point dropout (`0~15%`), Power jitter (`±1 dB`),
             and Doppler `V_r` jitter (`±0.2 m/s`).
        """
        aug_calib = {k: v.copy() for k, v in calib.items()}
        aug_pts = pts.copy()
        aug_dt = dt_norm.copy() if dt_norm is not None else None

        # 1. Synchronized 4:3 Random Resized Crop
        if self.aug_crop_prob > 0.0 and np.random.random() < self.aug_crop_prob:
            raw_w, raw_h = img.size  # 1280, 960
            scale = float(np.random.uniform(self.aug_crop_scale_min, 1.0))
            crop_w = max(64, int(round(raw_w * scale)))
            crop_h = max(48, int(round(raw_h * scale)))
            max_x0 = max(0, raw_w - crop_w)
            max_y0 = max(0, raw_h - crop_h)
            x0 = int(np.random.randint(0, max_x0 + 1)) if max_x0 > 0 else 0
            y0 = int(np.random.randint(0, max_y0 + 1)) if max_y0 > 0 else 0

            img = img.crop((x0, y0, x0 + crop_w, y0 + crop_h))

            # Exact pinhole intrinsic transform mapping cropped pixels back into [0, raw_w] x [0, raw_h]
            sx = float(raw_w) / float(crop_w)
            sy = float(raw_h) / float(crop_h)
            P2 = aug_calib["P2"].copy()
            P2[0, 0] *= sx
            P2[0, 2] = (P2[0, 2] - float(x0)) * sx
            P2[0, 3] = (P2[0, 3] - float(x0) * P2[2, 3]) * sx
            P2[1, 1] *= sy
            P2[1, 2] = (P2[1, 2] - float(y0)) * sy
            P2[1, 3] = (P2[1, 3] - float(y0) * P2[2, 3]) * sy
            aug_calib["P2"] = P2

        # 2. Radar Physical Perturbations (point dropout + power/Doppler sensor jitter)
        if aug_pts.shape[0] > 32:
            if self.aug_radar_drop_max > 0.0:
                drop_p = float(np.random.uniform(0.0, self.aug_radar_drop_max))
                if drop_p > 0.0:
                    keep = np.random.random(aug_pts.shape[0]) >= drop_p
                    if np.sum(keep) >= 16:
                        aug_pts = aug_pts[keep]
                        if aug_dt is not None:
                            aug_dt = aug_dt[keep]
            if self.aug_power_jitter_db > 0.0:
                aug_pts[:, 5] = np.clip(
                    aug_pts[:, 5] + np.random.uniform(-self.aug_power_jitter_db, self.aug_power_jitter_db, size=aug_pts.shape[0]).astype(np.float32),
                    0.0,
                    TJ4D_POWER_MAX_DB,
                )
            if self.aug_vr_jitter > 0.0:
                aug_pts[:, 3] = aug_pts[:, 3] + np.random.uniform(
                    -self.aug_vr_jitter, self.aug_vr_jitter, size=aug_pts.shape[0]
                ).astype(np.float32)

        return img, aug_pts, aug_calib, aug_dt

    def _load_frame_points(self, fid: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.multiframe_k > 0:
            return accumulate_multiframe_radar(fid, self.paths["velodyne_dir"], num_past_frames=self.multiframe_k)
        return load_radar_point_cloud(os.path.join(self.paths["velodyne_dir"], f"{fid}.bin")), None

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        fid = self.frame_ids[idx]
        img_path = os.path.join(self.paths["image_dir"], f"{fid}.png")

        if self.use_augmentation:
            pts, dt_norm = self._load_frame_points(fid)
            calib = self._get_calib(fid)
            with Image.open(img_path) as img_raw:
                img_rgb = img_raw.convert("RGB")
                img_aug, pts_aug, calib_aug, dt_aug = self._apply_synchronized_augmentation(
                    img_rgb, pts, calib, dt_norm=dt_norm
                )
                rgb_tensor = self.rgb_transforms(img_aug)
            radar_condition = radar_to_condition_tensor(
                pts_aug,
                calib=calib_aug,
                target_res=self.target_res,
                proj_params=self.proj_params,
                dt_norm=dt_aug,
            )
            sample: Dict[str, Any] = {
                "pixel_values": rgb_tensor,
                "radar_condition": radar_condition,
                "frame_id": fid,
            }
            if self.return_3d_features:
                p3, m3, s3 = extract_global_3d_radar_features(
                    pts_aug,
                    max_points=self.max_3d_points,
                    proj_params=self.proj_params,
                    dt_norm=dt_aug,
                    random_subsample=True,
                )
                sample["radar_points"] = p3
                sample["radar_mask"] = m3
                sample["radar_stats"] = s3
            return sample

        # Standard deterministic loading (Val or un-augmented Train)
        with Image.open(img_path) as img:
            rgb_tensor = self.rgb_transforms(img.convert("RGB"))

        radar_condition: Optional[torch.Tensor] = None
        if self.cache_dir and self.multiframe_k == 0:
            if self.splatting_mode == "legacy":
                cached_png = os.path.join(self.cache_dir, f"{fid}.png")
                if os.path.isfile(cached_png):
                    with Image.open(cached_png) as cond_img:
                        cond_img = cond_img.convert("RGB")
                        if cond_img.size != (self.target_w, self.target_h):
                            cond_img = cond_img.resize((self.target_w, self.target_h), Image.NEAREST)
                        cond_uint8 = np.array(cond_img, dtype=np.uint8)
                    radar_condition = torch.from_numpy(cond_uint8).permute(2, 0, 1).float() / 255.0
            else:
                cached_npz = os.path.join(self.cache_dir, f"{fid}.npz")
                if os.path.isfile(cached_npz):
                    arr = np.load(cached_npz)["cond"]
                    if arr.shape == (self.expected_channels, self.target_h, self.target_w):
                        radar_condition = torch.from_numpy(arr.astype(np.float32))
        elif self.cache_dir and self.multiframe_k > 0:
            cached_npz = os.path.join(self.cache_dir, f"{fid}.npz")
            if os.path.isfile(cached_npz):
                z = np.load(cached_npz)
                if int(z.get("multiframe_k", 0)) == self.multiframe_k:
                    arr = z["cond"]
                    if arr.shape == (self.expected_channels, self.target_h, self.target_w):
                        radar_condition = torch.from_numpy(arr.astype(np.float32))

        pts_loaded: Optional[np.ndarray] = None
        dt_loaded: Optional[np.ndarray] = None
        if radar_condition is None:
            pts_loaded, dt_loaded = self._load_frame_points(fid)
            calib = self._get_calib(fid)
            radar_condition = radar_to_condition_tensor(
                pts_loaded,
                calib=calib,
                target_res=self.target_res,
                proj_params=self.proj_params,
                dt_norm=dt_loaded,
            )

        sample = {
            "pixel_values": rgb_tensor,
            "radar_condition": radar_condition,
            "frame_id": fid,
        }
        if self.return_3d_features:
            if pts_loaded is None:
                pts_loaded, dt_loaded = self._load_frame_points(fid)
            p3, m3, s3 = extract_global_3d_radar_features(
                pts_loaded,
                max_points=self.max_3d_points,
                proj_params=self.proj_params,
                dt_norm=dt_loaded,
                random_subsample=(self.split == "train"),
            )
            sample["radar_points"] = p3
            sample["radar_mask"] = m3
            sample["radar_stats"] = s3
        return sample
