import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _zero_init(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        nn.init.zeros_(p)
    return module


class Global3DRadarEncoder(nn.Module):
    """
    Phase 3 (M1): Wide-FOV (113-deg) Global 3D 4D-Radar Encoder for Dual-Path Conditioning.

    Consumes the full 4D Imaging Radar point cloud (including out-of-camera-FOV azimuth wings,
    ego-compensated absolute Doppler V_abs, dynamic probability, and optional multi-frame dt)
    plus a 16-d scene physics summary vector, and produces `num_tokens` (default 24) 768-d
    Cross-Attention residual tokens via:
      1. Masked Point Feature Network (PFN)
      2. Vectorized Differentiable BEV Pillar Scatter (Max + Mean + Log-Density on 32x32 grid)
      3. Compact 3-stage BEV CNN (32x32 -> 4x4 = 16 spatial BEV tokens)
      4. Global + Wide-FOV Sector Summary Token MLP (8 scene/traffic/ego-motion tokens)
      5. 2-Layer Pre-Norm Transformer Self-Attention over all 24 tokens
      6. Zero-Initialized Linear Projection (384 -> 768) so step 0 == exact identity!

    Strict Invariants:
      - 100% RPC-Only (No LiDAR, No text prompts)
      - Base SD 1.5 U-Net remains 100% frozen (0 trainable params)
      - Empty/dropped radar inputs (`radar_mask.sum() == 0`) strictly output exact zeros
        for clean Control-CFG conditioning contrast.
    """

    def __init__(
        self,
        point_dim: int = 9,
        stats_dim: int = 16,
        bev_size: int = 32,
        pfn_dim: int = 64,
        embed_dim: int = 384,
        num_global_tokens: int = 8,
        cross_attn_dim: int = 768,
        num_transformer_layers: int = 2,
        num_heads: int = 6,
    ):
        super().__init__()
        self.point_dim = int(point_dim)
        self.stats_dim = int(stats_dim)
        self.bev_size = int(bev_size)
        self.pfn_dim = int(pfn_dim)
        self.embed_dim = int(embed_dim)
        self.num_bev_tokens = 16  # 4x4 BEV grid after 3 stride-2 conv stages
        self.num_global_tokens = int(num_global_tokens)
        self.num_tokens = self.num_bev_tokens + self.num_global_tokens
        self.cross_attn_dim = int(cross_attn_dim)

        # 1. Pointwise Feature Network (PFN)
        self.pfn = nn.Sequential(
            nn.Linear(self.point_dim, self.pfn_dim),
            nn.LayerNorm(self.pfn_dim),
            nn.SiLU(),
            nn.Linear(self.pfn_dim, self.pfn_dim),
            nn.LayerNorm(self.pfn_dim),
            nn.SiLU(),
        )

        # 2. BEV Pseudo-Image CNN: (2 * pfn_dim + 1, 32, 32) -> (embed_dim, 4, 4)
        bev_in_ch = 2 * self.pfn_dim + 1
        self.bev_cnn = nn.Sequential(
            nn.Conv2d(bev_in_ch, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, 256),
            nn.SiLU(),
            nn.Conv2d(256, self.embed_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(16, self.embed_dim),
            nn.SiLU(),
        )

        # 3. Global + Wide-FOV Sector Summary Tokens
        global_in_dim = 2 * self.pfn_dim + self.stats_dim
        self.global_token_mlp = nn.Sequential(
            nn.Linear(global_in_dim, self.embed_dim),
            nn.LayerNorm(self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.num_global_tokens * self.embed_dim),
        )

        # 4. Cross-Token Global Reasoning Transformer
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_tokens, self.embed_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=num_heads,
            dim_feedforward=self.embed_dim * 3,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_transformer_layers)
        self.final_norm = nn.LayerNorm(self.embed_dim)

        # 5. Zero-Initialized Residual Output Projection (Step 0 == exact 0.0)
        self.out_proj = _zero_init(nn.Linear(self.embed_dim, self.cross_attn_dim))

    def forward(
        self,
        radar_points: torch.Tensor,
        radar_mask: torch.Tensor,
        radar_stats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            radar_points: (B, N, 9) float tensor [x_n, y_n, z_n, log_r, pwr, v_abs, dyn_p, sin_az, dt_n]
            radar_mask:   (B, N) float/bool tensor (1=valid, 0=pad)
            radar_stats:  (B, 16) float tensor of scene-level 113-deg physics statistics
        Returns:
            tokens: (B, num_tokens, 768) residual tokens to add into Cross-Attention embeddings
        """
        target_dtype = self.out_proj.weight.dtype
        device = radar_points.device
        bsz, n_pts, _ = radar_points.shape

        # Compute scatter in fp32 for numerical stability (tiny tensors, <0.5 MB)
        pts = radar_points.to(dtype=torch.float32)
        mask_f = radar_mask.to(dtype=torch.float32)  # (B, N)
        has_any = (mask_f.sum(dim=1) > 0.5).to(dtype=torch.float32)  # (B,)

        if radar_stats is None:
            stats = torch.zeros((bsz, self.stats_dim), device=device, dtype=torch.float32)
        else:
            stats = radar_stats.to(device=device, dtype=torch.float32)

        # 1. Pointwise Feature Network
        pfn_out = self.pfn(pts.to(dtype=target_dtype)).to(dtype=torch.float32)  # (B, N, C)
        pfn_masked = pfn_out * mask_f.unsqueeze(-1)

        # 2. Vectorized BEV Pillar Scatter (x_norm in [0, 1], y_norm in [-1, 1])
        G = self.bev_size
        n_cells = G * G
        ix = torch.clamp((pts[:, :, 0] * float(G - 1)).long(), 0, G - 1)
        iy = torch.clamp(((pts[:, :, 1] * 0.5 + 0.5) * float(G - 1)).long(), 0, G - 1)
        cell_idx = ix * G + iy  # (B, N) in [0, G*G - 1]

        # Count per pillar
        counts = torch.zeros((bsz, n_cells), device=device, dtype=torch.float32)
        counts.scatter_add_(1, cell_idx, mask_f)  # (B, G*G)

        # Sum -> Mean per pillar
        idx_exp = cell_idx.unsqueeze(-1).expand(-1, -1, self.pfn_dim)
        bev_sum = torch.zeros((bsz, n_cells, self.pfn_dim), device=device, dtype=torch.float32)
        bev_sum.scatter_add_(1, idx_exp, pfn_masked)
        bev_mean = bev_sum / counts.unsqueeze(-1).clamp(min=1.0)

        # Max per pillar (replace padded points with -1e4, then mask empty cells to 0)
        pfn_for_max = torch.where(mask_f.unsqueeze(-1) > 0.5, pfn_out, torch.full_like(pfn_out, -1e4))
        bev_max = torch.full((bsz, n_cells, self.pfn_dim), -1e4, device=device, dtype=torch.float32)
        bev_max.scatter_reduce_(1, idx_exp, pfn_for_max, reduce="amax", include_self=True)
        occ_cell = (counts > 0.5).unsqueeze(-1).to(dtype=torch.float32)
        bev_max = torch.where(occ_cell > 0.5, bev_max, torch.zeros_like(bev_max))

        log_dens = (torch.log1p(counts) / math.log1p(16.0)).clamp(0.0, 1.0).unsqueeze(-1)  # (B, G*G, 1)
        bev_feat = torch.cat([bev_max, bev_mean, log_dens], dim=-1)  # (B, G*G, 2C+1)
        bev_img = bev_feat.transpose(1, 2).reshape(bsz, 2 * self.pfn_dim + 1, G, G)

        # 3. BEV CNN -> (B, embed_dim, 4, 4) -> 16 spatial tokens
        bev_map = self.bev_cnn(bev_img.to(dtype=target_dtype))  # (B, embed_dim, 4, 4)
        bev_tokens = bev_map.flatten(2).transpose(1, 2)  # (B, 16, embed_dim)

        # 4. Global Point Pooling + 113-deg Scene Physics Stats -> 8 global tokens
        valid_cnt = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # (B, 1)
        g_mean = pfn_masked.sum(dim=1) / valid_cnt  # (B, C)
        g_max = pfn_for_max.max(dim=1).values  # (B, C)
        g_max = torch.where(has_any.unsqueeze(-1) > 0.5, g_max, torch.zeros_like(g_max))
        g_vec = torch.cat([g_max, g_mean, stats], dim=-1).to(dtype=target_dtype)
        global_tokens = self.global_token_mlp(g_vec).view(bsz, self.num_global_tokens, self.embed_dim)

        # 5. Transformer Fusion + Zero-Init Cross-Attn Projection
        tokens = torch.cat([bev_tokens, global_tokens], dim=1) + self.pos_embed.to(dtype=target_dtype)
        tokens = self.transformer(tokens)
        tokens = self.final_norm(tokens)
        out = self.out_proj(tokens)  # (B, num_tokens, 768)

        # Strict zero output for dropped/empty radar samples (Control-CFG compatibility)
        out = out * has_any.view(bsz, 1, 1).to(dtype=out.dtype)
        return out
