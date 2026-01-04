
"""
deformationForWave2D.py

Method A integration (subclass + override) with Method B physics:
- Estimate wave propagation direction from local "steepness increase" vector ∇s in (x,y),
  where s = ||∇f|| and z ≈ f(x,y) locally.
- Uses a RECTANGULAR window neighbor selection: |x-xi|<=dx_win and |y-yi|<=dy_win
- Uses a fixed speed C (config.speed) and keeps z fixed (horizontal advection only).
- Designed to minimize external changes by keeping the same forward_dynamic signature/returns
  as the original Deformation.

Integration minimal change:
  from deformationForWave2D import WaveDeformation2D as Deformation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn

from scene.deformation import Deformation
from scene.deformation import deform_network as _base_deform_network
from scene.deformation import initialize_weights


@dataclass
class Wave2DConfig:
    # 短形窓
    dx_win: float = 0.10   # 短形区画の幅
    dy_win: float = 0.10   # 短形区画の幅
    min_pts: int = 32      # 短形区画内の最小点数

    # 短形窓の重み付け
    sigma_x: Optional[float] = None
    sigma_y: Optional[float] = None

    # 速度ベクトル
    speed: float = 0.05    # 速度定数
    dt: float = 1.0        # タイムステップ

    # 閾値
    eps: float = 1e-8
    ridge: float = 1e-6 

    # --- Compute settings ---
    chunk_size: int = 256  # process queries in chunks to control memory

    # --- Masking (to minimize external impact, default is ones) ---
    mask_mode: str = "ones"   # "ones" | "empty_voxel"
    freeze_other_attrs: bool = True


class WaveDeformation2D(Deformation):
    """
    Override forward_dynamic to update xy positions using ∇s computed from local quadratic surface fits.
    z is fixed (no vertical displacement).
    """

    def __init__(self, *args, wave_cfg: Optional[Wave2DConfig] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.wave_cfg = wave_cfg if wave_cfg is not None else Wave2DConfig()

        # Put scalar config into buffers so device moves are painless
        self.register_buffer("_dx_win", torch.tensor(float(self.wave_cfg.dx_win)))
        self.register_buffer("_dy_win", torch.tensor(float(self.wave_cfg.dy_win)))
        self.register_buffer("_speed", torch.tensor(float(self.wave_cfg.speed)))
        self.register_buffer("_dt", torch.tensor(float(self.wave_cfg.dt)))

    def forward_dynamic(
        self,
        rays_pts_emb: torch.Tensor,
        scales_emb: torch.Tensor,
        rotations_emb: torch.Tensor,
        opacity_emb: torch.Tensor,
        shs_emb: torch.Tensor,
        time_feature: Optional[torch.Tensor],
        time_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Keep identical signature / return format with the base Deformation.
        We update only pts (means3D). Other attributes are optionally frozen.
        """
        x0 = rays_pts_emb[:, :3]  # [N,3]

        mask = self._make_mask(x0, opacity_emb)

        disp = self._wave_displacement_xy(x0)  # [N,3], z=0

        pts = x0 + mask * disp

        if self.wave_cfg.freeze_other_attrs:
            scales = scales_emb[:, :3]
            rotations = rotations_emb[:, :4]
            opacity = opacity_emb[:, :1]
            shs = shs_emb
        else:
            # Fall back to base for other attributes; override only pts
            _, scales, rotations, opacity, shs = super().forward_dynamic(
                rays_pts_emb, scales_emb, rotations_emb, opacity_emb, shs_emb, time_feature, time_emb
            )

        return pts, scales, rotations, opacity, shs

    def _make_mask(self, xyz: torch.Tensor, opacity_emb: torch.Tensor) -> torch.Tensor:
        """
        Returns [N,1] mask. Defaults to ones. 'empty_voxel' uses base implementation if present.
        """
        mode = (self.wave_cfg.mask_mode or "ones").lower()
        if mode == "ones":
            return torch.ones_like(opacity_emb[:, 0:1])
        if mode == "empty_voxel":
            if not hasattr(self, "empty_voxel"):
                raise AttributeError("mask_mode='empty_voxel' but self.empty_voxel does not exist.")
            return self.empty_voxel(xyz)
        raise ValueError(f"Unknown mask_mode: {self.wave_cfg.mask_mode}")

    @torch.no_grad()
    def _wave_displacement_xy(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Compute ∇s at each point i using a local quadratic fit z≈f(x,y) on neighbors in a fixed rectangle.
        Then advect horizontally along normalized ∇s with constant speed.

        Returns disp [N,3], with disp[:,2]=0.
        """
        cfg = self.wave_cfg
        device = xyz.device
        dtype = xyz.dtype

        N = xyz.shape[0]
        x_all = xyz[:, 0]
        y_all = xyz[:, 1]
        z_all = xyz[:, 2]

        dx_win = self._dx_win.to(device=device, dtype=dtype)
        dy_win = self._dy_win.to(device=device, dtype=dtype)

        # Weight sigmas
        sx_val = cfg.sigma_x if cfg.sigma_x is not None else float(cfg.dx_win) / 2.0
        sy_val = cfg.sigma_y if cfg.sigma_y is not None else float(cfg.dy_win) / 2.0
        sx = torch.tensor(sx_val, device=device, dtype=dtype).clamp(min=cfg.eps)
        sy = torch.tensor(sy_val, device=device, dtype=dtype).clamp(min=cfg.eps)

        disp = torch.zeros((N, 3), device=device, dtype=dtype)

        # Precompute for broadcast
        x_all_b = x_all.unsqueeze(0)  # [1,N]
        y_all_b = y_all.unsqueeze(0)  # [1,N]
        z_all_b = z_all.unsqueeze(0)  # [1,N]

        # Process queries in chunks to keep memory bounded
        cs = int(max(1, cfg.chunk_size))
        for start in range(0, N, cs):
            end = min(N, start + cs)
            B = end - start

            xq = x_all[start:end].unsqueeze(1)  # [B,1]
            yq = y_all[start:end].unsqueeze(1)  # [B,1]

            # Local coordinates (u,v) for all points j around each query i
            u = x_all_b - xq  # [B,N]
            v = y_all_b - yq  # [B,N]

            # Rectangular neighbor mask
            m = (u.abs() <= dx_win) & (v.abs() <= dy_win)  # [B,N]
            nbh_cnt = m.sum(dim=1)  # [B]

            # If not enough neighbors, skip
            valid = nbh_cnt >= cfg.min_pts
            if valid.sum().item() == 0:
                continue

            # Gaussian weights inside window; 0 outside
            w = torch.exp(-(u * u) / (2.0 * sx * sx) - (v * v) / (2.0 * sy * sy))
            w = w * m.to(dtype)  # [B,N]

            # Build design matrix Phi = [1, u, v, u^2, u*v, v^2]
            sw = torch.sqrt(w + cfg.eps).unsqueeze(-1)  # [B,N,1]

            ones = torch.ones_like(u)
            Phi = torch.stack([ones, u, v, u * u, u * v, v * v], dim=-1)  # [B,N,6]
            Aw = Phi * sw  # [B,N,6]

            Zw = z_all_b.expand(B, N).unsqueeze(-1) * sw  # [B,N,1]

            # Normal equations: (Aw^T Aw) p = Aw^T Zw
            AtA = Aw.transpose(1, 2) @ Aw  # [B,6,6]
            AtZ = Aw.transpose(1, 2) @ Zw  # [B,6,1]

            # Ridge for stability
            I = torch.eye(6, device=device, dtype=dtype).unsqueeze(0)
            AtA = AtA + (cfg.ridge * I)

            # Solve for coefficients at query points
            p = torch.linalg.solve(AtA, AtZ).squeeze(-1)  # [B,6]
            # p = [a, b, c, d, e, f] in centered coordinates at query point

            b = p[:, 1]
            c = p[:, 2]
            d = p[:, 3]
            e = p[:, 4]
            f = p[:, 5]

            # grad f
            grad = torch.stack([b, c], dim=-1)  # [B,2]
            gnorm = torch.linalg.norm(grad, dim=-1, keepdim=True)  # [B,1]

            # Hessian H = [[2d, e],[e, 2f]]
            H00 = 2.0 * d
            H01 = e
            H11 = 2.0 * f

            # H @ grad
            Hg0 = H00 * grad[:, 0] + H01 * grad[:, 1]
            Hg1 = H01 * grad[:, 0] + H11 * grad[:, 1]
            Hg = torch.stack([Hg0, Hg1], dim=-1)  # [B,2]

            # ∇s = (H grad) / (||grad|| + eps)
            grad_s = Hg / (gnorm + cfg.eps)

            # Direction = normalize(grad_s)
            dnorm = torch.linalg.norm(grad_s, dim=-1, keepdim=True)  # [B,1]
            dir_xy = grad_s / (dnorm + cfg.eps)

            # Gate: if too flat or unstable, don't move
            stable = valid & (gnorm.squeeze(-1) > 1e-6) & (dnorm.squeeze(-1) > 1e-6)
            dir_xy = dir_xy * stable.unsqueeze(-1).to(dtype)

            step = float(self._speed.item() * self._dt.item())  # fixed C*dt
            dxy = step * dir_xy  # [B,2]

            disp[start:end, 0] = dxy[:, 0]
            disp[start:end, 1] = dxy[:, 1]
            # disp[:,2] stays 0

        return disp
class deform_network(_base_deform_network):
    """
    gaussian_model.py が import している deform_network と同名で提供する。
    内部で使う Deformation を WaveDeformation2D に差し替えた版。
    """
    def __init__(self, args, wave_cfg= None):
        super().__init__(args)

        net_width = args.net_width
        defor_depth = args.defor_depth
        posbase_pe = args.posebase_pe
        grid_pe = args.grid_pe
        timenet_output = args.timenet_output

        # ★ここだけ差し替え：Deformation -> WaveDeformation2D
        self.deformation_net = WaveDeformation2D(
            W=net_width,
            D=defor_depth,
            input_ch=(3) + (3 * (posbase_pe)) * 2,
            grid_pe=grid_pe,
            input_ch_time=timenet_output,
            args=args,
            wave_cfg=wave_cfg,   # 追加：波設定（固定窓、速度Cなど）
        )