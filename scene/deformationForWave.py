from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import the original implementation
from deformation import Deformation


@dataclass
class WaveConfig:
    # --- Slice selection (fixed-y cross section) ---
    y0: float = 0.0          # y = y0 plane
    dy: float = 0.02         # thickness: |y - y0| < dy

    # --- Surface extraction along x (to approximate z = f(x) on that slice) ---
    nbins_x: int = 800       # number of x-bins for "top surface" selection
    topk_per_bin: int = 1    # use top-k z in each x-bin, averaged; 1 = max

    # --- Local quadratic derivative estimation on the surface curve ---
    window: int = 31         # odd number recommended; neighborhood size
    weight_sigma: float = 0.15  # relative weight width (in units of local window span)
    eps: float = 1e-8

    # --- Steepness -> propagation direction rule ---
    speed: float = 0.05      # displacement scale per "dt=1"
    use_ds_dx: bool = True   # if True: direction = sign(d|dz/dx|/dx); else: sign(dz/dx)*d2z/dx2

    # --- Masking (avoid using MLP mask by default) ---
    mask_mode: str = "ones"  # "ones" | "empty_voxel" | "static_mlp"
    # If mask_mode="empty_voxel", Deformation.args.empty_voxel must be True and empty_voxel() exists.
    # If mask_mode="static_mlp", Deformation.args.static_mlp must be True and static_mlp exists (MLP).

    # --- What to output for non-position attributes ---
    # If True: keep scales/rotations/opacity/shs unchanged (no MLP heads).
    freeze_other_attrs: bool = True


class WaveDeformation(Deformation):
    """
    Subclass of the repo's Deformation that overrides forward_dynamic to:
      - compute pts using a wave-shape rule on a fixed y-slice
      - optionally keep other attributes unchanged (no MLP usage)
    """

    def __init__(self, *args, wave_cfg: Optional[WaveConfig] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.wave_cfg = wave_cfg if wave_cfg is not None else WaveConfig()

        # Store config as buffers/attrs (buffers are device-aware & saved in state_dict)
        self.register_buffer("_wave_y0", torch.tensor(float(self.wave_cfg.y0)))
        self.register_buffer("_wave_dy", torch.tensor(float(self.wave_cfg.dy)))

    # -----------------------------
    # Public override (core hook)
    # -----------------------------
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
        #pts, scales, rotations, opacity, shs
        
        # 1) Mask (default: ones => no MLP used)
        mask = self._make_mask(rays_pts_emb, opacity_emb, time_feature, time_emb)

        # 2) Compute MLP-free displacement along x based on wave shape on fixed y slice
        disp = self._wave_displacement_x_only(rays_pts_emb[:, :3])

        # 3) Apply mask (NOTE: use additive update; this is the typical stable form)
        pts = rays_pts_emb[:, :3] + mask * disp

        # 4) Other attributes: either keep unchanged (MLP-free), or fall back to original logic
        if self.wave_cfg.freeze_other_attrs:
            scales = scales_emb[:, :3]
            rotations = rotations_emb[:, :4]
            opacity = opacity_emb[:, :1]
            shs = shs_emb
        else:
            # If you *do* want to keep the original MLP heads for other attrs,
            # you can call the parent implementation and just override pts.
            pts0, scales, rotations, opacity, shs = super().forward_dynamic(
                rays_pts_emb, scales_emb, rotations_emb, opacity_emb, shs_emb, time_feature, time_emb
            )
            _ = pts0  # unused
        return pts, scales, rotations, opacity, shs

    # -----------------------------
    # Mask helper
    # -----------------------------
    def _make_mask(
        self,
        rays_pts_emb: torch.Tensor,
        opacity_emb: torch.Tensor,
        time_feature: Optional[torch.Tensor],
        time_emb: torch.Tensor,
    ) -> torch.Tensor:
        """
        Produce mask of shape [N,1].
        By default, uses ones (no MLP). You can switch to empty_voxel or static_mlp.
        """
        mode = (self.wave_cfg.mask_mode or "ones").lower()

        if mode == "ones":
            return torch.ones_like(opacity_emb[:, 0:1])

        if mode == "empty_voxel":
            if not hasattr(self, "empty_voxel"):
                raise AttributeError("mask_mode='empty_voxel' but self.empty_voxel does not exist.")
            return self.empty_voxel(rays_pts_emb[:, :3])

        if mode == "static_mlp":
            # WARNING: this uses an MLP, so it is not MLP-free.
            if not hasattr(self, "static_mlp"):
                raise AttributeError("mask_mode='static_mlp' but self.static_mlp does not exist.")
            # Original mask uses hidden features; to preserve API, we call query_time (MLP-heavy) in base.
            # If you truly want MLP-free, do NOT use this mode.
            hidden = self.query_time(rays_pts_emb, None, None, time_feature, time_emb)
            return self.static_mlp(hidden)

        raise ValueError(f"Unknown mask_mode: {self.wave_cfg.mask_mode}")

    # -----------------------------
    # Wave displacement (MLP-free)
    # -----------------------------
    @torch.no_grad()
    def _wave_displacement_x_only(self, xyz: torch.Tensor) -> torch.Tensor:
        """
        Estimate propagation direction from local steepness changes on the y=y0 slice,
        then move points along +/-x by (speed * dt).

        Returns:
          disp: [N,3] with only x component non-zero
        """
        cfg = self.wave_cfg
        device = xyz.device
        dtype = xyz.dtype

        y0 = self._wave_y0.to(device=device, dtype=dtype)
        dy = self._wave_dy.to(device=device, dtype=dtype)

        # select slice: |y-y0| < dy
        sel = (xyz[:, 1] - y0).abs() < dy
        if sel.sum().item() < max(64, cfg.window):
            # Not enough points; no displacement
            return torch.zeros_like(xyz)

        # Work on the slice subset
        xyz_s = xyz[sel]
        x = xyz_s[:, 0]
        z = xyz_s[:, 2]

        # Surface extraction: in x-bins, keep top-z (or top-k mean)
        xs, zs = self._surface_curve_from_points(x, z, nbins=cfg.nbins_x, topk=cfg.topk_per_bin)
        if xs.numel() < cfg.window:
            return torch.zeros_like(xyz)

        # Derivatives on surface curve: dz/dx and optionally d|dz/dx|/dx
        dzdx, d2zdx2 = self._local_quad_derivatives_1d(
            xs, zs, window=cfg.window, weight_sigma=cfg.weight_sigma, eps=cfg.eps
        )

        if cfg.use_ds_dx:
            s = dzdx.abs()
            dsdx, _ = self._local_quad_derivatives_1d(
                xs, s, window=cfg.window, weight_sigma=cfg.weight_sigma, eps=cfg.eps
            )
            direction = torch.sign(dsdx)  # + => toward increasing steepness
        else:
            # 1D analog of sign(f')*f'': direction of increasing |f'|
            direction = torch.sign(dzdx) * d2zdx2
            direction = torch.sign(direction)

        # Map direction back to original slice points by nearest-x on the surface curve
        # (fast enough for a few thousand points)
        # idx_near: [Ns] indices into xs for each slice point
        idx_near = torch.bucketize(x, xs.clamp(min=xs.min(), max=xs.max()))
        idx_near = idx_near.clamp(1, xs.numel() - 1)
        # choose closer of left/right
        xl = xs[idx_near - 1]
        xr = xs[idx_near]
        choose_right = (x - xl).abs() > (x - xr).abs()
        idx = torch.where(choose_right, idx_near, idx_near - 1)
        dir_x = direction[idx]  # [Ns]

        # Scale by dt: if time_emb is per-point, use its magnitude; else assume dt=1
        # This keeps the class usable even if your pipeline passes time differently.
        dt = 1.0
        try:
            if time_emb is not None and torch.is_tensor(time_emb) and time_emb.numel() > 0:
                # use normalized time as a proxy (clamped)
                dt = float(torch.median(time_emb.detach()).clamp(min=0.0, max=1.0).item() + 1e-6)
        except Exception:
            pass

        dx = (cfg.speed * dt) * dir_x  # [Ns]

        disp = torch.zeros_like(xyz)
        disp_sel = torch.zeros((xyz_s.shape[0], 3), device=device, dtype=dtype)
        disp_sel[:, 0] = dx
        disp[sel] = disp_sel
        return disp

    @staticmethod
    def _surface_curve_from_points(
        x: torch.Tensor,
        z: torch.Tensor,
        nbins: int,
        topk: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Given scattered (x,z), build a 1D "surface" curve by x-binning and taking top z per bin.
        Returns (xs, zs) sorted by x.
        """
        # guard
        nbins = int(max(16, nbins))
        topk = int(max(1, topk))

        xmin = x.min()
        xmax = x.max()
        # avoid zero width
        if (xmax - xmin).abs().item() < 1e-12:
            xs = x[:1].clone()
            zs = z[:1].clone()
            return xs, zs

        edges = torch.linspace(xmin, xmax, nbins + 1, device=x.device, dtype=x.dtype)
        # bin id in [0, nbins-1]
        bin_id = torch.bucketize(x, edges) - 1
        bin_id = bin_id.clamp(0, nbins - 1)

        # For each bin, collect top-k z. We'll do it by sorting within bins (ok for few thousand points).
        xs_list, zs_list = [], []
        for b in range(nbins):
            idx = (bin_id == b).nonzero(as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            zb = z[idx]
            xb = x[idx]
            k = min(topk, idx.numel())
            top = torch.topk(zb, k=k, largest=True).indices
            xs_list.append(xb[top].mean())
            zs_list.append(zb[top].mean())

        if len(xs_list) == 0:
            return x[:0], z[:0]

        xs = torch.stack(xs_list, dim=0)
        zs = torch.stack(zs_list, dim=0)
        order = torch.argsort(xs)
        return xs[order], zs[order]

    @staticmethod
    def _local_quad_derivatives_1d(
        x: torch.Tensor,
        y: torch.Tensor,
        window: int,
        weight_sigma: float,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Weighted local quadratic fit:
          y ≈ a + b*(x-x0) + c*(x-x0)^2
        at each x0.
        Returns:
          dy_dx (b), d2y_dx2 (2c)
        Vectorized via unfold (no python loop over points).
        """
        assert x.ndim == 1 and y.ndim == 1
        n = x.numel()
        w = int(window)
        if w < 5:
            w = 5
        if w % 2 == 0:
            w += 1
        half = w // 2
        if n < w:
            # fallback: global linear fit
            # y = a + b x
            A = torch.stack([torch.ones_like(x), x], dim=-1)  # [n,2]
            p = torch.linalg.lstsq(A, y.unsqueeze(-1)).solution.squeeze(-1)  # [2]
            b = p[1].expand_as(x)
            return b, torch.zeros_like(b)

        # pad with reflection to handle borders
        xpad = F.pad(x, (half, half), mode="reflect")
        ypad = F.pad(y, (half, half), mode="reflect")

        Xw = xpad.unfold(0, w, 1)  # [n,w]
        Yw = ypad.unfold(0, w, 1)  # [n,w]
        x0 = x.unsqueeze(-1)       # [n,1]
        u = Xw - x0                # [n,w]

        # weights based on u span
        span = u.abs().amax(dim=-1, keepdim=True).clamp(min=eps)  # [n,1]
        sigma = (weight_sigma * span).clamp(min=eps)
        wgt = torch.exp(-(u * u) / (2.0 * sigma * sigma))         # [n,w]
        W = wgt.sqrt().unsqueeze(-1)                              # [n,w,1]

        # Design matrix [1, u, u^2]
        A = torch.stack([torch.ones_like(u), u, u * u], dim=-1)    # [n,w,3]
        Aw = A * W
        Yw = Yw.unsqueeze(-1)
        Yw = Yw * W

        # Normal equations: (Aw^T Aw) p = Aw^T Yw
        AtA = Aw.transpose(1, 2) @ Aw  # [n,3,3]
        AtY = Aw.transpose(1, 2) @ Yw  # [n,3,1]

        # small ridge for stability
        I = torch.eye(3, device=x.device, dtype=x.dtype).unsqueeze(0)
        AtA = AtA + (1e-6 * I)

        p = torch.linalg.solve(AtA, AtY).squeeze(-1)  # [n,3]
        b = p[:, 1]
        c = p[:, 2]
        return b, 2.0 * c
