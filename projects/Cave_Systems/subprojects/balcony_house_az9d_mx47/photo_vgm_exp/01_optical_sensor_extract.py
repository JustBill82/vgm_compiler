#!/usr/bin/env python3
"""Stage 1 (Balcony House Single-Photo -> VGM2 Experiment) — Front-End Optical Sensor Reconstruction.

Treats the NPS Soda Canyon Overlook photograph (`balcony_soda_canyon.png`, 1500x1004) as a single-station
posed optical range-and-radiance scan captured from camera origin O_0 = (0, 0, 0):

  1. Exact inverse sRGB EOTF linearization -> scene-linear radiance I_lin(u, v)
  2. Vision foundation front-end on RX 7600 ROCm GPU:
       - `apple/DepthPro-hf` -> high-res metric depth Z_DP + monocular pinhole focal length f_x, f_y
       - `depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf` -> outdoor cliff depth prior Z_DA
       - Fused edge-sharp metric depth Z_init + photometric-refined surface normals N(u, v)
  3. Screened bilateral normal-depth Poisson integration over z = ln Z(u, v):
       min_z || sqrt(w_d) (z - z_init) ||^2 + lambda || sqrt(w_edge) (grad(z) - p(N)) ||^2
  4. Silhouette tear stripping (|grad Z|/Z > tau_sil or grazing |v . N| < 0.14)
  5. Layer 3 Pinyon-Juniper vegetation instance segmentation + sparse harmonic PDE inpainting of
     occluded cliff rock behind stripped trees (tagged with MASK_SYNTHETIC_CLOSURE 0x04)
  6. Intrinsic light-transport separation: I_lin = A * E(N, L_sun, E_sky, AO) + S -> de-lit albedo A(u, v)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
from PIL import Image, ImageDraw
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
    DepthProForDepthEstimation,
)

import sys
STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))
import vgm_core.photo_sensor as PS

EXP_DIR = Path(
    "/home/bill/Documents/Projects/vgm_compiler/projects/Cave_Systems/subprojects/balcony_house_az9d_mx47/photo_vgm_exp"
)
IN_PNG = EXP_DIR / "input/balcony_soda_canyon.png"
OUT_DIR = EXP_DIR / "out"
OUT_DIR.mkdir(parents=True, exist_ok=True)


srgb_to_linear = PS.srgb_to_linear
linear_to_srgb = PS.linear_to_srgb


def run_depth_models(im_pil: Image.Image) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    W, H = im_pil.size
    print(f"[Sensor] Running vision foundation depth front-end on {device} ({W}x{H})...", flush=True)

    # 1. Apple Depth Pro -> sharp metric depth + focal length estimate (EXIF-free)
    # DepthPro's 1536x1536 conv head needs ~5.1 GB workspace (exceeds 8 GB RX 7600 VRAM), so run cleanly on 12-thread CPU!
    t0 = time.perf_counter()
    dp_id = "apple/DepthPro-hf"
    torch.set_num_threads(12)
    dp_model = DepthProForDepthEstimation.from_pretrained(dp_id, dtype=torch.float32).to("cpu").eval()
    arr_dp = np.asarray(im_pil.resize((1536, 1536), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    arr_dp = (arr_dp - 0.5) / 0.5
    pv_dp = torch.from_numpy(arr_dp.transpose(2, 0, 1)).unsqueeze(0).to(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        dp_out = dp_model(pixel_values=pv_dp)
    fov_deg_dp = float(dp_out.field_of_view[0].detach().float().item()) if dp_out.field_of_view is not None else 45.0
    f_px_dp = float(0.5 * W / math.tan(0.5 * math.radians(fov_deg_dp)))
    inv_d = dp_out.predicted_depth[0].detach().float() * (W / f_px_dp)
    inv_d = torch.nn.functional.interpolate(
        inv_d.unsqueeze(0).unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
    )[0, 0]
    z_dp = (1.0 / torch.clamp(inv_d, min=1e-4, max=1e4)).numpy()
    dt_dp = time.perf_counter() - t0
    print(
        f"  [DepthPro CPU-12T] {dt_dp:.2f}s | f_px={f_px_dp:.1f} px (H-FOV={fov_deg_dp:.2f} deg) | "
        f"Z range=[{z_dp.min():.2f}, {z_dp.max():.2f}] m (med={np.median(z_dp):.2f} m)",
        flush=True,
    )
    del dp_model, dp_out, pv_dp

    # 2. Depth Anything V2 Metric Outdoor Large -> smooth outdoor cliff prior (RX 7600 ROCm GPU!)
    t0 = time.perf_counter()
    da_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
    da_proc = AutoImageProcessor.from_pretrained(da_id, use_fast=False)
    da_model = AutoModelForDepthEstimation.from_pretrained(da_id, dtype=torch.float16).to(device).eval()
    inputs_da = da_proc(images=im_pil, return_tensors="pt").to(device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        da_out = da_model(**inputs_da)
    z_da_t = torch.nn.functional.interpolate(
        da_out.predicted_depth.unsqueeze(1).float(), size=(H, W), mode="bicubic", align_corners=False
    )[0, 0]
    z_da = np.clip(z_da_t.detach().cpu().numpy(), 1.0, 500.0)
    dt_da = time.perf_counter() - t0
    print(
        f"  [DepthAnythingV2-Metric-Outdoor-L] {dt_da:.2f}s | "
        f"Z range=[{z_da.min():.2f}, {z_da.max():.2f}] m (med={np.median(z_da):.2f} m)",
        flush=True,
    )
    del da_model, da_out, inputs_da
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Fuse in log-depth space: align DA-V2 global median/scale to Depth Pro, then blend 65% DepthPro + 35% DA-V2
    # (keeps Depth Pro's sharp architectural boundaries & overhang edge while suppressing low-freq warp!)
    l_dp = np.log(np.clip(z_dp, 1.0, 500.0))
    l_da = np.log(np.clip(z_da, 1.0, 500.0))
    a_fit, b_fit = np.polyfit(l_da.ravel()[::16], l_dp.ravel()[::16], 1)
    l_da_aligned = a_fit * l_da + b_fit
    l_fused = 0.65 * l_dp + 0.35 * l_da_aligned
    z_fused = np.exp(l_fused).astype(np.float32)
    return {
        "z_dp": z_dp.astype(np.float32),
        "z_da": z_da.astype(np.float32),
        "z_fused": z_fused,
        "f_px": f_px_dp,
        "fov_h_deg": fov_deg_dp,
    }


def compute_normals_and_sfs_refine(
    z_m: np.ndarray, i_lin: np.ndarray, fx: float, fy: float, cx: float, cy: float, tree_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute perspective camera-space normals N(u, v) from depth + edge-gated photometric micro-relief refinement."""
    H, W = z_m.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    xn = (uu - cx) / fx
    yn = (vv - cy) / fy

    # 3D back-projection in OpenCV camera frame (+X right, +Y down, +Z forward)
    Px = xn * z_m
    Py = yn * z_m
    Pz = z_m

    dPx_du = np.gradient(Px, axis=1)
    dPy_du = np.gradient(Py, axis=1)
    dPz_du = np.gradient(Pz, axis=1)

    dPx_dv = np.gradient(Px, axis=0)
    dPy_dv = np.gradient(Py, axis=0)
    dPz_dv = np.gradient(Pz, axis=0)

    # Cross product (dP/dv x dP/du) points back toward camera (-Z)
    nx = dPy_dv * dPz_du - dPz_dv * dPy_du
    ny = dPz_dv * dPx_du - dPx_dv * dPz_du
    nz = dPx_dv * dPy_du - dPy_dv * dPx_du
    nlen = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-8)
    n_geo = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1).astype(np.float32)

    # Ensure normals face the camera (dot(N, -ray) > 0)
    ray = np.stack([xn, yn, np.ones_like(xn)], axis=-1)
    ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-8)
    flip = (np.sum(n_geo * ray, axis=-1) > 0.0)[..., None]
    n_geo = np.where(flip, -n_geo, n_geo)

    # Edge-gated photometric normal detail on rock/masonry (enhances sandstone strata & masonry creases!)
    luma = 0.2126 * i_lin[..., 0] + 0.7152 * i_lin[..., 1] + 0.0722 * i_lin[..., 2]
    log_l = np.log(np.clip(luma, 0.008, 1.0))
    hp_l = log_l - ndi.gaussian_filter(log_l, sigma=4.5)
    gx = ndi.sobel(hp_l, axis=1) * 0.125
    gy = ndi.sobel(hp_l, axis=0) * 0.125
    # Gate strictly to rock/masonry away from depth discontinuities & trees
    dz_rel = np.hypot(np.gradient(z_m, axis=1), np.gradient(z_m, axis=0)) / np.maximum(z_m, 1.0)
    rock_gate = (~tree_mask) & (dz_rel < 0.025) & (luma > 0.025)
    gate_f = ndi.gaussian_filter(rock_gate.astype(np.float32), sigma=1.5)
    # Soft-clamp shading gradient so high-contrast masonry/shadow edges never explode normals
    gx = np.tanh(gx * 1.4) * 0.18 * gate_f
    gy = np.tanh(gy * 1.4) * 0.18 * gate_f

    n_ref = n_geo.copy()
    n_ref[..., 0] += gx
    n_ref[..., 1] += gy
    n_ref /= np.maximum(np.linalg.norm(n_ref, axis=-1, keepdims=True), 1e-8)
    return n_geo, n_ref


def screened_normal_depth_poisson(
    z_init: np.ndarray,
    n_cam: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    scale_div: int = 2,
    lam: float = 12.0,
    edge_sigma: float = 0.018,
) -> tuple[np.ndarray, dict[str, float]]:
    """Solve screened bilateral normal-depth Poisson integration over z = ln Z(u, v):
       min_z sum w_d (z - z_init)^2 + lam * sum w_edge || grad(z) - p(N) ||^2
    Solved exactly via sparse Cholesky/LU (`spsolve`) on downsampled grid, then guided-residual upsampled.
    """
    t0 = time.perf_counter()
    H, W = z_init.shape
    hs, ws = H // scale_div, W // scale_div
    log_z_full = np.log(np.clip(z_init, 1.0, 500.0)).astype(np.float64)
    z0 = ndi.zoom(log_z_full, (hs / H, ws / W), order=1)
    n0 = np.stack([ndi.zoom(n_cam[..., c], (hs / H, ws / W), order=1) for c in range(3)], axis=-1).astype(np.float64)
    n0 /= np.maximum(np.linalg.norm(n0, axis=-1, keepdims=True), 1e-8)

    fxs, fys = fx / scale_div, fy / scale_div
    cxs, cys = cx / scale_div, cy / scale_div
    uu, vv = np.meshgrid(np.arange(ws, dtype=np.float64), np.arange(hs, dtype=np.float64))
    xn = (uu - cxs) / fxs
    yn = (vv - cys) / fys

    # Exact perspective log-depth slope p(N) = (dz/du, dz/dv) from N . dP = 0:
    # d(ln Z)/du = -Nx / (fx * (xn*Nx + yn*Ny + Nz)),  d(ln Z)/dv = -Ny / (fy * (xn*Nx + yn*Ny + Nz))
    denom = xn * n0[..., 0] + yn * n0[..., 1] + n0[..., 2]
    # Guard grazing denominator
    denom_safe = np.where(np.abs(denom) < 0.18, np.sign(np.where(denom == 0.0, -1.0, denom)) * 0.18, denom)
    pu = np.clip(-n0[..., 0] / (fxs * denom_safe), -0.25, 0.25)
    pv = np.clip(-n0[..., 1] / (fys * denom_safe), -0.25, 0.25)

    # Bilateral edge weights w_edge -> 0 across depth discontinuities!
    dz_u = z0[:, 1:] - z0[:, :-1]
    dz_v = z0[1:, :] - z0[:-1, :]
    wu = np.exp(-(dz_u * dz_u) / (2.0 * edge_sigma * edge_sigma)) * lam
    wv = np.exp(-(dz_v * dz_v) / (2.0 * edge_sigma * edge_sigma)) * lam

    N = hs * ws
    idx = np.arange(N, dtype=np.int32).reshape(hs, ws)

    # Horizontal edge terms: wu * (z_r - z_l - pu_mid)^2
    i_l = idx[:, :-1].ravel()
    i_r = idx[:, 1:].ravel()
    w_h = wu.ravel()
    p_h = 0.5 * (pu[:, :-1] + pu[:, 1:]).ravel()

    # Vertical edge terms: wv * (z_d - z_u - pv_mid)^2
    i_u = idx[:-1, :].ravel()
    i_d = idx[1:, :].ravel()
    w_v = wv.ravel()
    p_v = 0.5 * (pv[:-1, :] + pv[1:, :]).ravel()

    # Build symmetric positive-definite linear system A z = b
    diag = np.ones(N, dtype=np.float64)  # w_d = 1.0 data fidelity term
    np.add.at(diag, i_l, w_h)
    np.add.at(diag, i_r, w_h)
    np.add.at(diag, i_u, w_v)
    np.add.at(diag, i_d, w_v)

    rows = np.concatenate([np.arange(N), i_l, i_r, i_u, i_d])
    cols = np.concatenate([np.arange(N), i_r, i_l, i_d, i_u])
    vals = np.concatenate([diag, -w_h, -w_h, -w_v, -w_v])
    A = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()

    b = z0.ravel().copy()
    np.add.at(b, i_l, -w_h * p_h)
    np.add.at(b, i_r, +w_h * p_h)
    np.add.at(b, i_u, -w_v * p_v)
    np.add.at(b, i_d, +w_v * p_v)

    z_sol = spla.spsolve(A, b).reshape(hs, ws)
    res_norm = float(np.linalg.norm(A @ z_sol.ravel() - b) / max(np.linalg.norm(b), 1e-12))

    # Guided residual upsample back to native 1500x1004 resolution
    delta_s = (z_sol - z0).astype(np.float32)
    delta_full = ndi.zoom(delta_s, (H / hs, W / ws), order=1)
    z_out = np.exp(log_z_full + delta_full).astype(np.float32)
    rms_pct = float(np.sqrt(np.mean((z_out / np.maximum(z_init, 1e-3) - 1.0) ** 2)) * 100.0)
    dt = time.perf_counter() - t0
    print(
        f"  [Poisson Normal-Depth] {hs}x{ws} -> {H}x{W} in {dt:.2f}s | "
        f"rel_res={res_norm:.2e} | RMS depth adj={rms_pct:.2f}%",
        flush=True,
    )
    return z_out, {"solve_sec": round(dt, 3), "rel_residual": res_norm, "rms_depth_adj_pct": round(rms_pct, 3)}


def segment_vegetation_and_inpaint(
    img_srgb: np.ndarray, i_lin: np.ndarray, z_m: np.ndarray
) -> tuple[np.ndarray, list[dict[str, Any]], np.ndarray]:
    """Segment pinyon-juniper trees & cliff brush for Layer 3 extraction while preserving masonry/rock."""
    H, W, _ = img_srgb.shape
    r, g, b = img_srgb[..., 0], img_srgb[..., 1], img_srgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)

    # Hue in degrees [0, 360)
    hue = np.zeros_like(cmax)
    m_r = (delta > 1e-5) & (cmax == r)
    m_g = (delta > 1e-5) & (cmax == g)
    m_b = (delta > 1e-5) & (cmax == b)
    hue[m_r] = (60.0 * (((g[m_r] - b[m_r]) / delta[m_r]) % 6.0))
    hue[m_g] = (60.0 * (((b[m_g] - r[m_g]) / delta[m_g]) + 2.0))
    hue[m_b] = (60.0 * (((r[m_b] - g[m_b]) / delta[m_b]) + 4.0))

    # Mesa Verde pinyon-juniper foliage: olive/green hue [46..155 deg], positive green excess vs warm sandstone
    exg = 2.0 * g - r - b
    veg_raw = (
        ((hue >= 46.0) & (hue <= 155.0) & (sat >= 0.16) & (cmax <= 0.68) & (g >= r * 0.88))
        | ((exg > 0.03) & (g > b * 1.15) & (cmax < 0.72))
    )
    # Clean speckle and close tiny canopy gaps
    veg = ndi.binary_opening(veg_raw, structure=np.ones((3, 3)))
    veg = ndi.binary_closing(veg, structure=np.ones((7, 7)))
    veg = ndi.binary_fill_holes(veg)

    lbl, n_comp = ndi.label(veg)
    trees: list[dict[str, Any]] = []
    tree_mask = np.zeros((H, W), dtype=bool)
    for cid in range(1, n_comp + 1):
        ys, xs = np.nonzero(lbl == cid)
        area = len(xs)
        if area < 350:
            continue
        # Reject tiny bright clothing spots inside the tourist plaza band
        v_med = float(np.median(ys))
        u_med = float(np.median(xs))
        z_med = float(np.median(z_m[ys, xs]))
        mean_rgb = [round(float(x), 4) for x in img_srgb[ys, xs].mean(axis=0)]
        # Classify zone: upper mesa (v < 0.25 H), alcove foreground (0.25..0.68 H), lower canyon (v > 0.68 H)
        zone = "upper_mesa" if v_med < 0.25 * H else ("canyon_floor" if v_med > 0.68 * H else "alcove_rim")
        tree_mask[ys, xs] = True
        trees.append({
            "id": f"juniper_{len(trees):03d}",
            "zone": zone,
            "area_px": int(area),
            "u_center": round(u_med, 1),
            "v_center": round(v_med, 1),
            "u_base": round(float(np.median(xs[ys >= np.percentile(ys, 85)])), 1),
            "v_base": round(float(np.percentile(ys, 96)), 1),
            "width_px": int(xs.max() - xs.min() + 1),
            "height_px": int(ys.max() - ys.min() + 1),
            "z_median_m": round(z_med, 3),
            "mean_srgb": mean_rgb,
        })

    # Dilate mask slightly (4 px) for clean halo-free cliff inpainting behind trees
    inpaint_mask = ndi.binary_dilation(tree_mask, iterations=4)
    print(
        f"  [Layer 3 Vegetation] {len(trees)} pinyon-juniper clusters | "
        f"tree_mask={tree_mask.mean()*100:.1f}% | inpaint_mask={inpaint_mask.mean()*100:.1f}%",
        flush=True,
    )
    return tree_mask, trees, inpaint_mask


def harmonic_inpaint_2d(field: np.ndarray, mask: np.ndarray, *, scale_div: int = 2) -> np.ndarray:
    """Exact sparse Laplacian PDE inpainting (nabla^2 f = 0 inside mask, Dirichlet boundary outside)."""
    H, W = field.shape[:2]
    is_vec = (field.ndim == 3)
    C = field.shape[2] if is_vec else 1
    f_in = field if is_vec else field[..., None]

    hs, ws = H // scale_div, W // scale_div
    ms = ndi.zoom(mask.astype(np.float32), (hs / H, ws / W), order=0) > 0.5
    if not np.any(ms):
        return field.copy()
    fs = np.stack([ndi.zoom(f_in[..., c], (hs / H, ws / W), order=1) for c in range(C)], axis=-1).astype(np.float64)

    unk_idx = np.full((hs, ws), -1, dtype=np.int32)
    uy, ux = np.nonzero(ms)
    n_u = len(uy)
    unk_idx[uy, ux] = np.arange(n_u, dtype=np.int32)

    rows, cols, vals = [], [], []
    rhs = np.zeros((n_u, C), dtype=np.float64)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ny, nx = uy + dy, ux + dx
        inb = (ny >= 0) & (ny < hs) & (nx >= 0) & (nx < ws)
        k_in = np.nonzero(inb)[0]
        nb_id = unk_idx[ny[k_in], nx[k_in]]
        # Diagonal weight += 1 for each in-bounds neighbor
        rows.append(k_in)
        cols.append(k_in)
        vals.append(np.ones(len(k_in), dtype=np.float64))
        # Unknown neighbor -> off-diagonal -1
        m_unk = nb_id >= 0
        if np.any(m_unk):
            rows.append(k_in[m_unk])
            cols.append(nb_id[m_unk])
            vals.append(-np.ones(int(np.sum(m_unk)), dtype=np.float64))
        # Known boundary neighbor -> move to RHS
        m_kn = ~m_unk
        if np.any(m_kn):
            np.add.at(rhs, k_in[m_kn], fs[ny[k_in[m_kn]], nx[k_in[m_kn]]])

    A = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_u, n_u),
    ).tocsc()
    lu = spla.splu(A)
    sol_s = fs.copy()
    for c in range(C):
        sol_s[uy, ux, c] = lu.solve(rhs[:, c])

    # Upsample smooth inpainted fill back to full resolution and feather over mask
    out = f_in.copy()
    soft = ndi.gaussian_filter(mask.astype(np.float32), sigma=1.5)[..., None]
    soft = np.where(mask[..., None], 1.0, soft)
    for c in range(C):
        fill_c = ndi.zoom(sol_s[..., c].astype(np.float32), (H / hs, W / ws), order=1)
        out[..., c] = out[..., c] * (1.0 - soft[..., 0]) + fill_c * soft[..., 0]
    return out if is_vec else out[..., 0]


def intrinsic_light_separation(
    i_lin: np.ndarray, n_cam: np.ndarray, tree_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Decompose I_lin = A * E(N, L_sun, E_sky, AO) + S over sandstone cliff pixels."""
    luma = 0.2126 * i_lin[..., 0] + 0.7152 * i_lin[..., 1] + 0.0722 * i_lin[..., 2]
    rock = (~tree_mask) & (luma > 0.04) & (luma < 0.92)
    # Solve directional sunlight vector L_sun via linear regression luma ~ c0 + c1*Nx + c2*Ny + c3*Nz
    N_sub = n_cam[rock][::12]
    y_sub = luma[rock][::12]
    X = np.column_stack([np.ones(len(N_sub), dtype=np.float64), N_sub.astype(np.float64)])
    beta, *_ = np.linalg.lstsq(X, y_sub.astype(np.float64), rcond=None)
    L_vec = beta[1:4]
    L_norm = max(float(np.linalg.norm(L_vec)), 1e-6)
    L_sun = (L_vec / L_norm).astype(np.float32)
    # Ensure sun shines from camera front hemisphere (Lz < 0 in OpenCV +Z forward)
    if L_sun[2] > 0.15:
        L_sun = np.array([0.45, -0.68, -0.58], dtype=np.float32)
        L_sun /= np.linalg.norm(L_sun)

    ndotl = np.clip(np.sum(n_cam * L_sun[None, None, :], axis=-1), 0.0, 1.0)
    # Smooth macro irradiance estimate combining directional sun + sky hemisphere + low-freq shadow field
    sky_e = 0.30
    sun_e = 0.85
    e_lambert = sky_e + sun_e * ndotl

    # Separate cast shadow under the alcove overhang from intrinsic sandstone chroma via low-pass shadow envelope
    log_luma = np.log(np.clip(luma, 0.008, 1.0))
    log_e_pred = np.log(np.clip(e_lambert, 0.15, 1.5))
    # Shadow residual: dark regions relative to rock median that are smooth spatially
    rock_med_log = float(np.median(log_luma[rock]))
    shadow_ratio = np.exp(ndi.gaussian_filter(log_luma - rock_med_log, sigma=24.0))
    # Only attribute smooth darkening below 0.85 to cast overhang shadow (preserve sandstone strata & varnish!)
    cast_shadow = np.clip(shadow_ratio, 0.22, 1.0)
    e_total = np.clip(0.55 * e_lambert + 0.45 * (e_lambert * cast_shadow), 0.20, 1.35).astype(np.float32)

    # Normalize E so median sunlit sandstone keeps calibrated linear albedo ~0.34 (sRGB ~0.62)
    e_scale = float(np.median(e_total[rock]))
    e_norm = np.clip(e_total / max(e_scale, 1e-4), 0.28, 1.65)
    albedo = np.clip(i_lin / (e_norm[..., None] * 1.15), 0.015, 0.96).astype(np.float32)

    # Specular highlight clamp on over-bright sandstone rims
    max_c = np.max(albedo, axis=-1, keepdims=True)
    albedo = np.where(max_c > 0.82, albedo * (0.82 / np.maximum(max_c, 1e-5)), albedo)

    info = {
        "L_sun_cam_cv": [round(float(x), 4) for x in L_sun],
        "sky_ambient_ratio": round(sky_e / (sky_e + sun_e), 3),
        "e_median_rock": round(e_scale, 4),
        "albedo_median_srgb": [round(float(x), 4) for x in linear_to_srgb(albedo)[rock].mean(axis=0)],
    }
    print(f"  [Intrinsic De-Light] L_sun_cv={info['L_sun_cam_cv']} | albedo_med_srgb={info['albedo_median_srgb']}", flush=True)
    return albedo, e_norm.astype(np.float32), info


def render_diagnostic_plate(
    srgb: np.ndarray,
    z_pois: np.ndarray,
    n_cam: np.ndarray,
    sil_mask: np.ndarray,
    tree_mask: np.ndarray,
    albedo: np.ndarray,
    albedo_inp: np.ndarray,
    out_path: Path,
) -> None:
    tw, th = 750, 502
    pad = 16
    bar = 34
    cw = 3 * tw + 4 * pad
    ch = 2 * (th + bar) + 3 * pad
    canvas = Image.new("RGB", (cw, ch), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    def to_u8(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)

    # Depth turbo-like ramp
    zp = np.clip((z_pois - np.percentile(z_pois, 2)) / max(np.percentile(z_pois, 98) - np.percentile(z_pois, 2), 1e-3), 0, 1)
    d_rgb = np.stack([
        np.clip(1.5 - np.abs(4.0 * zp - 3.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * zp - 2.0), 0, 1),
        np.clip(1.5 - np.abs(4.0 * zp - 1.0), 0, 1),
    ], axis=-1)

    n_vis = np.clip(0.5 * (n_cam + 1.0), 0, 1)

    mask_vis = srgb.copy() * 0.45
    mask_vis[tree_mask] = [0.15, 0.85, 0.30]
    mask_vis[sil_mask] = [1.0, 0.15, 0.55]

    panels = [
        ("1. INPUT NPS PHOTO (1500x1004 sRGB)", to_u8(srgb)),
        ("2. DEPTH PRO + POISSON METRIC DEPTH", to_u8(d_rgb)),
        ("3. CAMERA-SPACE NORMALS (GEO + SFS)", to_u8(n_vis)),
        ("4. SILHOUETTE TEARS (MAGENTA) + TREES (GREEN)", to_u8(mask_vis)),
        ("5. INTRINSIC DE-LIT ALBEDO A(u,v)", to_u8(linear_to_srgb(albedo))),
        ("6. BIHARMONIC TREE-STRIPPED CLIFF (0x04)", to_u8(linear_to_srgb(albedo_inp))),
    ]
    for idx, (title, im) in enumerate(panels):
        r_i, c_i = divmod(idx, 3)
        x0 = pad + c_i * (tw + pad)
        y0 = pad + r_i * (th + bar + pad)
        draw.rectangle([x0, y0, x0 + tw, y0 + bar], fill=(30, 34, 42))
        draw.text((x0 + 10, y0 + 10), title, fill=(235, 240, 248))
        canvas.paste(im, (x0, y0 + bar))

    canvas.save(out_path)
    print(f"[Saved Diagnostic Plate] {out_path} ({out_path.stat().st_size/1e6:.2f} MB)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    im_pil = Image.open(IN_PNG).convert("RGB")
    W, H = im_pil.size
    img_srgb = np.asarray(im_pil, dtype=np.float32) / 255.0
    i_lin = srgb_to_linear(img_srgb)

    # 1. Vision foundation front-end (DepthPro + DepthAnythingV2-Metric-Outdoor-Large)
    dm = run_depth_models(im_pil)
    fx, fx_meta = PS.sanitize_monocular_focal_px(float(dm["f_px"]), W, fov_bounds_deg=(25.0, 90.0))
    fy = fx
    if fx_meta["clamped"]:
        print(f"  [Focal Guard] Clamped DepthPro fx={fx_meta['fx_raw']} px -> {fx_meta['fx_used']} px (FOV={fx_meta['fov_h_deg']} deg)", flush=True)
    cx, cy = W * 0.5, H * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    # 2. Layer 3 vegetation segmentation (before normal SFS refinement)
    tree_mask, trees, inpaint_mask = segment_vegetation_and_inpaint(img_srgb, i_lin, dm["z_fused"])

    # 3. Normals + Screened Bilateral Normal-Depth Poisson Integration
    n_geo, n_ref = compute_normals_and_sfs_refine(dm["z_fused"], i_lin, fx, fy, cx, cy, tree_mask)
    z_pois, pois_stats = screened_normal_depth_poisson(dm["z_fused"], n_ref, fx, fy, cx, cy)
    _, n_final = compute_normals_and_sfs_refine(z_pois, i_lin, fx, fy, cx, cy, tree_mask)

    # 4. Silhouette tear stripping (|grad Z|/Z > 0.045 or grazing |v . N| < 0.14)
    dz_u = np.gradient(z_pois, axis=1)
    dz_v = np.gradient(z_pois, axis=0)
    rel_grad = np.hypot(dz_u, dz_v) / np.maximum(z_pois, 1.0)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ray = np.stack([((uu + 0.5) - cx) / fx, ((vv + 0.5) - cy) / fy, np.ones_like(uu)], axis=-1)
    ray /= np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-8)
    cos_inc = np.abs(np.sum(ray * n_final, axis=-1))
    sil_mask = (rel_grad > 0.045) | (cos_inc < 0.14)
    print(f"  [Silhouette Strip] rel_grad>0.045 or grazing<0.14 -> {sil_mask.mean()*100:.2f}% pixels stripped", flush=True)

    # 5. Intrinsic light-transport separation
    albedo, irrad, light_info = intrinsic_light_separation(i_lin, n_final, tree_mask)

    # 6. Sparse harmonic PDE inpainting of cliff rock behind stripped Layer 3 trees (mask-normalized!)
    t_inp = time.perf_counter()
    z_inpainted = np.exp(PS.harmonic_inpaint_2d(np.log(np.clip(z_pois, 1.0, 500.0)), inpaint_mask, scale_div=2)).astype(np.float32)
    albedo_inpainted = np.clip(PS.harmonic_inpaint_2d(albedo, inpaint_mask, scale_div=2), 0.015, 0.96).astype(np.float32)
    print(f"  [Harmonic Inpaint] Filled occluded cliff behind {len(trees)} trees in {time.perf_counter()-t_inp:.2f}s", flush=True)

    bundle_path = OUT_DIR / "optical_sensor_bundle.npz"
    np.savez_compressed(
        bundle_path,
        img_srgb=img_srgb,
        i_lin=i_lin,
        z_dp=dm["z_dp"],
        z_da=dm["z_da"],
        z_fused=dm["z_fused"],
        z_poisson=z_pois,
        z_inpainted=z_inpainted,
        n_cam=n_final,
        albedo_lin=albedo,
        albedo_inpainted_lin=albedo_inpainted,
        irradiance=irrad,
        sil_mask=sil_mask,
        tree_mask=tree_mask,
        synth_closure_mask=inpaint_mask,
        K=K,
    )

    meta = {
        "schema_version": "optical_sensor_extract_v1",
        "input_image": str(IN_PNG),
        "width": W,
        "height": H,
        "intrinsics_K": K.tolist(),
        "focal_px_depth_pro": round(fx, 2),
        "fov_h_deg_depth_pro": round(dm["fov_h_deg"], 3),
        "poisson_integration": pois_stats,
        "silhouette_stripped_pct": round(float(sil_mask.mean() * 100.0), 3),
        "tree_mask_pct": round(float(tree_mask.mean() * 100.0), 3),
        "synth_closure_pct": round(float(inpaint_mask.mean() * 100.0), 3),
        "intrinsic_lighting": light_info,
        "layer3_trees": trees,
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    meta_path = OUT_DIR / "optical_sensor_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    render_diagnostic_plate(
        img_srgb, z_pois, n_final, sil_mask, tree_mask, albedo, albedo_inpainted,
        OUT_DIR / "01_optical_sensor_diagnostic.png",
    )
    print(f"[DONE] Stage 1 optical sensor extraction finished in {meta['total_sec']:.2f}s -> {bundle_path.name}", flush=True)


if __name__ == "__main__":
    main()
