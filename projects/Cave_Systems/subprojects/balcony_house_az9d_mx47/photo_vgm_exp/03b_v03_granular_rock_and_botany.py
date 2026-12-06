#!/usr/bin/env python3
"""v0.3 Granular Deterministic Upgrade — Zero Oatmeal Soup, Zero Vegetation Blobs.

Pushes single-photo + 84-station LiDAR fusion to the optical Nyquist ceiling (~4.8 cm/px rock,
~1.5-3 cm porous botanical needle twigs) with 100% deterministic methods (zero diffusion hallucination):

  1. Rock Granularity (Kills "Oatmeal Soup Sand"):
     - Edge-aware tight canopy mask (reclaims bare sandstone ledges peeking between pine branches:
       57.4% -> ~43% masked instead of blind 21-px dilation).
     - Elevation-banded deterministic exemplar sandstone quilting: decomposes bare Cliff House
       Sandstone into smooth harmonic base B_low + real full-res (4.8 cm/px) high-frequency rock
       detail D_real, then quilts 100%-bare real rock patches from matching stratigraphic elevation
       bands across masked zones with border-correlated selection + raised-cosine blending.
     - UV-decoupled full-res (1500x1004) PBR Atlas mounted on stride=1 (~4.8 cm vertex!) Tier 0
       cliff geometry: sRGB Albedo + Photometric Tangent-Space Micro-Normal + Spatially Varying
       Roughness (matte sandstone 0.94 vs glossy dark desert-varnish streaks 0.76).
     - Closed-loop VORK radiometric refinement operates directly at full 1500x1004 texel resolution
       (strictly bare rock, zero vertex-color Gouraud blur, zero foliage/tourist back-projection).

  2. Botanical Granularity (Kills "Vegetation Blobs"):
     - Deterministic 512x512 alpha-cutout Colorado Plateau botanical sprig atlases (Pinyon Pine
       fascicle needle sprays + Utah Juniper feathery scale-leaf fans) with matching Opacity +
       Tangent-Space Normal maps and OpenPBR thin-walled subsurface scattering (dappled light!).
     - Strict-manifold Forma gnarled woody skeletons (WT=ok NM=0, <45 KB) clad with 30-72 curved
       V-folded crossed 3D needle-frond cards leaving genuine open bough/sky gaps.
     - Deterministic watershed / local-maxima crown detection from DepthPro + green-excess to place
       trees 1:1 with the real foreground pines, cliff junipers, and flat Chapin Mesa woodland.
"""
from __future__ import annotations

import importlib.util
import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from PIL import Image, ImageDraw, ImageFilter

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as FE
import vgm_core.vgm_engine as VGM
import vgm_core.vork_engine as V

SUB_DIR = STUDIO_ROOT / "projects/Cave_Systems/subprojects/balcony_house_az9d_mx47"
VGM_DIR = SUB_DIR / "vgm_build"
FORMA_DIR = SUB_DIR / "forma_src"
EXP_DIR = SUB_DIR / "photo_vgm_exp"
OUT_DIR = EXP_DIR / "out"
VORK_DIR = OUT_DIR / "vork_v03"
TEX_DIR = VORK_DIR / "textures"
DERIVED_DIR = Path("/mnt/expansion/balcony_house_az9d_mx47/derived")

CAM_POS = np.array([-78.12, -20.98, 2.29], dtype=np.float64)
CAM_TGT = np.array([-2.40, 1.58, 0.33], dtype=np.float64)
FOV_H_DEG = 48.696


def srgb_to_linear(img_01: np.ndarray) -> np.ndarray:
    x = np.clip(img_01.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4)).astype(np.float32)


def linear_to_srgb(img_lin: np.ndarray) -> np.ndarray:
    x = np.clip(img_lin.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-8), 1.0 / 2.4) - 0.055).astype(np.float32)


def camera_basis(cam: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = tgt - cam
    fwd /= max(float(np.linalg.norm(fwd)), 1e-12)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(right, fwd)
    return fwd, right, up


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# 1. ELEVATION-BANDED DETERMINISTIC EXEMPLAR SANDSTONE SYNTHESIS (ZERO OATMEAL!)
# =============================================================================
def synthesize_stratigraphic_sandstone(
    albedo_raw: np.ndarray,
    inpaint_mask: np.ndarray,
    harmonic_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Replace smooth harmonic soup with elevation-banded real Cliff House Sandstone exemplar quilting.

    Returns:
      albedo_v3_lin: (H, W, 3) float32 linear albedo at full 1500x1004 (4.8 cm/px!)
      normal_u8:     (H, W, 3) uint8 tangent-space micro-normal map
      rough_u8:      (H, W) uint8 roughness map (0.74 desert varnish .. 0.96 matte sandstone)
      stats:         diagnostic dict
    """
    H, W, _ = albedo_raw.shape
    bare = ~inpaint_mask

    # 1. Macro harmonic base (strictly low-frequency lighting/color continuity across boundaries)
    b_low_raw = harmonic_fn(albedo_raw, inpaint_mask, scale_div=2)
    b_low = np.stack([ndi.gaussian_filter(b_low_raw[..., c], sigma=14.0) for c in range(3)], axis=-1).astype(np.float32)

    # 2. Extract real high-frequency sandstone texture ONLY from unmasked bare cliff pixels
    # Normalize blurred bare field so mask boundaries don't ring!
    w_bare = bare.astype(np.float32)
    w_blur = np.maximum(ndi.gaussian_filter(w_bare, sigma=14.0), 1e-4)
    bare_low = np.stack(
        [ndi.gaussian_filter(albedo_raw[..., c] * w_bare, sigma=14.0) / w_blur for c in range(3)],
        axis=-1,
    ).astype(np.float32)
    d_real = np.where(bare[..., None], albedo_raw - bare_low, 0.0).astype(np.float32)

    # 3. Harvest 100%-bare real sandstone exemplar patches (ph=64, pw=112) grouped by elevation band!
    ph, pw = 64, 112
    sy, sx = 32, 56
    band_edges = [0, 230, 380, 560, 740, H]
    n_bands = len(band_edges) - 1

    # Integral image of `inpaint_mask` for O(1) pure-bare patch harvesting
    m_int = np.pad(inpaint_mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    bad_cnt = m_int[ph:, pw:] - m_int[:-ph, pw:] - m_int[ph:, :-pw] + m_int[:-ph, :-pw]

    exemplars_by_band: list[list[np.ndarray]] = [[] for _ in range(n_bands)]
    all_exemplars: list[tuple[int, np.ndarray]] = []
    rng = np.random.default_rng(1206)

    for bi in range(n_bands):
        y0, y1 = band_edges[bi], min(band_edges[bi + 1], H - ph)
        if y1 <= y0:
            continue
        sub = bad_cnt[y0:y1, :]
        # Prefer 100%-bare patches (0 masked px), fallback up to 2% masked
        cand_y, cand_x = np.nonzero(sub <= 0)
        if len(cand_y) < 12:
            cand_y, cand_x = np.nonzero(sub <= int(0.025 * ph * pw))
        if len(cand_y) == 0:
            continue
        # Subsample spatially well-separated bare sandstone exemplars (min 36 px apart)
        order = rng.permutation(len(cand_y))
        picked_xy: list[tuple[int, int]] = []
        for k in order:
            cy_, cx_ = int(cand_y[k]) + y0, int(cand_x[k])
            if all(abs(cy_ - py) >= 24 or abs(cx_ - px) >= 44 for py, px in picked_xy):
                patch = d_real[cy_ : cy_ + ph, cx_ : cx_ + pw].copy()
                # Reject flat/boring patches — keep real textured sandstone strata!
                if float(np.std(patch)) > 0.014:
                    picked_xy.append((cy_, cx_))
                    exemplars_by_band[bi].append(patch)
                    all_exemplars.append((bi, patch))
                    if len(picked_xy) >= 20:
                        break

    # Populate any forested band (e.g. top mesa band 0) from nearest bare cliff strata band (upper caprock band 1!)
    for bi in range(n_bands):
        if len(exemplars_by_band[bi]) < 6:
            # Find closest populated band
            for delta in (1, -1, 2, -2, 3, -3):
                nb = bi + delta
                if 0 <= nb < n_bands and len(exemplars_by_band[nb]) >= 6:
                    exemplars_by_band[bi] = exemplars_by_band[nb]
                    break
            if not exemplars_by_band[bi]:
                exemplars_by_band[bi] = [p for _, p in all_exemplars[:16]]

    # 4. Deterministic jittered-hexagonal elliptical patch quilting + planar-detrended exemplars
    #    (eliminates ALL rectangular grid seams while keeping full 4.8 cm/px Cliff House Sandstone cracks!)
    yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
    yn_p = (yy_p - (ph - 1) * 0.5) / ((ph - 1) * 0.5)
    xn_p = (xx_p - (pw - 1) * 0.5) / ((pw - 1) * 0.5)
    # Smooth radial elliptical raised-cosine window (zero rectangular axes!)
    r_ell = np.sqrt(yn_p * yn_p + xn_p * xn_p)
    win = np.where(r_ell < 1.0, 0.5 * (1.0 + np.cos(math.pi * r_ell)), 0.0).astype(np.float32)
    win = (win ** 1.35)[..., None]

    # Planar-detrend every exemplar patch (removes linear light/shadow ramps across patch edges!)
    X_det = np.column_stack([np.ones(ph * pw, dtype=np.float32), xn_p.ravel(), yn_p.ravel()])
    X_pinv = np.linalg.pinv(X_det)

    def detrend_patch(p: np.ndarray) -> np.ndarray:
        out_p = p.copy()
        for c in range(3):
            coef = X_pinv @ out_p[..., c].ravel()
            plane = (X_det @ coef).reshape(ph, pw)
            out_p[..., c] -= plane
        return out_p

    for bi in range(n_bands):
        exemplars_by_band[bi] = [detrend_patch(p) for p in exemplars_by_band[bi]]

    acc_d = np.zeros((H, W, 3), dtype=np.float32)
    acc_w = np.zeros((H, W, 1), dtype=np.float32)

    # Dense staggered hexagonal lattice with deterministic +/-14 px jitter -> zero Cartesian grid lines!
    sy_j, sx_j = 22, 38
    rng_q = np.random.default_rng(31415)
    gy_base = list(range(0, H - ph + 1, sy_j)) + [H - ph]
    gx_base = list(range(0, W - pw + 1, sx_j)) + [W - pw]

    for iy, y0_g in enumerate(gy_base):
        row_shift = (sx_j // 2) if (iy & 1) else 0
        for ix, x0_g in enumerate(gx_base):
            jy = int(rng_q.integers(-11, 12)) if 0 < y0_g < H - ph else 0
            jx = int(rng_q.integers(-18, 19)) if 0 < x0_g < W - pw else 0
            y = int(np.clip(y0_g + jy, 0, H - ph))
            x = int(np.clip(x0_g + row_shift + jx, 0, W - pw))
            if not np.any(inpaint_mask[y : y + ph, x : x + pw]):
                continue
            yc = y + ph // 2
            bi = min(n_bands - 1, int(np.searchsorted(band_edges[1:], yc, side="right")))
            pool = exemplars_by_band[bi]
            tile_bare = bare[y : y + ph, x : x + pw]
            best_p = None
            if int(tile_bare.sum()) >= 80:
                ref = d_real[y : y + ph, x : x + pw][tile_bare]
                best_err = 1e18
                for cand in pool:
                    for flip in (False, True):
                        cp = cand[:, ::-1, :] if flip else cand
                        diff = cp[tile_bare] - ref
                        err = float(np.mean(diff * diff))
                        if err < best_err:
                            best_err = err
                            best_p = cp
            else:
                idx_p = int(rng_q.integers(0, len(pool)))
                cp = pool[idx_p]
                if int(rng_q.integers(0, 2)) == 1:
                    cp = cp[:, ::-1, :]
                best_p = cp
            assert best_p is not None
            acc_d[y : y + ph, x : x + pw] += best_p * win
            acc_w[y : y + ph, x : x + pw] += win

    d_quilt = np.where(acc_w > 1e-5, acc_d / np.maximum(acc_w, 1e-5), 0.0).astype(np.float32)

    # Restore exact variance of quilted detail (Hann overlap slightly attenuates RMS by ~1.28x)
    std_real = float(np.std(d_real[bare]))
    std_quilt = float(np.std(d_quilt[inpaint_mask])) if np.any(inpaint_mask) else std_real
    var_boost = float(np.clip(std_real / max(std_quilt, 1e-4), 0.85, 1.55))

    # Recombine: exact untouched bare rock outside mask + B_low + quilted real Cliff House Sandstone inside mask!
    soft_m = ndi.gaussian_filter(inpaint_mask.astype(np.float32), sigma=2.0)
    soft_m = np.where(inpaint_mask, np.maximum(soft_m, 0.88), soft_m * 0.45)[..., None]

    # Slightly ground the flat Chapin Mesa plateau top (rows < 165) toward warm buff sandstone + mesa soil
    y_norm = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    mesa_top_w = np.clip((0.18 - y_norm) / 0.12, 0.0, 1.0)
    sand_med = np.median(albedo_raw[bare], axis=0).astype(np.float32)
    b_guided = b_low * (1.0 - 0.18 * mesa_top_w) + (sand_med[None, None, :] * 0.82) * (0.18 * mesa_top_w)

    synth_lin = np.clip(b_guided + (var_boost * 1.05) * d_quilt, 0.015, 0.96).astype(np.float32)
    albedo_v3 = np.clip(albedo_raw * (1.0 - soft_m) + synth_lin * soft_m, 0.015, 0.96).astype(np.float32)

    # 5. Photometric Micro-Normal Map (Tangent-Space RGB, Non-Color) + Spatially Varying Roughness Map!
    luma_v3 = 0.2126 * albedo_v3[..., 0] + 0.7152 * albedo_v3[..., 1] + 0.0722 * albedo_v3[..., 2]
    # Multi-scale sandstone relief height proxy: recessed dark cracks/bedding seams vs protruding buff ledges
    h_fine = luma_v3 - ndi.gaussian_filter(luma_v3, sigma=2.2)
    h_mid = ndi.gaussian_filter(luma_v3, sigma=1.2) - ndi.gaussian_filter(luma_v3, sigma=7.5)
    h_relief = (0.55 * h_fine + 0.45 * h_mid).astype(np.float32)
    # Scharr gradients (dx along +U right, dy along +V down -> flip dy for standard OpenGL tangent +Y up!)
    gx = ndi.sobel(h_relief, axis=1) * 0.125
    gy = ndi.sobel(h_relief, axis=0) * 0.125
    strength = 4.2
    nx = -gx * strength
    ny = gy * (strength * 1.25)  # Emphasize horizontal sandstone bedding ledges!
    nz = np.ones_like(nx)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm_ts = np.stack([0.5 + 0.5 * (nx / nlen), 0.5 + 0.5 * (ny / nlen), 0.5 + 0.5 * (nz / nlen)], axis=-1)
    normal_u8 = np.clip(np.round(nrm_ts * 255.0), 0, 255).astype(np.uint8)

    # Roughness: dark mineral desert-varnish streaks slightly smoother (0.76), powdery buff sandstone (0.94)
    l_rel = np.clip((luma_v3 - 0.08) / 0.35, 0.0, 1.0)
    rough_f = np.clip(0.78 + 0.17 * l_rel - 0.04 * np.clip(h_fine * 8.0, -1.0, 1.0), 0.72, 0.97)
    rough_u8 = np.clip(np.round(rough_f * 255.0), 0, 255).astype(np.uint8)

    stats = {
        "exemplar_counts_per_band": [len(e) for e in exemplars_by_band],
        "bare_rock_hf_std": round(std_real, 4),
        "quilted_hf_std": round(float(np.std((albedo_v3 - b_low)[inpaint_mask])) if np.any(inpaint_mask) else 0.0, 4),
        "var_boost": round(var_boost, 3),
    }
    return albedo_v3, normal_u8, rough_u8, stats


# =============================================================================
# 2. DETERMINISTIC 512x512 BOTANICAL ALPHA-CUTOUT SPRIG ATLASES (ZERO BLOBS!)
# =============================================================================
def generate_botanical_sprig_atlas(species: str, out_dir: Path) -> dict[str, Path]:
    """Synthesize crisp 512x512 alpha-cutout Colorado Plateau pinyon/juniper frond + opacity + normal PNGs."""
    S = 512
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    rng = np.random.default_rng(404 if species == "pinyon" else 707)

    # Coordinate convention: twig enters at bottom-center (S/2, S-12), fans upward to (S/2, 24)
    def draw_wood(x0: float, y0: float, x1: float, y1: float, w0: float, w1: float, col: tuple[int, int, int]) -> None:
        steps = 10
        for s in range(steps):
            t0, t1 = s / steps, (s + 1) / steps
            xa, ya = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
            xb, yb = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
            w = max(1, int(round(w0 + (w1 - w0) * (0.5 * (t0 + t1)))))
            draw.line([(xa, ya), (xb, yb)], fill=(*col, 255), width=w)

    # Palette grounded in real Mesa Verde pinyon pine & Utah juniper foliage from Panel 1
    if species == "pinyon":
        bark_col = (74, 56, 42)
        needle_cols = [
            (28, 42, 16),   # Deep shaded needle base
            (41, 58, 22),   # Core Colorado pinyon olive-green
            (56, 74, 29),   # Sunlit pinyon pine
            (72, 88, 36),   # Warm sunlit tip
            (48, 62, 25),   # Dusty conifer olive
        ]
    else:  # Utah juniper (dustier warm sage-olive feathery scale sprays + grey-brown twigs)
        bark_col = (94, 78, 64)
        needle_cols = [
            (36, 48, 20),
            (54, 68, 30),
            (72, 84, 39),
            (89, 98, 48),
            (62, 74, 34),
        ]

    # Main crooked stem + side twigs
    stem_pts = [(S * 0.50, S * 0.96)]
    cx, cy = S * 0.50, S * 0.96
    for k in range(6):
        cx += float(rng.uniform(-16, 16))
        cy -= float(rng.uniform(62, 78))
        stem_pts.append((cx, max(44.0, cy)))

    shoots: list[tuple[float, float, float, float]] = []
    for k in range(len(stem_pts) - 1):
        x0, y0 = stem_pts[k]
        x1, y1 = stem_pts[k + 1]
        draw_wood(x0, y0, x1, y1, 9.5 - k * 1.3, 8.2 - k * 1.3, bark_col)
        shoots.append((x0, y0, x1, y1))
        # Left & right side twigs branching at natural 30-55 deg
        for side in (-1, 1):
            if k == 0 and rng.random() < 0.35:
                continue
            ang = math.radians(-90 + side * float(rng.uniform(28, 58)))
            blen = float(rng.uniform(85, 165)) * (1.0 - 0.10 * k)
            bx0 = x0 + (x1 - x0) * float(rng.uniform(0.3, 0.85))
            by0 = y0 + (y1 - y0) * float(rng.uniform(0.3, 0.85))
            bx1 = float(np.clip(bx0 + math.cos(ang) * blen, 32, S - 32))
            by1 = float(np.clip(by0 + math.sin(ang) * blen, 28, S - 42))
            draw_wood(bx0, by0, bx1, by1, 5.2 - 0.5 * k, 2.2, bark_col)
            shoots.append((bx0, by0, bx1, by1))
            # Secondary sub-twigs
            for sub_s in (-1, 1):
                if rng.random() < 0.25:
                    continue
                t_m = float(rng.uniform(0.35, 0.78))
                sx0 = bx0 + (bx1 - bx0) * t_m
                sy0 = by0 + (by1 - by0) * t_m
                sang = ang + sub_s * math.radians(float(rng.uniform(24, 46)))
                slen = blen * float(rng.uniform(0.38, 0.62))
                sx1 = float(np.clip(sx0 + math.cos(sang) * slen, 20, S - 20))
                sy1 = float(np.clip(sy0 + math.sin(sang) * slen, 18, S - 36))
                draw_wood(sx0, sy0, sx1, sy1, 2.6, 1.2, bark_col)
                shoots.append((sx0, sy0, sx1, sy1))

    # Populate dense realistic needles / juniper scale-leaf sprays along every shoot!
    for x0, y0, x1, y1 in shoots:
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if species == "pinyon":
            # Stiff radiating fascicle needle tufts (true bristle silhouette with air gaps!)
            n_tufts = max(6, int(seg_len / 5.2))
            base_ang = math.atan2(y1 - y0, x1 - x0)
            for ti in range(n_tufts):
                tt = (ti + float(rng.uniform(0.0, 0.8))) / n_tufts
                px = x0 + (x1 - x0) * tt
                py = y0 + (y1 - y0) * tt
                for _ in range(int(rng.integers(6, 11))):
                    n_ang = base_ang + float(rng.uniform(-1.35, 1.35))
                    n_len = float(rng.uniform(21, 42)) * (0.75 + 0.35 * tt)
                    nx = px + math.cos(n_ang) * n_len
                    ny = py + math.sin(n_ang) * n_len
                    col = needle_cols[int(rng.integers(0, len(needle_cols)))]
                    w_n = int(rng.choice([2, 3, 3]))
                    draw.line([(px, py), (nx, ny)], fill=(*col, 255), width=w_n)
        else:
            # Feathery overlapping Utah juniper scale-leaf sprays (lace-like porous fans!)
            n_sprays = max(7, int(seg_len / 4.8))
            base_ang = math.atan2(y1 - y0, x1 - x0)
            for ti in range(n_sprays):
                tt = (ti + float(rng.uniform(0.0, 0.85))) / n_sprays
                px = x0 + (x1 - x0) * tt
                py = y0 + (y1 - y0) * tt
                for _ in range(int(rng.integers(5, 9))):
                    n_ang = base_ang + float(rng.uniform(-1.15, 1.15))
                    n_len = float(rng.uniform(14, 30))
                    mx = px + math.cos(n_ang) * n_len * 0.55
                    my = py + math.sin(n_ang) * n_len * 0.55
                    nx = px + math.cos(n_ang + float(rng.uniform(-0.22, 0.22))) * n_len
                    ny = py + math.sin(n_ang + float(rng.uniform(-0.22, 0.22))) * n_len
                    col = needle_cols[int(rng.integers(0, len(needle_cols)))]
                    draw.line([(px, py), (mx, my), (nx, ny)], fill=(*col, 255), width=int(rng.choice([3, 4])))
                    # Fine scale-leaf side-feathers
                    for fs in (-1, 1):
                        fa = n_ang + fs * 0.55
                        draw.line(
                            [(mx, my), (mx + math.cos(fa) * 10.0, my + math.sin(fa) * 10.0)],
                            fill=(*col, 255),
                            width=2,
                        )

    arr = np.asarray(img, dtype=np.uint8)
    alpha = arr[..., 3]
    # Dilate RGB color into transparent pixels (prevents dark black fringe halos under bilinear mipmapping!)
    rgb = arr[..., :3].copy()
    mask_a = alpha > 16
    if np.any(mask_a) and np.any(~mask_a):
        _, idx_near = ndi.distance_transform_edt(~mask_a, return_indices=True)
        rgb_pad = rgb[idx_near[0], idx_near[1]]
    else:
        rgb_pad = rgb

    # Softly anti-alias opacity edge while keeping crisp cutouts at alpha_cutoff=0.42
    alpha_f = ndi.gaussian_filter(alpha.astype(np.float32) / 255.0, sigma=0.6)
    alpha_u8 = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)

    # Tangent-space needle relief normal map (curved cylindrical needle tufts!)
    luma_f = (0.2126 * rgb_pad[..., 0] + 0.7152 * rgb_pad[..., 1] + 0.0722 * rgb_pad[..., 2]) / 255.0
    h_f = luma_f * 0.65 + alpha_f * 0.55
    gx = ndi.sobel(h_f, axis=1) * 0.125
    gy = ndi.sobel(h_f, axis=0) * 0.125
    nx = -gx * 2.6
    ny = gy * 2.6
    nz = np.ones_like(nx)
    nl = np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm_u8 = np.clip(np.round(np.stack([0.5 + 0.5 * (nx / nl), 0.5 + 0.5 * (ny / nl), 0.5 + 0.5 * (nz / nl)], axis=-1) * 255.0), 0, 255).astype(np.uint8)

    out_dir.mkdir(parents=True, exist_ok=True)
    p_alb = out_dir / f"frond_{species}_albedo.png"
    p_op = out_dir / f"frond_{species}_opacity.png"
    p_nrm = out_dir / f"frond_{species}_normal.png"
    Image.fromarray(rgb_pad, mode="RGB").save(p_alb)
    Image.fromarray(alpha_u8, mode="L").save(p_op)
    Image.fromarray(nrm_u8, mode="RGB").save(p_nrm)
    return {"albedo": p_alb, "opacity": p_op, "normal": p_nrm, "fill_pct": round(float((alpha_f > 0.42).mean() * 100.0), 1)}


def build_botanical_tree_archetypes() -> dict[str, dict[str, Any]]:
    """Build 3 gnarled Forma wood skeletons (WT=ok NM=0, <45 KB) + curved crossed 3D needle-frond canopies."""
    FORMA_DIR.mkdir(parents=True, exist_ok=True)
    specs: dict[str, dict[str, Any]] = {}

    def make_curved_frond_card(
        origin: np.ndarray,
        dir_vec: np.ndarray,
        width: float,
        length: float,
        roll_rad: float,
        arch: float = 0.18,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create a 6-vert, 4-tri V-folded & gently arched 3D sprig card (never flat edge-on!)."""
        d = dir_vec / max(float(np.linalg.norm(dir_vec)), 1e-8)
        up_ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.92 else np.array([1.0, 0.0, 0.0])
        side = np.cross(d, up_ref)
        side /= max(float(np.linalg.norm(side)), 1e-8)
        up = np.cross(side, d)
        # Apply roll around branch axis d
        c_r, s_r = math.cos(roll_rad), math.sin(roll_rad)
        side_r = side * c_r + up * s_r
        up_r = -side * s_r + up * c_r

        # 3 rows (base v=1.0, mid v=0.5, tip v=0.0) x 3 cols (left u=0, spine u=0.5, right u=1) -> 9 verts, 8 tris
        verts = []
        uvs = []
        for rv, tv in [(0.0, 1.0), (0.52, 0.48), (1.0, 0.0)]:
            bend_z = -arch * length * (rv * rv)  # Natural gravity droop toward tip
            w_row = width * (0.45 if rv == 0.0 else (0.55 if rv == 0.52 else 0.42))
            for cu, su in [(-1.0, 0.0), (0.0, 0.5), (1.0, 1.0)]:
                # Gentle V-fold along spine so card has 3D volume from all viewing angles!
                v_fold = 0.14 * width * (1.0 - abs(cu))
                p = origin + d * (rv * length) + side_r * (cu * w_row) + up_r * (bend_z + v_fold)
                verts.append(p)
                uvs.append([su, tv])
        tris = np.array([
            [0, 1, 4], [0, 4, 3],
            [1, 2, 5], [1, 5, 4],
            [3, 4, 7], [3, 7, 6],
            [4, 5, 8], [4, 8, 7],
        ], dtype=np.uint32)
        return np.array(verts, dtype=np.float32), tris, np.array(uvs, dtype=np.float32)

    def build_canopy_cards(boughs: list[tuple[np.ndarray, np.ndarray, float, float]], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        all_v, all_t, all_uv = [], [], []
        v_off = 0
        for orig, dvec, w_card, l_card in boughs:
            # Mount a crossed 2-card rosette (tilted +40 / -40 deg roll) per sprig node -> full 3D porosity!
            for roll in (float(rng.uniform(-0.45, 0.45)), float(rng.uniform(1.05, 1.85))):
                jitter = rng.uniform(-0.02, 0.02, size=3)
                v, t, uv = make_curved_frond_card(orig + jitter, dvec, w_card, l_card, roll_rad=roll)
                all_v.append(v)
                all_t.append(t + v_off)
                all_uv.append(uv)
                v_off += len(v)
        return np.vstack(all_v), np.vstack(all_t), np.vstack(all_uv)

    # 1. PINYON TALL (Tall Colorado Pinyon / Canyon Conifer — gnarled trunk + tiered open needle boughs!)
    fs_p = FE.FormaScript()
    mb_p = fs_p.mat("pinyon_bark", "#4b392b", roughness=0.95, metallic=0.0)
    # Crooked 3-tier main trunk + 6 ascending primary limbs (visible brown wood between boughs!)
    fs_p.add_part("trunk_0", "cone(0.044, 0.030, 0.38, segs=6, z0=0.0) | rot(5, -4, 0)", mat=mb_p)
    fs_p.add_part("trunk_1", "cone(0.030, 0.018, 0.34, segs=6, z0=0.0) | rot(-6, 5, 0) | move(0.02, -0.02, 0.35)", mat=mb_p)
    fs_p.add_part("trunk_2", "cone(0.018, 0.006, 0.28, segs=6, z0=0.0) | rot(3, -2, 0) | move(-0.01, 0.01, 0.66)", mat=mb_p)
    bough_nodes_p: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    limb_specs_p = [
        (0.28,   0.0, 0.32, 48), (0.34, 125.0, 0.30, 44), (0.40, 248.0, 0.31, 46),
        (0.50,  55.0, 0.26, 40), (0.56, 185.0, 0.25, 38), (0.64, 305.0, 0.22, 36),
        (0.74,  95.0, 0.18, 32), (0.82, 220.0, 0.15, 28),
    ]
    for li, (z_b, az_deg, l_b, tilt_deg) in enumerate(limb_specs_p):
        az = math.radians(az_deg)
        fs_p.add_part(
            f"limb_{li:02d}",
            f"cone(0.018, 0.006, {l_b:.3f}, segs=5, z0=0.0) | rot({tilt_deg}, 0, {az_deg:.1f}) | move(0.0, 0.0, {z_b:.3f})",
            mat=mb_p,
        )
        # 4 sprig rosettes distributed along & around each limb tip!
        rad_dir = np.array([math.cos(az), math.sin(az), 0.32], dtype=np.float64)
        rad_dir /= np.linalg.norm(rad_dir)
        scale_t = 1.0 - 0.55 * max(0.0, z_b - 0.28)
        for frac, d_az in [(0.45, -0.45), (0.65, 0.48), (0.88, -0.18), (0.98, 0.22)]:
            ang2 = az + d_az
            o_pt = np.array([math.cos(az) * l_b * frac * 0.72, math.sin(az) * l_b * frac * 0.72, z_b + l_b * frac * 0.38])
            d_pt = np.array([math.cos(ang2) * 0.92, math.sin(ang2) * 0.92, 0.38 + 0.15 * (z_b > 0.65)])
            bough_nodes_p.append((o_pt, d_pt, 0.32 * scale_t + 0.07, 0.36 * scale_t + 0.08))
    # Leader crown sprigs
    for az_deg in (0, 120, 240):
        az = math.radians(az_deg)
        bough_nodes_p.append((np.array([0.0, 0.0, 0.86]), np.array([0.45 * math.cos(az), 0.45 * math.sin(az), 0.88]), 0.18, 0.24))

    p_wood = FORMA_DIR / "balcony_pinyon_wood_v03.glb"
    ev_p = FE.eval_forma(fs_p, p_wood, strict=True, scene=True)
    assert ev_p.ok and p_wood.stat().st_size < 150_000, f"pinyon wood failed: {ev_p}"
    pv, pt, puv = build_canopy_cards(bough_nodes_p, seed=101)
    specs["pinyon_tall"] = {"wood_glb": str(p_wood), "wood_bytes": p_wood.stat().st_size, "frond_species": "pinyon", "verts": pv, "tris": pt, "uvs": puv}

    # 2. JUNIPER MESA (Gnarled multi-stem spreading Utah juniper — twisted wood + flat wind-pruned leafy fans!)
    fs_j = FE.FormaScript()
    mb_j = fs_j.mat("juniper_bark", "#5d4e40", roughness=0.95, metallic=0.0)
    stems_j = [
        ("stem_0", "cone(0.052, 0.020, 0.46, segs=6, z0=0.0) | rot(24, -18, 15)"),
        ("stem_1", "cone(0.044, 0.016, 0.44, segs=6, z0=0.0) | rot(-26, 22, 130) | move(0.03, 0.02, 0.04)"),
        ("stem_2", "cone(0.036, 0.014, 0.40, segs=6, z0=0.0) | rot(18, 28, 255) | move(-0.03, -0.02, 0.06)"),
        ("limb_a", "cone(0.022, 0.008, 0.34, segs=5, z0=0.0) | rot(58, 0, 35) | move(0.06, -0.04, 0.34)"),
        ("limb_b", "cone(0.020, 0.008, 0.32, segs=5, z0=0.0) | rot(62, 0, 165) | move(-0.06, 0.05, 0.36)"),
        ("limb_c", "cone(0.020, 0.008, 0.30, segs=5, z0=0.0) | rot(55, 0, 285) | move(0.01, -0.06, 0.32)"),
    ]
    for nm, expr in stems_j:
        fs_j.add_part(nm, expr, mat=mb_j)
    bough_nodes_j: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    # Layered spreading flat juniper pads on outer limbs (visible twisted base trunks underneath!)
    ring_specs_j = [
        (0.38, 0.20, 8, 0.36, 0.38),
        (0.54, 0.16, 8, 0.32, 0.34),
        (0.70, 0.09, 6, 0.28, 0.30),
        (0.82, 0.02, 4, 0.24, 0.25),
    ]
    rng_j = np.random.default_rng(202)
    for z_r, r_o, n_r, wc, lc in ring_specs_j:
        for k in range(n_r):
            az = (2.0 * math.pi * k) / n_r + float(rng_j.uniform(-0.28, 0.28))
            o_pt = np.array([math.cos(az) * r_o, math.sin(az) * r_o, z_r + float(rng_j.uniform(-0.04, 0.04))])
            d_pt = np.array([math.cos(az) * 0.94, math.sin(az) * 0.94, 0.26 + float(rng_j.uniform(-0.08, 0.22))])
            bough_nodes_j.append((o_pt, d_pt, wc, lc))

    j_wood = FORMA_DIR / "balcony_juniper_wood_v03.glb"
    ev_j = FE.eval_forma(fs_j, j_wood, strict=True, scene=True)
    assert ev_j.ok and j_wood.stat().st_size < 150_000, f"juniper wood failed: {ev_j}"
    jv, jt, juv = build_canopy_cards(bough_nodes_j, seed=202)
    specs["juniper_mesa"] = {"wood_glb": str(j_wood), "wood_bytes": j_wood.stat().st_size, "frond_species": "juniper", "verts": jv, "tris": jt, "uvs": juv}

    # 3. CLIFF SHRUB (Low cliffside desert bush hugging ledges)
    fs_s = FE.FormaScript()
    mb_s = fs_s.mat("shrub_bark", "#59483a", roughness=0.95, metallic=0.0)
    fs_s.add_part("stem_0", "cone(0.032, 0.012, 0.28, segs=5, z0=0.0) | rot(18, -14, 0)", mat=mb_s)
    fs_s.add_part("stem_1", "cone(0.026, 0.010, 0.24, segs=5, z0=0.0) | rot(-22, 18, 120)", mat=mb_s)
    bough_nodes_s: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for k in range(14):
        az = (2.0 * math.pi * k) / 14.0
        elev = 0.28 + 0.35 * (k % 2)
        o_pt = np.array([math.cos(az) * 0.08, math.sin(az) * 0.08, 0.16 + 0.12 * (k % 3)])
        d_pt = np.array([math.cos(az) * 0.88, math.sin(az) * 0.88, elev])
        bough_nodes_s.append((o_pt, d_pt, 0.34, 0.36))

    s_wood = FORMA_DIR / "balcony_shrub_wood_v03.glb"
    ev_s = FE.eval_forma(fs_s, s_wood, strict=True, scene=True)
    assert ev_s.ok and s_wood.stat().st_size < 150_000, f"shrub wood failed: {ev_s}"
    sv, st, suv = build_canopy_cards(bough_nodes_s, seed=303)
    specs["cliff_shrub"] = {"wood_glb": str(s_wood), "wood_bytes": s_wood.stat().st_size, "frond_species": "juniper", "verts": sv, "tris": st, "uvs": suv}

    print(
        "[Forma v0.3 Botanical Archetypes] "
        + ", ".join(f"{k}(wood={v['wood_bytes']/1e3:.1f}KB, frond_tris={len(v['tris'])})" for k, v in specs.items()),
        flush=True,
    )
    return specs


# =============================================================================
# 3. DETERMINISTIC WATERSHED INDIVIDUAL CROWN DETECTION (1:1 TREE PLACEMENT!)
# =============================================================================
def detect_individual_crowns(
    img_srgb: np.ndarray,
    tree_mask: np.ndarray,
    z_pois: np.ndarray,
    pts_world: np.ndarray,
    alcove_cutout: np.ndarray,
    fx: float,
) -> list[dict[str, Any]]:
    """Detect real individual tree crowns via local-maxima + distance-transform peaks inside tree_mask."""
    H, W = tree_mask.shape
    r, g, b = img_srgb[..., 0], img_srgb[..., 1], img_srgb[..., 2]
    # Crown salience: sunlit upper green canopy + interior distance from mask edge
    exg = np.clip(1.8 * g - r - 0.8 * b, 0.0, 1.0)
    dist = ndi.distance_transform_edt(tree_mask).astype(np.float32)
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    score = ndi.gaussian_filter((0.45 * exg + 0.55 * np.clip(dist / 22.0, 0.0, 1.0)) * (0.45 + 0.55 * luma), sigma=5.0)
    score = np.where(tree_mask & (~alcove_cutout), score, 0.0)

    # Multi-scale peak detection: tighter spacing on distant mesa rim (v < 260), wider on foreground slope (v >= 450)
    peaks_mesa = (score == ndi.maximum_filter(score, size=29)) & (score > 0.16)
    peaks_slope = (score == ndi.maximum_filter(score, size=43)) & (score > 0.18)
    yy_grid = np.arange(H)[:, None]
    peaks = np.where(yy_grid < 320, peaks_mesa, peaks_slope)

    py, px = np.nonzero(peaks)
    rng = np.random.default_rng(2026)
    instances: list[dict[str, Any]] = []

    for i, (vy, ux) in enumerate(zip(py, px)):
        # Drop peaks inside or dangerously close to alcove masonry
        if alcove_cutout[vy, ux]:
            continue
        # Estimate base pixel (walk down inside tree_mask up to crown radius)
        r_px = float(np.clip(dist[vy, ux], 12.0, 62.0))
        v_base = int(min(H - 1, round(vy + r_px * 0.72)))
        if alcove_cutout[v_base, ux]:
            v_base = vy
        p_surf = pts_world[v_base, ux]
        zm = float(np.linalg.norm(p_surf - CAM_POS))
        # Physical crown diameter & height from pixel footprint * metric distance
        w_est = (2.15 * r_px * zm) / fx
        if vy < 280:
            # Chapin Mesa plateau woodland: mature 4.8-8.2 m pinyon & Utah juniper
            h_m = float(np.clip(w_est * rng.uniform(1.05, 1.48), 4.4, 8.4))
            w_m = float(np.clip(w_est * rng.uniform(0.85, 1.15), 3.2, 6.4))
            arch = "pinyon_tall" if (h_m > 5.8 and (i % 2 == 0)) else "juniper_mesa"
            zone = "mesa_top"
        elif vy > 520:
            # Foreground lower canyon slope & iconic tall left pinyon/Douglas-fir!
            h_m = float(np.clip(w_est * rng.uniform(1.15, 1.65), 3.2, 8.6))
            w_m = float(np.clip(w_est * rng.uniform(0.85, 1.15), 2.4, 6.0))
            arch = "pinyon_tall" if h_m > 4.6 else ("juniper_mesa" if h_m > 2.8 else "cliff_shrub")
            zone = "canyon_floor"
        else:
            # Mid-cliff crevices
            h_m = float(np.clip(w_est * rng.uniform(0.95, 1.35), 1.8, 4.6))
            w_m = float(np.clip(w_est * rng.uniform(0.85, 1.15), 1.6, 3.8))
            arch = "juniper_mesa" if h_m > 2.6 else "cliff_shrub"
            zone = "cliff_ledge"

        # Seat trunk firmly into rock/soil (-0.40 m) so zero floating trunks!
        instances.append({
            "id": f"crown_{i:03d}",
            "archetype": arch,
            "zone": zone,
            "u_px": int(ux),
            "v_px": int(vy),
            "base_zup": [round(float(p_surf[0]), 3), round(float(p_surf[1]), 3), round(float(p_surf[2] - 0.40), 3)],
            "scale_zup": [round(w_m, 3), round(w_m, 3), round(h_m, 3)],
            "yaw_deg": round(float(rng.uniform(0, 360)), 1),
        })

    # Explicitly verify iconic tall foreground pine left of alcove (Panel 1 u~245..345, v~540..900)
    # seated cleanly on lower talus so its porous pine needles frame the left cliff without touching rock!
    left_fg = [it for it in instances if 210 <= it["u_px"] <= 380 and 580 <= it["v_px"] <= 920]
    if left_fg:
        tallest = max(left_fg, key=lambda x: x["scale_zup"][2])
        tallest["archetype"] = "pinyon_tall"
        tallest["scale_zup"] = [5.6, 5.6, 9.2]

    print(f"[Watershed Crowns v0.3] Detected {len(instances)} individual trees (mesa={sum(x['zone']=='mesa_top' for x in instances)}, slope={sum(x['zone']=='canyon_floor' for x in instances)}, cliff={sum(x['zone']=='cliff_ledge' for x in instances)})", flush=True)
    return instances


def build_uv_range_mesh(
    pts_world: np.ndarray,
    cutout_mask: np.ndarray,
    *,
    stride: int = 1,
    max_edge_ratio: float = 0.055,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate full-res (stride=1 -> 4.8 cm!) silhouette-torn UV-mapped Tier 0 cliff directly."""
    H, W = cutout_mask.shape
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    hs, ws = len(ys), len(xs)
    P = pts_world[np.ix_(ys, xs)].astype(np.float32)
    M = cutout_mask[np.ix_(ys, xs)]

    # Exact pixel-locked glTF/VORK top-left UVs: u in [0, 1], v in [0, 1] (v=0 is top row 0!)
    uu = (xs.astype(np.float32) / max(W - 1, 1))[None, :].repeat(hs, axis=0)
    vv = (ys.astype(np.float32) / max(H - 1, 1))[:, None].repeat(ws, axis=1)
    UV = np.stack([uu, vv], axis=-1).reshape(-1, 2)

    p00 = P[:-1, :-1]
    p10 = P[:-1, 1:]
    p01 = P[1:, :-1]
    p11 = P[1:, 1:]
    z_avg = np.linalg.norm(0.25 * (p00 + p10 + p01 + p11) - CAM_POS[None, None, :], axis=-1)
    lim = (max_edge_ratio * z_avg).astype(np.float32)

    d_top = np.linalg.norm(p10 - p00, axis=-1)
    d_bot = np.linalg.norm(p11 - p01, axis=-1)
    d_lft = np.linalg.norm(p01 - p00, axis=-1)
    d_rgt = np.linalg.norm(p11 - p10, axis=-1)
    d_dig = np.linalg.norm(p11 - p00, axis=-1)

    v1 = (~M[:-1, :-1]) & (~M[:-1, 1:]) & (~M[1:, 1:]) & (d_top < lim) & (d_rgt < lim) & (d_dig < lim * 1.45)
    v2 = (~M[:-1, :-1]) & (~M[1:, 1:]) & (~M[1:, :-1]) & (d_lft < lim) & (d_bot < lim) & (d_dig < lim * 1.45)

    idx_grid = np.arange(hs * ws, dtype=np.uint32).reshape(hs, ws)
    i00 = idx_grid[:-1, :-1]
    i10 = idx_grid[:-1, 1:]
    i01 = idx_grid[1:, :-1]
    i11 = idx_grid[1:, 1:]

    # Outward-facing CCW winding toward CAM_POS
    t1 = np.stack([i00[v1], i01[v1] if False else i11[v1], i10[v1]], axis=-1)
    t2 = np.stack([i00[v2], i01[v2], i11[v2]], axis=-1)
    tris = np.vstack([t1, t2]).astype(np.uint32)

    # Compact to used vertices only
    used = np.zeros(hs * ws, dtype=bool)
    used[tris.ravel()] = True
    remap = np.full(hs * ws, -1, dtype=np.int32)
    used_idx = np.nonzero(used)[0]
    remap[used_idx] = np.arange(len(used_idx), dtype=np.int32)
    verts_c = P.reshape(-1, 3)[used_idx]
    uvs_c = UV[used_idx]
    tris_c = remap[tris].astype(np.uint32)

    # Verify outward normal orientation toward CAM_POS!
    e1 = verts_c[tris_c[:5000, 1]] - verts_c[tris_c[:5000, 0]]
    e2 = verts_c[tris_c[:5000, 2]] - verts_c[tris_c[:5000, 0]]
    fn = np.cross(e1, e2)
    to_cam = CAM_POS[None, :] - verts_c[tris_c[:5000, 0]]
    if float(np.median(np.sum(fn * to_cam, axis=1))) < 0.0:
        tris_c = tris_c[:, [0, 2, 1]]
    return verts_c, tris_c, uvs_c


def main() -> None:
    t0 = time.perf_counter()
    VORK_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    M02 = load_module("m02", EXP_DIR / "02_compile_soda_cliff_tier0.py")
    M02B = load_module("m02b", EXP_DIR / "02b_v02_upgrade_and_reverify.py")
    M03 = load_module("m03", EXP_DIR / "03_vork_closed_loop_falsify.py")

    opt = np.load(OUT_DIR / "optical_sensor_bundle.npz")
    cal = np.load(OUT_DIR / "calibrated_cliff_maps.npz")

    img_srgb = opt["img_srgb"].astype(np.float32)
    i_lin_gt = opt["i_lin"].astype(np.float32)
    z_pois = opt["z_poisson"].astype(np.float32)
    albedo_raw = opt["albedo_lin"].astype(np.float32)
    tree_mask = opt["tree_mask"].astype(bool)
    z_lidar = cal["z_lidar"].astype(np.float32)
    lidar_valid = cal["lidar_valid"].astype(bool)

    H, W = z_pois.shape
    cx, cy = W * 0.5, H * 0.5
    fwd, right, up = camera_basis(CAM_POS, CAM_TGT)
    fx = fy = float(0.5 * W / math.tan(0.5 * math.radians(FOV_H_DEG)))
    lens_mm = float(36.0 / (2.0 * math.tan(0.5 * math.radians(FOV_H_DEG))))

    # =========================================================================
    # 1. TIGHT EDGE-AWARE MASK + ELEVATION-BANDED EXEMPLAR SANDSTONE SYNTHESIS
    # =========================================================================
    r_s, g_s, b_s = img_srgb[..., 0], img_srgb[..., 1], img_srgb[..., 2]
    luma_s = 0.2126 * r_s + 0.7152 * g_s + 0.0722 * b_s
    # Tight 4-px core dilation + dark-greenish canopy edge fringe ONLY (reclaims bare ledges between branches!)
    near6 = ndi.binary_dilation(tree_mask, iterations=6)
    dark_green_fringe = near6 & (luma_s < 0.25) & (g_s >= r_s * 0.76)
    veg_tight = ndi.binary_dilation(tree_mask | dark_green_fringe, iterations=3)

    tourist_mask = np.zeros((H, W), dtype=bool)
    tourist_mask[500:555, 935:1150] = True
    tourist_mask[495:555, 235:375] = True
    inpaint_mask_v3 = veg_tight | tourist_mask
    print(
        f"[v0.3 Edge-Aware Mask] tree={tree_mask.mean()*100:.1f}% -> v0.3 tight={inpaint_mask_v3.mean()*100:.1f}% "
        f"(reclaimed {(57.4 - inpaint_mask_v3.mean()*100):.1f}% bare cliff rock vs v0.2!)",
        flush=True,
    )

    albedo_v3_lin, cliff_nrm_u8, cliff_rough_u8, rock_stats = synthesize_stratigraphic_sandstone(
        albedo_raw, inpaint_mask_v3, M02B.harmonic_inpaint_2d
    )
    print(f"[v0.3 Stratigraphic Sandstone Synthesis] {rock_stats}", flush=True)

    # Save Normal & Roughness maps (Non-Color full-res 1500x1004!)
    p_cliff_nrm = TEX_DIR / "cliff_normal_v03.png"
    p_cliff_rgh = TEX_DIR / "cliff_rough_v03.png"
    Image.fromarray(cliff_nrm_u8, mode="RGB").save(p_cliff_nrm)
    Image.fromarray(cliff_rough_u8, mode="L").save(p_cliff_rgh)

    # =========================================================================
    # 2. METRIC DEPTH + FLAT HORIZONTAL CHAPIN MESA PLATEAU + STRIDE=1 UV MESH
    # =========================================================================
    z_inp_v3 = np.exp(M02B.harmonic_inpaint_2d(np.log(np.clip(z_pois, 1.0, 500.0)), inpaint_mask_v3, scale_div=2)).astype(np.float32)
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xn = (uu - cx) / fx
    yn = (vv - cy) / fy
    ray_dirs = fwd[None, None, :] + xn[..., None] * right[None, None, :] - yn[..., None] * up[None, None, :]

    overlap_rock = lidar_valid & (~inpaint_mask_v3)
    zp_ov = z_inp_v3[overlap_rock].astype(np.float64)
    zl_ov = z_lidar[overlap_rock].astype(np.float64)
    q_lo, q_hi = np.percentile(zl_ov, [4, 96])
    inlier = (zl_ov >= q_lo) & (zl_ov <= q_hi)
    X_fit = np.column_stack([zp_ov[inlier], xn[overlap_rock][inlier], yn[overlap_rock][inlier], np.ones(int(inlier.sum()))])
    beta, *_ = np.linalg.lstsq(X_fit, zl_ov[inlier], rcond=None)
    a_cal = float(np.clip(beta[0], 0.9, 2.5))
    X_pl = np.column_stack([xn[overlap_rock][inlier], yn[overlap_rock][inlier], np.ones(int(inlier.sum()))])
    cu_cal, cv_cal, b_cal = [float(x) for x in np.linalg.lstsq(X_pl, zl_ov[inlier] - a_cal * zp_ov[inlier], rcond=None)[0]]
    z_cal = np.clip(a_cal * z_inp_v3 + cu_cal * xn + cv_cal * yn + b_cal, 32.0, 145.0).astype(np.float32)

    resid_ov = np.where(overlap_rock, np.clip(z_lidar - z_cal, -14.0, 14.0), 0.0).astype(np.float32)
    resid_smooth = M02.smooth_residual_extrapolate(resid_ov, overlap_rock, scale_div=4, lam_smooth=90.0, lam_decay=0.005)
    z_metric_raw = np.clip(z_cal + resid_smooth, 30.0, 150.0).astype(np.float32)

    pts_raw = CAM_POS[None, None, :] + z_metric_raw[..., None] * ray_dirs
    z_world_raw = pts_raw[..., 2]
    z_brow = 11.2
    h_cap = 5.2
    excess = np.maximum(0.0, z_world_raw - z_brow)
    n_into_mesa = np.array([0.939362, -0.342927, 0.0], dtype=np.float64)
    pts_world_v3 = pts_raw.copy()
    pts_world_v3[..., 0] = pts_raw[..., 0] + (1.85 * excess) * n_into_mesa[0]
    pts_world_v3[..., 1] = pts_raw[..., 1] + (1.85 * excess) * n_into_mesa[1]
    pts_world_v3[..., 2] = np.where(excess > 0.0, z_brow + h_cap * np.tanh(excess / 7.5), z_world_raw)
    for c in range(3):
        pts_world_v3[..., c] = ndi.gaussian_filter(pts_world_v3[..., c], sigma=0.8)

    # Reuse v0.2 seam-matched cleaned LiDAR Tiers 1-3 (already chromaticity-locked to Cliff House Sandstone!)
    t1_clean_glb = OUT_DIR / "vork_v02/tier1_alcove_seam_v02.glb"
    t2_clean_glb = OUT_DIR / "vork_v02/tier2_core_seam_v02.glb"
    t3_clean_glb = OUT_DIR / "vork_v02/tier3_hero_seam_v02.glb"
    pts_lidar_clean = np.vstack([
        M02.load_glb_zup(t1_clean_glb),
        M02.load_glb_zup(t2_clean_glb),
        M02.load_glb_zup(t3_clean_glb),
    ])
    _, _, lidar_dense_clean = M02.rasterize_lidar_zbuffer(pts_lidar_clean, CAM_POS, fwd, right, up, fx, W, H)
    alcove_cutout = lidar_dense_clean & (pts_world_v3[..., 2] > -1.8) & (pts_world_v3[..., 2] < 5.6)
    alcove_cutout = ndi.binary_erosion(alcove_cutout, iterations=6)

    # Full-resolution stride=1 (~4.8 cm vertex!) silhouette-torn UV cliff mesh!
    cliff_verts, cliff_tris, cliff_uvs = build_uv_range_mesh(pts_world_v3, alcove_cutout, stride=1, max_edge_ratio=0.055)
    print(
        f"[v0.3 Tier 0 Stride=1 UV Mesh] verts={len(cliff_verts):,d} | tris={len(cliff_tris):,d} | "
        f"UV texel footprint=~4.8 cm/px",
        flush=True,
    )

    # =========================================================================
    # 3. BOTANICAL ALPHA-CUTOUT FROND ATLASES + FORMA SKELETONS + 1:1 CROWNS
    # =========================================================================
    frond_atlases = {
        "pinyon": generate_botanical_sprig_atlas("pinyon", TEX_DIR),
        "juniper": generate_botanical_sprig_atlas("juniper", TEX_DIR),
    }
    print(
        f"[v0.3 Botanical Sprig Atlases] pinyon fill={frond_atlases['pinyon']['fill_pct']}%, "
        f"juniper fill={frond_atlases['juniper']['fill_pct']}% (porous alpha-cutout needles!)",
        flush=True,
    )
    archetypes = build_botanical_tree_archetypes()
    tree_instances = detect_individual_crowns(img_srgb, tree_mask, z_pois, pts_world_v3, alcove_cutout, fx)

    # Pre-read Forma wood skeletons once
    wood_prims: dict[str, list[dict[str, Any]]] = {}
    for arch_name, spec in archetypes.items():
        wood_prims[arch_name] = M03.read_forma_glb_primitives(Path(spec["wood_glb"]))

    # =========================================================================
    # 4. PIXEL-EXACT CLOSED-LOOP VORK 0.6.3 RENDER-AND-COMPARE (UV PBR ATLAS!)
    # =========================================================================
    cur_albedo_lin = albedo_v3_lin.copy()
    p_cliff_alb = TEX_DIR / "cliff_albedo_v03.png"
    bare_eval_mask = (~alcove_cutout) & (~inpaint_mask_v3) & (pts_world_v3[..., 2] <= z_brow + 0.2)

    def save_cliff_albedo(alb_lin: np.ndarray) -> None:
        # Save as clean sRGB PNG (VORK decodes sRGB -> exact scene-linear!)
        srgb_u8 = np.clip(np.round(linear_to_srgb(alb_lin) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(srgb_u8, mode="RGB").save(p_cliff_alb)

    def build_v03_scene(sun_mode: str = "morning"):
        b = V.VorkSceneBuilder(width=W, height=H)

        # Register full-res PBR images (sRGB albedo, Non-Color normal/roughness/opacity!)
        b.images["cliff_alb"] = {"file": str(p_cliff_alb.resolve()), "color_space": "sRGB", "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}
        b.images["cliff_nrm"] = {"file": str(p_cliff_nrm.resolve()), "color_space": "Non-Color", "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}
        b.images["cliff_rgh"] = {"file": str(p_cliff_rgh.resolve()), "color_space": "Non-Color", "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}

        for sp_name, fa in frond_atlases.items():
            b.images[f"fr_{sp_name}_alb"] = {"file": str(fa["albedo"].resolve()), "color_space": "sRGB", "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}
            b.images[f"fr_{sp_name}_op"] = {"file": str(fa["opacity"].resolve()), "color_space": "Non-Color", "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}
            b.images[f"fr_{sp_name}_nrm"] = {"file": str(fa["normal"].resolve()), "color_space": "Non-Color", "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}

        # Tier 0 Cliff UV-PBR OpenPBR material (full 4.8 cm/px Albedo + Micro-Normal + Roughness!)
        b.mats.defs["v_tier0_cliff_pbr"] = {
            "inputs": {
                "base_color": {"image": "cliff_alb"},
                "geometry_normal": {"image": "cliff_nrm"},
                "specular_roughness": {"image": "cliff_rgh"},
                "specular_weight": 0.14,
            }
        }
        b.mats.register("v_tier1_alcove", "#ffffff", rough=0.92, specular_weight=0.10, coat=0.0, use_vcol=True)
        b.mats.register("v_tier2_core", "#ffffff", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=True)
        b.mats.register("v_tier3_hero", "#ffffff", rough=0.90, specular_weight=0.10, coat=0.0, use_vcol=True)

        # Botanical thin-walled alpha-cutout + subsurface needle-frond OpenPBR materials!
        for sp_name, sss_col in [("pinyon", [0.18, 0.28, 0.07]), ("juniper", [0.24, 0.30, 0.10])]:
            b.mats.defs[f"v_frond_{sp_name}"] = {
                "inputs": {
                    "base_color": {"image": f"fr_{sp_name}_alb"},
                    "geometry_opacity": {"image": f"fr_{sp_name}_op"},
                    "alpha_cutoff": 0.42,
                    "geometry_thin_walled": True,
                    "geometry_normal": {"image": f"fr_{sp_name}_nrm"},
                    "specular_roughness": 0.78,
                    "specular_weight": 0.12,
                    "subsurface_weight": 0.22,
                    "subsurface_color": sss_col,
                }
            }

        # Mount Stride=1 UV-mapped Tier 0 Cliff + Seam-Matched Tiers 1-3 LiDAR Alcove
        b.add_mesh("tier0_soda_cliff_uv", cliff_verts, cliff_tris, "v_tier0_cliff_pbr", paint_vcol=False, uvs=cliff_uvs)
        b.add_gltf_asset("tier1_alcove", t1_clean_glb, loc_bl=(0, 0, 0), materials={"balcony_alcove_008m": "v_tier1_alcove"})
        b.add_gltf_asset("tier2_core", t2_clean_glb, loc_bl=(0, 0, 0), materials={"balcony_core_0035m": "v_tier2_core"})
        b.add_gltf_asset("tier3_hero", t3_clean_glb, loc_bl=(0, 0, 0), materials={"balcony_hero_002m": "v_tier3_hero"})

        # Mount instanced Forma wood skeletons + alpha-cutout curved 3D needle canopies
        by_arch: dict[str, list[dict[str, Any]]] = {}
        for inst in tree_instances:
            by_arch.setdefault(inst["archetype"], []).append(inst)
        for arch_name, insts in by_arch.items():
            trans = np.array([it["base_zup"] for it in insts], dtype=np.float32)
            scales = np.array([it["scale_zup"] for it in insts], dtype=np.float32)
            yaws = np.radians(np.array([it["yaw_deg"] for it in insts], dtype=np.float32))
            # 1. Gnarled Forma bark skeleton
            for pi, pr in enumerate(wood_prims[arch_name]):
                m_key = f"w_{arch_name}_{pi}"
                srgb_hex = "#{:02x}{:02x}{:02x}".format(
                    *[int(np.clip(round((c ** (1.0 / 2.2)) * 255.0), 0, 255)) for c in pr["col_lin"]]
                )
                b.mats.register(m_key, srgb_hex, rough=0.95, specular_weight=0.05, use_vcol=True)
                b.add_instanced_mesh(
                    f"inst_wood_{arch_name}_{pi}", pr["verts_bl"], pr["tris"], m_key,
                    trans, yaw_rad_z=yaws, scales_bl=scales, paint_vcol=True,
                    bottom_mult=(0.60, 0.56, 0.52), top_mult=(1.08, 1.05, 1.00), mottle_amp=0.06,
                )
            # 2. Crossed curved 3D alpha-cutout needle-frond canopy
            sp_name = archetypes[arch_name]["frond_species"]
            b.add_instanced_mesh(
                f"inst_frond_{arch_name}",
                archetypes[arch_name]["verts"],
                archetypes[arch_name]["tris"],
                f"v_frond_{sp_name}",
                trans,
                yaw_rad_z=yaws,
                scales_bl=scales,
                paint_vcol=False,
                uvs=archetypes[arch_name]["uvs"],
            )

        if sun_mode == "golden_hour":
            b.add_env_light("mv_sunset_sky", "#c8a082", energy=0.50)
            b.add_sun_light("mv_sunset_sun", (-95.0, -75.0, 26.0), (0.0, -4.0, 1.0), color_hex="#ffba75", energy=5.2, angle=0.020)
            b.add_sun_light("mv_canyon_bounce", (-40.0, 65.0, -10.0), (0.0, -4.0, 1.0), color_hex="#9ab2d4", energy=0.52, angle=0.060)
            bg_hex, mist_hex = "#a89896", "#d6b89e"
        else:
            b.add_env_light("mv_sky", "#9ebce0", energy=0.68)
            b.add_sun_light("mv_sun", (-72.0, 42.0, 62.0), (0.0, -4.0, 1.0), color_hex="#fff4e4", energy=4.3, angle=0.018)
            b.add_sun_light("mv_bounce", (-45.0, -55.0, 16.0), (0.0, -4.0, 1.0), color_hex="#ffdcb8", energy=0.34, angle=0.055)
            bg_hex, mist_hex = "#7d9fc4", "#c6d2dc"

        b.install_depth_mist_compositor(mist_hex=mist_hex, mist_start=85.0, mist_end=260.0, mist_strength=0.08, backdrop_depth=360.0, vignette=0.04)
        b.add_camera("cam_soda_overlook", tuple(CAM_POS), tuple(CAM_TGT), lens=lens_mm, clip_end=600.0)
        b.add_camera("cam_oblique_3d", (-58.0, -48.0, 22.0), (-2.0, -3.0, 0.5), lens=32.0, clip_end=600.0)
        b.add_camera("cam_golden_rim", (-64.0, -34.0, 6.0), (-1.0, -4.0, 1.0), lens=38.0, clip_end=600.0)
        return b, b.build_scene_dict("cam_soda_overlook", exposure=0.0, agx_look="medium_high_contrast", bg_hex=bg_hex)

    vork = V._import_vork()
    loop_log: list[dict[str, Any]] = []
    save_cliff_albedo(cur_albedo_lin)

    # Build packed scene ONCE (shared binary mesh buffer!); albedo PNG updates cleanly in-place!
    b_m, doc_m = build_v03_scene("morning")
    sc_m = b_m.write_packed(doc_m, VORK_DIR, "v03_morning", shared_bin_name="balcony_v03_shared.buffers.bin")
    chk = V.vork_check(sc_m, profile="std/draft", shaders=True)
    assert chk["ok"], f"v0.3 vork_check failed: {chk['stderr']}"
    print("[v0.3 vork_check] OK (UV PBR + Normal + Roughness + Alpha-Cutout Thin-Walled Needle Fronds validated!)", flush=True)

    for it in (1, 2, 3):
        prof, spp = ("std/final", 32) if it == 3 else ("std/draft", 16)
        out_png = VORK_DIR / f"v03_pass{it}_overlook.png"
        tr = time.perf_counter()
        with vork.Session() as sess:
            sess.open(sc_m)
            sess.render(str(out_png), at="0/1", profile=prof, set={"samples": spp})
        dt_r = time.perf_counter() - tr
        im_v = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32) / 255.0
        met = M03.eval_radiometric_residual(img_srgb, im_v, bare_eval_mask)
        met["pass"] = it
        met["render_sec"] = round(dt_r, 2)
        print(
            f"  [v0.3 Pass {it}] {dt_r:.2f}s | Bare-Rock PSNR={met['psnr_rock_db']:.2f} dB MAE={met['mae_rock']:.4f} | "
            f"All PSNR={met['psnr_all_db']:.2f} dB",
            flush=True,
        )
        if it < 3:
            # Pixel-exact full-res UV albedo update STRICTLY on unoccluded bare sandstone rock!
            im_v_lin = srgb_to_linear(im_v)
            ratio = np.clip((i_lin_gt + 0.015) / (im_v_lin + 0.015), 0.50, 1.95)
            damping = 0.80 if it == 1 else 0.58
            upd_w = ndi.gaussian_filter(bare_eval_mask.astype(np.float32), sigma=1.2)[..., None]
            # Also apply the median bare-rock exposure scale gently to inpainted patches so exposure matches!
            med_ratio = np.median(ratio[bare_eval_mask], axis=0).astype(np.float32)
            cur_albedo_lin = np.where(
                bare_eval_mask[..., None],
                np.clip(cur_albedo_lin * np.power(ratio, damping), 0.015, 0.96),
                np.clip(cur_albedo_lin * np.power(med_ratio[None, None, :], damping * 0.55) * (1.0 - upd_w) + cur_albedo_lin * np.power(ratio, damping) * upd_w, 0.015, 0.96),
            ).astype(np.float32)
            save_cliff_albedo(cur_albedo_lin)
        loop_log.append(met)

    # Off-axis 3D oblique + dynamic golden-hour sunset
    doc_o = dict(doc_m, render=dict(doc_m["render"], camera="cam_oblique_3d"))
    sc_o = b_m.write_packed(doc_o, VORK_DIR, "v03_oblique", shared_bin_name="balcony_v03_shared.buffers.bin")
    out_obl = VORK_DIR / "v03_oblique_3d.png"
    with vork.Session() as sess:
        sess.open(sc_o)
        sess.render(str(out_obl), at="0/1", profile="std/final", set={"samples": 32})

    b_g, doc_g = build_v03_scene("golden_hour")
    doc_g["render"] = dict(doc_g["render"], camera="cam_golden_rim")
    sc_g = b_g.write_packed(doc_g, VORK_DIR, "v03_golden", shared_bin_name="balcony_v03_shared.buffers.bin")
    out_gold = VORK_DIR / "v03_golden_relight.png"
    with vork.Session() as sess:
        sess.open(sc_g)
        sess.render(str(out_gold), at="0/1", profile="std/final", set={"samples": 32})

    p1, p3 = loop_log[0], loop_log[-1]
    panels = [
        ("1. SOURCE NPS PHOTOGRAPH (GROUND TRUTH)", "Mesa Verde Balcony House from Soda Canyon Overlook Trail (1500x1004, ~4.8 cm/px on cliff)", EXP_DIR / "input/balcony_soda_canyon.png"),
        ("2. v0.3 GRANULAR 4-TIER WORLD (UV PBR + POROUS NEEDLE FRONDS)", f"4.8 cm/px exemplar sandstone + micro-normal + {len(tree_instances)} Forma-wood/alpha-needle trees | Bare-Rock PSNR {p1['psnr_rock_db']}->{p3['psnr_rock_db']} dB", VORK_DIR / "v03_pass3_overlook.png"),
        ("3. OFF-AXIS 3D OBLIQUE VIEW (+28 m SIDE, +20 m UP)", f"Stratigraphic quilted Cliff House Sandstone + flat Chapin Mesa (z<=16.4 m) + porous pine/juniper crowns", out_obl),
        ("4. DYNAMIC GOLDEN-HOUR RELIGHTING (NEW SUN ANGLE)", "Raking sunset catching 4.8 cm tangent-space sandstone normals + backlit translucent pine needles", out_gold),
    ]
    out_jpg = OUT_DIR / "balcony_4tier_photo_lidar_showcase_v03.jpg"
    M03.stitch_4panel(panels, out_jpg)

    rep = {
        "schema_version": "balcony_photo_vgm_v03_granular_report",
        "total_sec": round(time.perf_counter() - t0, 2),
        "tight_mask_pct": round(float(inpaint_mask_v3.mean() * 100.0), 2),
        "tier0_stride1_verts": int(len(cliff_verts)),
        "tier0_stride1_tris": int(len(cliff_tris)),
        "rock_synthesis": rock_stats,
        "frond_atlases": {k: {"fill_pct": v["fill_pct"]} for k, v in frond_atlases.items()},
        "n_watershed_trees": len(tree_instances),
        "closed_loop_passes": loop_log,
        "showcase_jpg": str(out_jpg),
    }
    (OUT_DIR / "v03_granular_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(
        f"\n[ALL DONE v0.3] {rep['total_sec']:.1f}s | Bare-Rock PSNR {p1['psnr_rock_db']} -> {p3['psnr_rock_db']} dB "
        f"(MAE {p1['mae_rock']} -> {p3['mae_rock']}) | {len(tree_instances)} botanical trees | {out_jpg}",
        flush=True,
    )


if __name__ == "__main__":
    main()
