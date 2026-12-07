"""Subject-agnostic deterministic color-bit canvas, spray-paint pixel-art engine,
photo-to-pixel-art converter, 3D ray/Cartesian depth canvas & ASCII blowup compiler,
and 2D/3D pixel ripple/particle animator for VGM3 (`.vgm_macro`) + `vgm_rt`.

Zero site- or project-specific logic. Bit-exact `.vgmc` and `SplitMix64` parity
with `tools/vgm_rt/include/vgm_rt_canvas.hpp`.
"""

from __future__ import annotations

import ctypes
import heapq
import math
import struct
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageFont

from . import photo_sensor as PHOTO
from . import vgm_engine as VGM

_VGM_RT_NATIVE_LIB: ctypes.CDLL | None = None
_VGM_RT_NATIVE_PROBED: bool = False


def _get_vgm_rt_native() -> ctypes.CDLL | None:
    """Lazily load `tools/vgm/libvgm2_native.so` C ABI bridge if compiled (pure-Python fallback if absent)."""
    global _VGM_RT_NATIVE_LIB, _VGM_RT_NATIVE_PROBED
    if _VGM_RT_NATIVE_PROBED:
        return _VGM_RT_NATIVE_LIB
    _VGM_RT_NATIVE_PROBED = True
    so_path = Path(__file__).resolve().parent.parent / "tools" / "vgm" / "libvgm2_native.so"
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.vgm_rt_meijster_l2_edt_sq_c.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.vgm_rt_meijster_l2_edt_sq_c.restype = None

        lib.vgm_rt_jacobi_poisson_dome_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
        ]
        lib.vgm_rt_jacobi_poisson_dome_c.restype = None

        lib.vgm_rt_mutual_knn_overlap_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32,
        ]
        lib.vgm_rt_mutual_knn_overlap_c.restype = ctypes.c_double

        lib.vgm_rt_inpaint_harmonic_rgb8_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.vgm_rt_inpaint_harmonic_rgb8_c.restype = None

        lib.vgm_rt_emit_adaptive_atoms_c.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
        ]
        lib.vgm_rt_emit_adaptive_atoms_c.restype = ctypes.c_uint32

        lib.vgm_rt_render_atom_field_c.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.vgm_rt_render_atom_field_c.restype = None

        lib.vgm_rt_draw_hud_bar_c.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_uint32,
        ]
        lib.vgm_rt_draw_hud_bar_c.restype = None

        lib.vgm_rt_guided_filter_rgb8_c.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.vgm_rt_guided_filter_rgb8_c.restype = None

        lib.vgm_rt_salience_bgr555_contract_c.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.vgm_rt_salience_bgr555_contract_c.restype = None

        lib.vgm_rt_bgr555_lut_map_c.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        lib.vgm_rt_bgr555_lut_map_c.restype = None

        _VGM_RT_NATIVE_LIB = lib
    except (OSError, AttributeError):
        _VGM_RT_NATIVE_LIB = None
    return _VGM_RT_NATIVE_LIB


class _AdaptiveAtomConfigC(ctypes.Structure):
    _fields_ = [
        ("t1_sal_thresh", ctypes.c_uint8),
        ("t2_sal_thresh", ctypes.c_uint8),
        ("t3_sal_thresh", ctypes.c_uint8),
        ("hero_subpx_thresh", ctypes.c_uint8),
        ("bg_subpx_thresh", ctypes.c_uint8),
        ("emit_inpaint_bg", ctypes.c_uint8),
        ("emit_cliff_backdrop", ctypes.c_uint8),
        ("pad0", ctypes.c_uint8),
        ("depth_cliff_thresh_m", ctypes.c_float),
        ("depth_cliff_lip_scale", ctypes.c_float),
        ("seed", ctypes.c_uint64),
    ]


class _AdaptiveAtomCountsC(ctypes.Structure):
    _fields_ = [
        ("total_atoms", ctypes.c_uint32),
        ("tier0_macro", ctypes.c_uint32),
        ("tier1_med", ctypes.c_uint32),
        ("tier2_edge", ctypes.c_uint32),
        ("tier3_native", ctypes.c_uint32),
        ("tier3_subpx", ctypes.c_uint32),
        ("hero_atoms", ctypes.c_uint32),
        ("backdrop_atoms", ctypes.c_uint32),
    ]


class _AtomRenderParamsC(ctypes.Structure):
    _fields_ = [
        ("out_w", ctypes.c_uint32),
        ("out_h", ctypes.c_uint32),
        ("fov_h_deg", ctypes.c_float),
        ("ref_cam_y", ctypes.c_float),
        ("yaw_deg", ctypes.c_float),
        ("pitch_deg", ctypes.c_float),
        ("zoom", ctypes.c_float),
        ("hero_active", ctypes.c_float),
        ("artic_phase", ctypes.c_float),
        ("artic_amp", ctypes.c_float),
        ("heave_z", ctypes.c_float),
        ("glide_y", ctypes.c_float),
        ("hero_pivot_u", ctypes.c_float),
        ("hero_pivot_v", ctypes.c_float),
        ("hero_pivot_z", ctypes.c_float),
        ("explode_t", ctypes.c_float),
        ("hero_explode_mul", ctypes.c_float),
        ("bg_explode_mul", ctypes.c_float),
        ("sing_t", ctypes.c_float),
        ("sing_u", ctypes.c_float),
        ("sing_v", ctypes.c_float),
        ("sing_z", ctypes.c_float),
        ("bang_flash", ctypes.c_float),
        ("pix_stage", ctypes.c_float),
        ("restore_t", ctypes.c_float),
        ("scan_u", ctypes.c_float),
        ("wave_time_s", ctypes.c_float),
        ("ground_wave_v", ctypes.c_float),
        ("max_splat_half_px", ctypes.c_float),
        ("near_cull_z", ctypes.c_float),
        ("flash_dome_radius_m", ctypes.c_float),
        ("flash_engulf_t", ctypes.c_float),
        ("bg_rgb", ctypes.c_uint8 * 3),
        ("draw_hud", ctypes.c_uint8),
        ("hud_text", ctypes.c_char * 192),
    ]


VGM_ADAPTIVE_ATOM_DTYPE = np.dtype(
    [
        ("u0", "<f4"), ("v0", "<f4"), ("half_w", "<f4"), ("half_h", "<f4"), ("z_m", "<f4"), ("aux_f", "<f4"),
        ("tier", "u1"), ("layer_id", "u1"), ("group_sign", "i1"), ("cluster_id", "u1"), ("i8_hash", "u1"), ("salience", "u1"),
        ("rgb_hd", "u1", (3,)), ("rgb_t1", "u1", (3,)), ("rgb_t2", "u1", (3,)), ("rgb_t3", "u1", (3,)), ("pad", "u1", (2,)),
    ],
    align=False,
)
assert VGM_ADAPTIVE_ATOM_DTYPE.itemsize == 44

__all__ = [
    "BAYER_4X4",
    "DEFAULT_PALETTE_16",
    "PixelBitCanvas",
    "ascii_glyph_8x8",
    "canvas_cell_hash",
    "default_palette_rgba8",
    "photo_to_pixel_art",
    "quadruple_subpixel_ripple",
    "rasterize_ascii_grid",
    "assign_depth_field",
    "project_canvas_to_3d",
    "build_blowup_mesh_arrays",
    "compile_depth_canvas_to_vgm",
    "bake_canvas_to_heightfield_vmh1",
    "animate_3d_pixel_ripple",
    "eval_cartesian_fx_grid",
    "render_blowup_preview_image",
    "make_pixel_canvas_shader_gdshader",
    "make_coherent_cluster_blowup_gdshader",
    "morton2d",
    "build_morton_pyramid",
    "morton_pyramid_hash",
    "compute_integer_structure_tensor",
    "build_anisotropic_quadtree",
    "hash_quadtree_leaves",
    "compile_anisotropic_depth_canvas",
    "coalesce_coherent_clusters",
    "step_causal_cluster_wave",
    "pack_cluster_bank_4kb",
    "cluster_bank_state_hash",
    "quantize_snes_bgr555",
    "meijster_l2_edt_sq",
    "hash_l2_edt_sq",
    "extract_foreground_support",
    "synthesize_silhouette_relief_depth",
    "salience_guided_quantize",
    "render_projective_quads_image",
    "sanitize_bitmap_label",
    "load_label_font",
    "morton2d_decode",
    "cluster_palette_masks",
    "match_coherent_clusters",
    "diff_vgmc_keyframes",
    "apply_vgmc_delta",
    "step_predictive_matrix_morph",
    "compile_animated_diorama_set",
    "render_diorama_frame",
    "integer_gram_cka",
    "mutual_knn_overlap",
    "homotopy_fission_and_sediment",
    "atan2_q10_axis_delta",
    "cos_sin_q14",
    "inpaint_occluded_carrier",
    "inscribed_orbit_zoom",
    "inscribed_orbit_zoom_3d",
    "classify_sky_apertures",
    "clamp_particle_half_px",
    "evaluate_compilation_granularity_and_quality",
    "smooth_world_depth_seams",
    "flatten_photo_for_pixel_art",
    "build_bgr555_fidelity_ladder",
    "fit_bitmap_label",
    "draw_bitmap_hud_bar",
    "emit_structure_adaptive_atoms",
    "render_atom_field_rgb24",
    "VGM_ADAPTIVE_ATOM_DTYPE",
]

# 4x4 Ordered Bayer dither matrix normalized to (v + 0.5) / 16.0
BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    + np.float32(0.5)
) * np.float32(1.0 / 16.0)

DEFAULT_PALETTE_16 = np.array(
    [
        [14, 16, 24, 255],
        [46, 62, 82, 255],
        [98, 122, 146, 255],
        [236, 232, 214, 255],
        [232, 76, 61, 255],
        [244, 158, 44, 255],
        [248, 224, 78, 255],
        [86, 198, 112, 255],
        [42, 168, 188, 255],
        [64, 118, 224, 255],
        [152, 86, 226, 255],
        [228, 92, 174, 255],
        [146, 88, 52, 255],
        [194, 154, 116, 255],
        [32, 92, 74, 255],
        [255, 255, 255, 255],
    ],
    dtype=np.uint8,
)

# Matching deterministic 8x8 ASCII ROM (MSB = leftmost pixel)
_ASCII_ROM: dict[str, tuple[int, ...]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00),
    '"': (0x66, 0x66, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00),
    "#": (0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x00, 0x00),
    "$": (0x18, 0x3E, 0x58, 0x3C, 0x1A, 0x7C, 0x18, 0x00),
    "%": (0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00),
    "&": (0x38, 0x44, 0x38, 0x72, 0x4C, 0x4C, 0x36, 0x00),
    "'": (0x18, 0x18, 0x10, 0x00, 0x00, 0x00, 0x00, 0x00),
    "(": (0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00),
    ")": (0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00),
    "*": (0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00),
    "+": (0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30, 0x00),
    "-": (0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00),
    "/": (0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x00, 0x00),
    "0": (0x3C, 0x66, 0x6E, 0x76, 0x66, 0x66, 0x3C, 0x00),
    "1": (0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00),
    "2": (0x3C, 0x66, 0x06, 0x1C, 0x30, 0x60, 0x7E, 0x00),
    "3": (0x3C, 0x66, 0x06, 0x1C, 0x06, 0x66, 0x3C, 0x00),
    "4": (0x0C, 0x1C, 0x3C, 0x6C, 0x7E, 0x0C, 0x0C, 0x00),
    "5": (0x7E, 0x60, 0x7C, 0x06, 0x06, 0x66, 0x3C, 0x00),
    "6": (0x3C, 0x60, 0x7C, 0x66, 0x66, 0x66, 0x3C, 0x00),
    "7": (0x7E, 0x06, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00),
    "8": (0x3C, 0x66, 0x66, 0x3C, 0x66, 0x66, 0x3C, 0x00),
    "9": (0x3C, 0x66, 0x66, 0x3E, 0x06, 0x0C, 0x38, 0x00),
    ":": (0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00),
    ";": (0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00),
    "<": (0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00),
    "=": (0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00),
    ">": (0x30, 0x18, 0x0C, 0x06, 0x0C, 0x18, 0x30, 0x00),
    "?": (0x3C, 0x66, 0x06, 0x1C, 0x18, 0x00, 0x18, 0x00),
    "@": (0x3C, 0x66, 0x6E, 0x6A, 0x6E, 0x60, 0x3C, 0x00),
    "A": (0x18, 0x3C, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x00),
    "B": (0x7C, 0x66, 0x66, 0x7C, 0x66, 0x66, 0x7C, 0x00),
    "C": (0x3C, 0x66, 0x60, 0x60, 0x60, 0x66, 0x3C, 0x00),
    "D": (0x78, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0x78, 0x00),
    "E": (0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x7E, 0x00),
    "F": (0x7E, 0x60, 0x60, 0x78, 0x60, 0x60, 0x60, 0x00),
    "G": (0x3C, 0x66, 0x60, 0x6E, 0x66, 0x66, 0x3E, 0x00),
    "H": (0x66, 0x66, 0x66, 0x7E, 0x66, 0x66, 0x66, 0x00),
    "I": (0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00),
    "J": (0x1E, 0x0C, 0x0C, 0x0C, 0x6C, 0x6C, 0x38, 0x00),
    "K": (0x66, 0x6C, 0x78, 0x70, 0x78, 0x6C, 0x66, 0x00),
    "L": (0x60, 0x60, 0x60, 0x60, 0x60, 0x60, 0x7E, 0x00),
    "M": (0x63, 0x77, 0x7F, 0x6B, 0x63, 0x63, 0x63, 0x00),
    "N": (0x66, 0x76, 0x7E, 0x7E, 0x6E, 0x66, 0x66, 0x00),
    "O": (0x3C, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00),
    "P": (0x7C, 0x66, 0x66, 0x7C, 0x60, 0x60, 0x60, 0x00),
    "Q": (0x3C, 0x66, 0x66, 0x66, 0x6A, 0x6C, 0x36, 0x00),
    "R": (0x7C, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0x66, 0x00),
    "S": (0x3C, 0x66, 0x60, 0x3C, 0x06, 0x66, 0x3C, 0x00),
    "T": (0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00),
    "U": (0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x00),
    "V": (0x66, 0x66, 0x66, 0x66, 0x66, 0x3C, 0x18, 0x00),
    "W": (0x63, 0x63, 0x63, 0x6B, 0x7F, 0x77, 0x63, 0x00),
    "X": (0x66, 0x66, 0x3C, 0x18, 0x3C, 0x66, 0x66, 0x00),
    "Y": (0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x18, 0x00),
    "Z": (0x7E, 0x06, 0x0C, 0x18, 0x30, 0x60, 0x7E, 0x00),
    "[": (0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00),
    "\\": (0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00),
    "]": (0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00),
    "^": (0x18, 0x3C, 0x66, 0x00, 0x00, 0x00, 0x00, 0x00),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00),
    "|": (0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00),
    "~": (0x00, 0x36, 0x6C, 0x00, 0x00, 0x00, 0x00, 0x00),
}
_ASCII_FALLBACK = (0x7E, 0x42, 0x5A, 0x5A, 0x5A, 0x42, 0x7E, 0x00)


def ascii_glyph_8x8(ch: str) -> np.ndarray:
    """Return an `(8, 8)` boolean bitmap for ASCII character `ch` (matches C++20 ROM)."""
    c = ch[0].upper() if ch else " "
    rows = _ASCII_ROM.get(c, _ASCII_FALLBACK)
    bits = np.zeros((8, 8), dtype=bool)
    for y, row in enumerate(rows):
        for x in range(8):
            bits[y, x] = ((row >> (7 - x)) & 1) != 0
    return bits


def default_palette_rgba8(bpp: int = 8) -> np.ndarray:
    """Return default RGBA8 palette (`(16,4)` for 4bpp or `(256,4)` for 8bpp), matching C++20."""
    n = 16 if bpp == 4 else 256
    pal = np.zeros((n, 4), dtype=np.uint8)
    pal[:16] = DEFAULT_PALETTE_16
    if n > 16:
        idx = np.arange(16, 256, dtype=np.uint32)
        pal[16:, 0] = (((idx >> 5) & 7) * 255 // 7).astype(np.uint8)
        pal[16:, 1] = (((idx >> 2) & 7) * 255 // 7).astype(np.uint8)
        pal[16:, 2] = ((idx & 3) * 255 // 3).astype(np.uint8)
        pal[16:, 3] = 255
    return pal


def _splitmix64_vec(z: np.ndarray) -> np.ndarray:
    """Exact uint64 SplitMix64 avalanche matching `vgm_rt::SplitMix64::mix`."""
    with np.errstate(over="ignore"):
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def _trunc_div_i64(a: int, b: int) -> int:
    """Exact C++20 signed integer division truncating toward zero (zero float precision loss)."""
    ai = int(a)
    bi = int(b)
    if bi == 0:
        raise ZeroDivisionError("integer division by zero")
    q = abs(ai) // abs(bi)
    return -q if (ai < 0) ^ (bi < 0) else q


def _trunc_div_np(a: np.ndarray, b: int) -> np.ndarray:
    """Vectorized C++20 signed integer division truncating toward zero for positive divisor `b`."""
    arr = np.asarray(a, dtype=np.int64)
    bi = int(b)
    if bi <= 0:
        raise ValueError(f"Expected positive divisor, got {b}")
    return np.where(arr >= 0, arr // bi, -((-arr) // bi))


def canvas_cell_hash(
    seed: int,
    ix: np.ndarray | int,
    iy: np.ndarray | int,
    stroke_id: int,
) -> np.ndarray:
    """Bit-exact vectorized cell hash matching `vgm_rt::canvas_cell_hash`."""
    with np.errstate(over="ignore"):
        s = np.uint64(seed & 0xFFFFFFFFFFFFFFFF)
        x = np.asarray(ix, dtype=np.uint64)
        y = np.asarray(iy, dtype=np.uint64)
        st = np.uint64(stroke_id & 0xFFFFFFFF)
        key = (
            s
            ^ (x * np.uint64(0x9E3779B97F4A7C15))
            ^ (y * np.uint64(0xBF58476D1CE4E5B9))
            ^ (st * np.uint64(0x94D049BB133111EB))
        )
        return _splitmix64_vec(key)


def _hash_to_f01(h: np.ndarray) -> np.ndarray:
    return (h >> np.uint64(40)).astype(np.float32) * np.float32(1.0 / 16777216.0)


def _pack_bits(indices: np.ndarray, bpp: int) -> bytes:
    flat = np.ascontiguousarray(indices.reshape(-1), dtype=np.uint8)
    if bpp == 8:
        return flat.tobytes()
    flat4 = flat & np.uint8(0x0F)
    if len(flat4) & 1:
        flat4 = np.concatenate([flat4, np.zeros(1, dtype=np.uint8)])
    packed = flat4[0::2] | (flat4[1::2] << np.uint8(4))
    return packed.tobytes()


def _unpack_bits(raw: bytes, width: int, height: int, bpp: int) -> np.ndarray:
    npix = width * height
    arr = np.frombuffer(raw, dtype=np.uint8)
    if bpp == 8:
        return arr[:npix].reshape(height, width).copy()
    lo = arr & np.uint8(0x0F)
    hi = (arr >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty(len(arr) * 2, dtype=np.uint8)
    out[0::2] = lo
    out[1::2] = hi
    return out[:npix].reshape(height, width).copy()


def _fnv1a_state_hash(
    width: int,
    height: int,
    bpp: int,
    origin_x: float,
    origin_y: float,
    pixel_size_m: float,
    seed: int,
    palette: np.ndarray,
    packed_bytes: bytes,
    depth: np.ndarray | None,
) -> int:
    """Exact bit-for-bit match with `vgm_rt::PixelCanvas::state_hash()`."""
    MASK = 0xFFFFFFFFFFFFFFFF
    PRIME = 0x00000100000001B3
    h = 0xCBF29CE484222325

    def mix64(z: int) -> int:
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return (z ^ (z >> 31)) & MASK

    def feed_u8(v: int) -> None:
        nonlocal h
        h = ((h ^ (v & 0xFF)) * PRIME) & MASK

    def feed_u32(v: int) -> None:
        nonlocal h
        h = ((h ^ (v & 0xFFFFFFFF)) * PRIME) & MASK
        h = (h ^ (h >> 29)) & MASK

    def feed_u64(v: int) -> None:
        nonlocal h
        h = ((h ^ mix64(v & MASK)) * PRIME) & MASK
        h = (h ^ (h >> 31)) & MASK

    def feed_f32(v: float) -> None:
        fv = float(np.float32(v))
        if fv == 0.0:
            bits = 0
        elif math.isnan(fv):
            bits = 0x7FC00000
        else:
            bits = struct.unpack("<I", struct.pack("<f", fv))[0]
        feed_u32(bits)

    def feed_bytes(b: bytes) -> None:
        nonlocal h
        for byte in b:
            h = ((h ^ byte) * PRIME) & MASK

    feed_u32(width)
    feed_u32(height)
    feed_u8(bpp)
    feed_f32(origin_x)
    feed_f32(origin_y)
    feed_f32(pixel_size_m)
    feed_u64(seed)
    pal_n = 16 if bpp == 4 else 256
    pal_bytes = np.ascontiguousarray(palette[:pal_n], dtype=np.uint8).tobytes()
    feed_bytes(pal_bytes)
    feed_bytes(packed_bytes)
    if depth is not None:
        for val in np.ascontiguousarray(depth.reshape(-1), dtype=np.float32):
            feed_f32(float(val))
    return mix64(h)


@dataclass
class PixelBitCanvas:
    """Deterministic bit-packed 4-bit (16-color) or 8-bit (256-color) world-grid pixel canvas."""

    width: int
    height: int
    bpp: int = 4
    origin_x: float = 0.0
    origin_y: float = 0.0
    pixel_size_m: float = 0.0625
    seed: int = 0x517CC1B727220A95
    indices: np.ndarray | None = None
    palette: np.ndarray | None = None
    depth: np.ndarray | None = None
    depth_scale_q: float = 100.0

    def __post_init__(self) -> None:
        if self.bpp not in (4, 8):
            raise ValueError(f"Unsupported bpp={self.bpp}; expected 4 or 8")
        if self.indices is None:
            self.indices = np.zeros((self.height, self.width), dtype=np.uint8)
        else:
            self.indices = np.ascontiguousarray(self.indices, dtype=np.uint8).reshape(self.height, self.width)
        if self.bpp == 4:
            self.indices &= np.uint8(0x0F)
        if self.palette is None:
            self.palette = default_palette_rgba8(self.bpp)
        else:
            p = np.asarray(self.palette, dtype=np.uint8)
            pal_n = 16 if self.bpp == 4 else 256
            full = default_palette_rgba8(self.bpp)
            if p.shape[1] == 3:
                full[: len(p), :3] = p[:pal_n]
                full[: len(p), 3] = 255
            else:
                full[: len(p)] = p[:pal_n]
            self.palette = full
        if self.depth is not None:
            self.depth = np.ascontiguousarray(self.depth, dtype=np.float32).reshape(self.height, self.width)

    @property
    def packed_bytes_len(self) -> int:
        npix = self.width * self.height
        return (npix + 1) // 2 if self.bpp == 4 else npix

    def copy(self) -> "PixelBitCanvas":
        return PixelBitCanvas(
            width=self.width,
            height=self.height,
            bpp=self.bpp,
            origin_x=self.origin_x,
            origin_y=self.origin_y,
            pixel_size_m=self.pixel_size_m,
            seed=self.seed,
            indices=self.indices.copy(),
            palette=self.palette.copy(),
            depth=None if self.depth is None else self.depth.copy(),
            depth_scale_q=float(self.depth_scale_q),
        )

    def clear(self, color_idx: int = 0, depth_val: float | None = None) -> None:
        mask = 0x0F if self.bpp == 4 else 0xFF
        self.indices.fill(np.uint8(color_idx & mask))
        if depth_val is not None:
            if self.depth is None:
                self.depth = np.full((self.height, self.width), np.float32(depth_val), dtype=np.float32)
            else:
                self.depth.fill(np.float32(depth_val))

    def to_rgba8(self) -> np.ndarray:
        return self.palette[self.indices]

    def to_rgb_f32(self) -> np.ndarray:
        return self.palette[self.indices, :3].astype(np.float32) * np.float32(1.0 / 255.0)

    def save_png(self, path: str | Path, *, upscale: int = 1) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(self.to_rgba8(), mode="RGBA")
        if upscale > 1:
            img = img.resize((self.width * upscale, self.height * upscale), Image.Resampling.NEAREST)
        img.save(p)
        return p

    def state_hash(self) -> int:
        packed = _pack_bits(self.indices, self.bpp)
        return _fnv1a_state_hash(
            self.width,
            self.height,
            self.bpp,
            self.origin_x,
            self.origin_y,
            self.pixel_size_m,
            self.seed,
            self.palette,
            packed,
            self.depth,
        )

    def save_vgmc(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        packed = _pack_bits(self.indices, self.bpp)
        pal_n = 16 if self.bpp == 4 else 256
        flags = 1 if self.depth is not None else 0
        sh = _fnv1a_state_hash(
            self.width,
            self.height,
            self.bpp,
            self.origin_x,
            self.origin_y,
            self.pixel_size_m,
            self.seed,
            self.palette,
            packed,
            self.depth,
        )
        dq = float(self.depth_scale_q)
        dq_hdr = 0.0 if (not math.isfinite(dq) or dq <= 0.0 or abs(dq - 100.0) < 1e-6) else dq
        hdr = struct.pack(
            "<4sIIIBBHfffQQf12s",
            b"VGMC",
            1,
            self.width,
            self.height,
            self.bpp,
            flags,
            pal_n,
            float(self.origin_x),
            float(self.origin_y),
            float(self.pixel_size_m),
            int(self.seed) & 0xFFFFFFFFFFFFFFFF,
            int(sh) & 0xFFFFFFFFFFFFFFFF,
            dq_hdr,
            b"\x00" * 12,
        )
        with p.open("wb") as f:
            f.write(hdr)
            f.write(np.ascontiguousarray(self.palette[:pal_n], dtype=np.uint8).tobytes())
            f.write(packed)
            if self.depth is not None:
                f.write(np.ascontiguousarray(self.depth, dtype=np.float32).tobytes())
        return p

    @classmethod
    def load_vgmc(cls, path: str | Path) -> "PixelBitCanvas":
        p = Path(path)
        raw = p.read_bytes()
        magic, ver, w, h, bpp, flags, pal_n, ox, oy, psize, seed, _sh, dq_hdr, _pad = struct.unpack(
            "<4sIIIBBHfffQQf12s", raw[:64]
        )
        if magic != b"VGMC" or ver != 1:
            raise ValueError(f"Invalid VGMC file: {p}")
        depth_scale_q = 100.0 if (not math.isfinite(dq_hdr) or dq_hdr <= 0.0) else float(dq_hdr)
        off = 64
        pal = np.frombuffer(raw, dtype=np.uint8, count=pal_n * 4, offset=off).reshape(pal_n, 4).copy()
        off += pal_n * 4
        npix = w * h
        pbytes = (npix + 1) // 2 if bpp == 4 else npix
        idx = _unpack_bits(raw[off : off + pbytes], w, h, bpp)
        off += pbytes
        depth = None
        if flags & 1:
            depth = np.frombuffer(raw, dtype=np.float32, count=npix, offset=off).reshape(h, w).copy()
        return cls(
            width=w,
            height=h,
            bpp=bpp,
            origin_x=ox,
            origin_y=oy,
            pixel_size_m=psize,
            seed=seed,
            indices=idx,
            palette=pal,
            depth=depth,
            depth_scale_q=depth_scale_q,
        )

    def _apply_spray_mask(
        self,
        ix: np.ndarray,
        iy: np.ndarray,
        prob: np.ndarray,
        color_idx: int | tuple[int, int],
        stroke_id: int,
        bayer_mix: float = 0.25,
    ) -> int:
        """Apply bit-exact deterministic spray probability mask (supports bounded palette range `(lo, hi)`)."""
        bmix = float(np.clip(bayer_mix, 0.0, 1.0))
        h = canvas_cell_hash(self.seed, ix, iy, stroke_id)
        urand = _hash_to_f01(h)
        ubayer = BAYER_4X4[iy & 3, ix & 3]
        thresh = urand * np.float32(1.0 - bmix) + ubayer * np.float32(bmix)
        hit = prob > thresh
        if not np.any(hit):
            return 0
        hx, hy = ix[hit], iy[hit]
        mask = 0x0F if self.bpp == 4 else 0xFF
        if isinstance(color_idx, tuple):
            lo, hi = int(color_idx[0]) & mask, int(color_idx[1]) & mask
            span = max(1, hi - lo + 1)
            h2 = _splitmix64_vec(h[hit] ^ np.uint64(0xD6E8FEB86659FD93))
            cols = (lo + (h2 % np.uint64(span))).astype(np.uint8)
            self.indices[hy, hx] = cols
        else:
            self.indices[hy, hx] = np.uint8(int(color_idx) & mask)
        return int(len(hx))

    def spray_disc(
        self,
        cx_px: float,
        cy_px: float,
        radius_px: float,
        color_idx: int | tuple[int, int],
        *,
        stroke_id: int = 1,
        density: float = 0.85,
        falloff: float = 1.6,
        bayer_mix: float = 0.25,
        geom_mask: np.ndarray | None = None,
    ) -> int:
        """Deterministic radial spray-paint disc (optional bounded color-bit range `(lo, hi)`)."""
        if radius_px <= 0.0 or density <= 0.0:
            return 0
        x0 = max(0, int(math.floor(cx_px - radius_px)))
        y0 = max(0, int(math.floor(cy_px - radius_px)))
        x1 = min(self.width - 1, int(math.floor(cx_px + radius_px)) + 1)
        y1 = min(self.height - 1, int(math.floor(cy_px + radius_px)) + 1)
        if x0 > x1 or y0 > y1:
            return 0
        yy, xx = np.meshgrid(
            np.arange(y0, y1 + 1, dtype=np.int32),
            np.arange(x0, x1 + 1, dtype=np.int32),
            indexing="ij",
        )
        dx = (xx.astype(np.float32) + np.float32(0.5)) - np.float32(cx_px)
        dy = (yy.astype(np.float32) + np.float32(0.5)) - np.float32(cy_px)
        d = np.sqrt(dx * dx + dy * dy)
        inside = d < np.float32(radius_px)
        if not np.any(inside):
            return 0
        ix, iy = xx[inside], yy[inside]
        rnorm = d[inside] / np.float32(radius_px)
        prob = np.float32(np.clip(density, 0.0, 1.0)) * np.power(
            np.maximum(np.float32(0.0), np.float32(1.0) - rnorm),
            np.float32(max(0.25, falloff)),
        )
        if geom_mask is not None:
            prob *= np.clip(geom_mask[iy, ix].astype(np.float32), 0.0, 1.0)
        return self._apply_spray_mask(ix, iy, prob, color_idx, stroke_id, bayer_mix)

    def spray_stroke(
        self,
        x0_px: float,
        y0_px: float,
        x1_px: float,
        y1_px: float,
        radius_px: float,
        color_idx: int | tuple[int, int],
        *,
        stroke_id: int = 2,
        density: float = 0.85,
        falloff: float = 1.6,
        bayer_mix: float = 0.25,
        geom_mask: np.ndarray | None = None,
    ) -> int:
        """Deterministic capsule/line spray-paint stroke."""
        if radius_px <= 0.0 or density <= 0.0:
            return 0
        bx0 = max(0, int(math.floor(min(x0_px, x1_px) - radius_px)))
        by0 = max(0, int(math.floor(min(y0_px, y1_px) - radius_px)))
        bx1 = min(self.width - 1, int(math.floor(max(x0_px, x1_px) + radius_px)) + 1)
        by1 = min(self.height - 1, int(math.floor(max(y0_px, y1_px) + radius_px)) + 1)
        if bx0 > bx1 or by0 > by1:
            return 0
        yy, xx = np.meshgrid(
            np.arange(by0, by1 + 1, dtype=np.int32),
            np.arange(bx0, bx1 + 1, dtype=np.int32),
            indexing="ij",
        )
        px = xx.astype(np.float32) + np.float32(0.5)
        py = yy.astype(np.float32) + np.float32(0.5)
        sx, sy = np.float32(x1_px - x0_px), np.float32(y1_px - y0_px)
        slen2 = float(sx * sx + sy * sy)
        if slen2 > 1e-8:
            t = np.clip(((px - np.float32(x0_px)) * sx + (py - np.float32(y0_px)) * sy) / np.float32(slen2), 0.0, 1.0)
        else:
            t = np.zeros_like(px)
        dx = px - (np.float32(x0_px) + sx * t)
        dy = py - (np.float32(y0_px) + sy * t)
        d = np.sqrt(dx * dx + dy * dy)
        inside = d < np.float32(radius_px)
        if not np.any(inside):
            return 0
        ix, iy = xx[inside], yy[inside]
        rnorm = d[inside] / np.float32(radius_px)
        prob = np.float32(np.clip(density, 0.0, 1.0)) * np.power(
            np.maximum(np.float32(0.0), np.float32(1.0) - rnorm),
            np.float32(max(0.25, falloff)),
        )
        if geom_mask is not None:
            prob *= np.clip(geom_mask[iy, ix].astype(np.float32), 0.0, 1.0)
        return self._apply_spray_mask(ix, iy, prob, color_idx, stroke_id, bayer_mix)

    def spray_from_geometry(
        self,
        height_z: np.ndarray,
        *,
        boxes_2d: Sequence[tuple[float, float, float, float, float]] = (),
        cylinders_2d: Sequence[tuple[float, float, float]] = (),
        fill_color: int | tuple[int, int] = 1,
        contour_color: int | tuple[int, int] = 8,
        scarp_color: int | tuple[int, int] = 2,
        rim_color: int | tuple[int, int] = 4,
        contour_interval_m: float = 1.5,
        contour_band_m: float = 0.22,
        scarp_nz_thresh: float = 0.78,
        rim_width_m: float = 1.1,
        density: float = 0.82,
        bayer_mix: float = 0.30,
        stroke_base_id: int = 100,
    ) -> dict[str, int]:
        """Deterministically spray-paint color bits from a Cartesian heightfield + OBB/Cylinder stencils.

        `boxes_2d`: sequence of `(cx_m, cy_m, hx_m, hy_m, yaw_rad)`.
        `cylinders_2d`: sequence of `(cx_m, cy_m, radius_m)`.
        """
        Z = np.asarray(height_z, dtype=np.float32)
        if Z.shape != (self.height, self.width):
            # Nearest/bilinear resample heightfield onto canvas grid
            img_z = Image.fromarray(Z, mode="F").resize((self.width, self.height), Image.Resampling.BILINEAR)
            Z = np.asarray(img_z, dtype=np.float32)
        self.depth = Z.copy()

        dz_dy, dz_dx = np.gradient(Z, np.float32(self.pixel_size_m))
        nz = np.float32(1.0) / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + np.float32(1.0))

        yy, xx = np.meshgrid(
            np.arange(self.height, dtype=np.int32),
            np.arange(self.width, dtype=np.int32),
            indexing="ij",
        )
        ix_all, iy_all = xx.ravel(), yy.ravel()

        # 1) Base ground spray
        n_fill = self._apply_spray_mask(
            ix_all, iy_all,
            np.full(ix_all.shape, np.float32(density * 0.65), dtype=np.float32),
            fill_color, stroke_base_id + 0, bayer_mix,
        )

        # 2) Elevation contour bands
        cyc = Z / np.float32(max(1e-4, contour_interval_m))
        frac = np.abs(cyc - np.round(cyc)) * np.float32(contour_interval_m)
        cmask = frac < np.float32(contour_band_m)
        n_cont = 0
        if np.any(cmask):
            pc = np.float32(density) * (np.float32(1.0) - frac[cmask] / np.float32(contour_band_m))
            n_cont = self._apply_spray_mask(xx[cmask], yy[cmask], pc, contour_color, stroke_base_id + 1, bayer_mix)

        # 3) Steep scarp spray
        smask = nz < np.float32(scarp_nz_thresh)
        n_scarp = 0
        if np.any(smask):
            steep = np.clip((np.float32(scarp_nz_thresh) - nz[smask]) / np.float32(max(0.1, scarp_nz_thresh)), 0.0, 1.0)
            ps = np.float32(density) * (np.float32(0.4) + np.float32(0.6) * steep)
            n_scarp = self._apply_spray_mask(xx[smask], yy[smask], ps, scarp_color, stroke_base_id + 2, bayer_mix)

        # 4) Analytical OBB & Cylinder stencil SDF rim spray
        n_rim = 0
        if boxes_2d or cylinders_2d:
            wx = np.float32(self.origin_x) + (xx.astype(np.float32) + np.float32(0.5)) * np.float32(self.pixel_size_m)
            wy = np.float32(self.origin_y) + (yy.astype(np.float32) + np.float32(0.5)) * np.float32(self.pixel_size_m)
            sdf = np.full((self.height, self.width), np.float32(1e6), dtype=np.float32)
            for cx, cy, hx, hy, yaw in boxes_2d:
                c, s = np.float32(math.cos(yaw)), np.float32(math.sin(yaw))
                dx = wx - np.float32(cx)
                dy = wy - np.float32(cy)
                lx = np.abs(dx * c + dy * s) - np.float32(hx)
                ly = np.abs(-dx * s + dy * c) - np.float32(hy)
                out_d = np.sqrt(np.maximum(lx, 0.0) ** 2 + np.maximum(ly, 0.0) ** 2)
                in_d = np.minimum(np.maximum(lx, ly), 0.0)
                sdf = np.minimum(sdf, out_d + in_d)
            for cx, cy, rad in cylinders_2d:
                d_c = np.sqrt((wx - np.float32(cx)) ** 2 + (wy - np.float32(cy)) ** 2) - np.float32(rad)
                sdf = np.minimum(sdf, d_c)
            ad = np.abs(sdf)
            rmask = ad < np.float32(rim_width_m)
            if np.any(rmask):
                pr = np.float32(density) * (np.float32(1.0) - ad[rmask] / np.float32(max(1e-4, rim_width_m)))
                n_rim = self._apply_spray_mask(xx[rmask], yy[rmask], pr, rim_color, stroke_base_id + 3, bayer_mix)

        return {"fill": n_fill, "contours": n_cont, "scarps": n_scarp, "rims": n_rim}

    def stamp_ascii_text(
        self,
        x0_px: int,
        y0_px: int,
        text: str,
        *,
        scale: int = 1,
        fg_color_idx: int = 15,
        halo_color_idx: int = 8,
        halo_density: float = 0.0,
        stroke_id: int = 9000,
    ) -> int:
        """Stamp crisp 8x8 deterministic ASCII glyphs (+ optional spray overspray halo)."""
        sc = max(1, int(scale))
        adv = 8 * sc
        pen_x, pen_y = int(x0_px), int(y0_px)
        mask = 0x0F if self.bpp == 4 else 0xFF
        fg = np.uint8(fg_color_idx & mask)
        halo = np.uint8(halo_color_idx & mask)
        painted = 0

        for ch in text:
            if ch == "\n":
                pen_x = int(x0_px)
                pen_y += adv
                continue
            glyph = ascii_glyph_8x8(ch)
            gy_idx, gx_idx = np.nonzero(glyph)
            for gy, gx in zip(gy_idx.tolist(), gx_idx.tolist()):
                x_s = pen_x + gx * sc
                y_s = pen_y + gy * sc
                x_a, x_b = max(0, x_s), min(self.width, x_s + sc)
                y_a, y_b = max(0, y_s), min(self.height, y_s + sc)
                if x_a < x_b and y_a < y_b:
                    self.indices[y_a:y_b, x_a:x_b] = fg
                    painted += (x_b - x_a) * (y_b - y_a)
                if halo_density > 0.0:
                    cx = x_s + sc // 2
                    cy = y_s + sc // 2
                    hr = sc + 1
                    hx0, hx1 = max(0, cx - hr), min(self.width - 1, cx + hr)
                    hy0, hy1 = max(0, cy - hr), min(self.height - 1, cy + hr)
                    if hx0 <= hx1 and hy0 <= hy1:
                        yy, xx = np.meshgrid(
                            np.arange(hy0, hy1 + 1, dtype=np.int32),
                            np.arange(hx0, hx1 + 1, dtype=np.int32),
                            indexing="ij",
                        )
                        not_fg = self.indices[yy, xx] != fg
                        if np.any(not_fg):
                            qx, qy = xx[not_fg], yy[not_fg]
                            ur = _hash_to_f01(canvas_cell_hash(self.seed, qx, qy, stroke_id))
                            hit = ur < np.float32(halo_density)
                            if np.any(hit):
                                self.indices[qy[hit], qx[hit]] = halo
                                painted += int(np.sum(hit))
            pen_x += adv
        return painted

    def ripple_2d(
        self,
        center_x_px: float,
        center_y_px: float,
        time_s: float,
        *,
        amplitude_px: float = 5.0,
        wavelength_px: float = 28.0,
        speed_px_s: float = 42.0,
        decay_per_px: float = 0.004,
        depth_amp: float = 0.5,
        crest_palette_shift: bool = False,
    ) -> "PixelBitCanvas":
        """Create a deterministic 2D rippled frame of this canvas (for wave/particle animation)."""
        yy, xx = np.meshgrid(
            np.arange(self.height, dtype=np.float32),
            np.arange(self.width, dtype=np.float32),
            indexing="ij",
        )
        dx = (xx + np.float32(0.5)) - np.float32(center_x_px)
        dy = (yy + np.float32(0.5)) - np.float32(center_y_px)
        r = np.sqrt(dx * dx + dy * dy)
        k = np.float32(2.0 * math.pi / max(1.0, wavelength_px))
        omega = k * np.float32(speed_px_s)
        env = np.exp(-np.float32(max(0.0, decay_per_px)) * r)
        wave = np.sin(k * r - omega * np.float32(time_s)) * env
        inv_r = np.where(r > np.float32(1e-4), np.float32(1.0) / np.maximum(r, np.float32(1e-4)), np.float32(0.0))
        disp = np.float32(amplitude_px) * wave
        sx = np.clip(np.floor(xx - dx * inv_r * disp + np.float32(0.5)).astype(np.int32), 0, self.width - 1)
        sy = np.clip(np.floor(yy - dy * inv_r * disp + np.float32(0.5)).astype(np.int32), 0, self.height - 1)

        out_idx = self.indices[sy, sx].copy()
        if crest_palette_shift:
            pal_mod = 15 if self.bpp == 4 else 255
            crest = (out_idx != 0) & (wave > np.float32(0.55))
            out_idx[crest] = (1 + ((out_idx[crest].astype(np.uint32) + 1) % pal_mod)).astype(np.uint8)

        out_depth = None
        if self.depth is not None or depth_amp != 0.0:
            base_d = self.depth[sy, sx] if self.depth is not None else np.zeros((self.height, self.width), dtype=np.float32)
            out_depth = (base_d + np.float32(depth_amp) * wave).astype(np.float32)

        return PixelBitCanvas(
            width=self.width,
            height=self.height,
            bpp=self.bpp,
            origin_x=self.origin_x,
            origin_y=self.origin_y,
            pixel_size_m=self.pixel_size_m,
            seed=self.seed,
            indices=out_idx,
            palette=self.palette.copy(),
            depth=out_depth,
        )


def rasterize_ascii_grid(
    lines: Sequence[str] | str,
    *,
    scale: int = 1,
    padding_px: int = 4,
    bpp: int = 4,
    fg_color_idx: int = 15,
    bg_color_idx: int = 0,
    color_by_char: bool = True,
    halo_color_idx: int = 8,
    halo_density: float = 0.0,
    seed: int = 0x517CC1B727220A95,
) -> PixelBitCanvas:
    """Turn ASCII text or ASCII art into a crisp deterministic `PixelBitCanvas`."""
    row_list = lines.splitlines() if isinstance(lines, str) else list(lines)
    if not row_list:
        row_list = [" "]
    max_cols = max(len(r) for r in row_list)
    sc = max(1, int(scale))
    pad = max(0, int(padding_px))
    w = max_cols * 8 * sc + 2 * pad
    h = len(row_list) * 8 * sc + 2 * pad
    canvas = PixelBitCanvas(width=w, height=h, bpp=bpp, seed=seed)
    canvas.clear(bg_color_idx)
    pal_mod = 15 if bpp == 4 else 255
    for ri, row in enumerate(row_list):
        for ci, ch in enumerate(row):
            if ch == " ":
                continue
            col = (1 + (ord(ch) % pal_mod)) if color_by_char else fg_color_idx
            canvas.stamp_ascii_text(
                pad + ci * 8 * sc,
                pad + ri * 8 * sc,
                ch,
                scale=sc,
                fg_color_idx=col,
                halo_color_idx=halo_color_idx,
                halo_density=halo_density,
                stroke_id=9100 + ri * 131 + ci,
            )
    return canvas


def photo_to_pixel_art(
    image: str | Path | np.ndarray | Image.Image,
    *,
    target_width: int | None = None,
    target_height: int | None = None,
    pixel_density: float = 0.25,
    block_size: int | None = None,
    bpp: int = 4,
    n_colors: int | None = None,
    palette: str | np.ndarray = "auto",
    dither_strength: float = 0.35,
    spray_stipple: float = 0.0,
    ascii_ramp: str | None = None,
    seed: int = 0x517CC1B727220A95,
) -> dict[str, Any]:
    """Convert any photographic image into deterministic pixel art (and optional ASCII grid)
    with full control over pixel density, resolution, color bits, Bayer dithering & spray stipple.
    """
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            scale_u8 = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
            arr = np.clip(np.round(arr * scale_u8), 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr[..., :3], mode="RGB")

    src_w, src_h = pil_img.size
    if target_width is not None or target_height is not None:
        if target_width is not None and target_height is not None:
            gw, gh = max(1, int(target_width)), max(1, int(target_height))
        elif target_width is not None:
            gw = max(1, int(target_width))
            gh = max(1, int(round(src_h * (gw / max(1, src_w)))))
        else:
            gh = max(1, int(target_height))
            gw = max(1, int(round(src_w * (gh / max(1, src_h)))))
    elif block_size is not None and block_size > 0:
        gw = max(1, src_w // int(block_size))
        gh = max(1, src_h // int(block_size))
    else:
        dens = float(np.clip(pixel_density, 0.01, 1.0))
        gw = max(1, int(round(src_w * dens)))
        gh = max(1, int(round(src_h * dens)))

    # Box-filtered downscale prevents aliasing before discrete palette quantization
    small = pil_img.resize((gw, gh), Image.Resampling.BOX)
    rgb_f = np.asarray(small, dtype=np.float32)  # [0..255]

    max_k = 16 if bpp == 4 else 256
    k = max_k if n_colors is None else max(2, min(max_k, int(n_colors)))

    if isinstance(palette, np.ndarray):
        pal_rgb = np.asarray(palette, dtype=np.uint8)[:k, :3]
    elif palette == "default":
        pal_rgb = default_palette_rgba8(bpp)[:k, :3]
    elif palette == "rgb332":
        pal_rgb = default_palette_rgba8(8)[:k, :3]
    elif palette == "auto":
        # Deterministic median-cut palette directly from downscaled photo (no RNG jitter!)
        q_img = small.quantize(colors=k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        raw_pal = q_img.getpalette() or []
        pal_rgb = np.zeros((k, 3), dtype=np.uint8)
        n_avail = min(k, len(raw_pal) // 3)
        if n_avail > 0:
            pal_rgb[:n_avail] = np.asarray(raw_pal[: n_avail * 3], dtype=np.uint8).reshape(n_avail, 3)
        # Sort palette deterministically by luminance so palette index correlates cleanly with tone/depth!
        lum = 0.2126 * pal_rgb[:, 0] + 0.7152 * pal_rgb[:, 1] + 0.0722 * pal_rgb[:, 2]
        order = np.argsort(lum, kind="mergesort")
        pal_rgb = pal_rgb[order]
    else:
        raise ValueError(f"Unknown palette={palette!r}")

    # Deterministic ordered 4x4 Bayer dithering + optional bounded spray stipple before nearest-palette lookup
    yy, xx = np.meshgrid(np.arange(gh, dtype=np.int32), np.arange(gw, dtype=np.int32), indexing="ij")
    bayer_off = (BAYER_4X4[yy & 3, xx & 3] - np.float32(0.5)) * np.float32(48.0 * np.clip(dither_strength, 0.0, 1.0))
    work = rgb_f + bayer_off[..., None]
    if spray_stipple > 0.0:
        h = canvas_cell_hash(seed, xx, yy, 5050)
        jitter = (_hash_to_f01(h) - np.float32(0.5)) * np.float32(64.0 * np.clip(spray_stipple, 0.0, 1.0))
        work = work + jitter[..., None]
    work = np.clip(work, 0.0, 255.0)

    # Exact perceptual-weighted nearest palette match
    pal_f = pal_rgb.astype(np.float32)
    flat = work.reshape(-1, 3)
    w_rgb = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # Chunked distance matrix to stay low-memory on large grids (e.g. 2048x2048)
    idx_flat = np.empty(len(flat), dtype=np.uint8)
    chunk = 65536
    for s0 in range(0, len(flat), chunk):
        sub = flat[s0 : s0 + chunk]
        diff = sub[:, None, :] - pal_f[None, :, :]
        d2 = np.sum(diff * diff * w_rgb[None, None, :], axis=-1)
        idx_flat[s0 : s0 + chunk] = np.argmin(d2, axis=1).astype(np.uint8)

    pal_rgba = np.zeros((max_k, 4), dtype=np.uint8)
    pal_rgba[: len(pal_rgb), :3] = pal_rgb
    pal_rgba[: len(pal_rgb), 3] = 255
    canvas = PixelBitCanvas(
        width=gw,
        height=gh,
        bpp=bpp,
        seed=seed,
        indices=idx_flat.reshape(gh, gw),
        palette=pal_rgba,
    )

    ascii_lines: list[str] | None = None
    if ascii_ramp:
        ramp = str(ascii_ramp)
        lum01 = (0.2126 * rgb_f[..., 0] + 0.7152 * rgb_f[..., 1] + 0.0722 * rgb_f[..., 2]) / 255.0
        r_idx = np.clip(np.round(lum01 * (len(ramp) - 1)).astype(np.int32), 0, len(ramp) - 1)
        ascii_lines = ["".join(ramp[c] for c in row) for row in r_idx.tolist()]

    return {
        "canvas": canvas,
        "grid_shape": (gh, gw),
        "source_shape": (src_h, src_w),
        "palette_colors": int(len(pal_rgb)),
        "ascii_lines": ascii_lines,
        "state_hash": canvas.state_hash(),
    }


def quadruple_subpixel_ripple(
    canvas: PixelBitCanvas,
    *,
    gradient_strength: float = 0.24,
    ripple_amp_rgb: float = 0.055,
    ripple_wavelength_px: float = 22.0,
    ripple_phase: float = 0.65,
    depth_base_m: float = 8.0,
    depth_span_m: float = 7.0,
    subpixel_z_spread_m: float = 1.8,
    seed: int | None = None,
) -> dict[str, Any]:
    """Quadruple a canvas's pixel count (`W x H` -> `2W x 2H`, 4x pixels).

    In each 2x2 cell:
      - `(0, 0)` preserves the exact original pixel color.
      - The 3 newly created sub-pixels `(1, 0)`, `(0, 1)`, `(1, 1)` receive subtle
        rippled gradient shifts (neighbor-aware micro-gradient + sinusoidal ripple +
        bounded deterministic sub-pixel depth separation along the Z/ray axis).

    Returns RGB float32 `(2H, 2W, 3)`, an 8-bit quantized `PixelBitCanvas` (`2W x 2H`),
    and the per-sub-pixel depth map `depth_map (2H, 2W)` ready for pinhole-ray blowback
    (flat head-on, layered in 3D depth when rotated).
    """
    src_rgb = canvas.to_rgb_f32()  # (H, W, 3) in [0..1]
    h, w = src_rgb.shape[:2]
    s = canvas.seed if seed is None else int(seed)

    # Neighbor colors for smooth directional micro-gradients across the 3 new sub-pixels
    c_right = np.concatenate([src_rgb[:, 1:, :], src_rgb[:, -1:, :]], axis=1)
    c_down = np.concatenate([src_rgb[1:, :, :], src_rgb[-1:, :, :]], axis=0)
    c_diag = np.concatenate([c_down[:, 1:, :], c_down[:, -1:, :]], axis=1)

    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    dx = xx - np.float32(w * 0.52)
    dy = yy - np.float32(h * 0.45)
    rad = np.sqrt(dx * dx + dy * dy)
    k = np.float32(2.0 * math.pi / max(2.0, ripple_wavelength_px))
    w1 = np.sin(k * rad + np.float32(ripple_phase))
    w2 = np.sin(k * rad + np.float32(ripple_phase + 2.0943951))   # +120 deg
    w3 = np.sin(k * rad + np.float32(ripple_phase + 4.1887902))   # +240 deg

    g = np.float32(np.clip(gradient_strength, 0.0, 0.65))
    amp = np.float32(ripple_amp_rgb)

    # Sub-pixel (0, 0): exact original pixel color
    p00 = src_rgb
    # Sub-pixel (1, 0): slight horizontal gradient + warm-leaning ripple tint
    p10 = np.clip(
        src_rgb * (np.float32(1.0) - g) + c_right * g
        + w1[..., None] * amp * np.array([1.10, 0.90, 0.70], dtype=np.float32),
        0.0,
        1.0,
    )
    # Sub-pixel (0, 1): slight vertical gradient + cool-leaning ripple tint
    p01 = np.clip(
        src_rgb * (np.float32(1.0) - g) + c_down * g
        + w2[..., None] * amp * np.array([0.75, 0.95, 1.15], dtype=np.float32),
        0.0,
        1.0,
    )
    # Sub-pixel (1, 1): slight diagonal gradient + balanced ripple highlight/shadow
    p11 = np.clip(
        src_rgb * (np.float32(1.0) - g * np.float32(1.15)) + c_diag * (g * np.float32(1.15))
        + w3[..., None] * amp * np.array([0.95, 1.05, 0.95], dtype=np.float32),
        0.0,
        1.0,
    )

    out_rgb = np.empty((h * 2, w * 2, 3), dtype=np.float32)
    out_rgb[0::2, 0::2] = p00
    out_rgb[0::2, 1::2] = p10
    out_rgb[1::2, 0::2] = p01
    out_rgb[1::2, 1::2] = p11

    # Base depth from luminance + vertical horizon stratification + rippled sub-pixel Z blowback
    lum = 0.2126 * src_rgb[..., 0] + 0.7152 * src_rgb[..., 1] + 0.0722 * src_rgb[..., 2]
    y_norm = yy / np.float32(max(1, h - 1))  # 0=sky top (far), 1=foreground bottom (near)
    # Scene-aware continuous base depth in [depth_base_m, depth_base_m + depth_span_m]
    d_base = np.float32(depth_base_m) + np.float32(depth_span_m) * (
        np.float32(0.55) * (np.float32(1.0) - y_norm) + np.float32(0.45) * (np.float32(1.0) - lum)
    )

    # Distinct depth offsets for the 4 sub-pixels + bounded deterministic jitter so rotation reveals
    # genuine 3D spacing between pixels while head-on pinhole projection stays 100% flat!
    yi, xi = yy.astype(np.int32), xx.astype(np.int32)
    j00 = (_hash_to_f01(canvas_cell_hash(s, xi, yi, 6100)) - np.float32(0.5)) * np.float32(0.35)
    j10 = (_hash_to_f01(canvas_cell_hash(s, xi, yi, 6101)) - np.float32(0.5)) * np.float32(0.35)
    j01 = (_hash_to_f01(canvas_cell_hash(s, xi, yi, 6102)) - np.float32(0.5)) * np.float32(0.35)
    j11 = (_hash_to_f01(canvas_cell_hash(s, xi, yi, 6103)) - np.float32(0.5)) * np.float32(0.35)

    sp = np.float32(subpixel_z_spread_m)
    out_depth = np.empty((h * 2, w * 2), dtype=np.float32)
    out_depth[0::2, 0::2] = d_base + sp * (np.float32(0.00) + j00)
    out_depth[0::2, 1::2] = d_base + sp * (np.float32(0.35) + np.float32(0.28) * w1 + j10)
    out_depth[1::2, 0::2] = d_base + sp * (np.float32(0.70) + np.float32(0.28) * w2 + j01)
    out_depth[1::2, 1::2] = d_base + sp * (np.float32(1.05) + np.float32(0.28) * w3 + j11)
    out_depth = np.maximum(out_depth, np.float32(2.0))

    # Quantize to 8-bit (256-color) PixelBitCanvas so all subtle sub-pixel gradient ripples survive intact
    rgb_u8 = np.clip(np.round(out_rgb * 255.0), 0, 255).astype(np.uint8)
    q = photo_to_pixel_art(
        rgb_u8,
        target_width=w * 2,
        target_height=h * 2,
        bpp=8,
        n_colors=128,
        palette="auto",
        dither_strength=0.0,
        seed=s,
    )
    out_canvas: PixelBitCanvas = q["canvas"]
    out_canvas.depth = out_depth

    return {
        "canvas": out_canvas,
        "rgb_f32": out_rgb,
        "rgb_u8": rgb_u8,
        "depth_map": out_depth,
        "src_shape": (h, w),
        "out_shape": (h * 2, w * 2),
        "pixel_count": int(h * w * 4),
    }


def assign_depth_field(
    canvas: PixelBitCanvas,
    *,
    mode: str = "palette_tiers",
    depth_range: tuple[float, float] = (6.0, 14.0),
    custom_depth: np.ndarray | None = None,
    ripple_time_s: float = 0.0,
    ripple_freq: float = 0.25,
    seed: int | None = None,
) -> np.ndarray:
    """Assign deterministic 3D depth `D(y, x)` in `[d_min, d_max]` to every pixel or ASCII bit.

    Modes:
      - `"palette_tiers"`: discrete depth strata per color-bit palette index
      - `"luminance"`: brighter pixels closer (or relief-mapped)
      - `"radial_blowup"`: center bursts forward, edges blow back + bounded deterministic jitter
      - `"bounded_random"`: pure bounded procedural random depth in `[d_min, d_max]` per cell
      - `"ripple_wave"`: 3D sinusoidal concentric depth wave
      - `"custom"`: resamples `custom_depth` (e.g., photographic depth map) onto canvas grid
    """
    d_min, d_max = float(depth_range[0]), float(depth_range[1])
    span = d_max - d_min
    s = canvas.seed if seed is None else int(seed)
    h, w = canvas.height, canvas.width
    yy, xx = np.meshgrid(np.arange(h, dtype=np.int32), np.arange(w, dtype=np.int32), indexing="ij")

    if mode == "custom":
        if custom_depth is None:
            raise ValueError("custom_depth array is required when mode='custom'")
        arr = np.asarray(custom_depth, dtype=np.float32)
        if arr.shape != (h, w):
            arr = np.asarray(Image.fromarray(arr, mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        return arr

    if mode == "palette_tiers":
        max_idx = max(1, int(np.max(canvas.indices)))
        t = canvas.indices.astype(np.float32) / np.float32(max_idx)
        return (np.float32(d_max) - t * np.float32(span)).astype(np.float32)

    if mode == "luminance":
        rgb = canvas.to_rgb_f32()
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        return (np.float32(d_max) - lum * np.float32(span)).astype(np.float32)

    if mode == "bounded_random":
        u = _hash_to_f01(canvas_cell_hash(s, xx, yy, 8080))
        return (np.float32(d_min) + u * np.float32(span)).astype(np.float32)

    if mode == "radial_blowup":
        un = (xx.astype(np.float32) + np.float32(0.5)) / np.float32(max(1, w)) - np.float32(0.5)
        vn = (yy.astype(np.float32) + np.float32(0.5)) / np.float32(max(1, h)) - np.float32(0.5)
        rad = np.clip(np.sqrt(un * un + vn * vn) * np.float32(2.0), 0.0, 1.0)
        jitter = (_hash_to_f01(canvas_cell_hash(s, xx, yy, 8081)) - np.float32(0.5)) * np.float32(0.25)
        t = np.clip(rad + jitter, 0.0, 1.0)
        return (np.float32(d_min) + t * np.float32(span)).astype(np.float32)

    if mode == "ripple_wave":
        dx = xx.astype(np.float32) - np.float32(w * 0.5)
        dy = yy.astype(np.float32) - np.float32(h * 0.5)
        r = np.sqrt(dx * dx + dy * dy)
        w01 = np.float32(0.5) + np.float32(0.5) * np.sin(np.float32(ripple_freq) * r - np.float32(ripple_time_s * 4.0))
        return (np.float32(d_min) + w01 * np.float32(span)).astype(np.float32)

    raise ValueError(f"Unknown depth assignment mode={mode!r}")


def project_canvas_to_3d(
    canvas: PixelBitCanvas,
    depth_map: np.ndarray,
    *,
    projection: str = "pinhole_ray",
    cam_pos: Sequence[float] = (0.0, -12.0, 2.5),
    target: Sequence[float] = (0.0, 0.0, 2.5),
    fov_h_deg: float = 56.0,
    cell_size_m: float = 0.08,
    stride: int = 1,
    skip_idx: int | None = 0,
) -> dict[str, Any]:
    """Project pixel / ASCII color bits into 3D space via either:
      - `"pinhole_ray"`: exact optical rays `P = cam_pos + depth * ray_dir` (anamorphic 3D depth canvas & blowups!)
      - `"cartesian"`: exact Cartesian grid `(x, y, z) = (ox + ix*dx, oy + depth, oz - iy*dx)`
    """
    st = max(1, int(stride))
    idx_sub = canvas.indices[::st, ::st]
    d_sub = np.asarray(depth_map, dtype=np.float32)[::st, ::st]
    rgb_sub = canvas.palette[idx_sub, :3].astype(np.float32) * np.float32(1.0 / 255.0)
    ny, nx = idx_sub.shape

    if projection == "pinhole_ray":
        ray_dirs, _xn, _yn, fx = PHOTO.camera_ray_grid(nx, ny, cam_pos, target, fov_h_deg)
        fwd, right, up = PHOTO.camera_basis(cam_pos, target)
        c = np.asarray(cam_pos, dtype=np.float32)
        pts_grid = c[None, None, :] + d_sub[..., None] * ray_dirs
        pixel_sizes = (d_sub / np.float32(max(1e-3, fx))).astype(np.float32)
    elif projection == "cartesian":
        fwd = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fx = float(nx)
        yy, xx = np.meshgrid(np.arange(ny, dtype=np.float32), np.arange(nx, dtype=np.float32), indexing="ij")
        px = (xx - np.float32(nx * 0.5)) * np.float32(cell_size_m * st)
        py = d_sub
        pz = (np.float32(ny * 0.5) - yy) * np.float32(cell_size_m * st)
        pts_grid = np.stack([px, py, pz], axis=-1).astype(np.float32)
        pixel_sizes = np.full((ny, nx), np.float32(cell_size_m * st), dtype=np.float32)
    else:
        raise ValueError(f"Unknown projection={projection!r}; expected 'pinhole_ray' or 'cartesian'")

    active_mask = np.isfinite(d_sub) & (d_sub > np.float32(1e-3))
    if skip_idx is not None:
        active_mask &= idx_sub != np.uint8(skip_idx)

    return {
        "pts_grid": pts_grid,
        "rgb_grid": rgb_sub,
        "idx_grid": idx_sub,
        "depth_grid": d_sub,
        "pixel_sizes": pixel_sizes,
        "active_mask": active_mask,
        "cam_pos": np.asarray(cam_pos, dtype=np.float32),
        "fwd": fwd.astype(np.float32),
        "right": right.astype(np.float32),
        "up": up.astype(np.float32),
        "fx": float(fx),
    }


def build_blowup_mesh_arrays(
    proj: dict[str, Any],
    *,
    geometry_mode: str = "blowup_quads",
    quad_fill: float = 0.94,
    voxel_thickness_ratio: float = 1.0,
) -> dict[str, np.ndarray]:
    """Build flat-colored crisp 3D pixel/ASCII-bit micro-quads or micro-voxels directly from projected 3D points."""
    mask = proj["active_mask"]
    pts = proj["pts_grid"][mask]        # (N, 3)
    rgb = proj["rgb_grid"][mask]        # (N, 3)
    sizes = proj["pixel_sizes"][mask]   # (N,)
    idx_v = proj["idx_grid"][mask]      # (N,)
    n = len(pts)
    if n == 0:
        return {
            "pos": np.zeros((0, 3), dtype=np.float32),
            "norm": np.zeros((0, 3), dtype=np.float32),
            "tris": np.zeros((0, 3), dtype=np.uint32),
            "rgb": np.zeros((0, 3), dtype=np.float32),
            "inten": np.zeros(0, dtype=np.float32),
            "cav": np.zeros(0, dtype=np.float32),
            "multimesh_buf20": np.zeros(0, dtype=np.float32),
        }

    right = proj["right"].astype(np.float32)
    up = proj["up"].astype(np.float32)
    fwd = proj["fwd"].astype(np.float32)
    half = (sizes * np.float32(0.5 * quad_fill))[:, None]  # (N, 1)

    if geometry_mode == "blowup_quads":
        # 4 verts, 2 tris per active pixel/ASCII bit (facing camera: normal = -fwd)
        v0 = pts - half * right - half * up
        v1 = pts + half * right - half * up
        v2 = pts + half * right + half * up
        v3 = pts - half * right + half * up
        pos = np.stack([v0, v1, v2, v3], axis=1).reshape(-1, 3).astype(np.float32)
        nvec = (-fwd)[None, :]
        norm = np.broadcast_to(nvec, pos.shape).copy().astype(np.float32)
        rgb_v = np.repeat(rgb, 4, axis=0).astype(np.float32)
        inten_v = np.repeat(idx_v.astype(np.float32) / np.float32(255.0), 4)
        cav_v = np.full(len(pos), np.float32(0.85), dtype=np.float32)
        base = (np.arange(n, dtype=np.uint32) * np.uint32(4))[:, None]
        t0 = base + np.array([0, 1, 2], dtype=np.uint32)[None, :]
        t1 = base + np.array([0, 2, 3], dtype=np.uint32)[None, :]
        tris = np.stack([t0, t1], axis=1).reshape(-1, 3)
    elif geometry_mode == "blowup_voxels":
        # 8 corners, 12 outward tris per active 3D pixel/ASCII voxel!
        hz = half * np.float32(max(0.1, voxel_thickness_ratio))
        signs = np.array(
            [
                [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
            ],
            dtype=np.float32,
        )
        # Local basis: right (X), up (Y), fwd (Z)
        offsets = (
            signs[None, :, 0:1] * half[:, None, :] * right[None, None, :]
            + signs[None, :, 1:2] * half[:, None, :] * up[None, None, :]
            + signs[None, :, 2:3] * hz[:, None, :] * fwd[None, None, :]
        )
        pos = (pts[:, None, :] + offsets).reshape(-1, 3).astype(np.float32)
        # Outward corner normals
        n_loc = signs / np.sqrt(3.0)
        n_world = (
            n_loc[:, 0:1] * right[None, :]
            + n_loc[:, 1:2] * up[None, :]
            + n_loc[:, 2:3] * fwd[None, :]
        ).astype(np.float32)
        norm = np.tile(n_world, (n, 1))
        rgb_v = np.repeat(rgb, 8, axis=0).astype(np.float32)
        inten_v = np.repeat(idx_v.astype(np.float32) / np.float32(255.0), 8)
        cav_v = np.full(len(pos), np.float32(0.80), dtype=np.float32)
        cube_tris = np.array(
            [
                [0, 2, 1], [0, 3, 2],  # front (-fwd)
                [4, 5, 6], [4, 6, 7],  # back (+fwd)
                [0, 1, 5], [0, 5, 4],  # bottom (-up)
                [3, 7, 6], [3, 6, 2],  # top (+up)
                [0, 4, 7], [0, 7, 3],  # left (-right)
                [1, 2, 6], [1, 6, 5],  # right (+right)
            ],
            dtype=np.uint32,
        )
        base = (np.arange(n, dtype=np.uint32) * np.uint32(8))[:, None, None]
        tris = (base + cube_tris[None, :, :]).reshape(-1, 3)
    else:
        raise ValueError(f"Unknown geometry_mode={geometry_mode!r}")

    # Also pack Godot Y-up MultiMesh 20-float buffer (12 Transform3D + 4 Color + 4 CustomData)
    mm = np.zeros((n, 20), dtype=np.float32)
    s_vec = sizes * np.float32(quad_fill)
    mm[:, 0] = s_vec
    mm[:, 5] = s_vec
    mm[:, 10] = s_vec
    mm[:, 3] = pts[:, 0]
    mm[:, 7] = pts[:, 2]
    mm[:, 11] = -pts[:, 1]
    mm[:, 12:15] = rgb
    mm[:, 15] = 1.0
    mm[:, 16] = idx_v.astype(np.float32)
    mm[:, 17] = proj["depth_grid"][mask]

    return {
        "pos": pos,
        "norm": norm,
        "tris": tris,
        "rgb": rgb_v,
        "inten": inten_v,
        "cav": cav_v,
        "multimesh_buf20": mm.reshape(-1),
    }


def compile_depth_canvas_to_vgm(
    canvas: PixelBitCanvas,
    depth_map: np.ndarray,
    out_prefix: str | Path,
    *,
    projection: str = "pinhole_ray",
    geometry_mode: str = "blowup_quads",
    cam_pos: Sequence[float] = (0.0, -12.0, 2.5),
    target: Sequence[float] = (0.0, 0.0, 2.5),
    fov_h_deg: float = 56.0,
    cell_size_m: float = 0.08,
    stride: int = 1,
    skip_idx: int | None = 0,
    dyadic_depth: int = 9,
    max_edge_ratio: float = 0.06,
    write_vrp1_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a 3D depth-assigned pixel/ASCII canvas or blowup straight into a VGM3 `.vgm_macro`
    using `--color-mode nearest` (zero palette smearing across LODs!) and optional `VRP1` ray cloud.
    """
    out_p = Path(out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    vmh1_path = Path(f"{out_p}.vmh1")

    proj = project_canvas_to_3d(
        canvas,
        depth_map,
        projection=projection,
        cam_pos=cam_pos,
        target=target,
        fov_h_deg=fov_h_deg,
        cell_size_m=cell_size_m,
        stride=stride,
        skip_idx=skip_idx,
    )

    if write_vrp1_path is not None:
        m = proj["active_mask"]
        VGM.write_vrp1(
            write_vrp1_path,
            [
                (
                    proj["cam_pos"],
                    proj["pts_grid"][m],
                    proj["rgb_grid"][m],
                    proj["idx_grid"][m].astype(np.float32) / np.float32(255.0),
                )
            ],
        )

    mm_buf = np.zeros(0, dtype=np.float32)
    if geometry_mode == "range_mesh":
        PHOTO.build_range_image_vmh1(
            proj["pts_grid"],
            proj["rgb_grid"],
            proj["idx_grid"].astype(np.float32) / np.float32(255.0),
            ~proj["active_mask"],
            proj["cam_pos"],
            vmh1_path,
            stride=1,
            max_edge_ratio=max_edge_ratio,
            res_m=cell_size_m,
        )
    else:
        mesh = build_blowup_mesh_arrays(proj, geometry_mode=geometry_mode)
        mm_buf = mesh["multimesh_buf20"]
        VGM.write_vmh1(
            vmh1_path,
            mesh["pos"],
            mesh["norm"],
            mesh["tris"],
            cav=mesh["cav"],
            inten=mesh["inten"],
            rgb=mesh["rgb"],
            has_rgb=np.ones(len(mesh["pos"]), dtype=np.uint8),
            res_m=cell_size_m,
        )

    res = VGM.compile_vgm_dag(
        vmh1_path,
        out_p,
        color_mode="nearest",
        dyadic_depth=dyadic_depth,
        emit=("lod0", "root"),
    )
    return {
        "build": res,
        "vmh1_path": vmh1_path,
        "vgm_macro_path": res.vgm_macro_path,
        "projection": proj,
        "multimesh_buf20": mm_buf,
        "active_pixels": int(np.sum(proj["active_mask"])),
    }


def bake_canvas_to_heightfield_vmh1(
    canvas: PixelBitCanvas,
    height_z: np.ndarray,
    out_prefix: str | Path,
    *,
    dyadic_depth: int = 8,
    compile_vgm: bool = True,
) -> dict[str, Any]:
    """Path 1: Bake discrete color bits from `PixelBitCanvas` straight into a 2.5D heightfield
    `VMH1` -> `VGM3` `.vgm_macro` with `--color-mode nearest` (zero off-palette color bleed!).
    """
    out_p = Path(out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Z = np.asarray(height_z, dtype=np.float32)
    if Z.shape != (canvas.height, canvas.width):
        Z = np.asarray(Image.fromarray(Z, mode="F").resize((canvas.width, canvas.height), Image.Resampling.BILINEAR), dtype=np.float32)
    xs = canvas.origin_x + (np.arange(canvas.width, dtype=np.float64) + 0.5) * canvas.pixel_size_m
    ys = canvas.origin_y + (np.arange(canvas.height, dtype=np.float64) + 0.5) * canvas.pixel_size_m
    vmh1_path = Path(f"{out_p}.vmh1")
    VGM.ingest_25d_heightfield_vmh1(
        xs,
        ys,
        Z,
        vmh1_path,
        rgb=canvas.to_rgb_f32(),
        inten=canvas.indices.astype(np.float32) / np.float32(max(1, (1 << canvas.bpp) - 1)),
    )
    build_res = None
    if compile_vgm:
        build_res = VGM.compile_vgm_dag(
            vmh1_path,
            out_p,
            color_mode="nearest",
            dyadic_depth=dyadic_depth,
            emit=("lod0", "root"),
        )
    return {"vmh1_path": vmh1_path, "build": build_res}


def animate_3d_pixel_ripple(
    canvas: PixelBitCanvas,
    depth_map: np.ndarray,
    times_s: Sequence[float],
    *,
    cam_pos: Sequence[float] = (0.0, -12.0, 2.5),
    target: Sequence[float] = (0.0, 0.0, 2.5),
    fov_h_deg: float = 56.0,
    wave_amp_m: float = 1.1,
    wave_freq: float = 0.75,
    wave_speed: float = 4.5,
    wave_decay: float = 0.05,
    blowup_curve: Sequence[float] | None = None,
    swirl_rad: float = 0.45,
    gravity_z: float = 0.0,
    stride: int = 1,
    skip_idx: int | None = 0,
) -> list[dict[str, np.ndarray]]:
    """Generate deterministic 3D pixel/ASCII ripple & particle-blowup animation frames."""
    proj = project_canvas_to_3d(
        canvas,
        depth_map,
        projection="pinhole_ray",
        cam_pos=cam_pos,
        target=target,
        fov_h_deg=fov_h_deg,
        stride=stride,
        skip_idx=skip_idx,
    )
    mask = proj["active_mask"]
    ny, nx = mask.shape
    yy, xx = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
    ix, iy = xx[mask], yy[mask]
    un = (ix.astype(np.float32) + np.float32(0.5)) / np.float32(max(1, nx))
    vn = (iy.astype(np.float32) + np.float32(0.5)) / np.float32(max(1, ny))
    base_d = proj["depth_grid"][mask]
    rgb = proj["rgb_grid"][mask]
    idx_v = proj["idx_grid"][mask]

    cpos = proj["cam_pos"]
    fwd, right, up = proj["fwd"], proj["right"], proj["up"]
    ray_dirs = (proj["pts_grid"][mask] - cpos[None, :]) / np.maximum(base_d[:, None], np.float32(1e-4))
    inv_fx = np.float32(1.0 / max(1e-3, proj["fx"]))

    # Deterministic bounded velocity vectors per pixel
    h0 = canvas_cell_hash(canvas.seed, ix, iy, 7001)
    h1 = _splitmix64_vec(h0 ^ np.uint64(0xA5A5A5A5A5A5A5A5))
    h2 = _splitmix64_vec(h1 ^ np.uint64(0x5A5A5A5A5A5A5A5A))
    jx = (_hash_to_f01(h0) - np.float32(0.5)) * np.float32(2.0)
    jy = (_hash_to_f01(h1) - np.float32(0.5)) * np.float32(2.0)
    jz = (_hash_to_f01(h2) - np.float32(0.5)) * np.float32(2.0)
    du2 = (un - np.float32(0.5)) * np.float32(2.0)
    dv2 = (np.float32(0.5) - vn) * np.float32(2.0)
    vel = (
        (du2 * np.float32(3.0) + jx)[:, None] * right[None, :]
        + (dv2 * np.float32(3.0) + jy)[:, None] * up[None, :]
        + (np.float32(1.2) + jz * np.float32(2.2))[:, None] * fwd[None, :]
    )

    r_uv = np.sqrt((un - np.float32(0.5)) ** 2 + (vn - np.float32(0.5)) ** 2) * base_d
    env = np.exp(-np.float32(max(0.0, wave_decay)) * r_uv)

    frames: list[dict[str, np.ndarray]] = []
    for fi, t_s in enumerate(times_s):
        blow = float(blowup_curve[fi]) if blowup_curve is not None else 0.0
        wave = np.float32(wave_amp_m) * np.sin(
            np.float32(wave_freq) * r_uv - np.float32(wave_speed * t_s)
        ) * env
        d = np.maximum(np.float32(0.15), base_d + wave)
        pts = cpos[None, :] + ray_dirs * d[:, None]
        if blow != 0.0:
            pts = pts + vel * np.float32(blow)
            if gravity_z != 0.0:
                pts[:, 2] += np.float32(0.5 * gravity_z * blow * blow)
            if swirl_rad != 0.0:
                ang = np.float32(swirl_rad * blow)
                cs, sn = np.float32(math.cos(ang)), np.float32(math.sin(ang))
                rel = pts - cpos[None, :]
                df = rel @ fwd
                dr = rel @ right
                du_ax = rel @ up
                nr = dr * cs - du_ax * sn
                nu = dr * sn + du_ax * cs
                pts = cpos[None, :] + df[:, None] * fwd[None, :] + nr[:, None] * right[None, :] + nu[:, None] * up[None, :]
        sizes = d * inv_fx
        frames.append({"pts": pts.astype(np.float32), "rgb": rgb, "sizes": sizes.astype(np.float32), "idx": idx_v})
    return frames


def eval_cartesian_fx_grid(
    width: int,
    height: int,
    cx: int,
    cy: int,
    tick: int,
    seed: int,
    *,
    shatter_mode: bool = False,
    ripple_radius: int = 64,
    z_floor: int = -32767,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-float stateless dyadic Cartesian ripple / ballistic-shatter kernel.

    Bit-exact integer counterpart to `vgm_rt::eval_cartesian_fx(...)` in `vgm_rt_canvas.hpp`:
    returns `(dx, dy, dz)` int16 arrays of shape `(height, width)` ready to add directly
    to `VGM3` dyadic `int16` lattice coordinates `(qx, qy, qz)`!
    """
    wave_lut = np.array([0, 49, 90, 117, 127, 117, 90, 49, 0, -49, -90, -117, -127, -117, -90, -49], dtype=np.int32)
    yy, xx = np.meshgrid(np.arange(height, dtype=np.int32), np.arange(width, dtype=np.int32), indexing="ij")
    ax = np.abs(xx - np.int32(cx))
    ay = np.abs(yy - np.int32(cy))
    hi = np.maximum(ax, ay)
    lo = np.minimum(ax, ay)
    dist = hi + (lo >> 1)

    zeros = np.zeros((height, width), dtype=np.int16)
    if not shatter_mode:
        if ripple_radius <= 0:
            return zeros, zeros.copy(), zeros.copy()
        phase = (dist * 2 - np.int32(tick)) & 15
        # Exact zero-float C++20 signed integer division truncating toward zero
        num = (np.int32(ripple_radius) - dist) * wave_lut[phase]
        amp = np.where(dist < ripple_radius, _trunc_div_np(num, 128).astype(np.int32), 0)
        dz = np.clip(amp, -32767, 32767).astype(np.int16)
        return zeros, zeros.copy(), dz

    local_t = np.int32(tick) - dist
    active = local_t > 0
    if not np.any(active):
        return zeros, zeros.copy(), zeros.copy()

    with np.errstate(over="ignore"):
        packed = (
            (xx.astype(np.uint32).astype(np.uint64) * np.uint64(73856093))
            ^ (yy.astype(np.uint32).astype(np.uint64) * np.uint64(19349663))
        )
        h = _splitmix64_vec((np.uint64(seed & 0xFFFFFFFFFFFFFFFF) ^ packed) + np.uint64(0x9E3779B97F4A7C15))
        vx = np.int64(-6) + ((((h & np.uint64(0xFFFF)) * np.uint64(13)) >> np.uint64(16)).astype(np.int64))
        vy = np.int64(-6) + (((((h >> np.uint64(16)) & np.uint64(0xFFFF)) * np.uint64(13)) >> np.uint64(16)).astype(np.int64))
        vz = np.int64(8) + (((((h >> np.uint64(32)) & np.uint64(0xFFFF)) * np.uint64(13)) >> np.uint64(16)).astype(np.int64))

    t64 = np.where(active, local_t.astype(np.int64), np.int64(0))
    dx = np.clip(vx * t64, -32767, 32767).astype(np.int16)
    dy = np.clip(vy * t64, -32767, 32767).astype(np.int16)
    dz64 = vz * t64 - (t64 * t64) // 2
    dz64 = np.where(active, np.maximum(dz64, np.int64(z_floor)), np.int64(0))
    dz = np.clip(dz64, -32767, 32767).astype(np.int16)
    return dx, dy, dz


def render_blowup_preview_image(
    pts: np.ndarray,
    rgb: np.ndarray,
    sizes: np.ndarray,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    width: int = 640,
    height: int = 360,
    fov_h_deg: float = 58.0,
    bg_rgb: tuple[int, int, int] = (12, 15, 22),
) -> np.ndarray:
    """Fast pure-NumPy painter's-order orthographic/perspective software splat of 3D pixel/ASCII blowups."""
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = np.array(bg_rgb, dtype=np.uint8)
    if len(pts) == 0:
        return img
    fwd, right, up = PHOTO.camera_basis(cam_pos, target)
    rel = pts.astype(np.float64) - np.asarray(cam_pos, dtype=np.float64)[None, :]
    zc = rel @ fwd
    vis = zc > 0.2
    if not np.any(vis):
        return img
    rel_v, z_v, rgb_v, s_v = rel[vis], zc[vis], rgb[vis], sizes[vis]
    fx = 0.5 * width / math.tan(0.5 * math.radians(fov_h_deg))
    cx, cy = width * 0.5, height * 0.5
    u = cx + fx * (rel_v @ right) / z_v
    v = cy - fx * (rel_v @ up) / z_v
    rad_px = np.clip(np.round(0.5 * fx * s_v / z_v).astype(np.int32), 1, 14)

    # Back-to-front painter's sort
    order = np.argsort(-z_v)
    col_u8 = np.clip(np.round(rgb_v * 255.0), 0, 255).astype(np.uint8)
    for k in order.tolist():
        uk, vk, rk = int(round(u[k])), int(round(v[k])), int(rad_px[k])
        x0, x1 = max(0, uk - rk), min(width, uk + rk + 1)
        y0, y1 = max(0, vk - rk), min(height, vk + rk + 1)
        if x0 < x1 and y0 < y1:
            img[y0:y1, x0:x1] = col_u8[k]
    return img


def make_pixel_canvas_shader_gdshader(
    *,
    triplanar_steep: bool = True,
    pixel_grid_lines: bool = False,
) -> str:
    """Path 2: Godot 4.7 world-grid `filter_nearest` pixel-art shader decoupled from VGM3 LODs.

    Samples a bit-packed / nearest-neighbor RGBA canvas texture snapped to exact Cartesian
    `floor((world_pos - u_origin) / u_pixel_size)` so crisp spray-painted pixel art never
    blurs even as VGM3 streams LOD0 -> LOD4 underneath.
    """
    grid_snippet = (
        """
    vec2 cell_f = fract(grid_uv);
    float edge_line = step(0.92, max(cell_f.x, cell_f.y));
    col = mix(col, col * 0.72, edge_line * 0.35);
"""
        if pixel_grid_lines
        else ""
    )
    tri_snippet = (
        """
    vec3 an = abs(v_world_nrm);
    vec2 w_xy = vec2(v_world_pos.x, -v_world_pos.z);
    if (an.y < 0.55) {
        w_xy = (an.x > an.z) ? vec2(-v_world_pos.z, v_world_pos.y)
                             : vec2(v_world_pos.x, v_world_pos.y);
    }
"""
        if triplanar_steep
        else """
    vec2 w_xy = vec2(v_world_pos.x, -v_world_pos.z);
"""
    )
    return f"""shader_type spatial;
render_mode cull_back, depth_draw_opaque;

uniform sampler2D u_canvas_tex : source_color, filter_nearest, repeat_disable;
uniform vec2 u_origin_xy = vec2(-32.0, -32.0);
uniform vec2 u_canvas_size_px = vec2(1024.0, 1024.0);
uniform float u_pixel_size_m = 0.0625;
uniform float u_canvas_blend : hint_range(0.0, 1.0) = 1.0;
uniform float u_roughness : hint_range(0.05, 1.0) = 0.86;

varying vec3 v_world_pos;
varying vec3 v_world_nrm;

void vertex() {{
    v_world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
    v_world_nrm = normalize((MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz);
}}

void fragment() {{
{tri_snippet}
    vec2 grid_uv = (w_xy - u_origin_xy) / max(u_pixel_size_m, 1e-5);
    vec2 snapped = (floor(grid_uv) + vec2(0.5)) / u_canvas_size_px;
    vec4 px = texture(u_canvas_tex, clamp(snapped, vec2(0.0), vec2(1.0)));
    vec3 col = mix(COLOR.rgb, px.rgb, u_canvas_blend * px.a);
{grid_snippet}
    ALBEDO = col;
    ROUGHNESS = u_roughness;
    METALLIC = 0.0;
}}
"""


# ============================================================================
# Shared Bit-Exact 64-Bit StateHasher (Matches C++20 vgm_rt::StateHasher)
# ============================================================================
class _StateHasher64:
    __slots__ = ("h",)

    def __init__(self) -> None:
        self.h = 0xCBF29CE484222325

    @staticmethod
    def mix64(z: int) -> int:
        mask = 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return (z ^ (z >> 31)) & mask

    def feed_u8(self, v: int) -> None:
        self.h = ((self.h ^ (int(v) & 0xFF)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF

    def feed_u16(self, v: int) -> None:
        h = ((self.h ^ (int(v) & 0xFFFF)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
        self.h = (h ^ (h >> 33)) & 0xFFFFFFFFFFFFFFFF

    def feed_u32(self, v: int) -> None:
        h = ((self.h ^ (int(v) & 0xFFFFFFFF)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
        self.h = (h ^ (h >> 29)) & 0xFFFFFFFFFFFFFFFF

    def feed_u64(self, v: int) -> None:
        h = ((self.h ^ self.mix64(int(v) & 0xFFFFFFFFFFFFFFFF)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
        self.h = (h ^ (h >> 31)) & 0xFFFFFFFFFFFFFFFF

    def finish(self) -> int:
        return self.mix64(self.h)


# ============================================================================
# Upgrade 2: Portable Morton-Haar 64-Bit Palette-Occupancy Pyramid
# ============================================================================
PYR_FLAG_VALID       = 1 << 0
PYR_FLAG_UNIFORM_PAL = 1 << 1
PYR_FLAG_DIRTY       = 1 << 2
PYR_FLAG_HAS_DEPTH   = 1 << 3
PYR_FLAG_PLANAR_Z    = 1 << 4


def morton2d(x: int, y: int) -> int:
    """Portable 2D Morton Z-order bit-interleaving matching `vgm_rt::morton2d`."""
    def part1(n: int) -> int:
        n &= 0x0000FFFF
        n = (n ^ (n << 8)) & 0x00FF00FF
        n = (n ^ (n << 4)) & 0x0F0F0F0F
        n = (n ^ (n << 2)) & 0x33333333
        n = (n ^ (n << 1)) & 0x55555555
        return n
    return part1(int(x)) | (part1(int(y)) << 1)


def _quantize_depth_i16_arr(depth: np.ndarray, scale_q: float = 100.0) -> np.ndarray:
    """Match C++20 `quantize_depth_i16` (`std::lrintf` round-to-even, clamped to [-32767, 32767])."""
    d = np.where(np.isfinite(depth), depth * np.float32(scale_q), np.float32(0.0))
    d = np.clip(np.rint(d), -32767.0, 32767.0)
    return d.astype(np.int16)


def build_morton_pyramid(
    canvas: PixelBitCanvas,
    *,
    depth_scale_q: float = 100.0,
) -> dict[str, Any]:
    """Build exact 16x16 and 64x64 Morton-Haar palette-occupancy pyramid matching C++20 `PixelCanvas::rebuild_pyramid`."""
    h, w = canvas.height, canvas.width
    idx = canvas.indices
    has_d = canvas.depth is not None
    qz = _quantize_depth_i16_arr(canvas.depth, depth_scale_q) if has_d else None
    pal_n = 16 if canvas.bpp == 4 else 256

    sub_x = (w + 15) // 16
    sub_y = (h + 15) // 16
    til_x = (w + 63) // 64
    til_y = (h + 63) // 64

    nodes16: dict[int, dict[str, int]] = {}
    nodes64: dict[int, dict[str, int]] = {}

    def summarize_block(x0: int, y0: int, x1: int, y1: int) -> dict[str, int]:
        sub = idx[y0:y1, x0:x1].ravel()
        counts = np.bincount(sub, minlength=pal_n)
        present = np.nonzero(counts)[0]
        pmask = 0
        for p in present.tolist():
            if canvas.bpp == 4:
                pmask |= 1 << (p & 15)
            else:
                b0 = p & 63
                b1 = (p * 37 + (p >> 6) * 17) & 63
                pmask |= (1 << b0) | (1 << b1)
        uniform = len(present) <= 1
        act = int(len(sub) - int(counts[0]))
        if act > 0:
            # Deterministic tie-break: np.argmax returns lowest index!
            dom = int(1 + int(np.argmax(counts[1:])))
        else:
            dom = 0
        if has_d and qz is not None:
            zsub = qz[y0:y1, x0:x1]
            zmin = int(zsub.min())
            zmax = int(zsub.max())
            planar = (zmax - zmin) <= 25
        else:
            zmin, zmax, planar = 0, 0, True
        flags = (
            PYR_FLAG_VALID
            | (PYR_FLAG_UNIFORM_PAL if uniform else 0)
            | (PYR_FLAG_HAS_DEPTH if has_d else 0)
            | (PYR_FLAG_PLANAR_Z if planar else 0)
        )
        return {
            "palette_mask": pmask,
            "q_z_min": zmin,
            "q_z_max": zmax,
            "active_count": act,
            "dominant_pal": dom,
            "flags": flags,
        }

    for by in range(sub_y):
        y0, y1 = by * 16, min(h, (by + 1) * 16)
        for bx in range(sub_x):
            x0, x1 = bx * 16, min(w, (bx + 1) * 16)
            nodes16[morton2d(bx, by)] = summarize_block(x0, y0, x1, y1)

    for ty in range(til_y):
        y0, y1 = ty * 64, min(h, (ty + 1) * 64)
        for tx in range(til_x):
            x0, x1 = tx * 64, min(w, (tx + 1) * 64)
            nodes64[morton2d(tx, ty)] = summarize_block(x0, y0, x1, y1)

    return {
        "subtiles_x": sub_x,
        "subtiles_y": sub_y,
        "tiles_x": til_x,
        "tiles_y": til_y,
        "nodes16": nodes16,
        "nodes64": nodes64,
    }


def morton_pyramid_hash(pyr: dict[str, Any]) -> int:
    """Bit-exact 64-bit hash matching C++20 `PixelCanvas::pyramid_hash()`."""
    h = _StateHasher64()
    sub_x, sub_y = int(pyr["subtiles_x"]), int(pyr["subtiles_y"])
    til_x, til_y = int(pyr["tiles_x"]), int(pyr["tiles_y"])
    h.feed_u32(sub_x)
    h.feed_u32(sub_y)
    h.feed_u32(til_x)
    h.feed_u32(til_y)
    n16 = pyr["nodes16"]
    for by in range(sub_y):
        for bx in range(sub_x):
            n = n16[morton2d(bx, by)]
            h.feed_u64(n["palette_mask"])
            h.feed_u16(n["q_z_min"] & 0xFFFF)
            h.feed_u16(n["q_z_max"] & 0xFFFF)
            h.feed_u16(n["active_count"])
            h.feed_u8(n["dominant_pal"])
            h.feed_u8(n["flags"])
    n64 = pyr["nodes64"]
    for ty in range(til_y):
        for tx in range(til_x):
            n = n64[morton2d(tx, ty)]
            h.feed_u64(n["palette_mask"])
            h.feed_u16(n["q_z_min"] & 0xFFFF)
            h.feed_u16(n["q_z_max"] & 0xFFFF)
            h.feed_u16(n["active_count"])
            h.feed_u8(n["dominant_pal"])
            h.feed_u8(n["flags"])
    return h.finish()


# ============================================================================
# Upgrade 1: Zero-Float Integer Structure Tensor & Anisotropic Dyadic Quadtree
# ============================================================================
def compute_integer_structure_tensor(
    rgba_u8: np.ndarray,
    *,
    q_z: np.ndarray | None = None,
    depth_weight: int = 1,
) -> dict[str, np.ndarray]:
    """Exact zero-float integer Scharr (3:10:3) Structure Tensor + int64 Summed-Area Tables.

    Matches C++20 `vgm_rt::IntegerStructureTensor::build(...)` bit-for-bit!
    """
    arr = np.asarray(rgba_u8, dtype=np.uint8)
    h, w = arr.shape[:2]
    r = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    b = arr[..., 2].astype(np.int32)
    luma = (77 * r + 150 * g + 29 * b) >> 8

    lp = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    gx = (
        3 * (lp[:-2, 2:] - lp[:-2, :-2])
        + 10 * (lp[1:-1, 2:] - lp[1:-1, :-2])
        + 3 * (lp[2:, 2:] - lp[2:, :-2])
    ).astype(np.int64)
    gy = (
        3 * (lp[2:, :-2] - lp[:-2, :-2])
        + 10 * (lp[2:, 1:-1] - lp[:-2, 1:-1])
        + 3 * (lp[2:, 2:] - lp[:-2, 2:])
    ).astype(np.int64)

    # 2-Jet exact integer 8-neighbor Hessian witness (matches C++20 IntegerStructureTensor::build bit-exact!):
    # truncating /4 preserves 90-deg symmetry; intersecting cardinal det0 with diagonal curvature Ld1*Ld2
    # strictly rejects 1x1 Bayer checkerboards, 2x2 X-junctions, and 45-deg edges while passing true corners.
    lxx = (lp[1:-1, 2:] - 2 * luma + lp[1:-1, :-2]).astype(np.int32)
    lyy = (lp[2:, 1:-1] - 2 * luma + lp[:-2, 1:-1]).astype(np.int32)
    lxy_num = (lp[2:, 2:] - lp[:-2, 2:] - lp[2:, :-2] + lp[:-2, :-2]).astype(np.int32)
    lxy = np.where(lxy_num >= 0, lxy_num >> 2, -((-lxy_num) >> 2)).astype(np.int32)
    det0 = (lxx * lyy - lxy * lxy).astype(np.int32)
    ld1 = (lp[:-2, :-2] - 2 * luma + lp[2:, 2:]).astype(np.int32)
    ld2 = (lp[:-2, 2:] - 2 * luma + lp[2:, :-2]).astype(np.int32)
    diag_p = (ld1 * ld2).astype(np.int32)
    hessian_det = np.where((det0 > 0) & (diag_p > 0), np.minimum(det0, diag_p), np.minimum(det0, 0)).astype(np.int32)

    jxx = gx * gx
    jxy = gx * gy
    jyy = gy * gy

    if q_z is not None and int(depth_weight) > 0:
        zp = np.pad(np.asarray(q_z, dtype=np.int64), ((1, 1), (1, 1)), mode="edge")
        gxz = (
            3 * (zp[:-2, 2:] - zp[:-2, :-2])
            + 10 * (zp[1:-1, 2:] - zp[1:-1, :-2])
            + 3 * (zp[2:, 2:] - zp[2:, :-2])
        ) >> 2
        gyz = (
            3 * (zp[2:, :-2] - zp[:-2, :-2])
            + 10 * (zp[2:, 1:-1] - zp[:-2, 1:-1])
            + 3 * (zp[2:, 2:] - zp[:-2, 2:])
        ) >> 2
        wz = np.int64(int(depth_weight))
        jxx = jxx + wz * gxz * gxz
        jxy = jxy + wz * gxz * gyz
        jyy = jyy + wz * gyz * gyz

    def make_sat(a: np.ndarray) -> np.ndarray:
        sat = np.zeros((h + 1, w + 1), dtype=np.int64)
        sat[1:, 1:] = np.cumsum(np.cumsum(a, axis=0, dtype=np.int64), axis=1, dtype=np.int64)
        return sat

    return {
        "width": w,
        "height": h,
        "luma": luma,
        "gx_luma": gx.astype(np.int32),
        "gy_luma": gy.astype(np.int32),
        "hessian_det": hessian_det,
        "sat_jxx": make_sat(jxx),
        "sat_jxy": make_sat(jxy),
        "sat_jyy": make_sat(jyy),
        "sat_gx": make_sat(gx),
        "sat_gy": make_sat(gy),
    }


def _query_tensor_sat(tensor: dict[str, Any], x0: int, y0: int, bw: int, bh: int) -> tuple[int, int, int, int, int, bool, bool]:
    x1 = min(int(tensor["width"]), x0 + bw)
    y1 = min(int(tensor["height"]), y0 + bh)
    sxx, sxy, syy = tensor["sat_jxx"], tensor["sat_jxy"], tensor["sat_jyy"]
    sgx, sgy = tensor["sat_gx"], tensor["sat_gy"]
    jxx = int(sxx[y1, x1] - sxx[y0, x1] - sxx[y1, x0] + sxx[y0, x0])
    jxy = int(sxy[y1, x1] - sxy[y0, x1] - sxy[y1, x0] + sxy[y0, x0])
    jyy = int(syy[y1, x1] - syy[y0, x1] - syy[y1, x0] + syy[y0, x0])
    sum_gx = int(sgx[y1, x1] - sgx[y0, x1] - sgx[y1, x0] + sgx[y0, x0])
    sum_gy = int(sgy[y1, x1] - sgy[y0, x1] - sgy[y1, x0] + sgy[y0, x0])
    coh_energy = sum_gx * sum_gx + sum_gy * sum_gy
    tr = jxx + jyy
    det = jxx * jyy - jxy * jxy
    hi_edge = (tr > 0) and (8 * det <= tr * tr)
    split_00_11 = jxy <= 0
    return jxx, jxy, jyy, tr, coh_energy, hi_edge, split_00_11


def build_anisotropic_quadtree(
    canvas: PixelBitCanvas,
    *,
    q_z: np.ndarray | None = None,
    cluster_ids: np.ndarray | None = None,
    max_block_size: int = 16,
    flat_trace_per_px: int = 6400,
    hi_trace_per_px: int = 45000,
    hessian_corner_det: int = 900,
    haar_2x2_flat_thresh: int = 256,
    depth_flat_q: int = 80,
    depth_weight: int = 1,
    require_single_pal: bool = True,
    use_bayer_cancel: bool = True,
    pal_luma_tol: int = 0,
) -> tuple[list[dict[str, int]], dict[str, Any]]:
    """Build exact zero-float anisotropic dyadic quadtree matching C++20 `IntegerStructureTensor::build_quadtree`.

    Upgrades:
      - 2-Jet integer Hessian (`K = Lxx*Lyy - Lxy^2`) for point-local elliptic corner detection (`K > 0`, rejecting Bayer saddles `K < 0`).
      - Zero-halo intra-block `2x2` integer Haar wavelet detail (`E_Haar = dx^2 + dy^2 + dxy^2`).
      - Signed-sum Bayer spectral parity cancellation (`C_coherent = (sum Gx)^2 + (sum Gy)^2 <= flat * area^2`).
    """
    rgba = canvas.to_rgba8()
    if q_z is None and canvas.depth is not None:
        q_z = _quantize_depth_i16_arr(canvas.depth, 100.0)
    tensor = compute_integer_structure_tensor(rgba, q_z=q_z, depth_weight=depth_weight)
    h, w = canvas.height, canvas.width
    pal = canvas.indices
    luma = tensor["luma"]
    gx_l = tensor["gx_luma"]
    gy_l = tensor["gy_luma"]
    h_det = tensor["hessian_det"]

    max_blk = 1
    lim = max(1, min(int(max_block_size), 64))
    while max_blk < lim:
        max_blk <<= 1

    leaves: list[dict[str, int]] = []

    def visit(x0: int, y0: int, sz: int) -> None:
        if x0 >= w or y0 >= h:
            return
        if sz == 1:
            _jxx, _jxy, _jyy, _tr, _coh, _hi_edge, split_00_11 = _query_tensor_sat(tensor, x0, y0, 1, 1)
            sub_exp = 1 if int(h_det[y0, x0]) > int(hessian_corner_det) else 0
            leaves.append(
                {
                    "x0": x0,
                    "y0": y0,
                    "size": 1,
                    "dominant_pal": int(pal[y0, x0]),
                    "cluster_id": int(cluster_ids[y0, x0]) if cluster_ids is not None else 0,
                    "split_diag_00_11": 1 if split_00_11 else 0,
                    "subpixel_expand": sub_exp,
                    "mean_gx": int(max(-32767, min(32767, int(gx_l[y0, x0])))),
                    "mean_gy": int(max(-32767, min(32767, int(gy_l[y0, x0])))),
                }
            )
            return

        if x0 + sz <= w and y0 + sz <= h:
            _jxx, _jxy, _jyy, _tr, coh, _hi_edge, split_00_11 = _query_tensor_sat(tensor, x0, y0, sz, sz)
            area = sz * sz
            split_diag = split_00_11
            if sz == 2:
                # Zero-halo intra-block 2x2 integer Haar wavelet
                l00, l10 = int(luma[y0, x0]), int(luma[y0, x0 + 1])
                l01, l11 = int(luma[y0 + 1, x0]), int(luma[y0 + 1, x0 + 1])
                dx_h = (l00 - l10) + (l01 - l11)
                dy_h = (l00 - l01) + (l10 - l11)
                dxy_h = (l00 - l10) - (l01 - l11)
                e_haar = dx_h * dx_h + dy_h * dy_h + dxy_h * dxy_h
                if e_haar > 0:
                    split_diag = (dx_h * dy_h) <= 0
                tensor_flat = e_haar <= int(haar_2x2_flat_thresh)
            elif use_bayer_cancel:
                tensor_flat = coh <= int(flat_trace_per_px) * area * area
            else:
                _ixx, _ixy, _iyy, tr_in, _icoh, _ihe, _ispl = _query_tensor_sat(tensor, x0 + 1, y0 + 1, sz - 2, sz - 2)
                in_area = (sz - 2) * (sz - 2)
                tensor_flat = tr_in <= int(flat_trace_per_px) * in_area

            if tensor_flat:
                p_sub = pal[y0 : y0 + sz, x0 : x0 + sz]
                ref_pal = int(p_sub[0, 0])
                if int(pal_luma_tol) > 0:
                    l_sub = luma[y0 : y0 + sz, x0 : x0 + sz]
                    ok = (int(l_sub.max()) - int(l_sub.min())) <= int(pal_luma_tol)
                else:
                    ok = (not require_single_pal) or bool(np.all(p_sub == ref_pal))
                ref_cl = 0
                if ok and cluster_ids is not None:
                    c_sub = cluster_ids[y0 : y0 + sz, x0 : x0 + sz]
                    ref_cl = int(c_sub[0, 0])
                    ok = bool(np.all(c_sub == ref_cl))
                if ok and q_z is not None:
                    z_sub = q_z[y0 : y0 + sz, x0 : x0 + sz]
                    ok = (int(z_sub.max()) - int(z_sub.min())) <= depth_flat_q
                if ok:
                    sgx = int(gx_l[y0 : y0 + sz, x0 : x0 + sz].sum())
                    sgy = int(gy_l[y0 : y0 + sz, x0 : x0 + sz].sum())
                    mgx = _trunc_div_i64(sgx, area)
                    mgy = _trunc_div_i64(sgy, area)
                    leaves.append(
                        {
                            "x0": x0,
                            "y0": y0,
                            "size": sz,
                            "dominant_pal": ref_pal,
                            "cluster_id": ref_cl,
                            "split_diag_00_11": 1 if split_diag else 0,
                            "subpixel_expand": 0,
                            "mean_gx": max(-32767, min(32767, mgx)),
                            "mean_gy": max(-32767, min(32767, mgy)),
                        }
                    )
                    return

        half = sz >> 1
        visit(x0, y0, half)
        visit(x0 + half, y0, half)
        visit(x0, y0 + half, half)
        visit(x0 + half, y0 + half, half)

    for by in range(0, h, max_blk):
        for bx in range(0, w, max_blk):
            visit(bx, by, max_blk)

    return leaves, tensor


def hash_quadtree_leaves(leaves: Sequence[dict[str, int]]) -> int:
    """Bit-exact 64-bit hash matching C++20 `IntegerStructureTensor::hash_leaves(...)`."""
    h = _StateHasher64()
    h.feed_u32(len(leaves))
    for l in leaves:
        h.feed_u16(l["x0"])
        h.feed_u16(l["y0"])
        h.feed_u16(l["size"])
        h.feed_u8(l["dominant_pal"])
        h.feed_u8(l["cluster_id"])
        h.feed_u8(l["split_diag_00_11"])
        h.feed_u8(l["subpixel_expand"])
    return h.finish()


def compile_anisotropic_depth_canvas(
    canvas: PixelBitCanvas,
    depth_map: np.ndarray,
    out_prefix: str | Path,
    *,
    cluster_ids: np.ndarray | None = None,
    cam_pos: Sequence[float] = (0.0, -12.0, 2.5),
    target: Sequence[float] = (0.0, 0.0, 2.5),
    fov_h_deg: float = 54.0,
    max_block_size: int = 16,
    flat_trace_per_px: int = 6400,
    hi_trace_per_px: int = 45000,
    hessian_corner_det: int = 900,
    haar_2x2_flat_thresh: int = 256,
    depth_flat_q: int = 80,
    require_single_pal: bool = True,
    use_bayer_cancel: bool = True,
    pal_luma_tol: int = 0,
    selective_subpixel: bool = True,
    anisotropic_rect_merge: bool = True,
    tuck_tjunction_deg: float = 35.0,
    micro_relief_scale: float = 0.35,
    dyadic_depth: int = 9,
    compile_vgm: bool = True,
) -> dict[str, Any]:
    """Pre-QEM Optical Isomorphism Compiler:
      - Coalesces low-energy planar dyadic blocks into perspective-compensated anamorphic macro-quads (0 gaps at 0 deg!).
      - Splits every quad diagonal parallel to optical creases via `Jxy <= 0`.
      - Selectively allocates 2x2 rippled sub-pixel apertures only where `Trace` or `Det` crosses high-information threshold.
      - Populates micro-relief vertex normals from integer Scharr luminance gradients `(Gx, Gy)`.
      - Packs `c8 = (cluster_id & 0x3F) | ((sub_quad & 3) << 6)` and `i8 = splitmix64_hash & 0xFF` into `VGM3`!
    """
    h, w = canvas.height, canvas.width
    d_arr = np.asarray(depth_map, dtype=np.float32).reshape(h, w)
    qz = _quantize_depth_i16_arr(d_arr, 100.0)
    cl_arr = np.zeros((h, w), dtype=np.uint8) if cluster_ids is None else np.asarray(cluster_ids, dtype=np.uint8).reshape(h, w)

    leaves, tensor = build_anisotropic_quadtree(
        canvas,
        q_z=qz,
        cluster_ids=cl_arr,
        max_block_size=max_block_size,
        flat_trace_per_px=flat_trace_per_px,
        hi_trace_per_px=hi_trace_per_px,
        hessian_corner_det=hessian_corner_det,
        haar_2x2_flat_thresh=haar_2x2_flat_thresh,
        depth_flat_q=depth_flat_q,
        depth_weight=1,
        require_single_pal=require_single_pal,
        use_bayer_cancel=use_bayer_cancel,
        pal_luma_tol=pal_luma_tol,
    )

    fwd, right, up = PHOTO.camera_basis(cam_pos, target)
    fwd32, right32, up32 = fwd.astype(np.float32), right.astype(np.float32), up.astype(np.float32)
    cpos = np.asarray(cam_pos, dtype=np.float32)
    cx, cy = w * 0.5, h * 0.5
    fx = float(0.5 * w / math.tan(0.5 * math.radians(fov_h_deg)))
    inv_fx = np.float32(1.0 / fx)
    rgb_full = canvas.to_rgb_f32()

    # Build vertex/triangle lists for exact corner-ray anamorphic macro-quads + selective 2x2 sub-pixels
    pos_list: list[np.ndarray] = []
    norm_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    cav_list: list[float] = []
    int_list: list[float] = []
    tri_list: list[tuple[int, int, int]] = []
    subpixel_leaves = 0
    macro_quads = 0

    def emit_quad(
        u0: float, v0: float, u1: float, v1: float,
        d_val: float, rgb3: np.ndarray,
        cl_id: int, sub_q: int, px_hash_u8: int,
        diag_00_11: bool, gx_v: float, gy_v: float,
    ) -> None:
        base_v = len(pos_list)
        # Exact 4 pinhole corner rays covering [u0..u1] x [v0..v1] -> mathematically 0.000 px gaps at 0 deg!
        corners_uv = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
        # Micro-relief normal tilted by integer luminance Scharr gradient (Gx, Gy)
        nx_c = -gx_v * micro_relief_scale / 512.0
        ny_c = gy_v * micro_relief_scale / 512.0
        nvec = (-fwd32) + np.float32(nx_c) * right32 + np.float32(ny_c) * up32
        nlen = float(np.linalg.norm(nvec))
        nvec = nvec / np.float32(max(nlen, 1e-6))

        c8_val = ((int(cl_id) & 0x3F) | ((int(sub_q) & 0x03) << 6)) / 255.0
        i8_val = (int(px_hash_u8) & 0xFF) / 255.0

        for cu, cv in corners_uv:
            xn = (cu - cx) * inv_fx
            yn = (cv - cy) * inv_fx
            rdir = fwd32 + np.float32(xn) * right32 - np.float32(yn) * up32
            pos_list.append(cpos + np.float32(d_val) * rdir)
            norm_list.append(nvec)
            rgb_list.append(rgb3)
            cav_list.append(c8_val)
            int_list.append(i8_val)

        # Eigenvector diagonal alignment: Jxy <= 0 -> (0,0)-(1,1), else (1,0)-(0,1)
        if diag_00_11:
            tri_list.append((base_v + 0, base_v + 2, base_v + 1))
            tri_list.append((base_v + 0, base_v + 3, base_v + 2))
        else:
            tri_list.append((base_v + 0, base_v + 3, base_v + 1))
            tri_list.append((base_v + 1, base_v + 3, base_v + 2))

    # Optional Orientation-Adaptive 2-Pass O(N log N) 2D Maximal-Rectangle Coalescing (D2 + D10):
    # Precomputes exact per-leaf depth bounds & area-weighted gradients once, partitions planar
    # leaves by (cluster_id, dominant_pal), runs both Horiz->Vert and Vert->Horiz greedy passes,
    # and deterministically selects argmin_rects(HV, VH) (breaking ties to HV) -> strictly <= HV
    # vertices on every input while keeping exact single-normalization gradients and scanline order!
    emitted_rects: list[dict[str, int]] = []
    if anisotropic_rect_merge and leaves:
        def _merge_hv(group: list[dict[str, int]]) -> list[dict[str, int]]:
            h_rects: list[dict[str, int]] = []
            slf = sorted(group, key=lambda l: (l["y0"], l["h"], l["x0"]))
            cur = dict(slf[0])
            for nxt in slf[1:]:
                if (
                    nxt["y0"] == cur["y0"]
                    and nxt["h"] == cur["h"]
                    and nxt["x0"] == cur["x0"] + cur["w"]
                ):
                    nmin = min(cur["d_min"], nxt["d_min"])
                    nmax = max(cur["d_max"], nxt["d_max"])
                    if nmax - nmin <= depth_flat_q:
                        cur["w"] += nxt["w"]
                        cur["d_min"] = nmin
                        cur["d_max"] = nmax
                        cur["sum_gx"] += nxt["sum_gx"]
                        cur["sum_gy"] += nxt["sum_gy"]
                        cur["area"] += nxt["area"]
                        continue
                h_rects.append(cur)
                cur = dict(nxt)
            h_rects.append(cur)
            sh = sorted(h_rects, key=lambda r: (r["x0"], r["w"], r["y0"]))
            out_r: list[dict[str, int]] = []
            vcur = sh[0]
            for vnxt in sh[1:]:
                if (
                    vnxt["x0"] == vcur["x0"]
                    and vnxt["w"] == vcur["w"]
                    and vnxt["y0"] == vcur["y0"] + vcur["h"]
                ):
                    nmin = min(vcur["d_min"], vnxt["d_min"])
                    nmax = max(vcur["d_max"], vnxt["d_max"])
                    if nmax - nmin <= depth_flat_q:
                        vcur["h"] += vnxt["h"]
                        vcur["d_min"] = nmin
                        vcur["d_max"] = nmax
                        vcur["sum_gx"] += vnxt["sum_gx"]
                        vcur["sum_gy"] += vnxt["sum_gy"]
                        vcur["area"] += vnxt["area"]
                        continue
                out_r.append(vcur)
                vcur = vnxt
            out_r.append(vcur)
            return out_r

        def _merge_vh(group: list[dict[str, int]]) -> list[dict[str, int]]:
            v_rects: list[dict[str, int]] = []
            slf = sorted(group, key=lambda l: (l["x0"], l["w"], l["y0"]))
            cur = dict(slf[0])
            for nxt in slf[1:]:
                if (
                    nxt["x0"] == cur["x0"]
                    and nxt["w"] == cur["w"]
                    and nxt["y0"] == cur["y0"] + cur["h"]
                ):
                    nmin = min(cur["d_min"], nxt["d_min"])
                    nmax = max(cur["d_max"], nxt["d_max"])
                    if nmax - nmin <= depth_flat_q:
                        cur["h"] += nxt["h"]
                        cur["d_min"] = nmin
                        cur["d_max"] = nmax
                        cur["sum_gx"] += nxt["sum_gx"]
                        cur["sum_gy"] += nxt["sum_gy"]
                        cur["area"] += nxt["area"]
                        continue
                v_rects.append(cur)
                cur = dict(nxt)
            v_rects.append(cur)
            sv = sorted(v_rects, key=lambda r: (r["y0"], r["h"], r["x0"]))
            out_r: list[dict[str, int]] = []
            hcur = sv[0]
            for hnxt in sv[1:]:
                if (
                    hnxt["y0"] == hcur["y0"]
                    and hnxt["h"] == hcur["h"]
                    and hnxt["x0"] == hcur["x0"] + hcur["w"]
                ):
                    nmin = min(hcur["d_min"], hnxt["d_min"])
                    nmax = max(hcur["d_max"], hnxt["d_max"])
                    if nmax - nmin <= depth_flat_q:
                        hcur["w"] += hnxt["w"]
                        hcur["d_min"] = nmin
                        hcur["d_max"] = nmax
                        hcur["sum_gx"] += hnxt["sum_gx"]
                        hcur["sum_gy"] += hnxt["sum_gy"]
                        hcur["area"] += hnxt["area"]
                        continue
                out_r.append(hcur)
                hcur = hnxt
            out_r.append(hcur)
            return out_r

        groups: dict[tuple[int, int], list[dict[str, int]]] = {}
        for lf in leaves:
            sz = lf["size"]
            x0, y0 = lf["x0"], lf["y0"]
            r = dict(lf)
            r["w"] = sz
            r["h"] = sz
            if lf["subpixel_expand"] != 0:
                emitted_rects.append(r)
                continue
            if sz == 1:
                zv = int(qz[y0, x0])
                dmin = dmax = zv
                area = 1
            else:
                nz = qz[y0 : y0 + sz, x0 : x0 + sz]
                dmin = int(nz.min())
                dmax = int(nz.max())
                area = sz * sz
            r["d_min"] = dmin
            r["d_max"] = dmax
            r["area"] = area
            r["sum_gx"] = int(lf["mean_gx"]) * area
            r["sum_gy"] = int(lf["mean_gy"]) * area
            groups.setdefault((lf["cluster_id"], lf["dominant_pal"]), []).append(r)

        for gk in sorted(groups.keys()):
            grp = groups[gk]
            if len(grp) <= 2:
                chosen = _merge_hv(grp)
            else:
                cand_hv = _merge_hv(grp)
                cand_vh = _merge_vh(grp)
                chosen = cand_hv if len(cand_hv) <= len(cand_vh) else cand_vh
            for r in chosen:
                r["mean_gx"] = max(-32767, min(32767, _trunc_div_i64(r["sum_gx"], r["area"])))
                r["mean_gy"] = max(-32767, min(32767, _trunc_div_i64(r["sum_gy"], r["area"])))
                emitted_rects.append(r)

        # Preserve canonical scanline ordering (y0, x0) for deterministic vertex emission
        emitted_rects.sort(key=lambda r: (r["y0"], r["x0"]))
    else:
        for lf in leaves:
            r = dict(lf)
            r["w"] = lf["size"]
            r["h"] = lf["size"]
            emitted_rects.append(r)

    # Build per-pixel emitted macro-quad size map for zero-extra-vertex T-junction tucked lip sealing
    leaf_sz_map = np.ones((h, w), dtype=np.uint16)
    for lf in emitted_rects:
        leaf_sz_map[lf["y0"] : lf["y0"] + lf["h"], lf["x0"] : lf["x0"] + lf["w"]] = max(lf["w"], lf["h"])
    tan_tuck = math.tan(math.radians(max(0.0, min(65.0, float(tuck_tjunction_deg))))) if tuck_tjunction_deg > 0.0 else 0.0
    dyadic_lsb_m = 1.0 / float(1 << max(1, int(dyadic_depth)))
    tucked_edges = 0

    for lf in emitted_rects:
        x0, y0, rw, rh = lf["x0"], lf["y0"], lf["w"], lf["h"]
        cl_id = lf["cluster_id"]
        diag = bool(lf["split_diag_00_11"])
        gx_v, gy_v = float(lf["mean_gx"]), float(lf["mean_gy"])
        d_mean = float(np.mean(d_arr[y0 : y0 + rh, x0 : x0 + rw]))
        rgb0 = rgb_full[y0, x0]
        h_u8 = int(int(canvas_cell_hash(canvas.seed, x0, y0, 4040)) & 0xFF)

        if rw > 1 or rh > 1:
            macro_quads += 1
            u0_f, v0_f, u1_f, v1_f = float(x0), float(y0), float(x0 + rw), float(y0 + rh)
            d_emit = d_mean
            if tan_tuck > 0.0:
                my_sz = max(rw, rh)
                dilated = False
                # Check each boundary strip for strictly finer same-cluster neighbor -> dilate tucked lip +1 dyadic LSB behind!
                if x0 > 0:
                    nb_s = leaf_sz_map[y0 : y0 + rh, x0 - 1]
                    nb_c = cl_arr[y0 : y0 + rh, x0 - 1]
                    m = (nb_s < my_sz) & (nb_c == cl_id)
                    if np.any(m):
                        dd = float(np.max(np.abs(d_arr[y0 : y0 + rh, x0 - 1][m] - d_mean)))
                        u0_f -= min(0.45, dd * tan_tuck * fx / max(1e-3, d_mean) + 0.06)
                        dilated = True
                if x0 + rw < w:
                    nb_s = leaf_sz_map[y0 : y0 + rh, x0 + rw]
                    nb_c = cl_arr[y0 : y0 + rh, x0 + rw]
                    m = (nb_s < my_sz) & (nb_c == cl_id)
                    if np.any(m):
                        dd = float(np.max(np.abs(d_arr[y0 : y0 + rh, x0 + rw][m] - d_mean)))
                        u1_f += min(0.45, dd * tan_tuck * fx / max(1e-3, d_mean) + 0.06)
                        dilated = True
                if y0 > 0:
                    nb_s = leaf_sz_map[y0 - 1, x0 : x0 + rw]
                    nb_c = cl_arr[y0 - 1, x0 : x0 + rw]
                    m = (nb_s < my_sz) & (nb_c == cl_id)
                    if np.any(m):
                        dd = float(np.max(np.abs(d_arr[y0 - 1, x0 : x0 + rw][m] - d_mean)))
                        v0_f -= min(0.45, dd * tan_tuck * fx / max(1e-3, d_mean) + 0.06)
                        dilated = True
                if y0 + rh < h:
                    nb_s = leaf_sz_map[y0 + rh, x0 : x0 + rw]
                    nb_c = cl_arr[y0 + rh, x0 : x0 + rw]
                    m = (nb_s < my_sz) & (nb_c == cl_id)
                    if np.any(m):
                        dd = float(np.max(np.abs(d_arr[y0 + rh, x0 : x0 + rw][m] - d_mean)))
                        v1_f += min(0.45, dd * tan_tuck * fx / max(1e-3, d_mean) + 0.06)
                        dilated = True
                if dilated:
                    d_emit = d_mean + dyadic_lsb_m
                    tucked_edges += 1
            emit_quad(u0_f, v0_f, u1_f, v1_f, d_emit, rgb0, cl_id, 0, h_u8, diag, gx_v, gy_v)
        elif selective_subpixel and lf["subpixel_expand"] == 1:
            subpixel_leaves += 1
            # 2x2 selective sub-pixel aperture with subtle directional gradient shifts + staggered micro-depth!
            xr = min(w - 1, x0 + 1)
            yd = min(h - 1, y0 + 1)
            c_r, c_d, c_rd = rgb_full[y0, xr], rgb_full[yd, x0], rgb_full[yd, xr]
            sub_cols = (
                rgb0,
                np.clip(rgb0 * 0.78 + c_r * 0.22, 0.0, 1.0),
                np.clip(rgb0 * 0.78 + c_d * 0.22, 0.0, 1.0),
                np.clip(rgb0 * 0.74 + c_rd * 0.26, 0.0, 1.0),
            )
            sub_rects = (
                (x0, y0, x0 + 0.5, y0 + 0.5, 0.00),
                (x0 + 0.5, y0, x0 + 1.0, y0 + 0.5, 0.06),
                (x0, y0 + 0.5, x0 + 0.5, y0 + 1.0, 0.12),
                (x0 + 0.5, y0 + 0.5, x0 + 1.0, y0 + 1.0, 0.18),
            )
            for sq, (su0, sv0, su1, sv1, dz_off) in enumerate(sub_rects):
                sh_u8 = int(int(canvas_cell_hash(canvas.seed, x0 * 2 + (sq & 1), y0 * 2 + (sq >> 1), 4041)) & 0xFF)
                emit_quad(su0, sv0, su1, sv1, d_mean + dz_off, sub_cols[sq], cl_id, sq, sh_u8, diag, gx_v, gy_v)
        else:
            emit_quad(float(x0), float(y0), float(x0 + 1), float(y0 + 1), d_mean, rgb0, cl_id, 0, h_u8, diag, gx_v, gy_v)

    pos_a = np.asarray(pos_list, dtype=np.float32)
    norm_a = np.asarray(norm_list, dtype=np.float32)
    rgb_a = np.asarray(rgb_list, dtype=np.float32)
    cav_a = np.asarray(cav_list, dtype=np.float32)
    int_a = np.asarray(int_list, dtype=np.float32)
    tris_a = np.asarray(tri_list, dtype=np.uint32)

    out_p = Path(out_prefix)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    vmh1_path = Path(f"{out_p}.vmh1")
    VGM.write_vmh1(
        vmh1_path,
        pos_a,
        norm_a,
        tris_a,
        cav=cav_a,
        inten=int_a,
        rgb=rgb_a,
        has_rgb=np.ones(len(pos_a), dtype=np.uint8),
        res_m=0.05,
    )
    build_res = None
    if compile_vgm:
        build_res = VGM.compile_vgm_dag(
            vmh1_path,
            out_p,
            color_mode="nearest",
            dyadic_depth=dyadic_depth,
            emit=("lod0", "root"),
        )

    uniform_verts = w * h * 4
    actual_verts = len(pos_a)
    return {
        "build": build_res,
        "vmh1_path": vmh1_path,
        "vgm_macro_path": build_res.vgm_macro_path if build_res is not None else None,
        "leaves": leaves,
        "emitted_rects": emitted_rects,
        "leaves_hash": hash_quadtree_leaves(leaves),
        "tensor": tensor,
        "macro_quads": macro_quads,
        "tucked_macro_quads": tucked_edges,
        "subpixel_leaves": subpixel_leaves,
        "actual_verts": actual_verts,
        "uniform_verts": uniform_verts,
        "vertex_reduction": float(uniform_verts) / float(max(1, actual_verts)),
        "mesh": {"pos": pos_a, "norm": norm_a, "tris": tris_a, "rgb": rgb_a, "cav": cav_a, "inten": int_a},
    }


# ============================================================================
# Upgrade 3: 64-Byte Coherent Cluster Coalescer, 4 KB Slab & Godot 4.7 Shader
# ============================================================================
CLUSTER_FLAG_ACTIVE       = 1 << 0
CLUSTER_FLAG_IMMUNE_FLASH = 1 << 1
CLUSTER_FLAG_SHATTER      = 1 << 2
CLUSTER_FLAG_HOP          = 1 << 3
CLUSTER_FLAG_WAVE_EMITTER = 1 << 4

FLASH_NONE         = 0
FLASH_WHITE_STROBE = 1
FLASH_PURPLE_MOCK  = 2
FLASH_GOLD_AURA    = 3


def coalesce_coherent_clusters(
    canvas: PixelBitCanvas,
    depth_map: np.ndarray,
    *,
    explicit_cluster_map: np.ndarray | None = None,
    fg_mask: np.ndarray | None = None,
    mode: str = "auto",
    target_clusters: int = 8,
    immune_clusters: Sequence[int] = (0,),
    depth_jump_m: float = 0.85,
    slope_tol_m: float = 0.30,
    max_clusters: int = 64,
    hop_hz: float = 6.0,
) -> dict[str, Any]:
    """Coherent cluster coalescer emitting up to 64 `VgmCoherentCluster64` descriptors (`4 KB` UBO slab).

    Modes:
      - `"explicit"` (when `explicit_cluster_map` is provided): binds user mask directly.
      - `"watershed_rag"` (or `"auto"` when `fg_mask` is provided): topological geodesic watershed inside
        foreground support `fg_mask` using hinged depth + Scharr edge + chroma barrier cost, followed by
        deterministic Region Adjacency Graph (RAG) agglomerative merge protecting narrow anatomical necks.
      - `"flood_depth"` (default when `fg_mask is None`): linear-time 4-connected depth-jump flood-fill.
    """
    h, w = canvas.height, canvas.width
    d_arr = np.asarray(depth_map, dtype=np.float32).reshape(h, w)

    use_mode = mode
    if explicit_cluster_map is not None:
        use_mode = "explicit"
    elif mode == "auto":
        use_mode = "watershed_rag" if fg_mask is not None else "flood_depth"

    if use_mode == "explicit":
        assert explicit_cluster_map is not None
        cl_map = np.asarray(explicit_cluster_map, dtype=np.uint8).reshape(h, w).copy()
        cl_map = np.minimum(cl_map, np.uint8(max_clusters - 1))
    elif use_mode == "watershed_rag":
        fg = (
            np.asarray(fg_mask, dtype=bool).reshape(h, w)
            if fg_mask is not None
            else (canvas.indices != 0)
        )
        cl_map = _watershed_rag_partition(
            canvas.to_rgba8(),
            d_arr,
            fg,
            target_clusters=max(1, min(int(target_clusters), int(max_clusters) - 1)),
            slope_tol_m=float(slope_tol_m),
        )
    else:
        # Linear-time 4-connected integer flood-fill over quantized depth strata
        cl_map = np.zeros((h, w), dtype=np.uint8)
        visited = np.zeros((h, w), dtype=bool)
        idx = canvas.indices
        next_cid = 1
        for y0 in range(h):
            for x0 in range(w):
                if visited[y0, x0] or idx[y0, x0] == 0:
                    continue
                if next_cid >= max_clusters:
                    break
                stack = [(x0, y0)]
                visited[y0, x0] = True
                comp: list[tuple[int, int]] = []
                while stack:
                    cx_i, cy_i = stack.pop()
                    comp.append((cx_i, cy_i))
                    d0 = float(d_arr[cy_i, cx_i])
                    for nx_i, ny_i in ((cx_i + 1, cy_i), (cx_i - 1, cy_i), (cx_i, cy_i + 1), (cx_i, cy_i - 1)):
                        if 0 <= nx_i < w and 0 <= ny_i < h and not visited[ny_i, nx_i] and idx[ny_i, nx_i] != 0:
                            if abs(float(d_arr[ny_i, nx_i]) - d0) <= depth_jump_m:
                                visited[ny_i, nx_i] = True
                                stack.append((nx_i, ny_i))
                if len(comp) >= 8:
                    for cx_i, cy_i in comp:
                        cl_map[cy_i, cx_i] = next_cid
                    next_cid += 1

    immune_set = {int(c) for c in immune_clusters}
    clusters: list[dict[str, Any]] = []
    for cid in range(64):
        clusters.append(
            {
                "cluster_id": cid,
                "centroid_qx": 0,
                "centroid_qy": 0,
                "centroid_qz": 0,
                "axis_x": 127,
                "axis_y": 0,
                "axis_z": 0,
                "pixel_count": 0,
                "dx_q": 0,
                "dy_q": 0,
                "dz_q": 0,
                "recoil_px": 0,
                "shock_ox": 0,
                "shock_oy": 0,
                "shock_oz": 0,
                "shock_tick": 0,
                "ripple_phase": 0.0,
                "ripple_amp": 0.0,
                "blowup_t": 0.0,
                "seed_salt": 0,
                "flash_mode": FLASH_NONE,
                "flash_strength": 0,
                "flags": 0,
                "shock_radius_q": 0,
                "hop_hz_q8": int(round(hop_hz * 256.0)),
                "hash_tag": 0,
            }
        )

    present_ids = sorted(int(c) for c in np.unique(cl_map).tolist() if c < 64)
    for cid in present_ids:
        ys, xs = np.nonzero(cl_map == cid)
        cnt = len(xs)
        if cnt == 0:
            continue
        cx_m = int(round(float(np.mean(xs)) - w * 0.5))
        cy_m = int(round(float(np.mean(ys)) - h * 0.5))
        cz_m = int(round(float(np.mean(d_arr[ys, xs])) * 100.0))

        # Integer 2x2 covariance principal axis (x, y) scaled * 127
        dx = xs.astype(np.int64) - int(round(float(np.mean(xs))))
        dy = ys.astype(np.int64) - int(round(float(np.mean(ys))))
        cxx = int(np.sum(dx * dx))
        cxy = int(np.sum(dx * dy))
        cyy = int(np.sum(dy * dy))
        if cxx + cyy > 0:
            ang = 0.5 * math.atan2(2.0 * cxy, float(cxx - cyy))
            ax_x = int(max(-127, min(127, round(math.cos(ang) * 127.0))))
            ax_y = int(max(-127, min(127, round(math.sin(ang) * 127.0))))
        else:
            ax_x, ax_y = 127, 0

        cl = clusters[cid]
        cl["centroid_qx"] = max(-32767, min(32767, cx_m))
        cl["centroid_qy"] = max(-32767, min(32767, cy_m))
        cl["centroid_qz"] = max(-32767, min(32767, cz_m))
        cl["axis_x"] = ax_x
        cl["axis_y"] = ax_y
        cl["axis_z"] = 0
        cl["pixel_count"] = min(65535, cnt)
        cl["flags"] = CLUSTER_FLAG_ACTIVE | (CLUSTER_FLAG_IMMUNE_FLASH if cid in immune_set else 0)

    return {"cluster_map": cl_map, "clusters": clusters, "active_ids": present_ids}


def step_causal_cluster_wave(
    clusters: list[dict[str, Any]],
    *,
    emitter_id: int,
    tick: int,
    ring_speed_q_per_tick: int = 5,
    ring_band_q: int = 36,
    hop_amp_q: int = 12,
    recoil_amp_px: int = 2,
    seed: int = 0x517CC1B727220A95,
) -> list[dict[str, Any]]:
    """Bit-exact Python mirror of C++20 `VgmClusterBank::step_causal_wave(...)`."""
    em = clusters[emitter_id]
    ox, oy, oz = int(em["centroid_qx"]), int(em["centroid_qy"]), int(em["centroid_qz"])
    ring_r = int(tick) * max(1, int(ring_speed_q_per_tick))
    band = max(1, int(ring_band_q))
    hop_lut = (0, 49, 90, 117, 127, 117, 90, 49, 0, 0, 0, 0, 0, 0, 0, 0)
    hop_hz_q8 = int(em["hop_hz_q8"]) if int(em["hop_hz_q8"]) > 0 else (6 << 8)
    hop_phase = ((int(tick) * hop_hz_q8) // 960) & 15

    for i, cl in enumerate(clusters):
        if (int(cl["flags"]) & CLUSTER_FLAG_ACTIVE) == 0:
            continue
        cl["shock_ox"] = ox
        cl["shock_oy"] = oy
        cl["shock_oz"] = oz
        cl["shock_tick"] = min(65535, int(tick))
        cl["shock_radius_q"] = max(0, min(65535, ring_r))
        cl["ripple_phase"] = float(tick) * (2.0 * math.pi / 60.0) * 3.0

        if i == emitter_id:
            hop_z = _trunc_div_i64(int(hop_amp_q) * hop_lut[hop_phase], 127)
            cl["dx_q"] = 0
            cl["dy_q"] = 0
            cl["dz_q"] = max(-32767, min(32767, hop_z))
            cl["recoil_px"] = 0
            cl["flash_mode"] = FLASH_GOLD_AURA
            cl["flash_strength"] = _trunc_div_i64(hop_lut[hop_phase] * 180, 127)
            continue

        if (int(cl["flags"]) & CLUSTER_FLAG_IMMUNE_FLASH) != 0:
            cl["dx_q"] = cl["dy_q"] = cl["dz_q"] = cl["recoil_px"] = 0
            cl["flash_mode"] = FLASH_NONE
            cl["flash_strength"] = 0
            continue

        ax = abs(int(cl["centroid_qx"]) - ox)
        ay = abs(int(cl["centroid_qy"]) - oy)
        d_xy = (ax + (ay >> 1)) if ax > ay else (ay + (ax >> 1))
        delta = ring_r - d_xy
        if 0 <= delta < band:
            dir_x = 1 if int(cl["centroid_qx"]) >= ox else -1
            env = _trunc_div_i64((band - delta) * 255, band)
            strobe = (int(tick) + i) & 1
            cl["flash_mode"] = FLASH_WHITE_STROBE if strobe else FLASH_PURPLE_MOCK
            cl["flash_strength"] = max(0, min(255, env))
            rec_amp = int(recoil_amp_px)
            rec_bias = (band // 2) if rec_amp >= 0 else -(band // 2)
            rec = _trunc_div_i64(rec_amp * (band - delta) + rec_bias, band)
            rec_signed = max(1, rec) if rec_amp >= 0 else min(-1, rec)
            cl["recoil_px"] = max(-32767, min(32767, dir_x * rec_signed))
            cl["dx_q"] = max(-32767, min(32767, dir_x * rec * 4))
            cl["dy_q"] = 0
            cl["dz_q"] = 0
        else:
            cl["flash_mode"] = FLASH_NONE
            cl["flash_strength"] = 0
            cl["recoil_px"] = cl["dx_q"] = cl["dy_q"] = cl["dz_q"] = 0

        cl["hash_tag"] = _StateHasher64.mix64((int(seed) & 0xFFFFFFFFFFFFFFFF) ^ (i << 32) ^ int(tick)) & 0xFFFFFFFF
    return clusters


def pack_cluster_bank_4kb(clusters: Sequence[dict[str, Any]]) -> bytes:
    """Pack 64 `VgmCoherentCluster64` structs into an exact `4,096`-byte binary slab matching C++20 layout."""
    out = bytearray()
    for i in range(64):
        cl = clusters[i] if i < len(clusters) else {}
        out.extend(
            struct.pack(
                "<hhhhhhhHhhhhhhhHfffIBBBBHHII",
                int(cl.get("centroid_qx", 0)),
                int(cl.get("centroid_qy", 0)),
                int(cl.get("centroid_qz", 0)),
                0,
                int(cl.get("axis_x", 127)),
                int(cl.get("axis_y", 0)),
                int(cl.get("axis_z", 0)),
                int(cl.get("pixel_count", 0)) & 0xFFFF,
                int(cl.get("dx_q", 0)),
                int(cl.get("dy_q", 0)),
                int(cl.get("dz_q", 0)),
                int(cl.get("recoil_px", 0)),
                int(cl.get("shock_ox", 0)),
                int(cl.get("shock_oy", 0)),
                int(cl.get("shock_oz", 0)),
                int(cl.get("shock_tick", 0)) & 0xFFFF,
                float(cl.get("ripple_phase", 0.0)),
                float(cl.get("ripple_amp", 0.0)),
                float(cl.get("blowup_t", 0.0)),
                int(cl.get("seed_salt", 0)) & 0xFFFFFFFF,
                int(cl.get("cluster_id", i)) & 0xFF,
                int(cl.get("flash_mode", 0)) & 0xFF,
                int(cl.get("flash_strength", 0)) & 0xFF,
                int(cl.get("flags", 0)) & 0xFF,
                int(cl.get("shock_radius_q", 0)) & 0xFFFF,
                int(cl.get("hop_hz_q8", 0)) & 0xFFFF,
                int(cl.get("hash_tag", 0)) & 0xFFFFFFFF,
                0,
            )
        )
    assert len(out) == 4096
    return bytes(out)


def cluster_bank_state_hash(clusters: Sequence[dict[str, Any]]) -> int:
    """Bit-exact 64-bit hash matching C++20 `VgmClusterBank::state_hash()`."""
    h = _StateHasher64()
    for i in range(64):
        cl = clusters[i]
        h.feed_u8(int(cl["cluster_id"]) & 0xFF)
        h.feed_u8(int(cl["flags"]) & 0xFF)
        h.feed_u8(int(cl["flash_mode"]) & 0xFF)
        h.feed_u8(int(cl["flash_strength"]) & 0xFF)
        h.feed_u16(int(cl["centroid_qx"]) & 0xFFFF)
        h.feed_u16(int(cl["centroid_qy"]) & 0xFFFF)
        h.feed_u16(int(cl["centroid_qz"]) & 0xFFFF)
        h.feed_u16(int(cl["dx_q"]) & 0xFFFF)
        h.feed_u16(int(cl["dy_q"]) & 0xFFFF)
        h.feed_u16(int(cl["dz_q"]) & 0xFFFF)
        h.feed_u16(int(cl["recoil_px"]) & 0xFFFF)
        h.feed_u16(int(cl["shock_radius_q"]) & 0xFFFF)
        h.feed_u16(int(cl["pixel_count"]) & 0xFFFF)
    return h.finish()


def make_coherent_cluster_blowup_gdshader(*, max_clusters: int = 64) -> str:
    """Godot 4.7 Spatial Shader for static `.vgm_macro` blowups driven solely by the cluster slab.

    Static geometry uploads ONCE; every 120 Hz frame uploads only `max_clusters x 64B` (default 4 KB for 64 clusters),
    decoding `c8` (`CUSTOM0.r`) -> `(cluster_id[6b], subpixel_quadrant[2b])` + per-draw `u_cluster_base` bank offset
    (enabling multi-actor diorama sets up to 1,024 banked clusters without altering the 14 B VGM3 vertex ABI!)
    and `i8` (`CUSTOM0.g`) -> `px_hash` to drive 3-phase chromatic ripples, causal shockwave strobes, recoil,
    and driver-invariant stateless ballistic shatter.
    """
    n = int(max(1, min(1024, max_clusters)))
    return f"""shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_opaque;

// Coherent Cluster Uniform Slab (default 64 clusters x 4 vec4 = 4,096 bytes -> ~800x PCIe compression;
// bankable up to 1,024 slots via per-actor `u_cluster_base` offset!)
// disp_recoil[id]  = vec4(dx_m, dy_m, dz_m, recoil_m)
// shock_origin[id] = vec4(ox_m, oy_m, oz_m, shock_radius_m)
// fx_params[id]    = vec4(ripple_phase, ripple_amp, blowup_t, flash_strength_01)
// meta_flags[id]   = vec4(flash_mode, flags_bits, axis_x, axis_y)
uniform vec4 u_disp_recoil[{n}];
uniform vec4 u_shock_origin[{n}];
uniform vec4 u_fx_params[{n}];
uniform vec4 u_meta_flags[{n}];
uniform int u_cluster_base = 0;
uniform float u_chroma_ripple_amp : hint_range(0.0, 0.25) = 0.055;

varying flat int v_cluster_id;
varying flat int v_sub_quad;
varying flat float v_px_hash;
varying vec4 v_fx;
varying vec4 v_meta;

// Driver-invariant pure-uint 32-bit integer avalanche hash (lowbias32 — zero sin/fract drift across GPUs!)
uint vgm_hash_u32(uint x) {{
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}}

void vertex() {{
    int c8 = int(round(CUSTOM0.r * 255.0));
    int cid = clamp((c8 & 63) + u_cluster_base, 0, {n - 1});
    int sq = (c8 >> 6) & 3;
    float pxh = CUSTOM0.g;

    vec4 dr = u_disp_recoil[cid];
    vec4 fx = u_fx_params[cid];
    vec4 mt = u_meta_flags[cid];

    // Live dyadic cluster displacement + horizontal recoil (Godot Y-up: x, z, -y)
    vec3 off = vec3(dr.x + dr.w, dr.z, -dr.y);

    // Stateless deterministic ballistic blowup driven solely by pure-uint integer hash of (i8, cid, sq)
    float bt = fx.z;
    if (bt > 0.0001) {{
        uint px_u = uint(clamp(int(round(pxh * 255.0)), 0, 255));
        uint h = vgm_hash_u32(px_u ^ (uint(cid) * 0x9E3779B9u) ^ (uint(sq) * 0x85EBCA6Bu));
        float h1 = float(h & 0xFFu) * (1.0 / 255.0);
        float h2 = float((h >> 8u) & 0xFFu) * (1.0 / 255.0);
        float h3 = float((h >> 16u) & 0xFFu) * (1.0 / 255.0);
        vec3 vel = vec3((h1 - 0.5) * 4.5, 2.5 + h2 * 4.0, (h3 - 0.5) * 4.5);
        off += vel * bt + vec3(0.0, -4.9 * bt * bt, 0.0);
    }}

    VERTEX += off;
    v_cluster_id = cid;
    v_sub_quad = sq;
    v_px_hash = pxh;
    v_fx = fx;
    v_meta = mt;
}}

void fragment() {{
    vec3 col = COLOR.rgb;

    // 120 Hz 3-phase chromatic sub-pixel ripple (0 deg anchor, +120/+240/0 deg on sub-quads 1..3)
    if (v_sub_quad > 0 && u_chroma_ripple_amp > 0.0) {{
        float ph = v_fx.x + float(v_sub_quad - 1) * 2.0943951;
        float w = sin(ph + v_px_hash * 6.2831853) * u_chroma_ripple_amp;
        vec3 tint = (v_sub_quad == 1) ? vec3(1.1, 0.9, 0.7)
                  : ((v_sub_quad == 2) ? vec3(0.75, 0.95, 1.15) : vec3(0.95, 1.05, 0.95));
        col = clamp(col + tint * w, vec3(0.0), vec3(1.0));
    }}

    // Causal shockwave FF6 white/purple hit-flash (skipped for immune architecture clusters)
    int fmode = int(round(v_meta.x));
    float fstr = clamp(v_fx.w, 0.0, 1.0);
    if (fmode == 1) {{
        col = mix(col, vec3(1.0, 0.99, 0.96), fstr * 0.88);
    }} else if (fmode == 2) {{
        col = mix(col, vec3(0.72, 0.24, 0.96), fstr * 0.80);
    }} else if (fmode == 3) {{
        col = mix(col, vec3(1.0, 0.86, 0.34), fstr * 0.38);
    }}

    ALBEDO = col;
}}
"""


# ============================================================================
# Upgrade 4 Helper: Generic 15-Bit SNES / FF6 BGR555 Quantizer + 1px Outliner
# ============================================================================
def quantize_snes_bgr555(
    image: str | Path | np.ndarray | Image.Image,
    *,
    target_width: int | None = None,
    target_height: int | None = None,
    shadow_indigo_shift: float = 0.20,
    dither_strength: float = 0.40,
    depth_map: np.ndarray | None = None,
    outline_depth_jump_m: float = 0.90,
    n_colors: int = 64,
    seed: int = 0x517CC1B727220A95,
) -> dict[str, Any]:
    """Quantize an RGB image to exact 15-bit SNES / FF6 BGR555 (5 bits/channel),
    applying muted slate-indigo shadow shifting, 4x4 Bayer dithering, and optional
    1px dark depth-silhouette outlines.
    """
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            sc = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
            arr = np.clip(np.round(arr * sc), 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr[..., :3], mode="RGB")

    if target_width is not None or target_height is not None:
        sw, sh = pil_img.size
        gw = int(target_width) if target_width is not None else max(1, int(round(sw * (target_height / max(1, sh)))))
        gh = int(target_height) if target_height is not None else max(1, int(round(sh * (target_width / max(1, sw)))))
        pil_img = pil_img.resize((gw, gh), Image.Resampling.BOX)

    rgb = np.asarray(pil_img, dtype=np.float32) / np.float32(255.0)
    h, w = rgb.shape[:2]

    # 1) Muted FF6 slate-indigo shadow shift in low-luminance regions
    if shadow_indigo_shift > 0.0:
        lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        shadow_w = np.clip((np.float32(0.45) - lum) / np.float32(0.45), 0.0, 1.0) ** np.float32(1.4)
        indigo = np.array([0.11, 0.13, 0.25], dtype=np.float32)
        mix_k = shadow_w[..., None] * np.float32(np.clip(shadow_indigo_shift, 0.0, 0.65))
        rgb = rgb * (np.float32(1.0) - mix_k) + indigo[None, None, :] * mix_k

    # 2) Gradient-aware 4x4 Ordered Bayer dithering before 5-bit BGR555 snapping
    #    (dithers smoothly shaded gradients/photos while keeping flat solid planes artifact-free!)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.int32), np.arange(w, dtype=np.int32), indexing="ij")
    rp = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    loc_grad = np.maximum.reduce(
        [
            np.max(np.abs(rgb - rp[:-2, 1:-1]), axis=-1),
            np.max(np.abs(rgb - rp[2:, 1:-1]), axis=-1),
            np.max(np.abs(rgb - rp[1:-1, :-2]), axis=-1),
            np.max(np.abs(rgb - rp[1:-1, 2:]), axis=-1),
        ]
    )
    grad_mask = (loc_grad > np.float32(0.0015)).astype(np.float32)
    bayer = (BAYER_4X4[yy & 3, xx & 3] - np.float32(0.5)) * np.float32(dither_strength / 16.0) * grad_mask
    rgb_d = np.clip(rgb + bayer[..., None], 0.0, 1.0)

    # Exact 15-bit SNES BGR555 levels: q5 in [0..31], expanded bit-replicated (q5 << 3) | (q5 >> 2)
    q5 = np.clip(np.round(rgb_d * np.float32(31.0)), 0, 31).astype(np.uint8)
    snes_u8 = ((q5 << np.uint8(3)) | (q5 >> np.uint8(2))).astype(np.uint8)

    # 3) Optional 1px dark slate-indigo depth-silhouette outlines
    outline_mask = np.zeros((h, w), dtype=bool)
    if depth_map is not None:
        dm = np.asarray(depth_map, dtype=np.float32)
        if dm.shape != (h, w):
            dm = np.asarray(Image.fromarray(dm, mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        dp = np.pad(dm, ((1, 1), (1, 1)), mode="edge")
        jump = np.maximum.reduce(
            [
                np.abs(dm - dp[:-2, 1:-1]),
                np.abs(dm - dp[2:, 1:-1]),
                np.abs(dm - dp[1:-1, :-2]),
                np.abs(dm - dp[1:-1, 2:]),
            ]
        )
        # Draw 1px outline on the foreground side of depth discontinuities
        near_nb = np.minimum.reduce([dp[:-2, 1:-1], dp[2:, 1:-1], dp[1:-1, :-2], dp[1:-1, 2:]])
        outline_mask = (jump >= np.float32(outline_depth_jump_m)) & (dm <= near_nb + np.float32(outline_depth_jump_m * 0.45))
        # Exact BGR555 dark outline color (q5 = (2, 2, 4) -> RGB (16, 16, 33))
        snes_u8[outline_mask] = np.array([16, 16, 33], dtype=np.uint8)

    # 4) Quantize cleanly to an 8-bit PixelBitCanvas whose palette entries are 100% exact SNES BGR555!
    k = max(4, min(255, int(n_colors)))
    res = photo_to_pixel_art(
        snes_u8,
        target_width=w,
        target_height=h,
        bpp=8,
        n_colors=k,
        palette="auto",
        dither_strength=0.0,
        seed=seed,
    )
    canvas: PixelBitCanvas = res["canvas"]
    # Snap every palette RGB entry strictly to exact 15-bit BGR555 bit-replicated levels!
    pq5 = np.clip(np.round(canvas.palette[:, :3].astype(np.float32) * (31.0 / 255.0)), 0, 31).astype(np.uint8)
    canvas.palette[:, :3] = (pq5 << np.uint8(3)) | (pq5 >> np.uint8(2))
    if depth_map is not None:
        dm = np.asarray(depth_map, dtype=np.float32)
        if dm.shape != (h, w):
            dm = np.asarray(Image.fromarray(dm, mode="F").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32)
        canvas.depth = dm.astype(np.float32)

    return {
        "canvas": canvas,
        "snes_rgb_u8": canvas.to_rgba8()[..., :3],
        "outline_pixels": int(np.sum(outline_mask)),
        "state_hash": canvas.state_hash(),
    }


# ============================================================================
# Postscript Quotient Operators: Pure-Integer Gram CKA, Mutual-kNN &
# c8 -> i8 Homotopy Fission / Stateful .vgmc Sedimentation Closure
# ============================================================================
def _exact_int64_dot_chunk(x: np.ndarray, y: np.ndarray) -> int:
    """Exact arbitrary-precision inner product `<x, y>` for signed int64 arrays with
    `|x|, |y| < 2^60` and `x.size <= 262144` (zero boxed object matrices, zero int64 overflow!).
    Splits each signed int64 into three 20-bit limbs: `v == v0 + (v1 << 20) + (v2 << 40)`.
    """
    mask = np.int64((1 << 20) - 1)
    x0 = x & mask
    x1 = (x >> np.int64(20)) & mask
    x2 = x >> np.int64(40)
    y0 = y & mask
    y1 = (y >> np.int64(20)) & mask
    y2 = y >> np.int64(40)
    s0 = int(np.sum(x0 * y0, dtype=np.int64))
    s1 = int(np.sum(x0 * y1 + x1 * y0, dtype=np.int64))
    s2 = int(np.sum(x0 * y2 + x1 * y1 + x2 * y0, dtype=np.int64))
    s3 = int(np.sum(x1 * y2 + x2 * y1, dtype=np.int64))
    s4 = int(np.sum(x2 * y2, dtype=np.int64))
    return s0 + (s1 << 20) + (s2 << 40) + (s3 << 60) + (s4 << 80)


def _exact_int64_dot_vec(x: np.ndarray, y: np.ndarray) -> int:
    """Exact arbitrary-precision inner product for 1D signed int64 arrays of ANY length
    with `|x|, |y| < 2^60` (chunks in blocks of 262,144 to prevent limb-sum overflow).
    """
    n = x.size
    if n <= 262144:
        return _exact_int64_dot_chunk(x, y)
    acc = 0
    for i0 in range(0, n, 262144):
        acc += _exact_int64_dot_chunk(x[i0 : i0 + 262144], y[i0 : i0 + 262144])
    return acc


def _max_coord_span(p: np.ndarray) -> int:
    """Exact max per-axis coordinate span in Python arbitrary-precision int."""
    p2 = p[:, None] if p.ndim == 1 else p
    mspan = 0
    for col in range(p2.shape[1]):
        c = p2[:, col]
        span = int(c.max()) - int(c.min())
        if span > mspan:
            mspan = span
    return mspan


def integer_gram_cka(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    max_points: int | None = None,
    allow_subsample: bool = True,
) -> float:
    """Exact O(N * D_a * D_b) pure-integer double-centered Gram CKA (Sim(3) gauge-invariant!).

    Algebraic Rank-D Collapse (0.0 ULP identical to O(N^2) double-centered squared-distance Gram CKA):
      For squared Euclidean distances `D_ij = ||a_i||^2 + ||a_j||^2 - 2 a_i^T a_j`, double-centering
      `H = I - (1/N) 1 1^T` annihilates the rank-1 norm vectors identically:
          `-N^2 H D_A H == 2 * A_bar @ A_bar^T`,  where `A_bar = N * A - 1 (1^T A) in Z^{N x D_a}`.
      By cyclic trace invariance `tr((A_bar A_bar^T)(B_bar B_bar^T)) == ||A_bar^T B_bar||_F^2`, so:
          `CKA(A, B) = ||A_bar^T B_bar||_F^2 / sqrt(||A_bar^T A_bar||_F^2 * ||B_bar^T B_bar||_F^2)`.
      This evaluates only `D_a x D_b` (9 for 3D) exact inner products in O(N) time and O(N) RAM,
      enabling zero-subsampling full-canvas evaluation (`N > 100K` in ~50 ms)!

    Memory & compatibility guard:
      - `max_points=None` (default) runs on ALL points with zero subsampling.
      - When `max_points` is explicitly set and `len(pts_a) > max_points`, deterministically
        subsamples `max_points` evenly-spaced points if `allow_subsample=True`, or raises
        `ValueError` if `allow_subsample=False`.
    """
    raw_a = np.asarray(pts_a)
    raw_b = np.asarray(pts_b)
    a = raw_a if raw_a.dtype == object else raw_a.astype(np.int64, copy=False)
    b = raw_b if raw_b.dtype == object else raw_b.astype(np.int64, copy=False)
    n = len(a)
    if n < 3 or len(b) != n:
        return 1.0 if n == len(b) else 0.0

    if max_points is not None and n > int(max_points):
        if not allow_subsample:
            raise ValueError(
                f"integer_gram_cka received {n} points (> max_points={max_points}) with allow_subsample=False"
            )
        m = max(3, int(max_points))
        sel = (np.arange(m, dtype=np.int64) * (n - 1)) // (m - 1)
        a = a[sel]
        b = b[sel]
        n = m

    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    da = a.shape[1]
    db = b.shape[1]

    max_span_a = _max_coord_span(a)
    max_span_b = _max_coord_span(b)
    safe_i64 = (
        a.dtype != object
        and b.dtype != object
        and (n * max_span_a) < (1 << 60)
        and (n * max_span_b) < (1 << 60)
    )

    if safe_i64:
        # Native int64 O(N * D^2) fast path via chunked 20-bit 3-limb exact inner products!
        a_s = a - a.min(axis=0)
        b_s = b - b.min(axis=0)
        n64 = np.int64(n)
        bar_a = n64 * a_s - np.sum(a_s, axis=0, dtype=np.int64)
        bar_b = n64 * b_s - np.sum(b_s, axis=0, dtype=np.int64)

        frob_ab = 0
        for p in range(da):
            ap = bar_a[:, p]
            for q in range(db):
                c = _exact_int64_dot_vec(ap, bar_b[:, q])
                frob_ab += c * c

        frob_aa = 0
        for p in range(da):
            ap = bar_a[:, p]
            c_diag = _exact_int64_dot_vec(ap, ap)
            frob_aa += c_diag * c_diag
            for q in range(p + 1, da):
                c = _exact_int64_dot_vec(ap, bar_a[:, q])
                frob_aa += 2 * c * c

        frob_bb = 0
        for p in range(db):
            bp = bar_b[:, p]
            c_diag = _exact_int64_dot_vec(bp, bp)
            frob_bb += c_diag * c_diag
            for q in range(p + 1, db):
                c = _exact_int64_dot_vec(bp, bar_b[:, q])
                frob_bb += 2 * c * c
    else:
        # Exact arbitrary-precision Python int O(N * D^2) fallback for giant coordinates (> 2^60)
        a_obj = a.astype(object)
        b_obj = b.astype(object)
        a_obj = a_obj - a_obj.min(axis=0)
        b_obj = b_obj - b_obj.min(axis=0)
        bar_a = n * a_obj - np.sum(a_obj, axis=0)
        bar_b = n * b_obj - np.sum(b_obj, axis=0)

        frob_ab = 0
        for p in range(da):
            ap = bar_a[:, p]
            for q in range(db):
                c = int(np.sum(ap * bar_b[:, q]))
                frob_ab += c * c

        frob_aa = 0
        for p in range(da):
            ap = bar_a[:, p]
            c_diag = int(np.sum(ap * ap))
            frob_aa += c_diag * c_diag
            for q in range(p + 1, da):
                c = int(np.sum(ap * bar_a[:, q]))
                frob_aa += 2 * c * c

        frob_bb = 0
        for p in range(db):
            bp = bar_b[:, p]
            c_diag = int(np.sum(bp * bp))
            frob_bb += c_diag * c_diag
            for q in range(p + 1, db):
                c = int(np.sum(bp * bar_b[:, q]))
                frob_bb += 2 * c * c

    if frob_aa <= 0 or frob_bb <= 0:
        return 1.0 if (frob_aa == 0 and frob_bb == 0) else 0.0
    # Standard Linear CKA (Kornblith et al. 2019):
    #   CKA(A, B) = ||A_bar^T B_bar||_F^2 / sqrt(||A_bar^T A_bar||_F^2 * ||B_bar^T B_bar||_F^2)
    # Computed via arbitrary-precision scaled ratio + sqrt to avoid float overflow on huge coordinates.
    num2 = frob_ab * frob_ab
    den = frob_aa * frob_bb
    shift = max(0, max(num2.bit_length(), den.bit_length()) - 1000)
    if shift > 0:
        cka_sq = float((num2 >> shift) / (den >> shift))
    else:
        cka_sq = float(num2 / den)
    return float(math.sqrt(max(0.0, min(1.0, cka_sq))))


def mutual_knn_overlap(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    *,
    k: int = 8,
    mutual: bool = True,
    max_points: int | None = 32768,
    allow_subsample: bool = True,
    use_native: bool = True,
) -> float:
    """Pure-integer ordinal k-NN relational overlap (invariant to monotonic nonlinear depth warps!).

    When `mutual=True` (default), builds each modality's directed top-k adjacency and symmetrizes
    via reciprocal mutual-kNN (`j in N_k(i)` and `i in N_k(j)` per Huh et al.). Overlap is
    normalized by the symmetric mean-degree / Dice invariant `2 * |E_A & E_B| / (|E_A| + |E_B|)`;
    when `mutual=False`, this reduces identically to directed top-k overlap `|E_A & E_B| / (N * k)`.

    Sub-quadratic Exact Spatial Index (D7):
      - Automatically dispatches to the zero-float O(N log N) C++20 integer KD-tree in
        `libvgm2_native.so` (`vgm_rt_mutual_knn_overlap_c`, `__uint128_t` squared distance, exact
        ascending index tie-break -> 0.000000 bit-identical to O(N^2 log N) mergesort!), unlocking
        N >= 16,384 in ~10 ms with O(N*k) RAM. Falls back seamlessly to pure-NumPy mergesort if
        the native shared library is absent or `use_native=False`.
    """
    a = np.asarray(pts_a, dtype=np.int64)
    b = np.asarray(pts_b, dtype=np.int64)
    n = len(a)
    if n < 2 or len(b) != n or int(k) <= 0:
        return 0.0

    if max_points is not None and n > int(max_points):
        if not allow_subsample:
            raise ValueError(
                f"mutual_knn_overlap received {n} points (> max_points={max_points}) with allow_subsample=False"
            )
        m = max(2, int(max_points))
        sel = (np.arange(m, dtype=np.int64) * (n - 1)) // (m - 1)
        a = a[sel]
        b = b[sel]
        n = m

    kk = max(1, min(int(k), n - 1))
    a2 = np.ascontiguousarray(a[:, None] if a.ndim == 1 else a, dtype=np.int64)
    b2 = np.ascontiguousarray(b[:, None] if b.ndim == 1 else b, dtype=np.int64)

    if use_native:
        lib = _get_vgm_rt_native()
        if lib is not None:
            return float(
                lib.vgm_rt_mutual_knn_overlap_c(
                    a2.ctypes.data,
                    b2.ctypes.data,
                    n,
                    a2.shape[1],
                    b2.shape[1],
                    kk,
                    1 if mutual else 0,
                )
            )

    def knn_adj(p2: np.ndarray) -> np.ndarray:
        diff = p2[:, None, :] - p2[None, :, :]
        d2 = np.sum(diff * diff, axis=-1, dtype=np.int64)
        np.fill_diagonal(d2, np.iinfo(np.int64).max)
        nbrs = np.argsort(d2, axis=1, kind="mergesort")[:, :kk]
        dir_adj = np.zeros((n, n), dtype=bool)
        dir_adj[np.arange(n)[:, None], nbrs] = True
        return (dir_adj & dir_adj.T) if mutual else dir_adj

    adj_a = knn_adj(a2)
    adj_b = knn_adj(b2)
    denom = int(np.sum(adj_a)) + int(np.sum(adj_b))
    if denom == 0:
        return 0.0
    inter = int(np.sum(adj_a & adj_b))
    return float(2 * inter) / float(denom)


def homotopy_fission_and_sediment(
    canvas: PixelBitCanvas,
    depth_map: np.ndarray,
    cluster_map: np.ndarray,
    *,
    target_cluster_id: int,
    tau: int,
    cluster_disp_q: tuple[int, int, int] = (24, 0, 8),
    atom_vel_range: tuple[int, int] = (-18, 18),
    atom_vz_range: tuple[int, int] = (10, 28),
    gravity_div: int = 2,
    sediment_to_floor: bool = False,
    floor_cluster_id: int = 0,
    seed: int = 1509,
) -> dict[str, Any]:
    """Integer homotopy `tau in [0..256]` transitioning a cluster from `c8` collective form
    `(256 - tau) * Delta_cluster` to `i8` private Scotist haecceity `tau * Delta_atom(i8)`.

    When `sediment_to_floor=True`, pixels whose ballistic fall crosses `z_ground` overwrite
    the stateful `.vgmc` bitplane many-to-one (irreversible *corruptio*) and return the new
    sedimented canvas ready for `VgmcPyramidNode` / quadtree re-coalescence (*generatio*).
    """
    tau_i = max(0, min(256, int(tau)))
    w_cl = 256 - tau_i
    h, w = canvas.height, canvas.width
    d_arr = np.asarray(depth_map, dtype=np.float32).reshape(h, w)
    cl_arr = np.asarray(cluster_map, dtype=np.uint8).reshape(h, w)
    ys, xs = np.nonzero(cl_arr == np.uint8(target_cluster_id))
    n = len(xs)
    if n == 0:
        return {"n_atoms": 0, "pts0_q": np.zeros((0, 3), dtype=np.int64), "pts_tau_q": np.zeros((0, 3), dtype=np.int64)}

    # Base dyadic integer positions (1 pixel = 16 dyadic units; depth in cm)
    x0_q = xs.astype(np.int64) * 16
    y0_q = ys.astype(np.int64) * 16
    z0_q = np.rint(d_arr[ys, xs] * 100.0).astype(np.int64)
    pts0_q = np.column_stack([x0_q, y0_q, z0_q])

    # Private deterministic i8 haecceity velocities from SplitMix64(seed ^ coord)
    hv = canvas_cell_hash(seed, xs.astype(np.int32), ys.astype(np.int32), 7777 + target_cluster_id)
    vmin, vmax = int(atom_vel_range[0]), int(atom_vel_range[1])
    vspan = max(1, vmax - vmin + 1)
    vz_lo, vz_hi = int(atom_vz_range[0]), int(atom_vz_range[1])
    vz_span = max(1, vz_hi - vz_lo + 1)

    vx = np.int64(vmin) + ((((hv & np.uint64(0xFFFF)) * np.uint64(vspan)) >> np.uint64(16)).astype(np.int64))
    vy = np.int64(vmin) + (((((hv >> np.uint64(16)) & np.uint64(0xFFFF)) * np.uint64(vspan)) >> np.uint64(16)).astype(np.int64))
    vz = np.int64(vz_lo) + (((((hv >> np.uint64(32)) & np.uint64(0xFFFF)) * np.uint64(vz_span)) >> np.uint64(16)).astype(np.int64))

    # Nonlinear ballistic trajectory for private haecceity (matches C++20 `eval_homotopy_blend` bit-for-bit:
    # truncating division for gravity and two's-complement arithmetic right shifts `>>` on signed int64)
    t_step = tau_i >> 2
    atom_dx = vx * t_step
    # Screen Y is downward: initial upward pop (-vz*t) then integer gravity (+t^2/g) pulling onto steps below!
    atom_dy = -vz * t_step + _trunc_div_i64(t_step * t_step * 3, max(1, int(gravity_div)))
    # Depth drift forward/back along Z (signed arithmetic >> 1 matches C++20)
    atom_dz = ((vy * t_step) >> 1) - (t_step * 2)

    cdx, cdy, cdz = int(cluster_disp_q[0]), int(cluster_disp_q[1]), int(cluster_disp_q[2])
    dx = (w_cl * cdx + tau_i * atom_dx) >> 8
    dy = (w_cl * cdy + tau_i * atom_dy) >> 8
    dz = (w_cl * cdz + tau_i * atom_dz) >> 8

    xt_q = x0_q + dx
    yt_q = y0_q + dy
    zt_q = z0_q + dz
    pts_tau_q = np.column_stack([xt_q, yt_q, zt_q])

    sed_canvas = None
    sed_depth = None
    sed_cl_map = None
    fallen_atoms = 0
    unique_floor_cells = 0
    overwritten_collisions = 0
    if sediment_to_floor:
        sed_canvas = canvas.copy()
        sed_depth = d_arr.copy()
        sed_cl_map = cl_arr.copy()
        # Erase source target cluster (replace vacated silhouette with sky/backdrop pixel at nearest left edge)
        bg_idx = int(canvas.indices[max(0, int(ys.min()) - 1), int(xs.min())])
        sed_canvas.indices[ys, xs] = np.uint8(bg_idx)
        sed_cl_map[ys, xs] = np.uint8(floor_cluster_id)
        sed_depth[ys, xs] = np.float32(21.5)

        # Project fallen atoms onto the marble steps floor band [y_floor_min .. h-1]
        y_floor_min = int(h * 0.68)
        hit_cells: set[tuple[int, int]] = set()
        # Sort by depth so closest atom wins the stateful bitplane write (non-injective Z-overwrite!)
        order = np.argsort(-zt_q, kind="mergesort")
        for idx_k in order.tolist():
            sx = int(np.clip(int(xt_q[idx_k]) >> 4, 0, w - 1))
            sy = int(np.clip(int(yt_q[idx_k]) >> 4, y_floor_min, h - 1))
            # Sediment writes Plato's palette nibble irreversibly into the stateful floor bitplane!
            p_col = int(canvas.indices[ys[idx_k], xs[idx_k]])
            sed_canvas.indices[sy, sx] = np.uint8(p_col)
            # Snap fallen scree to the exact floor depth at (sx, sy) & floor cluster!
            sed_depth[sy, sx] = d_arr[sy, sx]
            sed_cl_map[sy, sx] = np.uint8(floor_cluster_id)
            fallen_atoms += 1
            if (sx, sy) in hit_cells:
                overwritten_collisions += 1
            else:
                hit_cells.add((sx, sy))
        unique_floor_cells = len(hit_cells)
        sed_canvas.depth = sed_depth

    return {
        "tau": tau_i,
        "n_atoms": n,
        "pts0_q": pts0_q,
        "pts_tau_q": pts_tau_q,
        "src_xs": xs,
        "src_ys": ys,
        "sediment_canvas": sed_canvas,
        "sediment_depth": sed_depth,
        "sediment_cluster_map": sed_cl_map,
        "fallen_atoms": fallen_atoms,
        "unique_floor_cells": unique_floor_cells,
        "overwritten_collisions": overwritten_collisions,
    }


# ============================================================================
# Natural-Image Boundary Compilation Toolkit (5 Deterministic Zero-NN Operators)
# 1. Carrier / Null-Space Separation (`extract_foreground_support`)
# 2. Exact Meijster L2 EDT + Screened Poisson Dome (`meijster_l2_edt_sq`, `synthesize_silhouette_relief_depth`)
# 3. Geodesic Watershed + Hinged-Depth RAG Partitioning (`_watershed_rag_partition`)
# 4. 2-Jet Hessian Salience-Guided Downsample & BGR555 Median-Cut (`salience_guided_quantize`)
# 5. Exact 4-Corner Top-Left Projective Quad Rasterizer & Font Hygiene (`render_projective_quads_image`)
# ============================================================================
def _load_rgb_u8(image: str | Path | np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(image, (str, Path)):
        return np.asarray(Image.open(image).convert("RGB"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.dtype != np.uint8:
        sc = 255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0
        arr = np.clip(np.round(arr * sc), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr[..., :3], dtype=np.uint8)


def meijster_l2_edt_sq(fg_mask: np.ndarray, *, use_native: bool = True) -> np.ndarray:
    """Exact zero-float O(W*H) Meijster L2 squared Euclidean distance transform to nearest `mask == 0` pixel.

    Bit-exact integer counterpart to C++20 `vgm_rt::compute_l2_edt_sq` (zero octagonal Chamfer bias!).
    Dispatches zero-copy to `libvgm2_native.so` (`vgm_rt_meijster_l2_edt_sq_c`) when compiled,
    falling back to pure-Python Meijster 2000 with identical hash `0xbeef37d94e8b5364`.
    Returns `(H, W)` `np.uint32` array of exact integer squared distances `D^2(y, x)`.
    """
    mask = np.asarray(fg_mask, dtype=bool)
    h, w = mask.shape
    out = np.zeros((h, w), dtype=np.uint32)
    if h == 0 or w == 0:
        return out

    if use_native:
        lib = _get_vgm_rt_native()
        if lib is not None:
            m_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
            lib.vgm_rt_meijster_l2_edt_sq_c(m_u8.ctypes.data, w, h, out.ctypes.data)
            return out

    inf = int(w + h)
    inf_sq = inf * inf

    # Pass 1: vectorized exact 1D vertical distance to nearest mask == 0
    g = np.full((h, w), inf, dtype=np.int64)
    g[0] = np.where(mask[0], inf, 0)
    for y in range(1, h):
        g[y] = np.where(mask[y], np.minimum(inf, g[y - 1] + 1), 0)
    for y in range(h - 2, -1, -1):
        below = g[y + 1] + 1
        g[y] = np.minimum(g[y], below)

    # Pass 2: exact 1D horizontal parabolic lower envelope (Meijster 2000)
    s = [0] * w
    t = [0] * w
    for y in range(h):
        grow = g[y].tolist()
        # Fast-skip completely empty (all-0) rows
        if max(grow) == 0:
            continue
        q = 0
        s[0] = 0
        t[0] = 0
        for u in range(1, w):
            gu = grow[u]
            gu2 = gu * gu
            while q >= 0:
                tq = t[q]
                sq_c = s[q]
                gs = grow[sq_c]
                if (tq - sq_c) * (tq - sq_c) + gs * gs > (tq - u) * (tq - u) + gu2:
                    q -= 1
                else:
                    break
            if q < 0:
                q = 0
                s[0] = u
                t[0] = 0
            else:
                sq_c = s[q]
                gs = grow[sq_c]
                num = (u * u - sq_c * sq_c) + (gu2 - gs * gs)
                w_sep = 1 + (num // (2 * (u - sq_c)))
                if w_sep < w:
                    q += 1
                    s[q] = u
                    t[q] = w_sep
        drow = [0] * w
        for u in range(w - 1, -1, -1):
            sq_c = s[q]
            dx = u - sq_c
            gs = grow[sq_c]
            d2 = dx * dx + gs * gs
            drow[u] = inf_sq if d2 >= inf_sq else d2
            if u == t[q]:
                q -= 1
        out[y] = np.asarray(drow, dtype=np.uint32)
    return out


def hash_l2_edt_sq(edt_sq: np.ndarray) -> int:
    """Bit-exact 64-bit hash of `meijster_l2_edt_sq` matching C++20 `vgm_canvas_cli` probe."""
    arr = np.asarray(edt_sq, dtype=np.uint32)
    h_img, w_img = arr.shape
    hasher = _StateHasher64()
    hasher.feed_u32(w_img)
    hasher.feed_u32(h_img)
    for v in arr.ravel().tolist():
        hasher.feed_u32(v)
    return hasher.finish()


def inpaint_occluded_carrier(
    image: str | Path | np.ndarray | Image.Image,
    fg_mask: np.ndarray,
    *,
    dilate_px: int = 2,
    coarse_iters: int = 70,
    fine_iters: int = 14,
    use_native: bool = True,
) -> np.ndarray:
    """Multi-scale deterministic harmonic backdrop inpainter for occluded carrier behind moving heroes (R1).

    Dispatches zero-copy to C++20 `vgm_rt_inpaint_harmonic_rgb8_c` in `libvgm2_native.so` (~8 ms on 1280x720)
    with a pure-NumPy fallback when the native library is absent.
    """
    rgb_u8 = np.ascontiguousarray(_load_rgb_u8(image), dtype=np.uint8)
    h, w = rgb_u8.shape[:2]
    m_u8 = np.ascontiguousarray(np.asarray(fg_mask, dtype=bool).reshape(h, w), dtype=np.uint8)
    if not np.any(m_u8):
        return rgb_u8.copy()

    if use_native:
        lib = _get_vgm_rt_native()
        if lib is not None:
            out = np.empty_like(rgb_u8)
            lib.vgm_rt_inpaint_harmonic_rgb8_c(
                rgb_u8.ctypes.data,
                m_u8.ctypes.data,
                w,
                h,
                max(0, min(8, int(dilate_px))),
                max(0, int(coarse_iters)),
                max(0, int(fine_iters)),
                out.ctypes.data,
            )
            return out

    # Pure-NumPy multi-scale harmonic fallback
    mask_b = m_u8 != 0
    d = max(0, min(8, int(dilate_px)))
    dil = mask_b.copy()
    if d > 0:
        mp = np.pad(mask_b, d, mode="constant", constant_values=False)
        for dy in range(-d, d + 1):
            for dx in range(-d, d + 1):
                dil |= mp[d + dy : d + dy + h, d + dx : d + dx + w]
    sky_f = rgb_u8.astype(np.float32)
    h4, w4 = max(1, h // 4), max(1, w // 4)
    m4 = dil[: h4 * 4, : w4 * 4].reshape(h4, 4, w4, 4).any(axis=(1, 3))
    s4 = sky_f[: h4 * 4, : w4 * 4].reshape(h4, 4, w4, 4, 3).mean(axis=(1, 3))
    for ry in range(h4):
        if np.any(m4[ry]) and np.any(~m4[ry]):
            s4[ry, m4[ry]] = s4[ry, ~m4[ry]].mean(axis=0)
    for _ in range(max(0, int(coarse_iters))):
        sp = np.pad(s4, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (sp[:-2, 1:-1] + sp[2:, 1:-1] + sp[1:-1, :-2] + sp[1:-1, 2:])
        s4[m4] = avg[m4]
    s_up = np.asarray(
        Image.fromarray(np.clip(s4, 0, 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    out_f = np.where(dil[..., None], s_up, sky_f)
    for _ in range(max(0, int(fine_iters))):
        sp = np.pad(out_f, ((1, 1), (1, 1), (0, 0)), mode="edge")
        avg = 0.25 * (sp[:-2, 1:-1] + sp[2:, 1:-1] + sp[1:-1, :-2] + sp[1:-1, 2:])
        out_f[dil] = avg[dil]
    return np.clip(np.round(out_f), 0, 255).astype(np.uint8)


def inscribed_orbit_zoom(
    yaw_deg: float,
    pitch_deg: float = 0.0,
    fov_h_deg: float = 54.0,
    aspect: float = 16.0 / 9.0,
    margin: float = 1.02,
) -> float:
    """Closed-form minimum dolly zoom guaranteeing 0 black border bars under oblique orbit (R4).

    For a flat reference plane at the orbit pivot rotated by (yaw, pitch) within pinhole horizontal FOV
    `fov_h_deg` and dolly radius `r_cam = R / zoom`, the retreating edge projects to
    |NDC| = cos(|theta|) / (1/zoom + sin(|theta|) * tan(fov/2)), yielding exact minimum zoom:
    `z_min = 1 / (cos(|theta|) - sin(|theta|) * tan(fov/2))`.
    """
    th_h = math.radians(abs(float(yaw_deg)))
    th_v = math.radians(abs(float(pitch_deg)))
    tan_half_h = math.tan(0.5 * math.radians(max(5.0, min(140.0, float(fov_h_deg)))))
    tan_half_v = tan_half_h / max(0.25, float(aspect))
    z_h = 1.0 / max(0.15, math.cos(th_h) - math.sin(th_h) * tan_half_h)
    z_v = 1.0 / max(0.15, math.cos(th_v) - math.sin(th_v) * tan_half_v)
    return float(max(1.0, max(z_h, z_v) * max(1.0, float(margin))))


def smooth_world_depth_seams(
    depth_map: np.ndarray,
    fg_mask: np.ndarray | None = None,
    *,
    passes: int = 3,
) -> np.ndarray:
    """Silhouette-locked Neumann depth seam smoother (R4).

    Eliminates hard oblique-orbit horizon/terrain depth tears across background pixels (`fg_mask == False`)
    while strictly blocking diffusion across foreground hero silhouettes (`fg_mask == True`).
    """
    z = np.asarray(depth_map, dtype=np.float32).copy()
    n_p = max(0, int(passes))
    if n_p == 0:
        return z
    if fg_mask is None:
        for _ in range(n_p):
            zp = np.pad(z, 1, mode="edge")
            z = (0.25 * (zp[:-2, 1:-1] + zp[2:, 1:-1] + zp[1:-1, :-2] + zp[1:-1, 2:])).astype(np.float32)
        return z
    bg = (~np.asarray(fg_mask, dtype=bool).reshape(z.shape)).astype(np.float32)
    bg_b = bg > 0.5
    for _ in range(n_p):
        zp = np.pad(z, 1, mode="edge")
        mp = np.pad(bg, 1, mode="edge")
        num = (
            zp[:-2, 1:-1] * mp[:-2, 1:-1]
            + zp[2:, 1:-1] * mp[2:, 1:-1]
            + zp[1:-1, :-2] * mp[1:-1, :-2]
            + zp[1:-1, 2:] * mp[1:-1, 2:]
        )
        den = mp[:-2, 1:-1] + mp[2:, 1:-1] + mp[1:-1, :-2] + mp[1:-1, 2:]
        upd = np.where(den > 0.5, num / np.maximum(den, np.float32(1.0)), z)
        z = np.where(bg_b, upd, z).astype(np.float32)
    return z


def extract_foreground_support(
    image: str | Path | np.ndarray | Image.Image,
    *,
    mode: str = "border_carrier",
    border_frac: float = 0.04,
    chroma_sigma: float = 4.2,
    edge_barrier_q: int = 220,
    residual_thresh: float = 28.0,
    pocket_chroma_sigma: float = 2.6,
    keep_largest_component: bool = True,
    carrier_model: dict[str, Any] | None = None,
    roi_norm: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    seed_norm: tuple[float, float] | None = None,
    contrast_deficit: float = 18.0,
    box_radius_px: int = 55,
    max_hero_luma: int = 170,
    chroma_warm_boost: int = 55,
    inpaint_backdrop: bool = False,
) -> dict[str, Any]:
    """Deterministic zero-NN null-space / illumination-carrier separator.

    Modes:
      - `"border_carrier"` (default): Factors out smooth border-connected illumination envelopes
        (radial vignettes, studio gradients, solid backdrops, soft cast shadows) via MAD-trimmed
        border sampling + 2-step Huber IRLS carrier + Scharr-barrier BFS + enclosed pocket seeding.
      - `"local_contrast_hero"` (R1): Isolates backlit / high-contrast airborne or embedded heroes
        inside full-bleed scenic paintings (sky/horizon/terrain with no uniform border carrier)
        via exact int32 SAT local brightness envelope + backlit chroma contrast + seeded connected
        component + border-connected interior hole closure, with optional C++20 harmonic sky inpaint!
    """
    rgb_u8 = _load_rgb_u8(image)
    h, w = rgb_u8.shape[:2]

    if mode == "local_contrast_hero":
        r_i = rgb_u8[..., 0].astype(np.int32)
        g_i = rgb_u8[..., 1].astype(np.int32)
        b_i = rgb_u8[..., 2].astype(np.int32)
        luma = ((77 * r_i + 150 * g_i + 29 * b_i) >> 8).astype(np.int32)

        sat_dt = np.int32 if (h * w <= 8_000_000) else np.int64
        sat = np.zeros((h + 1, w + 1), dtype=sat_dt)
        np.cumsum(luma, axis=0, dtype=sat_dt, out=sat[1:, 1:])
        np.cumsum(sat[1:, 1:], axis=1, dtype=sat_dt, out=sat[1:, 1:])
        rad = max(3, int(box_radius_px))
        sat_p = np.pad(sat, ((rad, rad), (rad, rad)), mode="edge")
        s2 = 2 * rad + 1
        bsum = sat_p[s2 : s2 + h, s2 : s2 + w] - sat_p[:h, s2 : s2 + w] - sat_p[s2 : s2 + h, :w] + sat_p[:h, :w]
        ys_a = np.minimum(np.arange(h) + rad + 1, h) - np.maximum(np.arange(h) - rad, 0)
        xs_a = np.minimum(np.arange(w) + rad + 1, w) - np.maximum(np.arange(w) - rad, 0)
        local_mean = bsum.astype(np.float32) / (ys_a[:, None] * xs_a[None, :]).astype(np.float32)

        x0_r, y0_r, x1_r, y1_r = roi_norm
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        roi_m = (
            (xx >= int(x0_r * w)) & (xx <= int(x1_r * w))
            & (yy >= int(y0_r * h)) & (yy <= int(y1_r * h))
        )
        deficit = local_mean - luma.astype(np.float32)
        cand = roi_m & (
            ((deficit > float(contrast_deficit)) & (luma < int(max_hero_luma)))
            | ((deficit > float(contrast_deficit) * 0.55) & ((r_i - g_i) > int(chroma_warm_boost)) & (g_i < 135))
        )

        fg_mask = np.zeros((h, w), dtype=bool)
        ys_c, xs_c = np.nonzero(cand)
        if len(xs_c) > 0:
            sx_t = int((0.5 * (x0_r + x1_r) if seed_norm is None else seed_norm[0]) * w)
            sy_t = int((0.5 * (y0_r + y1_r) if seed_norm is None else seed_norm[1]) * h)
            bi = int(np.argmin((xs_c - sx_t) ** 2 + (ys_c - sy_t) ** 2))
            sy0, sx0 = int(ys_c[bi]), int(xs_c[bi])
            vis = np.zeros((h, w), dtype=bool)
            q_cc: deque[tuple[int, int]] = deque([(sy0, sx0)])
            vis[sy0, sx0] = True
            while q_cc:
                cy, cx = q_cc.popleft()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not vis[ny, nx] and cand[ny, nx]:
                        vis[ny, nx] = True
                        q_cc.append((ny, nx))
            # Close interior backlit/translucent holes via border-connected BFS on ~vis
            bg_vis = np.zeros((h, w), dtype=bool)
            bq: deque[tuple[int, int]] = deque()
            for x in range(w):
                if not vis[0, x]:
                    bg_vis[0, x] = True
                    bq.append((0, x))
                if not vis[h - 1, x]:
                    bg_vis[h - 1, x] = True
                    bq.append((h - 1, x))
            for y in range(h):
                if not vis[y, 0]:
                    bg_vis[y, 0] = True
                    bq.append((y, 0))
                if not vis[y, w - 1]:
                    bg_vis[y, w - 1] = True
                    bq.append((y, w - 1))
            while bq:
                cy, cx = bq.popleft()
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not bg_vis[ny, nx] and not vis[ny, nx]:
                        bg_vis[ny, nx] = True
                        bq.append((ny, nx))
            fg_mask = ~bg_vis

        inpainted = inpaint_occluded_carrier(rgb_u8, fg_mask) if inpaint_backdrop else None
        return {
            "fg_mask": fg_mask,
            "carrier_rgb": inpainted if inpainted is not None else rgb_u8,
            "inpainted_backdrop_rgb": inpainted,
            "shadow_alpha": np.ones((h, w), dtype=np.float32),
            "fg_coverage": float(np.mean(fg_mask)),
        }

    rgb = rgb_u8.astype(np.float32)
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., :3] = rgb_u8
    rgba[..., 3] = 255

    # Exact integer Structure Tensor for zero-float Scharr edge barrier
    tensor = compute_integer_structure_tensor(rgba)
    gx_i = tensor["gx_luma"].astype(np.int64)
    gy_i = tensor["gy_luma"].astype(np.int64)
    grad_mag = np.sqrt((gx_i * gx_i + gy_i * gy_i).astype(np.float32))
    lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)

    # Illumination-invariant chromaticity residual c = (R - L, B - L)
    chroma = np.stack([rgb[..., 0] - lum, rgb[..., 2] - lum], axis=-1)

    # 1) MAD-trimmed border ribbon calibration (or reuse Frame-0 calibrated carrier Gaussian!)
    bw = max(3, int(round(min(h, w) * float(np.clip(border_frac, 0.01, 0.15)))))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    b_chroma = chroma[border_mask]
    c_med = np.median(b_chroma, axis=0)
    c_dev = np.linalg.norm(b_chroma - c_med[None, :], axis=-1)
    c_mad = max(1.2, float(np.median(c_dev)))
    b_grad = grad_mag[border_mask]
    g_med = float(np.median(b_grad))
    g_mad = max(12.0, float(np.median(np.abs(b_grad - g_med))))
    clean_b_sel = (c_dev <= 2.8 * c_mad) & (b_grad <= g_med + 3.0 * g_mad)
    if int(np.sum(clean_b_sel)) < 16:
        clean_b_sel = np.ones(len(b_chroma), dtype=bool)

    if carrier_model is not None and "border_chroma_mean" in carrier_model and "border_chroma_cov" in carrier_model:
        mu_c = np.asarray(carrier_model["border_chroma_mean"], dtype=np.float32).reshape(2)
        cov_c = np.asarray(carrier_model["border_chroma_cov"], dtype=np.float32).reshape(2, 2)
    else:
        clean_chroma = b_chroma[clean_b_sel]
        mu_c = np.mean(clean_chroma, axis=0).astype(np.float32)
        dc_b = clean_chroma - mu_c[None, :]
        cov_c = (dc_b.T @ dc_b) / float(max(1, len(clean_chroma) - 1)) + np.eye(2, dtype=np.float32) * np.float32(3.5)
    inv_cov_c = np.linalg.inv(cov_c).astype(np.float32)

    # Mahalanobis chromaticity distance across entire image
    dc_all = chroma - mu_c[None, None, :]
    maha_c = np.sqrt(
        np.maximum(
            0.0,
            dc_all[..., 0] * (inv_cov_c[0, 0] * dc_all[..., 0] + inv_cov_c[0, 1] * dc_all[..., 1])
            + dc_all[..., 1] * (inv_cov_c[1, 0] * dc_all[..., 0] + inv_cov_c[1, 1] * dc_all[..., 1]),
        )
    )

    # 2) 2-step Huber IRLS low-rank radial-polynomial irradiance carrier B_hat(u, v) (or reuse Frame-0 carrier)
    fit_mask = border_mask.copy()
    fit_mask[border_mask] = clean_b_sel
    if carrier_model is not None and "carrier_rgb" in carrier_model and np.asarray(carrier_model["carrier_rgb"]).shape[:2] == (h, w):
        carrier_rgb = np.asarray(carrier_model["carrier_rgb"], dtype=np.float32)
    else:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, h, dtype=np.float32),
            np.linspace(-1.0, 1.0, w, dtype=np.float32),
            indexing="ij",
        )

        def _poly_basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            r2 = x * x + y * y
            return np.stack([np.ones_like(x), x, y, x * x, x * y, y * y, r2, r2 * r2], axis=-1)

        smooth_bg_hint = (maha_c <= float(pocket_chroma_sigma)) & (grad_mag <= float(edge_barrier_q) * 0.45)
        fit_pts = fit_mask | smooth_bg_hint
        fy, fx_i = np.nonzero(fit_pts)
        if len(fy) > 6000:
            stride_f = max(1, len(fy) // 6000)
            fy, fx_i = fy[::stride_f], fx_i[::stride_f]
        A_fit = _poly_basis(xx[fy, fx_i], yy[fy, fx_i])
        Y_fit = rgb[fy, fx_i]
        w_irls = np.ones(len(fy), dtype=np.float32)
        coef = np.zeros((A_fit.shape[1], 3), dtype=np.float32)
        for _ in range(2):
            sw = np.sqrt(w_irls)[:, None]
            coef, *_ = np.linalg.lstsq(A_fit * sw, Y_fit * sw, rcond=None)
            res_fit = np.linalg.norm(Y_fit - A_fit @ coef, axis=-1)
            scale_r = max(4.0, float(np.median(res_fit)) * 1.4826)
            w_irls = np.where(res_fit <= 2.0 * scale_r, 1.0, (2.0 * scale_r) / np.maximum(res_fit, 1e-4)).astype(np.float32)

        A_all = _poly_basis(xx.ravel(), yy.ravel())
        carrier_rgb = np.clip((A_all @ coef).reshape(h, w, 3), 0.0, 255.0).astype(np.float32)
    carrier_lum = (0.299 * carrier_rgb[..., 0] + 0.587 * carrier_rgb[..., 1] + 0.114 * carrier_rgb[..., 2]).astype(np.float32)
    rgb_resid = np.linalg.norm(rgb - carrier_rgb, axis=-1)

    # Soft multiplicative cast-shadow check: same chromaticity, smooth gradient, darker than carrier
    ratio_lum = lum / np.maximum(carrier_lum, np.float32(12.0))
    is_soft_shadow = (
        (maha_c <= float(chroma_sigma) * 0.85)
        & (grad_mag <= float(edge_barrier_q) * 0.75)
        & (ratio_lum >= 0.42)
        & (ratio_lum <= 1.05)
    )

    # Border-reachable carrier candidate: chroma matches border AND below Scharr edge barrier
    # AND either close to fitted irradiance carrier OR smooth bright neutral studio halo OR soft cast shadow.
    # Also allow exact carrier-matched exterior pixels right up to sharp 1px silhouette boundaries
    # (prevents 3x3 Scharr gradient from creating a 1px foreground dilation halo!).
    bright_neutral = (maha_c <= float(pocket_chroma_sigma)) & (grad_mag <= float(edge_barrier_q)) & (lum >= carrier_lum - np.float32(residual_thresh))
    exact_carrier = (maha_c <= float(pocket_chroma_sigma) * 0.85) & (rgb_resid <= float(residual_thresh) * 0.90)
    is_bg_cand = (
        exact_carrier
        | (
            (grad_mag <= float(edge_barrier_q))
            & (maha_c <= float(chroma_sigma))
            & ((rgb_resid <= float(residual_thresh) * 1.55) | bright_neutral | is_soft_shadow)
        )
    )
    # Outer border smooth pixels always seed cleanly
    is_bg_cand |= fit_mask & (grad_mag <= float(edge_barrier_q) * 1.25)

    # 3) Border-connected BFS flood + smooth neutral-chroma interior pocket seeding
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    def _push(py: int, px: int) -> None:
        if not visited[py, px] and is_bg_cand[py, px]:
            visited[py, px] = True
            q.append((py, px))

    for x in range(w):
        _push(0, x)
        _push(h - 1, x)
    for y in range(h):
        _push(y, 0)
        _push(y, w - 1)

    # Seed enclosed bright/carrier-matched pockets (holes between fingers, legs, arches, or arm loops!)
    pockets = (
        (maha_c <= float(pocket_chroma_sigma) * 0.90)
        & (grad_mag <= float(edge_barrier_q) * 0.70)
        & (rgb_resid <= float(residual_thresh) * 1.05)
        & (lum >= np.maximum(np.float32(40.0), carrier_lum - np.float32(22.0)))
    )
    pys, pxs = np.nonzero(pockets)
    for py, px in zip(pys.tolist(), pxs.tolist()):
        if not visited[py, px]:
            visited[py, px] = True
            q.append((py, px))

    while q:
        cy, cx = q.popleft()
        if cy > 0 and not visited[cy - 1, cx] and is_bg_cand[cy - 1, cx]:
            visited[cy - 1, cx] = True
            q.append((cy - 1, cx))
        if cy + 1 < h and not visited[cy + 1, cx] and is_bg_cand[cy + 1, cx]:
            visited[cy + 1, cx] = True
            q.append((cy + 1, cx))
        if cx > 0 and not visited[cy, cx - 1] and is_bg_cand[cy, cx - 1]:
            visited[cy, cx - 1] = True
            q.append((cy, cx - 1))
        if cx + 1 < w and not visited[cy, cx + 1] and is_bg_cand[cy, cx + 1]:
            visited[cy, cx + 1] = True
            q.append((cy, cx + 1))

    fg_mask = ~visited

    # Clean 1px anti-alias fringe via morphological opening + closing
    m_im = Image.fromarray((fg_mask.astype(np.uint8) * 255), mode="L")
    m_im = m_im.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    fg_mask = np.asarray(m_im) > 127

    if keep_largest_component and np.any(fg_mask):
        # Retain largest connected foreground component deterministically
        comp_id = np.zeros((h, w), dtype=np.int32)
        best_cid = 0
        best_cnt = 0
        cur_cid = 0
        ys_f, xs_f = np.nonzero(fg_mask)
        for sy, sx in zip(ys_f.tolist(), xs_f.tolist()):
            if comp_id[sy, sx] != 0:
                continue
            cur_cid += 1
            dq: deque[tuple[int, int]] = deque([(sy, sx)])
            comp_id[sy, sx] = cur_cid
            cnt = 0
            while dq:
                ry, rx = dq.popleft()
                cnt += 1
                if ry > 0 and fg_mask[ry - 1, rx] and comp_id[ry - 1, rx] == 0:
                    comp_id[ry - 1, rx] = cur_cid
                    dq.append((ry - 1, rx))
                if ry + 1 < h and fg_mask[ry + 1, rx] and comp_id[ry + 1, rx] == 0:
                    comp_id[ry + 1, rx] = cur_cid
                    dq.append((ry + 1, rx))
                if rx > 0 and fg_mask[ry, rx - 1] and comp_id[ry, rx - 1] == 0:
                    comp_id[ry, rx - 1] = cur_cid
                    dq.append((ry, rx - 1))
                if rx + 1 < w and fg_mask[ry, rx + 1] and comp_id[ry, rx + 1] == 0:
                    comp_id[ry, rx + 1] = cur_cid
                    dq.append((ry, rx + 1))
            if cnt > best_cnt:
                best_cnt = cnt
                best_cid = cur_cid
        if best_cid > 0:
            fg_mask = comp_id == best_cid

    # Multiplicative cast-shadow attenuation factor on background pixels
    shadow_alpha = np.where(~fg_mask, np.clip(np.float32(1.0) - ratio_lum, 0.0, 0.75), np.float32(0.0)).astype(np.float32)

    return {
        "fg_mask": fg_mask,
        "shadow_alpha": shadow_alpha,
        "carrier_rgb": np.clip(np.round(carrier_rgb), 0, 255).astype(np.uint8),
        "fg_coverage": float(np.mean(fg_mask)),
        "border_chroma_mean": mu_c,
        "border_chroma_cov": cov_c,
    }


def synthesize_silhouette_relief_depth(
    image: str | Path | np.ndarray | Image.Image,
    fg_mask: np.ndarray,
    *,
    bg_depth_m: float = 15.8,
    fg_back_depth_m: float = 10.4,
    dome_height_m: float = 1.85,
    dome_power: float = 0.58,
    poisson_iters: int = 12,
    micro_relief_ratio: float = 0.10,
    highpass_radius_px: int = 7,
) -> dict[str, np.ndarray]:
    """Geometry-first macro depth from exact Meijster L2 EDT + screened Poisson inflation dome,
    decoupled from scalar albedo! High-pass luminance is restricted strictly to clamped micro-relief.
    """
    rgb_u8 = _load_rgb_u8(image)
    h, w = rgb_u8.shape[:2]
    fg = np.asarray(fg_mask, dtype=bool).reshape(h, w)

    # 1) Exact zero-float Meijster L2 squared distance transform inside fg_mask
    edt_sq = meijster_l2_edt_sq(fg)
    edt = np.sqrt(edt_sq.astype(np.float32))

    # 2) Deterministic Jacobi relaxation of screened Poisson dome (-Delta u = 1 on Omega, u=0 outside)
    #    eliminates sharp medial-axis creases while preserving convex torso & cylindrical limbs!
    u = edt.copy()
    if np.any(fg) and poisson_iters > 0:
        lib = _get_vgm_rt_native()
        if lib is not None:
            m_u8 = np.ascontiguousarray(fg, dtype=np.uint8)
            edt_c = np.ascontiguousarray(edt, dtype=np.float32)
            u = np.empty((h, w), dtype=np.float32)
            lib.vgm_rt_jacobi_poisson_dome_c(
                m_u8.ctypes.data, edt_c.ctypes.data, w, h, int(poisson_iters), 0.35, 0.55, u.ctypes.data
            )
        else:
            scale_rhs = np.float32(0.35)
            for _ in range(int(poisson_iters)):
                up = np.pad(u, 1, mode="constant", constant_values=0.0)
                u_new = np.float32(0.25) * (up[:-2, 1:-1] + up[2:, 1:-1] + up[1:-1, :-2] + up[1:-1, 2:] + scale_rhs)
                u = np.where(fg, np.maximum(u_new, edt * np.float32(0.55)), np.float32(0.0))

    u_max = float(np.max(u[fg])) if np.any(fg) else 1.0
    dome_norm = np.where(fg, np.clip(u / np.float32(max(1e-4, u_max)), 0.0, 1.0), np.float32(0.0)).astype(np.float32)

    macro_depth = np.full((h, w), np.float32(bg_depth_m), dtype=np.float32)
    macro_depth[fg] = np.float32(fg_back_depth_m) - np.float32(dome_height_m) * (dome_norm[fg] ** np.float32(dome_power))

    # 3) Exact O(1)/px integer Summed-Area Table high-pass luminance micro-relief (strictly clamped!)
    #    Uses edge-padded contiguous slice views (zero fancy-index gather arrays, bit-exact to clipped bounds!).
    luma_i = (
        (77 * rgb_u8[..., 0].astype(np.int32) + 150 * rgb_u8[..., 1].astype(np.int32) + 29 * rgb_u8[..., 2].astype(np.int32))
        >> 8
    )
    sat_dtype = np.int32 if (h * w <= 8_000_000) else np.int64
    sat = np.zeros((h + 1, w + 1), dtype=sat_dtype)
    np.cumsum(luma_i, axis=0, dtype=sat_dtype, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, dtype=sat_dtype, out=sat[1:, 1:])

    rad = max(1, int(highpass_radius_px))
    sat_p = np.pad(sat, ((rad, rad), (rad, rad)), mode="edge")
    # For pixel (y, x): y0=max(0, y-rad), y1=min(h, y+rad+1) map directly to slices of edge-padded sat_p!
    s2 = 2 * rad + 1
    box_sum = (
        sat_p[s2 : s2 + h, s2 : s2 + w]
        - sat_p[:h, s2 : s2 + w]
        - sat_p[s2 : s2 + h, :w]
        + sat_p[:h, :w]
    )
    ys_a = np.minimum(np.arange(h, dtype=np.int32) + rad + 1, h) - np.maximum(np.arange(h, dtype=np.int32) - rad, 0)
    xs_a = np.minimum(np.arange(w, dtype=np.int32) + rad + 1, w) - np.maximum(np.arange(w, dtype=np.int32) - rad, 0)
    box_mean = box_sum.astype(np.float32) / (ys_a[:, None].astype(np.float32) * xs_a[None, :].astype(np.float32))

    hp = (luma_i.astype(np.float32) - box_mean) / np.float32(128.0)
    cap_m = float(max(0.0, micro_relief_ratio)) * float(dome_height_m)
    # Taper micro-relief softly to 0 right at silhouette boundary so rim stays clean
    rim_gate = np.clip(dome_norm * np.float32(3.5), 0.0, 1.0)
    micro_relief = np.where(fg, np.clip(hp * np.float32(cap_m * 1.8), -cap_m, cap_m) * rim_gate, np.float32(0.0)).astype(np.float32)

    depth_map = macro_depth - micro_relief
    depth_map[~fg] = np.float32(bg_depth_m)

    return {
        "depth_map": depth_map,
        "macro_depth": macro_depth,
        "edt_sq": edt_sq,
        "dome_norm": dome_norm,
        "micro_relief": micro_relief,
    }


def _watershed_rag_partition(
    rgba_u8: np.ndarray,
    depth_map: np.ndarray,
    fg_mask: np.ndarray,
    *,
    target_clusters: int = 8,
    slope_tol_m: float = 0.30,
) -> np.ndarray:
    """Topological geodesic watershed inside `fg_mask` + deterministic Region Adjacency Graph (RAG) merge.

    Replaces iso-depth slicing with a hinged-depth + Scharr-edge + chroma barrier metric and
    neck-aware RAG agglomeration so continuous sloping manifolds stay whole while distinct
    structural appendages (limbs, head, horns, hands) separate cleanly at anatomical necks.
    """
    h, w = fg_mask.shape
    out = np.zeros((h, w), dtype=np.uint8)
    fg_count = int(np.sum(fg_mask))
    if fg_count == 0:
        return out
    k_tgt = max(1, min(63, int(target_clusters)))
    if k_tgt == 1 or fg_count < 16:
        out[fg_mask] = 1
        return out

    # Compute exact integer Structure Tensor & Meijster L2 EDT inside foreground support
    tensor = compute_integer_structure_tensor(rgba_u8)
    gx_i = tensor["gx_luma"].astype(np.int64)
    gy_i = tensor["gy_luma"].astype(np.int64)
    # Integer edge barrier magnitude (approx alpha-max-beta-min, zero floats!)
    agx = np.abs(gx_i)
    agy = np.abs(gy_i)
    edge_bar = (np.maximum(agx, agy) + (np.minimum(agx, agy) >> 1)).astype(np.int32)
    luma_i = tensor["luma"].astype(np.int32)
    r_i = rgba_u8[..., 0].astype(np.int32)
    b_i = rgba_u8[..., 2].astype(np.int32)
    cr_i = r_i - luma_i
    cb_i = b_i - luma_i
    qz = _quantize_depth_i16_arr(depth_map, 100.0).astype(np.int32)
    slope_tol_q = max(1, int(round(slope_tol_m * 100.0)))

    edt_sq = meijster_l2_edt_sq(fg_mask)

    # 1) Deterministic structural seed extraction inside fg_mask:
    #    - Local maxima of Meijster L2 thickness (torso/head/limb cores)
    #    - Distal high-curvature boundary tips (appendages, horns, hands, feet)
    r_nms = max(3, int(round(math.sqrt(fg_count) / 14.0)))
    ep = np.pad(edt_sq, 1, mode="constant", constant_values=0)
    is_peak = (
        fg_mask
        & (edt_sq >= 4)
        & (edt_sq >= ep[:-2, 1:-1]) & (edt_sq >= ep[2:, 1:-1])
        & (edt_sq >= ep[1:-1, :-2]) & (edt_sq >= ep[1:-1, 2:])
        & (edt_sq >= ep[:-2, :-2]) & (edt_sq >= ep[:-2, 2:])
        & (edt_sq >= ep[2:, :-2]) & (edt_sq >= ep[2:, 2:])
    )
    # Add distal boundary curvature candidates (points near silhouette edge with few foreground neighbors in 5x5)
    fg_i32 = fg_mask.astype(np.int32)
    fp = np.pad(fg_i32, 2, mode="constant", constant_values=0)
    nb5 = np.zeros((h, w), dtype=np.int32)
    for dy_k in range(5):
        for dx_k in range(5):
            nb5 += fp[dy_k : dy_k + h, dx_k : dx_k + w]
    is_tip = fg_mask & (edt_sq >= 1) & (edt_sq <= 9) & (nb5 <= 11)

    cand_mask = is_peak | is_tip
    cys, cxs = np.nonzero(cand_mask)
    # Deterministic priority order: higher thickness / sharper tip first, tie-broken by (y, x)
    cand_scores = [
        (-(int(edt_sq[y, x]) * 4 + (25 - int(nb5[y, x])) * 3), int(y), int(x))
        for y, x in zip(cys.tolist(), cxs.tolist())
    ]
    cand_scores.sort()

    seeds: list[tuple[int, int]] = []
    min_sep2 = r_nms * r_nms
    max_init_seeds = min(96, max(k_tgt * 5, 24))
    for _sc, sy, sx in cand_scores:
        ok = True
        for py, px in seeds:
            if (sy - py) ** 2 + (sx - px) ** 2 < min_sep2:
                ok = False
                break
        if ok:
            seeds.append((sy, sx))
            if len(seeds) >= max_init_seeds:
                break

    # Fallback: if silhouette had very few peaks (e.g. flat rectangle), tile deterministic interior seeds
    if len(seeds) < k_tgt:
        ys_f, xs_f = np.nonzero(fg_mask)
        step_s = max(1, len(ys_f) // (k_tgt * 2))
        for idx_s in range(0, len(ys_f), step_s):
            sy, sx = int(ys_f[idx_s]), int(xs_f[idx_s])
            if all((sy - py) ** 2 + (sx - px) ** 2 >= max(4, min_sep2 // 2) for py, px in seeds):
                seeds.append((sy, sx))
                if len(seeds) >= k_tgt * 2:
                    break

    if len(seeds) <= 1:
        out[fg_mask] = 1
        return out

    # 2) Pure-integer geodesic Dijkstra watershed strictly inside fg_mask
    labels = np.zeros((h, w), dtype=np.int32)
    dist_g = np.full((h, w), 1 << 30, dtype=np.int32)
    pq: list[tuple[int, int, int, int]] = []  # (dist, seed_id, y, x)
    for sid, (sy, sx) in enumerate(seeds, start=1):
        dist_g[sy, sx] = 0
        labels[sy, sx] = sid
        heapq.heappush(pq, (0, sid, sy, sx))

    while pq:
        d_cur, sid, cy, cx = heapq.heappop(pq)
        if d_cur > int(dist_g[cy, cx]):
            continue
        eb0 = int(edge_bar[cy, cx])
        cr0 = int(cr_i[cy, cx])
        cb0 = int(cb_i[cy, cx])
        z0 = int(qz[cy, cx])
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and fg_mask[ny, nx]:
                eb = eb0 if eb0 >= int(edge_bar[ny, nx]) else int(edge_bar[ny, nx])
                cd = abs(cr0 - int(cr_i[ny, nx])) + abs(cb0 - int(cb_i[ny, nx]))
                dz = abs(z0 - int(qz[ny, nx]))
                hinge_z = (dz - slope_tol_q) if dz > slope_tol_q else 0
                step_cost = 8 + (eb >> 5) + (cd >> 1) + hinge_z * 2
                nd = d_cur + step_cost
                if nd < int(dist_g[ny, nx]):
                    dist_g[ny, nx] = nd
                    labels[ny, nx] = sid
                    heapq.heappush(pq, (nd, sid, ny, nx))

    # Any tiny disconnected foreground islands (e.g. 1-8px fur/cloth wisps detached by downscaling)
    # are absorbed directly into their nearest reached watershed basin so they never waste Cluster64 slots!
    unreached = fg_mask & (labels == 0)
    next_id = len(seeds) + 1
    if np.any(unreached):
        reached_ys, reached_xs = np.nonzero(labels > 0)
        uys, uxs = np.nonzero(unreached)
        for uy, ux in zip(uys.tolist(), uxs.tolist()):
            if labels[uy, ux] != 0:
                continue
            dq = deque([(uy, ux)])
            comp_pts: list[tuple[int, int]] = []
            labels[uy, ux] = -1
            while dq:
                ry, rx = dq.popleft()
                comp_pts.append((ry, rx))
                for ny, nx in ((ry - 1, rx), (ry + 1, rx), (ry, rx - 1), (ry, rx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and fg_mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = -1
                        dq.append((ny, nx))
            if len(comp_pts) < max(24, fg_count // 120) and len(reached_ys) > 0:
                my = sum(p[0] for p in comp_pts) / len(comp_pts)
                mx = sum(p[1] for p in comp_pts) / len(comp_pts)
                ni = int(np.argmin((reached_ys - my) ** 2 + (reached_xs - mx) ** 2))
                nearest_lbl = int(labels[reached_ys[ni], reached_xs[ni]])
                for py, px in comp_pts:
                    labels[py, px] = nearest_lbl
            else:
                for py, px in comp_pts:
                    labels[py, px] = next_id
                next_id += 1

    # 3) Build Region Adjacency Graph (RAG) and deterministically merge lowest-barrier pairs
    #    while protecting narrow anatomical necks (small contact width relative to region girth)
    n_basins = next_id
    areas = np.bincount(labels.ravel(), minlength=n_basins).astype(np.int64)
    # Absorb tiny disconnected speckle basins (e.g. a seed that landed on a 1-8px detached fur/cloth wisp)
    # into their nearest substantial basin before counting against `target_clusters`!
    min_island = max(24, fg_count // 120)
    big_ids = [i for i in range(1, n_basins) if int(areas[i]) >= min_island]
    if big_ids:
        big_mask = np.isin(labels, big_ids)
        big_ys, big_xs = np.nonzero(big_mask)
        for i in range(1, n_basins):
            if 0 < int(areas[i]) < min_island:
                iys, ixs = np.nonzero(labels == i)
                # Only absorb if completely disconnected from all other basins (no 4-neighbor contact)
                has_nb = False
                for py, px in zip(iys.tolist(), ixs.tolist()):
                    for ny, nx in ((py - 1, px), (py + 1, px), (py, px - 1), (py, px + 1)):
                        if 0 <= ny < h and 0 <= nx < w and labels[ny, nx] > 0 and labels[ny, nx] != i:
                            has_nb = True
                            break
                    if has_nb:
                        break
                if not has_nb:
                    ni = int(np.argmin((big_ys - float(np.mean(iys))) ** 2 + (big_xs - float(np.mean(ixs))) ** 2))
                    tgt_lbl = int(labels[big_ys[ni], big_xs[ni]])
                    labels[iys, ixs] = tgt_lbl
        areas = np.bincount(labels.ravel(), minlength=n_basins).astype(np.int64)

    active_basins = {i for i in range(1, n_basins) if int(areas[i]) > 0}
    parent = list(range(n_basins))

    def find_root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Accumulate shared perimeter barrier & contact count for every adjacent basin pair (u < v)
    edge_sum: dict[tuple[int, int], int] = {}
    edge_cnt: dict[tuple[int, int], int] = {}

    def _add_contacts(la: np.ndarray, lb: np.ndarray, bar_ab: np.ndarray) -> None:
        diff_m = (la > 0) & (lb > 0) & (la != lb)
        if not np.any(diff_m):
            return
        a_v = la[diff_m]
        b_v = lb[diff_m]
        lo_v = np.minimum(a_v, b_v)
        hi_v = np.maximum(a_v, b_v)
        w_v = bar_ab[diff_m]
        for u_i, v_i, wi in zip(lo_v.tolist(), hi_v.tolist(), w_v.tolist()):
            key = (u_i, v_i)
            edge_sum[key] = edge_sum.get(key, 0) + wi
            edge_cnt[key] = edge_cnt.get(key, 0) + 1

    # Horizontal & vertical inter-basin contacts
    dz_h = np.maximum(0, np.abs(qz[:, :-1] - qz[:, 1:]) - slope_tol_q)
    bar_h = (
        16
        + (np.maximum(edge_bar[:, :-1], edge_bar[:, 1:]) >> 4)
        + np.abs(cr_i[:, :-1] - cr_i[:, 1:]) + np.abs(cb_i[:, :-1] - cb_i[:, 1:])
        + dz_h * 4
    )
    _add_contacts(labels[:, :-1], labels[:, 1:], bar_h)

    dz_v = np.maximum(0, np.abs(qz[:-1, :] - qz[1:, :]) - slope_tol_q)
    bar_v = (
        16
        + (np.maximum(edge_bar[:-1, :], edge_bar[1:, :]) >> 4)
        + np.abs(cr_i[:-1, :] - cr_i[1:, :]) + np.abs(cb_i[:-1, :] - cb_i[1:, :])
        + dz_v * 4
    )
    _add_contacts(labels[:-1, :], labels[1:, :], bar_v)

    # Iteratively merge minimum-cost adjacent pair until <= target_clusters (or no connected pairs remain)
    while len(active_basins) > k_tgt and edge_cnt:
        best_cost = None
        best_pair: tuple[int, int] | None = None
        for (u_i, v_i), cnt in edge_cnt.items():
            if cnt <= 0:
                continue
            mean_bar = float(edge_sum[(u_i, v_i)]) / float(cnt)
            # Neck-protection factor: penalize merging two substantial regions joined only by a narrow neck
            min_girth = math.sqrt(float(min(int(areas[u_i]), int(areas[v_i]))))
            neck_pen = 1.0 + max(0.0, (min_girth - float(cnt)) / max(1.0, min_girth)) * 1.8
            # Mild size-balance bonus so tiny noise slivers absorb cleanly into their parent limb
            size_scale = 0.45 if min(int(areas[u_i]), int(areas[v_i])) < max(12, fg_count // 140) else 1.0
            cost = (mean_bar * neck_pen * size_scale, u_i, v_i)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_pair = (u_i, v_i)

        if best_pair is None:
            break
        u_keep, v_drop = best_pair
        # Merge v_drop -> u_keep
        parent[v_drop] = u_keep
        areas[u_keep] += areas[v_drop]
        areas[v_drop] = 0
        active_basins.discard(v_drop)

        # Rewire incident edges of v_drop into u_keep deterministically
        del edge_cnt[best_pair]
        del edge_sum[best_pair]
        to_rewire = [k for k in edge_cnt if v_drop in k]
        for k_old in to_rewire:
            other = k_old[1] if k_old[0] == v_drop else k_old[0]
            c_old = edge_cnt.pop(k_old)
            s_old = edge_sum.pop(k_old)
            if other == u_keep:
                continue
            k_new = (u_keep, other) if u_keep < other else (other, u_keep)
            edge_cnt[k_new] = edge_cnt.get(k_new, 0) + c_old
            edge_sum[k_new] = edge_sum.get(k_new, 0) + s_old

    # Remap surviving basins deterministically to compact IDs 1..K (ordered top-to-bottom, left-to-right by centroid!)
    root_lut = np.array([find_root(i) for i in range(n_basins)], dtype=np.int32)
    merged = root_lut[labels]
    surv = sorted(int(r) for r in active_basins)
    centroids: list[tuple[int, int, int]] = []
    for r_id in surv:
        ys_r, xs_r = np.nonzero(merged == r_id)
        if len(ys_r) == 0:
            continue
        centroids.append((int(np.mean(ys_r)), int(np.mean(xs_r)), r_id))
    centroids.sort()

    compact_lut = np.zeros(n_basins, dtype=np.uint8)
    for new_id, (_cy, _cx, r_id) in enumerate(centroids, start=1):
        compact_lut[r_id] = np.uint8(min(63, new_id))
    out = compact_lut[merged]
    out[~fg_mask] = 0
    return out


def _snap_bgr555_u8(rgb_f: np.ndarray) -> np.ndarray:
    """Snap normalized `[0, 1]` float RGB strictly to exact 15-bit SNES BGR555 bit-replicated levels."""
    q5 = np.clip(np.round(np.clip(rgb_f, 0.0, 1.0) * np.float32(31.0)), 0, 31).astype(np.uint8)
    return ((q5 << np.uint8(3)) | (q5 >> np.uint8(2))).astype(np.uint8)


def _weighted_mediancut_bgr555(rgb_u8: np.ndarray, weights: np.ndarray, k_colors: int) -> np.ndarray:
    """Deterministic pure-NumPy salience-weighted median-cut quantizer snapping centroids to exact BGR555."""
    pts_u8 = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 3)
    w_in = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 1.0)
    k = max(1, min(255, int(k_colors)))
    if len(pts_u8) == 0:
        return np.zeros((k, 3), dtype=np.uint8)

    # Exact 15-bit BGR555 histogram collapse (v1.4.0): merges duplicate 5-bit RGB pixels into <= 32,768
    # additive-weight bins before median-cut -> mathematically preserves exact mean, variance & span while
    # cutting 512x512 quantization from 163 ms down to ~4 ms (~40x faster)!
    if len(pts_u8) > 4096:
        codes = (
            ((pts_u8[:, 0].astype(np.int32) >> 3) << 10)
            | ((pts_u8[:, 1].astype(np.int32) >> 3) << 5)
            | (pts_u8[:, 2].astype(np.int32) >> 3)
        )
        w_hist = np.bincount(codes, weights=w_in, minlength=32768)
        nz = np.flatnonzero(w_hist > 0.0)
        r5 = (nz >> 10) & 31
        g5 = (nz >> 5) & 31
        b5 = nz & 31
        pts = np.stack(
            [((r5 << 3) | (r5 >> 2)), ((g5 << 3) | (g5 >> 2)), ((b5 << 3) | (b5 >> 2))],
            axis=-1,
        ).astype(np.float32)
        w = w_hist[nz]
    else:
        pts = pts_u8.astype(np.float32)
        w = w_in

    # Perceptual RGB axis weights (rec.601 luminance emphasis)
    ch_w = np.array([0.30, 0.59, 0.11], dtype=np.float64)

    def _box_priority(idxs: np.ndarray) -> tuple[float, int]:
        if len(idxs) <= 1:
            return (0.0, 0)
        sub = pts[idxs]
        sw = w[idxs]
        w_sum = float(np.sum(sw))
        if w_sum <= 0.0:
            return (0.0, 0)
        mean = (sw @ sub) / w_sum
        diff = sub - mean[None, :]
        var = ((sw[:, None] * (diff * diff)).sum(axis=0) / w_sum) * ch_w
        span = (sub.max(axis=0) - sub.min(axis=0)).astype(np.float64) * ch_w
        if float(span.max()) < 1.0:
            return (0.0, 0)
        axis = int(np.argmax(var * (span + 1.0)))
        prio = float(var[axis]) * float(span[axis]) * math.sqrt(w_sum)
        return (prio, axis)

    boxes: list[tuple[float, int, int, np.ndarray]] = []
    all_idx = np.arange(len(pts), dtype=np.int32)
    p0, ax0 = _box_priority(all_idx)
    boxes.append((p0, 0, ax0, all_idx))
    uid = 1

    while len(boxes) < k:
        # Pick highest-priority splittable box deterministically
        best_i = -1
        best_p = 0.0
        for bi, (pr, _id, _ax, idxs) in enumerate(boxes):
            if len(idxs) >= 2 and pr > best_p:
                best_p = pr
                best_i = bi
        if best_i < 0:
            break
        _pr, _id, axis, idxs = boxes.pop(best_i)
        order = np.argsort(pts[idxs, axis], kind="mergesort")
        s_idx = idxs[order]
        csum = np.cumsum(w[s_idx])
        half = csum[-1] * 0.5
        split = int(np.searchsorted(csum, half))
        split = max(1, min(len(s_idx) - 1, split))
        left, right = s_idx[:split], s_idx[split:]
        pl, axl = _box_priority(left)
        pr_r, axr = _box_priority(right)
        boxes.append((pl, uid, axl, left))
        uid += 1
        boxes.append((pr_r, uid, axr, right))
        uid += 1

    centroids = np.zeros((len(boxes), 3), dtype=np.float32)
    for bi, (_pr, _id, _ax, idxs) in enumerate(boxes):
        sw = w[idxs]
        centroids[bi] = (sw @ pts[idxs]) / max(1.0, float(np.sum(sw)))

    pal = _snap_bgr555_u8(centroids / np.float32(255.0))
    # Sort palette deterministically by luminance
    lum_p = 0.2126 * pal[:, 0] + 0.7152 * pal[:, 1] + 0.0722 * pal[:, 2]
    pal = pal[np.argsort(lum_p, kind="mergesort")]
    return pal


def salience_guided_quantize(
    image: str | Path | np.ndarray | Image.Image,
    *,
    target_width: int,
    target_height: int,
    fg_mask: np.ndarray | None = None,
    depth_map: np.ndarray | None = None,
    backdrop_rgb: np.ndarray | None = None,
    fg_colors: int = 32,
    bg_colors: int = 12,
    n_colors: int | None = None,
    salience_map: np.ndarray | None = None,
    salience_power: float = 0.85,
    bimodal_snap: float = 0.35,
    warm_hi: tuple[float, float, float] = (1.06, 1.02, 0.91),
    cool_sh: tuple[float, float, float] = (0.12, 0.10, 0.22),
    shadow_strength: float = 0.28,
    sat_boost: float = 1.28,
    contrast: float = 1.18,
    gamma: float = 0.93,
    dither_fg: float = 0.18,
    dither_bg: float = 0.45,
    dither_strength: float | None = None,
    outline_rgb: tuple[int, int, int] | None = (24, 16, 33),
    rim_light: float = 0.16,
    internal_crease: bool = True,
    seed: int = 0x517CC1B727220A95,
) -> dict[str, Any]:
    """2-Jet Hessian + Structure-Tensor salience-guided downsampling & BGR555 pixel-art compiler.

    Preserves 1-2 px high-curvature micro-features (eye glints, dark pupils, sharp contour tips)
    that uniform BOX filtering and unweighted MEDIANCUT destroy, allocates foreground BGR555 slots
    strictly inside `fg_mask` weighted by integer Hessian/Scharr salience, and snaps every palette
    entry strictly to 15-bit SNES BGR555.

    Unified API upgrades (R5):
      - Optional precomputed `salience_map` avoids redundant full-resolution Structure Tensor passes
        across multi-tier fidelity ladders (`build_bgr555_fidelity_ladder`).
      - Optional unified aliases `n_colors` and `dither_strength` match `photo_to_pixel_art` /
        `quantize_snes_bgr555` ergonomics while preserving 100% backward compatibility.
    """
    src_u8 = _load_rgb_u8(image)
    sh, sw = src_u8.shape[:2]
    gw, gh = max(1, int(target_width)), max(1, int(target_height))

    if n_colors is not None:
        tot_c = max(4, min(254, int(n_colors)))
        if fg_mask is not None:
            fg_colors = max(2, int(round(tot_c * 0.65)))
            bg_colors = max(2, tot_c - fg_colors)
        else:
            fg_colors = tot_c
            bg_colors = 0
    if dither_strength is not None:
        ds = float(np.clip(dither_strength, 0.0, 1.0))
        dither_fg = ds
        dither_bg = ds

    # 1) Full-resolution integer 2-Jet Hessian + 1-Jet Scharr salience map S(y, x) (reused if provided!)
    if salience_map is not None and np.asarray(salience_map).shape == (sh, sw):
        sal_full = np.asarray(salience_map, dtype=np.float32)
    else:
        src_rgba = np.empty((sh, sw, 4), dtype=np.uint8)
        src_rgba[..., :3] = src_u8
        src_rgba[..., 3] = 255
        tensor = compute_integer_structure_tensor(src_rgba)
        h_det = tensor["hessian_det"].astype(np.int64)
        k_pos = np.maximum(0, h_det)
        gx = tensor["gx_luma"].astype(np.int64)
        gy = tensor["gy_luma"].astype(np.int64)
        tr_i = gx * gx + gy * gy
        sal_full = (
            1.0
            + 8.0 * np.minimum(24.0, (k_pos >> 6).astype(np.float32))
            + 1.0 * np.minimum(10.0, (tr_i >> 14).astype(np.float32))
        ).astype(np.float32)

    # 2) Salience-weighted block contraction from (sh, sw) -> (gh, gw) with optional bimodal snapping
    #    Dispatches to zero-copy C++20 libvgm2_native.so when available (< 8 ms @ 1MP), else vectorized NumPy!
    snap_k = float(np.clip(bimodal_snap, 0.0, 1.0))
    lib_nat = _get_vgm_rt_native()
    if lib_nat is not None:
        src_c = np.ascontiguousarray(src_u8, dtype=np.uint8)
        sal_c = np.ascontiguousarray(sal_full, dtype=np.float32)
        small_rgb = np.empty((gh, gw, 3), dtype=np.float32)
        small_sal = np.empty((gh, gw), dtype=np.float32)
        lib_nat.vgm_rt_salience_bgr555_contract_c(
            src_c.ctypes.data,
            sal_c.ctypes.data,
            sw,
            sh,
            gw,
            gh,
            float(max(0.0, salience_power)),
            snap_k,
            small_rgb.ctypes.data,
            small_sal.ctypes.data,
        )
    else:
        rgb_f_src = src_u8.astype(np.float32) / np.float32(255.0)
        lum_src = (0.2126 * rgb_f_src[..., 0] + 0.7152 * rgb_f_src[..., 1] + 0.0722 * rgb_f_src[..., 2]).astype(np.float32)
        w_sal = sal_full ** np.float32(max(0.0, salience_power))
        if gh == sh and gw == sw:
            small_rgb = rgb_f_src.copy()
            small_sal = sal_full.copy()
        else:
            y_edges = np.linspace(0, sh, gh + 1, dtype=np.int32)
            x_edges = np.linspace(0, sw, gw + 1, dtype=np.int32)
            y_starts = np.minimum(sh - 1, y_edges[:-1])
            x_starts = np.minimum(sw - 1, x_edges[:-1])
            w_rgb = rgb_f_src * w_sal[..., None]
            sum_w_y = np.add.reduceat(w_sal.astype(np.float64), y_starts, axis=0)
            sum_w = np.add.reduceat(sum_w_y, x_starts, axis=1)
            sum_c_y = np.add.reduceat(w_rgb.astype(np.float64), y_starts, axis=0)
            sum_c = np.add.reduceat(sum_c_y, x_starts, axis=1)
            small_rgb = (sum_c / np.maximum(1e-6, sum_w)[..., None]).astype(np.float32)
            sal_y = np.maximum.reduceat(sal_full, y_starts, axis=0)
            small_sal = np.maximum.reduceat(sal_y, x_starts, axis=1).astype(np.float32)
            if snap_k > 0.0:
                lmin_y = np.minimum.reduceat(lum_src, y_starts, axis=0)
                lmin = np.minimum.reduceat(lmin_y, x_starts, axis=1)
                lmax_y = np.maximum.reduceat(lum_src, y_starts, axis=0)
                lmax = np.maximum.reduceat(lmax_y, x_starts, axis=1)
                y_lens = np.maximum(1, np.minimum(sh, np.maximum(y_edges[:-1] + 1, y_edges[1:])) - y_edges[:-1])
                x_lens = np.maximum(1, np.minimum(sw, np.maximum(x_edges[:-1] + 1, x_edges[1:])) - x_edges[:-1])
                cell_area = y_lens[:, None] * x_lens[None, :]
                bi_ys, bi_xs = np.where((lmax - lmin > np.float32(0.28)) & (cell_area >= 4))
                for iy_i, ix_i in zip(bi_ys.tolist(), bi_xs.tolist()):
                    ya, yb = int(y_edges[iy_i]), min(sh, max(int(y_edges[iy_i]) + 1, int(y_edges[iy_i + 1])))
                    xa, xb = int(x_edges[ix_i]), min(sw, max(int(x_edges[ix_i]) + 1, int(x_edges[ix_i + 1])))
                    blk_rgb = rgb_f_src[ya:yb, xa:xb].reshape(-1, 3)
                    blk_w = w_sal[ya:yb, xa:xb].reshape(-1)
                    blk_l = lum_src[ya:yb, xa:xb].reshape(-1)
                    med_l = float(np.median(blk_l))
                    ext_score = blk_w * (np.abs(blk_l - med_l) + np.float32(0.05))
                    peak_i = int(np.argmax(ext_score))
                    small_rgb[iy_i, ix_i] = small_rgb[iy_i, ix_i] * (1.0 - snap_k) + blk_rgb[peak_i] * snap_k

    # Resize masks/depth cleanly onto target sprite grid
    if fg_mask is not None:
        fg_src = np.asarray(fg_mask, dtype=np.uint8) * 255
        fg_f = np.asarray(Image.fromarray(fg_src, mode="L").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        fg = fg_f >= 0.48
    else:
        fg = np.ones((gh, gw), dtype=bool)

    depth_s: np.ndarray | None = None
    if depth_map is not None:
        dm = np.asarray(depth_map, dtype=np.float32)
        if dm.shape != (gh, gw):
            dm = np.array(Image.fromarray(dm, mode="F").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32, copy=True)
        depth_s = dm

    # 3) Hue-shifted RPG tonal grading strictly on foreground support
    fg_rgb = np.clip(small_rgb, 0.0, 1.0) ** np.float32(gamma)
    fg_rgb = np.clip((fg_rgb - np.float32(0.42)) * np.float32(contrast) + np.float32(0.42), 0.0, 1.0)
    lum_g = 0.2126 * fg_rgb[..., 0] + 0.7152 * fg_rgb[..., 1] + 0.0722 * fg_rgb[..., 2]
    fg_rgb = np.clip(lum_g[..., None] + (fg_rgb - lum_g[..., None]) * np.float32(sat_boost), 0.0, 1.0)
    hi_w = np.clip((lum_g - np.float32(0.42)) / np.float32(0.58), 0.0, 1.0)[..., None]
    fg_rgb = np.clip(fg_rgb * (np.float32(1.0) + hi_w * (np.array(warm_hi, dtype=np.float32)[None, None, :] - np.float32(1.0))), 0.0, 1.0)
    sh_w = (np.clip((np.float32(0.46) - lum_g) / np.float32(0.46), 0.0, 1.0) ** np.float32(1.35))[..., None] * np.float32(shadow_strength)
    fg_rgb = np.clip(fg_rgb * (np.float32(1.0) - sh_w) + np.array(cool_sh, dtype=np.float32)[None, None, :] * sh_w, 0.0, 1.0)

    # Silhouette boundary & optional top-left rim highlight
    fg_pad = np.pad(fg, 1, mode="constant", constant_values=False)
    is_outer_edge = fg & ((~fg_pad[:-2, 1:-1]) | (~fg_pad[2:, 1:-1]) | (~fg_pad[1:-1, :-2]) | (~fg_pad[1:-1, 2:]))
    if rim_light > 0.0 and np.any(fg):
        fg_er = fg & fg_pad[:-2, 1:-1] & fg_pad[2:, 1:-1] & fg_pad[1:-1, :-2] & fg_pad[1:-1, 2:]
        fe_p = np.pad(fg_er, 1, mode="constant", constant_values=False)
        rim_m = fg_er & ((~fe_p[:-2, 1:-1]) | (~fe_p[1:-1, :-2]))
        warm_rim = np.array([0.96, 0.88, 0.72], dtype=np.float32)
        fg_rgb[rim_m] = np.clip(fg_rgb[rim_m] * (1.0 - rim_light) + warm_rim * rim_light, 0.0, 1.0)

    # Backdrop source (custom clean RPG backdrop or downsampled original background)
    if backdrop_rgb is not None:
        bg_arr = np.asarray(backdrop_rgb, dtype=np.float32)
        if float(np.max(bg_arr)) > 1.5:
            bg_arr = bg_arr / np.float32(255.0)
        if bg_arr.shape[:2] != (gh, gw):
            bg_u8_t = np.clip(np.round(bg_arr * 255.0), 0, 255).astype(np.uint8)
            bg_rgb = np.asarray(Image.fromarray(bg_u8_t, mode="RGB").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32) / np.float32(255.0)
        else:
            bg_rgb = bg_arr[..., :3]
    else:
        bg_rgb = small_rgb

    # Gradient-aware ordered 4x4 Bayer dithering + BGR555 snap
    yy, xx = np.meshgrid(np.arange(gh, dtype=np.int32), np.arange(gw, dtype=np.int32), indexing="ij")
    bayer0 = BAYER_4X4[yy & 3, xx & 3] - np.float32(0.5)
    fg_snes = _snap_bgr555_u8(fg_rgb + (bayer0 * np.float32(dither_fg / 16.0))[..., None])
    bg_snes = _snap_bgr555_u8(bg_rgb + (bayer0 * np.float32(dither_bg / 16.0))[..., None])

    # 4) Salience-weighted BGR555 median-cut (separate budgets for BG and FG!)
    has_bg = bool(np.any(~fg))
    bg_pal = (
        _weighted_mediancut_bgr555(bg_snes[~fg], np.ones(int(np.sum(~fg)), dtype=np.float64), max(2, int(bg_colors)))
        if has_bg
        else np.zeros((0, 3), dtype=np.uint8)
    )

    n_fg_alloc = max(2, int(fg_colors) - (1 if outline_rgb is not None else 0))
    fg_pal_core = (
        _weighted_mediancut_bgr555(fg_snes[fg], small_sal[fg].astype(np.float64), n_fg_alloc)
        if np.any(fg)
        else np.zeros((1, 3), dtype=np.uint8)
    )
    if outline_rgb is not None:
        ol_bgr555 = _snap_bgr555_u8(np.array(outline_rgb, dtype=np.float32) / np.float32(255.0))
        fg_pal = np.vstack([ol_bgr555[None, :], fg_pal_core])
    else:
        fg_pal = fg_pal_core

    pal_rgb = np.vstack([bg_pal, fg_pal]) if len(bg_pal) > 0 else fg_pal
    pal_rgba = np.zeros((256, 4), dtype=np.uint8)
    pal_rgba[: len(pal_rgb), :3] = pal_rgb
    pal_rgba[: len(pal_rgb), 3] = 255

    w_rgb = np.array([0.30, 0.59, 0.11], dtype=np.float32)
    indices = np.zeros((gh, gw), dtype=np.uint8)
    bg_off = len(bg_pal)

    def _map_bgr555_lut(px_rgb_u8: np.ndarray, pal_u8: np.ndarray) -> np.ndarray:
        """Bit-exact O(N + U*K) nearest-palette lookup via C++20 32KB L1D BGR555 cache (or pure NumPy fallback)."""
        if lib_nat is not None:
            px_c = np.ascontiguousarray(px_rgb_u8, dtype=np.uint8)
            pal_c = np.ascontiguousarray(pal_u8, dtype=np.uint8)
            out_i = np.empty(len(px_c), dtype=np.uint8)
            lib_nat.vgm_rt_bgr555_lut_map_c(px_c.ctypes.data, len(px_c), pal_c.ctypes.data, len(pal_c), out_i.ctypes.data)
            return out_i
        codes = (
            ((px_rgb_u8[:, 0].astype(np.int32) >> 3) << 10)
            | ((px_rgb_u8[:, 1].astype(np.int32) >> 3) << 5)
            | (px_rgb_u8[:, 2].astype(np.int32) >> 3)
        )
        uniq_codes, first_idx, inv_idx = np.unique(codes, return_index=True, return_inverse=True)
        uniq_rgb = px_rgb_u8[first_idx].astype(np.float32)
        pal_f = pal_u8.astype(np.float32)
        out_u = np.empty(len(uniq_codes), dtype=np.uint8)
        chunk = 2048
        for s0 in range(0, len(uniq_codes), chunk):
            s1 = min(len(uniq_codes), s0 + chunk)
            diff = uniq_rgb[s0:s1, None, :] - pal_f[None, :, :]
            out_u[s0:s1] = np.argmin(np.sum((diff * diff) * w_rgb, axis=-1), axis=-1).astype(np.uint8)
        return out_u[inv_idx]

    if has_bg:
        indices[~fg] = _map_bgr555_lut(bg_snes[~fg], bg_pal)
    if np.any(fg):
        fg_idx = _map_bgr555_lut(fg_snes[fg], fg_pal)
        indices[fg] = (fg_idx + bg_off).astype(np.uint8)

    outline_px = 0
    if outline_rgb is not None and np.any(fg):
        ol_idx = np.uint8(bg_off)
        if has_bg:
            indices[is_outer_edge] = ol_idx
        if internal_crease and depth_s is not None:
            dp = np.pad(depth_s, 1, mode="edge")
            djump = np.maximum.reduce([
                np.abs(depth_s - dp[:-2, 1:-1]),
                np.abs(depth_s - dp[2:, 1:-1]),
                np.abs(depth_s - dp[1:-1, :-2]),
                np.abs(depth_s - dp[1:-1, 2:]),
            ])
            lum_s = 0.2126 * small_rgb[..., 0] + 0.7152 * small_rgb[..., 1] + 0.0722 * small_rgb[..., 2]
            crease = fg & (~is_outer_edge) & (djump > 0.55) & (lum_s < 0.26)
            indices[crease] = ol_idx
        outline_px = int(np.sum(indices == ol_idx))

    canvas = PixelBitCanvas(
        width=gw,
        height=gh,
        bpp=8,
        pixel_size_m=0.04,
        palette=pal_rgba,
        indices=indices,
        depth=depth_s,
        seed=seed,
    )
    return {
        "canvas": canvas,
        "rgb_u8": canvas.to_rgba8()[..., :3],
        "fg_mask": fg,
        "salience_grid": small_sal,
        "n_colors": int(len(np.unique(indices))),
        "fg_colors_used": int(len(np.unique(indices[fg]))) if np.any(fg) else 0,
        "bg_colors_used": int(len(np.unique(indices[~fg]))) if has_bg else 0,
        "outline_pixels": outline_px,
        "state_hash": canvas.state_hash(),
    }


def sanitize_bitmap_label(text: str) -> str:
    """Transliterate common Unicode math/typography characters into crisp ASCII for PIL bitmap fonts."""
    repl = (
        ("×", "x"),
        ("·", "|"),
        ("—", "-"),
        ("–", "-"),
        ("→", "->"),
        ("←", "<-"),
        ("↔", "<->"),
        ("°", " deg"),
        ("τ", "tau"),
        ("µ", "u"),
        ("≤", "<="),
        ("≥", ">="),
        ("≠", "!="),
    )
    out = str(text)
    for src_ch, dst_ch in repl:
        out = out.replace(src_ch, dst_ch)
    return out.encode("ascii", "replace").decode("ascii")


def load_label_font(size: int = 13) -> tuple[Any, bool]:
    """Load a verified system TrueType font if available, else PIL default bitmap font.
    Returns `(font, is_truetype)` so callers can sanitize labels when `is_truetype` is False.
    """
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
    )
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size), True
            except OSError:
                pass
    return ImageFont.load_default(), False


def render_projective_quads_image(
    pos: np.ndarray,
    tris: np.ndarray,
    rgb: np.ndarray,
    *,
    cam_pos: Sequence[float],
    target: Sequence[float],
    width: int = 640,
    height: int = 360,
    fov_h_deg: float = 58.0,
    bg_rgb: tuple[int, int, int] = (14, 15, 22),
    near_z: float = 0.25,
) -> np.ndarray:
    """Exact 4-corner / triangle projective software rasterizer with top-left edge tie-breaking & Z-buffer.

    Rasterizes the actual shared-vertex triangles emitted by `compile_anisotropic_depth_canvas`
    (`quad_fill = 1.0`) in quantized 1/16 px fixed-point screen coordinates with exact 2D half-space
    edge functions and a `float32` `1/z` depth buffer -> zero foreshortening Moire cracks at any angle!
    """
    img = np.empty((height, width, 3), dtype=np.uint8)
    img[:] = np.array(bg_rgb, dtype=np.uint8)
    pos_a = np.asarray(pos, dtype=np.float64)
    tris_a = np.asarray(tris, dtype=np.int64)
    rgb_a = np.asarray(rgb, dtype=np.float32)
    if len(pos_a) == 0 or len(tris_a) == 0:
        return img

    fwd, right, up = PHOTO.camera_basis(cam_pos, target)
    rel = pos_a - np.asarray(cam_pos, dtype=np.float64)[None, :]
    zc = rel @ fwd
    xc = rel @ right
    yc = rel @ up

    fx = 0.5 * float(width) / math.tan(0.5 * math.radians(fov_h_deg))
    cx, cy = float(width) * 0.5, float(height) * 0.5

    # Sub-pixel fixed-point quantization (1/16 px) ensures shared vertices land on IDENTICAL integers!
    SUB = 16
    safe_z = np.where(zc > near_z, zc, np.float64(1.0))
    sx_fp = np.round((cx + fx * xc / safe_z) * SUB).astype(np.int64)
    sy_fp = np.round((cy - fx * yc / safe_z) * SUB).astype(np.int64)
    inv_z = np.where(zc > near_z, 1.0 / safe_z, 0.0).astype(np.float32)

    col_u8 = (
        np.clip(np.round(rgb_a * 255.0), 0, 255).astype(np.uint8)
        if rgb_a.dtype != np.uint8
        else rgb_a
    )
    zbuf = np.zeros((height, width), dtype=np.float32)  # stores max 1/z (0.0 = far background)

    # Filter triangles strictly in front of near plane
    t0, t1, t2 = tris_a[:, 0], tris_a[:, 1], tris_a[:, 2]
    vis_tri = (zc[t0] > near_z) & (zc[t1] > near_z) & (zc[t2] > near_z)
    vis_idxs = np.nonzero(vis_tri)[0]

    for ti in vis_idxs.tolist():
        i0, i1, i2 = int(t0[ti]), int(t1[ti]), int(t2[ti])
        x0, y0 = int(sx_fp[i0]), int(sy_fp[i0])
        x1, y1 = int(sx_fp[i1]), int(sy_fp[i1])
        x2, y2 = int(sx_fp[i2]), int(sy_fp[i2])

        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area == 0:
            continue
        # Ensure consistent positive (CCW in screen-Y-down) winding for top-left rule
        if area < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            i1, i2 = i2, i1
            area = -area

        min_x = max(0, (min(x0, x1, x2) + (SUB // 2 - 1)) // SUB)
        max_x = min(width - 1, (max(x0, x1, x2) + (SUB // 2)) // SUB)
        min_y = max(0, (min(y0, y1, y2) + (SUB // 2 - 1)) // SUB)
        max_y = min(height - 1, (max(y0, y1, y2) + (SUB // 2)) // SUB)
        if min_x > max_x or min_y > max_y:
            continue

        # Top-left fill-rule bias: 0 for top (dy==0 & dx>0) or left (dy<0) edges, -1 otherwise
        def _is_top_left(ax: int, ay: int, bx: int, by: int) -> bool:
            return (ay == by and bx > ax) or (by < ay)

        b0 = 0 if _is_top_left(x1, y1, x2, y2) else -1
        b1 = 0 if _is_top_left(x2, y2, x0, y0) else -1
        b2 = 0 if _is_top_left(x0, y0, x1, y1) else -1

        # Pixel centers in fixed-point: px*SUB + SUB//2
        px_fp = (np.arange(min_x, max_x + 1, dtype=np.int64) * SUB + (SUB // 2))[None, :]
        py_fp = (np.arange(min_y, max_y + 1, dtype=np.int64) * SUB + (SUB // 2))[:, None]

        e0 = (x2 - x1) * (py_fp - y1) - (y2 - y1) * (px_fp - x1)
        e1 = (x0 - x2) * (py_fp - y2) - (y0 - y2) * (px_fp - x2)
        e2 = (x1 - x0) * (py_fp - y0) - (y1 - y0) * (px_fp - x0)

        inside = (e0 + b0 >= 0) & (e1 + b1 >= 0) & (e2 + b2 >= 0)
        if not np.any(inside):
            continue

        inv_area = np.float32(1.0 / float(area))
        iz_pix = (
            e0.astype(np.float32) * inv_z[i0]
            + e1.astype(np.float32) * inv_z[i1]
            + e2.astype(np.float32) * inv_z[i2]
        ) * inv_area

        z_slice = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        upd = inside & (iz_pix > z_slice)
        if np.any(upd):
            z_slice[upd] = iz_pix[upd]
            img[min_y : max_y + 1, min_x : max_x + 1][upd] = col_u8[i0]

    return img


# ============================================================================
# Temporal VGMD v1 Dirty-Tile Delta Stream, Quotient Cluster Correspondence,
# Predictive Ripple-Fill In-Betweening & Multi-Plane 3D Animated Diorama Set
# (100% Zero-Float Core Transport/Fill, Bit-Exact C++20 <-> Python Parity!)
# ============================================================================
VGMD_FLAG_HAS_DEPTH_Q16 = 1 << 0
VGMD_FLAG_HAS_DEPTH_F32 = 1 << 1
_VGMD_HDR_FMT = "<4sIIIBBHIQQQQ8s"
_VGMD_HDR_SIZE = struct.calcsize(_VGMD_HDR_FMT)
assert _VGMD_HDR_SIZE == 64
_VGMD_MOTION_FMT = "<BBHhhhhhh"
_VGMD_MOTION_SIZE = struct.calcsize(_VGMD_MOTION_FMT)
assert _VGMD_MOTION_SIZE == 16


def morton2d_decode(code: int) -> tuple[int, int]:
    """Portable 2D Morton Z-order inverse matching C++20 `vgm_rt::morton2d_decode`."""
    def compact1(n: int) -> int:
        n &= 0x55555555
        n = (n ^ (n >> 1)) & 0x33333333
        n = (n ^ (n >> 2)) & 0x0F0F0F0F
        n = (n ^ (n >> 4)) & 0x00FF00FF
        n = (n ^ (n >> 8)) & 0x0000FFFF
        return n
    c = int(code) & 0xFFFFFFFF
    return compact1(c), compact1(c >> 1)


def _palette_bloom_mask_py(c: int, bpp: int) -> int:
    ci = int(c) & 0xFF
    if bpp == 4:
        return 1 << (ci & 15)
    b0 = ci & 63
    delta = 1 + ((ci * 37 + (ci >> 6) * 17) % 63)
    b1 = (b0 + delta) & 63
    return (1 << b0) | (1 << b1)


def cluster_palette_masks(canvas: PixelBitCanvas, cluster_map: np.ndarray) -> list[int]:
    """Compute exact 64-bit palette occupancy masks (1-hot 4bpp / 2-hash Bloom 8bpp) per Cluster64 ID."""
    masks = [0] * 64
    cl = np.asarray(cluster_map, dtype=np.uint8).reshape(canvas.height, canvas.width)
    idx = canvas.indices
    for cid in np.unique(cl).tolist():
        c_i = int(cid)
        if c_i >= 64:
            continue
        pals = np.unique(idx[cl == c_i]).tolist()
        m = 0
        for p in pals:
            m |= _palette_bloom_mask_py(int(p), canvas.bpp)
        masks[c_i] = m
    return masks


_ATAN_Q10_LUT: tuple[int, ...] = (
    0, 5, 10, 15, 20, 25, 30, 36, 41, 46, 51, 55, 60, 65, 70, 75,
    80, 85, 89, 94, 99, 103, 108, 112, 117, 121, 126, 130, 134, 139, 143, 147,
    151, 155, 159, 163, 167, 171, 175, 178, 182, 186, 189, 193, 196, 200, 203, 206,
    210, 213, 216, 219, 222, 225, 228, 231, 234, 237, 240, 243, 245, 248, 251, 253, 256,
)
_SIN_Q14_LUT: tuple[int, ...] = (
    0, 402, 804, 1205, 1606, 2006, 2404, 2801, 3196, 3590, 3981, 4370, 4756, 5139, 5520, 5897,
    6270, 6639, 7005, 7366, 7723, 8076, 8423, 8765, 9102, 9434, 9760, 10080, 10394, 10702, 11003, 11297,
    11585, 11866, 12140, 12406, 12665, 12916, 13160, 13395, 13623, 13842, 14053, 14256, 14449, 14635, 14811, 14978,
    15137, 15286, 15426, 15557, 15679, 15791, 15893, 15986, 16069, 16143, 16207, 16261, 16305, 16340, 16364, 16379, 16384,
)


def atan2_q10_axis_delta(ax0: int, ay0: int, ax1: int, ay1: int) -> int:
    """Zero-float signed SO(2) principal-axis angular delta in [-512..+512] (1024 = pi rad).
    Bit-exact counterpart to C++20 `vgm_rt::atan2_q10_axis_delta`.
    """
    a0x, a0y, a1x, a1y = int(ax0), int(ay0), int(ax1), int(ay1)
    if a0x == a1x and a0y == a1y:
        return 0
    if (a0x * a0x + a0y * a0y) == 0 or (a1x * a1x + a1y * a1y) == 0:
        return 0
    dot = a0x * a1x + a0y * a1y
    if dot < 0:
        a1x = -a1x
        a1y = -a1y
        dot = -dot
    cross = a0x * a1y - a0y * a1x
    if cross == 0:
        return 0

    def _atan_unit(num: int, den: int) -> int:
        if den <= 0 or num <= 0:
            return 0
        t = (num * 16384) // den
        idx = t >> 8
        if idx >= 64:
            return 256
        frac = t & 255
        v0 = _ATAN_Q10_LUT[idx]
        v1 = _ATAN_Q10_LUT[idx + 1]
        return v0 + (((v1 - v0) * frac + 128) >> 8)

    ac = -cross if cross < 0 else cross
    ang = _atan_unit(ac, dot) if ac <= dot else (512 - _atan_unit(dot, ac))
    return -ang if cross < 0 else ang


def cos_sin_q14(theta_q10: int) -> tuple[int, int]:
    """Zero-float fixed-point Q14 (cos, sin) lookup in [-16384..+16384] for `theta_q10 in [-512..+512]`.
    Bit-exact counterpart to C++20 `vgm_rt::cos_sin_q14`.
    """
    def _sin_pos(q: int) -> int:
        if q <= 0:
            return 0
        if q >= 512:
            return 16384
        idx = q >> 3
        frac = q & 7
        v0 = _SIN_Q14_LUT[idx]
        v1 = _SIN_Q14_LUT[idx + 1]
        return v0 + (((v1 - v0) * frac + 4) >> 3)

    t = max(-512, min(512, int(theta_q10)))
    a = -t if t < 0 else t
    s = _sin_pos(a)
    c = _sin_pos(512 - a)
    return c, (-s if t < 0 else s)


def match_coherent_clusters(
    prev_clusters: Sequence[dict[str, Any]],
    next_clusters: Sequence[dict[str, Any]],
    prev_pal_masks: Sequence[int] | None = None,
    next_pal_masks: Sequence[int] | None = None,
    *,
    max_match_cost: int = 65536,
) -> dict[str, Any]:
    """Zero-float quotient-matched Cluster64 bipartite correspondence matching C++20 `vgm_rt::match_coherent_clusters`.

    Combines exact integer centroid distance, normalized mass ratio, sign-invariant principal axis
    alignment, and 64-bit palette_mask Jaccard overlap (`popcount64`). Unmatched source clusters
    enter `death_mask` (`c8 -> i8` dispersion); unmatched destination clusters enter `birth_mask`
    (`i8 -> c8` condensation).
    """
    src_ids: list[int] = []
    dst_ids: list[int] = []
    for i in range(min(64, len(prev_clusters))):
        a = prev_clusters[i]
        fl = int(a.get("flags", 0))
        if (fl & CLUSTER_FLAG_ACTIVE) != 0 and (fl & CLUSTER_FLAG_IMMUNE_FLASH) == 0 and int(a.get("pixel_count", 0)) > 0:
            src_ids.append(i)
    for i in range(min(64, len(next_clusters))):
        b = next_clusters[i]
        fl = int(b.get("flags", 0))
        if (fl & CLUSTER_FLAG_ACTIVE) != 0 and (fl & CLUSTER_FLAG_IMMUNE_FLASH) == 0 and int(b.get("pixel_count", 0)) > 0:
            dst_ids.append(i)

    cands: list[tuple[int, int, int]] = []
    for a_id in src_ids:
        a = prev_clusters[a_id]
        pma = int(prev_pal_masks[a_id]) if prev_pal_masks is not None and a_id < len(prev_pal_masks) else 0
        ax_a, ay_a = int(a.get("axis_x", 127)), int(a.get("axis_y", 0))
        cx_a, cy_a, cz_a = int(a.get("centroid_qx", 0)), int(a.get("centroid_qy", 0)), int(a.get("centroid_qz", 0))
        na = int(a.get("pixel_count", 0))
        for b_id in dst_ids:
            b = next_clusters[b_id]
            pmb = int(next_pal_masks[b_id]) if next_pal_masks is not None and b_id < len(next_pal_masks) else 0
            ax_b, ay_b = int(b.get("axis_x", 127)), int(b.get("axis_y", 0))
            cx_b, cy_b, cz_b = int(b.get("centroid_qx", 0)), int(b.get("centroid_qy", 0)), int(b.get("centroid_qz", 0))
            nb = int(b.get("pixel_count", 0))

            dcx = cx_b - cx_a
            dcy = cy_b - cy_a
            dcz_s = (cz_b - cz_a) >> 4
            dist2 = dcx * dcx + dcy * dcy + dcz_s * dcz_s

            max_n = max(1, max(na, nb))
            mass_diff = _trunc_div_i64(abs(na - nb) * 256, max_n)

            dot_abs = abs(ax_a * ax_b + ay_a * ay_b)
            axis_pen = _trunc_div_i64((16129 - min(16129, dot_abs)) * 256, 16129)

            inter = (pma & pmb).bit_count()
            uni = max(1, (pma | pmb).bit_count())
            pal_pen = _trunc_div_i64((uni - inter) * 256, uni)

            cost = 4 * dist2 + 3 * mass_diff + 2 * axis_pen + 4 * pal_pen
            if cost <= int(max_match_cost):
                cands.append((cost, a_id, b_id))

    cands.sort()
    used_src = 0
    used_dst = 0
    matches: list[dict[str, int]] = []
    for _cost, a_id, b_id in cands:
        if ((used_src >> a_id) & 1) != 0 or ((used_dst >> b_id) & 1) != 0:
            continue
        used_src |= 1 << a_id
        used_dst |= 1 << b_id
        a = prev_clusters[a_id]
        b = next_clusters[b_id]
        d_th = atan2_q10_axis_delta(
            int(a.get("axis_x", 127)),
            int(a.get("axis_y", 0)),
            int(b.get("axis_x", 127)),
            int(b.get("axis_y", 0)),
        )
        matches.append(
            {
                "src_cid": a_id,
                "dst_cid": b_id,
                "flags": 1 | (2 if d_th != 0 else 0),
                "dcx_q": max(-32767, min(32767, int(b.get("centroid_qx", 0)) - int(a.get("centroid_qx", 0)))),
                "dcy_q": max(-32767, min(32767, int(b.get("centroid_qy", 0)) - int(a.get("centroid_qy", 0)))),
                "dc_qz": max(-32767, min(32767, int(b.get("centroid_qz", 0)) - int(a.get("centroid_qz", 0)))),
                "d_axis_x": max(-32767, min(32767, int(b.get("axis_x", 127)) - int(a.get("axis_x", 127)))),
                "d_axis_y": max(-32767, min(32767, int(b.get("axis_y", 0)) - int(a.get("axis_y", 0)))),
                "d_theta_q10": int(d_th),
            }
        )

    matches.sort(key=lambda m: m["src_cid"])
    death_mask = 0
    birth_mask = 0
    for a_id in src_ids:
        if ((used_src >> a_id) & 1) == 0:
            death_mask |= 1 << a_id
    for b_id in dst_ids:
        if ((used_dst >> b_id) & 1) == 0:
            birth_mask |= 1 << b_id

    return {
        "matches": matches,
        "birth_mask": birth_mask,
        "death_mask": death_mask,
    }


def diff_vgmc_keyframes(
    prev_canvas: PixelBitCanvas,
    next_canvas: PixelBitCanvas,
    prev_clusters: Sequence[dict[str, Any]] | None = None,
    next_clusters: Sequence[dict[str, Any]] | None = None,
    *,
    prev_pal_masks: Sequence[int] | None = None,
    next_pal_masks: Sequence[int] | None = None,
    exact_depth_f32: bool = True,
) -> bytes:
    """Encode a compact `VGMD` v1 dirty-tile (16x16 Morton sub-tile) temporal delta packet.

    Bit-exact counterpart to C++20 `vgm_rt::diff_vgmc_keyframes`: guarantees 0-Hamming-bit
    lossless keyframe lock (`apply_vgmc_delta(K0, delta).state_hash() == K1.state_hash()`)
    while transmitting only mutated 16x16 Morton sub-tiles and the Cluster64 correspondence table.
    """
    if (
        prev_canvas.width != next_canvas.width
        or prev_canvas.height != next_canvas.height
        or prev_canvas.bpp != next_canvas.bpp
    ):
        raise ValueError("diff_vgmc_keyframes requires identical dimensions and bpp")

    w, h, bpp = next_canvas.width, next_canvas.height, next_canvas.bpp
    has_d = (prev_canvas.depth is not None) and (next_canvas.depth is not None)
    sub_x = (w + 15) // 16
    sub_y = (h + 15) // 16

    prev_pyr = build_morton_pyramid(prev_canvas)
    next_pyr = build_morton_pyramid(next_canvas)
    p_n16, n_n16 = prev_pyr["nodes16"], next_pyr["nodes16"]

    dirty: list[tuple[int, int, int]] = []
    for by in range(sub_y):
        y0, y1 = by * 16, min(h, (by + 1) * 16)
        for bx in range(sub_x):
            x0, x1 = bx * 16, min(w, (bx + 1) * 16)
            mc = morton2d(bx, by)
            pn, nn = p_n16[mc], n_n16[mc]
            changed = (
                pn["palette_mask"] != nn["palette_mask"]
                or pn["active_count"] != nn["active_count"]
                or pn["dominant_pal"] != nn["dominant_pal"]
                or pn["q_z_min"] != nn["q_z_min"]
                or pn["q_z_max"] != nn["q_z_max"]
                or pn["flags"] != nn["flags"]
            )
            if not changed:
                if not np.array_equal(prev_canvas.indices[y0:y1, x0:x1], next_canvas.indices[y0:y1, x0:x1]):
                    changed = True
                elif has_d and prev_canvas.depth is not None and next_canvas.depth is not None:
                    a_u32 = np.ascontiguousarray(prev_canvas.depth[y0:y1, x0:x1], dtype=np.float32).view(np.uint32)
                    b_u32 = np.ascontiguousarray(next_canvas.depth[y0:y1, x0:x1], dtype=np.float32).view(np.uint32)
                    if not np.array_equal(a_u32, b_u32):
                        changed = True
            if changed:
                dirty.append((mc, bx, by))

    dirty.sort(key=lambda item: item[0])

    if prev_clusters is not None and next_clusters is not None:
        corr = match_coherent_clusters(prev_clusters, next_clusters, prev_pal_masks, next_pal_masks)
    else:
        corr = {"matches": [], "birth_mask": 0, "death_mask": 0}

    flags = 0
    if has_d:
        flags = VGMD_FLAG_HAS_DEPTH_F32 if exact_depth_f32 else VGMD_FLAG_HAS_DEPTH_Q16

    out = bytearray()
    out.extend(
        struct.pack(
            _VGMD_HDR_FMT,
            b"VGMD",
            1,
            w,
            h,
            bpp,
            flags,
            len(corr["matches"]),
            len(dirty),
            int(corr["birth_mask"]) & 0xFFFFFFFFFFFFFFFF,
            int(corr["death_mask"]) & 0xFFFFFFFFFFFFFFFF,
            int(next_canvas.state_hash()) & 0xFFFFFFFFFFFFFFFF,
            int(next_canvas.seed) & 0xFFFFFFFFFFFFFFFF,
            b"\x00" * 8,
        )
    )

    for mc, bx, by in dirty:
        x0, y0 = bx * 16, by * 16
        x1, y1 = min(w, x0 + 16), min(h, y0 + 16)
        sub_idx = np.ascontiguousarray(next_canvas.indices[y0:y1, x0:x1], dtype=np.uint8)
        out.extend(struct.pack("<I", mc))
        out.extend(_pack_bits(sub_idx, bpp))
        if has_d and next_canvas.depth is not None:
            sub_d = np.ascontiguousarray(next_canvas.depth[y0:y1, x0:x1], dtype=np.float32)
            if exact_depth_f32:
                out.extend(sub_d.tobytes())
            else:
                out.extend(_quantize_depth_i16_arr(sub_d, 100.0).tobytes())

    for m in corr["matches"]:
        out.extend(
            struct.pack(
                _VGMD_MOTION_FMT,
                int(m["src_cid"]) & 0xFF,
                int(m["dst_cid"]) & 0xFF,
                int(m["flags"]) & 0xFFFF,
                int(m["dcx_q"]),
                int(m["dcy_q"]),
                int(m["dc_qz"]),
                int(m["d_axis_x"]),
                int(m["d_axis_y"]),
                int(m.get("d_theta_q10", 0)),
            )
        )
    return bytes(out)


def apply_vgmc_delta(
    base_canvas: PixelBitCanvas,
    delta_bytes: bytes | bytearray | memoryview,
    *,
    in_place: bool = False,
) -> dict[str, Any]:
    """Apply a `VGMD` v1 dirty-tile delta packet onto `base_canvas` (bit-exact with C++20 `vgm_rt::apply_vgmc_delta`)."""
    raw = bytes(delta_bytes)
    if len(raw) < _VGMD_HDR_SIZE:
        raise ValueError("Truncated VGMD header")
    (
        magic, version, w, h, bpp, flags, matched_cnt, dirty_cnt,
        birth_mask, death_mask, target_hash, seed, _pad,
    ) = struct.unpack_from(_VGMD_HDR_FMT, raw, 0)
    if magic != b"VGMD" or version != 1:
        raise ValueError(f"Unsupported VGMD header: magic={magic!r}, version={version}")
    if w != base_canvas.width or h != base_canvas.height or bpp != base_canvas.bpp:
        raise ValueError(f"Canvas mismatch: base=({base_canvas.width},{base_canvas.height},{base_canvas.bpp}) vs delta=({w},{h},{bpp})")

    canvas = base_canvas if in_place else base_canvas.copy()
    has_q16 = (flags & VGMD_FLAG_HAS_DEPTH_Q16) != 0
    has_f32 = (flags & VGMD_FLAG_HAS_DEPTH_F32) != 0
    off = _VGMD_HDR_SIZE
    dirty_mortons: list[int] = []

    for _ in range(dirty_cnt):
        if off + 4 > len(raw):
            raise ValueError("Truncated VGMD dirty tile morton code")
        (mcode,) = struct.unpack_from("<I", raw, off)
        off += 4
        dirty_mortons.append(int(mcode))
        bx, by = morton2d_decode(mcode)
        x0, y0 = bx * 16, by * 16
        bw, bh = min(16, w - x0), min(16, h - y0)
        n_sub = bw * bh
        pbytes = ((n_sub + 1) >> 1) if bpp == 4 else n_sub
        dbytes = (n_sub * 4) if has_f32 else ((n_sub * 2) if has_q16 else 0)
        if off + pbytes + dbytes > len(raw):
            raise ValueError("Truncated VGMD tile payload")
        sub_idx = _unpack_bits(raw[off : off + pbytes], bw, bh, bpp)
        off += pbytes
        canvas.indices[y0 : y0 + bh, x0 : x0 + bw] = sub_idx
        if canvas.depth is not None and dbytes > 0:
            if has_f32:
                sub_d = np.frombuffer(raw[off : off + dbytes], dtype="<f4").reshape(bh, bw)
                canvas.depth[y0 : y0 + bh, x0 : x0 + bw] = sub_d
            elif has_q16:
                sub_q = np.frombuffer(raw[off : off + dbytes], dtype="<i2").reshape(bh, bw)
                canvas.depth[y0 : y0 + bh, x0 : x0 + bw] = sub_q.astype(np.float32) * np.float32(0.01)
        off += dbytes

    motions: list[dict[str, int]] = []
    for _ in range(matched_cnt):
        if off + _VGMD_MOTION_SIZE > len(raw):
            raise ValueError("Truncated VGMD cluster motion table")
        src_cid, dst_cid, mflags, dcx, dcy, dcz, dax, day, dth = struct.unpack_from(_VGMD_MOTION_FMT, raw, off)
        off += _VGMD_MOTION_SIZE
        motions.append(
            {
                "src_cid": int(src_cid),
                "dst_cid": int(dst_cid),
                "flags": int(mflags),
                "dcx_q": int(dcx),
                "dcy_q": int(dcy),
                "dc_qz": int(dcz),
                "d_axis_x": int(dax),
                "d_axis_y": int(day),
                "d_theta_q10": int(dth),
            }
        )

    actual_hash = canvas.state_hash()
    return {
        "canvas": canvas,
        "header": {
            "width": int(w),
            "height": int(h),
            "bpp": int(bpp),
            "flags": int(flags),
            "dirty_tile_count": int(dirty_cnt),
            "matched_cluster_count": int(matched_cnt),
            "birth_mask": int(birth_mask),
            "death_mask": int(death_mask),
            "target_state_hash": int(target_hash),
            "seed": int(seed),
        },
        "motions": motions,
        "dirty_morton_codes": dirty_mortons,
        "hash_ok": actual_hash == int(target_hash),
        "actual_state_hash": actual_hash,
    }


def step_predictive_matrix_morph(
    prev_canvas: PixelBitCanvas,
    next_canvas: PixelBitCanvas,
    prev_cluster_map: np.ndarray | None,
    next_cluster_map: np.ndarray | None,
    corr: dict[str, Any],
    u_q8: int,
    *,
    ripple_amp_px: int = 1,
    gap_fill_passes: int = 2,
    seed: int | None = None,
) -> dict[str, Any]:
    """Zero-float 120 Hz predictive lattice advection, directional velocity ripple, c8<->i8 birth/death
    condensation, and zero-blur interior disocclusion gap-fill.

    Bit-exact Python counterpart to C++20 `vgm_rt::step_predictive_matrix_morph`:
      - `u_q8 == 0`: exact `prev_canvas` (`0` bit error).
      - `u_q8 >= 256`: exact `next_canvas` (`0` bit error).
      - `1 <= u_q8 <= 255`: strictly on-palette discrete indices (`0` off-palette colors ever!).
    """
    w, h, bpp = prev_canvas.width, prev_canvas.height, prev_canvas.bpp
    u_i = max(0, min(256, int(u_q8)))
    use_seed = int(prev_canvas.seed if seed is None else seed) & 0xFFFFFFFFFFFFFFFF

    if u_i == 0:
        out_c = prev_canvas.copy()
        return {"canvas": out_c, "u_q8": 0, "healed_pixels": 0, "state_hash": out_c.state_hash()}
    if u_i >= 256:
        out_c = next_canvas.copy()
        return {"canvas": out_c, "u_q8": 256, "healed_pixels": 0, "state_hash": out_c.state_hash()}

    cl0 = (
        np.asarray(prev_cluster_map, dtype=np.uint8).reshape(h, w)
        if prev_cluster_map is not None
        else (prev_canvas.indices != 0).astype(np.uint8)
    )
    cl1 = (
        np.asarray(next_cluster_map, dtype=np.uint8).reshape(h, w)
        if next_cluster_map is not None
        else (next_canvas.indices != 0).astype(np.uint8)
    )
    has_d = (prev_canvas.depth is not None) and (next_canvas.depth is not None)
    d_scale = float(prev_canvas.depth_scale_q) if float(getattr(prev_canvas, "depth_scale_q", 100.0)) > 0.0 else 100.0
    inv_d_scale = np.float32(1.0 / d_scale)
    qz0_arr = _quantize_depth_i16_arr(prev_canvas.depth, d_scale).astype(np.int32) if has_d and prev_canvas.depth is not None else None
    qz1_arr = _quantize_depth_i16_arr(next_canvas.depth, d_scale).astype(np.int32) if has_d and next_canvas.depth is not None else None

    u = int(u_i)
    w_inv = 256 - u
    env_u = u if u <= 128 else (256 - u)
    rip_amp = max(0, int(ripple_amp_px))
    wave_lut = (0, 49, 90, 117, 127, 117, 90, 49, 0, -49, -90, -117, -127, -117, -90, -49)

    matches = corr.get("matches", [])
    birth_mask = int(corr.get("birth_mask", 0))
    death_mask = int(corr.get("death_mask", 0))
    src_map: dict[int, dict[str, int]] = {int(m["src_cid"]): m for m in matches}
    dst_map: dict[int, dict[str, int]] = {int(m["dst_cid"]): m for m in matches}

    # Optional anisotropy-gated exact integer SO(2) principal-axis rotor (D9, 0 extra VGMD bytes!)
    p0_idx = prev_canvas.indices
    p1_idx = next_canvas.indices
    rotor_src: dict[int, tuple[int, int, int, int]] = {}  # src_cid -> (cx0, cy0, cf, sf)
    rotor_dst: dict[int, tuple[int, int, int, int]] = {}  # dst_cid -> (cx1, cy1, cb, sb)
    if any(int(m.get("d_theta_q10", 0)) != 0 for m in matches):
        def _cluster_moments(cmap: np.ndarray, idx_img: np.ndarray, cid_v: int) -> tuple[bool, int, int]:
            ys_m, xs_m = np.nonzero((cmap == cid_v) & (idx_img > 0))
            cnt = int(len(xs_m))
            if cnt < 4:
                return False, 0, 0
            xs_i = xs_m.astype(np.int64)
            ys_i = ys_m.astype(np.int64)
            sx = int(np.sum(xs_i))
            sy = int(np.sum(ys_i))
            sxx = int(np.sum(xs_i * xs_i))
            syy = int(np.sum(ys_i * ys_i))
            sxy = int(np.sum(xs_i * ys_i))
            vxx = cnt * sxx - sx * sx
            vyy = cnt * syy - sy * sy
            vxy = cnt * sxy - sx * sy
            tr = vxx + vyy
            if tr <= 0:
                return False, 0, 0
            diff = vxx - vyy
            aniso2 = diff * diff + 4 * vxy * vxy
            if 4 * aniso2 < tr * tr:
                return False, 0, 0
            return True, sx // cnt, sy // cnt

        for m in matches:
            dth = int(m.get("d_theta_q10", 0))
            if dth == 0:
                continue
            scid = int(m["src_cid"])
            dcid = int(m["dst_cid"])
            ok0, cx0, cy0 = _cluster_moments(cl0, p0_idx, scid)
            ok1, cx1, cy1 = _cluster_moments(cl1, p1_idx, dcid)
            if ok0 and ok1:
                th_f = _trunc_div_i64(u * dth, 256)
                th_b = _trunc_div_i64(-w_inv * dth, 256)
                cf, sf = cos_sin_q14(th_f)
                cb, sb = cos_sin_q14(th_b)
                rotor_src[scid] = (cx0, cy0, cf, sf)
                rotor_dst[dcid] = (cx1, cy1, cb, sb)

    cur_idx = np.zeros((h, w), dtype=np.uint8)
    written = np.zeros((h, w), dtype=np.uint8)
    best_z = np.full((h, w), 1000000000, dtype=np.int32)

    # Preserve static background pixels where neither keyframe has an active foreground cluster
    static_bg = (cl0 == 0) & (cl1 == 0)
    if np.any(static_bg):
        src_bg = prev_canvas.indices if u < 128 else next_canvas.indices
        cur_idx[static_bg] = src_bg[static_bg]
        if has_d and qz0_arr is not None and qz1_arr is not None:
            best_z[static_bg] = qz0_arr[static_bg] if u < 128 else qz1_arr[static_bg]

    def _bounded_lane16(lane16: int, min_v: int, max_v: int) -> int:
        span = max_v - min_v + 1
        return min_v + (((lane16 & 0xFFFF) * span) >> 16)

    def _try_splat(tx: int, ty: int, col: int, z_est: int, is_k1: bool) -> None:
        if col == 0 or tx < 0 or ty < 0 or tx >= w or ty >= h:
            return
        if written[ty, tx] == 0 or z_est < int(best_z[ty, tx]):
            cur_idx[ty, tx] = col
            best_z[ty, tx] = z_est
            written[ty, tx] = 1
        elif is_k1 and z_est == int(best_z[ty, tx]):
            hm = _StateHasher64.mix64(use_seed ^ morton2d(tx, ty))
            if (hm & 0xFF) < u:
                cur_idx[ty, tx] = col

    # 1) Forward advection of matched K0 clusters + dying K0 clusters (c8 -> i8 dispersion for u in [1..127])
    ys0, xs0 = np.nonzero((cl0 > 0) & (p0_idx > 0))
    for y, x in zip(ys0.tolist(), xs0.tolist()):
        cid = int(cl0[y, x])
        col = int(p0_idx[y, x])
        qz0 = int(qz0_arr[y, x]) if qz0_arr is not None else 1000
        m = src_map.get(cid)
        if m is not None:
            dcx, dcy, dcz = int(m["dcx_q"]), int(m["dcy_q"]), int(m["dc_qz"])
            fdx = (u * dcx) >> 8
            fdy = (u * dcy) >> 8
            base_tx = x + fdx
            base_ty = y + fdy
            rot = rotor_src.get(cid)
            if rot is not None:
                cx0, cy0, cf, sf = rot
                rx = x - cx0
                ry = y - cy0
                base_tx = cx0 + fdx + ((rx * cf - ry * sf + 8192) >> 14)
                base_ty = cy0 + fdy + ((rx * sf + ry * cf + 8192) >> 14)
            if rip_amp > 0 and (abs(dcx) + abs(dcy)) > 0:
                ortho = base_tx * dcy - base_ty * dcx
                ph = ((ortho >> 3) + (u >> 3)) & 15
                rw = _trunc_div_i64(rip_amp * wave_lut[ph] * env_u, 127 * 128)
                if abs(dcx) >= abs(dcy):
                    base_ty += rw
                else:
                    base_tx += rw
            _try_splat(base_tx, base_ty, col, qz0 + ((u * dcz) >> 8), False)
        elif ((death_mask >> cid) & 1) != 0 and u < 128:
            tau_d = u * 2
            hv = int(canvas_cell_hash(use_seed, x, y, 7900 + cid))
            if (hv & 0xFF) >= tau_d:
                vx = _bounded_lane16(hv >> 8, -8, 8)
                vy = _bounded_lane16(hv >> 24, -8, 8)
                ox = (tau_d * vx * (tau_d >> 4)) >> 8
                oy = (tau_d * vy * (tau_d >> 4)) >> 8
                _try_splat(x + ox, y + oy, col, qz0 + 5, False)

    # 2) Backward advection of matched K1 clusters + born K1 clusters (i8 -> c8 condensation for u in [128..255])
    ys1, xs1 = np.nonzero((cl1 > 0) & (p1_idx > 0))
    for y, x in zip(ys1.tolist(), xs1.tolist()):
        cid = int(cl1[y, x])
        col = int(p1_idx[y, x])
        qz1 = int(qz1_arr[y, x]) if qz1_arr is not None else 1000
        m = dst_map.get(cid)
        if m is not None:
            dcx, dcy, dcz = int(m["dcx_q"]), int(m["dcy_q"]), int(m["dc_qz"])
            bdx = (-w_inv * dcx) >> 8
            bdy = (-w_inv * dcy) >> 8
            base_tx = x + bdx
            base_ty = y + bdy
            rot = rotor_dst.get(cid)
            if rot is not None:
                cx1, cy1, cb, sb = rot
                rx = x - cx1
                ry = y - cy1
                base_tx = cx1 + bdx + ((rx * cb - ry * sb + 8192) >> 14)
                base_ty = cy1 + bdy + ((rx * sb + ry * cb + 8192) >> 14)
            if rip_amp > 0 and (abs(dcx) + abs(dcy)) > 0:
                ortho = base_tx * dcy - base_ty * dcx
                ph = ((ortho >> 3) + (u >> 3)) & 15
                rw = _trunc_div_i64(rip_amp * wave_lut[ph] * env_u, 127 * 128)
                if abs(dcx) >= abs(dcy):
                    base_ty += rw
                else:
                    base_tx += rw
            _try_splat(base_tx, base_ty, col, qz1 + ((-w_inv * dcz) >> 8), True)
        elif ((birth_mask >> cid) & 1) != 0 and u >= 128:
            tau_b = (256 - u) * 2
            hv = int(canvas_cell_hash(use_seed, x, y, 7950 + cid))
            if (hv & 0xFF) < (256 - tau_b):
                vx = _bounded_lane16(hv >> 8, -8, 8)
                vy = _bounded_lane16(hv >> 24, -8, 8)
                ox = (tau_b * vx * (tau_b >> 4)) >> 8
                oy = (tau_b * vy * (tau_b >> 4)) >> 8
                _try_splat(x + ox, y + oy, col, qz1 + 5, True)

    # 3) Zero-blur interior disocclusion gap-fill (double-buffered, strictly on-palette!)
    healed = 0
    pyr_src = build_morton_pyramid(next_canvas if u >= 128 else prev_canvas)["nodes16"]
    union_fg = (cl0 > 0) | (cl1 > 0)

    for _pass in range(max(0, int(gap_fill_passes))):
        # Fast vectorized candidate filter for unwritten pixels adjacent to written pixels
        wp = np.pad(written, 1, mode="constant", constant_values=0)
        w_l = wp[1:-1, :-2] != 0
        w_r = wp[1:-1, 2:] != 0
        w_u = wp[:-2, 1:-1] != 0
        w_d = wp[2:, 1:-1] != 0
        bridged = (w_l & w_r) | (w_u & w_d)
        nb_w_nz = (
            ((wp[:-2, :-2] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[:-2, :-2] != 0)).astype(np.int32)
            + ((wp[:-2, 1:-1] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[:-2, 1:-1] != 0)).astype(np.int32)
            + ((wp[:-2, 2:] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[:-2, 2:] != 0)).astype(np.int32)
            + ((wp[1:-1, :-2] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[1:-1, :-2] != 0)).astype(np.int32)
            + ((wp[1:-1, 2:] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[1:-1, 2:] != 0)).astype(np.int32)
            + ((wp[2:, :-2] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[2:, :-2] != 0)).astype(np.int32)
            + ((wp[2:, 1:-1] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[2:, 1:-1] != 0)).astype(np.int32)
            + ((wp[2:, 2:] != 0) & (np.pad(cur_idx, 1, mode="constant", constant_values=0)[2:, 2:] != 0)).astype(np.int32)
        )
        crack_mask = (written == 0) & (bridged | (nb_w_nz >= 5) | (union_fg & (nb_w_nz >= 3)))
        cys, cxs = np.nonzero(crack_mask)
        if len(cys) == 0:
            break

        next_idx = cur_idx.copy()
        next_written = written.copy()
        next_z = best_z.copy()
        for y, x in zip(cys.tolist(), cxs.tolist()):
            nb_cols: list[int] = []
            nb_z_sum = 0
            for dy in (-1, 0, 1):
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx = x + dx
                    if nx < 0 or nx >= w:
                        continue
                    if written[ny, nx] != 0 and cur_idx[ny, nx] != 0:
                        nb_cols.append(int(cur_idx[ny, nx]))
                        nb_z_sum += int(best_z[ny, nx])
            if nb_cols:
                counts: dict[int, int] = {}
                for c_v in nb_cols:
                    counts[c_v] = counts.get(c_v, 0) + 1
                max_f = max(counts.values())
                ties = sorted(c_v for c_v, f_v in counts.items() if f_v == max_f)
                ht = _StateHasher64.mix64(use_seed ^ morton2d(x, y) ^ u_i)
                fill_c = ties[ht % len(ties)]
            else:
                fill_c = int(pyr_src[morton2d(x >> 4, y >> 4)]["dominant_pal"])

            if fill_c != 0:
                next_idx[y, x] = fill_c
                next_written[y, x] = 1
                next_z[y, x] = _trunc_div_i64(nb_z_sum, len(nb_cols)) if nb_cols else 1000
                healed += 1
        cur_idx, written, best_z = next_idx, next_written, next_z

    out_depth = None
    if prev_canvas.depth is not None:
        out_depth = np.where(best_z < 999999999, best_z.astype(np.float32) * inv_d_scale, np.float32(0.0)).astype(np.float32)

    out_canvas = PixelBitCanvas(
        width=w,
        height=h,
        bpp=bpp,
        origin_x=prev_canvas.origin_x,
        origin_y=prev_canvas.origin_y,
        pixel_size_m=prev_canvas.pixel_size_m,
        seed=prev_canvas.seed,
        indices=cur_idx,
        palette=prev_canvas.palette.copy(),
        depth=out_depth,
        depth_scale_q=d_scale,
    )
    return {
        "canvas": out_canvas,
        "u_q8": u_i,
        "healed_pixels": healed,
        "state_hash": out_canvas.state_hash(),
    }


def compile_animated_diorama_set(
    layers: Sequence[dict[str, Any]],
    out_dir: str | Path,
    *,
    cam_pos: Sequence[float] = (0.0, -12.0, 2.5),
    target: Sequence[float] = (0.0, 0.0, 2.5),
    fov_h_deg: float = 52.0,
    dyadic_depth: int = 9,
    compile_vgm: bool = True,
) -> dict[str, Any]:
    """Multi-Plane 3D Animated Diorama Set Synthesizer.

    Composes `L` burst layers at distinct depth strata `[d_0 .. d_L]` into one persistent VGM3 / `.vgmc` set:
      - Static layers (`static=True`, e.g., background architecture & foreground props) compile ONCE
        into coalesced anisotropic `.vgm_macro` geometry (`0 B/frame` geometry churn, `0` off-palette Root LOD).
      - Animated layers (`static=False`, e.g., midground matrix actors) burst compact `VGMD` dirty-tile
        delta packets + `4 KB` `VgmCoherentCluster64` UBO slabs and synthesize `120 Hz` predictive morphs,
        supporting live `homotopy_fission_and_sediment` onto a floor plane.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    static_compiled: list[dict[str, Any]] = []
    animated_compiled: list[dict[str, Any]] = []
    total_vgmd_bytes = 0
    total_raw_kf_bytes = 0

    for li, layer in enumerate(layers):
        name = str(layer.get("name", f"layer_{li}"))
        is_static = bool(layer.get("static", True))
        if is_static:
            canvas: PixelBitCanvas = layer["canvas"]
            d_map = (
                np.asarray(layer["depth_map"], dtype=np.float32)
                if "depth_map" in layer and layer["depth_map"] is not None
                else np.full((canvas.height, canvas.width), float(layer.get("depth_m", 14.0)), dtype=np.float32)
            )
            cl_ids = layer.get("cluster_ids")
            comp = compile_anisotropic_depth_canvas(
                canvas,
                d_map,
                out_p / f"{name}_static",
                cluster_ids=cl_ids,
                cam_pos=cam_pos,
                target=target,
                fov_h_deg=fov_h_deg,
                max_block_size=int(layer.get("max_block_size", 16)),
                require_single_pal=bool(layer.get("require_single_pal", True)),
                use_bayer_cancel=True,
                anisotropic_rect_merge=True,
                tuck_tjunction_deg=35.0,
                dyadic_depth=dyadic_depth,
                compile_vgm=compile_vgm,
            )
            # Filter out transparent / skip_idx == 0 background quads for floating foreground/midground props
            skip_idx = layer.get("skip_idx", None)
            mesh = comp["mesh"]
            if skip_idx is not None:
                # Filter triangles whose originating palette index equals skip_idx (by matching palette RGB)
                skip_rgb = canvas.palette[int(skip_idx), :3].astype(np.float32) / np.float32(255.0)
                t0_rgb = mesh["rgb"][mesh["tris"][:, 0]]
                keep_t = np.max(np.abs(t0_rgb - skip_rgb[None, :]), axis=-1) > np.float32(1e-3)
                vis_tris = mesh["tris"][keep_t]
            else:
                vis_tris = mesh["tris"]
            static_compiled.append(
                {
                    "name": name,
                    "depth_m": float(np.mean(d_map)),
                    "compile": comp,
                    "vgm_macro_path": comp["vgm_macro_path"],
                    "pos": mesh["pos"],
                    "tris": vis_tris,
                    "rgb": mesh["rgb"],
                    "vertex_reduction": comp["vertex_reduction"],
                }
            )
        else:
            keyframes: list[PixelBitCanvas] = list(layer["keyframes"])
            cl_maps: list[np.ndarray] = list(layer["cluster_maps"])
            d_maps: list[np.ndarray] = [
                np.asarray(dm, dtype=np.float32) for dm in layer["depth_maps"]
            ]
            cl_banks: list[list[dict[str, Any]]] = []
            pal_masks: list[list[int]] = []
            slabs_4kb: list[bytes] = []
            for k_i, (kf, cm, dm) in enumerate(zip(keyframes, cl_maps, d_maps)):
                ci = coalesce_coherent_clusters(kf, dm, explicit_cluster_map=cm, immune_clusters=(0,))
                cl_banks.append(ci["clusters"])
                pal_masks.append(cluster_palette_masks(kf, cm))
                slabs_4kb.append(pack_cluster_bank_4kb(ci["clusters"]))
                kf.save_vgmc(out_p / f"{name}_kf{k_i}.vgmc")

            deltas: list[bytes] = []
            corrs: list[dict[str, Any]] = []
            for k_i in range(len(keyframes) - 1):
                c_pair = match_coherent_clusters(
                    cl_banks[k_i], cl_banks[k_i + 1], pal_masks[k_i], pal_masks[k_i + 1]
                )
                db = diff_vgmc_keyframes(
                    keyframes[k_i],
                    keyframes[k_i + 1],
                    cl_banks[k_i],
                    cl_banks[k_i + 1],
                    prev_pal_masks=pal_masks[k_i],
                    next_pal_masks=pal_masks[k_i + 1],
                    exact_depth_f32=True,
                )
                (out_p / f"{name}_delta_{k_i}_{k_i + 1}.vgmd").write_bytes(db)
                deltas.append(db)
                corrs.append(c_pair)
                total_vgmd_bytes += len(db)
                total_raw_kf_bytes += keyframes[k_i + 1].packed_bytes_len

            (out_p / f"{name}_clusters_4kb.bin").write_bytes(slabs_4kb[0])
            animated_compiled.append(
                {
                    "name": name,
                    "keyframes": keyframes,
                    "cluster_maps": cl_maps,
                    "depth_maps": d_maps,
                    "cluster_banks": cl_banks,
                    "slabs_4kb": slabs_4kb,
                    "deltas": deltas,
                    "corrs": corrs,
                    "skip_idx": layer.get("skip_idx", 0),
                    "ripple_amp_px": int(layer.get("ripple_amp_px", 1)),
                }
            )

    return {
        "out_dir": out_p,
        "cam_pos": tuple(float(v) for v in cam_pos),
        "target": tuple(float(v) for v in target),
        "fov_h_deg": float(fov_h_deg),
        "static_layers": static_compiled,
        "animated_layers": animated_compiled,
        "total_vgmd_bytes": total_vgmd_bytes,
        "total_raw_kf_bytes": total_raw_kf_bytes,
    }


def render_diorama_frame(
    diorama: dict[str, Any],
    *,
    kf_idx: int = 0,
    u_q8: int = 128,
    cam_pos: Sequence[float] | None = None,
    target: Sequence[float] | None = None,
    width: int = 420,
    height: int = 320,
    fov_h_deg: float | None = None,
    bg_rgb: tuple[int, int, int] = (14, 15, 22),
) -> np.ndarray:
    """Render an assembled multi-plane 3D animated diorama set at sub-tick `(kf_idx, u_q8)`
    using exact 4-corner top-left projective Z-buffer rasterization (`0` Moire cracks!).
    """
    ref_cam = diorama["cam_pos"]
    ref_tgt = diorama["target"]
    ref_fov = float(diorama["fov_h_deg"])
    use_cam = ref_cam if cam_pos is None else cam_pos
    use_tgt = ref_tgt if target is None else target
    use_fov = ref_fov if fov_h_deg is None else float(fov_h_deg)

    all_pos: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    v_off = 0

    for st in diorama["static_layers"]:
        if len(st["tris"]) == 0:
            continue
        all_pos.append(st["pos"])
        all_tris.append(st["tris"] + np.uint32(v_off))
        all_rgb.append(st["rgb"])
        v_off += len(st["pos"])

    for an in diorama["animated_layers"]:
        kfs = an["keyframes"]
        if not kfs:
            continue
        ki = max(0, min(len(kfs) - 1, int(kf_idx)))
        if ki + 1 < len(kfs) and len(an["corrs"]) > ki:
            morph = step_predictive_matrix_morph(
                kfs[ki],
                kfs[ki + 1],
                an["cluster_maps"][ki],
                an["cluster_maps"][ki + 1],
                an["corrs"][ki],
                u_q8,
                ripple_amp_px=an["ripple_amp_px"],
                gap_fill_passes=2,
            )
            mc = morph["canvas"]
            dm = mc.depth if mc.depth is not None else an["depth_maps"][ki]
        else:
            mc = kfs[ki]
            dm = an["depth_maps"][ki]

        proj = project_canvas_to_3d(
            mc,
            dm,
            projection="pinhole_ray",
            cam_pos=ref_cam,
            target=ref_tgt,
            fov_h_deg=ref_fov,
            stride=1,
            skip_idx=an["skip_idx"],
        )
        mesh = build_blowup_mesh_arrays(proj, geometry_mode="blowup_quads", quad_fill=1.0)
        if len(mesh["tris"]) > 0:
            all_pos.append(mesh["pos"])
            all_tris.append(mesh["tris"] + np.uint32(v_off))
            all_rgb.append(mesh["rgb"])
            v_off += len(mesh["pos"])

    if not all_pos:
        out = np.empty((height, width, 3), dtype=np.uint8)
        out[:] = np.array(bg_rgb, dtype=np.uint8)
        return out

    return render_projective_quads_image(
        np.vstack(all_pos),
        np.vstack(all_tris),
        np.vstack(all_rgb),
        cam_pos=use_cam,
        target=use_tgt,
        width=width,
        height=height,
        fov_h_deg=use_fov,
        bg_rgb=bg_rgb,
    )


# ============================================================================
# Engine Roll-In v1.3.0 (R2, R3, R5, R6):
# Single-Pass BGR555 Fidelity Ladder, Width-Guarded HUD Labels,
# Native C++20 Structure-Adaptive 4-Tier Atomizer & Multi-Threaded Z-Buffer Renderer
# ============================================================================
def inscribed_orbit_zoom_3d(
    yaw_deg: float,
    pitch_deg: float,
    fov_h_deg: float,
    aspect: float,
    z_near_m: float,
    z_far_m: float,
    *,
    ref_cam_y: float = -12.0,
    safety: float = 1.03,
) -> float:
    """Exact 3D frustum-corner inscribed orbit zoom across real scene depth relief [z_near_m..z_far_m] (v1.4.0).

    Projects the 4 reference frustum corners at the far depth horizon `z_far_m` (which experiences maximum
    lateral parallax shift relative to the orbit pivot `|ref_cam_y|`) into the orbited camera `(yaw, pitch)`
    while ensuring the camera never advances past `z_near_m`. Guarantees 0.00% border voids and zero
    cardboard side-curtains without over-zooming into foreground geometry!
    """
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    if abs(yaw) < 1e-6 and abs(pitch) < 1e-6:
        return float(max(1.0, safety))

    tan_hx = math.tan(0.5 * math.radians(float(fov_h_deg)))
    tan_hy = tan_hx / max(1e-4, float(aspect))
    orbit_r = abs(float(ref_cam_y))

    cx = orbit_r * math.sin(yaw) * math.cos(pitch)
    cy = -orbit_r * math.cos(yaw) * math.cos(pitch)
    cz = orbit_r * math.sin(pitch)
    flen = math.sqrt(cx * cx + cy * cy + cz * cz)
    fwd = (-cx / flen, -cy / flen, -cz / flen)
    rlen = math.sqrt(fwd[1] * fwd[1] + fwd[0] * fwd[0])
    right = (fwd[1] / rlen, -fwd[0] / rlen, 0.0)
    up = (
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    )

    # Check coverage across ALL THREE depth strata (near foreground z_near_m, pivot orbit_r, and far z_far_m):
    # points with z_near < orbit_r sit in front of the orbit pivot and shift INWARD on the retreating side!
    z_near_clamped = min(orbit_r, max(1.0, float(z_near_m)))
    z_check = (z_near_clamped, orbit_r, max(orbit_r, float(z_far_m)))

    def covers_far(z_val: float) -> bool:
        r_cam = orbit_r / max(0.25, z_val)
        c_pos = (
            r_cam * math.sin(yaw) * math.cos(pitch),
            -r_cam * math.cos(yaw) * math.cos(pitch),
            r_cam * math.sin(pitch),
        )
        for zm in z_check:
            wy = float(ref_cam_y) + zm
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    wx = sx * zm * tan_hx
                    wz = sy * zm * tan_hy
                    vx, vy, vz = wx - c_pos[0], wy - c_pos[1], wz - c_pos[2]
                    d = vx * fwd[0] + vy * fwd[1] + vz * fwd[2]
                    if d <= 0.35:
                        return False
                    ndc_x = (vx * right[0] + vy * right[1] + vz * right[2]) / (d * tan_hx)
                    ndc_y = (vx * up[0] + vy * up[1] + vz * up[2]) / (d * tan_hy)
                    if (sx < 0.0 and ndc_x > -1.0) or (sx > 0.0 and ndc_x < 1.0):
                        return False
                    if (sy < 0.0 and ndc_y > -1.0) or (sy > 0.0 and ndc_y < 1.0):
                        return False
        return True

    # Upper bound so camera never crosses near foreground geometry (keep >= 1.5m clearance in front of z_near_m)
    min_r_cam = max(1.5, orbit_r - max(1.0, float(z_near_m)) + 1.5)
    max_safe_zoom = max(1.15, min(1.85, orbit_r / min_r_cam))

    lo, hi = 1.0, max_safe_zoom
    if covers_far(lo):
        return float(lo * safety)
    if not covers_far(hi):
        return float(hi)
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if covers_far(mid):
            hi = mid
        else:
            lo = mid
    return float(min(max_safe_zoom, hi * safety))


def classify_sky_apertures(
    image: str | Path | np.ndarray | Image.Image,
    *,
    upper_v_max: float = 0.42,
    blue_excess_min: float = 28.0,
    min_blue_u8: float = 148.0,
    max_local_grad: float = 38.0,
    overcast_luma_min: float = 230.0,
    overcast_sat_max: float = 0.14,
) -> np.ndarray:
    """Classify upper-frame sky apertures (including blue/cyan pockets peeking through canopy foliage, v1.4.0).

    Uses both sky chromaticity (B >= min_blue_u8, B - R >= blue_excess_min) AND low local gradient
    (`grad <= max_local_grad`) so smooth sky pockets peeking through dark overhanging boughs pin cleanly
    to `Z_far` while cool blue-shaded cliff rock faces (high texture gradient / lower brightness) stay on terrain!
    """
    rgb = _load_rgb_u8(image)
    h, w = rgb.shape[:2]
    v = (np.arange(h, dtype=np.float32) / float(max(1, h)))[:, None]
    rf = rgb[..., 0].astype(np.float32)
    gf = rgb[..., 1].astype(np.float32)
    bf = rgb[..., 2].astype(np.float32)
    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
    cmax = np.maximum(np.maximum(rf, gf), bf)
    cmin = np.minimum(np.minimum(rf, gf), bf)
    sat = (cmax - cmin) / np.maximum(1.0, cmax)

    # Fast local gradient magnitude to reject textured blue-shaded stone/cliff faces
    p = np.pad(luma, 1, mode="edge")
    gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    gmag = np.hypot(gx, gy)

    upper = v < float(upper_v_max)
    # Vivid blue/cyan sky pockets (even small gaps inside dark evergreen boughs!)
    blue_sky = (
        upper
        & (bf >= float(min_blue_u8))
        & (bf >= gf + 6.0)
        & ((bf - rf) >= float(blue_excess_min))
        & (gmag <= float(max_local_grad))
    )
    # Bright low-saturation overcast sky pockets
    overcast = (
        upper
        & (luma >= float(overcast_luma_min))
        & (sat <= float(overcast_sat_max))
        & (gmag <= float(max_local_grad))
    )
    return (blue_sky | overcast).astype(bool)


def clamp_particle_half_px(
    world_size_m: np.ndarray | float,
    z_m: np.ndarray | float,
    fx_px: float,
    *,
    min_px: float = 0.85,
    max_px: float = 2.4,
) -> np.ndarray:
    """Enforce perspective-compensated world particle half-extent capped to crisp HD-2D screen pixels (v1.4.0)."""
    ws = np.asarray(world_size_m, dtype=np.float32)
    zm = np.maximum(np.float32(0.5), np.asarray(z_m, dtype=np.float32))
    return np.clip(ws * (np.float32(fx_px) / zm), np.float32(min_px), np.float32(max_px)).astype(np.float32)


def evaluate_compilation_granularity_and_quality(
    ref_rgb: np.ndarray,
    rendered_0deg_rgb: np.ndarray,
    atoms: np.ndarray | None = None,
    *,
    oblique_frames: Sequence[np.ndarray] | None = None,
    orbit_pair: tuple[np.ndarray, np.ndarray] | None = None,
    bg_rgb: tuple[int, int, int] = (10, 7, 14),
    hud_bar_px: int = 34,
    check_bgr555_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deterministic, zero-NN Granularity & Visual Quality Auditor (Q1-Q5, v1.4.0).

    Evaluates:
      - Q1 (`salience_detail_retention`): 1-Jet Scharr + positive 2-Jet elliptic curvature contrast &
        color retention strictly inside top-decile salience cells (S >= p90).
      - Q2 (`tier_salience_monotonicity`, `hero_creases_px_per_atom`): per-tier mean salience S_bar
        monotonicity across Tiers 0..3+ and sub-pixel atom density on hero/high-curvature creases.
      - Q3 (`parallax_pinhole_leak_pct`): interior clear-color holes + 1-2 px sky-bleed pinhole spikes
        punching through dark foreground masonry/foliage under oblique orbit poses.
      - Q4 (`border_void_pct`, `grazing_curtain_pct`): outer-6% frustum border voids & grazing vertical
        depth-curtain strips across oblique/orbit frames.
      - Q5 (`haar_3level_fidelity`, `static_orbit_flicker_mad`): exact 3-level 2x2 integer Haar wavelet
        structural agreement at 0 deg + inter-frame luminance jitter along static architectural edges.
    """
    ref = _load_rgb_u8(ref_rgb)
    out = _load_rgb_u8(rendered_0deg_rgb)
    h, w = ref.shape[:2]
    if out.shape[:2] != (h, w):
        out = np.asarray(Image.fromarray(out).resize((w, h), Image.Resampling.BILINEAR), dtype=np.uint8)

    # Exclude optional bottom HUD bar from image fidelity comparisons
    h_eff = max(16, h - max(0, int(hud_bar_px)))
    ref_e = ref[:h_eff]
    out_e = out[:h_eff]

    # ---- Q1: Top-Decile Salience Micro-Detail Retention (1-Jet Scharr + 2-Jet Elliptic Curvature) ----
    ref_rgba = np.empty((h_eff, w, 4), dtype=np.uint8)
    ref_rgba[..., :3] = ref_e
    ref_rgba[..., 3] = 255
    ten_r = compute_integer_structure_tensor(ref_rgba)
    out_rgba = np.empty((h_eff, w, 4), dtype=np.uint8)
    out_rgba[..., :3] = out_e
    out_rgba[..., 3] = 255
    ten_o = compute_integer_structure_tensor(out_rgba)

    gx_r = ten_r["gx_luma"].astype(np.float32)
    gy_r = ten_r["gy_luma"].astype(np.float32)
    gmag_r = np.hypot(gx_r, gy_r)
    gx_o = ten_o["gx_luma"].astype(np.float32)
    gy_o = ten_o["gy_luma"].astype(np.float32)
    gmag_o = np.hypot(gx_o, gy_o)

    k_pos_r = np.maximum(0, ten_r["hessian_det"].astype(np.int64))
    tr_r = ten_r["gx_luma"].astype(np.int64) ** 2 + ten_r["gy_luma"].astype(np.int64) ** 2
    sal_r = (
        1.0
        + 8.0 * np.minimum(24.0, (k_pos_r >> 6).astype(np.float32))
        + 1.0 * np.minimum(10.0, (tr_r >> 14).astype(np.float32))
    )
    p90 = float(np.percentile(sal_r, 90.0))
    m90 = sal_r >= p90
    diff_rgb_90 = out_e[m90].astype(np.float32) - ref_e[m90].astype(np.float32)
    rmse_90 = float(np.sqrt(np.mean(diff_rgb_90 * diff_rgb_90))) if np.any(m90) else 0.0
    color_sim_90 = max(0.0, 1.0 - rmse_90 / 255.0)
    # Gradient magnitude preservation inside top-decile micro-detail cells (cosine / normalized agreement)
    gr90 = gmag_r[m90]
    go90 = gmag_o[m90]
    grad_sim_90 = float(
        np.clip(
            1.0 - np.mean(np.abs(go90 - gr90)) / (np.mean(gr90) + np.mean(go90) + 1e-5),
            0.0,
            1.0,
        )
    ) if np.any(m90) else 1.0
    q1_score = 0.55 * color_sim_90 + 0.45 * grad_sim_90

    bgr555_off_palette_px = 0
    if check_bgr555_grid is not None:
        chk = _load_rgb_u8(check_bgr555_grid)
        snapped = ((chk >> 3) << 3) | (chk >> 5)
        bgr555_off_palette_px = int(np.sum(np.any(chk != snapped, axis=-1)))

    # ---- Q2: Multi-Tier Granularity Allocation & Monotonicity ----
    q2_tiers: dict[str, dict[str, Any]] = {}
    q2_monotonic = True
    q2_hero_px_per_atom = 1.0
    if atoms is not None and len(atoms) > 0:
        a_arr = np.asarray(atoms, dtype=VGM_ADAPTIVE_ATOM_DTYPE)
        tier_col = a_arr["tier"]
        hw_col = a_arr["half_w"].astype(np.float32)
        hh_col = a_arr["half_h"].astype(np.float32)
        sal_col = a_arr["salience"].astype(np.float32)
        area_col = 4.0 * hw_col * hh_col
        # Only audit surface atoms (exclude inpainted backdrop layer_id==2 & tiny FX particles layer_id==3)
        surf = a_arr["layer_id"] <= 1
        tier_specs = [
            ("tier0_8x8", surf & (tier_col == 0)),
            ("tier1_4x4", surf & (tier_col == 1)),
            ("tier2_2x2", surf & (tier_col == 2)),
            ("tier3_1x1", surf & (tier_col == 3) & (hw_col >= 0.45)),
            ("tier3_subpx", surf & (tier_col == 3) & (hw_col < 0.45)),
        ]
        prev_sal = -1.0
        for tname, tmask in tier_specs:
            cnt = int(np.sum(tmask))
            if cnt > 0:
                ms = float(np.mean(sal_col[tmask]))
                ma = float(np.mean(area_col[tmask]))
                q2_tiers[tname] = {"count": cnt, "mean_salience": round(ms, 2), "px_per_atom": round(ma, 3)}
                if ms <= prev_sal:
                    q2_monotonic = False
                prev_sal = ms
            else:
                q2_tiers[tname] = {"count": 0, "mean_salience": 0.0, "px_per_atom": 0.0}

        hero_or_crease = (a_arr["layer_id"] == 1) | (surf & (sal_col >= 165.0))
        if np.any(hero_or_crease):
            q2_hero_px_per_atom = float(np.mean(area_col[hero_or_crease]))

    # ---- Q3 & Q4: Oblique Parallax Pinhole Leaks + Border Frustum Voids / Grazing Curtains ----
    frames_to_scan = list(oblique_frames) if oblique_frames else [out]
    bg_arr = np.array(bg_rgb, dtype=np.int32).reshape(1, 1, 3)
    clear_hole_pcts: list[float] = []
    sky_pinhole_pcts: list[float] = []
    border_void_pcts: list[float] = []
    grazing_curtain_pcts: list[float] = []

    for fr in frames_to_scan:
        f_u8 = _load_rgb_u8(fr)
        fh, fw = f_u8.shape[:2]
        fh_e = max(16, fh - max(0, int(hud_bar_px)))
        fe = f_u8[:fh_e]
        mx = max(4, int(round(fw * 0.06)))
        my = max(4, int(round(fh_e * 0.06)))
        is_bg = np.max(np.abs(fe.astype(np.int32) - bg_arr), axis=-1) <= 2

        # Interior region (excludes 6% outer ribbon)
        interior = np.zeros((fh_e, fw), dtype=bool)
        interior[my : fh_e - my, mx : fw - mx] = True
        n_int = max(1, int(np.sum(interior)))
        clear_hole_pcts.append(100.0 * float(np.sum(is_bg & interior)) / float(n_int))

        # 1-2 px bright sky-bleed pinholes punched inside dark foreground masonry/foliage interiors
        lum_f = (0.299 * fe[..., 0] + 0.587 * fe[..., 1] + 0.114 * fe[..., 2]).astype(np.float32)
        p_l = np.pad(lum_f, 1, mode="edge")
        # 8-neighbor average excluding center pixel -> exposes isolated 1px white rain streaks in dark facades!
        nb_mean = (
            p_l[:-2, :-2] + p_l[:-2, 1:-1] + p_l[:-2, 2:]
            + p_l[1:-1, :-2] + p_l[1:-1, 2:]
            + p_l[2:, :-2] + p_l[2:, 1:-1] + p_l[2:, 2:]
        ) * np.float32(0.125)
        # Isolated bright spike (>205 luma) surrounded by dark foreground (<115 luma) in lower 65% of frame
        fg_rows = np.zeros((fh_e, fw), dtype=bool)
        fg_rows[int(fh_e * 0.35) : fh_e - my, mx : fw - mx] = True
        pinholes = fg_rows & (lum_f > 205.0) & (nb_mean < 115.0) & ((lum_f - nb_mean) > 95.0)
        sky_pinhole_pcts.append(100.0 * float(np.sum(pinholes)) / float(max(1, int(np.sum(fg_rows)))))

        # Outer 6% border ribbon -> Q4 border void & grazing vertical depth-curtain detector
        border_m = ~interior
        border_m[fh_e - my :, :] = False  # Ignore bottom edge right above HUD bar
        n_bnd = max(1, int(np.sum(border_m)))
        border_void_pcts.append(100.0 * float(np.sum(is_bg & border_m)) / float(n_bnd))

        # Grazing lateral shoebox curtain: detect anomalous vertical depth-curtain bands along the
        # outer 4% left/right strips where BOTH vertical variance collapses (< 15% of interior reference)
        # AND a sharp vertical discontinuity separates the edge strip from the textured scene!
        lat_w = max(4, int(round(fw * 0.04)))
        y_lo, y_hi = int(fh_e * 0.42), max(int(fh_e * 0.42) + 8, fh_e - my)
        sub_l = lum_f[y_lo:y_hi, :]
        col_std = np.std(sub_l, axis=0)
        int_med_std = float(np.median(col_std[lat_w : fw - lat_w])) + 1e-4
        # A cardboard curtain has anomalously low vertical variation (< 12% of scene ground texture)
        # while NOT being sky/uniform clear background
        curtain_l = (col_std[:lat_w] < (0.12 * int_med_std)) & (int_med_std > 12.0)
        curtain_r = (col_std[fw - lat_w :] < (0.12 * int_med_std)) & (int_med_std > 12.0)
        grazing_curtain_pcts.append(100.0 * float(np.sum(curtain_l) + np.sum(curtain_r)) / float(max(1, 2 * lat_w)))

    # ---- Q5: Exact 3-Level 2x2 Integer Haar Wavelet Structural Fidelity + Temporal Orbit Flicker ----
    lum_r_i = ((77 * ref_e[..., 0].astype(np.int32) + 150 * ref_e[..., 1].astype(np.int32) + 29 * ref_e[..., 2].astype(np.int32)) >> 8)
    lum_o_i = ((77 * out_e[..., 0].astype(np.int32) + 150 * out_e[..., 1].astype(np.int32) + 29 * out_e[..., 2].astype(np.int32)) >> 8)
    lr = lum_r_i
    lo = lum_o_i
    haar_levels: list[float] = []
    for _lvl in range(3):
        hh2 = (lr.shape[0] // 2) * 2
        ww2 = (lr.shape[1] // 2) * 2
        if hh2 < 2 or ww2 < 2:
            break
        lr = lr[:hh2, :ww2]
        lo = lo[:hh2, :ww2]
        ar, br, cr, dr = lr[0::2, 0::2], lr[0::2, 1::2], lr[1::2, 0::2], lr[1::2, 1::2]
        ao, bo, co, do = lo[0::2, 0::2], lo[0::2, 1::2], lo[1::2, 0::2], lo[1::2, 1::2]
        dx_r, dy_r, dxy_r = (br + dr) - (ar + cr), (cr + dr) - (ar + br), (ar + dr) - (br + cr)
        dx_o, dy_o, dxy_o = (bo + do) - (ao + co), (co + do) - (ao + bo), (ao + do) - (bo + co)
        num = int(np.sum(np.abs(dx_o - dx_r)) + np.sum(np.abs(dy_o - dy_r)) + np.sum(np.abs(dxy_o - dxy_r)))
        ref_energy = int(np.sum(np.abs(dx_r)) + np.sum(np.abs(dy_r)) + np.sum(np.abs(dxy_r)))
        out_energy = int(np.sum(np.abs(dx_o)) + np.sum(np.abs(dy_o)) + np.sum(np.abs(dxy_o)))
        if ref_energy == 0:
            # Reference is an exact 2x2-upsampled pixel grid (zero sub-octave energy): continuous quietness metric
            # with no discontinuous cliff at out_energy == hh2 * ww2!
            haar_levels.append(max(0.0, 1.0 - float(num) / float(max(1, hh2 * ww2 * 12))))
        else:
            haar_levels.append(max(0.0, 1.0 - float(num) / float(ref_energy + out_energy + 1)))
        lr = (ar + br + cr + dr) >> 2
        lo = (ao + bo + co + do) >> 2
    q5_haar = float(np.mean(haar_levels)) if haar_levels else 1.0

    q5_flicker_mad = 0.0
    if orbit_pair is not None:
        f0 = _load_rgb_u8(orbit_pair[0])[:h_eff]
        f1 = _load_rgb_u8(orbit_pair[1])[:h_eff]
        l0 = (0.299 * f0[..., 0] + 0.587 * f0[..., 1] + 0.114 * f0[..., 2]).astype(np.float32)
        l1 = (0.299 * f1[..., 0] + 0.587 * f1[..., 1] + 0.114 * f1[..., 2]).astype(np.float32)
        # Register global rigid orbit shift (dx, dy) via coarse-to-fine SAD before measuring edge flicker,
        # so camera parallax translation is not conflated with temporal pixel flicker!
        hh_f, ww_f = l0.shape
        max_sx = min(16, max(0, ww_f // 8))
        max_sy = min(16, max(0, hh_f // 8))
        best_dx, best_dy = 0, 0
        best_sad = float("inf")
        # Coarse search (stride 4) then fine refinement (+-3 px)
        for dy_c in range(-max_sy, max_sy + 1, 4):
            y0a, y0b = max(0, -dy_c), min(hh_f, hh_f - dy_c)
            y1a, y1b = y0a + dy_c, y0b + dy_c
            if y0b - y0a < 8:
                continue
            for dx_c in range(-max_sx, max_sx + 1, 4):
                x0a, x0b = max(0, -dx_c), min(ww_f, ww_f - dx_c)
                x1a, x1b = x0a + dx_c, x0b + dx_c
                if x0b - x0a < 8:
                    continue
                sad = float(np.mean(np.abs(l1[y1a:y1b:2, x1a:x1b:2] - l0[y0a:y0b:2, x0a:x0b:2])))
                if sad < best_sad:
                    best_sad = sad
                    best_dx, best_dy = dx_c, dy_c
        cdx, cdy = best_dx, best_dy
        for dy_f in range(max(-max_sy, cdy - 3), min(max_sy, cdy + 3) + 1):
            y0a, y0b = max(0, -dy_f), min(hh_f, hh_f - dy_f)
            y1a, y1b = y0a + dy_f, y0b + dy_f
            if y0b - y0a < 8:
                continue
            for dx_f in range(max(-max_sx, cdx - 3), min(max_sx, cdx + 3) + 1):
                x0a, x0b = max(0, -dx_f), min(ww_f, ww_f - dx_f)
                x1a, x1b = x0a + dx_f, x0b + dx_f
                if x0b - x0a < 8:
                    continue
                sad = float(np.mean(np.abs(l1[y1a:y1b, x1a:x1b] - l0[y0a:y0b, x0a:x0b])))
                if sad < best_sad:
                    best_sad = sad
                    best_dx, best_dy = dx_f, dy_f
        y0a, y0b = max(0, -best_dy), min(hh_f, hh_f - best_dy)
        y1a, y1b = y0a + best_dy, y0b + best_dy
        x0a, x0b = max(0, -best_dx), min(ww_f, ww_f - best_dx)
        x1a, x1b = x0a + best_dx, x0b + best_dx
        l0_reg = l0[y0a:y0b, x0a:x0b]
        l1_reg = l1[y1a:y1b, x1a:x1b]
        # Edge mask on registered frame 0 (top 20% gradient edges)
        p0 = np.pad(l0_reg, 1, mode="edge")
        eg = np.hypot(p0[1:-1, 2:] - p0[1:-1, :-2], p0[2:, 1:-1] - p0[:-2, 1:-1])
        em = eg >= float(np.percentile(eg, 80.0))
        q5_flicker_mad = float(np.mean(np.abs(l1_reg[em] - l0_reg[em]))) if np.any(em) else 0.0

    return {
        "Q1_salience_detail_retention": round(q1_score, 4),
        "Q1_color_sim_p90": round(color_sim_90, 4),
        "Q1_grad_sim_p90": round(grad_sim_90, 4),
        "Q1_bgr555_off_palette_px": bgr555_off_palette_px,
        "Q2_tier_salience_monotonicity": bool(q2_monotonic),
        "Q2_hero_creases_px_per_atom": round(q2_hero_px_per_atom, 3),
        "Q2_tiers": q2_tiers,
        "Q3_clear_color_interior_hole_pct": round(float(np.max(clear_hole_pcts)), 4),
        "Q3_parallax_pinhole_leak_pct": round(float(np.max(sky_pinhole_pcts)), 4),
        "Q4_border_void_pct": round(float(np.max(border_void_pcts)), 4),
        "Q4_grazing_curtain_pct": round(float(np.max(grazing_curtain_pcts)), 4),
        "Q5_haar_3level_fidelity": round(q5_haar, 4),
        "Q5_haar_per_level": [round(v, 4) for v in haar_levels],
        "Q5_static_orbit_flicker_mad": round(q5_flicker_mad, 3),
    }


def flatten_photo_for_pixel_art(
    image: str | Path | np.ndarray | Image.Image,
    *,
    radius: int = 5,
    eps: float = 0.018,
    passes: int = 2,
    sat_scale: float = 0.90,
    sat_cap: float = 0.72,
    luma_levels: int = 0,
    use_native: bool = True,
) -> np.ndarray:
    """Edge-preserving O(N) Guided-Filter pixel flattener for real-world photographs (v1.4.0).

    Dispatches to zero-copy C++20 `vgm_rt_guided_filter_rgb8_c` (~30 ms @ 1024^2, ~18x faster!)
    with an exact pure-NumPy fallback when `libvgm2_native.so` is absent or `use_native=False`.
    """
    src_u8 = _load_rgb_u8(image)
    h, w = src_u8.shape[:2]
    rad = max(1, int(radius))

    if use_native:
        lib = _get_vgm_rt_native()
        if lib is not None:
            src_c = np.ascontiguousarray(src_u8, dtype=np.uint8)
            out_u8 = np.empty((h, w, 3), dtype=np.uint8)
            lib.vgm_rt_guided_filter_rgb8_c(
                src_c.ctypes.data,
                w,
                h,
                rad,
                float(eps),
                max(1, int(passes)),
                float(sat_scale),
                float(sat_cap),
                max(0, int(luma_levels)),
                out_u8.ctypes.data,
            )
            return out_u8

    def _box_mean(arr: np.ndarray, r: int) -> np.ndarray:
        k = 2 * r + 1
        pad_x = np.pad(arr, ((0, 0), (r, r)), mode="edge")
        csx = np.cumsum(pad_x, axis=1, dtype=np.float64)
        csx = np.pad(csx, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
        mx = ((csx[:, k:] - csx[:, :-k]) / float(k)).astype(np.float32)
        pad_y = np.pad(mx, ((r, r), (0, 0)), mode="edge")
        csy = np.cumsum(pad_y, axis=0, dtype=np.float64)
        csy = np.pad(csy, ((1, 0), (0, 0)), mode="constant", constant_values=0.0)
        return ((csy[k:, :] - csy[:-k, :]) / float(k)).astype(np.float32)

    img = src_u8.astype(np.float32) / np.float32(255.0)
    eps_f = np.float32(max(1e-5, float(eps)))
    for _ in range(max(1, int(passes))):
        # Guide channel = perceptual luminance so sharp architectural & silhouette edges stay razor-clean
        g = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.float32)
        mean_g = _box_mean(g, rad)
        var_g = np.maximum(np.float32(0.0), _box_mean(g * g, rad) - mean_g * mean_g)
        denom = var_g + eps_f
        out_ch = np.empty_like(img)
        for c in range(3):
            p = img[..., c]
            mean_p = _box_mean(p, rad)
            cov_gp = _box_mean(g * p, rad) - mean_g * mean_p
            a = cov_gp / denom
            b = mean_p - a * mean_g
            mean_a = _box_mean(a, rad)
            mean_b = _box_mean(b, rad)
            out_ch[..., c] = mean_a * g + mean_b
        img = np.clip(out_ch, 0.0, 1.0)

    # Soft-knee chroma damping prevents neon blowup on sunlit foliage, red brick, and sky highlights
    luma = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)
    chroma = img - luma[..., None]
    c_mag = np.sqrt(np.sum(chroma * chroma, axis=-1) + np.float32(1e-8))
    cap = np.float32(max(0.05, float(sat_cap)))
    # Smooth tanh soft-knee: linear for muted tones, compressed gently above sat_cap!
    c_scaled = c_mag * np.float32(max(0.0, float(sat_scale)))
    c_new = cap * np.tanh(c_scaled / cap)
    ratio = (c_new / np.maximum(np.float32(1e-6), c_mag))[..., None]
    img = np.clip(luma[..., None] + chroma * ratio, 0.0, 1.0)

    if int(luma_levels) >= 3:
        # Optional soft cel-posterization of luminance for hand-painted / anime art-style unity
        lv = float(int(luma_levels) - 1)
        l_now = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)
        l_q = np.round(l_now * lv) / np.float32(lv)
        l_blend = l_now * np.float32(0.45) + l_q * np.float32(0.55)
        img = np.clip(img + (l_blend - l_now)[..., None], 0.0, 1.0)

    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def build_bgr555_fidelity_ladder(
    image: str | Path | np.ndarray | Image.Image,
    tiers: Sequence[dict[str, Any]],
    *,
    fg_mask: np.ndarray | None = None,
    outline_rgb: tuple[int, int, int] | None = (24, 16, 33),
    photo_safe: bool = False,
    seed: int = 0x517CC1B727220A95,
) -> dict[str, Any]:
    """Single-pass multi-tier discrete BGR555 fidelity ladder (R5).

    Computes the full-resolution integer 1-Jet Scharr + 2-Jet Hessian salience map ONCE and
    reuses it across every requested resolution/palette tier (e.g. HD-2D 64c, 16-bit 32c, 8-bit 16c),
    avoiding redundant full-res tensor passes while preserving 0 off-palette RGBs at every tier.
    Set `photo_safe=True` for real-world photographs to disable sprite-oriented saturation/contrast
    boost and bimodal extremum snapping (avoiding foliage/brick pixel saturation).
    """
    src_u8 = _load_rgb_u8(image)
    sh, sw = src_u8.shape[:2]
    src_rgba = np.empty((sh, sw, 4), dtype=np.uint8)
    src_rgba[..., :3] = src_u8
    src_rgba[..., 3] = 255
    tensor = compute_integer_structure_tensor(src_rgba)
    h_det = tensor["hessian_det"].astype(np.int64)
    k_pos = np.maximum(0, h_det)
    gx = tensor["gx_luma"].astype(np.int64)
    gy = tensor["gy_luma"].astype(np.int64)
    tr_i = gx * gx + gy * gy
    sal_full = (
        1.0
        + 8.0 * np.minimum(24.0, (k_pos >> 6).astype(np.float32))
        + 1.0 * np.minimum(10.0, (tr_i >> 14).astype(np.float32))
    ).astype(np.float32)

    default_sat = 1.0 if photo_safe else 1.28
    default_con = 1.02 if photo_safe else 1.18
    default_gam = 1.0 if photo_safe else 0.93
    default_bim = 0.0 if photo_safe else 0.35
    default_whi = (1.0, 1.0, 1.0) if photo_safe else (1.06, 1.02, 0.91)
    default_shs = 0.0 if photo_safe else 0.28
    default_rim = 0.0 if photo_safe else 0.16

    out_tiers: dict[str, dict[str, Any]] = {}
    for idx, tspec in enumerate(tiers):
        name = str(tspec.get("name", f"tier_{idx}"))
        tw = int(tspec["width"])
        th = int(tspec["height"])
        q = salience_guided_quantize(
            src_u8,
            target_width=tw,
            target_height=th,
            fg_mask=fg_mask,
            fg_colors=int(tspec.get("fg_colors", 24)),
            bg_colors=int(tspec.get("bg_colors", 16)),
            n_colors=tspec.get("n_colors"),
            salience_map=sal_full,
            bimodal_snap=float(tspec.get("bimodal_snap", default_bim)),
            warm_hi=tuple(tspec.get("warm_hi", default_whi)),
            shadow_strength=float(tspec.get("shadow_strength", default_shs)),
            sat_boost=float(tspec.get("sat_boost", default_sat)),
            contrast=float(tspec.get("contrast", default_con)),
            gamma=float(tspec.get("gamma", default_gam)),
            rim_light=float(tspec.get("rim_light", default_rim)),
            dither_fg=float(tspec.get("dither_fg", 0.16)),
            dither_bg=float(tspec.get("dither_bg", 0.30)),
            dither_strength=tspec.get("dither_strength"),
            outline_rgb=tspec.get("outline_rgb", outline_rgb),
            seed=seed,
        )
        c: PixelBitCanvas = q["canvas"]
        small_rgb = c.to_rgba8()[..., :3]
        upsampled = np.asarray(Image.fromarray(small_rgb).resize((sw, sh), Image.Resampling.NEAREST), dtype=np.uint8)
        out_tiers[name] = {
            "canvas": c,
            "rgb_small": small_rgb,
            "rgb_upsampled": upsampled,
            "width": tw,
            "height": th,
        }
    return {"salience_full": sal_full, "tensor": tensor, "tiers": out_tiers}


def fit_bitmap_label(
    text: str,
    max_width_px: int,
    *,
    preferred_scale: int = 2,
    char_advance_px: int = 6,
    margin_x: int = 16,
) -> tuple[str, int]:
    """Deterministically fit ASCII HUD text inside `max_width_px - 2*margin_x` (R6).

    Steps `scale` down (`preferred_scale -> 1`) before cleanly truncating with `'..'` so
    telemetry overlays can never clip off the right edge at any canvas resolution.
    """
    clean = sanitize_bitmap_label(text)
    avail = max(char_advance_px, int(max_width_px) - 2 * max(0, int(margin_x)))
    scale = max(1, min(4, int(preferred_scale)))
    while scale > 1 and len(clean) * char_advance_px * scale > avail:
        scale -= 1
    max_chars = max(1, avail // (char_advance_px * scale))
    if len(clean) > max_chars:
        clean = (clean[: max_chars - 2] + "..") if max_chars > 2 else clean[:max_chars]
    return clean, scale


def draw_bitmap_hud_bar(
    rgb24: np.ndarray,
    text: str,
    *,
    preferred_scale: int = 2,
    margin_x: int = 16,
    use_native: bool = True,
) -> np.ndarray:
    """Draw a deterministic width-guarded bitmap telemetry bar along the bottom of an RGB24 image (R6).

    Uses C++20 `vgm_rt_draw_hud_bar_c` (5x7 bitmap ROM) when `libvgm2_native.so` is loaded, or
    stamps glyphs directly via the built-in `ascii_glyph_8x8` ROM in pure Python when absent.
    """
    out = np.ascontiguousarray(rgb24, dtype=np.uint8).copy()
    h, w = out.shape[:2]
    clean = sanitize_bitmap_label(text)
    if not clean or w < 32 or h < 24:
        return out
    if use_native:
        lib = _get_vgm_rt_native()
        if lib is not None:
            lib.vgm_rt_draw_hud_bar_c(
                out.ctypes.data, w, h, clean.encode("ascii", errors="ignore"), int(preferred_scale), int(margin_x)
            )
            return out

    fitted, sc = fit_bitmap_label(clean, w, preferred_scale=preferred_scale, char_advance_px=8, margin_x=margin_x)
    bar_h = min(h - 1, 8 * sc + 16)
    y0 = h - bar_h
    out[y0:, :, 0] = (out[y0:, :, 0].astype(np.uint16) * 55 // 256).astype(np.uint8)
    out[y0:, :, 1] = (out[y0:, :, 1].astype(np.uint16) * 55 // 256).astype(np.uint8)
    out[y0:, :, 2] = (out[y0:, :, 2].astype(np.uint16) * 65 // 256).astype(np.uint8)
    out[y0, :, :] = np.array([255, 175, 75], dtype=np.uint8)
    ty0 = y0 + 8
    cx = max(0, int(margin_x))
    for ch in fitted:
        gl = ascii_glyph_8x8(ch)  # (8, 8) uint8 in {0, 1}
        if sc > 1:
            gl = np.repeat(np.repeat(gl, sc, axis=0), sc, axis=1)
        gh, gw = gl.shape
        y1 = min(h, ty0 + gh)
        x1 = min(w, cx + gw)
        if y1 > ty0 and x1 > cx:
            mask = gl[: y1 - ty0, : x1 - cx] != 0
            out[ty0:y1, cx:x1][mask] = np.array([245, 238, 220], dtype=np.uint8)
        cx += 8 * sc
    return out


def emit_structure_adaptive_atoms(
    rgb_hd: np.ndarray,
    world_z: np.ndarray,
    salience_u8: np.ndarray,
    *,
    rgb_src: np.ndarray | None = None,
    rgb_inpaint: np.ndarray | None = None,
    rgb_t1: np.ndarray | None = None,
    rgb_t2: np.ndarray | None = None,
    rgb_t3: np.ndarray | None = None,
    hero_z: np.ndarray | None = None,
    hero_mask: np.ndarray | None = None,
    group_sign: np.ndarray | None = None,
    aux_span: np.ndarray | None = None,
    t1_sal_thresh: int = 34,
    t2_sal_thresh: int = 76,
    t3_sal_thresh: int = 145,
    hero_subpx_thresh: int = 175,
    bg_subpx_thresh: int = 205,
    emit_inpaint_bg: bool = True,
    emit_cliff_backdrop: bool = True,
    depth_cliff_thresh_m: float = 3.5,
    depth_cliff_lip_scale: float = 0.28,
    seed: int = 0x517CC1B727220A95,
) -> dict[str, Any]:
    """Emit a 4-tier nearest-pixel Structure-Adaptive 3D atom slab via C++20 `libvgm2_native.so` (R2a).

    Escalates local geometric density strictly from nearest-pixel Structure Tensor + 2-Jet Hessian salience:
      - Tier 0 (8x8 = 1x), Tier 1 (4x4 = 4x), Tier 2 (2x2 = 16x), Tier 3 (1x1 = 64x),
      - Tier 3+ (2x2 high-res source sub-pixel burst = 256x local complexity!).
    Runs in ~10-20 ms in C++20 for 500K atoms (vs ~2,650 ms in Python loops!).
    """
    lib = _get_vgm_rt_native()
    if lib is None:
        raise RuntimeError("Native library tools/vgm/libvgm2_native.so is required; run `make all` first.")

    hd_c = np.ascontiguousarray(rgb_hd, dtype=np.uint8)
    h, w = hd_c.shape[:2]
    src_c = np.ascontiguousarray(rgb_src, dtype=np.uint8) if rgb_src is not None else hd_c
    sh, sw = src_c.shape[:2]
    inp_c = np.ascontiguousarray(rgb_inpaint, dtype=np.uint8) if rgb_inpaint is not None else None
    t1_c = np.ascontiguousarray(rgb_t1, dtype=np.uint8) if rgb_t1 is not None else hd_c
    t2_c = np.ascontiguousarray(rgb_t2, dtype=np.uint8) if rgb_t2 is not None else t1_c
    t3_c = np.ascontiguousarray(rgb_t3, dtype=np.uint8) if rgb_t3 is not None else t2_c
    wz_c = np.ascontiguousarray(world_z, dtype=np.float32).reshape(h, w)
    hz_c = np.ascontiguousarray(hero_z, dtype=np.float32).reshape(h, w) if hero_z is not None else None
    hm_c = np.ascontiguousarray(np.asarray(hero_mask, dtype=bool).reshape(h, w), dtype=np.uint8) if hero_mask is not None else None
    gs_c = np.ascontiguousarray(group_sign, dtype=np.int8).reshape(h, w) if group_sign is not None else None
    ax_c = np.ascontiguousarray(aux_span, dtype=np.float32).reshape(h, w) if aux_span is not None else None
    sal_c = np.ascontiguousarray(salience_u8, dtype=np.uint8).reshape(h, w)

    cfg = _AdaptiveAtomConfigC(
        t1_sal_thresh=int(t1_sal_thresh) & 0xFF,
        t2_sal_thresh=int(t2_sal_thresh) & 0xFF,
        t3_sal_thresh=int(t3_sal_thresh) & 0xFF,
        hero_subpx_thresh=int(hero_subpx_thresh) & 0xFF,
        bg_subpx_thresh=int(bg_subpx_thresh) & 0xFF,
        emit_inpaint_bg=1 if emit_inpaint_bg else 0,
        emit_cliff_backdrop=1 if emit_cliff_backdrop else 0,
        pad0=0,
        depth_cliff_thresh_m=float(depth_cliff_thresh_m),
        depth_cliff_lip_scale=float(depth_cliff_lip_scale),
        seed=int(seed) & 0xFFFFFFFFFFFFFFFF,
    )
    cnts = _AdaptiveAtomCountsC()
    # Worst-case capacity: 4x subpixel burst over every pixel + 0.25x backdrop
    max_cap = int(w * h * 2)
    out_arr = np.empty(max_cap, dtype=VGM_ADAPTIVE_ATOM_DTYPE)
    n_emitted = int(
        lib.vgm_rt_emit_adaptive_atoms_c(
            src_c.ctypes.data, sw, sh,
            hd_c.ctypes.data,
            0 if inp_c is None else inp_c.ctypes.data,
            t1_c.ctypes.data, t2_c.ctypes.data, t3_c.ctypes.data,
            wz_c.ctypes.data,
            0 if hz_c is None else hz_c.ctypes.data,
            0 if hm_c is None else hm_c.ctypes.data,
            0 if gs_c is None else gs_c.ctypes.data,
            0 if ax_c is None else ax_c.ctypes.data,
            sal_c.ctypes.data,
            w, h,
            ctypes.byref(cfg),
            out_arr.ctypes.data,
            max_cap,
            ctypes.byref(cnts),
        )
    )
    if n_emitted > max_cap:
        out_arr = np.empty(n_emitted, dtype=VGM_ADAPTIVE_ATOM_DTYPE)
        lib.vgm_rt_emit_adaptive_atoms_c(
            src_c.ctypes.data, sw, sh,
            hd_c.ctypes.data,
            0 if inp_c is None else inp_c.ctypes.data,
            t1_c.ctypes.data, t2_c.ctypes.data, t3_c.ctypes.data,
            wz_c.ctypes.data,
            0 if hz_c is None else hz_c.ctypes.data,
            0 if hm_c is None else hm_c.ctypes.data,
            0 if gs_c is None else gs_c.ctypes.data,
            0 if ax_c is None else ax_c.ctypes.data,
            sal_c.ctypes.data,
            w, h,
            ctypes.byref(cfg),
            out_arr.ctypes.data,
            n_emitted,
            ctypes.byref(cnts),
        )
    atoms = out_arr[:n_emitted].copy()
    return {
        "atoms": atoms,
        "counts": {
            "total_atoms": int(cnts.total_atoms),
            "tier0_macro": int(cnts.tier0_macro),
            "tier1_med": int(cnts.tier1_med),
            "tier2_edge": int(cnts.tier2_edge),
            "tier3_native": int(cnts.tier3_native),
            "tier3_subpx": int(cnts.tier3_subpx),
            "hero_atoms": int(cnts.hero_atoms),
            "backdrop_atoms": int(cnts.backdrop_atoms),
        },
    }


def render_atom_field_rgb24(
    atoms: np.ndarray,
    *,
    width: int = 1280,
    height: int = 720,
    fov_h_deg: float = 54.0,
    ref_cam_y: float = -12.0,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    zoom: float | None = None,
    auto_inscribe_zoom: bool = False,
    hero_active: float = 0.0,
    artic_phase: float = 0.0,
    artic_amp: float = 0.46,
    heave_z: float = 0.0,
    heave_offset: float | None = None,
    glide_y: float = 0.0,
    hero_pivot_uvz: tuple[float, float, float] = (0.50, 0.50, 8.1),
    explode_t: float = 0.0,
    hero_explode_mul: float = 0.52,
    bg_explode_mul: float = 1.15,
    sing_t: float = 0.0,
    sing_uvz: tuple[float, float, float] = (0.50, 0.50, 10.5),
    bang_flash: float = 0.0,
    pix_stage: float = 0.0,
    restore_t: float = 0.0,
    scan_u: float = -1.0,
    wave_time_s: float = 0.0,
    ground_wave_v: float = 0.57,
    max_splat_half_px: float = 14.0,
    near_cull_z: float = 0.65,
    flash_dome_radius_m: float = 0.0,
    flash_engulf_t: float = 0.0,
    bg_rgb: tuple[int, int, int] = (10, 7, 14),
    hud_text: str | None = None,
    out_buf: np.ndarray | None = None,
    flap_phase: float | None = None,
    flap_amp: float | None = None,
    body_heave: float | None = None,
) -> np.ndarray:
    """Render a `VGM_ADAPTIVE_ATOM_DTYPE` atom slab to RGB24 via multi-threaded C++20 Z-buffering (R3 + R4 + R6 + v1.4.0)."""
    lib = _get_vgm_rt_native()
    if lib is None:
        raise RuntimeError("Native library tools/vgm/libvgm2_native.so is required; run `make all` first.")
    a_c = np.ascontiguousarray(atoms, dtype=VGM_ADAPTIVE_ATOM_DTYPE)
    w_i, h_i = int(width), int(height)
    use_zoom = float(zoom) if zoom is not None else (
        inscribed_orbit_zoom(yaw_deg, pitch_deg, fov_h_deg, float(w_i) / float(max(1, h_i)))
        if auto_inscribe_zoom
        else 1.0
    )
    eff_phase = float(flap_phase) if flap_phase is not None else float(artic_phase)
    eff_amp = float(flap_amp) if flap_amp is not None else float(artic_amp)
    eff_heave = float(heave_offset) if heave_offset is not None else (float(body_heave) if body_heave is not None else float(heave_z))
    params = _AtomRenderParamsC()
    params.out_w = w_i
    params.out_h = h_i
    params.fov_h_deg = float(fov_h_deg)
    params.ref_cam_y = float(ref_cam_y)
    params.yaw_deg = float(yaw_deg)
    params.pitch_deg = float(pitch_deg)
    params.zoom = use_zoom
    params.hero_active = float(hero_active)
    params.artic_phase = eff_phase
    params.artic_amp = eff_amp
    params.heave_z = eff_heave
    params.glide_y = float(glide_y)
    params.hero_pivot_u = float(hero_pivot_uvz[0])
    params.hero_pivot_v = float(hero_pivot_uvz[1])
    params.hero_pivot_z = float(hero_pivot_uvz[2])
    params.explode_t = float(explode_t)
    params.hero_explode_mul = float(hero_explode_mul)
    params.bg_explode_mul = float(bg_explode_mul)
    params.sing_t = float(sing_t)
    params.sing_u = float(sing_uvz[0])
    params.sing_v = float(sing_uvz[1])
    params.sing_z = float(sing_uvz[2])
    params.bang_flash = float(bang_flash)
    params.pix_stage = float(pix_stage)
    params.restore_t = float(restore_t)
    params.scan_u = float(scan_u)
    params.wave_time_s = float(wave_time_s)
    params.ground_wave_v = float(ground_wave_v)
    params.max_splat_half_px = float(max_splat_half_px)
    params.near_cull_z = float(near_cull_z)
    params.flash_dome_radius_m = float(flash_dome_radius_m)
    params.flash_engulf_t = float(flash_engulf_t)
    params.bg_rgb[0] = int(bg_rgb[0]) & 0xFF
    params.bg_rgb[1] = int(bg_rgb[1]) & 0xFF
    params.bg_rgb[2] = int(bg_rgb[2]) & 0xFF
    if hud_text:
        params.draw_hud = 1
        b_txt = sanitize_bitmap_label(hud_text).encode("ascii", errors="ignore")[:191]
        params.hud_text = b_txt
    else:
        params.draw_hud = 0

    if out_buf is None or out_buf.shape != (h_i, w_i, 3) or out_buf.dtype != np.uint8:
        out = np.empty((h_i, w_i, 3), dtype=np.uint8)
    else:
        out = out_buf
    lib.vgm_rt_render_atom_field_c(a_c.ctypes.data, len(a_c), ctypes.byref(params), out.ctypes.data)
    return out
