"""Subject-agnostic deterministic color-bit canvas, spray-paint pixel-art engine,
photo-to-pixel-art converter, 3D ray/Cartesian depth canvas & ASCII blowup compiler,
and 2D/3D pixel ripple/particle animator for VGM3 (`.vgm_macro`) + `vgm_rt`.

Zero site- or project-specific logic. Bit-exact `.vgmc` and `SplitMix64` parity
with `tools/vgm_rt/include/vgm_rt_canvas.hpp`.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from . import photo_sensor as PHOTO
from . import vgm_engine as VGM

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
    "integer_gram_cka",
    "mutual_knn_overlap",
    "homotopy_fission_and_sediment",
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
        hdr = struct.pack(
            "<4sIIIBBHfffQQ16s",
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
            b"\x00" * 16,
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
        magic, ver, w, h, bpp, flags, pal_n, ox, oy, psize, seed, _sh, _pad = struct.unpack(
            "<4sIIIBBHfffQQ16s", raw[:64]
        )
        if magic != b"VGMC" or ver != 1:
            raise ValueError(f"Invalid VGMC file: {p}")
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
        # C++ integer division truncates toward zero
        num = (np.int32(ripple_radius) - dist) * wave_lut[phase]
        amp = np.where(dist < ripple_radius, np.trunc(num / 128.0).astype(np.int32), 0)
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

    # 2-Jet exact integer Hessian Gaussian curvature witness K = Lxx*Lyy - Lxy^2 (fits in int32!)
    lxx = (lp[1:-1, 2:] - 2 * luma + lp[1:-1, :-2]).astype(np.int32)
    lyy = (lp[2:, 1:-1] - 2 * luma + lp[:-2, 1:-1]).astype(np.int32)
    lxy = ((lp[2:, 2:] - lp[:-2, 2:] - lp[2:, :-2] + lp[:-2, :-2]) >> 2).astype(np.int32)
    hessian_det = (lxx * lyy - lxy * lxy).astype(np.int32)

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
                    mgx = int(math.trunc(sgx / area))
                    mgy = int(math.trunc(sgy / area))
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

    # Optional O(N) horizontal anisotropic run-merge: collapses adjacent same-row/height/pal/cluster
    # planar dyadic quads (e.g. stair risers, entablatures, UI borders) into single macro-quads!
    emitted_rects: list[dict[str, int]] = []
    if anisotropic_rect_merge and leaves:
        sorted_lf = sorted(leaves, key=lambda l: (l["y0"], l["size"], l["x0"]))
        cur = dict(sorted_lf[0])
        cur["w"] = cur["size"]
        cur["h"] = cur["size"]
        cur["d_min"] = int(qz[cur["y0"] : cur["y0"] + cur["h"], cur["x0"] : cur["x0"] + cur["w"]].min())
        cur["d_max"] = int(qz[cur["y0"] : cur["y0"] + cur["h"], cur["x0"] : cur["x0"] + cur["w"]].max())
        for nxt in sorted_lf[1:]:
            can_join = (
                cur["subpixel_expand"] == 0
                and nxt["subpixel_expand"] == 0
                and nxt["y0"] == cur["y0"]
                and nxt["size"] == cur["h"]
                and nxt["x0"] == cur["x0"] + cur["w"]
                and nxt["dominant_pal"] == cur["dominant_pal"]
                and nxt["cluster_id"] == cur["cluster_id"]
            )
            if can_join:
                nz = qz[nxt["y0"] : nxt["y0"] + nxt["size"], nxt["x0"] : nxt["x0"] + nxt["size"]]
                nmin = min(cur["d_min"], int(nz.min()))
                nmax = max(cur["d_max"], int(nz.max()))
                if nmax - nmin <= depth_flat_q:
                    cur["w"] += nxt["size"]
                    cur["d_min"] = nmin
                    cur["d_max"] = nmax
                    continue
            emitted_rects.append(cur)
            cur = dict(nxt)
            cur["w"] = cur["size"]
            cur["h"] = cur["size"]
            nz0 = qz[cur["y0"] : cur["y0"] + cur["h"], cur["x0"] : cur["x0"] + cur["w"]]
            cur["d_min"] = int(nz0.min())
            cur["d_max"] = int(nz0.max())
        emitted_rects.append(cur)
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
    immune_clusters: Sequence[int] = (0,),
    depth_jump_m: float = 0.85,
    max_clusters: int = 64,
    hop_hz: float = 6.0,
) -> dict[str, Any]:
    """Linear-time integer connected-components coalescer (or explicit mask binder) emitting
    up to 64 `VgmCoherentCluster64` descriptors (`4 KB` total uniform slab).
    """
    h, w = canvas.height, canvas.width
    d_arr = np.asarray(depth_map, dtype=np.float32).reshape(h, w)

    if explicit_cluster_map is not None:
        cl_map = np.asarray(explicit_cluster_map, dtype=np.uint8).reshape(h, w).copy()
        cl_map = np.minimum(cl_map, np.uint8(max_clusters - 1))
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
            hop_z = int(math.trunc((int(hop_amp_q) * hop_lut[hop_phase]) / 127.0))
            cl["dx_q"] = 0
            cl["dy_q"] = 0
            cl["dz_q"] = max(-32767, min(32767, hop_z))
            cl["recoil_px"] = 0
            cl["flash_mode"] = FLASH_GOLD_AURA
            cl["flash_strength"] = (hop_lut[hop_phase] * 180) // 127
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
            env = ((band - delta) * 255) // band
            strobe = (int(tick) + i) & 1
            cl["flash_mode"] = FLASH_WHITE_STROBE if strobe else FLASH_PURPLE_MOCK
            cl["flash_strength"] = max(0, min(255, env))
            rec = (int(recoil_amp_px) * (band - delta) + band // 2) // band
            cl["recoil_px"] = dir_x * max(1, rec)
            cl["dx_q"] = dir_x * rec * 4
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
    """Godot 4.7 Spatial Shader for static `.vgm_macro` blowups driven solely by the 4 KB cluster slab.

    Static geometry uploads ONCE; every 120 Hz frame uploads only 64 x 64B = 4 KB (4 vec4 arrays),
    decoding `c8` (`CUSTOM0.r`) -> `(cluster_id[6b], subpixel_quadrant[2b])` and `i8` (`CUSTOM0.g`) -> `px_hash`
    to drive 3-phase chromatic ripples, causal shockwave strobes, recoil, and stateless ballistic shatter.
    """
    n = int(max(1, min(64, max_clusters)))
    return f"""shader_type spatial;
render_mode unshaded, cull_disabled, depth_draw_opaque;

// 4 KB Coherent Cluster Uniform Slab (64 clusters x 4 vec4 = 4,096 bytes -> ~800x PCIe compression!)
// disp_recoil[id]  = vec4(dx_m, dy_m, dz_m, recoil_m)
// shock_origin[id] = vec4(ox_m, oy_m, oz_m, shock_radius_m)
// fx_params[id]    = vec4(ripple_phase, ripple_amp, blowup_t, flash_strength_01)
// meta_flags[id]   = vec4(flash_mode, flags_bits, axis_x, axis_y)
uniform vec4 u_disp_recoil[{n}];
uniform vec4 u_shock_origin[{n}];
uniform vec4 u_fx_params[{n}];
uniform vec4 u_meta_flags[{n}];
uniform float u_chroma_ripple_amp : hint_range(0.0, 0.25) = 0.055;

varying flat int v_cluster_id;
varying flat int v_sub_quad;
varying flat float v_px_hash;
varying vec4 v_fx;
varying vec4 v_meta;

void vertex() {{
    int c8 = int(round(CUSTOM0.r * 255.0));
    int cid = clamp(c8 & 63, 0, {n - 1});
    int sq = (c8 >> 6) & 3;
    float pxh = CUSTOM0.g;

    vec4 dr = u_disp_recoil[cid];
    vec4 fx = u_fx_params[cid];
    vec4 mt = u_meta_flags[cid];

    // Live dyadic cluster displacement + horizontal recoil (Godot Y-up: x, z, -y)
    vec3 off = vec3(dr.x + dr.w, dr.z, -dr.y);

    // Stateless deterministic ballistic blowup driven solely by per-pixel hash `i8` + `blowup_t`
    float bt = fx.z;
    if (bt > 0.0001) {{
        float h1 = fract(sin(pxh * 127.1 + float(cid) * 31.7) * 43758.5453);
        float h2 = fract(sin(pxh * 269.5 + float(sq) * 19.3) * 19134.1234);
        float h3 = fract(sin(pxh * 419.2 + float(cid) * 11.1) * 28411.7711);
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
def integer_gram_cka(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Exact pure-integer double-centered Gram CKA (Sim(3) gauge-invariant!).

    Inputs `(N, D)` integer coordinates (e.g. dyadic `int32`/`int64`). Computes
    pairwise squared distance matrices `D_ij = ||p_i - p_j||^2`, double-centers
    in exact Python arbitrary-precision integers (equivalent to `__int128` in C++20),
    and returns `<G_A, G_B>_F^2 / (||G_A||_F^2 * ||G_B||_F^2)` in `[0, 1]`.
    """
    a = np.asarray(pts_a, dtype=np.int64)
    b = np.asarray(pts_b, dtype=np.int64)
    n = len(a)
    if n < 3 or len(b) != n:
        return 1.0 if n == len(b) else 0.0

    def centered_gram(p: np.ndarray) -> np.ndarray:
        # Pairwise squared Euclidean distance D_ij in int64
        diff = p[:, None, :] - p[None, :, :]
        d2 = np.sum(diff * diff, axis=-1, dtype=np.int64)
        # Integer-scaled double-centering: N^2 * G = -N^2 * D + N * row_sum + N * col_sum - total_sum
        # (Exact integer arithmetic; global factor -1/(2*N^2) cancels identically in CKA!)
        rs = np.sum(d2, axis=1, dtype=np.int64)
        tot = int(np.sum(rs, dtype=np.int64))
        n64 = np.int64(n)
        # Use object-dtype exact big integers to guarantee zero int64 overflow at any scale!
        d_obj = d2.astype(object)
        rs_obj = rs.astype(object)
        return (-n * n) * d_obj + n * rs_obj[:, None] + n * rs_obj[None, :] - tot

    ga = centered_gram(a)
    gb = centered_gram(b)
    num = int(np.sum(ga * gb))
    na = int(np.sum(ga * ga))
    nb = int(np.sum(gb * gb))
    if na <= 0 or nb <= 0:
        return 1.0 if (na == 0 and nb == 0) else 0.0
    return float((num * num) / (na * nb))


def mutual_knn_overlap(pts_a: np.ndarray, pts_b: np.ndarray, *, k: int = 8) -> float:
    """Pure-integer ordinal k-NN relational overlap (invariant to monotonic nonlinear depth warps!)."""
    a = np.asarray(pts_a, dtype=np.int64)
    b = np.asarray(pts_b, dtype=np.int64)
    n = len(a)
    kk = max(1, min(int(k), n - 1))
    if n < 2 or len(b) != n:
        return 0.0

    def knn_sets(p: np.ndarray) -> np.ndarray:
        diff = p[:, None, :] - p[None, :, :]
        d2 = np.sum(diff * diff, axis=-1, dtype=np.int64)
        # Exclude self with sentinel
        np.fill_diagonal(d2, np.iinfo(np.int64).max)
        # Deterministic mergesort for bit-exact tie-breaking on equal integer distances
        return np.argsort(d2, axis=1, kind="mergesort")[:, :kk]

    ka = knn_sets(a)
    kb = knn_sets(b)
    hits = 0
    for i in range(n):
        hits += len(set(ka[i].tolist()) & set(kb[i].tolist()))
    return float(hits) / float(n * kk)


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

    # Nonlinear ballistic trajectory for private haecceity (in integer dyadic units, t_step = tau // 4)
    t_step = tau_i >> 2
    atom_dx = vx * t_step
    # Screen Y is downward: initial upward pop (-vz*t) then integer gravity (+t^2/g) pulling onto steps below!
    atom_dy = -vz * t_step + (t_step * t_step * 3) // max(1, int(gravity_div))
    # Depth drift forward/back along Z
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
            sx = int(np.clip(xt_q[idx_k] // 16, 0, w - 1))
            sy = int(np.clip(yt_q[idx_k] // 16, y_floor_min, h - 1))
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
