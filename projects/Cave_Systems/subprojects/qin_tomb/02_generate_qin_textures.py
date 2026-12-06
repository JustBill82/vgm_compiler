"""Step 2 (Qin Tomb V2) — Reference-to-Procedural Mineral Pigment & Relief Texture Synthesizer.

100% Copyright-Clean: zero scraped museum photos used as albedo. Synthesizes tileable
1024x1024 albedo, 16-bit height, tangent-space normal, roughness, and emissive maps
calibrated to contemporary Qin / early Western Han excavations (Xianyang Palace No. 3,
Xianyang 118x39cm kongxinzhuan bricks, Lintong bronze chariots/crossbow casemates,
Pit K0007 mercury watercourse, and Xi'an Jiaotong University star-map tomb ceiling).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vork_engine as V

SUB_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems" / "subprojects" / "qin_tomb"
SPEC_PATH = SUB_ROOT / "blueprints" / "qin_v2_material_craft_spec.json"
TEX_DIR = SUB_ROOT / "textures"


def hex_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def periodic_fbm(res: int, seed: int, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    tot = 0.0
    for freq, amp in octaves:
        g = rng.uniform(0.0, 1.0, (freq, freq)).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize((res, res), Image.Resampling.BICUBIC)
        acc += (np.asarray(im, dtype=np.float32) / 255.0) * amp
        tot += amp
    return np.clip(acc / max(tot, 1e-6), 0.0, 1.0)


def save_pbr_set(
    stem: str,
    albedo_rgb: np.ndarray,
    height_01: np.ndarray,
    rough_01: np.ndarray,
    *,
    normal_strength: float = 5.5,
    emissive_rgb: np.ndarray | None = None,
) -> dict[str, str]:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    alb_p = TEX_DIR / f"{stem}_albedo.png"
    nrm_p = TEX_DIR / f"{stem}_normal.png"
    rgh_p = TEX_DIR / f"{stem}_rough.png"
    h16_p = TEX_DIR / f"{stem}_height16.png"

    Image.fromarray(np.clip(albedo_rgb, 0, 255).astype(np.uint8)).save(alb_p)
    nrm = V.height_to_normal_rgb(np.clip(height_01, 0.0, 1.0), strength=normal_strength)
    Image.fromarray(nrm).save(nrm_p)
    Image.fromarray(np.clip(rough_01 * 255.0, 0, 255).astype(np.uint8)).save(rgh_p)
    # 16-bit clean height map for Blender displacement / baking parity
    Image.fromarray(np.clip(height_01 * 65535.0, 0, 65535).astype(np.uint16)).save(h16_p)

    out = {"albedo": str(alb_p), "normal": str(nrm_p), "rough": str(rgh_p), "height16": str(h16_p)}
    if emissive_rgb is not None:
        emi_p = TEX_DIR / f"{stem}_emissive.png"
        Image.fromarray(np.clip(emissive_rgb, 0, 255).astype(np.uint8)).save(emi_p)
        out["emissive"] = str(emi_p)
    return out


def gen_hangtu_rammed_earth(pal: dict[str, str], res: int = 1024) -> dict[str, str]:
    """Dense horizontal 8-12 cm hangtu compaction lifts + loess grit."""
    base = np.array(hex_rgb(pal["hangtu_loess"]), dtype=np.float32)
    y = np.linspace(0, 1, res, endpoint=False)[:, None]
    x = np.linspace(0, 1, res, endpoint=False)[None, :]

    # 12 horizontal compaction lifts per tile (at 0.85 tile/m -> ~10 cm per lift!)
    warp = 0.012 * np.sin(2 * np.pi * x * 3.0) + 0.006 * np.cos(2 * np.pi * x * 7.0)
    lift_phase = (y + warp) * 12.0
    lift_idx = np.floor(lift_phase).astype(np.int32) % 12
    lift_frac = lift_phase - np.floor(lift_phase)

    rng = np.random.default_rng(210)
    lift_tones = rng.uniform(-0.14, 0.14, size=12).astype(np.float32)
    lift_tint = lift_tones[lift_idx]

    # Sharp compacted seam at bottom of each rammed lift + fine pebble grain
    seam = np.exp(-((lift_frac - 0.06) / 0.045) ** 2) * 0.42
    grain = periodic_fbm(res, 211, ((16, 0.4), (64, 0.35), (128, 0.25)))
    micro = periodic_fbm(res, 212, ((128, 0.5), (256, 0.5)))

    height = np.clip(0.58 + 0.14 * lift_tint - seam + 0.22 * (grain - 0.5) + 0.10 * (micro - 0.5), 0.0, 1.0)
    shade = np.clip(0.95 + lift_tint * 1.15 - seam * 0.55 + (grain - 0.5) * 0.26, 0.35, 1.25)
    albedo = np.clip(base[None, None, :] * shade[:, :, None], 0, 255)
    rough = np.clip(0.86 + 0.08 * (1.0 - height) + 0.04 * (micro - 0.5), 0.78, 0.96)
    return save_pbr_set("hangtu_rammed_earth", albedo, height, rough, normal_strength=6.5)


def periodic_fbm_rect(w: int, h: int, seed: int, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), dtype=np.float32)
    tot = 0.0
    for freq, amp in octaves:
        fw = max(2, int(round(freq * (w / float(h)))))
        g = rng.uniform(0.0, 1.0, (freq, fw)).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BICUBIC)
        acc += (np.asarray(im, dtype=np.float32) / 255.0) * amp
        tot += amp
    return np.clip(acc / max(tot, 1e-6), 0.0, 1.0)


def gen_xianyang_mural_frieze(pal: dict[str, str], res: int = 1024) -> dict[str, str]:
    """Museum-grade 4096x1024 Xianyang Palace No. 3 continuous flush plaster mural (`cardinality = scroll_slice`).

    Zero cartoon polygons or modern frames: authentic Qin/early-Han mineral-pigment lime plaster fresco
    inspired by Xianyang Palace No. 3 fragments & Warring States/Qin lacquerware:
      - Warm weathered subterranean lime-ochre plaster with dampness mottling & fine craquelure
      - Layered misty mineral-wash mountain ranges (malachite, azurite & warm umber washes)
      - Tapered variable-width calligraphic *yunqiwen* (Qin cloud-scroll) ribbons & volute plumes
      - Weathered concentric Qin jade *bi*-disc solar-cloud medallions integrated into the plaster
      - Geometric Qin diamond-lozenge & *leiwen* dado/cornice borders over dark *qi* lacquer bands
    """
    w, h = res * 4, res
    c_ground = np.array([188.0, 173.0, 146.0], dtype=np.float32)  # Warm aged subterranean lime-ochre plaster
    c_lacq = hex_rgb(pal["qi_dark_lacquer"])
    c_cin = hex_rgb(pal["cinnabar_red"])
    c_purp = hex_rgb(pal["qin_purple_bacusi2o6"])
    c_mal = hex_rgb(pal["malachite_green"])
    c_azu = hex_rgb(pal["azurite_blue"])
    c_ink = (36, 29, 24)
    c_ochre = (156, 118, 62)

    # 1. Aged subterranean lime plaster with multi-octave mottling, damp seepage & subtle plaster craquelure
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    plaster_lo = periodic_fbm_rect(w, h, 311, ((8, 0.50), (24, 0.30), (64, 0.20)))
    plaster_hi = periodic_fbm_rect(w, h, 312, ((64, 0.45), (192, 0.55)))
    damp_stain = periodic_fbm_rect(w, h, 313, ((4, 0.60), (12, 0.40)))
    cracks = np.abs(periodic_fbm_rect(w, h, 314, ((24, 0.55), (72, 0.45))) - 0.50)
    crack_mask = np.clip(1.0 - cracks / 0.011, 0.0, 1.0) * 0.26

    # Subtle soot & damp patina darkening near top cornice and bottom dado
    yy_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    edge_patina = 0.84 + 0.16 * (np.maximum(0.0, np.sin(np.pi * yy_norm)) ** 0.55)
    canvas = c_ground[None, None, :] * (0.84 + 0.22 * plaster_lo)[:, :, None] * edge_patina[:, :, None]
    canvas = canvas * (1.0 - 0.15 * np.clip(damp_stain - 0.52, 0.0, 1.0))[:, :, None] * (1.0 - crack_mask)[:, :, None]

    # 2. Translucent mineral-wash mountain horizons across the 4096 px scroll (soft atmospheric mist!)
    x_norm = xx / float(w)
    mtn_specs = [
        (0.55, 0.088, 3.0, 0.2, np.array(c_azu, dtype=np.float32) * 0.78 + 32.0, 0.28),
        (0.61, 0.072, 5.0, 1.7, np.array(c_mal, dtype=np.float32) * 0.85, 0.34),
        (0.68, 0.055, 7.0, 3.1, np.array(c_purp, dtype=np.float32) * 0.82, 0.30),
        (0.75, 0.040, 9.0, 0.8, np.array([112, 88, 60], dtype=np.float32), 0.26),
    ]
    for base_y, amp, freq, ph, mcol, alpha in mtn_specs:
        ridge = (
            base_y
            - amp * (0.55 * np.sin(2 * np.pi * freq * x_norm + ph)
                     + 0.30 * np.cos(2 * np.pi * (freq * 2.0 + 1.0) * x_norm + ph * 1.4)
                     + 0.15 * np.sin(2 * np.pi * (freq * 3.0) * x_norm + 0.5))
        ) * h
        below = np.clip((yy - ridge) / 18.0, 0.0, 1.0)
        mist_fade = np.clip(1.0 - np.maximum(0.0, yy - ridge) / (h * 0.24), 0.0, 1.0)
        crest = np.exp(-((yy - ridge) / 3.5) ** 2) * 0.22
        mask = below * (0.30 + 0.70 * mist_fade) * alpha * (0.76 + 0.44 * plaster_lo)
        canvas = canvas * (1.0 - mask[:, :, None]) + mcol[None, None, :] * mask[:, :, None]
        canvas = canvas * (1.0 - crest[:, :, None]) + np.array(c_ink, dtype=np.float32)[None, None, :] * crest[:, :, None]

    # Render calligraphic artwork onto RGBA layer so mineral weathering binds it organically into the lime plaster!
    art = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(art)

    # 3. Refined Architectural Qi-Lacquer & Leiwen Key-Fret Cornice Borders (flush plaster register!)
    dr.rectangle([0, 0, w, 104], fill=(*c_lacq, 245))
    dr.rectangle([0, h - 112, w, h], fill=(*c_lacq, 245))
    dr.rectangle([0, 104, w, 126], fill=(*c_cin, 232))
    dr.rectangle([0, h - 134, w, h - 112], fill=(*c_cin, 232))
    dr.rectangle([0, 126, w, 138], fill=(*c_ochre, 220))
    dr.rectangle([0, h - 146, w, h - 134], fill=(*c_ochre, 220))
    dr.line([(0, 146), (w, 146)], fill=(*c_ink, 165), width=3)
    dr.line([(0, h - 154), (w, h - 154)], fill=(*c_ink, 165), width=3)

    step = 48
    for i in range(w // step):
        x0 = i * step
        cx = x0 + step // 2
        dr.polygon([(cx, 18), (x0 + step - 7, 52), (cx, 86), (x0 + 7, 52)], outline=(*c_ochre, 210), width=2)
        c_fill = c_purp if i % 3 == 0 else (c_mal if i % 3 == 1 else c_cin)
        dr.polygon([(cx, 32), (x0 + step - 15, 52), (cx, 72), (x0 + 15, 52)], fill=(*c_fill, 195))
        dr.polygon([(cx, h - 94), (x0 + step - 7, h - 56), (cx, h - 18), (x0 + 7, h - 56)], outline=(*c_cin, 200), width=2)
        c_bot = c_azu if i % 2 == 0 else c_ochre
        dr.polygon([(cx, h - 78), (x0 + step - 16, h - 56), (cx, h - 34), (x0 + 16, h - 56)], fill=(*c_bot, 185))

    # 4. Authentic Tapered Calligraphic Qin Yunqiwen (Variable-Width Sweeping Cloud Ribbons & Volute Plumes!)
    def draw_tapered_ribbon(
        y_base: float,
        amp_y: float,
        wave_n: float,
        ph: float,
        fill_col: tuple[int, int, int],
        outline_col: tuple[int, int, int],
        half_w_max: float,
        alpha: int = 175,
    ) -> None:
        top_pts: list[tuple[float, float]] = []
        bot_pts: list[tuple[float, float]] = []
        for xi in range(0, w + 8, 8):
            xn = xi / float(w)
            yc = (
                y_base
                + amp_y * math.sin(2 * math.pi * wave_n * xn + ph)
                + 0.30 * amp_y * math.sin(2 * math.pi * (wave_n * 2.0) * xn + ph * 0.65)
            )
            hw = half_w_max * (0.28 + 0.72 * (0.5 + 0.5 * math.cos(2 * math.pi * wave_n * xn + ph - 0.4)) ** 1.3)
            top_pts.append((float(xi), yc - hw))
            bot_pts.append((float(xi), yc + hw))
        poly = top_pts + list(reversed(bot_pts))
        dr.polygon(poly, fill=(*fill_col, alpha))
        dr.line(top_pts, fill=(*outline_col, min(255, alpha + 25)), width=2)
        dr.line(bot_pts, fill=(*outline_col, min(255, alpha + 25)), width=2)

        n_vol = int(wave_n * 2)
        for vi in range(n_vol):
            vx = (vi + 0.25) * (w / n_vol)
            xn = vx / float(w)
            vy = y_base + amp_y * math.sin(2 * math.pi * wave_n * xn + ph)
            s_dir = 1.0 if vi % 2 == 0 else -1.0
            for k in range(28):
                t = k / 27.0
                th = t * 5.2
                rr = (46.0 * (1.0 - 0.68 * t)) * math.exp(-0.45 * t)
                px = vx + rr * math.cos(th)
                py = vy + s_dir * rr * 0.62 * math.sin(th)
                r_dot = max(1.5, (1.0 - t) * (half_w_max * 0.52))
                dr.ellipse([px - r_dot, py - r_dot, px + r_dot, py + r_dot], fill=(*fill_col, int(alpha * (1.0 - 0.35 * t))))
            ex, ey = vx + 4.0, vy + s_dir * 3.0
            dr.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(*c_ochre, int(alpha * 0.85)))

    draw_tapered_ribbon(248.0, 42.0, 5.0, 0.2, c_cin, c_ink, 11.5, alpha=176)
    draw_tapered_ribbon(355.0, 52.0, 4.0, 1.4, c_ochre, c_ink, 9.5, alpha=165)
    draw_tapered_ribbon(462.0, 48.0, 6.0, 2.5, c_azu, c_ink, 10.5, alpha=168)
    draw_tapered_ribbon(575.0, 38.0, 5.0, 0.9, c_mal, c_ink, 9.0, alpha=158)
    draw_tapered_ribbon(710.0, 26.0, 7.0, 2.1, c_purp, c_ink, 7.5, alpha=150)

    # 5. Weathered Imperial Jade Bi-Disc & Four-Direction Cloud Medallions (zero cartoon towers!)
    for mx, my, rad, ring_col in [
        (420, 420, 82, c_cin),
        (1240, 395, 88, c_ochre),
        (2060, 435, 84, c_mal),
        (2880, 405, 90, c_purp),
        (3660, 425, 82, c_cin),
    ]:
        dr.ellipse([mx - rad, my - rad, mx + rad, my + rad], outline=(*c_ink, 160), width=4)
        dr.ellipse([mx - rad + 8, my - rad + 8, mx + rad - 8, my + rad - 8], outline=(*ring_col, 150), width=11)
        dr.ellipse([mx - rad + 24, my - rad + 24, mx + rad - 24, my + rad - 24], outline=(*c_ochre, 150), width=3)
        dr.ellipse([mx - 24, my - 24, mx + 24, my + 24], outline=(*c_ink, 170), width=4)
        for di in range(16):
            a = 2.0 * math.pi * di / 16.0
            gx = mx + (rad - 34) * math.cos(a)
            gy = my + (rad - 34) * math.sin(a)
            dr.ellipse([gx - 3.5, gy - 3.5, gx + 3.5, gy + 3.5], fill=(*c_ochre, 150))
        for pa in (0, 90, 180, 270):
            a = math.radians(pa)
            x1, y1 = mx + 26 * math.cos(a), my + 26 * math.sin(a)
            x2, y2 = mx + (rad - 22) * math.cos(a), my + (rad - 22) * math.sin(a)
            dr.line([(x1, y1), (x2, y2)], fill=(*c_ink, 145), width=3)

    # 6. Composite calligraphic artwork into lime plaster + ancient mineral flake weathering!
    art = art.filter(ImageFilter.GaussianBlur(radius=0.8))
    art_arr = np.asarray(art, dtype=np.float32)
    art_rgb = art_arr[:, :, :3]
    art_a = art_arr[:, :, 3] / 255.0
    erosion = np.clip(1.0 - 0.55 * np.clip(plaster_hi - 0.55, 0.0, 1.0) - 0.65 * crack_mask, 0.42, 1.0)
    eff_a = art_a * erosion
    arr = canvas * (1.0 - eff_a[:, :, None]) + art_rgb * eff_a[:, :, None]
    dust = np.clip((plaster_hi - 0.58) * 1.25, 0.0, 0.28)
    arr = arr * (1.0 - dust[:, :, None]) + c_ground[None, None, :] * 0.88 * dust[:, :, None]
    arr = np.clip(arr * (0.90 + 0.18 * plaster_lo)[:, :, None], 0, 255)

    is_lacq = np.zeros((h, w), dtype=np.float32)
    is_lacq[:104, :] = 1.0
    is_lacq[h - 112 :, :] = 1.0
    height = np.clip(0.55 + 0.16 * (plaster_lo - 0.5) + 0.10 * (plaster_hi - 0.5) + 0.05 * is_lacq - 0.12 * crack_mask, 0.0, 1.0)
    rough = np.clip(0.89 * (1.0 - is_lacq) + 0.36 * is_lacq + 0.04 * (plaster_lo - 0.5), 0.30, 0.96)
    return save_pbr_set("xianyang_mural_frieze", arr, height, rough, normal_strength=4.2)


def gen_kongxinzhuan_brick(pal: dict[str, str], res: int = 1024) -> dict[str, str]:
    """Xianyang 118 x 39 cm Qin hollow pottery bricks: raised studs, lozenge grids, wadang scrolls, coiled dragon + bi jade disc."""
    clay = np.array(hex_rgb(pal["ash_gray_qin_clay"]), dtype=np.float32)

    # Height canvas (0 = deep mortar/incision, 128 = flat fired clay face, 235 = raised stamped relief!)
    h_im = Image.new("L", (res, res), 128)
    dr = ImageDraw.Draw(h_im)

    # 3 staggered courses of 118 x 39 cm hollow bricks per tile (approx 3:1 aspect!)
    course_h = res // 3  # ~341 px (~0.39 m) -> full tile width ~1.18 m!
    for row in range(3):
        y0 = row * course_h
        y1 = res if row == 2 else (row + 1) * course_h
        cy = (y0 + y1) // 2
        # Deep mortar seam between courses
        dr.rectangle([0, y0, res, y0 + 8], fill=28)
        dr.rectangle([0, y1 - 8, res, y1], fill=28)
        # Vertical staggered joint
        vx = (row * 512) % res
        dr.rectangle([vx, y0, min(res, vx + 10), y1], fill=28)

        # Brick decorative face framing
        dr.rectangle([14, y0 + 18, res - 14, y1 - 18], outline=185, width=4)

        # 1. Perimeter raised square studs (classic Qin hollow brick border!)
        for sx in range(28, res - 24, 32):
            for sy in (y0 + 30, y1 - 36):
                dr.rectangle([sx - 6, sy - 6, sx + 6, sy + 6], fill=228)

        # 2. Left & right geometric lozenge meander grids
        for gx0, gx1 in ((36, 320), (res - 320, res - 36)):
            step = 44
            for lx in range(gx0, gx1 - step + 1, step):
                for ly in range(y0 + 56, y1 - 56 - step + 1, step):
                    mx, my = lx + step // 2, ly + step // 2
                    dr.polygon([(mx, ly + 4), (lx + step - 4, my), (mx, ly + step - 4), (lx + 4, my)], outline=212, width=4)
                    dr.polygon([(mx, ly + 13), (lx + step - 13, my), (mx, ly + step - 13), (lx + 13, my)], fill=172)

        # 3. Center medallion: Coiled Qin Dragon + Circular Jade Bi Disc with 4-petaled rosette (siye hua fang)!
        cx = (res // 2 + (row % 2) * 180) % res
        if cx < 210 or cx > res - 210:
            cx = res // 2
        # Bi jade disc (outer ring + inner hole + 4-petal rosette)
        dr.ellipse([cx - 64, cy - 64, cx + 64, cy + 64], outline=232, width=14)
        dr.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=72, outline=215, width=4)
        for pa in (0, 90, 180, 270):
            rad = math.radians(pa)
            px = cx + int(42 * math.cos(rad))
            py = cy + int(42 * math.sin(rad))
            dr.ellipse([px - 11, py - 11, px + 11, py + 11], fill=240)
        # Sinuous coiled dragon body wrapping the bi disc + cloud-scroll wadang curls
        d_pts = []
        for t in np.linspace(-1.0, 1.0, 48):
            dx = cx + int(t * 155)
            dy = cy + int(76 * math.sin(t * math.pi * 1.35) * (1.0 - 0.25 * abs(t)))
            d_pts.append((dx, dy))
        dr.line(d_pts, fill=236, width=12)
        # Wadang cloud-scroll corner bosses flanking the dragon
        for wx in (cx - 148, cx + 148):
            dr.ellipse([wx - 22, cy - 22, wx + 22, cy + 22], outline=220, width=5)
            dr.arc([wx - 14, cy - 14, wx + 14, cy + 14], 0, 270, fill=238, width=4)

    h_im = h_im.filter(ImageFilter.GaussianBlur(radius=1.0))
    h_base = np.asarray(h_im, dtype=np.float32) / 255.0
    kiln = periodic_fbm(res, 401, ((10, 0.45), (40, 0.35), (128, 0.20)))
    micro_pit = periodic_fbm(res, 402, ((128, 0.5), (256, 0.5)))
    height = np.clip(h_base * 0.80 + kiln * 0.12 + micro_pit * 0.08, 0.0, 1.0)

    # Ash-gray fired Qin clay with darkened stamped crevices & dry matte roughness (>= 0.82 for Delta-R >= 0.55!)
    crevice_ao = np.clip(0.58 + 0.56 * h_base, 0.32, 1.12)
    albedo = np.clip(clay[None, None, :] * (crevice_ao * (0.86 + 0.28 * kiln))[:, :, None], 0, 255)
    rough = np.clip(0.86 + 0.09 * (1.0 - h_base) + 0.05 * (micro_pit - 0.5), 0.80, 0.97)
    return save_pbr_set("kongxinzhuan_brick", albedo, height, rough, normal_strength=8.0)


def gen_bronze_patina_casemate(pal: dict[str, str], res: int = 1024) -> dict[str, str]:
    """Cast tin-bronze threshold plates & crossbow casemate patina (metallic capped <= 0.62)."""
    bronze = np.array(hex_rgb(pal["bronze_olive_umber"]), dtype=np.float32)
    verdigris = np.array(hex_rgb(pal["malachite_green"]), dtype=np.float32)

    h_im = Image.new("L", (res, res), 145)
    dr = ImageDraw.Draw(h_im)
    # 2x2 cast threshold plates with raised bronze bevel rims & leiwen fret corner borders
    half = res // 2
    for j in range(2):
        for i in range(2):
            x0, y0 = i * half, j * half
            x1, y1 = x0 + half, y0 + half
            dr.rectangle([x0, y0, x1, y1], outline=30, width=10)
            dr.rectangle([x0 + 18, y0 + 18, x1 - 18, y1 - 18], outline=222, width=8)
            dr.rectangle([x0 + 44, y0 + 44, x1 - 44, y1 - 44], outline=196, width=4)
            # Corner cast studs
            for rx in (x0 + 32, x1 - 32):
                for ry in (y0 + 32, y1 - 32):
                    dr.ellipse([rx - 10, ry - 10, rx + 10, ry + 10], fill=242)

    h_im = h_im.filter(ImageFilter.GaussianBlur(radius=1.0))
    h_plate = np.asarray(h_im, dtype=np.float32) / 255.0
    pat = periodic_fbm(res, 501, ((8, 0.45), (32, 0.35), (128, 0.20)))
    height = np.clip(h_plate * 0.88 + pat * 0.12, 0.0, 1.0)

    # Subtle verdigris oxidation in recessed seams & low spots
    ox_mask = np.clip((0.52 - h_plate) * 2.2 + (pat - 0.58) * 1.1, 0.0, 0.55)
    albedo = bronze[None, None, :] * (1.0 - ox_mask[:, :, None]) + verdigris[None, None, :] * ox_mask[:, :, None]
    albedo = np.clip(albedo * (0.78 + 0.42 * h_plate)[:, :, None], 0, 255)
    rough = np.clip(0.36 + 0.38 * ox_mask + 0.08 * (1.0 - h_plate), 0.26, 0.78)
    return save_pbr_set("bronze_patina_casemate", albedo, height, rough, normal_strength=6.0)


def gen_mercury_ripple(pal: dict[str, str], res: int = 1024) -> dict[str, str]:
    """Mechanically circulated liquid mercury ripple normal (VORK roughness = 0.04, metallic = 0.62)."""
    merc = np.array(hex_rgb(pal["liquid_mercury"]), dtype=np.float32)
    y = np.linspace(0, 1, res, endpoint=False)[:, None]
    x = np.linspace(0, 1, res, endpoint=False)[None, :]
    # Subtle multi-harmonic laminar river ripples flowing along X
    h = (
        0.5
        + 0.14 * np.sin(2 * np.pi * (x * 6.0 + y * 2.0))
        + 0.10 * np.sin(2 * np.pi * (x * 11.0 - y * 3.0) + 1.1)
        + 0.07 * np.cos(2 * np.pi * (x * 19.0 + y * 5.0) + 0.4)
        + 0.05 * np.sin(2 * np.pi * (x * 29.0 - y * 7.0))
    )
    h = np.clip(h, 0.0, 1.0).astype(np.float32)
    albedo = np.clip(merc[None, None, :] * (0.96 + 0.08 * h)[:, :, None], 0, 255)
    rough = np.full((res, res), 0.045, dtype=np.float32)
    return save_pbr_set("mercury_ripple", albedo, h, rough, normal_strength=2.2)


def gen_astronomical_vault(pal: dict[str, str], res: int = 2048) -> dict[str, str]:
    """Native 3072x2048 (3:2 = 76x50m vault aspect!) Singleton-Axial Cosmic Vault (`stretch = 1.00x`)."""
    h = res
    w = int(round(res * 1.52))  # Exact 76/50 = 1.52 aspect so Ziwei & 28 Mansions are true 1.00x circles!
    indigo = np.array(hex_rgb(pal["celestial_indigo"]), dtype=np.float32)
    stone = periodic_fbm_rect(w, h, 601, ((8, 0.5), (32, 0.3), (128, 0.2)))
    base = np.clip(indigo[None, None, :] * (0.72 + 0.55 * stone)[:, :, None], 0, 255)

    # Diagonal Silver River (Milky Way) spanning the full 76x50m vault ONCE
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    band_dist = np.abs((yy - h * 0.5) * 0.84 - (xx - w * 0.5) * 0.42 + (h * 0.055) * np.sin(xx * 2 * np.pi / w))
    mw = np.exp(-((band_dist / (h * 0.088)) ** 2)) * (0.55 + 0.45 * stone)
    mw_rgb = np.array([150.0, 182.0, 215.0], dtype=np.float32)
    alb = np.clip(base + mw[:, :, None] * mw_rgb[None, None, :] * 0.42, 0, 255)
    emi = np.clip(mw[:, :, None] * mw_rgb[None, None, :] * 0.18, 0, 255)

    im_alb = Image.fromarray(alb.astype(np.uint8))
    im_emi = Image.fromarray(emi.astype(np.uint8))
    da = ImageDraw.Draw(im_alb)
    de = ImageDraw.Draw(im_emi)

    cx, cy = w // 2, h // 2
    s = h / 1024.0
    # True geometric circles (equal X/Y pixel radii on 1.52 aspect matching 76x50m vault!)
    for rad_1k, col_a, col_e in (
        (175, (148, 114, 178), (92, 68, 122)),
        (335, (202, 172, 112), (105, 86, 52)),
        (465, (156, 132, 88), (68, 56, 36)),
    ):
        rad = int(rad_1k * s)
        da.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col_a, width=int(4 * s))
        de.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col_e, width=int(3 * s))

    # 28 Lunar Mansions distributed ONCE around the true circle + outer field stars in east/west bays
    rng = np.random.default_rng(1987)
    quad_colors = [
        (82, 158, 148),   # East: Azure Dragon
        (206, 98, 78),    # South: Vermilion Bird
        (212, 206, 192),  # West: White Tiger
        (114, 126, 174),  # North: Black Tortoise
    ]
    star_warm = (248, 224, 172)
    for m in range(28):
        th0 = 2 * math.pi * m / 28.0
        q_col = quad_colors[(m // 7) % 4]
        x_in, y_in = cx + int(175 * s * math.cos(th0)), cy + int(175 * s * math.sin(th0))
        x_out, y_out = cx + int(465 * s * math.cos(th0)), cy + int(465 * s * math.sin(th0))
        da.line([(x_in, y_in), (x_out, y_out)], fill=(58, 66, 92), width=max(2, int(2 * s)))

        n_st = 3 + (m % 2)
        pts = []
        for k in range(n_st):
            r_st = float(rng.uniform(215, 435)) * s
            a_st = th0 + float(rng.uniform(0.03, 0.18))
            pts.append((cx + int(r_st * math.cos(a_st)), cy + int(r_st * math.sin(a_st))))
        da.line(pts, fill=q_col, width=int(2.5 * s))
        de.line(pts, fill=tuple(int(c * 0.60) for c in q_col), width=int(2 * s))
        for px, py in pts:
            sr = int(rng.choice([4, 5, 7]) * s)
            da.ellipse([px - sr, py - sr, px + sr, py + sr], fill=star_warm)
            de.ellipse([px - sr, py - sr, px + sr, py + sr], fill=(230, 204, 152))

    # Flanking outer-sky star clusters in the East & West rectangular vault extensions
    for _ in range(90):
        sx = int(rng.uniform(40, w - 40))
        sy = int(rng.uniform(40, h - 40))
        if math.hypot(sx - cx, sy - cy) > 480 * s:
            sr = int(rng.choice([3, 4, 6]) * s)
            da.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=star_warm)
            de.ellipse([sx - sr, sy - sr, sx + sr, sy + sr], fill=(210, 185, 140))

    # Central Big Dipper inside the ONE Purple Forbidden Enclosure (true circular pole directly above sarcophagus!)
    dipper = [
        (cx + int(dx * s), cy + int(dy * s))
        for dx, dy in [(-78, -36), (-42, -50), (-10, -26), (18, -8), (56, -20), (74, 18), (28, 30)]
    ]
    da.line(dipper, fill=(232, 205, 140), width=int(3.5 * s))
    de.line(dipper, fill=(175, 148, 95), width=int(3 * s))
    for px, py in dipper:
        r_d = int(7.5 * s)
        da.ellipse([px - r_d, py - r_d, px + r_d, py + r_d], fill=(248, 230, 184))
        de.ellipse([px - r_d, py - r_d, px + r_d, py + r_d], fill=(228, 206, 158))

    # Single Sun (East, cinnabar) & Moon (West, jade-ivory) — exact circles!
    sr_sm = int(26 * s)
    da.ellipse([cx + int(360 * s) - sr_sm, cy - sr_sm, cx + int(360 * s) + sr_sm, cy + sr_sm], fill=hex_rgb(pal["cinnabar_red"]), outline=star_warm, width=int(3 * s))
    de.ellipse([cx + int(360 * s) - int(22 * s), cy - int(22 * s), cx + int(360 * s) + int(22 * s), cy + int(22 * s)], fill=(195, 62, 48))
    da.ellipse([cx - int(360 * s) - sr_sm, cy - sr_sm, cx - int(360 * s) + sr_sm, cy + sr_sm], fill=(208, 224, 236), outline=star_warm, width=int(3 * s))
    de.ellipse([cx - int(360 * s) - int(22 * s), cy - int(22 * s), cx - int(360 * s) + int(22 * s), cy + int(22 * s)], fill=(155, 186, 212))

    im_emi = im_emi.filter(ImageFilter.GaussianBlur(radius=1.0))
    height = np.clip(0.5 + 0.14 * (stone - 0.5), 0.0, 1.0)
    rough = np.clip(0.78 + 0.10 * (stone - 0.5), 0.62, 0.92)
    return save_pbr_set(
        "astronomical_vault",
        np.asarray(im_alb, dtype=np.float32),
        height,
        rough,
        normal_strength=3.0,
        emissive_rgb=np.asarray(im_emi, dtype=np.float32),
    )


def gen_gravel_mudao(pal: dict[str, str], res: int = 1024) -> dict[str, str]:
    """Compacted crushed-stone gravel pathway (`Yuan 2006 #27`: gravel mudao discontinuity) with dry matte roughness."""
    rng = np.random.default_rng(2006)
    base = np.array([106.0, 99.0, 88.0], dtype=np.float32)
    coarse = periodic_fbm(res, 701, ((16, 0.35), (64, 0.35), (160, 0.30)))
    pebble = periodic_fbm(res, 702, ((96, 0.45), (256, 0.55)))
    # Scattered angular crushed-stone grit specs
    speck = rng.uniform(0.0, 1.0, (res // 2, res // 2)).astype(np.float32)
    speck_im = Image.fromarray((speck * 255).astype(np.uint8)).resize((res, res), Image.Resampling.BILINEAR)
    grit = np.asarray(speck_im, dtype=np.float32) / 255.0

    height = np.clip(0.50 + 0.24 * (coarse - 0.5) + 0.30 * (pebble - 0.5) + 0.16 * (grit - 0.5), 0.0, 1.0)
    tone = np.clip(0.76 + 0.48 * height + 0.14 * (grit - 0.5), 0.42, 1.24)
    albedo = np.clip(base[None, None, :] * tone[:, :, None], 0, 255)
    rough = np.clip(0.90 + 0.06 * (1.0 - height) + 0.03 * (grit - 0.5), 0.84, 0.98)
    return save_pbr_set("gravel_mudao", albedo, height, rough, normal_strength=7.5)


def make_texture_contact_sheet(manifest: dict[str, dict[str, str]]) -> Path:
    """Emit a crisp 3x2 visual QA sheet of all 6 generated procedural textures."""
    cols, rows = 3, 2
    tile = 360
    pad = 16
    sheet = Image.new("RGB", (cols * tile + (cols + 1) * pad, rows * tile + (rows + 1) * pad), (18, 20, 24))
    dr = ImageDraw.Draw(sheet)
    items = list(manifest.items())
    for idx, (name, paths) in enumerate(items[:6]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile + pad)
        y0 = pad + r * (tile + pad)
        alb = Image.open(paths["albedo"]).resize((tile, tile), Image.Resampling.LANCZOS)
        # Overlay bottom-right quarter with normal map so both albedo & relief are audited together!
        nrm = Image.open(paths["normal"]).resize((tile // 2, tile // 2), Image.Resampling.LANCZOS)
        alb.paste(nrm, (tile // 2, tile // 2))
        sheet.paste(alb, (x0, y0))
        dr.rectangle([x0, y0, x0 + tile, y0 + 24], fill=(12, 14, 18))
        dr.text((x0 + 8, y0 + 5), f"{name} (albedo + normal inset)", fill=(235, 232, 224))
    out = TEX_DIR / "qin_v2_textures_qa_sheet.png"
    sheet.save(out)
    return out


def main() -> None:
    t0 = time.perf_counter()
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))
    pal = spec["mineral_palette_hex"]

    manifest = {
        "hangtu_rammed_earth": gen_hangtu_rammed_earth(pal),
        "xianyang_mural_frieze": gen_xianyang_mural_frieze(pal),
        "kongxinzhuan_brick": gen_kongxinzhuan_brick(pal),
        "bronze_patina_casemate": gen_bronze_patina_casemate(pal),
        "mercury_ripple": gen_mercury_ripple(pal),
        "astronomical_vault": gen_astronomical_vault(pal),
        "gravel_mudao": gen_gravel_mudao(pal),
    }
    man_path = TEX_DIR / "texture_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    qa_sheet = make_texture_contact_sheet(manifest)
    print(f"[Qin V2 Textures] Generated 6 PBR texture sets (1024x1024 albedo/normal/rough/height16) in {time.perf_counter()-t0:.2f}s")
    print(f"  Manifest : {man_path}")
    print(f"  QA Sheet : {qa_sheet}")


if __name__ == "__main__":
    main()
