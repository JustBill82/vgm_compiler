"""Step 6 (Qin Tomb V5 Leisurely Pilgrimage) — 60.0 s @ 72 fps C2-Smooth Camera Spline,
PoV Frustum Analyzer & Expanded First-Dynasty Mathematical Score Compiler.

Upgrades over V3/V4:
  1. Leisurely 60.0 s pilgrimage @ 72 fps (4,320 frames) with 6.5–8.0 s POI dwell plateaus
     (subtle 0.10–0.18 m/s living creeping dolly during every hold so narration breathes!).
  2. Decoupled globally-C2 eye CubicSpline + spherical (yaw, pitch) C2 minimum-jerk gaze
     channels with 0.80–0.85 s early pitch-lead anticipation into arrivals — eliminating
     robotic tripod-head stop-and-tilt corners on the ceiling look-up and sarcophagus descent.
  3. Expanded 60.0 s (54 beats @ 54 BPM) mournful First-Dynasty imperial chamber score in
     D Yu pentatonic minor: Se (25-string silk zither), Xun (clay vessel flute), Xiao breath
     flute, resonant subterranean modal vault winds, Guzheng, dual-tone Bianzhong bronze bells,
     and Bianqing stone chimes driven directly by camera PoV frustum telemetry.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

STOPMO_ROOT = Path("/home/bill/Documents/Projects/stopmo_studio")
if str(STOPMO_ROOT) not in sys.path:
    sys.path.insert(0, str(STOPMO_ROOT))

from studio import manifold as M
from studio import score as S

SUB_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = SUB_ROOT / "walkthrough"

FPS = 72
DURATION_SEC = 60.0
NUM_FRAMES = int(round(DURATION_SEC * FPS))  # 4,320 frames
BPM = 54.0  # Stately, mournful museum-ritual tempo (1 beat = 1.111 s -> 54.0 beats)
LENS_MM = 24.0
SENSOR_W = 36.0
SENSOR_H = 20.25  # 16:9 landscape 1920x1080


# ============================================================================
# 1. Globally-C2 Eye Spline + Spherical Gaze with 0.80s Pitch Anticipation
# ============================================================================

# Eye-position waypoints (t_sec, (x, y, z)_bl, act_label)
# Monotone PchipInterpolator + zero-phase 0.75 s Hann C2 filter: ZERO overshoot,
# true leisurely museum stroll (max speed <= 1.8 m/s everywhere), and gentle
# 0.11-0.30 m/s living creeping dolly throughout every 6.5-7.5 s POI dwell!
EYE_WAYPOINTS: list[tuple[float, tuple[float, float, float], str]] = [
    (0.0,  (53.5,  0.00, 3.80), "act1_mudao_tunnel_entry"),
    (6.0,  (42.8,  0.30, 2.30), "act1_mudao_mural_descent"),
    (10.8, (33.2,  2.25, 2.18), "act2_crossbow_casemate_arrive"),
    (17.2, (31.4,  2.30, 2.18), "act2_crossbow_casemate_dwell"),
    (21.5, (28.8, -0.55, 2.22), "act3_mercury_bridge_arrive"),
    (28.5, (22.8, -1.05, 2.22), "act3_k0007_crane_dwell"),
    (33.0, (14.8, -1.60, 2.02), "act4_xianyang_fresco_arrive"),
    (40.0, (12.4, -2.10, 1.92), "act4_xianyang_fresco_dwell"),
    (43.5, (10.2, -2.45, 1.86), "act5_ziwei_vault_arrive"),
    (50.5, ( 9.3, -2.58, 1.88), "act5_ziwei_vault_dwell"),
    (53.5, ( 8.7, -2.60, 2.00), "act6_sarcophagus_arrive"),
    (60.0, ( 8.0, -2.60, 2.06), "act6_sarcophagus_reverence_hold"),
]


def _min_jerk(u: float) -> float:
    """C2-continuous minimum-jerk quintic easing (0 velocity & 0 acceleration at endpoints)."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def _dir_to_yaw_pitch(eye: np.ndarray, tgt: tuple[float, float, float]) -> tuple[float, float]:
    d = np.array(tgt, dtype=np.float64) - eye
    horiz = max(1e-6, math.hypot(d[0], d[1]))
    yaw = math.atan2(d[1], d[0])
    pitch = math.atan2(d[2], horiz)
    return yaw, pitch


def build_c2_camera_evaluators() -> tuple[PchipInterpolator, list[tuple[float, float, float, float, float, float]]]:
    """Build monotone eye interpolator and unwrapped spherical gaze schedule with early pitch overlap."""
    ts = np.array([w[0] for w in EYE_WAYPOINTS], dtype=np.float64)
    pts = np.array([w[1] for w in EYE_WAYPOINTS], dtype=np.float64)
    eye_interp = PchipInterpolator(ts, pts, axis=0)

    # Gaze schedule: pitch-up (Act IV -> V) starts at t = 39.15 s (0.85 s BEFORE horizontal dwell ends!)
    # and pitch-down (Act V -> VI) starts at t = 49.70 s (0.80 s BEFORE zenith dwell ends!),
    # overlapping smoothly with the creeping dolly so there are ZERO robotic tripod-head corners!
    raw_gaze_stops: list[tuple[float, tuple[float, float, float]]] = [
        (0.0,  (38.0,  0.0,  2.45)),  # Down buried timber-coffered mudao toward glowing bronze gate
        (6.0,  (35.0,  1.5,  2.15)),  # Stepping through bronze gate, anticipating north crossbow embrasure
        (10.8, (38.05, 6.2,  1.88)),  # Unobstructed 3/4 view INTO north crossbow casemate (trigger, stock & recurve prod!)
        (16.8, (38.05, 6.2,  1.82)),  # Lingering 6.5 s dwell admiring outward-aimed crossbow mechanism
        (21.2, (22.5, -6.5,  0.35)),  # Looking down into rippled Eastern Sea of Mercury & matte bricks
        (25.2, (15.4, -5.8,  1.30)),  # Smoothly finding sculpted Pit K0007 cast-bronze crane
        (28.2, (14.8, -5.6,  1.38)),  # Lingering on crane & riverbank bricks
        (33.0, ( 6.5, 23.4,  5.20)),  # Panning smoothly across flush Xianyang mineral fresco scroll
        (39.15, (-9.0, 23.4, 5.20)),  # End of north fresco pan -> EARLY 0.85s pitch-up anticipation begins!
        (43.3, (-4.0,  1.3, 15.65)),  # Unobstructed central Ziwei Enclosure & 7 Big Dipper pearls!
        (49.7, (-4.0, -0.7, 15.65)),  # Gentle zenith drift across Dipper -> EARLY 0.80s pitch-down begins!
        (53.4, (-4.0,  0.0,  3.68)),  # Smooth celestial-to-earth descent onto Imperial Sarcophagus
        (60.0, (-4.0,  0.0,  3.50)),  # Reverent stillness framing sarcophagus, ding & sealed shimen doors
    ]

    t_g = np.array([g[0] for g in raw_gaze_stops], dtype=np.float64)
    yaws: list[float] = []
    pitches: list[float] = []
    for t_val, tgt in raw_gaze_stops:
        eye_p = eye_interp(t_val)
        y_rad, p_rad = _dir_to_yaw_pitch(eye_p, tgt)
        yaws.append(y_rad)
        pitches.append(p_rad)

    yaws_unwrapped = np.unwrap(np.array(yaws, dtype=np.float64))
    pitches_arr = np.array(pitches, dtype=np.float64)

    gaze_segments: list[tuple[float, float, float, float, float, float]] = []
    for i in range(len(t_g) - 1):
        gaze_segments.append((
            float(t_g[i]),
            float(t_g[i + 1]),
            float(yaws_unwrapped[i]),
            float(yaws_unwrapped[i + 1]),
            float(pitches_arr[i]),
            float(pitches_arr[i + 1]),
        ))
    return eye_interp, gaze_segments


_EYE_SPLINE, _GAZE_SEGMENTS = build_c2_camera_evaluators()


def _eval_gaze_channel(t: float, segs: list[tuple[float, float, float, float, float, float]]) -> tuple[float, float]:
    """Evaluate C2-continuous spherical (yaw, pitch) per segment."""
    for t0, t1, y0, y1, p0, p1 in segs:
        if t <= t1:
            u = (t - t0) / max(1e-6, (t1 - t0))
            s = _min_jerk(u)
            return y0 + (y1 - y0) * s, p0 + (p1 - p0) * s
    _, _, _, y1, _, p1 = segs[-1]
    return y1, p1


def _act_for_time(t: float) -> str:
    for i in range(len(EYE_WAYPOINTS) - 1):
        t0, _, lbl0 = EYE_WAYPOINTS[i]
        t1, _, lbl1 = EYE_WAYPOINTS[i + 1]
        if t <= t1:
            return lbl0 if (t - t0) < 0.5 * (t1 - t0) else lbl1
    return EYE_WAYPOINTS[-1][2]


def generate_c2_trajectory() -> tuple[np.ndarray, np.ndarray, list[str], dict[str, float]]:
    """Sample all 4,320 frames @ 72 fps with strictly-C2 filtered eye & spherical gaze (zero overshoot!)."""
    ts = np.arange(NUM_FRAMES, dtype=np.float64) / float(FPS)
    dt = 1.0 / float(FPS)
    raw_eyes = _EYE_SPLINE(ts)

    # Zero-phase Hann C2 smoothing on eye positions (half-window = 0.75 s = 54 frames) eliminates all
    # waypoint acceleration kinks without any CubicSpline overshoot!
    eye_hw = int(round(0.75 * FPS))
    eye_win = np.hanning(2 * eye_hw + 1)
    eye_win /= np.sum(eye_win)
    eyes = np.zeros_like(raw_eyes)
    for ax in range(3):
        eyes[:, ax] = np.convolve(np.pad(raw_eyes[:, ax], (eye_hw, eye_hw), mode="edge"), eye_win, mode="valid")

    # Subtle grounded walking breath (+/- 1.0 cm only while strolling > 0.6 m/s; vanishes during dwells)
    vx = np.gradient(eyes[:, 0], dt)
    vy = np.gradient(eyes[:, 1], dt)
    speed_xy = np.hypot(vx, vy)
    breath_amp = 0.010 * np.clip((speed_xy - 0.50) / 1.2, 0.0, 1.0)
    eyes[:, 2] += breath_amp * np.sin(2.0 * math.pi * 0.65 * ts)

    raw_yaw = np.zeros(NUM_FRAMES, dtype=np.float64)
    raw_pitch = np.zeros(NUM_FRAMES, dtype=np.float64)
    for k, t in enumerate(ts):
        raw_yaw[k], raw_pitch[k] = _eval_gaze_channel(float(t), _GAZE_SEGMENTS)

    # Zero-phase Hann C2 smoothing on spherical gaze (half-window = 0.75 s = 54 frames) melts every
    # yaw/pitch transition into a single buttery cinema-crane sweep with zero tripod-head corners!
    half_w = int(round(0.75 * FPS))
    win = np.hanning(2 * half_w + 1)
    win /= np.sum(win)
    yaw_smooth = np.convolve(np.pad(raw_yaw, (half_w, half_w), mode="edge"), win, mode="valid")
    pitch_smooth = np.convolve(np.pad(raw_pitch, (half_w, half_w), mode="edge"), win, mode="valid")

    focus_d = 18.0
    dx = focus_d * np.cos(pitch_smooth) * np.cos(yaw_smooth)
    dy = focus_d * np.cos(pitch_smooth) * np.sin(yaw_smooth)
    dz = focus_d * np.sin(pitch_smooth)
    targets = eyes + np.stack([dx, dy, dz], axis=1)

    acts = [_act_for_time(float(t)) for t in ts]

    yaw_vel_dps = np.degrees(np.gradient(yaw_smooth, dt))
    pitch_vel_dps = np.degrees(np.gradient(pitch_smooth, dt))
    yaw_acc_dps2 = np.degrees(np.gradient(np.gradient(yaw_smooth, dt), dt))
    pitch_acc_dps2 = np.degrees(np.gradient(np.gradient(pitch_smooth, dt), dt))

    m_up = (ts >= 39.2) & (ts <= 43.3)
    m_dn = (ts >= 49.7) & (ts <= 53.4)
    kin_metrics = {
        "max_eye_speed_mps": round(float(np.max(speed_xy)), 3),
        "median_crossbow_dwell_mps": round(float(np.median(speed_xy[(ts >= 11.0) & (ts <= 15.5)])), 3),
        "median_ziwei_dwell_mps": round(float(np.median(speed_xy[(ts >= 44.5) & (ts <= 49.5)])), 3),
        "median_sarc_dwell_mps": round(float(np.median(speed_xy[(ts >= 54.5) & (ts <= 59.0)])), 3),
        "max_yaw_vel_dps": round(float(np.max(np.abs(yaw_vel_dps))), 2),
        "max_pitch_vel_dps": round(float(np.max(np.abs(pitch_vel_dps))), 2),
        "max_yaw_acc_dps2": round(float(np.max(np.abs(yaw_acc_dps2))), 2),
        "max_pitch_acc_dps2": round(float(np.max(np.abs(pitch_acc_dps2))), 2),
        "pitch_up_overlap_dolly_mps": round(float(np.mean(speed_xy[m_up])), 3),
        "pitch_down_overlap_dolly_mps": round(float(np.mean(speed_xy[m_dn])), 3),
    }
    return eyes, targets, acts, kin_metrics


# ============================================================================
# 2. Mathematical Object Catalog & Exact Camera Frustum Projection
# ============================================================================

@dataclass(frozen=True)
class TombObjectSpec:
    id: str
    pos_bl: tuple[float, float, float]
    radius_m: float
    instrument: str              # "guzheng" | "bianzhong" | "bianqing" | "xun_se"
    math_ratio: tuple[int, int]  # Structural ratio governing harmonic interval / subdivision
    motif_pcs: tuple[int, ...]   # D Yu pentatonic pitch classes (D=2, F=5, G=7, A=9, C=0, E=4)
    octave: int
    role: str


TOMB_OBJECTS: list[TombObjectSpec] = [
    TombObjectSpec("east_ramp_hangtu", (56.0, 0.0, 3.2), 14.0, "guzheng", (8, 1), (2, 5, 7, 9), 4, "Buried timber-coffered mudao tunnel"),
    TombObjectSpec("east_crossbow_north", (38.05, 6.2, 1.8), 4.8, "bianzhong", (4, 3), (2, 9, 5), 3, "Anchored bronze crossbow casemate N"),
    TombObjectSpec("east_crossbow_south", (38.05, -6.2, 1.8), 4.8, "bianzhong", (4, 3), (2, 9, 7), 3, "Anchored bronze crossbow casemate S"),
    TombObjectSpec("bronze_threshold_east", (40.0, 0.0, 0.2), 6.0, "bianzhong", (3, 2), (2, 9), 2, "Cast tin-bronze gate threshold"),
    TombObjectSpec("kongxinzhuan_bridge", (25.5, 0.0, 0.45), 9.0, "bianqing", (3, 1), (2, 9, 5, 0), 4, "118x39cm hollow-brick causeway (3:1)"),
    TombObjectSpec("mercury_eastern_sea", (25.0, -7.0, 0.2), 11.0, "guzheng", (5, 4), (2, 5, 9, 0), 4, "Rippled Eastern Sea mercury"),
    TombObjectSpec("k0007_bronze_crane", (15.2, -5.8, 1.4), 4.0, "bianzhong", (6, 5), (5, 9, 0), 4, "Sculpted Pit K0007 cast-bronze crane"),
    TombObjectSpec("xianyang_mural_scroll", (0.0, 23.4, 5.2), 18.0, "guzheng", (6, 1), (2, 4, 5, 9, 0), 4, "Continuous flush Xianyang fresco scroll"),
    TombObjectSpec("renyu_lamp_lamps", (6.5, -5.8, 2.2), 6.0, "xun_se", (2, 1), (2, 5, 7, 9), 4, "1950K bronze dou oil lamps"),
    TombObjectSpec("astronomical_vault_ziwei", (-4.0, 0.0, 15.6), 16.5, "bianqing", (28, 7), (2, 5, 9, 0, 4), 5, "Singleton Ziwei Pole & 28 Mansions (4:1)"),
    TombObjectSpec("imperial_sarcophagus", (-4.0, 0.0, 3.8), 7.8, "bianzhong", (3, 2), (2, 9, 5), 2, "Imperial Bronze & Hipped-Jade Sarcophagus"),
    TombObjectSpec("west_shimen_doors", (-40.2, 0.0, 5.2), 9.0, "bianzhong", (2, 1), (2, 9), 2, "Monumental closed West Gate Shimen doors"),
]


def project_object_to_pov(
    cam_pos: np.ndarray,
    cam_tgt: np.ndarray,
    obj: TombObjectSpec,
) -> dict[str, float]:
    """Project 3D object center into camera NDC [-1, 1] x [-1, 1], computing exact PoV prominence."""
    fwd = cam_tgt - cam_pos
    fwd_n = fwd / max(1e-8, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd_n, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        right = right / np.linalg.norm(right)
    up = np.cross(right, fwd_n)

    rel = np.array(obj.pos_bl, dtype=np.float64) - cam_pos
    z_cam = float(np.dot(rel, fwd_n))
    dist = float(np.linalg.norm(rel))
    if z_cam <= 0.4:
        return {"visible": 0.0, "ndc_x": 0.0, "ndc_y": 0.0, "dist": dist, "weight": 0.0}

    x_cam = float(np.dot(rel, right))
    y_cam = float(np.dot(rel, up))
    tan_hfov = (SENSOR_W * 0.5) / LENS_MM
    tan_vfov = (SENSOR_H * 0.5) / LENS_MM
    ndc_x = x_cam / (z_cam * tan_hfov)
    ndc_y = y_cam / (z_cam * tan_vfov)

    ang_pad = min(0.75, obj.radius_m / max(2.0, z_cam))
    in_x = max(0.0, 1.0 - max(0.0, abs(ndc_x) - ang_pad * 0.5) / (1.0 + ang_pad))
    in_y = max(0.0, 1.0 - max(0.0, abs(ndc_y) - ang_pad * 0.5) / (1.0 + ang_pad))
    dist_falloff = math.exp(-max(0.0, dist - obj.radius_m) / 30.0)
    weight = float(max(0.0, min(1.0, in_x * in_y * dist_falloff)))
    return {
        "visible": 1.0 if weight > 0.12 else 0.0,
        "ndc_x": round(max(-1.0, min(1.0, ndc_x)), 3),
        "ndc_y": round(max(-1.0, min(1.0, ndc_y)), 3),
        "dist": round(dist, 2),
        "weight": round(weight, 3),
    }


# ============================================================================
# 3. Expanded 60.0-Second Mournful First-Dynasty Score Compiler (54 Beats)
# ============================================================================

def synthesize_subterranean_winds_and_dual_bells(
    sr: int,
    duration_sec: float,
    bell_strikes: list[dict[str, float]],
    cam_xs: np.ndarray,
) -> np.ndarray:
    """Synthesize resonant subterranean stone-vault modal winds + Zhou/Qin dual-tone bronze bell partials."""
    n_samp = int(round(duration_sec * sr))
    out = np.zeros((n_samp, 2), dtype=np.float64)
    t = np.arange(n_samp, dtype=np.float64) / sr

    rng = np.random.default_rng(210)
    n_fft = 1 << (n_samp - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_safe = np.maximum(freqs, 1.0)

    modal_freqs = [73.42, 110.0, 146.83, 174.61, 220.0, 293.66, 349.23]
    modal_gains = [0.65, 0.85, 1.00, 0.55, 0.72, 0.40, 0.25]
    modal_bw = [4.5, 5.5, 6.0, 7.0, 8.5, 11.0, 14.0]
    spec_env = 0.22 / np.power(f_safe / 90.0, 0.85)
    spec_env *= 1.0 / (1.0 + (34.0 / f_safe) ** 4)
    spec_env *= 1.0 / (1.0 + (f_safe / 950.0) ** 3)
    for mf, mg, bw in zip(modal_freqs, modal_gains, modal_bw):
        spec_env += mg * np.exp(-0.5 * ((f_safe - mf) / bw) ** 2)

    depth_interp = np.interp(
        np.linspace(0, len(cam_xs) - 1, n_samp),
        np.arange(len(cam_xs)),
        np.clip((64.0 - cam_xs) / 56.0, 0.0, 1.0),
    )
    breath_l = 0.62 + 0.38 * np.sin(2.0 * math.pi * 0.055 * t + 0.3)
    breath_r = 0.62 + 0.38 * np.sin(2.0 * math.pi * 0.049 * t + 1.9)
    fade_in = np.clip(t / 2.5, 0.0, 1.0)
    fade_out = np.clip((duration_sec - t) / 3.2, 0.0, 1.0)

    for ch, breath in ((0, breath_l), (1, breath_r)):
        white = rng.standard_normal(n_samp)
        wn = np.fft.irfft(np.fft.rfft(white, n=n_fft) * spec_env, n=n_fft)[:n_samp]
        wn /= max(1e-6, float(np.std(wn)))
        env = (0.046 + 0.032 * depth_interp) * breath * fade_in * fade_out
        out[:, ch] += wn * env

    for st in bell_strikes:
        t0 = float(st["t_sec"])
        f0 = 440.0 * (2.0 ** ((float(st["midi"]) - 69.0) / 12.0))
        amp = float(st["amp"])
        pan = max(-1.0, min(1.0, float(st["pan"])))
        i0 = int(round(t0 * sr))
        dur = min(7.2, duration_sec - t0)
        if dur <= 0.1 or i0 >= n_samp:
            continue
        n_b = min(n_samp - i0, int(round(dur * sr)))
        tb = np.arange(n_b, dtype=np.float64) / sr
        atk = 1.0 - np.exp(-tb / 0.012)
        sig = (
            1.00 * np.sin(2.0 * math.pi * f0 * tb) * np.exp(-tb / 3.8)
            + 0.34 * np.sin(2.0 * math.pi * (f0 * 1.1892) * tb + 0.4) * np.exp(-tb / 2.3)
            + 0.28 * np.sin(2.0 * math.pi * (f0 * 2.008) * tb + 1.1) * np.exp(-tb / 1.7)
            + 0.14 * np.sin(2.0 * math.pi * (f0 * 2.985) * tb + 0.7) * np.exp(-tb / 0.95)
        ) * atk * amp
        th = (pan + 1.0) * 0.25 * math.pi
        g_l = math.cos(th) * 0.85 + 0.15
        g_r = math.sin(th) * 0.85 + 0.15
        out[i0 : i0 + n_b, 0] += sig * g_l
        out[i0 : i0 + n_b, 1] += sig * g_r

    return out


def build_score_and_telemetry(
    frames_data: list[dict[str, Any]],
    kin_metrics: dict[str, float],
) -> dict[str, Any]:
    """Compile expanded 60.0 s (54 beats @ 54 BPM) StoryManifold + PoV-driven MIDI -> Mastered WAV."""
    grid = M.BeatGrid(bpm=BPM)
    total_beats = grid.t_to_beat(DURATION_SEC)  # 54.0 beats
    mw = S.MidiWriter(ppqn=960)

    tr_se = mw.add_track("Se_Silk_Zither_Subtext", channel=0, program=S.GM_INSTRUMENTS["harp"], pan=58, reverb=98, volume=84)
    tr_xun = mw.add_track("Xun_Clay_Vessel_Flute", channel=1, program=S.GM_INSTRUMENTS["ocarina"], pan=64, reverb=106, volume=78)
    tr_wind = mw.add_track("Xiao_Breath_Wind", channel=2, program=S.GM_INSTRUMENTS["shakuhachi"], pan=70, reverb=114, volume=66)
    tr_guzheng = mw.add_track("Guzheng_PoV_Pluck", channel=3, program=S.GM_INSTRUMENTS["koto"], pan=64, reverb=90, volume=86)
    tr_bells = mw.add_track("Bianzhong_Bronze_Bells", channel=4, program=S.GM_INSTRUMENTS["tubular_bells"], pan=64, reverb=112, volume=86)
    tr_chimes = mw.add_track("Bianqing_Stone_Chimes", channel=5, program=S.GM_INSTRUMENTS["vibraphone"], pan=64, reverb=104, volume=76)

    rng = random.Random(221)  # 221 BCE — Unification of Qin
    bell_strikes: list[dict[str, float]] = []

    # --- A. Expanded 6-Movement Funerary Subtext (54 Beats / 60.0 s in D Yu Pentatonic Minor) ---
    se_bars = [
        # Act I: Buried Mudao Tunnel Descent (0.0 - 9.0 beats / 0 - 10s)
        (0.0,  [38, 45, 50, 53]),  # Dm (open 5th)
        (4.5,  [38, 45, 52, 57]),  # Dsus2
        # Act II: Outward Crossbow Casemate & Bronze Threshold Dwell (9.0 - 18.0 beats / 10 - 20s)
        (9.0,  [36, 43, 50, 55]),  # C(add9)
        (13.5, [33, 40, 45, 52]),  # Am(open)
        # Act III: Eastern Sea of Mercury & Pit K0007 Bronze Crane Dwell (18.0 - 27.0 beats / 20 - 30s)
        (18.0, [38, 45, 53, 57]),  # Dm7(no7)
        (22.5, [34, 41, 50, 57]),  # Bbmaj7(open)
        # Act IV: Flush Xianyang Mineral Fresco Scroll & Ding Dwell (27.0 - 36.0 beats / 30 - 40s)
        (27.0, [36, 43, 48, 55]),  # C5
        (31.5, [33, 40, 48, 52]),  # Am
        # Act V: Singleton Astronomical Vault (Ziwei & 28 Lunar Mansions) Dwell (36.0 - 45.0 beats / 40 - 50s)
        (36.0, [34, 41, 50, 57]),  # Bbmaj7 — celestial suspension
        (40.5, [36, 43, 50, 57]),  # C6/9 — radiant zenith
        # Act VI: Imperial Bronze & Jade Sarcophagus + Sealed Shimen Reverence Hold (45.0 - 54.0 beats / 50 - 60s)
        (45.0, [38, 45, 50, 53]),  # Dm — returning home to earth
        (49.5, [38, 45, 50, 57]),  # D open fifth — eternal stillness
    ]
    for b0, chord in se_bars:
        for idx, p in enumerate(chord):
            sb = b0 + idx * 0.32 + rng.uniform(-0.015, 0.015)
            dur = min(4.3, max(1.4, total_beats - sb - 0.25))
            if sb < total_beats - 0.4:
                mw.add_note(tr_se, p, 52 + idx * 4, sb, dur)
        if b0 + 2.4 < total_beats - 0.8:
            mw.add_note(tr_se, chord[1] + 12, 46, b0 + 2.4, 1.9)
            mw.add_note(tr_se, chord[2] + 12, 42, b0 + 2.95, 1.4)

    # Expanded mournful Xun (clay vessel flute) & Xiao breath phrases with spacious silent rests for narration!
    xun_melody = [
        # Act I: Mudao descent sigh
        (1.0,  62, 2.6, 58),  # D4
        (4.2,  65, 2.0, 56),  # F4
        (6.6,  64, 2.2, 54),  # E4
        # Act II: Crossbow casemate solemn reflection
        (10.5, 62, 2.4, 56),  # D4
        (13.6, 57, 2.8, 52),  # A3 — low archaic gravity
        # Act III: Mercury ripples & Pit K0007 bronze crane lament
        (19.0, 69, 2.8, 60),  # A4
        (22.4, 67, 1.8, 56),  # G4
        (24.6, 65, 2.4, 54),  # F4
        # Act IV: Xianyang mineral fresco scroll
        (29.0, 64, 2.5, 56),  # E4
        (32.2, 62, 2.4, 54),  # D4
        (35.0, 69, 2.2, 58),  # A4 — rising anticipation into ceiling look-up!
        # Act V: Astronomical Vault zenith (Ziwei Pole & 28 Mansions)
        (38.0, 72, 3.0, 60),  # C5 — floating high beneath the Big Dipper
        (41.8, 74, 2.4, 58),  # D5
        (44.6, 69, 2.5, 54),  # A4 — descending softly back toward earth
        # Act VI: Imperial Sarcophagus & Shimen eternal stillness
        (48.0, 65, 2.4, 54),  # F4
        (50.8, 62, 2.8, 50),  # D4 — resting quietly into final bronze bell decay
    ]
    for sb, p, dur, vel in xun_melody:
        if sb < total_beats - 0.35:
            mw.add_note(tr_xun, p, vel, sb, min(dur, total_beats - sb - 0.20))
            if dur >= 2.2:
                mw.add_note(tr_wind, p - 12 if p >= 69 else p - 5, vel - 14, sb + 0.22, min(dur * 0.92, total_beats - sb - 0.30))

    # --- B. PoV-Driven Mathematical Object Voices (Spacious Museum Cadence Across 54 Beats) ---
    pov_log: list[dict[str, Any]] = []
    last_fired: dict[str, float] = {}
    beat_cursor = 0.5
    while beat_cursor < total_beats - 1.0:
        t_sec = grid.beat_to_t(beat_cursor)
        fi = min(NUM_FRAMES - 1, max(0, int(round(t_sec * FPS))))
        fdata = frames_data[fi]
        vis_objs = sorted(fdata["pov_objects"], key=lambda o: -o["weight"])
        top = vis_objs[0] if vis_objs else None

        beat_events: list[str] = []
        for rank, o in enumerate(vis_objs[:2]):
            if o["weight"] < 0.24:
                continue
            oid = o["id"]
            spec = next(x for x in TOMB_OBJECTS if x.id == oid)
            # Leisurely breathing cooldowns so the 60s soundtrack stays serene & uncrowded
            cooldown = {"bianzhong": 3.8, "bianqing": 1.8, "guzheng": 1.35, "xun_se": 3.0}[spec.instrument]
            if beat_cursor - last_fired.get(oid, -99.0) < cooldown:
                continue
            last_fired[oid] = beat_cursor

            pan_cc = int(round(64 + o["ndc_x"] * 46))
            reverb_cc = int(round(80 + min(1.0, o["dist"] / 45.0) * 40))
            deg_idx = (int(round(beat_cursor * 2)) + rank + (1 if o["ndc_y"] > 0.25 else 0)) % len(spec.motif_pcs)
            pc = spec.motif_pcs[deg_idx]
            oct_shift = 1 if o["ndc_y"] > 0.35 else (-1 if o["ndc_y"] < -0.35 and spec.octave >= 4 else 0)
            midi_p = (spec.octave + oct_shift + 1) * 12 + pc
            vel = int(round(42 + o["weight"] * 34))

            num, den = spec.math_ratio
            if spec.instrument == "guzheng":
                mw.add_cc(tr_guzheng, 10, pan_cc, max(0.0, beat_cursor - 0.02))
                mw.add_cc(tr_guzheng, 91, reverb_cc, max(0.0, beat_cursor - 0.02))
                n_plucks = 3 if num >= 6 else 2
                for k in range(n_plucks):
                    pk = (spec.octave + 1) * 12 + spec.motif_pcs[(deg_idx + k) % len(spec.motif_pcs)]
                    sb = beat_cursor + k * (0.28 if num >= 6 else 0.36)
                    if sb < total_beats - 0.3:
                        mw.add_note(tr_guzheng, pk, max(36, vel - k * 5), sb, 1.1)
                beat_events.append(f"guzheng:{oid}({num}:{den},pan={pan_cc})")

            elif spec.instrument == "bianzhong":
                mw.add_cc(tr_bells, 10, pan_cc, max(0.0, beat_cursor - 0.02))
                mw.add_cc(tr_bells, 91, reverb_cc, max(0.0, beat_cursor - 0.02))
                p_bell = max(45, min(74, midi_p))
                mw.add_note(tr_bells, p_bell, min(80, vel + 3), beat_cursor, min(3.2, total_beats - beat_cursor - 0.2))
                bell_strikes.append({
                    "t_sec": round(t_sec, 3),
                    "midi": p_bell - 12 if oid in ("imperial_sarcophagus", "bronze_threshold_east", "west_shimen_doors") else p_bell,
                    "amp": 0.13 * o["weight"],
                    "pan": o["ndc_x"],
                })
                beat_events.append(f"bianzhong:{oid}({num}:{den},midi={p_bell})")

            elif spec.instrument == "bianqing":
                mw.add_cc(tr_chimes, 10, pan_cc, max(0.0, beat_cursor - 0.02))
                mw.add_cc(tr_chimes, 91, reverb_cc, max(0.0, beat_cursor - 0.02))
                p_hi = min(88, midi_p + (12 if num == 28 else 7))
                mw.add_note(tr_chimes, midi_p, vel, beat_cursor, 1.55)
                if beat_cursor + 0.36 < total_beats - 0.3:
                    mw.add_note(tr_chimes, p_hi, max(34, vel - 8), beat_cursor + 0.36, 1.45)
                beat_events.append(f"bianqing:{oid}({num}:{den},midi={midi_p}->{p_hi})")

        if beat_events:
            pov_log.append({
                "beat": round(beat_cursor, 2),
                "t_sec": round(t_sec, 2),
                "act": fdata["act"],
                "top_object": top["id"] if top else "none",
                "events": beat_events,
            })
        beat_cursor += 0.5

    # Final Imperial Sarcophagus Bianzhong Tonic Toll (D2 + D3) at t = 53.5 s (rings 6.5 s to closing silence)
    t_final_toll = 53.5
    b_final = grid.t_to_beat(t_final_toll)
    mw.add_cc(tr_bells, 10, 64, b_final - 0.02)
    mw.add_note(tr_bells, 50, 76, b_final, max(1.0, total_beats - b_final - 0.20))  # D3
    bell_strikes.append({"t_sec": t_final_toll, "midi": 38, "amp": 0.22, "pan": 0.0})  # Deep D2 bronze fundamental!

    midi_path = OUT_DIR / "walkthrough_score.mid"
    midi_stats = mw.write(str(midi_path), grid, total_beats)

    sf_path = S.resolve_soundfont()
    fs_bin = shutil.which("fluidsynth")
    assert fs_bin, "fluidsynth not found in PATH"
    sr = 48000
    with tempfile.TemporaryDirectory(prefix="qin_score_") as tmpd:
        raw_wav = os.path.join(tmpd, "fs_raw.wav")
        cmd = [
            fs_bin, "-ni", "-F", raw_wav, "-T", "wav", "-r", str(sr), "-g", "0.66",
            "-o", "synth.reverb.active=yes",
            "-o", "synth.reverb.room-size=0.84",
            "-o", "synth.reverb.damp=0.40",
            "-o", "synth.reverb.width=0.92",
            "-o", "synth.reverb.level=0.64",
            "-o", "synth.chorus.active=yes",
            "-o", "synth.chorus.depth=1.8",
            "-o", "synth.chorus.level=0.26",
            sf_path, str(midi_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FluidSynth failed: {proc.stderr}")
        with wave.open(raw_wav, "rb") as wf:
            raw_b = wf.readframes(wf.getnframes())
            audio = np.frombuffer(raw_b, dtype=np.int16).astype(np.float64).reshape(-1, wf.getnchannels())[:, :2] / 32768.0

    target_n = int(round(DURATION_SEC * sr))
    if audio.shape[0] < target_n:
        audio = np.vstack([audio, np.zeros((target_n - audio.shape[0], 2), dtype=np.float64)])
    else:
        audio = audio[:target_n].copy()

    cam_xs = np.array([f["eye_bl"][0] for f in frames_data], dtype=np.float64)
    winds_bells = synthesize_subterranean_winds_and_dual_bells(sr, DURATION_SEC, bell_strikes, cam_xs)
    audio += winds_bells

    # Warm stone-vault mastering EQ (narration-ready headroom!)
    n_fft = 1 << (target_n - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    f_safe = np.maximum(freqs, 1.0)
    hp = 1.0 / np.sqrt(1.0 + (28.0 / f_safe) ** 4)
    lp = 1.0 / np.sqrt(1.0 + (f_safe / 10800.0) ** 4)
    warm_body = 1.0 + 0.16 * np.exp(-0.5 * ((np.log2(f_safe / 210.0)) / 0.65) ** 2)
    eq = hp * lp * warm_body
    eq[0] = 0.0
    for ch in range(2):
        audio[:, ch] = np.fft.irfft(np.fft.rfft(audio[:, ch], n=n_fft) * eq, n=n_fft)[:target_n]

    # Smooth fade-in (1.2 s) & reverent decay fade-out (2.4 s)
    fi_n = int(1.2 * sr)
    fo_n = int(2.4 * sr)
    audio[:fi_n] *= np.linspace(0.0, 1.0, fi_n)[:, None]
    audio[-fo_n:] *= np.linspace(1.0, 0.0, fo_n)[:, None]

    # Normalize to rich orchestral RMS (-17.5 dBFS) with soft peak limiter (-1.5 dBFS)
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms > 1e-6:
        audio *= (10.0 ** (-17.5 / 20.0)) / rms
    peak = float(np.max(np.abs(audio)))
    if peak > 0.84:
        audio = np.tanh(audio / max(peak, 1.0) * 1.15) * 0.84

    wav_path = OUT_DIR / "walkthrough_score.wav"
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    final_rms_db = 20.0 * math.log10(max(1e-9, float(np.sqrt(np.mean(audio ** 2)))))
    final_peak_db = 20.0 * math.log10(max(1e-9, float(np.max(np.abs(audio)))))

    telemetry = {
        "duration_sec": DURATION_SEC,
        "fps": FPS,
        "bpm": BPM,
        "mode": "D Yu Pentatonic Minor (Expanded 60s 6-Movement First-Dynasty Funerary Pilgrimage)",
        "kinematics_c2_audit": kin_metrics,
        "instruments": {
            "subtext": ["Se (25-string silk zither)", "Xun (globular clay vessel flute)", "Xiao breath flute", "Subterranean modal vault winds"],
            "pov_object_voices": ["Guzheng (21-string zither)", "Bianzhong (dual-tone bronze bells)", "Bianqing (limestone/jade stone chimes)"],
        },
        "midi_notes": midi_stats.get("total_notes", midi_stats.get("notes", 0)),
        "physical_dual_bell_strikes": len(bell_strikes),
        "audio_rms_dbfs": round(final_rms_db, 2),
        "audio_peak_dbfs": round(final_peak_db, 2),
        "wav_path": str(wav_path),
        "midi_path": str(midi_path),
        "pov_musical_events": pov_log,
    }
    (OUT_DIR / "pov_music_telemetry.json").write_text(json.dumps(telemetry, indent=2) + "\n", encoding="utf-8")
    return telemetry


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    eyes, targets, acts, kin_metrics = generate_c2_trajectory()
    frames_data: list[dict[str, Any]] = []
    for k in range(NUM_FRAMES):
        t = k / float(FPS)
        eye = eyes[k]
        tgt = targets[k]
        # Compute PoV object telemetry every 4th frame (18 Hz) and carry forward cleanly for fast 4,320f build
        if k % 4 == 0:
            pov_objs = [{"id": obj.id, "instrument": obj.instrument, **project_object_to_pov(eye, tgt, obj)} for obj in TOMB_OBJECTS]
        frames_data.append({
            "frame": k,
            "t_sec": round(t, 4),
            "act": acts[k],
            "eye_bl": [round(float(v), 4) for v in eye],
            "target_bl": [round(float(v), 4) for v in tgt],
            "pov_objects": pov_objs,
        })

    traj_path = OUT_DIR / "camera_trajectory_72fps.json"
    traj_path.write_text(
        json.dumps(
            {
                "fps": FPS,
                "duration_sec": DURATION_SEC,
                "num_frames": NUM_FRAMES,
                "lens_mm": LENS_MM,
                "kinematics_c2_audit": kin_metrics,
                "frames": frames_data,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    telemetry = build_score_and_telemetry(frames_data, kin_metrics)
    print(f"[Qin V5 Pilgrimage Trajectory + Score] Built {NUM_FRAMES} frames @ {FPS}fps ({DURATION_SEC}s) in {time.perf_counter()-t0:.2f}s")
    print(f"  C2 Kinematics : {kin_metrics}")
    print(f"  WAV  : {telemetry['wav_path']} (RMS={telemetry['audio_rms_dbfs']} dBFS, Peak={telemetry['audio_peak_dbfs']} dBFS)")
    print(f"  MIDI : {telemetry['midi_path']} ({telemetry['midi_notes']} notes + {telemetry['physical_dual_bell_strikes']} physical dual-tone bronze bells)")
    print(f"  PoV Beat Triggers: {len(telemetry['pov_musical_events'])} active architectural-musical beats")


if __name__ == "__main__":
    main()
