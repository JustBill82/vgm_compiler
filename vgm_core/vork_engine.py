"""Subject-agnostic headless VORK (0.6+) stop-motion modeling, FK/IK, lookdev & burst engine.

Pure Python + NumPy + PIL (zero `bpy` dependency; `vork` SDK loaded lazily).
Maintains 1:1 geometric parity with StopMo Studio's Blender coordinate convention
(+Z up, -Y front, +X left) via the exact right-handed change-of-basis rotation:

    bl2v(x, y, z) = (x, z, -y)       (C = R_x(-90 deg), det(C) = +1)
    R_vork        = C @ R_bl @ C.T

Key capabilities fed back from StopMo Studio production tests:
  - C-speed single-file little-endian `.buffers.bin` packing (avoids slow inline JSON packing)
  - OpenPBR Surface 1.1.1 stop-motion clay/cloth/wool/leather/metal presets (albedo-matched fuzz)
  - Closed-manifold NumPy procedural sculpt primitives + `std/hair` surface fuzz curve sampler
  - Seamless tileable fBM/ridged albedo + tangent-space normal map generator
  - Pure-Python hierarchical Forward Kinematics (`world_pos_bl`) + 2-bone analytical arm/leg
    reach solver (`solve_reach_bl`) & millimeter contact auditor (`audit_point_contact_mm`)
  - Built-in GPU Slang film compositors (vintage sepia split-tone + depth-driven aerial mist)
  - Hybrid Blender -> `.glb` asset bridge (`add_gltf_asset`)
  - `StepTrackRecorder` for locked 12-fps-on-twos (`STEP`) animation + warm `vork.Session`
    probe strip & full burst renderer (`run_vork_probes`, `render_vork_burst`)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

def _solve_2bone_ik(
    root_pos: tuple[float, float, float],
    target_pos: tuple[float, float, float],
    L1: float,
    L2: float,
    pole_hint: tuple[float, float, float] = (0.0, -1.0, 0.0),
    min_bend_deg: float = 2.0,
    max_bend_deg: float = 135.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Self-contained closed-form 3D 2-bone analytical Law-of-Cosines IK solver."""
    r = np.asarray(root_pos, dtype=np.float64)
    t = np.asarray(target_pos, dtype=np.float64)
    L1 = max(1e-5, float(L1))
    L2 = max(1e-5, float(L2))
    diff = t - r
    raw_d = float(np.linalg.norm(diff))
    u_dir = diff / raw_d if raw_d > 1e-12 else np.array([0.0, 0.0, -1.0], dtype=np.float64)
    min_b = math.radians(max(0.0, min(179.0, float(min_bend_deg))))
    max_b = math.radians(max(float(min_bend_deg), min(179.5, float(max_bend_deg))))
    d_max = math.sqrt(max(1e-12, L1 * L1 + L2 * L2 + 2.0 * L1 * L2 * math.cos(min_b)))
    d_min = math.sqrt(max(1e-12, L1 * L1 + L2 * L2 + 2.0 * L1 * L2 * math.cos(max_b)))
    d = max(d_min, min(d_max, raw_d))
    cos_alpha = max(-1.0, min(1.0, (L1 * L1 + d * d - L2 * L2) / max(2.0 * L1 * d, 1e-12)))
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))
    p_hint = np.asarray(pole_hint, dtype=np.float64)
    p_perp = p_hint - u_dir * float(np.dot(p_hint, u_dir))
    if float(np.linalg.norm(p_perp)) < 1e-6:
        alt = np.array([0.0, -1.0, 0.0] if abs(float(u_dir[1])) < 0.85 else [1.0, 0.0, 0.0], dtype=np.float64)
        p_perp = alt - u_dir * float(np.dot(alt, u_dir))
    pn = float(np.linalg.norm(p_perp))
    u_pole = p_perp / pn if pn > 1e-12 else np.array([0.0, -1.0, 0.0], dtype=np.float64)
    mid = r + u_dir * (L1 * cos_alpha) + u_pole * (L1 * sin_alpha)
    tip = r + u_dir * d
    return mid, tip

# Change-of-basis matrix: Blender (x, y, z) -> VORK (x, z, -y)
_C_BL2V = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

DEFAULT_FONT_REG = "/usr/share/fonts/google-noto/NotoSans-Regular.ttf"
DEFAULT_FONT_BOLD = "/usr/share/fonts/google-noto/NotoSans-ExtraCondensedBlack.ttf"


def _import_vork():
    """Lazy loader for the installed VORK Python SDK & native binary."""
    sdk_dir = os.path.expanduser("~/.local/lib/vork/python")
    bin_dir = os.path.expanduser("~/.local/bin")
    if os.path.isdir(sdk_dir) and sdk_dir not in sys.path:
        sys.path.insert(0, sdk_dir)
    if os.path.isdir(bin_dir) and bin_dir not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    import vork  # type: ignore
    return vork


def _vork_bin() -> str:
    """Resolve the native `vork` binary path."""
    local_bin = os.path.expanduser("~/.local/bin/vork")
    if os.path.isfile(local_bin) and os.access(local_bin, os.X_OK):
        return local_bin
    found = shutil.which("vork")
    if found:
        return found
    raise FileNotFoundError("vork binary not found in ~/.local/bin/vork or PATH")


def vork_check(scene_path: str | Path, *, profile: str | None = None, shaders: bool = False) -> dict[str, Any]:
    """Run CPU-only `vork check` validation before touching GPU VRAM."""
    cmd = [_vork_bin(), "check", str(Path(scene_path).resolve())]
    if profile:
        cmd.extend(["--profile", profile])
    if shaders:
        cmd.append("--shaders")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }


def vork_ask(scene_path: str | Path, questions: list[dict[str, Any]]) -> list[Any]:
    """Query VORK's CPU scene evaluator (`vork ask`) for exact transform, bounds, or projected screen boxes."""
    cmd = [_vork_bin(), "ask", str(Path(scene_path).resolve()), "-"]
    proc = subprocess.run(cmd, input=json.dumps(questions), capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def audit_vork_framing(
    scene_path: str | Path,
    nodes: list[str],
    *,
    camera: str | None = None,
    times: list[float | str] | None = None,
    min_inside: float = 0.85,
) -> dict[str, Any]:
    """Measure projected screen bounds & in-frame fraction (`inside`) via `vork ask` without rendering.

    Directly prevents camera framing regressions (cropped heads, off-screen props, wrong angles)
    on CPU in milliseconds before spending GPU render time.
    """
    t_list: list[float | str] = list(times) if times else [0.0]
    questions: list[dict[str, Any]] = []
    for node in nodes:
        q: dict[str, Any] = {"node": node, "read": "screen", "at": t_list if len(t_list) > 1 else t_list[0]}
        if camera is not None:
            q["camera"] = camera
        questions.append(q)
    answers = vork_ask(scene_path, questions)
    report: dict[str, Any] = {"camera": camera, "times": t_list, "nodes": {}, "violations": []}
    for node, ans in zip(nodes, answers):
        entries = ans if isinstance(ans, list) else [ans]
        report["nodes"][node] = entries
        for t_val, item in zip(t_list, entries):
            if not isinstance(item, dict):
                continue
            inside = item.get("inside")
            if isinstance(inside, (int, float)) and inside < min_inside:
                report["violations"].append({
                    "node": node,
                    "at": t_val,
                    "inside": round(float(inside), 4),
                    "min_inside": min_inside,
                })
    report["ok"] = len(report["violations"]) == 0
    return report


# ============================================================================
# 1. Coordinate, Rotation & Color Utilities
# ============================================================================

def smoothstep(x: float, e0: float = 0.0, e1: float = 1.0) -> float:
    if abs(e1 - e0) < 1e-9:
        return 1.0 if x >= e1 else 0.0
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def srgb_to_linear_ch(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear(hexcol: str) -> list[float]:
    """Convert #RRGGBB sRGB hex color to linear Rec.709 [r, g, b] for VORK."""
    h = hexcol.lstrip("#")
    return [
        round(srgb_to_linear_ch(int(h[0:2], 16) / 255.0), 6),
        round(srgb_to_linear_ch(int(h[2:4], 16) / 255.0), 6),
        round(srgb_to_linear_ch(int(h[4:6], 16) / 255.0), 6),
    ]


def bl2v(p) -> list[float]:
    """Convert Blender (x, y, z) -> VORK (x, z, -y)."""
    return [float(p[0]), float(p[2]), float(-p[1])]


def v2bl(p) -> np.ndarray:
    """Convert VORK (x, y, z) -> Blender (x, -z, y)."""
    return np.array([float(p[0]), float(-p[2]), float(p[1])], dtype=np.float64)


def bl2v_np(pts: np.ndarray) -> np.ndarray:
    """Vectorized Blender (..., 3) -> VORK (..., 3)."""
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def euler_xyz_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic/extrinsic Blender XYZ Euler rotation matrix: R = Rz @ Ry @ Rx."""
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def mat3_to_quat_xyzw(R: np.ndarray) -> list[float]:
    """Convert a 3x3 proper rotation matrix to unit XYZW quaternion."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return [0.0, 0.0, 0.0, 1.0]
    return [float(x / n), float(y / n), float(z / n), float(w / n)]


def quat_xyzw_to_mat3(q: list[float] | tuple[float, float, float, float]) -> np.ndarray:
    """Convert unit XYZW quaternion to 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
            [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def bl_euler_to_vork_quat(rot_xyz_rad: tuple[float, float, float]) -> list[float]:
    """Convert Blender XYZ Euler radians to VORK XYZW quaternion."""
    if rot_xyz_rad == (0.0, 0.0, 0.0):
        return [0.0, 0.0, 0.0, 1.0]
    R_bl = euler_xyz_matrix(rot_xyz_rad[0], rot_xyz_rad[1], rot_xyz_rad[2])
    R_v = _C_BL2V @ R_bl @ _C_BL2V.T
    return mat3_to_quat_xyzw(R_v)


def bl_deg_to_vork_quat(rot_xyz_deg: tuple[float, float, float]) -> list[float]:
    """Convert Blender XYZ Euler degrees to VORK XYZW quaternion."""
    return bl_euler_to_vork_quat((
        math.radians(rot_xyz_deg[0]),
        math.radians(rot_xyz_deg[1]),
        math.radians(rot_xyz_deg[2]),
    ))


def bl_mat3_to_vork_quat(R_bl: np.ndarray) -> list[float]:
    """Convert a 3x3 Blender-space rotation matrix to VORK XYZW quaternion."""
    return mat3_to_quat_xyzw(_C_BL2V @ R_bl @ _C_BL2V.T)


def vork_quat_to_bl_mat3(q_vork: list[float]) -> np.ndarray:
    """Convert a VORK XYZW quaternion back to a 3x3 Blender-space rotation matrix."""
    R_v = quat_xyzw_to_mat3(q_vork)
    return _C_BL2V.T @ R_v @ _C_BL2V


def quat_from_two_vectors_bl(v0: np.ndarray, v1: np.ndarray) -> np.ndarray:
    """Shortest-arc 3x3 rotation matrix in Blender space mapping unit v0 -> unit v1."""
    a = np.asarray(v0, dtype=np.float64)
    b = np.asarray(v1, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1e-12)
    b = b / max(np.linalg.norm(b), 1e-12)
    d = float(np.dot(a, b))
    if d > 0.999999:
        return np.eye(3, dtype=np.float64)
    if d < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= max(np.linalg.norm(axis), 1e-12)
        return quat_xyzw_to_mat3([axis[0], axis[1], axis[2], 0.0])
    c = np.cross(a, b)
    w = 1.0 + d
    n = math.sqrt(float(np.dot(c, c)) + w * w)
    return quat_xyzw_to_mat3([c[0] / n, c[1] / n, c[2] / n, w / n])


# ============================================================================
# 2. Pure-Python 2-Bone Analytical Reach Solver & Contact Auditor (Blender Space)
# ============================================================================

def solve_reach_bl(
    shoulder_world: tuple[float, float, float],
    target_world: tuple[float, float, float],
    upper_len: float,
    lower_len: float,
    parent_rot_bl: np.ndarray,
    *,
    pole_world: tuple[float, float, float] | None = None,
    hinge_sign: float = -1.0,
) -> tuple[list[float], list[float], np.ndarray]:
    """Closed-form 2-bone analytical IK solver for vertical-downward `-Z` rest limbs in VORK.

    Returns `(upper_quat_vork, elbow_quat_vork, realized_wrist_world_bl)` so declarative VORK
    scenes get millimeter-accurate hand-to-prop / hand-to-actor / foot-to-ground placement
    without trial-and-error angle guessing!

    - `hinge_sign = -1.0`: arm elbow bends forward (`-Y` in local limb frame, standard arm)
    - `hinge_sign = +1.0`: leg knee bends backward (`+Y` in local limb frame, standard leg)
    """
    sh = np.asarray(shoulder_world, dtype=np.float64)
    tgt = np.asarray(target_world, dtype=np.float64)
    R_p = np.asarray(parent_rot_bl, dtype=np.float64)

    # Convert world target & pole into parent-local Blender coordinates
    tgt_loc = R_p.T @ (tgt - sh)
    if pole_world is not None:
        pole_loc = R_p.T @ (np.asarray(pole_world, dtype=np.float64) - sh)
    else:
        # Default anatomical pole: elbow points back (+Y) for arms, knee points forward (-Y) for legs
        pole_loc = np.array([0.0, 1.0 if hinge_sign < 0 else -1.0, -0.25], dtype=np.float64)

    el_loc, wr_loc = _solve_2bone_ik(
        (0.0, 0.0, 0.0),
        (float(tgt_loc[0]), float(tgt_loc[1]), float(tgt_loc[2])),
        float(upper_len),
        float(lower_len),
        pole_hint=(float(pole_loc[0]), float(pole_loc[1]), float(pole_loc[2])),
    )

    # Build orthonormal frame for upper limb: local -Z along (sh -> elbow), local +Y aligns with bend plane
    u_dir = el_loc / max(np.linalg.norm(el_loc), 1e-9)
    f_dir = (wr_loc - el_loc) / max(np.linalg.norm(wr_loc - el_loc), 1e-9)

    z_axis = -u_dir
    # Bend normal in local frame (perpendicular to upper & lower segments)
    bend_vec = f_dir - float(np.dot(f_dir, u_dir)) * u_dir
    bn = float(np.linalg.norm(bend_vec))
    if bn < 1e-6:
        # Nearly straight limb: use pole vector to define sagittal plane cleanly
        bend_vec = pole_loc - float(np.dot(pole_loc, u_dir)) * u_dir
        bn = float(np.linalg.norm(bend_vec))
        if bn < 1e-6:
            bend_vec = np.array([0.0, -1.0, 0.0]) if abs(u_dir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
            bend_vec = bend_vec - float(np.dot(bend_vec, u_dir)) * u_dir
            bn = float(np.linalg.norm(bend_vec))
        # For arms (hinge_sign < 0), forearm bends opposite to rear pole; for legs, bends opposite to front knee pole
        y_axis = (bend_vec / bn) * (-1.0 if hinge_sign < 0 else 1.0)
    else:
        # Forearm swings toward -Y for arm (`hinge_sign < 0`, local Rx < 0) or +Y for leg (`hinge_sign > 0`, local Rx > 0)
        y_axis = (bend_vec / bn) * (1.0 if hinge_sign > 0 else -1.0)

    x_axis = np.cross(y_axis, z_axis)
    xn = float(np.linalg.norm(x_axis))
    if xn < 1e-9:
        R_upper_loc = quat_from_two_vectors_bl(np.array([0.0, 0.0, -1.0]), u_dir)
    else:
        x_axis /= xn
        y_axis = np.cross(z_axis, x_axis)
        R_upper_loc = np.column_stack([x_axis, y_axis, z_axis])

    # Local elbow flexion angle around local +X: Rx(rx) @ (0, 0, -1) = (0, sin(rx), -cos(rx))
    cos_bend = max(-1.0, min(1.0, float(np.dot(u_dir, f_dir))))
    bend_rad = math.acos(cos_bend)
    el_rx = hinge_sign * bend_rad
    R_elbow_loc = euler_xyz_matrix(el_rx, 0.0, 0.0)

    # Verify realized world wrist position analytically
    wr_realized = sh + R_p @ (R_upper_loc @ (np.array([0.0, 0.0, -upper_len]) + R_elbow_loc @ np.array([0.0, 0.0, -lower_len])))
    return bl_mat3_to_vork_quat(R_upper_loc), bl_mat3_to_vork_quat(R_elbow_loc), wr_realized


def audit_point_contact_mm(
    realized_world_bl: np.ndarray,
    target_world_bl: tuple[float, float, float],
) -> float:
    """Return Euclidean contact error in millimetres between a realized end-effector and target."""
    err_m = float(np.linalg.norm(np.asarray(realized_world_bl, dtype=np.float64) - np.asarray(target_world_bl, dtype=np.float64)))
    return round(err_m * 1000.0, 3)


# ============================================================================
# 3. OpenPBR Surface 1.1.1 Stop-Motion Material Library
# ============================================================================

class VorkMaterials:
    """OpenPBR Surface 1.1.1 & `std/hair` materials calibrated for stop-motion clay, felt & miniatures."""

    def __init__(self) -> None:
        self.defs: dict[str, dict[str, Any]] = {}
        self._hex_map: dict[str, list[float]] = {}

    def register(
        self,
        name: str,
        hexcol: str,
        *,
        rough: float = 0.72,
        metal: float = 0.0,
        specular_weight: float = 0.45,
        coat: float = 0.0,
        coat_rough: float = 0.08,
        fuzz: float = 0.0,
        fuzz_hex: str | None = None,
        fuzz_rough: float = 0.62,
        sss: float = 0.0,
        sss_radius: float = 0.035,
        sss_hex: str | None = None,
        emit: float = 0.0,
        use_vcol: bool = False,
    ) -> str:
        if name in self.defs:
            return name
        rgb = hex_to_linear(hexcol)
        self._hex_map[name] = rgb
        inputs: dict[str, Any] = {
            "base_color": {"attribute": "COLOR_0"} if use_vcol else rgb,
            "specular_roughness": float(rough),
            "specular_weight": float(specular_weight),
        }
        if metal > 0.0:
            inputs["base_metalness"] = float(metal)
        if coat > 0.0:
            inputs["coat_weight"] = float(coat)
            inputs["coat_roughness"] = float(coat_rough)
        if fuzz > 0.0:
            if fuzz_hex is not None:
                f_rgb = hex_to_linear(fuzz_hex)
            else:
                # Albedo-matched fuzz tint (prevents silvery washout on dark fabrics!)
                luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                lift = 0.015 + 0.10 * min(1.0, luma * 3.0)
                f_rgb = [min(1.0, ch * 1.25 + lift) for ch in rgb]
            inputs["fuzz_weight"] = float(fuzz)
            inputs["fuzz_color"] = f_rgb
            inputs["fuzz_roughness"] = float(fuzz_rough)
        if sss > 0.0:
            s_rgb = hex_to_linear(sss_hex) if sss_hex else [
                min(1.0, rgb[0] * 1.15 + 0.05),
                min(1.0, rgb[1] * 0.90 + 0.02),
                min(1.0, rgb[2] * 0.78 + 0.01),
            ]
            inputs["subsurface_weight"] = float(sss)
            inputs["subsurface_color"] = s_rgb
            inputs["subsurface_radius"] = float(sss_radius)
            inputs["subsurface_radius_scale"] = [1.0, 0.55, 0.30]
        if emit > 0.0:
            inputs["emission_color"] = rgb
            inputs["emission_luminance"] = float(emit)

        self.defs[name] = {"inputs": inputs}
        return name

    def hair_fibers(self, name: str, hexcol: str, *, rough: float = 0.78, random_color: float = 0.08) -> str:
        """Register a matte needle-felted wool or fur `std/hair` fiber material."""
        if name in self.defs:
            return name
        self.defs[name] = {
            "program": "std/hair",
            "inputs": {
                "parametrization": "color",
                "color": hex_to_linear(hexcol),
                "roughness": float(rough),
                "radial_roughness": min(0.95, float(rough) + 0.08),
                "coat": 0.0,
                "random_color": float(random_color),
                "random_roughness": 0.12,
            },
        }
        return name

    def base_rgb(self, name: str) -> list[float]:
        return self._hex_map.get(name, [0.5, 0.5, 0.5])

    def skin(self, name: str, hexcol: str, *, sss: float = 0.22, rough: float = 0.58, use_vcol: bool = True) -> str:
        return self.register(name, hexcol, rough=rough, specular_weight=0.38, sss=sss, sss_radius=0.038, use_vcol=use_vcol)

    def cloth(self, name: str, hexcol: str, *, rough: float = 0.86, fuzz: float = 0.35, use_vcol: bool = True) -> str:
        return self.register(name, hexcol, rough=rough, specular_weight=0.18, fuzz=fuzz, fuzz_rough=0.68, use_vcol=use_vcol)

    def wool(self, name: str, hexcol: str, fuzz_hex: str | None = None, *, rough: float = 0.90, fuzz: float = 0.82, use_vcol: bool = True) -> str:
        return self.register(
            name, hexcol, rough=rough, specular_weight=0.12,
            fuzz=fuzz, fuzz_hex=fuzz_hex, fuzz_rough=0.58,
            sss=0.08, sss_radius=0.018, use_vcol=use_vcol,
        )

    def hair(self, name: str, hexcol: str, *, rough: float = 0.56, coat: float = 0.14, fuzz: float = 0.16, use_vcol: bool = True) -> str:
        return self.register(name, hexcol, rough=rough, specular_weight=0.45, coat=coat, coat_rough=0.22, fuzz=fuzz, use_vcol=use_vcol)

    def leather(self, name: str, hexcol: str, *, rough: float = 0.44, coat: float = 0.22, use_vcol: bool = True) -> str:
        return self.register(name, hexcol, rough=rough, specular_weight=0.55, coat=coat, coat_rough=0.16, use_vcol=use_vcol)

    def metal(
        self,
        name: str,
        hexcol: str,
        *,
        rough: float = 0.24,
        metal: float = 0.92,
        metallic: float | None = None,
        use_vcol: bool = False,
    ) -> str:
        m_val = metal if metallic is None else metallic
        return self.register(name, hexcol, rough=rough, metal=m_val, specular_weight=1.0, use_vcol=use_vcol)

    def gloss(self, name: str, hexcol: str, *, rough: float = 0.14, coat: float = 0.85, metal: float = 0.0, use_vcol: bool = False) -> str:
        return self.register(name, hexcol, rough=rough, metal=metal, coat=coat, coat_rough=0.05, use_vcol=use_vcol)

    def flat(self, name: str, hexcol: str, *, rough: float = 0.72, use_vcol: bool = False) -> str:
        return self.register(name, hexcol, rough=rough, specular_weight=0.18, use_vcol=use_vcol)

    def emissive(self, name: str, hexcol: str, *, luminance: float = 24.0, rough: float = 0.20) -> str:
        return self.register(name, hexcol, rough=rough, emit=luminance, use_vcol=False)

    def dual_emitter_mesh(
        self,
        name: str,
        hexcol: str,
        *,
        luminance: float = 2.4,
        max_luminance: float = 3.5,
        rough: float = 0.16,
        coat: float = 0.35,
        coat_rough: float = 0.08,
        sss: float = 0.0,
    ) -> str:
        """Dual-Emitter Preset: camera-visible emitter mesh clamped below tone-map white-clipping.

        Preserves true chromaticity (e.g., 1950 K amber wick gradients or warm nacreous luster)
        under AgX/Filmic tone-mapping while letting a paired `add_point_light(..., reach_m=...)`
        carry the full physical inverse-square lumen output for room bounce.
        """
        clamped = min(float(luminance), float(max_luminance))
        return self.register(
            name,
            hexcol,
            rough=rough,
            coat=coat,
            coat_rough=coat_rough,
            sss=sss,
            emit=clamped,
            use_vcol=False,
        )

    def audit_roughness_contrast(
        self,
        walking_slots: Sequence[str],
        liquid_or_specular_slots: Sequence[str],
        *,
        min_delta_r: float = 0.55,
        min_walking_r: float = 0.75,
        max_liquid_r: float = 0.06,
        glb_path: str | Path | None = None,
        slot_overrides: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Shift-left Material Contrast Invariant enforcing Delta-R >= `min_delta_r` on CPU.

        Audits both registered `VorkMaterials` defs and (optionally) embedded glTF 2.0 `.glb`
        materials (sampling `roughnessFactor` or embedded metallicRoughness texture mean) so
        grazing eye-level angles never conflate dry walking masonry with indexical liquids.
        """
        glb_rough: dict[str, float] = {}
        if glb_path is not None:
            import io
            import struct
            raw = Path(glb_path).read_bytes()
            if len(raw) >= 20 and raw[:4] == b"glTF":
                jlen = struct.unpack("<I", raw[12:16])[0]
                gdoc = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
                bin_off = 20 + jlen + 8
                bin_blob = raw[bin_off:] if bin_off <= len(raw) else b""
                imgs = gdoc.get("images", [])
                bvs = gdoc.get("bufferViews", [])
                texs = gdoc.get("textures", [])
                for mat in gdoc.get("materials", []):
                    nm = mat.get("name", "")
                    pbr = mat.get("pbrMetallicRoughness", {})
                    rf = float(pbr.get("roughnessFactor", 1.0))
                    mrt = pbr.get("metallicRoughnessTexture")
                    if isinstance(mrt, dict) and "index" in mrt:
                        t_idx = int(mrt["index"])
                        if 0 <= t_idx < len(texs):
                            s_idx = int(texs[t_idx].get("source", -1))
                            if 0 <= s_idx < len(imgs) and "bufferView" in imgs[s_idx]:
                                bv = bvs[int(imgs[s_idx]["bufferView"])]
                                bo = int(bv.get("byteOffset", 0))
                                bl = int(bv.get("byteLength", 0))
                                try:
                                    im = Image.open(io.BytesIO(bin_blob[bo : bo + bl])).convert("RGB")
                                    # glTF 2.0 packs roughness in Green channel (channel 1)
                                    g_mean = float(np.asarray(im, dtype=np.float32)[:, :, 1].mean()) / 255.0
                                    rf = rf * g_mean
                                except Exception:
                                    pass
                    glb_rough[nm] = rf

        ovr = slot_overrides or {}

        def _resolve_r(slot: str) -> float:
            vmat = ovr.get(slot, slot)
            if vmat in self.defs:
                inp = self.defs[vmat].get("inputs", {})
                if "specular_roughness" in inp and isinstance(inp["specular_roughness"], (int, float)):
                    return float(inp["specular_roughness"])
            if slot in glb_rough:
                return float(glb_rough[slot])
            raise KeyError(f"Material slot {slot!r} not found in VorkMaterials or GLB {glb_path}")

        walk_r = {s: round(_resolve_r(s), 4) for s in walking_slots}
        liq_r = {s: round(_resolve_r(s), 4) for s in liquid_or_specular_slots}
        min_w = min(walk_r.values())
        max_l = max(liq_r.values())
        delta_r = round(min_w - max_l, 4)

        violations: list[str] = []
        for s, r in walk_r.items():
            if r < min_walking_r:
                violations.append(f"walking slot '{s}' roughness={r:.3f} < {min_walking_r:.2f}")
        for s, r in liq_r.items():
            if r > max_liquid_r:
                violations.append(f"liquid slot '{s}' roughness={r:.3f} > {max_liquid_r:.2f}")
        if delta_r < min_delta_r:
            violations.append(f"Delta-R={delta_r:.3f} < required {min_delta_r:.2f} (walk_min={min_w:.3f}, liq_max={max_l:.3f})")

        report = {
            "ok": len(violations) == 0,
            "walking_roughness": walk_r,
            "liquid_roughness": liq_r,
            "delta_r": delta_r,
            "violations": violations,
        }
        if violations:
            raise ValueError(f"Material Contrast Invariant failed: {'; '.join(violations)}")
        return report


# ============================================================================
# 4. Procedural Manifold Meshes, Surface Fuzz Curves & Tileable Normal Maps
# ============================================================================

def compute_vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    normals = np.zeros_like(verts, dtype=np.float64)
    np.add.at(normals, tris[:, 0], fn)
    np.add.at(normals, tris[:, 1], fn)
    np.add.at(normals, tris[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    lens = np.where(lens < 1e-12, 1.0, lens)
    return (normals / lens).astype(np.float32)


def make_painterly_vcol(
    verts_bl: np.ndarray,
    base_rgb: list[float],
    *,
    bottom_mult: tuple[float, float, float] = (0.76, 0.72, 0.70),
    top_mult: tuple[float, float, float] = (1.08, 1.05, 1.01),
    front_boost: float = 0.04,
    mottle_amp: float = 0.032,
    mottle_freq: float = 16.0,
    custom_fn: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    if custom_fn is not None:
        return np.clip(custom_fn(verts_bl), 0.0, 1.0).astype(np.float32)
    zs = verts_bl[:, 2]
    ys = verts_bl[:, 1]
    z0, z1 = float(zs.min()), float(zs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    dz, dy = max(z1 - z0, 1e-4), max(y1 - y0, 1e-4)
    uz = np.clip((zs - z0) / dz, 0.0, 1.0)
    uz = uz * uz * (3.0 - 2.0 * uz)
    b = np.array(bottom_mult, dtype=np.float64)
    t = np.array(top_mult, dtype=np.float64)
    mult = b[None, :] + (t - b)[None, :] * uz[:, None]
    if front_boost != 0.0:
        uf = 1.0 - np.clip((ys - y0) / dy, 0.0, 1.0)
        uf = uf * uf * (3.0 - 2.0 * uf)
        mult *= (1.0 + front_boost * (uf - 0.5))[:, None]
    if mottle_amp > 0.0:
        p = verts_bl * mottle_freq
        m = np.sin(p[:, 0] * 1.13 + np.cos(p[:, 1] * 1.47)) * np.cos(p[:, 2] * 1.29 + np.sin(p[:, 0] * 0.83))
        mult *= (1.0 + mottle_amp * m)[:, None]
    base = np.array(base_rgb, dtype=np.float64)[None, :]
    return np.clip(base * mult, 0.0, 1.0).astype(np.float32)


def mesh_uv_sphere(
    rx: float, ry: float, rz: float, *, seg: int = 28, rings: int = 16,
    deform: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, 0.0, rz]]
    for j in range(1, rings):
        phi = math.pi * j / rings
        sp, cp = math.sin(phi), math.cos(phi)
        for i in range(seg):
            th = 2.0 * math.pi * i / seg
            verts.append([rx * sp * math.cos(th), ry * sp * math.sin(th), rz * cp])
    verts.append([0.0, 0.0, -rz])
    V = np.array(verts, dtype=np.float64)
    if deform is not None:
        V = deform(V)
    tris = []
    for i in range(seg):
        tris.append([0, 1 + i, 1 + (i + 1) % seg])
    for j in range(rings - 2):
        r0, r1 = 1 + j * seg, 1 + (j + 1) * seg
        for i in range(seg):
            ni = (i + 1) % seg
            tris.append([r0 + i, r1 + i, r1 + ni])
            tris.append([r0 + i, r1 + ni, r0 + ni])
    bot, rlast = len(verts) - 1, 1 + (rings - 2) * seg
    for i in range(seg):
        tris.append([bot, rlast + (i + 1) % seg, rlast + i])
    return V, np.array(tris, dtype=np.uint32)


def mesh_rounded_box(
    hx: float, hy: float, hz: float, *, rnd: float = 0.05, subdiv: int = 6,
    taper_top: float = 1.0, belly_bulge: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    r_eff = min(rnd, 0.48 * min(hx, hy, hz))
    inner = np.array([max(1e-4, hx - r_eff), max(1e-4, hy - r_eff), max(1e-4, hz - r_eff)], dtype=np.float64)
    n = max(4, subdiv)
    lin = np.linspace(-1.0, 1.0, n + 1)
    verts_list, tris_list = [], []
    v_offset = 0
    faces = [
        (0,  1, (0, 1, 0), (0, 0, 1)), (0, -1, (0, 0, 1), (0, 1, 0)),
        (1,  1, (0, 0, 1), (1, 0, 0)), (1, -1, (1, 0, 0), (0, 0, 1)),
        (2,  1, (1, 0, 0), (0, 1, 0)), (2, -1, (0, 1, 0), (1, 0, 0)),
    ]
    for ax, sgn, uv, vv in faces:
        u_vec, v_vec = np.array(uv, dtype=np.float64), np.array(vv, dtype=np.float64)
        n_vec = np.zeros(3, dtype=np.float64)
        n_vec[ax] = float(sgn)
        for j in range(n + 1):
            for i in range(n + 1):
                p = n_vec + lin[i] * u_vec + lin[j] * v_vec
                p_box = np.array([p[0] * hx, p[1] * hy, p[2] * hz], dtype=np.float64)
                clamped = np.clip(p_box, -inner, inner)
                diff = p_box - clamped
                dn = np.linalg.norm(diff)
                verts_list.append(clamped + (diff / dn) * r_eff if dn > 1e-9 else p_box)
        for j in range(n):
            for i in range(n):
                a = v_offset + j * (n + 1) + i
                tris_list.append([a, a + 1, a + n + 2])
                tris_list.append([a, a + n + 2, a + n + 1])
        v_offset += (n + 1) * (n + 1)
    V = np.array(verts_list, dtype=np.float64)
    if abs(taper_top - 1.0) > 1e-4 or abs(belly_bulge) > 1e-4:
        uz = (V[:, 2] / max(hz, 1e-4) + 1.0) * 0.5
        s = 1.0 + (taper_top - 1.0) * uz + belly_bulge * np.sin(math.pi * uz)
        V[:, 0] *= s
        V[:, 1] *= s
    return V, np.array(tris_list, dtype=np.uint32)


def mesh_tapered_cylinder(
    rx: float, ry: float, hz: float, *, r1: float = 1.0, r2: float = 1.0, segs: int = 28, bevel: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    b = min(bevel, hz * 0.35, min(rx, ry) * min(r1, r2) * 0.45)
    if b > 1e-4:
        profile = [
            (-hz, max(0.02, r1 - b / max(rx, 1e-4))), (-hz + b * 0.3, r1 - 0.3 * b / max(rx, 1e-4)),
            (-hz + b, r1), (hz - b, r2),
            (hz - b * 0.3, r2 - 0.3 * b / max(rx, 1e-4)), (hz, max(0.02, r2 - b / max(rx, 1e-4))),
        ]
    else:
        profile = [(-hz, r1), (hz, r2)]
    verts = [[0.0, 0.0, -hz]]
    for z, sc in profile:
        for i in range(segs):
            th = 2.0 * math.pi * i / segs
            verts.append([rx * sc * math.cos(th), ry * sc * math.sin(th), z])
    verts.append([0.0, 0.0, hz])
    V = np.array(verts, dtype=np.float64)
    tris = []
    for i in range(segs):
        tris.append([0, 1 + (i + 1) % segs, 1 + i])
    for r in range(len(profile) - 1):
        r0, r1i = 1 + r * segs, 1 + (r + 1) * segs
        for i in range(segs):
            ni = (i + 1) % segs
            tris.append([r0 + i, r0 + ni, r1i + ni])
            tris.append([r0 + i, r1i + ni, r1i + i])
    top, rlast = len(verts) - 1, 1 + (len(profile) - 1) * segs
    for i in range(segs):
        tris.append([top, rlast + i, rlast + (i + 1) % segs])
    return V, np.array(tris, dtype=np.uint32)


def mesh_torus(
    rx: float, ry: float, rz: float, *, minor: float = 0.16, major_seg: int = 36, minor_seg: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    for i in range(major_seg):
        th = 2.0 * math.pi * i / major_seg
        ct, st = math.cos(th), math.sin(th)
        for j in range(minor_seg):
            ph = 2.0 * math.pi * j / minor_seg
            r = 1.0 + minor * math.cos(ph)
            verts.append([r * ct * rx, r * st * ry, minor * math.sin(ph) * rz])
    tris = []
    for i in range(major_seg):
        ni = (i + 1) % major_seg
        for j in range(minor_seg):
            nj = (j + 1) % minor_seg
            a, b = i * minor_seg + j, ni * minor_seg + j
            c, d = ni * minor_seg + nj, i * minor_seg + nj
            tris.append([a, b, c])
            tris.append([a, c, d])
    return np.array(verts, dtype=np.float64), np.array(tris, dtype=np.uint32)


def mesh_tapered_capsule(
    p0: tuple[float, float, float], p1: tuple[float, float, float], r0: float, r1: float,
    *, segs: int = 20, cap_rings: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.array(p0, dtype=np.float64), np.array(p1, dtype=np.float64)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        V, T = mesh_uv_sphere(r0, r0, r0, seg=segs, rings=cap_rings * 2)
        return V + a[None, :], T
    axis = d / L
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    ring_specs = []
    for k in range(1, cap_rings + 1):
        ang = -0.5 * math.pi + 0.5 * math.pi * k / cap_rings
        ring_specs.append((a + axis * (r0 * math.sin(ang)), r0 * math.cos(ang)))
    for k in range(0, cap_rings):
        ang = 0.5 * math.pi * k / cap_rings
        ring_specs.append((b + axis * (r1 * math.sin(ang)), r1 * math.cos(ang)))
    verts = [a - axis * r0]
    for center, rad in ring_specs:
        for i in range(segs):
            th = 2.0 * math.pi * i / segs
            verts.append(center + rad * (math.cos(th) * u + math.sin(th) * v))
    verts.append(b + axis * r1)
    V = np.array(verts, dtype=np.float64)
    tris = []
    for i in range(segs):
        tris.append([0, 1 + (i + 1) % segs, 1 + i])
    for r in range(len(ring_specs) - 1):
        rr0, rr1 = 1 + r * segs, 1 + (r + 1) * segs
        for i in range(segs):
            ni = (i + 1) % segs
            tris.append([rr0 + i, rr0 + ni, rr1 + ni])
            tris.append([rr0 + i, rr1 + ni, rr1 + i])
    top, rlast = len(verts) - 1, 1 + (len(ring_specs) - 1) * segs
    for i in range(segs):
        tris.append([top, rlast + i, rlast + (i + 1) % segs])
    return V, np.array(tris, dtype=np.uint32)


def mesh_cap_shell(
    rx: float, ry: float, rz: float, *, phi_max_fn: Callable[[float], float],
    thickness: float = 0.028, axis: str = "z", u_seg: int = 44, v_seg: int = 14,
    rib_amp: float = 0.0, rib_freq: int = 24, lip_bulge: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    def _dir(phi: float, th: float) -> np.ndarray:
        sp, cp, ct, st = math.sin(phi), math.cos(phi), math.cos(th), math.sin(th)
        return np.array([sp * ct, sp * st, cp] if axis == "z" else [sp * ct, cp, sp * st], dtype=np.float64)

    def _pt(phi: float, th: float, r_scale: float) -> np.ndarray:
        d = _dir(phi, th)
        rib = 1.0 + rib_amp * math.sin(th * rib_freq) * math.sin(phi) if rib_amp > 0 else 1.0
        return np.array([d[0] * rx * r_scale * rib, d[1] * ry * r_scale * rib, d[2] * rz * r_scale], dtype=np.float64)

    avg_r = (rx + ry + rz) / 3.0
    in_scale = max(0.65, 1.0 - thickness / max(avg_r, 1e-4))
    mid_scale = 0.5 * (1.0 + in_scale)
    verts: list[np.ndarray] = [_pt(0.0, 0.0, 1.0), _pt(0.0, 0.0, in_scale)]
    outer_rings, inner_rings, lip_ring = [], [], []
    for j in range(1, v_seg + 1):
        frac = j / v_seg
        o_r, i_r = [], []
        for i in range(u_seg):
            th = 2.0 * math.pi * i / u_seg
            phi = frac * phi_max_fn(th)
            bulge = 1.0 + lip_bulge * (frac ** 3) if lip_bulge != 0 else 1.0
            o_r.append(len(verts)); verts.append(_pt(phi, th, bulge))
            i_r.append(len(verts)); verts.append(_pt(phi, th, in_scale))
        outer_rings.append(o_r); inner_rings.append(i_r)
    for i in range(u_seg):
        th = 2.0 * math.pi * i / u_seg
        lip_ring.append(len(verts)); verts.append(_pt(phi_max_fn(th) + 0.025, th, mid_scale * (1.0 + 0.5 * lip_bulge)))
    tris: list[list[int]] = []
    def _q(a, b, c, d):
        tris.append([a, b, c]); tris.append([a, c, d])
    for i in range(u_seg):
        ni = (i + 1) % u_seg
        tris.append([0, outer_rings[0][i], outer_rings[0][ni]])
        tris.append([1, inner_rings[0][ni], inner_rings[0][i]])
    for j in range(v_seg - 1):
        for i in range(u_seg):
            ni = (i + 1) % u_seg
            _q(outer_rings[j][i], outer_rings[j + 1][i], outer_rings[j + 1][ni], outer_rings[j][ni])
            _q(inner_rings[j][ni], inner_rings[j + 1][ni], inner_rings[j + 1][i], inner_rings[j][i])
    for i in range(u_seg):
        ni = (i + 1) % u_seg
        _q(outer_rings[-1][i], lip_ring[i], lip_ring[ni], outer_rings[-1][ni])
        _q(lip_ring[i], inner_rings[-1][i], inner_rings[-1][ni], lip_ring[ni])
    V, T = np.array(verts, dtype=np.float64), np.array(tris, dtype=np.uint32)
    if np.sum(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]]))) < 0:
        T = T[:, [0, 2, 1]]
    return V, T


def mesh_drape(
    *, r_top: float, r_bot: float, height: float, ang_start_deg: float, ang_end_deg: float,
    thickness: float = 0.022, y_scale: float = 0.88, pleat_amp: float = 0.014, pleat_freq: int = 4,
    u_seg: int = 28, v_seg: int = 10, tatter_amp: float = 0.0, tatter_seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    a0, a1 = math.radians(ang_start_deg), math.radians(ang_end_deg)
    closed_u = abs((ang_end_deg - ang_start_deg) - 360.0) < 1e-3
    nu = u_seg if closed_u else (u_seg + 1)
    verts, out_g, in_g = [], [], []
    for j in range(v_seg + 1):
        vf = j / v_seg
        o_r, i_r = [], []
        for i in range(nu):
            uf = i / u_seg
            th = a0 + (a1 - a0) * uf
            pleat = pleat_amp * (0.2 + 0.8 * vf) * math.sin(uf * pleat_freq * 2.0 * math.pi)
            r_mid = r_top + (r_bot - r_top) * vf + pleat
            z_tat = 0.0
            if tatter_amp > 0.0:
                jag = 0.50 * math.sin(th * 5.0 + tatter_seed) + 0.35 * math.sin(th * 11.0 + tatter_seed * 1.7) + 0.25 * math.cos(th * 17.0 - tatter_seed * 0.9)
                z_tat = tatter_amp * (vf ** 2.0) * jag
            z = height * (0.5 - vf) + z_tat
            ct, st = math.cos(th), math.sin(th)
            o_r.append(len(verts)); verts.append(np.array([(r_mid + 0.5 * thickness) * ct, (r_mid + 0.5 * thickness) * st * y_scale, z]))
            i_r.append(len(verts)); verts.append(np.array([max(0.01, r_mid - 0.5 * thickness) * ct, max(0.01, r_mid - 0.5 * thickness) * st * y_scale, z]))
        out_g.append(o_r); in_g.append(i_r)
    tris: list[list[int]] = []
    def _q(a, b, c, d):
        tris.append([a, b, c]); tris.append([a, c, d])
    for j in range(v_seg):
        for i in range(u_seg):
            ni = (i + 1) % nu
            _q(out_g[j][i], out_g[j + 1][i], out_g[j + 1][ni], out_g[j][ni])
            _q(in_g[j][ni], in_g[j + 1][ni], in_g[j + 1][i], in_g[j][i])
    for i in range(u_seg):
        ni = (i + 1) % nu
        _q(in_g[0][i], out_g[0][i], out_g[0][ni], in_g[0][ni])
        _q(out_g[-1][i], in_g[-1][i], in_g[-1][ni], out_g[-1][ni])
    if not closed_u:
        for j in range(v_seg):
            _q(in_g[j][0], in_g[j + 1][0], out_g[j + 1][0], out_g[j][0])
            _q(out_g[j][-1], out_g[j + 1][-1], in_g[j + 1][-1], in_g[j][-1])
    V, T = np.array(verts, dtype=np.float64), np.array(tris, dtype=np.uint32)
    if np.sum(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]]))) < 0:
        T = T[:, [0, 2, 1]]
    return V, T


def mesh_tube_sweep(
    pts: list[tuple[float, float, float]], radii: list[float], *,
    samples: int = 24, ring_verts: int = 12, flatness: float = 1.0,
    rib_amp: float = 0.0, rib_freq: float = 0.0, ref_center: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    ctrl = [np.array(p, dtype=np.float64) for p in pts]
    r_ctrl = [float(r) for r in radii]
    n_c = len(ctrl)
    def _eval(t: float) -> tuple[np.ndarray, float]:
        s = t * (n_c - 1)
        idx = min(n_c - 2, max(0, int(math.floor(s))))
        u = s - idx
        p0, p1 = ctrl[max(0, idx - 1)], ctrl[idx]
        p2, p3 = ctrl[min(n_c - 1, idx + 1)], ctrl[min(n_c - 1, idx + 2)]
        u2, u3 = u * u, u * u * u
        pos = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
        return pos, r_ctrl[idx] * (1.0 - u) + r_ctrl[idx + 1] * u
    spine, rads = [], []
    for k in range(samples + 1):
        t = k / samples
        pos, rad = _eval(t)
        if rib_amp > 0.0 and rib_freq > 0.0:
            rad *= 1.0 + rib_amp * (math.sin(math.pi * t) ** 0.55) * math.sin(t * rib_freq * 2.0 * math.pi)
        spine.append(pos); rads.append(max(0.0015, rad))
    tangents = []
    for k in range(len(spine)):
        tv = spine[1] - spine[0] if k == 0 else (spine[-1] - spine[-2] if k == len(spine) - 1 else spine[k + 1] - spine[k - 1])
        tangents.append(tv / max(np.linalg.norm(tv), 1e-9))
    if ref_center is not None:
        n0 = spine[0] - np.array(ref_center, dtype=np.float64)
        n0 = n0 - np.dot(n0, tangents[0]) * tangents[0]
        if np.linalg.norm(n0) < 1e-6:
            n0 = np.cross(tangents[0], np.array([1.0, 0.0, 0.0]) if abs(tangents[0][0]) < 0.85 else np.array([0.0, 1.0, 0.0]))
        n0 /= np.linalg.norm(n0)
    else:
        n0 = np.cross(tangents[0], np.array([1.0, 0.0, 0.0]) if abs(tangents[0][0]) < 0.85 else np.array([0.0, 1.0, 0.0]))
        n0 /= np.linalg.norm(n0)
    normals = [n0]
    for k in range(1, len(spine)):
        proj = normals[-1] - np.dot(normals[-1], tangents[k]) * tangents[k]
        pn = np.linalg.norm(proj)
        if pn < 1e-6:
            proj = np.cross(tangents[k], np.array([1.0, 0.0, 0.0]) if abs(tangents[k][0]) < 0.85 else np.array([0.0, 1.0, 0.0]))
            pn = np.linalg.norm(proj)
        normals.append(proj / pn)
    verts = [spine[0] - tangents[0] * (rads[0] * 0.45)]
    rings_idx = []
    for pos, rad, tv, nv in zip(spine, rads, tangents, normals):
        bv = np.cross(tv, nv)
        row = []
        for i in range(ring_verts):
            th = 2.0 * math.pi * i / ring_verts
            row.append(len(verts))
            verts.append(pos + rad * (flatness * math.cos(th) * nv + math.sin(th) * bv))
        rings_idx.append(row)
    end_idx = len(verts); verts.append(spine[-1] + tangents[-1] * (rads[-1] * 0.45))
    tris = []
    for i in range(ring_verts):
        tris.append([0, rings_idx[0][(i + 1) % ring_verts], rings_idx[0][i]])
    for k in range(len(rings_idx) - 1):
        for i in range(ring_verts):
            ni = (i + 1) % ring_verts
            a, b, c, d = rings_idx[k][i], rings_idx[k][ni], rings_idx[k + 1][ni], rings_idx[k + 1][i]
            tris.append([a, b, c]); tris.append([a, c, d])
    for i in range(ring_verts):
        tris.append([end_idx, rings_idx[-1][i], rings_idx[-1][(i + 1) % ring_verts]])
    V, T = np.array(verts, dtype=np.float64), np.array(tris, dtype=np.uint32)
    if np.sum(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]]))) < 0:
        T = T[:, [0, 2, 1]]
    return V, T


def mesh_craggy_boulder(
    rx: float, ry: float, rz: float, seed: int, *, flat_top: bool = False, seg: int = 24, rings: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Faceted natural boulder with spherical UVs ready for normal mapping."""
    rng = np.random.default_rng(seed)
    V, T = mesh_uv_sphere(rx, ry, rz, seg=seg, rings=rings)
    dirs = rng.normal(0.0, 1.0, size=(8, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    freqs = rng.uniform(2.0, 5.8, size=8)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=8)
    amps = rng.uniform(0.05, 0.14, size=8)
    vn = V / np.maximum(np.array([rx, ry, rz])[None, :], 1e-4)
    disp = np.ones(len(V), dtype=np.float64)
    for k in range(8):
        proj = vn @ dirs[k]
        disp = disp - amps[k] * np.maximum(0.0, proj - 0.38) if k < 4 else disp + amps[k] * 0.65 * np.sin(proj * freqs[k] + phases[k])
    V = V * np.clip(disp, 0.68, 1.28)[:, None]
    V[:, 2] = np.where(V[:, 2] < -rz * 0.50, -rz * 0.50 + (V[:, 2] + rz * 0.50) * 0.20, V[:, 2])
    if flat_top:
        V[:, 2] = np.where(V[:, 2] > rz * 0.58, rz * 0.58 + (V[:, 2] - rz * 0.58) * 0.14, V[:, 2])
    V[:, 2] -= float(V[:, 2].min())
    u = (np.arctan2(V[:, 1], V[:, 0]) / (2.0 * math.pi) + 0.5) * 2.0
    v = (V[:, 2] / max(float(V[:, 2].max()), 1e-4)) * 1.5
    return V, T, np.stack([u, v], axis=1).astype(np.float32)


def sample_mesh_fuzz_curves(
    verts_bl: np.ndarray, tris: np.ndarray, *,
    loc_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
    count: int = 900, length: float = 0.013, radius: float = 0.0014,
    droop_z: float = -0.003, seed: int = 42,
) -> tuple[list[list[tuple[float, float, float]]], list[list[float]]]:
    """Sample area-weighted 3-point needle-felted wool/fur curves outward from a triangle mesh."""
    rng = np.random.default_rng(seed)
    R = euler_xyz_matrix(*rot_bl) if rot_bl != (0.0, 0.0, 0.0) else np.eye(3)
    V = (verts_bl @ R.T) + np.array(loc_bl, dtype=np.float64)[None, :]
    v0, v1, v2 = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    tot = float(areas.sum())
    if tot < 1e-12 or count <= 0:
        return [], []
    tri_idx = rng.choice(len(tris), size=count, p=areas / tot)
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    a, b, c = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    p0 = a[:, None] * v0[tri_idx] + b[:, None] * v1[tri_idx] + c[:, None] * v2[tri_idx]
    nrm = fn[tri_idx]
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    L = length * rng.uniform(0.68, 1.32, size=(count, 1))
    d1 = nrm + rng.normal(0.0, 0.38, size=(count, 3))
    d1 /= np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-9)
    d2 = nrm + rng.normal(0.0, 0.52, size=(count, 3))
    d2[:, 2] += droop_z / max(length, 1e-4)
    d2 /= np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-9)
    root, mid = p0 - nrm * (length * 0.14), p0 + d1 * (L * 0.52)
    tip = mid + d2 * (L * 0.56)
    curves = [
        [(float(root[i, 0]), float(root[i, 1]), float(root[i, 2])),
         (float(mid[i, 0]),  float(mid[i, 1]),  float(mid[i, 2])),
         (float(tip[i, 0]),  float(tip[i, 1]),  float(tip[i, 2]))]
        for i in range(count)
    ]
    widths = [[2.0 * radius, 1.65 * radius, 0.45 * radius]] * count
    return curves, widths


def tileable_fbm(res: int = 1024, *, seed: int = 11, base_freq: int = 8, octaves: int = 5) -> np.ndarray:
    """Fast tileable periodic multi-octave fBM heightfield in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((res, res), dtype=np.float32)
    amp, tot, freq = 0.5, 0.0, base_freq
    for _ in range(octaves):
        grid = rng.random((freq, freq), dtype=np.float32)
        ys = np.linspace(0, freq, res, endpoint=False)
        xs = np.linspace(0, freq, res, endpoint=False)
        y0, x0 = np.floor(ys).astype(np.int32) % freq, np.floor(xs).astype(np.int32) % freq
        y1, x1 = (y0 + 1) % freq, (x0 + 1) % freq
        fy = (ys - np.floor(ys)).astype(np.float32)
        fx = (xs - np.floor(xs)).astype(np.float32)
        fy, fx = fy * fy * (3.0 - 2.0 * fy), fx * fx * (3.0 - 2.0 * fx)
        g00, g10 = grid[y0[:, None], x0[None, :]], grid[y0[:, None], x1[None, :]]
        g01, g11 = grid[y1[:, None], x0[None, :]], grid[y1[:, None], x1[None, :]]
        acc += amp * ((g00 * (1 - fx) + g10 * fx) * (1 - fy[:, None]) + (g01 * (1 - fx) + g11 * fx) * fy[:, None])
        tot += amp
        amp *= 0.52
        freq = min(res // 2, freq * 2)
    return acc / max(tot, 1e-6)


def height_to_normal_rgb(h: np.ndarray, strength: float = 5.0) -> np.ndarray:
    """Convert periodic 2D heightfield in [0, 1] to glTF/VORK tangent-space RGB8 normal map (+Y up)."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * strength
    nx, ny, nz = -dx, dy, np.ones_like(h)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    rgb = np.stack([(nx / ln) * 0.5 + 0.5, (ny / ln) * 0.5 + 0.5, (nz / ln) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


# ============================================================================
# 5. Built-In GPU Slang Compositors (Sepia Film & Depth Mist)
# ============================================================================

SEPIA_MIST_SLANG = r"""
import vork;
struct Inputs {
    Image color_in;
    Image depth_in;
    float sepia_strength = 0.88;
    float mist_start = 10.0;
    float mist_end = 38.0;
    float mist_strength = 0.34;
    float backdrop_depth = 42.0;
    float vignette = 0.24;
};
float4 composite(CompositeContext c, Inputs i) {
    float4 col = compositor_sample(i.color_in, c.uv);
    float d = compositor_sample(i.depth_in, c.uv).x;
    float3 rgb = max(col.rgb, float3(0.0));
    float mist_t = smoothstep(i.mist_start, i.mist_end, min(d, i.mist_end));
    float is_3d = 1.0 - smoothstep(i.backdrop_depth - 4.0, i.backdrop_depth + 2.0, d);
    rgb = lerp(rgb, float3(0.78, 0.72, 0.60), mist_t * i.mist_strength * is_3d);
    float luma = dot(rgb, float3(0.24, 0.68, 0.08));
    float hi = smoothstep(0.16, 1.10, luma);
    float3 sepia_rgb = lerp(float3(1.16, 0.85, 0.52), float3(1.10, 0.96, 0.74), hi) * luma + float3(0.004, 0.0025, 0.0012);
    float3 graded = lerp(rgb, sepia_rgb, i.sepia_strength);
    float2 p = (c.uv - float2(0.5, 0.5)) * float2(1.12, 1.0);
    float vig = 1.0 - i.vignette * smoothstep(0.18, 0.78, dot(p, p));
    return float4(max(graded * vig, float3(0.0)), col.a);
}
"""

DEPTH_MIST_SLANG = r"""
import vork;
struct Inputs {
    Image color_in;
    Image depth_in;
    float3 mist_color = float3(0.72, 0.76, 0.80);
    float mist_start = 10.0;
    float mist_end = 38.0;
    float mist_strength = 0.35;
    float backdrop_depth = 42.0;
    float vignette = 0.16;
};
float4 composite(CompositeContext c, Inputs i) {
    float4 col = compositor_sample(i.color_in, c.uv);
    float d = compositor_sample(i.depth_in, c.uv).x;
    float3 rgb = max(col.rgb, float3(0.0));
    float mist_t = smoothstep(i.mist_start, i.mist_end, min(d, i.mist_end));
    float is_3d = 1.0 - smoothstep(i.backdrop_depth - 4.0, i.backdrop_depth + 2.0, d);
    rgb = lerp(rgb, i.mist_color, mist_t * i.mist_strength * is_3d);
    float2 p = (c.uv - float2(0.5, 0.5)) * float2(1.12, 1.0);
    float vig = 1.0 - i.vignette * smoothstep(0.20, 0.80, dot(p, p));
    return float4(max(rgb * vig, float3(0.0)), col.a);
}
"""

STRATIFIED_FLOOR_MIST_SLANG = r"""
import vork;
struct Inputs {
    Image color_in;
    Image depth_in;
    float3 floor_mist_color = float3(0.42, 0.34, 0.26);
    float3 upper_mist_color = float3(0.10, 0.14, 0.19);
    float mist_start = 4.0;
    float mist_end = 42.0;
    float floor_mist_strength = 0.34;
    float upper_mist_strength = 0.08;
    float backdrop_depth = 140.0;
    float cam_eye_z = 1.75;
    float cam_pitch_rad = 0.0;
    float vfov_rad = 0.62;
    float floor_z = 0.0;
    float scale_height_m = 1.65;
    float vignette = 0.14;
};
float4 composite(CompositeContext c, Inputs i) {
    float4 col = compositor_sample(i.color_in, c.uv);
    float d = compositor_sample(i.depth_in, c.uv).x;
    float3 rgb = max(col.rgb, float3(0.0));
    float is_3d = 1.0 - smoothstep(i.backdrop_depth - 6.0, i.backdrop_depth + 4.0, d);

    // Reconstruct approximate world height above floor_z from depth & vertical screen UV
    // Note: c.uv.y = 0 at top, 1 at bottom -> positive vertical ray offset is (0.5 - c.uv.y)
    float ray_elev = i.cam_pitch_rad + (0.5 - c.uv.y) * i.vfov_rad;
    float z_world = i.cam_eye_z + d * sin(ray_elev);
    float h_above = max(0.0, z_world - i.floor_z);

    // Height-exponential floor vapor band (concentrated in 0.0-2.0m) leaving high ceilings crisp
    float z_falloff = exp(-h_above / max(0.25, i.scale_height_m));
    float depth_t = smoothstep(i.mist_start, i.mist_end, min(d, i.mist_end));
    float floor_alpha = clamp(depth_t * z_falloff * i.floor_mist_strength * is_3d, 0.0, 0.72);
    float upper_alpha = clamp(depth_t * (1.0 - z_falloff) * i.upper_mist_strength * is_3d, 0.0, 0.35);

    rgb = lerp(rgb, i.upper_mist_color, upper_alpha);
    rgb = lerp(rgb, i.floor_mist_color, floor_alpha);

    float2 p = (c.uv - float2(0.5, 0.5)) * float2(1.12, 1.0);
    float vig = 1.0 - i.vignette * smoothstep(0.22, 0.82, dot(p, p));
    return float4(max(rgb * vig, float3(0.0)), col.a);
}
"""


# ============================================================================
# 6. Hierarchical VORK Scene Builder + FK Evaluator + StepTrackRecorder
# ============================================================================

class StepTrackRecorder:
    """Frame-aligned `STEP` track recorder enforcing StopMo Studio's 12-fps-on-twos cadence."""

    def __init__(self, fps_render: int = 12) -> None:
        self.fps_render = int(fps_render)
        self._tracks: dict[tuple[str, str], list[list[Any]]] = {}

    def _t_str(self, k: int) -> str:
        return f"{k}/{self.fps_render}"

    def translation(self, node: str, k: int, loc_bl: tuple[float, float, float]) -> None:
        self._tracks.setdefault((node, "translation"), []).append([self._t_str(k), bl2v(loc_bl)])

    def rotation_deg(self, node: str, k: int, rot_deg_bl: tuple[float, float, float]) -> None:
        self._tracks.setdefault((node, "rotation"), []).append([self._t_str(k), bl_deg_to_vork_quat(rot_deg_bl)])

    def rotation_quat_vork(self, node: str, k: int, quat_xyzw: list[float]) -> None:
        self._tracks.setdefault((node, "rotation"), []).append([self._t_str(k), [float(v) for v in quat_xyzw]])

    def scale_uniform(self, node: str, k: int, s: float) -> None:
        self._tracks.setdefault((node, "scale"), []).append([self._t_str(k), [float(s), float(s), float(s)]])

    def camera(self, k: int, cam_name: str) -> None:
        self._tracks.setdefault(("__RENDER__", "camera"), []).append([self._t_str(k), str(cam_name)])

    def compile_layer(self, name: str = "stopmo_on_twos", *, interpolation: str = "STEP") -> dict[str, Any]:
        """Deduplicate unchanged consecutive keys and emit a VORK animation layer.

        When `interpolation="LINEAR"` is requested for smooth camera/light moves, enforces
        quaternion hemisphere continuity (`dot(q, prev) >= 0`) so SLERP never spins the long way.
        """
        tracks_out: list[dict[str, Any]] = []
        interp = interpolation.upper()
        for (node, prop), keys in self._tracks.items():
            compact: list[list[Any]] = [keys[0]]
            for item in keys[1:]:
                val = item[1]
                if prop == "rotation" and interp == "LINEAR":
                    prev = compact[-1][1]
                    if sum(a * b for a, b in zip(prev, val)) < 0.0:
                        val = [-float(v) for v in val]
                if val != compact[-1][1]:
                    compact.append([item[0], val])
            path = ["render", prop] if node == "__RENDER__" else ["nodes", node, prop]
            tr_interp = "STEP" if node == "__RENDER__" else interp
            tracks_out.append({"path": path, "interpolation": tr_interp, "keys": compact})
        return {"name": name, "tracks": tracks_out}


class VorkSceneBuilder:
    """Subject-agnostic Blender-space -> VORK v2 scene builder with C-speed binary packing & live FK."""

    def __init__(
        self,
        resolution: tuple[int, int] = (1280, 720),
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        if width is not None or height is not None:
            resolution = (int(width if width is not None else resolution[0]),
                          int(height if height is not None else resolution[1]))
        self.mats = VorkMaterials()
        self.buffers: dict[str, dict[str, Any]] = {}
        self._bin_chunks: list[bytes] = []
        self._bin_offset: int = 0
        self.geometry: dict[str, dict[str, Any]] = {}
        self.images: dict[str, dict[str, Any]] = {}
        self.programs: dict[str, dict[str, Any]] = {}
        self.compositor: list[dict[str, Any]] = []
        self.animation: list[dict[str, Any]] = []
        self.root_nodes: list[dict[str, Any]] = []
        self._node_world_bl: dict[str, np.ndarray] = {}
        self._node_parent: dict[str, str | None] = {}
        self._node_map: dict[str, dict[str, Any]] = {}
        self.resolution = list(resolution)
        self._mesh_counter = 0

    def _unique_name(self, base: str) -> str:
        clean = base.replace("/", "_").replace(" ", "_")
        if clean not in self._node_map and clean not in self.geometry:
            return clean
        self._mesh_counter += 1
        return f"{clean}_{self._mesh_counter}"

    def _add_bin_buffer(self, key: str, btype: str, arr: np.ndarray) -> str:
        dtype = np.dtype("<u4") if btype in ("u32", "uvec4") else (np.dtype("<i4") if btype == "i32" else np.dtype("<f4"))
        a = np.ascontiguousarray(arr, dtype=dtype)
        raw = a.tobytes()
        off = self._bin_offset
        self._bin_chunks.append(raw)
        self._bin_offset += len(raw)
        self.buffers[key] = {"type": btype, "file": "__PACKED_BIN__", "offset": off, "count": int(a.shape[0])}
        return key

    def _attach(self, node: dict[str, Any], parent: str | None) -> dict[str, Any]:
        self._node_map[node["name"]] = node
        self._node_parent[node["name"]] = parent
        if parent is None:
            self.root_nodes.append(node)
        else:
            self._node_map[parent].setdefault("children", []).append(node)
        return node

    def pivot(
        self,
        name: str,
        loc_bl: tuple[float, float, float],
        parent: str | None = None,
        rot_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> str:
        nm = self._unique_name(name)
        w = np.array(loc_bl, dtype=np.float64)
        self._node_world_bl[nm] = w
        rel = w - self._node_world_bl[parent] if parent is not None else w
        node: dict[str, Any] = {"name": nm, "type": "node", "translation": bl2v(rel)}
        if rot_bl != (0.0, 0.0, 0.0):
            node["rotation"] = bl_euler_to_vork_quat(rot_bl)
        self._attach(node, parent)
        return nm

    def set_rot_bl(self, node_name: str, rot_deg_xyz: tuple[float, float, float]) -> None:
        self._node_map[node_name]["rotation"] = bl_deg_to_vork_quat(rot_deg_xyz)

    def set_trans_bl(self, node_name: str, rel_loc_bl: tuple[float, float, float]) -> None:
        self._node_map[node_name]["translation"] = bl2v(rel_loc_bl)

    def world_transform_bl(self, node_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate exact current Forward Kinematics `(world_pos_bl, world_rot_mat3_bl)` for any node."""
        chain: list[str] = []
        cur: str | None = node_name
        while cur is not None:
            chain.append(cur)
            cur = self._node_parent.get(cur)
        chain.reverse()

        pos = np.zeros(3, dtype=np.float64)
        rot = np.eye(3, dtype=np.float64)
        for nm in chain:
            nd = self._node_map[nm]
            t_loc = v2bl(nd.get("translation", [0.0, 0.0, 0.0]))
            pos = pos + rot @ t_loc
            q = nd.get("rotation")
            if q is not None:
                rot = rot @ vork_quat_to_bl_mat3(q)
        return pos, rot

    def world_pos_bl(self, node_name: str) -> np.ndarray:
        return self.world_transform_bl(node_name)[0]

    def add_gltf_asset(
        self,
        name: str,
        glb_path: str | Path,
        *,
        loc_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot_deg_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        scale: float | tuple[float, float, float] = 1.0,
        parent: str | None = None,
        materials: dict[str, str] | None = None,
        nodes_overrides: dict[str, dict[str, Any]] | None = None,
        clip_index: int | None = None,
    ) -> str:
        """Mount a Blender-exported `.glb`/`.gltf` asset natively into a VORK scene (Hybrid Bridge).

        Supports material overrides (`materials={"SlotName": "vork_mat_id"}`), per-node ray visibility
        overrides (`nodes_overrides`), and native glTF armature/morph animation clips (`clip_index=0`).
        """
        nm = self._unique_name(name)
        w = np.array(loc_bl, dtype=np.float64)
        self._node_world_bl[nm] = w
        rel = w - self._node_world_bl[parent] if parent is not None else w
        sc = [scale, scale, scale] if isinstance(scale, (int, float)) else [float(scale[0]), float(scale[2]), float(scale[1])]
        node: dict[str, Any] = {
            "name": nm,
            "type": "asset",
            "file": str(Path(glb_path).resolve()),
            "translation": bl2v(rel),
            "scale": sc,
        }
        if rot_deg_bl != (0.0, 0.0, 0.0):
            node["rotation"] = bl_deg_to_vork_quat(rot_deg_bl)
        if materials:
            node["materials"] = dict(materials)
        if nodes_overrides:
            node["nodes"] = dict(nodes_overrides)
        self._attach(node, parent)
        if clip_index is not None:
            self.animation.append({"clip": {"target": nm, "index": int(clip_index)}})
        return nm

    def add_mesh(
        self,
        name: str,
        verts_bl: np.ndarray,
        tris: np.ndarray,
        mat_name: str,
        parent: str | None = None,
        *,
        loc_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        paint_vcol: bool | None = None,
        bottom_mult: tuple[float, float, float] = (0.76, 0.72, 0.70),
        top_mult: tuple[float, float, float] = (1.08, 1.05, 1.01),
        mottle_amp: float = 0.032,
        vcol_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        uvs: np.ndarray | None = None,
    ) -> str:
        nm = self._unique_name(name)
        w = np.array(loc_bl, dtype=np.float64)
        rel = w - self._node_world_bl[parent] if parent is not None else w

        verts_v = bl2v_np(verts_bl)
        norms_v = compute_vertex_normals(verts_v.astype(np.float64), tris)
        pos_key = self._add_bin_buffer(f"{nm}_pos", "vec3", verts_v)
        nrm_key = self._add_bin_buffer(f"{nm}_nrm", "vec3", norms_v)
        idx_key = self._add_bin_buffer(f"{nm}_idx", "u32", tris.reshape(-1))

        attrs: dict[str, Any] = {"POSITION": pos_key, "NORMAL": nrm_key}
        if uvs is not None:
            attrs["TEXCOORD_0"] = self._add_bin_buffer(f"{nm}_uv0", "vec2", np.asarray(uvs, dtype=np.float32))

        mat_def = self.mats.defs.get(mat_name, {})
        mat_uses_vcol = isinstance(mat_def.get("inputs", {}).get("base_color"), dict) and "attribute" in mat_def["inputs"]["base_color"]
        if paint_vcol or (paint_vcol is None and mat_uses_vcol):
            vcol = make_painterly_vcol(
                verts_bl, self.mats.base_rgb(mat_name),
                bottom_mult=bottom_mult, top_mult=top_mult, mottle_amp=mottle_amp, custom_fn=vcol_fn,
            )
            attrs["COLOR_0"] = self._add_bin_buffer(f"{nm}_col", "vec3", vcol)

        geo_key = f"geo_{nm}"
        self.geometry[geo_key] = {"topology": "triangles", "attributes": attrs, "indices": idx_key}
        node: dict[str, Any] = {
            "name": nm, "type": "mesh", "geometry": geo_key, "materials": [mat_name], "translation": bl2v(rel),
        }
        if rot_bl != (0.0, 0.0, 0.0):
            node["rotation"] = bl_euler_to_vork_quat(rot_bl)
        self._attach(node, parent)
        return nm

    def add_instanced_mesh(
        self,
        name: str,
        verts_bl: np.ndarray,
        tris: np.ndarray,
        mat_name: str,
        translations_bl: np.ndarray,
        *,
        rotations_bl_quat_xyzw: np.ndarray | None = None,
        yaw_rad_z: np.ndarray | None = None,
        scales_bl: np.ndarray | None = None,
        custom_attrs: dict[str, tuple[str, np.ndarray]] | None = None,
        parent: str | None = None,
        paint_vcol: bool | None = None,
        bottom_mult: tuple[float, float, float] = (0.76, 0.72, 0.70),
        top_mult: tuple[float, float, float] = (1.08, 1.05, 1.01),
        mottle_amp: float = 0.032,
        vcol_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        uvs: np.ndarray | None = None,
    ) -> str:
        """Mount one archetype mesh instanced N times via VORK 0.6.3 `node.instances` (zero triangle soup!).

        All inputs are in Blender Z-up (`bl2v(x, y, z) = (x, z, -y)`):
          - `translations_bl`: `(N, 3)` world/parent instance positions
          - `rotations_bl_quat_xyzw`: optional `(N, 4)` Z-up quaternions `(x, y, z, w)` -> conjugated to Y-up `(x, z, -y, w)`
          - `yaw_rad_z`: optional `(N,)` yaw angles around Blender +Z -> Y-up quaternions `(0, sin(a/2), 0, cos(a/2))`
          - `scales_bl`: optional `(N, 3)` `(sx, sy, sz)` -> Y-up `(sx, sz, sy)`
          - `custom_attrs`: optional `{col_name: (elem_type, ndarray)}` bound to material inputs (e.g. `{"INST_TINT": ("vec3", rgb)}`)
        """
        nm = self._unique_name(name)
        trans_bl = np.asarray(translations_bl, dtype=np.float32).reshape(-1, 3)
        n_inst = len(trans_bl)
        if n_inst == 0:
            return nm

        verts_v = bl2v_np(verts_bl)
        norms_v = compute_vertex_normals(verts_v.astype(np.float64), tris)
        pos_key = self._add_bin_buffer(f"{nm}_pos", "vec3", verts_v)
        nrm_key = self._add_bin_buffer(f"{nm}_nrm", "vec3", norms_v)
        idx_key = self._add_bin_buffer(f"{nm}_idx", "u32", tris.reshape(-1))

        attrs: dict[str, Any] = {"POSITION": pos_key, "NORMAL": nrm_key}
        if uvs is not None:
            attrs["TEXCOORD_0"] = self._add_bin_buffer(f"{nm}_uv0", "vec2", np.asarray(uvs, dtype=np.float32))

        mat_def = self.mats.defs.get(mat_name, {})
        mat_uses_vcol = isinstance(mat_def.get("inputs", {}).get("base_color"), dict) and "attribute" in mat_def["inputs"]["base_color"]
        if paint_vcol or (paint_vcol is None and mat_uses_vcol):
            vcol = make_painterly_vcol(
                verts_bl, self.mats.base_rgb(mat_name),
                bottom_mult=bottom_mult, top_mult=top_mult, mottle_amp=mottle_amp, custom_fn=vcol_fn,
            )
            attrs["COLOR_0"] = self._add_bin_buffer(f"{nm}_col", "vec3", vcol)

        geo_key = f"geo_{nm}"
        self.geometry[geo_key] = {"topology": "triangles", "attributes": attrs, "indices": idx_key}

        inst_attrs: dict[str, str] = {
            "TRANSLATION": self._add_bin_buffer(f"{nm}_inst_t", "vec3", bl2v_np(trans_bl)),
        }
        if rotations_bl_quat_xyzw is not None:
            q = np.asarray(rotations_bl_quat_xyzw, dtype=np.float32).reshape(n_inst, 4)
            qv = np.ascontiguousarray(np.column_stack([q[:, 0], q[:, 2], -q[:, 1], q[:, 3]]), dtype=np.float32)
            inst_attrs["ROTATION"] = self._add_bin_buffer(f"{nm}_inst_r", "vec4", qv)
        elif yaw_rad_z is not None:
            ha = 0.5 * np.asarray(yaw_rad_z, dtype=np.float32).reshape(n_inst)
            qv = np.zeros((n_inst, 4), dtype=np.float32)
            qv[:, 1] = np.sin(ha)
            qv[:, 3] = np.cos(ha)
            inst_attrs["ROTATION"] = self._add_bin_buffer(f"{nm}_inst_r", "vec4", qv)

        if scales_bl is not None:
            s = np.asarray(scales_bl, dtype=np.float32).reshape(n_inst, 3)
            sv = np.ascontiguousarray(np.column_stack([s[:, 0], s[:, 2], s[:, 1]]), dtype=np.float32)
            inst_attrs["SCALE"] = self._add_bin_buffer(f"{nm}_inst_s", "vec3", sv)

        if custom_attrs:
            for col_name, (elem_type, arr) in custom_attrs.items():
                a = np.asarray(arr)
                if len(a) != n_inst:
                    raise ValueError(f"Instance attribute '{col_name}' length {len(a)} != n_inst {n_inst}")
                inst_attrs[str(col_name)] = self._add_bin_buffer(f"{nm}_inst_{col_name}", str(elem_type), a)

        node: dict[str, Any] = {
            "name": nm,
            "type": "mesh",
            "geometry": geo_key,
            "materials": [mat_name],
            "translation": [0.0, 0.0, 0.0],
            "instances": {"attributes": inst_attrs},
        }
        self._attach(node, parent)
        return nm

    def add_hair_curves(
        self, name: str, curves_bl: list[list[tuple[float, float, float]]], widths: list[list[float]],
        mat_name: str, parent: str | None = None, loc_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> str:
        nm = self._unique_name(name)
        w = np.array(loc_bl, dtype=np.float64)
        rel = w - self._node_world_bl[parent] if parent is not None else w
        all_pts, all_w, counts = [], [], []
        for pts, ws in zip(curves_bl, widths):
            counts.append(len(pts))
            for p, wd in zip(pts, ws):
                all_pts.append(bl2v(p))
                all_w.append(float(wd))
        geo_key = f"geo_{nm}"
        self.geometry[geo_key] = {
            "topology": "curves",
            "attributes": {"POSITION": self._add_bin_buffer(f"{nm}_cpos", "vec3", np.asarray(all_pts, dtype=np.float32))},
            "curve_vertex_counts": self._add_bin_buffer(f"{nm}_ccnt", "u32", np.asarray(counts, dtype=np.uint32)),
            "widths": self._add_bin_buffer(f"{nm}_cwid", "f32", np.asarray(all_w, dtype=np.float32)),
        }
        node: dict[str, Any] = {
            "name": nm, "type": "mesh", "geometry": geo_key, "materials": [mat_name], "translation": bl2v(rel),
        }
        self._attach(node, parent)
        return nm

    def add_matte_cyclorama(
        self, name: str, image_path: str | Path, *,
        radius: float = 44.0, ang_left_deg: float = 146.0, ang_right_deg: float = 36.0,
        z_bot: float = -13.5, z_top: float = 34.0, center_y: float = -3.0,
        luminance: float = 1.40, parent: str | None = None,
    ) -> str:
        """Mount a high-res matte painting or vintage photo onto a curved horizon cyclorama."""
        img_key = f"{name}_img"
        mat_key = f"{name}_matte"
        self.images[img_key] = {"file": str(Path(image_path).resolve()), "wrap_s": "clamp_to_edge", "wrap_t": "clamp_to_edge"}
        self.mats.defs[mat_key] = {
            "inputs": {"base_weight": 0.0, "specular_weight": 0.0, "emission_color": {"image": img_key}, "emission_luminance": float(luminance)}
        }
        u_seg, v_seg = 48, 20
        a0, a1 = math.radians(ang_left_deg), math.radians(ang_right_deg)
        verts, uvs = [], []
        for j in range(v_seg + 1):
            vf = j / v_seg
            z = z_top * (1.0 - vf) + z_bot * vf
            for i in range(u_seg + 1):
                uf = i / u_seg
                th = a0 + (a1 - a0) * uf
                verts.append([radius * math.cos(th), center_y + radius * math.sin(th), z])
                uvs.append([uf, vf])
        tris = []
        for j in range(v_seg):
            for i in range(u_seg):
                a = j * (u_seg + 1) + i
                tris.append([a, a + u_seg + 2, a + 1])
                tris.append([a, a + u_seg + 1, a + u_seg + 2])
        return self.add_mesh(name, np.array(verts, dtype=np.float64), np.array(tris, dtype=np.uint32),
                             mat_key, parent, paint_vcol=False, uvs=np.array(uvs, dtype=np.float32))

    def install_sepia_compositor(
        self, *, sepia_strength: float = 0.88, mist_start: float = 10.0, mist_end: float = 38.0,
        mist_strength: float = 0.34, backdrop_depth: float = 42.0, vignette: float = 0.24,
    ) -> None:
        self.programs["studio_sepia_mist"] = {"source": SEPIA_MIST_SLANG}
        self.compositor = [{
            "name": "sepia_grade",
            "material": {
                "program": "studio_sepia_mist",
                "inputs": {
                    "color_in": {"channel": "color"}, "depth_in": {"channel": "depth"},
                    "sepia_strength": float(sepia_strength), "mist_start": float(mist_start),
                    "mist_end": float(mist_end), "mist_strength": float(mist_strength),
                    "backdrop_depth": float(backdrop_depth), "vignette": float(vignette),
                },
            },
        }]

    def install_depth_mist_compositor(
        self, *, mist_hex: str = "#b8c2cc", mist_start: float | None = None, mist_end: float | None = None,
        mist_strength: float = 0.35, backdrop_depth: float | None = None, vignette: float = 0.16,
        scene_radius: float | None = None,
    ) -> None:
        """Install GPU Slang depth-mist + subtle vignette. Pass `scene_radius` to auto-scale mist bounds."""
        if scene_radius is not None:
            sr = max(1.0, float(scene_radius))
            ms = float(mist_start) if mist_start is not None else max(10.0, sr * 1.1)
            me = float(mist_end) if mist_end is not None else max(38.0, sr * 5.2)
            bd = float(backdrop_depth) if backdrop_depth is not None else max(42.0, sr * 5.8)
        else:
            ms = 10.0 if mist_start is None else float(mist_start)
            me = 38.0 if mist_end is None else float(mist_end)
            bd = 42.0 if backdrop_depth is None else float(backdrop_depth)
        self.programs["studio_depth_mist"] = {"source": DEPTH_MIST_SLANG}
        self.compositor = [{
            "name": "depth_mist",
            "material": {
                "program": "studio_depth_mist",
                "inputs": {
                    "color_in": {"channel": "color"}, "depth_in": {"channel": "depth"},
                    "mist_color": hex_to_linear(mist_hex), "mist_start": ms,
                    "mist_end": me, "mist_strength": float(mist_strength),
                    "backdrop_depth": bd, "vignette": float(vignette),
                },
            },
        }]

    def install_stratified_floor_mist_compositor(
        self,
        *,
        floor_mist_hex: str = "#6b543c",
        upper_mist_hex: str = "#16202a",
        mist_start: float = 4.0,
        mist_end: float | None = None,
        floor_mist_strength: float = 0.32,
        upper_mist_strength: float = 0.06,
        cam_eye_z: float = 1.75,
        cam_pitch_deg: float = 0.0,
        vfov_deg: float = 38.0,
        floor_z: float = 0.0,
        scale_height_m: float = 1.65,
        backdrop_depth: float | None = None,
        vignette: float = 0.14,
        scene_radius: float | None = None,
    ) -> None:
        """Install height-exponential floor-stratified GPU Slang mist compositor.

        Concentrates atmospheric scatter in the lowest `0.0..scale_height_m` layer above `floor_z`
        (catching grazing lamp bounce around foreground plinths & channels) while keeping high
        ceilings and overhead architectural features crisp for foreground-to-midground parallax.
        """
        sr = max(1.0, float(scene_radius)) if scene_radius is not None else 45.0
        me = float(mist_end) if mist_end is not None else max(28.0, sr * 0.95)
        bd = float(backdrop_depth) if backdrop_depth is not None else max(120.0, sr * 4.5)
        self.programs["studio_stratified_floor_mist"] = {"source": STRATIFIED_FLOOR_MIST_SLANG}
        self.compositor = [{
            "name": "stratified_floor_mist",
            "material": {
                "program": "studio_stratified_floor_mist",
                "inputs": {
                    "color_in": {"channel": "color"},
                    "depth_in": {"channel": "depth"},
                    "floor_mist_color": hex_to_linear(floor_mist_hex),
                    "upper_mist_color": hex_to_linear(upper_mist_hex),
                    "mist_start": float(mist_start),
                    "mist_end": me,
                    "floor_mist_strength": float(floor_mist_strength),
                    "upper_mist_strength": float(upper_mist_strength),
                    "backdrop_depth": bd,
                    "cam_eye_z": float(cam_eye_z),
                    "cam_pitch_rad": math.radians(float(cam_pitch_deg)),
                    "vfov_rad": math.radians(float(vfov_deg)),
                    "floor_z": float(floor_z),
                    "scale_height_m": float(scale_height_m),
                    "vignette": float(vignette),
                },
            },
        }]

    def add_target_node(self, name: str, loc_bl: tuple[float, float, float]) -> str:
        """Add an empty named `node` usable as an animated camera look-at target."""
        nm = self._unique_name(name)
        self._node_world_bl[nm] = np.array(loc_bl, dtype=np.float64)
        self._attach({"name": nm, "type": "node", "translation": bl2v(loc_bl)}, None)
        return nm

    def animate_camera_lookat(
        self,
        cam_name: str,
        eyes_bl: Sequence[tuple[float, float, float]],
        targets_bl: Sequence[tuple[float, float, float]],
        *,
        fps: int = 36,
        lens_mm: float = 24.0,
        sensor_width: float = 36.0,
        sensor_height: float = 20.25,
        target_node_name: str | None = None,
        track_name: str | None = None,
        interpolation: str = "LINEAR",
    ) -> tuple[str, str]:
        """Public API to create and animate a look-at camera + target node without touching `_node_map`."""
        n = min(len(eyes_bl), len(targets_bl))
        if n < 1:
            raise ValueError("animate_camera_lookat requires at least 1 keyframe")
        tgt_nm = self.add_target_node(target_node_name or f"{cam_name}_target", tuple(targets_bl[0]))
        cam_nm = self.add_camera(
            cam_name,
            tuple(eyes_bl[0]),
            tuple(targets_bl[0]),
            lens=float(lens_mm),
            sensor_width=float(sensor_width),
            sensor_height=float(sensor_height),
        )
        self._node_map[cam_nm]["target"] = tgt_nm
        eye_keys = [[f"{k}/{int(fps)}", bl2v(tuple(eyes_bl[k]))] for k in range(n)]
        tgt_keys = [[f"{k}/{int(fps)}", bl2v(tuple(targets_bl[k]))] for k in range(n)]
        self.animation.append({
            "name": track_name or f"{cam_nm}_lookat_anim",
            "tracks": [
                {"path": ["nodes", cam_nm, "translation"], "interpolation": interpolation, "keys": eye_keys},
                {"path": ["nodes", tgt_nm, "translation"], "interpolation": interpolation, "keys": tgt_keys},
            ],
        })
        return cam_nm, tgt_nm

    def add_box(
        self,
        name: str,
        size_bl: tuple[float, float, float],
        mat_name: str,
        *,
        loc_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rnd: float = 0.0,
        subdiv: int = 4,
        parent: str | None = None,
    ) -> str:
        """Add an axis-aligned (or beveled rounded) box primitive in Blender space (`size_bl` = full W, D, H)."""
        hx, hy, hz = float(size_bl[0]) * 0.5, float(size_bl[1]) * 0.5, float(size_bl[2]) * 0.5
        if rnd > 0.0:
            V_b, T_b = mesh_rounded_box(hx, hy, hz, rnd=rnd, subdiv=subdiv)
        else:
            V_b = np.array([
                [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
            ], dtype=np.float64)
            T_b = np.array([
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
            ], dtype=np.uint32)
        return self.add_mesh(name, V_b, T_b, mat_name, parent=parent, loc_bl=loc_bl, rot_bl=rot_bl, paint_vcol=False)

    def add_env_light(
        self,
        name: str = "env_light",
        color_hex: str = "#ffffff",
        *,
        energy: float = 0.85,
        parent: str | None = None,
    ) -> str:
        """Add a VORK v2 environment sky/fill light (`shape='environment'`)."""
        nm = self._unique_name(name)
        node: dict[str, Any] = {
            "name": nm,
            "type": "light",
            "shape": "environment",
            "color": hex_to_linear(color_hex),
            "energy": float(energy),
        }
        self._attach(node, parent)
        return nm

    def add_sun_light(
        self,
        name: str,
        pos_bl: tuple[float, float, float],
        target_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        color_hex: str = "#fff5e6",
        energy: float = 3.2,
        angle: float = 0.08,
        parent: str | None = None,
    ) -> str:
        """Add a directional VORK v2 sun light (`shape='sun'`) aimed from `pos_bl` to `target_bl`."""
        nm = self._unique_name(name)
        node: dict[str, Any] = {
            "name": nm,
            "type": "light",
            "shape": "sun",
            "translation": bl2v(pos_bl),
            "target": bl2v(target_bl),
            "color": hex_to_linear(color_hex),
            "energy": float(energy),
            "angle": float(angle),
        }
        self._attach(node, parent)
        return nm

    def add_area_light(
        self,
        name: str,
        pos_bl: tuple[float, float, float],
        target_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
        *,
        color_hex: str = "#fff5e6",
        energy: float = 12.0,
        size: tuple[float, float] | float = (2.0, 2.0),
        shape: str = "rectangle",
        parent: str | None = None,
    ) -> str:
        """Add a rectangular/elliptical VORK v2 studio area light (`shape='rectangle'|'ellipse'`) aimed from `pos_bl` to `target_bl`."""
        nm = self._unique_name(name)
        sx, sy = (float(size), float(size)) if isinstance(size, (int, float)) else (float(size[0]), float(size[1]))
        node: dict[str, Any] = {
            "name": nm,
            "type": "light",
            "shape": str(shape),
            "translation": bl2v(pos_bl),
            "target": bl2v(target_bl),
            "color": hex_to_linear(color_hex),
            "energy": float(energy),
            "size": sx,
            "size_y": sy,
        }
        self._attach(node, parent)
        return nm

    def add_point_light(
        self,
        name: str,
        pos_bl: tuple[float, float, float],
        *,
        color_hex: str = "#ffd28a",
        energy: float | None = None,
        reach_m: float | None = None,
        target_irradiance: float = 8.0,
        radius: float = 0.12,
        parent: str | None = None,
    ) -> str:
        """Add an omnidirectional VORK v2 point light (`shape='point'`) at `pos_bl`.

        For macro chambers/monuments, pass `reach_m` (and optional `target_irradiance`) to compute
        physical inverse-square energy (`target_irradiance * reach_m**2`) automatically instead of
        guessing wattage by hand. Passing both `energy` and `reach_m` raises `ValueError`.
        """
        if energy is not None and reach_m is not None:
            raise ValueError(
                f"add_point_light({name!r}): pass either 'energy' or 'reach_m', not both "
                f"(got energy={energy}, reach_m={reach_m})."
            )
        if reach_m is not None:
            if float(reach_m) <= 0.0:
                raise ValueError(f"add_point_light({name!r}): reach_m must be > 0 (got {reach_m}).")
            eff_energy = float(target_irradiance) * (float(reach_m) ** 2)
        else:
            eff_energy = 8.0 if energy is None else float(energy)
        nm = self._unique_name(name)
        node: dict[str, Any] = {
            "name": nm,
            "type": "light",
            "shape": "point",
            "translation": bl2v(pos_bl),
            "color": hex_to_linear(color_hex),
            "energy": eff_energy,
            "radius": float(radius),
        }
        self._attach(node, parent)
        return nm

    def add_studio_stage(
        self,
        *,
        floor_hex: str = "#26242a",
        floor_size: float = 24.0,
        env_hex: str = "#384050",
        env_energy: float = 0.55,
        key_hex: str = "#fff2dc",
        key_energy: float = 3.4,
        rim_hex: str = "#8ab4f8",
        rim_energy: float = 1.6,
        target_bl: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> dict[str, str]:
        """Add a balanced subject-agnostic turntable floor + env + warm key + cool rim studio stage."""
        floor_mat = self.mats.flat("studio_stage_floor", floor_hex, rough=0.84)
        floor_nm = self.add_box(
            "studio_floor",
            (floor_size, floor_size, 0.2),
            floor_mat,
            loc_bl=(0.0, 0.0, -0.1),
        )
        env_nm = self.add_env_light("studio_env", env_hex, energy=env_energy)
        key_nm = self.add_sun_light("studio_key", (4.5, -6.0, 6.5), target_bl, color_hex=key_hex, energy=key_energy, angle=0.07)
        rim_nm = self.add_sun_light("studio_rim", (-5.5, 5.5, 4.5), target_bl, color_hex=rim_hex, energy=rim_energy, angle=0.10)
        return {"floor": floor_nm, "env": env_nm, "key": key_nm, "rim": rim_nm}

    def add_camera(
        self, name: str, pos_bl: tuple[float, float, float], target_bl: tuple[float, float, float],
        *, lens: float = 50.0, lens_mm: float | None = None, sensor_width: float = 36.0, sensor_height: float = 24.0,
        sensor_fit: str = "auto", use_dof: bool = False, fstop: float = 4.0,
        focus_distance: float | None = None, shift: tuple[float, float] = (0.0, 0.0),
        clip_start: float | None = None, clip_end: float | None = None,
    ) -> str:
        """Add a perspective camera matching Blender's exact `sensor_fit='AUTO'` portrait/landscape optics.

        Automatically scales `clip_end` (`max(200.0, dist * 6.0)`) and `clip_start` when omitted so
        macro architectural shots never silently clip against the puppet-scale `200 m` far plane.
        """
        lens_eff = float(lens if lens_mm is None else lens_mm)
        pos_v, tgt_v = bl2v(pos_bl), bl2v(target_bl)
        dist = math.dist(pos_v, tgt_v)
        cs = float(clip_start) if clip_start is not None else (0.05 if dist <= 50.0 else min(0.5, dist * 0.0015))
        ce = float(clip_end) if clip_end is not None else max(200.0, dist * 6.0)
        w_px, h_px = int(self.resolution[0]), int(self.resolution[1])
        fit_norm = sensor_fit.lower()
        if fit_norm == "auto":
            if w_px >= h_px:
                fit_fields: dict[str, Any] = {"fit": "horizontal", "sensor_width": float(sensor_width), "sensor_height": float(sensor_height)}
            else:
                # Matches Blender AUTO portrait semantics: sensor_width spans vertical axis
                fit_fields = {"fit": "vertical", "sensor_width": float(sensor_width), "sensor_height": float(sensor_width)}
        else:
            fit_fields = {"fit": fit_norm, "sensor_width": float(sensor_width), "sensor_height": float(sensor_height)}
        inputs: dict[str, Any] = {
            "lens": lens_eff,
            "clip_start": cs,
            "clip_end": ce,
            **fit_fields,
        }
        if shift != (0.0, 0.0):
            inputs["shift"] = [float(shift[0]), float(shift[1])]
        if use_dof:
            fd = float(focus_distance) if focus_distance is not None else dist
            min_fd = lens_eff * 0.001 + 0.05
            inputs["use_dof"] = True
            inputs["focus_distance"] = max(min_fd, fd)
            inputs["aperture_fstop"] = float(fstop)
        self._attach({"name": name, "type": "camera", "translation": pos_v, "target": tgt_v,
                      "material": {"program": "std/camera", "inputs": inputs}}, None)
        return name

    def frame_bbox_camera(
        self,
        name: str,
        bbox_min_bl: tuple[float, float, float] | list[float],
        bbox_max_bl: tuple[float, float, float] | list[float],
        *,
        azimuth_deg: float = -50.0,
        elevation_deg: float = 20.0,
        eye_z_bl: float | None = None,
        lens: float = 26.0,
        margin: float = 0.12,
        sensor_width: float = 36.0,
        sensor_height: float = 24.0,
        sensor_fit: str = "auto",
        min_distance: float = 0.5,
    ) -> dict[str, Any]:
        """Analytically place a camera that frames all 8 corners of a Blender-space bounding box with headroom.

        - `azimuth_deg`: angle in XY plane from `+X` (`-90°` = front `-Y`, `-50°` = front-right 3/4).
        - `eye_z_bl`: if set (e.g. `1.75` for human eye-level), locks camera Z and solves horizontal
          standoff + pitch target so both ground base and towering crown fit cleanly inside `margin`.
        """
        bmin = np.asarray(bbox_min_bl, dtype=np.float64)
        bmax = np.asarray(bbox_max_bl, dtype=np.float64)
        center = 0.5 * (bmin + bmax)
        corners = np.array(
            [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
            dtype=np.float64,
        )

        w_px, h_px = int(self.resolution[0]), int(self.resolution[1])
        aspect = w_px / max(h_px, 1)
        fit_norm = sensor_fit.lower()
        if (fit_norm == "auto" and w_px >= h_px) or fit_norm == "horizontal":
            tan_hx = (0.5 * float(sensor_width)) / float(lens)
            tan_hy = tan_hx / aspect
        else:
            tan_hy = (0.5 * float(sensor_width if fit_norm == "auto" else sensor_height)) / float(lens)
            tan_hx = tan_hy * aspect

        fill = max(0.20, 1.0 - 2.0 * float(margin))
        az = math.radians(float(azimuth_deg))
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        diag = float(np.linalg.norm(bmax - bmin))

        if eye_z_bl is None:
            el = math.radians(float(elevation_deg))
            # Unit vector from target -> camera
            out_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
            fwd = -out_dir
            right = np.cross(fwd, world_up)
            right /= max(np.linalg.norm(right), 1e-12)
            up = np.cross(right, fwd)
            rel = corners - center
            req_d = float(min_distance)
            for c in rel:
                cf = float(np.dot(c, fwd))
                cr = abs(float(np.dot(c, right)))
                cu = abs(float(np.dot(c, up)))
                req_d = max(req_d, cr / (fill * tan_hx) - cf, cu / (fill * tan_hy) - cf)
            pos = center + out_dir * req_d
            target = center
        else:
            # Fixed eye-level Z: jointly solve horizontal standoff AND pitch/target Z so all 8
            # bbox corners are vertically centered and fit cleanly inside `margin`.
            horiz_dir = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
            target = center.copy()
            req_horiz = max(float(min_distance), diag * 0.9)
            max_pitch = math.radians(80.0)
            for _ in range(12):
                pos = np.array([center[0] + horiz_dir[0] * req_horiz, center[1] + horiz_dir[1] * req_horiz, float(eye_z_bl)])
                fwd = target - pos
                fwd /= max(np.linalg.norm(fwd), 1e-12)
                right = np.cross(fwd, world_up)
                right /= max(np.linalg.norm(right), 1e-12)
                up = np.cross(right, fwd)

                # Center vertical angular span of all 8 corners by updating pitch -> target[2]
                v_corners = corners - pos
                depths = v_corners @ fwd
                if float(depths.min()) <= 1e-3:
                    req_horiz = max(req_horiz * 1.5, float(min_distance) + diag)
                    continue
                v_angles = np.arctan2(v_corners @ up, depths)
                cur_pitch = math.asin(max(-0.9999, min(0.9999, float(fwd[2]))))
                new_pitch = max(-max_pitch, min(max_pitch, cur_pitch + 0.5 * (float(v_angles.min()) + float(v_angles.max()))))
                target[2] = float(eye_z_bl) + req_horiz * math.tan(new_pitch)

                # Recompute basis at recentered pitch and solve required distance along that ray
                fwd = target - pos
                fwd /= max(np.linalg.norm(fwd), 1e-12)
                right = np.cross(fwd, world_up)
                right /= max(np.linalg.norm(right), 1e-12)
                up = np.cross(right, fwd)
                rel = corners - target
                req_d = float(min_distance)
                for c in rel:
                    cf = float(np.dot(c, fwd))
                    cr = abs(float(np.dot(c, right)))
                    cu = abs(float(np.dot(c, up)))
                    req_d = max(req_d, cr / (fill * tan_hx) - cf, cu / (fill * tan_hy) - cf)
                req_horiz = max(float(min_distance), req_d * math.cos(new_pitch))
                target[2] = float(eye_z_bl) + req_horiz * math.tan(new_pitch)
            pos = np.array([center[0] + horiz_dir[0] * req_horiz, center[1] + horiz_dir[1] * req_horiz, float(eye_z_bl)])

        pos_t = (round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3))
        tgt_t = (round(float(target[0]), 3), round(float(target[1]), 3), round(float(target[2]), 3))
        dist = math.dist(pos_t, tgt_t)
        clip_end = max(200.0, dist * 5.0 + diag * 2.5)
        self.add_camera(
            name, pos_t, tgt_t,
            lens=lens, sensor_width=sensor_width, sensor_height=sensor_height,
            sensor_fit=sensor_fit, clip_end=clip_end,
        )
        return {"name": name, "pos_bl": pos_t, "target_bl": tgt_t, "distance": round(dist, 3), "clip_end": round(clip_end, 1)}

    def build_scene_dict(
        self, camera_name: str, *, exposure: float = 0.0, agx_look: str = "medium_high_contrast",
        view_transform: str = "agx", bg_hex: str | None = None, duration: float | None = None,
        fps: int | str | None = None,
    ) -> dict[str, Any]:
        """Build a VORK v2 scene dict. `view_transform` accepts `'agx'`, `'filmic'` (`blender/filmic`), or `'standard'`."""
        render_cfg: dict[str, Any] = {"resolution": self.resolution, "camera": camera_name}
        if bg_hex is not None:
            render_cfg["background"] = hex_to_linear(bg_hex)
        if duration is not None:
            render_cfg["duration"] = duration
        if fps is not None:
            render_cfg["fps"] = fps
        vt = view_transform.lower()
        view_prog = {"agx": "std/agx", "filmic": "blender/filmic", "standard": "std/standard"}.get(vt, view_transform)
        view_inputs: dict[str, Any] = {"exposure": float(exposure)}
        if view_prog in ("std/agx", "blender/filmic") and agx_look:
            view_inputs["look"] = agx_look
        comp: dict[str, Any] = {"space": "3d", "view": {"program": view_prog, "inputs": view_inputs}}
        if self.compositor:
            comp["compositor"] = self.compositor
        doc: dict[str, Any] = {
            "version": 2, "buffers": self.buffers, "geometry": self.geometry,
            "materials": self.mats.defs, "nodes": self.root_nodes, "composition": comp, "render": render_cfg,
        }
        if self.images:
            doc["images"] = self.images
        if self.programs:
            doc["programs"] = self.programs
        if self.animation:
            doc["animation"] = self.animation
        return doc

    def write_packed(
        self,
        doc: dict[str, Any],
        out_dir: str | Path,
        stem: str,
        *,
        shared_bin_name: str | None = None,
    ) -> Path:
        """Write compact JSON + single packed little-endian `.buffers.bin` in milliseconds.

        When `shared_bin_name` is provided (or points to a shared `.buffers.bin`), multiple scenes
        with identical binary buffers reuse one file on disk instead of duplicating hundreds of MB.
        """
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        bin_name = shared_bin_name if shared_bin_name else f"{stem}.buffers.bin"
        if self._bin_chunks:
            blob = b"".join(self._bin_chunks)
            bin_path = out_p / bin_name
            if not (shared_bin_name and bin_path.is_file() and bin_path.stat().st_size == len(blob)):
                bin_path.write_bytes(blob)
            for bdef in self.buffers.values():
                f_cur = str(bdef.get("file", ""))
                if f_cur == "__PACKED_BIN__" or f_cur.endswith(".buffers.bin"):
                    bdef["file"] = bin_name
        scene_path = out_p / f"{stem}.scene.json"
        scene_path.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False))
        return scene_path


# ============================================================================
# 7. Warm-Session Pre-Render Probe Strip & Full Stop-Motion Burst Helpers
# ============================================================================

def run_vork_probes(
    builder: VorkSceneBuilder,
    doc: dict[str, Any],
    probes: list[tuple[str, str, str | None]],
    out_dir: str | Path,
    slug: str,
    *,
    profile: str = "std/final",
    samples: int | None = None,
    cols: int = 2,
) -> Path:
    """Purge stale probes, render `(label, time_rational, cam_override_or_None)` in one warm Session,
    and emit `<slug>.probe.strip.png`."""
    vork = _import_vork()
    out_p = Path(out_dir)
    probes_dir = out_p / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    for stale in probes_dir.glob("*.png"):
        stale.unlink()

    scene_path = builder.write_packed(doc, probes_dir, f"{slug}_probe")
    set_opts = {"samples": samples} if samples is not None else None
    imgs: list[tuple[str, Image.Image, float]] = []

    with vork.Session() as sess:
        sess.open(scene_path)
        prev_override = False
        for label, t_rat, cam_ov in probes:
            if cam_ov is not None:
                doc_ov = dict(doc)
                doc_ov["render"] = dict(doc["render"], camera=cam_ov)
                if "animation" in doc:
                    doc_ov["animation"] = [
                        {**layer, "tracks": [tr for tr in layer.get("tracks", []) if tr.get("path") != ["render", "camera"]]}
                        for layer in doc["animation"]
                    ]
                sess.open(doc_ov, base=probes_dir)
                prev_override = True
            elif prev_override:
                sess.open(scene_path)
                prev_override = False

            img_p = probes_dir / f"{label}.png"
            t0 = time.perf_counter()
            res = sess.render(str(img_p), at=t_rat, profile=profile, set=set_opts)
            dt = time.perf_counter() - t0
            warns = res.get("warnings") if isinstance(res, dict) else None
            exp = res.get("exposure") if isinstance(res, dict) else None
            exp_txt = ""
            if isinstance(exp, dict):
                clipped = exp.get("clipped_fraction", exp.get("clipped"))
                if isinstance(clipped, (int, float)):
                    exp_txt = f"  clipped={clipped:.2%}"
            print(f"  [vork probe] {label:24s} -> {dt:.2f}s{exp_txt}")
            if warns:
                for w_msg in warns:
                    print(f"    [vork warning] {w_msg}")
            imgs.append((label, Image.open(img_p).convert("RGB"), dt))

    rows = math.ceil(len(imgs) / cols)
    w, h = imgs[0][1].size
    pad = 10
    sheet = Image.new("RGB", (cols * w + (cols + 1) * pad, rows * h + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype(DEFAULT_FONT_REG, max(16, h // 28))
    except Exception:
        font = ImageFont.load_default()
    for idx, (label, im, dt) in enumerate(imgs):
        r, c = divmod(idx, cols)
        x0, y0 = pad + c * (w + pad), pad + r * (h + pad)
        sheet.paste(im, (x0, y0))
        tag = f" {label} ({dt:.2f}s) "
        bb = draw.textbbox((0, 0), tag, font=font)
        draw.rectangle([x0 + 8, y0 + 8, x0 + 20 + (bb[2] - bb[0]), y0 + 16 + (bb[3] - bb[1])], fill=(16, 18, 24))
        draw.text((x0 + 14, y0 + 11), tag, fill=(238, 240, 244), font=font)

    strip_path = out_p / f"{slug}.probe.strip.png"
    sheet.save(strip_path)
    manifest_path = out_p / f"{slug}.probe.manifest.json"
    manifest_data = {
        "slug": slug,
        "strip_path": str(strip_path.resolve()),
        "probes_dir": str(probes_dir.resolve()),
        "tiles": [
            {
                "label": label,
                "path": str((probes_dir / f"{label}.png").resolve()),
                "time": probes[idx][1],
                "camera": probes[idx][2],
                "seconds": round(dt, 3),
            }
            for idx, (label, _im, dt) in enumerate(imgs)
        ],
    }
    manifest_path.write_text(json.dumps(manifest_data, indent=2) + "\n", encoding="utf-8")
    return strip_path


def audit_glb_uv_stretch(
    glb_path: str | Path,
    *,
    max_median_stretch: float = 1.35,
    max_p95_stretch: float = 2.25,
    ignore_materials: Sequence[str] = (),
) -> dict[str, Any]:
    """Shift-left pure-Python GLB UV texel-aspect stretch auditor (zero Blender dependency, <0.2 s).

    Reads `POSITION`, `TEXCOORD_0`, indices, and embedded baseColor image aspect ratios directly
    from a glTF 2.0 binary `.glb` and computes exact metric-tensor anisotropy `sqrt(l1 / l2)`
    per material slot, catching stretched murals or elliptical domes before GPU rendering.
    """
    import io
    import struct

    raw = Path(glb_path).read_bytes()
    if raw[:4] != b"glTF":
        raise ValueError(f"Not a binary glTF (.glb) file: {glb_path}")
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        raise ValueError("Missing JSON chunk in GLB")
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    bin_off = 20 + j_len
    bin_buf = b""
    if bin_off + 8 <= len(raw):
        b_len, b_type = struct.unpack_from("<II", raw, bin_off)
        if b_type == 0x004E4942:
            bin_buf = raw[bin_off + 8 : bin_off + 8 + b_len]

    bvs = gltf.get("bufferViews", [])
    accs = gltf.get("accessors", [])
    mats = gltf.get("materials", [])
    texs = gltf.get("textures", [])
    imgs = gltf.get("images", [])

    comp_dtype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read_acc(acc_idx: int) -> np.ndarray:
        a = accs[acc_idx]
        bv = bvs[a["bufferView"]]
        dt = np.dtype(comp_dtype[a["componentType"]])
        cnt = int(a["count"])
        nc = type_cnt[a["type"]]
        off = int(bv.get("byteOffset", 0)) + int(a.get("byteOffset", 0))
        stride = int(bv.get("byteStride", 0))
        item_bytes = dt.itemsize * nc
        if stride and stride != item_bytes:
            arr = np.empty((cnt, nc), dtype=dt)
            for i in range(cnt):
                arr[i] = np.frombuffer(bin_buf, dtype=dt, count=nc, offset=off + i * stride)
            return arr.astype(np.float64) if dt == np.float32 else arr
        arr = np.frombuffer(bin_buf, dtype=dt, count=cnt * nc, offset=off)
        arr = arr.reshape((cnt, nc)) if nc > 1 else arr
        return arr.astype(np.float64) if dt == np.float32 else arr

    # Resolve baseColor texture aspect ratio (width / height) per material index
    mat_aspect: dict[int, float] = {}
    for mi, m in enumerate(mats):
        bct = m.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if not bct:
            continue
        t_idx = bct.get("index")
        if t_idx is None or t_idx >= len(texs):
            continue
        im_idx = texs[t_idx].get("source")
        if im_idx is None or im_idx >= len(imgs):
            continue
        im_def = imgs[im_idx]
        bv_idx = im_def.get("bufferView")
        if bv_idx is not None and bv_idx < len(bvs):
            bv = bvs[bv_idx]
            off = int(bv.get("byteOffset", 0))
            ln = int(bv["byteLength"])
            try:
                with Image.open(io.BytesIO(bin_buf[off : off + ln])) as pil_im:
                    if pil_im.height > 0:
                        mat_aspect[mi] = float(pil_im.width) / float(pil_im.height)
            except Exception:
                pass

    ign = set(ignore_materials)
    by_slot: dict[str, list[float]] = {}
    slot_asp: dict[str, float] = {}
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs or "TEXCOORD_0" not in attrs:
                continue
            mi = prim.get("material")
            mname = mats[mi].get("name", f"mat_{mi}") if (mi is not None and mi < len(mats)) else "default"
            if mname in ign:
                continue
            asp = mat_aspect.get(mi, 1.0) if mi is not None else 1.0
            slot_asp[mname] = asp
            pos = _read_acc(attrs["POSITION"])
            uv = _read_acc(attrs["TEXCOORD_0"])
            if "indices" in prim:
                idx = _read_acc(prim["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                idx = np.arange(len(pos) - (len(pos) % 3), dtype=np.int64).reshape(-1, 3)
            p0, p1, p2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
            u0, u1, u2 = uv[idx[:, 0]], uv[idx[:, 1]], uv[idx[:, 2]]
            e1, e2 = p1 - p0, p2 - p0
            du1, dv1 = (u1[:, 0] - u0[:, 0]) * asp, (u1[:, 1] - u0[:, 1])
            du2, dv2 = (u2[:, 0] - u0[:, 0]) * asp, (u2[:, 1] - u0[:, 1])
            det = du1 * dv2 - du2 * dv1
            valid = np.abs(det) > 1e-10
            if not np.any(valid):
                continue
            det_v = det[valid][:, None]
            T = (e1[valid] * dv2[valid][:, None] - e2[valid] * dv1[valid][:, None]) / det_v
            B = (-e1[valid] * du2[valid][:, None] + e2[valid] * du1[valid][:, None]) / det_v
            g11 = np.sum(T * T, axis=1)
            g22 = np.sum(B * B, axis=1)
            g12 = np.sum(T * B, axis=1)
            tr = g11 + g22
            disc = np.sqrt(np.maximum(0.0, (g11 - g22) ** 2 + 4.0 * g12 * g12))
            l1 = 0.5 * (tr + disc)
            l2 = np.maximum(1e-12, 0.5 * (tr - disc))
            ratios = np.sqrt(l1 / l2)
            by_slot.setdefault(mname, []).extend(ratios.tolist())

    slots_report: dict[str, dict[str, Any]] = {}
    violations: list[dict[str, Any]] = []
    for mname, vals in sorted(by_slot.items()):
        a = np.asarray(vals, dtype=np.float64)
        med = float(np.median(a))
        p95 = float(np.percentile(a, 95))
        mx = float(np.max(a))
        rec = {
            "triangles": int(len(a)),
            "tex_aspect": round(slot_asp.get(mname, 1.0), 3),
            "median": round(med, 3),
            "p95": round(p95, 3),
            "max": round(mx, 3),
        }
        slots_report[mname] = rec
        # Flag textured slots (or any slot) exceeding median or p95 thresholds
        if mname in {mats[mi].get("name", f"mat_{mi}") for mi in mat_aspect} and (med > max_median_stretch or p95 > max_p95_stretch):
            violations.append({"material": mname, **rec})

    return {
        "ok": len(violations) == 0,
        "glb": str(glb_path),
        "textured_slots_audited": len(mat_aspect),
        "slots": slots_report,
        "violations": violations,
    }


def render_vork_burst(
    builder: VorkSceneBuilder,
    doc: dict[str, Any],
    out_dir: str | Path,
    slug: str,
    *,
    num_frames: int,
    fps_render: int = 12,
    profile: str = "std/final",
    samples: int | None = None,
    strip_count: int = 8,
) -> dict[str, Any]:
    """Render a full stop-motion frame burst (`frame_0001.png` compatible with `tools/stopmo_stitch.sh`)
    in one warm GPU `vork.Session`, emitting `<slug>.strip.png` and `receipt.json`."""
    vork = _import_vork()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    for stale in out_p.glob("frame_*.png"):
        stale.unlink()

    scene_path = builder.write_packed(doc, out_p, slug)
    set_opts = {"samples": samples} if samples is not None else None
    t_all = time.perf_counter()

    warnings_seen: list[str] = []
    with vork.Session() as sess:
        sess.open(scene_path)
        for k in range(num_frames):
            out_png = out_p / f"frame_{k + 1:04d}.png"
            t0 = time.perf_counter()
            res = sess.render(str(out_png), at=f"{k}/{fps_render}", profile=profile, set=set_opts)
            if isinstance(res, dict) and res.get("warnings"):
                for w_msg in res["warnings"]:
                    if w_msg not in warnings_seen:
                        warnings_seen.append(str(w_msg))
                        print(f"  [vork warning] {w_msg}")
            if k % 24 == 0 or k == num_frames - 1:
                print(f"  [vork {profile}] {k + 1:4d}/{num_frames}  last={time.perf_counter() - t0:.2f}s  elapsed={time.perf_counter() - t_all:.1f}s")

    total_s = time.perf_counter() - t_all
    pick_ks = [min(num_frames - 1, int(round(i * (num_frames - 1) / max(1, strip_count - 1)))) for i in range(strip_count)]
    tiles = [Image.open(out_p / f"frame_{k + 1:04d}.png").convert("RGB") for k in pick_ks]
    tw, th = tiles[0].size[0] // 2, tiles[0].size[1] // 2
    cols = min(4, strip_count)
    rows = math.ceil(strip_count / cols)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 10, rows * th + (rows + 1) * 10), (18, 18, 22))
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((tw, th), Image.Resampling.LANCZOS), (10 + c * (tw + 10), 10 + r * (th + 10)))
    strip_path = out_p / f"{slug}.strip.png"
    sheet.save(strip_path)

    receipt = {
        "engine": "vork",
        "slug": slug,
        "profile": profile,
        "samples": samples,
        "resolution": builder.resolution,
        "fps_render": fps_render,
        "num_frames": num_frames,
        "total_seconds": round(total_s, 3),
        "seconds_per_frame": round(total_s / max(1, num_frames), 3),
        "warnings": warnings_seen,
        "strip": str(strip_path),
    }
    (out_p / "receipt.json").write_text(json.dumps(receipt, indent=2))
    return receipt
