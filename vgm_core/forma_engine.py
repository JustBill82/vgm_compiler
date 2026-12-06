"""Subject-agnostic headless Forma 0.4+ (pure-Rust polyhedral B-rep/CSG) engine & VORK bridge.

Provides a pure-Python (zero `bpy` dependency) builder, evaluator, zero-GPU previewer,
and VORK OpenPBR mounting helper for strict-manifold (`WT=ok NM=0`) stop-motion props,
architectural set pieces, modular puppet parts, and hard-surface craft accessories.

Design principles (empirically verified on Forma 0.4.1 + VORK 0.6.3):
- Every Forma part is evaluated under `--strict --scene` so every exported glTF 2.0
  node is guaranteed watertight (`WT=ok`, `NM=0`) before touching the GPU.
- Named PBR material slots (`mat("slot_name", ...)`) carry directly through `--scene`
  `.glb` export into VORK's `add_gltf_asset(..., materials={"slot_name": vork_mat})`,
  upgrading millisecond pure-Rust geometry straight into ray-traced OpenPBR clay/SSS,
  cloth fuzz, brushed metal, keratin leather, and emissive glints.
- Multi-part combined zero-GPU 4-view PNGs & dimensioned SVG blueprints run via
  `--no-strict` on `load(glb_path)` in ~100–300 ms without touching the GPU.
"""
from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
GOLDEN_ANGLE_RAD = 2.399963229728653


# ---------------------------------------------------------------------------
# Low-level Formatting & Geometry Profile Helpers
# ---------------------------------------------------------------------------

def sanitize_ident(name: str) -> str:
    """Convert any label into a valid Forma-Pipe identifier (no hyphens, no leading digits)."""
    s = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not s or s[0].isdigit():
        s = "p_" + s
    if not _IDENT_RE.match(s):
        raise ValueError(f"Cannot form valid Forma-Pipe identifier from {name!r}")
    return s


def fmt_f(v: float) -> str:
    return f"{float(v):.4f}"


def fmt_p2(pt: tuple[float, float]) -> str:
    return f"({fmt_f(pt[0])},{fmt_f(pt[1])})"


def fmt_p3(pt: tuple[float, float, float]) -> str:
    return f"({fmt_f(pt[0])},{fmt_f(pt[1])},{fmt_f(pt[2])})"


def circle_profile(r: float, n: int = 12, flat_y: float = 1.0) -> str:
    """Closed 2D circular/elliptical sweep profile string."""
    pts = [
        (r * math.cos(2.0 * math.pi * i / n), r * flat_y * math.sin(2.0 * math.pi * i / n))
        for i in range(n)
    ]
    return "[" + ",".join(fmt_p2(p) for p in pts) + "]"


def ellipse_profile(rx: float, ry: float, n: int = 12) -> str:
    """Closed 2D elliptical sweep profile string with explicit `(rx, ry)` semi-axes."""
    pts = [
        (rx * math.cos(2.0 * math.pi * i / n), ry * math.sin(2.0 * math.pi * i / n))
        for i in range(n)
    ]
    return "[" + ",".join(fmt_p2(p) for p in pts) + "]"


def almond_profile(rx: float, ry: float, n: int = 10) -> str:
    """Tactile pointed almond/blade 2D cross-section for sculpted hair, fur, ears, and cloth tatters."""
    pts = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        c, s = math.cos(a), math.sin(a)
        pts.append((rx * c, ry * (s * (0.72 + 0.28 * abs(s)))))
    return "[" + ",".join(fmt_p2(p) for p in pts) + "]"


def tangent_ribbon_profile(theta_rad: float, thickness: float, half_width: float, n: int = 8) -> str:
    """2D sweep profile rotated to stay tangent to a circular/elliptical hem at azimuth `theta_rad`.

    For a nearly vertical downward sweep (tangent ~ -Z), Forma's initial sweep frame sets
    `normal ~ +X` and `binormal ~ -Y`. Rotating the local `(radial, tangential)` ellipse
    by `theta_rad` keeps draped ribbons hugging the garment perimeter instead of sticking edge-on.
    """
    cos_t, sin_t = math.cos(theta_rad), math.sin(theta_rad)
    pts = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        lr = thickness * math.cos(a)
        lt = half_width * math.sin(a)
        px = lr * cos_t - lt * sin_t
        py = -(lr * sin_t + lt * cos_t)
        pts.append((px, py))
    return "[" + ",".join(fmt_p2(p) for p in pts) + "]"


def clay_micro_ripple(x: float, y: float, z: float, amp: float = 1.0) -> float:
    """Deterministic multi-frequency hand-sculpted plasticine/clay surface micro-relief (meters)."""
    return amp * (
        0.00055 * math.sin(x * 165.0 + z * 115.0) * math.cos(y * 140.0 - z * 88.0)
        + 0.00038 * math.sin(x * 290.0 - y * 210.0 + z * 240.0)
        + 0.00028 * math.cos(z * 340.0 + x * 195.0)
    )


# ---------------------------------------------------------------------------
# Material Spec & Declarative Forma-Pipe Script Builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FormaMaterial:
    """Named PBR material slot exported into glTF 2.0 and optionally upgraded in VORK."""
    name: str
    color: tuple[float, float, float]
    metallic: float = 0.0
    roughness: float = 0.65

    def to_pipe(self) -> str:
        r, g, b = self.color
        return (
            f'mat("{self.name}", color=({fmt_f(r)},{fmt_f(g)},{fmt_f(b)}),'
            f' metallic={fmt_f(self.metallic)}, roughness={fmt_f(self.roughness)})'
        )


@dataclass
class FormaEvalResult:
    """Structured telemetry returned by `eval_forma()`."""
    ok: bool
    elapsed_ms: float
    wall_ms: float
    parts_count: int
    verts: int
    faces: int
    non_watertight: list[str]
    notes: list[str]
    warnings: list[str]
    glb_path: Path | None
    raw_obs: dict[str, Any] = field(repr=False)

    @property
    def non_manifold(self) -> list[str]:
        """Ergonomic alias for `non_watertight` (parts failing watertight or non-manifold checks)."""
        return self.non_watertight


class FormaScript:
    """Subject-agnostic declarative builder for strict-manifold `Forma-Pipe` scenes."""

    def __init__(self, header_comment: str = "StopMo Studio Forma-Pipe Scene (Z-up meters)") -> None:
        self._lines: list[str] = [f"# {header_comment}"]
        self._materials: dict[str, FormaMaterial] = {}
        self._part_names: set[str] = set()

    @property
    def materials(self) -> dict[str, FormaMaterial]:
        return dict(self._materials)

    @property
    def part_names(self) -> list[str]:
        return sorted(self._part_names)

    def mat(
        self,
        name: str,
        color: tuple[float, float, float] | str,
        *,
        metallic: float = 0.0,
        roughness: float = 0.65,
        metal: float | None = None,
        rough: float | None = None,
    ) -> FormaMaterial:
        """Register (or retrieve) a named PBR material slot (`color` accepts `(r, g, b)` or `'#RRGGBB'`)."""
        if isinstance(color, str):
            h = color.lstrip("#")
            rgb = (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
        else:
            rgb = (float(color[0]), float(color[1]), float(color[2]))
        m_val = metallic if metal is None else float(metal)
        r_val = roughness if rough is None else float(rough)
        m = FormaMaterial(name=name, color=rgb, metallic=m_val, roughness=r_val)
        self._materials[name] = m
        return m

    def _mat_pipe(self, mat: FormaMaterial | str | None) -> str:
        if mat is None:
            return ""
        if isinstance(mat, FormaMaterial):
            self._materials.setdefault(mat.name, mat)
            return f" | {mat.to_pipe()}"
        if mat in self._materials:
            return f" | {self._materials[mat].to_pipe()}"
        raise KeyError(f"Material slot {mat!r} not registered; call script.mat(...) first")

    def comment(self, text: str) -> None:
        self._lines.append("")
        self._lines.append(f"# {text}")

    def add_part(
        self,
        name: str,
        expr: str,
        *,
        mat: FormaMaterial | str | None = None,
        smooth_angle: float | None = None,
    ) -> str:
        """Assign a named watertight part expression (`name = expr [| smooth(...)] [| mat(...)]`)."""
        ident = sanitize_ident(name)
        if ident in self._part_names:
            raise ValueError(f"Duplicate Forma part name {ident!r} would silently overwrite earlier part")
        if re.search(r"\|\s*trans\s*\(", expr):
            raise ValueError(
                f"Forma-Pipe syntax error in part {ident!r}: unknown op 'trans(...)'. "
                "Use 'move(x, y, z)' instead."
            )
        self._part_names.add(ident)
        sm = f" | smooth(angle={fmt_f(smooth_angle)})" if smooth_angle is not None else ""
        self._lines.append(f"{ident} = {expr}{sm}{self._mat_pipe(mat)}")
        return ident

    def add_loft(
        self,
        name: str,
        sections: Sequence[tuple[float, Sequence[tuple[float, float]]]],
        *,
        mat: FormaMaterial | str | None = None,
        smooth_angle: float | None = 65.0,
        post_ops: str = "",
    ) -> str:
        """Build a closed watertight `loft(...)` from `[(z, [(x, y), ...]), ...]` sections.

        Optional `post_ops` (e.g. `"rot(90, 0, 0) | move(0, -28.0, 42.6)"`) are piped onto the
        loft expression before `smooth(...)` and `mat(...)`.
        """
        sec_str = ", ".join(
            f"({fmt_f(z)}, [{', '.join(fmt_p2(p) for p in ring)}])"
            for z, ring in sections
        )
        expr = f"loft([{sec_str}])"
        ops = post_ops.strip()
        if ops:
            if ops.startswith("|"):
                ops = ops[1:].strip()
            expr = f"{expr} | {ops}"
        return self.add_part(name, expr, mat=mat, smooth_angle=smooth_angle)

    def add_sweep(
        self,
        name: str,
        profile_expr: str,
        points: Sequence[tuple[float, float, float]],
        *,
        curve: str = "bezier",
        segs: int = 16,
        degree: int = 3,
        scale_end: float = 1.0,
        twist: float = 0.0,
        closed: bool = False,
        mat: FormaMaterial | str | None = None,
        smooth_angle: float | None = 65.0,
    ) -> str:
        """Sweep a 2D profile along a polyline, Bezier, or NURBS 3D path."""
        pts_s = "[" + ",".join(fmt_p3(p) for p in points) + "]"
        if curve == "bezier":
            path_expr = f"bezier({pts_s}, segs={int(segs)})"
        elif curve == "nurbs":
            path_expr = f"nurbs({pts_s}, degree={int(degree)}, segs={int(segs)})"
        elif curve == "polyline":
            path_expr = pts_s
        else:
            raise ValueError(f"Unknown curve kind {curve!r} (expected 'bezier', 'nurbs', or 'polyline')")

        kwargs = []
        if abs(scale_end - 1.0) > 1e-6:
            kwargs.append(f"scale_end={fmt_f(scale_end)}")
        if abs(twist) > 1e-6:
            kwargs.append(f"twist={fmt_f(twist)}")
        if closed:
            kwargs.append("closed=true")
        kw_s = (", " + ", ".join(kwargs)) if kwargs else ""
        return self.add_part(
            name,
            f"sweep({profile_expr}, {path_expr}{kw_s})",
            mat=mat,
            smooth_angle=smooth_angle,
        )

    def add_tapered_limb(
        self,
        name: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        *,
        mat: FormaMaterial | str | None = None,
        n_prof: int = 12,
        end_overlap: float = 0.35,
        smooth_angle: float = 65.0,
    ) -> str:
        """Watertight tapered cylindrical limb segment between two 3D points with end overlap."""
        a = np.array(p0, dtype=np.float64)
        b = np.array(p1, dtype=np.float64)
        v = b - a
        ln = float(np.linalg.norm(v))
        d = v / max(ln, 1e-6)
        q0 = tuple(a - d * (r0 * end_overlap))
        qm = tuple(0.5 * (a + b))
        q1 = tuple(b + d * (r1 * end_overlap))
        se = max(0.08, r1 / max(r0, 1e-5))
        return self.add_sweep(
            name,
            circle_profile(r0, n=n_prof),
            [q0, qm, q1],
            curve="polyline",
            scale_end=se,
            mat=mat,
            smooth_angle=smooth_angle,
        )

    def add_rippled_sleeve(
        self,
        name: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        r0: float,
        r1: float,
        *,
        n_ripples: int = 6,
        ripple_amp: float = 0.11,
        segs: int = 16,
        mat: FormaMaterial | str | None = None,
        smooth_angle: float = 65.0,
    ) -> str:
        """Accordion-wrinkled cloth/organic tube built via `revolve | deform('curve')`."""
        a = np.array(p0, dtype=np.float64)
        b = np.array(p1, dtype=np.float64)
        v = b - a
        ln = float(np.linalg.norm(v))
        d = v / max(ln, 1e-6)
        q0 = tuple(a - d * (r0 * 0.25))
        qm = tuple(0.5 * (a + b))
        q1 = tuple(b + d * (r1 * 0.25))

        pts = [(0.0, 0.0)]
        n_steps = max(4, n_ripples * 2)
        for i in range(n_steps + 1):
            u = i / n_steps
            rb = r0 * (1.0 - u) + r1 * u
            rip = 1.0 + ripple_amp * math.sin(u * n_ripples * 2.0 * math.pi)
            pts.append((max(0.003, rb * rip), u * ln))
        pts.append((0.0, ln + 0.004))
        rev = "revolve([" + ",".join(fmt_p2(p) for p in pts) + f"], segs={int(segs)})"
        expr = f'{rev} | deform("curve", path=[{fmt_p3(q0)},{fmt_p3(qm)},{fmt_p3(q1)}], axis=z)'
        return self.add_part(name, expr, mat=mat, smooth_angle=smooth_angle)

    def add_fluted_ribbed_loft(
        self,
        name: str,
        path_points: Sequence[tuple[float, float, float]],
        *,
        r_start: float,
        r_end: float,
        length: float = 0.48,
        n_ribs: int = 28,
        n_flutes: int = 6,
        flute_amp: float = 0.075,
        rib_crest: float = 1.14,
        rib_trough: float = 0.87,
        oval_xy: tuple[float, float] = (1.0, 1.0),
        twist_deg: float = 0.0,
        n_ang: int = 28,
        path_segs: int = 56,
        mat: FormaMaterial | str | None = None,
        smooth_angle: float = 52.0,
    ) -> str:
        """Fluted + annular-ringed `loft` -> optional `deform('twist')` -> `deform('curve')`.

        Ideal for keratin-ribbed horns, carved columns, finials, twisted ropes, and fluted props.
        """
        n_steps = max(6, n_ribs * 2)
        taper_ratio = max(0.05, min(1.0, r_end / max(r_start, 1e-5)))
        sections: list[str] = []
        ox, oy = oval_xy
        for i in range(n_steps + 1):
            u = i / n_steps
            r_base = r_start * ((1.0 - (1.0 - taper_ratio) * u) ** 0.80)
            if i == 0:
                rib = 1.02
            elif i == n_steps:
                rib = 0.78
            elif i % 2 == 1:
                rib = rib_crest - 0.03 * u
            else:
                rib = rib_trough + 0.03 * u
            ring = []
            for ia in range(n_ang):
                th = 2.0 * math.pi * ia / n_ang
                flute = 1.0 + flute_amp * math.cos(n_flutes * th)
                r = max(0.0025, r_base * rib * flute)
                ring.append((r * ox * math.cos(th), r * oy * math.sin(th)))
            sections.append(f"({fmt_f(u * length)},[" + ",".join(fmt_p2(p) for p in ring) + "])")

        expr = f"loft([{','.join(sections)}], segs={int(n_ang)})"
        if abs(twist_deg) > 1e-4:
            expr += f' | deform("twist", axis=z, angle={fmt_f(twist_deg)})'
        pts_s = "[" + ",".join(fmt_p3(p) for p in path_points) + "]"
        expr += f' | deform("curve", path=nurbs({pts_s}, degree=3, segs={int(path_segs)}), axis=z)'
        return self.add_part(name, expr, mat=mat, smooth_angle=smooth_angle)

    def add_hollow_pleated_skirt(
        self,
        name: str,
        *,
        r_top: float,
        r_bot: float,
        z_bot: float,
        z_top: float,
        y_scale: float = 0.85,
        xy_off: tuple[float, float] = (0.0, 0.0),
        pleat_amp: float = 0.022,
        pleat_freq: int = 7,
        phase: float = 0.0,
        thickness: float = 0.013,
        weave_freq: int = 24,
        weave_amp: float = 0.0012,
        n_z: int = 16,
        n_ang: int = 96,
        mat: FormaMaterial | str | None = None,
        smooth_angle: float = 55.0,
    ) -> str:
        """Open-bottom hollow pleated cloth loft using inverted `solidify(open_top=true)`.

        Enforces Nyquist-safe `weave_freq <= n_ang // 4` so vertex normals never spike under `solidify`.
        """
        safe_weave = min(int(weave_freq), max(4, n_ang // 4))
        h = z_top - z_bot
        ox, oy = xy_off
        sections: list[str] = []
        for iz in range(n_z):
            u = iz / (n_z - 1)
            z_local = u * h
            r_mid = r_bot * ((1.0 - u) ** 0.90) + r_top * (1.0 - (1.0 - u) ** 0.90)
            amp = pleat_amp * ((1.0 - u) ** 0.68)
            ring = []
            for ia in range(n_ang):
                th = 2.0 * math.pi * ia / n_ang
                dr_main = amp * (
                    math.sin(pleat_freq * th + phase + 0.18 * u)
                    + 0.40 * math.cos((pleat_freq + 3) * th - phase * 1.3)
                    + 0.20 * math.sin((pleat_freq * 2 + 1) * th + 0.7 * u)
                )
                dr_wrinkle = 0.0032 * math.sin(u * 22.0 + th * 3.0) * (0.4 + 0.6 * (1.0 - u))
                dr_weave = weave_amp * math.sin(th * safe_weave + u * 20.0)
                r = max(0.01, r_mid + dr_main + dr_wrinkle + dr_weave)
                ring.append((ox + r * math.cos(th), oy + r * y_scale * math.sin(th)))
            sections.append(f"({fmt_f(z_local)},[" + ",".join(fmt_p2(p) for p in ring) + "])")

        expr = (
            f"loft([{','.join(sections)}], segs={int(n_ang)})"
            f" | rot(180, 0, 0)"
            f" | solidify({fmt_f(thickness)}, offset=-1.0, open_top=true)"
            f" | rot(180, 0, 0)"
            f" | align_z0({fmt_f(z_bot)})"
        )
        return self.add_part(name, expr, mat=mat, smooth_angle=smooth_angle)

    def add_tatter_fringe(
        self,
        prefix: str,
        *,
        r_hem: float,
        z_hem: float,
        n_flaps: int,
        mats: Sequence[FormaMaterial | str],
        y_scale: float = 0.85,
        xy_off: tuple[float, float] = (0.0, 0.0),
        len_range: tuple[float, float] = (0.05, 0.12),
        width_range: tuple[float, float] = (0.024, 0.044),
        seed: int = 7,
    ) -> list[str]:
        """Generate tangent-aligned ragged cloth tatter strips & frayed threads around a hem."""
        rng = np.random.default_rng(seed)
        ox, oy = xy_off
        created: list[str] = []
        for k in range(n_flaps):
            th = (2.0 * math.pi * (k + rng.uniform(-0.22, 0.22))) / n_flaps
            is_thread = (k % 3 == 2)
            flen = float(rng.uniform(*len_range)) * (1.18 if is_thread else 1.0)
            fw = float(rng.uniform(0.007, 0.013)) if is_thread else float(rng.uniform(*width_range))
            thick = 0.0055 if is_thread else 0.0105
            flare = float(rng.uniform(0.003, 0.018))
            curl = float(rng.uniform(-0.08, 0.08))
            prof = tangent_ribbon_profile(th, thick, fw, n=8)
            x0, y0 = ox + (r_hem * 0.94) * math.cos(th), oy + (r_hem * 0.94) * y_scale * math.sin(th)
            x1 = ox + (r_hem + flare * 0.55) * math.cos(th + curl * 0.4)
            y1 = oy + (r_hem + flare * 0.55) * y_scale * math.sin(th + curl * 0.4)
            x2 = ox + (r_hem + flare * 1.05) * math.cos(th + curl)
            y2 = oy + (r_hem + flare * 1.05) * y_scale * math.sin(th + curl)
            nm = self.add_sweep(
                f"{prefix}_{k}",
                prof,
                [(x0, y0, z_hem + 0.048), (x1, y1, z_hem - flen * 0.46), (x2, y2, z_hem - flen)],
                curve="bezier",
                segs=8,
                scale_end=0.08,
                mat=mats[k % len(mats)],
                smooth_angle=55.0,
            )
            created.append(nm)
        return created

    def add_fibonacci_tufts(
        self,
        prefix: str,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        *,
        core_radius: float,
        n_tufts: int,
        mats: Sequence[FormaMaterial | str],
        len_range: tuple[float, float] = (0.048, 0.092),
        tuft_radius: float = 0.014,
        droop_z: float = 0.88,
        back_bias_y: float = 0.016,
        seed: int = 42,
    ) -> list[str]:
        """Distribute overlapping curved tapered fur/foliage tufts via golden-angle Fibonacci spiral."""
        rng = np.random.default_rng(seed)
        pa = np.array(p0, dtype=np.float64)
        pb = np.array(p1, dtype=np.float64)
        created: list[str] = []
        for k in range(n_tufts):
            u = (k + 0.5) / n_tufts
            th = (k * GOLDEN_ANGLE_RAD) + float(rng.uniform(-0.18, 0.18))
            base = pa * (1.0 - u) + pb * u
            out_dir = np.array([math.cos(th), math.sin(th), 0.0])
            q0 = base + out_dir * (core_radius * 0.80)
            tlen = float(rng.uniform(*len_range))
            qm = q0 + out_dir * (tlen * 0.28) + np.array([0.0, back_bias_y * 0.5, -tlen * 0.45])
            q1 = q0 + out_dir * (tlen * 0.40) + np.array([float(rng.uniform(-0.008, 0.008)), back_bias_y, -tlen * droop_z])
            nm = self.add_sweep(
                f"{prefix}_{k}",
                almond_profile(tuft_radius, tuft_radius * 0.68, n=6),
                [tuple(q0), tuple(qm), tuple(q1)],
                curve="bezier",
                segs=6,
                scale_end=0.14,
                mat=mats[k % len(mats)],
                smooth_angle=65.0,
            )
            created.append(nm)
        return created

    def add_clearance_query(self, part_a: str, part_b: str) -> None:
        self._lines.append(f"clearance({sanitize_ident(part_a)}, {sanitize_ident(part_b)})")

    def add_section_query(self, part: str, z: float) -> None:
        self._lines.append(f"section({sanitize_ident(part)}, {fmt_f(z)})")

    def to_source(self) -> str:
        return "\n".join(self._lines) + "\n"

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_source(), encoding="utf-8")
        return out


# ---------------------------------------------------------------------------
# Subprocess Execution, Strict Verification, Zero-GPU Previews & GLB Inspection
# ---------------------------------------------------------------------------

def eval_forma(
    source_or_script: str | FormaScript | Path,
    glb_path: str | Path | None = None,
    *,
    strict: bool = True,
    scene: bool = True,
    forma_bin: str = "forma",
    assert_watertight: bool = True,
) -> FormaEvalResult:
    """Evaluate a Forma-Pipe script with strict manifold verification & optional multi-node `.glb` export."""
    cmd = [forma_bin, "eval", "--json"]
    cmd.append("--strict" if strict else "--no-strict")
    if scene:
        cmd.append("--scene")
    out_glb: Path | None = None
    if glb_path is not None:
        out_glb = Path(glb_path)
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--out", str(out_glb)]

    stdin_text: str | None = None
    if isinstance(source_or_script, Path):
        cmd.append(str(source_or_script))
    elif isinstance(source_or_script, FormaScript):
        cmd.append("-")
        stdin_text = source_or_script.to_source()
    else:
        cmd.append("-")
        stdin_text = str(source_or_script)

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"forma eval failed (rc={proc.returncode}): {proc.stderr or proc.stdout}")

    obs = json.loads(proc.stdout)
    if not obs.get("ok", True):
        raise RuntimeError(f"forma eval returned error: {obs.get('error')}")

    parts = obs.get("parts", {})
    non_wt = [
        k for k, v in parts.items()
        if not v.get("watertight", False) or v.get("non_manifold_edges", 0) != 0
    ]
    total_v = sum(int(v.get("verts", v.get("vertices", 0))) for v in parts.values())
    total_f = sum(int(v.get("faces", 0)) for v in parts.values())

    res = FormaEvalResult(
        ok=bool(obs.get("ok", True)) and len(non_wt) == 0,
        elapsed_ms=float(obs.get("elapsed_ms", wall_ms)),
        wall_ms=wall_ms,
        parts_count=len(parts),
        verts=total_v,
        faces=total_f,
        non_watertight=non_wt,
        notes=list(obs.get("notes", [])),
        warnings=list(obs.get("warnings", [])),
        glb_path=out_glb,
        raw_obs=obs,
    )
    if assert_watertight and non_wt:
        raise AssertionError(f"Forma strict watertightness failed on parts: {non_wt}")
    return res


def render_forma_preview(
    glb_path: str | Path,
    png_path: str | Path,
    *,
    svg_path: str | Path | None = None,
    size: int = 1024,
    forma_bin: str = "forma",
) -> dict[str, Any]:
    """Render Forma's sub-second zero-GPU 4-view studio PNG (and optional 1200x900 SVG blueprint)."""
    glb = Path(glb_path).resolve()
    png = Path(png_path)
    png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [forma_bin, "eval", "--no-strict", "--size", str(int(size)), "--render", str(png)]
    if svg_path is not None:
        svg = Path(svg_path)
        svg.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--draw", str(svg)]
    cmd.append("-")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, input=f'preview_all = load("{glb}")\n', capture_output=True, text=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(f"forma preview render failed: {proc.stderr or proc.stdout}")
    return {"png_path": png, "svg_path": Path(svg_path) if svg_path else None, "wall_ms": wall_ms}


def inspect_glb_materials(glb_path: str | Path) -> list[str]:
    """Read the glTF 2.0 JSON chunk from a `.glb` file and return its ordered material slot names."""
    data = Path(glb_path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"Not a valid binary glTF (.glb) file: {glb_path}")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:  # 'JSON'
        raise ValueError(f"First GLB chunk is not JSON in {glb_path}")
    gltf = json.loads(data[20:20 + chunk_len].decode("utf-8"))
    return [m.get("name", f"mat_{i}") for i, m in enumerate(gltf.get("materials", []))]


def inspect_glb_vertex_colors(glb_path: str | Path) -> dict[str, dict[str, Any]]:
    """Inspect all `COLOR_*` vertex attributes in a binary `.glb` and return per-slot RGB statistics.

    Useful as a fast (<2 ms) post-export QA gate verifying that baked Cavity-AO landed in
    `COLOR_0` (non-flat, linear range) with no unintended flat-white placeholder + `COLOR_1`.
    """
    data = Path(glb_path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"Not a valid binary glTF (.glb) file: {glb_path}")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        raise ValueError(f"First GLB chunk is not JSON in {glb_path}")
    gltf = json.loads(data[20:20 + json_len].decode("utf-8"))

    bin_blob = b""
    bin_off = 20 + json_len
    if bin_off + 8 <= len(data):
        bin_len, bin_type = struct.unpack_from("<II", data, bin_off)
        if bin_type == 0x004E4942:  # 'BIN\0'
            bin_blob = data[bin_off + 8:bin_off + 8 + bin_len]

    comp_dtypes = {5121: (np.uint8, 255.0), 5123: (np.uint16, 65535.0), 5126: (np.float32, 1.0)}
    comp_counts = {"VEC3": 3, "VEC4": 4}
    accessors = gltf.get("accessors", [])
    bviews = gltf.get("bufferViews", [])

    per_attr: dict[str, list[np.ndarray]] = {}
    prim_counts: dict[str, int] = {}
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            for attr_name, acc_idx in prim.get("attributes", {}).items():
                if not attr_name.startswith("COLOR_"):
                    continue
                acc = accessors[acc_idx]
                bv = bviews[acc["bufferView"]]
                ct = int(acc["componentType"])
                if ct not in comp_dtypes or acc.get("type") not in comp_counts:
                    continue
                dtype, scale = comp_dtypes[ct]
                ncomp = comp_counts[acc["type"]]
                count = int(acc["count"])
                itemsize = np.dtype(dtype).itemsize
                stride = int(bv.get("byteStride") or (ncomp * itemsize))
                off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
                if stride == ncomp * itemsize:
                    raw = np.frombuffer(bin_blob[off:off + count * stride], dtype=dtype).reshape(count, ncomp)
                else:
                    rows = [
                        np.frombuffer(bin_blob[off + i * stride:off + i * stride + ncomp * itemsize], dtype=dtype)
                        for i in range(count)
                    ]
                    raw = np.vstack(rows) if rows else np.empty((0, ncomp), dtype=dtype)
                vals = raw[:, :3].astype(np.float64) / scale
                per_attr.setdefault(attr_name, []).append(vals)
                prim_counts[attr_name] = prim_counts.get(attr_name, 0) + 1

    out: dict[str, dict[str, Any]] = {}
    for attr_name in sorted(per_attr.keys()):
        merged = np.vstack(per_attr[attr_name])
        luma = merged.mean(axis=1)
        out[attr_name] = {
            "count": int(merged.shape[0]),
            "primitives": prim_counts[attr_name],
            "min": round(float(luma.min()), 4),
            "max": round(float(luma.max()), 4),
            "mean": round(float(luma.mean()), 4),
            "std": round(float(luma.std()), 4),
        }
    return out


def validate_forma_material_overrides(
    glb_paths: Sequence[str | Path],
    materials: dict[str, str],
) -> set[str]:
    """Validate a shared VORK material override palette against one or more Forma `.glb` files.

    Raises `ValueError` if `materials` is empty, and `KeyError` if ANY override key fails to
    match at least one slot across the union of all provided `.glb` files (catches prefix/slot
    typos across multi-module scenes before mounting). Returns the union of discovered GLB slots.
    """
    if not materials:
        raise ValueError("materials override dict is empty; expected at least one Forma slot mapping.")
    all_slots: set[str] = set()
    for p in glb_paths:
        all_slots.update(inspect_glb_materials(p))
    unknown = sorted(set(materials.keys()) - all_slots)
    if unknown:
        raise KeyError(
            f"VORK material override key(s) do not exist in any provided GLB: {unknown} "
            f"(available across {len(glb_paths)} GLBs: {sorted(all_slots)})"
        )
    return all_slots


def mount_forma_in_vork(
    builder: Any,
    name: str,
    glb_path: str | Path,
    *,
    materials: dict[str, str] | None = None,
    allow_unused_overrides: bool = False,
    loc_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_deg_bl: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float | tuple[float, float, float] = 1.0,
    parent: str | None = None,
) -> str:
    """Mount a Forma-exported multi-node `.glb` into `studio.vork_engine.VorkSceneBuilder` with OpenPBR overrides.

    Validates:
    1. Passing an empty dict `materials={}` raises `ValueError` (pass `materials=None` to keep raw
       glTF materials; never silently fall back to raw materials after a typo/filter mismatch).
    2. When `allow_unused_overrides=False` (default), every override key in `materials` must exist
       in `glb_path`. When `allow_unused_overrides=True` (for shared multi-module palettes), filters
       to slots present in `glb_path` and raises `KeyError` if zero keys match.
    3. No matched VORK material expects `COLOR_0` vertex colors (Forma `.glb` exports have no
       `COLOR_0` attribute; pass `use_vcol=False` to `VorkMaterials.skin/cloth/hair/leather`).
    """
    glb = Path(glb_path).resolve()
    effective_materials: dict[str, str] | None = None
    if materials is not None:
        if len(materials) == 0:
            raise ValueError(
                f"Empty materials override dict passed to mount_forma_in_vork for {glb.name}; "
                "pass materials=None explicitly to render raw glTF materials."
            )
        present = set(inspect_glb_materials(glb))
        if allow_unused_overrides:
            effective_materials = {k: v for k, v in materials.items() if k in present}
            if not effective_materials:
                raise KeyError(
                    f"None of the VORK material overrides matched any slot in {glb.name}: "
                    f"provided={sorted(materials.keys())}, available={sorted(present)}"
                )
        else:
            unknown = sorted(set(materials.keys()) - present)
            if unknown:
                raise KeyError(
                    f"VORK material overrides reference slot(s) missing from {glb.name}: {unknown} "
                    f"(available: {sorted(present)})"
                )
            effective_materials = dict(materials)

        mats_defs = getattr(getattr(builder, "mats", None), "defs", {})
        bad_vcol = []
        for slot, vork_mat_id in effective_materials.items():
            mdef = mats_defs.get(vork_mat_id)
            if mdef and "COLOR_0" in json.dumps(mdef):
                bad_vcol.append(f"{slot}->{vork_mat_id}")
        if bad_vcol:
            raise ValueError(
                f"Forma .glb assets do not contain COLOR_0 vertex colors; set use_vcol=False on: {bad_vcol}"
            )
    return builder.add_gltf_asset(
        name,
        glb,
        loc_bl=loc_bl,
        rot_deg_bl=rot_deg_bl,
        scale=scale,
        parent=parent,
        materials=effective_materials,
    )


# ============================================================================
# 6. Subject-Agnostic Cross-Engine Anchor Registry & Sightline Solver
# ============================================================================

def forma_to_godot_pos(pos_forma: tuple[float, float, float]) -> list[float]:
    """Convert Forma/Blender Z-up (`-Y` front) world position to glTF/Godot Y-up (`+Z` front)."""
    x, y, z = (float(pos_forma[0]), float(pos_forma[1]), float(pos_forma[2]))
    return [x, z, -y]


def forma_to_godot_look_deg(
    cam_pos_forma: tuple[float, float, float],
    target_pos_forma: tuple[float, float, float],
    *,
    eye_height: float = 0.0,
) -> tuple[float, float]:
    """Compute exact Godot `(yaw_deg, pitch_deg)` for a `-Z` forward camera looking from `cam` to `target`.

    Matches standard FPS rigs where parent node applies `rotation_degrees.y = yaw_deg` and child
    camera (at local `y = eye_height`) applies `rotation_degrees.x = pitch_deg`.
    """
    cx, cy, cz = forma_to_godot_pos(cam_pos_forma)
    tx, ty, tz = forma_to_godot_pos(target_pos_forma)
    dx = tx - cx
    dy = ty - (cy + float(eye_height))
    dz = tz - cz
    horiz = math.hypot(dx, dz)
    yaw_deg = math.degrees(math.atan2(-dx, -dz)) if horiz > 1e-9 else 0.0
    pitch_deg = math.degrees(math.atan2(dy, max(horiz, 1e-9)))
    return round(yaw_deg, 3), round(pitch_deg, 3)


def _seg_hits_cylinder_z(
    p0: np.ndarray,
    p1: np.ndarray,
    cx: float,
    cy: float,
    z0: float,
    z1: float,
    radius: float,
) -> bool:
    """Test whether 3D segment `p0 -> p1` intersects a vertical cylinder (axis parallel to Z)."""
    d = p1 - p0
    # Z overlap interval [tz0, tz1]
    if abs(d[2]) < 1e-12:
        if p0[2] < z0 or p0[2] > z1:
            return False
        t_min, t_max = 0.0, 1.0
    else:
        ta = (z0 - p0[2]) / d[2]
        tb = (z1 - p0[2]) / d[2]
        t_min = max(0.0, min(ta, tb))
        t_max = min(1.0, max(ta, tb))
        if t_min > t_max:
            return False

    # Closest point on XY segment inside [t_min, t_max] to (cx, cy)
    ox, oy = p0[0] - cx, p0[1] - cy
    dx, dy = d[0], d[1]
    a = dx * dx + dy * dy
    if a < 1e-12:
        return (ox * ox + oy * oy) <= radius * radius
    t_star = max(t_min, min(t_max, -(ox * dx + oy * dy) / a))
    qx, qy = ox + t_star * dx, oy + t_star * dy
    return (qx * qx + qy * qy) <= radius * radius


def _seg_hits_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> bool:
    """Slab-method 3D segment vs AABB intersection test."""
    d = p1 - p0
    t_min, t_max = 0.0, 1.0
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if p0[i] < bmin[i] or p0[i] > bmax[i]:
                return False
        else:
            inv = 1.0 / d[i]
            ta = (bmin[i] - p0[i]) * inv
            tb = (bmax[i] - p0[i]) * inv
            t_min = max(t_min, min(ta, tb))
            t_max = min(t_max, max(ta, tb))
            if t_min > t_max:
                return False
    return t_min <= t_max


class SceneAnchors:
    """Subject-agnostic cross-engine spatial contract (`anchors.json`) emitted by Forma scripts.

    Harvests exact part/scene bounding boxes from `FormaEvalResult.raw_obs`, registers obstacle
    volumes (cylinders/boxes), mathematically verifies unobstructed camera sightlines before
    rendering, solves clear radial azimuths between pillars/spires, and exports dual-space
    (`forma_bl` Z-up + `godot` Y-up with exact `yaw_deg`/`pitch_deg`) manifests for VORK & Godot.
    """

    def __init__(self, title: str = "forma_scene") -> None:
        self.title = str(title)
        self.bbox_min: list[float] | None = None
        self.bbox_max: list[float] | None = None
        self.modules: dict[str, dict[str, Any]] = {}
        self.anchors: dict[str, dict[str, Any]] = {}
        self.obstacles: list[dict[str, Any]] = []
        self.vistas: list[dict[str, Any]] = []

    def update_bounds(
        self,
        bmin: Sequence[float],
        bmax: Sequence[float],
    ) -> None:
        lo = [float(bmin[0]), float(bmin[1]), float(bmin[2])]
        hi = [float(bmax[0]), float(bmax[1]), float(bmax[2])]
        if self.bbox_min is None or self.bbox_max is None:
            self.bbox_min = lo
            self.bbox_max = hi
        else:
            self.bbox_min = [min(a, b) for a, b in zip(self.bbox_min, lo)]
            self.bbox_max = [max(a, b) for a, b in zip(self.bbox_max, hi)]

    def ingest_eval(
        self,
        res: FormaEvalResult,
        module_name: str,
        *,
        offset_forma: tuple[float, float, float] = (0.0, 0.0, 0.0),
        register_part_boxes: bool = False,
        obstacle_prefix_filter: Sequence[str] | None = None,
    ) -> tuple[list[float], list[float]]:
        """Harvest exact world-space bounding boxes straight from `FormaEvalResult.raw_obs`."""
        ox, oy, oz = (float(offset_forma[0]), float(offset_forma[1]), float(offset_forma[2]))
        parts = res.raw_obs.get("parts", {})
        mod_min: list[float] | None = None
        mod_max: list[float] | None = None
        for pname, pinfo in parts.items():
            pmin = pinfo.get("bbox_min")
            pmax = pinfo.get("bbox_max")
            if not pmin or not pmax:
                continue
            wmin = [float(pmin[0]) + ox, float(pmin[1]) + oy, float(pmin[2]) + oz]
            wmax = [float(pmax[0]) + ox, float(pmax[1]) + oy, float(pmax[2]) + oz]
            self.update_bounds(wmin, wmax)
            if mod_min is None or mod_max is None:
                mod_min, mod_max = list(wmin), list(wmax)
            else:
                mod_min = [min(a, b) for a, b in zip(mod_min, wmin)]
                mod_max = [max(a, b) for a, b in zip(mod_max, wmax)]
            if register_part_boxes:
                if obstacle_prefix_filter is None or any(pname.startswith(pf) for pf in obstacle_prefix_filter):
                    self.add_obstacle_box(f"{module_name}.{pname}", wmin, wmax)
        if mod_min is None or mod_max is None:
            mod_min, mod_max = [ox, oy, oz], [ox, oy, oz]
        self.modules[module_name] = {
            "glb": str(res.glb_path) if res.glb_path else "",
            "parts": int(res.parts_count),
            "faces": int(res.faces),
            "offset_forma": [ox, oy, oz],
            "offset_godot": forma_to_godot_pos((ox, oy, oz)),
            "bbox_min_forma": [round(v, 4) for v in mod_min],
            "bbox_max_forma": [round(v, 4) for v in mod_max],
        }
        return mod_min, mod_max

    def add_anchor(
        self,
        name: str,
        pos_forma: tuple[float, float, float],
        *,
        normal_forma: tuple[float, float, float] | None = None,
        note: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        rec: dict[str, Any] = {
            "pos_forma": [round(float(v), 4) for v in pos_forma],
            "pos_godot": [round(v, 4) for v in forma_to_godot_pos(pos_forma)],
        }
        if normal_forma is not None:
            rec["normal_forma"] = [round(float(v), 4) for v in normal_forma]
            rec["normal_godot"] = [round(v, 4) for v in forma_to_godot_pos(normal_forma)]
        if note is not None:
            rec["note"] = str(note)
        if meta:
            rec["meta"] = dict(meta)
        self.anchors[name] = rec

    def add_obstacle_cylinder(
        self,
        name: str,
        cx: float,
        cy: float,
        radius: float,
        z_min: float,
        z_max: float,
    ) -> None:
        self.obstacles.append({
            "kind": "cylinder",
            "name": str(name),
            "cx": float(cx),
            "cy": float(cy),
            "radius": float(radius),
            "z_min": float(z_min),
            "z_max": float(z_max),
        })

    def add_obstacle_box(
        self,
        name: str,
        bmin_forma: Sequence[float],
        bmax_forma: Sequence[float],
    ) -> None:
        self.obstacles.append({
            "kind": "box",
            "name": str(name),
            "bmin": [float(bmin_forma[0]), float(bmin_forma[1]), float(bmin_forma[2])],
            "bmax": [float(bmax_forma[0]), float(bmax_forma[1]), float(bmax_forma[2])],
        })

    def check_sightline(
        self,
        cam_pos_forma: tuple[float, float, float],
        target_pos_forma: tuple[float, float, float],
        *,
        margin: float = 0.5,
        ignore: Sequence[str] = (),
        stop_fraction: float = 0.92,
    ) -> tuple[bool, list[str]]:
        """Check whether the sightline from `cam` to `target` (up to `stop_fraction`) is clear of obstacles."""
        p0 = np.asarray(cam_pos_forma, dtype=np.float64)
        p_end = p0 + float(stop_fraction) * (np.asarray(target_pos_forma, dtype=np.float64) - p0)
        ign = set(ignore)
        blockers: list[str] = []
        for obs in self.obstacles:
            nm = obs["name"]
            if nm in ign or any(nm.startswith(pref) for pref in ign):
                continue
            if obs["kind"] == "cylinder":
                if _seg_hits_cylinder_z(
                    p0, p_end,
                    obs["cx"], obs["cy"],
                    obs["z_min"] - margin, obs["z_max"] + margin,
                    obs["radius"] + margin,
                ):
                    blockers.append(nm)
            elif obs["kind"] == "box":
                bmin = np.asarray(obs["bmin"], dtype=np.float64) - margin
                bmax = np.asarray(obs["bmax"], dtype=np.float64) + margin
                if _seg_hits_aabb(p0, p_end, bmin, bmax):
                    blockers.append(nm)
        return len(blockers) == 0, blockers

    def find_clear_azimuth(
        self,
        center_xy: tuple[float, float],
        radius: float,
        cam_z: float,
        target_forma: tuple[float, float, float],
        *,
        preferred_deg: float = -30.0,
        eye_height: float = 1.75,
        margin: float = 1.5,
        step_deg: float = 2.0,
        ignore: Sequence[str] = (),
    ) -> tuple[float, tuple[float, float, float]]:
        """Sweep radial azimuths around `center_xy` to find the clearest unobstructed vantage near `preferred_deg`.

        Tests the exact eye-level sightline from `(x, y, cam_z + eye_height)` to `target_forma`
        (matching `add_vista`'s `eye_height` convention so both functions always agree).
        Returns `(azimuth_deg, cam_pos_forma)` where `cam_pos_forma` has `z = cam_z` (feet/base).
        """
        cx, cy = float(center_xy[0]), float(center_xy[1])
        eh = float(eye_height)
        best_score = -1e18
        best_ang = preferred_deg
        best_pos = (cx + radius * math.cos(math.radians(preferred_deg)),
                    cy + radius * math.sin(math.radians(preferred_deg)),
                    float(cam_z))

        n_steps = max(16, int(round(360.0 / max(step_deg, 0.5))))
        for i in range(n_steps):
            ang = -180.0 + (360.0 * i / n_steps)
            rad = math.radians(ang)
            pos = (cx + radius * math.cos(rad), cy + radius * math.sin(rad), float(cam_z))
            eye_pos = (pos[0], pos[1], pos[2] + eh)
            ok, _ = self.check_sightline(eye_pos, target_forma, margin=margin, ignore=ignore)
            if not ok:
                continue
            # Also reward extra margin clearance (2.5x margin = bonus) so camera sits in corridor center
            ok_wide, _ = self.check_sightline(eye_pos, target_forma, margin=margin * 2.5, ignore=ignore)
            ang_diff = abs(((ang - preferred_deg + 180.0) % 360.0) - 180.0)
            score = (1000.0 if ok_wide else 0.0) - ang_diff
            if score > best_score:
                best_score = score
                best_ang = ang
                best_pos = pos

        if best_score < -1e17:
            raise RuntimeError(
                f"No unobstructed azimuth found at radius={radius}m, z={cam_z}m (eye_height={eh}m) looking at {target_forma}"
            )
        return round(best_ang, 2), (round(best_pos[0], 3), round(best_pos[1], 3), round(best_pos[2], 3))

    def add_vista(
        self,
        slug: str,
        cam_pos_forma: tuple[float, float, float],
        target_pos_forma: tuple[float, float, float],
        *,
        name: str = "",
        cite: str = "",
        fly: bool = False,
        eye_height: float = 1.75,
        verify: bool = True,
        margin: float = 0.75,
        ignore: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Register a sightline-verified camera vista with pre-computed VORK & Godot transforms."""
        ok, blockers = self.check_sightline(
            (cam_pos_forma[0], cam_pos_forma[1], cam_pos_forma[2] + eye_height),
            target_pos_forma,
            margin=margin,
            ignore=ignore,
        )
        if verify and not ok:
            raise ValueError(
                f"Vista '{slug}' sightline from {cam_pos_forma} (eye_height={eye_height}) -> {target_pos_forma} is blocked by: {blockers}"
            )
        yaw_deg, pitch_deg = forma_to_godot_look_deg(cam_pos_forma, target_pos_forma, eye_height=eye_height)
        rec = {
            "slug": str(slug),
            "name": name or slug,
            "cite": cite,
            "fly": bool(fly),
            "eye_height": float(eye_height),
            "sightline_clear": ok,
            "blockers": blockers,
            "forma_bl": {
                "pos": [round(float(v), 3) for v in cam_pos_forma],
                "target": [round(float(v), 3) for v in target_pos_forma],
            },
            "godot": {
                "pos": [round(v, 3) for v in forma_to_godot_pos(cam_pos_forma)],
                "yaw": yaw_deg,
                "pitch": pitch_deg,
                "fly": bool(fly),
            },
        }
        self.vistas.append(rec)
        return rec

    def audit_trajectory(
        self,
        eyes_forma: Sequence[Sequence[float]],
        targets_forma: Sequence[Sequence[float]],
        *,
        margin: float = 0.20,
        stride: int = 1,
        ignore: Sequence[str] = (),
        stop_fraction: float = 0.92,
    ) -> dict[str, Any]:
        """Audit every sampled frame of an animated camera trajectory against registered obstacles.

        Catches mid-walkthrough sightline occlusions (e.g., side jambs or pillars blocking a POI dwell)
        on CPU in milliseconds BEFORE launching local GPU probes or Colab L4 cloud bursts.
        """
        n = min(len(eyes_forma), len(targets_forma))
        st = max(1, int(stride))
        blocked_frames: list[dict[str, Any]] = []
        by_blocker: dict[str, list[int]] = {}
        checked = 0
        for k in range(0, n, st):
            checked += 1
            e = eyes_forma[k]
            t = targets_forma[k]
            ok, blockers = self.check_sightline(
                (float(e[0]), float(e[1]), float(e[2])),
                (float(t[0]), float(t[1]), float(t[2])),
                margin=margin,
                ignore=ignore,
                stop_fraction=stop_fraction,
            )
            if not ok:
                blocked_frames.append({"frame": k, "blockers": blockers})
                for b in blockers:
                    by_blocker.setdefault(b, []).append(k)
        return {
            "ok": len(blocked_frames) == 0,
            "frames_checked": checked,
            "blocked_count": len(blocked_frames),
            "blocked_by": {b: {"count": len(fs), "first_frame": fs[0], "last_frame": fs[-1]} for b, fs in by_blocker.items()},
            "blocked_frames": blocked_frames[:50],
        }

    def modules_bbox(self, module_names: Sequence[str] | None = None) -> tuple[list[float], list[float]]:
        """Compute the exact Forma-space union `[bbox_min, bbox_max]` for selected ingested modules."""
        return compute_modules_bbox({"modules": self.modules}, module_names)

    def to_dict(self) -> dict[str, Any]:
        bmin = self.bbox_min or [0.0, 0.0, 0.0]
        bmax = self.bbox_max or [0.0, 0.0, 0.0]
        size = [round(bmax[i] - bmin[i], 4) for i in range(3)]
        return {
            "title": self.title,
            "bbox_min_forma": [round(v, 4) for v in bmin],
            "bbox_max_forma": [round(v, 4) for v in bmax],
            "size_forma": size,
            "height_m": size[2],
            "radius_xy_m": round(0.5 * math.hypot(size[0], size[1]), 4),
            "modules": self.modules,
            "anchors": self.anchors,
            "obstacles": self.obstacles,
            "vistas": self.vistas,
        }

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> dict[str, Any]:
        return json.loads(Path(path).read_text(encoding="utf-8"))


def audit_assembly_geometry(
    eval_res: FormaEvalResult,
    *,
    ground_z: float = 0.0,
    float_tol_m: float = 0.05,
    coplanar_tol_m: float = 0.005,
    min_overlap_area_m2: float = 0.50,
    ignore_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Shift-left CPU preflight auditing Forma part AABBs for floating slabs & coplanar z-fighting.

    Runs in <2 ms directly on `eval_forma().raw_obs["parts"]` before Blender conditioning or GPU probes:
      - `floating_parts`: parts with `z_min > ground_z + float_tol_m` that have no overlapping support
        part touching or intersecting from below (`other.z_max >= z_min - float_tol_m`).
      - `coplanar_overlaps`: distinct part pairs sharing coplanar axis-aligned faces (`|a - b| <= coplanar_tol_m`)
        with overlapping face area `>= min_overlap_area_m2` (a primary cause of wall z-fighting).
    """
    parts_obs = eval_res.raw_obs.get("parts", {})
    boxes: list[tuple[str, list[float], list[float]]] = []
    for name, info in sorted(parts_obs.items()):
        if any(name.startswith(p) for p in ignore_prefixes):
            continue
        if "bbox_min" in info and "bbox_max" in info:
            bmin = [float(v) for v in info["bbox_min"]]
            bmax = [float(v) for v in info["bbox_max"]]
        elif info.get("bbox") and len(info["bbox"]) == 2:
            bmin = [float(v) for v in info["bbox"][0]]
            bmax = [float(v) for v in info["bbox"][1]]
        else:
            continue
        boxes.append((name, bmin, bmax))

    floating: list[dict[str, Any]] = []
    for i, (nm, mn, mx) in enumerate(boxes):
        if mn[2] <= ground_z + float_tol_m:
            continue
        supported = False
        for j, (onm, omn, omx) in enumerate(boxes):
            if i == j:
                continue
            # XY overlap + vertical contact or enclosure (supports from below, side attachment, or hung from ceiling!)
            ox = min(mx[0], omx[0]) - max(mn[0], omn[0])
            oy = min(mx[1], omx[1]) - max(mn[1], omn[1])
            oz = min(mx[2], omx[2]) - max(mn[2], omn[2])
            if ox >= -float_tol_m and oy >= -float_tol_m and oz >= -float_tol_m:
                supported = True
                break
        if not supported:
            floating.append({"part": nm, "z_min": round(mn[2], 4), "bbox_min": [round(v, 3) for v in mn], "bbox_max": [round(v, 3) for v in mx]})

    coplanar: list[dict[str, Any]] = []
    n_b = len(boxes)
    for i in range(n_b):
        n1, mn1, mx1 = boxes[i]
        for j in range(i + 1, n_b):
            n2, mn2, mx2 = boxes[j]
            # Check each axis for coplanar face coincidence with large 2D overlap on the other two axes
            for ax in range(3):
                other = [k for k in range(3) if k != ax]
                ov0 = min(mx1[other[0]], mx2[other[0]]) - max(mn1[other[0]], mn2[other[0]])
                ov1 = min(mx1[other[1]], mx2[other[1]]) - max(mn1[other[1]], mn2[other[1]])
                if ov0 <= 0.05 or ov1 <= 0.05 or (ov0 * ov1) < min_overlap_area_m2:
                    continue
                if abs(mn1[ax] - mn2[ax]) <= coplanar_tol_m or abs(mx1[ax] - mx2[ax]) <= coplanar_tol_m:
                    # Also ensure the two solids actually overlap slightly along `ax` (not merely abutting back-to-back)
                    if min(mx1[ax], mx2[ax]) - max(mn1[ax], mn2[ax]) > coplanar_tol_m * 2.0:
                        coplanar.append({
                            "parts": [n1, n2],
                            "axis": "xyz"[ax],
                            "overlap_area_m2": round(ov0 * ov1, 3),
                        })
                        break

    return {
        "ok": len(floating) == 0 and len(coplanar) == 0,
        "parts_audited": len(boxes),
        "floating_parts": floating,
        "coplanar_overlaps": coplanar[:50],
    }


def compute_modules_bbox(
    anchors_dict: dict[str, Any],
    module_names: Sequence[str] | None = None,
) -> tuple[list[float], list[float]]:
    """Compute the exact Forma-space union `(bbox_min, bbox_max)` across selected modules in an `anchors.json` dict."""
    mods = anchors_dict.get("modules", {})
    selected = list(mods.keys()) if module_names is None else list(module_names)
    if not selected:
        raise ValueError("No modules available to compute bounding box.")
    missing = [m for m in selected if m not in mods]
    if missing:
        raise KeyError(f"Unknown module(s) in compute_modules_bbox: {missing} (available: {sorted(mods.keys())})")
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for m in selected:
        bmin = mods[m]["bbox_min_forma"]
        bmax = mods[m]["bbox_max_forma"]
        for i in range(3):
            lo[i] = min(lo[i], float(bmin[i]))
            hi[i] = max(hi[i], float(bmax[i]))
    return [round(v, 4) for v in lo], [round(v, 4) for v in hi]
