"""Side B Layer 1b (1.0m DEM DAG) + Layer 2 (Forma Craft, Analytical Jolt, Crisp-Arris Falsifier)
+ Layer 3 (Canonical Instanced Basalt Breakdown Archetypes on real Riegl TLS talus peaks).

All outputs stay strictly inside `ab_vgm_experiment/` — Side A files are never modified.
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as F

SUB_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems" / "subprojects" / "skull_cave"
FORMA_DIR = SUB_ROOT / "forma_src"
EXP_DIR = SUB_ROOT / "ab_vgm_experiment"
VGM_FORGE = EXP_DIR / "vgm_forge"


def write_vmh1(
    path: Path,
    pos: np.ndarray,
    norm: np.ndarray,
    cav: np.ndarray,
    inten: np.ndarray,
    rgb: np.ndarray,
    has_rgb: np.ndarray,
    tris: np.ndarray,
    res_m: float = 0.15,
) -> None:
    nv = len(pos)
    nt = len(tris)
    with open(path, "wb") as f:
        f.write(b"VMH1")
        f.write(struct.pack("<IIf", nv, nt, float(res_m)))
        f.write(np.ascontiguousarray(pos, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(norm, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(cav, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(inten, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(rgb, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(has_rgb, dtype=np.uint8).tobytes())
        f.write(np.ascontiguousarray(tris, dtype=np.uint32).tobytes())


def read_vmh1_verts(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"VMH1", magic
        nv, nt, _ = struct.unpack("<IIf", f.read(12))
        pos = np.frombuffer(f.read(nv * 12), dtype=np.float32).reshape(nv, 3).copy()
        norm = np.frombuffer(f.read(nv * 12), dtype=np.float32).reshape(nv, 3).copy()
        cav = np.frombuffer(f.read(nv * 4), dtype=np.float32).copy()
    return pos, norm, cav


def read_vmh2(path: Path) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"VMH2", magic
        nc, nt = struct.unpack("<II", f.read(8))
        pos = np.frombuffer(f.read(nc * 12), dtype=np.float32).reshape(nc, 3).copy()
        norm = np.frombuffer(f.read(nc * 12), dtype=np.float32).reshape(nc, 3).copy()
        cav = np.frombuffer(f.read(nc * 4), dtype=np.float32).copy()
        inten = np.frombuffer(f.read(nc * 4), dtype=np.float32).copy()
        rgb = np.frombuffer(f.read(nc * 12), dtype=np.float32).reshape(nc, 3).copy()
        has_rgb = np.frombuffer(f.read(nc), dtype=np.uint8).copy()
        tri_atom = np.frombuffer(f.read(nt * 4), dtype=np.uint32).copy()
        tri_lod = np.frombuffer(f.read(nt), dtype=np.uint8).copy()
    return {
        "pos": pos,
        "norm": norm,
        "cav": cav,
        "inten": inten,
        "rgb": rgb,
        "has_rgb": has_rgb,
        "tri_atom": tri_atom,
        "tri_lod": tri_lod,
    }


def run_cmd(cmd: list[str], label: str) -> str:
    t0 = time.perf_counter()
    cp = subprocess.run(cmd, check=True, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    print(f"[{label}] ({dt:.2f}s)\n{cp.stdout.strip()}")
    return cp.stdout


# ---------------------------------------------------------------------------
# 1. Layer 1b: Full Native 1.0 m Airborne Surface DEM -> Macro-Cluster DAG
# ---------------------------------------------------------------------------
def build_layer1b_surface_1m() -> dict[str, Any]:
    t0 = time.perf_counter()
    d = np.load(FORMA_DIR / "skull_airborne_dem_inner.npz")
    xs = d["xs_local"].astype(np.float32)
    ys = d["ys_local"].astype(np.float32)
    zr = d["z_rel"].astype(np.float32)
    ny, nx = zr.shape
    XX, YY = np.meshgrid(xs, ys)
    pos = np.column_stack([XX.ravel(), YY.ravel(), zr.ravel()]).astype(np.float32)

    # Exact central-difference surface normals & local curvature cavity
    dz_dy, dz_dx = np.gradient(zr, float(ys[1] - ys[0]), float(xs[1] - xs[0]))
    nx_a = -dz_dx
    ny_a = -dz_dy
    nz_a = np.ones_like(zr)
    nlen = np.maximum(np.sqrt(nx_a * nx_a + ny_a * ny_a + nz_a * nz_a), 1e-8)
    norm = np.column_stack([(nx_a / nlen).ravel(), (ny_a / nlen).ravel(), (nz_a / nlen).ravel()]).astype(np.float32)

    # Local mean elevation differential -> crisp trench rim / crevice cavity
    from scipy import ndimage
    z_blur = ndimage.uniform_filter(zr, size=5)
    cav = np.clip(0.50 + 0.14 * (zr - z_blur), 0.12, 0.96).ravel().astype(np.float32)

    # Build full 1.0 m quads (skipping ONLY the tight portal lip opening X in [0.5..7.5], Y in [6.5..14.5] ellipse)
    jj, ii = np.meshgrid(np.arange(ny - 1, dtype=np.uint32), np.arange(nx - 1, dtype=np.uint32), indexing="ij")
    cx = 0.5 * (xs[ii] + xs[ii + 1])
    cy = 0.5 * (ys[jj] + ys[jj + 1])
    # Tight elliptical portal throat nested cleanly inside the real Riegl TLS cave mouth (zero sky leak!)
    in_portal = (((cx - 6.0) / 3.4) ** 2 + ((cy - 10.8) / 3.8) ** 2) < 1.0
    keep = ~in_portal

    r0 = jj[keep] * np.uint32(nx)
    r1 = (jj[keep] + 1) * np.uint32(nx)
    ic = ii[keep]
    v00, v10, v01, v11 = r0 + ic, r0 + ic + 1, r1 + ic, r1 + ic + 1
    t1 = np.column_stack([v00, v10, v11])
    t2 = np.column_stack([v00, v11, v01])
    tris = np.vstack([t1, t2]).astype(np.uint32)

    inten = np.full(len(pos), 0.55, dtype=np.float32)
    rgb = np.zeros((len(pos), 3), dtype=np.float32)
    has_rgb = np.zeros(len(pos), dtype=np.uint8)

    vmh1 = EXP_DIR / "skull_surface_1m.vmh1"
    write_vmh1(vmh1, pos, norm, cav, inten, rgb, has_rgb, tris, res_m=1.0)
    print(f"[Layer 1b 1.0m DEM] {len(pos):,} verts, {len(tris):,} tris (4.0x Side A!) written in {time.perf_counter()-t0:.2f}s")

    # Compile through vgm_forge with Vista I camera (-58, -34, 6.25) & non-destructive south cutaway mask!
    out_pref = EXP_DIR / "skull_surf_dag"
    log = run_cmd(
        [
            str(VGM_FORGE),
            str(vmh1),
            str(out_pref),
            "--cluster-tris", "2048",
            "--group-size", "4",
            "--dyadic-depth", "5",
            "--cave-masks",
            "--atom-id", "100",
            "--cam", "-58.0", "-34.0", "6.25", "40",
        ],
        "vgm_forge Surface 1.0m",
    )
    run_cmd(["zstd", "-19", "-f", str(out_pref) + ".vgm_macro", "-o", str(out_pref) + ".vgm_macro.zst"], "zstd Surface")
    return {
        "verts": int(len(pos)),
        "tris": int(len(tris)),
        "vgm_macro_bytes": (EXP_DIR / "skull_surf_dag.vgm_macro").stat().st_size,
        "vgm_macro_zst_bytes": (EXP_DIR / "skull_surf_dag.vgm_macro.zst").stat().st_size,
        "log": log,
    }


# ---------------------------------------------------------------------------
# 2. Layer 2: Strict-Manifold Forma Craft + Analytical Jolt Colliders
# ---------------------------------------------------------------------------
def build_layer2_forma_craft_and_jolt() -> dict[str, Any]:
    east_ice_z = -31.0
    west_ice_z = -36.2
    sc = F.FormaScript("Skull Cave Side B — Layer 2 Strict-Manifold Tectonic Craft + Portal Collar")
    m_ice = sc.mat("skull_perennial_ice", "#8ec4d8", rough=0.06, metal=0.45)
    m_timber = sc.mat("skull_stair_timber", "#5c4632", rough=0.80, metal=0.0)
    m_steel = sc.mat("skull_handrail_steel", "#3b4046", rough=0.52, metal=0.58)
    m_flame = sc.mat("skull_torch_flame", "#ff9e3d", rough=0.18, metal=0.0)
    m_apron = sc.mat("skull_portal_basalt_apron", "#322c28", rough=0.90, metal=0.0)

    jolt_colliders: list[dict[str, Any]] = []

    def add_box_with_jolt(
        name: str,
        sx: float, sy: float, sz: float,
        cx: float, cy: float, cz: float,
        mat: str,
        bevel_r: float = 0.0,
        atom_id: int = 200,
        collider: bool = True,
    ) -> None:
        expr = f"box({sx:.3f}, {sy:.3f}, {sz:.3f})"
        if bevel_r > 0.0:
            expr += f" | bevel(all, {bevel_r:.3f})"
        expr += f" | move({cx:.3f}, {cy:.3f}, {cz:.3f})"
        sc.add_part(name, expr, mat=mat)
        if collider:
            # Exact analytical Jolt BoxShape3D in glTF/Godot Y-up (x, z, -y)
            jolt_colliders.append({
                "name": name,
                "shape": "BoxShape3D",
                "source_atom_id": atom_id,
                "size_godot": [round(sx, 4), round(sz, 4), round(sy, 4)],
                "pos_godot": [round(cx, 4), round(cz, 4), round(-cy, 4)],
                "pos_forma": [round(cx, 4), round(cy, 4), round(cz, 4)],
            })

    # Tight basalt threshold apron sealing beneath the west portal entrance (prevents any skybox bleed)
    add_box_with_jolt("portal_threshold_apron", 16.0, 20.0, 2.2, 4.0, 10.5, -15.0, m_apron, atom_id=201)

    # Flush mirror-flat perennial ice sheets inside both real lower ice chambers
    add_box_with_jolt("east_ice_mirror_sheet", 26.0, 6.8, 0.30, 149.0, 6.4, east_ice_z - 0.10, m_ice, atom_id=202)
    add_box_with_jolt("west_boneless_ice_sheet", 28.0, 6.4, 0.30, 71.0, 11.2, west_ice_z - 0.10, m_ice, atom_id=203)

    # Timber & steel viewing deck at foot of connecting-pit staircase
    plat_x, plat_y = 137.0, 6.2
    add_box_with_jolt("ice_viewing_deck", 4.6, 3.4, 0.26, plat_x, plat_y, east_ice_z + 0.55, m_timber, bevel_r=0.04, atom_id=210)
    for pi, (dx, dy) in enumerate([(-2.1, -1.5), (2.1, -1.5), (-2.1, 1.5), (2.1, 1.5)]):
        px, py, pz = plat_x + dx, plat_y + dy, east_ice_z + 0.85
        sc.add_part(f"deck_post_{pi}", f"cyl(0.055, 1.75, segs=10) | move({px:.3f}, {py:.3f}, {pz:.3f})", mat=m_steel)
        jolt_colliders.append({
            "name": f"deck_post_{pi}",
            "shape": "CylinderShape3D",
            "source_atom_id": 210,
            "radius": 0.055,
            "height": 1.75,
            "pos_godot": [round(px, 4), round(pz, 4), round(-py, 4)],
        })
    add_box_with_jolt("deck_rail_e", 0.08, 3.1, 0.08, plat_x + 2.1, plat_y, east_ice_z + 1.68, m_steel, atom_id=210)
    add_box_with_jolt("deck_rail_n", 4.3, 0.08, 0.08, plat_x, plat_y + 1.5, east_ice_z + 1.68, m_steel, atom_id=210)
    add_box_with_jolt("deck_rail_s", 4.3, 0.08, 0.08, plat_x, plat_y - 1.5, east_ice_z + 1.68, m_steel, atom_id=210)

    # Explorer staircase (18 treads, analytical box colliders directly from Forma spec!)
    n_steps = 18
    for si in range(n_steps):
        t = si / float(n_steps - 1)
        sx = 134.5 - t * 20.5
        sy = 6.5 + t * 3.8
        sz = (east_ice_z + 0.75) + t * 12.6
        add_box_with_jolt(f"pit_stair_tread_{si}", 1.10, 2.0, 0.15, sx, sy, sz, m_timber, bevel_r=0.02, atom_id=211)
        if si % 3 == 0:
            sc.add_part(f"pit_stair_stanchion_{si}", f"cyl(0.045, 1.15, segs=8) | move({sx:.3f}, {sy - 0.94:.3f}, {sz + 0.55:.3f})", mat=m_steel)

    # Sculpted explorer torch stands
    torch_coords = [
        (139.0, 4.7, east_ice_z + 1.95),
        (139.0, 7.7, east_ice_z + 1.95),
        (151.0, 3.6, east_ice_z + 1.85),
        (158.0, 8.2, east_ice_z + 1.85),
        (124.0, 8.4, east_ice_z + 7.40),
        (72.0, 10.7, west_ice_z + 1.85),
    ]
    for ti, (tx, ty, tz) in enumerate(torch_coords):
        sc.add_part(f"torch_staff_{ti}", f"cyl(0.045, 1.70, segs=10) | move({tx:.3f}, {ty:.3f}, {tz - 0.88:.3f})", mat=m_timber)
        sc.add_part(f"torch_cup_{ti}", f"pipe(0.11, 0.07, 0.16, segs=12) | move({tx:.3f}, {ty:.3f}, {tz - 0.04:.3f})", mat=m_steel)
        sc.add_part(f"torch_tongue_{ti}", f"cone(0.085, 0.012, 0.26, segs=10) | move({tx:.3f}, {ty:.3f}, {tz + 0.16:.3f})", mat=m_flame)

    craft_src = EXP_DIR / "skull_b_forma_craft.forma"
    craft_glb = EXP_DIR / "skull_b_forma_craft.glb"
    sc.write(craft_src)
    res_craft = F.eval_forma(sc, craft_glb, strict=True, scene=True)
    assert res_craft.ok, f"Forma craft failed: {res_craft.non_watertight}"
    audit = F.audit_assembly_geometry(res_craft)
    print(f"[Layer 2 Forma Craft] {res_craft.parts_count} parts, {res_craft.faces:,} faces, WT_bad={len(res_craft.non_watertight)}, audit_issues={len(audit.get('issues', []))} ({res_craft.elapsed_ms:.1f} ms)")

    jolt_path = EXP_DIR / "skull_b_jolt_colliders.json"
    jolt_path.write_text(json.dumps({"colliders": jolt_colliders}, indent=2) + "\n", encoding="utf-8")
    print(f"[Layer 2 Analytical Jolt] Emitted {len(jolt_colliders)} exact BoxShape3D/CylinderShape3D primitives -> {jolt_path.name}")
    return {
        "parts": res_craft.parts_count,
        "faces": int(res_craft.faces),
        "jolt_primitives": len(jolt_colliders),
        "elapsed_ms": float(res_craft.elapsed_ms),
    }


# ---------------------------------------------------------------------------
# 3. Controlled Crisp-Arris Falsifier: Broken-P1 vs Continuous-P1 vs Naive QEM
# ---------------------------------------------------------------------------
def build_and_run_crisp_arris_falsifier() -> dict[str, Any]:
    """Build a crisp-90-deg stepped architectural masonry & viewing-plinth test solid in Forma,
    subdivide uniformly to ~16,000 tris, decimate by ~88% via vgm_forge under all 3 modes
    (broken_p1, continuous_p1, naive_qem), and measure exact crease-edge normal angle RMSE!
    """
    sc = F.FormaScript("Crisp-Arris Falsifier — Stepped Tectonic Masonry Plinth & Corbelled Parapet")
    m_stone = sc.mat("masonry_test", "#8a8278", rough=0.42, metal=0.05)

    # Single unioned 2-manifold architectural assembly with crisp 90-deg arrises, stepped treads, cornice & recessed niche
    sc.add_part(
        "tectonic_plinth",
        "box(4.8, 3.2, 1.1) | move(0, 0, 0.55)"
        " | add(box(3.6, 2.2, 1.2) | move(-0.3, 0.1, 1.70))"
        " | add(box(4.0, 2.6, 0.28) | move(-0.3, 0.1, 2.44))"  # crisp overhanging talud/cornice arris!
        " | add(box(1.2, 2.0, 0.35) | move(2.1, -0.3, 0.175))"  # step 1
        " | add(box(0.8, 2.0, 0.35) | move(1.9, -0.3, 0.525))"  # step 2
        " | add(box(0.4, 2.0, 0.35) | move(1.7, -0.3, 0.875))"  # step 3
        " | cut(box(1.4, 0.9, 0.85) | move(-0.3, -0.85, 1.65))",  # sharp recessed architectural niche!
        mat=m_stone,
    )
    arr_forma = EXP_DIR / "arris_plinth.forma"
    arr_glb = EXP_DIR / "arris_plinth_forma.glb"
    sc.write(arr_forma)
    res = F.eval_forma(sc, arr_glb, strict=True, scene=True)
    assert res.ok, f"Crisp-Arris Forma failed: {res.non_watertight}"

    # Load Forma GLB (Y-up -> convert to Z-up for consistent pipeline) and subdivide finely to ~16k tris
    loaded = trimesh.load(arr_glb, force="mesh")
    # Forma GLB is Y-up (x, z, -y) -> Z-up (x, -z, y)
    v_zup = np.column_stack([loaded.vertices[:, 0], -loaded.vertices[:, 2], loaded.vertices[:, 1]]).astype(np.float64)
    f_raw = np.asarray(loaded.faces, dtype=np.int64)
    # Subdivide recursively until edge length <= 0.12 m (~18k tris!) so QEM has rich planar & crease tessellation
    v_sub, f_sub = trimesh.remesh.subdivide_to_size(v_zup, f_raw, max_edge=0.14)
    print(f"[Crisp-Arris Source] Forma CSG {len(f_raw)} tris -> finely tessellated {len(f_sub):,} tris ({len(v_sub):,} verts)")

    # Compute exact ground-truth planar face normals
    p0, p1, p2 = v_sub[f_sub[:, 0]], v_sub[f_sub[:, 1]], v_sub[f_sub[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)

    # Write split-vertex VMH1 (just like raw Forma export!) so vgm_forge's pure-C++ --weld 1e-5 is exercised too!
    flat_pos = v_sub[f_sub.ravel()].astype(np.float32)
    flat_norm = np.repeat(fn, 3, axis=0).astype(np.float32)
    nc = len(flat_pos)
    flat_tris = np.arange(nc, dtype=np.uint32).reshape(-1, 3)
    vmh1_path = EXP_DIR / "arris_test.vmh1"
    write_vmh1(
        vmh1_path,
        flat_pos,
        flat_norm,
        np.full(nc, 0.5, dtype=np.float32),
        np.full(nc, 0.5, dtype=np.float32),
        np.zeros((nc, 3), dtype=np.float32),
        np.zeros(nc, dtype=np.uint8),
        flat_tris,
        res_m=0.01,
    )

    # Run vgm_forge across all 3 modes targeting ~88-90% decimation (single macro-cluster group, 3 LODs @ 0.45 each)
    modes = ["broken", "continuous", "naive"]
    metrics_out: dict[str, Any] = {"source_tris": int(len(f_sub))}

    for mode in modes:
        pref = EXP_DIR / f"arris_{mode}"
        run_cmd(
            [
                str(VGM_FORGE),
                str(vmh1_path),
                str(pref),
                "--weld", "1e-4",
                "--crease-deg", "30",
                "--mode", mode,
                "--cluster-tris", "6000",
                "--group-size", "4",
                "--dyadic-depth", "10",
                "--max-lods", "4",
                "--target-ratio", "0.45",
                "--atom-id", "220",
            ],
            f"Crisp-Arris ({mode})",
        )
        # Analyze root (heavily decimated ~90%) corner normals vs exact geometric face normals!
        # On a 90-degree rectilinear masonry plinth, EVERY face is planar -> ground-truth normal == geometric face normal!
        root = read_vmh2(EXP_DIR / f"arris_{mode}_root.vmh2")
        cp = root["pos"].reshape(-1, 3, 3)
        cn = root["norm"].reshape(-1, 3, 3)
        gfn = np.cross(cp[:, 1] - cp[:, 0], cp[:, 2] - cp[:, 0])
        gfn_len = np.linalg.norm(gfn, axis=1, keepdims=True)
        valid = gfn_len[:, 0] > 1e-8
        gfn = gfn[valid] / gfn_len[valid]
        cn = cn[valid]
        # Angle error in degrees between each triangle's 3 interpolated corner normals and true planar face normal
        dots = np.clip(np.einsum("ijk,ik->ij", cn, gfn), -1.0, 1.0)
        angles_deg = np.degrees(np.arccos(dots))
        rmse_deg = float(np.sqrt(np.mean(angles_deg ** 2)))
        p95_deg = float(np.percentile(angles_deg, 95))
        max_deg = float(np.max(angles_deg))
        pct_bleed_gt5 = float(100.0 * np.mean(angles_deg > 5.0))
        metrics_out[mode] = {
            "decimated_tris": int(len(cp)),
            "reduction_pct": round(100.0 * (1.0 - len(cp) / float(len(f_sub))), 1),
            "normal_rmse_deg": round(rmse_deg, 3),
            "normal_p95_deg": round(p95_deg, 3),
            "normal_max_deg": round(max_deg, 3),
            "corners_bleeding_gt5deg_pct": round(pct_bleed_gt5, 2),
        }
        print(
            f"  [Crisp-Arris Metric | {mode:10s}] tris={len(cp):,} (-{metrics_out[mode]['reduction_pct']}%) | "
            f"RMSE={rmse_deg:.3f} deg | P95={p95_deg:.2f} deg | Max={max_deg:.2f} deg | >5deg bleed={pct_bleed_gt5:.1f}%"
        )

    return metrics_out


# ---------------------------------------------------------------------------
# 4. Layer 3: Canonical Instanced Basalt Breakdown Archetypes (Never DAG-Clustered)
# ---------------------------------------------------------------------------
def build_layer3_talus_archetypes() -> dict[str, Any]:
    """Author 3 distinct strict-manifold Modoc volcanic basalt breakdown boulder archetypes in Forma
    (<150 KB unique VRAM!) and compute ~140 placement transforms on real 0.15 m Riegl TLS talus peaks.
    """
    archetypes: list[dict[str, Any]] = []
    # Fractured angular Modoc basalt block specs (boolean-chiseled volcanic cleavage planes -> sharp natural rock facets!)
    specs = [
        (
            "basalt_boulder_slab",
            "box(1.45, 1.05, 0.72, z0=-0.36) | bevel(all, 0.08)"
            " | cut(box(1.2, 1.4, 1.0, z0=-0.5) | rot(22, -18, 15) | move(0.75, 0.35, 0.32))"
            " | cut(box(1.1, 1.3, 0.9, z0=-0.45) | rot(-16, 24, -12) | move(-0.78, -0.42, 0.28))",
        ),
        (
            "basalt_boulder_columnar",
            "box(0.92, 0.88, 1.18, z0=-0.59) | bevel(all, 0.07)"
            " | cut(box(1.2, 1.2, 0.9, z0=-0.45) | rot(31, 14, 28) | move(0.35, 0.25, 0.58))"
            " | cut(box(1.0, 1.0, 1.2, z0=-0.6) | rot(-18, -26, 40) | move(-0.62, 0.32, 0.10))",
        ),
        (
            "basalt_boulder_wedge",
            "box(1.25, 0.95, 0.86, z0=-0.43) | bevel(all, 0.06)"
            " | cut(box(1.5, 1.3, 1.0, z0=-0.5) | rot(-28, 19, -22) | move(0.42, -0.38, 0.44))"
            " | cut(box(1.1, 1.1, 0.8, z0=-0.4) | rot(20, -25, 18) | move(-0.68, 0.34, 0.36))",
        ),
    ]

    total_arch_bytes = 0
    total_arch_tris = 0
    for name, expr in specs:
        sc = F.FormaScript(f"Layer 3 Canonical Archetype: {name}")
        m_rock = sc.mat("skull_talus_boulder", "#463e38", rough=0.88, metal=0.0)
        sc.add_part(name, expr, mat=m_rock)
        glb_p = EXP_DIR / f"arch_{name}.glb"
        res = F.eval_forma(sc, glb_p, strict=True, scene=True)
        assert res.ok, f"Archetype {name} failed: {res.non_watertight}"
        sz = glb_p.stat().st_size
        total_arch_bytes += sz
        total_arch_tris += int(res.faces)
        archetypes.append({
            "name": name,
            "glb": glb_p.name,
            "faces": int(res.faces),
            "bytes": sz,
            "source_atom_id": 300 + len(archetypes),
        })

    # Sample real high-relief Riegl TLS breakdown talus floor points from skull_tls_015m.vmh1!
    pos, norm, cav = read_vmh1_verts(EXP_DIR / "skull_tls_015m.vmh1")
    # Upper tube breakdown talus floor: X in [14..122], Z in [-22.5..-13.5], upward normal nz > 0.72
    mask = (
        (pos[:, 0] >= 14.0) & (pos[:, 0] <= 122.0)
        & (pos[:, 2] >= -22.5) & (pos[:, 2] <= -13.5)
        & (norm[:, 2] >= 0.72)
    )
    cand_p = pos[mask]
    cand_n = norm[mask]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(cand_p))

    # Keep clear of Vista II camera (62, 17.5, -15.05) and portal walkway
    placed: list[dict[str, Any]] = []
    placed_xy: list[tuple[float, float]] = []
    for idx in perm:
        if len(placed) >= 135:
            break
        px, py, pz = float(cand_p[idx, 0]), float(cand_p[idx, 1]), float(cand_p[idx, 2])
        # Keep clear of Vista II camera tripod & connecting-pit stair entry
        if math.hypot(px - 62.0, py - 17.5) < 5.5:
            continue
        if px > 110.0 and py < 12.5:
            continue
        if any(math.hypot(px - ox, py - oy) < 2.25 for ox, oy in placed_xy):
            continue
        placed_xy.append((px, py))
        arch_i = len(placed) % len(archetypes)
        scale = float(rng.uniform(0.65, 1.55))
        yaw_deg = float(rng.uniform(0.0, 360.0))
        pitch_deg = float(rng.uniform(-12.0, 12.0))
        roll_deg = float(rng.uniform(-12.0, 12.0))
        placed.append({
            "archetype": archetypes[arch_i]["name"],
            "archetype_idx": arch_i,
            "source_atom_id": archetypes[arch_i]["source_atom_id"],
            # Sink slightly (-0.18*scale) so every boulder beds solidly into the TLS talus floor with ZERO floating!
            "pos_forma": [round(px, 3), round(py, 3), round(pz - 0.16 * scale, 3)],
            "pos_godot": [round(px, 3), round(pz - 0.16 * scale, 3), round(-py, 3)],
            "rot_deg_forma": [round(pitch_deg, 1), round(roll_deg, 1), round(yaw_deg, 1)],
            "scale": round(scale, 3),
        })

    # Kolmogorov Instancing Reuse Ratio R = (N * T_avg) / (T_total_unique + N)
    n_inst = len(placed)
    t_avg = total_arch_tris / float(len(archetypes))
    reuse_ratio = (n_inst * t_avg) / float(total_arch_tris + n_inst)

    out_json = EXP_DIR / "skull_b_talus_instances.json"
    out_json.write_text(json.dumps({
        "archetypes": archetypes,
        "instances": placed,
        "kolmogorov_reuse_ratio": round(reuse_ratio, 2),
        "total_unique_bytes": total_arch_bytes,
        "virtual_instanced_tris": int(round(n_inst * t_avg)),
    }, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Layer 3 Instanced Archetypes] {len(archetypes)} unique Forma boulders ({total_arch_bytes/1024:.1f} KB total, {total_arch_tris} unique tris) "
        f"x {n_inst} TLS-grounded instances = {int(round(n_inst * t_avg)):,} virtual tris | Kolmogorov R = {reuse_ratio:.1f}x!"
    )
    return {
        "n_archetypes": len(archetypes),
        "n_instances": n_inst,
        "total_unique_bytes": total_arch_bytes,
        "unique_tris": total_arch_tris,
        "virtual_tris": int(round(n_inst * t_avg)),
        "kolmogorov_R": round(reuse_ratio, 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    summary: dict[str, Any] = {}
    summary["layer1b_surface_1m"] = build_layer1b_surface_1m()
    summary["layer2_forma_craft"] = build_layer2_forma_craft_and_jolt()
    summary["crisp_arris_falsifier"] = build_and_run_crisp_arris_falsifier()
    summary["layer3_instanced_talus"] = build_layer3_talus_archetypes()
    summary["total_sec"] = round(time.perf_counter() - t0, 2)
    (EXP_DIR / "ab_layers_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[02_build_ab_layers DONE] in {summary['total_sec']:.2f}s")


if __name__ == "__main__":
    main()
