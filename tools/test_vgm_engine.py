"""Automated self-test & invariant suite for `studio/vgm_engine.py` and `tools/vgm/`."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

STUDIO_ROOT = Path(__file__).resolve().parent.parent
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.vgm_engine as VGM


def test_1_broken_p1_crisp_arris_and_zero_tears(tmp: Path) -> None:
    """Subdivided 90-degree box -> pure-C++ weld -> -90%+ Broken-P1 decimation:
    asserts normal RMSE < 0.05 deg AND delta_open_edges == 0!
    """
    # Build subdivided 2m x 2m x 2m cube (12x12 grid per face -> 1,728 tris) with split corners!
    n = 12
    u = np.linspace(-1.0, 1.0, n + 1, dtype=np.float32)
    UU, VV = np.meshgrid(u, u)
    faces_defs = [
        (np.ones_like(UU), UU, VV, (1, 0, 0)),
        (-np.ones_like(UU), -UU, VV, (-1, 0, 0)),
        (UU, np.ones_like(UU), -VV, (0, 1, 0)),
        (UU, -np.ones_like(UU), VV, (0, -1, 0)),
        (UU, VV, np.ones_like(UU), (0, 0, 1)),
        (UU, -VV, -np.ones_like(UU), (0, 0, -1)),
    ]
    all_p, all_n = [], []
    for X, Y, Z, nvec in faces_defs:
        pts = np.stack([X, Y, Z], axis=-1)
        for j in range(n):
            for i in range(n):
                p00, p10, p01, p11 = pts[j, i], pts[j, i + 1], pts[j + 1, i], pts[j + 1, i + 1]
                for tri in [(p00, p10, p11), (p00, p11, p01)]:
                    all_p.extend(tri)
                    all_n.extend([nvec, nvec, nvec])
    pos = np.asarray(all_p, dtype=np.float32)
    nrm = np.asarray(all_n, dtype=np.float32)
    tris = np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)

    vmh1 = VGM.write_vmh1(tmp / "cube.vmh1", pos, nrm, tris, res_m=0.05)
    res = VGM.compile_vgm_dag(
        vmh1, tmp / "cube_dag",
        mode="broken", cluster_tris=256, group_size=4, dyadic_depth=10,
        weld_eps=1e-4, crease_deg=30.0, max_lods=4, target_ratio=0.45,
        cam_lookat=(4.0, 4.0, 3.0, 0.0, 0.0, 0.0, 50.0, 1.777),
        emit=("root",),
    )
    assert res.ok, f"Expected zero-tear DAG, got delta_open={res.delta_open_edges_root}"
    assert res.open_edges_lod0 == 0 and res.open_edges_root == 0, f"Closed cube leaked open edges: {res.open_edges_lod0} -> {res.open_edges_root}"

    root = VGM.read_vmh2(res.root_vmh2)
    cp = root["pos"].reshape(-1, 3, 3)
    cn = root["norm"].reshape(-1, 3, 3)
    gfn = np.cross(cp[:, 1] - cp[:, 0], cp[:, 2] - cp[:, 0])
    gfn /= np.maximum(np.linalg.norm(gfn, axis=1, keepdims=True), 1e-12)
    dots = np.clip(np.einsum("ijk,ik->ij", cn, gfn), -1.0, 1.0)
    rmse_deg = float(np.sqrt(np.mean(np.degrees(np.arccos(dots)) ** 2)))
    assert rmse_deg < 0.05, f"Broken-P1 RMSE too high: {rmse_deg:.4f} deg"
    print(f"  [PASS 1] Broken-P1 90-deg cube ({len(tris)} -> {len(cp)} tris): RMSE={rmse_deg:.4f} deg, open_edges=0->0")


def test_2_heightfield_25d_mask_and_phys_bubble(tmp: Path) -> None:
    """2.5D sloped heightfield -> 1-bit sunken-court mask + 5cm physics bubble + indexed GLB export."""
    xs = np.linspace(0.0, 40.0, 41, dtype=np.float32)
    ys = np.linspace(0.0, 40.0, 41, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    zz = 0.08 * XX + 0.5 * np.sin(YY * 0.2)
    info = VGM.ingest_25d_heightfield_vmh1(xs, ys, zz, tmp / "dem.vmh1")
    assert info["tris"] == 40 * 40 * 2

    res = VGM.compile_vgm_dag(
        tmp / "dem.vmh1", tmp / "dem_dag",
        cluster_tris=512, group_size=4, dyadic_depth=7, max_lods=4,
        mask_boxes=[(1, 14.0, 26.0, 14.0, 26.0, -50.0, 50.0)],
        exclude_mask=2,  # bit 1
        cam_lookat=(-10.0, 20.0, 12.0, 20.0, 20.0, 1.5, 50.0, 1.777),
        phys_bubble=(20.0, 20.0, 1.6, 8.0, 0.05),
        emit=("lod0", "masked", "phys_bubble"),
    )
    assert res.ok and res.delta_open_edges_root <= 0, res.delta_open_edges_root
    assert res.masked_vmh2 is not None and res.phys_bubble_vmh2 is not None

    m_lod0 = VGM.read_vmh2(res.lod0_vmh2)
    m_mask = VGM.read_vmh2(res.masked_vmh2)
    assert len(m_mask["pos"]) < len(m_lod0["pos"]), "1-bit mask did not exclude sunken court!"

    # Verify binary .vgm_macro metadata header reader
    meta = VGM.read_vgm_macro_meta(res.vgm_macro_path)
    assert meta["n_clusters"] > 0 and meta["n_levels"] >= 2

    # Verify vectorized indexed GLB writer deduplicates shared corners!
    glb_info = VGM.export_indexed_glb(tmp / "dem.glb", [{
        "name": "terrain_25d", "pos_zup": m_mask["pos"], "norm_zup": m_mask["norm"],
    }])
    ps = glb_info["parts"]["terrain_25d"]
    assert ps["verts_out"] < ps["corners_in"], f"Expected vertex dedup, got {ps}"
    print(f"  [PASS 2] 2.5D DEM + 1-Bit Mask + Phys Bubble + Indexed GLB: dedup {ps['corners_in']}->{ps['verts_out']} verts, delta_open={res.delta_open_edges_root}")


def test_3_thin_wall_preflight_detector() -> None:
    """Verify opposing-normal slab preflight catches a 0.22m freestanding wall and passes a thick cave wall."""
    rng = np.random.default_rng(1)
    xs = np.linspace(-2.0, 2.0, 100)
    zs = np.linspace(0.0, 2.5, 60)
    XX, ZZ = np.meshgrid(xs, zs)
    p_front = np.column_stack([XX.ravel(), np.full(XX.size, -0.11), ZZ.ravel()])
    p_back = np.column_stack([XX.ravel(), np.full(XX.size, +0.11), ZZ.ravel()])
    pts_wall = np.vstack([p_front, p_back]).astype(np.float32) + rng.normal(0, 0.003, (2 * XX.size, 3)).astype(np.float32)
    n_wall = np.vstack([np.tile([0.0, -1.0, 0.0], (XX.size, 1)), np.tile([0.0, 1.0, 0.0], (XX.size, 1))]).astype(np.float32)

    r_wall = VGM.audit_thin_wall_preflight(pts_wall, n_wall)
    assert r_wall["thin_wall_detected"], f"Failed to flag 0.22m freestanding wall: {r_wall}"
    assert 0.18 <= r_wall["median_wall_thickness_m"] <= 0.26, r_wall

    # Thick single-sided surface (no opposing face within 0.50m) -> must route to TSDF!
    r_single = VGM.audit_thin_wall_preflight(p_front.astype(np.float32), np.tile([0.0, -1.0, 0.0], (XX.size, 1)).astype(np.float32))
    assert not r_single["thin_wall_detected"], f"False positive on single-sided thick wall: {r_single}"
    print(f"  [PASS 3] Thin-Wall Preflight: 0.22m wall flagged (med={r_wall['median_wall_thickness_m']}m), thick wall passed!")


def test_4_sunken_clip_shader() -> None:
    code = VGM.make_sunken_clip_shader_gdshader(max_rects=16)
    assert "clip_rects[16]" in code and "clip_union" in code and "discard;" in code
    print("  [PASS 4] Godot 4.7 pixel-exact sunken-court clip shader emitted cleanly (with clip_union early-out)")


def test_5_north_up_dem_winding_and_u16_glb(tmp: Path) -> None:
    """Descending Y (north-up GeoTIFF) must preserve +Z outward triangle winding, and <65535 verts uses u16 indices."""
    import json
    import struct

    xs = np.linspace(0.0, 20.0, 21, dtype=np.float32)
    ys_desc = np.linspace(20.0, 0.0, 21, dtype=np.float32)  # North-up GeoTIFF row order!
    XX, YY = np.meshgrid(xs, ys_desc)
    zz = 0.05 * XX + 0.03 * YY
    VGM.ingest_25d_heightfield_vmh1(xs, ys_desc, zz, tmp / "northup.vmh1")

    res = VGM.compile_vgm_dag(tmp / "northup.vmh1", tmp / "northup_dag", cluster_tris=256, max_lods=2, emit=("lod0",))
    assert res.ok, res
    lod0 = VGM.read_vmh2(res.lod0_vmh2)
    cp = lod0["pos"].reshape(-1, 3, 3)
    fn = np.cross(cp[:, 1] - cp[:, 0], cp[:, 2] - cp[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    assert float(fn[:, 2].min()) > 0.8, f"North-up DEM winding flipped! min fn.z={fn[:, 2].min()}"

    glb_path = tmp / "northup.glb"
    VGM.export_indexed_glb(glb_path, [{"name": "dem", "pos_zup": lod0["pos"], "norm_zup": lod0["norm"]}])
    raw = glb_path.read_bytes()
    json_len = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    idx_acc = gltf["accessors"][gltf["meshes"][0]["primitives"][0]["indices"]]
    assert idx_acc["componentType"] == 5123, f"Expected UNSIGNED_SHORT (5123), got {idx_acc['componentType']}"
    print(f"  [PASS 5] North-up DEM winding (+Z min={fn[:, 2].min():.3f}) & u16 GLB index buffer verified")


def test_6_dyadic_int16_overflow_guard(tmp: Path) -> None:
    """Span > 512 m at centered signed int16 dyadic_depth=7 must fail loudly instead of silently clamping."""
    xs = np.linspace(0.0, 600.0, 9, dtype=np.float32)
    ys = np.linspace(0.0, 600.0, 9, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    zz = np.zeros_like(XX)
    VGM.ingest_25d_heightfield_vmh1(xs, ys, zz, tmp / "wide.vmh1")
    threw = False
    try:
        VGM.compile_vgm_dag(tmp / "wide.vmh1", tmp / "wide_dag", dyadic_depth=7, max_lods=2)
    except RuntimeError as exc:
        threw = "--dyadic-depth" in str(exc)
    assert threw, "Expected loud RuntimeError with safe --dyadic-depth hint on int16 overflow!"
    # Safe depth=6 (step=15.625mm, full centered range=1024m) must succeed cleanly!
    res = VGM.compile_vgm_dag(tmp / "wide.vmh1", tmp / "wide_dag_ok", dyadic_depth=6, max_lods=2)
    assert res.ok
    print("  [PASS 6] Centered signed int16 overflow guard fails loudly at d=7 (600 m) and passes at d=6")


def test_7_thin_wall_float64_normals() -> None:
    """Verify hoisted float64 normal conversion in audit_thin_wall_preflight matches float32 results."""
    xs = np.linspace(-1.0, 1.0, 40)
    zs = np.linspace(0.0, 2.0, 40)
    XX, ZZ = np.meshgrid(xs, zs)
    p_front = np.column_stack([XX.ravel(), np.full(XX.size, -0.12), ZZ.ravel()])
    p_back = np.column_stack([XX.ravel(), np.full(XX.size, +0.12), ZZ.ravel()])
    pts = np.vstack([p_front, p_back]).astype(np.float64)
    nrm = np.vstack([np.tile([0.0, -1.0, 0.0], (XX.size, 1)), np.tile([0.0, 1.0, 0.0], (XX.size, 1))]).astype(np.float64)
    res = VGM.audit_thin_wall_preflight(pts, nrm, sample_count=800)
    assert res["thin_wall_detected"] and 0.20 <= res["median_wall_thickness_m"] <= 0.28, res
    print(f"  [PASS 7] Thin-wall preflight with float64 normals verified (med={res['median_wall_thickness_m']}m)")


def test_8_heightfield_exact_anchor_esr_and_rgb(tmp: Path) -> None:
    """Verify exact-anchor 2.5D heightfield upsampling (zero Gibbs overshoot on cliffs, 0.000m anchor err)
    and RGB/intensity/NaN-cell propagation into VGM2."""
    # Sharp 20 m mesa escarpment step on a 5 m coarse grid
    xs = np.arange(21, dtype=np.float32) * 5.0
    ys = np.arange(21, dtype=np.float32) * 5.0
    XX, YY = np.meshgrid(xs, ys)
    zc = np.where((XX >= 35.0) & (XX <= 65.0) & (YY >= 35.0) & (YY <= 65.0), 20.0, 0.0).astype(np.float32)

    z_bi = VGM.upsample_heightfield_exact_anchor(zc, factor=5, method="bicubic")
    z_pc = VGM.upsample_heightfield_exact_anchor(zc, factor=5, method="pchip_monotone")
    z_es = VGM.upsample_heightfield_exact_anchor(zc, factor=5, method="anisotropic_esr")

    assert float(np.max(np.abs(z_pc[0::5, 0::5] - zc))) < 1e-5, "PCHIP anchor drift!"
    assert float(np.max(np.abs(z_es[0::5, 0::5] - zc))) < 1e-5, "ESR anchor drift!"
    assert float(z_pc.min()) >= -1e-5 and float(z_pc.max()) <= 20.0 + 1e-5, f"PCHIP Gibbs overshoot: {z_pc.min()}..{z_pc.max()}"
    assert float(z_es.min()) >= -1e-5 and float(z_es.max()) <= 20.0 + 1e-5, f"ESR Gibbs overshoot: {z_es.min()}..{z_es.max()}"
    gibbs_bi = max(float(z_bi.max() - 20.0), float(-z_bi.min()))

    # Morphometrics + NaN margin + RGB/inten -> VMH1 -> VGM2
    morph = VGM.compute_heightfield_morphometrics(z_es, cell_m=1.0)
    assert morph["svf"].shape == z_es.shape and float(morph["svf"].min()) > 0.0
    z_nan = zc.copy()
    z_nan[0, 0] = np.nan
    rgb = np.full((*zc.shape, 3), [120, 180, 90], dtype=np.uint8)
    inten = np.clip(0.5 + 0.02 * zc, 0.0, 1.0).astype(np.float32)
    info = VGM.ingest_25d_heightfield_vmh1(xs, ys, z_nan, tmp / "esr_rgb.vmh1", rgb=rgb, inten=inten)
    assert info["tris"] == (20 * 20 - 1) * 2, f"Expected 1 NaN corner cell skipped, got {info}"
    res = VGM.compile_vgm_dag(tmp / "esr_rgb.vmh1", tmp / "esr_rgb_dag", dyadic_depth=7, max_lods=2)
    assert res.ok
    assert res.lod0_vmh2 is None and res.root_vmh2 is None, "Default emit=() must not emit debug .vmh2 files!"
    meta = VGM.read_vgm_macro_meta(res.vgm_macro_path)
    assert meta["format"] == "VGM3" and meta["indexed"] and meta["corner_bytes"] == 14
    print(f"  [PASS 8] Exact-anchor ESR/PCHIP (0.000m anchor, 0.00m Gibbs vs bicubic {gibbs_bi:.2f}m) + NaN-safe RGB VGM3 indexed + zero debug VMH2 default verified")


def test_9_round2_hardening_guards(tmp: Path) -> None:
    """Verify Round-2 UB/schema guards: dyadic_depth bounds, write_vrp1 RGB+origin, nested shader early-Z, VORK instancing."""
    import shutil
    import struct

    # 1. dyadic_depth > 30 rejected cleanly
    bad_depth = False
    try:
        VGM.compile_vgm_dag(tmp / "esr_rgb.vmh1", tmp / "bad_depth", dyadic_depth=31, max_lods=1)
    except RuntimeError as exc:
        bad_depth = "[0, 30]" in str(exc)
    assert bad_depth, "Expected loud error for dyadic_depth=31!"

    # 2. write_vrp1 float [0,1] RGB -> [0..255] uint8 + origin_offset + UTM guard
    pts_utm = np.array([[321340.5, 2071860.2, 51.0], [321341.0, 2071861.0, 52.0]], dtype=np.float64)
    rgb_f = np.array([[0.5, 0.25, 1.0], [0.0, 0.8, 0.2]], dtype=np.float32)
    inten = np.array([0.5, 0.7], dtype=np.float32)
    utm_rejected = False
    try:
        VGM.write_vrp1(tmp / "bad_utm.vrp1", [((321340.0, 2071860.0, 50.0), pts_utm, rgb_f, inten)])
    except ValueError:
        utm_rejected = True
    assert utm_rejected, "write_vrp1 must raise ValueError on uncentered UTM coordinates > 2e4!"

    vrp_ok = VGM.write_vrp1(
        tmp / "ok.vrp1",
        [((321340.0, 2071860.0, 50.0), pts_utm, rgb_f, inten)],
        origin_offset=(321340.0, 2071860.0, 50.0),
    )
    raw = vrp_ok.read_bytes()
    # 8B header + 16B scan hdr + 2*12B pos -> 6B rgb u8
    rgb_read = np.frombuffer(raw, dtype=np.uint8, count=6, offset=8 + 16 + 24).reshape(2, 3)
    assert int(rgb_read[0, 0]) == 128 and int(rgb_read[0, 2]) == 255 and int(rgb_read[1, 1]) == 204, f"Bad float RGB cast: {rgb_read}"

    # 3. Nested volume clip shader early-Z union-AABB guard
    sh = VGM.make_nested_volume_clip_shader_gdshader(max_boxes=8)
    assert "child_union_min" in sh and "child_union_max" in sh and "child_min[8]" in sh

    # 4. VORK add_instanced_mesh schema passes vork_check (optional when `vork` is installed)
    if shutil.which("vork"):
        import vgm_core.vork_engine as V

        b = V.VorkSceneBuilder(resolution=(320, 240))
        b.add_env_light("sky", "#88aacc", energy=0.5)
        b.mats.defs["inst_mat"] = {
            "inputs": {
                "base_color": {"attribute": "COLOR_0"},
                "base_weight": {"attribute": "INST_AO"},
                "specular_roughness": 0.85,
            }
        }
        v_tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        f_tri = np.array([[0, 1, 2]], dtype=np.uint32)
        b.add_instanced_mesh(
            "test_inst", v_tri, f_tri, "inst_mat",
            translations_bl=np.array([[0.0, 0.0, 0.0], [3.0, 1.0, 0.0]], dtype=np.float32),
            yaw_rad_z=np.array([0.0, 1.2], dtype=np.float32),
            scales_bl=np.array([[1.0, 1.0, 1.0], [1.5, 1.5, 2.0]], dtype=np.float32),
            custom_attrs={"INST_AO": ("f32", np.array([0.8, 0.95], dtype=np.float32))},
            paint_vcol=True,
        )
        b.add_camera("cam", (0.0, -5.0, 2.0), (1.0, 0.0, 0.5))
        doc = b.build_scene_dict("cam")
        sc = b.write_packed(doc, tmp / "vk_inst", "inst_test")
        chk = V.vork_check(sc, profile="std/final", shaders=True)
        assert chk["ok"], f"vork_check failed on add_instanced_mesh: {chk['stderr']}"
        print("  [PASS 9] Round-2 guards (dyadic_depth<=30, write_vrp1 RGB+origin, nested early-Z, VORK node.instances) verified")
    else:
        print("  [PASS 9] Round-2 guards (dyadic_depth<=30, write_vrp1 RGB+origin, nested early-Z; VORK check skipped) verified")


def test_10_gdextension_abi_bounds_and_coercion(tmp: Path) -> None:
    """Verify libvgm2_native.so rejects truncated .vgm_macro gracefully and coerces INT->FLOAT tau without UB."""
    import shutil
    import subprocess

    godot_bin = shutil.which("godot")
    so_path = STUDIO_ROOT / "tools" / "vgm" / "libvgm2_native.so"
    if not godot_bin or not so_path.is_file():
        print("  [SKIP 10] godot or libvgm2_native.so unavailable")
        return

    # Write a truncated 64-byte VGM2 archive (valid header claiming 10 clusters, truncated payload!)
    trunc_p = tmp / "truncated.vgm_macro"
    import struct
    trunc_p.write_bytes(b"VGM2" + struct.pack("<IIIdddd", 10, 2, 7, 0.0, 0.0, 0.0, 0.0078125) + b"\x00" * 16)
    valid_p = tmp / "esr_rgb_dag.vgm_macro"

    proj = tmp / "gd_abi_test"
    proj.mkdir()
    (proj / ".godot").mkdir()
    (proj / ".godot" / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")
    (proj / "project.godot").write_text('[application]\nconfig/name="abi_test"\nrun/main_scene="res://main.tscn"\n')
    (proj / "vgm2_native.gdextension").write_text(
        f'[configuration]\nentry_symbol = "vgm2_gdext_init"\ncompatibility_minimum = "4.7"\n\n'
        f'[libraries]\nlinux.x86_64 = "{so_path}"\n'
    )
    (proj / "main.tscn").write_text('[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://test.gd" id="1"]\n[node name="T" type="Node3D"]\nscript = ExtResource("1")\n')
    (proj / "test.gd").write_text(
        f'''extends Node3D
func _ready() -> void:
\tassert(ClassDB.class_exists("Vgm2NativeKernel"))
\tvar k: Object = ClassDB.instantiate("Vgm2NativeKernel")
\tvar bad_h: int = k.call("load_archive", "{trunc_p}", 1000.0, Vector3(-100,-100,-100), Vector3(100,100,100))
\tassert(bad_h == -1, "Truncated archive must fail closed with -1!")
\tvar ok_h: int = k.call("load_archive", "{valid_p}", 1000, Vector3(-100,-100,-100), Vector3(100,100,100))
\tassert(ok_h == 0, "Valid archive load with int max_dist failed!")
\tvar roots: PackedInt32Array = k.call("get_root_clusters")
\tfor i in range(0, roots.size(), 2):
\t\tk.call("mark_resident", roots[i], roots[i + 1], true)
\tvar planes := PackedFloat32Array()
\tplanes.resize(24)
\t# Pass INT tau=2 and INT proj_scale=800 to prove Variant INT->FLOAT coercion!
\tvar res: Dictionary = k.call("step_cut", 50, 50, 40, 800, 2, planes, 0, false)
\tassert(int(res["missing_hole_clusters"]) == 0, "Expected 0 holes!")
\tassert(int(res["drawn_tris"]) > 0, "Expected drawn_tris > 0 on Frame 0!")
\tvar dec: Array = k.call("decode_cluster", roots[0], roots[1])
\tvar arr: Array = dec[0]
\tassert(arr.size() == Mesh.ARRAY_MAX and int(dec[5]) < int(dec[4]), "Expected indexed dedup ARRAY_MAX!")
\t# Verify Godot 4 CW front-face winding: (v1-v0)x(v2-v0) . N < 0 in right-handed Y-up!
\tvar vs: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
\tvar ns: PackedVector3Array = arr[Mesh.ARRAY_NORMAL]
\tvar ix: PackedInt32Array = arr[Mesh.ARRAY_INDEX]
\tvar cw_ok: int = 0
\tvar cw_tot: int = 0
\tfor t in range(mini(ix.size() / 3, 200)):
\t\tvar i0: int = ix[t * 3 + 0]
\t\tvar i1: int = ix[t * 3 + 1]
\t\tvar i2: int = ix[t * 3 + 2]
\t\tvar g: Vector3 = (vs[i1] - vs[i0]).cross(vs[i2] - vs[i0])
\t\tif g.length_squared() < 1e-12:
\t\t\tcontinue
\t\tvar nm: Vector3 = (ns[i0] + ns[i1] + ns[i2]).normalized()
\t\tcw_tot += 1
\t\tif g.dot(nm) < 0.0:
\t\t\tcw_ok += 1
\tassert(cw_tot > 0 and float(cw_ok) / float(cw_tot) > 0.95, "decode_cluster must emit Godot CW front-face winding!")
\tassert(int(k.call("get_mask_synthetic_closure")) == 4, "MASK_SYNTHETIC_CLOSURE must be 0x04!")
\tvar cols: PackedColorArray = arr[Mesh.ARRAY_COLOR]
\tvar uvs: PackedVector2Array = arr[Mesh.ARRAY_TEX_UV]
\tvar c0: PackedFloat32Array = arr[Mesh.ARRAY_CUSTOM0]
\tassert(c0.size() == cols.size() * 2, "Expected RG_FLOAT CUSTOM0!")
\tfor vi in range(mini(cols.size(), 64)):
\t\tassert(abs(c0[vi * 2 + 0] - cols[vi].a) < 1e-4, "CUSTOM0.r must equal cavity (COLOR.a)!")
\t\tassert(abs(c0[vi * 2 + 1] - uvs[vi].x) < 1e-4, "CUSTOM0.g must equal laser_intensity (UV.x)!")
\tprint("GDEXT_ABI_TEST_OK")
\tget_tree().quit()
'''
    )
    cp = subprocess.run([godot_bin, "--headless", "--path", str(proj)], capture_output=True, text=True, timeout=15)
    assert cp.returncode == 0 and "GDEXT_ABI_TEST_OK" in cp.stdout, f"Godot ABI test failed:\n{cp.stdout}\n{cp.stderr}"
    print("  [PASS 10] libvgm2_native.so ABI hardening (truncated mmap=-1, INT->FLOAT coercion, 0-hole Frame 0, indexed ARRAY_MAX) verified")


def test_11_epistemic_organic_cleanup_contract(tmp: Path) -> None:
    """Verify epistemic organic shader generator, MASK_SYNTHETIC_CLOSURE, and tubular/foliage extractor."""
    assert VGM.MASK_SYNTHETIC_CLOSURE == 0x04
    sh = VGM.make_epistemic_organic_gdshader(max_boxes=8)
    for tok in (
        "u_audit_mode", "u_detail_strength", "u_voxel_res_m", "u_dyadic_origin",
        "u_deshadow_strength", "CUSTOM0.rg", "UV.y", "hex_highpass_2d",
        "exp2(", "child_union_min", "w_bedrock", "w_mortar_earth", "w_soot_varnish", "w_organic_moss",
    ):
        assert tok in sh, f"Missing token {tok} in make_epistemic_organic_gdshader()"

    # Synthetic scene: 1D timber viga cylinder (R=0.08m, L=2.2m) + 3D porous shrub + planar stone wall
    rng = np.random.default_rng(7)
    # 1. Viga cylinder along X at y=0, z=2.0
    n_v = 260
    ang = rng.uniform(0.0, 2.0 * np.pi, n_v)
    t_ax = rng.uniform(0.0, 2.2, n_v)
    r_v = 0.08 + rng.normal(0.0, 0.002, n_v)
    pts_viga = np.column_stack([t_ax, r_v * np.cos(ang), 2.0 + r_v * np.sin(ang)])
    rgb_viga = np.tile([0.45, 0.32, 0.20], (n_v, 1))

    # 2. 3D porous shrub cluster centered at (5.0, 4.0, 0.6)
    n_s = 120
    pts_shrub = np.column_stack([
        5.0 + rng.normal(0.0, 0.25, n_s),
        4.0 + rng.normal(0.0, 0.25, n_s),
        0.6 + rng.normal(0.0, 0.22, n_s),
    ])
    rgb_shrub = np.tile([0.22, 0.42, 0.18], (n_s, 1))

    # 3. Planar stone wall at x=-4.0 (should NOT be excluded!)
    gy, gz = np.meshgrid(np.linspace(-2.0, 2.0, 18), np.linspace(0.0, 2.5, 14))
    pts_wall = np.column_stack([np.full(gy.size, -4.0), gy.ravel(), gz.ravel()])
    rgb_wall = np.tile([0.55, 0.50, 0.42], (len(pts_wall), 1))

    pts = np.vstack([pts_viga, pts_shrub, pts_wall])
    rgb = np.vstack([rgb_viga, rgb_shrub, rgb_wall]).astype(np.float32)
    res = VGM.extract_tubular_and_foliage_organics(pts, rgb, voxel_res_m=0.10)
    assert len(res["tubular_cylinders"]) == 1, f"Expected 1 fitted viga, got {res['tubular_cylinders']}"
    cyl = res["tubular_cylinders"][0]
    assert abs(cyl["radius_m"] - 0.08) < 0.01, f"Bad fitted radius: {cyl}"
    assert cyl["radial_rmse_mm"] < 6.0, f"High radial RMSE: {cyl}"
    assert len(res["jolt_colliders"]) == 1 and res["jolt_colliders"][0]["shape"] == "CylinderShape3D"
    assert len(res["foliage_clusters"]) >= 1, f"Expected >=1 porous shrub cluster, got {res['stats']}"
    wall_excl = float(np.mean(res["tsdf_exclude_mask"][n_v + n_s :]))
    assert wall_excl < 0.05, f"Planar wall must not be falsely excluded (got {wall_excl*100:.1f}%)!"
    print(
        f"  [PASS 11] Epistemic organic shader + tubular/foliage extractor "
        f"(viga R={cyl['radius_m']:.3f}m, RMSE={cyl['radial_rmse_mm']:.2f}mm, shrubs={len(res['foliage_clusters'])}, wall_excl={wall_excl*100:.1f}%) verified"
    )


def test_12_reconciled_invariants_n1_n2_n5_b1_a4(tmp: Path) -> None:
    """Verify N1 (exact bottom-up prune sphere containment), N2 (VGM3 indexed 2x+ compression + VGM2 backward compat),
    N5 (FEM L2 RGB/intensity transfer), B1 (certified hausdorff1/hausdorff2), and A4 (runtime cover-exactly-once sweep)."""
    import shutil
    import subprocess

    # Multi-ridge curved terrain with smooth RGB & intensity gradients (49x49 -> 4,608 tris, multi-LOD)
    xs = np.linspace(0.0, 48.0, 49, dtype=np.float32)
    ys = np.linspace(0.0, 48.0, 49, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    zz = 2.5 * np.sin(XX * 0.22) * np.cos(YY * 0.18) + 0.06 * XX + 1.2 * np.exp(-((XX - 24.0) ** 2 + (YY - 24.0) ** 2) / 40.0)
    rgb = np.stack([
        np.clip(0.2 + 0.6 * (XX / 48.0), 0.0, 1.0),
        np.clip(0.8 - 0.5 * (YY / 48.0), 0.0, 1.0),
        np.clip(0.3 + 0.4 * ((zz - zz.min()) / max(float(zz.max() - zz.min()), 1e-4)), 0.0, 1.0),
    ], axis=-1).astype(np.float32)
    inten = np.clip(0.25 + 0.55 * (XX / 48.0), 0.0, 1.0).astype(np.float32)
    vmh1 = tmp / "ridge.vmh1"
    VGM.ingest_25d_heightfield_vmh1(xs, ys, zz, vmh1, rgb=rgb, inten=inten)

    r_h1_v3 = VGM.compile_vgm_dag(
        vmh1, tmp / "ridge_h1_v3",
        cluster_tris=192, group_size=4, dyadic_depth=8, max_lods=10,
        error_metric="hausdorff1", archive_format="vgm3", emit=("root",),
    )
    r_h2_v3 = VGM.compile_vgm_dag(
        vmh1, tmp / "ridge_h2_v3",
        cluster_tris=192, group_size=4, dyadic_depth=8, max_lods=10,
        error_metric="hausdorff2", archive_format="vgm3",
    )
    r_qem_v2 = VGM.compile_vgm_dag(
        vmh1, tmp / "ridge_qem_v2",
        cluster_tris=192, group_size=4, dyadic_depth=8, max_lods=10,
        error_metric="qem", archive_format="vgm2",
    )
    assert r_h1_v3.ok and r_h2_v3.ok and r_qem_v2.ok
    assert "overlap=0" in r_h1_v3.stdout, f"Unexpected overlap in forge audit:\n{r_h1_v3.stdout}"

    # N2: VGM3 indexed payload must be substantially smaller than VGM2 soup
    sz_v3 = r_h1_v3.vgm_macro_path.stat().st_size
    sz_v2 = r_qem_v2.vgm_macro_path.stat().st_size
    ratio_v2_v3 = sz_v2 / max(sz_v3, 1)
    assert ratio_v2_v3 >= 1.8, f"Expected VGM3 indexed >=1.8x smaller than VGM2 soup, got {ratio_v2_v3:.2f}x ({sz_v2} vs {sz_v3})"

    # B1: Two-sided certified Hausdorff2 >= one-sided Hausdorff1 at root
    m_h1 = VGM.read_vgm_macro_meta(r_h1_v3.vgm_macro_path)
    m_h2 = VGM.read_vgm_macro_meta(r_h2_v3.vgm_macro_path)
    m_v2 = VGM.read_vgm_macro_meta(r_qem_v2.vgm_macro_path)
    assert m_h1["format"] == "VGM3" and m_v2["format"] == "VGM2"
    root_err_h1 = max(c["own_error"] for c in m_h1["clusters"] if c["parent_error"] > 1e20)
    root_err_h2 = max(c["own_error"] for c in m_h2["clusters"] if c["parent_error"] > 1e20)
    assert root_err_h1 > 0.0 and root_err_h2 >= root_err_h1 - 1e-5, f"Hausdorff bound order violated: h1={root_err_h1}, h2={root_err_h2}"

    # N5: Root FEM L2 RGB & intensity remain faithful to input linear ramps
    root_m = VGM.read_vmh2(r_h1_v3.root_vmh2)
    rx = root_m["pos"][:, 0]
    exp_r = np.clip(0.2 + 0.6 * (rx / 48.0), 0.0, 1.0)
    exp_i = np.clip(0.25 + 0.55 * (rx / 48.0), 0.0, 1.0)
    rgb_mae = float(np.mean(np.abs(root_m["rgb"][:, 0] - exp_r)))
    int_mae = float(np.mean(np.abs(root_m["inten"] - exp_i)))
    assert rgb_mae < 0.03 and int_mae < 0.03, f"N5 FEM L2 RGB/inten drift too high: rgb_mae={rgb_mae:.4f}, int_mae={int_mae:.4f}"

    godot_bin = shutil.which("godot")
    so_path = STUDIO_ROOT / "tools" / "vgm" / "libvgm2_native.so"
    if not godot_bin or not so_path.is_file():
        print(f"  [PASS 12] N2 ({ratio_v2_v3:.2f}x smaller), N5 (rgb_mae={rgb_mae:.4f}), B1 (h1={root_err_h1:.4f}m, h2={root_err_h2:.4f}m) verified (Godot skipped)")
        return

    # Build child->group map for exact cover-exactly-once verification of VGM3 archive inside Godot!
    import json
    dag_json = tmp / "ridge_h1_dag.json"
    dag_json.write_text(json.dumps({
        "n_clusters": m_h1["n_clusters"],
        "clusters": [
            {"lod": c["lod"], "gid": c["group_id"], "cgid": c["child_group_id"]}
            for c in m_h1["clusters"]
        ],
    }))

    proj = tmp / "gd_reconciled_test"
    proj.mkdir()
    (proj / ".godot").mkdir()
    (proj / ".godot" / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")
    (proj / "project.godot").write_text('[application]\nconfig/name="reconciled_test"\nrun/main_scene="res://main.tscn"\n')
    (proj / "vgm2_native.gdextension").write_text(
        f'[configuration]\nentry_symbol = "vgm2_gdext_init"\ncompatibility_minimum = "4.7"\n\n'
        f'[libraries]\nlinux.x86_64 = "{so_path}"\n'
    )
    (proj / "main.tscn").write_text('[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://test.gd" id="1"]\n[node name="T" type="Node3D"]\nscript = ExtResource("1")\n')
    (proj / "test.gd").write_text(
        f'''extends Node3D
func _ready() -> void:
\tvar k: Object = ClassDB.instantiate("Vgm2NativeKernel")
\tvar h3: int = k.call("load_archive", "{r_h1_v3.vgm_macro_path}", 1000.0, Vector3(-100,-100,-100), Vector3(100,100,100))
\tvar h2: int = k.call("load_archive", "{r_qem_v2.vgm_macro_path}", 1000.0, Vector3(-100,-100,-100), Vector3(100,100,100))
\tassert(h3 == 0 and h2 == 1, "Failed loading VGM3 + legacy VGM2!")
\tassert(String(k.call("get_archive_format", h3)) == "VGM3")
\tassert(String(k.call("get_archive_format", h2)) == "VGM2")

\t# N1: Exact bottom-up prune-sphere containment MUST have 0 self and 0 child violations!
\tvar pv: Dictionary = k.call("verify_prune_containment")
\tassert(int(pv["checked"]) > 0 and int(pv["self_violations"]) == 0 and int(pv["child_violations"]) == 0, "Prune containment failed: " + str(pv))

\t# Verify VGM3 zero-hash indexed decode produces valid CW ArrayMesh with deduplicated verts
\tvar roots: PackedInt32Array = k.call("get_root_clusters")
\tfor i in range(0, roots.size(), 2):
\t\tk.call("mark_resident", roots[i], roots[i + 1], true)
\tvar d3: Array = k.call("decode_cluster", h3, 0)
\tvar d2: Array = k.call("decode_cluster", h2, 0)
\tassert(int(d3[5]) < int(d3[4]) and int(d3[1]) < int(d2[1]), "VGM3 must be pre-indexed and smaller payload than VGM2!")

\t# Load DAG JSON for exact cover-exactly-once audit on archive 0 (VGM3)
\tvar jtxt: String = FileAccess.get_file_as_string("{dag_json}")
\tvar dag: Dictionary = JSON.parse_string(jtxt)
\tvar cls: Array = dag["clusters"]
\tvar n_cl: int = int(dag["n_clusters"])
\tvar grp_members: Dictionary = {{}}
\tvar cgid_parents: Dictionary = {{}}
\tvar lod0_ids: Array = []
\tfor ci in range(n_cl):
\t\tvar c: Dictionary = cls[ci]
\t\tvar gid: int = int(c["gid"])
\t\tvar cgid: int = int(c["cgid"])
\t\tif not grp_members.has(gid):
\t\t\tgrp_members[gid] = []
\t\tgrp_members[gid].append(ci)
\t\tif cgid != 4294967295 and cgid >= 0:
\t\t\tif not cgid_parents.has(cgid):
\t\t\t\tcgid_parents[cgid] = []
\t\t\tcgid_parents[cgid].append(ci)
\t\tif int(c["lod"]) == 0:
\t\t\tlod0_ids.append(ci)

\t# Sweep cameras x taus under BOTH partial residency (streaming) and full residency!
\tvar planes := PackedFloat32Array()
\tplanes.resize(24)
\tvar cams: Array = [
\t\tVector3(24.0, 24.0, 8.0),
\t\tVector3(4.0, 4.0, 3.0),
\t\tVector3(44.0, 24.0, 15.0),
\t\tVector3(-15.0, 24.0, 25.0),
\t\tVector3(24.0, 24.0, 90.0),
\t]
\tvar taus: Array = [0.5, 1.0, 2.0, 4.0, 8.0]
\tvar checks: int = 0
\tfor phase in range(2):
\t\tif phase == 1:
\t\t\tfor ci in range(n_cl):
\t\t\t\tk.call("mark_resident", h3, ci, true)
\t\tfor cam in cams:
\t\t\tfor tau in taus:
\t\t\t\tvar res: Dictionary = k.call("step_cut", cam.x, cam.y, cam.z, 900.0, tau, planes, 0, true)
\t\t\t\tif int(res["missing_hole_clusters"]) != 0:
\t\t\t\t\tpush_error("Unexpected hole during cut sweep!")
\t\t\t\t\tget_tree().quit(1)
\t\t\t\t\treturn
\t\t\t\tvar act: PackedInt32Array = k.call("get_active_clusters")
\t\t\t\tvar act_set: Dictionary = {{}}
\t\t\t\tfor i in range(0, act.size(), 2):
\t\t\t\t\tif act[i] == h3:
\t\t\t\t\t\tact_set[act[i + 1]] = true
\t\t\t\t# Exact Cluster-DAG Cut Theorem (necessary & sufficient for 0 holes AND 0 overlaps):
\t\t\t\t# (a) Every cluster u in act_set has NO descendant in act_set (antichain)
\t\t\t\t# (b) Every LOD0 cluster is reachable from act_set (0 holes)
\t\t\t\t# (c) For every cluster v reachable ABOVE or IN act_set (non-root), EVERY parent p of v.gid
\t\t\t\t#     has refined (neither p nor any ancestor of p is in act_set -> 0 cross-group overlap!)
\t\t\t\tvar covered_l0: Dictionary = {{}}
\t\t\t\tvar seen_down_g: Dictionary = {{}}
\t\t\t\tvar below_act: Dictionary = {{}}
\t\t\t\tfor u_var in act_set.keys():
\t\t\t\t\tvar u: int = int(u_var)
\t\t\t\t\tvar u_cgid: int = int(cls[u]["cgid"])
\t\t\t\t\tif u_cgid == 4294967295 or u_cgid < 0:
\t\t\t\t\t\tcovered_l0[u] = true
\t\t\t\t\t\tcontinue
\t\t\t\t\tvar stack: Array = [u_cgid]
\t\t\t\t\twhile not stack.is_empty():
\t\t\t\t\t\tvar g: int = stack.pop_back()
\t\t\t\t\t\tif seen_down_g.has(g):
\t\t\t\t\t\t\tcontinue
\t\t\t\t\t\tseen_down_g[g] = true
\t\t\t\t\t\tfor ch in grp_members[g]:
\t\t\t\t\t\t\tif act_set.has(ch):
\t\t\t\t\t\t\t\tpush_error("Overlap (a): active cluster " + str(ch) + " is descendant of active " + str(u))
\t\t\t\t\t\t\t\tget_tree().quit(1)
\t\t\t\t\t\t\t\treturn
\t\t\t\t\t\t\tbelow_act[ch] = true
\t\t\t\t\t\t\tvar ch_cgid: int = int(cls[ch]["cgid"])
\t\t\t\t\t\t\tif ch_cgid == 4294967295 or ch_cgid < 0:
\t\t\t\t\t\t\t\tcovered_l0[ch] = true
\t\t\t\t\t\t\telse:
\t\t\t\t\t\t\t\tstack.append(ch_cgid)
\t\t\t\t# Check (b): every LOD0 covered (0 holes)
\t\t\t\tfor l0 in lod0_ids:
\t\t\t\t\tif not covered_l0.has(l0):
\t\t\t\t\t\tpush_error("Hole (b): LOD0 cluster " + str(l0) + " uncovered at phase=" + str(phase) + " tau=" + str(tau))
\t\t\t\t\t\tget_tree().quit(1)
\t\t\t\t\t\treturn
\t\t\t\t# Check (c): for every active cluster u, walk UP all parent groups of u.gid; NO ancestor may be in act_set or below_act!
\t\t\t\tvar seen_up_c: Dictionary = {{}}
\t\t\t\tvar up_stack: Array = []
\t\t\t\tfor u_var in act_set.keys():
\t\t\t\t\tvar u: int = int(u_var)
\t\t\t\t\tvar ugid: int = int(cls[u]["gid"])
\t\t\t\t\tif cgid_parents.has(ugid):
\t\t\t\t\t\tfor p in cgid_parents[ugid]:
\t\t\t\t\t\t\tup_stack.append(p)
\t\t\t\twhile not up_stack.is_empty():
\t\t\t\t\tvar p: int = up_stack.pop_back()
\t\t\t\t\tif seen_up_c.has(p):
\t\t\t\t\t\tcontinue
\t\t\t\t\tseen_up_c[p] = true
\t\t\t\t\tif act_set.has(p) or below_act.has(p):
\t\t\t\t\t\tpush_error("Overlap (c): unrefined ancestor " + str(p) + " conflicts with active child cut at phase=" + str(phase) + " tau=" + str(tau))
\t\t\t\t\t\tget_tree().quit(1)
\t\t\t\t\t\treturn
\t\t\t\t\tvar pgid: int = int(cls[p]["gid"])
\t\t\t\t\tif cgid_parents.has(pgid):
\t\t\t\t\t\tfor gp in cgid_parents[pgid]:
\t\t\t\t\t\t\tup_stack.append(gp)
\t\t\t\tchecks += 1
\t\t\t\t# Stream a few requested clusters in phase 0 to test mixed partial residency!
\t\t\t\tif phase == 0:
\t\t\t\t\tvar sq: PackedInt32Array = res["stream_queue"]
\t\t\t\t\tfor j in range(0, mini(sq.size(), 8), 2):
\t\t\t\t\t\tk.call("mark_resident", sq[j], sq[j + 1], true)
\tprint("RECONCILED_GDEXT_OK checks=", checks, " checked_spheres=", pv["checked"])
\tget_tree().quit(0)
'''
    )
    cp = subprocess.run([godot_bin, "--headless", "--quit-after", "30", "--path", str(proj)], capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0 and "RECONCILED_GDEXT_OK" in cp.stdout, f"Reconciled Godot sweep failed:\n{cp.stdout}\n{cp.stderr}"
    print(
        f"  [PASS 12] Reconciled invariants: N1 (0 prune violations), N2 (VGM3 {ratio_v2_v3:.2f}x smaller + VGM2 compat), "
        f"N5 (rgb_mae={rgb_mae:.4f}, int_mae={int_mae:.4f}), B1 (h1={root_err_h1:.4f}m, h2={root_err_h2:.4f}m), "
        f"A4 (50 camera*tau cuts cover-exactly-once)"
    )


def test_13_round3_eviction_multiarchive_and_vrp_skips(tmp: Path) -> None:
    """Round-3 regression gate:
      1) ray_tsdf scan-origin skip, Pass-1 RGB+I skip, Pass-2 0-hit skip, NaN guard & CSR polish parity.
      2) Godot GDExtension: multi-archive desired_cut_tris == drawn_tris (no 2x..5x over-count),
         LRU eviction pins traversed ancestor groups (0 LOD-collapse thrash), and corrupt VGM3 nv=0 rejected.
    """
    import shutil
    import struct
    import subprocess

    # 1) ray_tsdf VRP1 skip + NaN + CSR polish parity test
    xs = np.linspace(-2.0, 2.0, 45, dtype=np.float32)
    ys = np.linspace(-2.0, 2.0, 45, dtype=np.float32)
    XX, YY = np.meshgrid(xs, ys)
    p0 = np.column_stack([XX.ravel(), YY.ravel(), np.zeros(XX.size, dtype=np.float32)])
    c0 = np.full((len(p0), 3), [180, 140, 100], dtype=np.uint8)
    i0 = np.full(len(p0), 0.75, dtype=np.float32)

    # Scan 1: far outside max_range (should be seek-skipped completely!)
    p_far = p0 + np.array([200.0, 0.0, 0.0], dtype=np.float32)
    # Scan 2: in-range origin, but all points are outside bbox or NaN (0 hits -> Pass 2 seek-skipped!)
    p_miss = np.vstack([
        p0[:200] + np.array([10.0, 0.0, 0.0], dtype=np.float32),
        np.full((32, 3), np.nan, dtype=np.float32),
    ])
    c_miss = np.full((len(p_miss), 3), 255, dtype=np.uint8)
    i_miss = np.ones(len(p_miss), dtype=np.float32)

    vrp_clean = VGM.write_vrp1(tmp / "r3_clean.vrp1", [((0.0, 0.0, 3.0), p0, c0, i0)])
    vrp_mixed = VGM.write_vrp1(tmp / "r3_mixed.vrp1", [
        ((0.0, 0.0, 3.0), p0, c0, i0),
        ((200.0, 0.0, 3.0), p_far, c0, i0),
        ((0.0, 0.0, 3.0), p_miss, c_miss, i_miss),
    ])
    bbox = (-2.4, 2.4, -2.4, 2.4, -1.0, 1.0)
    r_c = VGM.ingest_posed_ray_tsdf([vrp_clean], tmp / "r3_clean.vmh1", bbox=bbox, res_m=0.15, max_range_m=12.0, polish_iters=2)
    r_m = VGM.ingest_posed_ray_tsdf([vrp_mixed], tmp / "r3_mixed.vmh1", bbox=bbox, res_m=0.15, max_range_m=12.0, polish_iters=2)
    # Compare vertex & triangle counts from VMH1 headers (exact parity!)
    with open(r_c["path"], "rb") as fc, open(r_m["path"], "rb") as fm:
        hc = struct.unpack("<4sIIf", fc.read(16))
        hm = struct.unpack("<4sIIf", fm.read(16))
    assert hc[1] > 100 and hc[1] == hm[1] and hc[2] == hm[2], f"ray_tsdf skip/NaN mismatch: {hc} vs {hm}"

    # 2) Godot GDExtension multi-archive desired_cut_tris + LRU ancestor-pin + corrupt VGM3 nv=0
    so_path = VGM.VGM_TOOLS_DIR / "libvgm2_native.so"
    godot_bin = shutil.which("godot4") or shutil.which("godot")
    if not (so_path.is_file() and godot_bin):
        print(f"  [PASS 13] ray_tsdf seek-skip/NaN/CSR-polish parity ({hc[1]} verts, {hc[2]} tris); Godot skipped")
        return

    # Build two small multi-LOD VGM3 archives (56x56 DEM -> ~6k tris, ~3-4 LODs)
    xs2 = np.linspace(0.0, 48.0, 49, dtype=np.float32)
    ys2 = np.linspace(0.0, 48.0, 49, dtype=np.float32)
    X2, Y2 = np.meshgrid(xs2, ys2)
    Z2 = (2.5 * np.sin(X2 * 0.14) * np.cos(Y2 * 0.14) + 0.05 * X2).astype(np.float32)
    VGM.ingest_25d_heightfield_vmh1(xs2, ys2, Z2, tmp / "r3_dem.vmh1")
    d0 = VGM.compile_vgm_dag(tmp / "r3_dem.vmh1", tmp / "r3_a0", cluster_tris=256, group_size=4, dyadic_depth=7, max_lods=5)
    d1 = VGM.compile_vgm_dag(tmp / "r3_dem.vmh1", tmp / "r3_a1", cluster_tris=256, group_size=4, dyadic_depth=7, max_lods=5)
    assert d0.ok and d1.ok

    # Craft corrupt VGM3 with nv_cl == 0 while nt_cl > 0
    corrupt_v3 = tmp / "r3_corrupt_nv0.vgm_macro"
    raw = bytearray(d0.vgm_macro_path.read_bytes())
    # Cluster 0 header is at offset 48..131; VGM3 nv_cl is the u32 at offset 131..135
    raw[131:135] = struct.pack("<I", 0)
    corrupt_v3.write_bytes(bytes(raw))

    m0 = VGM.read_vgm_macro_meta(d0.vgm_macro_path)
    n_cl = m0["n_clusters"]

    proj = tmp / "gd_r3"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / ".godot").mkdir()
    (proj / ".godot" / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")
    (proj / "project.godot").write_text('[application]\nconfig/name="r3_test"\nrun/main_scene="res://main.tscn"\n')
    (proj / "vgm2_native.gdextension").write_text(
        f'[configuration]\nentry_symbol = "vgm2_gdext_init"\ncompatibility_minimum = "4.7"\n\n'
        f'[libraries]\nlinux.x86_64 = "{so_path}"\n'
    )
    (proj / "main.tscn").write_text('[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://main.gd" id="1"]\n[node name="Main" type="Node"]\nscript = ExtResource("1")\n')
    (proj / "main.gd").write_text(
        f'''extends Node
func _ready() -> void:
\tvar k: Object = ClassDB.instantiate("Vgm2NativeKernel")
\t# (a) Corrupt VGM3 (nt > 0, nv == 0) must be rejected cleanly with -1
\tvar h_bad: int = k.call("load_archive", "{corrupt_v3}", 500.0, Vector3(-10,-10,-10), Vector3(60,60,60))
\tif h_bad != -1:
\t\tpush_error("Expected -1 for corrupt VGM3 nv==0, got " + str(h_bad))
\t\tget_tree().quit(1)
\t\treturn
\t# (b) Multi-archive desired_cut_tris == drawn_tris when all resident (catches cumulative over-count bug!)
\tvar h0: int = k.call("load_archive", "{d0.vgm_macro_path}", 500.0, Vector3(-10,-10,-10), Vector3(60,60,60))
\tvar h1: int = k.call("load_archive", "{d1.vgm_macro_path}", 500.0, Vector3(-10,-10,-10), Vector3(60,60,60))
\tfor ci in range({n_cl}):
\t\tk.call("mark_resident", h0, ci, true)
\t\tk.call("mark_resident", h1, ci, true)
\tvar planes := PackedFloat32Array()
\tplanes.resize(24)
\tvar r_full: Dictionary = k.call("step_cut", 24.0, 24.0, 6.0, 900.0, 1.0, planes, 0, true)
\tvar drw: int = int(r_full["drawn_tris"])
\tvar des: int = int(r_full["desired_cut_tris"])
\tif drw <= 0 or drw != des:
\t\tpush_error("Multi-archive desired_cut_tris mismatch: drawn=" + str(drw) + " desired=" + str(des))
\t\tget_tree().quit(1)
\t\treturn
\t# (c) Aggressive LRU eviction with one-sided frustum plane (x <= 24) must evict off-frustum clusters
\t#     WITHOUT evicting traversed active ancestor groups or collapsing on-frustum LOD!
\tvar fplanes := PackedFloat32Array()
\tfplanes.resize(24)
\t# Plane 0: outward normal (+1, 0, 0), d = 16.0 -> culls clusters with x - 16 > r (right half of DEM)
\tfplanes[0] = 1.0; fplanes[1] = 0.0; fplanes[2] = 0.0; fplanes[3] = 16.0
\tvar r_pre: Dictionary = k.call("step_cut", 6.0, 24.0, 4.0, 1200.0, 0.5, fplanes, 0, true)
\tvar drw_pre: int = int(r_pre["drawn_tris"])
\t# Advance frame tick via idle step so non-pinned clusters age strictly behind frame_tick
\tk.call("step_cut", 6.0, 24.0, 4.0, 1200.0, 0.5, fplanes, 0, false)
\tvar ev: PackedInt32Array = k.call("evict_lru", 4)
\tif ev.size() == 0:
\t\tpush_error("Expected evict_lru to evict off-frustum unpinned clusters, got 0!")
\t\tget_tree().quit(1)
\t\treturn
\t# Re-run cut at the SAME camera: active LOD must NOT collapse or re-queue any clusters!
\tvar r_post: Dictionary = k.call("step_cut", 6.0, 24.0, 4.0, 1200.0, 0.5, fplanes, 0, true)
\tvar drw_post: int = int(r_post["drawn_tris"])
\tvar sq_post: PackedInt32Array = r_post["stream_queue"]
\tif int(r_post["missing_hole_clusters"]) != 0 or drw_post != drw_pre or sq_post.size() != 0:
\t\tpush_error("LRU ancestor-eviction thrash! pre=" + str(drw_pre) + " post=" + str(drw_post) + " sq=" + str(sq_post.size()))
\t\tget_tree().quit(1)
\t\treturn
\tprint("R3_GDEXT_OK drw=", drw, " des=", des, " evicted=", ev.size() / 2, " pre_post=", drw_pre)
\tget_tree().quit(0)
'''
    )
    cp = subprocess.run([godot_bin, "--headless", "--quit-after", "30", "--path", str(proj)], capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0 and "R3_GDEXT_OK" in cp.stdout, f"Round-3 Godot regression test failed:\n{cp.stdout}\n{cp.stderr}"
    print(f"  [PASS 13] Round-3 gates: ray_tsdf skip/NaN/CSR-polish ({hc[1]} verts), multi-archive desired==drawn, LRU ancestor-pinning (0 thrash), corrupt VGM3 nv=0 rejected")


def test_14_round4_math_and_runtime_invariants(tmp: Path) -> None:
    """Round-4 regression gate:
      1) One-sided 140-deg TLS cylinder fit recovers R within 3% and axis center within 5 mm (Kasa + GN).
      2) upsample_heightfield_exact_anchor is reflection-symmetric on ascending vs descending cliffs.
      3) export_indexed_glb vertex dedup preserves distinct COLOR_0.a values.
      4) ray_tsdf rejects flag/invalid argv[1] gracefully (exit 1, no SIGABRT).
      5) Godot Vgm2NativeKernel: exclude_mask=0xFF has zero sentinel collision, and streaming 1 cluster/frame
         under continuous evict_lru(1) converges cleanly to sq==0 (zero partial-group LRU live-lock).
    """
    import shutil
    import subprocess

    # 1) One-sided 140-deg TLS viga cylinder fit
    rng = np.random.default_rng(42)
    r_true = 0.11
    n_pts = 900
    t_ax = rng.uniform(-1.0, 1.0, n_pts)
    ang = rng.uniform(-np.radians(70.0), np.radians(70.0), n_pts)  # 140-deg single-sided scan
    noise = rng.normal(0.0, 0.0015, (n_pts, 3))
    pts_cyl = np.column_stack([
        r_true * np.cos(ang),
        r_true * np.sin(ang),
        t_ax,
    ]) + noise
    org = VGM.extract_tubular_and_foliage_organics(pts_cyl, None, voxel_res_m=0.08, max_tube_radius_vox=2.5)
    assert len(org["tubular_cylinders"]) == 1, f"Expected 1 tube, got {len(org['tubular_cylinders'])}"
    tc = org["tubular_cylinders"][0]
    r_err_pct = abs(tc["radius_m"] - r_true) / r_true * 100.0
    xy_shift_mm = float(np.hypot(tc["center"][0], tc["center"][1]) * 1000.0)
    assert r_err_pct < 3.0 and xy_shift_mm < 5.0, f"Partial-arc tube fit drift: r_err={r_err_pct:.2f}%, xy_shift={xy_shift_mm:.2f}mm"

    # 2) Symmetric ascending vs descending cliff upsampling
    g_asc = np.zeros((9, 9), dtype=np.float32)
    g_asc[:, 4:] = 10.0
    g_asc[4:, :] += 4.0
    up_asc = VGM.upsample_heightfield_exact_anchor(g_asc, factor=4, method="anisotropic_esr")
    up_desc = VGM.upsample_heightfield_exact_anchor(g_asc[::-1, ::-1], factor=4, method="anisotropic_esr")
    sym_err = float(np.max(np.abs(up_asc - up_desc[::-1, ::-1])))
    assert sym_err < 1e-5, f"anisotropic_esr reflection asymmetry: {sym_err}"

    # 3) export_indexed_glb COLOR_0.a dedup preservation
    tri_pos = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [0, 0, 0], [1, 0, 0], [0, 1, 0],
        [2, 0, 0], [3, 0, 0], [2, 1, 0],
    ], dtype=np.float32)
    tri_nrm = np.tile(np.array([0, 0, 1], dtype=np.float32), (9, 1))
    tri_col = np.array([
        [200, 150, 100, 255], [200, 150, 100, 255], [200, 150, 100, 255],
        [200, 150, 100, 0],   [200, 150, 100, 0],   [200, 150, 100, 0],
        [200, 150, 100, 128], [200, 150, 100, 128], [200, 150, 100, 128],
    ], dtype=np.uint8)
    glb_res = VGM.export_indexed_glb(tmp / "r4_alpha.glb", [{
        "name": "alpha_test",
        "pos_zup": tri_pos,
        "norm_zup": tri_nrm,
        "color_rgba_u8": tri_col,
        "dedup": True,
    }])
    assert glb_res["parts"]["alpha_test"]["verts_out"] == 9, f"COLOR_0.a vertices collapsed: {glb_res}"

    # 4) ray_tsdf graceful CLI validation (exit 1, never SIGABRT)
    cp_cli = subprocess.run([str(VGM.VGM_TOOLS_DIR / "ray_tsdf"), "--out", str(tmp / "nope.vmh1")], capture_output=True, text=True)
    assert cp_cli.returncode == 1, f"Expected clean exit 1 from ray_tsdf --out, got {cp_cli.returncode}"

    # 5) Godot GDExtension exclude_mask=0xFF + partial-group LRU eviction convergence
    so_path = VGM.VGM_TOOLS_DIR / "libvgm2_native.so"
    godot_bin = shutil.which("godot4") or shutil.which("godot")
    if not (so_path.is_file() and godot_bin):
        print(f"  [PASS 14] Round-4 Python/CLI gates (r_err={r_err_pct:.2f}%, sym={sym_err:.1e}); Godot skipped")
        return

    xs2 = np.linspace(0.0, 48.0, 49, dtype=np.float32)
    ys2 = np.linspace(0.0, 48.0, 49, dtype=np.float32)
    X2, Y2 = np.meshgrid(xs2, ys2)
    Z2 = (2.5 * np.sin(X2 * 0.14) * np.cos(Y2 * 0.14) + 0.05 * X2).astype(np.float32)
    VGM.ingest_25d_heightfield_vmh1(xs2, ys2, Z2, tmp / "r4_dem.vmh1")
    d0 = VGM.compile_vgm_dag(tmp / "r4_dem.vmh1", tmp / "r4_a0", cluster_tris=256, group_size=4, dyadic_depth=7, max_lods=5)
    assert d0.ok
    m0 = VGM.read_vgm_macro_meta(d0.vgm_macro_path)
    n_cl = m0["n_clusters"]

    proj = tmp / "gd_r4"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / ".godot").mkdir()
    (proj / ".godot" / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")
    (proj / "project.godot").write_text('[application]\nconfig/name="r4_test"\nrun/main_scene="res://main.tscn"\n')
    (proj / "vgm2_native.gdextension").write_text(
        f'[configuration]\nentry_symbol = "vgm2_gdext_init"\ncompatibility_minimum = "4.7"\n\n'
        f'[libraries]\nlinux.x86_64 = "{so_path}"\n'
    )
    (proj / "main.tscn").write_text('[gd_scene load_steps=2 format=3]\n[ext_resource type="Script" path="res://main.gd" id="1"]\n[node name="Main" type="Node"]\nscript = ExtResource("1")\n')
    (proj / "main.gd").write_text(
        f'''extends Node
func _ready() -> void:
\tvar k: Object = ClassDB.instantiate("Vgm2NativeKernel")
\tvar h0: int = k.call("load_archive", "{d0.vgm_macro_path}", 500.0, Vector3(-10,-10,-10), Vector3(60,60,60))
\tvar roots: PackedInt32Array = k.call("get_root_clusters", h0)
\tfor r in roots:
\t\tk.call("mark_resident", h0, r, true)
\tvar planes := PackedFloat32Array()
\tplanes.resize(24)
\t# (a) exclude_mask=0xFF must NOT collide with group_ready_mask sentinel (0xFFFF):
\t#     marking all resident then calling step_cut with exclude_mask=255 must refine cleanly (0 holes, drw==des)
\tvar h_ff: int = k.call("load_archive", "{d0.vgm_macro_path}", 500.0, Vector3(-10,-10,-10), Vector3(60,60,60))
\tfor ci in range({n_cl}):
\t\tk.call("mark_resident", h_ff, ci, true)
\tvar r_ff: Dictionary = k.call("step_cut", 24.0, 24.0, 6.0, 900.0, 1.0, planes, 255, true)
\tif int(r_ff["missing_hole_clusters"]) != 0 or int(r_ff["drawn_tris"]) <= 0:
\t\tpush_error("exclude_mask=0xFF failed! res=" + str(r_ff))
\t\tget_tree().quit(1)
\t\treturn
\t# (b) Partial-group LRU eviction live-lock stress on fresh kernel with only roots pre-loaded:
\t#     stream only 1 cluster/frame (< group_size=4) while aggressively calling evict_lru(1) every frame
\t#     -> already-resident siblings of in-flight child groups must stay pinned and converge to sq==0!
\tvar k2: Object = ClassDB.instantiate("Vgm2NativeKernel")
\tvar h1: int = k2.call("load_archive", "{d0.vgm_macro_path}", 500.0, Vector3(-10,-10,-10), Vector3(60,60,60))
\tvar roots1: PackedInt32Array = k2.call("get_root_clusters", h1)
\tfor r in roots1:
\t\tk2.call("mark_resident", h1, r, true)
\tvar converged_frame: int = -1
\tvar total_evicted: int = 0
\tfor f in range({n_cl * 3 + 20}):
\t\tvar res: Dictionary = k2.call("step_cut", 24.0, 24.0, 6.0, 900.0, 1.0, planes, 0, true)
\t\tif int(res["missing_hole_clusters"]) != 0:
\t\t\tpush_error("Hole during partial-group LRU stress at frame " + str(f))
\t\t\tget_tree().quit(1)
\t\t\treturn
\t\tvar sq: PackedInt32Array = res["stream_queue"]
\t\tif sq.size() == 0:
\t\t\tconverged_frame = f
\t\t\tbreak
\t\tk2.call("mark_resident", sq[0], sq[1], true)
\t\tvar ev: PackedInt32Array = k2.call("evict_lru", 1)
\t\ttotal_evicted += ev.size() / 2
\tif converged_frame < 0:
\t\tpush_error("Partial-group LRU live-lock: failed to converge to sq==0!")
\t\tget_tree().quit(1)
\t\treturn
\tprint("R4_GDEXT_OK converged_frame=", converged_frame, " total_evicted=", total_evicted, " ff_drw=", r_ff["drawn_tris"])
\tget_tree().quit(0)
'''
    )
    cp = subprocess.run([godot_bin, "--headless", "--quit-after", "30", "--path", str(proj)], capture_output=True, text=True, timeout=20)
    assert cp.returncode == 0 and "R4_GDEXT_OK" in cp.stdout, f"Round-4 Godot regression test failed:\n{cp.stdout}\n{cp.stderr}"
    print(f"  [PASS 14] Round-4 gates: 140-deg tube fit (r_err={r_err_pct:.2f}%, xy={xy_shift_mm:.2f}mm), ESR sym ({sym_err:.1e}), GLB alpha dedup, CLI exit=1, GDExt 0xFF & LRU convergence")


def main() -> None:
    VGM.ensure_vgm_binaries(force_rebuild=False)
    with tempfile.TemporaryDirectory(prefix="vgm_test_") as td:
        tmp = Path(td)
        test_1_broken_p1_crisp_arris_and_zero_tears(tmp)
        test_2_heightfield_25d_mask_and_phys_bubble(tmp)
        test_3_thin_wall_preflight_detector()
        test_4_sunken_clip_shader()
        test_5_north_up_dem_winding_and_u16_glb(tmp)
        test_6_dyadic_int16_overflow_guard(tmp)
        test_7_thin_wall_float64_normals()
        test_8_heightfield_exact_anchor_esr_and_rgb(tmp)
        test_9_round2_hardening_guards(tmp)
        test_10_gdextension_abi_bounds_and_coercion(tmp)
        test_11_epistemic_organic_cleanup_contract(tmp)
        test_12_reconciled_invariants_n1_n2_n5_b1_a4(tmp)
        test_13_round3_eviction_multiarchive_and_vrp_skips(tmp)
        test_14_round4_math_and_runtime_invariants(tmp)
    print("\n[ALL VGM ENGINE TESTS PASSED]")


if __name__ == "__main__":
    main()
