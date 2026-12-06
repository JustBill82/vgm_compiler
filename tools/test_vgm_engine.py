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
    assert meta["format"] == "VGM2" and meta["corner_bytes"] == 14
    print(f"  [PASS 8] Exact-anchor ESR/PCHIP (0.000m anchor, 0.00m Gibbs vs bicubic {gibbs_bi:.2f}m) + NaN-safe RGB VGM2 + zero debug VMH2 default verified")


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
    print("\n[ALL VGM ENGINE TESTS PASSED]")


if __name__ == "__main__":
    main()
