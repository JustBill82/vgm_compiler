#!/usr/bin/env python3
"""Pure-Python + CPU `vork check` / `vork ask` verification suite for `studio/vork_engine.py`."""
from __future__ import annotations

import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vgm_core import vork_engine as V


def test_subject_agnostic_guard() -> None:
    src = (ROOT / "vgm_core" / "vork_engine.py").read_text(encoding="utf-8").lower()
    forbidden = [
        "magistrate", "warnicken", "prussian", "pecheneg", "texan", "monk",
        "satyr", "vee-book", "forest_friends", "discord_cast", "elf_dance",
    ]
    hits = [w for w in forbidden if re.search(rf"\b{re.escape(w)}\b", src)]
    assert not hits, f"Subject-specific references leaked into vgm_core/vork_engine.py: {hits}"
    print("[PASS] subject-agnostic guard (0 project/cast references)")


def test_coordinate_and_rotation_parity() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        p = rng.uniform(-5.0, 5.0, size=3)
        back = V.v2bl(V.bl2v(p))
        assert np.allclose(back, p, atol=1e-12), f"bl2v/v2bl mismatch: {p} vs {back}"

        euler = tuple(float(x) for x in rng.uniform(-math.pi, math.pi, size=3))
        R_bl = V.euler_xyz_matrix(*euler)
        q_v = V.bl_euler_to_vork_quat(euler)
        R_bl_back = V.vork_quat_to_bl_mat3(q_v)
        assert np.allclose(R_bl_back, R_bl, atol=1e-11), "Quaternion round-trip drift!"
        assert abs(float(np.linalg.det(R_bl_back)) - 1.0) < 1e-11, "Non-proper rotation matrix!"

        # Check transformed vector agreement: bl2v(R_bl @ v) == R_v @ bl2v(v)
        v_bl = rng.normal(size=3)
        lhs = np.array(V.bl2v(R_bl @ v_bl))
        rhs = V.quat_xyzw_to_mat3(q_v) @ np.array(V.bl2v(v_bl))
        assert np.allclose(lhs, rhs, atol=1e-11), "Similarity transform parity failed!"
    print("[PASS] coordinate & rotation similarity parity (25 random trials, < 1e-11)")


def test_fk_and_2bone_ik_reach() -> None:
    b = V.VorkSceneBuilder(resolution=(1280, 720))
    root = b.pivot("root", (1.2, -0.4, 0.0))
    torso = b.pivot("torso", (1.2, -0.4, 0.72), parent=root)
    sh = b.pivot("shoulder_L", (1.42, -0.4, 1.08), parent=torso)
    el = b.pivot("elbow_L", (1.42, -0.4, 0.80), parent=sh)
    wr = b.pivot("wrist_L", (1.42, -0.4, 0.54), parent=el)

    b.set_rot_bl(root, (0.0, 0.0, 28.0))
    b.set_rot_bl(torso, (14.0, -8.0, 12.0))
    sh_pos, torso_rot = b.world_transform_bl(sh)

    # Test 5 reachable 3D targets around the actor
    targets = [
        (float(sh_pos[0] + 0.14), float(sh_pos[1] - 0.34), float(sh_pos[2] - 0.16)),
        (float(sh_pos[0] - 0.12), float(sh_pos[1] - 0.36), float(sh_pos[2] - 0.10)),
        (float(sh_pos[0] + 0.22), float(sh_pos[1] - 0.18), float(sh_pos[2] - 0.30)),
        (float(sh_pos[0] + 0.04), float(sh_pos[1] - 0.26), float(sh_pos[2] + 0.14)),
        (float(sh_pos[0] + 0.10), float(sh_pos[1] - 0.30), float(sh_pos[2] - 0.24)),
    ]
    max_err_mm = 0.0
    for tgt in targets:
        q_up, q_el, wr_pred = V.solve_reach_bl(
            tuple(sh_pos), tgt, upper_len=0.28, lower_len=0.26, parent_rot_bl=torso_rot, hinge_sign=-1.0
        )
        b._node_map[sh]["rotation"] = q_up
        b._node_map[el]["rotation"] = q_el
        wr_fk = b.world_pos_bl(wr)
        err_pred = V.audit_point_contact_mm(wr_pred, tgt)
        err_fk = V.audit_point_contact_mm(wr_fk, tgt)
        max_err_mm = max(max_err_mm, err_pred, err_fk)
        assert err_pred < 0.5 and err_fk < 0.5, f"IK reach error too high: pred={err_pred}mm fk={err_fk}mm"
    print(f"[PASS] hierarchical FK + 2-bone analytical IK reach (max_err={max_err_mm:.4f} mm <= 0.5 mm)")


def test_camera_sensor_fit_and_track_recorder() -> None:
    b_port = V.VorkSceneBuilder(resolution=(1080, 1920))
    b_port.add_camera("cam_p", (0.0, -4.0, 1.0), (0.0, 0.0, 0.8), lens=50.0, use_dof=True, focus_distance=0.01)
    cam_in = b_port._node_map["cam_p"]["material"]["inputs"]
    assert cam_in["fit"] == "vertical" and cam_in["sensor_height"] == 36.0, f"Portrait AUTO fit mismatch: {cam_in}"
    assert cam_in["focus_distance"] > 0.05, "Thin-lens DOF focus_distance guard failed!"

    b_land = V.VorkSceneBuilder(resolution=(1280, 720))
    b_land.add_camera("cam_l", (0.0, -4.0, 1.0), (0.0, 0.0, 0.8), lens=50.0)
    assert b_land._node_map["cam_l"]["material"]["inputs"]["fit"] == "horizontal"

    rec = V.StepTrackRecorder(fps_render=12)
    rec.translation("hero", 0, (0.0, 0.0, 0.0))
    rec.translation("hero", 1, (0.0, 0.0, 0.0))  # duplicate should collapse
    rec.translation("hero", 2, (1.0, 0.0, 0.0))
    rec.rotation_quat_vork("hero", 0, [0.0, 0.0, 0.0, 1.0])
    rec.rotation_quat_vork("hero", 1, [0.0, 0.0, 0.0, -1.0])  # antipodal same rotation
    rec.camera(0, "cam_a")
    rec.camera(1, "cam_a")
    rec.camera(2, "cam_b")
    layer_step = rec.compile_layer("on_twos", interpolation="STEP")
    t_tr = next(t for t in layer_step["tracks"] if t["path"] == ["nodes", "hero", "translation"])
    c_tr = next(t for t in layer_step["tracks"] if t["path"] == ["render", "camera"])
    assert len(t_tr["keys"]) == 2 and t_tr["keys"][1][0] == "2/12"
    assert c_tr["interpolation"] == "STEP" and len(c_tr["keys"]) == 2

    layer_lin = rec.compile_layer("smooth", interpolation="LINEAR")
    r_tr = next(t for t in layer_lin["tracks"] if t["path"] == ["nodes", "hero", "rotation"])
    assert len(r_tr["keys"]) == 1, f"Antipodal quaternion should collapse after hemisphere flip: {r_tr}"
    print("[PASS] Blender AUTO portrait/landscape sensor fit + StepTrackRecorder dedup & quat continuity")


def test_packed_scene_vork_check_and_ask() -> None:
    b = V.VorkSceneBuilder(resolution=(640, 360))
    clay = b.mats.skin("clay_test", "#d8b496")
    brass = b.mats.metal("brass_test", "#c8a454", metallic=0.88, rough=0.28)
    wool = b.mats.hair_fibers("wool_test", "#7a5238")
    b.add_studio_stage(target_bl=(0.0, 0.0, 0.45))
    b.add_area_light("soft_fill", (-2.2, -2.6, 2.2), (0.0, 0.0, 0.45), color_hex="#dce8ff", energy=6.0, size=(1.5, 1.5))
    b.add_point_light("accent_pt", (1.2, -1.0, 1.1), color_hex="#ffba70", energy=2.5, radius=0.08)
    b.add_box("plinth", (0.9, 0.9, 0.12), brass, loc_bl=(0.0, 0.0, 0.06), rnd=0.02)
    hero = b.pivot("hero", (0.0, 0.0, 0.0))
    V_sp, T_sp = V.mesh_uv_sphere(0.35, 0.35, 0.45, seg=20, rings=12)
    b.add_mesh("hero_body", V_sp, T_sp, clay, parent=hero, loc_bl=(0.0, 0.0, 0.55))
    curves, widths = V.sample_mesh_fuzz_curves(V_sp, T_sp, loc_bl=(0.0, 0.0, 0.55), count=64, seed=1)
    b.add_hair_curves("hero_fuzz", curves, widths, wool, parent=hero)
    b.add_camera("cam_main", (0.0, -3.2, 0.75), (0.0, 0.0, 0.55), lens_mm=50.0)
    b.install_sepia_compositor()
    doc = b.build_scene_dict("cam_main", view_transform="filmic", agx_look="medium_high_contrast", duration=1.0, fps=12)

    with tempfile.TemporaryDirectory(prefix="vork_engine_test_") as td:
        scene_path = b.write_packed(doc, td, "unit_scene")
        bin_path = Path(td) / "unit_scene.buffers.bin"
        assert scene_path.is_file() and bin_path.is_file() and bin_path.stat().st_size > 0
        chk = V.vork_check(scene_path, profile="std/final", shaders=True)
        assert chk["ok"], f"vork check failed: {chk}"
        audit = V.audit_vork_framing(scene_path, ["hero_body"], camera="cam_main", times=[0.0], min_inside=0.95)
        assert audit["ok"], f"vork ask framing audit failed: {audit}"
        inside = audit["nodes"]["hero_body"][0]["inside"]
    print(f"[PASS] binary .buffers.bin packing + `vork check --shaders` + `vork ask` framing (inside={inside:.3f})")


def test_dual_emitter_contrast_and_stratified_mist() -> None:
    b = V.VorkSceneBuilder(resolution=(640, 360))
    b.mats.flat("walk_masonry", "#5a5d5e", rough=0.88)
    b.mats.metal("liquid_channel", "#cfd9e2", rough=0.04, metal=0.62)
    b.mats.dual_emitter_mesh("amber_wick", "#ff7b1a", luminance=12.0, max_luminance=3.2, rough=0.16)
    assert b.mats.defs["amber_wick"]["inputs"]["emission_luminance"] == 3.2
    rep = b.mats.audit_roughness_contrast(["walk_masonry"], ["liquid_channel"], min_delta_r=0.55)
    assert rep["ok"] and rep["delta_r"] >= 0.80

    # Verify Material Contrast Invariant rejects glossy walking floors
    b.mats.flat("wet_floor_bad", "#5a5d5e", rough=0.35)
    failed = False
    try:
        b.mats.audit_roughness_contrast(["wet_floor_bad"], ["liquid_channel"], min_delta_r=0.55)
    except ValueError:
        failed = True
    assert failed, "audit_roughness_contrast should reject walking floor with rough < 0.75"

    b.add_box("floor", (20.0, 20.0, 0.2), "walk_masonry", loc_bl=(0.0, 0.0, -0.1))
    b.add_target_node("look_tgt", (0.0, 5.0, 1.5))
    b.add_camera("cam_walk", (0.0, -4.0, 1.75), (0.0, 5.0, 1.5), lens=28.0)
    b._node_map["cam_walk"]["target"] = "look_tgt"
    b.install_stratified_floor_mist_compositor(scale_height_m=1.65, floor_mist_strength=0.32, scene_radius=20.0)
    doc = b.build_scene_dict("cam_walk")
    with tempfile.TemporaryDirectory(prefix="vork_strat_test_") as td:
        sp = b.write_packed(doc, td, "strat_test")
        chk = V.vork_check(sp, profile="std/final", shaders=True)
        assert chk["ok"], f"stratified floor mist shader check failed: {chk}"
    print(f"[PASS] Dual-Emitter clamp + Material Contrast Invariant (Delta-R={rep['delta_r']:.2f}) + Stratified Floor Mist Slang")


if __name__ == "__main__":
    test_subject_agnostic_guard()
    test_coordinate_and_rotation_parity()
    test_fk_and_2bone_ik_reach()
    test_camera_sensor_fit_and_track_recorder()
    test_packed_scene_vork_check_and_ask()
    test_dual_emitter_contrast_and_stratified_mist()
    print("\nALL studio/vork_engine.py TESTS PASSED!")
