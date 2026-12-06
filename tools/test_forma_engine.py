"""Fast CPU verification suite for `studio/forma_engine.py` + Forma -> VORK schema bridge.

Tests:
1. Identifier sanitization & duplicate-part protection
2. Strict manifold Forma-Pipe evaluation across hard-surface CSG (`box|bevel|cut`),
   hollow beveled `pipe`, inverted-`solidify` pleated skirt, twisted curve-warped fluted
   loft, rippled sleeve, and golden-angle Fibonacci tufts (`0` non-watertight parts)
3. Multi-node `--scene` `.glb` export & glTF 2.0 material slot parity (`inspect_glb_materials`)
4. Zero-GPU 4-view PNG + dimensioned SVG blueprint generation (`render_forma_preview`)
5. End-to-end Forma -> VORK mounting (`mount_forma_in_vork`) + strict slot-typo guard +
   CPU `vork_check(..., profile="std/final", shaders=True)`

Usage:
    python3 tools/test_forma_engine.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vgm_core import forma_engine as F  # noqa: E402
from vgm_core import vork_engine as V  # noqa: E402


def main() -> None:
    assert shutil.which("forma"), "forma CLI not found on PATH"

    # 1. Identifier hygiene & duplicate guard
    assert F.sanitize_ident("flute-band-0") == "flute_band_0"
    assert F.sanitize_ident("123part") == "p_123part"

    s = F.FormaScript("StopMo Studio Forma Engine Self-Test")
    m_brass = s.mat("test_brass", (0.72, 0.54, 0.24), metallic=0.90, roughness=0.30)
    m_cloth = s.mat("test_cloth", (0.34, 0.16, 0.14), roughness=0.88)
    m_wood = s.mat("test_wood", (0.55, 0.36, 0.20), roughness=0.52)
    m_fur = s.mat("test_fur", (0.30, 0.22, 0.15), roughness=0.84)

    # Hard-surface CAD beveled buckle + hollow reed pipe
    s.add_part(
        "cad_buckle",
        "box(0.08, 0.02, 0.06) | bevel(all, 0.004) | cut(box(0.05, 0.04, 0.036)) | move(0.0, -0.22, 0.55)",
        mat=m_brass,
        smooth_angle=35.0,
    )
    s.add_part(
        "hollow_reed",
        "pipe(0.014, 0.009, 0.18, segs=16) | bevel(top_rim, 0.0015) | move(0.14, -0.18, 0.48)",
        mat=m_wood,
        smooth_angle=45.0,
    )

    # Inverted-solidify open-bottom pleated skirt + tangent tatter fringe (Nyquist-safe weave)
    s.add_hollow_pleated_skirt(
        "pleated_skirt",
        r_top=0.14, r_bot=0.22, z_bot=0.30, z_top=0.62,
        pleat_amp=0.02, pleat_freq=7, weave_freq=64,  # intentionally > n_ang//4 to test auto-clamp!
        n_z=10, n_ang=64, mat=m_cloth,
    )
    s.add_tatter_fringe(
        "skirt_tat", r_hem=0.21, z_hem=0.31, n_flaps=8, mats=[m_cloth], seed=3,
    )

    # Fluted + ribbed + twisted + NURBS curve-warped horn/scroll
    s.add_fluted_ribbed_loft(
        "ribbed_scroll",
        [(0.04, 0.0, 0.72), (0.14, 0.02, 0.84), (0.24, 0.04, 0.78), (0.20, 0.03, 0.68)],
        r_start=0.038, r_end=0.006, length=0.36, n_ribs=16, n_flutes=6, twist_deg=110.0,
        n_ang=20, path_segs=32, mat=m_wood,
    )

    # Rippled sleeve & golden-angle Fibonacci fur tufts
    s.add_rippled_sleeve("sleeve", (0.16, 0.0, 0.58), (0.22, -0.04, 0.36), 0.042, 0.024, n_ripples=5, mat=m_cloth)
    s.add_fibonacci_tufts(
        "tuft", (0.08, 0.0, 0.30), (0.08, -0.02, 0.06),
        core_radius=0.036, n_tufts=18, mats=[m_fur], seed=9,
    )
    s.add_loft(
        "postop_loft",
        [(0.0, [(-0.02, -0.02), (0.02, -0.02), (0.02, 0.02), (-0.02, 0.02)]),
         (0.06, [(-0.015, -0.015), (0.015, -0.015), (0.015, 0.015), (-0.015, 0.015)])],
        mat=m_brass,
        smooth_angle=35.0,
        post_ops="rot(90, 0, 0) | move(-0.14, -0.18, 0.50)",
    )
    s.add_clearance_query("cad_buckle", "hollow_reed")
    s.add_section_query("pleated_skirt", 0.45)

    # Duplicate part guard check
    try:
        s.add_part("cad_buckle", "box(1,1,1)")
        raise AssertionError("Expected duplicate part name to raise ValueError")
    except ValueError:
        pass

    with tempfile.TemporaryDirectory(prefix="forma_engine_test_") as tmp:
        tmp_dir = Path(tmp)
        glb = tmp_dir / "test_asset.glb"
        png = tmp_dir / "test_preview.png"
        svg = tmp_dir / "test_blueprint.svg"

        # 2. Strict manifold eval & multi-node GLB export
        res = F.eval_forma(s, glb, strict=True, scene=True)
        assert res.ok and len(res.non_watertight) == 0, res
        assert res.parts_count == 32, f"Expected 32 parts, got {res.parts_count}"
        assert glb.exists() and glb.stat().st_size > 4096
        print(f"[PASS] Strict Forma eval: {res.parts_count} parts, {res.verts:,} verts, {res.faces:,} faces in {res.elapsed_ms:.1f} ms")

        # 3. glTF material slot parity
        slots = set(F.inspect_glb_materials(glb))
        expected = {"test_brass", "test_cloth", "test_wood", "test_fur"}
        assert expected.issubset(slots), f"Missing slots: {expected - slots} (found {slots})"
        print(f"[PASS] GLB material slots verified: {sorted(slots)}")

        # 4. Zero-GPU 4-view PNG + SVG blueprint
        prev = F.render_forma_preview(glb, png, svg_path=svg, size=512)
        assert png.exists() and png.stat().st_size > 2048
        assert svg.exists() and svg.stat().st_size > 2048
        print(f"[PASS] Zero-GPU preview PNG + SVG blueprint in {prev['wall_ms']:.1f} ms")

        # 5. Forma -> VORK mounting + typo/COLOR_0 guards + CPU vork_check
        vb = V.VorkSceneBuilder((640, 360))
        M = vb.mats
        v_bad_vcol = M.cloth("v_bad_cloth", "#4a1e1a", rough=0.88, use_vcol=True)
        v_mats = {
            "test_brass": M.metal("v_brass", "#b0843c", rough=0.28),
            "test_cloth": M.cloth("v_cloth", "#4a1e1a", rough=0.88, fuzz=0.22, use_vcol=False),
            "test_wood":  M.leather("v_wood", "#78502a", rough=0.50, use_vcol=False),
            "test_fur":   M.cloth("v_fur", "#3a2a1d", rough=0.84, fuzz=0.35, use_vcol=False),
        }
        try:
            F.mount_forma_in_vork(vb, "bad_empty", glb, materials={})
            raise AssertionError("Expected empty materials dict to raise ValueError")
        except ValueError:
            pass
        try:
            F.mount_forma_in_vork(vb, "bad_mount", glb, materials={"nonexistent_slot": v_mats["test_brass"]})
            raise AssertionError("Expected unknown material slot to raise KeyError")
        except KeyError:
            pass
        try:
            F.mount_forma_in_vork(
                vb, "bad_zero_match", glb,
                materials={"nonexistent_slot": v_mats["test_brass"]},
                allow_unused_overrides=True,
            )
            raise AssertionError("Expected zero-match allow_unused_overrides to raise KeyError")
        except KeyError:
            pass
        try:
            F.validate_forma_material_overrides([glb], {**v_mats, "typo_slot": v_mats["test_brass"]})
            raise AssertionError("Expected validate_forma_material_overrides to reject unused typo slot")
        except KeyError:
            pass
        F.validate_forma_material_overrides([glb], v_mats)
        try:
            F.mount_forma_in_vork(vb, "bad_vcol", glb, materials={"test_cloth": v_bad_vcol})
            raise AssertionError("Expected use_vcol=True material on Forma GLB to raise ValueError")
        except ValueError:
            pass

        F.mount_forma_in_vork(
            vb, "forma_test_prop", glb,
            materials={**v_mats, "extra_palette_slot": v_mats["test_brass"]},
            allow_unused_overrides=True,
            loc_bl=(0.0, 0.0, 0.0),
        )
        vb.add_camera("cam_main", (1.2, -1.8, 0.65), (0.0, 0.0, 0.45), lens=50.0)
        vb.root_nodes.append({
            "type": "light", "name": "sun_key", "shape": "sun",
            "translation": V.bl2v((2.0, -2.5, 2.8)), "target": V.bl2v((0.0, 0.0, 0.45)),
            "color": [1.0, 0.96, 0.90], "energy": 3.5, "angle": 0.08,
        })
        doc = vb.build_scene_dict("cam_main")
        scene_path = vb.write_packed(doc, tmp_dir, "forma_vork_check")
        chk = V.vork_check(scene_path, profile="std/final", shaders=True)
        assert chk["ok"], f"vork_check failed: {chk['stderr']}"
        print(f"[PASS] Forma -> VORK mount + CPU vork_check(std/final, shaders=True): OK")

        # 6. SceneAnchors (bbox harvest, sightline guard, clear-corridor solver, Godot Euler parity)
        #    + VORK macro-scale auto-framing (`frame_bbox_camera`), auto `clip_end`, and `reach_m` light
        anc = F.SceneAnchors("self_test_monument")
        bmin, bmax = anc.ingest_eval(res, "forma_test_prop")
        assert bmax[2] > bmin[2] + 0.5, f"Expected non-degenerate Z bounds: {bmin}..{bmax}"
        # Place a blocking cylinder dead-center along -Y between (0, -2.0, 0.5) and (0, 0, 0.5)
        anc.add_obstacle_cylinder("blocker_pillar", 0.0, -1.0, radius=0.35, z_min=0.0, z_max=2.0)
        ok_blocked, blockers = anc.check_sightline((0.0, -2.0, 0.5), (0.0, 0.0, 0.5), margin=0.05)
        assert not ok_blocked and "blocker_pillar" in blockers, f"Expected pillar block, got {(ok_blocked, blockers)}"
        try:
            anc.add_vista("should_fail", (0.0, -2.0, 0.5), (0.0, 0.0, 0.5), eye_height=0.0, verify=True)
            raise AssertionError("Expected obstructed vista to raise ValueError")
        except ValueError:
            pass
        # Solver should automatically step around the pillar near -90 deg (with matching eye_height!)
        az_clear, clear_pos = anc.find_clear_azimuth(
            (0.0, 0.0), radius=2.0, cam_z=0.5, target_forma=(0.0, 0.0, 0.5),
            preferred_deg=-90.0, eye_height=0.0, margin=0.1,
        )
        ok_clear, blk2 = anc.check_sightline(clear_pos, (0.0, 0.0, 0.5), margin=0.1)
        assert ok_clear and not blk2, f"find_clear_azimuth returned blocked pos: {az_clear}, {blk2}"
        vista_rec = anc.add_vista("clear_view", clear_pos, (0.0, 0.0, 0.5), eye_height=0.0, verify=True, margin=0.1)

        # Eye-height parity test: obstacle sits at z=[1.8, 3.0] — clears cam_z=0.5 but BLOCKS eye_z=2.25!
        # Both find_clear_azimuth and add_vista (with default eye_height=1.75 & default margin=0.75) MUST agree.
        anc_eh = F.SceneAnchors("eye_height_parity")
        anc_eh.add_obstacle_cylinder("elevated_lintel", 0.0, -4.0, radius=0.6, z_min=1.8, z_max=3.0)
        az_eh, pos_eh = anc_eh.find_clear_azimuth(
            (0.0, 0.0), radius=8.0, cam_z=0.5, target_forma=(0.0, 0.0, 2.25),
            preferred_deg=-90.0, margin=0.75,
        )
        assert abs(az_eh - (-90.0)) > 5.0, f"Expected eye_height=1.75 sightline to avoid elevated lintel, got az={az_eh}"
        anc_eh.add_vista("eye_parity_view", pos_eh, (0.0, 0.0, 2.25), verify=True)

        # Exact Godot yaw/pitch check: camera at Forma (0, -10, 0) -> Godot (0, 0, +10) looking at origin -> yaw=0, pitch=0
        yaw0, pitch0 = F.forma_to_godot_look_deg((0.0, -10.0, 0.0), (0.0, 0.0, 0.0), eye_height=0.0)
        assert abs(yaw0) < 1e-3 and abs(pitch0) < 1e-3, f"Expected (0,0), got {(yaw0, pitch0)}"
        # Camera at Forma (+10, -10, 0) -> Godot (+10, 0, +10) looking at origin -> yaw=+45 deg
        yaw45, _ = F.forma_to_godot_look_deg((10.0, -10.0, 0.0), (0.0, 0.0, 0.0), eye_height=0.0)
        assert abs(yaw45 - 45.0) < 1e-2, f"Expected yaw=+45, got {yaw45}"
        manifest_path = anc.save(tmp_dir / "anchors.json")
        loaded = F.SceneAnchors.load(manifest_path)
        assert loaded["height_m"] > 0.5 and len(loaded["vistas"]) == 1
        m_lo, m_hi = F.compute_modules_bbox(loaded, ["forma_test_prop"])
        assert m_hi[2] > m_lo[2] + 0.5

        # Macro-scale VORK builder ergonomics + frame_bbox_camera (aerial + eye_z_bl) + audit_vork_framing CPU proof
        vb2 = V.VorkSceneBuilder(width=640, height=360)
        assert vb2.resolution == [640, 360]
        M2 = vb2.mats
        v_mats2 = {
            "test_brass": M2.metal("v_brass", "#b0843c", rough=0.28),
            "test_cloth": M2.cloth("v_cloth", "#4a1e1a", rough=0.88, fuzz=0.22, use_vcol=False),
            "test_wood":  M2.leather("v_wood", "#78502a", rough=0.50, use_vcol=False),
            "test_fur":   M2.cloth("v_fur", "#3a2a1d", rough=0.84, fuzz=0.35, use_vcol=False),
        }
        F.mount_forma_in_vork(vb2, "forma_test_prop", glb, materials=v_mats2)
        cam_info = vb2.frame_bbox_camera("cam_auto", bmin, bmax, azimuth_deg=-65.0, elevation_deg=18.0, lens=35.0, margin=0.14)
        cam_eye = vb2.frame_bbox_camera("cam_eye", bmin, bmax, azimuth_deg=-80.0, eye_z_bl=0.05, lens=35.0, margin=0.12)
        box_mid_z = 0.5 * (bmin[2] + bmax[2])
        assert abs(cam_eye["target_bl"][2] - box_mid_z) > 1e-3, (
            f"Expected eye_z_bl mode to solve target Z rather than leaving it fixed at center ({box_mid_z}): {cam_eye}"
        )
        vb2.add_camera("cam_macro", (0.0, -250.0, 2.0), (0.0, 0.0, 80.0), lens=24.0)
        assert vb2._node_map["cam_macro"]["material"]["inputs"]["clip_end"] >= 1400.0
        pt_nm = vb2.add_point_light("chamber_pt", (0.0, 0.0, 30.0), reach_m=25.0, target_irradiance=8.0)
        assert abs(vb2._node_map[pt_nm]["energy"] - 5000.0) < 1e-6
        try:
            vb2.add_point_light("bad_pt", (0.0, 0.0, 1.0), energy=100.0, reach_m=10.0)
            raise AssertionError("Expected passing both energy and reach_m to raise ValueError")
        except ValueError:
            pass
        vb2.install_depth_mist_compositor(scene_radius=120.0)
        assert vb2.compositor[0]["material"]["inputs"]["mist_end"] > 500.0
        doc2 = vb2.build_scene_dict("cam_auto")
        sc2 = vb2.write_packed(doc2, tmp_dir, "forma_autoframe_check")
        chk2 = V.vork_check(sc2, profile="std/final", shaders=True)
        assert chk2["ok"], f"auto-framed vork_check failed: {chk2['stderr']}"
        for cname in ("cam_auto", "cam_eye"):
            aud = V.audit_vork_framing(sc2, ["forma_test_prop"], camera=cname, min_inside=0.95)
            assert not aud["violations"], f"frame_bbox_camera ({cname}) violated framing audit: {aud}"
        print(
            f"[PASS] SceneAnchors + eye_height parity + frame_bbox_camera (aerial dist={cam_info['distance']}m, "
            f"eye tgt_z={cam_eye['target_bl'][2]}m vs mid={box_mid_z:.3f}m, 0 framing violations) + reach_m guard: OK"
        )

        # 7. Blender 5.3 `tools/forma_to_game.py` end-to-end linear COLOR_0 (zero flat-white COLOR_0 / zero COLOR_1)
        blender_bin = shutil.which("blender") or str(Path.home() / ".local/bin/blender")
        if Path(blender_bin).is_file():
            game_glb = tmp_dir / "test_game.glb"
            proc = subprocess.run(
                [
                    blender_bin, "-b", "--factory-startup", "--gpu-backend", "opengl", "-noaudio",
                    "--python", str(ROOT / "tools" / "forma_to_game.py"), "--",
                    "--in", str(glb), "--out", str(game_glb), "--max-tris", "2500", "--ao-rays", "8",
                ],
                capture_output=True, text=True,
            )
            assert proc.returncode == 0, f"forma_to_game.py failed:\n{proc.stdout}\n{proc.stderr}"
            vcols = F.inspect_glb_vertex_colors(game_glb)
            assert "COLOR_0" in vcols and "COLOR_1" not in vcols, f"Bad vertex color slots: {vcols}"
            assert vcols["COLOR_0"]["std"] > 0.02, f"Expected non-flat baked Cavity-AO in COLOR_0, got {vcols}"
            print(f"[PASS] tools/forma_to_game.py COLOR_0 QA: {vcols['COLOR_0']} (no COLOR_1)")

    print("ALL FORMA ENGINE TESTS PASSED.")


if __name__ == "__main__":
    main()
