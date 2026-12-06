"""Step 7 (Qin Tomb Walkthrough) — 1080p 36-fps Museum-Pace First-Person VORK 0.6.3 Renderer & Stitcher.

Reads `walkthrough/camera_trajectory_36fps.json` and `conditioned_glb/digong_palace_v2_textured.glb`,
enforces all 4 engine invariants (cardinality, Material Contrast Delta-R >= 0.55, Dual-Emitter
1950K wicks & nacreous pearls, height-exponential Stratified Floor Mist), validates on CPU via
`vork_check(..., shaders=True)`, and supports:
  - `--probe`  : Renders an 8-keyframe 1080p probe contact sheet across all 5 acts (~20s) for visual QA.
  - `--render` : Renders all 864 frames (24.0s @ 36 fps, 1920x1080, std/final + GPU HIP OIDN) in
                 one warm `vork.Session()`, emits `<slug>.strip.png`, and stitches
                 `qin_digong_walkthrough_1080p36.mp4` with `walkthrough_score.wav` (lossless dynamics).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

STUDIO_ROOT = Path("/home/bill/Documents/Projects/vgm_compiler")
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

import vgm_core.forma_engine as F
import vgm_core.vork_engine as V

SUB_ROOT = STUDIO_ROOT / "projects" / "Cave_Systems" / "subprojects" / "qin_tomb"
FORMA_DIR = SUB_ROOT / "forma_src"
COND_GLB = SUB_ROOT / "conditioned_glb" / "digong_palace_v2_sealed_textured.glb"
WALK_DIR = SUB_ROOT / "walkthrough"
TRAJ_PATH = WALK_DIR / "camera_trajectory_72fps.json"
WAV_PATH = WALK_DIR / "walkthrough_score.wav"


def build_walkthrough_scene(traj: dict) -> tuple[V.VorkSceneBuilder, dict]:
    anc = F.SceneAnchors.load(FORMA_DIR / "anchors_v2.json")
    fps = int(traj["fps"])
    frames = traj["frames"]

    b = V.VorkSceneBuilder(width=1920, height=1080)

    # Dual-Emitter Presets (zero white-bulb clipping; warm 1950K flames + nacreous pearls!)
    b.mats.dual_emitter_mesh("v_renyu_flame", "#FF6B12", luminance=2.2, max_luminance=2.6, rough=0.14, coat=0.10)
    b.mats.dual_emitter_mesh("v_star_pearl", "#F6E2B8", luminance=1.15, max_luminance=1.8, rough=0.15, coat=0.82)

    # Shift-Left Material Contrast Invariant on CPU (Delta-R >= 0.55)
    contrast = b.mats.audit_roughness_contrast(
        ["qin_kongxinzhuan_brick", "qin_hangtu_wall"],
        ["qin_mercury_river"],
        min_delta_r=0.55,
        min_walking_r=0.75,
        max_liquid_r=0.06,
        glb_path=COND_GLB,
    )
    print(f"[Material Contrast] OK | Delta-R={contrast['delta_r']:.3f}")

    b.add_gltf_asset(
        "digong_palace_v2_textured",
        COND_GLB,
        loc_bl=(0.0, 0.0, 0.0),
        materials={"qin_renyu_flame": "v_renyu_flame", "qin_constellation_pearl": "v_star_pearl"},
    )

    # Lighting: reverent subterranean ambient + warm 1950 K Renyu lamps (reach_m = 8.5 m) + ramp torches
    b.add_env_light("digong_amb", "#171f28", energy=0.48)
    b.add_sun_light("cutaway_soft_key", (-88.0, -108.0, 82.0), (-4.0, 4.0, 3.5), color_hex="#e6d4bc", energy=1.35, angle=0.06)

    lamp_hex = anc.get("vork_contracts", {}).get("renyu_lamp_color_hex", "#FF9838")
    lamp_reach = float(anc.get("vork_contracts", {}).get("renyu_lamp_reach_m", 8.5))
    for idx, lp in enumerate(anc.get("renyu_lamp_lights_forma", [])):
        b.add_point_light(f"renyu_lamp_{idx}", tuple(lp), color_hex=lamp_hex, reach_m=lamp_reach, target_irradiance=14.0, radius=0.28)

    # Soft museum gallery fills + dim 2200K recessed wall-grazer high up the 18m-wide eastern mudao corridor!
    b.add_point_light("east_ramp_2200k_grazer", (118.0, 0.0, 18.5), color_hex="#FFAA55", reach_m=36.0, target_irradiance=3.4, radius=2.2)
    b.add_point_light("east_mudao_portal_torch", (76.0, 0.0, 9.5), color_hex="#ffad54", reach_m=22.0, target_irradiance=7.5, radius=0.9)
    b.add_point_light("east_ramp_torch_1", (56.0, 0.0, 6.2), color_hex="#ffad54", reach_m=18.0, target_irradiance=7.5, radius=0.7)
    b.add_point_light("east_ramp_torch_2", (44.0, 0.0, 4.4), color_hex="#ffad54", reach_m=13.0, target_irradiance=9.0, radius=0.6)
    b.add_point_light("east_casemate_fill", (35.5, 0.0, 3.8), color_hex="#ffb668", reach_m=12.0, target_irradiance=9.0, radius=0.6)
    b.add_point_light("bridge_mercury_fill", (25.0, -3.5, 3.4), color_hex="#ffba72", reach_m=13.0, target_irradiance=7.0, radius=0.8)
    b.add_point_light("north_mural_wash_w", (-14.0, 19.5, 6.2), color_hex="#ffc98a", reach_m=13.0, target_irradiance=6.5, radius=0.9)
    b.add_point_light("north_mural_wash_e", (10.0, 19.5, 6.2), color_hex="#ffc98a", reach_m=13.0, target_irradiance=6.5, radius=0.9)
    # Dim warm south-wall perimeter bounce so the sealed 15m south wall & murals read deeply across the mercury pool!
    b.add_point_light("south_wall_wash_e", (16.0, -19.5, 5.2), color_hex="#ffb972", reach_m=15.0, target_irradiance=4.8, radius=1.2)
    b.add_point_light("south_wall_wash_w", (-14.0, -19.5, 5.2), color_hex="#ffb972", reach_m=15.0, target_irradiance=4.2, radius=1.2)
    b.add_point_light("sarcophagus_key", (-4.0, -1.5, 7.8), color_hex="#ffd29d", reach_m=15.0, target_irradiance=7.5, radius=1.0)

    # Height-exponential Stratified Floor Mist (0.0-2.0 m vapor band; keeps 15 m star-map crisp!)
    b.install_stratified_floor_mist_compositor(
        floor_mist_hex="#5c4632",
        upper_mist_hex="#101822",
        mist_start=4.5,
        mist_end=44.0,
        floor_mist_strength=0.30,
        upper_mist_strength=0.04,
        cam_eye_z=1.85,
        cam_pitch_deg=0.0,
        vfov_deg=45.6,  # Exact vertical FOV for 24mm lens on 36x20.25mm 16:9 sensor
        floor_z=0.0,
        scale_height_m=1.65,
        vignette=0.14,
        scene_radius=float(anc["radius_xy_m"]),
    )

    # Animated FPV camera aimed at animated `cam_look_target` node (smooth 36fps LINEAR interpolation)
    f0 = frames[0]
    b.add_target_node("cam_look_target", tuple(f0["target_bl"]))
    b.add_camera("cam_fpv", tuple(f0["eye_bl"]), tuple(f0["target_bl"]), lens=float(traj["lens_mm"]), sensor_width=36.0, sensor_height=20.25)
    b._node_map["cam_fpv"]["target"] = "cam_look_target"

    eye_keys = [[f"{f['frame']}/{fps}", V.bl2v(tuple(f["eye_bl"]))] for f in frames]
    tgt_keys = [[f"{f['frame']}/{fps}", V.bl2v(tuple(f["target_bl"]))] for f in frames]
    b.animation.append({
        "name": "qin_fpv_museum_walk",
        "tracks": [
            {"path": ["nodes", "cam_fpv", "translation"], "interpolation": "LINEAR", "keys": eye_keys},
            {"path": ["nodes", "cam_look_target", "translation"], "interpolation": "LINEAR", "keys": tgt_keys},
        ],
    })

    doc = b.build_scene_dict("cam_fpv", bg_hex="#0c1118", duration=float(traj["duration_sec"]), fps=fps)
    return b, doc


def run_probe(b: V.VorkSceneBuilder, doc: dict, traj: dict, samples: int) -> None:
    probe_dir = WALK_DIR / "probes"
    probe_dir.mkdir(parents=True, exist_ok=True)
    for stale in probe_dir.glob("probe_*.png"):
        stale.unlink()
    scene_json = b.write_packed(doc, probe_dir, "qin_walk_probe")
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[Probe vork_check] ok={chk.get('ok')} stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk

    fps = int(traj["fps"])
    n = int(traj["num_frames"])
    # 12 curated timestamps across all 6 leisurely acts + pitch-up (41.2s) & pitch-down (51.5s) crane arcs!
    probe_ts = [0.0, 5.5, 11.5, 16.0, 21.5, 27.0, 34.0, 39.0, 41.4, 46.5, 51.6, 58.5]
    picks = [min(n - 1, max(0, int(round(ts_s * fps)))) for ts_s in probe_ts]
    vork = V._import_vork()
    tiles = []
    times_s = []
    with vork.Session() as sess:
        sess.open(scene_json)
        for idx, k in enumerate(picks):
            out_p = probe_dir / f"probe_{idx:02d}_f{k:04d}.png"
            t0 = time.perf_counter()
            sess.render(str(out_p), at=f"{k}/{fps}", profile="std/final", set={"samples": samples})
            dt = time.perf_counter() - t0
            times_s.append(dt)
            act = traj["frames"][k]["act"]
            print(f"  [probe {idx+1:2d}/{len(picks)}] f={k:04d} (t={k/fps:5.2f}s, {act}) -> {dt:.2f}s")
            im = Image.open(out_p).convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 640, 26], fill=(12, 14, 18))
            dr.text((8, 6), f"f{k:04d} ({k/fps:4.1f}s) {act} [{dt:.2f}s]", fill=(240, 232, 215))
            tiles.append(im)

    cols, rows = 4, 3
    sheet = Image.new("RGB", (cols * 640 + 50, rows * 360 + 40), (16, 18, 22))
    for i, im in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(im, (10 + c * 650, 10 + r * 370))
    strip_p = WALK_DIR / "qin_walkthrough.probe.strip.png"
    sheet.save(strip_p)
    warm_avg = sum(times_s[1:]) / max(1, len(times_s) - 1)
    print(f"[Probe Done] {strip_p} | warm avg={warm_avg:.2f}s/frame | local est {n}f = {warm_avg * n / 60.0:.1f} min")


def pack_colab_bundle(b: V.VorkSceneBuilder, doc: dict) -> Path:
    """Create a self-contained VORK scene bundle with relative GLB path for headless Google Colab L4."""
    bundle_dir = WALK_DIR / "colab_bundle_v5_72fps"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Copy GLB directly alongside the scene JSON and rewrite absolute path -> relative basename!
    rel_glb = COND_GLB.name
    shutil.copy2(COND_GLB, bundle_dir / rel_glb)

    doc_copy = json.loads(json.dumps(doc))
    for node in doc_copy.get("nodes", []):
        if node.get("type") == "asset" and node.get("file"):
            node["file"] = rel_glb

    scene_json = b.write_packed(doc_copy, bundle_dir, "qin_walk_v5_72fps")
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    print(f"[Colab Bundle Preflight] {scene_json} | ok={chk.get('ok')} | stderr={chk.get('stderr') or 'none'}")
    assert chk.get("ok", True), chk
    return scene_json


def run_full_render(b: V.VorkSceneBuilder, doc: dict, traj: dict, samples: int) -> None:
    frames_dir = WALK_DIR / "frames_1080p72"
    frames_dir.mkdir(parents=True, exist_ok=True)
    fps = int(traj["fps"])
    n = int(traj["num_frames"])

    scene_json = b.write_packed(doc, frames_dir, "qin_walk_1080p72")
    chk = V.vork_check(scene_json, profile="std/final", shaders=True)
    assert chk.get("ok", True), chk

    receipt = V.render_vork_burst(
        b, doc, frames_dir, "qin_digong_walkthrough_1080p72",
        num_frames=n, fps_render=fps, profile="std/final", samples=samples, strip_count=12,
    )
    print(f"[Burst Complete] {n} frames in {receipt['total_seconds']:.1f}s ({receipt['seconds_per_frame']:.2f}s/frame) -> {receipt['strip']}")

    mp4_out = WALK_DIR / "qin_digong_walkthrough_1080p72.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(frames_dir / "frame_%04d.png"),
        "-i", str(WAV_PATH),
        "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(mp4_out),
    ]
    subprocess.run(cmd, check=True)
    print(f"[Final MP4 Stitched] {mp4_out} ({mp4_out.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="Render 12-keyframe 1080p probe strip across all 60s")
    ap.add_argument("--pack-colab", action="store_true", help="Pack standalone relative-path VORK bundle for Colab L4")
    ap.add_argument("--render", action="store_true", help="Render full 4320-frame 1080p72 walkthrough locally")
    ap.add_argument("--samples", type=int, default=8, help="VORK std/final samples")
    args = ap.parse_args()

    traj = json.loads(TRAJ_PATH.read_text(encoding="utf-8"))
    b, doc = build_walkthrough_scene(traj)
    if args.probe or (not args.render and not args.pack_colab):
        run_probe(b, doc, traj, samples=args.samples)
    if args.pack_colab:
        pack_colab_bundle(b, doc)
    if args.render:
        run_full_render(b, doc, traj, samples=args.samples)


if __name__ == "__main__":
    main()
