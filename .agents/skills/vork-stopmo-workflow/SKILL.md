---
name: vork-stopmo-workflow
description: Headless VORK 0.6+ & Hybrid Blender 5.3 <-> VORK stop-motion workflow for StopMo Studio (`studio/vork_engine.py` + `tools/blender_to_vork.py`). Use when deciding between VORK vs Blender EEVEE, building procedural VORK puppets/environments, exporting Blender 5.3 rigged `.blend` scenes to VORK, running `vork check` / `vork ask` framing audits, writing Slang compositors, or rendering 12-fps-on-twos bursts on the single 8 GB RX 7600.
---

# VORK & Hybrid Blender↔VORK Stop-Motion Workflow

Operational runbook for `vgm_core/vork_engine.py` (expose repo root via `PYTHONPATH="$PWD:$PYTHONPATH"` when working from a subdirectory). For CLI contracts, run `vork help [topic]`. For SDK gotchas, Blender bridge traps, RX 7600 VRAM limits, and verified companion API signatures, read [vork-sdk-and-blender-bridge.md](./references/vork-sdk-and-blender-bridge.md).

---

## 1. Engine Selection Matrix

| Production Need | Engine | Why |
|---|---|---|
| **Path-traced miniatures, natural exteriors, chiaroscuro, `std/hair` wool curves, vintage sepia / depth-mist Slang compositors** | **Native VORK** (`studio/vork_engine.py`) | **0.34–0.70 s/frame** at `1280×720` (`std/final` + GPU HIP OIDN on RX 7600), zero light-leak, real ray-traced clay SSS & soft shadows, real 3D wool curves. |
| **Skinned Blender armature puppets (`assets/`), `BVHTree` collision solving (`studio/contact.py`), Freestyle/ink outlines, voxel-remesh sculpting** | **Blender 5.3 EEVEE** (`--gpu-backend opengl`) | Native skinned armatures, millimeter `ContactLayer` mesh-clearance auditing, `bmesh` sculpting, and ink outlines. |
| **Rigged/sculpted Blender `.blend` cast + VORK path-traced lighting, shadows, SSS & Slang film compositing** | **Hybrid Blender → VORK** (`tools/blender_to_vork.py` + `add_gltf_asset`) | Animate & audit contacts in Blender 5.3, export `scene.glb` (preserving skins & clips), mount into VORK with `std/openpbr` / `blender/filmic` / Slang compositors. |

---

## 2. Mandatory Preflight & Lookdev Gates

Run gates 1–5 **before** rendering multi-hundred-frame GPU bursts:

1. **Pack Binary Buffers (`write_packed`), Native Instancing (`add_instanced_mesh`) & Canonical SDK Import:** Always acquire the `vork` module via `studio.vork_engine._import_vork()` (not bare `import vork`, which fails in project venvs), use `"Linear Rec.709"` (never `"raw"`) for linear normal/roughness/height textures, mount repeating Layer 3 archetypes via `b.add_instanced_mesh(...)` (`node.instances` with `TRANSLATION`/`ROTATION`/`SCALE` + custom material columns, converting Forma sRGB `baseColorFactor` via `^2.2` to linear — never flatten thousands of trees/props into gigabyte triangle soups), and write scenes with `VorkSceneBuilder.write_packed(doc, out_dir, slug, shared_bin_name=...)` (C-speed `.buffers.bin`, `< 0.1 s`, deduplicating identical buffers across scenes). Never call `vork.write_scene()` on large procedural scenes.
2. **CPU Schema & Shader Validation (`vork_check`):**
   ```python
   chk = V.vork_check(scene_path, profile="std/final", shaders=True)
   assert chk["ok"], chk["stderr"]
   ```
3. **Measured Framing Audit (`vork ask` / `audit_vork_framing`):** Never trust eyeballing alone for camera angles, hero bounds, or portrait crops:
   ```python
   audit = V.audit_vork_framing(scene_path, ["hero_body", "prop_pole"], camera="cam_main", times=["0/12", "120/12", "240/12"])
   assert audit["ok"], audit["violations"]
   ```
4. **Analytical FK/IK Contact Audit (`world_transform_bl` + `solve_reach_bl`):** Solve hand-to-prop, hand-to-actor, and foot-to-ground reaches via `V.solve_reach_bl(...)` and verify `V.audit_point_contact_mm(...) <= 1.0 mm`.
5. **Zero-Actor Background-First Lookdev Gate:** Before blocking cast on a photo-referenced or matte-cyclorama set, render and inspect a **zero-actor background probe** (`add_matte_cyclorama` + `1024×1024` `tileable_fbm`/`height_to_normal_rgb` ground textures + low 3D terrain that never occludes backdrop artwork).
6. **Progressive Profile Ladder & Warning/Exposure Gate:**
   - `std/previs` (framing) → `std/draft` (4 spp lighting) → `std/final` (8 spp + GPU HIP OIDN delivery) → `std/path` (64 spp interiors/glass/volumetric fog).
   - Always inspect `warnings` and `clipped_fraction` reported by `run_vork_probes()` / `render_vork_burst()`; keep all frames inside **one warm `vork.Session()`** (amortizes the ~20 s one-time Slang/Vulkan compile cached in `~/.cache/vork`).
7. **Macro-Scale Architecture Auto-Framing & Physical Scaling (`50 m+` Sets):**
   - Frame full monuments or sets analytically from `anchors.json` bounds via `builder.frame_bbox_camera(name, bbox_min, bbox_max, azimuth_deg=..., elevation_deg=... | eye_z_bl=1.75, lens=..., margin=0.09)` and verify `0` violations with `audit_vork_framing(...)` on CPU before rendering.
   - Leave `clip_end=None` in `add_camera(...)` (auto-scales to `max(200.0, dist * 6.0)`) so macro vistas never clip against puppet-scale `200 m` far planes.
   - Use `add_point_light(..., reach_m=R, target_irradiance=I)` for physical inverse-square interior lighting (`I * R²`) and `install_depth_mist_compositor(..., scene_radius=...)` instead of hand-guessing macro wattages or mist distances.
8. **Shift-Left Architectural Lookdev, Cardinality & UV Invariants:**
   - **Cardinality Contract:** Tag architectural surfaces `singleton_axial` (one world-space axis-mundi projection, e.g. star vault), `scroll_slice` (continuous non-repeating horizontal mural offsets), or `periodic_module` (tiled masonry)—never tile singleton domes or friezes per bay.
   - **Material Contrast Gate ($\Delta R \ge 0.55$):** Call `b.mats.audit_roughness_contrast(walking_slots, liquid_slots, min_delta_r=0.55, glb_path=...)` so grazing eye-level shots never conflate dry masonry (`rough >= 0.75`) with liquid metal/water (`rough <= 0.06`).
   - **Dual-Emitter Flames & Pearls:** Use `b.mats.dual_emitter_mesh(...)` (`luminance <= 2.6`) on sculpted candle-scale flames (never oversized egg spheres) so wicks keep warm 1950 K amber chromaticity while invisible `add_point_light(..., reach_m=...)` carries room bounce.
   - **Pure-Python GLB UV Stretch Gate & Look-At API:** Run `V.audit_glb_uv_stretch(glb_path)` (`< 60 ms`, zero Blender startup) to catch UV aspect distortion before GPU bursts; animate look-at cameras via public `b.animate_camera_lookat(...)` (never mutate `_node_map`); inspect `<slug>.probe.manifest.json` emitted by `run_vork_probes(...)` for exact full-res tile paths.
   - **Stratified Floor Mist & Sealed Underground Interiors:** Use `install_stratified_floor_mist_compositor(...)` (`0–2 m` height-exponential floor vapor keeping ceilings crisp) and seal subterranean corridors/perimeters with recessed dim wall-grazer bounce so cameras never pan into abrupt `[0, 0, 0]` skybox cutouts.

---

## 3. Coordinate Parity, Euler Signs & 12-fps-on-Twos Cadence

- **Exact Right-Handed Basis:** `bl2v(x, y, z) = (x, z, -y)` (`det(C) = +1`), `R_vork = C @ R_bl @ C.T`. Zero mirroring across nested hierarchies.
- **Blender-Space Euler Sign Cheatsheet** (`-Z` downward limbs, `-Y` front face):
  - Downward limb `(0, 0, -1)`: `Rx(-θ)` swings **forward (`-Y`)**; `Rx(+θ)` swings **backward (`+Y`)**.
  - Forward face `(0, -1, 0)`: `Rx(+θ)` pitches **down**; `Rx(-θ)` pitches **up**; `Rz(+θ)` yaws **viewer's right (`+X`)**, `Rz(-θ)` yaws **viewer's left (`-X`)**.
- **Locked 12 fps on Twos (`StepTrackRecorder`):** Instantiate `StepTrackRecorder(fps_render=12)` (kwarg is `fps_render`, not `fps`), attach compiled layers via `b.animation.append(rec.compile_layer(..., interpolation="STEP"))` *before* `b.build_scene_dict(...)` (`doc["animation"]` is a `list`, not a dict), and note that `b.animate_camera_lookat("cam_name", ...)` creates `"cam_name"` itself (never pre-call `b.add_camera("cam_name", ...)` or `vork_check` rejects duplicate node names). `render_vork_burst(..., out_dir)` writes `frame_%04d.png` directly into `out_dir` (not `out_dir/frames/`). For `add_point_light(..., radius=r)` near doors/walls, keep light center at distance `>= r + 0.15 m` from geometry so the spherical emitter never clips the surface and casts a circular cutout. Stitch with `tools/stopmo_stitch.sh ... --fps 12 --grain 0 --no-loudnorm`.
- **Single-GPU Discipline:** Never run concurrent VORK or Blender GPU bursts on the 8 GB RX 7600.

---

## 4. Reference Index (Read On Demand)

| Read when | Reference |
|---|---|
| Debugging VORK 0.6.3 Python SDK / `composition.space` / `std/agx` sepia exposure / `vork export` limits | [vork-sdk-and-blender-bridge.md §1](./references/vork-sdk-and-blender-bridge.md#1-vork-063-python-sdk--schema-gotchas) |
| Exporting Blender 5.3 `.blend` assets/rigs to VORK (`tools/blender_to_vork.py`, `blender/filmic`, fog/shape-key traps) | [vork-sdk-and-blender-bridge.md §2](./references/vork-sdk-and-blender-bridge.md#2-blender-53--vork-bridge--upstream-compatibility) |
| Hitting 8 GB RX 7600 VRAM spikes (`1080×1920`), `std/previs` slowdowns, or stitching parallel MP4 chunks | [vork-sdk-and-blender-bridge.md §3](./references/vork-sdk-and-blender-bridge.md#3-rx-7600-8-gb-vram-performance--provenance) |
| Wiring `studio.motion` or `studio.score` into VORK scripts without guessing method/field names | [vork-sdk-and-blender-bridge.md §4](./references/vork-sdk-and-blender-bridge.md#4-verified-stopmo-companion-api-cheatsheet) |
