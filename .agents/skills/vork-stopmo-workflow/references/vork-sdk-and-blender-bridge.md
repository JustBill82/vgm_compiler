# VORK 0.6.3 SDK, Blender Bridge & RX 7600 Reference

Detailed traps, compatibility notes, and verified contracts distilled from StopMo Studio production runs and upstream `voyager-so/vork` (`skills/vork/`, `integrations/blender/`, `libraries/blender/`, `examples/kitchen/`, Issues #8/#9/#11/#19).

---

## 1. VORK 0.6.3 Python SDK & Schema Gotchas

- **`composition.space` Is Mandatory:** Whenever `composition` is authored in a VORK v2 scene dict, include `"space": "3d"`. Omitting it raises `SessionError: scene.composition.space is required`.
- **`Session.render()` Signature & Return Value:**
  - Pass quality/override flags inside `set={...}` — **never** as top-level kwargs (`sess.render(out, samples=16)` raises `TypeError`):
    ```python
    res = sess.render(str(out_png), at="24/12", profile="std/final", set={"samples": 16})
    warnings = res.get("warnings", [])
    exposure = res.get("exposure", {})
    ```
  - The return value is a plain Python `dict` (not an object with attributes).
- **Binary Buffer Packing (`write_packed` vs. `vork.write_scene`):**
  - `vork.write_scene()` performs `copy.deepcopy`, pure-Python elementwise packing, and indents buffers `< 4096 B` as JSON (~3m 55s & 13.6 MB JSON on a 250-part cast).
  - `VorkSceneBuilder.write_packed(...)` streams little-endian NumPy buffers directly to one `.buffers.bin` in `< 0.1 s` (~4,700× faster).
- **Warm/Sepia `std/agx` Highlight Clipping:**
  - High sun/key energies + positive exposure blow midtones into harsh orange/peach under `std/agx` before sepia grading.
  - Keep key/fill conservative (`exposure <= 0.0`), inspect `exposure.clipped_fraction` on probe renders, and apply `builder.install_sepia_compositor(...)` on well-exposed linear beauty frames.
- **Albedo-Matched Cloth Fuzz:** Always tint `fuzz_color` near `base_color` (`VorkMaterials.cloth()` / `.wool()` does this automatically). White fuzz washes out dark garments into silvery grey under rim lighting.
- **`vork export --out *.glb` Vertex-Color Limit:** VORK 0.6.3's glTF exporter rejects `{"attribute": "COLOR_0"}` on `base_color` (requires constant RGB or an image texture). Keep vertex colors for native VORK renders, or switch to constant/textured materials before exporting `.glb`.

---

## 2. Blender 5.3 ↔ VORK Bridge & Upstream Compatibility

- **StopMo Studio Native Bridge (`tools/blender_to_vork.py`, MIT / Blender 5.3+):**
  ```bash
  blender -b --factory-startup --gpu-backend opengl -noaudio source.blend \
    --python tools/blender_to_vork.py -- --out /tmp/vork_shot --animation --step 2
  ```
  Exports `scene.glb` (`export_animation_mode='SCENE'`, `export_force_sampling=True`, `export_anim_slide_to_zero=True`) + `shot.json` with exact Z-up→Y-up basis conversion, Blender `AUTO` portrait/landscape `sensor_fit`, `sun`/`area`/`point`/`spot` lights, `std/agx` or `blender/filmic`, and runs `vork check`.
- **Upstream Official Bridge (`voyager-so/vork/integrations/blender/export.py`):**
  - Separate **GPL-3.0-or-later** component (not shipped in release archives; communicates strictly via files across the GPL boundary).
  - Supports full Principled/Mix/Bump/Ramp/Curve lowering, static Blender `HAIR/PATH` curves, and CPU value baking (`--bake-values`), **but hard-asserts `bpy.app.version == (5, 2, 1)`** (incompatible unmodified with Blender 5.3.0).
- **Built-In Blender Shader Library Inside VORK (`libraries/blender/`):**
  - VORK natively ships **`blender/filmic`** (`build_scene_dict(..., view_transform="filmic")`), plus `blender/nodes`, `blender/procedurals`, `blender/color`, `blender/vector`, `blender/volume`, and `blender/white_balance`.
- **Avoid Shader Compile Explosion (`examples/kitchen` lesson):**
  - Lowering 100+ custom Blender shader graphs compiles 100+ separate Slang programs. When mounting `.glb` assets via `builder.add_gltf_asset(..., materials={...}, clip_index=0)`, override slots to shared `std/openpbr` or palette-textured programs.
- **Shape Keys vs. Applied Modifiers:**
  - `export_apply=True` evaluates subdivision/bevel modifiers but strips morph targets (shape keys).
  - Pass `--keep-shape-keys` (`export_apply=False`) when facial blendshapes are required; armature deformation still exports natively as glTF skins.
- **Volumetric Fog vs. Custom Surface Programs:**
  - VORK's homogeneous volumetric fog requires complete-camera path transport and **refuses custom surface programs** alongside fog. Use native `std/openpbr` surfaces with fog—or use `install_depth_mist_compositor()` / `install_sepia_compositor()`, which works with all surfaces at ~0.55 s/frame.
- **Portrait (`1080×1920`) Camera Fit Parity:**
  - Blender `sensor_fit='AUTO'` spans height with `sensor_width` when `width < height` (`fit="vertical", sensor_height=sensor_width`). Both `VorkSceneBuilder.add_camera(..., sensor_fit="auto")` and `tools/blender_to_vork.py` enforce this automatically.
  - Thin-lens DOF requires `f32(focus_distance) > f32(lens * 0.001)`.

---

## 3. RX 7600 (8 GB VRAM), Performance & Provenance

- **AMD RADV on Linux (VORK 0.6.3):** Ships HIP GPU OIDN denoising, `h264_vaapi` hardware H.264 encode, and 4K reflection-record buffer splitting out of the box on RX 7600 / Mesa RADV.
- **8 GB VRAM at Portrait `1080×1920` (Issue #9):** If `std/final` hybrid mode spikes VRAM on dense portrait scenes without DOF, enabling subtle thin-lens DOF (`use_dof=True`, e.g. `f/8`) or switching to `std/path` promotes to pure path transport (~10× lower transient VRAM). Inspect `--diagnostics` if frame times spike.
- **`std/previs` Opacity Promotion Trap (Issue #8):** Bound/animated `geometry_opacity < 1` or opacity combined with transmission promotes `std/previs` from fast raster to path transport (~5× slower). Keep blocking probes opaque.
- **Parallel Chunk Stitching:** When splitting long renders into separate H.264 chunks (`--no-audio --frame-start/--frame-end` + `--export-identity`), use the bundled SHA-256 verifier at `~/.local/lib/vork/skills/vork/scripts/chunk-export.py`.
- **Asset Licensing (`CREDITS.md`):** Whenever importing external `.glb`, HDRI (`vork std environment`), texture, or reference photo assets, record source URL, author, license, and modifications in a sibling `CREDITS.md`.

---

## 4. Verified StopMo Companion API Cheatsheet

Avoid guessing field or method names when combining `studio.motion` / `studio.score` with `studio.vork_engine`:

- **`studio.motion`:**
  - Foot-plant step dataclass: `FootPlantStep` (not `Footstep`)
  - Coupled phase-lag chain link: `PhaseLagLink` (not `ChainLink`)
  - Evaluated chain state: `CoupledJointChain.evaluate(t, beats)[name].local` (not `.pos`)
  - 2-bone IK result: `TwoBoneIKResult.mid`, `.tip`, `.upper_dir`, `.lower_dir`, `.bend_rad` (not `.mid_pos` / `.end_pos`)
  - Minimum-jerk sample: `min_jerk_sample(...).pos`
- **`studio.score`:**
  - MIDI writer: `MidiWriter.write(midi_path, man.grid, man.total_beats)` (not `.save()`)
  - Audio render: `ScoreEngine(...).render_wav(...)`
