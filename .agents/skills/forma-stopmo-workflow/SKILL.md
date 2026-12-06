---
name: forma-stopmo-workflow
description: Pure-Rust Forma 0.4+ (`studio/forma_engine.py`) & Forma->VORK stop-motion asset workflow for StopMo Studio. Use when authoring strict-manifold hard-surface props, architectural sets, articulated/modular rigid puppet accessories, sculpted multi-part showcase figures, beveled CSG craft details (buckles, clasps, hollow pipes, threads, fluted horns), zero-GPU 4-view previews / SVG blueprints, or mounting Forma `.glb` scenes into VORK OpenPBR.
---

# Forma 0.4+ & Forma→VORK Stop-Motion Asset Workflow

Operational runbook for `studio/forma_engine.py` + `forma` / `forma-mcp` (`~/.local/bin/forma`, built from `~/.local/lib/forma`).

- **Canonical Engine Root (usable from any project):** `VGM_COMPILER_ROOT="$(pwd)"` (`PYTHONPATH="$VGM_COMPILER_ROOT:$PYTHONPATH"`).
  - Pure-Python engines: `$VGM_COMPILER_ROOT/vgm_core/forma_engine.py`, `$VGM_COMPILER_ROOT/vgm_core/vork_engine.py`
  - Game conditioner: `$VGM_COMPILER_ROOT/tools/forma_to_game.py`
  - Self-test: `python3 "$VGM_COMPILER_ROOT/tools/test_forma_engine.py"`

---

## 1. 3-Engine Selection Matrix (When to Use What)

| Production Need | Engine | Why |
|---|---|---|
| **Hard-surface props, architectural sets, CAD accessories (buckles, clasps, lanterns, hollow pipes/flutes, threads, furniture), and high-detail rigid/modular sculptural figures** | **Forma 0.4+ → VORK 0.6+** (`studio/forma_engine.py` + `mount_forma_in_vork`) | **~20–100 ms** pure-Rust kernel for 200–600 strictly watertight parts (`WT=ok NM=0`, 100k+ faces), real boolean CSG (`box \| bevel \| cut`), `pipe()`, `solidify()`, `deform("twist"\|"curve")`, zero-GPU 4-view PNG + dimensioned SVG blueprints, and instant OpenPBR upgrade in VORK (`0.23–0.46 s/frame`). |
| **Hero animated organic puppets with vertex-color chiaroscuro (`COLOR_0`), plush `std/hair` wool curves, or path-traced shots** | **Native VORK** (`studio/vork_engine.py`) or **Hybrid Blender → VORK** (`tools/blender_to_vork.py`) | Native skeletal skinning, per-vertex painted gradients (`COLOR_0`), GPU `std/hair` wool fur, and Slang sepia/mist compositors. |
| **Skinned Blender armature puppets (`assets/`), `BVHTree` collision solving (`studio/contact.py`), voxel-remesh sculpting, Freestyle/ink outlines** | **Blender 5.3 EEVEE** (`--gpu-backend opengl`) | Millimeter `ContactLayer` mesh-clearance auditing, armature pose animation, and ink outlines. |

> **Sweet spot:** Combine them! Build crisp hard-surface props, sets, crowns, armor, buckles, instruments, and architectural framing in **Forma** (`< 100 ms`), verify `WT=ok NM=0`, and mount the multi-node `.glb` straight into **VORK** (`mount_forma_in_vork`) or **Blender** (`bpy.ops.import_scene.gltf`).

---

## 2. Proven Detail-Multiplication Patterns (Kill Every Smooth Surface)

Empirically validated on `projects/forma_lab/build_faun_forma_v2.py` (`573` parts, `109,666` faces, `96.7 ms` build, `0` WT violations):

1. **Micro-Sculpted Clay Lofts (`80×112`):** For organic heads/masks/statuary, drive multi-section `loft(..., segs=112)` with anatomical Gaussian displacement (wrinkles, orbital sockets, cheekbones, folds) + `clay_micro_ripple(x, y, z)` so grazing light catches hand-sculpted plasticine texture instead of CG smoothness; finish with `smooth(angle=85)`.
2. **Ribbed + Fluted + Twisted Curve Warps (`add_fluted_ribbed_loft`):** Build annular ridges + longitudinal flutes in a vertical `loft`, run `deform("twist", axis=z, angle=...)`, then warp along a 3D `nurbs(...)` spine via `deform("curve", ..., axis=z)`. Produces razor-sharp ram horns, carved balusters, twisted ropes, and finials in milliseconds.
3. **Open-Bottom Hollow Woven Garments (`add_hollow_pleated_skirt`):** Build the pleated loft upside-down (`rot(180,0,0) | solidify(t, offset=-1.0, open_top=true) | rot(180,0,0) | align_z0(z_bot)`), keeping any weave frequency **well below Nyquist (`weave_freq <= n_ang // 4`)** so `solidify` vertex normals never spike at the rim.
4. **Tangent-Aligned Draped Tatters (`add_tatter_fringe`):** Always orient flat hem ribbons with `tangent_ribbon_profile(theta, thickness, half_width)` so strips hug the skirt perimeter instead of jutting edge-on.
5. **Dense Golden-Angle Fur / Foliage (`add_fibonacci_tufts`):** Distribute curved tapered blades via `GOLDEN_ANGLE_RAD = 2.399963` (`u = (k + 0.5) / n`, `th = k * GOLDEN_ANGLE_RAD`) across 2–3 tonal material slots so zero bare underlying cylinder shows through.
6. **Real Forma-CAD Hero Craft Accents:** Add tactile miniature focal points using Forma's native B-rep superpowers — beveled boolean buckles (`box | bevel(all, w) | cut(box(...))`), hollow beveled reeds/barrels (`pipe(ro, ri, h) | bevel(top_rim, w)`), grooved `revolve` beads/finials, helical `sweep` leather wraps, and `torus` + `sphere`-riveted metal bands.
7. **Multi-Slot Tonal Palette → VORK OpenPBR Upgrade:** Because Forma lacks per-vertex `COLOR_0`, register **15–30 named `mat("slot", ...)` tonal shades** (e.g., dark/mid/light beard & fur, primary/alt cloth tatters, brass, oiled leather, bone, amber iris + jet pupil + emissive catchlights). Upgrade every slot via `mount_forma_in_vork(..., materials=...)` with **`use_vcol=False`** on every `VorkMaterials` skin/cloth/hair/leather preset — `mount_forma_in_vork` validates both slot names and `use_vcol=False` automatically.

---

## 3. Mandatory Preflight Gates & Gotchas

1. **Always Evaluate Under `--strict --scene`:** Use `eval_forma(script, glb_path, strict=True, scene=True)` and assert `0` non-watertight / non-manifold parts (`WT=ok NM=0`). Never leave unused temporary variables at origin in a `--scene` script (every top-level assignment exports as a glTF node!).
2. **Valid Identifiers Only:** Use `FormaScript` (`sanitize_ident`) so generated names never contain hyphens (e.g. `-5` from negative offsets) or duplicate earlier names.
3. **Combined Zero-GPU Preview Pass (`render_forma_preview`):** Multi-part assemblies intentionally overlap at joints (e.g. sleeves into shoulders, tufts into legs), so run Forma's combined 4-view PNG + SVG preview via `render_forma_preview(glb, png, svg_path=svg)` (uses `--no-strict` on `load(glb)` after strict per-part export already passed).
4. **Tuck Curve-Deformed Ends & Overlap Wrists:** `revolve | deform("curve")` produces flat end caps — tuck upper-sleeve roots inside shoulder mantles and extend forearm cuffs into palms so macro close-ups show zero shoulder fins or wrist gaps.
5. **Spatial & Macro Inspection Gate:** Include `add_clearance_query(...)` / `add_section_query(...)` for tight prop interfaces, inspect the ~300 ms zero-GPU quad preview via `read_file`, then inspect VORK `std/final` macro close-ups before final delivery.
6. **Verify Toolchain Health:** Run `python3 tools/test_forma_engine.py` (< 1 s CPU check) after any edit to `studio/forma_engine.py`.

---

## 4. 4-Engine Game-Asset Combo Pipeline (Forma → Blender → VORK → Godot 4)

Empirically refined across 5 loops on *Will's Wizard War* (`projects/wills_wizard_war/arch_lab/`):

| Stage | Engine | Role & Hard-Won Rules |
|---|---|---|
| **1. Geometry & LOD** | **Forma 0.4+** | Author strict-manifold (`WT=ok NM=0`) architecture (`loft`, `revolve \| shell`, `cut(cyl)`, `bevel`, `add_fluted_ribbed_loft`) and **elemental VFX** (hexagonal ice prisms, helical NURBS Ki ribbons, swirled flame tongues, branching 3D lightning forks, riveted boulders) in `0.5–40 ms`. Emit Hero + `decimate()` LOD0 `.glb`. |
| **2. Game Conditioning & Bake** | **Blender 5.3** (`tools/forma_to_game.py`, `--gpu-backend opengl`) | Join all Forma nodes into **1 consolidated multi-material mesh** (cuts draw calls ~8×–10×). **CRITICAL:** Always run `bmesh.ops.remove_doubles(..., dist=1e-4)` *before* decimation and baking (Forma splits vertices per face; welding cuts GPU vertex buffers ~5× and restores `len(e.link_faces)==2` so dihedral bevel highlights fire!). **CRITICAL:** Replace material slots **in-place** (`obj.data.materials[i] = new_mat`, never `.clear()` which resets every polygon's `material_index` to `0`!). Project world-scale box UVs, bake **BVH hemisphere Cavity-AO + convex bevel edge-highlight (`COLOR_0`)**, cap `metallic <= 0.62` for OpenGL 3 / `gl_compatibility`, and emit simplified Jolt collision boxes (`*_col.json`). |
| **3. Lookdev** | **VORK 0.6+** (`studio/vork_engine.py`) | Verify silhouette, carving depth, and lighting at `0.15–0.28 s/frame` (`std/final`) using `VorkSceneBuilder`'s built-in `add_studio_stage()`, `add_env_light()`, `add_sun_light()`, `add_area_light()` (`shape="rectangle"`), `add_point_light()`, and `add_box()` — never mix legacy `vork_kit` calls with `studio/vork_engine.py`! |
| **4. Target Capture** | **Godot 4.7+** (`gl_compatibility` OpenGL 3) | Verify real readability at retro `640×360` / `480×270` nearest-neighbor SubViewport with `vertex_color_use_as_albedo = true` (zero runtime SSAO cost on Vega iGPU!). **Notes:** (a) In `gl_compatibility` without sky IBL probes, cap gold/bronze `metallic <= 0.62` with warm albedo/subtle emission so metals never reflect dark cool sky tints. (b) Toggle `SubViewportContainer.stretch = false` before resizing `SubViewport.size` (eliminates resize warnings). (c) Keep close-range `OmniLight3D` emitters `>= 0.14 m` from first-person skin meshes (`energy <= 0.30`) to prevent OpenGL 3 `1/d²` clipping. (d) Under slow headless `xvfb-run` llvmpipe captures, pause `set_physics_process(false)` on single-frame peak-action snapshots so multi-tick physics catch-up doesn't decay transient animations before `frame_post_draw`. |

---

## 5. Jev-Audited Entropy Guardrails & Real-World Production Lessons

1. **CLI vs. MCP Boundary:** `inspect(topic=...)` is a `forma-mcp` tool, NOT a `forma eval` Forma-Pipe CLI function. Inspect Forma-Pipe operations from `~/.local/lib/forma/crates/forma-lang/src/lib.rs` or `forma --help`.
2. **Forma Primitive Geometry Gotchas (Catch in 50 ms Zero-GPU Preview!):**
   - `torus(major, minor)` interprets keyword args `major=`/`minor=` as **radii in meters**, NOT segment counts — for small collars/rings use `pipe(ro, ri, h, segs=12)`.
   - `cyl(r, h)` is centered on `z = 0` (`[-h/2, +h/2]`), NOT `[0, h]`.
   - `loft(...)` sections must have non-zero perimeter at every Z station (clamp `r >= 0.03` on rounded domes/beanbags).
   - `FormaScript.mat(name, "#RRGGBB", rough=..., metal=...)` accepts hex colors & short aliases directly, `FormaScript.add_loft(...)` builds watertight multi-section lofts cleanly, `F.ellipse_profile(rx, ry, n)` builds elliptical sweep profiles, `FormaEvalResult.non_manifold` aliases `non_watertight`, and `FormaScript.add_part(...)` statically catches `| trans(` typos before invoking `forma`.
   - **Zero-GPU Assembly Geometry Audit:** Call `F.audit_assembly_geometry(eval_res)` (`< 2 ms` CPU) right after `eval_forma(...)` to catch floating unanchored parts (e.g. unsupported hoods) and coplanar z-fighting wall overlaps before Blender conditioning or GPU probes.
   - **Blender Slot Collision Hygiene:** When replacing material slots in-place, always use `replace_material_slot_inplace(obj, idx, name)` in `tools/forma_to_game.py` so stale Blender materials are renamed first and `.001` suffixes never break VORK overrides.
   - **Local-Pivot Rotation & Exact Return Contract:** In Forma-Pipe, `rot(...)` rotates around world `(0,0,0)`—for angled lintels, bars, or slabs, always center `box(..., z0=-h/2)`, apply `rot(...)`, *then* `move(x, y, z)`, and verify angled-arch `rot(0, ±angle, 0)` pitch signs and non-empty boolean-cut sub-solids in the 0.3 s preview before downstream compiles. In Python, `eval_forma(script, glb_path=..., strict=True, scene=True)` takes `glb_path=` (not `out_glb=`), `SceneAnchors(name)` takes no `note=` kwarg (put `note=` on `add_anchor(...)`), and `FormaEvalResult` exposes `res.faces`, `res.non_watertight` (not `res.watertight`), and `res.raw_obs["parts"]` (not `res.parts`).
3. **Single VORK API Surface & Idempotent Packing:** Always build VORK lookdev scenes strictly through `studio.vork_engine.VorkSceneBuilder` (`add_studio_stage`, `add_env_light`, `add_sun_light`, `add_area_light`, `add_point_light`, `add_box`, `add_camera`, `mount_forma_in_vork`) and validate with `vork_check(..., shaders=True)` before rendering. `write_packed()` is idempotent across multiple stems/directories.
4. **Reusable Game Conditioner & Biome-Reactive Sharing (`tools/forma_to_game.py`):**
   - Run `tools/forma_to_game.py` via Blender 5.3 `--gpu-backend opengl` (join 1 mesh, `remove_doubles`, budget decimate, world box UVs, BVH Cavity-AO `COLOR_0`, OpenGL 3 `metallic <= 0.62` cap).
   - In Godot 4, parse tiled architectural bay GLBs **once** and share the single `Mesh` resource across all perimeter `MeshInstance3D` nodes (one GPU vertex buffer on iGPU).
   - For biome-switching hero structures, bind shared `StandardMaterial3D` slots with `vertex_color_use_as_albedo = true` (`vertex_color_is_srgb = false`) so baked BVH Cavity-AO stays intact across live material theme swaps.
5. **Photo-Matte Decals & Godot Import Cache:**
   - Key wall decals cleanly out of reference photos using local Lab distance against a large median/Gaussian-blurred wall estimate (eliminates rectangular background halos).
   - After overwriting any existing PNG/GLB in a Godot project, purge stale `.godot/imported/<file>-*` and run `godot --headless --path <proj> --import` so `ResourceLoader` never serves cached old `.ctex` files.
   - Keep close-range OpenGL 3 `OmniLight3D` nodes clear of ceilings (`>= 0.65 m`) and first-person skin (`>= 0.14 m`) to prevent `1/d²` clipping.
6. **Read-Before-Edit & Schema-First:** Always `read_file` target lines or inspect directory/JSON/SQLite schemas before calling `edit_file` or parsing new outputs (`jev-1.14.0` `DecisionEngine.assess` returns `answers[q]["choice"]` for choice questions and `answers[q]["score"]` for score questions).

---

## 6. Cross-Engine `anchors.json` Contract, Sightline Verification & Macro Architecture

For multi-module architectural sets or walking simulators spanning **Forma → VORK / Godot** (especially macro scale `50–200 m+`):

1. **Emit a Single Spatial Contract (`SceneAnchors` → `anchors.json`):** Never hand-type duplicate camera coordinates or Euler sign conversions across engines.
   - Call `anc.ingest_eval(res, mod_name, offset_forma=...)` after each `eval_forma(...)` to harvest exact `bbox_min`/`bbox_max` directly from Forma's `raw_obs["parts"]`.
   - Register structural blockers (`add_obstacle_cylinder`, `add_obstacle_box`), solve unobstructed corridors via `anc.find_clear_azimuth(...)`, register static cameras via `anc.add_vista(..., verify=True)`, and audit animated walkthrough paths via `anc.audit_trajectory(eyes, targets)` on CPU before GPU probes (catches doorway jamb / pillar occlusions in milliseconds). `anc.add_anchor(..., note=...)` supports optional provenance notes.
   - Save `anchors.json` into the Godot project (`res://assets/anchors.json`) and load vistas dynamically via `JSON.parse_string(...)` in GDScript.
2. **Macro-Scale Godot 4 OpenGL3 Walking-Sim Defaults:**
   - Anchor HUD overlays to **`PRESET_BOTTOM_LEFT`** so vertical towers, crowns, and overhead vaults stay unobstructed.
   - Enable `SHADOW_PARALLEL_4_SPLITS` + `directional_shadow_blend_splits = true` with extended `directional_shadow_max_distance` (`>= 400 m`) on vast ground planes (`>= 2,000 m`) to prevent cascade seams.
3. **Literature / Primary-Text Specification Compiler:** When authoring architecture from literary or historical texts, treat the source (e.g., EPUB/book corpus) as a codebase (`OPF spine -> SQLite FTS5 -> jev-1.14.0` cached scoring -> typed `blueprint.json` with extracted dimensions, motifs, and citations) before writing Forma geometry.

---

## 7. Zero-Blender Rigid Conditioning via `studio/vgm_engine.py` (`tools/vgm/vgm_forge`)

For rigid architectural complexes, monograph ruins, and real-time Godot 4.7 / VORK game environments, prefer the fast C++20 `studio/vgm_engine.py` path over headless Blender `tools/forma_to_game.py` (keeping headless Blender available whenever custom UV unwrapping, organic sculpting, or `.blend` edits are needed):

1. **Pure-C++ Welding & Broken-$P_1$ Crease Preservation:** Feed Forma split-vertex meshes into `VGM.compile_vgm_dag(..., mode="broken", weld_eps=1e-4, crease_deg=30.0)` to weld vertices (`~6×` reduction, zero Blender), build a zero-tear Macro-Cluster DAG (`delta_open_edges <= 0`), and decimate up to `-95%` at **`0.000°` normal RMSE** across 90° architectural arrises (whereas naive Continuous-$P_1$ melts corners at `25°` RMSE).
2. **Exact Analytical Jolt Colliders & Plinth Skirts:** Emit analytical `BoxShape3D`/`CylinderShape3D` collider JSON directly from `FormaScript` dimensions (zero jagged convex hulls on decks/stairs). Seat architectural structures onto sloped 2.5D LiDAR terrain with a sub-grade plinth skirt (`>= 1.5 m` below local `z_min`) paired with `VGM.make_sunken_clip_shader_gdshader()` for pixel-exact sunken-court threshold clipping.
3. **Indexed GLBs & `MultiMesh` Cutoff:** Export via `VGM.export_indexed_glb(...)` (`~3.5×` smaller GPU vertex buffers), and keep repeating modular craft/props (`R = N*T/(T_unique + N) > 4`) as `< 150 KB` Layer 3 `MultiMeshInstance3D` archetypes rather than baking them into Layer 1/2 DAGs. Verify with `python3 tools/test_vgm_engine.py`.
