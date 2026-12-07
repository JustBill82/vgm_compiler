---
name: vgm-pixel-canvas-unfolding
description: >-
  Runbook for compiling real-world photographs and illustrated characters into
  unified 2.5D HD-2D BGR555 Z-space scenes, running Q1-Q5 granularity/quality
  Pareto audits, generating game-ready 2D RGBA sprite-sheet blocks, and encoding
  Discord-ready MP4 previews via vgm_core/pixel_canvas.py and libvgm2_native.so.
---

# VGM Pixel Canvas Unfolding & 2D Sprite-Block Runbook (`v1.4.0+`)

Use this runbook when building 2.5D HD-2D Z-space video proofs, auditing compile/render
granularity (`Q1–Q5`), or synthesizing multi-frame 2D animation sprite sheets from base artwork.

## 1. Unified 2.5D HD-2D Compilation Pipeline (Zero Ad-Hoc C++ Needed)

1. **Normalize Real-World Photos Before Quantizing (Avoid Catastrophic Saturation):**
   - Run C++20 `PC.flatten_photo_for_pixel_art(rgb, radius=3..5, eps=0.015..0.022, passes=1..2, sat_scale=0.86..0.90, sat_cap=0.66..0.74)` to flatten foliage/brick/gravel micro-chatter while keeping architectural & silhouette edges sharp.
   - Quantize via `PC.build_bgr555_fidelity_ladder(..., photo_safe=True)` (`0` off-palette BGR555 pixels; uses C++20 contraction, 15-bit BGR555 histogram median-cut, and 32 KB L1D LUT).
   - For illustrated hero sprites, keep `bimodal_snap=0.35` so 1–2 px white eye glints stay crisp.
2. **Physical Z-Space Expansion & Multi-Plane Stratification:**
   - Call `PC.classify_sky_apertures(rgb)` **before** local-contrast foliage/canopy depth synthesis so blue sky pockets peeking through dark boughs stay pinned at `Z_far` (never invert to near depth) while textured blue-shaded stone stays on terrain.
   - Smooth continuous terrain with `PC.smooth_world_depth_seams(...)` and inpaint behind foreground occluders (boughs, moving heroes) via `PC.inpaint_occluded_carrier(...)`.
   - Emit atoms via C++20 `PC.emit_structure_adaptive_atoms(..., emit_cliff_backdrop=True, depth_cliff_thresh_m=3.5, depth_cliff_lip_scale=0.28..0.34)` to automatically seal grazing receding walls (e.g., brick canyons) without creating perimeter side-curtains.
3. **3D Volumetric Actors & Multi-Asset Composition:**
   - Visually inspect hero ROI masks first (crop away neighboring characters/UI text; fill enclosed dark beards/pupils via border BFS; strip ground cast shadows below feet).
   - Extrude with `PC.synthesize_silhouette_relief_depth(rgb, mask, poisson_iters=48)` into a **3-layer volumetric cloud** (`ly = -thick, 0, +thick`—front lit, airtight core, shaded back) so `90°` angles during `360°` spins never split open.
   - Project world `(wx, wy, wz)` to `VgmAdaptiveAtom` ray coords via `z_m = wy - ref_cam_y`, `u0 = cx + (wx / z_m) * fx`, `v0 = cy - (wz / z_m) * fx`, and concatenate `[world_atoms, shadow_atoms, hero_atoms, fx_atoms]` into a single `PC.render_atom_field_rgb24(...)` call.

## 2. Camera, FX & Anti-Artifact Gotchas

- **Pitch Sign Convention:** In `render_atom_field_rgb24`, `pitch_deg > 0` raises `cam_z` and tilts the camera **downward**; use `pitch_deg < 0` to look **upward** toward cliff crests or levitating actors.
- **Zero Border Voids / Zero Shoebox Walls:** Use `PC.inscribed_orbit_zoom_3d(yaw, pitch, fov_h, aspect, z_near_m, z_far_m, ref_cam_y=...)` (keep practical Z-relief within `~3.5–4.5×` of `z_near` so zoom stays in `[1.05..1.38]`).
- **Near-Camera Energy Domes / Flashes:** Never expand sparse atom spheres into `near_z` (causes `64×64` checkerboard porosity, hero Z-bisection, and `p99` fill-rate spikes). Use the built-in C++20 analytic Z-buffered ray-sphere dome (`flash_dome_radius_m`, `flash_engulf_t`, `sing_uvz`, `max_splat_half_px=12.0`).
- **Particle Granularity & Distribution:** Clamp procedural spark/splash/ember sizes with `PC.clamp_particle_half_px(..., min_px=0.9, max_px=2.3)`. Use independent irrational low-discrepancy bases (golden/plastic/R3 constants—never identical golden multiples or rational `% 1.0`) to prevent 1D ribbon collapse or horizontal banding; place >90% of opaque Z-buffered aura plumes behind the hero's midplane.
- **HUD Readability:** Keep `hud_text` concise (`<= 52` chars on `960–1024 px` canvases) so `fit_bitmap_label` selects `scale=2`.

## 3. Game-Ready 2D Animation Sprite-Block Workflow (e.g., `8×4 = 32` Frames)

When asked for an *N-image 2D block for creating animations*:
1. Segment the character into overlapping 2D hierarchical parts (head, torso, left/right arms, left/right upper thighs & lower shins/feet with `1–2 px` joint overlap).
2. Render each uniform cell onto transparent RGBA using **exact 2D inverse affine nearest-neighbor resampling** (zero holes at any limb angle), apply a crisp `1 px` dark outer silhouette pass, lock a consistent foot anchor `(anchor_x, anchor_y)` with generous top headroom for jump apexes, and upscale cleanly (`2×` nearest-neighbor).
3. Deliver four matched artifacts:
   - `*_rgba.png`: clean transparent sprite sheet (zero grid lines or text, ready for Godot `Sprite2D` `hframes`/`vframes`, Unity, or Aseprite),
   - `*_preview.png`: annotated checkerboard reference with frame numbers & row labels,
   - `*_meta.json`: cell size, grid dimensions, foot anchor, and clip frame ranges/FPS,
   - `*_playback_discord.mp4`: live loop sliced directly back out of `*_rgba.png` to prove zero foot jitter.

## 4. Verification & Discord Delivery Gates

1. **Granularity & Quality Audit (`Q1–Q5`):** Run `PC.evaluate_compilation_granularity_and_quality(ref_rgb, rendered_0deg, atoms, oblique_frames=..., bg_rgb=audit_sentinel_bg)` using an out-of-gamut dark sentinel `bg_rgb` (never matching real sky color) and verify `Q1 >= 0.90`, `Q2` monotonic + `<= 1.15 px/atom`, `Q3 < 0.05%`, `Q4` `0%` curtains, `0` off-palette BGR555 pixels.
2. **Engine Regression Suite (29/29 Gates):**
   ```bash
   make -C /home/bill/Documents/Projects/vgm_compiler all && \
   python3 /home/bill/Documents/Projects/vgm_compiler/tools/test_pixel_canvas.py && \
   make -C /home/bill/Documents/Projects/vgm_compiler test && \
   make -C /home/bill/Documents/Projects/vgm_compiler test_engine
   ```
3. **Discord Companion MP4 (`< 8 MB`):** Encode 2-pass `libx264 -preset slow -pix_fmt yuv420p -movflags +faststart` targeting `~6.8–7.4 MB` (`br_k = int(target_mb * 8192 * 0.96 / duration_s)`).
