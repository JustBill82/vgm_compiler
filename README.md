# VGM Compiler

Standalone **Three-Layer Virtual Geometry Macro-DAG (`VGM` / `VGM2`) compiler**, **out-of-core C++20/OpenMP LiDAR → TSDF meshers**, **native Godot 4.7 GDExtension streamer**, **Archaeological LiDAR Detection & Falsification Engine**, and **[Forma](https://github.com/wrong-nebula/forma) 0.4+ / [vork](https://pypi.org/project/vork/) 0.6+ engine wrappers**.

> This sort of grew out of endless agent iterations when building a stop-motion Blender studio for my son and stop-motion book illustration out of Blender for my wife, which led towards building 3D shooters for my son out of historical paintings, which led to compiling large datasets for more accurate generation, to throwing entire LiDAR datasets at Forma. Big thanks to [ericflo/webgpu-virtual-mesh](https://github.com/ericflo/webgpu-virtual-mesh) and [wrong-nebula/forma](https://github.com/wrong-nebula/forma) for high-speed compiling and near-instant data visualization.

## Quickstart

### Requirements
- Linux x86_64 with `g++` (C++20 + OpenMP)
- Python 3.11+ and `numpy`
- Optional: [Godot 4.7](https://godotengine.org/) (for `libvgm2_native.so` live streaming), [Forma 0.4+](https://github.com/wrong-nebula/forma) (for Layer 2/3 pure-Rust CSG), [vork 0.6+](https://pypi.org/project/vork/) (for optional GPU path-traced lookdev), and Blender (for `tools/forma_to_game.py`)

### Build & Test

```bash
make all
python3 tools/test_vgm_engine.py
```

`make all` compiles the four zero-dependency C++20 targets under `tools/vgm/`:
- `tools/vgm/vgm_forge` — Alternating-boundary Macro-Cluster DAG & Broken-P1 Hammer-Stroud FEM L2 normal/cavity compiler (`delta_open_edges <= 0`, `0.000°` sharp-arris RMSE, dyadic `float64→int15` large-world spatial lattice, `<0.1 ms` CPU DAG cut evaluator, local `--phys-bubble` cuts).
- `tools/vgm/las_to_tsdf` — Out-of-core LAS 1.2 → Curless-Levoy tangent-plane TSDF Marching Cubes mesher with cave-air sign sealing.
- `tools/vgm/ray_tsdf` — Out-of-core posed multi-station (`VRP1`) ray-carved Curless-Levoy TSDF mesher with range weighting, asymmetric behind-surface thickness for thin walls, free-space ray carving, and unified outward-into-air winding for open exteriors and interior galleries.
- `tools/vgm/libvgm2_native.so` — Portable (`-O3 -fPIC -fvisibility=hidden`, no `-march=native`) Godot 4.7 GDExtension providing bounds-checked `mmap` VGM2 loading, crack-free residency-aware CSR DAG cuts, 6-plane frustum culling, indexed `decode_cluster`, and bounded LRU eviction.

> **Godot ABI Note:** `tools/vgm/vgm2_godot_ext.cpp` targets Linux x86_64 Godot 4.7 opaque builtin struct layouts via `tools/vgm/gdextension_interface.h`.

## Architecture

- **`vgm_core/`** — Pure-Python/NumPy subject-agnostic engine wrappers (zero `bpy` dependency):
  - `vgm_engine.py` — Three-Layer VGM/VGM2 Macro-DAG & LiDAR/TSDF ingest bridge (`ingest_tls_tsdf`, `ingest_25d_heightfield_vmh1`, `compile_vgm_dag`, `audit_thin_wall_preflight`, `export_indexed_glb`, `make_sunken_clip_shader_gdshader`, `make_nested_volume_clip_shader_gdshader`, `make_epistemic_organic_gdshader`, `extract_tubular_and_foliage_organics`).
  - `forma_engine.py` — Wrapper for [Forma](https://github.com/wrong-nebula/forma) 0.4+ (pure-Rust polyhedral B-rep/CSG): strict-manifold evaluator (`WT=ok NM=0`), `SceneAnchors` sightline auditor, zero-GPU 4-view previewer, and Forma→vork OpenPBR mounting bridge.
  - `vork_engine.py` — Wrapper for headless [vork](https://pypi.org/project/vork/) 0.6+ path-tracing (`VorkSceneBuilder`, `VorkMaterials`, `write_packed`, `add_instanced_mesh`, `dual_emitter_mesh`, `vork_check`, `audit_vork_framing`, inline Slang compositors).
- **`tools/`** — Native C++20/OpenMP kernel, game-conditioning CLI, and verification suites:
  - `tools/vgm/` — `vgm_forge.cpp`, `las_to_tsdf.cpp`, `ray_tsdf.cpp`, `vgm2_godot_ext.cpp`, and `gdextension_interface.h`.
  - `tools/forma_to_game.py` — Forma-to-Godot conditioning pipeline (weld, budget decimate, OpenGL3 metallic cap, world box UVs, BVH Cavity-AO bake, AABB colliders).
  - `tools/test_vgm_engine.py`, `tools/test_forma_engine.py`, `tools/test_vork_engine.py` — Automated invariant and integration test suites.
- **`projects/`** — Downstream LiDAR, VGM2, and Godot 4.7 world pipelines (source scripts only; raw scans, corpora, and compiled binary assets are gitignored):
  - `projects/maya_lidar/` — Archaeological Bare-Earth LiDAR Detection & Falsification Engine (`engine/`, `scripts/`, `tools/`). Unverified candidate dossiers, coordinates, and site-specific verification subprojects (`results/`, `verify/`, `subprojects/`) are intentionally excluded from version control to prevent looting risk.
  - `projects/Cave_Systems/` — Archaeological TLS/LiDAR reconstruction pipelines & Godot twins (`chavin_de_huantar`, `skull_cave`, `qin_tomb`, `balcony_house_az9d_mx47`, `zenodo_mine_tunnel`).
  - `projects/house_of_usher_vgm/` — Literary-to-VGM2 10-room Gothic manor + `data_footprint/` + Godot live streamer.
  - `projects/lovecraft_cyclopean/` — Lovecraft Cyclopean architecture generators + Godot walkers.
- **`docs/reports/`** — VGM2 hardening and epistemic organic cleanup audit reports.

## Verification

```bash
# Core C++20 compiler, TSDF, and GDExtension ABI suite (11 tests, no external tools required)
make test

# Optional: Forma 0.4+ wrapper suite (requires `forma` in PATH)
python3 tools/test_forma_engine.py

# Optional: vork 0.6+ wrapper suite (requires `vork` installed)
python3 tools/test_vork_engine.py
```

## Attribution & Data Origins

See [`NOTICE`](NOTICE) for full notices.

### Software & Algorithms
- **[`ericflo/webgpu-virtual-mesh`](https://github.com/ericflo/webgpu-virtual-mesh)** (Eric Florenzano, **Apache License 2.0**) — Portions of the Macro-Cluster DAG architecture and virtual-geometry concepts in `tools/vgm/vgm_forge.cpp` adapt and extend this work.
- **[Forma](https://github.com/wrong-nebula/forma)** (Copyright © 2026 wrong-nebula, **MIT License**) — External pure-Rust headless 3D polyhedral B-rep/CSG modeling engine (`forma 0.4+`) integrated via `vgm_core/forma_engine.py` and `tools/forma_to_game.py` (installed separately; not vendored).
- **[vork](https://pypi.org/project/vork/)** (Copyright © 2026 Nullframe, Inc., **vork Preview License** — source-available) — Optional external GPU path-tracing engine integrated via `vgm_core/vork_engine.py` (installed separately; not vendored).
- **[Hermes-Jev](https://github.com/keeltrace/hermes-jev)** (Copyright © 2026 Hermes-Jev contributors, **MIT License**) & **TypeSafe AI Jev** (`jev-1.14.0`) — Optional bounded System One decision runtime (`hermes_jev`) used by downstream primary-source corpus miners, literature spatial-graph extractors, and forensic audit scripts under `projects/` (installed separately; not vendored).
- **[Godot Engine](https://godotengine.org/) `gdextension_interface.h`** (Copyright © 2014–present Godot Engine contributors; 2007–2014 Juan Linietsky, Ariel Manzur, **MIT License**) — Included in `tools/vgm/gdextension_interface.h`.
- **[Paul Bourke — Polygonising a scalar field](https://paulbourke.net/geometry/polygonise/)** — Classic Marching Cubes `EDGE_TABLE` and `TRI_TABLE` lookup tables used in `tools/vgm/las_to_tsdf.cpp` and `tools/vgm/ray_tsdf.cpp`.

### LiDAR, TLS & Geospatial Datasets Used to Tune & Validate the Compiler
Raw scans and non-commercial data are **not redistributed** in this repository. The kernels and pipelines were tuned and benchmarked against the following upstream datasets:

| Site / Dataset | Source & DOI / URL | License | Used For |
|---|---|---|---|
| **Skull Cave TLS** (Lava Beds National Monument, NASA TubeX, Whelley et al. 2021) | Riegl VZ-400 point cloud · [doi:10.13016/oxyt-vg4c](https://doi.org/10.13016/oxyt-vg4c) ([DRUM](https://drum.lib.umd.edu/items/82fd3f60-f0a5-4df6-82ef-34d2aede4aed)) | US Public Domain | `las_to_tsdf.cpp`, Skull Cave A/B/C DAG invariants & zero-tear verification |
| **Skull Cave / Lava Beds Airborne LiDAR** (`CA23_Williams` / `OT.102024.32610.1`) | OpenTopography · [doi:10.5069/G9ST7N19](https://doi.org/10.5069/G9ST7N19) ([Metadata](https://portal.opentopography.org/datasetMetadata?otCollectionID=OT.102024.32610.1)) | CC-BY-4.0 | 2.5D heightfield ingest & surface/subsurface hybrid twins |
| **Chavín de Huántar TLS** (Lanzón Gallery, Canals & Plazas) | OpenHeritage3D / CyArk · [doi:10.26301/w54r-pb82](https://doi.org/10.26301/w54r-pb82) ([Project](https://openheritage3d.org/project.php?id=w54r-pb82)) | CC-BY-NC-SA *(not redistributed)* | `ray_tsdf.cpp` posed ray-carving, `libvgm2_native.so` streaming, epistemic shader |
| **Balcony House TLS** (Mesa Verde National Park, Z+F 5010C) | OpenHeritage3D / CyArk · [doi:10.26301/az9d-mx47](https://doi.org/10.26301/az9d-mx47) ([Project](https://openheritage3d.org/project.php?id=az9d-mx47)) | CC-BY-NC-SA *(not redistributed)* | Thin-wall preflight (`<= 0.50 m`) & tubular viga/foliage extraction |
| **Subterranean Mine Tunnel Benchmark** | Zenodo · [doi:10.5281/zenodo.18835599](https://doi.org/10.5281/zenodo.18835599) | CC-BY-4.0 | Subterranean tunnel meshing & multi-LOD benchmark |
| **Maya Lowlands Bare-Earth LiDAR** | OpenTopography `MX19_Inomata` (Aguada Fénix, Pomona, Moral-Reforma), NASA Goddard G-LiHT (`MX13E_Britton` / `MX13W_Britton`), INEGI 1:10,000 5 m *Terreno*, Copernicus GLO-30, UMD Hansen GFC-2024-v1.12, OpenStreetMap | Respective open/public data licenses | Bare-earth morphological detection, resolution scaling & falsification bounds |

## License

Licensed under the **Apache License, Version 2.0** — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
