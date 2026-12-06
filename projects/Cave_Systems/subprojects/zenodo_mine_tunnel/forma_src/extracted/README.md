

# UWB Measurements and 3D Model of a Mine Tunnel

This repository provides a multimodal dataset collected in an underground mine tunnel to support measurement-driven and simulation-driven research on radio propagation for communication, sensing, and localization in harsh, irregular tunnel geometries.

The dataset contains three complementary components:
1) A LiDAR-derived 3D environment description (point cloud and polygon meshes)
2) UWB channel measurement records (complex CIR samples and receiver-reported metrics at defined TX/RX locations)
3) Deterministic ray tracing simulation setup and outputs (geometry, materials, and propagation results)

## Repository structure

### Environment_Data
3D description of the mine tunnel segment.
- `PointCloud/`
  LiDAR point cloud of the tunnel segment (`.ply`)
- `PolygonMesh/`
  Polygon mesh models (`.stl`) at multiple fidelities for digital-twin reconstruction and deterministic simulation

### UWB_Measurements

UWB measurement dataset recorded at multiple receiver locations.
- `Figures`
   Figures of UWB node positions durring experiment campaign
- `RX_{i}/`
  LoS receiver location folders (each contains multiple `.csv` files for different UWB configurations)
- `RX_N1/`, `RX_N2/`
  NLoS receiver location folders
- Each `.csv` file contains 200 repeated measurements for a fixed TX/RX placement and a fixed UWB configuration, including:
  timestamps, TX/RX metadata, DS-TWR range estimates, complex CIR samples, and receiver-reported diagnostics/metrics

### RT_Simulations
Ray tracing setup and simulation outputs based on the provided 3D meshes.
- `RayTracing_EnvironmentModel/`
  Simulation environment model files (including the engine-ready model)
- `RayTracing_MaterialProperties/`
  Electromagnetic material definitions used in simulations
- `Propagation_Data/`
  - `PathLoss/` simulated link-level path loss results (`.csv`)
  - `AllRay_PropData/` per-link detailed ray-level outputs (`.mat`)

### Usage_Examples
Minimal scripts and examples showing how to load and use the environment data, UWB measurements, and ray tracing outputs.


## Licence

This work is licensed under a Creative Commons Attribution 4.0 International License.

## Funding

This research was founded by the Slovenian Research And Innovation Agency (ARIS) grants no. J2-4461, P2-0016, and PR-12348. Raw environmental data were acquired in cooperation with the Development Centre of the Heart of Slovenia, supported by the MINE TOUR project under the INTERREG V-A Slovenia–Croatia cross-border cooperation programme.
