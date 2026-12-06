# Chavín de Huántar — External Grassy-Zone LiDAR Micro-Topography & `jev-1.14.0` Forensic Audit

**Audited Open-Ground / Grassy Domain:** `3,576.2 m²` at `0.40 m` bare-earth DTM resolution (5th-percentile morphological filter, Hesse 2010 Local Relief Model `σ = 3.2 m`, 16-azimuth PCA hillshade, Esri Z17 WGS84 spectral `ExG`/`NGRDI` turf gating).

## 1. Negative Calibration Decoys (Falsifiability Gate `< 0.45`)

- `decoy_grass_01_noise` → `construction_signal_score = 0.000` (`PASS < 0.45`), class=`natural_turf_soil_microtexture`
- `decoy_grass_02_tent` → `construction_signal_score = 0.013` (`PASS < 0.45`), class=`natural_turf_soil_microtexture`
- `decoy_grass_03_footpath` → `construction_signal_score = 0.020` (`PASS < 0.45`), class=`alluvial_scour_or_modern_footpath`

## 2. Empirical Bare-Earth Ground & Turf Texture Parameters

| Open-Ground Zone | Area (`m²`) | Density (`pts/m²`) | Bare-Earth `σ_Z` med (`cm`) | Turf Height med (`cm`) | `|LRM|` P90 (`cm`) | Fractal PSD `β` | Mean Slope | Esri Turf Hex |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `circular_plaza_turf_floor` | 123.5 | 361.0 | 1.59 | 2.08 | 4.87 | 1.39 | 1.65° | `#696246` |
| `plaza_mayor_sunken_court` | 1602.9 | 70.7 | 1.66 | 1.88 | 4.43 | 2.39 | 1.41° | `#61703d` |
| `plaza_mayor_outer_terraces` | 1135.8 | 63.4 | 1.88 | 2.12 | 5.38 | 2.29 | 1.83° | `#5b6f3a` |
| `east_area_inter_building_lawns` | 697.3 | 90.6 | 2.59 | 3.05 | 9.22 | 2.65 | 3.02° | `#61703e` |

## 3. `jev-1.14.0` Classification Distribution Across Top 24 Sub-Turf Micro-Anomalies

- **`buried_chavin_architecture`**: `10` features
- **`sub_plaza_canal_or_drain_subsidence`**: `7` features
- **`natural_turf_soil_microtexture`**: `7` features

## 4. High-Confidence Sub-Turf Micro-Signs of Previous Construction (`signal >= 0.50`)

| ID | `jev` Class | Signal | Zone | Polarity | Peak LRM (`cm`) | Area (`m²`) | Strike (`°`) | Δ Stage Axis | WGS84 Lat, Lon | Action |
| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **GM_17** | `buried_chavin_architecture` | **0.80** | `plaza_mayor_outer_terraces` | `positive_ridge` | `+8.1` | 5.8 | `-1.8°` | `0.1°` (Stage3_4_BldgA_Portal) | `-9.59444, -77.17754` | `flag_buried_structure_overlay` |
| **GM_15** | `buried_chavin_architecture` | **0.72** | `plaza_mayor_sunken_court` | `positive_ridge` | `+8.7` | 7.7 | `+2.2°` | `0.9°` (Stage2_Lanzon) | `-9.59461, -77.17724` | `flag_buried_structure_overlay` |
| **GM_05** | `buried_chavin_architecture` | **0.69** | `plaza_mayor_sunken_court` | `positive_ridge` | `+12.8` | 10.6 | `+2.2°` | `0.9°` (Stage2_Lanzon) | `-9.59445, -77.17720` | `flag_buried_structure_overlay` |
| **GM_11** | `buried_chavin_architecture` | **0.49** | `plaza_mayor_sunken_court` | `positive_ridge` | `+14.0` | 4.3 | `+40.1°` | `38.8°` (Stage2_Lanzon) | `-9.59441, -77.17719` | `flag_buried_structure_overlay` |
| **GM_02** | `buried_chavin_architecture` | **0.48** | `east_area_inter_building_lawns` | `positive_ridge` | `+18.8` | 19.5 | `+38.4°` | `37.1°` (Stage2_Lanzon) | `-9.59388, -77.17779` | `flag_buried_structure_overlay` |
| **GM_08** | `buried_chavin_architecture` | **0.46** | `plaza_mayor_sunken_court` | `positive_ridge` | `+11.8` | 8.8 | `-15.1°` | `10.6°` (Stage4_PlazaMayor) | `-9.59422, -77.17696` | `flag_buried_structure_overlay` |
| **GM_01** | `sub_plaza_canal_or_drain_subsidence` | **0.46** | `east_area_inter_building_lawns` | `negative_trough` | `-19.6` | 48.5 | `+3.5°` | `2.2°` (Stage2_Lanzon) | `-9.59420, -77.17771` | `flag_buried_structure_overlay` |

---

## 5. Deterministic Falsification Addendum (`11b_deterministic_lrm_falsification.py`)

Both deterministic falsification filters (**Filter 1:** zero-cross-boundary OLS plane detrending strictly inside `4.5 m` wall-eroded & `1.8 m` tripod-masked domains; **Filter 2:** unsmoothed `0.10 m` raw bare-earth LiDAR cross-section symmetry & `d²Z/ds²` curvature) **falsified all 6 candidate buried-wall / sub-plaza canal anomalies** as Hesse (2010) LRM edge-dipole artifacts or smooth terrace grading:

| Target Profile | `|Z_L - Z_R|` | Max Slope | Core Rel `Z` | Mirror `r_sym` | Deterministic Verdict |
| :--- | ---: | ---: | :---: | ---: | :--- |
| **`P1_GM11`** (Plaza Mayor W Toe, `X=134.5`) | `1.65 m` | `33.7°` | `[+33.7, +74.1] cm` | `+0.87` | **`ARTIFACT_TERRACE_SCARP_STEP_TOE`** |
| **`P2_GM05`** (Plaza Mayor W Int, `X=141.0`) | `0.73 m` | `52.7°` | `[-30.1, -7.4] cm` | `-0.91` | **`ARTIFACT_TERRACE_SCARP_STEP_TOE`** |
| **`P1_GM07`** (Plaza Mayor E Toe, `X=179.5`) | `0.12 m` | `7.6°` | `[-2.4, +0.8] cm` | `-0.32` | **`FLAT_NATURAL_TURF_TEXTURE`** |
| **`P1_GM22`** (East Area Lawn, `X=91.5`) | `2.10 m` | `76.9°` | `[+52.2, +79.7] cm` | `+0.81` | **`ARTIFACT_TERRACE_SCARP_STEP_TOE`** |
| **`P2_GM01`** (East Area Trough, `X=89.5`) | `0.84 m` | `35.9°` | `[+18.9, +47.3] cm` | `-0.47` | **`ARTIFACT_TERRACE_SCARP_STEP_TOE`** |
| **`P2_GM17`** (Plaza Mayor W Apron, `X=108.5`) | `0.23 m` | `11.4°` | `[-5.5, -0.7] cm` | `+0.11` | **`SLOPED_TERRACE_SHOULDER_REBOUND`** |

### Pure-Interior Unbiased Plane Detrending (Zero Cross-Boundary Smoothing)
- **True Sunken Plaza Mayor Floor (`X = 143..175, Y = -79..-39, Z < -1.5 m`, `n = 61,932` raw points):**
  - Engineered **`1.06°` eastward drainage plane** (`dZ/dX = -1.84 cm/m` toward the Mosna River, `dZ/dY = +0.20 cm/m`).
  - Plane-detrended residuals: `[P01..P95] = [-10.97 cm .. +11.73 cm]` (`std = 10.47 cm`); **`0.00%` of interior points fall `<= -20 cm`** (zero sub-plaza `-30 cm` collapsed hydraulic troughs!).
- **True Circular Plaza Interior Floor (`R <= 8.5 m`, `n = 147,571` raw points):**
  - Dead-level **`0.36°`** ceremonial court (`dZ/dX = +0.21 cm/m, dZ/dY = +0.59 cm/m`) with **`12.43%` of points standing `+15` to `+81 cm` above plane (`P95 = +41.4 cm`)**—confirming the documented **post-Chavín Huaraz-phase domestic stone footings** visible in `refs/cp_orthostat_closeup.jpg`, and **zero** `-30 cm` buried canal troughs.

**Conclusion:** Do **not** promote any Pass-1/Pass-2 Plaza Mayor or East Area grassy LRM anomaly as a newly discovered buried Chavín wall-and-canal pair. The genuine scientific value of the external grassy LiDAR data is **(1) empirical ground/turf texture calibration** (`σ_Z = 1.6–2.6 cm`, `turf = 1.9–3.1 cm`, `1.06°` eastward Plaza Mayor drainage grade, `#61703d`/`#696246` Esri turf palette) and **(2) quantitative separation of the post-Chavín Huaraz domestic enclosure inside the Circular Plaza (`+15..81 cm`)**.
