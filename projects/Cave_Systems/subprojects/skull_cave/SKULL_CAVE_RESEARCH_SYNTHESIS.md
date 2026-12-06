# Skull Cave — Grounded Scientific & Geophysical Research Synthesis

**Subproject:** `projects/Cave_Systems/subprojects/skull_cave`  
**Site:** Skull Cave, Lava Beds National Monument (LBNM), Modoc Plateau, Northern California (`41.7314°N, 121.5107°W`, UTM Zone 10N `EPSG:32610`: `623859.2 E, 4621026.2 N`)  
**Pipeline Engines:** `jev-1.14.0` (two-pass corpus miner + material/zone formalizer) + `grounded-citations` verbatim evidence ledger (`skull_cave_citations.json`)

---

## 1. Executive Summary & Critical Orientation Correction

Skull Cave is a multi-level volcanic lava tube segment belonging to a `36 ± 16 ka`, `16 km`-long basaltic lava-tube complex originating from Modoc Crater / Mammoth Crater on the northern flank of Medicine Lake Volcano.[6]

The cave entrance opens at the eastern end of a dramatic collapse trench measuring `460 ft` (`~140 m`, or `~137 m` per TubeX portal) long and `100 ft` (`~30.5 m`) wide.[3][6]

From this western portal, the massive upper lava tube extends **eastward** for approximately `480 ft` (`~146 m`) to a blunt semicircular terminal wall, forming an intact surveyed segment roughly `180 m` in length located between two collapsed trenches.[2][3]

> **Critical Correction from v1 Prototype:** The initial v1 blockout (`01_build_skull_cave_hybrid.py`) erroneously oriented Skull Cave along a south-to-north axis using only a single airborne LiDAR tile truncated `26 m` south of the portal.[5]
> Primary USGS geological surveys and TubeX Riegl VZ-400 cross-sections confirm that the collapse trench and upper tube run **west-to-east**, while the lower ice-floored level extends **westward beneath the upper level**.[1][3][6]

---

## 2. Primary Morphological & Lithological Ground Truth

### 2.1 Surface Collapse Trenches & Regional Basalt Plain
The surrounding Modoc basalt plain sits near `~1,388.8 m` NAVD88 in the NCALM/OpenTopography `OT.102024.32610.1` (`21.84 pts/m²`) airborne LiDAR survey.[5]

Skull Cave's portal opens at the eastern end of the `460 ft × 100 ft` west collapse trench skirting the south side of Schonchin Butte.[3][6]

East of the intact `~180 m` segment lies a second collapse pit that is more than twice the width of Skull Cave and other collapsed trenches along the complex.[2]

### 2.2 Upper Level Basalt Vault
The upper level is a cavernous volcanic tunnel measuring `60–80 ft` (`18.3–24.4 m`) wide and `30–65 ft` (`9.1–19.8 m`) high, making it the widest tube examined in the NASA TubeX LBNM campaign.[2][3]

Quantitative 10-cm Riegl VZ-400 terrestrial LiDAR cross-sections reported in Bell et al. (2022, Table 2) establish a **median width of `21.2 m`** (`10.6 m` half-width), a **median height of `15.0 m`** (`7.5 m` half-height), a **median effective radius of `9.1 m`**, and a remarkably thin **median basalt roof overburden of `4.2 m`** (`r/t = 2.17`), reaching a maximum depth from ground surface to ceiling of approximately `36 m`.[2]

Unmigrated `100 MHz` GPR Line 74 records a ceiling-to-floor two-way travel time of `110 ns`, corresponding to `16.5 m` in close agreement with the LiDAR-mapped cavity height.[1]

Because the upper tube suffered extensive post-drainage roof and floor collapse, its floor is mantled by huge angular basalt breakdown blocks, leaving the original tube floor visible only at the top of a `25 ft` frozen lava-fall cascade in the southwest/east connector corner.[3]

### 2.3 Connecting Pit, Twin Balconies & Lower Ice Chamber
At `480 ft` (`146 m`) east of the portal, the upper tube ends abruptly at a semicircular wall where molten lava broke downward into the lower level.[3]

Descending via the connecting pit and stairs reveals two prominent lava-drainage balconies: an upper balcony situated `32 ft` (`9.75 m`) above the ice floor with an overhanging natural lava bridge, and a lower balcony extending `60 ft` upstream before filling to its roof.[3]

The stacked lower level plunges nearly `45 m` below the basalt plain surface and extends westward beneath the upper tube for `400 ft` (`122 m`) of accessible passage (`20–35 ft` wide, `10–45 ft` high).[1][3][6]

Acting as a dense cold-air gravity trap, its lower rooms are sealed by a flat perennial subterranean ice floor.[1][6]

Critically for realistic PBR lookdev, Waters et al. (1990) document that Skull Cave's ice floors are noticeably stained with **red dust and silt** washed in from massive south-wall slides of unconsolidated Schonchin red tuff, scoria, and volcanic breccia during spring snowmelt, while emerging seepage springs freeze into **glistening ice sheets encasing the red slides and downstream cinder-block collapse**.[3]

### 2.4 Upstream "Boneless Cavern" & Gas-Vent Cupola
Beyond a `50 ft` roof-collapse pile at the northeast corner of the ice floor lies a narrow `15 ft` crawl and `3 ft` dripstone-lined slot opening into the `>100 ft` upstream chamber nicknamed **Boneless Cavern**.[3]

Unlike the shattered upper vault, intact sections of Boneless Cavern preserve glossy basalt dripstone walls, a lavacicle ceiling, a `1–3 ft` curled "jelly-roll" plastic lava bench `2–3 ft` above the ice-patched lava pool floor, and a box-like southwest wall cupola (`18 ft × 7 ft × 10 ft`, set `8 ft` above the floor) tapering into two `2 ft × 1 ft` radial dripstone-lined steam/gas vent pipes.[3]

---

## 3. Geophysical Ground Truth (`10.1029/2019JE006138` & `10.1029/2021JE007140`)

### 3.1 `100 MHz` Ground-Penetrating Radar (Esmaeili et al., 2020)
Co-registered `100 MHz` GPR traverses across Skull Cave reveal a systematic eastward increase in best-fit radar wave velocity away from the western collapse entrance: **`0.11 m/ns`** (Line 76), **`0.12 m/ns`** (Line 75), **`0.135 m/ns`** (Lines 74 and 1), and **`0.14 m/ns`** (Line 78).[1]

In synthetic `gprMax2D` reference models, terrestrial host basalt is parameterized at relative permittivity `ε_r = 6.25` (`v = 0.12 m/ns`, `σ = 1 mS/m`), dense basaltic tube wall lining at `ε_r = 7.4` (`v = 0.11 m/ns`, `σ = 10 mS/m`), and free-space cave void at `ε_r = 1` (`v = 0.30 m/ns`).[1]

Incorporating Riegl VZ-400 LiDAR tube boundaries into 2D Kirchhoff migration velocity models resolves both the ceiling and floor of the upper tube to within `1–2 m` depth, except along irregular brush-deflected Line 78.[1]

Crucially, although GPR Lines 1 and 78 cross the stacked multi-level zone, the lower ice chamber produces no detectable reflection beneath the upper breakdown floor in either unmigrated or migrated radargrams.[1]

### 3.2 Total-Field Magnetometry & Candidate Unmapped Twin Tube (Bell et al., 2022)
Using `10 cm`-downsampled Riegl VZ-400 terrestrial LiDAR converted to `1.0 × 0.25 × 0.25 m` rectangular void prisms (`2 m` sensor height, geomagnetic inclination `64.7°`, declination `14.3°`, effective basalt susceptibility `κ_eff = 0.155` SI; regression `0.175 ± 0.002` all-point / `0.168 ± 0.014` binned), Bell et al. (2022) demonstrate that Skull Cave produces the strongest magnetic anomaly in the LBNM survey.[2]

| Metric (Bell et al., 2022 Table 2) | Skull Cave Value |
|---|---|
| Observed Median Max Negative Magnetic Anomaly (`ΔF`) | `-1,177 nT` (peak `~ -1,500 nT`) |
| Signal Variation / Background Variation Ratio | `1.40` (`-29 ± 1,095 nT` inside vs. `92 ± 784 nT` area) |
| Observed Median Overburden Thickness (`t`) | `4.2 m` |
| Observed Median Width / Height | `21.2 m` (`½W = 10.6 m`) / `15.0 m` (`½H = 7.5 m`) |
| Observed vs. Magnetically Calculated Effective Radius (`r`) | `9.1 m` observed vs. `9.3 m` calculated (ratio `0.98`) |
| Geometric Ratio (`r / t`) | `2.17` |

Remarkably, observed magnetic maps show **two parallel `~ -1,500 nT` east–west magnetic lows flanking a `~ +1,500 nT` positive peak**.[2]

While the southern negative anomaly aligns closely with Skull Cave's mapped void (yielding a magnetic-gradient width estimate of `~20 m` vs. `21.2 m` true median width), the northern `~ -1,500 nT` anomaly has no known accessible cavern.[2]

Forward modeling a duplicated twin lava tube offset `40 m` north of Skull Cave's southern wall (separated by a `15–20 m` basalt septum) reproduces the multi-line magnetic gradient signature and matches the double-width east collapse pit, identifying a high-priority **candidate unmapped parallel lava tube**.[2]

---

## 4. Acquired Multi-Sensor Datasets & Pipeline Readiness

All primary scientific datasets required for a meter-to-centimeter forensic digital twin of Skull Cave are now acquired or actively streaming into `projects/Cave_Systems/`:

1. **NASA TubeX Riegl VZ-400 Terrestrial LiDAR (`10.13016/oxyt-vg4c`):** Four UTM Zone 10N `.las` tiles (`Skull_ALL_UTM_0..3.las`, `1,095,700,379` points total, `34.70 GB`) capturing both interior multi-level vaults (down to `1,328.68 m` NAVD88) and exterior surface topography.[4]
2. **OpenTopography NCALM Airborne LiDAR (`OT.102024.32610.1`, `10.5069/G9ST7N19`):** Full `3 km × 3 km` shell (`9` tiles, `622000..624000 E × 4620000..4622000 N`, `~617 MB`, `CC-BY-4.0`) plus regional `USGS10m` (`20 × 20 km`) and `COP30` (`100 × 100 km`, covering Medicine Lake Caldera, Schonchin Butte, Tule Lake, and Mount Shasta) DEMs via the OpenTopography API.[5]
3. **Jev-Mined Primary Corpus (`skull_jev_corpus_analysis.json` & `skull_material_craft_spec.json`):** `642` ingested SQLite FTS5 passages across Esmaeili (2020), Bell (2022), and USGS Bulletin 1673 (`155` high-signal findings scored via `jev-1.14.0`, `0%` negative-decoy leakage, `0` schema-gap misses, `7` formalized OpenPBR/geometry zones passing `ΔR = 0.77 >= 0.55`).[1][2][3]

## Sources

[1] https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2019JE006138 — Esmaeili et al. (2020) — Resolution of Lava Tubes With Ground Penetrating Radar: The TubeX Project (JGR: Planets, NASA NTRS 20205000768)
    > "Figure 5: LiDAR data of Skull Cave (LBNM) that shows a side view of the surface and two different mapped levels. Ice forms the flat floor of the deeper level. Entrance is on the left (west) side of the figure. Depth from the surface to floor of the lower level is almost 45 m."
    > "For time-to-depth conversion of GPR images at the Skull Cave (Figure 8, entrance on western end), wave velocity of 0.11, 0.12, 0.135, 0.135 and 0.14 (m/ns) were used for lines 76, 75, 74, 1 and 78 respectively"
    > "The down-up travel time through the cave (110 ns) corresponds to 16.5 m, in good agreement with the mapped cave height."
    > "Clearly, when the correct lava tube boundaries are incorporated in the velocity model, the migrated GPR data show strong returns that closely follow (to within 1-2 meters depth) the ceiling and floor."
    > "there is no indication of the lower level in the unmigrated or migrated data"
[2] https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2021JE007140 — Bell et al. (2022) — Field Mapping and Modeling of Terrestrial Lava Tube Magnetic Anomalies as an Analog for Lunar Lava Tube Exploration (JGR: Planets)
    > "Skull Cave is approximately 180 m in length, with a maximum depth below ground surface to the ceiling of about 36 m. Skull Cave has the largest diameter of all three tubes (primary portion is ∼18–20 m) and has multiple levels."
    > "At Skull Cave, two approximately −1,500 nT east-west parallel magnetically low anomalies flank an approximately +1,500 nT anomaly, as seen in Figure 4e."
    > "with magnetic inclination 64.7° and declination 14.3°."
    > "For example, the width based on the observed magnetic gradient plot can be estimated to be approximately 20 m across, which is similar to the true median observed width of 21.2 m (based on Table 2, row 7)."
    > "For this model, we duplicated the Skull Cave LiDAR survey to the north of its true location, at an offset of 40 m from the southern wall. This geometry separates the twin lava tubes with a wall thickness varying between approximately 15–20 m."
[3] https://pubs.usgs.gov/bul/1673/report.pdf — Waters, Donnelly-Nolan & Rogers (1990) — Selected Caves and Lava-Tube Systems in and near Lava Beds National Monument, California (USGS Bulletin 1673)
    > "The entrance into Skull Cave (fig. 47) is at the east end of an impressive collapse trench, 460 ft long and 100 ft wide. The upper level resembles a huge tunnel, 60-80 ft wide and 30-65 ft high. At a point 480 ft east of the entrance the upper tube ends abruptly at a semicircular wall."
    > "The higher balcony, 32ft above the ice floor at the foot of the stairs, records events shortly after the collapse of the upper tube into the lower tube."
    > "In addition, the ice floors are particularly dirty because of the red dust and silt washed in from the slides during the spring rains and snowmelt."
    > "Set back into the wall at a height of 8 ft above the floor is a box-like cupola 18ft long, 7ft wide, and 10ft high."
[4] https://doi.org/10.13016/oxyt-vg4c — Whelley, Garry, Young & Richardson (2021) — Skull Cave LiDAR Point Cloud - TubeX (Riegl VZ-400 TLS, UMD DRUM)
    > "The instrument used to collect the LiDAR data was a Riegl VZ-400 tripod mounted terrestrial laser scanner (TLS)."
    > "LiDAR scans were taken inside and outside the lava tube."
[5] https://doi.org/10.5069/G9ST7N19 — Williams (2024) — Lidar Survey of Lava Tubes, CA 2023 (NCALM / OpenTopography OT.102024.32610.1)
    > "Lidar Survey of Lava Tubes, CA 2023"
[6] https://tubexproject.github.io/skull.html — TubeX Project — Skull Cave Data & GPR/LiDAR Survey Portal
    > "Skull Cave (entrance, 41.7314 N, 121.5107 W) is a multilevel segment of a 36 ± 16 ka 16 km-long lava tube system that originates from Modoc crater"
    > "The cave entrance is the western end of the larger, upper level. This opening is on the eastern end of a collapse trench about 137 m long."
