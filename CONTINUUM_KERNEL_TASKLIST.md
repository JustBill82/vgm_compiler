# Sovereign Continuum-State & Truncated Incremental-Potential Kernel Tasklist (`vgm_rt` × `vgm_compiler`)

> **Operating Method:** Advance strictly one falsifiable milestone at a time. Every milestone must build with `0` `-Wall -Wextra -Werror` warnings, preserve `-ffp-contract=off` bit-exact cross-runner determinism (`bin/vgm_sim_headless` AVX-512 == `libvgm2_native.so` portable SSE2), incur `0` hot-path heap allocations (`arena_overflow_allocs == 0`), and keep all existing `14/14` legacy + `7/7` `vgm_runtime` gates 100% green (`0x64ac21fb17198d57` untouched when no continuum bodies are active).

---

## Phase 1 — Sovereign Continuum Slab & Additive Gradient-Only Energies (`vgm_rt_continuum.hpp` / `.cpp`)
- [x] **M1.1 — Cache-Colored SoA Continuum Arena (`include/vgm_rt_continuum.hpp`):**
  - Zero-Godot, zero-heap `ContinuumWorld` bound at the tail of `AlignedSlab` (inheriting RH-11's `gcd(7,64)=1` prime L1d set-coloring & 64B ZMM alignment without shifting existing `EntitySoA` cache sets).
  - Pre-allocated nodal SoA columns + `k_his = 3` circular history ring, in-slab 1-ring CSR adjacency (`nbr_off`, `nbr_idx`), Stable Neo-Hookean tetrahedra, membrane triangles, elastoplastic dihedral hinges, and lazy-anchor self-proximity contacts.
- [x] **M1.2 — Additive Gradient-Only Energy Kernels (`src/vgm_rt_continuum.cpp`):**
  - Adaptive inertial potential $y_i = x_i^t + h v_i^t + \tilde{\alpha}_i h^2 a_g$.
  - Volumetric Stable Neo-Hookean tetrahedra (zero $\log(J)$ singularity + 3-step quaternion Cayley Polar-ARAP safeguard for 1D/0D collapse singularities).
  - Membrane triangle elasticity + exact closed-form return-mapping elastoplastic dihedral bending using `libm`-free `atan2_det` (zero `libmvec` AVX-512 vs SSE2 drift!).
  - Cubic contact penalty $k_c \max(r_c - d_p, 0)^3$ + $C^2$-smoothed Coulomb friction $\psi(\|u_p\|)$ over `.vgm_phys` + lazy-anchor self-proximity pairs.
  - Zero-alloc in-slab topological node-splitting & element cleavage (`mass -> m/2 + m/2`, `0.00` mass conservation error).

## Phase 2 — Hessian-Free Secant-PCG + Interleaved Hard DAT Over `.vgm_phys`
- [x] **M2.1 — Hessian-Free Secant-PCG Inner Loop:**
  - Safeguarded Barzilai–Borwein diagonal secant curvature preconditioner $w_i^{(k)}$ with directional sign-flip damping ($\gamma_{\text{flip}} = 0.73$, $\gamma_{\text{align}} = 1.18$).
  - Stiffness-safe 1-ring CSR neighbor residual smoothing + safeguarded Polak–Ribière conjugate momentum.
  - Persistent multiplicative per-body global step scale $s_b^{(k)} = s_b^{(k-1)}\exp_{\text{det}}(l^{(k)})$ using `libm`-free Padé `[2/2]` `exp_small_det`.
- [x] **M2.2 — Hard Interleaved Planar Divide-and-Truncate (`DAT`) + Lazy-Anchor Broadphase:**
  - Conservative normal truncation $\mathcal{T}(\Delta x_i^{(k)})$ interleaved at every iteration $k$ over `.vgm_phys` (`HeightTexel` + `SDF2D` + primitives) + pairwise self-contacts.
  - Realized truncation ratio feedback $\Pi_s$ + post-truncation $\delta x_i^{(k)}$ history recording (zero wall locking!).
  - Lazy anchor-triggered broadphase rebuild only when $\max_i \|x_i - x_{\text{anchor}, i}\|_2 \ge \frac{1}{2}\gamma r_q$.

## Phase 3 — Two-Way Coupling (`VgmRtWorld`) & Thin Godot 4.7.1 Presentation (`vgm_godot_bridge.cpp`)
- [x] **M3.1 — `VgmRtWorld` Integration & Two-Way Swarm/Ballistics Coupling:**
  - Embedded `ContinuumWorld` in `VgmRtWorld`, extended `TickProfileUs` (`continuum_grad_us`, `continuum_step_us`, `continuum_dat_us`, `continuum_total_us`), coupled `step_projectiles()` impacts (`1,081` live hits in 1,200 ticks), verified `0.00 µs` overhead & untouched `0x64ac21fb17198d57` when inactive.
- [x] **M3.2 — Thin RenderingServer Presentation (`vgm_godot_bridge.cpp`):**
  - Added `spawn_continuum_demo()`, `pack_continuum_tris(alpha)` (Godot Y-up `(x, z, -y)` alpha-interpolated flat vertex/normal/color stream), optional Bank 4 continuum nodal MultiMesh packing, and strict RID accounting (`leaked_rids == 0`).

## Phase 4 — All 5 Mandatory Falsification Gates & 4-Panel Showcase Plate
- [x] **G1 — Degenerate / Flattened Inversion Recovery Gate:** Flattened (`det(F)==0`) error = **`0.000%`**, random vertex-scrambled error = **`0.000%`** in 120 steps (`0` NaN/Inf).
- [x] **G2 — `100×` Stiffness & `100×` Mass-Ratio Stability Gate:** `10 kPa / 1 MPa` `vol = 1.000` (RMS `25.42 -> 0.38`), `10 / 1,000 kg/m³` `vol = 1.000` @ fixed `K = 10` (`0` NaN/Inf).
- [x] **G3 — Zero-Penetration (`DAT` + `.vgm_phys`) & Tangential Friction Gate:** Exact **`0` penetrations** across analytical, stamped barricade, and Spiš Castle `.vgm_phys`; strict monotonic slip **`5.104 m > 3.342 m > 1.869 m`** for $\mu_f \in \{0.1, 0.5, 1.0\}$.
- [x] **G4 — Elastoplastic Dent & Topological Fracture Gate:** Permanent plastic dent **`1.496 rad`** after unloading + **`32` topological fractures** with **`mass_err = 0.00e+00`** and `overflow = 0`.
- [x] **G5 — Cross-Runner Bit-Exact Determinism & Sub-Millisecond Budget Gate (`1,200` ticks):** Simultaneous **5,000 swarm + 500 swept bolts + 3 active continuum bodies** over `spis_lower_bailey.vgm_phys`: **`headless1 == headless2 == godot_4.7.1 == 0x1990ef6c88964975` (`0` bit drift!)**, `continuum = 169.8 µs` (`grad = 75.6`, `step = 29.5`, `dat = 45.9`), total **`456.7 µs` headless / `481.3 µs` Godot 4.7.1**, `0` penetrations, `0` leaked RIDs, `0` overflow allocs!
- [x] **Showcase Plate (`out/vgm_continuum_system_showcase.jpg`):** Rendered (`2560×1440`) and visually audited via `read_file` showing live Vulkan Spiš Castle + 5,000 swarm + 2 glowing Neo-Hookean tet blocks + mid-air torn elastoplastic curtain banner + G1/G3/G2/G4/G5 proof charts.
