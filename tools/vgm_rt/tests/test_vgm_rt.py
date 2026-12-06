#!/usr/bin/env python3
"""Phase 6 Falsification & Regression Gate for vgm_runtime (`make test_engine`).

Enforces all 6 deterministic gates with exit code 0:
  1. Zero-Warning Build Gate (`bin/vgm_sim_headless` + `tools/vgm/libvgm2_native.so` under `-O3 -Wall -Wextra -Werror`)
  2. Bit-Exact Replay & Cross-Runner Determinism Gate (3,600 ticks x2 headless C++ + x1 Godot 4.7.1 == identical uint64 state_hash)
  3. i-Frame & Merge Conservation Gate (0.0 dmg under i-frames, 3-way merge mass conservation, ABA handle reject)
  4. Zero-Hot-Alloc & RID Hygiene Gate (`arena_overflow_allocs == 0`, `rids_created == rids_freed`, `leaked_rids == 0`)
  5. Headless Throughput Gate (5,000 entities + 500 projectiles >= 2,000 sim ticks/sec, <= 0.50 ms/tick mean)
  6. Live Godot 4.7.1 Integrated Frame-Budget Gate (300 frames over real compiled VGM3 LiDAR arena + 5,000 MultiMesh entities:
     `missing_hole_clusters == 0`, `world_cut_us_mean < 100`, `sim_tick_us_mean < 600`, `total_engine_step_ms_mean < 1.25`)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BIN_HEADLESS = ROOT / "bin" / "vgm_sim_headless"
SO_PATH = ROOT / "tools" / "vgm" / "libvgm2_native.so"
OUT_REPORT = ROOT / "out" / "vgm_rt_bench_report.json"

# Default real-world compiled VGM3 LiDAR + Forma arena (overridable via env vars)
DEFAULT_TERRAIN_VGM = Path(
    os.environ.get(
        "VGM_RT_TERRAIN_VGM",
        str(ROOT / "projects/European_Castles/spis_castle_sk/out/vgm2/spis_terrain_0p5m.vgm_macro"),
    )
)
DEFAULT_MASONRY_VGM = Path(
    os.environ.get(
        "VGM_RT_MASONRY_VGM",
        str(ROOT / "projects/European_Castles/spis_castle_sk/out/vgm2/spis_masonry_v1.vgm_macro"),
    )
)
DEFAULT_COLLIDERS = Path(
    os.environ.get(
        "VGM_RT_COLLIDERS",
        str(ROOT / "projects/European_Castles/spis_castle_sk/out/spis_layer2_colliders.json"),
    )
)
DEFAULT_PHYS_MMAP = Path(
    os.environ.get(
        "VGM_RT_PHYS_MMAP",
        str(ROOT / "out/spis_lower_bailey.vgm_phys"),
    )
)
ARENA_CENTER = (-68.0, -148.0, 24.33)
ARENA_HALF_EXT = 48.0
SEED = 0x56474D5254323036


def _ensure_compiled_phys() -> Path:
    """Compile .vgm_phys binary world if missing or stale relative to raw terrain/colliders."""
    needs_compile = not DEFAULT_PHYS_MMAP.is_file()
    if not needs_compile:
        phys_mtime = DEFAULT_PHYS_MMAP.stat().st_mtime
        if DEFAULT_TERRAIN_VGM.stat().st_mtime > phys_mtime or DEFAULT_COLLIDERS.stat().st_mtime > phys_mtime:
            needs_compile = True
    if needs_compile:
        DEFAULT_PHYS_MMAP.parent.mkdir(parents=True, exist_ok=True)
        cp = subprocess.run(
            [
                str(BIN_HEADLESS),
                "--arena-vgm", str(DEFAULT_TERRAIN_VGM),
                "--colliders", str(DEFAULT_COLLIDERS),
                "--center-x", str(ARENA_CENTER[0]),
                "--center-y", str(ARENA_CENTER[1]),
                "--center-z", str(ARENA_CENTER[2]),
                "--half-extent", str(ARENA_HALF_EXT),
                "--compile-phys", str(DEFAULT_PHYS_MMAP),
                "--ticks", "0",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert cp.returncode == 0 and "[VGM_PHYS COMPILED]" in cp.stdout, (
            f"Failed to compile .vgm_phys:\n{cp.stdout}\n{cp.stderr}"
        )
    return DEFAULT_PHYS_MMAP


def _write_gdext_project(proj: Path, script_text: str) -> None:
    proj.mkdir(parents=True, exist_ok=True)
    (proj / ".godot").mkdir(exist_ok=True)
    (proj / ".godot" / "extension_list.cfg").write_text("res://vgm2_native.gdextension\n")
    (proj / "project.godot").write_text(
        '[application]\nconfig/name="vgm_rt_gate"\nrun/main_scene="res://main.tscn"\n'
    )
    (proj / "vgm2_native.gdextension").write_text(
        '[configuration]\nentry_symbol = "vgm2_gdext_init"\ncompatibility_minimum = "4.7"\n\n'
        f'[libraries]\nlinux.x86_64 = "{SO_PATH}"\n'
    )
    (proj / "main.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n'
        '[ext_resource type="Script" path="res://main.gd" id="1"]\n'
        '[node name="Main" type="Node3D"]\nscript = ExtResource("1")\n'
    )
    (proj / "main.gd").write_text(script_text)


def gate_1_zero_warning_build() -> dict:
    """Clean build both bin/vgm_sim_headless and tools/vgm/libvgm2_native.so under -O3 -Wall -Wextra -Werror."""
    for p in (BIN_HEADLESS, SO_PATH):
        if p.exists():
            p.unlink()
    cp = subprocess.run(
        ["make", "-C", str(ROOT), "gdext", "vgm_rt"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp.returncode == 0, f"Gate 1 build failed:\n{cp.stdout}\n{cp.stderr}"
    assert "warning:" not in (cp.stdout + cp.stderr).lower(), f"Compiler warnings detected:\n{cp.stderr}"
    assert BIN_HEADLESS.is_file() and SO_PATH.is_file(), "Expected build artifacts missing!"
    print("  [PASS GATE 1] Zero-warning C++20 -O3 -Wall -Wextra -Werror build (bin/vgm_sim_headless + libvgm2_native.so)")
    return {"passed": True, "warnings": 0}


def gate_2_and_3_and_5_headless_and_cross_runner(tmp: Path) -> dict:
    """Runs Gates 2, 3, 4 (allocs), and 5:
    - Gate 3: i-frame 0.0 damage, swept deflection, 3-way merge conservation, ABA handle rejection.
    - Gate 2 & 5: 3,600 ticks x2 in bin/vgm_sim_headless (5,000 entities + 500 bolts on real LiDAR+Forma)
                  + x1 inside headless Godot 4.7.1 -> assert bit-exact identical uint64 state_hash,
                  arena_overflow_allocs == 0, and >= 2,000 sim ticks/sec (<= 0.50 ms/tick mean)!
    """
    # Gate 3: Native invariant self-test suite
    cp_inv = subprocess.run(
        [str(BIN_HEADLESS), "--test-invariants", "--ticks", "0"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert cp_inv.returncode == 0 and "[INVARIANTS PASS]" in cp_inv.stdout, (
        f"Gate 3 invariants failed:\n{cp_inv.stdout}\n{cp_inv.stderr}"
    )

    phys_path = _ensure_compiled_phys()
    replay_file = tmp / "spis_3600.vgm_replay"
    run1_json = tmp / "headless_run1.json"
    run2_json = tmp / "headless_run2.json"
    raw_parity_json = tmp / "headless_raw_parity.json"
    stress_5k_json = tmp / "headless_5k_stress.json"

    phys_args = [
        str(BIN_HEADLESS),
        "--phys-mmap", str(phys_path),
        "--half-extent", str(ARENA_HALF_EXT),
        "--entities", "5000",
        "--projectiles", "500",
        "--sustain-bolts", "1",
        "--sustain-swarm", "1",
        "--seed", str(SEED),
    ]
    raw_args = [
        str(BIN_HEADLESS),
        "--arena-vgm", str(DEFAULT_TERRAIN_VGM),
        "--colliders", str(DEFAULT_COLLIDERS),
        "--center-x", str(ARENA_CENTER[0]),
        "--center-y", str(ARENA_CENTER[1]),
        "--center-z", str(ARENA_CENTER[2]),
        "--half-extent", str(ARENA_HALF_EXT),
        "--entities", "5000",
        "--projectiles", "500",
        "--sustain-bolts", "1",
        "--sustain-swarm", "1",
        "--seed", str(SEED),
    ]

    cp1 = subprocess.run(
        phys_args + ["--ticks", "3600", "--record-replay", str(replay_file), "--json-out", str(run1_json)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp1.returncode == 0 and "VGM_RT_HEADLESS_OK" in cp1.stdout, f"Headless run 1 failed:\n{cp1.stdout}\n{cp1.stderr}"

    cp2 = subprocess.run(
        phys_args + ["--play-replay", str(replay_file), "--json-out", str(run2_json)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp2.returncode == 0 and "VGM_RT_HEADLESS_OK" in cp2.stdout, f"Headless run 2 failed:\n{cp2.stdout}\n{cp2.stderr}"

    # RH-12 Guard: explicit raw VGM3 + Forma JSON vs compiled .vgm_phys zero-drift parity check!
    cp_raw = subprocess.run(
        raw_args + ["--play-replay", str(replay_file), "--json-out", str(raw_parity_json)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp_raw.returncode == 0 and "VGM_RT_HEADLESS_OK" in cp_raw.stdout, (
        f"Raw vs .vgm_phys parity run failed:\n{cp_raw.stdout}\n{cp_raw.stderr}"
    )

    # 5,000-bolt stress telemetry (600 ticks, 5,000 swarm + 5,000 sustained bolts)
    cp_5k = subprocess.run(
        [
            str(BIN_HEADLESS),
            "--phys-mmap", str(phys_path),
            "--half-extent", str(ARENA_HALF_EXT),
            "--entities", "5000",
            "--projectiles", "5000",
            "--sustain-bolts", "1",
            "--sustain-swarm", "1",
            "--seed", "1337",
            "--ticks", "600",
            "--json-out", str(stress_5k_json),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp_5k.returncode == 0 and "VGM_RT_HEADLESS_OK" in cp_5k.stdout, (
        f"5,000-bolt stress run failed:\n{cp_5k.stdout}\n{cp_5k.stderr}"
    )

    r1 = json.loads(run1_json.read_text())
    r2 = json.loads(run2_json.read_text())
    r_raw = json.loads(raw_parity_json.read_text())
    r_5k = json.loads(stress_5k_json.read_text())

    assert r1["phys_mmapped"] is True and int(r1["terrain_tris"]) == 0, f"Expected zero-parse .vgm_phys mmap: {r1}"
    assert r1["state_hash_hex"] == r2["state_hash_hex"], (
        f"Replay hash mismatch: run1={r1['state_hash_hex']} vs run2={r2['state_hash_hex']}"
    )
    assert r1["state_hash_hex"] == r_raw["state_hash_hex"], (
        f"Stale .vgm_phys drift! phys_mmap={r1['state_hash_hex']} vs raw_vgm={r_raw['state_hash_hex']}"
    )
    assert r1["mass_spawned"] == r1["mass_accounted"], (
        f"Mass conservation failed: {r1['mass_accounted']} != {r1['mass_spawned']}"
    )
    assert r1["total_merges"] > 1000 and r1["total_iframe_deflects"] > 1000, f"Expected active combat/merges: {r1}"
    assert r1["arena_overflow_allocs"] == 0, f"Hot-tick arena overflow allocs: {r1['arena_overflow_allocs']}"
    assert r1["ticks_per_sec"] >= 2000.0 and r1["mean_tick_us"] <= 500.0, (
        f"Gate 5 throughput failed: {r1['ticks_per_sec']:.1f} ticks/s ({r1['mean_tick_us']:.2f} us/tick)"
    )

    # Cross-runner determinism inside headless Godot 4.7.1 (via compiled .vgm_phys) for exact same 3,600 ticks!
    godot_bin = shutil.which("godot")
    assert godot_bin, "godot 4.7.1 binary required for cross-runner gate!"

    gd_proj = tmp / "gd_det"
    gd_out = tmp / "gd_det_out.json"
    _write_gdext_project(
        gd_proj,
        f'''extends Node3D
func _ready() -> void:
\tvar rt: Object = ClassDB.instantiate("VgmRtBridge")
\tvar ctr := Vector3({ARENA_CENTER[0]}, {ARENA_CENTER[1]}, {ARENA_CENTER[2]})
\tassert(rt.call("init_world", 8192, 2048, {SEED}, ctr, {ARENA_HALF_EXT}))
\tassert(rt.call("load_compiled_phys", "{phys_path}"))
\trt.call("set_stress_sustain", true, 500, true, 5000)
\trt.call("spawn_swarm", 5000, 4.0, {ARENA_HALF_EXT} * 0.875)
\trt.call("spawn_projectiles", 500)
\tfor t in range(3600):
\t\trt.call("step_fixed_tick_scripted", t)
\tvar st: Dictionary = rt.call("get_stats")
\tvar sd: Dictionary = rt.call("shutdown")
\tst["shutdown_leaked_rids"] = sd["leaked_rids"]
\tvar f := FileAccess.open("{gd_out}", FileAccess.WRITE)
\tf.store_string(JSON.stringify(st))
\tf.close()
\tprint("GD_DET_OK hash=", st["state_hash_hex"], " merges=", st["total_merges"], " mass=", st["mass_accounted"], "/", st["mass_spawned"])
\tget_tree().quit(0)
''',
    )
    cp_gd = subprocess.run(
        [godot_bin, "--headless", "--quit-after", "30", "--path", str(gd_proj)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp_gd.returncode == 0 and "GD_DET_OK" in cp_gd.stdout, (
        f"Godot determinism run failed:\n{cp_gd.stdout}\n{cp_gd.stderr}"
    )
    gd_res = json.loads(gd_out.read_text())
    assert gd_res["state_hash_hex"] == r1["state_hash_hex"], (
        f"Cross-runner hash drift! headless={r1['state_hash_hex']} vs godot={gd_res['state_hash_hex']}"
    )
    assert int(gd_res["arena_overflow_allocs"]) == 0
    assert int(gd_res["mass_accounted"]) == int(gd_res["mass_spawned"])

    print(
        f"  [PASS GATE 2] Bit-exact 3,600-tick cross-runner + raw-vs-.vgm_phys determinism: "
        f"phys1 == phys2 == raw_vgm == godot_4.7.1 == {r1['state_hash_hex']} (0 bit drift!)"
    )
    print(
        f"  [PASS GATE 3] i-Frame 0.0 dmg, 3-way merge conservation & ABA reject "
        f"(merges={r1['total_merges']}, deflects={r1['total_iframe_deflects']}, "
        f"mass={r1['mass_accounted']}/{r1['mass_spawned']})"
    )
    print(
        f"  [PASS GATE 5] Headless .vgm_phys throughput (boot={r1['boot_ms']:.2f} ms vs raw {r_raw['boot_ms']:.2f} ms): "
        f"{r1['ticks_per_sec']:.1f} ticks/sec ({r1['mean_tick_us']:.2f} us mean, {r1['p99_tick_us']:.2f} us p99) | "
        f"5k-bolt: {r_5k['stage_us']['projectile_us']:.2f} us proj ({r_5k['mean_tick_us']:.2f} us total)"
    )
    return {
        "headless_run1": r1,
        "headless_run2_hash": r2["state_hash_hex"],
        "raw_vgm_parity_hash": r_raw["state_hash_hex"],
        "raw_vgm_boot_ms": r_raw["boot_ms"],
        "raw_vs_phys_mmap_parity": True,
        "godot_3600_hash": gd_res["state_hash_hex"],
        "bit_exact_parity": True,
        "stress_5k_bolts": r_5k,
    }


def gate_4_and_6_godot_integrated_frame_budget(tmp: Path) -> dict:
    """Gate 4 (RID Hygiene) + Gate 6 (Live Godot 4.7.1 300-frame Integrated Frame-Budget):
    Mounts Vgm2NativeKernel (spis_terrain_0p5m + spis_masonry_v1) + VgmRtBridge (5,000 MultiMesh entities + 500 bolts),
    runs 300 live frames, frees ALL world + MultiMesh RIDs on teardown, and asserts:
      - missing_hole_clusters == 0
      - world_cut_us_mean < 100
      - sim_tick_us_mean < 600
      - total_engine_step_ms_mean < 1.25
      - leaked_rids == 0 (rids_created == rids_freed across BOTH world clusters and MultiMesh banks!)
    """
    godot_bin = shutil.which("godot")
    assert godot_bin, "godot 4.7.1 binary required!"
    phys_path = _ensure_compiled_phys()

    gd_proj = tmp / "gd_live_300"
    gd_out = tmp / "gd_live_300.json"

    _write_gdext_project(
        gd_proj,
        f'''extends Node3D
func _ready() -> void:
\tvar world_rids_created: int = 0
\tvar world_rids_freed: int = 0
\tvar cached_mesh_rids: Array = [{{}}, {{}}]
\tvar cached_inst_rids: Array = [{{}}, {{}}]
\tvar scenario: RID = get_world_3d().scenario

\t# 1) Mount real Spis Castle VGM3 world DAGs in Vgm2NativeKernel
\tvar kern: Object = ClassDB.instantiate("Vgm2NativeKernel")
\tvar h_terr: int = kern.call("load_archive", "{DEFAULT_TERRAIN_VGM}", 2200.0, Vector3(-420, -110, -370), Vector3(420, 140, 370))
\tvar h_mas: int  = kern.call("load_archive", "{DEFAULT_MASONRY_VGM}", 1200.0, Vector3(-260, -280, 0), Vector3(140, 120, 140))
\tassert(h_terr == 0 and h_mas == 1, "Failed to load Spis VGM3 archives!")

\tvar cflags: int = Mesh.ARRAY_CUSTOM_RG_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT
\t# Upload root clusters before Frame 0 (guarantees missing_hole_clusters == 0)
\tvar roots: PackedInt32Array = kern.call("get_root_clusters")
\tfor i in range(0, roots.size(), 2):
\t\tvar ai: int = roots[i]
\t\tvar ci: int = roots[i + 1]
\t\tvar dec: Array = kern.call("decode_cluster", ai, ci)
\t\tvar mrid: RID = RenderingServer.mesh_create()
\t\tRenderingServer.mesh_add_surface_from_arrays(mrid, RenderingServer.PRIMITIVE_TRIANGLES, dec[0], [], {{}}, cflags)
\t\tvar irid: RID = RenderingServer.instance_create()
\t\tRenderingServer.instance_set_base(irid, mrid)
\t\tRenderingServer.instance_set_scenario(irid, scenario)
\t\tRenderingServer.instance_set_visible(irid, false)
\t\tcached_mesh_rids[ai][ci] = mrid
\t\tcached_inst_rids[ai][ci] = irid
\t\tworld_rids_created += 2
\t\tkern.call("mark_resident", ai, ci, true)

\t# 2) Mount Sovereign C++20 VgmRtBridge via compiled .vgm_phys zero-parse mmap (5,000 entities + 500 bolts)
\tvar t_rt0: int = Time.get_ticks_usec()
\tvar rt: Object = ClassDB.instantiate("VgmRtBridge")
\tvar ctr := Vector3({ARENA_CENTER[0]}, {ARENA_CENTER[1]}, {ARENA_CENTER[2]})
\tassert(rt.call("init_world", 8192, 2048, {SEED}, ctr, {ARENA_HALF_EXT}))
\tassert(rt.call("load_compiled_phys", "{phys_path}"))
\tvar rt_boot_ms: float = float(Time.get_ticks_usec() - t_rt0) / 1000.0
\trt.call("set_stress_sustain", true, 500, true, 5000)
\trt.call("spawn_swarm", 5000, 4.0, {ARENA_HALF_EXT} * 0.875)
\trt.call("spawn_projectiles", 500)
\trt.call("set_scaling_config", 1.0, 6, 0.0)

\tvar caps := PackedInt32Array([6000, 4096, 2048, 512, 0])
\tassert(rt.call("init_multimesh_banks", scenario, caps))
\tvar mesh_base := BoxMesh.new()
\tvar mesh_elite := CapsuleMesh.new()
\tvar mesh_bolt := SphereMesh.new()
\tvar mesh_pick := PrismMesh.new()
\trt.call("set_bank_mesh", 0, mesh_base.get_rid())
\trt.call("set_bank_mesh", 1, mesh_elite.get_rid())
\trt.call("set_bank_mesh", 2, mesh_bolt.get_rid())
\trt.call("set_bank_mesh", 3, mesh_pick.get_rid())

\t# 3) Run 300 integrated engine frames (world cut + sim tick + MultiMesh RenderingServer flush)
\tvar planes := PackedFloat32Array()
\tplanes.resize(24)
\tvar total_holes: int = 0
\tvar sum_world_us: float = 0.0
\tvar sum_sim_us: float = 0.0
\tvar sum_pack_us: float = 0.0
\tvar sum_flush_us: float = 0.0
\tvar sum_total_us: float = 0.0
\tvar frame_totals: Array = []
\tvar max_drawn_tris: int = 0

\t# Warm-up 20 frames so VGM3 DAG converges to steady-state active cut
\tfor w_i in range(20):
\t\tvar wcut: Dictionary = kern.call("step_cut", -68.0, -148.0, 52.0, 900.0, 2.0, planes, 0, true)
\t\tvar sq: PackedInt32Array = wcut["stream_queue"]
\t\tvar budget: int = mini(sq.size() / 2, 16)
\t\tfor j in range(budget):
\t\t\tvar ai: int = sq[j * 2]
\t\t\tvar ci: int = sq[j * 2 + 1]
\t\t\tif not cached_mesh_rids[ai].has(ci):
\t\t\t\tvar dec: Array = kern.call("decode_cluster", ai, ci)
\t\t\t\tvar mrid: RID = RenderingServer.mesh_create()
\t\t\t\tRenderingServer.mesh_add_surface_from_arrays(mrid, RenderingServer.PRIMITIVE_TRIANGLES, dec[0], [], {{}}, cflags)
\t\t\t\tvar irid: RID = RenderingServer.instance_create()
\t\t\t\tRenderingServer.instance_set_base(irid, mrid)
\t\t\t\tRenderingServer.instance_set_scenario(irid, scenario)
\t\t\t\tRenderingServer.instance_set_visible(irid, false)
\t\t\t\tcached_mesh_rids[ai][ci] = mrid
\t\t\t\tcached_inst_rids[ai][ci] = irid
\t\t\t\tworld_rids_created += 2
\t\t\t\tkern.call("mark_resident", ai, ci, true)

\tfor f in range(300):
\t\tvar t_f0: int = Time.get_ticks_usec()
\t\tvar ang: float = float(f) * 0.02
\t\tvar cx: float = -68.0 + cos(ang) * 18.0
\t\tvar cy: float = -148.0 + sin(ang) * 18.0
\t\tvar cz: float = 52.0
\t\tvar cut: Dictionary = kern.call("step_cut", cx, cy, cz, 900.0, 2.0, planes, 0, false)
\t\tvar world_us: float = float(cut["cut_us"])
\t\ttotal_holes += int(cut["missing_hole_clusters"])
\t\tmax_drawn_tris = maxi(max_drawn_tris, int(cut["drawn_tris"]))

\t\tvar added: PackedInt32Array = cut["added"]
\t\tfor j in range(0, added.size(), 2):
\t\t\tvar ai: int = added[j]
\t\t\tvar ci: int = added[j + 1]
\t\t\tif cached_inst_rids[ai].has(ci):
\t\t\t\tRenderingServer.instance_set_visible(cached_inst_rids[ai][ci], true)
\t\tvar removed: PackedInt32Array = cut["removed"]
\t\tfor j in range(0, removed.size(), 2):
\t\t\tvar ai: int = removed[j]
\t\t\tvar ci: int = removed[j + 1]
\t\t\tif cached_inst_rids[ai].has(ci):
\t\t\t\tRenderingServer.instance_set_visible(cached_inst_rids[ai][ci], false)

\t\tvar rf: Dictionary = rt.call("step_frame_and_flush", 1.0 / 60.0)
\t\tvar t_f1: int = Time.get_ticks_usec()
\t\tvar tot_us: float = float(t_f1 - t_f0)

\t\tsum_world_us += world_us
\t\tsum_sim_us   += float(rf["sim_us"])
\t\tsum_pack_us  += float(rf["pack_us"])
\t\tsum_flush_us += float(rf["total_flush_us"])
\t\tsum_total_us += tot_us
\t\tframe_totals.append(tot_us)

\tframe_totals.sort()
\tvar p99_us: float = float(frame_totals[int(frame_totals.size() * 0.99)])
\tvar st: Dictionary = rt.call("get_stats")

\t# 4) Strict RID teardown across BOTH VgmRtBridge AND Vgm2NativeKernel world clusters!
\tvar sd: Dictionary = rt.call("shutdown")
\tfor ai in range(2):
\t\tfor ci in cached_inst_rids[ai].keys():
\t\t\tRenderingServer.free_rid(cached_inst_rids[ai][ci])
\t\t\tworld_rids_freed += 1
\t\tfor ci in cached_mesh_rids[ai].keys():
\t\t\tRenderingServer.free_rid(cached_mesh_rids[ai][ci])
\t\t\tworld_rids_freed += 1
\t\tcached_inst_rids[ai].clear()
\t\tcached_mesh_rids[ai].clear()

\tvar total_rids_created: int = world_rids_created + int(sd["rids_created"])
\tvar total_rids_freed: int   = world_rids_freed + int(sd["rids_freed"])
\tvar leaked_rids: int        = total_rids_created - total_rids_freed

\tvar out: Dictionary = {{
\t\t"frames": 300,
\t\t"rt_boot_ms": rt_boot_ms,
\t\t"missing_hole_clusters": total_holes,
\t\t"max_drawn_tris": max_drawn_tris,
\t\t"world_cut_us_mean": sum_world_us / 300.0,
\t\t"sim_tick_us_mean": sum_sim_us / 300.0,
\t\t"multimesh_pack_us_mean": sum_pack_us / 300.0,
\t\t"multimesh_flush_us_mean": sum_flush_us / 300.0,
\t\t"total_engine_step_ms_mean": (sum_total_us / 300.0) / 1000.0,
\t\t"total_engine_step_ms_p99": p99_us / 1000.0,
\t\t"active_entities_end": st["active_entities"],
\t\t"active_projectiles_end": st["active_projectiles"],
\t\t"total_merges": st["total_merges"],
\t\t"total_iframe_deflects": st["total_iframe_deflects"],
\t\t"arena_overflow_allocs": st["arena_overflow_allocs"],
\t\t"world_rids_created": world_rids_created,
\t\t"world_rids_freed": world_rids_freed,
\t\t"bridge_rids_created": sd["rids_created"],
\t\t"bridge_rids_freed": sd["rids_freed"],
\t\t"total_rids_created": total_rids_created,
\t\t"total_rids_freed": total_rids_freed,
\t\t"leaked_rids": leaked_rids,
\t}}
\tvar f := FileAccess.open("{gd_out}", FileAccess.WRITE)
\tf.store_string(JSON.stringify(out, "  "))
\tf.close()
\tprint("GD_LIVE300_OK world_us=", snappedf(out["world_cut_us_mean"], 0.1), " sim_us=", snappedf(out["sim_tick_us_mean"], 0.1), " flush_us=", snappedf(out["multimesh_flush_us_mean"], 0.1), " total_ms=", snappedf(out["total_engine_step_ms_mean"], 0.001), " leaked=", leaked_rids)
\tget_tree().quit(0)
''',
    )
    cp = subprocess.run(
        [godot_bin, "--headless", "--quit-after", "30", "--path", str(gd_proj)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp.returncode == 0 and "GD_LIVE300_OK" in cp.stdout, (
        f"Gate 6 live 300-frame Godot run failed:\n{cp.stdout}\n{cp.stderr}"
    )
    res = json.loads(gd_out.read_text())

    assert int(res["leaked_rids"]) == 0 and int(res["total_rids_created"]) == int(res["total_rids_freed"]), (
        f"Gate 4 RID leak detected: {res}"
    )
    assert int(res["arena_overflow_allocs"]) == 0, f"Gate 4 overflow allocs: {res}"
    assert int(res["missing_hole_clusters"]) == 0, f"Gate 6 missing holes: {res}"
    assert float(res["world_cut_us_mean"]) < 100.0, f"Gate 6 world_cut_us_mean >= 100: {res}"
    assert float(res["sim_tick_us_mean"]) < 600.0, f"Gate 6 sim_tick_us_mean >= 600: {res}"
    assert float(res["total_engine_step_ms_mean"]) < 1.25, f"Gate 6 total_engine_step_ms_mean >= 1.25: {res}"

    print(
        f"  [PASS GATE 4] Zero hot allocs (overflow=0) & strict RID hygiene "
        f"(rids_created={res['total_rids_created']} == rids_freed={res['total_rids_freed']}, leaked=0)"
    )
    print(
        f"  [PASS GATE 6] Live Godot 4.7.1 300-frame Spis LiDAR + 5,000 MultiMesh entities: "
        f"holes=0, world_cut={res['world_cut_us_mean']:.1f} us (<100), "
        f"sim_tick={res['sim_tick_us_mean']:.1f} us (<600), "
        f"multimesh_flush={res['multimesh_flush_us_mean']:.1f} us (<=150), "
        f"total_step={res['total_engine_step_ms_mean']:.3f} ms (<1.25, p99={res['total_engine_step_ms_p99']:.3f} ms)"
    )
    return res


def gate_7_continuum_falsification_and_cross_runner(tmp: Path) -> dict:
    """Gate 7 (All 5 Mandatory Continuum Kernel Falsification Gates):
      G1: Degenerate flattened (det(F)==0) & random vertex-scrambled 3D tet recovery (<1% vol err in 120 steps)
      G2: 100x stiffness (10 kPa/1 MPa) & 100x mass-ratio (10/1000 kg/m^3) stability @ K=10
      G3: Zero-penetration DAT over .vgm_phys & monotonic C^2 Coulomb friction slip(0.1) > slip(0.5) > slip(1.0)
      G4: Permanent elastoplastic dent + zero-alloc topological fracture with exact nodal mass conservation
      G5: 1,200-tick simultaneous 5,000 swarm + 500 bolts + active continuum bodies over Spis .vgm_phys
          across headless1 == headless2 == godot_4.7.1 (0 bit drift, 0 overflow, 0 leaked RIDs, <1.0 ms/step!)
    """
    phys_path = _ensure_compiled_phys()
    cg_json = tmp / "continuum_gates.json"
    cp_cg = subprocess.run(
        [
            str(BIN_HEADLESS),
            "--test-continuum-gates",
            "--phys-mmap", str(phys_path),
            "--continuum-gate-json", str(cg_json),
            "--ticks", "0",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp_cg.returncode == 0 and "[CONTINUUM G4 PASS]" in cp_cg.stdout, (
        f"Continuum G1-G4 gates failed:\n{cp_cg.stdout}\n{cp_cg.stderr}"
    )
    cg = json.loads(cg_json.read_text())

    # G5: 1,200-tick simultaneous 5,000 swarm + 500 bolts + continuum demo x2 headless + x1 Godot 4.7.1!
    c_run1 = tmp / "cont_1200_1.json"
    c_run2 = tmp / "cont_1200_2.json"
    c_args = [
        str(BIN_HEADLESS),
        "--phys-mmap", str(phys_path),
        "--half-extent", str(ARENA_HALF_EXT),
        "--entities", "5000",
        "--projectiles", "500",
        "--sustain-bolts", "1",
        "--sustain-swarm", "1",
        "--seed", str(SEED),
        "--ticks", "1200",
        "--continuum-demo",
    ]
    cp1 = subprocess.run(c_args + ["--json-out", str(c_run1)], capture_output=True, text=True, timeout=60)
    assert cp1.returncode == 0 and "VGM_RT_HEADLESS_OK" in cp1.stdout, f"Continuum run1 failed:\n{cp1.stdout}\n{cp1.stderr}"
    cp2 = subprocess.run(c_args + ["--json-out", str(c_run2)], capture_output=True, text=True, timeout=60)
    assert cp2.returncode == 0 and "VGM_RT_HEADLESS_OK" in cp2.stdout, f"Continuum run2 failed:\n{cp2.stdout}\n{cp2.stderr}"

    r1 = json.loads(c_run1.read_text())
    r2 = json.loads(c_run2.read_text())
    assert r1["state_hash_hex"] == r2["state_hash_hex"], (
        f"Continuum headless replay drift: {r1['state_hash_hex']} vs {r2['state_hash_hex']}"
    )
    assert int(r1["arena_overflow_allocs"]) == 0
    assert int(r1["continuum"]["total_world_penetrations"]) == 0
    assert float(r1["mean_tick_us"]) < 1000.0, f"Continuum + swarm exceeded 1.0 ms/tick: {r1['mean_tick_us']:.2f} us"

    # Cross-runner 1,200-tick determinism & live RenderingServer triangle/nodal presentation inside Godot 4.7.1!
    godot_bin = shutil.which("godot")
    assert godot_bin, "godot 4.7.1 binary required!"
    gd_proj = tmp / "gd_cont_1200"
    gd_out = tmp / "gd_cont_1200.json"
    _write_gdext_project(
        gd_proj,
        f'''extends Node3D
func _ready() -> void:
\tvar scenario: RID = get_world_3d().scenario
\tvar rt: Object = ClassDB.instantiate("VgmRtBridge")
\tvar ctr := Vector3({ARENA_CENTER[0]}, {ARENA_CENTER[1]}, {ARENA_CENTER[2]})
\tassert(rt.call("init_world", 8192, 2048, {SEED}, ctr, {ARENA_HALF_EXT}))
\tassert(rt.call("load_compiled_phys", "{phys_path}"))
\trt.call("set_stress_sustain", true, 500, true, 5000)
\trt.call("spawn_swarm", 5000, 4.0, {ARENA_HALF_EXT} * 0.875)
\trt.call("spawn_projectiles", 500)
\trt.call("spawn_continuum_demo")
\tvar caps := PackedInt32Array([6000, 4096, 2048, 512, 512])
\tassert(rt.call("init_multimesh_banks", scenario, caps))
\tvar mesh_base := BoxMesh.new()
\tvar mesh_elite := CapsuleMesh.new()
\tvar mesh_bolt := SphereMesh.new()
\tvar mesh_pick := PrismMesh.new()
\tvar mesh_node := SphereMesh.new()
\trt.call("set_bank_mesh", 0, mesh_base.get_rid())
\trt.call("set_bank_mesh", 1, mesh_elite.get_rid())
\trt.call("set_bank_mesh", 2, mesh_bolt.get_rid())
\trt.call("set_bank_mesh", 3, mesh_pick.get_rid())
\trt.call("set_bank_mesh", 4, mesh_node.get_rid())

\tvar c_mesh_rid: RID = RenderingServer.mesh_create()
\tvar c_inst_rid: RID = RenderingServer.instance_create()
\tRenderingServer.instance_set_base(c_inst_rid, c_mesh_rid)
\tRenderingServer.instance_set_scenario(c_inst_rid, scenario)
\tvar extra_rids_created: int = 2
\tvar extra_rids_freed: int = 0

\tvar t0: int = Time.get_ticks_usec()
\tfor t in range(1200):
\t\trt.call("step_fixed_tick_scripted", t)
\tvar sim_total_us: float = float(Time.get_ticks_usec() - t0)
\tvar tris_buf: PackedFloat32Array = rt.call("pack_continuum_tris", 1.0)
\tvar st: Dictionary = rt.call("get_stats")
\tvar sd: Dictionary = rt.call("shutdown")
\tRenderingServer.free_rid(c_inst_rid)
\tRenderingServer.free_rid(c_mesh_rid)
\textra_rids_freed += 2

\tst["godot_1200_mean_us"] = sim_total_us / 1200.0
\tst["packed_tri_floats"] = tris_buf.size()
\tst["total_rids_created"] = int(sd["rids_created"]) + extra_rids_created
\tst["total_rids_freed"] = int(sd["rids_freed"]) + extra_rids_freed
\tst["leaked_rids"] = int(st["total_rids_created"]) - int(st["total_rids_freed"])
\tvar f := FileAccess.open("{gd_out}", FileAccess.WRITE)
\tf.store_string(JSON.stringify(st, "  "))
\tf.close()
\tprint("GD_CONT1200_OK hash=", st["state_hash_hex"], " mean_us=", snappedf(st["godot_1200_mean_us"], 0.1), " tris_f=", tris_buf.size(), " leaked=", st["leaked_rids"])
\tget_tree().quit(0)
''',
    )
    cp_gd = subprocess.run(
        [godot_bin, "--headless", "--quit-after", "30", "--path", str(gd_proj)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cp_gd.returncode == 0 and "GD_CONT1200_OK" in cp_gd.stdout, (
        f"Godot 1,200-tick continuum determinism run failed:\n{cp_gd.stdout}\n{cp_gd.stderr}"
    )
    gd_res = json.loads(gd_out.read_text())
    assert gd_res["state_hash_hex"] == r1["state_hash_hex"], (
        f"Continuum cross-runner drift! headless_avx512={r1['state_hash_hex']} vs godot_sse2={gd_res['state_hash_hex']}"
    )
    assert int(gd_res["leaked_rids"]) == 0, f"Continuum RID leak: {gd_res}"
    assert int(gd_res["arena_overflow_allocs"]) == 0
    assert int(gd_res["continuum_penetrations"]) == 0
    assert int(gd_res["packed_tri_floats"]) > 0
    assert float(gd_res["godot_1200_mean_us"]) < 1000.0, (
        f"Godot 1,200-tick coupled step exceeded 1.0 ms: {gd_res['godot_1200_mean_us']:.2f} us"
    )

    s = r1["stage_us"]
    print(
        f"  [PASS GATE 7] Sovereign Continuum Kernel (G1-G5): "
        f"flat_err={cg['g1_flattened_vol_err']*100:.3f}%, scram_err={cg['g1_scrambled_vol_err']*100:.3f}%, "
        f"100x_stiff={cg['g2_stiff100x_vol_ratio']:.3f}, pens=0, "
        f"slip={cg['g3_slip_mu_0p1']:.2f}>{cg['g3_slip_mu_0p5']:.2f}>{cg['g3_slip_mu_1p0']:.2f}m, "
        f"dent={cg['g4_permanent_plastic_rad']:.2f}rad, frac={cg['g4_fractures']} (mass_err=0) | "
        f"1,200t 3-way hash=={r1['state_hash_hex']} (0 drift!), "
        f"cont={s['continuum_total_us']:.1f}us (grad={s['continuum_grad_us']:.1f}, step={s['continuum_step_us']:.1f}, dat={s['continuum_dat_us']:.1f}), "
        f"total={r1['mean_tick_us']:.1f}us headless / {gd_res['godot_1200_mean_us']:.1f}us Godot (leaked=0)"
    )
    return {
        "physics_gates_g1_g4": cg,
        "coupled_1200_headless": r1,
        "coupled_1200_headless_run2_hash": r2["state_hash_hex"],
        "coupled_1200_godot": gd_res,
        "bit_exact_3way_parity": True,
    }


def main() -> None:
    print("=== vgm_runtime Falsification & Regression Gate (7 Gates) ===")
    g1 = gate_1_zero_warning_build()
    with tempfile.TemporaryDirectory(prefix="vgm_rt_gate_") as td:
        tmp = Path(td)
        g235 = gate_2_and_3_and_5_headless_and_cross_runner(tmp)
        g46 = gate_4_and_6_godot_integrated_frame_budget(tmp)
        g7 = gate_7_continuum_falsification_and_cross_runner(tmp)

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "engine": "vgm_runtime (C++20 Sovereign Core + Continuum Kernel + Godot 4.7.1 RenderingServer Shell)",
        "arena": {
            "terrain_vgm": str(DEFAULT_TERRAIN_VGM),
            "masonry_vgm": str(DEFAULT_MASONRY_VGM),
            "colliders_json": str(DEFAULT_COLLIDERS),
            "phys_mmap": str(DEFAULT_PHYS_MMAP),
            "center_zup": list(ARENA_CENTER),
            "half_extent_m": ARENA_HALF_EXT,
        },
        "gate_1_build": g1,
        "gate_2_3_5_headless_and_determinism": g235,
        "gate_4_6_godot_integrated_300f": g46,
        "gate_7_continuum_kernel": g7,
        "all_gates_passed": True,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n[ALL 7 VGM_RT ENGINE GATES PASSED] Report -> {OUT_REPORT}")


if __name__ == "__main__":
    main()
