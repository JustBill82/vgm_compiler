#!/usr/bin/env python3
"""Step 4 — Automated Falsification Audit (`usher_footprint_audit.json`).

Hard-fails (exits non-zero) if ANY invariant across the House of Usher
deterministic data footprint breaks:
  1. Provenance Integrity (100% exact byte-for-byte verification of all
     `atom_id` citations across all artifacts against `usher_corpus.sqlite`
     and `raw/pg932.txt`; 0 orphan or hallucinated quotes; 100% prior bounds).
  2. Topological Walkability & Clearance (continuous navigable graph from
     `causeway_start` -> `entrance_hall` -> `roderick_studio` /
     `narrator_chamber` -> `subterranean_copper_vault` for a 0.80 m x 1.90 m
     player capsule; 0 un-bridged elevation jumps; 0 pairwise room overlaps).
  3. Narrative Geometric Invariants (studio window sill >= 2.60 m above floor;
     copper vault >= 50% horizontal overlap beneath narrator chamber & strictly
     below grade z_max < 0.0 m; front zigzag fissure roof_ridge -> >= 3
     inflections -> z <= 0.0 m on tarn shoreline inside causeway sightline cone;
     1-bit fissure state toggle; VGM2 L0_m = 512.0 dyadic consistency).
  4. Epistemic DOF Ledger (exact counts & percentages of TEXT_EXPLICIT,
     TEXT_RELATIONAL, and MONOGRAPH_PRIOR parameters).
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
from collections import deque
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
RAW_TXT = BASE_DIR / "raw" / "pg932.txt"
CORPUS_DB = BASE_DIR / "usher_corpus.sqlite"
CONSTRAINTS_JSON = BASE_DIR / "usher_textual_constraints.json"
PRIORS_JSON = BASE_DIR / "gothic_priors.json"
ANCHORS_JSON = BASE_DIR / "anchors.json"
MANIFEST_JSON = BASE_DIR / "usher_layers_manifest.json"
AUDIT_JSON = BASE_DIR / "usher_footprint_audit.json"

CAPSULE_DIAMETER_M = 0.80
CAPSULE_HEIGHT_M = 1.90


def collect_atom_refs(obj: Any, path: str = "$") -> list[tuple[str, int]]:
    """Recursively collect every atom_id integer reference from a JSON tree."""
    refs: list[tuple[str, int]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child_path = f"{path}.{k}"
            if k in ("atom_id", "source_atom_id") and isinstance(v, int):
                refs.append((child_path, v))
            elif k in ("atom_ids", "source_atom_ids", "supporting_atom_ids") and isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, int):
                        refs.append((f"{child_path}[{idx}]", item))
                    else:
                        refs.append((f"{child_path}[{idx}]", -1))
            elif k == "atom_index" and isinstance(v, dict):
                for ak, av in v.items():
                    refs.append((f"{child_path}.{ak}", int(av) if isinstance(av, int) else -1))
            else:
                refs.extend(collect_atom_refs(v, child_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            refs.extend(collect_atom_refs(item, f"{path}[{idx}]"))
    return refs


def aabb_overlap_volume(a: dict[str, Any], b: dict[str, Any]) -> float:
    dx = max(0.0, min(a["max"][0], b["max"][0]) - max(a["min"][0], b["min"][0]))
    dy = max(0.0, min(a["max"][1], b["max"][1]) - max(a["min"][1], b["min"][1]))
    dz = max(0.0, min(a["max"][2], b["max"][2]) - max(a["min"][2], b["min"][2]))
    return dx * dy * dz


def point_to_aabb_xy_dist(pt: list[float], aabb: dict[str, Any]) -> float:
    dx = max(aabb["min"][0] - pt[0], 0.0, pt[0] - aabb["max"][0])
    dy = max(aabb["min"][1] - pt[1], 0.0, pt[1] - aabb["max"][1])
    return math.hypot(dx, dy)


def main() -> None:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    raw_bytes = RAW_TXT.read_bytes()
    raw_text = raw_bytes.decode("utf-8")
    raw_sha256_disk = hashlib.sha256(raw_bytes).hexdigest()

    constraints = json.loads(CONSTRAINTS_JSON.read_text(encoding="utf-8"))
    priors_doc = json.loads(PRIORS_JSON.read_text(encoding="utf-8"))
    priors = priors_doc["priors"]
    anchors = json.loads(ANCHORS_JSON.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))

    # ==================================================================
    # SUITE 1: PROVENANCE INTEGRITY
    # ==================================================================
    conn = sqlite3.connect(str(CORPUS_DB))
    doc_row = conn.execute(
        "SELECT doc_id, source_url, raw_sha256, clean_sha256, char_count, body_char_start, body_char_end FROM documents"
    ).fetchone()
    check(doc_row is not None, "documents table is empty")
    if doc_row is not None:
        _, _, db_raw_sha, db_clean_sha, db_char_count, b_start, b_end = doc_row
        check(db_raw_sha == raw_sha256_disk, f"raw_sha256 mismatch: db={db_raw_sha} disk={raw_sha256_disk}")
        clean_slice = raw_text[b_start:b_end]
        clean_sha_calc = hashlib.sha256(clean_slice.encode("utf-8")).hexdigest()
        check(db_clean_sha == clean_sha_calc, "clean_sha256 mismatch against raw_text[body_start:body_end]")
        check(db_char_count == len(clean_slice), "char_count mismatch against clean_slice")

    para_rows = conn.execute("SELECT para_id, char_start, char_end, text FROM paragraphs").fetchall()
    para_map = {r[0]: r for r in para_rows}
    para_mismatches = sum(1 for _, s, e, t in para_rows if raw_text[s:e] != t)
    check(para_mismatches == 0, f"{para_mismatches} paragraph offset/text mismatches against raw/pg932.txt")

    sent_rows = conn.execute("SELECT sent_id, para_id, char_start, char_end, text FROM sentences").fetchall()
    sent_map = {r[0]: r for r in sent_rows}
    sent_mismatches = sum(1 for _, _, s, e, t in sent_rows if raw_text[s:e] != t)
    check(sent_mismatches == 0, f"{sent_mismatches} sentence offset/text mismatches against raw/pg932.txt")

    # Verify FTS5 virtual table is queryable and non-empty
    fts_hits = conn.execute("SELECT count(*) FROM paragraphs_fts WHERE paragraphs_fts MATCH 'tarn'").fetchone()[0]
    check(fts_hits > 0, "paragraphs_fts MATCH 'tarn' returned 0 hits")

    atom_rows = conn.execute(
        "SELECT atom_id, para_id, sent_id, char_start, char_end, verbatim_quote, category, epistemic_confidence "
        "FROM source_atoms ORDER BY atom_id"
    ).fetchall()
    valid_atom_ids: set[int] = set()
    atom_quote_mismatches = 0
    atom_parent_mismatches = 0
    for aid, pid, sid, cs, ce, quote, cat, conf in atom_rows:
        valid_atom_ids.add(aid)
        if raw_text[cs:ce] != quote:
            atom_quote_mismatches += 1
        p = para_map.get(pid)
        if p is None or not (p[1] <= cs and ce <= p[2]) or p[3][cs - p[1] : ce - p[1]] != quote:
            atom_parent_mismatches += 1
        s = sent_map.get(sid)
        if s is None or s[1] != pid:
            atom_parent_mismatches += 1
    conn.close()

    check(len(valid_atom_ids) > 0, "source_atoms table is empty")
    check(atom_quote_mismatches == 0, f"{atom_quote_mismatches} source_atoms fail raw_text[s:e] == verbatim_quote")
    check(atom_parent_mismatches == 0, f"{atom_parent_mismatches} source_atoms fail paragraph/sentence containment")

    # Verify JSON atom quotes match DB byte-for-byte
    json_atom_mismatches = 0
    db_atom_dict = {r[0]: r for r in atom_rows}
    for atom in constraints["source_atoms"]:
        aid = atom["atom_id"]
        row = db_atom_dict.get(aid)
        if (
            row is None
            or row[3] != atom["char_start"]
            or row[4] != atom["char_end"]
            or row[5] != atom["verbatim_quote"]
        ):
            json_atom_mismatches += 1
    check(json_atom_mismatches == 0, f"{json_atom_mismatches} JSON source_atoms diverge from SQLite")

    # Recursively audit EVERY atom_id citation across all JSON artifacts
    all_refs: list[tuple[str, int]] = []
    all_refs.extend(collect_atom_refs(constraints, "usher_textual_constraints.json"))
    all_refs.extend(collect_atom_refs(anchors, "anchors.json"))
    all_refs.extend(collect_atom_refs(manifest, "usher_layers_manifest.json"))

    orphan_refs = [(p, aid) for p, aid in all_refs if aid not in valid_atom_ids]
    check(len(orphan_refs) == 0, f"Found {len(orphan_refs)} orphan atom_id references: {orphan_refs[:5]}")

    # Verify Layer 3 archetypes each carry a valid uint32 source_atom_id
    l3_archetypes = manifest["layer_3_archetypes"]["archetypes"]
    bad_l3_atoms = [
        a["archetype_id"]
        for a in l3_archetypes
        if not isinstance(a.get("source_atom_id"), int)
        or not (0 < a["source_atom_id"] < (1 << 32))
        or a["source_atom_id"] not in valid_atom_ids
    ]
    check(len(bad_l3_atoms) == 0, f"Layer 3 archetypes missing valid uint32 source_atom_id: {bad_l3_atoms}")

    # ==================================================================
    # SUITE 2: TOPOLOGICAL WALKABILITY, CAPSULE CLEARANCE & ZERO OVERLAP
    # ==================================================================
    l2 = manifest["layer_2_tectonics"]
    rooms: dict[str, dict[str, Any]] = l2["rooms"]
    nav = l2["nav_graph"]
    nav_nodes: dict[str, dict[str, Any]] = nav["nodes"]
    nav_edges: list[dict[str, Any]] = nav["edges"]

    # 2a. Pairwise room interior volume overlap check
    room_names = sorted(rooms.keys())
    overlapping_pairs: list[dict[str, Any]] = []
    for i in range(len(room_names)):
        for j in range(i + 1, len(room_names)):
            ra, rb = room_names[i], room_names[j]
            vol = aabb_overlap_volume(rooms[ra]["interior_aabb"], rooms[rb]["interior_aabb"])
            if vol > 1e-6:
                overlapping_pairs.append({"room_a": ra, "room_b": rb, "overlap_m3": round(vol, 6)})
    check(len(overlapping_pairs) == 0, f"Pairwise room overlaps detected: {overlapping_pairs}")

    # 2b. Capsule clearance on all nodes & edges + zero un-bridged elevation jumps
    capsule_failures: list[str] = []
    elevation_jump_failures: list[str] = []
    portal_alignment_failures: list[str] = []

    for nid, nspec in nav_nodes.items():
        if nspec["clear_width_m"] < CAPSULE_DIAMETER_M:
            capsule_failures.append(f"node {nid} width {nspec['clear_width_m']} < {CAPSULE_DIAMETER_M}")
        if nspec["clear_height_m"] < CAPSULE_HEIGHT_M:
            capsule_failures.append(f"node {nid} height {nspec['clear_height_m']} < {CAPSULE_HEIGHT_M}")

    adj: dict[str, list[str]] = {nid: [] for nid in nav_nodes}
    for edge in nav_edges:
        u, v = edge["from"], edge["to"]
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

        if edge["clear_width_m"] < CAPSULE_DIAMETER_M:
            capsule_failures.append(f"edge {edge['edge_id']} width {edge['clear_width_m']} < {CAPSULE_DIAMETER_M}")
        if edge["clear_height_m"] < CAPSULE_HEIGHT_M:
            capsule_failures.append(f"edge {edge['edge_id']} height {edge['clear_height_m']} < {CAPSULE_HEIGHT_M}")

        dz = abs(float(edge["to_z"]) - float(edge["from_z"]))
        if dz > 0.05:
            if not edge.get("bridged_by_stairs"):
                elevation_jump_failures.append(f"edge {edge['edge_id']} has un-bridged dz={dz:.3f} m")
            else:
                risers = int(edge["stair_risers"])
                riser_m = float(edge["stair_riser_m"])
                if abs(risers * riser_m - dz) > 0.01 or riser_m > 0.20:
                    elevation_jump_failures.append(
                        f"edge {edge['edge_id']} stair mismatch: {risers}*{riser_m} != {dz:.3f}"
                    )

        # Verify portal center is adjacent to both endpoint room AABBs (within wall thickness <= 1.0 m)
        pc = edge["portal_center"]
        for endpoint in (u, v):
            rid = nav_nodes[endpoint].get("room_id")
            if rid is not None:
                dist = point_to_aabb_xy_dist(pc, rooms[rid]["interior_aabb"])
                if dist > 1.05:
                    portal_alignment_failures.append(
                        f"edge {edge['edge_id']} portal {pc[:2]} is {dist:.2f} m away from room {rid}"
                    )

    check(len(capsule_failures) == 0, f"Capsule clearance failures: {capsule_failures}")
    check(len(elevation_jump_failures) == 0, f"Un-bridged elevation jumps: {elevation_jump_failures}")
    check(len(portal_alignment_failures) == 0, f"Portal alignment failures: {portal_alignment_failures}")

    # 2c. BFS reachability from causeway_start to all required narrative destinations
    visited: set[str] = {"causeway_start"}
    q: deque[str] = deque(["causeway_start"])
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, []):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)

    required_targets = [
        "causeway_start",
        "entrance_hall",
        "roderick_studio",
        "narrator_chamber",
        "subterranean_copper_vault",
    ]
    unreachable = [t for t in required_targets if t not in visited]
    check(len(unreachable) == 0, f"Unreachable required nodes from causeway_start: {unreachable}")
    check(len(visited) == len(nav_nodes), f"Disconnected nav nodes: {set(nav_nodes) - visited}")

    # ==================================================================
    # SUITE 3: NARRATIVE GEOMETRIC INVARIANTS
    # ==================================================================
    # 3a. Studio window sill height >= 2.60 m above floor
    studio = rooms["roderick_studio"]
    studio_sill_deltas = [round(w["sill_z"] - studio["floor_z"], 4) for w in studio["windows"]]
    min_studio_sill_delta = min(studio_sill_deltas) if studio_sill_deltas else 0.0
    check(
        len(studio_sill_deltas) > 0 and min_studio_sill_delta >= 2.60,
        f"Studio window sill height above floor ({min_studio_sill_delta} m) < 2.60 m",
    )
    for w in studio["windows"]:
        check(w["head_z"] < studio["ceiling_z"], f"Studio window {w['window_id']} exceeds ceiling")

    # 3b. Narrator chamber operable casements
    narr = rooms["narrator_chamber"]
    narr_sill_deltas = [round(w["sill_z"] - narr["floor_z"], 4) for w in narr["windows"]]
    check(
        len(narr_sill_deltas) > 0 and all(0.75 <= d <= 1.25 for d in narr_sill_deltas),
        f"Narrator chamber casement sill heights out of operable range: {narr_sill_deltas}",
    )

    # 3c. Subterranean copper vault horizontal overlap >= 50% with narrator chamber + below grade
    cv = rooms["subterranean_copper_vault"]
    cv_box = cv["interior_aabb"]
    nc_box = narr["interior_aabb"]
    ix = max(0.0, min(cv_box["max"][0], nc_box["max"][0]) - max(cv_box["min"][0], nc_box["min"][0]))
    iy = max(0.0, min(cv_box["max"][1], nc_box["max"][1]) - max(cv_box["min"][1], nc_box["min"][1]))
    cv_area = cv_box["size"][0] * cv_box["size"][1]
    vault_overlap_pct = round(100.0 * (ix * iy) / cv_area, 2)
    check(vault_overlap_pct >= 50.0, f"Copper vault XY overlap beneath narrator chamber is {vault_overlap_pct}% < 50%")
    check(cv_box["max"][2] < 0.0, f"Copper vault z_max ({cv_box['max'][2]} m) is not strictly below tarn grade 0.0 m")
    check(
        cv_box["max"][2] + 6.45 <= nc_box["min"][2],
        f"Copper vault overburden violation: {cv_box['max'][2]} + 6.45 > {nc_box['min'][2]}",
    )
    check(len(cv.get("windows", [])) == 0, "Subterranean copper vault must have 0 exterior windows")

    # Vault strictly inside manor exterior XY footprint
    env_box = l2["manor_exterior_envelope"]["footprint_aabb"]
    check(
        env_box["min"][0] < cv_box["min"][0]
        and cv_box["max"][0] < env_box["max"][0]
        and env_box["min"][1] < cv_box["min"][1]
        and cv_box["max"][1] < env_box["max"][1],
        "Copper vault not strictly inside manor main exterior walls",
    )

    # 3d. Front zigzag fissure invariants
    fissure = l2["fissure_system"]
    poly = fissure["fissure_polyline"]
    roof_ridge_z = l2["manor_exterior_envelope"]["roof_ridge_z"]
    check(abs(poly[0][2] - roof_ridge_z) <= 1e-3, f"Fissure start z={poly[0][2]} != roof_ridge_z={roof_ridge_z}")
    check(abs(poly[0][1] - 0.0) <= 1e-3, f"Fissure start y={poly[0][1]} not on front facade y=0.0")
    check(poly[-1][2] <= 0.0, f"Fissure end z={poly[-1][2]} > 0.0 (does not reach tarn datum)")
    check(all(p[1] <= 1e-3 for p in poly), "Fissure leaves front (causeway-facing) wall plane")

    # Count genuine zigzag lateral inflection vertices (dx sign reversals) and monotonic Z descent
    z_descending = all(poly[i][2] > poly[i + 1][2] for i in range(len(poly) - 1))
    check(z_descending, "Fissure polyline is not strictly descending from roof_ridge to tarn")
    dxs = [poly[i + 1][0] - poly[i][0] for i in range(len(poly) - 1)]
    inflections = sum(1 for i in range(len(dxs) - 1) if dxs[i] * dxs[i + 1] < 0.0)
    check(inflections >= 3, f"Fissure zigzag inflection count {inflections} < 3")

    # Sightline cone check from causeway eye looking +Y
    eye = fissure["causeway_sightline_eye"]
    sdir = fissure["causeway_sightline_dir"]
    dn = math.hypot(sdir[0], sdir[1])
    sx, sy = sdir[0] / dn, sdir[1] / dn
    max_horiz_angle_deg = 0.0
    for pt in poly:
        vx, vy = pt[0] - eye[0], pt[1] - eye[1]
        vn = math.hypot(vx, vy)
        cos_a = max(-1.0, min(1.0, (vx * sx + vy * sy) / vn))
        ang = math.degrees(math.acos(cos_a))
        max_horiz_angle_deg = max(max_horiz_angle_deg, ang)
    causeway_half_fov_deg = anchors["vistas"][0]["horizontal_half_fov_deg"]
    check(
        max_horiz_angle_deg <= causeway_half_fov_deg,
        f"Fissure vertex outside causeway sightline cone: {max_horiz_angle_deg:.2f} deg > {causeway_half_fov_deg} deg",
    )

    # 1-bit fissure state toggle check
    st = fissure["state_toggle_1bit"]
    check(
        st["state_0_intact_fissured"]["bit"] == 0
        and st["state_0_intact_fissured"]["through_wall"] is False
        and st["state_1_split_collapsing"]["bit"] == 1
        and st["state_1_split_collapsing"]["through_wall"] is True
        and st["state_1_split_collapsing"]["aperture_width_m"] > st["state_0_intact_fissured"]["aperture_width_m"] * 20.0,
        "1-bit fissure state toggle failed structural separation check",
    )

    # 3e. VGM2 Dyadic & Roughness Contrast Checks
    vgm = anchors["vgm2_dyadic_frame"]
    check(vgm["L0_m"] == 512.0, f"VGM2 L0_m must be 512.0, got {vgm['L0_m']}")
    check(vgm["tarn_water_datum_z_m"] == 0.0, "VGM2 tarn_water_datum_z_m must be 0.0")
    for tname, tspec in vgm["tiers"].items():
        d = tspec["vgm_forge_dyadic_depth_d"]
        k = tspec["L0_subdivision_k"]
        expected_step = 1.0 / float(1 << d)
        check(
            abs(tspec["step_m"] - expected_step) < 1e-12 and abs(512.0 / float(1 << k) - expected_step) < 1e-12,
            f"VGM2 tier {tname} dyadic math mismatch",
        )
    delta_r = l2["weathering_sdf_weights"]["roughness_contrast_delta_r"]
    check(delta_r >= 0.55, f"Roughness contrast delta_r={delta_r} < 0.55")

    # ==================================================================
    # SUITE 4: EPISTEMIC DOF LEDGER AUDIT
    # ==================================================================
    ledger = manifest["epistemic_parameter_ledger"]
    dof_counts = {"TEXT_EXPLICIT": 0, "TEXT_RELATIONAL": 0, "MONOGRAPH_PRIOR": 0}
    ledger_errors: list[str] = []
    for entry in ledger:
        origin = entry.get("epistemic_origin")
        if origin not in dof_counts:
            ledger_errors.append(f"{entry.get('param_id')}: invalid epistemic_origin '{origin}'")
            continue
        dof_counts[origin] += 1
        if origin in ("TEXT_EXPLICIT", "TEXT_RELATIONAL"):
            if not entry.get("atom_ids"):
                ledger_errors.append(f"{entry['param_id']}: {origin} missing atom_ids")
        elif origin == "MONOGRAPH_PRIOR":
            pid = entry.get("prior_id")
            if pid not in priors:
                ledger_errors.append(f"{entry['param_id']}: unknown prior_id '{pid}'")
            else:
                p = priors[pid]
                v = float(entry["value"])
                if not (float(p["min"]) - 1e-9 <= v <= float(p["max"]) + 1e-9):
                    ledger_errors.append(f"{entry['param_id']}={v} out of prior {pid} bounds [{p['min']}, {p['max']}]")

    check(len(ledger_errors) == 0, f"Epistemic ledger errors: {ledger_errors}")
    total_dof = sum(dof_counts.values())
    check(total_dof > 0, "Epistemic DOF ledger is empty")

    dof_report = {
        "total_parameters": total_dof,
        "counts": dof_counts,
        "percentages": {
            k: round(100.0 * v / max(1, total_dof), 2) for k, v in dof_counts.items()
        },
    }

    audit_report = {
        "schema_version": "usher_footprint_audit_v1",
        "overall_pass": len(failures) == 0,
        "failure_count": len(failures),
        "failures": failures,
        "suite_1_provenance_integrity": {
            "pass": (
                para_mismatches == 0
                and sent_mismatches == 0
                and atom_quote_mismatches == 0
                and atom_parent_mismatches == 0
                and json_atom_mismatches == 0
                and len(orphan_refs) == 0
                and len(bad_l3_atoms) == 0
            ),
            "raw_sha256_verified": doc_row[2] == raw_sha256_disk if doc_row else False,
            "paragraphs_verified": len(para_rows),
            "sentences_verified": len(sent_rows),
            "source_atoms_verified": len(valid_atom_ids),
            "total_json_atom_citations_audited": len(all_refs),
            "orphan_or_hallucinated_citations": len(orphan_refs),
            "fts5_tarn_hits": fts_hits,
        },
        "suite_2_walkability_and_clearance": {
            "pass": (
                len(overlapping_pairs) == 0
                and len(capsule_failures) == 0
                and len(elevation_jump_failures) == 0
                and len(portal_alignment_failures) == 0
                and len(unreachable) == 0
            ),
            "player_capsule_m": {"diameter": CAPSULE_DIAMETER_M, "height": CAPSULE_HEIGHT_M},
            "rooms_audited": len(rooms),
            "pairwise_room_overlaps": len(overlapping_pairs),
            "nav_nodes_reachable": f"{len(visited)}/{len(nav_nodes)}",
            "required_destinations_reached": required_targets if not unreachable else [],
            "unbridged_elevation_jumps": len(elevation_jump_failures),
            "capsule_clearance_violations": len(capsule_failures),
        },
        "suite_3_narrative_geometric_invariants": {
            "pass": (
                min_studio_sill_delta >= 2.60
                and vault_overlap_pct >= 50.0
                and cv_box["max"][2] < 0.0
                and inflections >= 3
                and poly[-1][2] <= 0.0
                and max_horiz_angle_deg <= causeway_half_fov_deg
            ),
            "studio_min_window_sill_above_floor_m": min_studio_sill_delta,
            "narrator_casement_sill_above_floor_m": narr_sill_deltas,
            "copper_vault_xy_overlap_beneath_narrator_pct": vault_overlap_pct,
            "copper_vault_z_max_m": cv_box["max"][2],
            "copper_vault_overburden_to_narrator_m": round(nc_box["min"][2] - cv_box["max"][2], 4),
            "copper_vault_exterior_windows": len(cv.get("windows", [])),
            "fissure_start_z_m": poly[0][2],
            "fissure_roof_ridge_z_m": roof_ridge_z,
            "fissure_end_z_m": poly[-1][2],
            "fissure_zigzag_inflections": inflections,
            "fissure_max_causeway_sightline_angle_deg": round(max_horiz_angle_deg, 3),
            "causeway_sightline_half_fov_deg": causeway_half_fov_deg,
            "vgm2_L0_m": vgm["L0_m"],
            "roughness_contrast_delta_r": delta_r,
        },
        "suite_4_epistemic_dof_ledger": dof_report,
    }

    AUDIT_JSON.write_text(json.dumps(audit_report, indent=2) + "\n", encoding="utf-8")

    print(f"[04_audit_usher_footprint] Wrote {AUDIT_JSON}")
    print(f"  OVERALL PASS: {audit_report['overall_pass']} (failures={len(failures)})")
    print(
        f"  Suite 1 Provenance: {len(valid_atom_ids)} atoms, "
        f"{len(all_refs)} JSON citations audited, {len(orphan_refs)} orphans"
    )
    print(
        f"  Suite 2 Walkability: {len(visited)}/{len(nav_nodes)} reachable, "
        f"{len(overlapping_pairs)} room overlaps, {len(elevation_jump_failures)} un-bridged jumps"
    )
    print(
        f"  Suite 3 Invariants: studio_sill={min_studio_sill_delta} m (>=2.60), "
        f"vault_overlap={vault_overlap_pct}% (>=50%), vault_z_max={cv_box['max'][2]} m (<0), "
        f"fissure_inflections={inflections} (>=3), fissure_end_z={poly[-1][2]} m (<=0), "
        f"sightline_max={max_horiz_angle_deg:.2f} deg (<={causeway_half_fov_deg} deg)"
    )
    print(
        f"  Suite 4 Epistemic DOF Ledger ({total_dof} params): "
        f"TEXT_EXPLICIT={dof_counts['TEXT_EXPLICIT']} ({dof_report['percentages']['TEXT_EXPLICIT']}%), "
        f"TEXT_RELATIONAL={dof_counts['TEXT_RELATIONAL']} ({dof_report['percentages']['TEXT_RELATIONAL']}%), "
        f"MONOGRAPH_PRIOR={dof_counts['MONOGRAPH_PRIOR']} ({dof_report['percentages']['MONOGRAPH_PRIOR']}%)"
    )

    if failures:
        print("\nAUDIT FAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
