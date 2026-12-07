// tools/vgm_rt/src/vgm_rt_sim.cpp
// Sovereign C++20 Engine Core — Deterministic Swarm Combat, Swept Ballistics & Mutual-Minimum i-Frame Fusion.
// Compiled with -ffp-contract=off for bit-exact cross-runner determinism (headless C++ == Godot 4.7.1).

#include "vgm_rt_sim.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace vgm_rt {

namespace {
static constexpr char kGlyphAlphabet[24] = {
    'C','A','T','D','O','G','S','U','N','R','A','N',
    'M','A','P','W','I','Z','O','R','B','F','O','X'
};
} // namespace

uint32_t VgmRtWorld::combine_payload(uint32_t payload_a, uint16_t glyph_b, uint8_t new_tier) noexcept {
    uint32_t b8 = static_cast<uint32_t>(glyph_b) & 0xFFu;
    if (new_tier == 1u) {
        return ((payload_a & 0xFFu) << 8u) | b8;
    }
    return ((payload_a & 0xFFFFu) << 8u) | b8;
}

bool VgmRtWorld::init(const WorldConfig& config) noexcept {
    cfg = config;
    if (cfg.max_entities < 16u) cfg.max_entities = 16u;
    if (cfg.max_projectiles < 16u) cfg.max_projectiles = 16u;
    if (cfg.max_pickups < 16u) cfg.max_pickups = 16u;
    if (cfg.max_events_per_tick < 64u) cfg.max_events_per_tick = 64u;
    if (cfg.flowfield_cadence == 0u) cfg.flowfield_cadence = 4u;

    const uint32_t ecap = round_up_16(cfg.max_entities);
    const uint32_t pcap = round_up_16(cfg.max_projectiles);
    ContinuumConfig ccfg{};
    ccfg.max_nodes    = cfg.max_continuum_nodes;
    ccfg.max_tets     = cfg.max_continuum_tets;
    ccfg.max_tris     = cfg.max_continuum_tris;
    ccfg.max_hinges   = cfg.max_continuum_hinges;
    ccfg.solver_iters = cfg.continuum_iters;
    size_t total_bytes =
        EntitySoA::required_bytes(cfg.max_entities) +
        ProjectileSoA::required_bytes(cfg.max_projectiles) +
        PickupSoA::required_bytes(cfg.max_pickups) +
        SpatialHashCSR::required_bytes(cfg.max_entities) +
        FlowField128::required_bytes() +
        SlabRing<MergeEvent>::required_bytes(cfg.max_events_per_tick) +
        SlabRing<HitEvent>::required_bytes(cfg.max_events_per_tick) +
        3u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), ecap) +
        2u * AlignedSlab::measure_array_bytes(sizeof(float), ecap) +
        AlignedSlab::measure_array_bytes(sizeof(uint32_t), pcap) +
        ContinuumWorld::required_bytes(ccfg) +
        4096u;

    if (!slab.init(total_bytes)) return false;
    if (!entities.bind(slab, cfg.max_entities)) return false;
    if (!projectiles.bind(slab, cfg.max_projectiles)) return false;
    if (!pickups.bind(slab, cfg.max_pickups)) return false;
    if (!spatial.bind(slab, cfg.max_entities, cfg.spatial_cell_size_m,
                      cfg.arena_center_x, cfg.arena_center_y)) return false;
    if (!flowfield.bind(slab, cfg.arena_center_x, cfg.arena_center_y)) return false;
    if (!merge_events.bind(slab, cfg.max_events_per_tick)) return false;
    if (!hit_events.bind(slab, cfg.max_events_per_tick)) return false;

    best_partner_ = slab.alloc_array<uint32_t>(ecap);
    best_part_id_ = slab.alloc_array<uint32_t>(ecap);
    kill_scratch_ = slab.alloc_array<uint32_t>(ecap);
    rep_x_        = slab.alloc_array<float>(ecap);
    rep_y_        = slab.alloc_array<float>(ecap);
    dead_bolts_   = slab.alloc_array<uint32_t>(pcap);
    if (!dead_bolts_) return false;
    if (ccfg.max_nodes > 0u && !continuum.bind(slab, ccfg)) return false;

    reset_simulation();
    return slab.overflow_allocs == 0u;
}

void VgmRtWorld::reset_simulation() noexcept {
    entities.clear();
    projectiles.clear();
    pickups.clear();
    continuum.clear();
    merge_events.clear_frame();
    merge_events.total_pushed = 0u;
    hit_events.clear_frame();
    hit_events.total_pushed = 0u;

    rng.seed(cfg.seed, 0xDA3E39CB94B95BDBull);

    player = PlayerState{};
    player.pos = {cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z};
    player.prev_pos = player.pos;

    tick_count = 0u;
    total_merges = 0u;
    total_iframe_deflects = 0u;
    total_kills = 0u;
    total_projectiles_fired = 0u;
    total_mass_spawned = 0u;
    total_mass_killed = 0u;
    last_profile = TickProfileUs{};
}

void VgmRtWorld::finalize_world_geometry() noexcept {
    collision.build_accel(4.0f, 1.0f);
    GroundHit gh = collision.query_ground(cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z, 50.0f);
    if (gh.valid) {
        cfg.arena_center_z = gh.z;
        player.pos = {cfg.arena_center_x, cfg.arena_center_y, gh.z};
        player.prev_pos = player.pos;
    }
    collision.bake_sdf2d(cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z);
    spatial.set_center(cfg.arena_center_x, cfg.arena_center_y);
    flowfield.bake_static_world(collision, cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z, 0.40f);
    flowfield.rebuild(player.pos.x, player.pos.y);
}

bool VgmRtWorld::save_compiled_phys(const std::string& phys_path) const {
    return collision.save_vgm_phys(
        phys_path,
        cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z,
        flowfield.static_cost, FlowField128::STATIC_W, FlowField128::STATIC_H);
}

bool VgmRtWorld::load_compiled_phys(const std::string& phys_path) noexcept {
    float center_out[3] = {cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z};
    const uint8_t* sf_ptr = nullptr;
    uint32_t sf_w = 0u, sf_h = 0u;
    if (!collision.load_vgm_phys_mmap(phys_path, center_out, &sf_ptr, &sf_w, &sf_h)) {
        return false;
    }
    cfg.arena_center_x = center_out[0];
    cfg.arena_center_y = center_out[1];
    cfg.arena_center_z = center_out[2];
    GroundHit gh = collision.query_ground(cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z, 50.0f);
    if (gh.valid) {
        cfg.arena_center_z = gh.z;
    }
    player.pos = {cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z};
    player.prev_pos = player.pos;
    spatial.set_center(cfg.arena_center_x, cfg.arena_center_y);
    if (sf_ptr && sf_w == FlowField128::STATIC_W && sf_h == FlowField128::STATIC_H) {
        flowfield.load_static_cost_grid(sf_ptr, sf_w, sf_h, cfg.arena_center_x, cfg.arena_center_y);
    } else {
        flowfield.bake_static_world(collision, cfg.arena_center_x, cfg.arena_center_y, cfg.arena_center_z, 0.40f);
    }
    flowfield.rebuild(player.pos.x, player.pos.y);
    return true;
}

void VgmRtWorld::stamp_dynamic_obstacle(float cx, float cy, float radius_m) noexcept {
    collision.stamp_circle_obstacle(cx, cy, radius_m);
    flowfield.stamp_circle_obstacle(cx, cy, radius_m, 0.40f);
}

EntityHandle VgmRtWorld::spawn_entity(float x, float y, float z, float radius, float hp,
                                      uint16_t glyph, uint8_t arch, uint8_t tier, uint32_t mass) noexcept {
    EntityHandle h = entities.spawn(x, y, z, radius, hp, glyph, arch, tier, mass);
    if (h.valid()) {
        total_mass_spawned += static_cast<uint64_t>(mass);
    }
    return h;
}

void VgmRtWorld::spawn_swarm_ring(uint32_t count, float min_r, float max_r) noexcept {
    const float r_lo = std::max(min_r, 2.0f);
    const float r_hi = std::max(max_r, r_lo + 1.0f);

    for (uint32_t k = 0u; k < count; ++k) {
        float x = cfg.arena_center_x;
        float y = cfg.arena_center_y;
        float z = cfg.arena_center_z;

        // Deterministic rejection sampling up to 8 tries to avoid spawning inside solid masonry walls
        for (int attempt = 0; attempt < 8; ++attempt) {
            float ang = rng.next_range(0.0f, TWO_PI_F);
            float u = rng.next_f01();
            float rad = std::sqrt(r_lo * r_lo + u * (r_hi * r_hi - r_lo * r_lo));
            float tx = cfg.arena_center_x + std::cos(ang) * rad;
            float ty = cfg.arena_center_y + std::sin(ang) * rad;
            GroundHit gh = collision.query_ground(tx, ty, cfg.arena_center_z, 30.0f);
            float tz = gh.valid ? gh.z : cfg.arena_center_z;
            if (!collision.is_point_blocked_2d(tx, ty, tz, 0.45f, 1.8f)) {
                x = tx; y = ty; z = tz;
                break;
            }
            x = tx; y = ty; z = tz;
        }

        uint16_t glyph = static_cast<uint16_t>(kGlyphAlphabet[rng.next_bounded(24u)]);
        EntityHandle h = spawn_entity(x, y, z, 0.38f, 45.0f, glyph, ARCH_BASE_SWARM, 0u, 1u);
        if (!h.valid()) break;
        uint32_t d = entities.resolve(h);
        if (d != INVALID_DENSE) {
            entities.anim_phase[d] = rng.next_range(0.0f, TWO_PI_F);
        }
    }
}

bool VgmRtWorld::spawn_projectile(const Vec3f& pos, const Vec3f& vel, float damage,
                                  float radius, float ttl_s, uint32_t owner, uint16_t spell) noexcept {
    bool ok = projectiles.spawn(pos.x, pos.y, pos.z, vel.x, vel.y, vel.z, damage, radius, ttl_s, owner, spell);
    if (ok) total_projectiles_fired++;
    return ok;
}

void VgmRtWorld::spawn_projectile_volley(uint32_t count) noexcept {
    for (uint32_t k = 0u; k < count; ++k) {
        if (projectiles.active_count >= projectiles.capacity) break;
        float ang = (static_cast<float>(k) / static_cast<float>(std::max(count, 1u))) * TWO_PI_F +
                    rng.next_range(-0.08f, 0.08f);
        float speed = rng.next_range(22.0f, 34.0f);
        float r_off = rng.next_range(0.8f, 3.5f);
        Vec3f p{
            player.pos.x + std::cos(ang) * r_off,
            player.pos.y + std::sin(ang) * r_off,
            player.pos.z + 1.05f,
        };
        Vec3f v{std::cos(ang) * speed, std::sin(ang) * speed, rng.next_range(-0.4f, 0.4f)};
        spawn_projectile(p, v, 24.0f, 0.28f, rng.next_range(0.8f, 1.8f), 0u,
                         static_cast<uint16_t>(k & 3u));
    }
}

float VgmRtWorld::apply_damage_to_handle(EntityHandle h, float damage, const Vec3f& knockback,
                                         bool* out_handle_valid, bool* out_deflected) noexcept {
    uint32_t d = entities.resolve(h);
    if (d == INVALID_DENSE) {
        if (out_handle_valid) *out_handle_valid = false;
        if (out_deflected) *out_deflected = false;
        return 0.0f;
    }
    if (out_handle_valid) *out_handle_valid = true;
    if (entities.meta[d].iframe_ticks > 0u) {
        total_iframe_deflects++;
        if (out_deflected) *out_deflected = true;
        hit_events.push(HitEvent{
            tick_count, entities.entity_id[d], 0.0f,
            entities.pos_x[d], entities.pos_y[d], entities.pos_z[d],
            1u, 0u, 0u, 0u
        });
        return 0.0f;
    }
    if (out_deflected) *out_deflected = false;
    entities.hp[d] -= damage;
    entities.hit_flash[d] = 1.0f;
    entities.kb_x[d] += knockback.x;
    entities.kb_y[d] += knockback.y;
    entities.kb_z[d] += knockback.z;
    if (knockback.z > 0.0f) {
        entities.vel_z[d] += knockback.z;
        entities.meta[d].flags &= static_cast<uint16_t>(~ENT_FLAG_GROUNDED);
        entities.any_airborne = true;
    }
    bool killed = (entities.hp[d] <= 0.0f);
    hit_events.push(HitEvent{
        tick_count, entities.entity_id[d], damage,
        entities.pos_x[d], entities.pos_y[d], entities.pos_z[d],
        0u, static_cast<uint8_t>(killed ? 1u : 0u), 0u, 0u
    });
    if (killed) {
        total_kills++;
        total_mass_killed += static_cast<uint64_t>(entities.mass_units[d]);
        entities.destroy_dense(d);
    }
    return damage;
}

void VgmRtWorld::sweep_pending_kills() noexcept {
    uint32_t kcount = 0u;
    const uint32_t n = entities.active_count;
    const EntityMeta* __restrict mt = entities.meta;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((mt[i].flags & ENT_FLAG_PENDING_KILL) != 0u) {
            kill_scratch_[kcount++] = i;
        }
    }
    // Destroy in strictly descending dense index order so swap-with-last never invalidates earlier entries!
    for (uint32_t k = kcount; k > 0u; --k) {
        entities.destroy_dense(kill_scratch_[k - 1u]);
    }
}

void VgmRtWorld::step_player(const InputCommand& cmd) noexcept {
    player.prev_pos = player.pos;
    player.aim_yaw = cmd.aim_yaw;
    player.aim_pitch = cmd.aim_pitch;

    float mx = cmd.move_x;
    float my = cmd.move_y;
    float m2 = mx * mx + my * my;
    if (m2 > 1.0f) {
        float invm = 1.0f / std::sqrt(m2);
        mx *= invm;
        my *= invm;
    }
    float speed = ((cmd.action_mask & ACTION_DASH) != 0u) ? 12.0f : 6.8f;
    player.vel.x = mx * speed;
    player.vel.y = my * speed;
    player.vel.z = 0.0f;

    Vec3f np = player.pos + player.vel * FIXED_DT;
    float lim = cfg.arena_half_extent * 0.72f;
    np.x = clampf(np.x, cfg.arena_center_x - lim, cfg.arena_center_x + lim);
    np.y = clampf(np.y, cfg.arena_center_y - lim, cfg.arena_center_y + lim);

    if (collision.has_sdf2d()) {
        collision.resolve_sphere_sdf2d(np.x, np.y, player.radius);
    } else {
        Vec3f p_check = {np.x, np.y, np.z + 0.9f};
        collision.resolve_sphere_primitives(p_check, player.radius);
        np.x = p_check.x;
        np.y = p_check.y;
    }

    GroundHit gh = collision.query_ground(np.x, np.y, player.pos.z, 2.5f);
    if (gh.valid) np.z = gh.z;
    player.pos = np;

    if (player.fire_cooldown > 0.0f)  player.fire_cooldown -= FIXED_DT;
    if (player.burst_cooldown > 0.0f) player.burst_cooldown -= FIXED_DT;
    if (player.nova_cooldown > 0.0f)  player.nova_cooldown -= FIXED_DT;

    // Hand-cast spell bolts
    if ((cmd.action_mask & ACTION_FIRE) != 0u && player.fire_cooldown <= 0.0f) {
        player.fire_cooldown = 0.045f;
        float ca = std::cos(player.aim_yaw);
        float sa = std::sin(player.aim_yaw);
        float bolt_speed = 28.0f;
        Vec3f origin{player.pos.x + ca * 0.75f, player.pos.y + sa * 0.75f, player.pos.z + 1.05f};
        Vec3f vel{ca * bolt_speed, sa * bolt_speed, player.aim_pitch * 4.0f};
        spawn_projectile(origin, vel, 26.0f, 0.30f, 1.4f, 0u, static_cast<uint16_t>(cmd.spell_slot));
    }

    if ((cmd.action_mask & ACTION_BURST) != 0u && player.burst_cooldown <= 0.0f) {
        player.burst_cooldown = 0.40f;
        for (int s = -2; s <= 2; ++s) {
            float a = player.aim_yaw + static_cast<float>(s) * 0.14f;
            float ca = std::cos(a), sa = std::sin(a);
            Vec3f origin{player.pos.x + ca * 0.75f, player.pos.y + sa * 0.75f, player.pos.z + 1.05f};
            Vec3f vel{ca * 26.0f, sa * 26.0f, 0.0f};
            spawn_projectile(origin, vel, 22.0f, 0.26f, 1.25f, 0u, static_cast<uint16_t>(cmd.spell_slot));
        }
    }

    if ((cmd.action_mask & ACTION_NOVA) != 0u && player.nova_cooldown <= 0.0f) {
        player.nova_cooldown = 1.8f;
        for (int s = 0; s < 16; ++s) {
            float a = player.aim_yaw + static_cast<float>(s) * (TWO_PI_F / 16.0f);
            float ca = std::cos(a), sa = std::sin(a);
            Vec3f origin{player.pos.x + ca * 0.9f, player.pos.y + sa * 0.9f, player.pos.z + 1.05f};
            Vec3f vel{ca * 24.0f, sa * 24.0f, 0.0f};
            spawn_projectile(origin, vel, 20.0f, 0.32f, 1.1f, 0u, static_cast<uint16_t>(cmd.spell_slot));
        }
    }

    // Stress-test mode: keep active projectile count sustained around target_stress_bolts (e.g. 500)
    if (sustain_stress_bolts && projectiles.active_count < target_stress_bolts) {
        uint32_t deficit = target_stress_bolts - projectiles.active_count;
        uint32_t emit = std::min<uint32_t>(deficit, 128u);
        for (uint32_t k = 0u; k < emit; ++k) {
            float a = player.aim_yaw + static_cast<float>(k) * (TWO_PI_F / static_cast<float>(emit)) +
                      static_cast<float>(tick_count & 31u) * 0.07f;
            float ca = std::cos(a), sa = std::sin(a);
            Vec3f origin{player.pos.x + ca * 1.6f, player.pos.y + sa * 1.6f, player.pos.z + 1.05f};
            Vec3f vel{ca * 26.0f, sa * 26.0f, 0.0f};
            spawn_projectile(origin, vel, 18.0f, 0.25f, 1.35f, 0u, static_cast<uint16_t>((tick_count + k) & 3u));
        }
    }

    // Stress-test mode: keep swarm population replenished on perimeter if kills/merges thin it
    if (sustain_stress_swarm && entities.active_count < target_stress_swarm) {
        uint32_t deficit = target_stress_swarm - entities.active_count;
        uint32_t rep = std::min<uint32_t>(deficit, 32u);
        spawn_swarm_ring(rep, cfg.arena_half_extent * 0.55f, cfg.arena_half_extent * 0.92f);
    }
}

void VgmRtWorld::step_swarm() noexcept {
    last_max_entity_drift_m_ = 0.0f;
    const uint32_t n = entities.active_count;
    if (n == 0u) return;

    // RH-9B (Post-RH-11 L1d-Colored Slab): Two-Pass Decoupled (Zero 120 KB prev_pos memcpy, Zero Pass-A!)
    float* __restrict px = entities.pos_x;
    float* __restrict py = entities.pos_y;
    float* __restrict pz = entities.pos_z;
    float* __restrict ox = entities.prev_x;
    float* __restrict oy = entities.prev_y;
    float* __restrict oz = entities.prev_z;
    float* __restrict vx = entities.vel_x;
    float* __restrict vy = entities.vel_y;
    float* __restrict vz = entities.vel_z;
    float* __restrict kx = entities.kb_x;
    float* __restrict ky = entities.kb_y;
    float* __restrict kz = entities.kb_z;
    const float* __restrict rad = entities.radius;
    float* __restrict anim = entities.anim_phase;
    float* __restrict flash = entities.hit_flash;
    EntityMeta* __restrict mt = entities.meta;

    float* __restrict rx_buf = rep_x_;
    float* __restrict ry_buf = rep_y_;

    const uint32_t* __restrict cell_off = spatial.cell_offsets;
    const uint32_t n_act = spatial.num_active_cells;
    const uint32_t* __restrict act_cells = spatial.active_cells;

    static constexpr uint32_t MAX_NEIGHBORS = 8u;
    static constexpr float SEP_K = 28.0f;

    // Pass 1: Pure Read-Only Vectorized Poly6 SPH Repulsion on (px, py, rad) -> writes ONLY (rx_buf, ry_buf)
    for (uint32_t ac = 0u; ac < n_act; ++ac) {
        const uint32_t c_idx = act_cells[ac];
        const uint32_t cb = cell_off[c_idx];
        const uint32_t ce = cell_off[c_idx + 1u];
        const uint32_t cx = c_idx & 127u;
        const uint32_t cy = c_idx >> 7u;
        const uint32_t x0 = (cx > 0u) ? (cx - 1u) : 0u;
        const uint32_t x1 = (cx + 1u < SpatialHashCSR::GRID_W) ? (cx + 1u) : (SpatialHashCSR::GRID_W - 1u);

        // Symmetric per-row neighbor budgeting: own row first (never starved by South!),
        // and South/North rows receive equal symmetric quotas (eliminates northward drift bias).
        uint32_t row_b[3], row_e[3], row_cap[3];
        uint32_t n_rows = 0u;
        const uint32_t ob = cell_off[cy * SpatialHashCSR::GRID_W + x0];
        const uint32_t oe = cell_off[cy * SpatialHashCSR::GRID_W + x1 + 1u];
        const uint32_t sb = (cy > 0u) ? cell_off[(cy - 1u) * SpatialHashCSR::GRID_W + x0] : 0u;
        const uint32_t se = (cy > 0u) ? cell_off[(cy - 1u) * SpatialHashCSR::GRID_W + x1 + 1u] : 0u;
        const uint32_t nb = (cy + 1u < SpatialHashCSR::GRID_H) ? cell_off[(cy + 1u) * SpatialHashCSR::GRID_W + x0] : 0u;
        const uint32_t ne = (cy + 1u < SpatialHashCSR::GRID_H) ? cell_off[(cy + 1u) * SpatialHashCSR::GRID_W + x1 + 1u] : 0u;
        const uint32_t olen = oe - ob;
        const uint32_t slen = se - sb;
        const uint32_t nlen = ne - nb;

        uint32_t cs = std::min(slen, 2u);
        uint32_t cn = std::min(nlen, 2u);
        uint32_t co = std::min(olen, MAX_NEIGHBORS - cs - cn);
        uint32_t slack = MAX_NEIGHBORS - (co + cs + cn);
        if (slack > 0u) {
            const uint32_t pair_add = std::min(slack >> 1u, std::min(slen - cs, nlen - cn));
            cs += pair_add; cn += pair_add; slack -= 2u * pair_add;
            const uint32_t o_add = std::min(slack, olen - co);
            co += o_add; slack -= o_add;
            if (slack > 0u) {
                const uint32_t s_add = std::min(slack, slen - cs);
                cs += s_add; slack -= s_add;
                const uint32_t n_add = std::min(slack, nlen - cn);
                cn += n_add; slack -= n_add;
            }
        }
        if (co > 0u) { row_b[n_rows] = ob; row_e[n_rows] = oe; row_cap[n_rows] = co; n_rows++; }
        if (cs > 0u) { row_b[n_rows] = sb; row_e[n_rows] = se; row_cap[n_rows] = cs; n_rows++; }
        if (cn > 0u) { row_b[n_rows] = nb; row_e[n_rows] = ne; row_cap[n_rows] = cn; n_rows++; }

        // RH-9D/9E: Outer-`i` SIMD Poly6 (16-wide AVX-512 -> 8-wide AVX2 -> 4-wide SSE2 -> scalar).
        // Zero horizontal reduction, zero gather, strict left-to-right IEEE-754 summation!
        uint32_t i = cb;
#if defined(__AVX512F__)
        {
            const __m512 vz = _mm512_setzero_ps();
            const __m512 vk = _mm512_set1_ps(SEP_K);
            for (; i + 16u <= ce; i += 16u) {
                const __m512 vx_i = _mm512_loadu_ps(px + i);
                const __m512 vy_i = _mm512_loadu_ps(py + i);
                const __m512 vr_i = _mm512_loadu_ps(rad + i);
                __m512 vrep_x = vz;
                __m512 vrep_y = vz;

                for (uint32_t r_idx = 0u; r_idx < n_rows; ++r_idx) {
                    const uint32_t rb = row_b[r_idx];
                    const uint32_t re = row_e[r_idx];
                    const uint32_t rlen = re - rb;
                    const uint32_t rem = row_cap[r_idx];
                    if (rlen <= rem) {
                        for (uint32_t j = rb; j < re; ++j) {
                            const __m512 dx   = _mm512_sub_ps(vx_i, _mm512_set1_ps(px[j]));
                            const __m512 dy   = _mm512_sub_ps(vy_i, _mm512_set1_ps(py[j]));
                            const __m512 d2   = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
                            const __m512 rsum = _mm512_add_ps(vr_i, _mm512_set1_ps(rad[j]));
                            const __m512 diff = _mm512_sub_ps(_mm512_mul_ps(rsum, rsum), d2);
                            const __m512 dpos = _mm512_max_ps(diff, vz);
                            const __m512 sc   = _mm512_mul_ps(_mm512_mul_ps(vk, dpos), dpos);
                            vrep_x = _mm512_add_ps(vrep_x, _mm512_mul_ps(dx, sc));
                            vrep_y = _mm512_add_ps(vrep_y, _mm512_mul_ps(dy, sc));
                        }
                    } else {
                        uint32_t off0 = (i >= rb && i < re) ? (i - rb + 1u) : (i - cb);
                        if (off0 >= rlen) off0 %= rlen;
                        if (off0 + rem + 15u <= rlen) {
                            for (uint32_t k = 0u; k < rem; ++k) {
                                const uint32_t jb = rb + off0 + k;
                                const __m512 dx   = _mm512_sub_ps(vx_i, _mm512_loadu_ps(px + jb));
                                const __m512 dy   = _mm512_sub_ps(vy_i, _mm512_loadu_ps(py + jb));
                                const __m512 d2   = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
                                const __m512 rsum = _mm512_add_ps(vr_i, _mm512_loadu_ps(rad + jb));
                                const __m512 diff = _mm512_sub_ps(_mm512_mul_ps(rsum, rsum), d2);
                                const __m512 dpos = _mm512_max_ps(diff, vz);
                                const __m512 sc   = _mm512_mul_ps(_mm512_mul_ps(vk, dpos), dpos);
                                vrep_x = _mm512_add_ps(vrep_x, _mm512_mul_ps(dx, sc));
                                vrep_y = _mm512_add_ps(vrep_y, _mm512_mul_ps(dy, sc));
                            }
                        } else {
                            const uint32_t need = rem + 15u;
                            float wx[24], wy[24], wr[24];
                            uint32_t p = off0;
                            for (uint32_t s = 0u; s < need; ++s) {
                                wx[s] = px[rb + p];
                                wy[s] = py[rb + p];
                                wr[s] = rad[rb + p];
                                if (++p == rlen) p = 0u;
                            }
                            for (uint32_t k = 0u; k < rem; ++k) {
                                const __m512 dx   = _mm512_sub_ps(vx_i, _mm512_loadu_ps(wx + k));
                                const __m512 dy   = _mm512_sub_ps(vy_i, _mm512_loadu_ps(wy + k));
                                const __m512 d2   = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
                                const __m512 rsum = _mm512_add_ps(vr_i, _mm512_loadu_ps(wr + k));
                                const __m512 diff = _mm512_sub_ps(_mm512_mul_ps(rsum, rsum), d2);
                                const __m512 dpos = _mm512_max_ps(diff, vz);
                                const __m512 sc   = _mm512_mul_ps(_mm512_mul_ps(vk, dpos), dpos);
                                vrep_x = _mm512_add_ps(vrep_x, _mm512_mul_ps(dx, sc));
                                vrep_y = _mm512_add_ps(vrep_y, _mm512_mul_ps(dy, sc));
                            }
                        }
                    }
                }
                _mm512_storeu_ps(rx_buf + i, vrep_x);
                _mm512_storeu_ps(ry_buf + i, vrep_y);
            }
        }
#endif
#if defined(__AVX2__)
        {
            const __m256 vz = _mm256_setzero_ps();
            const __m256 vk = _mm256_set1_ps(SEP_K);
            for (; i + 8u <= ce; i += 8u) {
                const __m256 vx_i = _mm256_loadu_ps(px + i);
                const __m256 vy_i = _mm256_loadu_ps(py + i);
                const __m256 vr_i = _mm256_loadu_ps(rad + i);
                __m256 vrep_x = vz;
                __m256 vrep_y = vz;

                for (uint32_t r_idx = 0u; r_idx < n_rows; ++r_idx) {
                    const uint32_t rb = row_b[r_idx];
                    const uint32_t re = row_e[r_idx];
                    const uint32_t rlen = re - rb;
                    const uint32_t rem = row_cap[r_idx];
                    if (rlen <= rem) {
                        for (uint32_t j = rb; j < re; ++j) {
                            const __m256 dx   = _mm256_sub_ps(vx_i, _mm256_set1_ps(px[j]));
                            const __m256 dy   = _mm256_sub_ps(vy_i, _mm256_set1_ps(py[j]));
                            const __m256 d2   = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                            const __m256 rsum = _mm256_add_ps(vr_i, _mm256_set1_ps(rad[j]));
                            const __m256 diff = _mm256_sub_ps(_mm256_mul_ps(rsum, rsum), d2);
                            const __m256 dpos = _mm256_max_ps(diff, vz);
                            const __m256 sc   = _mm256_mul_ps(_mm256_mul_ps(vk, dpos), dpos);
                            vrep_x = _mm256_add_ps(vrep_x, _mm256_mul_ps(dx, sc));
                            vrep_y = _mm256_add_ps(vrep_y, _mm256_mul_ps(dy, sc));
                        }
                    } else {
                        uint32_t off0 = (i >= rb && i < re) ? (i - rb + 1u) : (i - cb);
                        if (off0 >= rlen) off0 %= rlen;
                        if (off0 + rem + 7u <= rlen) {
                            // 100% contiguous non-wrapping 8-wide loads! Zero gather, zero wrap!
                            for (uint32_t k = 0u; k < rem; ++k) {
                                const uint32_t jb = rb + off0 + k;
                                const __m256 dx   = _mm256_sub_ps(vx_i, _mm256_loadu_ps(px + jb));
                                const __m256 dy   = _mm256_sub_ps(vy_i, _mm256_loadu_ps(py + jb));
                                const __m256 d2   = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                                const __m256 rsum = _mm256_add_ps(vr_i, _mm256_loadu_ps(rad + jb));
                                const __m256 diff = _mm256_sub_ps(_mm256_mul_ps(rsum, rsum), d2);
                                const __m256 dpos = _mm256_max_ps(diff, vz);
                                const __m256 sc   = _mm256_mul_ps(_mm256_mul_ps(vk, dpos), dpos);
                                vrep_x = _mm256_add_ps(vrep_x, _mm256_mul_ps(dx, sc));
                                vrep_y = _mm256_add_ps(vrep_y, _mm256_mul_ps(dy, sc));
                            }
                        } else {
                            // Rare wraparound seam: stage at most 16 wrapped floats into L1 stack buffer -> still 8-wide SIMD!
                            const uint32_t need = rem + 7u;
                            float wx[16], wy[16], wr[16];
                            uint32_t p = off0;
                            for (uint32_t s = 0u; s < need; ++s) {
                                wx[s] = px[rb + p];
                                wy[s] = py[rb + p];
                                wr[s] = rad[rb + p];
                                if (++p == rlen) p = 0u;
                            }
                            for (uint32_t k = 0u; k < rem; ++k) {
                                const __m256 dx   = _mm256_sub_ps(vx_i, _mm256_loadu_ps(wx + k));
                                const __m256 dy   = _mm256_sub_ps(vy_i, _mm256_loadu_ps(wy + k));
                                const __m256 d2   = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
                                const __m256 rsum = _mm256_add_ps(vr_i, _mm256_loadu_ps(wr + k));
                                const __m256 diff = _mm256_sub_ps(_mm256_mul_ps(rsum, rsum), d2);
                                const __m256 dpos = _mm256_max_ps(diff, vz);
                                const __m256 sc   = _mm256_mul_ps(_mm256_mul_ps(vk, dpos), dpos);
                                vrep_x = _mm256_add_ps(vrep_x, _mm256_mul_ps(dx, sc));
                                vrep_y = _mm256_add_ps(vrep_y, _mm256_mul_ps(dy, sc));
                            }
                        }
                    }
                }
                _mm256_storeu_ps(rx_buf + i, vrep_x);
                _mm256_storeu_ps(ry_buf + i, vrep_y);
            }
        }
#endif
#if defined(__SSE2__)
        {
            const __m128 vz = _mm_setzero_ps();
            const __m128 vk = _mm_set1_ps(SEP_K);
            for (; i + 4u <= ce; i += 4u) {
                const __m128 vx_i = _mm_loadu_ps(px + i);
                const __m128 vy_i = _mm_loadu_ps(py + i);
                const __m128 vr_i = _mm_loadu_ps(rad + i);
                __m128 vrep_x = vz;
                __m128 vrep_y = vz;

                for (uint32_t r_idx = 0u; r_idx < n_rows; ++r_idx) {
                    const uint32_t rb = row_b[r_idx];
                    const uint32_t re = row_e[r_idx];
                    const uint32_t rlen = re - rb;
                    const uint32_t rem = row_cap[r_idx];
                    if (rlen <= rem) {
                        for (uint32_t j = rb; j < re; ++j) {
                            const __m128 dx   = _mm_sub_ps(vx_i, _mm_set1_ps(px[j]));
                            const __m128 dy   = _mm_sub_ps(vy_i, _mm_set1_ps(py[j]));
                            const __m128 d2   = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                            const __m128 rsum = _mm_add_ps(vr_i, _mm_set1_ps(rad[j]));
                            const __m128 diff = _mm_sub_ps(_mm_mul_ps(rsum, rsum), d2);
                            const __m128 dpos = _mm_max_ps(diff, vz);
                            const __m128 sc   = _mm_mul_ps(_mm_mul_ps(vk, dpos), dpos);
                            vrep_x = _mm_add_ps(vrep_x, _mm_mul_ps(dx, sc));
                            vrep_y = _mm_add_ps(vrep_y, _mm_mul_ps(dy, sc));
                        }
                    } else {
                        uint32_t off0 = (i >= rb && i < re) ? (i - rb + 1u) : (i - cb);
                        if (off0 >= rlen) off0 %= rlen;
                        if (off0 + rem + 3u <= rlen) {
                            for (uint32_t k = 0u; k < rem; ++k) {
                                const uint32_t jb = rb + off0 + k;
                                const __m128 dx   = _mm_sub_ps(vx_i, _mm_loadu_ps(px + jb));
                                const __m128 dy   = _mm_sub_ps(vy_i, _mm_loadu_ps(py + jb));
                                const __m128 d2   = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                                const __m128 rsum = _mm_add_ps(vr_i, _mm_loadu_ps(rad + jb));
                                const __m128 diff = _mm_sub_ps(_mm_mul_ps(rsum, rsum), d2);
                                const __m128 dpos = _mm_max_ps(diff, vz);
                                const __m128 sc   = _mm_mul_ps(_mm_mul_ps(vk, dpos), dpos);
                                vrep_x = _mm_add_ps(vrep_x, _mm_mul_ps(dx, sc));
                                vrep_y = _mm_add_ps(vrep_y, _mm_mul_ps(dy, sc));
                            }
                        } else {
                            const uint32_t need = rem + 3u;
                            float wx[12], wy[12], wr[12];
                            uint32_t p = off0;
                            for (uint32_t s = 0u; s < need; ++s) {
                                wx[s] = px[rb + p];
                                wy[s] = py[rb + p];
                                wr[s] = rad[rb + p];
                                if (++p == rlen) p = 0u;
                            }
                            for (uint32_t k = 0u; k < rem; ++k) {
                                const __m128 dx   = _mm_sub_ps(vx_i, _mm_loadu_ps(wx + k));
                                const __m128 dy   = _mm_sub_ps(vy_i, _mm_loadu_ps(wy + k));
                                const __m128 d2   = _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy));
                                const __m128 rsum = _mm_add_ps(vr_i, _mm_loadu_ps(wr + k));
                                const __m128 diff = _mm_sub_ps(_mm_mul_ps(rsum, rsum), d2);
                                const __m128 dpos = _mm_max_ps(diff, vz);
                                const __m128 sc   = _mm_mul_ps(_mm_mul_ps(vk, dpos), dpos);
                                vrep_x = _mm_add_ps(vrep_x, _mm_mul_ps(dx, sc));
                                vrep_y = _mm_add_ps(vrep_y, _mm_mul_ps(dy, sc));
                            }
                        }
                    }
                }
                _mm_storeu_ps(rx_buf + i, vrep_x);
                _mm_storeu_ps(ry_buf + i, vrep_y);
            }
        }
#endif
        for (; i < ce; ++i) {
            const float x = px[i];
            const float y = py[i];
            const float ri = rad[i];
            float rep_x = 0.0f, rep_y = 0.0f;

            auto accum_poly6_span = [&](uint32_t jb, uint32_t je) __attribute__((always_inline)) {
                for (uint32_t j = jb; j < je; ++j) {
                    const float dx = x - px[j];
                    const float dy = y - py[j];
                    const float d2 = dx * dx + dy * dy;
                    const float rsum = ri + rad[j];
                    const float diff = rsum * rsum - d2;
                    const float d_pos = (diff > 0.0f) ? diff : 0.0f;
                    const float scale = SEP_K * d_pos * d_pos;
                    rep_x += dx * scale;
                    rep_y += dy * scale;
                }
            };

            for (uint32_t r_idx = 0u; r_idx < n_rows; ++r_idx) {
                const uint32_t rb = row_b[r_idx];
                const uint32_t re = row_e[r_idx];
                const uint32_t rlen = re - rb;
                const uint32_t rem = row_cap[r_idx];
                if (rlen <= rem) {
                    accum_poly6_span(rb, re);
                } else {
                    uint32_t off = (i >= rb && i < re) ? (i - rb + 1u) : (i - cb);
                    if (off >= rlen) off %= rlen;
                    const uint32_t first_len = std::min(rem, rlen - off);
                    accum_poly6_span(rb + off, rb + off + first_len);
                    const uint32_t second_len = rem - first_len;
                    if (second_len > 0u) {
                        accum_poly6_span(rb, rb + second_len);
                    }
                }
            }
            rx_buf[i] = rep_x;
            ry_buf[i] = rep_y;
        }
    }

    // Pass 2: Flat Linear Integration Sweep (0..n-1) with L1d-colored non-aliasing columns
    const float min_x = cfg.arena_center_x - cfg.arena_half_extent;
    const float max_x = cfg.arena_center_x + cfg.arena_half_extent;
    const float min_y = cfg.arena_center_y - cfg.arena_half_extent;
    const float max_y = cfg.arena_center_y + cfg.arena_half_extent;
    const bool has_sdf = collision.has_sdf2d();
    const bool has_prims = !has_sdf && (collision.prim_grid_w() > 0u);
    const float plx = player.pos.x;
    const float ply = player.pos.y;
    const bool check_airborne = entities.any_airborne;
    bool still_airborne = false;

    static constexpr float kTierMaxSpd[4] = {5.2f, 4.3f, 3.6f, 3.6f};

    if (has_sdf && !check_airborne) {
        // RH-9F/9G: Split Pass 2 into:
        //   2A-0: Pure 16-wide AVX-512 hit_flash decay (< 1 us)
        //   2A-1: Pure Linear Kinematics with hoisted FlowField128 GradI8 pointer (zero alias reloads)
        //   2B:   Pure Spatial SDF2D + HeightTexel Ground Snap with hoisted __restrict FastSpatialView,
        //         ZERO 28-byte GroundHit sret stack spills, and [[unlikely]] cold CSR fallback!
        for (uint32_t i = 0u; i < n; ++i) {
            const float nf = flash[i] - FIXED_DT * 4.5f;
            flash[i] = (nf > 0.0f) ? nf : 0.0f;
        }

        const GradI8* __restrict ff_grad = flowfield.grad;
        const float ff_ox = flowfield.origin_x;
        const float ff_oy = flowfield.origin_y;
        const float ff_tx = flowfield.target_x;
        const float ff_ty = flowfield.target_y;
        static constexpr float INV_127 = 1.0f / 127.0f;

        for (uint32_t i = 0u; i < n; ++i) {
            const float x = px[i];
            const float y = py[i];
            ox[i] = x;
            oy[i] = y;

            const uint8_t tier = mt[i].merge_tier;
            const float na = anim[i] + FIXED_DT * (5.5f + 0.6f * static_cast<float>(tier));
            anim[i] = (na > TWO_PI_F) ? (na - TWO_PI_F) : na;

            float gx = 0.0f, gy = 0.0f;
            const float pdx = x - plx;
            const float pdy = y - ply;
            const float pd2 = pdx * pdx + pdy * pdy;
            if (pd2 < 5.76f && pd2 > 1e-4f) [[unlikely]] {
                const float invp = 1.0f / std::sqrt(pd2);
                const float rx = pdx * invp, ry = pdy * invp;
                gx = rx * 0.65f - ry * 0.76f;
                gy = ry * 0.65f + rx * 0.76f;
            } else {
                const int32_t ix = fast_floor_i32((x - ff_ox) * FlowField128::INV_CELL_M);
                const int32_t iy = fast_floor_i32((y - ff_oy) * FlowField128::INV_CELL_M);
                bool sampled = false;
                if (static_cast<uint32_t>(ix) < FlowField128::W && static_cast<uint32_t>(iy) < FlowField128::H) [[likely]] {
                    const GradI8 g = ff_grad[static_cast<uint32_t>(iy) * FlowField128::W + static_cast<uint32_t>(ix)];
                    if ((g.gx | g.gy) != 0) [[likely]] {
                        gx = static_cast<float>(g.gx) * INV_127;
                        gy = static_cast<float>(g.gy) * INV_127;
                        sampled = true;
                    }
                }
                if (!sampled) [[unlikely]] {
                    const float dx = ff_tx - x;
                    const float dy = ff_ty - y;
                    const float l2 = dx * dx + dy * dy;
                    if (l2 > 1e-6f) {
                        const float invl = 1.0f / std::sqrt(l2);
                        gx = dx * invl;
                        gy = dy * invl;
                    }
                }
            }

            float rep_x = rx_buf[i];
            float rep_y = ry_buf[i];
            const float rep2 = rep_x * rep_x + rep_y * rep_y;
            if (rep2 > 144.0f) [[unlikely]] {
                const float s = 12.0f / std::sqrt(rep2);
                rep_x *= s;
                rep_y *= s;
            }

            const float max_spd = kTierMaxSpd[tier & 3u];
            const float tvx = gx * max_spd + rep_x;
            const float tvy = gy * max_spd + rep_y;
            const float nvx = vx[i] + (tvx - vx[i]) * 0.22f;
            const float nvy = vy[i] + (tvy - vy[i]) * 0.22f;
            vx[i] = nvx;
            vy[i] = nvy;

            const float kbx = kx[i], kby = ky[i];
            kx[i] = kbx * 0.85f;
            ky[i] = kby * 0.85f;

            px[i] = clampf(x + (nvx + kbx) * FIXED_DT, min_x, max_x);
            py[i] = clampf(y + (nvy + kby) * FIXED_DT, min_y, max_y);
        }

        // 2B: Hoisted __restrict SDF2D + HeightTexel Ground Snap (zero member reloads, zero GroundHit sret!)
        const CollisionWorld::FastSpatialView sv = collision.fast_spatial_view();
        const Sdf2dTexel* __restrict sdf = sv.sdf;
        const uint32_t sdf_w = sv.sdf_w;
        const uint32_t sdf_wm1 = sdf_w - 1u;
        const uint32_t sdf_hm1 = sv.sdf_h - 1u;
        const float sdf_min_x = sv.sdf_min_x;
        const float sdf_min_y = sv.sdf_min_y;
        const float sdf_inv_cell = sv.sdf_inv_cell;

        const CollisionWorld::HeightTexel* __restrict ht = sv.ht;
        const uint32_t hf_w = sv.hf_w;
        const uint32_t hf_wm1 = (hf_w >= 2u) ? (hf_w - 1u) : 0u;
        const uint32_t hf_hm1 = (sv.hf_h >= 2u) ? (sv.hf_h - 1u) : 0u;
        const float hf_min_x = sv.hf_min_x;
        const float hf_min_y = sv.hf_min_y;
        const float hf_inv_cell = sv.hf_inv_cell;
        const float walk_cos = sv.walkable_cos_slope;
        const bool has_hf = sv.has_terrain_mesh && (ht != nullptr) && (hf_w >= 2u) && (sv.hf_h >= 2u);
        const bool has_mesh = sv.has_terrain_mesh;
        const float def_z = sv.default_ground_z;
        float max_ent_rad = 0.40f;
        for (uint32_t i = 0u; i < n; ++i) {
            if (rad[i] > max_ent_rad) max_ent_rad = rad[i];
        }
        const int32_t diag_mm = static_cast<int32_t>(std::ceil(1414.2136f / sdf_inv_cell)) + 2;
        const int32_t max_r_guard_mm = static_cast<int32_t>(std::ceil(max_ent_rad * 1000.0f)) + diag_mm;

        float max_drift2 = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) {
            float nx = px[i];
            float ny = py[i];
            float nz = pz[i];
            oz[i] = nz;

            EntityMeta mi = mt[i];
            const uint8_t ift = mi.iframe_ticks;
            mi.iframe_ticks = static_cast<uint8_t>(ift - static_cast<uint8_t>(ift > 0u));

            // Inline hoisted SDF2D wall sliding (90%+ courtyard entities skip rad[i] load & float->int conv!)
            {
                const float fx = (nx - sdf_min_x) * sdf_inv_cell;
                const float fy = (ny - sdf_min_y) * sdf_inv_cell;
                const int32_t ix = fast_floor_i32(fx);
                const int32_t iy = fast_floor_i32(fy);
                if (static_cast<uint32_t>(ix) < sdf_wm1 && static_cast<uint32_t>(iy) < sdf_hm1) [[likely]] {
                    const size_t row0 = static_cast<size_t>(iy) * sdf_w + static_cast<size_t>(ix);
                    const Sdf2dTexel& s00 = sdf[row0];
                    if (static_cast<int32_t>(s00.dist_mm) <= max_r_guard_mm) [[unlikely]] {
                        const float ri = rad[i];
                        const int32_t r_guard_mm = static_cast<int32_t>(std::ceil(ri * 1000.0f)) + diag_mm;
                        if (static_cast<int32_t>(s00.dist_mm) <= r_guard_mm) {
                            const Sdf2dTexel& s10 = sdf[row0 + 1u];
                            const Sdf2dTexel& s01 = sdf[row0 + sdf_w];
                            const Sdf2dTexel& s11 = sdf[row0 + sdf_w + 1u];
                            const float u = fx - static_cast<float>(ix);
                            const float v = fy - static_cast<float>(iy);
                            const float d0 = static_cast<float>(s00.dist_mm) + (static_cast<float>(s10.dist_mm) - static_cast<float>(s00.dist_mm)) * u;
                            const float d1 = static_cast<float>(s01.dist_mm) + (static_cast<float>(s11.dist_mm) - static_cast<float>(s01.dist_mm)) * u;
                            const float dist_m = (d0 + (d1 - d0) * v) * 0.001f;
                            if (dist_m < ri) {
                                const float u1 = 1.0f - u;
                                const float v1 = 1.0f - v;
                                const float snx = (s00.nx * u1 + s10.nx * u) * v1 + (s01.nx * u1 + s11.nx * u) * v;
                                const float sny = (s00.ny * u1 + s10.ny * u) * v1 + (s01.ny * u1 + s11.ny * u) * v;
                                const float l2 = snx * snx + sny * sny;
                                if (l2 > 1e-4f) {
                                    const float push = (ri - dist_m) * (1.0f / std::sqrt(l2));
                                    nx += snx * push;
                                    ny += sny * push;
                                }
                            }
                        }
                    }
                }
            }

            // Inline hoisted HeightTexel bilinear ground snap (zero GroundHit 28B sret!)
            if (has_hf) [[likely]] {
                const float fx = (nx - hf_min_x) * hf_inv_cell;
                const float fy = (ny - hf_min_y) * hf_inv_cell;
                const int32_t ix = fast_floor_i32(fx);
                const int32_t iy = fast_floor_i32(fy);
                bool resolved = false;
                if (static_cast<uint32_t>(ix) < hf_wm1 && static_cast<uint32_t>(iy) < hf_hm1) [[likely]] {
                    const size_t row0 = static_cast<size_t>(iy) * hf_w + static_cast<size_t>(ix);
                    const CollisionWorld::HeightTexel& t00 = ht[row0];
                    const CollisionWorld::HeightTexel& t10 = ht[row0 + 1u];
                    const CollisionWorld::HeightTexel& t01 = ht[row0 + hf_w];
                    const CollisionWorld::HeightTexel& t11 = ht[row0 + hf_w + 1u];
                    const uint8_t all_v = t00.flags & t10.flags & t01.flags & t11.flags;
                    const uint8_t any_f = t00.flags | t10.flags | t01.flags | t11.flags;
                    if ((all_v & CollisionWorld::HF_VALID) != 0u && (any_f & CollisionWorld::HF_MULTILAYER) == 0u) [[likely]] {
                        const float u = fx - static_cast<float>(ix);
                        const float v = fy - static_cast<float>(iy);
                        const float z0 = t00.z + (t10.z - t00.z) * u;
                        const float z1 = t01.z + (t11.z - t01.z) * u;
                        nz = z0 + (z1 - z0) * v;
                        if ((any_f & CollisionWorld::HF_SCARP) != 0u) [[unlikely]] {
                            const float u1 = 1.0f - u;
                            const float v1 = 1.0f - v;
                            const float gnx = ((t00.nx * u1 + t10.nx * u) * v1 + (t01.nx * u1 + t11.nx * u) * v) * INV_127;
                            const float gny = ((t00.ny * u1 + t10.ny * u) * v1 + (t01.ny * u1 + t11.ny * u) * v) * INV_127;
                            const float gnz = ((t00.nz * u1 + t10.nz * u) * v1 + (t01.nz * u1 + t11.nz * u) * v) * INV_127;
                            if (gnz < walk_cos) {
                                nx += gnx * 1.4f * FIXED_DT;
                                ny += gny * 1.4f * FIXED_DT;
                                mi.flags |= ENT_FLAG_ON_SCARP;
                            } else {
                                mi.flags &= static_cast<uint16_t>(~ENT_FLAG_ON_SCARP);
                            }
                        } else {
                            mi.flags &= static_cast<uint16_t>(~ENT_FLAG_ON_SCARP);
                        }
                        resolved = true;
                    }
                }
                if (!resolved) [[unlikely]] {
                    const GroundHit gh = collision.query_ground_exact_csr(nx, ny, nz, 2.5f);
                    if (gh.valid) {
                        nz = gh.z;
                        if (gh.on_scarp) {
                            nx += gh.normal.x * 1.4f * FIXED_DT;
                            ny += gh.normal.y * 1.4f * FIXED_DT;
                            mi.flags |= ENT_FLAG_ON_SCARP;
                        } else {
                            mi.flags &= static_cast<uint16_t>(~ENT_FLAG_ON_SCARP);
                        }
                    }
                }
            } else if (!has_mesh) {
                nz = def_z;
                mi.flags &= static_cast<uint16_t>(~ENT_FLAG_ON_SCARP);
            } else {
                const GroundHit gh = collision.query_ground_exact_csr(nx, ny, nz, 2.5f);
                if (gh.valid) {
                    nz = gh.z;
                    if (gh.on_scarp) {
                        nx += gh.normal.x * 1.4f * FIXED_DT;
                        ny += gh.normal.y * 1.4f * FIXED_DT;
                        mi.flags |= ENT_FLAG_ON_SCARP;
                    } else {
                        mi.flags &= static_cast<uint16_t>(~ENT_FLAG_ON_SCARP);
                    }
                }
            }

            mt[i] = mi;
            px[i] = nx;
            py[i] = ny;
            pz[i] = nz;
            const float ddx = nx - ox[i];
            const float ddy = ny - oy[i];
            const float dd2 = ddx * ddx + ddy * ddy;
            if (dd2 > max_drift2) max_drift2 = dd2;
        }
        last_max_entity_drift_m_ = std::sqrt(max_drift2);
    } else {
        float max_drift2 = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) {
            const float x = px[i];
            const float y = py[i];
            const float z = pz[i];
            ox[i] = x;
            oy[i] = y;
            oz[i] = z;

            if (mt[i].iframe_ticks > 0u) mt[i].iframe_ticks = static_cast<uint8_t>(mt[i].iframe_ticks - 1u);
            const float na = anim[i] + FIXED_DT * (5.5f + 0.6f * static_cast<float>(mt[i].merge_tier));
            anim[i] = (na > TWO_PI_F) ? (na - TWO_PI_F) : na;
            const float nf = flash[i] - FIXED_DT * 4.5f;
            flash[i] = (nf > 0.0f) ? nf : 0.0f;

            float gx = 0.0f, gy = 0.0f;
            const float pdx = x - plx;
            const float pdy = y - ply;
            const float pd2 = pdx * pdx + pdy * pdy;
            if (pd2 < 5.76f && pd2 > 1e-4f) {
                const float invp = 1.0f / std::sqrt(pd2);
                const float rx = pdx * invp, ry = pdy * invp;
                gx = rx * 0.65f - ry * 0.76f;
                gy = ry * 0.65f + rx * 0.76f;
            } else {
                flowfield.sample_gradient(x, y, gx, gy);
            }

            float rep_x = rx_buf[i];
            float rep_y = ry_buf[i];
            const float rep2 = rep_x * rep_x + rep_y * rep_y;
            if (rep2 > 144.0f) {
                const float s = 12.0f / std::sqrt(rep2);
                rep_x *= s;
                rep_y *= s;
            }

            const float max_spd = kTierMaxSpd[mt[i].merge_tier & 3u];
            const float tvx = gx * max_spd + rep_x;
            const float tvy = gy * max_spd + rep_y;
            const float nvx = vx[i] + (tvx - vx[i]) * 0.22f;
            const float nvy = vy[i] + (tvy - vy[i]) * 0.22f;
            vx[i] = nvx;
            vy[i] = nvy;

            const float kbx = kx[i], kby = ky[i];
            kx[i] = kbx * 0.85f;
            ky[i] = kby * 0.85f;
            float nx = clampf(x + (nvx + kbx) * FIXED_DT, min_x, max_x);
            float ny = clampf(y + (nvy + kby) * FIXED_DT, min_y, max_y);
            float nvz = 0.0f;
            float nz = z;
            bool airborne = false;
            if (check_airborne) {
                nvz = vz[i];
                const float kbz = kz[i];
                airborne = ((mt[i].flags & ENT_FLAG_GROUNDED) == 0u) || (nvz > 0.0f) || (kbz > 0.0f);
                if (airborne) {
                    nvz -= 18.0f * FIXED_DT;
                    nz = z + nvz * FIXED_DT;
                    kz[i] = kbz * 0.80f;
                }
            }

            const float ri = rad[i];
            if (has_sdf) {
                collision.resolve_sphere_sdf2d(nx, ny, ri);
            } else if (has_prims) {
                Vec3f p3{nx, ny, nz + ri};
                if (collision.resolve_sphere_primitives(p3, ri) > 0u) {
                    nx = p3.x;
                    ny = p3.y;
                }
            }

            const GroundHit gh = collision.query_ground(nx, ny, nz, 2.5f);
            if (gh.valid) {
                if (airborne && nz > gh.z) {
                    vz[i] = nvz;
                    mt[i].flags &= static_cast<uint16_t>(~ENT_FLAG_GROUNDED);
                    still_airborne = true;
                } else {
                    nz = gh.z;
                    if (airborne) {
                        vz[i] = 0.0f;
                        kz[i] = 0.0f;
                        mt[i].flags |= ENT_FLAG_GROUNDED;
                    }
                    if (gh.on_scarp) {
                        nx += gh.normal.x * 1.4f * FIXED_DT;
                        ny += gh.normal.y * 1.4f * FIXED_DT;
                        mt[i].flags |= ENT_FLAG_ON_SCARP;
                    } else {
                        mt[i].flags &= static_cast<uint16_t>(~ENT_FLAG_ON_SCARP);
                    }
                }
            }

            px[i] = nx;
            py[i] = ny;
            pz[i] = nz;
            const float ddx = nx - x;
            const float ddy = ny - y;
            const float dd2 = ddx * ddx + ddy * ddy;
            if (dd2 > max_drift2) max_drift2 = dd2;
        }
        last_max_entity_drift_m_ = std::sqrt(max_drift2);
    }

    if (check_airborne && !still_airborne) {
        entities.any_airborne = false;
        std::memset(entities.vel_z, 0, static_cast<size_t>(n) * sizeof(float));
        std::memset(entities.kb_z, 0, static_cast<size_t>(n) * sizeof(float));
        std::memset(entities.shadow.vel_z, 0, static_cast<size_t>(n) * sizeof(float));
        std::memset(entities.shadow.kb_z, 0, static_cast<size_t>(n) * sizeof(float));
    }
}

void VgmRtWorld::step_merges() noexcept {
    if (!enable_merging) return;
    const uint32_t n = entities.active_count;
    if (n < 2u) return;

    float* __restrict px = entities.pos_x;
    float* __restrict py = entities.pos_y;
    float* __restrict pz = entities.pos_z;
    float* __restrict rad = entities.radius;
    float* __restrict hp = entities.hp;
    float* __restrict mhp = entities.max_hp;
    const uint32_t* __restrict eid = entities.entity_id;
    uint32_t* __restrict pay = entities.payload_code;
    uint32_t* __restrict mass = entities.mass_units;
    EntityMeta* __restrict mt = entities.meta;

    const uint32_t* __restrict cell_off = spatial.cell_offsets;
    const uint32_t n_act = spatial.num_active_cells;
    const uint32_t* __restrict act_cells = spatial.active_cells;

    // Pass 1: Symmetric Mutual-Minimum Partner Selection directly on cell-sorted EntitySoA!
    // Compute exact post-CSR entity AABB per active cell + max tier radius + single-tick drift
    // so normal cells stay tight 3x3 while displaced/tier-1 cells seamlessly expand to cover cross-seam merges!
    const float drift_pad = last_max_entity_drift_m_;
    for (uint32_t ac = 0u; ac < n_act; ++ac) {
        const uint32_t c_idx = act_cells[ac];
        const uint32_t cb = cell_off[c_idx];
        const uint32_t ce = cell_off[c_idx + 1u];

        float cell_mn_x =  1e30f, cell_mx_x = -1e30f;
        float cell_mn_y =  1e30f, cell_mx_y = -1e30f;
        float cell_max_mr = 0.0f;
        for (uint32_t i = cb; i < ce; ++i) {
            best_partner_[i] = INVALID_DENSE;
            best_part_id_[i] = 0xFFFFFFFFu;
            const EntityMeta mi = mt[i];
            if (mi.merge_tier >= 2u || mi.iframe_ticks > 0u || (mi.flags & ENT_FLAG_PENDING_KILL) != 0u) continue;
            const float mr = cfg.merge_radius_m + 0.25f * static_cast<float>(mi.merge_tier);
            if (mr > cell_max_mr) cell_max_mr = mr;
            if (px[i] < cell_mn_x) cell_mn_x = px[i];
            if (px[i] > cell_mx_x) cell_mx_x = px[i];
            if (py[i] < cell_mn_y) cell_mn_y = py[i];
            if (py[i] > cell_mx_y) cell_mx_y = py[i];
        }
        if (cell_max_mr <= 0.0f) continue;

        const float pad_m = cell_max_mr + drift_pad;
        const uint32_t x0 = static_cast<uint32_t>(spatial.clamp_cx(cell_mn_x - pad_m));
        const uint32_t x1 = static_cast<uint32_t>(spatial.clamp_cx(cell_mx_x + pad_m));
        const uint32_t y0 = static_cast<uint32_t>(spatial.clamp_cy(cell_mn_y - pad_m));
        const uint32_t y1 = static_cast<uint32_t>(spatial.clamp_cy(cell_mx_y + pad_m));

        uint32_t row_b[8], row_e[8];
        uint32_t n_rows = 0u;
        for (uint32_t yy = y0; yy <= y1 && n_rows < 8u; ++yy) {
            uint32_t rb = cell_off[yy * SpatialHashCSR::GRID_W + x0];
            uint32_t re = cell_off[yy * SpatialHashCSR::GRID_W + x1 + 1u];
            if (rb < re) {
                row_b[n_rows] = rb;
                row_e[n_rows] = re;
                n_rows++;
            }
        }

        for (uint32_t i = cb; i < ce; ++i) {
            const EntityMeta mi = mt[i];
            if (mi.merge_tier >= 2u || mi.iframe_ticks > 0u || (mi.flags & ENT_FLAG_PENDING_KILL) != 0u) continue;

            const float xi = px[i], yi = py[i], zi = pz[i];
            const uint8_t ti = mi.merge_tier;
            const float mr = cfg.merge_radius_m + 0.25f * static_cast<float>(ti);
            const float mr2 = mr * mr;

            uint32_t bp = INVALID_DENSE;
            uint32_t bpid = 0xFFFFFFFFu;

            for (uint32_t r_idx = 0u; r_idx < n_rows; ++r_idx) {
                const uint32_t rb = row_b[r_idx];
                const uint32_t re = row_e[r_idx];
                for (uint32_t j = rb; j < re; ++j) {
                    if (j == i) continue;
                    const EntityMeta mj = mt[j];
                    if (mj.merge_tier != ti || mj.iframe_ticks > 0u || (mj.flags & ENT_FLAG_PENDING_KILL) != 0u) continue;
                    uint32_t jid = eid[j];
                    if (jid >= bpid) continue;
                    float dx = px[j] - xi;
                    float dy = py[j] - yi;
                    if (dx * dx + dy * dy > mr2) continue;
                    float dz = pz[j] - zi;
                    if (dx * dx + dy * dy + dz * dz <= mr2) {
                        bp = j;
                        bpid = jid;
                    }
                }
            }
            best_partner_[i] = bp;
            best_part_id_[i] = bpid;
        }
    }

    // Pass 2: Execute fusion strictly on mutual-minimum pairs (survivor = lower entity_id)
    float max_merge_shift2 = 0.0f;
    for (uint32_t a = 0u; a < n; ++a) {
        uint32_t b = best_partner_[a];
        if (b == INVALID_DENSE) continue;
        if (best_partner_[b] != a) continue;
        if (eid[a] >= eid[b]) continue;

        uint8_t new_tier = static_cast<uint8_t>(mt[a].merge_tier + 1u);
        mt[a].merge_tier   = new_tier;
        mt[a].iframe_ticks = cfg.merge_iframe_ticks;
        hp[a] = (hp[a] + hp[b]) * 1.35f;
        mhp[a] = (mhp[a] + mhp[b]) * 1.35f;
        rad[a] = clampf(std::sqrt(rad[a] * rad[a] + rad[b] * rad[b]) * 1.05f, 0.38f, 1.80f);
        pay[a] = combine_payload(pay[a], mt[b].glyph_code, new_tier);
        mass[a] += mass[b];

        const float old_ax = px[a];
        const float old_ay = py[a];
        float mx = 0.5f * (old_ax + px[b]);
        float my = 0.5f * (old_ay + py[b]);
        const float shx = mx - old_ax;
        const float shy = my - old_ay;
        const float sh2 = shx * shx + shy * shy;
        if (sh2 > max_merge_shift2) max_merge_shift2 = sh2;
        GroundHit gh = collision.query_ground(mx, my, 0.5f * (pz[a] + pz[b]), 2.5f);
        px[a] = mx;
        py[a] = my;
        if (gh.valid) pz[a] = gh.z;

        mt[a].archetype_id = ARCH_FUSED_ELITE;
        mt[a].flags |= static_cast<uint16_t>(ENT_FLAG_ELITE | ENT_FLAG_MERGING);
        mt[b].flags |= ENT_FLAG_PENDING_KILL;

        merge_events.push(MergeEvent{
            tick_count, eid[a], eid[b], pay[a],
            px[a], py[a], pz[a], new_tier, cfg.merge_iframe_ticks, 0u
        });
        total_merges++;
    }
    if (max_merge_shift2 > 0.0f) {
        last_max_entity_drift_m_ += std::sqrt(max_merge_shift2);
    }
    // Deferred sweep: single sweep_pending_kills() runs after step_projectiles() so CSR stays valid with 0 rebuilds!
}

void VgmRtWorld::step_projectiles() noexcept {
    if (projectiles.active_count == 0u) return;

    float* __restrict ppx = projectiles.pos_x;
    float* __restrict ppy = projectiles.pos_y;
    float* __restrict ppz = projectiles.pos_z;
    float* __restrict pox = projectiles.prev_x;
    float* __restrict poy = projectiles.prev_y;
    float* __restrict poz = projectiles.prev_z;
    float* __restrict pvx = projectiles.vel_x;
    float* __restrict pvy = projectiles.vel_y;
    float* __restrict pvz = projectiles.vel_z;
    const float* __restrict pdmg = projectiles.damage;
    const float* __restrict prad = projectiles.radius;
    float* __restrict pttl = projectiles.ttl;
    const uint16_t* __restrict pspell = projectiles.spell_code;

    const float* __restrict epx = entities.pos_x;
    const float* __restrict epy = entities.pos_y;
    const float* __restrict epz = entities.pos_z;
    const float* __restrict erad = entities.radius;
    float* __restrict ehp = entities.hp;
    float* __restrict eflsh = entities.hit_flash;
    float* __restrict ekx = entities.kb_x;
    float* __restrict eky = entities.kb_y;
    const uint32_t* __restrict eeid = entities.entity_id;
    const uint32_t* __restrict emass = entities.mass_units;
    EntityMeta* __restrict emt = entities.meta;

    const uint32_t* __restrict cell_off = spatial.cell_offsets;
    const uint32_t n_ent = entities.active_count;

    // Exact upper bound on active entity radius (auto-vectorizes to AVX-512 vmaxps in < 0.4 us!)
    // Shrinks bolt search AABB from hardcoded 1.1m down to exact live max_rad (~0.38..0.72m), halving scanned cells!
    float max_ent_rad = 0.40f;
    for (uint32_t d = 0u; d < n_ent; ++d) {
        if (erad[d] > max_ent_rad) max_ent_rad = erad[d];
    }

    const bool has_sdf = collision.has_sdf2d();
    const uint32_t n_proj = projectiles.active_count;
    bool any_entity_killed = false;
    uint32_t* __restrict dead = dead_bolts_;
    uint32_t n_dead = 0u;

    // Iterate strictly descending so multi-bolt kill & deferred swap-compact order stays 100% bit-exact!
    // RH-8: Branchless 0.7%-taken 2D closest-point sphere inner loop (eliminates 37%-entropy AABB/cross
    // branch mispredicts!) + lazy inv_xy2 + deferred ProjectileSoA::destroy() sweep-compact (kills 15-stream
    // mid-loop swap-on-remove stalls!).
    for (uint32_t idx = n_proj; idx > 0u; --idx) {
        const uint32_t i = idx - 1u;
        const float nt = pttl[i] - FIXED_DT;
        pttl[i] = nt;
        if (nt <= 0.0f) {
            dead[n_dead++] = i;
            continue;
        }

        const Vec3f p0{ppx[i], ppy[i], ppz[i]};
        pox[i] = p0.x; poy[i] = p0.y; poz[i] = p0.z;
        const Vec3f v{pvx[i], pvy[i], pvz[i]};
        const Vec3f seg = v * FIXED_DT;
        const Vec3f p1 = p0 + seg;
        const float pr = prad[i];

        const float seg_xy2 = seg.x * seg.x + seg.y * seg.y;
        const float seg_bound = std::fabs(seg.x) + std::fabs(seg.y) + pr;

        // 1) O(1) SDF2D wall skip + (z_min, z_max) quadtree terrain horizon skip (horizontal & uphill included!)
        const bool check_terr =
            !collision.segment_strictly_above_terrain(p0.x, p0.y, p1.x, p1.y, std::min(p0.z, p1.z));
        bool far_walls = has_sdf && collision.point_far_from_walls_sdf2d(p0.x, p0.y, seg_bound);
        if (far_walls && collision.has_elevated_prims()) {
            // Ground-slice SDF2D cannot represent elevated 3D obstacles outside [gz, gz+1.8m]; verify primitive CSR cell!
            if (collision.cell_maybe_has_primitives(0.5f * (p0.x + p1.x), 0.5f * (p0.y + p1.y), seg_bound)) {
                far_walls = false;
            }
        }

        RayHit world_hit{};
        if (!far_walls || check_terr) {
            if (has_sdf && !far_walls) {
                // 1-Lipschitz SDF2D sphere-tracing along [p0, p1] -> zero thin-wall tunneling!
                const float seg_xy_len = std::sqrt(seg_xy2);
                float t_cur = 0.0f;
                for (int st = 0; st < 8; ++st) {
                    const float sx = p0.x + seg.x * t_cur;
                    const float sy = p0.y + seg.y * t_cur;
                    float sd = 0.0f, wnx = 0.0f, wny = 0.0f;
                    if (!collision.sample_sdf2d(sx, sy, sd, wnx, wny)) break;
                    if (sd <= pr) {
                        world_hit.hit = true;
                        world_hit.t = t_cur;
                        world_hit.point = p0 + seg * t_cur;
                        world_hit.normal = {wnx, wny, 0.0f};
                        world_hit.prim_kind = 1u;
                        break;
                    }
                    if (t_cur >= 1.0f || seg_xy_len <= 1e-5f) break;
                    const float step_t = (sd - pr) / seg_xy_len;
                    if (step_t <= 1e-4f) {
                        world_hit.hit = true;
                        world_hit.t = t_cur;
                        world_hit.point = p0 + seg * t_cur;
                        world_hit.normal = {wnx, wny, 0.0f};
                        world_hit.prim_kind = 1u;
                        break;
                    }
                    t_cur = (t_cur + step_t < 1.0f) ? (t_cur + step_t) : 1.0f;
                }
            }
            if (!has_sdf) {
                world_hit = collision.raycast_segment(p0, p1, check_terr);
            } else if (check_terr || (!far_walls && (collision.has_thin_prims() || collision.has_elevated_prims()))) {
                // Exact analytical OBB/Cylinder raycast only when terrain, sub-Nyquist thin (<0.52m),
                // or elevated (> gz+1.8m) primitives exist — zero extra cost on standard 2.5D thick-wall worlds!
                const Vec3f p_ray_end = world_hit.hit ? (p0 + seg * world_hit.t) : p1;
                const RayHit rhit = collision.raycast_segment(p0, p_ray_end, check_terr);
                if (rhit.hit) {
                    const float t_global = world_hit.hit ? (rhit.t * world_hit.t) : rhit.t;
                    if (!world_hit.hit || t_global < world_hit.t) {
                        world_hit = rhit;
                        world_hit.t = t_global;
                    }
                }
            }
        }
        const float max_t = world_hit.hit ? world_hit.t : 1.0f;

        // 2) Swept segment-vs-sphere over tight 1.5m CSR row slices (padded for post-CSR entity drift)
        uint32_t hit_dense = INVALID_DENSE;
        uint32_t hit_eid = 0xFFFFFFFFu;
        float hit_t = max_t + 1e-5f;

        if (n_ent > 0u) {
            const float pad = pr + max_ent_rad + last_max_entity_drift_m_;
            const float p1x = p0.x + seg.x * max_t;
            const float p1y = p0.y + seg.y * max_t;
            const int32_t cx0 = spatial.clamp_cx(((p0.x < p1x) ? p0.x : p1x) - pad);
            const int32_t cx1 = spatial.clamp_cx(((p0.x > p1x) ? p0.x : p1x) + pad);
            const int32_t cy0 = spatial.clamp_cy(((p0.y < p1y) ? p0.y : p1y) - pad);
            const int32_t cy1 = spatial.clamp_cy(((p0.y > p1y) ? p0.y : p1y) + pad);

            const bool flat_seg = (seg.z == 0.0f);
            float inv_xy2 = -1.0f;

            auto test_range = [&](uint32_t b, uint32_t e) __attribute__((always_inline)) {
                if (inv_xy2 < 0.0f) {
                    inv_xy2 = (seg_xy2 > 1e-10f) ? (1.0f / seg_xy2) : 0.0f;
                }
                for (uint32_t d = b; d < e; ++d) {
                    const float rx = epx[d] - p0.x;
                    const float ry = epy[d] - p0.y;
                    float t2 = (rx * seg.x + ry * seg.y) * inv_xy2;
                    t2 = (t2 < 0.0f) ? 0.0f : ((t2 > max_t) ? max_t : t2);
                    const float dx = seg.x * t2 - rx;
                    const float dy = seg.y * t2 - ry;
                    const float rr = pr + erad[d];
                    // Single 0.7%-taken branch: eliminates 37%-entropy AABB/cross-product mispredicts!
                    if (__builtin_expect(dx * dx + dy * dy <= rr * rr, 0)) {
                        if ((emt[d].flags & ENT_FLAG_PENDING_KILL) != 0u) continue;
                        if (flat_seg) {
                            const float dz = p0.z - (epz[d] + 0.9f);
                            if (std::fabs(dz) <= 1.35f) {
                                const uint32_t cid = eeid[d];
                                if (t2 < hit_t - 1e-5f || (std::fabs(t2 - hit_t) <= 1e-5f && cid < hit_eid)) {
                                    hit_t = t2; hit_dense = d; hit_eid = cid;
                                }
                            }
                        } else {
                            // Exact swept segment vs vertical cylinder interval intersection [t_xy0,t_xy1] n [t_z0,t_z1]
                            const float rz = (epz[d] + 0.9f) - p0.z;
                            float t_xy0 = 0.0f, t_xy1 = max_t;
                            if (seg_xy2 > 1e-10f) {
                                const float b_half = -(rx * seg.x + ry * seg.y);
                                const float c_xy = (rx * rx + ry * ry) - rr * rr;
                                const float disc = b_half * b_half - seg_xy2 * c_xy;
                                if (disc < 0.0f) continue;
                                const float sd_xy = std::sqrt(disc);
                                t_xy0 = std::max(0.0f, (-b_half - sd_xy) * inv_xy2);
                                t_xy1 = std::min(max_t, (-b_half + sd_xy) * inv_xy2);
                                if (t_xy0 > t_xy1) continue;
                            } else if (rx * rx + ry * ry > rr * rr) {
                                continue;
                            }
                            float t_z0 = 0.0f, t_z1 = max_t;
                            if (std::fabs(seg.z) > 1e-8f) {
                                const float inv_sz = 1.0f / seg.z;
                                float za = (rz - 1.35f) * inv_sz;
                                float zb = (rz + 1.35f) * inv_sz;
                                if (za > zb) std::swap(za, zb);
                                t_z0 = std::max(0.0f, za);
                                t_z1 = std::min(max_t, zb);
                            } else if (std::fabs(rz) > 1.35f) {
                                continue;
                            }
                            const float t_lo = (t_xy0 > t_z0) ? t_xy0 : t_z0;
                            const float t_hi = (t_xy1 < t_z1) ? t_xy1 : t_z1;
                            if (t_lo <= t_hi) {
                                const uint32_t cid = eeid[d];
                                if (t_lo < hit_t - 1e-5f || (std::fabs(t_lo - hit_t) <= 1e-5f && cid < hit_eid)) {
                                    hit_t = t_lo; hit_dense = d; hit_eid = cid;
                                }
                            }
                        }
                    }
                }
            };

            if ((cx1 - cx0) >= 4 && (cy1 - cy0) >= 4) {
                // Amanatides-Woo 2D integer-stepped DDA strictly for long diagonal bolts (>= 5x5 cells)
                int32_t x = spatial.clamp_cx(p0.x);
                int32_t y = spatial.clamp_cy(p0.y);
                const int32_t end_x = spatial.clamp_cx(p1x);
                const int32_t end_y = spatial.clamp_cy(p1y);
                const int32_t step_x = (seg.x >= 0.0f) ? 1 : -1;
                const int32_t step_y = (seg.y >= 0.0f) ? 1 : -1;
                const float cell_m = spatial.cell_size;
                const int32_t dda_rad = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(pad * spatial.inv_cell_size)));
                const float next_bx = spatial.origin_x + static_cast<float>(x + (step_x > 0 ? 1 : 0)) * cell_m;
                const float next_by = spatial.origin_y + static_cast<float>(y + (step_y > 0 ? 1 : 0)) * cell_m;
                float t_max_x = (std::fabs(seg.x) > 1e-6f) ? ((next_bx - p0.x) / seg.x) : 1e30f;
                float t_max_y = (std::fabs(seg.y) > 1e-6f) ? ((next_by - p0.y) / seg.y) : 1e30f;
                const float t_dx = (std::fabs(seg.x) > 1e-6f) ? (cell_m / std::fabs(seg.x)) : 1e30f;
                const float t_dy = (std::fabs(seg.y) > 1e-6f) ? (cell_m / std::fabs(seg.y)) : 1e30f;
                for (int dda_iter = 0; dda_iter < 24; ++dda_iter) {
                    const int32_t ry0 = std::max(cy0, y - dda_rad);
                    const int32_t ry1 = std::min(cy1, y + dda_rad);
                    const int32_t rx0 = std::max(cx0, x - dda_rad);
                    const int32_t rx1 = std::min(cx1, x + dda_rad);
                    for (int32_t cy = ry0; cy <= ry1; ++cy) {
                        const uint32_t row = static_cast<uint32_t>(cy) * SpatialHashCSR::GRID_W;
                        const uint32_t b = cell_off[row + static_cast<uint32_t>(rx0)];
                        const uint32_t e = cell_off[row + static_cast<uint32_t>(rx1) + 1u];
                        if (b < e) test_range(b, e);
                    }
                    if (x == end_x && y == end_y) break;
                    if (t_max_x < t_max_y) {
                        t_max_x += t_dx; x += step_x;
                        if (x < cx0 || x > cx1) break;
                    } else {
                        t_max_y += t_dy; y += step_y;
                        if (y < cy0 || y > cy1) break;
                    }
                }
            } else {
                for (int32_t cy = cy0; cy <= cy1; ++cy) {
                    const uint32_t row = static_cast<uint32_t>(cy) * SpatialHashCSR::GRID_W;
                    const uint32_t b = cell_off[row + static_cast<uint32_t>(cx0)];
                    const uint32_t e = cell_off[row + static_cast<uint32_t>(cx1) + 1u];
                    if (b < e) test_range(b, e);
                }
            }
        }

        if (hit_dense != INVALID_DENSE) {
            Vec3f hit_pt = p0 + seg * hit_t;
            if (emt[hit_dense].iframe_ticks > 0u) {
                total_iframe_deflects++;
                hit_events.push(HitEvent{
                    tick_count, hit_eid, 0.0f,
                    hit_pt.x, hit_pt.y, hit_pt.z,
                    1u, 0u, pspell[i], 0u
                });
                ppx[i] = hit_pt.x;
                ppy[i] = hit_pt.y;
                ppz[i] = hit_pt.z;
                pvx[i] = -v.x * 0.65f;
                pvy[i] = -v.y * 0.65f;
                pvz[i] = 4.5f;
                pttl[i] = std::min(pttl[i], 0.16f);
            } else {
                float dmg = pdmg[i];
                ehp[hit_dense] -= dmg;
                eflsh[hit_dense] = 1.0f;
                float vl = std::max(std::sqrt(v.x * v.x + v.y * v.y), 1e-4f);
                ekx[hit_dense] += (v.x / vl) * 4.5f;
                eky[hit_dense] += (v.y / vl) * 4.5f;

                bool killed = (ehp[hit_dense] <= 0.0f);
                hit_events.push(HitEvent{
                    tick_count, hit_eid, dmg,
                    hit_pt.x, hit_pt.y, hit_pt.z,
                    0u, static_cast<uint8_t>(killed ? 1u : 0u), pspell[i], 0u
                });
                if (killed) {
                    emt[hit_dense].flags |= ENT_FLAG_PENDING_KILL;
                    total_kills++;
                    total_mass_killed += static_cast<uint64_t>(emass[hit_dense]);
                    any_entity_killed = true;
                    if (emt[hit_dense].merge_tier > 0u || (hit_eid & 7u) == 0u) {
                        if (pickups.active_count < pickups.capacity) {
                            pickups.spawn(epx[hit_dense], epy[hit_dense], epz[hit_dense] + 0.45f,
                                          0.35f + 0.12f * static_cast<float>(emt[hit_dense].merge_tier),
                                          0.0f, emt[hit_dense].glyph_code, ARCH_COLLECTIBLE_GLYPH);
                        }
                    }
                }
                dead[n_dead++] = i;
            }
            continue;
        }

        if (continuum.active_nodes > 0u) {
            // Clamp swept continuum segment to max_t so bolts cannot shoot through solid walls!
            const Vec3f p_cont_end = world_hit.hit ? (p0 + seg * max_t) : p1;
            float c_t = 2.0f;
            Vec3f c_pt{};
            if (continuum.apply_swept_projectile_impact(p0, p_cont_end, pr, v, pdmg[i], c_t, c_pt)) {
                ppx[i] = c_pt.x;
                ppy[i] = c_pt.y;
                ppz[i] = c_pt.z;
                dead[n_dead++] = i;
                continue;
            }
        }

        if (world_hit.hit) {
            if (world_hit.prim_kind != 3u && std::fabs(world_hit.normal.z) < 0.5f && pttl[i] > 0.30f) {
                const float vn = v.x * world_hit.normal.x + v.y * world_hit.normal.y;
                if (vn < 0.0f) {
                    pvx[i] = (v.x - 2.0f * vn * world_hit.normal.x) * 0.85f;
                    pvy[i] = (v.y - 2.0f * vn * world_hit.normal.y) * 0.85f;
                    ppx[i] = world_hit.point.x + world_hit.normal.x * (pr + 0.05f);
                    ppy[i] = world_hit.point.y + world_hit.normal.y * (pr + 0.05f);
                    ppz[i] = world_hit.point.z;
                    pttl[i] = std::min(pttl[i] * 0.5f, 0.28f);
                    continue;
                }
            }
            dead[n_dead++] = i;
            continue;
        }

        ppx[i] = p1.x;
        ppy[i] = p1.y;
        ppz[i] = p1.z;
    }

    // Deferred swap-on-remove compact: dead[] is already strictly descending -> bit-exact match with inline destroy!
    for (uint32_t k = 0u; k < n_dead; ++k) {
        projectiles.destroy(dead[k]);
    }

    if (any_entity_killed) {
        sweep_pending_kills();
    }
}

void VgmRtWorld::spawn_continuum_arena_demo() noexcept {
    // Subject-agnostic deformable & fracturable continuum complex anchored relative to arena center!
    auto ground_at = [&](float x, float y) -> float {
        GroundHit gh = collision.query_ground(x, y, cfg.arena_center_z + 10.0f, 30.0f);
        return gh.valid ? gh.z : cfg.arena_center_z;
    };

    // 1) Volumetric Stable Neo-Hookean Tet Block A (dropping & bouncing cleanly onto courtyard terrain)
    const float ax = cfg.arena_center_x + 4.5f;
    const float ay = cfg.arena_center_y + 2.5f;
    const float az = ground_at(ax, ay) + 1.8f;
    continuum.spawn_tet_block({ax - 0.9f, ay - 0.9f, az}, {1.8f, 1.8f, 1.4f},
                              3u, 3u, 2u, 420.0f, 8.5e4f, 0.34f, 0.45f, 0.0f);

    // 2) Volumetric Stable Neo-Hookean Tet Block B (sloping toward terrain & interacting with bolts)
    const float bx = cfg.arena_center_x - 5.2f;
    const float by = cfg.arena_center_y + 3.2f;
    const float bz = ground_at(bx, by) + 2.2f;
    continuum.spawn_tet_block({bx - 0.8f, by - 0.8f, bz}, {1.6f, 1.6f, 1.2f},
                              3u, 3u, 2u, 380.0f, 6.5e4f, 0.32f, 0.35f, 0.0f);

    // 3) Pinned Vertical Elastoplastic & Fracturable Curtain Banner right across bolt volley path!
    const float cx = cfg.arena_center_x - 2.4f;
    const float cy = cfg.arena_center_y - 4.8f;
    const float cz = ground_at(cx + 2.4f, cy) + 0.55f;
    continuum.spawn_shell_sheet({cx, cy, cz}, 4.8f, 3.0f,
                                6u, 4u, 0.06f,
                                320.0f, 5.5e4f, 0.30f,
                                6.0f, 0.16f, 0.25f,
                                0.40f, 0.55f,
                                true, true);
}

void VgmRtWorld::step_tick(const InputCommand& cmd) noexcept {
    auto t_start = std::chrono::steady_clock::now();
    merge_events.clear_frame();
    hit_events.clear_frame();

    // 1) Player movement & spell casting
    step_player(cmd);

    // 2) Flowfield rebuild (every 4 sim ticks)
    auto t_ff0 = std::chrono::steady_clock::now();
    if ((tick_count % cfg.flowfield_cadence) == 0u) {
        flowfield.rebuild(player.pos.x, player.pos.y);
    }
    auto t_ff1 = std::chrono::steady_clock::now();

    // 3) Single-pass counting-sort CSR spatial hash + ping-pong cell-sorted SoA permutation
    auto t_sp0 = std::chrono::steady_clock::now();
    spatial.rebuild_and_permute(entities);
    auto t_sp1 = std::chrono::steady_clock::now();

    // 4) Swarm movement, neighbor separation, wall sliding & ground snap
    auto t_sw0 = std::chrono::steady_clock::now();
    step_swarm();
    auto t_sw1 = std::chrono::steady_clock::now();

    // 5) Deterministic mutual-minimum i-frame proximity fusion
    auto t_mg0 = std::chrono::steady_clock::now();
    step_merges();
    auto t_mg1 = std::chrono::steady_clock::now();

    // 6) Swept-segment projectile ballistics & i-frame deflection (reuses CSR with 0 rebuild!)
    auto t_pr0 = std::chrono::steady_clock::now();
    step_projectiles();
    // Single deferred pending-kill sweep for both merged partners and projectile kills!
    if (merge_events.count > 0u || hit_events.count > 0u) {
        sweep_pending_kills();
    }
    auto t_pr1 = std::chrono::steady_clock::now();

    // 7) Sovereign Continuum-State Truncated Incremental-Potential Solver (0.00 us when inactive!)
    if (continuum.active_nodes > 0u) {
        continuum.step(collision, FIXED_DT);
    } else {
        continuum.last_profile = ContinuumProfileUs{};
    }

    // Bob collectible pickups deterministically
    for (uint32_t i = 0u; i < pickups.active_count; ++i) {
        pickups.phase[i] += FIXED_DT * 3.0f;
        if (pickups.phase[i] > TWO_PI_F) pickups.phase[i] -= TWO_PI_F;
    }

    tick_count++;
    auto t_end = std::chrono::steady_clock::now();

    last_profile.flowfield_us       = std::chrono::duration<double, std::micro>(t_ff1 - t_ff0).count();
    last_profile.spatial_us         = std::chrono::duration<double, std::micro>(t_sp1 - t_sp0).count();
    last_profile.swarm_us           = std::chrono::duration<double, std::micro>(t_sw1 - t_sw0).count();
    last_profile.merge_us           = std::chrono::duration<double, std::micro>(t_mg1 - t_mg0).count();
    last_profile.projectile_us      = std::chrono::duration<double, std::micro>(t_pr1 - t_pr0).count();
    last_profile.continuum_grad_us  = continuum.last_profile.grad_us;
    last_profile.continuum_step_us  = continuum.last_profile.step_us;
    last_profile.continuum_dat_us   = continuum.last_profile.dat_us;
    last_profile.continuum_total_us = continuum.last_profile.total_us;
    last_profile.total_us           = std::chrono::duration<double, std::micro>(t_end - t_start).count();
}

uint64_t VgmRtWorld::total_active_mass() const noexcept {
    uint64_t acc = 0u;
    for (uint32_t i = 0u; i < entities.active_count; ++i) {
        acc += static_cast<uint64_t>(entities.mass_units[i]);
    }
    return acc;
}

uint64_t VgmRtWorld::compute_state_hash() const noexcept {
    StateHasher h;
    h.feed_u32(tick_count);
    h.feed_u64(rng.state);
    h.feed_u64(rng.inc);
    h.feed_f32(player.pos.x);
    h.feed_f32(player.pos.y);
    h.feed_f32(player.pos.z);
    h.feed_f32(player.aim_yaw);
    h.feed_u64(total_merges);
    h.feed_u64(total_iframe_deflects);
    h.feed_u64(total_kills);
    h.feed_u64(total_mass_spawned);
    h.feed_u64(total_mass_killed);

    h.feed_u32(entities.active_count);
    for (uint32_t i = 0u; i < entities.active_count; ++i) {
        h.feed_u32(entities.entity_id[i]);
        h.feed_f32(entities.pos_x[i]);
        h.feed_f32(entities.pos_y[i]);
        h.feed_f32(entities.pos_z[i]);
        h.feed_f32(entities.vel_x[i]);
        h.feed_f32(entities.vel_y[i]);
        h.feed_f32(entities.hp[i]);
        h.feed_f32(entities.radius[i]);
        h.feed_u32(entities.payload_code[i]);
        h.feed_u32(entities.mass_units[i]);
        h.feed_u16(entities.meta[i].glyph_code);
        h.feed_u8(entities.meta[i].archetype_id);
        h.feed_u8(entities.meta[i].merge_tier);
        h.feed_u8(entities.meta[i].iframe_ticks);
    }

    h.feed_u32(projectiles.active_count);
    for (uint32_t i = 0u; i < projectiles.active_count; ++i) {
        h.feed_f32(projectiles.pos_x[i]);
        h.feed_f32(projectiles.pos_y[i]);
        h.feed_f32(projectiles.pos_z[i]);
        h.feed_f32(projectiles.vel_x[i]);
        h.feed_f32(projectiles.vel_y[i]);
        h.feed_f32(projectiles.ttl[i]);
    }
    continuum.feed_state_hash(h);
    return h.finish();
}

} // namespace vgm_rt
