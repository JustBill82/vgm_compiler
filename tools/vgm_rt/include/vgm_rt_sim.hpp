#pragma once
// tools/vgm_rt/include/vgm_rt_sim.hpp
// Sovereign C++20 Engine Core — Deterministic Fixed-Tick World, Swarms, Ballistics & i-Frame Fusion.
// ZERO Godot headers. ZERO runtime heap allocations after init().

#include "vgm_rt_arena.hpp"
#include "vgm_rt_collision.hpp"
#include "vgm_rt_continuum.hpp"
#include "vgm_rt_spatial.hpp"
#include "vgm_rt_telemetry.hpp"
#include "vgm_rt_types.hpp"

#include <cstdint>
#include <string>

namespace vgm_rt {

struct PlayerState {
    Vec3f pos{};
    Vec3f prev_pos{};
    Vec3f vel{};
    float aim_yaw        = 0.0f;
    float aim_pitch      = 0.0f;
    float radius         = 0.55f;
    float hp             = 100.0f;
    float fire_cooldown  = 0.0f;
    float burst_cooldown = 0.0f;
    float nova_cooldown  = 0.0f;
};

class VgmRtWorld {
public:
    WorldConfig           cfg{};
    AlignedSlab           slab{};
    EntitySoA             entities{};
    ProjectileSoA         projectiles{};
    PickupSoA             pickups{};
    SpatialHashCSR        spatial{};
    FlowField128          flowfield{};
    CollisionWorld        collision{};
    ContinuumWorld        continuum{};
    SlabRing<MergeEvent>  merge_events{};
    SlabRing<HitEvent>    hit_events{};
    PlayerState           player{};
    Pcg32                 rng{};

    // Deterministic telemetry & conservation accounting
    uint32_t      tick_count             = 0u;
    uint64_t      total_merges           = 0u;
    uint64_t      total_iframe_deflects  = 0u;
    uint64_t      total_kills            = 0u;
    uint64_t      total_projectiles_fired = 0u;
    uint64_t      total_mass_spawned     = 0u;
    uint64_t      total_mass_killed      = 0u;
    bool          sustain_stress_bolts   = false;
    uint32_t      target_stress_bolts    = 500u;
    bool          sustain_stress_swarm   = false;
    uint32_t      target_stress_swarm    = 5000u;
    bool          enable_merging         = true;
    TickProfileUs last_profile{};

    bool init(const WorldConfig& config) noexcept;
    void reset_simulation() noexcept;

    // Build acceleration structures and bake static flowfield obstacles + SDF2D from loaded collision world
    void finalize_world_geometry() noexcept;

    // Save compiled physics world (.vgm_phys) for instant zero-parse mmap boot
    bool save_compiled_phys(const std::string& phys_path) const;

    // Zero-parse MAP_PRIVATE mmap boot from compiled .vgm_phys (skips VGM decode, JSON parse, CSR & bake!)
    bool load_compiled_phys(const std::string& phys_path) noexcept;

    // Dynamic runtime obstacle stamp into BOTH SDF2D collision and Eikonal flowfield (< 5 us, 0 heap alloc!)
    void stamp_dynamic_obstacle(float cx, float cy, float radius_m) noexcept;

    // Deterministic entity / projectile / pickup spawners (all zero-alloc into slab)
    EntityHandle spawn_entity(float x, float y, float z, float radius, float hp,
                              uint16_t glyph, uint8_t arch = ARCH_BASE_SWARM,
                              uint8_t tier = 0u, uint32_t mass = 1u) noexcept;
    void spawn_swarm_ring(uint32_t count, float min_r, float max_r) noexcept;
    void spawn_projectile_volley(uint32_t count) noexcept;
    bool spawn_projectile(const Vec3f& pos, const Vec3f& vel, float damage,
                          float radius, float ttl_s, uint32_t owner, uint16_t spell) noexcept;
    // Spawn deterministic coupled volumetric + elastoplastic fracturable sheet complex relative to arena center
    void spawn_continuum_arena_demo() noexcept;

    // Direct handle-validated damage helper (respects generational ABA guard + i-frame invulnerability)
    float apply_damage_to_handle(EntityHandle h, float damage, const Vec3f& knockback,
                                 bool* out_handle_valid = nullptr,
                                 bool* out_deflected = nullptr) noexcept;

    // Authoritative fixed-timestep simulation step (FIXED_DT = 1/60 s, 0 heap allocs!)
    void step_tick(const InputCommand& cmd) noexcept;

    // Deterministic canonical 64-bit state hash across all simulation state
    uint64_t compute_state_hash() const noexcept;

    // Mass conservation helper: sum of mass_units across all live entities
    uint64_t total_active_mass() const noexcept;

    // Pack glyph codes deterministically during fusion
    static uint32_t combine_payload(uint32_t payload_a, uint16_t glyph_b, uint8_t new_tier) noexcept;

    uint64_t arena_overflow_allocs() const noexcept { return slab.overflow_allocs; }

private:
    // Pre-allocated scratch arrays inside AlignedSlab (zero runtime malloc!)
    uint32_t* best_partner_   = nullptr; // [entities.capacity]
    uint32_t* best_part_id_   = nullptr; // [entities.capacity]
    uint32_t* kill_scratch_   = nullptr; // [entities.capacity]
    float*    rep_x_          = nullptr; // [entities.capacity] — RH-9 symmetric Newton's 3rd Law repulsion buffer
    float*    rep_y_          = nullptr; // [entities.capacity]
    uint32_t* dead_bolts_     = nullptr; // [projectiles.capacity] — deferred bolt sweep-compact (0 mid-loop swap stalls!)
    float     last_max_entity_drift_m_ = 0.0f; // Max post-CSR displacement in step_swarm/step_merges (guards stale CSR!)

    void sweep_pending_kills() noexcept;
    void step_player(const InputCommand& cmd) noexcept;
    void step_swarm() noexcept;
    void step_merges() noexcept;
    void step_projectiles() noexcept;
};

} // namespace vgm_rt
