#pragma once
// tools/vgm_rt/include/vgm_rt_arena.hpp
// Sovereign C++20 Engine Core — Single Contiguous 64B-Aligned SoA Slab Allocator & Generational Pools.
// ZERO heap allocations permitted after World::init(). ZERO Godot headers.

#include "vgm_rt_types.hpp"

#include <cstdlib>
#include <cstring>
#include <new>

namespace vgm_rt {

struct WorldConfig {
    uint32_t max_entities        = 8192u;
    uint32_t max_projectiles     = 2048u;
    uint32_t max_pickups         = 512u;
    uint32_t max_events_per_tick = 2048u;
    uint64_t seed                = 0x56474D5254323036ull;

    // Arena center & bounds in Z-up meters
    float arena_center_x   = 0.0f;
    float arena_center_y   = 0.0f;
    float arena_center_z   = 0.0f;
    float arena_half_extent = 48.0f;

    // Spatial hash & combat parameters
    float spatial_cell_size_m  = 1.5f;
    float merge_radius_m       = 1.15f;
    uint8_t merge_iframe_ticks = 24u; // 0.40 s @ 60 Hz
    uint8_t flowfield_cadence  = 4u;  // Rebuild 128x128 Dijkstra every 4 sim ticks

    // Sovereign Continuum-State capacities (0 = disable continuum slab allocation)
    uint32_t max_continuum_nodes  = 1024u;
    uint32_t max_continuum_tets   = 2048u;
    uint32_t max_continuum_tris   = 2048u;
    uint32_t max_continuum_hinges = 2048u;
    uint32_t continuum_iters      = 10u;
};

// Single contiguous 64-byte-aligned linear slab allocator.
struct AlignedSlab {
    uint8_t* base            = nullptr;
    size_t   capacity_bytes  = 0u;
    size_t   used_bytes      = 0u;
    uint32_t alloc_seq       = 0u;
    uint64_t overflow_allocs = 0u;

    AlignedSlab() noexcept = default;
    ~AlignedSlab() noexcept { release(); }

    AlignedSlab(const AlignedSlab&) = delete;
    AlignedSlab& operator=(const AlignedSlab&) = delete;

    bool init(size_t bytes) noexcept {
        release();
        size_t aligned_sz = round_up_64(bytes);
        if (aligned_sz == 0u) aligned_sz = 64u;
        void* p = nullptr;
#if defined(_POSIX_VERSION) || defined(__linux__) || defined(__APPLE__)
        if (::posix_memalign(&p, 4096u, aligned_sz) != 0) p = nullptr;
#else
        p = std::aligned_alloc(64u, aligned_sz);
#endif
        if (!p) return false;
        std::memset(p, 0, aligned_sz);
        base = static_cast<uint8_t*>(p);
        capacity_bytes = aligned_sz;
        used_bytes = 0u;
        alloc_seq = 0u;
        overflow_allocs = 0u;
        return true;
    }

    void release() noexcept {
        if (base) {
            std::free(base);
            base = nullptr;
        }
        capacity_bytes = 0u;
        used_bytes = 0u;
        alloc_seq = 0u;
    }

    void reset_zero() noexcept {
        if (base && capacity_bytes > 0u) {
            std::memset(base, 0, capacity_bytes);
        }
        used_bytes = 0u;
        alloc_seq = 0u;
    }

    // RH-11: Capacity-Independent Prime L1d Cache-Set Coloring (gcd(7, 64) = 1).
    // Guarantees array k ALWAYS starts at L1d cache set ((k * 7) mod 64) regardless of array size,
    // preventing 8-way L1d 4K-aliasing on both 8,192-entity (32 KB) and 5,008-projectile (20 KB) slabs!
    template <typename T>
    T* alloc_array(size_t count) noexcept {
        size_t offset = round_up_64(used_bytes);
        const size_t cur_set = (offset >> 6u) & 63u;
        const size_t target_set = (static_cast<size_t>(alloc_seq++) * 7u) & 63u;
        const size_t delta_lines = (target_set - cur_set) & 63u;
        offset += delta_lines * 64u;
        size_t need = round_up_64(count * sizeof(T));
        if (offset + need > capacity_bytes) {
            overflow_allocs++;
            return nullptr;
        }
        T* ptr = reinterpret_cast<T*>(base + offset);
        used_bytes = offset + need;
        return ptr;
    }

    static size_t measure_array_bytes(size_t elem_size, size_t count) noexcept {
        return round_up_64(elem_size * count) + 4096u;
    }
};

// Packed 8-byte entity metadata struct -> collapses 5 scattered byte/u16 columns into 1 single 64-bit move!
struct alignas(8) EntityMeta {
    uint16_t glyph_code   = 0u;
    uint16_t flags        = 0u;
    uint8_t  archetype_id = 0u;
    uint8_t  merge_tier   = 0u;
    uint8_t  iframe_ticks = 0u;
    uint8_t  pad          = 0u;
};
static_assert(sizeof(EntityMeta) == 8 && alignof(EntityMeta) == 8, "EntityMeta must be 8 bytes");

// Double-Buffered Cell-Sorted SoA Columns (ping-pong curr <-> next inside AlignedSlab for zero-gather linear traversal).
struct EntityColumns {
    // 64B-aligned SIMD-friendly float columns
    float* pos_x      = nullptr;
    float* pos_y      = nullptr;
    float* pos_z      = nullptr;
    float* prev_x     = nullptr;
    float* prev_y     = nullptr;
    float* prev_z     = nullptr;
    float* vel_x      = nullptr;
    float* vel_y      = nullptr;
    float* vel_z      = nullptr;
    float* kb_x       = nullptr;
    float* kb_y       = nullptr;
    float* kb_z       = nullptr;
    float* radius     = nullptr;
    float* hp         = nullptr;
    float* max_hp     = nullptr;
    float* anim_phase = nullptr;
    float* hit_flash  = nullptr;

    // 64B-aligned integer/state columns
    uint32_t*   entity_id     = nullptr;
    uint32_t*   slot_of_dense = nullptr;
    uint32_t*   payload_code  = nullptr;
    uint32_t*   mass_units    = nullptr;
    EntityMeta* meta          = nullptr;

    static size_t required_bytes(uint32_t cap) noexcept {
        size_t total = 0u;
        total += 17u * AlignedSlab::measure_array_bytes(sizeof(float), cap);
        total += 4u  * AlignedSlab::measure_array_bytes(sizeof(uint32_t), cap);
        total += 1u  * AlignedSlab::measure_array_bytes(sizeof(EntityMeta), cap);
        return total;
    }

    bool bind(AlignedSlab& slab, uint32_t cap) noexcept {
        pos_x         = slab.alloc_array<float>(cap);
        pos_y         = slab.alloc_array<float>(cap);
        pos_z         = slab.alloc_array<float>(cap);
        prev_x        = slab.alloc_array<float>(cap);
        prev_y        = slab.alloc_array<float>(cap);
        prev_z        = slab.alloc_array<float>(cap);
        vel_x         = slab.alloc_array<float>(cap);
        vel_y         = slab.alloc_array<float>(cap);
        vel_z         = slab.alloc_array<float>(cap);
        kb_x          = slab.alloc_array<float>(cap);
        kb_y          = slab.alloc_array<float>(cap);
        kb_z          = slab.alloc_array<float>(cap);
        radius        = slab.alloc_array<float>(cap);
        hp            = slab.alloc_array<float>(cap);
        max_hp        = slab.alloc_array<float>(cap);
        anim_phase    = slab.alloc_array<float>(cap);
        hit_flash     = slab.alloc_array<float>(cap);
        entity_id     = slab.alloc_array<uint32_t>(cap);
        slot_of_dense = slab.alloc_array<uint32_t>(cap);
        payload_code  = slab.alloc_array<uint32_t>(cap);
        mass_units    = slab.alloc_array<uint32_t>(cap);
        meta          = slab.alloc_array<EntityMeta>(cap);
        return meta != nullptr;
    }
};

// Dense SoA Entity Pool paired with Sparse Generational Handle Table + Ping-Pong Shadow Slab.
// Spatial counting-sort permutes ALL columns into `shadow` and swaps pointers while preserving
// O(1) generational handle indirection (`slot_to_dense` <-> `slot_of_dense`)!
struct EntitySoA : public EntityColumns {
    uint32_t capacity       = 0u; // Always multiple of 16
    uint32_t active_count   = 0u;
    uint32_t free_count     = 0u;
    uint32_t next_entity_id = 1u;
    bool     any_airborne   = false;

    // Shadow SoA bank for zero-alloc ping-pong spatial permutation
    EntityColumns shadow{};

    // Sparse handle table + free slot stack (all inside the same 64B slab)
    uint32_t* slot_to_dense   = nullptr;
    uint16_t* slot_generation = nullptr;
    uint32_t* free_slots      = nullptr;

    static size_t required_bytes(uint32_t raw_cap) noexcept {
        size_t cap = round_up_16(raw_cap);
        size_t total = 2u * EntityColumns::required_bytes(static_cast<uint32_t>(cap));
        total += 2u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), cap);
        total += 1u * AlignedSlab::measure_array_bytes(sizeof(uint16_t), cap);
        return total;
    }

    bool bind(AlignedSlab& slab, uint32_t raw_cap) noexcept {
        capacity = round_up_16(raw_cap);
        if (capacity > EntityHandle::INDEX_MASK) capacity = EntityHandle::INDEX_MASK & ~15u;

        if (!EntityColumns::bind(slab, capacity)) return false;
        if (!shadow.bind(slab, capacity)) return false;

        slot_to_dense   = slab.alloc_array<uint32_t>(capacity);
        slot_generation = slab.alloc_array<uint16_t>(capacity);
        free_slots      = slab.alloc_array<uint32_t>(capacity);

        if (!free_slots) return false;
        clear();
        return true;
    }

    // Ping-pong permute ALL active entities into cell-sorted linear layout in `shadow`,
    // updating `slot_to_dense[slot] = dst` in the exact same pass so generational handles stay 100% valid!
    // Uses 4-stream L1-friendly batched passes over precomputed `perm[i]` to prevent 28-way L1d set thrashing!
    void permute_by_perm(const uint32_t* __restrict perm) noexcept {
        const uint32_t n = active_count;
        EntityColumns& dst = shadow;
        uint32_t* __restrict s2d = slot_to_dense;

        // Batch 1: hot positions + radius (4 streams)
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t d = perm[i];
            dst.pos_x[d]  = pos_x[i];
            dst.pos_y[d]  = pos_y[i];
            dst.pos_z[d]  = pos_z[i];
            dst.radius[d] = radius[i];
        }
        // Batch 2: planar velocity + anim/flash (4 streams)
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t d = perm[i];
            dst.vel_x[d]      = vel_x[i];
            dst.vel_y[d]      = vel_y[i];
            dst.anim_phase[d] = anim_phase[i];
            dst.hit_flash[d]  = hit_flash[i];
        }
        // Batch 3: planar knockback + hp/max_hp (4 streams)
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t d = perm[i];
            dst.kb_x[d]   = kb_x[i];
            dst.kb_y[d]   = kb_y[i];
            dst.hp[d]     = hp[i];
            dst.max_hp[d] = max_hp[i];
        }
        // Batch 4: identity + handle indirection + payload + mass + packed 8B EntityMeta
        for (uint32_t i = 0u; i < n; ++i) {
            const uint32_t d = perm[i];
            dst.entity_id[d]     = entity_id[i];
            uint32_t h_slot      = slot_of_dense[i];
            dst.slot_of_dense[d] = h_slot;
            s2d[h_slot]          = d;
            dst.payload_code[d]  = payload_code[i];
            dst.mass_units[d]    = mass_units[i];
            dst.meta[d]          = meta[i];
        }
        // Batch 5 (gated): vertical velocity & knockback — zero bandwidth cost when all entities are grounded!
        if (any_airborne) {
            for (uint32_t i = 0u; i < n; ++i) {
                const uint32_t d = perm[i];
                dst.vel_z[d] = vel_z[i];
                dst.kb_z[d]  = kb_z[i];
            }
        }

        // O(1) pointer swap: curr <-> shadow!
        EntityColumns tmp = static_cast<EntityColumns&>(*this);
        static_cast<EntityColumns&>(*this) = shadow;
        shadow = tmp;
    }

    void clear() noexcept {
        active_count = 0u;
        free_count = capacity;
        next_entity_id = 1u;
        any_airborne = false;
        if (capacity > 0u) {
            std::memset(vel_z, 0, static_cast<size_t>(capacity) * sizeof(float));
            std::memset(kb_z, 0, static_cast<size_t>(capacity) * sizeof(float));
            std::memset(shadow.vel_z, 0, static_cast<size_t>(capacity) * sizeof(float));
            std::memset(shadow.kb_z, 0, static_cast<size_t>(capacity) * sizeof(float));
        }
        for (uint32_t s = 0u; s < capacity; ++s) {
            slot_to_dense[s] = INVALID_DENSE;
            slot_generation[s] = 1u;
            free_slots[s] = (capacity - 1u) - s; // Pop yields 0, 1, 2, ... deterministically
        }
    }

    EntityHandle spawn(float x, float y, float z, float r, float initial_hp,
                       uint16_t glyph, uint8_t arch = ARCH_BASE_SWARM,
                       uint8_t tier = 0u, uint32_t mass = 1u) noexcept {
        if (active_count >= capacity || free_count == 0u) {
            return EntityHandle::invalid();
        }
        uint32_t slot = free_slots[--free_count];
        uint32_t d = active_count++;

        slot_to_dense[slot] = d;
        slot_of_dense[d]    = slot;

        pos_x[d]      = x;
        pos_y[d]      = y;
        pos_z[d]      = z;
        prev_x[d]     = x;
        prev_y[d]     = y;
        prev_z[d]     = z;
        vel_x[d]      = 0.0f;
        vel_y[d]      = 0.0f;
        vel_z[d]      = 0.0f;
        kb_x[d]       = 0.0f;
        kb_y[d]       = 0.0f;
        kb_z[d]       = 0.0f;
        radius[d]     = r;
        hp[d]         = initial_hp;
        max_hp[d]     = initial_hp;
        anim_phase[d] = 0.0f;
        hit_flash[d]  = 0.0f;

        entity_id[d]    = next_entity_id++;
        payload_code[d] = static_cast<uint32_t>(glyph);
        mass_units[d]   = mass;
        meta[d]         = EntityMeta{
            glyph,
            static_cast<uint16_t>(ENT_FLAG_ALIVE | ENT_FLAG_GROUNDED),
            arch,
            tier,
            0u,
            0u
        };

        return EntityHandle::make(slot, slot_generation[slot]);
    }

    uint32_t resolve(EntityHandle h) const noexcept {
        if (!h.valid()) return INVALID_DENSE;
        uint32_t slot = h.index();
        if (slot >= capacity) return INVALID_DENSE;
        if (slot_generation[slot] != h.generation()) return INVALID_DENSE;
        uint32_t d = slot_to_dense[slot];
        if (d >= active_count) return INVALID_DENSE;
        return d;
    }

    EntityHandle handle_of_dense(uint32_t d) const noexcept {
        if (d >= active_count) return EntityHandle::invalid();
        uint32_t slot = slot_of_dense[d];
        return EntityHandle::make(slot, slot_generation[slot]);
    }

    // O(1) swap-on-remove keeping [0 .. active_count - 1] strictly dense with zero holes.
    void destroy_dense(uint32_t d) noexcept {
        if (d >= active_count) return;
        uint32_t dead_slot = slot_of_dense[d];
        uint32_t last = --active_count;

        if (d != last) {
            pos_x[d]      = pos_x[last];
            pos_y[d]      = pos_y[last];
            pos_z[d]      = pos_z[last];
            prev_x[d]     = prev_x[last];
            prev_y[d]     = prev_y[last];
            prev_z[d]     = prev_z[last];
            vel_x[d]      = vel_x[last];
            vel_y[d]      = vel_y[last];
            vel_z[d]      = vel_z[last];
            kb_x[d]       = kb_x[last];
            kb_y[d]       = kb_y[last];
            kb_z[d]       = kb_z[last];
            radius[d]     = radius[last];
            hp[d]         = hp[last];
            max_hp[d]     = max_hp[last];
            anim_phase[d] = anim_phase[last];
            hit_flash[d]  = hit_flash[last];

            entity_id[d]     = entity_id[last];
            slot_of_dense[d] = slot_of_dense[last];
            payload_code[d]  = payload_code[last];
            mass_units[d]    = mass_units[last];
            meta[d]          = meta[last];

            slot_to_dense[slot_of_dense[d]] = d;
        }

        slot_to_dense[dead_slot] = INVALID_DENSE;
        // Increment 12-bit generation (skip 0 so generation is always in [1..4095])
        uint16_t ng = static_cast<uint16_t>((slot_generation[dead_slot] + 1u) & EntityHandle::GEN_MASK);
        if (ng == 0u) ng = 1u;
        slot_generation[dead_slot] = ng;
        free_slots[free_count++] = dead_slot;
    }

    bool destroy_handle(EntityHandle h) noexcept {
        uint32_t d = resolve(h);
        if (d == INVALID_DENSE) return false;
        destroy_dense(d);
        return true;
    }
};

// Dense SoA Projectile Pool inside the same 64B-aligned slab.
struct ProjectileSoA {
    uint32_t capacity     = 0u;
    uint32_t active_count = 0u;

    float* pos_x  = nullptr;
    float* pos_y  = nullptr;
    float* pos_z  = nullptr;
    float* prev_x = nullptr;
    float* prev_y = nullptr;
    float* prev_z = nullptr;
    float* vel_x  = nullptr;
    float* vel_y  = nullptr;
    float* vel_z  = nullptr;
    float* damage = nullptr;
    float* radius = nullptr;
    float* ttl    = nullptr;

    uint32_t* owner_id   = nullptr;
    uint16_t* spell_code = nullptr;
    uint16_t* flags      = nullptr;

    static size_t required_bytes(uint32_t raw_cap) noexcept {
        size_t cap = round_up_16(raw_cap);
        size_t total = 0u;
        total += 12u * AlignedSlab::measure_array_bytes(sizeof(float), cap);
        total += 1u  * AlignedSlab::measure_array_bytes(sizeof(uint32_t), cap);
        total += 2u  * AlignedSlab::measure_array_bytes(sizeof(uint16_t), cap);
        return total;
    }

    bool bind(AlignedSlab& slab, uint32_t raw_cap) noexcept {
        capacity = round_up_16(raw_cap);
        pos_x      = slab.alloc_array<float>(capacity);
        pos_y      = slab.alloc_array<float>(capacity);
        pos_z      = slab.alloc_array<float>(capacity);
        prev_x     = slab.alloc_array<float>(capacity);
        prev_y     = slab.alloc_array<float>(capacity);
        prev_z     = slab.alloc_array<float>(capacity);
        vel_x      = slab.alloc_array<float>(capacity);
        vel_y      = slab.alloc_array<float>(capacity);
        vel_z      = slab.alloc_array<float>(capacity);
        damage     = slab.alloc_array<float>(capacity);
        radius     = slab.alloc_array<float>(capacity);
        ttl        = slab.alloc_array<float>(capacity);
        owner_id   = slab.alloc_array<uint32_t>(capacity);
        spell_code = slab.alloc_array<uint16_t>(capacity);
        flags      = slab.alloc_array<uint16_t>(capacity);
        active_count = 0u;
        return flags != nullptr;
    }

    void clear() noexcept { active_count = 0u; }

    bool spawn(float x, float y, float z, float vx, float vy, float vz,
               float dmg, float r, float life_s, uint32_t owner, uint16_t spell) noexcept {
        if (active_count >= capacity) return false;
        uint32_t i = active_count++;
        pos_x[i]      = x;
        pos_y[i]      = y;
        pos_z[i]      = z;
        prev_x[i]     = x;
        prev_y[i]     = y;
        prev_z[i]     = z;
        vel_x[i]      = vx;
        vel_y[i]      = vy;
        vel_z[i]      = vz;
        damage[i]     = dmg;
        radius[i]     = r;
        ttl[i]        = life_s;
        owner_id[i]   = owner;
        spell_code[i] = spell;
        flags[i]      = 1u;
        return true;
    }

    void destroy(uint32_t i) noexcept {
        if (i >= active_count) return;
        uint32_t last = --active_count;
        if (i != last) {
            pos_x[i]      = pos_x[last];
            pos_y[i]      = pos_y[last];
            pos_z[i]      = pos_z[last];
            prev_x[i]     = prev_x[last];
            prev_y[i]     = prev_y[last];
            prev_z[i]     = prev_z[last];
            vel_x[i]      = vel_x[last];
            vel_y[i]      = vel_y[last];
            vel_z[i]      = vel_z[last];
            damage[i]     = damage[last];
            radius[i]     = radius[last];
            ttl[i]        = ttl[last];
            owner_id[i]   = owner_id[last];
            spell_code[i] = spell_code[last];
            flags[i]      = flags[last];
        }
    }
};

// Dense SoA Collectible Glyph / Foliage Static-or-Bobbing Pool inside the same 64B slab.
struct PickupSoA {
    uint32_t capacity     = 0u;
    uint32_t active_count = 0u;

    float*    pos_x      = nullptr;
    float*    pos_y      = nullptr;
    float*    pos_z      = nullptr;
    float*    scale      = nullptr;
    float*    phase      = nullptr;
    uint16_t* glyph_code = nullptr;
    uint8_t*  arch_id    = nullptr;

    static size_t required_bytes(uint32_t raw_cap) noexcept {
        size_t cap = round_up_16(raw_cap);
        size_t total = 0u;
        total += 5u * AlignedSlab::measure_array_bytes(sizeof(float), cap);
        total += 1u * AlignedSlab::measure_array_bytes(sizeof(uint16_t), cap);
        total += 1u * AlignedSlab::measure_array_bytes(sizeof(uint8_t), cap);
        return total;
    }

    bool bind(AlignedSlab& slab, uint32_t raw_cap) noexcept {
        capacity = round_up_16(raw_cap);
        pos_x      = slab.alloc_array<float>(capacity);
        pos_y      = slab.alloc_array<float>(capacity);
        pos_z      = slab.alloc_array<float>(capacity);
        scale      = slab.alloc_array<float>(capacity);
        phase      = slab.alloc_array<float>(capacity);
        glyph_code = slab.alloc_array<uint16_t>(capacity);
        arch_id    = slab.alloc_array<uint8_t>(capacity);
        active_count = 0u;
        return arch_id != nullptr;
    }

    void clear() noexcept { active_count = 0u; }

    bool spawn(float x, float y, float z, float s, float ph, uint16_t glyph, uint8_t arch) noexcept {
        if (active_count >= capacity) return false;
        uint32_t i = active_count++;
        pos_x[i] = x; pos_y[i] = y; pos_z[i] = z;
        scale[i] = s; phase[i] = ph;
        glyph_code[i] = glyph;
        arch_id[i] = arch;
        return true;
    }

    void destroy(uint32_t i) noexcept {
        if (i >= active_count) return;
        uint32_t last = --active_count;
        if (i != last) {
            pos_x[i] = pos_x[last]; pos_y[i] = pos_y[last]; pos_z[i] = pos_z[last];
            scale[i] = scale[last]; phase[i] = phase[last];
            glyph_code[i] = glyph_code[last]; arch_id[i] = arch_id[last];
        }
    }
};

} // namespace vgm_rt
