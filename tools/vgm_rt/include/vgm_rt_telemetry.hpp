#pragma once
// tools/vgm_rt/include/vgm_rt_telemetry.hpp
// Sovereign C++20 Engine Core — 64B InputCommand, Fixed-Timestep Clock, Event Rings,
// Binary .vgm_replay Record/Playback, and JSON Telemetry Export.

#include "vgm_rt_arena.hpp"
#include "vgm_rt_types.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace vgm_rt {

struct alignas(64) InputCommand {
    uint32_t tick_id     = 0u;
    float    move_x      = 0.0f;
    float    move_y      = 0.0f;
    float    aim_yaw     = 0.0f;
    float    aim_pitch   = 0.0f;
    uint32_t action_mask = 0u;
    uint32_t spell_slot  = 0u;
    uint32_t reserved0   = 0u;
    uint64_t seed_salt   = 0u;
    uint8_t  pad[24]     = {};
};
static_assert(sizeof(InputCommand) == 64 && alignof(InputCommand) == 64,
              "InputCommand must be exactly one 64-byte cache line");
static_assert(std::is_trivially_copyable_v<InputCommand>, "InputCommand must be POD");

struct alignas(8) MergeEvent {
    uint32_t tick_id       = 0u;
    uint32_t survivor_id   = 0u;
    uint32_t consumed_id   = 0u;
    uint32_t fused_payload = 0u;
    float    pos_x         = 0.0f;
    float    pos_y         = 0.0f;
    float    pos_z         = 0.0f;
    uint8_t  new_tier      = 0u;
    uint8_t  iframe_ticks  = 0u;
    uint16_t pad           = 0u;
};
static_assert(sizeof(MergeEvent) == 32 && alignof(MergeEvent) == 8, "MergeEvent layout");

struct alignas(8) HitEvent {
    uint32_t tick_id      = 0u;
    uint32_t target_id    = 0u;
    float    damage       = 0.0f;
    float    pos_x        = 0.0f;
    float    pos_y        = 0.0f;
    float    pos_z        = 0.0f;
    uint8_t  deflected    = 0u; // 1 if blocked by i-frames
    uint8_t  killed       = 0u;
    uint16_t spell_code   = 0u;
    uint32_t pad          = 0u;
};
static_assert(sizeof(HitEvent) == 32 && alignof(HitEvent) == 8, "HitEvent layout");

// Fixed-size pre-allocated event ring inside AlignedSlab (zero runtime malloc).
template <typename T>
struct SlabRing {
    T*       data     = nullptr;
    uint32_t capacity = 0u;
    uint32_t count    = 0u;
    uint64_t total_pushed = 0u;

    static size_t required_bytes(uint32_t cap) noexcept {
        return AlignedSlab::measure_array_bytes(sizeof(T), cap);
    }

    bool bind(AlignedSlab& slab, uint32_t cap) noexcept {
        capacity = cap;
        data = slab.alloc_array<T>(cap);
        count = 0u;
        total_pushed = 0u;
        return data != nullptr;
    }

    void clear_frame() noexcept { count = 0u; }

    void push(const T& item) noexcept {
        total_pushed++;
        if (count < capacity) {
            data[count++] = item;
        }
    }
};

// Fixed-timestep accumulator decoupled from render frame rate (60 Hz sim vs 120/144 Hz render).
struct FixedTimestepClock {
    double   accumulator_s = 0.0;
    double   fixed_dt_s    = static_cast<double>(FIXED_DT);
    uint64_t total_ticks   = 0u;
    uint32_t max_substeps  = 8u;

    void reset() noexcept {
        accumulator_s = 0.0;
        total_ticks = 0u;
    }

    uint32_t consume_steps(double render_dt_s) noexcept {
        if (render_dt_s < 0.0) render_dt_s = 0.0;
        if (render_dt_s > 0.25) render_dt_s = 0.25; // Spiral-of-death clamp
        accumulator_s += render_dt_s;
        uint32_t steps = 0u;
        while (accumulator_s >= fixed_dt_s && steps < max_substeps) {
            accumulator_s -= fixed_dt_s;
            steps++;
            total_ticks++;
        }
        if (steps == max_substeps && accumulator_s > fixed_dt_s) {
            accumulator_s = fixed_dt_s * 0.999;
        }
        return steps;
    }

    float alpha() const noexcept {
        double a = accumulator_s / fixed_dt_s;
        return clampf(static_cast<float>(a), 0.0f, 1.0f);
    }
};

struct TickProfileUs {
    double spatial_us         = 0.0;
    double flowfield_us       = 0.0;
    double swarm_us           = 0.0;
    double projectile_us      = 0.0;
    double merge_us           = 0.0;
    double continuum_grad_us  = 0.0;
    double continuum_step_us  = 0.0;
    double continuum_dat_us   = 0.0;
    double continuum_total_us = 0.0;
    double total_us           = 0.0;
};

struct ReplayHeader {
    char     magic[4]       = {'V', 'G', 'M', 'R'};
    uint32_t version        = 1u;
    uint64_t seed           = 0u;
    uint32_t max_entities   = 0u;
    uint32_t max_projectiles = 0u;
    uint32_t command_count  = 0u;
    uint32_t reserved       = 0u;
    float    arena_center[3] = {0.0f, 0.0f, 0.0f};
    float    arena_half_extent = 48.0f;
};
static_assert(sizeof(ReplayHeader) == 48, "ReplayHeader must be 48 bytes");

struct ReplayStream {
    ReplayHeader hdr{};
    std::vector<InputCommand> commands;

    bool save(const std::string& path) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) return false;
        ReplayHeader out = hdr;
        out.magic[0] = 'V'; out.magic[1] = 'G'; out.magic[2] = 'M'; out.magic[3] = 'R';
        out.version = 1u;
        out.command_count = static_cast<uint32_t>(commands.size());
        ofs.write(reinterpret_cast<const char*>(&out), sizeof(ReplayHeader));
        if (!commands.empty()) {
            ofs.write(reinterpret_cast<const char*>(commands.data()),
                      static_cast<std::streamsize>(commands.size() * sizeof(InputCommand)));
        }
        return ofs.good();
    }

    bool load(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        ReplayHeader in{};
        ifs.read(reinterpret_cast<char*>(&in), sizeof(ReplayHeader));
        if (!ifs || std::memcmp(in.magic, "VGMR", 4) != 0 || in.version != 1u) return false;
        if (in.command_count > 10'000'000u) return false;
        commands.resize(in.command_count);
        if (in.command_count > 0u) {
            ifs.read(reinterpret_cast<char*>(commands.data()),
                     static_cast<std::streamsize>(commands.size() * sizeof(InputCommand)));
            if (!ifs) return false;
        }
        hdr = in;
        return true;
    }
};

// Deterministic scripted input generator for repeatable cross-runner benchmarks.
inline InputCommand make_scripted_input(uint32_t tick_id, uint64_t seed) noexcept {
    InputCommand cmd{};
    cmd.tick_id = tick_id;
    float t = static_cast<float>(tick_id) * FIXED_DT;
    // Smooth figure-8 patrol + continuous spell casting & periodic burst/nova
    cmd.move_x = std::cos(t * 0.55f) * 0.85f;
    cmd.move_y = std::sin(t * 1.10f) * 0.85f;
    cmd.aim_yaw = std::fmod(t * 1.75f, TWO_PI_F);
    cmd.aim_pitch = -0.04f;
    cmd.action_mask = ACTION_FIRE;
    if ((tick_id % 30u) == 0u) cmd.action_mask |= ACTION_BURST;
    if ((tick_id % 180u) == 90u) cmd.action_mask |= ACTION_NOVA;
    cmd.spell_slot = (tick_id / 60u) % 4u;
    cmd.seed_salt = SplitMix64::mix(seed ^ static_cast<uint64_t>(tick_id));
    return cmd;
}

} // namespace vgm_rt
