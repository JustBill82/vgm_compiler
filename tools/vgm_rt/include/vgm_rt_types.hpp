#pragma once
// tools/vgm_rt/include/vgm_rt_types.hpp
// Sovereign C++20 Engine Core — Fixed-width PODs, Generational Handles, Deterministic PRNG & Hashers.
// ZERO engine/Godot headers permitted in this file or anywhere in tools/vgm_rt/include/.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif

namespace vgm_rt {

static constexpr float FIXED_DT = 1.0f / 60.0f;
static constexpr float PI_F = 3.14159265358979323846f;
static constexpr float TWO_PI_F = 6.28318530717958647692f;
static constexpr uint32_t INVALID_DENSE = 0xFFFFFFFFu;

enum ArchetypeId : uint8_t {
    ARCH_BASE_SWARM        = 0,
    ARCH_FUSED_ELITE       = 1,
    ARCH_PROJECTILES       = 2,
    ARCH_COLLECTIBLE_GLYPH = 3,
    ARCH_WORLD_FOLIAGE     = 4,
    ARCH_COUNT             = 5,
};

enum EntityFlags : uint16_t {
    ENT_FLAG_NONE         = 0,
    ENT_FLAG_ALIVE        = 1u << 0,
    ENT_FLAG_GROUNDED     = 1u << 1,
    ENT_FLAG_MERGING      = 1u << 2,
    ENT_FLAG_PENDING_KILL = 1u << 3,
    ENT_FLAG_ELITE        = 1u << 4,
    ENT_FLAG_ON_SCARP     = 1u << 5,
};

enum ActionMask : uint32_t {
    ACTION_NONE   = 0u,
    ACTION_FIRE   = 1u << 0,
    ACTION_BURST  = 1u << 1,
    ACTION_NOVA   = 1u << 2,
    ACTION_DASH   = 1u << 3,
};

// 32-bit Generational Handle: 20-bit slot index (max 1,048,574) + 12-bit generation (4,096 wraps).
struct EntityHandle {
    static constexpr uint32_t INDEX_BITS = 20u;
    static constexpr uint32_t INDEX_MASK = (1u << INDEX_BITS) - 1u;
    static constexpr uint32_t GEN_BITS   = 12u;
    static constexpr uint32_t GEN_MASK   = (1u << GEN_BITS) - 1u;
    static constexpr uint32_t INVALID_RAW = 0xFFFFFFFFu;

    uint32_t raw = INVALID_RAW;

    constexpr EntityHandle() noexcept = default;
    explicit constexpr EntityHandle(uint32_t r) noexcept : raw(r) {}

    static constexpr EntityHandle make(uint32_t slot_index, uint16_t generation) noexcept {
        return EntityHandle{((static_cast<uint32_t>(generation) & GEN_MASK) << INDEX_BITS) |
                            (slot_index & INDEX_MASK)};
    }
    static constexpr EntityHandle invalid() noexcept { return EntityHandle{INVALID_RAW}; }

    constexpr uint32_t index() const noexcept { return raw & INDEX_MASK; }
    constexpr uint16_t generation() const noexcept { return static_cast<uint16_t>((raw >> INDEX_BITS) & GEN_MASK); }
    constexpr bool valid() const noexcept { return raw != INVALID_RAW && index() != INDEX_MASK; }

    constexpr bool operator==(const EntityHandle& o) const noexcept { return raw == o.raw; }
    constexpr bool operator!=(const EntityHandle& o) const noexcept { return raw != o.raw; }
};
static_assert(sizeof(EntityHandle) == 4, "EntityHandle must be exactly 4 bytes");
static_assert(std::is_trivially_copyable_v<EntityHandle>, "EntityHandle must be POD");

struct Vec2f {
    float x = 0.0f;
    float y = 0.0f;
};
static_assert(sizeof(Vec2f) == 8 && alignof(Vec2f) == 4, "Vec2f layout");

struct Vec3f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    constexpr Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3f& operator+=(const Vec3f& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3f& operator-=(const Vec3f& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
};
static_assert(sizeof(Vec3f) == 12 && alignof(Vec3f) == 4, "Vec3f layout");

struct Vec4f {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Vec4f) == 16 && alignof(Vec4f) == 4, "Vec4f layout");

// Row-major 3x4 affine matrix matching Godot 4 MultiMesh TRANSFORM_3D (12 floats).
struct alignas(16) Transform3x4 {
    float m[12] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
    };
};
static_assert(sizeof(Transform3x4) == 48 && alignof(Transform3x4) == 16, "Transform3x4 layout");

inline float dot3(const Vec3f& a, const Vec3f& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3f cross3(const Vec3f& a, const Vec3f& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

inline float length_sq3(const Vec3f& v) noexcept { return dot3(v, v); }
inline float length3(const Vec3f& v) noexcept { return std::sqrt(length_sq3(v)); }

inline Vec3f normalize3(const Vec3f& v, Vec3f fallback = {0.0f, 0.0f, 1.0f}) noexcept {
    float lsq = length_sq3(v);
    if (lsq <= 1e-12f) return fallback;
    float inv = 1.0f / std::sqrt(lsq);
    return {v.x * inv, v.y * inv, v.z * inv};
}

inline constexpr float clampf(float v, float lo, float hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline constexpr float lerpf(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

// Exact IEEE-754 integer floor for |x| < 2^30 — 2 inline instructions, zero glibc floorf@PLT call!
inline int32_t fast_floor_i32(float x) noexcept {
#if defined(__SSE4_1__)
    return _mm_cvttss_si32(_mm_floor_ss(_mm_setzero_ps(), _mm_set_ss(x)));
#else
    int32_t i = static_cast<int32_t>(x);
    return i - static_cast<int32_t>(x < static_cast<float>(i));
#endif
}

inline constexpr uint32_t round_up_16(uint32_t n) noexcept {
    return (n + 15u) & ~15u;
}

inline constexpr size_t round_up_64(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

// Canonical IEEE-754 float32 bit extraction (-0.0f -> +0.0f, NaN -> fixed qNaN)
inline uint32_t canonical_f32_bits(float v) noexcept {
    if (v == 0.0f) return 0u;
    if (std::isnan(v)) return 0x7FC00000u;
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(uint32_t));
    return bits;
}

// SplitMix64 deterministic mixer & PRNG
struct SplitMix64 {
    uint64_t state = 0x9E3779B97F4A7C15ull;

    explicit constexpr SplitMix64(uint64_t seed = 0x9E3779B97F4A7C15ull) noexcept : state(seed) {}

    static constexpr uint64_t mix(uint64_t z) noexcept {
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }

    constexpr uint64_t next_u64() noexcept {
        state += 0x9E3779B97F4A7C15ull;
        return mix(state);
    }
};

// PCG32 (XSH-RR) deterministic PRNG — fast, statistically strong, tiny state
struct Pcg32 {
    uint64_t state = 0x853C49E6748FEA9Bull;
    uint64_t inc   = 0xDA3E39CB94B95BDBull;

    void seed(uint64_t init_state, uint64_t init_seq = 0xDA3E39CB94B95BDBull) noexcept {
        state = 0u;
        inc = (init_seq << 1u) | 1u;
        next_u32();
        state += init_state;
        next_u32();
    }

    uint32_t next_u32() noexcept {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ull + inc;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    // Uniform float in [0, 1) with exact 24-bit mantissa precision
    float next_f01() noexcept {
        return static_cast<float>(next_u32() >> 8u) * (1.0f / 16777216.0f);
    }

    float next_range(float lo, float hi) noexcept {
        return lo + (hi - lo) * next_f01();
    }

    uint32_t next_bounded(uint32_t bound) noexcept {
        if (bound <= 1u) return 0u;
        uint32_t threshold = (0u - bound) % bound;
        for (;;) {
            uint32_t r = next_u32();
            if (r >= threshold) return r % bound;
        }
    }
};

// Deterministic 64-bit state hasher (FNV-1a 64-bit core + SplitMix64 avalanche finalizer)
struct StateHasher {
    uint64_t h = 0xCBF29CE484222325ull;

    void feed_u8(uint8_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= 0x00000100000001B3ull;
    }

    void feed_u16(uint16_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= 0x00000100000001B3ull;
        h ^= (h >> 33);
    }

    void feed_u32(uint32_t v) noexcept {
        h ^= static_cast<uint64_t>(v);
        h *= 0x00000100000001B3ull;
        h ^= (h >> 29);
    }

    void feed_u64(uint64_t v) noexcept {
        h ^= SplitMix64::mix(v);
        h *= 0x00000100000001B3ull;
        h ^= (h >> 31);
    }

    void feed_f32(float v) noexcept {
        feed_u32(canonical_f32_bits(v));
    }

    void feed_bytes(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            feed_u8(p[i]);
        }
    }

    uint64_t finish() const noexcept {
        return SplitMix64::mix(h);
    }
};

} // namespace vgm_rt
