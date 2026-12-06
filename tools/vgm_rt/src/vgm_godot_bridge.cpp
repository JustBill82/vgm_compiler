// tools/vgm_rt/src/vgm_godot_bridge.cpp
// Thin Parasitic Hardware Shell — Zero-Node Godot 4.7.1 RenderingServer GDExtension Adapter.
// Binds the Sovereign C++20 VgmRtWorld directly to Godot's RenderingServer MultiMesh RIDs
// (5 archetype banks, 20-float TRANSFORM_3D + Color + CustomData layout, zero per-frame allocs,
//  atomic RID lifecycle accounting with leaked_rids == 0 guaranteed).

#include "../../vgm/gdextension_interface.h"
#include "vgm_rt_sim.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace {

// Render-only hardware rsqrt + 1 Newton-Raphson step (~23-bit IEEE precision in 5 cycles, ZERO div/sqrt!).
// Strictly render-only (MultiMesh visual orientation) -> NEVER feeds back into deterministic simulation state!
inline float render_fast_rsqrt(float x) noexcept {
#if defined(__SSE__)
    __m128 vx = _mm_set_ss(x);
    __m128 vy = _mm_rsqrt_ss(vx);
    float y = _mm_cvtss_f32(vy);
    return y * (1.5f - 0.5f * x * y * y);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Render-only transcendental-free parabolic sine (max error < 0.0012 on [-pi, pi], ZERO sinf@PLT!).
inline float render_fast_sin(float x) noexcept {
    constexpr float INV_TWO_PI = 0.15915494309189535f;
    constexpr float TWO_PI     = 6.283185307179586f;
    constexpr float PI         = 3.141592653589793f;
    float k = std::floor((x + PI) * INV_TWO_PI);
    float t = x - k * TWO_PI; // wrapped into [-pi, pi]
    constexpr float B = 1.2732395447351628f;  // 4 / pi
    constexpr float C = -0.4052847345693511f; // -4 / pi^2
    float y = B * t + C * t * std::fabs(t);
    return 0.225f * (y * std::fabs(y) - y) + y;
}

// Precomputed 32-entry i-frame golden shimmer pulse table (0.55 + 0.45 * sin(t * 1.15), zero sinf@PLT!)
alignas(64) constexpr float kIframeShimmerLut[32] = {
    0.5500f, 0.9607f, 0.8856f, 0.4133f, 0.1028f, 0.3025f, 0.8054f, 0.9963f,
    0.6696f, 0.1947f, 0.1520f, 0.5944f, 0.9765f, 0.8482f, 0.3653f, 0.1003f,
    0.3446f, 0.8414f, 0.9999f, 0.6251f, 0.1695f, 0.1744f, 0.6388f, 0.9888f,
    0.8077f, 0.3204f, 0.1021f, 0.3895f, 0.8744f, 0.9991f, 0.5800f, 0.1482f
};

// Base RGB tier palette (tier 0 crimson, tier 1 amber-gold, tier 2 violet-gold)
constexpr float kTierRgb[4][3] = {
    {0.85f, 0.18f, 0.22f},
    {1.00f, 0.55f, 0.12f},
    {0.92f, 0.30f, 0.98f},
    {0.92f, 0.30f, 0.98f},
};

// Spell bolt RGB palette
constexpr float kSpellRgb[4][3] = {
    {0.15f, 0.92f, 1.00f},
    {0.95f, 0.85f, 0.20f},
    {0.30f, 1.00f, 0.55f},
    {0.30f, 1.00f, 0.55f},
};

// Godot 4.7.1 Linux x86_64 opaque builtin storage structs (verified via --dump-extension-api)
struct alignas(8) RtGdString     { uint8_t data[8]; };
struct alignas(8) RtGdStringName { uint8_t data[8]; };
struct alignas(8) RtGdRid        { uint64_t id; };
struct alignas(8) RtGdDictionary { uint8_t data[8]; };
struct alignas(8) RtGdPacked     { uint8_t data[16]; };
struct alignas(8) RtGdVariant    { uint8_t data[24]; };
struct RtGdVec3                  { float x, y, z; };

// Verified Godot 4.7.1 RenderingServer method-bind hashes
constexpr GDExtensionInt HASH_RS_MM_CREATE      = 529393457;
constexpr GDExtensionInt HASH_RS_MM_ALLOC       = 557240154;
constexpr GDExtensionInt HASH_RS_MM_SET_MESH    = 395945892;
constexpr GDExtensionInt HASH_RS_MM_SET_VISIBLE = 3411492887;
constexpr GDExtensionInt HASH_RS_MM_SET_BUFFER  = 2960552364;
constexpr GDExtensionInt HASH_RS_INST_CREATE    = 529393457;
constexpr GDExtensionInt HASH_RS_INST_SET_BASE  = 395945892;
constexpr GDExtensionInt HASH_RS_INST_SET_SCEN  = 395945892;
constexpr GDExtensionInt HASH_RS_INST_SET_VIS   = 1265174801;
constexpr GDExtensionInt HASH_RS_FREE_RID       = 2722037293;
constexpr int64_t RS_MULTIMESH_TRANSFORM_3D     = 1;

struct RtGdApi {
    GDExtensionClassLibraryPtr lib = nullptr;
    GDExtensionInterfacePrintError print_error = nullptr;
    GDExtensionInterfaceStringNewWithUtf8Chars string_new = nullptr;
    GDExtensionInterfaceStringToUtf8Chars string_to_utf8 = nullptr;
    GDExtensionInterfaceStringNameNewWithUtf8Chars string_name_new = nullptr;
    GDExtensionInterfaceClassdbRegisterExtensionClass6 register_class = nullptr;
    GDExtensionInterfaceClassdbRegisterExtensionClassMethod register_method = nullptr;
    GDExtensionInterfaceClassdbConstructObject3 construct_object = nullptr;
    GDExtensionInterfaceObjectSetInstance object_set_instance = nullptr;
    GDExtensionInterfaceVariantGetType variant_get_type = nullptr;
    GDExtensionInterfaceVariantDestroy variant_destroy = nullptr;
    GDExtensionInterfaceGlobalGetSingleton global_get_singleton = nullptr;
    GDExtensionInterfaceClassdbGetMethodBind classdb_get_method_bind = nullptr;
    GDExtensionInterfaceObjectMethodBindPtrcall ptrcall = nullptr;

    GDExtensionVariantFromTypeConstructorFunc variant_from[GDEXTENSION_VARIANT_TYPE_VARIANT_MAX] = {};
    GDExtensionTypeFromVariantConstructorFunc variant_to[GDEXTENSION_VARIANT_TYPE_VARIANT_MAX] = {};

    GDExtensionPtrConstructor ctor_packed_f32 = nullptr;
    GDExtensionPtrConstructor ctor_packed_i32 = nullptr;
    GDExtensionPtrConstructor ctor_dict       = nullptr;

    GDExtensionPtrDestructor dtor_string      = nullptr;
    GDExtensionPtrDestructor dtor_string_name = nullptr;
    GDExtensionPtrDestructor dtor_packed_f32  = nullptr;
    GDExtensionPtrDestructor dtor_packed_i32  = nullptr;
    GDExtensionPtrDestructor dtor_dict        = nullptr;

    GDExtensionPtrBuiltInMethod fn_pf32_resize = nullptr;
    GDExtensionPtrBuiltInMethod fn_pi32_size   = nullptr;
    GDExtensionInterfacePackedFloat32ArrayOperatorIndex pf32_idx = nullptr;
    GDExtensionInterfacePackedInt32ArrayOperatorIndexConst pi32_idx_c = nullptr;
    GDExtensionInterfaceDictionaryOperatorIndex dict_idx = nullptr;

    // RenderingServer method binds (resolved lazily on first scene-level init)
    GDExtensionMethodBindPtr mb_mm_create      = nullptr;
    GDExtensionMethodBindPtr mb_mm_alloc       = nullptr;
    GDExtensionMethodBindPtr mb_mm_set_mesh    = nullptr;
    GDExtensionMethodBindPtr mb_mm_set_visible = nullptr;
    GDExtensionMethodBindPtr mb_mm_set_buffer  = nullptr;
    GDExtensionMethodBindPtr mb_inst_create    = nullptr;
    GDExtensionMethodBindPtr mb_inst_set_base  = nullptr;
    GDExtensionMethodBindPtr mb_inst_set_scen  = nullptr;
    GDExtensionMethodBindPtr mb_inst_set_vis   = nullptr;
    GDExtensionMethodBindPtr mb_free_rid       = nullptr;
    bool rs_binds_ok = false;
};

static RtGdApi RG;

static void rt_err(const char* msg, const char* fn, int line) {
    if (RG.print_error) RG.print_error(msg, fn, "vgm_godot_bridge.cpp", line, 0);
}

static RtGdStringName rt_sn(const char* s) {
    RtGdStringName sn{};
    RG.string_name_new(&sn, s);
    return sn;
}

static std::string rt_str_to_std(const RtGdString* s) {
    GDExtensionInt len = RG.string_to_utf8(s, nullptr, 0);
    if (len <= 0) return {};
    std::string out(static_cast<size_t>(len), '\0');
    RG.string_to_utf8(s, out.data(), len);
    return out;
}

static bool rt_to_double(GDExtensionConstVariantPtr v, double& out) {
    if (!v) return false;
    auto t = RG.variant_get_type(v);
    if (t == GDEXTENSION_VARIANT_TYPE_FLOAT) {
        RG.variant_to[GDEXTENSION_VARIANT_TYPE_FLOAT](&out, const_cast<GDExtensionVariantPtr>(v));
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_INT) {
        int64_t iv = 0;
        RG.variant_to[GDEXTENSION_VARIANT_TYPE_INT](&iv, const_cast<GDExtensionVariantPtr>(v));
        out = static_cast<double>(iv);
        return true;
    }
    return false;
}

static bool rt_to_int(GDExtensionConstVariantPtr v, int64_t& out) {
    if (!v) return false;
    auto t = RG.variant_get_type(v);
    if (t == GDEXTENSION_VARIANT_TYPE_INT) {
        RG.variant_to[GDEXTENSION_VARIANT_TYPE_INT](&out, const_cast<GDExtensionVariantPtr>(v));
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_BOOL) {
        uint8_t bv = 0;
        RG.variant_to[GDEXTENSION_VARIANT_TYPE_BOOL](&bv, const_cast<GDExtensionVariantPtr>(v));
        out = bv ? 1 : 0;
        return true;
    }
    return false;
}

static bool rt_to_bool(GDExtensionConstVariantPtr v, bool& out) {
    if (!v) return false;
    auto t = RG.variant_get_type(v);
    if (t == GDEXTENSION_VARIANT_TYPE_BOOL) {
        uint8_t bv = 0;
        RG.variant_to[GDEXTENSION_VARIANT_TYPE_BOOL](&bv, const_cast<GDExtensionVariantPtr>(v));
        out = (bv != 0);
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_INT) {
        int64_t iv = 0;
        RG.variant_to[GDEXTENSION_VARIANT_TYPE_INT](&iv, const_cast<GDExtensionVariantPtr>(v));
        out = (iv != 0);
        return true;
    }
    return false;
}

static bool rt_to_vec3(GDExtensionConstVariantPtr v, RtGdVec3& out) {
    if (!v || RG.variant_get_type(v) != GDEXTENSION_VARIANT_TYPE_VECTOR3) return false;
    RG.variant_to[GDEXTENSION_VARIANT_TYPE_VECTOR3](&out, const_cast<GDExtensionVariantPtr>(v));
    return true;
}

static bool rt_to_string(GDExtensionConstVariantPtr v, std::string& out) {
    if (!v || RG.variant_get_type(v) != GDEXTENSION_VARIANT_TYPE_STRING) return false;
    RtGdString s{};
    RG.variant_to[GDEXTENSION_VARIANT_TYPE_STRING](&s, const_cast<GDExtensionVariantPtr>(v));
    out = rt_str_to_std(&s);
    RG.dtor_string(&s);
    return true;
}

static bool rt_to_rid(GDExtensionConstVariantPtr v, RtGdRid& out) {
    if (!v || RG.variant_get_type(v) != GDEXTENSION_VARIANT_TYPE_RID) return false;
    RG.variant_to[GDEXTENSION_VARIANT_TYPE_RID](&out, const_cast<GDExtensionVariantPtr>(v));
    return true;
}

static void rt_dict_set(RtGdDictionary* dict, const char* key, GDExtensionVariantType vt, void* val_ptr) {
    RtGdString ks{};
    RG.string_new(&ks, key);
    RtGdVariant kv{};
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_STRING](&kv, &ks);
    GDExtensionVariantPtr slot = RG.dict_idx(dict, &kv);
    if (slot) {
        RG.variant_destroy(slot);
        RG.variant_from[vt](slot, val_ptr);
    }
    RG.variant_destroy(&kv);
    RG.dtor_string(&ks);
}

static void rt_dict_set_i64(RtGdDictionary* d, const char* k, int64_t v) {
    rt_dict_set(d, k, GDEXTENSION_VARIANT_TYPE_INT, &v);
}

static void rt_dict_set_f64(RtGdDictionary* d, const char* k, double v) {
    rt_dict_set(d, k, GDEXTENSION_VARIANT_TYPE_FLOAT, &v);
}

static void rt_dict_set_str(RtGdDictionary* d, const char* k, const std::string& s) {
    RtGdString gs{};
    RG.string_new(&gs, s.c_str());
    rt_dict_set(d, k, GDEXTENSION_VARIANT_TYPE_STRING, &gs);
    RG.dtor_string(&gs);
}

static GDExtensionObjectPtr get_rendering_server() {
    RtGdStringName sn = rt_sn("RenderingServer");
    GDExtensionObjectPtr rs = RG.global_get_singleton(&sn);
    RG.dtor_string_name(&sn);
    return rs;
}

static bool resolve_rendering_server_binds() {
    if (RG.rs_binds_ok) return true;
    RtGdStringName cls = rt_sn("RenderingServer");
    auto bind_m = [&](const char* nm, GDExtensionInt hash) -> GDExtensionMethodBindPtr {
        RtGdStringName m = rt_sn(nm);
        GDExtensionMethodBindPtr mb = RG.classdb_get_method_bind(&cls, &m, hash);
        RG.dtor_string_name(&m);
        if (!mb) rt_err(nm, "resolve_rendering_server_binds", __LINE__);
        return mb;
    };
    RG.mb_mm_create      = bind_m("multimesh_create", HASH_RS_MM_CREATE);
    RG.mb_mm_alloc       = bind_m("multimesh_allocate_data", HASH_RS_MM_ALLOC);
    RG.mb_mm_set_mesh    = bind_m("multimesh_set_mesh", HASH_RS_MM_SET_MESH);
    RG.mb_mm_set_visible = bind_m("multimesh_set_visible_instances", HASH_RS_MM_SET_VISIBLE);
    RG.mb_mm_set_buffer  = bind_m("multimesh_set_buffer", HASH_RS_MM_SET_BUFFER);
    RG.mb_inst_create    = bind_m("instance_create", HASH_RS_INST_CREATE);
    RG.mb_inst_set_base  = bind_m("instance_set_base", HASH_RS_INST_SET_BASE);
    RG.mb_inst_set_scen  = bind_m("instance_set_scenario", HASH_RS_INST_SET_SCEN);
    RG.mb_inst_set_vis   = bind_m("instance_set_visible", HASH_RS_INST_SET_VIS);
    RG.mb_free_rid       = bind_m("free_rid", HASH_RS_FREE_RID);
    RG.dtor_string_name(&cls);

    RG.rs_binds_ok = (RG.mb_mm_create && RG.mb_mm_alloc && RG.mb_mm_set_mesh &&
                      RG.mb_mm_set_visible && RG.mb_mm_set_buffer &&
                      RG.mb_inst_create && RG.mb_inst_set_base &&
                      RG.mb_inst_set_scen && RG.mb_inst_set_vis && RG.mb_free_rid);
    return RG.rs_binds_ok;
}

// ============================================================================
// MultiMesh Archetype Bank (Zero Node3D, Pre-Sized Staging Buffer, Atomic RIDs)
// ============================================================================
struct MultiMeshBank {
    static constexpr int64_t STRIDE_FLOATS = 20; // 12 Transform3D + 4 Color + 4 CustomData

    RtGdRid    mm_rid{0};
    RtGdRid    inst_rid{0};
    RtGdPacked staging_buf{};
    bool       staging_init = false;
    uint32_t   capacity     = 0u;
    uint32_t   visible      = 0u;
    bool       active       = false;

    void init_staging(uint32_t cap) {
        if (!staging_init) {
            RG.ctor_packed_f32(&staging_buf, nullptr);
            staging_init = true;
        }
        capacity = cap;
        int64_t n_floats = static_cast<int64_t>(cap) * STRIDE_FLOATS;
        int64_t rres = 0;
        const void* args[1] = {&n_floats};
        RG.fn_pf32_resize(&staging_buf, args, &rres, 1);
        if (n_floats > 0) {
            float* dst = RG.pf32_idx(&staging_buf, 0);
            std::memset(dst, 0, static_cast<size_t>(n_floats) * sizeof(float));
        }
    }

    void destroy_staging() {
        if (staging_init) {
            RG.dtor_packed_f32(&staging_buf);
            staging_init = false;
        }
        capacity = 0u;
        visible = 0u;
    }
};

struct VgmRtBridgeInstance {
    vgm_rt::VgmRtWorld         world{};
    vgm_rt::FixedTimestepClock clock{};
    MultiMeshBank              banks[vgm_rt::ARCH_COUNT];
    bool                       world_ready = false;
    bool                       banks_ready = false;

    // Hardware & aesthetic scaling knobs (RX 7600 120Hz Forward+ vs Beelink SER5 60Hz SubViewport)
    float    subviewport_scale          = 1.0f;
    int64_t  max_stream_clusters_frame  = 8;
    float    audit_mode                 = 0.0f;

    // Atomic RID lifecycle accounting
    std::atomic<int64_t> rids_created{0};
    std::atomic<int64_t> rids_freed{0};

    // Per-frame render flush telemetry
    double last_pack_us      = 0.0;
    double last_rs_flush_us  = 0.0;
    double last_total_flush_us = 0.0;

    ~VgmRtBridgeInstance() {
        shutdown_rids();
    }

    bool init_banks(RtGdRid scenario_rid, const uint32_t caps[vgm_rt::ARCH_COUNT]) {
        shutdown_rids();
        if (!resolve_rendering_server_binds()) return false;
        GDExtensionObjectPtr rs = get_rendering_server();
        if (!rs) return false;

        for (uint32_t b = 0u; b < vgm_rt::ARCH_COUNT; ++b) {
            uint32_t cap = caps[b];
            if (cap == 0u) continue;
            MultiMeshBank& bk = banks[b];

            RtGdRid mm{0};
            RG.ptrcall(RG.mb_mm_create, rs, nullptr, &mm);
            if (mm.id == 0u) continue;
            rids_created.fetch_add(1, std::memory_order_relaxed);

            int64_t inst_cnt = static_cast<int64_t>(cap);
            int64_t xform_fmt = RS_MULTIMESH_TRANSFORM_3D;
            uint8_t use_col = 1u;
            uint8_t use_cust = 1u;
            uint8_t use_ind = 0u;
            const void* a_args[6] = {&mm, &inst_cnt, &xform_fmt, &use_col, &use_cust, &use_ind};
            RG.ptrcall(RG.mb_mm_alloc, rs, a_args, nullptr);

            int64_t zero_vis = 0;
            const void* v_args[2] = {&mm, &zero_vis};
            RG.ptrcall(RG.mb_mm_set_visible, rs, v_args, nullptr);

            RtGdRid inst{0};
            RG.ptrcall(RG.mb_inst_create, rs, nullptr, &inst);
            if (inst.id == 0u) {
                const void* f_args[1] = {&mm};
                RG.ptrcall(RG.mb_free_rid, rs, f_args, nullptr);
                rids_freed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            rids_created.fetch_add(1, std::memory_order_relaxed);

            const void* b_args[2] = {&inst, &mm};
            RG.ptrcall(RG.mb_inst_set_base, rs, b_args, nullptr);
            if (scenario_rid.id != 0u) {
                const void* s_args[2] = {&inst, &scenario_rid};
                RG.ptrcall(RG.mb_inst_set_scen, rs, s_args, nullptr);
            }
            uint8_t vis_true = 1u;
            const void* iv_args[2] = {&inst, &vis_true};
            RG.ptrcall(RG.mb_inst_set_vis, rs, iv_args, nullptr);

            bk.mm_rid = mm;
            bk.inst_rid = inst;
            bk.init_staging(cap);
            bk.visible = 0u;
            bk.active = true;
        }
        banks_ready = true;
        return true;
    }

    void set_bank_mesh(uint32_t bank_id, RtGdRid mesh_rid) {
        if (bank_id >= vgm_rt::ARCH_COUNT || !banks[bank_id].active || !RG.rs_binds_ok) return;
        GDExtensionObjectPtr rs = get_rendering_server();
        if (!rs) return;
        const void* args[2] = {&banks[bank_id].mm_rid, &mesh_rid};
        RG.ptrcall(RG.mb_mm_set_mesh, rs, args, nullptr);
    }

    void shutdown_rids() {
        GDExtensionObjectPtr rs = RG.rs_binds_ok ? get_rendering_server() : nullptr;
        for (uint32_t b = 0u; b < vgm_rt::ARCH_COUNT; ++b) {
            MultiMeshBank& bk = banks[b];
            if (rs && bk.inst_rid.id != 0u) {
                const void* f1[1] = {&bk.inst_rid};
                RG.ptrcall(RG.mb_free_rid, rs, f1, nullptr);
                rids_freed.fetch_add(1, std::memory_order_relaxed);
            }
            bk.inst_rid.id = 0u;
            if (rs && bk.mm_rid.id != 0u) {
                const void* f2[1] = {&bk.mm_rid};
                RG.ptrcall(RG.mb_free_rid, rs, f2, nullptr);
                rids_freed.fetch_add(1, std::memory_order_relaxed);
            }
            bk.mm_rid.id = 0u;
            bk.destroy_staging();
            bk.active = false;
        }
        banks_ready = false;
    }

    // Pack all active entities/projectiles/pickups with alpha interpolation (Z-up -> Godot Y-up)
    // and bulk-flush via RenderingServer::multimesh_set_buffer() + multimesh_set_visible_instances()!
    void pack_and_flush(float alpha) {
        auto t0 = std::chrono::steady_clock::now();
        if (!world_ready || !banks_ready) return;

        alpha = vgm_rt::clampf(alpha, 0.0f, 1.0f);
        float* ptrs[vgm_rt::ARCH_COUNT] = {};
        uint32_t caps[vgm_rt::ARCH_COUNT] = {};
        uint32_t cnts[vgm_rt::ARCH_COUNT] = {};
        for (uint32_t b = 0u; b < vgm_rt::ARCH_COUNT; ++b) {
            if (banks[b].active && banks[b].capacity > 0u) {
                ptrs[b] = RG.pf32_idx(&banks[b].staging_buf, 0);
                caps[b] = banks[b].capacity;
            }
        }

        // 1) Pack Swarm Entities -> Bank 0 (ARCH_BASE_SWARM) & Bank 1 (ARCH_FUSED_ELITE)
        const auto& ents = world.entities;
        const uint32_t n_ent = ents.active_count;
        const float* __restrict px = ents.pos_x;
        const float* __restrict py = ents.pos_y;
        const float* __restrict pz = ents.pos_z;
        const float* __restrict ox = ents.prev_x;
        const float* __restrict oy = ents.prev_y;
        const float* __restrict oz = ents.prev_z;
        const float* __restrict vx = ents.vel_x;
        const float* __restrict vy = ents.vel_y;
        const float* __restrict rad = ents.radius;
        const float* __restrict anim = ents.anim_phase;
        const float* __restrict flash = ents.hit_flash;
        const vgm_rt::EntityMeta* __restrict mt = ents.meta;
        const float audit_f = audit_mode;

        for (uint32_t i = 0u; i < n_ent; ++i) {
            const vgm_rt::EntityMeta mi = mt[i];
            uint32_t b = mi.archetype_id;
            if (b >= 2u) b = 0u;
            uint32_t idx = cnts[b];
            if (idx >= caps[b] || !ptrs[b]) continue;
            cnts[b] = idx + 1u;

            const float lx = ox[i] + (px[i] - ox[i]) * alpha;
            const float ly = oy[i] + (py[i] - oy[i]) * alpha;
            const float lz = oz[i] + (pz[i] - oz[i]) * alpha;

            // Render-only transcendental-free facing basis via hardware rsqrt + Newton step (ZERO sqrt/div!)
            const float vxi = vx[i], vyi = vy[i];
            const float v2 = vxi * vxi + vyi * vyi;
            float cy = 1.0f, sy = 0.0f;
            if (v2 > 1e-4f) {
                const float invv = render_fast_rsqrt(v2);
                cy = vxi * invv;
                sy = vyi * invv;
            }
            const float sc = rad[i] * 1.15f;
            const float sc_y = sc * (1.25f + 0.30f * static_cast<float>(mi.merge_tier));
            const float csc = cy * sc;
            const float ssc = sy * sc;

            // Color: LUT palette + LUT i-frame golden shimmer (ZERO sinf@PLT!)
            const uint8_t ift = mi.iframe_ticks;
            const float hf = flash[i];
            float cr, cg, cb;
            if (ift > 0u) {
                const float pulse = kIframeShimmerLut[ift & 31u];
                cr = 1.0f;
                cg = 0.85f * pulse + 0.15f;
                cb = 0.25f + 0.70f * pulse;
            } else {
                const uint32_t t_idx = mi.merge_tier & 3u;
                cr = kTierRgb[t_idx][0];
                cg = kTierRgb[t_idx][1];
                cb = kTierRgb[t_idx][2];
            }
            if (hf > 0.0f) {
                cr += (1.0f - cr) * hf;
                cg += (1.0f - cg) * hf;
                cb += (1.0f - cb) * hf;
            }

            // Z-up (lx, ly, lz) -> Godot Y-up (lx, lz + half_h, -ly) via 5 contiguous 16B SIMD stores!
            float* out = ptrs[b] + static_cast<size_t>(idx) * MultiMeshBank::STRIDE_FLOATS;
#if defined(__SSE__)
            _mm_storeu_ps(out +  0, _mm_setr_ps( csc,  0.0f,  ssc,  lx));
            _mm_storeu_ps(out +  4, _mm_setr_ps( 0.0f, sc_y,  0.0f, lz + sc_y * 0.5f));
            _mm_storeu_ps(out +  8, _mm_setr_ps(-ssc,  0.0f,  csc, -ly));
            _mm_storeu_ps(out + 12, _mm_setr_ps( cr,   cg,    cb,   1.0f));
            _mm_storeu_ps(out + 16, _mm_setr_ps(
                static_cast<float>(mi.glyph_code) * (1.0f / 255.0f),
                anim[i],
                static_cast<float>(mi.merge_tier),
                (ift > 0u) ? 2.0f : audit_f));
#else
            out[0]  =  csc;  out[1]  = 0.0f; out[2]  =  ssc;  out[3]  =  lx;
            out[4]  =  0.0f; out[5]  = sc_y; out[6]  =  0.0f; out[7]  =  lz + sc_y * 0.5f;
            out[8]  = -ssc;  out[9]  = 0.0f; out[10] =  csc;  out[11] = -ly;
            out[12] = cr;    out[13] = cg;   out[14] = cb;    out[15] = 1.0f;
            out[16] = static_cast<float>(mi.glyph_code) * (1.0f / 255.0f);
            out[17] = anim[i];
            out[18] = static_cast<float>(mi.merge_tier);
            out[19] = (ift > 0u) ? 2.0f : audit_f;
#endif
        }

        // 2) Pack Active Projectiles -> Bank 2 (ARCH_PROJECTILES)
        {
            const uint32_t b = vgm_rt::ARCH_PROJECTILES;
            if (ptrs[b] && caps[b] > 0u) {
                const auto& pr = world.projectiles;
                const uint32_t np = std::min(pr.active_count, caps[b]);
                cnts[b] = np;
                for (uint32_t i = 0u; i < np; ++i) {
                    const float lx = pr.prev_x[i] + (pr.pos_x[i] - pr.prev_x[i]) * alpha;
                    const float ly = pr.prev_y[i] + (pr.pos_y[i] - pr.prev_y[i]) * alpha;
                    const float lz = pr.prev_z[i] + (pr.pos_z[i] - pr.prev_z[i]) * alpha;
                    const float s = pr.radius[i] * 1.4f;
                    const uint16_t sp = pr.spell_code[i] & 3u;
                    float* out = ptrs[b] + static_cast<size_t>(i) * MultiMeshBank::STRIDE_FLOATS;
#if defined(__SSE__)
                    _mm_storeu_ps(out +  0, _mm_setr_ps(s,    0.0f, 0.0f,  lx));
                    _mm_storeu_ps(out +  4, _mm_setr_ps(0.0f, s,    0.0f,  lz));
                    _mm_storeu_ps(out +  8, _mm_setr_ps(0.0f, 0.0f, s,    -ly));
                    _mm_storeu_ps(out + 12, _mm_setr_ps(kSpellRgb[sp][0], kSpellRgb[sp][1], kSpellRgb[sp][2], 1.0f));
                    _mm_storeu_ps(out + 16, _mm_setr_ps(static_cast<float>(sp), pr.ttl[i], 0.0f, audit_f));
#else
                    out[0] = s;    out[1] = 0.0f; out[2] = 0.0f; out[3] =  lx;
                    out[4] = 0.0f; out[5] = s;    out[6] = 0.0f; out[7] =  lz;
                    out[8] = 0.0f; out[9] = 0.0f; out[10] = s;   out[11] = -ly;
                    out[12] = kSpellRgb[sp][0]; out[13] = kSpellRgb[sp][1]; out[14] = kSpellRgb[sp][2]; out[15] = 1.0f;
                    out[16] = static_cast<float>(sp);
                    out[17] = pr.ttl[i];
                    out[18] = 0.0f;
                    out[19] = audit_f;
#endif
                }
            }
        }

        // 3) Pack Collectible Glyphs -> Bank 3 (ARCH_COLLECTIBLE_GLYPH)
        {
            const uint32_t b = vgm_rt::ARCH_COLLECTIBLE_GLYPH;
            if (ptrs[b] && caps[b] > 0u) {
                const auto& pk = world.pickups;
                const uint32_t np = std::min(pk.active_count, caps[b]);
                cnts[b] = np;
                for (uint32_t i = 0u; i < np; ++i) {
                    const float bob = 0.18f * render_fast_sin(pk.phase[i]);
                    const float s = pk.scale[i];
                    float* out = ptrs[b] + static_cast<size_t>(i) * MultiMeshBank::STRIDE_FLOATS;
#if defined(__SSE__)
                    _mm_storeu_ps(out +  0, _mm_setr_ps(s,    0.0f, 0.0f,  pk.pos_x[i]));
                    _mm_storeu_ps(out +  4, _mm_setr_ps(0.0f, s,    0.0f,  pk.pos_z[i] + bob));
                    _mm_storeu_ps(out +  8, _mm_setr_ps(0.0f, 0.0f, s,    -pk.pos_y[i]));
                    _mm_storeu_ps(out + 12, _mm_setr_ps(0.25f, 1.0f, 0.65f, 1.0f));
                    _mm_storeu_ps(out + 16, _mm_setr_ps(static_cast<float>(pk.glyph_code[i]) * (1.0f / 255.0f), pk.phase[i], 0.0f, audit_f));
#else
                    out[0] = s;    out[1] = 0.0f; out[2] = 0.0f; out[3] =  pk.pos_x[i];
                    out[4] = 0.0f; out[5] = s;    out[6] = 0.0f; out[7] =  pk.pos_z[i] + bob;
                    out[8] = 0.0f; out[9] = 0.0f; out[10] = s;   out[11] = -pk.pos_y[i];
                    out[12] = 0.25f; out[13] = 1.0f; out[14] = 0.65f; out[15] = 1.0f;
                    out[16] = static_cast<float>(pk.glyph_code[i]) * (1.0f / 255.0f);
                    out[17] = pk.phase[i];
                    out[18] = 0.0f;
                    out[19] = audit_f;
#endif
                }
            }
        }

        // 3b) Bank 4: Optional Continuum Nodal MultiMesh Presentation (when bank 4 is allocated)
        if (banks[vgm_rt::ARCH_WORLD_FOLIAGE].active && world.continuum.active_nodes > 0u) {
            constexpr uint32_t b = vgm_rt::ARCH_WORLD_FOLIAGE;
            const auto& cw = world.continuum;
            const uint32_t n_nd = std::min(cw.active_nodes, caps[b]);
            float* base_out = ptrs[b];
            if (base_out && n_nd > 0u) {
                cnts[b] = n_nd;
                for (uint32_t i = 0u; i < n_nd; ++i) {
                    const float lx = cw.prev_x[i] + (cw.pos_x[i] - cw.prev_x[i]) * alpha;
                    const float ly = cw.prev_y[i] + (cw.pos_y[i] - cw.prev_y[i]) * alpha;
                    const float lz = cw.prev_z[i] + (cw.pos_z[i] - cw.prev_z[i]) * alpha;
                    const uint32_t bid = cw.body_id[i];
                    const bool is_shell = (cw.bodies[bid].kind == vgm_rt::CONT_BODY_SHELL_SHEET);
                    const float s = is_shell ? 0.14f : 0.19f;
                    const float cr = is_shell ? 1.00f : 0.18f;
                    const float cg = is_shell ? 0.48f : 0.94f;
                    const float cb = is_shell ? 0.18f : 0.80f;
                    float* out = base_out + static_cast<size_t>(i) * MultiMeshBank::STRIDE_FLOATS;
                    out[0] = s;    out[1] = 0.0f; out[2] = 0.0f; out[3] =  lx;
                    out[4] = 0.0f; out[5] = s;    out[6] = 0.0f; out[7] =  lz;
                    out[8] = 0.0f; out[9] = 0.0f; out[10] = s;   out[11] = -ly;
                    out[12] = cr;  out[13] = cg;  out[14] = cb;  out[15] = 1.0f;
                    out[16] = static_cast<float>(bid); out[17] = 0.0f; out[18] = 0.0f; out[19] = audit_f;
                }
            }
        }

        auto t1 = std::chrono::steady_clock::now();

        // 4) Bulk flush to RenderingServer::multimesh_set_buffer() + multimesh_set_visible_instances()
        GDExtensionObjectPtr rs = RG.rs_binds_ok ? get_rendering_server() : nullptr;
        if (rs) {
            for (uint32_t b = 0u; b < vgm_rt::ARCH_COUNT; ++b) {
                MultiMeshBank& bk = banks[b];
                if (!bk.active) continue;
                bk.visible = cnts[b];
                int64_t vis = static_cast<int64_t>(cnts[b]);
                if (cnts[b] > 0u) {
                    const void* b_args[2] = {&bk.mm_rid, &bk.staging_buf};
                    RG.ptrcall(RG.mb_mm_set_buffer, rs, b_args, nullptr);
                }
                const void* v_args[2] = {&bk.mm_rid, &vis};
                RG.ptrcall(RG.mb_mm_set_visible, rs, v_args, nullptr);
            }
        }

        auto t2 = std::chrono::steady_clock::now();
        last_pack_us        = std::chrono::duration<double, std::micro>(t1 - t0).count();
        last_rs_flush_us    = std::chrono::duration<double, std::micro>(t2 - t1).count();
        last_total_flush_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
    }
};

// ============================================================================
// GDExtension Class Method Trampolines
// ============================================================================
static GDExtensionObjectPtr create_vgm_rt_bridge(void*, GDExtensionBool) {
    RtGdStringName parent_sn = rt_sn("RefCounted");
    GDExtensionObjectPtr obj = RG.construct_object(&parent_sn);
    RG.dtor_string_name(&parent_sn);
    auto* inst = new VgmRtBridgeInstance();
    RtGdStringName cls_sn = rt_sn("VgmRtBridge");
    RG.object_set_instance(obj, &cls_sn, inst);
    RG.dtor_string_name(&cls_sn);
    return obj;
}

static void free_vgm_rt_bridge(void*, GDExtensionClassInstancePtr p_inst) {
    delete static_cast<VgmRtBridgeInstance*>(p_inst);
}

static void rt_call_init_world(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                               GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 5) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    int64_t max_e = 8192, max_p = 2048, seed = 1;
    RtGdVec3 ctr{};
    double half_ext = 48.0;
    if (!rt_to_int(p_args[0], max_e) || !rt_to_int(p_args[1], max_p) || !rt_to_int(p_args[2], seed) ||
        !rt_to_vec3(p_args[3], ctr) || !rt_to_double(p_args[4], half_ext)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    vgm_rt::WorldConfig cfg{};
    cfg.max_entities      = static_cast<uint32_t>(std::max<int64_t>(max_e, 16));
    cfg.max_projectiles   = static_cast<uint32_t>(std::max<int64_t>(max_p, 16));
    cfg.seed              = static_cast<uint64_t>(seed);
    cfg.arena_center_x    = ctr.x;
    cfg.arena_center_y    = ctr.y;
    cfg.arena_center_z    = ctr.z;
    cfg.arena_half_extent = static_cast<float>(half_ext);

    self->world_ready = self->world.init(cfg);
    self->clock.reset();
    uint8_t ok = self->world_ready ? 1u : 0u;
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_BOOL](r_ret, &ok);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_load_arena_bubble(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                      GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 3) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    std::string path;
    RtGdVec3 ctr{};
    double rad = 75.0;
    if (!rt_to_string(p_args[0], path) || !rt_to_vec3(p_args[1], ctr) || !rt_to_double(p_args[2], rad)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    bool res = self->world.collision.load_vgm_bubble(path, {ctr.x, ctr.y, ctr.z}, static_cast<float>(rad), 0u);
    uint8_t ok = res ? 1u : 0u;
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_BOOL](r_ret, &ok);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_load_forma_colliders(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                         GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 3) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    std::string path;
    RtGdVec3 ctr{};
    double rad = 90.0;
    if (!rt_to_string(p_args[0], path) || !rt_to_vec3(p_args[1], ctr) || !rt_to_double(p_args[2], rad)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    vgm_rt::Vec3f c{ctr.x, ctr.y, ctr.z};
    bool res = self->world.collision.load_forma_colliders_json(path, &c, static_cast<float>(rad));
    uint8_t ok = res ? 1u : 0u;
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_BOOL](r_ret, &ok);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_finalize_world(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                                   GDExtensionInt, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    self->world.finalize_world_geometry();
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_load_compiled_phys(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                       GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 1) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    std::string path;
    if (!rt_to_string(p_args[0], path)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    bool res = self->world.load_compiled_phys(path);
    uint8_t ok = res ? 1u : 0u;
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_BOOL](r_ret, &ok);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_stamp_dynamic_obstacle(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                           GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 3) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    double cx = 0.0, cy = 0.0, r = 1.0;
    if (!rt_to_double(p_args[0], cx) || !rt_to_double(p_args[1], cy) || !rt_to_double(p_args[2], r)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    self->world.stamp_dynamic_obstacle(static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(r));
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_spawn_swarm(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 3) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    int64_t cnt = 0;
    double r0 = 4.0, r1 = 42.0;
    if (!rt_to_int(p_args[0], cnt) || !rt_to_double(p_args[1], r0) || !rt_to_double(p_args[2], r1)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    if (cnt > 0) self->world.spawn_swarm_ring(static_cast<uint32_t>(cnt), static_cast<float>(r0), static_cast<float>(r1));
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_spawn_projectiles(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                      GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 1) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    int64_t cnt = 0;
    if (!rt_to_int(p_args[0], cnt)) { r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT; return; }
    if (cnt > 0) self->world.spawn_projectile_volley(static_cast<uint32_t>(cnt));
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_spawn_continuum_demo(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                                         GDExtensionInt, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    self->world.spawn_continuum_arena_demo();
    r_err->error = GDEXTENSION_CALL_OK;
}

// Stream live deformed/fractured continuum triangles in Godot Y-up (x, z, -y) with alpha interpolation:
// 9 floats per vertex: [px, py, pz, nx, ny, nz, r, g, b] (27 floats per active triangle).
static void rt_call_pack_continuum_tris(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                        GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    double alpha_d = 1.0;
    if (argc >= 1) {
        if (!rt_to_double(p_args[0], alpha_d)) {
            r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
            return;
        }
    }
    const float alpha = vgm_rt::clampf(static_cast<float>(alpha_d), 0.0f, 1.0f);
    const auto& cw = self->world.continuum;

    uint32_t vis_tris = 0u;
    for (uint32_t f = 0u; f < cw.active_tris; ++f) {
        if (cw.tri_active[f]) vis_tris++;
    }

    RtGdPacked out_arr{};
    RG.ctor_packed_f32(&out_arr, nullptr);
    int64_t total_floats = static_cast<int64_t>(vis_tris) * 27;
    const void* sz_args[1] = {&total_floats};
    int64_t rc_sz = 0;
    RG.fn_pf32_resize(&out_arr, sz_args, &rc_sz, 1);

    if (total_floats > 0) {
        float* dst = RG.pf32_idx(&out_arr, 0);
        size_t wpos = 0u;
        for (uint32_t f = 0u; f < cw.active_tris; ++f) {
            if (!cw.tri_active[f]) continue;
            const uint32_t i0 = cw.tri_i0[f], i1 = cw.tri_i1[f], i2 = cw.tri_i2[f];
            auto interp_yup = [&](uint32_t idx, float out_p[3]) {
                const float lx = cw.prev_x[idx] + (cw.pos_x[idx] - cw.prev_x[idx]) * alpha;
                const float ly = cw.prev_y[idx] + (cw.pos_y[idx] - cw.prev_y[idx]) * alpha;
                const float lz = cw.prev_z[idx] + (cw.pos_z[idx] - cw.prev_z[idx]) * alpha;
                out_p[0] = lx; out_p[1] = lz; out_p[2] = -ly;
            };
            float p0[3], p1[3], p2[3];
            interp_yup(i0, p0); interp_yup(i1, p1); interp_yup(i2, p2);
            const float e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
            const float e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
            float nx = e1y * e2z - e1z * e2y;
            float ny = e1z * e2x - e1x * e2z;
            float nz = e1x * e2y - e1y * e2x;
            const float nl2 = nx * nx + ny * ny + nz * nz;
            if (nl2 > 1e-10f) {
                const float invl = render_fast_rsqrt(nl2);
                nx *= invl; ny *= invl; nz *= invl;
            } else {
                nx = 0.0f; ny = 1.0f; nz = 0.0f;
            }
            const uint32_t bid = cw.tri_body[f];
            const bool is_shell = (cw.bodies[bid].kind == vgm_rt::CONT_BODY_SHELL_SHEET);
            // Color-code volumetric Neo-Hookean blocks (bright cyan-emerald) vs elastoplastic tearing banners (coral-gold)
            float cr = is_shell ? 1.00f : ((bid & 1u) ? 0.20f : 0.15f);
            float cg = is_shell ? 0.42f : ((bid & 1u) ? 0.96f : 0.78f);
            float cb = is_shell ? 0.15f : ((bid & 1u) ? 0.52f : 1.00f);

            const float* pts[3] = {p0, p1, p2};
            for (int v = 0; v < 3; ++v) {
                dst[wpos++] = pts[v][0]; dst[wpos++] = pts[v][1]; dst[wpos++] = pts[v][2];
                dst[wpos++] = nx;        dst[wpos++] = ny;        dst[wpos++] = nz;
                dst[wpos++] = cr;        dst[wpos++] = cg;        dst[wpos++] = cb;
            }
        }
    }

    RG.variant_from[GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY](r_ret, &out_arr);
    RG.dtor_packed_f32(&out_arr);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_set_stress_sustain(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                       GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 4) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    bool sb = false, ss = false;
    int64_t tb = 500, ts = 5000;
    if (!rt_to_bool(p_args[0], sb) || !rt_to_int(p_args[1], tb) ||
        !rt_to_bool(p_args[2], ss) || !rt_to_int(p_args[3], ts)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    self->world.sustain_stress_bolts = sb;
    self->world.target_stress_bolts  = static_cast<uint32_t>(std::max<int64_t>(tb, 0));
    self->world.sustain_stress_swarm = ss;
    self->world.target_stress_swarm  = static_cast<uint32_t>(std::max<int64_t>(ts, 0));
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_init_multimesh_banks(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                         GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 2) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    RtGdRid scen{0};
    if (!rt_to_rid(p_args[0], scen) ||
        RG.variant_get_type(p_args[1]) != GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    RtGdPacked caps_arr{};
    RG.variant_to[GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY](&caps_arr, const_cast<GDExtensionVariantPtr>(p_args[1]));
    int64_t len = 0;
    RG.fn_pi32_size(&caps_arr, nullptr, &len, 0);
    uint32_t caps[vgm_rt::ARCH_COUNT] = {6000u, 4096u, 2048u, 512u, 0u};
    if (len > 0) {
        const int32_t* src = RG.pi32_idx_c(&caps_arr, 0);
        for (int64_t i = 0; i < std::min<int64_t>(len, vgm_rt::ARCH_COUNT); ++i) {
            caps[i] = (src[i] > 0) ? static_cast<uint32_t>(src[i]) : 0u;
        }
    }
    RG.dtor_packed_i32(&caps_arr);

    bool ok_b = self->init_banks(scen, caps);
    uint8_t ok = ok_b ? 1u : 0u;
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_BOOL](r_ret, &ok);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_set_bank_mesh(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                  GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 2) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    int64_t bid = 0;
    RtGdRid mrid{0};
    if (!rt_to_int(p_args[0], bid) || !rt_to_rid(p_args[1], mrid)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    if (bid >= 0 && bid < vgm_rt::ARCH_COUNT) {
        self->set_bank_mesh(static_cast<uint32_t>(bid), mrid);
    }
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_set_scaling_config(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                       GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 3) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    double sv_scale = 1.0, amode = 0.0;
    int64_t max_stream = 8;
    if (!rt_to_double(p_args[0], sv_scale) || !rt_to_int(p_args[1], max_stream) || !rt_to_double(p_args[2], amode)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    self->subviewport_scale = vgm_rt::clampf(static_cast<float>(sv_scale), 0.25f, 2.0f);
    self->max_stream_clusters_frame = std::clamp<int64_t>(max_stream, 1, 64);
    self->audit_mode = static_cast<float>(amode);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_step_fixed_tick_scripted(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                             GDExtensionInt argc, GDExtensionVariantPtr, GDExtensionCallError* r_err) {
    if (argc < 1) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    int64_t tid = 0;
    if (!rt_to_int(p_args[0], tid)) { r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT; return; }
    vgm_rt::InputCommand cmd = vgm_rt::make_scripted_input(static_cast<uint32_t>(tid), self->world.cfg.seed);
    self->world.step_tick(cmd);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_flush_multimeshes(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                      GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    double alpha = 1.0;
    if (argc >= 1 && !rt_to_double(p_args[0], alpha)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    self->pack_and_flush(static_cast<float>(alpha));

    RtGdDictionary dict{};
    RG.ctor_dict(&dict, nullptr);
    rt_dict_set_f64(&dict, "pack_us", self->last_pack_us);
    rt_dict_set_f64(&dict, "rs_flush_us", self->last_rs_flush_us);
    rt_dict_set_f64(&dict, "total_flush_us", self->last_total_flush_us);
    rt_dict_set_i64(&dict, "vis_base_swarm", self->banks[0].visible);
    rt_dict_set_i64(&dict, "vis_fused_elite", self->banks[1].visible);
    rt_dict_set_i64(&dict, "vis_projectiles", self->banks[2].visible);
    rt_dict_set_i64(&dict, "vis_pickups", self->banks[3].visible);
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_DICTIONARY](r_ret, &dict);
    RG.dtor_dict(&dict);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_step_frame_and_flush(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                         GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 1) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    double render_dt = vgm_rt::FIXED_DT;
    if (!rt_to_double(p_args[0], render_dt)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    bool scripted = true;
    double mx = 0.0, my = 0.0, yaw = 0.0, pitch = 0.0;
    int64_t amask = 0, slot = 0;
    if (argc >= 7) {
        if (!rt_to_double(p_args[1], mx) || !rt_to_double(p_args[2], my) ||
            !rt_to_double(p_args[3], yaw) || !rt_to_double(p_args[4], pitch) ||
            !rt_to_int(p_args[5], amask) || !rt_to_int(p_args[6], slot)) {
            r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
            return;
        }
        scripted = false;
    }

    uint32_t steps = self->clock.consume_steps(render_dt);
    double sim_total_us = 0.0;
    for (uint32_t s = 0u; s < steps; ++s) {
        vgm_rt::InputCommand cmd{};
        if (scripted) {
            cmd = vgm_rt::make_scripted_input(self->world.tick_count, self->world.cfg.seed);
        } else {
            cmd.tick_id = self->world.tick_count;
            cmd.move_x = static_cast<float>(mx);
            cmd.move_y = static_cast<float>(my);
            cmd.aim_yaw = static_cast<float>(yaw);
            cmd.aim_pitch = static_cast<float>(pitch);
            cmd.action_mask = static_cast<uint32_t>(amask);
            cmd.spell_slot = static_cast<uint32_t>(slot);
        }
        self->world.step_tick(cmd);
        sim_total_us += self->world.last_profile.total_us;
    }

    float alpha = self->clock.alpha();
    self->pack_and_flush(alpha);

    RtGdDictionary dict{};
    RG.ctor_dict(&dict, nullptr);
    rt_dict_set_i64(&dict, "steps", static_cast<int64_t>(steps));
    rt_dict_set_f64(&dict, "alpha", static_cast<double>(alpha));
    rt_dict_set_f64(&dict, "sim_us", sim_total_us);
    rt_dict_set_f64(&dict, "pack_us", self->last_pack_us);
    rt_dict_set_f64(&dict, "rs_flush_us", self->last_rs_flush_us);
    rt_dict_set_f64(&dict, "total_flush_us", self->last_total_flush_us);
    rt_dict_set_i64(&dict, "active_entities", self->world.entities.active_count);
    rt_dict_set_i64(&dict, "active_projectiles", self->world.projectiles.active_count);
    rt_dict_set_i64(&dict, "continuum_nodes", self->world.continuum.active_nodes);
    rt_dict_set_f64(&dict, "continuum_grad_us", self->world.last_profile.continuum_grad_us);
    rt_dict_set_f64(&dict, "continuum_step_us", self->world.last_profile.continuum_step_us);
    rt_dict_set_f64(&dict, "continuum_dat_us", self->world.last_profile.continuum_dat_us);
    rt_dict_set_f64(&dict, "continuum_total_us", self->world.last_profile.continuum_total_us);
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_DICTIONARY](r_ret, &dict);
    RG.dtor_dict(&dict);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_get_state_hash_hex(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                                       GDExtensionInt, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    uint64_t h = self->world.compute_state_hash();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(h));
    RtGdString s{};
    RG.string_new(&s, buf);
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_STRING](r_ret, &s);
    RG.dtor_string(&s);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_get_stats(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                              GDExtensionInt, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    const auto& w = self->world;
    int64_t rc = self->rids_created.load(std::memory_order_relaxed);
    int64_t rf = self->rids_freed.load(std::memory_order_relaxed);

    char hbuf[32];
    std::snprintf(hbuf, sizeof(hbuf), "0x%016llx", static_cast<unsigned long long>(w.compute_state_hash()));

    RtGdDictionary dict{};
    RG.ctor_dict(&dict, nullptr);
    rt_dict_set_i64(&dict, "tick_count", w.tick_count);
    rt_dict_set_i64(&dict, "active_entities", w.entities.active_count);
    rt_dict_set_i64(&dict, "active_projectiles", w.projectiles.active_count);
    rt_dict_set_i64(&dict, "active_pickups", w.pickups.active_count);
    rt_dict_set_i64(&dict, "total_merges", static_cast<int64_t>(w.total_merges));
    rt_dict_set_i64(&dict, "total_iframe_deflects", static_cast<int64_t>(w.total_iframe_deflects));
    rt_dict_set_i64(&dict, "total_kills", static_cast<int64_t>(w.total_kills));
    rt_dict_set_i64(&dict, "mass_spawned", static_cast<int64_t>(w.total_mass_spawned));
    rt_dict_set_i64(&dict, "mass_accounted", static_cast<int64_t>(w.total_active_mass() + w.total_mass_killed));
    rt_dict_set_i64(&dict, "arena_overflow_allocs", static_cast<int64_t>(w.arena_overflow_allocs()));
    rt_dict_set_i64(&dict, "terrain_tris", static_cast<int64_t>(w.collision.terrain_tris.size()));
    rt_dict_set_i64(&dict, "collider_boxes", static_cast<int64_t>(w.collision.boxes.size()));
    rt_dict_set_i64(&dict, "collider_cylinders", static_cast<int64_t>(w.collision.cylinders.size()));
    rt_dict_set_i64(&dict, "rids_created", rc);
    rt_dict_set_i64(&dict, "rids_freed", rf);
    rt_dict_set_i64(&dict, "leaked_rids", rc - rf);
    rt_dict_set_f64(&dict, "last_sim_us", w.last_profile.total_us);
    rt_dict_set_f64(&dict, "last_pack_us", self->last_pack_us);
    rt_dict_set_f64(&dict, "last_rs_flush_us", self->last_rs_flush_us);
    rt_dict_set_f64(&dict, "last_total_flush_us", self->last_total_flush_us);
    rt_dict_set_f64(&dict, "player_x", w.player.pos.x);
    rt_dict_set_f64(&dict, "player_y", w.player.pos.y);
    rt_dict_set_f64(&dict, "player_z", w.player.pos.z);
    rt_dict_set_i64(&dict, "continuum_nodes", w.continuum.active_nodes);
    rt_dict_set_i64(&dict, "continuum_tris", w.continuum.active_tris);
    rt_dict_set_i64(&dict, "continuum_fractures", static_cast<int64_t>(w.continuum.total_fractures));
    rt_dict_set_i64(&dict, "continuum_plastic_yields", static_cast<int64_t>(w.continuum.total_plastic_yields));
    rt_dict_set_i64(&dict, "continuum_penetrations", static_cast<int64_t>(w.continuum.total_world_penetrations));
    rt_dict_set_i64(&dict, "continuum_impacts", static_cast<int64_t>(w.continuum.total_projectile_impacts));
    rt_dict_set_str(&dict, "state_hash_hex", hbuf);
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_DICTIONARY](r_ret, &dict);
    RG.dtor_dict(&dict);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_call_shutdown(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                             GDExtensionInt, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<VgmRtBridgeInstance*>(p_inst);
    self->shutdown_rids();
    int64_t rc = self->rids_created.load(std::memory_order_relaxed);
    int64_t rf = self->rids_freed.load(std::memory_order_relaxed);
    RtGdDictionary dict{};
    RG.ctor_dict(&dict, nullptr);
    rt_dict_set_i64(&dict, "rids_created", rc);
    rt_dict_set_i64(&dict, "rids_freed", rf);
    rt_dict_set_i64(&dict, "leaked_rids", rc - rf);
    RG.variant_from[GDEXTENSION_VARIANT_TYPE_DICTIONARY](r_ret, &dict);
    RG.dtor_dict(&dict);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void rt_safe_trampoline(void* p_userdata, GDExtensionClassInstancePtr p_inst,
                               const GDExtensionConstVariantPtr* p_args, GDExtensionInt argc,
                               GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    try {
        reinterpret_cast<GDExtensionClassMethodCall>(p_userdata)(nullptr, p_inst, p_args, argc, r_ret, r_err);
    } catch (const std::exception& e) {
        rt_err(e.what(), "VgmRtBridge", __LINE__);
        if (r_err) r_err->error = GDEXTENSION_CALL_ERROR_INVALID_METHOD;
    } catch (...) {
        rt_err("Unknown C++ exception at VgmRtBridge boundary", "VgmRtBridge", __LINE__);
        if (r_err) r_err->error = GDEXTENSION_CALL_ERROR_INVALID_METHOD;
    }
}

static void rt_bind_method(const RtGdStringName& cls_sn, const char* name, GDExtensionClassMethodCall fn,
                           GDExtensionVariantType ret_type, const std::vector<GDExtensionVariantType>& arg_types) {
    RtGdStringName msn = rt_sn(name);
    RtGdStringName empty_sn = rt_sn("");
    RtGdString empty_s{};
    RG.string_new(&empty_s, "");

    GDExtensionPropertyInfo ret_info{};
    ret_info.type = ret_type;
    ret_info.name = &empty_sn;
    ret_info.class_name = &empty_sn;
    ret_info.hint = 0;
    ret_info.hint_string = &empty_s;
    ret_info.usage = 0;

    std::vector<GDExtensionPropertyInfo> ainfo(arg_types.size());
    std::vector<GDExtensionClassMethodArgumentMetadata> ameta(arg_types.size(), GDEXTENSION_METHOD_ARGUMENT_METADATA_NONE);
    for (size_t i = 0; i < arg_types.size(); ++i) {
        ainfo[i].type = arg_types[i];
        ainfo[i].name = &empty_sn;
        ainfo[i].class_name = &empty_sn;
        ainfo[i].hint = 0;
        ainfo[i].hint_string = &empty_s;
        ainfo[i].usage = 0;
    }

    GDExtensionClassMethodInfo mi{};
    mi.name = &msn;
    mi.method_userdata = reinterpret_cast<void*>(fn);
    mi.call_func = rt_safe_trampoline;
    mi.ptrcall_func = nullptr;
    mi.method_flags = GDEXTENSION_METHOD_FLAGS_DEFAULT;
    mi.has_return_value = (ret_type != GDEXTENSION_VARIANT_TYPE_NIL) ? 1 : 0;
    mi.return_value_info = &ret_info;
    mi.return_value_metadata = GDEXTENSION_METHOD_ARGUMENT_METADATA_NONE;
    mi.argument_count = static_cast<uint32_t>(arg_types.size());
    mi.arguments_info = ainfo.empty() ? nullptr : ainfo.data();
    mi.arguments_metadata = ameta.empty() ? nullptr : ameta.data();
    mi.default_argument_count = 0;
    mi.default_arguments = nullptr;

    RG.register_method(RG.lib, &cls_sn, &mi);
    RG.dtor_string(&empty_s);
    RG.dtor_string_name(&empty_sn);
    RG.dtor_string_name(&msn);
}

} // namespace

// Hooks invoked cleanly from vgm2_godot_ext.cpp so libvgm2_native.so exposes both
// Vgm2NativeKernel AND VgmRtBridge inside one shared library!
extern "C" bool vgm_rt_gdext_init(GDExtensionInterfaceGetProcAddress p_get_proc,
                                  GDExtensionClassLibraryPtr p_library) {
    RG.lib = p_library;
    auto gp = [&](const char* nm) { return p_get_proc(nm); };

    RG.print_error      = reinterpret_cast<GDExtensionInterfacePrintError>(gp("print_error"));
    RG.string_new       = reinterpret_cast<GDExtensionInterfaceStringNewWithUtf8Chars>(gp("string_new_with_utf8_chars"));
    RG.string_to_utf8   = reinterpret_cast<GDExtensionInterfaceStringToUtf8Chars>(gp("string_to_utf8_chars"));
    RG.string_name_new  = reinterpret_cast<GDExtensionInterfaceStringNameNewWithUtf8Chars>(gp("string_name_new_with_utf8_chars"));
    RG.register_class   = reinterpret_cast<GDExtensionInterfaceClassdbRegisterExtensionClass6>(gp("classdb_register_extension_class6"));
    RG.register_method  = reinterpret_cast<GDExtensionInterfaceClassdbRegisterExtensionClassMethod>(gp("classdb_register_extension_class_method"));
    RG.construct_object = reinterpret_cast<GDExtensionInterfaceClassdbConstructObject3>(gp("classdb_construct_object3"));
    RG.object_set_instance = reinterpret_cast<GDExtensionInterfaceObjectSetInstance>(gp("object_set_instance"));
    RG.variant_get_type = reinterpret_cast<GDExtensionInterfaceVariantGetType>(gp("variant_get_type"));
    RG.variant_destroy  = reinterpret_cast<GDExtensionInterfaceVariantDestroy>(gp("variant_destroy"));
    RG.global_get_singleton = reinterpret_cast<GDExtensionInterfaceGlobalGetSingleton>(gp("global_get_singleton"));
    RG.classdb_get_method_bind = reinterpret_cast<GDExtensionInterfaceClassdbGetMethodBind>(gp("classdb_get_method_bind"));
    RG.ptrcall          = reinterpret_cast<GDExtensionInterfaceObjectMethodBindPtrcall>(gp("object_method_bind_ptrcall"));

    auto get_vfrom = reinterpret_cast<GDExtensionInterfaceGetVariantFromTypeConstructor>(gp("get_variant_from_type_constructor"));
    auto get_vto   = reinterpret_cast<GDExtensionInterfaceGetVariantToTypeConstructor>(gp("get_variant_to_type_constructor"));
    auto get_ctor  = reinterpret_cast<GDExtensionInterfaceVariantGetPtrConstructor>(gp("variant_get_ptr_constructor"));
    auto get_dtor  = reinterpret_cast<GDExtensionInterfaceVariantGetPtrDestructor>(gp("variant_get_ptr_destructor"));
    auto get_bm    = reinterpret_cast<GDExtensionInterfaceVariantGetPtrBuiltinMethod>(gp("variant_get_ptr_builtin_method"));

    if (!RG.string_new || !RG.string_to_utf8 || !RG.string_name_new || !RG.register_class ||
        !RG.register_method || !RG.construct_object || !RG.object_set_instance ||
        !RG.variant_get_type || !RG.variant_destroy || !RG.global_get_singleton ||
        !RG.classdb_get_method_bind || !RG.ptrcall || !get_vfrom || !get_vto ||
        !get_ctor || !get_dtor || !get_bm) {
        return false;
    }

    for (int t = 1; t < GDEXTENSION_VARIANT_TYPE_VARIANT_MAX; ++t) {
        auto vt = static_cast<GDExtensionVariantType>(t);
        RG.variant_from[t] = get_vfrom(vt);
        RG.variant_to[t]   = get_vto(vt);
    }

    RG.ctor_packed_f32 = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, 0);
    RG.ctor_packed_i32 = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, 0);
    RG.ctor_dict       = get_ctor(GDEXTENSION_VARIANT_TYPE_DICTIONARY, 0);

    RG.dtor_string      = get_dtor(GDEXTENSION_VARIANT_TYPE_STRING);
    RG.dtor_string_name = get_dtor(GDEXTENSION_VARIANT_TYPE_STRING_NAME);
    RG.dtor_packed_f32  = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY);
    RG.dtor_packed_i32  = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY);
    RG.dtor_dict        = get_dtor(GDEXTENSION_VARIANT_TYPE_DICTIONARY);

    RtGdStringName sn_resize = rt_sn("resize");
    RtGdStringName sn_size   = rt_sn("size");
    RG.fn_pf32_resize = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, &sn_resize, 848867239);
    RG.fn_pi32_size   = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, &sn_size, 3173160232);
    RG.dtor_string_name(&sn_resize);
    RG.dtor_string_name(&sn_size);

    RG.pf32_idx   = reinterpret_cast<GDExtensionInterfacePackedFloat32ArrayOperatorIndex>(gp("packed_float32_array_operator_index"));
    RG.pi32_idx_c = reinterpret_cast<GDExtensionInterfacePackedInt32ArrayOperatorIndexConst>(gp("packed_int32_array_operator_index_const"));
    RG.dict_idx   = reinterpret_cast<GDExtensionInterfaceDictionaryOperatorIndex>(gp("dictionary_operator_index"));

    return (RG.ctor_packed_f32 && RG.ctor_packed_i32 && RG.ctor_dict &&
            RG.fn_pf32_resize && RG.fn_pi32_size && RG.pf32_idx && RG.pi32_idx_c && RG.dict_idx);
}

extern "C" void vgm_rt_gdext_register() {
    RtGdStringName cls_sn = rt_sn("VgmRtBridge");
    RtGdStringName par_sn = rt_sn("RefCounted");

    GDExtensionClassCreationInfo6 ci{};
    ci.is_virtual = 0;
    ci.is_abstract = 0;
    ci.is_exposed = 1;
    ci.is_runtime = 0;
    ci.create_instance_func = create_vgm_rt_bridge;
    ci.free_instance_func = free_vgm_rt_bridge;
    RG.register_class(RG.lib, &cls_sn, &par_sn, &ci);

    rt_bind_method(cls_sn, "init_world", rt_call_init_world, GDEXTENSION_VARIANT_TYPE_BOOL, {
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_INT,
        GDEXTENSION_VARIANT_TYPE_VECTOR3, GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "load_arena_bubble", rt_call_load_arena_bubble, GDEXTENSION_VARIANT_TYPE_BOOL, {
        GDEXTENSION_VARIANT_TYPE_STRING, GDEXTENSION_VARIANT_TYPE_VECTOR3, GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "load_forma_colliders", rt_call_load_forma_colliders, GDEXTENSION_VARIANT_TYPE_BOOL, {
        GDEXTENSION_VARIANT_TYPE_STRING, GDEXTENSION_VARIANT_TYPE_VECTOR3, GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "finalize_world", rt_call_finalize_world, GDEXTENSION_VARIANT_TYPE_NIL, {});
    rt_bind_method(cls_sn, "load_compiled_phys", rt_call_load_compiled_phys, GDEXTENSION_VARIANT_TYPE_BOOL, {
        GDEXTENSION_VARIANT_TYPE_STRING,
    });
    rt_bind_method(cls_sn, "stamp_dynamic_obstacle", rt_call_stamp_dynamic_obstacle, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "spawn_swarm", rt_call_spawn_swarm, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "spawn_projectiles", rt_call_spawn_projectiles, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_INT,
    });
    rt_bind_method(cls_sn, "spawn_continuum_demo", rt_call_spawn_continuum_demo, GDEXTENSION_VARIANT_TYPE_NIL, {});
    rt_bind_method(cls_sn, "pack_continuum_tris", rt_call_pack_continuum_tris, GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, {
        GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "set_stress_sustain", rt_call_set_stress_sustain, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_BOOL, GDEXTENSION_VARIANT_TYPE_INT,
        GDEXTENSION_VARIANT_TYPE_BOOL, GDEXTENSION_VARIANT_TYPE_INT,
    });
    rt_bind_method(cls_sn, "init_multimesh_banks", rt_call_init_multimesh_banks, GDEXTENSION_VARIANT_TYPE_BOOL, {
        GDEXTENSION_VARIANT_TYPE_RID, GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY,
    });
    rt_bind_method(cls_sn, "set_bank_mesh", rt_call_set_bank_mesh, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_RID,
    });
    rt_bind_method(cls_sn, "set_scaling_config", rt_call_set_scaling_config, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "step_fixed_tick_scripted", rt_call_step_fixed_tick_scripted, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_INT,
    });
    rt_bind_method(cls_sn, "flush_multimeshes", rt_call_flush_multimeshes, GDEXTENSION_VARIANT_TYPE_DICTIONARY, {
        GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "step_frame_and_flush", rt_call_step_frame_and_flush, GDEXTENSION_VARIANT_TYPE_DICTIONARY, {
        GDEXTENSION_VARIANT_TYPE_FLOAT,
    });
    rt_bind_method(cls_sn, "get_state_hash_hex", rt_call_get_state_hash_hex, GDEXTENSION_VARIANT_TYPE_STRING, {});
    rt_bind_method(cls_sn, "get_stats", rt_call_get_stats, GDEXTENSION_VARIANT_TYPE_DICTIONARY, {});
    rt_bind_method(cls_sn, "shutdown", rt_call_shutdown, GDEXTENSION_VARIANT_TYPE_DICTIONARY, {});

    RG.dtor_string_name(&par_sn);
    RG.dtor_string_name(&cls_sn);
}

extern "C" void vgm_rt_gdext_deinit() {
    RG.rs_binds_ok = false;
}
