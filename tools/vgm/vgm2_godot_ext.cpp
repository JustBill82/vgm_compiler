// tools/vgm/vgm2_godot_ext.cpp — Subject-Agnostic Zero-Dependency C++20 Godot 4.7 GDExtension
// Provides:
//   - Bounds-checked mmap VGM2 loading (graceful rejection on truncated/corrupt archives)
//   - Safe Variant numeric coercion (INT->FLOAT) + null-checked Godot 4.7 builtin method hashes
//   - Crack-free Residency-Aware Top-Down CSR DAG Cut + 6-Plane Frustum Culling (`step_cut`)
//     * Refines into childGroupId ONLY when all non-masked children are resident
//     * Keeps resident parent drawn (0 holes, 0 cracks) & returns priority-ordered `stream_queue`
//     * C++ per-cluster `last_vis_gen` delta tracking (`added`, `removed`) + camera-idle early-out
//   - Indexed `decode_cluster` deduplicating corners on exact 14-byte packed vertex key
//     and emitting ready `Mesh::ARRAY_MAX` arrays (VERTEX, NORMAL, COLOR, TEX_UV, CUSTOM0, INDEX)
//   - Bounded C++-synchronized LRU eviction (`evict_lru(max_cached_rids)`) preserving active/root clusters
//
// Build (portable, no -march=native):
//   g++ -O3 -std=c++20 -shared -fPIC -fvisibility=hidden -Wall tools/vgm/vgm2_godot_ext.cpp -o tools/vgm/libvgm2_native.so

#include "gdextension_interface.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

// Godot 4.7 Linux x86_64 opaque builtin storage structs
struct alignas(8) GdString     { uint8_t data[8]; };
struct alignas(8) GdStringName { uint8_t data[8]; };
struct alignas(8) GdArray      { uint8_t data[8]; };
struct alignas(8) GdDictionary { uint8_t data[8]; };
struct alignas(8) GdPacked     { uint8_t data[16]; };
struct alignas(8) GdVariant    { uint8_t data[24]; };
struct GdVec2 { float x, y; };
struct GdVec3 { float x, y, z; };
struct GdColor { float r, g, b, a; };

// Godot 4.7 Mesh::ArrayType indices
constexpr int64_t GD_ARRAY_VERTEX  = 0;
constexpr int64_t GD_ARRAY_NORMAL  = 1;
constexpr int64_t GD_ARRAY_COLOR   = 3;
constexpr int64_t GD_ARRAY_TEX_UV  = 4;
constexpr int64_t GD_ARRAY_CUSTOM0 = 6;
constexpr int64_t GD_ARRAY_INDEX   = 12;
constexpr int64_t GD_ARRAY_MAX     = 13;

struct GdApi {
    GDExtensionClassLibraryPtr lib = nullptr;
    GDExtensionInterfaceStringNewWithUtf8Chars string_new = nullptr;
    GDExtensionInterfaceStringToUtf8Chars string_to_utf8 = nullptr;
    GDExtensionInterfaceStringNameNewWithUtf8Chars string_name_new = nullptr;
    GDExtensionInterfaceClassdbRegisterExtensionClass6 register_class = nullptr;
    GDExtensionInterfaceClassdbRegisterExtensionClassMethod register_method = nullptr;
    GDExtensionInterfaceClassdbConstructObject3 construct_object = nullptr;
    GDExtensionInterfaceObjectSetInstance object_set_instance = nullptr;
    GDExtensionInterfaceVariantGetType variant_get_type = nullptr;
    GDExtensionInterfaceVariantDestroy variant_destroy = nullptr;
    GDExtensionInterfacePrintError print_error = nullptr;
    GDExtensionVariantFromTypeConstructorFunc variant_from[GDEXTENSION_VARIANT_TYPE_VARIANT_MAX] = {};
    GDExtensionTypeFromVariantConstructorFunc variant_to[GDEXTENSION_VARIANT_TYPE_VARIANT_MAX] = {};

    GDExtensionPtrConstructor ctor_packed_i32 = nullptr;
    GDExtensionPtrConstructor ctor_packed_f32 = nullptr;
    GDExtensionPtrConstructor ctor_packed_v3 = nullptr;
    GDExtensionPtrConstructor ctor_packed_v2 = nullptr;
    GDExtensionPtrConstructor ctor_packed_col = nullptr;
    GDExtensionPtrConstructor ctor_array = nullptr;
    GDExtensionPtrConstructor ctor_dict = nullptr;

    GDExtensionPtrDestructor dtor_string = nullptr;
    GDExtensionPtrDestructor dtor_string_name = nullptr;
    GDExtensionPtrDestructor dtor_packed_i32 = nullptr;
    GDExtensionPtrDestructor dtor_packed_f32 = nullptr;
    GDExtensionPtrDestructor dtor_packed_v3 = nullptr;
    GDExtensionPtrDestructor dtor_packed_v2 = nullptr;
    GDExtensionPtrDestructor dtor_packed_col = nullptr;
    GDExtensionPtrDestructor dtor_array = nullptr;
    GDExtensionPtrDestructor dtor_dict = nullptr;

    GDExtensionPtrBuiltInMethod fn_pi32_resize = nullptr;
    GDExtensionPtrBuiltInMethod fn_pf32_size = nullptr;
    GDExtensionPtrBuiltInMethod fn_pf32_resize = nullptr;
    GDExtensionPtrBuiltInMethod fn_pv3_resize = nullptr;
    GDExtensionPtrBuiltInMethod fn_pv2_resize = nullptr;
    GDExtensionPtrBuiltInMethod fn_pcol_resize = nullptr;
    GDExtensionPtrBuiltInMethod fn_arr_push_back = nullptr;
    GDExtensionPtrBuiltInMethod fn_arr_resize = nullptr;

    GDExtensionInterfacePackedInt32ArrayOperatorIndex pi32_idx = nullptr;
    GDExtensionInterfacePackedFloat32ArrayOperatorIndex pf32_idx = nullptr;
    GDExtensionInterfacePackedFloat32ArrayOperatorIndexConst pf32_idx_c = nullptr;
    GDExtensionInterfacePackedVector3ArrayOperatorIndex pv3_idx = nullptr;
    GDExtensionInterfacePackedVector2ArrayOperatorIndex pv2_idx = nullptr;
    GDExtensionInterfacePackedColorArrayOperatorIndex pcol_idx = nullptr;
    GDExtensionInterfaceArrayOperatorIndex arr_idx = nullptr;
    GDExtensionInterfaceDictionaryOperatorIndex dict_idx = nullptr;
};

static GdApi G;

static void report_err(const char* msg, const char* fn_name, int line) {
    if (G.print_error) {
        G.print_error(msg, fn_name, "vgm2_godot_ext.cpp", line, 0);
    }
}

static GdStringName make_sn(const char* s) {
    GdStringName sn{};
    G.string_name_new(&sn, s);
    return sn;
}

static std::string gd_string_to_std(const GdString* s) {
    GDExtensionInt len = G.string_to_utf8(s, nullptr, 0);
    if (len <= 0) return {};
    std::string out(static_cast<size_t>(len), '\0');
    G.string_to_utf8(s, out.data(), len);
    return out;
}

// Safe Variant numeric coercion helpers (prevent raw-memory UB when GDScript passes INT for FLOAT!)
static bool variant_to_double(GDExtensionConstVariantPtr v, double& out) {
    if (!v) return false;
    GDExtensionVariantType t = G.variant_get_type(v);
    if (t == GDEXTENSION_VARIANT_TYPE_FLOAT) {
        G.variant_to[GDEXTENSION_VARIANT_TYPE_FLOAT](&out, const_cast<GDExtensionVariantPtr>(v));
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_INT) {
        int64_t iv = 0;
        G.variant_to[GDEXTENSION_VARIANT_TYPE_INT](&iv, const_cast<GDExtensionVariantPtr>(v));
        out = static_cast<double>(iv);
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_BOOL) {
        uint8_t bv = 0;
        G.variant_to[GDEXTENSION_VARIANT_TYPE_BOOL](&bv, const_cast<GDExtensionVariantPtr>(v));
        out = bv ? 1.0 : 0.0;
        return true;
    }
    return false;
}

static bool variant_to_int(GDExtensionConstVariantPtr v, int64_t& out) {
    if (!v) return false;
    GDExtensionVariantType t = G.variant_get_type(v);
    if (t == GDEXTENSION_VARIANT_TYPE_INT) {
        G.variant_to[GDEXTENSION_VARIANT_TYPE_INT](&out, const_cast<GDExtensionVariantPtr>(v));
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_BOOL) {
        uint8_t bv = 0;
        G.variant_to[GDEXTENSION_VARIANT_TYPE_BOOL](&bv, const_cast<GDExtensionVariantPtr>(v));
        out = bv ? 1 : 0;
        return true;
    }
    return false;
}

static bool variant_to_bool(GDExtensionConstVariantPtr v, bool& out) {
    if (!v) return false;
    GDExtensionVariantType t = G.variant_get_type(v);
    if (t == GDEXTENSION_VARIANT_TYPE_BOOL) {
        uint8_t bv = 0;
        G.variant_to[GDEXTENSION_VARIANT_TYPE_BOOL](&bv, const_cast<GDExtensionVariantPtr>(v));
        out = (bv != 0);
        return true;
    }
    if (t == GDEXTENSION_VARIANT_TYPE_INT) {
        int64_t iv = 0;
        G.variant_to[GDEXTENSION_VARIANT_TYPE_INT](&iv, const_cast<GDExtensionVariantPtr>(v));
        out = (iv != 0);
        return true;
    }
    return false;
}

static bool variant_to_vec3(GDExtensionConstVariantPtr v, GdVec3& out) {
    if (!v || G.variant_get_type(v) != GDEXTENSION_VARIANT_TYPE_VECTOR3) return false;
    G.variant_to[GDEXTENSION_VARIANT_TYPE_VECTOR3](&out, const_cast<GDExtensionVariantPtr>(v));
    return true;
}

static bool variant_to_string(GDExtensionConstVariantPtr v, std::string& out) {
    if (!v || G.variant_get_type(v) != GDEXTENSION_VARIANT_TYPE_STRING) return false;
    GdString s{};
    G.variant_to[GDEXTENSION_VARIANT_TYPE_STRING](&s, const_cast<GDExtensionVariantPtr>(v));
    out = gd_string_to_std(&s);
    G.dtor_string(&s);
    return true;
}

static void dict_set_variant(GdDictionary* dict, const char* key, GDExtensionVariantType val_type, void* val_ptr) {
    GdString ks{};
    G.string_new(&ks, key);
    GdVariant kv{};
    G.variant_from[GDEXTENSION_VARIANT_TYPE_STRING](&kv, &ks);
    GDExtensionVariantPtr slot = G.dict_idx(dict, &kv);
    if (slot) {
        G.variant_destroy(slot);
        G.variant_from[val_type](slot, val_ptr);
    }
    G.variant_destroy(&kv);
    G.dtor_string(&ks);
}

static GdPacked make_packed_i32(const std::vector<int32_t>& vec) {
    GdPacked p{};
    G.ctor_packed_i32(&p, nullptr);
    int64_t n = static_cast<int64_t>(vec.size());
    if (n > 0) {
        const void* rargs[1] = {&n};
        int64_t rres = 0;
        G.fn_pi32_resize(&p, rargs, &rres, 1);
        int32_t* dst = G.pi32_idx(&p, 0);
        std::memcpy(dst, vec.data(), static_cast<size_t>(n) * sizeof(int32_t));
    }
    return p;
}

// ============================================================================
// Native VGM2 Archive + Residency-Aware Crack-Free CSR DAG Engine
// ============================================================================
struct NativeArchive {
    int fd = -1;
    const uint8_t* mmap_ptr = nullptr;
    size_t mmap_len = 0;

    double ox = 0.0, oy = 0.0, oz = 0.0, step_m = 0.0;
    float max_dist = 1e9f;
    float bmin[3] = {0, 0, 0};
    float bmax[3] = {0, 0, 0};
    uint32_t n_cl = 0;
    uint64_t total_lod0_tris = 0;

    // Cache-friendly SoA cluster headers
    std::vector<uint32_t> cid;
    std::vector<uint32_t> tris;
    std::vector<int32_t> ch_dense_gid;
    std::vector<uint64_t> payload_off;
    std::vector<uint32_t> payload_bytes;
    std::vector<float> own_err;
    std::vector<uint8_t> footprint_mask;
    std::vector<uint8_t> mixed_mask;
    std::vector<uint8_t> is_root;
    // Sphere centers pre-transformed to Godot Y-up (frustum) + Z-up (distance)
    std::vector<float> csx, csy, csz, csr;
    std::vector<float> osx, osy, osz, osr;
    std::vector<float> ogy_x, ogy_y, ogy_z, o_prune_r;

    // Residency + Delta + LRU tracking (lockstep with Godot RenderingServer cache!)
    std::vector<uint8_t> resident;
    std::vector<uint32_t> last_vis_gen;
    std::vector<uint32_t> last_req_gen;
    std::vector<uint32_t> last_use_tick;
    std::vector<uint32_t> prev_active;

    // Flat CSR child-group adjacency
    std::vector<uint32_t> root_indices;
    std::vector<uint32_t> group_off;
    std::vector<uint32_t> group_members;
    std::vector<uint32_t> visited_gen;
    std::vector<uint32_t> ideal_visited_gen;
    uint32_t cur_gen = 0;

    void close_mmap() {
        if (mmap_ptr && mmap_ptr != MAP_FAILED) {
            munmap(const_cast<uint8_t*>(mmap_ptr), mmap_len);
        }
        mmap_ptr = nullptr;
        mmap_len = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
    ~NativeArchive() { close_mmap(); }
    NativeArchive() = default;
    NativeArchive(const NativeArchive&) = delete;
    NativeArchive& operator=(const NativeArchive&) = delete;
    NativeArchive(NativeArchive&& o) noexcept { *this = std::move(o); }
    NativeArchive& operator=(NativeArchive&& o) noexcept {
        if (this != &o) {
            close_mmap();
            fd = o.fd; o.fd = -1;
            mmap_ptr = o.mmap_ptr; o.mmap_ptr = nullptr;
            mmap_len = o.mmap_len; o.mmap_len = 0;
            ox = o.ox; oy = o.oy; oz = o.oz; step_m = o.step_m;
            max_dist = o.max_dist;
            std::memcpy(bmin, o.bmin, sizeof(bmin));
            std::memcpy(bmax, o.bmax, sizeof(bmax));
            n_cl = o.n_cl; total_lod0_tris = o.total_lod0_tris;
            cid = std::move(o.cid); tris = std::move(o.tris);
            ch_dense_gid = std::move(o.ch_dense_gid);
            payload_off = std::move(o.payload_off); payload_bytes = std::move(o.payload_bytes);
            own_err = std::move(o.own_err);
            footprint_mask = std::move(o.footprint_mask);
            mixed_mask = std::move(o.mixed_mask);
            is_root = std::move(o.is_root);
            csx = std::move(o.csx); csy = std::move(o.csy); csz = std::move(o.csz); csr = std::move(o.csr);
            osx = std::move(o.osx); osy = std::move(o.osy); osz = std::move(o.osz); osr = std::move(o.osr);
            ogy_x = std::move(o.ogy_x); ogy_y = std::move(o.ogy_y); ogy_z = std::move(o.ogy_z); o_prune_r = std::move(o.o_prune_r);
            resident = std::move(o.resident);
            last_vis_gen = std::move(o.last_vis_gen);
            last_req_gen = std::move(o.last_req_gen);
            last_use_tick = std::move(o.last_use_tick);
            prev_active = std::move(o.prev_active);
            root_indices = std::move(o.root_indices);
            group_off = std::move(o.group_off); group_members = std::move(o.group_members);
            visited_gen = std::move(o.visited_gen);
            ideal_visited_gen = std::move(o.ideal_visited_gen);
            cur_gen = o.cur_gen;
        }
        return *this;
    }
};

struct StreamReq {
    float priority;
    int32_t ai;
    int32_t ci;
};

struct Vgm2KernelInstance {
    std::vector<NativeArchive> archives;
    std::vector<uint32_t> stack_buf;
    std::vector<uint32_t> ideal_stack;
    std::vector<int32_t> out_pairs;
    std::vector<int32_t> out_added;
    std::vector<int32_t> out_removed;
    std::vector<int32_t> out_stream_q;
    std::vector<StreamReq> stream_reqs;

    double last_cut_us = 0.0;
    uint32_t last_visited = 0;
    uint32_t last_active_tris = 0;
    uint32_t last_drawn_tris = 0;
    uint32_t last_desired_tris = 0;
    uint32_t last_active_cls = 0;
    uint32_t last_missing_holes = 0;
    bool last_idle_hit = false;

    uint64_t total_lod0_tris = 0;
    uint64_t total_clusters = 0;
    uint32_t total_resident = 0;
    uint32_t vis_gen = 0;
    uint32_t frame_tick = 0;

    // Camera-idle cache
    bool has_last_cam = false;
    bool residency_dirty = true;
    float last_cx = 0, last_cy = 0, last_cz = 0, last_ps = 0, last_tau = 0;
    uint8_t last_excl_mask = 0;
    float last_planes[24] = {};

    int32_t load_archive(const std::string& path, float max_dist, GdVec3 bmin, GdVec3 bmax) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            report_err("Vgm2NativeKernel::load_archive failed to open file", "load_archive", __LINE__);
            return -1;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 48) {
            ::close(fd);
            report_err("Vgm2NativeKernel::load_archive file smaller than 48-byte VGM2 header", "load_archive", __LINE__);
            return -1;
        }
        const size_t flen = static_cast<size_t>(st.st_size);
        void* ptr = mmap(nullptr, flen, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            ::close(fd);
            report_err("Vgm2NativeKernel::load_archive mmap failed", "load_archive", __LINE__);
            return -1;
        }

        const uint8_t* base = static_cast<const uint8_t*>(ptr);
        if (std::memcmp(base, "VGM2", 4) != 0) {
            munmap(ptr, flen);
            ::close(fd);
            report_err("Vgm2NativeKernel::load_archive invalid VGM2 magic", "load_archive", __LINE__);
            return -1;
        }

        NativeArchive arc;
        arc.fd = fd;
        arc.mmap_ptr = base;
        arc.mmap_len = flen;
        arc.max_dist = max_dist;
        arc.bmin[0] = bmin.x; arc.bmin[1] = bmin.y; arc.bmin[2] = bmin.z;
        arc.bmax[0] = bmax.x; arc.bmax[1] = bmax.y; arc.bmax[2] = bmax.z;

        uint32_t n_cl = 0;
        std::memcpy(&n_cl, base + 4, 4);
        std::memcpy(&arc.ox, base + 16, 8);
        std::memcpy(&arc.oy, base + 24, 8);
        std::memcpy(&arc.oz, base + 32, 8);
        std::memcpy(&arc.step_m, base + 40, 8);

        // Strict bounds check BEFORE allocating SoA arrays (prevents corrupt header OOM / crash)
        if (!std::isfinite(arc.step_m) || arc.step_m <= 0.0 ||
            static_cast<uint64_t>(n_cl) > static_cast<uint64_t>(flen - 48) / 83ull) {
            report_err("Vgm2NativeKernel::load_archive corrupt header or n_cl exceeds file bounds", "load_archive", __LINE__);
            return -1; // ~NativeArchive closes mmap & fd cleanly
        }
        arc.n_cl = n_cl;

        arc.cid.resize(n_cl);
        arc.tris.resize(n_cl);
        arc.ch_dense_gid.resize(n_cl, -1);
        arc.payload_off.resize(n_cl);
        arc.payload_bytes.resize(n_cl);
        arc.own_err.resize(n_cl);
        arc.footprint_mask.resize(n_cl, 0);
        arc.mixed_mask.resize(n_cl, 0);
        arc.is_root.resize(n_cl, 0);
        arc.csx.resize(n_cl); arc.csy.resize(n_cl); arc.csz.resize(n_cl); arc.csr.resize(n_cl);
        arc.osx.resize(n_cl); arc.osy.resize(n_cl); arc.osz.resize(n_cl); arc.osr.resize(n_cl);
        arc.ogy_x.resize(n_cl); arc.ogy_y.resize(n_cl); arc.ogy_z.resize(n_cl); arc.o_prune_r.resize(n_cl);
        arc.resident.assign(n_cl, 0);
        arc.last_vis_gen.assign(n_cl, 0);
        arc.last_req_gen.assign(n_cl, 0);
        arc.last_use_tick.assign(n_cl, 0);

        std::vector<uint32_t> raw_gid(n_cl);
        std::vector<uint32_t> raw_ch_gid(n_cl);
        std::unordered_map<uint32_t, uint32_t> gid_to_dense;
        gid_to_dense.reserve(n_cl / 2 + 16);

        size_t pos = 48;
        for (uint32_t i = 0; i < n_cl; ++i) {
            if (pos + 83 > flen) {
                report_err("Vgm2NativeKernel::load_archive truncated cluster header", "load_archive", __LINE__);
                return -1;
            }
            const uint8_t* h = base + pos;
            uint32_t c_id, lv, g_id, cg_id, nt_cl;
            float oe, pe, c_s[4], o_s[4];
            std::memcpy(&c_id, h + 0, 4);
            std::memcpy(&lv, h + 4, 4);
            std::memcpy(&g_id, h + 8, 4);
            std::memcpy(&cg_id, h + 12, 4);
            std::memcpy(&nt_cl, h + 20, 4);
            std::memcpy(&oe, h + 24, 4);
            std::memcpy(&pe, h + 28, 4);
            std::memcpy(c_s, h + 32, 16);
            std::memcpy(o_s, h + 48, 16);
            uint8_t fm = h[80];
            uint8_t mm = h[81];

            uint64_t p_off = static_cast<uint64_t>(pos) + 83ull;
            uint64_t p_bytes = static_cast<uint64_t>(nt_cl) * 42ull;
            if (p_bytes > flen || p_off > flen - p_bytes) {
                report_err("Vgm2NativeKernel::load_archive truncated cluster payload", "load_archive", __LINE__);
                return -1;
            }

            arc.cid[i] = c_id;
            arc.tris[i] = nt_cl;
            arc.own_err[i] = oe;
            arc.footprint_mask[i] = fm;
            arc.mixed_mask[i] = mm;
            // Pre-convert cull sphere to Godot Y-up (x, z, -y)
            arc.csx[i] = c_s[0]; arc.csy[i] = c_s[2]; arc.csz[i] = -c_s[1]; arc.csr[i] = c_s[3];
            arc.osx[i] = o_s[0]; arc.osy[i] = o_s[1]; arc.osz[i] = o_s[2]; arc.osr[i] = o_s[3];
            arc.ogy_x[i] = o_s[0]; arc.ogy_y[i] = o_s[2]; arc.ogy_z[i] = -o_s[1];
            arc.o_prune_r[i] = std::max(o_s[3], c_s[3]) * 1.05f;

            raw_gid[i] = g_id;
            raw_ch_gid[i] = cg_id;
            if (gid_to_dense.find(g_id) == gid_to_dense.end()) {
                uint32_t d = static_cast<uint32_t>(gid_to_dense.size());
                gid_to_dense[g_id] = d;
            }
            if (pe >= 1e20f) {
                arc.root_indices.push_back(i);
                arc.is_root[i] = 1;
            }
            if (lv == 0) arc.total_lod0_tris += nt_cl;

            arc.payload_off[i] = p_off;
            arc.payload_bytes[i] = static_cast<uint32_t>(p_bytes);
            pos = static_cast<size_t>(p_off + p_bytes);
        }

        // Build flat CSR child-group table
        uint32_t n_groups = static_cast<uint32_t>(gid_to_dense.size());
        std::vector<uint32_t> counts(n_groups, 0);
        for (uint32_t i = 0; i < n_cl; ++i) counts[gid_to_dense[raw_gid[i]]]++;
        arc.group_off.assign(n_groups + 1, 0);
        for (uint32_t g = 0; g < n_groups; ++g) arc.group_off[g + 1] = arc.group_off[g] + counts[g];
        arc.group_members.resize(n_cl);
        std::vector<uint32_t> cur = arc.group_off;
        for (uint32_t i = 0; i < n_cl; ++i) {
            uint32_t d = gid_to_dense[raw_gid[i]];
            arc.group_members[cur[d]++] = i;
        }
        for (uint32_t i = 0; i < n_cl; ++i) {
            if (raw_ch_gid[i] != 0xFFFFFFFFu) {
                auto it = gid_to_dense.find(raw_ch_gid[i]);
                if (it != gid_to_dense.end()) arc.ch_dense_gid[i] = static_cast<int32_t>(it->second);
            }
        }
        arc.visited_gen.assign(n_groups, 0);
        arc.ideal_visited_gen.assign(n_groups, 0);

        total_lod0_tris += arc.total_lod0_tris;
        total_clusters += n_cl;
        residency_dirty = true;
        int32_t idx = static_cast<int32_t>(archives.size());
        archives.push_back(std::move(arc));
        return idx;
    }

    void mark_resident(int32_t ai, int32_t ci, bool flag) {
        if (ai < 0 || static_cast<size_t>(ai) >= archives.size()) return;
        NativeArchive& arc = archives[static_cast<size_t>(ai)];
        if (ci < 0 || static_cast<uint32_t>(ci) >= arc.n_cl) return;
        uint8_t prev = arc.resident[ci];
        uint8_t nv = flag ? 1u : 0u;
        if (prev != nv) {
            arc.resident[ci] = nv;
            if (nv) {
                total_resident++;
                arc.last_use_tick[ci] = frame_tick;
            } else if (total_resident > 0) {
                total_resident--;
            }
            residency_dirty = true;
        } else if (nv) {
            arc.last_use_tick[ci] = frame_tick;
        }
    }

    std::vector<int32_t> evict_lru(uint32_t max_cached_rids) {
        std::vector<int32_t> evicted;
        if (total_resident <= max_cached_rids) return evicted;
        uint32_t need = total_resident - max_cached_rids;

        struct Cand { uint32_t tick; int32_t ai; uint32_t ci; };
        std::vector<Cand> cands;
        cands.reserve(total_resident);
        for (size_t ai = 0; ai < archives.size(); ++ai) {
            const NativeArchive& arc = archives[ai];
            for (uint32_t ci = 0; ci < arc.n_cl; ++ci) {
                if (!arc.resident[ci]) continue;
                // NEVER evict clusters currently in the active cut, freshly streamed this frame, or root fallback clusters!
                if (arc.is_root[ci] || arc.last_vis_gen[ci] == vis_gen || arc.last_use_tick[ci] >= frame_tick) continue;
                cands.push_back({arc.last_use_tick[ci], static_cast<int32_t>(ai), ci});
            }
        }
        if (cands.empty()) return evicted;
        size_t n_ev = std::min<size_t>(need, cands.size());
        std::nth_element(cands.begin(), cands.begin() + n_ev, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.tick < b.tick; });
        evicted.reserve(n_ev * 2);
        for (size_t i = 0; i < n_ev; ++i) {
            int32_t ai = cands[i].ai;
            uint32_t ci = cands[i].ci;
            archives[static_cast<size_t>(ai)].resident[ci] = 0;
            if (total_resident > 0) total_resident--;
            evicted.push_back(ai);
            evicted.push_back(static_cast<int32_t>(ci));
        }
        if (!evicted.empty()) residency_dirty = true;
        return evicted;
    }

    // Crack-free Residency-Aware Cut + C++ Delta (`added`/`removed`) + Camera-Idle Early-Out!
    void step_cut(float cx, float cy, float cz, float proj_scale, float tau_px,
                  const float* planes24, uint8_t exclude_mask, bool force_refresh) {
        auto t0 = std::chrono::steady_clock::now();
        frame_tick++;
        out_added.clear();
        out_removed.clear();
        out_stream_q.clear();

        // Camera-idle early-out: if pose/frustum/tau/mask unchanged, no residency changes, and queue empty -> ~0.5 us!
        bool same_cam = has_last_cam && !residency_dirty && !force_refresh && stream_reqs.empty() &&
                        std::fabs(cx - last_cx) < 1e-4f && std::fabs(cy - last_cy) < 1e-4f &&
                        std::fabs(cz - last_cz) < 1e-4f && std::fabs(proj_scale - last_ps) < 1e-3f &&
                        std::fabs(tau_px - last_tau) < 1e-4f && exclude_mask == last_excl_mask;
        if (same_cam) {
            for (int k = 0; k < 24; ++k) {
                if (std::fabs(planes24[k] - last_planes[k]) > 1e-4f) { same_cam = false; break; }
            }
        }
        if (same_cam) {
            auto t1 = std::chrono::steady_clock::now();
            last_cut_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            last_idle_hit = true;
            return;
        }
        last_idle_hit = false;
        has_last_cam = true;
        residency_dirty = false;
        last_cx = cx; last_cy = cy; last_cz = cz;
        last_ps = proj_scale; last_tau = tau_px; last_excl_mask = exclude_mask;
        std::memcpy(last_planes, planes24, sizeof(last_planes));

        out_pairs.clear();
        stream_reqs.clear();

        vis_gen++;
        if (vis_gen == 0) {
            for (auto& arc : archives) std::fill(arc.last_vis_gen.begin(), arc.last_vis_gen.end(), 0);
            vis_gen = 1;
        }
        const uint32_t prev_vgen = vis_gen - 1;

        uint32_t visited = 0;
        uint32_t drawn_tris = 0;
        uint32_t desired_tris = 0;
        uint32_t active_cls = 0;
        uint32_t missing_holes = 0;

        float pnx[6], pny[6], pnz[6], pd[6];
        for (int p = 0; p < 6; ++p) {
            pnx[p] = planes24[p * 4 + 0];
            pny[p] = planes24[p * 4 + 1];
            pnz[p] = planes24[p * 4 + 2];
            pd[p]  = planes24[p * 4 + 3];
        }
        const float inv_tau_proj = proj_scale / std::max(tau_px, 1e-4f);

        for (size_t ai = 0; ai < archives.size(); ++ai) {
            NativeArchive& arc = archives[ai];
            std::vector<uint32_t> cur_active;

            float dx = std::max({arc.bmin[0] - cx, 0.0f, cx - arc.bmax[0]});
            float dy = std::max({arc.bmin[1] - cy, 0.0f, cy - arc.bmax[1]});
            float dz = std::max({arc.bmin[2] - cz, 0.0f, cz - arc.bmax[2]});
            bool in_range = (dx * dx + dy * dy + dz * dz <= arc.max_dist * arc.max_dist);

            if (in_range) {
                arc.cur_gen++;
                if (arc.cur_gen == 0) {
                    std::fill(arc.visited_gen.begin(), arc.visited_gen.end(), 0);
                    std::fill(arc.ideal_visited_gen.begin(), arc.ideal_visited_gen.end(), 0);
                    std::fill(arc.last_req_gen.begin(), arc.last_req_gen.end(), 0);
                    arc.cur_gen = 1;
                }
                const uint32_t gen = arc.cur_gen;

                const float* __restrict own_e = arc.own_err.data();
                const int32_t* __restrict ch_dg = arc.ch_dense_gid.data();
                const float* __restrict osx = arc.osx.data();
                const float* __restrict osy = arc.osy.data();
                const float* __restrict osz = arc.osz.data();
                const float* __restrict osr = arc.osr.data();
                const float* __restrict ogy_x = arc.ogy_x.data();
                const float* __restrict ogy_y = arc.ogy_y.data();
                const float* __restrict ogy_z = arc.ogy_z.data();
                const float* __restrict opr = arc.o_prune_r.data();
                const float* __restrict csx = arc.csx.data();
                const float* __restrict csy = arc.csy.data();
                const float* __restrict csz = arc.csz.data();
                const float* __restrict csr = arc.csr.data();
                const uint32_t* __restrict ctris = arc.tris.data();
                const uint8_t* __restrict fmask = arc.footprint_mask.data();
                const uint8_t* __restrict mmask = arc.mixed_mask.data();
                const uint8_t* __restrict res_arr = arc.resident.data();
                const uint32_t* __restrict goff = arc.group_off.data();
                const uint32_t* __restrict gmem = arc.group_members.data();
                uint32_t* __restrict vgen = arc.visited_gen.data();
                uint32_t* __restrict ivgen = arc.ideal_visited_gen.data();
                uint32_t* __restrict rgen = arc.last_req_gen.data();

                // 1) Residency-aware crack-free cut (NEVER hides a resident parent unless ALL non-masked children are resident!)
                stack_buf.clear();
                for (uint32_t r : arc.root_indices) stack_buf.push_back(r);

                while (!stack_buf.empty()) {
                    uint32_t i = stack_buf.back();
                    stack_buf.pop_back();
                    visited++;

                    if ((fmask[i] & exclude_mask) != 0) continue;

                    float ox_g = ogy_x[i], oy_g = ogy_y[i], oz_g = ogy_z[i], pr = opr[i];
                    bool outside = false;
                    for (int p = 0; p < 6; ++p) {
                        if (pnx[p] * ox_g + pny[p] * oy_g + pnz[p] * oz_g - pd[p] > pr) {
                            outside = true;
                            break;
                        }
                    }
                    if (outside) continue;

                    float oe = own_e[i];
                    int32_t cg = ch_dg[i];
                    bool force_split = (mmask[i] & exclude_mask) != 0;
                    bool wants_refine = false;
                    float screen_err = 0.0f;
                    if (cg >= 0 && (force_split || oe > 0.0f)) {
                        if (force_split) {
                            wants_refine = true;
                            screen_err = 1e6f;
                        } else {
                            float ddx = osx[i] - cx, ddy = osy[i] - cy, ddz = osz[i] - cz;
                            float dist = std::max(std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - osr[i], 0.5f);
                            screen_err = (oe * inv_tau_proj) / dist;
                            wants_refine = (screen_err > 1.0f);
                        }
                    }

                    if (wants_refine) {
                        uint32_t ucg = static_cast<uint32_t>(cg);
                        uint32_t b = goff[ucg], e = goff[ucg + 1];
                        bool all_res = true;
                        for (uint32_t k = b; k < e; ++k) {
                            uint32_t child = gmem[k];
                            if ((fmask[child] & exclude_mask) != 0) continue;
                            if (!res_arr[child]) {
                                all_res = false;
                                if (rgen[child] != gen) {
                                    rgen[child] = gen;
                                    stream_reqs.push_back({screen_err, static_cast<int32_t>(ai), static_cast<int32_t>(child)});
                                }
                            }
                        }
                        if (all_res) {
                            if (vgen[ucg] != gen) {
                                vgen[ucg] = gen;
                                for (uint32_t k = b; k < e; ++k) stack_buf.push_back(gmem[k]);
                            }
                            continue;
                        }
                        // Missing children queued -> keep resident parent i drawn (0 cracks, 0 holes!)
                    }

                    float cx_g = csx[i], cy_g = csy[i], cz_g = csz[i], cr = csr[i];
                    bool c_out = false;
                    for (int p = 0; p < 6; ++p) {
                        if (pnx[p] * cx_g + pny[p] * cy_g + pnz[p] * cz_g - pd[p] > cr) {
                            c_out = true;
                            break;
                        }
                    }
                    if (c_out) continue;

                    if (!res_arr[i]) {
                        // Only happens if a root itself was not pre-loaded before Frame 0
                        missing_holes++;
                        if (rgen[i] != gen) {
                            rgen[i] = gen;
                            stream_reqs.push_back({1e9f, static_cast<int32_t>(ai), static_cast<int32_t>(i)});
                        }
                        continue;
                    }

                    arc.last_use_tick[i] = frame_tick;
                    if (arc.last_vis_gen[i] != prev_vgen) {
                        out_added.push_back(static_cast<int32_t>(ai));
                        out_added.push_back(static_cast<int32_t>(i));
                    }
                    arc.last_vis_gen[i] = vis_gen;
                    cur_active.push_back(i);
                    out_pairs.push_back(static_cast<int32_t>(ai));
                    out_pairs.push_back(static_cast<int32_t>(i));
                    active_cls++;
                    drawn_tris += ctris[i];
                }

                // 2) Ideal desired cut triangle count (for honest benchmark auditing: desired_cut_tris vs drawn_resident_tris!)
                if (stream_reqs.empty() && missing_holes == 0) {
                    desired_tris += drawn_tris; // exact match when all wanted clusters are resident!
                } else {
                    ideal_stack.clear();
                    for (uint32_t r : arc.root_indices) ideal_stack.push_back(r);
                    while (!ideal_stack.empty()) {
                        uint32_t i = ideal_stack.back();
                        ideal_stack.pop_back();
                        if ((fmask[i] & exclude_mask) != 0) continue;
                        float ox_g = ogy_x[i], oy_g = ogy_y[i], oz_g = ogy_z[i], pr = opr[i];
                        bool outside = false;
                        for (int p = 0; p < 6; ++p) {
                            if (pnx[p] * ox_g + pny[p] * oy_g + pnz[p] * oz_g - pd[p] > pr) { outside = true; break; }
                        }
                        if (outside) continue;
                        float oe = own_e[i];
                        int32_t cg = ch_dg[i];
                        bool wants = false;
                        if (cg >= 0 && ((mmask[i] & exclude_mask) != 0 || oe > 0.0f)) {
                            if ((mmask[i] & exclude_mask) != 0) wants = true;
                            else {
                                float ddx = osx[i] - cx, ddy = osy[i] - cy, ddz = osz[i] - cz;
                                float dist = std::max(std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - osr[i], 0.5f);
                                wants = (oe * inv_tau_proj) > dist;
                            }
                        }
                        if (wants) {
                            uint32_t ucg = static_cast<uint32_t>(cg);
                            if (ivgen[ucg] != gen) {
                                ivgen[ucg] = gen;
                                uint32_t b = goff[ucg], e = goff[ucg + 1];
                                for (uint32_t k = b; k < e; ++k) ideal_stack.push_back(gmem[k]);
                            }
                            continue;
                        }
                        float cx_g = csx[i], cy_g = csy[i], cz_g = csz[i], cr = csr[i];
                        bool c_out = false;
                        for (int p = 0; p < 6; ++p) {
                            if (pnx[p] * cx_g + pny[p] * cy_g + pnz[p] * cz_g - pd[p] > cr) { c_out = true; break; }
                        }
                        if (!c_out) desired_tris += ctris[i];
                    }
                }
            }

            // Compute C++ removed delta in O(prev_active)
            for (uint32_t old_i : arc.prev_active) {
                if (arc.last_vis_gen[old_i] != vis_gen) {
                    out_removed.push_back(static_cast<int32_t>(ai));
                    out_removed.push_back(static_cast<int32_t>(old_i));
                }
            }
            arc.prev_active.swap(cur_active);
        }

        // Priority-order missing clusters descending by screen error so closest/highest-error detail streams first
        if (!stream_reqs.empty()) {
            std::sort(stream_reqs.begin(), stream_reqs.end(),
                      [](const StreamReq& a, const StreamReq& b) { return a.priority > b.priority; });
            out_stream_q.reserve(stream_reqs.size() * 2);
            for (const auto& r : stream_reqs) {
                out_stream_q.push_back(r.ai);
                out_stream_q.push_back(r.ci);
            }
        }

        auto t1 = std::chrono::steady_clock::now();
        last_cut_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        last_visited = visited;
        last_active_tris = drawn_tris;
        last_drawn_tris = drawn_tris;
        last_desired_tris = desired_tris;
        last_active_cls = active_cls;
        last_missing_holes = missing_holes;
    }

    // Legacy unconstrained cut kept for backward compatibility
    void run_cut(float cx, float cy, float cz, float proj_scale, float tau_px, const float* planes24) {
        auto t0 = std::chrono::steady_clock::now();
        out_pairs.clear();
        uint32_t visited = 0, active_tris = 0, active_cls = 0;

        float pnx[6], pny[6], pnz[6], pd[6];
        for (int p = 0; p < 6; ++p) {
            pnx[p] = planes24[p * 4 + 0];
            pny[p] = planes24[p * 4 + 1];
            pnz[p] = planes24[p * 4 + 2];
            pd[p]  = planes24[p * 4 + 3];
        }
        const float inv_tau_proj = proj_scale / std::max(tau_px, 1e-4f);

        for (size_t ai = 0; ai < archives.size(); ++ai) {
            NativeArchive& arc = archives[ai];
            float dx = std::max({arc.bmin[0] - cx, 0.0f, cx - arc.bmax[0]});
            float dy = std::max({arc.bmin[1] - cy, 0.0f, cy - arc.bmax[1]});
            float dz = std::max({arc.bmin[2] - cz, 0.0f, cz - arc.bmax[2]});
            if (dx * dx + dy * dy + dz * dz > arc.max_dist * arc.max_dist) continue;

            arc.cur_gen++;
            if (arc.cur_gen == 0) {
                std::fill(arc.visited_gen.begin(), arc.visited_gen.end(), 0);
                arc.cur_gen = 1;
            }
            const uint32_t gen = arc.cur_gen;

            stack_buf.clear();
            for (uint32_t r : arc.root_indices) stack_buf.push_back(r);

            while (!stack_buf.empty()) {
                uint32_t i = stack_buf.back();
                stack_buf.pop_back();
                visited++;

                float ox_g = arc.ogy_x[i], oy_g = arc.ogy_y[i], oz_g = arc.ogy_z[i], pr = arc.o_prune_r[i];
                bool outside = false;
                for (int p = 0; p < 6; ++p) {
                    if (pnx[p] * ox_g + pny[p] * oy_g + pnz[p] * oz_g - pd[p] > pr) { outside = true; break; }
                }
                if (outside) continue;

                float oe = arc.own_err[i];
                int32_t cg = arc.ch_dense_gid[i];
                bool accept = (oe <= 0.0f) || (cg < 0);
                if (!accept) {
                    float ddx = arc.osx[i] - cx, ddy = arc.osy[i] - cy, ddz = arc.osz[i] - cz;
                    float dist = std::max(std::sqrt(ddx * ddx + ddy * ddy + ddz * ddz) - arc.osr[i], 0.5f);
                    accept = (oe * inv_tau_proj) <= dist;
                }
                if (!accept) {
                    uint32_t ucg = static_cast<uint32_t>(cg);
                    if (arc.visited_gen[ucg] != gen) {
                        arc.visited_gen[ucg] = gen;
                        uint32_t b = arc.group_off[ucg], e = arc.group_off[ucg + 1];
                        for (uint32_t k = b; k < e; ++k) stack_buf.push_back(arc.group_members[k]);
                    }
                    continue;
                }

                float cx_g = arc.csx[i], cy_g = arc.csy[i], cz_g = arc.csz[i], cr = arc.csr[i];
                bool c_out = false;
                for (int p = 0; p < 6; ++p) {
                    if (pnx[p] * cx_g + pny[p] * cy_g + pnz[p] * cz_g - pd[p] > cr) { c_out = true; break; }
                }
                if (c_out) continue;

                out_pairs.push_back(static_cast<int32_t>(ai));
                out_pairs.push_back(static_cast<int32_t>(i));
                active_cls++;
                active_tris += arc.tris[i];
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        last_cut_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        last_visited = visited;
        last_active_tris = active_tris;
        last_desired_tris = active_tris;
        last_active_cls = active_cls;
    }
};

// Exact 14-byte corner key for indexed per-cluster vertex deduplication (3-5x fewer GPU vertices!)
struct Key14 {
    uint64_t lo;
    uint64_t hi;
    bool operator==(const Key14& o) const noexcept { return lo == o.lo && hi == o.hi; }
};
struct Key14Hash {
    size_t operator()(const Key14& k) const noexcept {
        uint64_t x = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ull);
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        return static_cast<size_t>(x ^ (x >> 31));
    }
};

// ============================================================================
// Godot 4.7 GDExtension Class & Method Glue
// ============================================================================
static GDExtensionObjectPtr create_vgm2_kernel(void* /*p_userdata*/, GDExtensionBool /*p_notify*/) {
    GdStringName parent_sn = make_sn("RefCounted");
    GDExtensionObjectPtr obj = G.construct_object(&parent_sn);
    G.dtor_string_name(&parent_sn);
    auto* inst = new Vgm2KernelInstance();
    GdStringName cls_sn = make_sn("Vgm2NativeKernel");
    G.object_set_instance(obj, &cls_sn, inst);
    G.dtor_string_name(&cls_sn);
    return obj;
}

static void free_vgm2_kernel(void* /*p_userdata*/, GDExtensionClassInstancePtr p_instance) {
    delete static_cast<Vgm2KernelInstance*>(p_instance);
}

static void call_load_archive(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                              GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 4) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    std::string p_str;
    double max_dist = 1e9;
    GdVec3 bmin{}, bmax{};
    if (!variant_to_string(p_args[0], p_str) ||
        !variant_to_double(p_args[1], max_dist) ||
        !variant_to_vec3(p_args[2], bmin) ||
        !variant_to_vec3(p_args[3], bmax)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    int64_t handle = self->load_archive(p_str, static_cast<float>(max_dist), bmin, bmax);
    G.variant_from[GDEXTENSION_VARIANT_TYPE_INT](r_ret, &handle);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void call_get_root_clusters(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                                   GDExtensionInt, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    std::vector<int32_t> roots;
    for (size_t ai = 0; ai < self->archives.size(); ++ai) {
        for (uint32_t ci : self->archives[ai].root_indices) {
            roots.push_back(static_cast<int32_t>(ai));
            roots.push_back(static_cast<int32_t>(ci));
        }
    }
    GdPacked out_i32 = make_packed_i32(roots);
    G.variant_from[GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY](r_ret, &out_i32);
    G.dtor_packed_i32(&out_i32);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void call_mark_resident(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                               GDExtensionInt argc, GDExtensionVariantPtr /*r_ret*/, GDExtensionCallError* r_err) {
    if (argc < 3) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    int64_t ai = 0, ci = 0;
    bool flag = false;
    if (!variant_to_int(p_args[0], ai) || !variant_to_int(p_args[1], ci) || !variant_to_bool(p_args[2], flag)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    self->mark_resident(static_cast<int32_t>(ai), static_cast<int32_t>(ci), flag);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void call_evict_lru(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                           GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 1) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    int64_t cap = 2048;
    if (!variant_to_int(p_args[0], cap)) { r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT; return; }
    uint32_t ucap = (cap > 0) ? static_cast<uint32_t>(cap) : 0u;
    std::vector<int32_t> evicted = self->evict_lru(ucap);
    GdPacked out_i32 = make_packed_i32(evicted);
    G.variant_from[GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY](r_ret, &out_i32);
    G.dtor_packed_i32(&out_i32);
    r_err->error = GDEXTENSION_CALL_OK;
}

static bool extract_planes24(GDExtensionConstVariantPtr v, float p24[24]) {
    if (!v || G.variant_get_type(v) != GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY) return false;
    GdPacked planes_arr{};
    G.variant_to[GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY](&planes_arr, const_cast<GDExtensionVariantPtr>(v));
    int64_t plen = 0;
    G.fn_pf32_size(&planes_arr, nullptr, &plen, 0);
    std::memset(p24, 0, 24 * sizeof(float));
    if (plen >= 24) {
        const float* psrc = G.pf32_idx_c(&planes_arr, 0);
        std::memcpy(p24, psrc, 24 * sizeof(float));
    }
    G.dtor_packed_f32(&planes_arr);
    return true;
}

static void call_step_cut(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                          GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 6) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    double cx = 0, cy = 0, cz = 0, ps = 1000, tau = 2.0;
    float p24[24] = {};
    int64_t excl = 0;
    bool force_ref = false;
    if (!variant_to_double(p_args[0], cx) || !variant_to_double(p_args[1], cy) ||
        !variant_to_double(p_args[2], cz) || !variant_to_double(p_args[3], ps) ||
        !variant_to_double(p_args[4], tau) || !extract_planes24(p_args[5], p24)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    if (argc >= 7 && !variant_to_int(p_args[6], excl)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    if (argc >= 8 && !variant_to_bool(p_args[7], force_ref)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }

    self->step_cut(static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz),
                   static_cast<float>(ps), static_cast<float>(tau), p24,
                   static_cast<uint8_t>(excl & 0xFF), force_ref);

    GdDictionary dict{};
    G.ctor_dict(&dict, nullptr);
    GdPacked p_add = make_packed_i32(self->out_added);
    GdPacked p_rem = make_packed_i32(self->out_removed);
    GdPacked p_sq  = make_packed_i32(self->out_stream_q);
    dict_set_variant(&dict, "added", GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, &p_add);
    dict_set_variant(&dict, "removed", GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, &p_rem);
    dict_set_variant(&dict, "stream_queue", GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, &p_sq);
    G.dtor_packed_i32(&p_add);
    G.dtor_packed_i32(&p_rem);
    G.dtor_packed_i32(&p_sq);

    int64_t act_t = self->last_active_tris;
    int64_t drw_t = self->last_drawn_tris;
    int64_t des_t = self->last_desired_tris;
    int64_t act_c = self->last_active_cls;
    int64_t miss_h = self->last_missing_holes;
    int64_t vis_n = self->last_visited;
    int64_t res_n = self->total_resident;
    double cut_u = self->last_cut_us;
    uint8_t idle_b = self->last_idle_hit ? 1u : 0u;
    dict_set_variant(&dict, "active_tris", GDEXTENSION_VARIANT_TYPE_INT, &act_t);
    dict_set_variant(&dict, "drawn_tris", GDEXTENSION_VARIANT_TYPE_INT, &drw_t);
    dict_set_variant(&dict, "desired_cut_tris", GDEXTENSION_VARIANT_TYPE_INT, &des_t);
    dict_set_variant(&dict, "active_cls", GDEXTENSION_VARIANT_TYPE_INT, &act_c);
    dict_set_variant(&dict, "missing_hole_clusters", GDEXTENSION_VARIANT_TYPE_INT, &miss_h);
    dict_set_variant(&dict, "visited", GDEXTENSION_VARIANT_TYPE_INT, &vis_n);
    dict_set_variant(&dict, "resident_clusters", GDEXTENSION_VARIANT_TYPE_INT, &res_n);
    dict_set_variant(&dict, "cut_us", GDEXTENSION_VARIANT_TYPE_FLOAT, &cut_u);
    dict_set_variant(&dict, "idle_hit", GDEXTENSION_VARIANT_TYPE_BOOL, &idle_b);

    G.variant_from[GDEXTENSION_VARIANT_TYPE_DICTIONARY](r_ret, &dict);
    G.dtor_dict(&dict);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void call_run_cut(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                         GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 6) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    double cx = 0, cy = 0, cz = 0, ps = 1000, tau = 2.0;
    float p24[24] = {};
    if (!variant_to_double(p_args[0], cx) || !variant_to_double(p_args[1], cy) ||
        !variant_to_double(p_args[2], cz) || !variant_to_double(p_args[3], ps) ||
        !variant_to_double(p_args[4], tau) || !extract_planes24(p_args[5], p24)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    self->run_cut(static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz),
                  static_cast<float>(ps), static_cast<float>(tau), p24);

    GdPacked out_i32 = make_packed_i32(self->out_pairs);
    G.variant_from[GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY](r_ret, &out_i32);
    G.dtor_packed_i32(&out_i32);
    r_err->error = GDEXTENSION_CALL_OK;
}

// Indexed decode_cluster: deduplicates corners on exact 14-byte key -> ready Mesh::ARRAY_MAX (13) array!
// Returns [mesh_arrays (size 13: VERTEX, NORMAL, COLOR, TEX_UV, CUSTOM0, INDEX),
//          payload_bytes, cid, nt, raw_corners, unique_verts]
static void call_decode_cluster(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 2) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    int64_t ai = 0, ci = 0;
    if (!variant_to_int(p_args[0], ai) || !variant_to_int(p_args[1], ci)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }

    GdArray out_arr{};
    G.ctor_array(&out_arr, nullptr);
    if (ai >= 0 && static_cast<size_t>(ai) < self->archives.size()) {
        const NativeArchive& arc = self->archives[static_cast<size_t>(ai)];
        if (ci >= 0 && static_cast<uint32_t>(ci) < arc.n_cl) {
            const uint32_t nt = arc.tris[ci];
            const int64_t nc = static_cast<int64_t>(nt) * 3;
            const uint8_t* raw = arc.mmap_ptr + arc.payload_off[ci];

            // Deduplicate corners on exact 14-byte packed key -> 3-5x fewer GPU vertices!
            std::unordered_map<Key14, int32_t, Key14Hash> vmap;
            vmap.reserve(static_cast<size_t>(nc / 2 + 16));
            std::vector<int32_t> indices(static_cast<size_t>(nc));
            std::vector<int64_t> uniq_src;
            uniq_src.reserve(static_cast<size_t>(nc / 2 + 16));

            for (int64_t i = 0; i < nc; ++i) {
                const uint8_t* p = raw + i * 14;
                Key14 k{0, 0};
                std::memcpy(&k.lo, p, 8);
                std::memcpy(&k.hi, p + 8, 6);
                auto [it, inserted] = vmap.emplace(k, static_cast<int32_t>(uniq_src.size()));
                if (inserted) uniq_src.push_back(i);
                indices[static_cast<size_t>(i)] = it->second;
            }
            // Godot 4 ArrayMesh PRIMITIVE_TRIANGLES expects clockwise (CW) front-face winding,
            // whereas VGM2 archives store standard right-handed CCW triangles ((v1-v0)x(v2-v0) . N > 0).
            for (uint32_t t = 0; t < nt; ++t) {
                std::swap(indices[static_cast<size_t>(t) * 3 + 1],
                          indices[static_cast<size_t>(t) * 3 + 2]);
            }
            const int64_t nv = static_cast<int64_t>(uniq_src.size());

            GdPacked pv3{}, pn3{}, pcol{}, puv{}, pc0{}, pidx{};
            G.ctor_packed_v3(&pv3, nullptr);
            G.ctor_packed_v3(&pn3, nullptr);
            G.ctor_packed_col(&pcol, nullptr);
            G.ctor_packed_v2(&puv, nullptr);
            G.ctor_packed_f32(&pc0, nullptr);
            G.ctor_packed_i32(&pidx, nullptr);

            const void* rargs_v[1] = {&nv};
            int64_t nv2 = nv * 2;
            const void* rargs_c0[1] = {&nv2};
            const void* rargs_i[1] = {&nc};
            int64_t rres = 0;
            if (nv > 0) {
                G.fn_pv3_resize(&pv3, rargs_v, &rres, 1);
                G.fn_pv3_resize(&pn3, rargs_v, &rres, 1);
                G.fn_pcol_resize(&pcol, rargs_v, &rres, 1);
                G.fn_pv2_resize(&puv, rargs_v, &rres, 1);
                G.fn_pf32_resize(&pc0, rargs_c0, &rres, 1);
            }
            if (nc > 0) {
                G.fn_pi32_resize(&pidx, rargs_i, &rres, 1);
                std::memcpy(G.pi32_idx(&pidx, 0), indices.data(), static_cast<size_t>(nc) * sizeof(int32_t));
            }

            auto* dst_v = nv > 0 ? reinterpret_cast<GdVec3*>(G.pv3_idx(&pv3, 0)) : nullptr;
            auto* dst_n = nv > 0 ? reinterpret_cast<GdVec3*>(G.pv3_idx(&pn3, 0)) : nullptr;
            auto* dst_c = nv > 0 ? reinterpret_cast<GdColor*>(G.pcol_idx(&pcol, 0)) : nullptr;
            auto* dst_u = nv > 0 ? reinterpret_cast<GdVec2*>(G.pv2_idx(&puv, 0)) : nullptr;
            float* dst_c0 = nv > 0 ? G.pf32_idx(&pc0, 0) : nullptr;

            const double ox = arc.ox, oy = arc.oy, oz = arc.oz, sm = arc.step_m;
            constexpr float inv127 = 1.0f / 127.0f;
            constexpr float inv255 = 1.0f / 255.0f;

            for (int64_t ui = 0; ui < nv; ++ui) {
                const uint8_t* p = raw + uniq_src[static_cast<size_t>(ui)] * 14;
                int16_t qx, qy, qz;
                std::memcpy(&qx, p + 0, 2);
                std::memcpy(&qy, p + 2, 2);
                std::memcpy(&qz, p + 4, 2);
                float px = static_cast<float>(ox + static_cast<double>(qx) * sm);
                float py = static_cast<float>(oy + static_cast<double>(qy) * sm);
                float pz = static_cast<float>(oz + static_cast<double>(qz) * sm);
                dst_v[ui] = {px, pz, -py};

                float nx = static_cast<float>(static_cast<int8_t>(p[6])) * inv127;
                float ny = static_cast<float>(static_cast<int8_t>(p[7])) * inv127;
                float nz = static_cast<float>(static_cast<int8_t>(p[8])) * inv127;
                float nlen = std::sqrt(nx * nx + ny * ny + nz * nz);
                float invl = (nlen > 1e-6f) ? (1.0f / nlen) : 1.0f;
                dst_n[ui] = {nx * invl, nz * invl, -ny * invl};

                float cav_f = p[9] * inv255;
                float int_f = p[13] * inv255;
                float synth_f = ((arc.footprint_mask[ci] & 0x04u) != 0u) ? 1.0f : 0.0f;
                dst_c[ui] = {p[10] * inv255, p[11] * inv255, p[12] * inv255, cav_f};
                dst_u[ui] = {int_f, synth_f};
                // Contract layout: CUSTOM0.r = cavity (u8/255), CUSTOM0.g = laser_intensity (u8/255)
                dst_c0[ui * 2 + 0] = cav_f;
                dst_c0[ui * 2 + 1] = int_f;
            }

            // Build ready Mesh::ARRAY_MAX (13) surface array directly in C++!
            GdArray mesh_arr{};
            G.ctor_array(&mesh_arr, nullptr);
            int64_t amax = GD_ARRAY_MAX;
            const void* rargs_m[1] = {&amax};
            G.fn_arr_resize(&mesh_arr, rargs_m, &rres, 1);

            auto set_arr_slot = [&](int64_t slot_idx, GDExtensionVariantType t, void* vptr) {
                GDExtensionVariantPtr dst = G.arr_idx(&mesh_arr, slot_idx);
                if (dst) {
                    G.variant_destroy(dst);
                    G.variant_from[t](dst, vptr);
                }
            };
            set_arr_slot(GD_ARRAY_VERTEX,  GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR3_ARRAY, &pv3);
            set_arr_slot(GD_ARRAY_NORMAL,  GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR3_ARRAY, &pn3);
            set_arr_slot(GD_ARRAY_COLOR,   GDEXTENSION_VARIANT_TYPE_PACKED_COLOR_ARRAY,   &pcol);
            set_arr_slot(GD_ARRAY_TEX_UV,  GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR2_ARRAY, &puv);
            set_arr_slot(GD_ARRAY_CUSTOM0, GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, &pc0);
            set_arr_slot(GD_ARRAY_INDEX,   GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY,   &pidx);

            auto push_var = [&](GDExtensionVariantType t, void* vptr) {
                GdVariant v{};
                G.variant_from[t](&v, vptr);
                const void* pargs[1] = {&v};
                G.fn_arr_push_back(&out_arr, pargs, nullptr, 1);
                G.variant_destroy(&v);
            };
            push_var(GDEXTENSION_VARIANT_TYPE_ARRAY, &mesh_arr);
            int64_t nb = arc.payload_bytes[ci];
            int64_t cid_v = arc.cid[ci];
            int64_t nt_v = nt;
            int64_t nc_v = nc;
            int64_t nv_v = nv;
            int64_t fmask_v = static_cast<int64_t>(arc.footprint_mask[ci]);
            push_var(GDEXTENSION_VARIANT_TYPE_INT, &nb);
            push_var(GDEXTENSION_VARIANT_TYPE_INT, &cid_v);
            push_var(GDEXTENSION_VARIANT_TYPE_INT, &nt_v);
            push_var(GDEXTENSION_VARIANT_TYPE_INT, &nc_v);
            push_var(GDEXTENSION_VARIANT_TYPE_INT, &nv_v);
            push_var(GDEXTENSION_VARIANT_TYPE_INT, &fmask_v);

            G.dtor_array(&mesh_arr);
            G.dtor_packed_v3(&pv3);
            G.dtor_packed_v3(&pn3);
            G.dtor_packed_col(&pcol);
            G.dtor_packed_v2(&puv);
            G.dtor_packed_f32(&pc0);
            G.dtor_packed_i32(&pidx);
        }
    }
    G.variant_from[GDEXTENSION_VARIANT_TYPE_ARRAY](r_ret, &out_arr);
    G.dtor_array(&out_arr);
    r_err->error = GDEXTENSION_CALL_OK;
}

static constexpr int64_t VGM2_MASK_SYNTHETIC_CLOSURE = 0x04;

static void call_get_mask_synthetic_closure(void*, GDExtensionClassInstancePtr, const GDExtensionConstVariantPtr*,
                                            GDExtensionInt, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    int64_t m = VGM2_MASK_SYNTHETIC_CLOSURE;
    G.variant_from[GDEXTENSION_VARIANT_TYPE_INT](r_ret, &m);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void call_get_cluster_footprint_mask(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr* p_args,
                                            GDExtensionInt argc, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    if (argc < 2) { r_err->error = GDEXTENSION_CALL_ERROR_TOO_FEW_ARGUMENTS; return; }
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    int64_t ai = 0, ci = 0;
    if (!variant_to_int(p_args[0], ai) || !variant_to_int(p_args[1], ci)) {
        r_err->error = GDEXTENSION_CALL_ERROR_INVALID_ARGUMENT;
        return;
    }
    int64_t out_m = 0;
    if (ai >= 0 && static_cast<size_t>(ai) < self->archives.size()) {
        const NativeArchive& arc = self->archives[static_cast<size_t>(ai)];
        if (ci >= 0 && static_cast<uint32_t>(ci) < arc.n_cl) {
            out_m = static_cast<int64_t>(arc.footprint_mask[ci]);
        }
    }
    G.variant_from[GDEXTENSION_VARIANT_TYPE_INT](r_ret, &out_m);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void call_get_last_stats(void*, GDExtensionClassInstancePtr p_inst, const GDExtensionConstVariantPtr*,
                                GDExtensionInt, GDExtensionVariantPtr r_ret, GDExtensionCallError* r_err) {
    auto* self = static_cast<Vgm2KernelInstance*>(p_inst);
    GdPacked out_f32{};
    G.ctor_packed_f32(&out_f32, nullptr);
    int64_t n = 9;
    const void* rargs[1] = {&n};
    int64_t rres = 0;
    G.fn_pf32_resize(&out_f32, rargs, &rres, 1);
    float* dst = G.pf32_idx(&out_f32, 0);
    dst[0] = static_cast<float>(self->last_cut_us);
    dst[1] = static_cast<float>(self->last_visited);
    dst[2] = static_cast<float>(self->last_active_tris);
    dst[3] = static_cast<float>(self->last_active_cls);
    dst[4] = static_cast<float>(self->total_lod0_tris);
    dst[5] = static_cast<float>(self->total_clusters);
    dst[6] = static_cast<float>(self->last_desired_tris);
    dst[7] = static_cast<float>(self->last_missing_holes);
    dst[8] = static_cast<float>(self->total_resident);
    G.variant_from[GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY](r_ret, &out_f32);
    G.dtor_packed_f32(&out_f32);
    r_err->error = GDEXTENSION_CALL_OK;
}

static void bind_method(const GdStringName& cls_sn, const char* name, GDExtensionClassMethodCall fn,
                        GDExtensionVariantType ret_type, const std::vector<GDExtensionVariantType>& arg_types) {
    GdStringName msn = make_sn(name);
    GdStringName empty_sn = make_sn("");
    GdString empty_s{};
    G.string_new(&empty_s, "");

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
    mi.method_userdata = nullptr;
    mi.call_func = fn;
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

    G.register_method(G.lib, &cls_sn, &mi);
    G.dtor_string(&empty_s);
    G.dtor_string_name(&empty_sn);
    G.dtor_string_name(&msn);
}

static void initialize_vgm2_ext(void*, GDExtensionInitializationLevel p_level) {
    if (p_level != GDEXTENSION_INITIALIZATION_SCENE) return;
    GdStringName cls_sn = make_sn("Vgm2NativeKernel");
    GdStringName par_sn = make_sn("RefCounted");

    GDExtensionClassCreationInfo6 ci{};
    ci.is_virtual = 0;
    ci.is_abstract = 0;
    ci.is_exposed = 1;
    ci.is_runtime = 0;
    ci.create_instance_func = create_vgm2_kernel;
    ci.free_instance_func = free_vgm2_kernel;
    G.register_class(G.lib, &cls_sn, &par_sn, &ci);

    bind_method(cls_sn, "load_archive", call_load_archive, GDEXTENSION_VARIANT_TYPE_INT, {
        GDEXTENSION_VARIANT_TYPE_STRING, GDEXTENSION_VARIANT_TYPE_FLOAT,
        GDEXTENSION_VARIANT_TYPE_VECTOR3, GDEXTENSION_VARIANT_TYPE_VECTOR3,
    });
    bind_method(cls_sn, "get_root_clusters", call_get_root_clusters, GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, {});
    bind_method(cls_sn, "mark_resident", call_mark_resident, GDEXTENSION_VARIANT_TYPE_NIL, {
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_BOOL,
    });
    bind_method(cls_sn, "evict_lru", call_evict_lru, GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, {
        GDEXTENSION_VARIANT_TYPE_INT,
    });
    bind_method(cls_sn, "step_cut", call_step_cut, GDEXTENSION_VARIANT_TYPE_DICTIONARY, {
        GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT,
        GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT,
        GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY,
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_BOOL,
    });
    bind_method(cls_sn, "run_cut", call_run_cut, GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, {
        GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT,
        GDEXTENSION_VARIANT_TYPE_FLOAT, GDEXTENSION_VARIANT_TYPE_FLOAT,
        GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY,
    });
    bind_method(cls_sn, "decode_cluster", call_decode_cluster, GDEXTENSION_VARIANT_TYPE_ARRAY, {
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_INT,
    });
    bind_method(cls_sn, "get_mask_synthetic_closure", call_get_mask_synthetic_closure, GDEXTENSION_VARIANT_TYPE_INT, {});
    bind_method(cls_sn, "get_cluster_footprint_mask", call_get_cluster_footprint_mask, GDEXTENSION_VARIANT_TYPE_INT, {
        GDEXTENSION_VARIANT_TYPE_INT, GDEXTENSION_VARIANT_TYPE_INT,
    });
    bind_method(cls_sn, "get_last_stats", call_get_last_stats, GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, {});

    G.dtor_string_name(&par_sn);
    G.dtor_string_name(&cls_sn);
}

static void deinitialize_vgm2_ext(void*, GDExtensionInitializationLevel) {}

} // namespace

extern "C" __attribute__((visibility("default"))) GDExtensionBool vgm2_gdext_init(
    GDExtensionInterfaceGetProcAddress p_get_proc,
    GDExtensionClassLibraryPtr p_library,
    GDExtensionInitialization* r_init)
{
    G.lib = p_library;
    auto gp = [&](const char* nm) { return p_get_proc(nm); };

    G.print_error      = reinterpret_cast<GDExtensionInterfacePrintError>(gp("print_error"));
    G.string_new       = reinterpret_cast<GDExtensionInterfaceStringNewWithUtf8Chars>(gp("string_new_with_utf8_chars"));
    G.string_to_utf8   = reinterpret_cast<GDExtensionInterfaceStringToUtf8Chars>(gp("string_to_utf8_chars"));
    G.string_name_new  = reinterpret_cast<GDExtensionInterfaceStringNameNewWithUtf8Chars>(gp("string_name_new_with_utf8_chars"));
    G.register_class   = reinterpret_cast<GDExtensionInterfaceClassdbRegisterExtensionClass6>(gp("classdb_register_extension_class6"));
    G.register_method  = reinterpret_cast<GDExtensionInterfaceClassdbRegisterExtensionClassMethod>(gp("classdb_register_extension_class_method"));
    G.construct_object = reinterpret_cast<GDExtensionInterfaceClassdbConstructObject3>(gp("classdb_construct_object3"));
    G.object_set_instance = reinterpret_cast<GDExtensionInterfaceObjectSetInstance>(gp("object_set_instance"));
    G.variant_get_type = reinterpret_cast<GDExtensionInterfaceVariantGetType>(gp("variant_get_type"));
    G.variant_destroy  = reinterpret_cast<GDExtensionInterfaceVariantDestroy>(gp("variant_destroy"));

    auto get_vfrom = reinterpret_cast<GDExtensionInterfaceGetVariantFromTypeConstructor>(gp("get_variant_from_type_constructor"));
    auto get_vto   = reinterpret_cast<GDExtensionInterfaceGetVariantToTypeConstructor>(gp("get_variant_to_type_constructor"));
    auto get_ctor  = reinterpret_cast<GDExtensionInterfaceVariantGetPtrConstructor>(gp("variant_get_ptr_constructor"));
    auto get_dtor  = reinterpret_cast<GDExtensionInterfaceVariantGetPtrDestructor>(gp("variant_get_ptr_destructor"));
    auto get_bm    = reinterpret_cast<GDExtensionInterfaceVariantGetPtrBuiltinMethod>(gp("variant_get_ptr_builtin_method"));

    auto check_ptr = [](const void* p, const char* label) -> bool {
        if (!p) {
            report_err(label, "vgm2_gdext_init", __LINE__);
            return false;
        }
        return true;
    };

    if (!check_ptr(reinterpret_cast<const void*>(G.string_new), "Missing string_new_with_utf8_chars") ||
        !check_ptr(reinterpret_cast<const void*>(G.string_to_utf8), "Missing string_to_utf8_chars") ||
        !check_ptr(reinterpret_cast<const void*>(G.string_name_new), "Missing string_name_new_with_utf8_chars") ||
        !check_ptr(reinterpret_cast<const void*>(G.register_class), "Missing classdb_register_extension_class6") ||
        !check_ptr(reinterpret_cast<const void*>(G.register_method), "Missing classdb_register_extension_class_method") ||
        !check_ptr(reinterpret_cast<const void*>(G.construct_object), "Missing classdb_construct_object3") ||
        !check_ptr(reinterpret_cast<const void*>(G.object_set_instance), "Missing object_set_instance") ||
        !check_ptr(reinterpret_cast<const void*>(G.variant_get_type), "Missing variant_get_type") ||
        !check_ptr(reinterpret_cast<const void*>(G.variant_destroy), "Missing variant_destroy") ||
        !check_ptr(reinterpret_cast<const void*>(get_vfrom), "Missing get_variant_from_type_constructor") ||
        !check_ptr(reinterpret_cast<const void*>(get_vto), "Missing get_variant_to_type_constructor") ||
        !check_ptr(reinterpret_cast<const void*>(get_ctor), "Missing variant_get_ptr_constructor") ||
        !check_ptr(reinterpret_cast<const void*>(get_dtor), "Missing variant_get_ptr_destructor") ||
        !check_ptr(reinterpret_cast<const void*>(get_bm), "Missing variant_get_ptr_builtin_method")) {
        return 0;
    }

    for (int t = 1; t < GDEXTENSION_VARIANT_TYPE_VARIANT_MAX; ++t) {
        auto vt = static_cast<GDExtensionVariantType>(t);
        G.variant_from[t] = get_vfrom(vt);
        G.variant_to[t]   = get_vto(vt);
    }

    G.ctor_packed_i32 = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, 0);
    G.ctor_packed_f32 = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, 0);
    G.ctor_packed_v3  = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR3_ARRAY, 0);
    G.ctor_packed_v2  = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR2_ARRAY, 0);
    G.ctor_packed_col = get_ctor(GDEXTENSION_VARIANT_TYPE_PACKED_COLOR_ARRAY, 0);
    G.ctor_array      = get_ctor(GDEXTENSION_VARIANT_TYPE_ARRAY, 0);
    G.ctor_dict       = get_ctor(GDEXTENSION_VARIANT_TYPE_DICTIONARY, 0);

    G.dtor_string      = get_dtor(GDEXTENSION_VARIANT_TYPE_STRING);
    G.dtor_string_name = get_dtor(GDEXTENSION_VARIANT_TYPE_STRING_NAME);
    G.dtor_packed_i32  = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY);
    G.dtor_packed_f32  = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY);
    G.dtor_packed_v3   = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR3_ARRAY);
    G.dtor_packed_v2   = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR2_ARRAY);
    G.dtor_packed_col  = get_dtor(GDEXTENSION_VARIANT_TYPE_PACKED_COLOR_ARRAY);
    G.dtor_array       = get_dtor(GDEXTENSION_VARIANT_TYPE_ARRAY);
    G.dtor_dict        = get_dtor(GDEXTENSION_VARIANT_TYPE_DICTIONARY);

    GdStringName sn_resize = make_sn("resize");
    GdStringName sn_size   = make_sn("size");
    GdStringName sn_push   = make_sn("push_back");
    G.fn_pi32_resize   = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_INT32_ARRAY, &sn_resize, 848867239);
    G.fn_pf32_size     = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, &sn_size, 3173160232);
    G.fn_pf32_resize   = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_FLOAT32_ARRAY, &sn_resize, 848867239);
    G.fn_pv3_resize    = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR3_ARRAY, &sn_resize, 848867239);
    G.fn_pv2_resize    = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_VECTOR2_ARRAY, &sn_resize, 848867239);
    G.fn_pcol_resize   = get_bm(GDEXTENSION_VARIANT_TYPE_PACKED_COLOR_ARRAY, &sn_resize, 848867239);
    G.fn_arr_push_back = get_bm(GDEXTENSION_VARIANT_TYPE_ARRAY, &sn_push, 3316032543);
    G.fn_arr_resize    = get_bm(GDEXTENSION_VARIANT_TYPE_ARRAY, &sn_resize, 848867239);
    G.dtor_string_name(&sn_resize);
    G.dtor_string_name(&sn_size);
    G.dtor_string_name(&sn_push);

    G.pi32_idx   = reinterpret_cast<GDExtensionInterfacePackedInt32ArrayOperatorIndex>(gp("packed_int32_array_operator_index"));
    G.pf32_idx   = reinterpret_cast<GDExtensionInterfacePackedFloat32ArrayOperatorIndex>(gp("packed_float32_array_operator_index"));
    G.pf32_idx_c = reinterpret_cast<GDExtensionInterfacePackedFloat32ArrayOperatorIndexConst>(gp("packed_float32_array_operator_index_const"));
    G.pv3_idx    = reinterpret_cast<GDExtensionInterfacePackedVector3ArrayOperatorIndex>(gp("packed_vector3_array_operator_index"));
    G.pv2_idx    = reinterpret_cast<GDExtensionInterfacePackedVector2ArrayOperatorIndex>(gp("packed_vector2_array_operator_index"));
    G.pcol_idx   = reinterpret_cast<GDExtensionInterfacePackedColorArrayOperatorIndex>(gp("packed_color_array_operator_index"));
    G.arr_idx    = reinterpret_cast<GDExtensionInterfaceArrayOperatorIndex>(gp("array_operator_index"));
    G.dict_idx   = reinterpret_cast<GDExtensionInterfaceDictionaryOperatorIndex>(gp("dictionary_operator_index"));

    // Mandatory null-check on every builtin method-hash lookup & operator index (prevents silent crash on Godot bump)
    if (!check_ptr(reinterpret_cast<const void*>(G.ctor_packed_i32), "Missing ctor_packed_i32") ||
        !check_ptr(reinterpret_cast<const void*>(G.ctor_packed_f32), "Missing ctor_packed_f32") ||
        !check_ptr(reinterpret_cast<const void*>(G.ctor_packed_v3),  "Missing ctor_packed_v3") ||
        !check_ptr(reinterpret_cast<const void*>(G.ctor_packed_v2),  "Missing ctor_packed_v2") ||
        !check_ptr(reinterpret_cast<const void*>(G.ctor_packed_col), "Missing ctor_packed_col") ||
        !check_ptr(reinterpret_cast<const void*>(G.ctor_array),      "Missing ctor_array") ||
        !check_ptr(reinterpret_cast<const void*>(G.ctor_dict),       "Missing ctor_dict") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_pi32_resize),   "Builtin hash mismatch: PackedInt32Array.resize") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_pf32_size),     "Builtin hash mismatch: PackedFloat32Array.size") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_pf32_resize),   "Builtin hash mismatch: PackedFloat32Array.resize") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_pv3_resize),    "Builtin hash mismatch: PackedVector3Array.resize") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_pv2_resize),    "Builtin hash mismatch: PackedVector2Array.resize") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_pcol_resize),   "Builtin hash mismatch: PackedColorArray.resize") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_arr_push_back), "Builtin hash mismatch: Array.push_back") ||
        !check_ptr(reinterpret_cast<const void*>(G.fn_arr_resize),    "Builtin hash mismatch: Array.resize") ||
        !check_ptr(reinterpret_cast<const void*>(G.pi32_idx),         "Missing packed_int32_array_operator_index") ||
        !check_ptr(reinterpret_cast<const void*>(G.pf32_idx),         "Missing packed_float32_array_operator_index") ||
        !check_ptr(reinterpret_cast<const void*>(G.pf32_idx_c),       "Missing packed_float32_array_operator_index_const") ||
        !check_ptr(reinterpret_cast<const void*>(G.pv3_idx),          "Missing packed_vector3_array_operator_index") ||
        !check_ptr(reinterpret_cast<const void*>(G.pv2_idx),          "Missing packed_vector2_array_operator_index") ||
        !check_ptr(reinterpret_cast<const void*>(G.pcol_idx),         "Missing packed_color_array_operator_index") ||
        !check_ptr(reinterpret_cast<const void*>(G.arr_idx),          "Missing array_operator_index") ||
        !check_ptr(reinterpret_cast<const void*>(G.dict_idx),         "Missing dictionary_operator_index")) {
        return 0;
    }

    r_init->minimum_initialization_level = GDEXTENSION_INITIALIZATION_SCENE;
    r_init->userdata = nullptr;
    r_init->initialize = initialize_vgm2_ext;
    r_init->deinitialize = deinitialize_vgm2_ext;
    return 1;
}
