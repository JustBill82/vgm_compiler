// tools/vgm_rt/src/vgm_rt_collision.cpp
// Sovereign C++20 Engine Core — Analytical OBB/Cylinder + Direct VGM2/VGM3 mmap Terrain Collision Kernel.
// Compiled with -ffp-contract=off for bit-exact cross-runner determinism.

#include "vgm_rt_collision.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace vgm_rt {

CollisionWorld::~CollisionWorld() noexcept {
    unmap_phys_();
}

void CollisionWorld::unmap_phys_() noexcept {
    if (mmap_base_ != nullptr) {
        ::munmap(mmap_base_, mmap_size_);
        mmap_base_ = nullptr;
        mmap_size_ = 0u;
    }
}

void CollisionWorld::clear() {
    unmap_phys_();
    boxes.clear();
    cylinders.clear();
    terrain_tris.clear();
    p_cell_off_.clear();
    p_cell_items_.clear();
    t_cell_off_.clear();
    t_cell_items_.clear();
    t_cell_median_z_.clear();
    t_cell_has_z_.clear();
    hf_texels_.clear();
    mip1_vec_.clear();
    mip2_vec_.clear();
    sdf_vec_.clear();
    hf_ptr_ = nullptr;
    mip1_ptr_ = nullptr;
    mip2_ptr_ = nullptr;
    sdf_ptr_ = nullptr;
    p_grid_w_ = p_grid_h_ = 0u;
    t_grid_w_ = t_grid_h_ = 0u;
    hf_w_ = hf_h_ = 0u;
    hf_multilayer_count_ = 0u;
    mip1_w_ = mip1_h_ = 0u;
    mip2_w_ = mip2_h_ = 0u;
    sdf_w_ = sdf_h_ = 0u;
    has_terrain_mesh = false;
}

void CollisionWorld::add_oriented_box(const Vec3f& center, const Vec3f& half_extents,
                                      float yaw_rad, uint32_t tag) {
    OrientedBox b{};
    b.center = center;
    b.half_extents = {
        std::max(half_extents.x, 0.01f),
        std::max(half_extents.y, 0.01f),
        std::max(half_extents.z, 0.01f),
    };
    b.cos_yaw = std::cos(yaw_rad);
    b.sin_yaw = std::sin(yaw_rad);
    float ac = std::fabs(b.cos_yaw);
    float as = std::fabs(b.sin_yaw);
    float ex = ac * b.half_extents.x + as * b.half_extents.y;
    float ey = as * b.half_extents.x + ac * b.half_extents.y;
    float ez = b.half_extents.z;
    b.bmin[0] = center.x - ex; b.bmax[0] = center.x + ex;
    b.bmin[1] = center.y - ey; b.bmax[1] = center.y + ey;
    b.bmin[2] = center.z - ez; b.bmax[2] = center.z + ez;
    b.tag = tag;
    boxes.push_back(b);
}

void CollisionWorld::add_cylinder(const Vec3f& center, float radius, float half_height, uint32_t tag) {
    CylinderCollider c{};
    c.center = center;
    c.radius = std::max(radius, 0.01f);
    c.half_height = std::max(half_height, 0.01f);
    c.bmin[0] = center.x - c.radius;      c.bmax[0] = center.x + c.radius;
    c.bmin[1] = center.y - c.radius;      c.bmax[1] = center.y + c.radius;
    c.bmin[2] = center.z - c.half_height; c.bmax[2] = center.z + c.half_height;
    c.tag = tag;
    cylinders.push_back(c);
}

namespace {

// Lightweight deterministic JSON scanner strictly for Forma collider manifests (zero external deps).
struct JsonCursor {
    const std::string& s;
    size_t pos = 0;

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    bool consume(char c) {
        skip_ws();
        if (pos < s.size() && s[pos] == c) { ++pos; return true; }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= s.size() || s[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < s.size()) {
            char c = s[pos++];
            if (c == '\\' && pos < s.size()) {
                out.push_back(s[pos++]);
            } else if (c == '"') {
                return true;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        skip_ws();
        if (pos >= s.size()) return false;
        const char* start = s.c_str() + pos;
        char* end = nullptr;
        out = std::strtod(start, &end);
        if (end == start) return false;
        pos = static_cast<size_t>(end - s.c_str());
        return true;
    }

    bool parse_vec3(Vec3f& out) {
        if (!consume('[')) return false;
        double a = 0.0, b = 0.0, c = 0.0;
        if (!parse_number(a)) return false;
        consume(',');
        if (!parse_number(b)) return false;
        consume(',');
        if (!parse_number(c)) return false;
        if (!consume(']')) return false;
        out = {static_cast<float>(a), static_cast<float>(b), static_cast<float>(c)};
        return true;
    }

    bool skip_value() {
        skip_ws();
        if (pos >= s.size()) return false;
        char c = s[pos];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{' || c == '[') {
            char close_ch = (c == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (pos < s.size()) {
                char ch = s[pos++];
                if (in_str) {
                    if (ch == '\\' && pos < s.size()) ++pos;
                    else if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == c) ++depth;
                    else if (ch == close_ch) {
                        --depth;
                        if (depth == 0) return true;
                    }
                }
            }
            return false;
        }
        while (pos < s.size()) {
            char ch = s[pos];
            if (ch == ',' || ch == '}' || ch == ']' || std::isspace(static_cast<unsigned char>(ch))) break;
            ++pos;
        }
        return true;
    }
};

} // namespace

bool CollisionWorld::load_forma_colliders_json(const std::string& json_path,
                                               const Vec3f* filter_center,
                                               float filter_radius) {
    std::ifstream ifs(json_path);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    std::string txt = ss.str();

    // Locate "colliders" or "jolt_colliders" array
    size_t key_pos = txt.find("\"colliders\"");
    if (key_pos == std::string::npos) key_pos = txt.find("\"jolt_colliders\"");
    if (key_pos == std::string::npos) return false;
    size_t arr_pos = txt.find('[', key_pos);
    if (arr_pos == std::string::npos) return false;

    JsonCursor cur{txt, arr_pos};
    if (!cur.consume('[')) return false;

    uint32_t loaded = 0u;
    while (cur.pos < txt.size()) {
        cur.skip_ws();
        if (cur.consume(']')) break;
        if (!cur.consume('{')) break;

        std::string shape = "BoxShape3D";
        Vec3f center{0.0f, 0.0f, 0.0f};
        Vec3f size_zup{1.0f, 1.0f, 1.0f};
        bool has_size = false;
        bool has_he = false;
        Vec3f he_zup{0.5f, 0.5f, 0.5f};
        double yaw_deg = 0.0;
        double rad_m = 0.5;
        double height_m = 2.0;

        while (cur.pos < txt.size()) {
            cur.skip_ws();
            if (cur.consume('}')) break;
            std::string k;
            if (!cur.parse_string(k)) break;
            cur.consume(':');
            if (k == "shape") {
                cur.parse_string(shape);
            } else if (k == "center_zup" || k == "center") {
                cur.parse_vec3(center);
            } else if (k == "size_zup" || k == "size") {
                has_size = cur.parse_vec3(size_zup);
            } else if (k == "half_extents") {
                has_he = cur.parse_vec3(he_zup);
            } else if (k == "yaw_deg") {
                cur.parse_number(yaw_deg);
            } else if (k == "radius_m" || k == "radius") {
                cur.parse_number(rad_m);
            } else if (k == "height_m" || k == "height") {
                cur.parse_number(height_m);
            } else {
                cur.skip_value();
            }
            cur.consume(',');
        }
        cur.consume(',');

        bool is_cyl = (shape.find("Cylinder") != std::string::npos || shape.find("cylinder") != std::string::npos);
        Vec3f he = has_size ? Vec3f{size_zup.x * 0.5f, size_zup.y * 0.5f, size_zup.z * 0.5f}
                            : (has_he ? he_zup : Vec3f{0.5f, 0.5f, 0.5f});

        if (filter_center && filter_radius > 0.0f) {
            float dx = center.x - filter_center->x;
            float dy = center.y - filter_center->y;
            float r_prim = is_cyl ? static_cast<float>(rad_m) : std::sqrt(he.x * he.x + he.y * he.y);
            float max_d = filter_radius + r_prim;
            if (dx * dx + dy * dy > max_d * max_d) continue;
        }

        if (is_cyl) {
            add_cylinder(center, static_cast<float>(rad_m), static_cast<float>(height_m * 0.5), loaded);
        } else {
            float yaw_rad = static_cast<float>(yaw_deg) * (PI_F / 180.0f);
            add_oriented_box(center, he, yaw_rad, loaded);
        }
        loaded++;
    }
    return loaded > 0u;
}

void CollisionWorld::ingest_triangles(const float* xyz9, uint32_t tri_count) {
    terrain_tris.reserve(terrain_tris.size() + tri_count);
    for (uint32_t t = 0u; t < tri_count; ++t) {
        const float* p = xyz9 + static_cast<size_t>(t) * 9u;
        Vec3f v0{p[0], p[1], p[2]};
        Vec3f v1{p[3], p[4], p[5]};
        Vec3f v2{p[6], p[7], p[8]};
        Vec3f n = cross3(v1 - v0, v2 - v0);
        float len2 = length_sq3(n);
        if (len2 <= 1e-12f) continue;
        float invl = 1.0f / std::sqrt(len2);
        TerrainTri tri{};
        tri.v0 = v0; tri.v1 = v1; tri.v2 = v2;
        tri.normal = {n.x * invl, n.y * invl, n.z * invl};
        tri.min_x = std::min({v0.x, v1.x, v2.x});
        tri.max_x = std::max({v0.x, v1.x, v2.x});
        tri.min_y = std::min({v0.y, v1.y, v2.y});
        tri.max_y = std::max({v0.y, v1.y, v2.y});
        tri.min_z = std::min({v0.z, v1.z, v2.z});
        tri.max_z = std::max({v0.z, v1.z, v2.z});
        terrain_tris.push_back(tri);
    }
    if (!terrain_tris.empty()) has_terrain_mesh = true;
}

bool CollisionWorld::load_vgm_bubble(const std::string& vgm_path,
                                     const Vec3f& center_zup,
                                     float bubble_radius_m,
                                     uint32_t max_lod) {
    int fd = ::open(vgm_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 48) {
        ::close(fd);
        return false;
    }
    const size_t flen = static_cast<size_t>(st.st_size);
    void* ptr = ::mmap(nullptr, flen, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (ptr == MAP_FAILED) return false;

    const uint8_t* base = static_cast<const uint8_t*>(ptr);
    bool is_vgm3 = (std::memcmp(base, "VGM3", 4) == 0);
    bool is_vgm2 = (std::memcmp(base, "VGM2", 4) == 0);
    if (!is_vgm2 && !is_vgm3) {
        ::munmap(ptr, flen);
        return false;
    }

    uint32_t n_cl = 0u;
    double ox = 0.0, oy = 0.0, oz = 0.0, step_m = 0.0;
    std::memcpy(&n_cl, base + 4, 4);
    std::memcpy(&ox, base + 16, 8);
    std::memcpy(&oy, base + 24, 8);
    std::memcpy(&oz, base + 32, 8);
    std::memcpy(&step_m, base + 40, 8);

    const uint64_t min_cl_bytes = is_vgm3 ? 87ull : 83ull;
    if (!std::isfinite(step_m) || step_m <= 0.0 ||
        static_cast<uint64_t>(n_cl) > static_cast<uint64_t>(flen - 48u) / min_cl_bytes) {
        ::munmap(ptr, flen);
        return false;
    }

    const float b_min_x = center_zup.x - bubble_radius_m;
    const float b_max_x = center_zup.x + bubble_radius_m;
    const float b_min_y = center_zup.y - bubble_radius_m;
    const float b_max_y = center_zup.y + bubble_radius_m;

    std::vector<Vec3f> verts_scratch;
    size_t pos = 48u;
    uint32_t clusters_loaded = 0u;

    for (uint32_t i = 0u; i < n_cl; ++i) {
        if (pos + 83u > flen) break;
        const uint8_t* h = base + pos;
        uint32_t lv = 0u, nt_cl = 0u;
        float o_s[4] = {};
        std::memcpy(&lv, h + 4, 4);
        std::memcpy(&nt_cl, h + 20, 4);
        std::memcpy(o_s, h + 48, 16);

        uint64_t p_off = static_cast<uint64_t>(pos) + 83ull;
        uint64_t p_bytes = 0ull;
        uint32_t nv_cl = 0u;

        if (!is_vgm3) {
            p_bytes = static_cast<uint64_t>(nt_cl) * 42ull;
            if (p_bytes > flen || p_off > flen - p_bytes) break;
        } else {
            if (p_off + 4ull > flen) break;
            std::memcpy(&nv_cl, base + p_off, 4);
            if (nt_cl > 0u && nv_cl == 0u) break;
            uint64_t idx_elem = (nv_cl <= 65535u) ? 2ull : 4ull;
            uint64_t vert_bytes = static_cast<uint64_t>(nv_cl) * 14ull;
            uint64_t idx_bytes = static_cast<uint64_t>(nt_cl) * 3ull * idx_elem;
            p_bytes = 4ull + vert_bytes + idx_bytes;
            if (vert_bytes > flen || idx_bytes > flen || p_bytes > flen || p_off > flen - p_bytes) break;
        }

        // Select LOD <= max_lod overlapping the horizontal bubble region
        if (lv <= max_lod && nt_cl > 0u) {
            float dx = o_s[0] - center_zup.x;
            float dy = o_s[1] - center_zup.y;
            float rr = bubble_radius_m + o_s[3];
            if (dx * dx + dy * dy <= rr * rr) {
                auto emit_tri = [&](const Vec3f& v0, const Vec3f& v1, const Vec3f& v2) {
                    float tmin_x = std::min({v0.x, v1.x, v2.x});
                    float tmax_x = std::max({v0.x, v1.x, v2.x});
                    float tmin_y = std::min({v0.y, v1.y, v2.y});
                    float tmax_y = std::max({v0.y, v1.y, v2.y});
                    if (tmax_x < b_min_x || tmin_x > b_max_x || tmax_y < b_min_y || tmin_y > b_max_y) return;
                    Vec3f n = cross3(v1 - v0, v2 - v0);
                    float len2 = length_sq3(n);
                    if (len2 <= 1e-12f) return;
                    float invl = 1.0f / std::sqrt(len2);
                    TerrainTri tri{};
                    tri.v0 = v0; tri.v1 = v1; tri.v2 = v2;
                    tri.normal = {n.x * invl, n.y * invl, n.z * invl};
                    tri.min_x = tmin_x; tri.max_x = tmax_x;
                    tri.min_y = tmin_y; tri.max_y = tmax_y;
                    tri.min_z = std::min({v0.z, v1.z, v2.z});
                    tri.max_z = std::max({v0.z, v1.z, v2.z});
                    terrain_tris.push_back(tri);
                };

                const uint8_t* raw = base + p_off;
                if (is_vgm3) {
                    verts_scratch.resize(nv_cl);
                    const uint8_t* vb = raw + 4u;
                    for (uint32_t vi = 0u; vi < nv_cl; ++vi) {
                        const uint8_t* p = vb + static_cast<size_t>(vi) * 14u;
                        int16_t qx = 0, qy = 0, qz = 0;
                        std::memcpy(&qx, p + 0, 2);
                        std::memcpy(&qy, p + 2, 2);
                        std::memcpy(&qz, p + 4, 2);
                        verts_scratch[vi] = {
                            static_cast<float>(ox + static_cast<double>(qx) * step_m),
                            static_cast<float>(oy + static_cast<double>(qy) * step_m),
                            static_cast<float>(oz + static_cast<double>(qz) * step_m),
                        };
                    }
                    const uint8_t* idx_ptr = vb + static_cast<size_t>(nv_cl) * 14u;
                    if (nv_cl <= 65535u) {
                        for (uint32_t t = 0u; t < nt_cl; ++t) {
                            uint16_t ix[3];
                            std::memcpy(ix, idx_ptr + static_cast<size_t>(t) * 6u, 6);
                            if (ix[0] < nv_cl && ix[1] < nv_cl && ix[2] < nv_cl) {
                                emit_tri(verts_scratch[ix[0]], verts_scratch[ix[1]], verts_scratch[ix[2]]);
                            }
                        }
                    } else {
                        for (uint32_t t = 0u; t < nt_cl; ++t) {
                            uint32_t ix[3];
                            std::memcpy(ix, idx_ptr + static_cast<size_t>(t) * 12u, 12);
                            if (ix[0] < nv_cl && ix[1] < nv_cl && ix[2] < nv_cl) {
                                emit_tri(verts_scratch[ix[0]], verts_scratch[ix[1]], verts_scratch[ix[2]]);
                            }
                        }
                    }
                } else {
                    for (uint32_t t = 0u; t < nt_cl; ++t) {
                        Vec3f tri_v[3];
                        for (int c = 0; c < 3; ++c) {
                            const uint8_t* p = raw + (static_cast<size_t>(t) * 3u + static_cast<size_t>(c)) * 14u;
                            int16_t qx = 0, qy = 0, qz = 0;
                            std::memcpy(&qx, p + 0, 2);
                            std::memcpy(&qy, p + 2, 2);
                            std::memcpy(&qz, p + 4, 2);
                            tri_v[c] = {
                                static_cast<float>(ox + static_cast<double>(qx) * step_m),
                                static_cast<float>(oy + static_cast<double>(qy) * step_m),
                                static_cast<float>(oz + static_cast<double>(qz) * step_m),
                            };
                        }
                        emit_tri(tri_v[0], tri_v[1], tri_v[2]);
                    }
                }
                clusters_loaded++;
            }
        }
        pos = static_cast<size_t>(p_off + p_bytes);
    }

    ::munmap(ptr, flen);
    if (!terrain_tris.empty()) has_terrain_mesh = true;
    return clusters_loaded > 0u && !terrain_tris.empty();
}

void CollisionWorld::build_prim_csr_(float prim_cell_m) {
    // 1) Build flat 2D CSR grid over analytical Layer 2/3 primitives
    p_cell_off_.clear();
    p_cell_items_.clear();
    p_grid_w_ = p_grid_h_ = 0u;

    if (!boxes.empty() || !cylinders.empty()) {
        float mn_x = 1e30f, mn_y = 1e30f, mx_x = -1e30f, mx_y = -1e30f;
        for (const auto& b : boxes) {
            mn_x = std::min(mn_x, b.bmin[0]); mx_x = std::max(mx_x, b.bmax[0]);
            mn_y = std::min(mn_y, b.bmin[1]); mx_y = std::max(mx_y, b.bmax[1]);
        }
        for (const auto& c : cylinders) {
            mn_x = std::min(mn_x, c.bmin[0]); mx_x = std::max(mx_x, c.bmax[0]);
            mn_y = std::min(mn_y, c.bmin[1]); mx_y = std::max(mx_y, c.bmax[1]);
        }
        float cell = std::max(prim_cell_m, 0.5f);
        p_min_x_ = mn_x - cell;
        p_min_y_ = mn_y - cell;
        p_inv_cell_ = 1.0f / cell;
        p_grid_w_ = std::clamp(static_cast<uint32_t>(std::ceil((mx_x - p_min_x_ + cell) * p_inv_cell_)), 1u, 256u);
        p_grid_h_ = std::clamp(static_cast<uint32_t>(std::ceil((mx_y - p_min_y_ + cell) * p_inv_cell_)), 1u, 256u);
        // Recompute inv_cell if clamped
        if (p_grid_w_ == 256u || p_grid_h_ == 256u) {
            float span = std::max(mx_x - p_min_x_ + cell, mx_y - p_min_y_ + cell);
            cell = std::max(cell, span / 255.0f);
            p_inv_cell_ = 1.0f / cell;
            p_grid_w_ = std::clamp(static_cast<uint32_t>(std::ceil((mx_x - p_min_x_ + cell) * p_inv_cell_)), 1u, 256u);
            p_grid_h_ = std::clamp(static_cast<uint32_t>(std::ceil((mx_y - p_min_y_ + cell) * p_inv_cell_)), 1u, 256u);
        }

        const uint32_t n_cells = p_grid_w_ * p_grid_h_;
        std::vector<uint32_t> counts(n_cells, 0u);

        auto cell_range = [&](const float bmin[3], const float bmax[3],
                              uint32_t& x0, uint32_t& x1, uint32_t& y0, uint32_t& y1) {
            int ix0 = static_cast<int>(std::floor((bmin[0] - p_min_x_) * p_inv_cell_));
            int ix1 = static_cast<int>(std::floor((bmax[0] - p_min_x_) * p_inv_cell_));
            int iy0 = static_cast<int>(std::floor((bmin[1] - p_min_y_) * p_inv_cell_));
            int iy1 = static_cast<int>(std::floor((bmax[1] - p_min_y_) * p_inv_cell_));
            x0 = static_cast<uint32_t>(std::clamp(ix0, 0, static_cast<int>(p_grid_w_) - 1));
            x1 = static_cast<uint32_t>(std::clamp(ix1, 0, static_cast<int>(p_grid_w_) - 1));
            y0 = static_cast<uint32_t>(std::clamp(iy0, 0, static_cast<int>(p_grid_h_) - 1));
            y1 = static_cast<uint32_t>(std::clamp(iy1, 0, static_cast<int>(p_grid_h_) - 1));
        };

        for (size_t i = 0; i < boxes.size(); ++i) {
            uint32_t x0, x1, y0, y1;
            cell_range(boxes[i].bmin, boxes[i].bmax, x0, x1, y0, y1);
            for (uint32_t y = y0; y <= y1; ++y)
                for (uint32_t x = x0; x <= x1; ++x)
                    counts[y * p_grid_w_ + x]++;
        }
        for (size_t i = 0; i < cylinders.size(); ++i) {
            uint32_t x0, x1, y0, y1;
            cell_range(cylinders[i].bmin, cylinders[i].bmax, x0, x1, y0, y1);
            for (uint32_t y = y0; y <= y1; ++y)
                for (uint32_t x = x0; x <= x1; ++x)
                    counts[y * p_grid_w_ + x]++;
        }

        p_cell_off_.assign(n_cells + 1u, 0u);
        for (uint32_t c = 0u; c < n_cells; ++c) p_cell_off_[c + 1u] = p_cell_off_[c] + counts[c];
        p_cell_items_.resize(p_cell_off_[n_cells]);
        std::vector<uint32_t> cur = p_cell_off_;

        for (size_t i = 0; i < boxes.size(); ++i) {
            uint32_t x0, x1, y0, y1;
            cell_range(boxes[i].bmin, boxes[i].bmax, x0, x1, y0, y1);
            for (uint32_t y = y0; y <= y1; ++y)
                for (uint32_t x = x0; x <= x1; ++x)
                    p_cell_items_[cur[y * p_grid_w_ + x]++] = static_cast<uint32_t>(i);
        }
        for (size_t i = 0; i < cylinders.size(); ++i) {
            uint32_t x0, x1, y0, y1;
            cell_range(cylinders[i].bmin, cylinders[i].bmax, x0, x1, y0, y1);
            for (uint32_t y = y0; y <= y1; ++y)
                for (uint32_t x = x0; x <= x1; ++x)
                    p_cell_items_[cur[y * p_grid_w_ + x]++] = static_cast<uint32_t>(i) | PRIM_CYL_BIT;
        }
    }
}

void CollisionWorld::build_mipmaps_() noexcept {
    mip1_vec_.clear();
    mip2_vec_.clear();
    mip1_ptr_ = nullptr;
    mip2_ptr_ = nullptr;
    mip1_w_ = mip1_h_ = 0u;
    mip2_w_ = mip2_h_ = 0u;
    if (!hf_ptr_ || hf_w_ < 2u || hf_h_ < 2u) return;

    mip1_w_ = (hf_w_ + 3u) >> 2u;
    mip1_h_ = (hf_h_ + 3u) >> 2u;
    mip1_vec_.assign(static_cast<size_t>(mip1_w_) * mip1_h_, ZMinMax{1e30f, -1e30f});
    for (uint32_t by = 0u; by < mip1_h_; ++by) {
        const uint32_t y0 = by << 2u;
        const uint32_t y1 = std::min(y0 + 5u, hf_h_);
        for (uint32_t bx = 0u; bx < mip1_w_; ++bx) {
            const uint32_t x0 = bx << 2u;
            const uint32_t x1 = std::min(x0 + 5u, hf_w_);
            float zmn = 1e30f, zmx = -1e30f;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const HeightTexel& tx = hf_ptr_[static_cast<size_t>(y) * hf_w_ + x];
                    if ((tx.flags & HF_VALID) != 0u) {
                        if (tx.z < zmn) zmn = tx.z;
                        if (tx.z > zmx) zmx = tx.z;
                    }
                }
            }
            if (zmn > zmx) { zmn = default_ground_z; zmx = default_ground_z; }
            mip1_vec_[static_cast<size_t>(by) * mip1_w_ + bx] = ZMinMax{zmn, zmx};
        }
    }
    mip1_ptr_ = mip1_vec_.data();

    mip2_w_ = (mip1_w_ + 3u) >> 2u;
    mip2_h_ = (mip1_h_ + 3u) >> 2u;
    mip2_vec_.assign(static_cast<size_t>(mip2_w_) * mip2_h_, ZMinMax{1e30f, -1e30f});
    for (uint32_t cy = 0u; cy < mip2_h_; ++cy) {
        const uint32_t y0 = cy << 2u;
        const uint32_t y1 = std::min(y0 + 4u, mip1_h_);
        for (uint32_t cx = 0u; cx < mip2_w_; ++cx) {
            const uint32_t x0 = cx << 2u;
            const uint32_t x1 = std::min(x0 + 4u, mip1_w_);
            float zmn = 1e30f, zmx = -1e30f;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const ZMinMax& m = mip1_vec_[static_cast<size_t>(y) * mip1_w_ + x];
                    if (m.z_min < zmn) zmn = m.z_min;
                    if (m.z_max > zmx) zmx = m.z_max;
                }
            }
            mip2_vec_[static_cast<size_t>(cy) * mip2_w_ + cx] = ZMinMax{zmn, zmx};
        }
    }
    mip2_ptr_ = mip2_vec_.data();
}

void CollisionWorld::build_tri_csr_(float tri_cell_m,
                                    float* out_mn_x, float* out_mn_y,
                                    float* out_mx_x, float* out_mx_y,
                                    bool update_default_z) {
    t_cell_off_.clear();
    t_cell_items_.clear();
    t_cell_median_z_.clear();
    t_cell_has_z_.clear();
    t_grid_w_ = t_grid_h_ = 0u;

    if (terrain_tris.empty()) return;

    float mn_x = 1e30f, mn_y = 1e30f, mx_x = -1e30f, mx_y = -1e30f;
    double z_sum = 0.0;
    for (const auto& t : terrain_tris) {
        mn_x = std::min(mn_x, t.min_x); mx_x = std::max(mx_x, t.max_x);
        mn_y = std::min(mn_y, t.min_y); mx_y = std::max(mx_y, t.max_y);
        z_sum += static_cast<double>(t.v0.z + t.v1.z + t.v2.z) * (1.0 / 3.0);
    }
    if (update_default_z) {
        default_ground_z = static_cast<float>(z_sum / static_cast<double>(terrain_tris.size()));
    }
    if (out_mn_x) *out_mn_x = mn_x;
    if (out_mn_y) *out_mn_y = mn_y;
    if (out_mx_x) *out_mx_x = mx_x;
    if (out_mx_y) *out_mx_y = mx_y;

    float cell = std::max(tri_cell_m, 0.25f);
    t_min_x_ = mn_x - 0.5f * cell;
    t_min_y_ = mn_y - 0.5f * cell;
    t_inv_cell_ = 1.0f / cell;
    float span_x = mx_x - t_min_x_ + cell;
    float span_y = mx_y - t_min_y_ + cell;
    if (span_x * t_inv_cell_ > 512.0f || span_y * t_inv_cell_ > 512.0f) {
        cell = std::max(span_x, span_y) / 511.0f;
        t_inv_cell_ = 1.0f / cell;
    }
    t_grid_w_ = std::clamp(static_cast<uint32_t>(std::ceil(span_x * t_inv_cell_)), 1u, 512u);
    t_grid_h_ = std::clamp(static_cast<uint32_t>(std::ceil(span_y * t_inv_cell_)), 1u, 512u);

    const uint32_t n_cells = t_grid_w_ * t_grid_h_;
    std::vector<uint32_t> counts(n_cells, 0u);

    auto tri_range = [&](const TerrainTri& t, uint32_t& x0, uint32_t& x1, uint32_t& y0, uint32_t& y1) {
        int ix0 = static_cast<int>(std::floor((t.min_x - t_min_x_) * t_inv_cell_));
        int ix1 = static_cast<int>(std::floor((t.max_x - t_min_x_) * t_inv_cell_));
        int iy0 = static_cast<int>(std::floor((t.min_y - t_min_y_) * t_inv_cell_));
        int iy1 = static_cast<int>(std::floor((t.max_y - t_min_y_) * t_inv_cell_));
        x0 = static_cast<uint32_t>(std::clamp(ix0, 0, static_cast<int>(t_grid_w_) - 1));
        x1 = static_cast<uint32_t>(std::clamp(ix1, 0, static_cast<int>(t_grid_w_) - 1));
        y0 = static_cast<uint32_t>(std::clamp(iy0, 0, static_cast<int>(t_grid_h_) - 1));
        y1 = static_cast<uint32_t>(std::clamp(iy1, 0, static_cast<int>(t_grid_h_) - 1));
    };

    for (size_t i = 0; i < terrain_tris.size(); ++i) {
        uint32_t x0, x1, y0, y1;
        tri_range(terrain_tris[i], x0, x1, y0, y1);
        for (uint32_t y = y0; y <= y1; ++y)
            for (uint32_t x = x0; x <= x1; ++x)
                counts[y * t_grid_w_ + x]++;
    }

    t_cell_off_.assign(n_cells + 1u, 0u);
    for (uint32_t c = 0u; c < n_cells; ++c) t_cell_off_[c + 1u] = t_cell_off_[c] + counts[c];
    t_cell_items_.resize(t_cell_off_[n_cells]);
    std::vector<uint32_t> cur = t_cell_off_;

    t_cell_median_z_.assign(n_cells, default_ground_z);
    t_cell_has_z_.assign(n_cells, 0u);

    for (size_t i = 0; i < terrain_tris.size(); ++i) {
        uint32_t x0, x1, y0, y1;
        tri_range(terrain_tris[i], x0, x1, y0, y1);
        float cz = (terrain_tris[i].v0.z + terrain_tris[i].v1.z + terrain_tris[i].v2.z) * (1.0f / 3.0f);
        bool up = terrain_tris[i].normal.z > 0.2f;
        for (uint32_t y = y0; y <= y1; ++y) {
            for (uint32_t x = x0; x <= x1; ++x) {
                uint32_t cid = y * t_grid_w_ + x;
                t_cell_items_[cur[cid]++] = static_cast<uint32_t>(i);
                if (up) {
                    if (!t_cell_has_z_[cid]) {
                        t_cell_median_z_[cid] = cz;
                        t_cell_has_z_[cid] = 1u;
                    } else {
                        t_cell_median_z_[cid] = 0.5f * (t_cell_median_z_[cid] + cz);
                    }
                }
            }
        }
    }
}

void CollisionWorld::build_accel(float prim_cell_m, float tri_cell_m) {
    build_prim_csr_(prim_cell_m);

    // 2) Build flat 2D CSR grid over Layer 1 terrain triangles
    float mn_x = 0.0f, mn_y = 0.0f, mx_x = 0.0f, mx_y = 0.0f;
    build_tri_csr_(tri_cell_m, &mn_x, &mn_y, &mx_x, &mx_y, true);

    if (!terrain_tris.empty() && t_grid_w_ > 0u && t_grid_h_ > 0u) {
        // 3) Bake compact 8-byte/sample L2-cache-resident height+normal field (0.5 m spacing)
        //    Marks any cell with ceilings above lowest floor or vertical multi-floor separation > 1.5m
        //    as HF_MULTILAYER so caves/overhangs automatically execute exact CSR triangle lookup!
        float hf_cell = 0.5f;
        hf_min_x_ = mn_x;
        hf_min_y_ = mn_y;
        float hspan_x = std::max(mx_x - mn_x, hf_cell);
        float hspan_y = std::max(mx_y - mn_y, hf_cell);
        if (hspan_x / hf_cell > 512.0f || hspan_y / hf_cell > 512.0f) {
            hf_cell = std::max(hspan_x, hspan_y) / 511.0f;
        }
        hf_inv_cell_ = 1.0f / hf_cell;
        hf_w_ = std::clamp(static_cast<uint32_t>(std::ceil(hspan_x * hf_inv_cell_)) + 1u, 2u, 513u);
        hf_h_ = std::clamp(static_cast<uint32_t>(std::ceil(hspan_y * hf_inv_cell_)) + 1u, 2u, 513u);
        hf_texels_.assign(static_cast<size_t>(hf_w_) * static_cast<size_t>(hf_h_), HeightTexel{});

        hf_multilayer_count_ = 0u;
        for (uint32_t y = 0u; y < hf_h_; ++y) {
            float wy = hf_min_y_ + static_cast<float>(y) * hf_cell;
            for (uint32_t x = 0u; x < hf_w_; ++x) {
                float wx = hf_min_x_ + static_cast<float>(x) * hf_cell;
                // Elevation-independent column scan over CSR triangles at (wx, wy)
                int ix = static_cast<int>(std::floor((wx - t_min_x_) * t_inv_cell_));
                int iy = static_cast<int>(std::floor((wy - t_min_y_) * t_inv_cell_));
                HeightTexel tx{};
                if (ix >= 0 && ix < static_cast<int>(t_grid_w_) && iy >= 0 && iy < static_cast<int>(t_grid_h_)) {
                    const uint32_t cid = static_cast<uint32_t>(iy) * t_grid_w_ + static_cast<uint32_t>(ix);
                    const uint32_t tb = t_cell_off_[cid];
                    const uint32_t te = t_cell_off_[cid + 1u];
                    float max_floor_z = -1e30f;
                    float min_floor_z =  1e30f;
                    Vec3f best_floor_n = {0.0f, 0.0f, 1.0f};
                    bool  found_floor = false;
                    float max_ceil_z  = -1e30f;
                    bool  found_ceil  = false;

                    for (uint32_t k = tb; k < te; ++k) {
                        const TerrainTri& tr = terrain_tris[t_cell_items_[k]];
                        if (wx < tr.min_x - 1e-4f || wx > tr.max_x + 1e-4f ||
                            wy < tr.min_y - 1e-4f || wy > tr.max_y + 1e-4f) {
                            continue;
                        }
                        const float d0x = tr.v1.x - tr.v0.x, d0y = tr.v1.y - tr.v0.y;
                        const float d1x = tr.v2.x - tr.v0.x, d1y = tr.v2.y - tr.v0.y;
                        const float denom = d0x * d1y - d0y * d1x;
                        if (std::fabs(denom) <= 1e-10f) continue;
                        const float px = wx - tr.v0.x, py = wy - tr.v0.y;
                        const float inv_d = 1.0f / denom;
                        const float u = (px * d1y - py * d1x) * inv_d;
                        if (u < -1e-4f || u > 1.0001f) continue;
                        const float v = (d0x * py - d0y * px) * inv_d;
                        if (v < -1e-4f || (u + v) > 1.0001f) continue;
                        const float w = 1.0f - u - v;
                        const float hz = w * tr.v0.z + u * tr.v1.z + v * tr.v2.z;

                        if (tr.normal.z > 0.15f) {
                            if (hz > max_floor_z) {
                                max_floor_z = hz;
                                best_floor_n = tr.normal;
                            }
                            if (hz < min_floor_z) min_floor_z = hz;
                            found_floor = true;
                        } else if (tr.normal.z < -0.15f) {
                            if (hz > max_ceil_z) max_ceil_z = hz;
                            found_ceil = true;
                        }
                    }

                    if (found_floor) {
                        tx.z = max_floor_z;
                        tx.nx = static_cast<int8_t>(clampf(std::round(best_floor_n.x * 127.0f), -127.0f, 127.0f));
                        tx.ny = static_cast<int8_t>(clampf(std::round(best_floor_n.y * 127.0f), -127.0f, 127.0f));
                        tx.nz = static_cast<int8_t>(clampf(std::round(best_floor_n.z * 127.0f), -127.0f, 127.0f));
                        tx.flags = HF_VALID;
                        if (best_floor_n.z < walkable_cos_slope) tx.flags |= HF_SCARP;
                        const bool has_overhang_ceil = found_ceil && (max_ceil_z > min_floor_z + 0.1f);
                        const bool has_dual_floor    = (max_floor_z - min_floor_z) > 1.5f;
                        if (has_overhang_ceil || has_dual_floor) {
                            tx.flags |= HF_MULTILAYER;
                            hf_multilayer_count_++;
                        }
                    }
                }
                hf_texels_[static_cast<size_t>(y) * hf_w_ + x] = tx;
            }
        }
        hf_ptr_ = hf_texels_.data();
        build_mipmaps_();
    }
}

GroundHit CollisionWorld::query_ground_exact_csr(float x, float y, float ref_z, float step_up_max) const noexcept {
    GroundHit out{};
    out.z = default_ground_z;
    if (!has_terrain_mesh || t_grid_w_ == 0u || t_grid_h_ == 0u) {
        out.valid = true;
        return out;
    }

    int ix = static_cast<int>(std::floor((x - t_min_x_) * t_inv_cell_));
    int iy = static_cast<int>(std::floor((y - t_min_y_) * t_inv_cell_));
    if (ix < 0 || ix >= static_cast<int>(t_grid_w_) || iy < 0 || iy >= static_cast<int>(t_grid_h_)) {
        out.valid = false;
        return out;
    }

    const uint32_t cid = static_cast<uint32_t>(iy) * t_grid_w_ + static_cast<uint32_t>(ix);
    const uint32_t b = t_cell_off_[cid];
    const uint32_t e = t_cell_off_[cid + 1u];

    float best_floor_z = -1e30f;
    Vec3f best_floor_n = {0.0f, 0.0f, 1.0f};
    bool  found_floor  = false;
    float best_any_z   = -1e30f;
    Vec3f best_any_n   = {0.0f, 0.0f, 1.0f};
    bool  found_any    = false;
    float best_ceil_z  = 1e30f;
    bool  found_ceil   = false;

    const float max_allowed_z = ref_z + step_up_max;

    for (uint32_t k = b; k < e; ++k) {
        const TerrainTri& tr = terrain_tris[t_cell_items_[k]];
        if (x < tr.min_x - 1e-4f || x > tr.max_x + 1e-4f ||
            y < tr.min_y - 1e-4f || y > tr.max_y + 1e-4f) {
            continue;
        }
        // Exact 2D barycentric test in XY plane
        float d0x = tr.v1.x - tr.v0.x, d0y = tr.v1.y - tr.v0.y;
        float d1x = tr.v2.x - tr.v0.x, d1y = tr.v2.y - tr.v0.y;
        float denom = d0x * d1y - d0y * d1x;
        if (std::fabs(denom) <= 1e-10f) continue;

        float px = x - tr.v0.x, py = y - tr.v0.y;
        float inv_d = 1.0f / denom;
        float u = (px * d1y - py * d1x) * inv_d;
        if (u < -1e-4f || u > 1.0001f) continue;
        float v = (d0x * py - d0y * px) * inv_d;
        if (v < -1e-4f || (u + v) > 1.0001f) continue;

        float w = 1.0f - u - v;
        float hz = w * tr.v0.z + u * tr.v1.z + v * tr.v2.z;

        if (tr.normal.z > 0.15f) {
            if (hz <= max_allowed_z && hz > best_floor_z) {
                best_floor_z = hz;
                best_floor_n = tr.normal;
                found_floor = true;
            }
            if (!found_any || std::fabs(hz - ref_z) < std::fabs(best_any_z - ref_z)) {
                best_any_z = hz;
                best_any_n = tr.normal;
                found_any = true;
            }
        } else if (tr.normal.z < -0.15f) {
            if (hz > ref_z + 0.1f && hz < best_ceil_z) {
                best_ceil_z = hz;
                found_ceil = true;
            }
        }
    }

    if (found_floor) {
        out.valid = true;
        out.z = best_floor_z;
        out.normal = best_floor_n;
        out.on_scarp = (best_floor_n.z < walkable_cos_slope);
    } else if (found_any) {
        out.valid = true;
        out.z = best_any_z;
        out.normal = best_any_n;
        out.on_scarp = (best_any_n.z < walkable_cos_slope);
    } else if (t_cell_has_z_[cid]) {
        out.valid = true;
        out.z = t_cell_median_z_[cid];
        out.normal = {0.0f, 0.0f, 1.0f};
    } else {
        out.valid = false;
    }

    if (found_ceil) {
        out.has_ceil = true;
        out.ceil_z = best_ceil_z;
    }
    return out;
}

bool CollisionWorld::resolve_sphere_obb(const OrientedBox& b, Vec3f& pos, float r, Vec3f& out_n) noexcept {
    if (pos.x + r < b.bmin[0] || pos.x - r > b.bmax[0] ||
        pos.y + r < b.bmin[1] || pos.y - r > b.bmax[1] ||
        pos.z + r < b.bmin[2] || pos.z - r > b.bmax[2]) {
        return false;
    }

    float dx = pos.x - b.center.x;
    float dy = pos.y - b.center.y;
    float dz = pos.z - b.center.z;

    // World -> local box coordinates
    float lx =  dx * b.cos_yaw + dy * b.sin_yaw;
    float ly = -dx * b.sin_yaw + dy * b.cos_yaw;
    float lz =  dz;

    float qx = clampf(lx, -b.half_extents.x, b.half_extents.x);
    float qy = clampf(ly, -b.half_extents.y, b.half_extents.y);
    float qz = clampf(lz, -b.half_extents.z, b.half_extents.z);

    float vx = lx - qx;
    float vy = ly - qy;
    float vz = lz - qz;
    float d2 = vx * vx + vy * vy + vz * vz;

    if (d2 >= r * r) return false;

    float lnx = 0.0f, lny = 0.0f, lnz = 0.0f;
    float pen = 0.0f;
    if (d2 > 1e-12f) {
        float dist = std::sqrt(d2);
        float invd = 1.0f / dist;
        lnx = vx * invd;
        lny = vy * invd;
        lnz = vz * invd;
        pen = r - dist;
    } else {
        // Sphere center inside OBB: prefer horizontal wall escape (X/Y) unless Z is strictly much closer
        float px = b.half_extents.x - std::fabs(lx);
        float py = b.half_extents.y - std::fabs(ly);
        float pz = b.half_extents.z - std::fabs(lz);
        if (px <= py && px <= pz * 2.0f) {
            lnx = (lx >= 0.0f) ? 1.0f : -1.0f;
            pen = px + r;
        } else if (py <= pz * 2.0f) {
            lny = (ly >= 0.0f) ? 1.0f : -1.0f;
            pen = py + r;
        } else {
            lnz = (lz >= 0.0f) ? 1.0f : -1.0f;
            pen = pz + r;
        }
    }

    // Local -> world normal
    out_n.x = lnx * b.cos_yaw - lny * b.sin_yaw;
    out_n.y = lnx * b.sin_yaw + lny * b.cos_yaw;
    out_n.z = lnz;

    pos.x += out_n.x * pen;
    pos.y += out_n.y * pen;
    pos.z += out_n.z * pen;
    return true;
}

bool CollisionWorld::resolve_sphere_cyl(const CylinderCollider& c, Vec3f& pos, float r, Vec3f& out_n) noexcept {
    if (pos.x + r < c.bmin[0] || pos.x - r > c.bmax[0] ||
        pos.y + r < c.bmin[1] || pos.y - r > c.bmax[1] ||
        pos.z + r < c.bmin[2] || pos.z - r > c.bmax[2]) {
        return false;
    }

    float dx = pos.x - c.center.x;
    float dy = pos.y - c.center.y;
    float dz = pos.z - c.center.z;

    float qz = clampf(dz, -c.half_height, c.half_height);
    float rho2 = dx * dx + dy * dy;
    float rho = std::sqrt(rho2);

    float qx = dx, qy = dy;
    if (rho > c.radius) {
        float s = c.radius / rho;
        qx *= s;
        qy *= s;
    }

    float vx = dx - qx;
    float vy = dy - qy;
    float vz = dz - qz;
    float d2 = vx * vx + vy * vy + vz * vz;
    if (d2 >= r * r) return false;

    float pen = 0.0f;
    if (d2 > 1e-12f) {
        float dist = std::sqrt(d2);
        float invd = 1.0f / dist;
        out_n = {vx * invd, vy * invd, vz * invd};
        pen = r - dist;
    } else {
        // Inside cylinder: push radially out
        if (rho > 1e-6f) {
            float invr = 1.0f / rho;
            out_n = {dx * invr, dy * invr, 0.0f};
        } else {
            out_n = {1.0f, 0.0f, 0.0f};
        }
        pen = (c.radius - rho) + r;
    }

    pos.x += out_n.x * pen;
    pos.y += out_n.y * pen;
    pos.z += out_n.z * pen;
    return true;
}

uint32_t CollisionWorld::resolve_sphere_primitives(Vec3f& pos, float radius, Vec3f* out_last_normal) const noexcept {
    if (p_grid_w_ == 0u || p_grid_h_ == 0u) return 0u;
    int ix0 = static_cast<int>(std::floor((pos.x - radius - p_min_x_) * p_inv_cell_));
    int ix1 = static_cast<int>(std::floor((pos.x + radius - p_min_x_) * p_inv_cell_));
    int iy0 = static_cast<int>(std::floor((pos.y - radius - p_min_y_) * p_inv_cell_));
    int iy1 = static_cast<int>(std::floor((pos.y + radius - p_min_y_) * p_inv_cell_));
    if (ix1 < 0 || ix0 >= static_cast<int>(p_grid_w_) || iy1 < 0 || iy0 >= static_cast<int>(p_grid_h_)) {
        return 0u;
    }
    uint32_t x0 = static_cast<uint32_t>(std::max(ix0, 0));
    uint32_t x1 = static_cast<uint32_t>(std::min(ix1, static_cast<int>(p_grid_w_) - 1));
    uint32_t y0 = static_cast<uint32_t>(std::max(iy0, 0));
    uint32_t y1 = static_cast<uint32_t>(std::min(iy1, static_cast<int>(p_grid_h_) - 1));

    // Tiny stack-allocated dedup list (zero heap alloc!) for primitives straddling cell borders
    uint32_t seen[32];
    uint32_t seen_n = 0u;
    uint32_t hits = 0u;
    Vec3f last_n{0.0f, 0.0f, 1.0f};

    for (uint32_t y = y0; y <= y1; ++y) {
        for (uint32_t x = x0; x <= x1; ++x) {
            uint32_t cid = y * p_grid_w_ + x;
            uint32_t b = p_cell_off_[cid];
            uint32_t e = p_cell_off_[cid + 1u];
            for (uint32_t k = b; k < e; ++k) {
                uint32_t code = p_cell_items_[k];
                bool dup = false;
                for (uint32_t s = 0u; s < seen_n; ++s) {
                    if (seen[s] == code) { dup = true; break; }
                }
                if (dup) continue;
                if (seen_n < 32u) seen[seen_n++] = code;

                Vec3f n{};
                bool hit = false;
                if ((code & PRIM_CYL_BIT) != 0u) {
                    hit = resolve_sphere_cyl(cylinders[code & ~PRIM_CYL_BIT], pos, radius, n);
                } else {
                    hit = resolve_sphere_obb(boxes[code], pos, radius, n);
                }
                if (hit) {
                    hits++;
                    last_n = n;
                }
            }
        }
    }
    if (hits > 0u && out_last_normal) *out_last_normal = last_n;
    return hits;
}

bool CollisionWorld::is_point_blocked_2d(float x, float y, float z, float clearance_r, float height_span) const noexcept {
    if (p_grid_w_ == 0u || p_grid_h_ == 0u) return false;
    const float pad = std::max(0.0f, clearance_r);
    int ix0 = static_cast<int>(std::floor((x - pad - p_min_x_) * p_inv_cell_));
    int ix1 = static_cast<int>(std::floor((x + pad - p_min_x_) * p_inv_cell_));
    int iy0 = static_cast<int>(std::floor((y - pad - p_min_y_) * p_inv_cell_));
    int iy1 = static_cast<int>(std::floor((y + pad - p_min_y_) * p_inv_cell_));
    if (ix1 < 0 || ix0 >= static_cast<int>(p_grid_w_) || iy1 < 0 || iy0 >= static_cast<int>(p_grid_h_)) {
        return false;
    }
    ix0 = std::max(ix0, 0);
    iy0 = std::max(iy0, 0);
    ix1 = std::min(ix1, static_cast<int>(p_grid_w_) - 1);
    iy1 = std::min(iy1, static_cast<int>(p_grid_h_) - 1);

    float z_mid = z + 0.5f * height_span;
    float z_half = 0.5f * height_span;

    for (int cy = iy0; cy <= iy1; ++cy) {
        for (int cx = ix0; cx <= ix1; ++cx) {
            uint32_t cid = static_cast<uint32_t>(cy) * p_grid_w_ + static_cast<uint32_t>(cx);
            uint32_t b = p_cell_off_[cid];
            uint32_t e = p_cell_off_[cid + 1u];

            for (uint32_t k = b; k < e; ++k) {
                uint32_t code = p_cell_items_[k];
                if ((code & PRIM_CYL_BIT) != 0u) {
                    const CylinderCollider& c = cylinders[code & ~PRIM_CYL_BIT];
                    if (z_mid + z_half < c.bmin[2] || z_mid - z_half > c.bmax[2]) continue;
                    float dx = x - c.center.x, dy = y - c.center.y;
                    float rr = c.radius + clearance_r;
                    if (dx * dx + dy * dy <= rr * rr) return true;
                } else {
                    const OrientedBox& box = boxes[code];
                    if (z_mid + z_half < box.bmin[2] || z_mid - z_half > box.bmax[2]) continue;
                    float dx = x - box.center.x, dy = y - box.center.y;
                    float lx =  dx * box.cos_yaw + dy * box.sin_yaw;
                    float ly = -dx * box.sin_yaw + dy * box.cos_yaw;
                    if (std::fabs(lx) <= box.half_extents.x + clearance_r &&
                        std::fabs(ly) <= box.half_extents.y + clearance_r) {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

bool CollisionWorld::raycast_obb(const OrientedBox& b, const Vec3f& p0, const Vec3f& d, float t_max,
                                 float& out_t, Vec3f& out_n) noexcept {
    float rx = p0.x - b.center.x;
    float ry = p0.y - b.center.y;
    float rz = p0.z - b.center.z;

    float ox =  rx * b.cos_yaw + ry * b.sin_yaw;
    float oy = -rx * b.sin_yaw + ry * b.cos_yaw;
    float oz =  rz;

    float dx =  d.x * b.cos_yaw + d.y * b.sin_yaw;
    float dy = -d.x * b.sin_yaw + d.y * b.cos_yaw;
    float dz =  d.z;

    float lo[3] = {-b.half_extents.x, -b.half_extents.y, -b.half_extents.z};
    float hi[3] = { b.half_extents.x,  b.half_extents.y,  b.half_extents.z};
    float ro[3] = {ox, oy, oz};
    float rd[3] = {dx, dy, dz};

    float tmin = 0.0f;
    float tmax = t_max;
    int hit_axis = -1;
    float hit_sign = 0.0f;

    for (int a = 0; a < 3; ++a) {
        if (std::fabs(rd[a]) < 1e-8f) {
            if (ro[a] < lo[a] || ro[a] > hi[a]) return false;
        } else {
            float inv = 1.0f / rd[a];
            float t1 = (lo[a] - ro[a]) * inv;
            float t2 = (hi[a] - ro[a]) * inv;
            float sgn = -1.0f;
            if (t1 > t2) {
                std::swap(t1, t2);
                sgn = 1.0f;
            }
            if (t1 > tmin) {
                tmin = t1;
                hit_axis = a;
                hit_sign = sgn;
            }
            if (t2 < tmax) tmax = t2;
            if (tmin > tmax) return false;
        }
    }

    if (tmin < 0.0f || tmin > t_max) return false;
    out_t = tmin;
    float lnx = (hit_axis == 0) ? hit_sign : 0.0f;
    float lny = (hit_axis == 1) ? hit_sign : 0.0f;
    float lnz = (hit_axis == 2) ? hit_sign : 0.0f;
    if (hit_axis < 0) lnz = 1.0f; // ray started inside
    out_n.x = lnx * b.cos_yaw - lny * b.sin_yaw;
    out_n.y = lnx * b.sin_yaw + lny * b.cos_yaw;
    out_n.z = lnz;
    return true;
}

bool CollisionWorld::raycast_cyl(const CylinderCollider& c, const Vec3f& p0, const Vec3f& d, float t_max,
                                 float& out_t, Vec3f& out_n) noexcept {
    float ox = p0.x - c.center.x;
    float oy = p0.y - c.center.y;
    float oz = p0.z - c.center.z;

    // 0) Immediate hit at t = 0 if ray starts inside solid cylinder (matches raycast_obb!)
    const float r2_xy = ox * ox + oy * oy;
    if (r2_xy <= c.radius * c.radius && std::fabs(oz) <= c.half_height) {
        out_t = 0.0f;
        if (r2_xy > 1e-10f) {
            const float invr = 1.0f / std::sqrt(r2_xy);
            out_n = {ox * invr, oy * invr, 0.0f};
        } else {
            out_n = {0.0f, 0.0f, 1.0f};
        }
        return true;
    }

    float best_t = t_max + 1.0f;
    Vec3f best_n = {0.0f, 0.0f, 1.0f};
    bool hit = false;

    // 1) Infinite side wall quadratic: (ox + t*dx)^2 + (oy + t*dy)^2 = R^2
    float a = d.x * d.x + d.y * d.y;
    float b = 2.0f * (ox * d.x + oy * d.y);
    float cc = ox * ox + oy * oy - c.radius * c.radius;
    if (a > 1e-10f) {
        float disc = b * b - 4.0f * a * cc;
        if (disc >= 0.0f) {
            float sdisc = std::sqrt(disc);
            float inv2a = 0.5f / a;
            float t0 = (-b - sdisc) * inv2a;
            if (t0 >= 0.0f && t0 < best_t) {
                float hz = oz + t0 * d.z;
                if (std::fabs(hz) <= c.half_height) {
                    float hx = ox + t0 * d.x;
                    float hy = oy + t0 * d.y;
                    float invr = 1.0f / std::max(c.radius, 1e-6f);
                    best_t = t0;
                    best_n = {hx * invr, hy * invr, 0.0f};
                    hit = true;
                }
            }
        }
    }

    // 2) Top & bottom caps
    if (std::fabs(d.z) > 1e-8f) {
        for (int s = -1; s <= 1; s += 2) {
            float z_cap = static_cast<float>(s) * c.half_height;
            float tc = (z_cap - oz) / d.z;
            if (tc >= 0.0f && tc < best_t) {
                float hx = ox + tc * d.x;
                float hy = oy + tc * d.y;
                if (hx * hx + hy * hy <= c.radius * c.radius) {
                    best_t = tc;
                    best_n = {0.0f, 0.0f, static_cast<float>(s)};
                    hit = true;
                }
            }
        }
    }

    if (hit && best_t <= t_max) {
        out_t = best_t;
        out_n = best_n;
        return true;
    }
    return false;
}

RayHit CollisionWorld::raycast_segment(const Vec3f& p0, const Vec3f& p1, bool include_terrain) const noexcept {
    RayHit best{};
    best.t = 1.0f;
    Vec3f d = p1 - p0;

    // 1) Analytical primitives via AABB-bounded 2D grid window
    if (p_grid_w_ > 0u && p_grid_h_ > 0u) {
        float mn_x = std::min(p0.x, p1.x), mx_x = std::max(p0.x, p1.x);
        float mn_y = std::min(p0.y, p1.y), mx_y = std::max(p0.y, p1.y);
        int ix0 = static_cast<int>(std::floor((mn_x - p_min_x_) * p_inv_cell_));
        int ix1 = static_cast<int>(std::floor((mx_x - p_min_x_) * p_inv_cell_));
        int iy0 = static_cast<int>(std::floor((mn_y - p_min_y_) * p_inv_cell_));
        int iy1 = static_cast<int>(std::floor((mx_y - p_min_y_) * p_inv_cell_));
        if (!(ix1 < 0 || ix0 >= static_cast<int>(p_grid_w_) || iy1 < 0 || iy0 >= static_cast<int>(p_grid_h_))) {
            uint32_t x0 = static_cast<uint32_t>(std::max(ix0, 0));
            uint32_t x1 = static_cast<uint32_t>(std::min(ix1, static_cast<int>(p_grid_w_) - 1));
            uint32_t y0 = static_cast<uint32_t>(std::max(iy0, 0));
            uint32_t y1 = static_cast<uint32_t>(std::min(iy1, static_cast<int>(p_grid_h_) - 1));

            for (uint32_t y = y0; y <= y1; ++y) {
                for (uint32_t x = x0; x <= x1; ++x) {
                    uint32_t cid = y * p_grid_w_ + x;
                    uint32_t b = p_cell_off_[cid];
                    uint32_t e = p_cell_off_[cid + 1u];
                    for (uint32_t k = b; k < e; ++k) {
                        uint32_t code = p_cell_items_[k];
                        float ht = 1.0f;
                        Vec3f hn{};
                        if ((code & PRIM_CYL_BIT) != 0u) {
                            uint32_t idx = code & ~PRIM_CYL_BIT;
                            if (raycast_cyl(cylinders[idx], p0, d, best.t, ht, hn)) {
                                best.hit = true;
                                best.t = ht;
                                best.normal = hn;
                                best.prim_kind = 2u;
                                best.prim_idx = idx;
                            }
                        } else {
                            if (raycast_obb(boxes[code], p0, d, best.t, ht, hn)) {
                                best.hit = true;
                                best.t = ht;
                                best.normal = hn;
                                best.prim_kind = 1u;
                                best.prim_idx = code;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2) Layer 1 Terrain (O(1) hierarchical (z_min, z_max) quadtree horizon skip!)
    if (include_terrain && has_terrain_mesh) {
        Vec3f cur_p1 = best.hit ? (p0 + d * best.t) : p1;
        float mn_z = std::min(p0.z, cur_p1.z);
        if (!segment_strictly_above_terrain(p0.x, p0.y, cur_p1.x, cur_p1.y, mn_z)) {
            if (hf_ptr_ != nullptr && hf_w_ >= 2u && hf_h_ >= 2u && (hf_multilayer_count_ == 0u || t_grid_w_ == 0u)) {
                // Canonical 2.5D HeightTexel segment march (4 substeps + linear root refine):
                // guarantees bit-exact raw VGM3 == .vgm_phys mmap parity on 2.5D terrain!
                constexpr int NSTEPS = 4;
                float prev_t = 0.0f;
                GroundHit prev_gh = query_ground(p0.x, p0.y, p0.z, 5.0f);
                float prev_diff = prev_gh.valid ? (p0.z - prev_gh.z) : 1.0f;
                if (prev_diff <= 0.0f) {
                    best.hit = true;
                    best.t = 0.0f;
                    best.normal = prev_gh.normal;
                    best.prim_kind = 3u;
                    best.prim_idx = 0u;
                } else {
                    for (int s = 1; s <= NSTEPS; ++s) {
                        float ts = best.t * (static_cast<float>(s) / static_cast<float>(NSTEPS));
                        Vec3f ps = p0 + d * ts;
                        GroundHit gh = query_ground(ps.x, ps.y, ps.z, 5.0f);
                        float diff = gh.valid ? (ps.z - gh.z) : 1.0f;
                        if (diff <= 0.0f) {
                            float denom = prev_diff - diff;
                            float frac = (denom > 1e-6f) ? clampf(prev_diff / denom, 0.0f, 1.0f) : 0.0f;
                            float thit = prev_t + (ts - prev_t) * frac;
                            if (thit < best.t) {
                                best.hit = true;
                                best.t = thit;
                                best.normal = gh.normal;
                                best.prim_kind = 3u;
                                best.prim_idx = 0u;
                            }
                            break;
                        }
                        prev_t = ts;
                        prev_diff = diff;
                    }
                }
            } else if (t_grid_w_ > 0u && t_grid_h_ > 0u) {
                float mn_x = std::min(p0.x, cur_p1.x), mx_x = std::max(p0.x, cur_p1.x);
                float mn_y = std::min(p0.y, cur_p1.y), mx_y = std::max(p0.y, cur_p1.y);
                float mx_z = std::max(p0.z, cur_p1.z);

                int ix0 = fast_floor_i32((mn_x - t_min_x_) * t_inv_cell_);
                int ix1 = fast_floor_i32((mx_x - t_min_x_) * t_inv_cell_);
                int iy0 = fast_floor_i32((mn_y - t_min_y_) * t_inv_cell_);
                int iy1 = fast_floor_i32((mx_y - t_min_y_) * t_inv_cell_);
                if (!(ix1 < 0 || ix0 >= static_cast<int>(t_grid_w_) || iy1 < 0 || iy0 >= static_cast<int>(t_grid_h_))) {
                    uint32_t x0 = static_cast<uint32_t>(std::max(ix0, 0));
                    uint32_t x1 = static_cast<uint32_t>(std::min(ix1, static_cast<int>(t_grid_w_) - 1));
                    uint32_t y0 = static_cast<uint32_t>(std::max(iy0, 0));
                    uint32_t y1 = static_cast<uint32_t>(std::min(iy1, static_cast<int>(t_grid_h_) - 1));

                    for (uint32_t y = y0; y <= y1; ++y) {
                        for (uint32_t x = x0; x <= x1; ++x) {
                            uint32_t cid = y * t_grid_w_ + x;
                            uint32_t b = t_cell_off_[cid];
                            uint32_t e = t_cell_off_[cid + 1u];
                            for (uint32_t k = b; k < e; ++k) {
                                uint32_t tid = t_cell_items_[k];
                                const TerrainTri& tr = terrain_tris[tid];
                                if (mx_z < tr.min_z || mn_z > tr.max_z) continue;
                                Vec3f e1 = tr.v1 - tr.v0;
                                Vec3f e2 = tr.v2 - tr.v0;
                                Vec3f hvec = cross3(d, e2);
                                float det = dot3(e1, hvec);
                                if (std::fabs(det) < 1e-8f) continue;
                                float inv_det = 1.0f / det;
                                Vec3f s = p0 - tr.v0;
                                float u = inv_det * dot3(s, hvec);
                                if (u < 0.0f || u > 1.0f) continue;
                                Vec3f q = cross3(s, e1);
                                float v = inv_det * dot3(d, q);
                                if (v < 0.0f || u + v > 1.0f) continue;
                                float t = inv_det * dot3(e2, q);
                                if (t >= 0.0f && t < best.t) {
                                    best.hit = true;
                                    best.t = t;
                                    best.normal = tr.normal;
                                    best.prim_kind = 3u;
                                    best.prim_idx = tid;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (best.hit) {
        best.point = p0 + d * best.t;
    }
    return best;
}

// ============================================================================
// RH-3: Exact O(N) Felzenszwalb-Huttenlocher 2D Euclidean SDF + Narrow-Band
//       Analytical Boundary + Zero-Parse .vgm_phys mmap Binary Format
// ============================================================================

namespace {

static constexpr float kEdtInf = 1e8f;

// Exact O(n) 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)
void edt_1d_parabolic(const float* f, float* d, int n, int* v, float* z) noexcept {
    int k = 0;
    v[0] = 0;
    z[0] = -1e20f;
    z[1] =  1e20f;
    for (int q = 1; q < n; ++q) {
        const float fq = f[q] + static_cast<float>(q * q);
        float s = (fq - (f[v[k]] + static_cast<float>(v[k] * v[k]))) / static_cast<float>(2 * (q - v[k]));
        while (s <= z[k]) {
            --k;
            s = (fq - (f[v[k]] + static_cast<float>(v[k] * v[k]))) / static_cast<float>(2 * (q - v[k]));
        }
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = 1e20f;
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < static_cast<float>(q)) ++k;
        const float dq = static_cast<float>(q - v[k]);
        d[q] = dq * dq + f[v[k]];
    }
}

void edt_2d_exact(const std::vector<uint8_t>& mask, uint8_t target_val, uint32_t w, uint32_t h,
                  std::vector<float>& out_sq_dist) {
    const int wi = static_cast<int>(w);
    const int hi = static_cast<int>(h);
    const int max_dim = std::max(wi, hi);
    std::vector<float> tmp(static_cast<size_t>(w) * h, kEdtInf);
    out_sq_dist.assign(static_cast<size_t>(w) * h, kEdtInf);

    std::vector<float> f(static_cast<size_t>(max_dim));
    std::vector<float> d(static_cast<size_t>(max_dim));
    std::vector<int>   v(static_cast<size_t>(max_dim));
    std::vector<float> z(static_cast<size_t>(max_dim + 1));

    // Pass 1: columns
    for (int x = 0; x < wi; ++x) {
        bool any = false;
        for (int y = 0; y < hi; ++y) {
            if (mask[static_cast<size_t>(y) * w + static_cast<size_t>(x)] == target_val) {
                f[static_cast<size_t>(y)] = 0.0f;
                any = true;
            } else {
                f[static_cast<size_t>(y)] = kEdtInf;
            }
        }
        if (any) {
            edt_1d_parabolic(f.data(), d.data(), hi, v.data(), z.data());
            for (int y = 0; y < hi; ++y) tmp[static_cast<size_t>(y) * w + static_cast<size_t>(x)] = d[static_cast<size_t>(y)];
        }
    }
    // Pass 2: rows
    for (int y = 0; y < hi; ++y) {
        const float* row_in = tmp.data() + static_cast<size_t>(y) * w;
        bool any = false;
        for (int x = 0; x < wi; ++x) {
            f[static_cast<size_t>(x)] = row_in[x];
            if (row_in[x] < kEdtInf * 0.5f) any = true;
        }
        if (any) {
            edt_1d_parabolic(f.data(), d.data(), wi, v.data(), z.data());
            float* row_out = out_sq_dist.data() + static_cast<size_t>(y) * w;
            for (int x = 0; x < wi; ++x) row_out[x] = d[static_cast<size_t>(x)];
        }
    }
}

// Exact analytical 2D signed distance + outward unit normal to an OrientedBox (XY footprint)
void signed_dist_obb_2d(const OrientedBox& b, float wx, float wy, float& out_d, float& out_nx, float& out_ny) noexcept {
    const float dx = wx - b.center.x;
    const float dy = wy - b.center.y;
    const float lx =  dx * b.cos_yaw + dy * b.sin_yaw;
    const float ly = -dx * b.sin_yaw + dy * b.cos_yaw;
    const float qx = std::fabs(lx) - b.half_extents.x;
    const float qy = std::fabs(ly) - b.half_extents.y;
    const float sx = (lx >= 0.0f) ? 1.0f : -1.0f;
    const float sy = (ly >= 0.0f) ? 1.0f : -1.0f;

    float lnx = 0.0f, lny = 0.0f;
    if (qx > 0.0f || qy > 0.0f) {
        const float ox = std::max(qx, 0.0f);
        const float oy = std::max(qy, 0.0f);
        const float len = std::sqrt(ox * ox + oy * oy);
        out_d = len;
        if (len > 1e-6f) {
            lnx = (ox / len) * sx;
            lny = (oy / len) * sy;
        }
    } else {
        if (qx > qy) {
            out_d = qx;
            lnx = sx;
            lny = 0.0f;
        } else {
            out_d = qy;
            lnx = 0.0f;
            lny = sy;
        }
    }
    out_nx = lnx * b.cos_yaw - lny * b.sin_yaw;
    out_ny = lnx * b.sin_yaw + lny * b.cos_yaw;
}

void signed_dist_cyl_2d(const CylinderCollider& c, float wx, float wy, float& out_d, float& out_nx, float& out_ny) noexcept {
    const float dx = wx - c.center.x;
    const float dy = wy - c.center.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    out_d = len - c.radius;
    if (len > 1e-6f) {
        out_nx = dx / len;
        out_ny = dy / len;
    } else {
        out_nx = 1.0f;
        out_ny = 0.0f;
    }
}

struct VgmPhysHeader {
    char     magic[4]; // "VGMP"
    uint32_t version;  // 1
    float    default_ground_z;
    float    walkable_cos_slope;
    float    arena_center[3];
    uint32_t flags;

    // Heightfield section
    float    hf_min_x;
    float    hf_min_y;
    float    hf_inv_cell;
    uint32_t hf_w;
    uint32_t hf_h;
    uint32_t hf_multilayer_count;
    uint64_t hf_offset;

    // Quadtree mipmaps
    uint32_t mip1_w, mip1_h;
    uint64_t mip1_offset;
    uint32_t mip2_w, mip2_h;
    uint64_t mip2_offset;

    // SDF2D section
    float    sdf_min_x;
    float    sdf_min_y;
    float    sdf_inv_cell;
    uint32_t sdf_w;
    uint32_t sdf_h;
    uint64_t sdf_offset;

    // Analytical Forma primitives (retained for 3D raycasts & exact verification)
    uint32_t num_boxes;
    uint64_t boxes_offset;
    uint32_t num_cyls;
    uint64_t cyls_offset;

    // Multilayer-only cave/overhang triangles (0 on 2.5D worlds!)
    uint32_t num_multilayer_tris;
    uint64_t tris_offset;

    // Pre-baked FlowField static cost grid (256x256 @ 0.5m)
    uint32_t static_flow_w;
    uint32_t static_flow_h;
    uint64_t static_flow_offset;

    uint64_t total_file_bytes;
};

} // namespace

void CollisionWorld::bake_sdf2d(float center_x, float center_y, float ref_z) noexcept {
    static constexpr uint32_t W = 256u;
    static constexpr uint32_t H = 256u;
    static constexpr float CELL_M = 0.5f;
    static constexpr float INV_CELL = 2.0f;

    sdf_w_ = W;
    sdf_h_ = H;
    sdf_inv_cell_ = INV_CELL;
    sdf_min_x_ = std::floor((center_x - 0.5f * static_cast<float>(W) * CELL_M) * INV_CELL) * CELL_M;
    sdf_min_y_ = std::floor((center_y - 0.5f * static_cast<float>(H) * CELL_M) * INV_CELL) * CELL_M;

    const size_t N = static_cast<size_t>(W) * H;
    sdf_vec_.assign(N, Sdf2dTexel{32000, 0, 0});
    sdf_ptr_ = sdf_vec_.data();
    has_elevated_prims_ = false;
    has_thin_prims_ = false;

    if (boxes.empty() && cylinders.empty()) return;

    // Classify in-footprint primitives for elevated (> gz+1.8m) or sub-Nyquist thin (< 0.52m) flags.
    const float sdf_max_x = sdf_min_x_ + static_cast<float>(W - 1u) * CELL_M;
    const float sdf_max_y = sdf_min_y_ + static_cast<float>(H - 1u) * CELL_M;
    for (const auto& b : boxes) {
        if (b.bmax[0] < sdf_min_x_ || b.bmin[0] > sdf_max_x ||
            b.bmax[1] < sdf_min_y_ || b.bmin[1] > sdf_max_y) continue;
        if (b.half_extents.x < 0.26f || b.half_extents.y < 0.26f) has_thin_prims_ = true;
        if (!has_elevated_prims_) {
            GroundHit gh = query_ground(b.center.x, b.center.y, ref_z, 50.0f);
            if (gh.valid || !has_terrain_mesh) {
                const float gz = gh.valid ? gh.z : ref_z;
                if (b.bmin[2] > gz + 1.8f || b.bmax[2] < gz) has_elevated_prims_ = true;
            }
        }
    }
    for (const auto& c : cylinders) {
        if (c.bmax[0] < sdf_min_x_ || c.bmin[0] > sdf_max_x ||
            c.bmax[1] < sdf_min_y_ || c.bmin[1] > sdf_max_y) continue;
        if (c.radius < 0.26f) has_thin_prims_ = true;
        if (!has_elevated_prims_) {
            GroundHit gh = query_ground(c.center.x, c.center.y, ref_z, 50.0f);
            if (gh.valid || !has_terrain_mesh) {
                const float gz = gh.valid ? gh.z : ref_z;
                if (c.bmin[2] > gz + 1.8f || c.bmax[2] < gz) has_elevated_prims_ = true;
            }
        }
    }

    // Step 1: Rasterize exact zero-margin solid occupancy (`occ`) AND half-diagonal inflated
    // conservative thin-wall seed (`occ_seed`, r = 0.5*sqrt(2)*CELL_M) so thin walls <= 0.5 m
    // falling strictly between grid vertices can never vanish from the EDT or narrow-band pass.
    std::vector<uint8_t> occ(N, 0u);
    std::vector<uint8_t> occ_seed(N, 0u);
    std::vector<float> z_ref(N, ref_z);
    const float thin_seed_r = 0.5f * CELL_M * 1.42f;
    for (uint32_t y = 0u; y < H; ++y) {
        const float wy = sdf_min_y_ + static_cast<float>(y) * CELL_M;
        for (uint32_t x = 0u; x < W; ++x) {
            const float wx = sdf_min_x_ + static_cast<float>(x) * CELL_M;
            GroundHit gh = query_ground(wx, wy, ref_z, 50.0f);
            const float gz = gh.valid ? gh.z : ref_z;
            const size_t idx = static_cast<size_t>(y) * W + x;
            z_ref[idx] = gz;
            if (is_point_blocked_2d(wx, wy, gz, 0.0f, 1.8f)) {
                occ[idx] = 1u;
                occ_seed[idx] = 1u;
            } else if (is_point_blocked_2d(wx, wy, gz, thin_seed_r, 1.8f)) {
                occ_seed[idx] = 1u;
            }
        }
    }

    // Step 2: Exact O(N) Felzenszwalb-Huttenlocher 2-pass squared Euclidean distance transform
    // Outside uses conservative `occ_seed` (thin-wall safe); inside uses exact `occ`.
    std::vector<float> d2_out, d2_in;
    edt_2d_exact(occ_seed, 1u, W, H, d2_out);
    edt_2d_exact(occ, 0u, W, H, d2_in);

    std::vector<float> sd(N, 32.0f);
    std::vector<float> nx_f(N, 0.0f);
    std::vector<float> ny_f(N, 0.0f);
    std::vector<uint8_t> exact_nb(N, 0u);

    // Step 3: Exact analytical narrow-band refinement within +-2.25 m (plus O(1) thin-wall primitive probe)
    // and sub-pixel -0.5*CELL_M interface shift on far-field EDT to eliminate narrow-band jump discontinuities!
    for (uint32_t y = 0u; y < H; ++y) {
        const float wy = sdf_min_y_ + static_cast<float>(y) * CELL_M;
        for (uint32_t x = 0u; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * W + x;
            const float d_edt = (occ[idx] == 0u)
                ? std::max(0.0f, (std::sqrt(d2_out[idx]) - 0.5f) * CELL_M)
                : std::min(0.0f, -(std::sqrt(d2_in[idx]) - 0.5f) * CELL_M);
            sd[idx] = clampf(d_edt, -32.0f, 32.0f);

            const float wx = sdf_min_x_ + static_cast<float>(x) * CELL_M;
            const bool near_band = (std::fabs(d_edt) <= 2.25f) || cell_maybe_has_primitives(wx, wy, 2.5f);
            if (near_band && p_grid_w_ > 0u && p_grid_h_ > 0u) {
                const float gz = z_ref[idx];
                const float z_lo = gz + 0.25f;
                const float z_hi = gz + 1.8f;
                float best_d = 1e30f;
                float bnx = 0.0f, bny = 0.0f;

                int ix0 = std::clamp(fast_floor_i32((wx - 2.5f - p_min_x_) * p_inv_cell_), 0, static_cast<int>(p_grid_w_) - 1);
                int ix1 = std::clamp(fast_floor_i32((wx + 2.5f - p_min_x_) * p_inv_cell_), 0, static_cast<int>(p_grid_w_) - 1);
                int iy0 = std::clamp(fast_floor_i32((wy - 2.5f - p_min_y_) * p_inv_cell_), 0, static_cast<int>(p_grid_h_) - 1);
                int iy1 = std::clamp(fast_floor_i32((wy + 2.5f - p_min_y_) * p_inv_cell_), 0, static_cast<int>(p_grid_h_) - 1);
                for (int cy = iy0; cy <= iy1; ++cy) {
                    for (int cx = ix0; cx <= ix1; ++cx) {
                        const uint32_t cid = static_cast<uint32_t>(cy) * p_grid_w_ + static_cast<uint32_t>(cx);
                        for (uint32_t k = p_cell_off_[cid]; k < p_cell_off_[cid + 1u]; ++k) {
                            const uint32_t code = p_cell_items_[k];
                            float cd = 1e30f, cnx = 0.0f, cny = 0.0f;
                            if ((code & PRIM_CYL_BIT) != 0u) {
                                const CylinderCollider& c = cylinders[code & ~PRIM_CYL_BIT];
                                if (z_hi < c.bmin[2] || z_lo > c.bmax[2]) continue;
                                signed_dist_cyl_2d(c, wx, wy, cd, cnx, cny);
                            } else {
                                const OrientedBox& b = boxes[code];
                                if (z_hi < b.bmin[2] || z_lo > b.bmax[2]) continue;
                                signed_dist_obb_2d(b, wx, wy, cd, cnx, cny);
                            }
                            if (cd < best_d) {
                                best_d = cd;
                                bnx = cnx;
                                bny = cny;
                            }
                        }
                    }
                }
                if (best_d < 1e20f) {
                    sd[idx] = clampf(best_d, -32.0f, 32.0f);
                    nx_f[idx] = bnx;
                    ny_f[idx] = bny;
                    exact_nb[idx] = 1u;
                }
            }
        }
    }

    // Step 4: Pack into compact 4-byte Sdf2dTexel (analytical normal in narrow band, central-diff gradient outside)
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            const size_t idx = static_cast<size_t>(y) * W + x;
            float gx = nx_f[idx], gy = ny_f[idx];
            if (!exact_nb[idx]) {
                const uint32_t xl = (x > 0u) ? (x - 1u) : 0u;
                const uint32_t xr = (x + 1u < W) ? (x + 1u) : (W - 1u);
                const uint32_t yd = (y > 0u) ? (y - 1u) : 0u;
                const uint32_t yu = (y + 1u < H) ? (y + 1u) : (H - 1u);
                gx = sd[static_cast<size_t>(y) * W + xr] - sd[static_cast<size_t>(y) * W + xl];
                gy = sd[static_cast<size_t>(yu) * W + x] - sd[static_cast<size_t>(yd) * W + x];
                const float l = std::sqrt(gx * gx + gy * gy);
                if (l > 1e-6f) { gx /= l; gy /= l; }
            }
            const int32_t d_mm = static_cast<int32_t>(std::round(clampf(sd[idx], -32.0f, 32.0f) * 1000.0f));
            sdf_vec_[idx] = Sdf2dTexel{
                static_cast<int16_t>(std::clamp(d_mm, -32000, 32000)),
                static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::round(gx * 127.0f)), -127, 127)),
                static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::round(gy * 127.0f)), -127, 127))
            };
        }
    }
}

void CollisionWorld::stamp_circle_obstacle(float cx, float cy, float radius_m) noexcept {
    if (!sdf_ptr_ || sdf_w_ < 2u || sdf_h_ < 2u || radius_m <= 0.05f) return;
    const float cell_m = 1.0f / sdf_inv_cell_;
    const float reach = radius_m + 3.0f; // Update SDF smoothly out to 3m beyond obstacle surface
    const int x0 = std::clamp(fast_floor_i32((cx - reach - sdf_min_x_) * sdf_inv_cell_), 0, static_cast<int>(sdf_w_) - 1);
    const int x1 = std::clamp(fast_floor_i32((cx + reach - sdf_min_x_) * sdf_inv_cell_), 0, static_cast<int>(sdf_w_) - 1);
    const int y0 = std::clamp(fast_floor_i32((cy - reach - sdf_min_y_) * sdf_inv_cell_), 0, static_cast<int>(sdf_h_) - 1);
    const int y1 = std::clamp(fast_floor_i32((cy + reach - sdf_min_y_) * sdf_inv_cell_), 0, static_cast<int>(sdf_h_) - 1);

    for (int y = y0; y <= y1; ++y) {
        const float wy = sdf_min_y_ + static_cast<float>(y) * cell_m;
        const float dy = wy - cy;
        Sdf2dTexel* row = sdf_ptr_ + static_cast<size_t>(y) * sdf_w_;
        for (int x = x0; x <= x1; ++x) {
            const float wx = sdf_min_x_ + static_cast<float>(x) * cell_m;
            const float dx = wx - cx;
            const float len = std::sqrt(dx * dx + dy * dy);
            const float d_circ = len - radius_m;
            const int16_t d_mm = static_cast<int16_t>(std::clamp(static_cast<int32_t>(std::round(d_circ * 1000.0f)), -32000, 32000));
            if (d_mm < row[x].dist_mm) {
                float nx = 1.0f, ny = 0.0f;
                if (len > 1e-5f) { nx = dx / len; ny = dy / len; }
                row[x] = Sdf2dTexel{
                    d_mm,
                    static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::round(nx * 127.0f)), -127, 127)),
                    static_cast<int8_t>(std::clamp(static_cast<int32_t>(std::round(ny * 127.0f)), -127, 127))
                };
            }
        }
    }
}

bool CollisionWorld::save_vgm_phys(const std::string& phys_path,
                                   float arena_cx, float arena_cy, float arena_cz,
                                   const uint8_t* static_flow_cost,
                                   uint32_t static_flow_w, uint32_t static_flow_h) const {
    // Collect ONLY triangles overlapping HF_MULTILAYER cells (0 triangles on 2.5D worlds like Spis Castle!)
    std::vector<TerrainTri> ml_tris;
    if (hf_multilayer_count_ > 0u && hf_ptr_ != nullptr && !terrain_tris.empty()) {
        for (const auto& tr : terrain_tris) {
            int ix0 = std::clamp(fast_floor_i32((tr.min_x - hf_min_x_) * hf_inv_cell_), 0, static_cast<int>(hf_w_) - 1);
            int ix1 = std::clamp(fast_floor_i32((tr.max_x - hf_min_x_) * hf_inv_cell_), 0, static_cast<int>(hf_w_) - 1);
            int iy0 = std::clamp(fast_floor_i32((tr.min_y - hf_min_y_) * hf_inv_cell_), 0, static_cast<int>(hf_h_) - 1);
            int iy1 = std::clamp(fast_floor_i32((tr.max_y - hf_min_y_) * hf_inv_cell_), 0, static_cast<int>(hf_h_) - 1);
            bool hit_ml = false;
            for (int y = iy0; y <= iy1 && !hit_ml; ++y) {
                for (int x = ix0; x <= ix1; ++x) {
                    if ((hf_ptr_[static_cast<size_t>(y) * hf_w_ + static_cast<size_t>(x)].flags & HF_MULTILAYER) != 0u) {
                        hit_ml = true;
                        break;
                    }
                }
            }
            if (hit_ml) ml_tris.push_back(tr);
        }
    }

    VgmPhysHeader hdr{};
    hdr.magic[0] = 'V'; hdr.magic[1] = 'G'; hdr.magic[2] = 'M'; hdr.magic[3] = 'P';
    hdr.version = 1u;
    hdr.default_ground_z = default_ground_z;
    hdr.walkable_cos_slope = walkable_cos_slope;
    hdr.arena_center[0] = arena_cx;
    hdr.arena_center[1] = arena_cy;
    hdr.arena_center[2] = arena_cz;
    hdr.flags = has_terrain_mesh ? 1u : 0u;

    uint64_t off = round_up_64(sizeof(VgmPhysHeader));

    hdr.hf_min_x = hf_min_x_;
    hdr.hf_min_y = hf_min_y_;
    hdr.hf_inv_cell = hf_inv_cell_;
    hdr.hf_w = hf_w_;
    hdr.hf_h = hf_h_;
    hdr.hf_multilayer_count = hf_multilayer_count_;
    hdr.hf_offset = off;
    const size_t hf_bytes = static_cast<size_t>(hf_w_) * hf_h_ * sizeof(HeightTexel);
    off = round_up_64(off + hf_bytes);

    hdr.mip1_w = mip1_w_;
    hdr.mip1_h = mip1_h_;
    hdr.mip1_offset = off;
    const size_t mip1_bytes = static_cast<size_t>(mip1_w_) * mip1_h_ * sizeof(ZMinMax);
    off = round_up_64(off + mip1_bytes);

    hdr.mip2_w = mip2_w_;
    hdr.mip2_h = mip2_h_;
    hdr.mip2_offset = off;
    const size_t mip2_bytes = static_cast<size_t>(mip2_w_) * mip2_h_ * sizeof(ZMinMax);
    off = round_up_64(off + mip2_bytes);

    hdr.sdf_min_x = sdf_min_x_;
    hdr.sdf_min_y = sdf_min_y_;
    hdr.sdf_inv_cell = sdf_inv_cell_;
    hdr.sdf_w = sdf_w_;
    hdr.sdf_h = sdf_h_;
    hdr.sdf_offset = off;
    const size_t sdf_bytes = static_cast<size_t>(sdf_w_) * sdf_h_ * sizeof(Sdf2dTexel);
    off = round_up_64(off + sdf_bytes);

    hdr.num_boxes = static_cast<uint32_t>(boxes.size());
    hdr.boxes_offset = off;
    const size_t boxes_bytes = boxes.size() * sizeof(OrientedBox);
    off = round_up_64(off + boxes_bytes);

    hdr.num_cyls = static_cast<uint32_t>(cylinders.size());
    hdr.cyls_offset = off;
    const size_t cyls_bytes = cylinders.size() * sizeof(CylinderCollider);
    off = round_up_64(off + cyls_bytes);

    hdr.num_multilayer_tris = static_cast<uint32_t>(ml_tris.size());
    hdr.tris_offset = off;
    const size_t tris_bytes = ml_tris.size() * sizeof(TerrainTri);
    off = round_up_64(off + tris_bytes);

    const bool has_sf = (static_flow_cost != nullptr && static_flow_w > 0u && static_flow_h > 0u);
    hdr.static_flow_w = has_sf ? static_flow_w : 0u;
    hdr.static_flow_h = has_sf ? static_flow_h : 0u;
    hdr.static_flow_offset = off;
    const size_t sf_bytes = has_sf ? (static_cast<size_t>(static_flow_w) * static_flow_h) : 0u;
    off = round_up_64(off + sf_bytes);

    hdr.total_file_bytes = off;

    std::vector<uint8_t> buf(static_cast<size_t>(off), 0u);
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    if (hf_bytes > 0u && hf_ptr_) std::memcpy(buf.data() + hdr.hf_offset, hf_ptr_, hf_bytes);
    if (mip1_bytes > 0u && mip1_ptr_) std::memcpy(buf.data() + hdr.mip1_offset, mip1_ptr_, mip1_bytes);
    if (mip2_bytes > 0u && mip2_ptr_) std::memcpy(buf.data() + hdr.mip2_offset, mip2_ptr_, mip2_bytes);
    if (sdf_bytes > 0u && sdf_ptr_) std::memcpy(buf.data() + hdr.sdf_offset, sdf_ptr_, sdf_bytes);
    if (boxes_bytes > 0u) std::memcpy(buf.data() + hdr.boxes_offset, boxes.data(), boxes_bytes);
    if (cyls_bytes > 0u) std::memcpy(buf.data() + hdr.cyls_offset, cylinders.data(), cyls_bytes);
    if (tris_bytes > 0u) std::memcpy(buf.data() + hdr.tris_offset, ml_tris.data(), tris_bytes);
    if (sf_bytes > 0u) std::memcpy(buf.data() + hdr.static_flow_offset, static_flow_cost, sf_bytes);

    std::ofstream ofs(phys_path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return static_cast<bool>(ofs);
}

bool CollisionWorld::load_vgm_phys_mmap(const std::string& phys_path,
                                        float* out_arena_center,
                                        const uint8_t** out_static_flow_cost,
                                        uint32_t* out_static_flow_w,
                                        uint32_t* out_static_flow_h) {
    clear();
    int fd = ::open(phys_path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(VgmPhysHeader))) {
        ::close(fd);
        return false;
    }
    const size_t fsize = static_cast<size_t>(st.st_size);
    // MAP_PRIVATE: zero-copy OS page-cache reads + automatic CoW if stamp_circle_obstacle() writes to sdf_ptr_!
    void* map = ::mmap(nullptr, fsize, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return false;

    const auto* hdr = reinterpret_cast<const VgmPhysHeader*>(map);
    if (std::memcmp(hdr->magic, "VGMP", 4) != 0 || hdr->version != 1u || hdr->total_file_bytes > fsize) {
        ::munmap(map, fsize);
        return false;
    }

    mmap_base_ = map;
    mmap_size_ = fsize;
    auto* base = static_cast<uint8_t*>(map);

    default_ground_z = hdr->default_ground_z;
    walkable_cos_slope = hdr->walkable_cos_slope;
    has_terrain_mesh = (hdr->flags & 1u) != 0u;
    if (out_arena_center) {
        out_arena_center[0] = hdr->arena_center[0];
        out_arena_center[1] = hdr->arena_center[1];
        out_arena_center[2] = hdr->arena_center[2];
    }

    hf_min_x_ = hdr->hf_min_x;
    hf_min_y_ = hdr->hf_min_y;
    hf_inv_cell_ = hdr->hf_inv_cell;
    hf_w_ = hdr->hf_w;
    hf_h_ = hdr->hf_h;
    hf_multilayer_count_ = hdr->hf_multilayer_count;
    hf_ptr_ = (hf_w_ > 0u && hf_h_ > 0u) ? reinterpret_cast<const HeightTexel*>(base + hdr->hf_offset) : nullptr;

    mip1_w_ = hdr->mip1_w; mip1_h_ = hdr->mip1_h;
    mip1_ptr_ = (mip1_w_ > 0u && mip1_h_ > 0u) ? reinterpret_cast<const ZMinMax*>(base + hdr->mip1_offset) : nullptr;
    mip2_w_ = hdr->mip2_w; mip2_h_ = hdr->mip2_h;
    mip2_ptr_ = (mip2_w_ > 0u && mip2_h_ > 0u) ? reinterpret_cast<const ZMinMax*>(base + hdr->mip2_offset) : nullptr;

    sdf_min_x_ = hdr->sdf_min_x;
    sdf_min_y_ = hdr->sdf_min_y;
    sdf_inv_cell_ = hdr->sdf_inv_cell;
    sdf_w_ = hdr->sdf_w;
    sdf_h_ = hdr->sdf_h;
    sdf_ptr_ = (sdf_w_ > 0u && sdf_h_ > 0u) ? reinterpret_cast<Sdf2dTexel*>(base + hdr->sdf_offset) : nullptr;

    if (hdr->num_boxes > 0u) {
        const auto* bptr = reinterpret_cast<const OrientedBox*>(base + hdr->boxes_offset);
        boxes.assign(bptr, bptr + hdr->num_boxes);
    }
    if (hdr->num_cyls > 0u) {
        const auto* cptr = reinterpret_cast<const CylinderCollider*>(base + hdr->cyls_offset);
        cylinders.assign(cptr, cptr + hdr->num_cyls);
    }
    has_elevated_prims_ = false;
    has_thin_prims_ = false;
    if (!boxes.empty() || !cylinders.empty()) {
        build_prim_csr_(4.0f);
        const float cell_m = (sdf_inv_cell_ > 0.0f) ? (1.0f / sdf_inv_cell_) : 0.5f;
        const float sdf_max_x = (sdf_w_ > 1u) ? (sdf_min_x_ + static_cast<float>(sdf_w_ - 1u) * cell_m) : 1e30f;
        const float sdf_max_y = (sdf_h_ > 1u) ? (sdf_min_y_ + static_cast<float>(sdf_h_ - 1u) * cell_m) : 1e30f;
        const float sdf_lo_x  = (sdf_w_ > 1u) ? sdf_min_x_ : -1e30f;
        const float sdf_lo_y  = (sdf_h_ > 1u) ? sdf_min_y_ : -1e30f;
        for (const auto& b : boxes) {
            if (b.bmax[0] < sdf_lo_x || b.bmin[0] > sdf_max_x ||
                b.bmax[1] < sdf_lo_y || b.bmin[1] > sdf_max_y) continue;
            if (b.half_extents.x < 0.26f || b.half_extents.y < 0.26f) has_thin_prims_ = true;
            if (!has_elevated_prims_) {
                GroundHit gh = query_ground(b.center.x, b.center.y, default_ground_z, 50.0f);
                if (gh.valid || !has_terrain_mesh) {
                    const float gz = gh.valid ? gh.z : default_ground_z;
                    if (b.bmin[2] > gz + 1.8f || b.bmax[2] < gz) has_elevated_prims_ = true;
                }
            }
        }
        for (const auto& c : cylinders) {
            if (c.bmax[0] < sdf_lo_x || c.bmin[0] > sdf_max_x ||
                c.bmax[1] < sdf_lo_y || c.bmin[1] > sdf_max_y) continue;
            if (c.radius < 0.26f) has_thin_prims_ = true;
            if (!has_elevated_prims_) {
                GroundHit gh = query_ground(c.center.x, c.center.y, default_ground_z, 50.0f);
                if (gh.valid || !has_terrain_mesh) {
                    const float gz = gh.valid ? gh.z : default_ground_z;
                    if (c.bmin[2] > gz + 1.8f || c.bmax[2] < gz) has_elevated_prims_ = true;
                }
            }
        }
    }

    if (hdr->num_multilayer_tris > 0u) {
        const auto* tptr = reinterpret_cast<const TerrainTri*>(base + hdr->tris_offset);
        terrain_tris.assign(tptr, tptr + hdr->num_multilayer_tris);
        // Build ONLY the multilayer triangle CSR without clobbering the mmapped 2.5D heightfield & mipmaps!
        build_tri_csr_(1.0f, nullptr, nullptr, nullptr, nullptr, false);
    }

    if (out_static_flow_cost && hdr->static_flow_w > 0u && hdr->static_flow_h > 0u) {
        *out_static_flow_cost = base + hdr->static_flow_offset;
        if (out_static_flow_w) *out_static_flow_w = hdr->static_flow_w;
        if (out_static_flow_h) *out_static_flow_h = hdr->static_flow_h;
    }
    return true;
}

} // namespace vgm_rt
