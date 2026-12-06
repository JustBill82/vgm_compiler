// vgm_forge.cpp — Domain-Agnostic Three-Layer Macro-Cluster DAG & Broken-P1 FEM L2 Compiler
// Inspired by & extends ericflo/webgpu-virtual-mesh (Apache-2.0) for native local (Godot 4.7 + VORK 0.6+) workflows:
//   1. Pure-C++ vertex welding (eliminates Blender for Forma split-vertex GLBs)
//   2. Sharp-crease detection (>30 deg) + 1D crease QEM planes + Broken-P1 (split-seam)
//      3-point Hammer-Stroud consistent FEM L2 normal & cavity projection
//   3. Dyadic float64->int15 multi-scale spatial lattice (zero float32 swim at 15 km offset)
//   4. Alternating-boundary watertight Macro-Cluster DAG (2048-tri clusters, G=4..8)
//   5. <0.1 ms CPU DAG cut evaluator with 2-bit Ghost-Ancestor Bypass + 1-bit non-destructive
//      footprint mask + per-cluster uint32 source_atom_id provenance!

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <omp.h>

struct Vec3 {
    float x = 0, y = 0, z = 0;
    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
};
static inline float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
static inline float lengthSq(const Vec3& v) { return dot(v, v); }
static inline float length(const Vec3& v) { return std::sqrt(lengthSq(v)); }
static inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return (l > 1e-12f) ? (v * (1.0f / l)) : Vec3{0, 0, 1};
}

struct Sphere {
    Vec3 c{0,0,0};
    float r = 0.0f;
};

static inline uint32_t expandBits(uint32_t v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}
static inline uint32_t morton3D(const Vec3& p, const Vec3& mn, const Vec3& invExt) {
    float fx = std::clamp((p.x - mn.x) * invExt.x, 0.0f, 1.0f);
    float fy = std::clamp((p.y - mn.y) * invExt.y, 0.0f, 1.0f);
    float fz = std::clamp((p.z - mn.z) * invExt.z, 0.0f, 1.0f);
    uint32_t x = static_cast<uint32_t>(fx * 1023.0f);
    uint32_t y = static_cast<uint32_t>(fy * 1023.0f);
    uint32_t z = static_cast<uint32_t>(fz * 1023.0f);
    return (expandBits(x) << 2) | (expandBits(y) << 1) | expandBits(z);
}

struct Quadric {
    double q[10] = {0};
    double weight = 0.0;
    double planeCount = 0.0;

    void addPlane(double a, double b, double c, double d, double w) {
        q[0] += w*a*a; q[1] += w*a*b; q[2] += w*a*c; q[3] += w*a*d;
        q[4] += w*b*b; q[5] += w*b*c; q[6] += w*b*d;
        q[7] += w*c*c; q[8] += w*c*d; q[9] += w*d*d;
        weight += w;
        planeCount += 1.0;
    }
    Quadric operator+(const Quadric& o) const {
        Quadric r;
        for (int i = 0; i < 10; ++i) r.q[i] = q[i] + o.q[i];
        r.weight = weight + o.weight;
        r.planeCount = planeCount + o.planeCount;
        return r;
    }
    Quadric& operator+=(const Quadric& o) {
        for (int i = 0; i < 10; ++i) q[i] += o.q[i];
        weight += o.weight;
        planeCount += o.planeCount;
        return *this;
    }
    double evaluateRaw(const Vec3& p) const {
        double x = p.x, y = p.y, z = p.z;
        double e = q[0]*x*x + 2.0*q[1]*x*y + 2.0*q[2]*x*z + 2.0*q[3]*x
                 + q[4]*y*y + 2.0*q[5]*y*z + 2.0*q[6]*y
                 + q[7]*z*z + 2.0*q[8]*z + q[9];
        return std::max(0.0, e);
    }
    double evaluateWorldError(const Vec3& p) const {
        double avgW = (planeCount > 0.5) ? (weight / planeCount) : 1e-6;
        return std::sqrt(evaluateRaw(p) / std::max(avgW, 1e-12));
    }
    bool solveOptimal(Vec3& out) const {
        double a00 = q[0], a01 = q[1], a02 = q[2];
        double a11 = q[4], a12 = q[5], a22 = q[7];
        double det = a00*(a11*a22 - a12*a12) - a01*(a01*a22 - a12*a02) + a02*(a01*a12 - a11*a02);
        double trace = a00 + a11 + a22;
        if (std::abs(det) <= 1e-10 * std::max(1.0, trace*trace*trace)) return false;
        double b0 = -q[3], b1 = -q[6], b2 = -q[8];
        double invD = 1.0 / det;
        double c00 = (a11*a22 - a12*a12), c01 = -(a01*a22 - a12*a02), c02 = (a01*a12 - a11*a02);
        double c11 = (a00*a22 - a02*a02), c12 = -(a00*a12 - a01*a02), c22 = (a00*a11 - a01*a01);
        out.x = static_cast<float>((c00*b0 + c01*b1 + c02*b2) * invD);
        out.y = static_cast<float>((c01*b0 + c11*b1 + c12*b2) * invD);
        out.z = static_cast<float>((c02*b0 + c12*b1 + c22*b2) * invD);
        return std::isfinite(out.x) && std::isfinite(out.y) && std::isfinite(out.z);
    }
};

static inline Vec3 closestPointOnTriBary(
    const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c,
    float& l0, float& l1, float& l2
) {
    Vec3 ab = b - a, ac = c - a, ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { l0 = 1; l1 = 0; l2 = 0; return a; }
    Vec3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { l0 = 0; l1 = 1; l2 = 0; return b; }
    float vc = d1*d4 - d3*d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float v = d1 / (d1 - d3);
        l0 = 1 - v; l1 = v; l2 = 0; return a + ab * v;
    }
    Vec3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { l0 = 0; l1 = 0; l2 = 1; return c; }
    float vb = d5*d2 - d1*d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float w = d2 / (d2 - d6);
        l0 = 1 - w; l1 = 0; l2 = w; return a + ac * w;
    }
    float va = d3*d6 - d5*d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        l0 = 0; l1 = 1 - w; l2 = w; return b + (c - b) * w;
    }
    float denom = 1.0f / std::max(va + vb + vc, 1e-12f);
    l1 = vb * denom; l2 = vc * denom; l0 = 1.0f - l1 - l2;
    return a + ab * l1 + ac * l2;
}

static Sphere computeBoundingSphere(const std::vector<Vec3>& pts) {
    if (pts.empty()) return {{0,0,0}, 0};
    Vec3 mn = pts[0], mx = pts[0];
    for (const auto& p : pts) {
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    }
    Vec3 c = (mn + mx) * 0.5f;
    float r2 = 0.0f;
    for (const auto& p : pts) r2 = std::max(r2, lengthSq(p - c));
    return {c, std::sqrt(r2) + 1e-5f};
}

static Sphere mergeSpheres(const std::vector<Sphere>& sp) {
    if (sp.empty()) return {{0,0,0}, 0};
    if (sp.size() == 1) return sp[0];
    Vec3 c{0,0,0};
    for (const auto& s : sp) c += s.c;
    c = c * (1.0f / static_cast<float>(sp.size()));
    float r = 0.0f;
    for (const auto& s : sp) r = std::max(r, length(s.c - c) + s.r);
    for (int it = 0; it < 6; ++it) {
        size_t farI = 0; float farD = -1.0f;
        for (size_t i = 0; i < sp.size(); ++i) {
            float d = length(sp[i].c - c) + sp[i].r;
            if (d > farD) { farD = d; farI = i; }
        }
        Vec3 dir = sp[farI].c - c;
        float len = length(dir);
        if (len > 1e-7f) {
            Vec3 cc = c + dir * (0.15f / (it + 1));
            float cr = 0.0f;
            for (const auto& s : sp) cr = std::max(cr, length(s.c - cc) + s.r);
            if (cr < r) { c = cc; r = cr; }
        }
    }
    return {c, r + 1e-5f};
}

// Dyadic integer lattice snapping (root 32768m, depth d -> cellSize = 32768 / 2^d, int15 steps)
struct DyadicLattice {
    int depth = 7;
    double stepM = 0.0078125; // e.g. 256m / 32768
    double originX = 0.0, originY = 0.0, originZ = 0.0;

    void init(int d, const Vec3& mn) {
        depth = d;
        double cellSize = 32768.0 / static_cast<double>(1ull << d);
        stepM = cellSize / 32768.0;
        originX = std::floor(mn.x / stepM) * stepM;
        originY = std::floor(mn.y / stepM) * stepM;
        originZ = std::floor(mn.z / stepM) * stepM;
    }
    Vec3 snap(const Vec3& p) const {
        return {
            static_cast<float>(originX + std::round((p.x - originX) / stepM) * stepM),
            static_cast<float>(originY + std::round((p.y - originY) / stepM) * stepM),
            static_cast<float>(originZ + std::round((p.z - originZ) / stepM) * stepM)
        };
    }
};

struct MeshData {
    std::vector<Vec3> pos;
    std::vector<Vec3> norm;      // per-vertex normal (continuous) or split-corner in cornerNorm
    std::vector<float> cav;
    std::vector<float> inten;
    std::vector<Vec3> rgb;
    std::vector<uint8_t> hasRgb;
    std::vector<uint32_t> tris;  // 3 * nt (indices into pos)
    std::vector<Vec3> cornerNorm; // 3 * nt (exact per-corner normal for Broken-P1 sharp creases!)
    std::vector<uint32_t> triAtomId; // provenance ID per triangle
};

struct MacroCluster {
    uint32_t id = 0;
    uint32_t lod = 0;
    uint32_t groupId = 0;
    uint32_t childGroupId = 0xFFFFFFFFu;
    uint32_t sourceAtomId = 0;
    uint8_t footprintMask = 0; // bit 0: south cutaway flank, bit 1: monograph sunken-court interior
    uint8_t mixedMask = 0;     // straddles mask boundary -> force refine when mask active
    uint8_t parentMixed = 0;   // parent group straddles mask boundary
    uint8_t zoneMask = 0;      // generic bitmask of spatial visibility zones
    float ownError = -1.0f;
    float parentError = 1e30f;
    Sphere cullSphere;
    Sphere ownSphere;
    Sphere parentSphere;
    std::vector<uint32_t> tris;       // global vertex indices (3 * nt)
    std::vector<Vec3> cornerNorm;     // per-corner normals (3 * nt) — preserves Broken-P1 creases!
};

struct DagGroup {
    uint32_t id = 0;
    uint32_t lod = 0;
    std::vector<uint32_t> clusterIds;
    std::vector<uint32_t> parentGroups;
    std::vector<uint32_t> childGroups;
};

static bool loadVmh1(const std::string& path, MeshData& m, uint32_t defaultAtomId) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4];
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "VMH1", 4) != 0) return false;
    uint32_t nv = 0, nt = 0;
    float res = 0;
    f.read(reinterpret_cast<char*>(&nv), 4);
    f.read(reinterpret_cast<char*>(&nt), 4);
    f.read(reinterpret_cast<char*>(&res), 4);
    if (!f || nv == 0 || nt == 0) return false;
    m.pos.resize(nv); m.norm.resize(nv); m.cav.resize(nv);
    m.inten.resize(nv); m.rgb.resize(nv); m.hasRgb.resize(nv);
    m.tris.resize(static_cast<size_t>(nt) * 3);
    f.read(reinterpret_cast<char*>(m.pos.data()), static_cast<std::streamsize>(nv) * 12);
    f.read(reinterpret_cast<char*>(m.norm.data()), static_cast<std::streamsize>(nv) * 12);
    f.read(reinterpret_cast<char*>(m.cav.data()), static_cast<std::streamsize>(nv) * 4);
    f.read(reinterpret_cast<char*>(m.inten.data()), static_cast<std::streamsize>(nv) * 4);
    f.read(reinterpret_cast<char*>(m.rgb.data()), static_cast<std::streamsize>(nv) * 12);
    f.read(reinterpret_cast<char*>(m.hasRgb.data()), static_cast<std::streamsize>(nv));
    f.read(reinterpret_cast<char*>(m.tris.data()), static_cast<std::streamsize>(nt) * 12);
    if (!f) return false;
    m.triAtomId.assign(nt, defaultAtomId);
    m.cornerNorm.resize(static_cast<size_t>(nt) * 3);
    for (size_t i = 0; i < m.tris.size(); ++i) {
        if (m.tris[i] >= nv) {
            std::cerr << "[loadVmh1] Corrupted vertex index " << m.tris[i] << " >= nv=" << nv << "\n";
            return false;
        }
        m.cornerNorm[i] = m.norm[m.tris[i]];
    }
    return true;
}

// Pure-C++ spatial-hash vertex welding (eliminates Blender for Forma split-vertex exports!)
static void weldVertices(MeshData& m, float eps) {
    if (eps <= 0.0f || m.pos.empty()) return;
    const size_t nvOld = m.pos.size();
    const double invE = 1.0 / eps;
    struct KeyHash {
        size_t operator()(const std::array<int64_t, 3>& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k[0]) * 73856093ull ^
                         static_cast<uint64_t>(k[1]) * 19349663ull ^
                         static_cast<uint64_t>(k[2]) * 83492791ull;
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<std::array<int64_t, 3>, uint32_t, KeyHash> map;
    map.reserve(nvOld);
    std::vector<uint32_t> remap(nvOld);
    std::vector<Vec3> nPos, nNorm, nRgb;
    std::vector<float> nCav, nInt;
    std::vector<uint8_t> nHasRgb;
    std::vector<uint32_t> nCnt;

    for (size_t i = 0; i < nvOld; ++i) {
        std::array<int64_t, 3> key = {
            static_cast<int64_t>(std::llround(m.pos[i].x * invE)),
            static_cast<int64_t>(std::llround(m.pos[i].y * invE)),
            static_cast<int64_t>(std::llround(m.pos[i].z * invE))
        };
        auto it = map.find(key);
        if (it == map.end()) {
            uint32_t nid = static_cast<uint32_t>(nPos.size());
            map.emplace(key, nid);
            remap[i] = nid;
            nPos.push_back(m.pos[i]);
            nNorm.push_back(m.norm[i]);
            nCav.push_back(m.cav[i]);
            nInt.push_back(m.inten[i]);
            nRgb.push_back(m.rgb[i]);
            nHasRgb.push_back(m.hasRgb[i]);
            nCnt.push_back(1);
        } else {
            uint32_t nid = it->second;
            remap[i] = nid;
            nNorm[nid] += m.norm[i];
            nCav[nid] += m.cav[i];
            nInt[nid] += m.inten[i];
            nRgb[nid] += m.rgb[i];
            nHasRgb[nid] |= m.hasRgb[i];
            nCnt[nid]++;
        }
    }
    for (size_t i = 0; i < nPos.size(); ++i) {
        nNorm[i] = normalize(nNorm[i]);
        float invC = 1.0f / static_cast<float>(nCnt[i]);
        nCav[i] *= invC;
        nInt[i] *= invC;
        nRgb[i] = nRgb[i] * invC;
    }
    for (auto& idx : m.tris) idx = remap[idx];
    // Remove degenerate triangles created by weld
    std::vector<uint32_t> cleanTris;
    std::vector<Vec3> cleanCN;
    std::vector<uint32_t> cleanAtom;
    cleanTris.reserve(m.tris.size());
    cleanCN.reserve(m.cornerNorm.size());
    cleanAtom.reserve(m.triAtomId.size());
    const size_t nt = m.tris.size() / 3;
    for (size_t t = 0; t < nt; ++t) {
        uint32_t a = m.tris[t*3], b = m.tris[t*3+1], c = m.tris[t*3+2];
        if (a == b || b == c || c == a) continue;
        cleanTris.push_back(a); cleanTris.push_back(b); cleanTris.push_back(c);
        cleanCN.push_back(m.cornerNorm[t*3]); cleanCN.push_back(m.cornerNorm[t*3+1]); cleanCN.push_back(m.cornerNorm[t*3+2]);
        cleanAtom.push_back(m.triAtomId[t]);
    }
    m.pos.swap(nPos); m.norm.swap(nNorm); m.cav.swap(nCav); m.inten.swap(nInt);
    m.rgb.swap(nRgb); m.hasRgb.swap(nHasRgb);
    m.tris.swap(cleanTris); m.cornerNorm.swap(cleanCN); m.triAtomId.swap(cleanAtom);
    std::printf("[Weld] %zu -> %zu unique vertices (%.1fx reduction, zero Blender!)\n",
                nvOld, m.pos.size(), static_cast<double>(nvOld) / std::max<size_t>(1, m.pos.size()));
}

// Exact post-snap vertex weld keyed on packed signed-int16 dyadic lattice coordinates (zero float eps ambiguity!)
static void weldSnappedLattice(MeshData& m, const DyadicLattice& lat) {
    const size_t nvOld = m.pos.size();
    if (nvOld == 0) return;
    const double invStep = 1.0 / lat.stepM;
    std::unordered_map<uint64_t, uint32_t> map;
    map.reserve(nvOld);
    std::vector<uint32_t> remap(nvOld);
    std::vector<Vec3> nPos, nNorm, nRgb;
    std::vector<float> nCav, nInt;
    std::vector<uint8_t> nHasRgb;
    std::vector<uint32_t> nCnt;
    nPos.reserve(nvOld); nNorm.reserve(nvOld); nRgb.reserve(nvOld);
    nCav.reserve(nvOld); nInt.reserve(nvOld); nHasRgb.reserve(nvOld); nCnt.reserve(nvOld);

    for (size_t i = 0; i < nvOld; ++i) {
        int64_t qx = std::llround((m.pos[i].x - lat.originX) * invStep);
        int64_t qy = std::llround((m.pos[i].y - lat.originY) * invStep);
        int64_t qz = std::llround((m.pos[i].z - lat.originZ) * invStep);
        uint64_t key = (static_cast<uint64_t>(qx + 32768) & 0xFFFFull) |
                       ((static_cast<uint64_t>(qy + 32768) & 0xFFFFull) << 16) |
                       ((static_cast<uint64_t>(qz + 32768) & 0xFFFFull) << 32);
        auto it = map.find(key);
        if (it == map.end()) {
            uint32_t nid = static_cast<uint32_t>(nPos.size());
            map.emplace(key, nid);
            remap[i] = nid;
            nPos.push_back(m.pos[i]);
            nNorm.push_back(m.norm[i]);
            nCav.push_back(m.cav[i]);
            nInt.push_back(m.inten[i]);
            nRgb.push_back(m.rgb[i]);
            nHasRgb.push_back(m.hasRgb[i]);
            nCnt.push_back(1);
        } else {
            uint32_t nid = it->second;
            remap[i] = nid;
            nNorm[nid] += m.norm[i];
            nCav[nid] += m.cav[i];
            nInt[nid] += m.inten[i];
            nRgb[nid] += m.rgb[i];
            nHasRgb[nid] |= m.hasRgb[i];
            nCnt[nid]++;
        }
    }
    for (size_t i = 0; i < nPos.size(); ++i) {
        nNorm[i] = normalize(nNorm[i]);
        float invC = 1.0f / static_cast<float>(nCnt[i]);
        nCav[i] *= invC;
        nInt[i] *= invC;
        nRgb[i] = nRgb[i] * invC;
    }
    for (auto& idx : m.tris) idx = remap[idx];
    std::vector<uint32_t> cleanTris;
    std::vector<Vec3> cleanCN;
    std::vector<uint32_t> cleanAtom;
    cleanTris.reserve(m.tris.size());
    cleanCN.reserve(m.cornerNorm.size());
    cleanAtom.reserve(m.triAtomId.size());
    const size_t nt = m.tris.size() / 3;
    for (size_t t = 0; t < nt; ++t) {
        uint32_t a = m.tris[t*3], b = m.tris[t*3+1], c = m.tris[t*3+2];
        if (a == b || b == c || c == a) continue;
        cleanTris.push_back(a); cleanTris.push_back(b); cleanTris.push_back(c);
        cleanCN.push_back(m.cornerNorm[t*3]); cleanCN.push_back(m.cornerNorm[t*3+1]); cleanCN.push_back(m.cornerNorm[t*3+2]);
        cleanAtom.push_back(m.triAtomId[t]);
    }
    m.pos.swap(nPos); m.norm.swap(nNorm); m.cav.swap(nCav); m.inten.swap(nInt);
    m.rgb.swap(nRgb); m.hasRgb.swap(nHasRgb);
    m.tris.swap(cleanTris); m.cornerNorm.swap(cleanCN); m.triAtomId.swap(cleanAtom);
    std::printf("[Weld] %zu -> %zu unique vertices (%.1fx reduction, exact int16 lattice)\n",
                nvOld, m.pos.size(), static_cast<double>(nvOld) / std::max<size_t>(1, m.pos.size()));
}

// Compute sharp-crease-aware initial corner normals (splits smooth groups across edges > creaseDeg!)
static void computeBrokenP1CornerNormals(MeshData& m, float creaseCos) {
    const size_t nv = m.pos.size();
    const size_t nt = m.tris.size() / 3;
    std::vector<Vec3> fNorm(nt);
    std::vector<float> fArea(nt);
    std::vector<std::vector<uint32_t>> vTris(nv);
    for (size_t t = 0; t < nt; ++t) {
        uint32_t a = m.tris[t*3], b = m.tris[t*3+1], c = m.tris[t*3+2];
        Vec3 cr = cross(m.pos[b] - m.pos[a], m.pos[c] - m.pos[a]);
        float l = length(cr);
        fArea[t] = 0.5f * l;
        fNorm[t] = (l > 1e-12f) ? (cr * (1.0f / l)) : Vec3{0,0,1};
        vTris[a].push_back(static_cast<uint32_t>(t));
        vTris[b].push_back(static_cast<uint32_t>(t));
        vTris[c].push_back(static_cast<uint32_t>(t));
    }
    m.cornerNorm.resize(nt * 3);
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < nt; ++t) {
        const Vec3& fn = fNorm[t];
        for (int k = 0; k < 3; ++k) {
            uint32_t v = m.tris[t*3 + k];
            Vec3 acc = fn * (fArea[t] + 1e-8f);
            for (uint32_t ot : vTris[v]) {
                if (ot == t) continue;
                if (dot(fn, fNorm[ot]) >= creaseCos) {
                    acc += fNorm[ot] * (fArea[ot] + 1e-8f);
                }
            }
            m.cornerNorm[t*3 + k] = normalize(acc);
        }
    }
}

// Prune tiny disconnected floating scan speckles (< minTris) via Union-Find
static void pruneTinyIslands(MeshData& m, uint32_t minTris) {
    if (minTris <= 1 || m.tris.empty()) return;
    const size_t nv = m.pos.size();
    const size_t nt = m.tris.size() / 3;
    std::vector<uint32_t> parent(nv);
    for (size_t i = 0; i < nv; ++i) parent[i] = static_cast<uint32_t>(i);
    auto find = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    auto unite = [&](uint32_t a, uint32_t b) {
        a = find(a); b = find(b);
        if (a != b) parent[a] = b;
    };
    for (size_t t = 0; t < nt; ++t) {
        uint32_t a = m.tris[t*3], b = m.tris[t*3+1], c = m.tris[t*3+2];
        unite(a, b); unite(b, c);
    }
    std::vector<uint32_t> compTris(nv, 0);
    for (size_t t = 0; t < nt; ++t) compTris[find(m.tris[t*3])]++;

    std::vector<uint32_t> keepT;
    std::vector<Vec3> keepCN;
    std::vector<uint32_t> keepAtom;
    keepT.reserve(m.tris.size());
    keepCN.reserve(m.cornerNorm.size());
    keepAtom.reserve(m.triAtomId.size());
    size_t dropped = 0;
    for (size_t t = 0; t < nt; ++t) {
        if (compTris[find(m.tris[t*3])] >= minTris) {
            for (int k = 0; k < 3; ++k) {
                keepT.push_back(m.tris[t*3+k]);
                keepCN.push_back(m.cornerNorm[t*3+k]);
            }
            keepAtom.push_back(m.triAtomId[t]);
        } else {
            dropped++;
        }
    }
    m.tris.swap(keepT); m.cornerNorm.swap(keepCN); m.triAtomId.swap(keepAtom);
    std::printf("[PruneIslands] minTris=%u dropped %zu speckle tris (kept %zu tris)\n",
                minTris, dropped, m.tris.size() / 3);
}

struct Box3 {
    float x0, x1, y0, y1, z0, z1;
    uint8_t bit = 0;
    bool contains(const Vec3& p) const {
        return p.x >= x0 && p.x <= x1 && p.y >= y0 && p.y <= y1 && p.z >= z0 && p.z <= z1;
    }
};

// Trim triangles whose centroids lie inside any user-specified axis-aligned trim box (e.g. open portal apertures)
static void trimBoxes(MeshData& m, const std::vector<Box3>& boxes) {
    if (boxes.empty()) return;
    const size_t nt = m.tris.size() / 3;
    std::vector<uint32_t> keepT;
    std::vector<Vec3> keepCN;
    std::vector<uint32_t> keepAtom;
    keepT.reserve(m.tris.size());
    keepCN.reserve(m.cornerNorm.size());
    keepAtom.reserve(m.triAtomId.size());
    size_t trimmed = 0;
    for (size_t t = 0; t < nt; ++t) {
        Vec3 c = (m.pos[m.tris[t*3]] + m.pos[m.tris[t*3+1]] + m.pos[m.tris[t*3+2]]) * (1.0f / 3.0f);
        bool drop = false;
        for (const auto& bx : boxes) if (bx.contains(c)) { drop = true; break; }
        if (drop) { trimmed++; continue; }
        for (int k = 0; k < 3; ++k) {
            keepT.push_back(m.tris[t*3+k]);
            keepCN.push_back(m.cornerNorm[t*3+k]);
        }
        keepAtom.push_back(m.triAtomId[t]);
    }
    m.tris.swap(keepT); m.cornerNorm.swap(keepCN); m.triAtomId.swap(keepAtom);
    std::printf("[TrimBoxes] trimmed %zu tris across %zu boxes (kept %zu tris)\n",
                trimmed, boxes.size(), m.tris.size() / 3);
}

// Morton-seeded connected-frontier Macro-Cluster Partitioner
static std::vector<MacroCluster> partitionMacroClusters(
    const MeshData& m,
    const std::vector<uint32_t>& subTris,
    const std::vector<Vec3>& subCN,
    uint32_t maxTris,
    uint32_t lod,
    uint32_t sourceAtomId
) {
    const uint32_t nt = static_cast<uint32_t>(subTris.size() / 3);
    if (nt == 0) return {};

    // Fast path for tiny sub-meshes
    if (nt <= maxTris) {
        MacroCluster cl;
        cl.lod = lod;
        cl.sourceAtomId = sourceAtomId;
        cl.tris = subTris;
        cl.cornerNorm = subCN;
        std::vector<Vec3> pts;
        pts.reserve(nt * 3);
        for (uint32_t v : subTris) pts.push_back(m.pos[v]);
        cl.cullSphere = computeBoundingSphere(pts);
        return {std::move(cl)};
    }

    // Compact vertex indices for O(nt) adjacency
    std::vector<uint32_t> uniq = subTris;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    const uint32_t nv = static_cast<uint32_t>(uniq.size());
    std::vector<uint32_t> lTris(subTris.size());
    for (size_t i = 0; i < subTris.size(); ++i) {
        lTris[i] = static_cast<uint32_t>(std::lower_bound(uniq.begin(), uniq.end(), subTris[i]) - uniq.begin());
    }

    std::vector<uint32_t> vOff(nv + 1, 0);
    for (uint32_t v : lTris) vOff[v + 1]++;
    for (uint32_t i = 0; i < nv; ++i) vOff[i + 1] += vOff[i];
    std::vector<uint32_t> vData(nt * 3), vCur = vOff;
    for (uint32_t t = 0; t < nt; ++t) {
        vData[vCur[lTris[t*3]]++] = t;
        vData[vCur[lTris[t*3+1]]++] = t;
        vData[vCur[lTris[t*3+2]]++] = t;
    }

    std::vector<uint32_t> triNbr(nt * 3, 0xFFFFFFFFu);
    #pragma omp parallel for schedule(static) if (nt > 8192)
    for (uint32_t t = 0; t < nt; ++t) {
        uint32_t tv[3] = {lTris[t*3], lTris[t*3+1], lTris[t*3+2]};
        for (int e = 0; e < 3; ++e) {
            uint32_t a = tv[e], b = tv[(e + 1) % 3];
            for (uint32_t k = vOff[a]; k < vOff[a + 1]; ++k) {
                uint32_t u = vData[k];
                if (u == t) continue;
                if (lTris[u*3] == b || lTris[u*3+1] == b || lTris[u*3+2] == b) {
                    triNbr[t*3 + e] = u;
                    break;
                }
            }
        }
    }

    Vec3 mn{1e30f,1e30f,1e30f}, mx{-1e30f,-1e30f,-1e30f};
    std::vector<Vec3> cen(nt);
    for (uint32_t t = 0; t < nt; ++t) {
        Vec3 c = (m.pos[subTris[t*3]] + m.pos[subTris[t*3+1]] + m.pos[subTris[t*3+2]]) * (1.0f / 3.0f);
        cen[t] = c;
        mn.x = std::min(mn.x, c.x); mn.y = std::min(mn.y, c.y); mn.z = std::min(mn.z, c.z);
        mx.x = std::max(mx.x, c.x); mx.y = std::max(mx.y, c.y); mx.z = std::max(mx.z, c.z);
    }
    Vec3 ext{std::max(mx.x - mn.x, 1e-5f), std::max(mx.y - mn.y, 1e-5f), std::max(mx.z - mn.z, 1e-5f)};
    Vec3 invExt{1.0f/ext.x, 1.0f/ext.y, 1.0f/ext.z};
    float diag = length(ext) / std::sqrt(std::max(1.0f, static_cast<float>(nt) / maxTris));
    float invD2 = 1.0f / std::max(diag * diag, 1e-6f);

    std::vector<std::pair<uint32_t, uint32_t>> order(nt);
    #pragma omp parallel for schedule(static) if (nt > 8192)
    for (uint32_t t = 0; t < nt; ++t) order[t] = {morton3D(cen[t], mn, invExt), t};
    std::sort(order.begin(), order.end());

    uint32_t effMax = maxTris;
    if (nt <= maxTris * 6u) {
        uint32_t k = (nt + maxTris - 1u) / maxTris;
        effMax = std::min(maxTris, (nt + k - 1u) / k);
    }

    std::vector<uint8_t> used(nt, 0);
    std::vector<uint32_t> qGen(nt, 0);
    std::vector<MacroCluster> out;
    std::vector<uint32_t> front;
    front.reserve(effMax * 2);

    uint32_t gen = 0;
    size_t cursor = 0;
    while (cursor < nt) {
        uint32_t seed = order[cursor++].second;
        if (used[seed]) continue;
        ++gen;
        front.clear();

        MacroCluster cl;
        cl.lod = lod;
        cl.sourceAtomId = sourceAtomId;
        cl.tris.reserve(effMax * 3);
        cl.cornerNorm.reserve(effMax * 3);
        Vec3 cSum{0,0,0};
        uint32_t curCnt = 0;

        auto pushTri = [&](uint32_t t) {
            used[t] = 1;
            curCnt++;
            cSum += cen[t];
            for (int k = 0; k < 3; ++k) {
                cl.tris.push_back(subTris[t*3 + k]);
                cl.cornerNorm.push_back(subCN[t*3 + k]);
            }
            for (int e = 0; e < 3; ++e) {
                uint32_t u = triNbr[t*3 + e];
                if (u != 0xFFFFFFFFu && !used[u] && qGen[u] != gen) {
                    qGen[u] = gen;
                    front.push_back(u);
                }
            }
        };

        pushTri(seed);
        // Fast ring-BFS frontier growth + O(1)-amortized Morton continuation across nearby disconnected islands!
        // Note: `diag` is already the expected single-cluster diameter (length(ext) / sqrt(nt / maxTris)).
        size_t fHead = 0;
        const float maxJump = std::max(0.5f, diag * 1.5f);
        const float maxJumpD2 = maxJump * maxJump;
        while (curCnt < effMax) {
            if (fHead >= front.size()) {
                // Advance cursor past already-consumed Morton triangles (monotone O(nt) total!)
                while (cursor < nt && used[order[cursor].second]) cursor++;
                if (cursor >= nt) break;
                uint32_t cand = order[cursor].second;
                Vec3 curC = cSum * (1.0f / curCnt);
                if (lengthSq(cen[cand] - curC) > maxJumpD2) break;
                pushTri(cand);
                continue;
            }
            // Pick best among next 16 frontier candidates for compact round clusters without O(effMax^2) scan!
            Vec3 curC = cSum * (1.0f / curCnt);
            size_t endLook = std::min(front.size(), fHead + 16);
            size_t bestI = fHead;
            float bestD = 1e30f;
            for (size_t i = fHead; i < endLook; ++i) {
                uint32_t cand = front[i];
                if (used[cand]) continue;
                float d2 = lengthSq(cen[cand] - curC) * invD2;
                if (d2 < bestD) { bestD = d2; bestI = i; }
            }
            uint32_t chosen = front[bestI];
            front[bestI] = front[fHead++];
            if (!used[chosen]) pushTri(chosen);
        }

        std::vector<Vec3> pts;
        pts.reserve(cl.tris.size());
        for (uint32_t v : cl.tris) pts.push_back(m.pos[v]);
        cl.cullSphere = computeBoundingSphere(pts);
        out.push_back(std::move(cl));
    }
    return out;
}

// Group adjacent clusters at level L into groups of targetG (alternating boundaries!)
static std::vector<std::vector<uint32_t>> groupClusters(
    const std::vector<MacroCluster>& cls,
    uint32_t targetG
) {
    const uint32_t nc = static_cast<uint32_t>(cls.size());
    if (nc <= targetG) {
        std::vector<uint32_t> all(nc);
        for (uint32_t i = 0; i < nc; ++i) all[i] = i;
        return {all};
    }

    // Build cluster adjacency via shared global vertices
    std::unordered_map<uint32_t, std::vector<uint32_t>> v2c;
    v2c.reserve(nc * 128);
    for (uint32_t c = 0; c < nc; ++c) {
        std::vector<uint32_t> uv = cls[c].tris;
        std::sort(uv.begin(), uv.end());
        uv.erase(std::unique(uv.begin(), uv.end()), uv.end());
        for (uint32_t v : uv) v2c[v].push_back(c);
    }
    std::vector<std::unordered_map<uint32_t, uint32_t>> adj(nc);
    for (const auto& kv : v2c) {
        const auto& cs = kv.second;
        if (cs.size() < 2 || cs.size() > 16) continue;
        for (size_t i = 0; i < cs.size(); ++i)
            for (size_t j = i + 1; j < cs.size(); ++j) {
                adj[cs[i]][cs[j]]++;
                adj[cs[j]][cs[i]]++;
            }
    }

    Vec3 mn{1e30f,1e30f,1e30f}, mx{-1e30f,-1e30f,-1e30f};
    for (const auto& cl : cls) {
        mn.x = std::min(mn.x, cl.cullSphere.c.x); mn.y = std::min(mn.y, cl.cullSphere.c.y); mn.z = std::min(mn.z, cl.cullSphere.c.z);
        mx.x = std::max(mx.x, cl.cullSphere.c.x); mx.y = std::max(mx.y, cl.cullSphere.c.y); mx.z = std::max(mx.z, cl.cullSphere.c.z);
    }
    Vec3 invExt{1.0f/std::max(mx.x-mn.x,1e-5f), 1.0f/std::max(mx.y-mn.y,1e-5f), 1.0f/std::max(mx.z-mn.z,1e-5f)};
    std::vector<std::pair<uint32_t, uint32_t>> ord(nc);
    for (uint32_t c = 0; c < nc; ++c) ord[c] = {morton3D(cls[c].cullSphere.c, mn, invExt), c};
    std::sort(ord.begin(), ord.end());

    std::vector<uint8_t> used(nc, 0);
    std::vector<std::vector<uint32_t>> groups;
    for (auto [_, seed] : ord) {
        if (used[seed]) continue;
        std::vector<uint32_t> g = {seed};
        used[seed] = 1;
        while (g.size() < targetG) {
            uint32_t bestC = 0xFFFFFFFFu;
            uint32_t bestW = 0;
            for (uint32_t u : g) {
                for (auto [v, w] : adj[u]) {
                    if (used[v]) continue;
                    // Total shared vertices with current group
                    uint32_t tw = 0;
                    for (uint32_t x : g) {
                        auto it = adj[x].find(v);
                        if (it != adj[x].end()) tw += it->second;
                    }
                    if (tw > bestW) { bestW = tw; bestC = v; }
                }
            }
            if (bestC == 0xFFFFFFFFu) {
                // Spatial nearest-neighbor fallback so disconnected pieces & leftover islands merge cleanly!
                Vec3 gCen{0,0,0};
                for (uint32_t x : g) gCen += cls[x].cullSphere.c;
                gCen = gCen * (1.0f / static_cast<float>(g.size()));
                float bestD2 = 1e30f;
                for (uint32_t cand = 0; cand < nc; ++cand) {
                    if (used[cand]) continue;
                    float d2 = lengthSq(cls[cand].cullSphere.c - gCen);
                    if (d2 < bestD2) { bestD2 = d2; bestC = cand; }
                }
                if (bestC == 0xFFFFFFFFu) break;
            }
            used[bestC] = 1;
            g.push_back(bestC);
        }
        groups.push_back(std::move(g));
    }
    return groups;
}

enum class FemMode { BrokenP1, ContinuousP1, NaiveQem };

struct SimplifiedOut {
    std::vector<Vec3> newPos;
    std::vector<Vec3> newNorm;
    std::vector<float> newCav;
    std::vector<float> newInt;
    std::vector<Vec3> newRgb;
    std::vector<uint8_t> newHasRgb;
    std::vector<uint32_t> triVerts; // bit 31 set => newPos index, else global mesh index
    std::vector<Vec3> cornerNorm;
    float localError = 0.0f;
};

// Boundary-Locked Crease-Aware QEM + Broken-P1 Hammer-Stroud FEM L2 Projection!
static SimplifiedOut simplifyGroupBrokenP1(
    const MeshData& mesh,
    const std::vector<uint32_t>& inGlobalTris,
    const std::vector<Vec3>& inCornerNorm,
    const std::vector<uint8_t>& globalLocked,
    const DyadicLattice& lat,
    float targetRatio,
    float creaseCos,
    FemMode femMode
) {
    SimplifiedOut out;
    const uint32_t nt = static_cast<uint32_t>(inGlobalTris.size() / 3);
    if (nt == 0) return out;
    const uint32_t targetTris = std::max<uint32_t>(4u, static_cast<uint32_t>(std::round(nt * targetRatio)));

    std::vector<uint32_t> l2g = inGlobalTris;
    std::sort(l2g.begin(), l2g.end());
    l2g.erase(std::unique(l2g.begin(), l2g.end()), l2g.end());
    const uint32_t nv = static_cast<uint32_t>(l2g.size());

    struct LVert {
        Vec3 pos, norm, rgb;
        float cav, inten;
        uint8_t hasRgb;
        bool locked = false;
        bool alive = true;
        bool onCrease = false;
        uint32_t globalId = 0xFFFFFFFFu;
        Quadric Q;
        std::vector<uint32_t> tris;
    };
    struct LTri {
        uint32_t v[3];
        Vec3 fn;
        Vec3 cn[3];
        bool alive = true;
    };
    struct OrigTri {
        uint32_t v[3];
        Vec3 fn;
        Vec3 cn[3];
        float area;
    };

    std::vector<LVert> verts(nv);
    std::vector<Vec3> origPos(nv);
    std::vector<float> origCav(nv);
    std::vector<uint32_t> vertRep(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        uint32_t gv = l2g[i];
        verts[i].pos = mesh.pos[gv];
        verts[i].norm = mesh.norm[gv];
        verts[i].cav = mesh.cav[gv];
        verts[i].inten = mesh.inten[gv];
        verts[i].rgb = mesh.rgb[gv];
        verts[i].hasRgb = mesh.hasRgb[gv];
        verts[i].locked = (globalLocked[gv] != 0);
        verts[i].globalId = gv;
        origPos[i] = verts[i].pos;
        origCav[i] = verts[i].cav;
        vertRep[i] = i;
    }

    std::vector<LTri> tris(nt);
    std::vector<OrigTri> origTris;
    origTris.reserve(nt);

    auto eKey = [](uint32_t a, uint32_t b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | b;
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> edgeTris;
    edgeTris.reserve(nt * 3);

    for (uint32_t t = 0; t < nt; ++t) {
        for (int k = 0; k < 3; ++k) {
            uint32_t lv = static_cast<uint32_t>(std::lower_bound(l2g.begin(), l2g.end(), inGlobalTris[t*3 + k]) - l2g.begin());
            tris[t].v[k] = lv;
            tris[t].cn[k] = inCornerNorm[t*3 + k];
            verts[lv].tris.push_back(t);
        }
        Vec3 cr = cross(verts[tris[t].v[1]].pos - verts[tris[t].v[0]].pos,
                        verts[tris[t].v[2]].pos - verts[tris[t].v[0]].pos);
        float len = length(cr);
        if (len > 1e-12f) {
            Vec3 n = cr * (1.0f / len);
            float area = 0.5f * len;
            tris[t].fn = n;
            origTris.push_back({{tris[t].v[0], tris[t].v[1], tris[t].v[2]}, n, {tris[t].cn[0], tris[t].cn[1], tris[t].cn[2]}, area});
            double d = -static_cast<double>(dot(n, verts[tris[t].v[0]].pos));
            double w = static_cast<double>(area) + 1e-7;
            for (int k = 0; k < 3; ++k) verts[tris[t].v[k]].Q.addPlane(n.x, n.y, n.z, d, w);
        } else {
            // Keep collinear triangle ALIVE to preserve exact topological manifoldness (never tear a seam!)
            tris[t].fn = normalize(tris[t].cn[0] + tris[t].cn[1] + tris[t].cn[2]);
        }
        for (int e = 0; e < 3; ++e) edgeTris[eKey(tris[t].v[e], tris[t].v[(e+1)%3])].push_back(t);
    }

    // Add strong boundary planes on open borders, record exact locked seam edges, AND 1D crease planes (>30 deg)!
    std::vector<uint8_t> isBorder(nv, 0);
    std::unordered_set<uint64_t> lockedSeamEdges;
    lockedSeamEdges.reserve(nt / 4);
    for (const auto& kv : edgeTris) {
        uint32_t a = static_cast<uint32_t>(kv.first >> 32);
        uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFu);
        const auto& ts = kv.second;
        if (ts.size() == 1) {
            isBorder[a] = isBorder[b] = 1;
            if (verts[a].locked && verts[b].locked) lockedSeamEdges.insert(kv.first);
            Vec3 ed = verts[b].pos - verts[a].pos;
            float el = length(ed);
            Vec3 perp = cross(ed, tris[ts[0]].fn);
            float pl = length(perp);
            if (pl > 1e-12f) {
                Vec3 bn = perp * (1.0f / pl);
                double d = -static_cast<double>(dot(bn, verts[a].pos));
                double bw = static_cast<double>(el * el) * 6.0 + 1e-6;
                verts[a].Q.addPlane(bn.x, bn.y, bn.z, d, bw);
                verts[b].Q.addPlane(bn.x, bn.y, bn.z, d, bw);
            }
        } else if (ts.size() == 2 && femMode == FemMode::BrokenP1) {
            if (dot(tris[ts[0]].fn, tris[ts[1]].fn) < creaseCos) {
                verts[a].onCrease = true;
                verts[b].onCrease = true;
                // Add crisp 1D crease-preserving orthogonal bisector plane so 90° edges never drift!
                Vec3 ed = verts[b].pos - verts[a].pos;
                float el = length(ed);
                Vec3 nAvg = normalize(tris[ts[0]].fn + tris[ts[1]].fn);
                Vec3 cn = cross(ed, nAvg);
                float cl = length(cn);
                if (cl > 1e-12f) {
                    cn = cn * (1.0f / cl);
                    double d = -static_cast<double>(dot(cn, verts[a].pos));
                    double cw = static_cast<double>(el * el) * 8.0 + 1e-6;
                    verts[a].Q.addPlane(cn.x, cn.y, cn.z, d, cw);
                    verts[b].Q.addPlane(cn.x, cn.y, cn.z, d, cw);
                }
            }
        }
    }

    struct Cand {
        double cost, wErr;
        uint32_t u, v, vu, vv;
        Vec3 pOpt;
        bool operator>(const Cand& o) const { return cost > o.cost; }
    };
    std::vector<uint32_t> ver(nv, 0);
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    auto evalEdge = [&](uint32_t a, uint32_t b, Cand& outC) -> bool {
        if (!verts[a].alive || !verts[b].alive || a == b) return false;
        if (verts[a].locked && verts[b].locked) return false;
        uint32_t u = a, v = b;
        if (verts[a].locked) { u = b; v = a; }
        else if (!verts[b].locked && isBorder[a] && !isBorder[b]) { u = b; v = a; }
        else if (!verts[b].locked && verts[a].onCrease && !verts[b].onCrease) { u = b; v = a; }

        Quadric Qs = verts[u].Q + verts[v].Q;
        Vec3 pOpt;
        if (verts[v].locked || (isBorder[v] && !isBorder[u]) || (verts[v].onCrease && !verts[u].onCrease)) {
            pOpt = verts[v].pos;
        } else {
            Vec3 ed = verts[v].pos - verts[u].pos;
            float el = length(ed);
            double dx = ed.x, dy = ed.y, dz = ed.z;
            double ux = verts[u].pos.x, uy = verts[u].pos.y, uz = verts[u].pos.z;
            double adx = Qs.q[0]*dx + Qs.q[1]*dy + Qs.q[2]*dz;
            double ady = Qs.q[1]*dx + Qs.q[4]*dy + Qs.q[5]*dz;
            double adz = Qs.q[2]*dx + Qs.q[5]*dy + Qs.q[7]*dz;
            double qA = dx*adx + dy*ady + dz*adz;
            double qB = ux*adx + uy*ady + uz*adz + Qs.q[3]*dx + Qs.q[6]*dy + Qs.q[8]*dz;
            float tS = (qA > 1e-18) ? static_cast<float>(std::clamp(-qB / qA, 0.0, 1.0)) : 0.5f;
            Vec3 pSeg = verts[u].pos + ed * tS;
            Vec3 solved;
            if (Qs.solveOptimal(solved) && length(solved - (verts[u].pos + verts[v].pos) * 0.5f) <= el * 0.85f + 1e-5f &&
                Qs.evaluateRaw(solved) <= Qs.evaluateRaw(pSeg)) {
                pOpt = solved;
            } else {
                pOpt = pSeg;
            }
            pOpt = lat.snap(pOpt);
        }

        double rawQ = Qs.evaluateRaw(pOpt);
        double qErr = Qs.evaluateWorldError(pOpt);
        float el = length(verts[v].pos - verts[u].pos);
        float cavD = std::abs(verts[u].cav - verts[v].cav);
        double cavErr = static_cast<double>(el * cavD) * 0.25;
        double avgW = (Qs.planeCount > 0.5) ? (Qs.weight / Qs.planeCount) : 1e-6;
        double lockM = verts[v].locked ? 2.0 : 1.0;
        double creasePen = (verts[u].onCrease && !verts[v].onCrease) ? 100.0 : 1.0;
        outC = { rawQ + (cavErr*cavErr*14.0) * lockM * std::max(avgW, 1e-6) * creasePen,
                 std::max(qErr * 0.72, cavErr), u, v, ver[u], ver[v], pOpt };
        return true;
    };

    for (const auto& kv : edgeTris) {
        Cand c;
        if (evalEdge(static_cast<uint32_t>(kv.first >> 32), static_cast<uint32_t>(kv.first & 0xFFFFFFFFu), c)) pq.push(c);
    }

    std::vector<uint32_t> nU, nV;
    auto canCollapse = [&](uint32_t u, uint32_t v, const Vec3& pOpt) -> bool {
        if (verts[u].locked) return false;
        nU.clear(); nV.clear();
        uint32_t sharedT = 0;
        for (uint32_t t : verts[u].tris) {
            if (!tris[t].alive) continue;
            bool hv = false;
            uint32_t third = 0xFFFFFFFFu;
            for (int k = 0; k < 3; ++k) {
                uint32_t w = tris[t].v[k];
                if (w == v) hv = true;
                else if (w != u) { nU.push_back(w); third = w; }
            }
            if (hv) {
                sharedT++;
                // TRIAL C INVARIANT: Never delete a triangle that owns a locked seam edge (v, third)!
                // Deleting (u, v, third) would erase seam edge (v, third) and rip a T-junction crack!
                if (verts[v].locked && third != 0xFFFFFFFFu) {
                    if (verts[third].locked || lockedSeamEdges.count(eKey(v, third))) return false;
                }
            }
        }
        if (sharedT == 0) return false;
        // Never pinch across two opposite open-border vertices via an interior chord
        if (isBorder[u] && isBorder[v] && sharedT >= 2) return false;
        // Never collapse an open-border vertex onto a locked interior/seam vertex if it eats a seam
        if (isBorder[u] && verts[v].locked) return false;
        for (uint32_t t : verts[v].tris) {
            if (!tris[t].alive) continue;
            for (int k = 0; k < 3; ++k) {
                uint32_t w = tris[t].v[k];
                if (w != v && w != u) nV.push_back(w);
            }
        }
        std::sort(nU.begin(), nU.end()); nU.erase(std::unique(nU.begin(), nU.end()), nU.end());
        std::sort(nV.begin(), nV.end()); nV.erase(std::unique(nV.begin(), nV.end()), nV.end());
        uint32_t com = 0; size_t i = 0, j = 0;
        while (i < nU.size() && j < nV.size()) {
            if (nU[i] == nV[j]) { com++; i++; j++; }
            else if (nU[i] < nV[j]) i++; else j++;
        }
        if (com != sharedT) return false; // Strict topological Link Condition!

        auto checkFlip = [&](uint32_t vid) -> bool {
            for (uint32_t t : verts[vid].tris) {
                if (!tris[t].alive) continue;
                uint32_t a = tris[t].v[0], b = tris[t].v[1], c = tris[t].v[2];
                bool hu = (a==u||b==u||c==u), hv = (a==v||b==v||c==v);
                if (hu && hv) continue;
                Vec3 p0 = (a==u||a==v)?pOpt:verts[a].pos;
                Vec3 p1 = (b==u||b==v)?pOpt:verts[b].pos;
                Vec3 p2 = (c==u||c==v)?pOpt:verts[c].pos;
                Vec3 cr = cross(p1 - p0, p2 - p0);
                float l = length(cr);
                if (l <= 1e-11f) return false;
                if (dot(cr * (1.0f / l), tris[t].fn) < 0.25f) return false;
            }
            return true;
        };
        return checkFlip(u) && checkFlip(v);
    };

    uint32_t aliveT = 0;
    for (const auto& t : tris) if (t.alive) aliveT++;
    double maxErr = 0.0;
    std::vector<uint32_t> nbrs;

    while (aliveT > targetTris && !pq.empty()) {
        Cand c = pq.top(); pq.pop();
        if (!verts[c.u].alive || !verts[c.v].alive) continue;
        if (ver[c.u] != c.vu || ver[c.v] != c.vv || verts[c.u].locked) continue;
        if (!canCollapse(c.u, c.v, c.pOpt)) continue;

        maxErr = std::max(maxErr, c.wErr);
        uint32_t u = c.u, v = c.v;
        verts[u].alive = false;
        vertRep[u] = v;
        if (!verts[v].locked) {
            float dU = length(c.pOpt - verts[u].pos), dV = length(c.pOpt - verts[v].pos);
            float tB = (dU + dV > 1e-8f) ? (dV / (dU + dV)) : 0.5f;
            verts[v].pos = c.pOpt;
            verts[v].norm = normalize(verts[v].norm * (1.0f - tB) + verts[u].norm * tB);
            verts[v].cav = verts[v].cav * (1.0f - tB) + verts[u].cav * tB;
            verts[v].inten = verts[v].inten * (1.0f - tB) + verts[u].inten * tB;
            verts[v].rgb = verts[v].rgb * (1.0f - tB) + verts[u].rgb * tB;
            verts[v].hasRgb |= verts[u].hasRgb;
            verts[v].onCrease |= verts[u].onCrease;
            verts[v].globalId = 0xFFFFFFFFu;
        }
        verts[v].Q += verts[u].Q;
        ver[v]++;

        for (uint32_t t : verts[u].tris) {
            if (!tris[t].alive) continue;
            bool hv = (tris[t].v[0]==v || tris[t].v[1]==v || tris[t].v[2]==v);
            if (hv) { tris[t].alive = false; aliveT--; }
            else {
                for (int k = 0; k < 3; ++k) if (tris[t].v[k] == u) tris[t].v[k] = v;
                verts[v].tris.push_back(t);
            }
        }
        verts[u].tris.clear();

        nbrs.clear();
        size_t wr = 0;
        for (uint32_t t : verts[v].tris) {
            if (!tris[t].alive) continue;
            verts[v].tris[wr++] = t;
            tris[t].fn = normalize(cross(verts[tris[t].v[1]].pos - verts[tris[t].v[0]].pos,
                                         verts[tris[t].v[2]].pos - verts[tris[t].v[0]].pos));
            for (int k = 0; k < 3; ++k) {
                uint32_t w = tris[t].v[k];
                if (w != v && verts[w].alive) nbrs.push_back(w);
            }
        }
        verts[v].tris.resize(wr);
        std::sort(nbrs.begin(), nbrs.end());
        nbrs.erase(std::unique(nbrs.begin(), nbrs.end()), nbrs.end());
        for (uint32_t w : nbrs) {
            Cand nc;
            if (evalEdge(v, w, nc)) pq.push(nc);
        }
    }

    // Build coarse triangle list
    struct CTri {
        uint32_t origIdx;
        uint32_t v[3];
        uint32_t dof[3]; // Broken-P1 normal DOF per corner (split across sharp creases!)
        Vec3 p0, p1, p2, fn;
        Vec3 cn[3];
        float mnX, mnY, mnZ, mxX, mxY, mxZ;
    };
    std::vector<CTri> cTris;
    cTris.reserve(aliveT);
    std::vector<int32_t> t2c(nt, -1);
    for (uint32_t t = 0; t < nt; ++t) {
        if (!tris[t].alive) continue;
        uint32_t a = tris[t].v[0], b = tris[t].v[1], c = tris[t].v[2];
        if (a == b || b == c || c == a) continue;
        CTri ct;
        ct.origIdx = t;
        ct.v[0] = a; ct.v[1] = b; ct.v[2] = c;
        ct.p0 = verts[a].pos; ct.p1 = verts[b].pos; ct.p2 = verts[c].pos;
        ct.fn = normalize(cross(ct.p1 - ct.p0, ct.p2 - ct.p0));
        ct.cn[0] = tris[t].cn[0]; ct.cn[1] = tris[t].cn[1]; ct.cn[2] = tris[t].cn[2];
        ct.mnX = std::min({ct.p0.x, ct.p1.x, ct.p2.x}); ct.mxX = std::max({ct.p0.x, ct.p1.x, ct.p2.x});
        ct.mnY = std::min({ct.p0.y, ct.p1.y, ct.p2.y}); ct.mxY = std::max({ct.p0.y, ct.p1.y, ct.p2.y});
        ct.mnZ = std::min({ct.p0.z, ct.p1.z, ct.p2.z}); ct.mxZ = std::max({ct.p0.z, ct.p1.z, ct.p2.z});
        t2c[t] = static_cast<int32_t>(cTris.size());
        cTris.push_back(ct);
    }

    // Assign Broken-P1 vs Continuous-P1 normal DOFs!
    // In Broken-P1: triangles sharing vertex v belong to the SAME normal DOF iff they are in the same
    // smooth cluster (connected via dihedral angle <= creaseDeg). Across a 90° arris, each face side
    // gets its own independent normal DOF -> ZERO normal bleeding across architectural corners!
    std::vector<uint32_t> dofVert;
    std::vector<uint8_t> dofLocked;
    std::vector<Vec3> dofInitN;
    std::vector<int32_t> dofToFree;

    std::vector<std::vector<std::pair<uint32_t, int>>> vCorners(nv);
    for (uint32_t ci = 0; ci < cTris.size(); ++ci)
        for (int k = 0; k < 3; ++k) vCorners[cTris[ci].v[k]].push_back({ci, k});

    for (uint32_t v = 0; v < nv; ++v) {
        auto& cs = vCorners[v];
        if (cs.empty()) continue;
        if (femMode != FemMode::BrokenP1) {
            uint32_t dId = static_cast<uint32_t>(dofVert.size());
            dofVert.push_back(v);
            dofLocked.push_back(verts[v].locked ? 1 : 0);
            dofInitN.push_back(verts[v].norm);
            for (auto [ci, k] : cs) cTris[ci].dof[k] = dId;
        } else {
            // Connected components of incident corners under dot(fn_a, fn_b) >= creaseCos
            std::vector<int> comp(cs.size(), -1);
            int nComp = 0;
            for (size_t i = 0; i < cs.size(); ++i) {
                if (comp[i] >= 0) continue;
                int cid = nComp++;
                std::vector<size_t> st = {i};
                comp[i] = cid;
                Vec3 nSum{0,0,0};
                while (!st.empty()) {
                    size_t u = st.back(); st.pop_back();
                    const Vec3& fu = cTris[cs[u].first].fn;
                    nSum += fu;
                    for (size_t j = 0; j < cs.size(); ++j) {
                        if (comp[j] < 0 && dot(fu, cTris[cs[j].first].fn) >= creaseCos) {
                            comp[j] = cid;
                            st.push_back(j);
                        }
                    }
                }
                uint32_t dId = static_cast<uint32_t>(dofVert.size());
                dofVert.push_back(v);
                dofLocked.push_back(verts[v].locked ? 1 : 0);
                // If locked seam vertex, preserve exact incoming corner normal of this component!
                Vec3 initN = verts[v].locked ? normalize(cTris[cs[i].first].cn[cs[i].second]) : normalize(nSum);
                dofInitN.push_back(initN);
                for (size_t j = 0; j < cs.size(); ++j)
                    if (comp[j] == cid) cTris[cs[j].first].dof[cs[j].second] = dId;
            }
        }
    }

    const uint32_t nDof = static_cast<uint32_t>(dofVert.size());
    dofToFree.assign(nDof, -1);
    std::vector<uint32_t> freeToDof;
    for (uint32_t d = 0; d < nDof; ++d) {
        if (!dofLocked[d]) {
            dofToFree[d] = static_cast<int32_t>(freeToDof.size());
            freeToDof.push_back(d);
        }
    }
    const uint32_t nFreeD = static_cast<uint32_t>(freeToDof.size());

    // Exact 3-point degree-2 Hammer-Stroud Consistent FEM L2 Projection (skipped in NaiveQem!)
    std::vector<Vec3> solvedDofN = dofInitN;
    if (femMode != FemMode::NaiveQem && nFreeD > 0 && !cTris.empty() && !origTris.empty()) {
        auto findRep = [&](uint32_t x) -> uint32_t {
            uint32_t r = x;
            while (vertRep[r] != r) r = vertRep[r];
            while (vertRep[x] != r) { uint32_t nxt = vertRep[x]; vertRep[x] = r; x = nxt; }
            return r;
        };

        std::vector<double> diag(nFreeD, 0.0), rNx(nFreeD, 0.0), rNy(nFreeD, 0.0), rNz(nFreeD, 0.0), rCav(nFreeD, 0.0);
        std::vector<std::vector<std::pair<uint32_t, double>>> off(nFreeD);
        auto addOff = [&](uint32_t a, uint32_t b, double w) {
            for (auto& kv : off[a]) if (kv.first == b) { kv.second += w; return; }
            off[a].push_back({b, w});
        };

        constexpr float qB[3][3] = {
            {2.0f/3.0f, 1.0f/6.0f, 1.0f/6.0f},
            {1.0f/6.0f, 2.0f/3.0f, 1.0f/6.0f},
            {1.0f/6.0f, 1.0f/6.0f, 2.0f/3.0f}
        };
        std::vector<uint32_t> seedC;
        seedC.reserve(24);

        // Per-group CSR uniform grid over coarse-triangle AABBs (replaces O(nOrig * nCoarse) scan -> 3.1x speedup!)
        const uint32_t nCT = static_cast<uint32_t>(cTris.size());
        float gMnX = 1e30f, gMnY = 1e30f, gMnZ = 1e30f;
        float gMxX = -1e30f, gMxY = -1e30f, gMxZ = -1e30f;
        for (const auto& ct : cTris) {
            gMnX = std::min(gMnX, ct.mnX); gMxX = std::max(gMxX, ct.mxX);
            gMnY = std::min(gMnY, ct.mnY); gMxY = std::max(gMxY, ct.mxY);
            gMnZ = std::min(gMnZ, ct.mnZ); gMxZ = std::max(gMxZ, ct.mxZ);
        }
        float gEx = std::max(gMxX - gMnX, 1e-4f);
        float gEy = std::max(gMxY - gMnY, 1e-4f);
        float gEz = std::max(gMxZ - gMnZ, 1e-4f);
        float targetCells = std::clamp(static_cast<float>(nCT) * 0.5f, 8.0f, 4096.0f);
        float vol = gEx * gEy * gEz;
        float hTarget = std::cbrt(std::max(vol / targetCells, 1e-12f));
        int gx = std::clamp(static_cast<int>(std::ceil(gEx / hTarget)), 1, 24);
        int gy = std::clamp(static_cast<int>(std::ceil(gEy / hTarget)), 1, 24);
        int gz = std::clamp(static_cast<int>(std::ceil(gEz / hTarget)), 1, 24);
        float hx = gEx / gx, hy = gEy / gy, hz = gEz / gz;
        float invHx = 1.0f / hx, invHy = 1.0f / hy, invHz = 1.0f / hz;
        float hMin = std::min({hx, hy, hz});
        const int gCells = gx * gy * gz;
        auto cellIdx = [&](int ix, int iy, int iz) -> int { return (ix * gy + iy) * gz + iz; };

        std::vector<uint32_t> gOff(gCells + 1, 0);
        for (uint32_t ci = 0; ci < nCT; ++ci) {
            const auto& ct = cTris[ci];
            int x0 = std::clamp(static_cast<int>((ct.mnX - gMnX) * invHx), 0, gx - 1);
            int x1 = std::clamp(static_cast<int>((ct.mxX - gMnX) * invHx), 0, gx - 1);
            int y0 = std::clamp(static_cast<int>((ct.mnY - gMnY) * invHy), 0, gy - 1);
            int y1 = std::clamp(static_cast<int>((ct.mxY - gMnY) * invHy), 0, gy - 1);
            int z0 = std::clamp(static_cast<int>((ct.mnZ - gMnZ) * invHz), 0, gz - 1);
            int z1 = std::clamp(static_cast<int>((ct.mxZ - gMnZ) * invHz), 0, gz - 1);
            for (int ix = x0; ix <= x1; ++ix)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int iz = z0; iz <= z1; ++iz)
                        gOff[cellIdx(ix, iy, iz) + 1]++;
        }
        for (int c = 0; c < gCells; ++c) gOff[c + 1] += gOff[c];
        std::vector<uint32_t> gData(gOff[gCells]), gCur = gOff;
        for (uint32_t ci = 0; ci < nCT; ++ci) {
            const auto& ct = cTris[ci];
            int x0 = std::clamp(static_cast<int>((ct.mnX - gMnX) * invHx), 0, gx - 1);
            int x1 = std::clamp(static_cast<int>((ct.mxX - gMnX) * invHx), 0, gx - 1);
            int y0 = std::clamp(static_cast<int>((ct.mnY - gMnY) * invHy), 0, gy - 1);
            int y1 = std::clamp(static_cast<int>((ct.mxY - gMnY) * invHy), 0, gy - 1);
            int z0 = std::clamp(static_cast<int>((ct.mnZ - gMnZ) * invHz), 0, gz - 1);
            int z1 = std::clamp(static_cast<int>((ct.mxZ - gMnZ) * invHz), 0, gz - 1);
            for (int ix = x0; ix <= x1; ++ix)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int iz = z0; iz <= z1; ++iz)
                        gData[gCur[cellIdx(ix, iy, iz)]++] = ci;
        }
        std::vector<uint32_t> triStamp(nCT, 0);
        uint32_t curStamp = 0;
        const int maxRing = std::max({gx, gy, gz});

        for (const auto& ot : origTris) {
            const Vec3& op0 = origPos[ot.v[0]], &op1 = origPos[ot.v[1]], &op2 = origPos[ot.v[2]];
            const double qw = static_cast<double>(ot.area) / 3.0;
            seedC.clear();
            uint32_t reps[3] = {findRep(ot.v[0]), findRep(ot.v[1]), findRep(ot.v[2])};
            for (int r = 0; r < 3; ++r) {
                for (uint32_t ti : verts[reps[r]].tris) if (t2c[ti] >= 0) seedC.push_back(static_cast<uint32_t>(t2c[ti]));
            }

            for (int q = 0; q < 3; ++q) {
                float u0 = qB[q][0], u1 = qB[q][1], u2 = qB[q][2];
                Vec3 qp = op0*u0 + op1*u1 + op2*u2;
                Vec3 qn = normalize(ot.cn[0]*u0 + ot.cn[1]*u1 + ot.cn[2]*u2);
                float qcav = origCav[ot.v[0]]*u0 + origCav[ot.v[1]]*u1 + origCav[ot.v[2]]*u2;

                int32_t bestC = -1; float bestD2 = 1e30f; float bl0=1, bl1=0, bl2=0;
                int32_t fbC = -1; float fbD2 = 1e30f; float fl0=1, fl1=0, fl2=0;
                const float orientMin = (femMode == FemMode::BrokenP1) ? std::min(creaseCos, 0.45f) : 0.05f;
                ++curStamp;

                auto testC = [&](uint32_t ci) {
                    if (triStamp[ci] == curStamp) return;
                    triStamp[ci] = curStamp;
                    const auto& ct = cTris[ci];
                    float dx = (qp.x < ct.mnX) ? (ct.mnX - qp.x) : ((qp.x > ct.mxX) ? (qp.x - ct.mxX) : 0.0f);
                    float dy = (qp.y < ct.mnY) ? (ct.mnY - qp.y) : ((qp.y > ct.mxY) ? (qp.y - ct.mxY) : 0.0f);
                    float dz = (qp.z < ct.mnZ) ? (ct.mnZ - qp.z) : ((qp.z > ct.mxZ) ? (qp.z - ct.mxZ) : 0.0f);
                    float lb = dx*dx + dy*dy + dz*dz;
                    if (lb >= bestD2 && (bestC >= 0 || lb >= fbD2)) return;
                    float l0, l1, l2;
                    Vec3 cp = closestPointOnTriBary(qp, ct.p0, ct.p1, ct.p2, l0, l1, l2);
                    float d2 = lengthSq(qp - cp);
                    if (dot(ct.fn, ot.fn) >= orientMin) {
                        if (d2 < bestD2) { bestD2 = d2; bestC = static_cast<int32_t>(ci); bl0=l0; bl1=l1; bl2=l2; }
                    } else if (d2 < fbD2) {
                        fbD2 = d2; fbC = static_cast<int32_t>(ci); fl0=l0; fl1=l1; fl2=l2;
                    }
                };
                for (uint32_t ci : seedC) testC(ci);
                if (bestD2 > 1e-10f) {
                    // Exact conservative ring-expanding grid search!
                    int cx = std::clamp(static_cast<int>((qp.x - gMnX) * invHx), 0, gx - 1);
                    int cy = std::clamp(static_cast<int>((qp.y - gMnY) * invHy), 0, gy - 1);
                    int cz = std::clamp(static_cast<int>((qp.z - gMnZ) * invHz), 0, gz - 1);
                    for (int r = 0; r < maxRing; ++r) {
                        if (r > 0) {
                            // Exact distance from qp to the inner faces of the visited box [c-(r-1), c+(r-1)];
                            // faces lying on the grid boundary drop out (nothing beyond them).
                            float lb = 1e30f; int lo, hi;
                            lo = cx - (r - 1); hi = cx + (r - 1);
                            if (lo > 0) lb = std::min(lb, qp.x - (gMnX + lo * hx));
                            if (hi < gx - 1) lb = std::min(lb, (gMnX + (hi + 1) * hx) - qp.x);
                            lo = cy - (r - 1); hi = cy + (r - 1);
                            if (lo > 0) lb = std::min(lb, qp.y - (gMnY + lo * hy));
                            if (hi < gy - 1) lb = std::min(lb, (gMnY + (hi + 1) * hy) - qp.y);
                            lo = cz - (r - 1); hi = cz + (r - 1);
                            if (lo > 0) lb = std::min(lb, qp.z - (gMnZ + lo * hz));
                            if (hi < gz - 1) lb = std::min(lb, (gMnZ + (hi + 1) * hz) - qp.z);
                            if (lb >= 1e29f) break;  // whole grid visited
                            lb = std::max(0.0f, lb - 1e-6f * hMin);  // float slack vs truncating cell assignment
                            if (bestC >= 0 && lb * lb >= bestD2) break;
                        }
                        int x0 = std::max(0, cx - r), x1 = std::min(gx - 1, cx + r);
                        int y0 = std::max(0, cy - r), y1 = std::min(gy - 1, cy + r);
                        int z0 = std::max(0, cz - r), z1 = std::min(gz - 1, cz + r);
                        for (int ix = x0; ix <= x1; ++ix) {
                            bool onX = (ix == cx - r || ix == cx + r);
                            for (int iy = y0; iy <= y1; ++iy) {
                                bool onXY = onX || (iy == cy - r || iy == cy + r);
                                for (int iz = z0; iz <= z1; ++iz) {
                                    if (r > 0 && !onXY && iz != cz - r && iz != cz + r) continue;
                                    int cId = cellIdx(ix, iy, iz);
                                    for (uint32_t k = gOff[cId]; k < gOff[cId + 1]; ++k) testC(gData[k]);
                                }
                            }
                        }
                    }
                }
                if (bestC < 0) { bestC = fbC; bl0=fl0; bl1=fl1; bl2=fl2; }
                if (bestC < 0) continue;

                const auto& ct = cTris[bestC];
                const float lam[3] = {bl0, bl1, bl2};
                double lNx=0, lNy=0, lNz=0, lCav=0;
                for (int k = 0; k < 3; ++k) {
                    uint32_t dk = ct.dof[k];
                    if (dofToFree[dk] < 0) {
                        lNx += lam[k] * dofInitN[dk].x;
                        lNy += lam[k] * dofInitN[dk].y;
                        lNz += lam[k] * dofInitN[dk].z;
                        lCav += lam[k] * verts[ct.v[k]].cav;
                    }
                }
                double tNx = qn.x - lNx, tNy = qn.y - lNy, tNz = qn.z - lNz, tCav = qcav - lCav;
                for (int a = 0; a < 3; ++a) {
                    int32_t fa = dofToFree[ct.dof[a]];
                    if (fa < 0) continue;
                    double wla = qw * lam[a];
                    uint32_t fua = static_cast<uint32_t>(fa);
                    diag[fua] += wla * lam[a];
                    rNx[fua] += wla * tNx; rNy[fua] += wla * tNy; rNz[fua] += wla * tNz;
                    rCav[fua] += wla * tCav;
                    for (int b = 0; b < 3; ++b) {
                        if (b == a) continue;
                        int32_t fb = dofToFree[ct.dof[b]];
                        if (fb < 0) continue;
                        addOff(fua, static_cast<uint32_t>(fb), wla * lam[b]);
                    }
                }
            }
        }

        double sumD = 0.0;
        for (double d : diag) sumD += d;
        double avgD = sumD / std::max(1.0, static_cast<double>(nFreeD));

        std::vector<double> sNx(nFreeD), sNy(nFreeD), sNz(nFreeD), sCav(nFreeD);
        for (uint32_t i = 0; i < nFreeD; ++i) {
            uint32_t dId = freeToDof[i];
            sNx[i] = dofInitN[dId].x; sNy[i] = dofInitN[dId].y; sNz[i] = dofInitN[dId].z;
            sCav[i] = verts[dofVert[dId]].cav;
            double reg = std::max(diag[i] * 0.015, avgD * 0.003) + 1e-12;
            diag[i] += reg;
            rNx[i] += reg * sNx[i]; rNy[i] += reg * sNy[i]; rNz[i] += reg * sNz[i]; rCav[i] += reg * sCav[i];
        }
        for (int iter = 0; iter < 20; ++iter) {
            for (uint32_t i = 0; i < nFreeD; ++i) {
                double sx = rNx[i], sy = rNy[i], sz = rNz[i], sc = rCav[i];
                for (auto [j, w] : off[i]) { sx -= w*sNx[j]; sy -= w*sNy[j]; sz -= w*sNz[j]; sc -= w*sCav[j]; }
                double invD = 1.0 / diag[i];
                sNx[i] = sx * invD; sNy[i] = sy * invD; sNz[i] = sz * invD;
                sCav[i] = std::clamp(sc * invD, 0.0, 1.0);
            }
        }
        std::vector<Vec3> dofFaceN(nDof, Vec3{0.0f, 0.0f, 0.0f});
        for (const auto& ct : cTris) {
            float area2 = length(cross(ct.p1 - ct.p0, ct.p2 - ct.p0));
            Vec3 wf = ct.fn * std::max(area2, 1e-8f);
            for (int k = 0; k < 3; ++k) dofFaceN[ct.dof[k]] = dofFaceN[ct.dof[k]] + wf;
        }
        for (uint32_t i = 0; i < nFreeD; ++i) {
            uint32_t dId = freeToDof[i];
            Vec3 fn{static_cast<float>(sNx[i]), static_cast<float>(sNy[i]), static_cast<float>(sNz[i])};
            Vec3 nOut = (lengthSq(fn) > 1e-8f) ? normalize(fn) : dofInitN[dId];
            if (lengthSq(dofFaceN[dId]) > 1e-12f) {
                Vec3 refN = normalize(dofFaceN[dId]);
                float dRef = dot(nOut, refN);
                if (dRef < 0.05f) {
                    nOut = normalize(nOut + refN * (0.15f - dRef));
                }
            }
            solvedDofN[dId] = nOut;
            uint32_t lv = dofVert[dId];
            verts[lv].cav = static_cast<float>(sCav[i]);
            verts[lv].norm = solvedDofN[dId];
            verts[lv].globalId = 0xFFFFFFFFu;
        }
    }

    // Emit surviving coarse triangles + fitted corner normals!
    std::vector<uint32_t> handle(nv, 0xFFFFFFFFu);
    out.triVerts.reserve(cTris.size() * 3);
    out.cornerNorm.reserve(cTris.size() * 3);
    for (const auto& ct : cTris) {
        for (int k = 0; k < 3; ++k) {
            uint32_t lv = ct.v[k];
            if (handle[lv] == 0xFFFFFFFFu) {
                if (verts[lv].locked && verts[lv].globalId != 0xFFFFFFFFu) {
                    handle[lv] = verts[lv].globalId;
                } else {
                    uint32_t nid = static_cast<uint32_t>(out.newPos.size());
                    out.newPos.push_back(verts[lv].pos);
                    out.newNorm.push_back(verts[lv].norm);
                    out.newCav.push_back(verts[lv].cav);
                    out.newInt.push_back(verts[lv].inten);
                    out.newRgb.push_back(verts[lv].rgb);
                    out.newHasRgb.push_back(verts[lv].hasRgb);
                    handle[lv] = nid | 0x80000000u;
                }
            }
            out.triVerts.push_back(handle[lv]);
            Vec3 cn = solvedDofN[ct.dof[k]];
            if (!dofLocked[ct.dof[k]]) {
                float dFace = dot(cn, ct.fn);
                if (dFace < 0.02f) {
                    cn = normalize(cn + ct.fn * (0.10f - dFace));
                }
            }
            out.cornerNorm.push_back(cn);
        }
    }
    out.localError = static_cast<float>(maxErr);
    return out;
}

static void writeVmh1Split(
    const std::string& path,
    const MeshData& m,
    const std::vector<const MacroCluster*>& selected
) {
    // Emit clean VMH2 (per-corner normal preserved so Broken-P1 sharp creases render razor-sharp!)
    // Format: magic="VMH2", u32 nCorners (=3*nt), u32 nt,
    //         pos[nC*3 f32], norm[nC*3 f32], cav[nC f32], inten[nC f32], rgb[nC*3 f32], hasRgb[nC u8],
    //         triAtomId[nt u32], triLod[nt u8]
    size_t nt = 0;
    for (auto* cl : selected) nt += cl->tris.size() / 3;
    size_t nC = nt * 3;
    std::vector<float> pos(nC * 3), norm(nC * 3), cav(nC), inten(nC), rgb(nC * 3);
    std::vector<uint8_t> hasRgb(nC), triLod(nt);
    std::vector<uint32_t> triAtom(nt);

    size_t ci = 0, ti = 0;
    for (auto* cl : selected) {
        size_t cnt = cl->tris.size() / 3;
        for (size_t t = 0; t < cnt; ++t) {
            triAtom[ti] = cl->sourceAtomId;
            triLod[ti] = static_cast<uint8_t>(cl->lod);
            ti++;
            for (int k = 0; k < 3; ++k) {
                uint32_t v = cl->tris[t*3 + k];
                pos[ci*3] = m.pos[v].x; pos[ci*3+1] = m.pos[v].y; pos[ci*3+2] = m.pos[v].z;
                const Vec3& cn = cl->cornerNorm[t*3 + k];
                norm[ci*3] = cn.x; norm[ci*3+1] = cn.y; norm[ci*3+2] = cn.z;
                cav[ci] = m.cav[v];
                inten[ci] = m.inten[v];
                rgb[ci*3] = m.rgb[v].x; rgb[ci*3+1] = m.rgb[v].y; rgb[ci*3+2] = m.rgb[v].z;
                hasRgb[ci] = m.hasRgb[v];
                ci++;
            }
        }
    }
    std::ofstream out(path, std::ios::binary);
    const char magic[4] = {'V','M','H','2'};
    uint32_t nc32 = static_cast<uint32_t>(nC), nt32 = static_cast<uint32_t>(nt);
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&nc32), 4);
    out.write(reinterpret_cast<const char*>(&nt32), 4);
    out.write(reinterpret_cast<const char*>(pos.data()), nC * 12);
    out.write(reinterpret_cast<const char*>(norm.data()), nC * 12);
    out.write(reinterpret_cast<const char*>(cav.data()), nC * 4);
    out.write(reinterpret_cast<const char*>(inten.data()), nC * 4);
    out.write(reinterpret_cast<const char*>(rgb.data()), nC * 12);
    out.write(reinterpret_cast<const char*>(hasRgb.data()), nC);
    out.write(reinterpret_cast<const char*>(triAtom.data()), nt * 4);
    out.write(reinterpret_cast<const char*>(triLod.data()), nt);
    out.close();
}

struct Frustum6 {
    Vec3 n[6];
    float d[6];
    bool valid = false;
    void initLookAt(const Vec3& eye, const Vec3& tgt, float vfovDeg, float aspect, float nearD = 0.1f, float farD = 5000.0f) {
        Vec3 fwd = normalize(tgt - eye);
        Vec3 upRef = (std::fabs(fwd.z) > 0.98f) ? Vec3{0,1,0} : Vec3{0,0,1};
        Vec3 right = normalize(cross(fwd, upRef));
        Vec3 up = normalize(cross(right, fwd));
        float th = std::tan(vfovDeg * 0.5f * 3.14159265f / 180.0f);
        float tw = th * aspect;
        // Inward-facing plane normals: dot(n, p) + d >= -r => intersects frustum
        auto setP = [&](int idx, const Vec3& normal, const Vec3& pt) {
            n[idx] = normalize(normal);
            d[idx] = -dot(n[idx], pt);
        };
        setP(0, fwd, eye + fwd * nearD);                       // near
        setP(1, fwd * -1.0f, eye + fwd * farD);                // far
        setP(2, normalize(fwd * tw + right), eye);             // left
        setP(3, normalize(fwd * tw - right), eye);             // right
        setP(4, normalize(fwd * th + up), eye);                // bottom
        setP(5, normalize(fwd * th - up), eye);                // top
        valid = true;
    }
    bool intersects(const Sphere& s) const {
        if (!valid) return true;
        for (int i = 0; i < 6; ++i) {
            if (dot(n[i], s.c) + d[i] < -s.r) return false;
        }
        return true;
    }
};

static size_t countOpenEdgesExact(const MeshData& /*m*/, const std::vector<const MacroCluster*>& sel) {
    // Count half-edges on exact global vertex IDs via flat uint64 sort-scan (~10-20x faster than unordered_map!)
    size_t totalEdges = 0;
    for (auto* cl : sel) totalEdges += cl->tris.size();
    std::vector<uint64_t> edges;
    edges.reserve(totalEdges);
    for (auto* cl : sel) {
        const size_t nt = cl->tris.size() / 3;
        const uint32_t* tPtr = cl->tris.data();
        for (size_t t = 0; t < nt; ++t) {
            uint32_t v0 = tPtr[t*3], v1 = tPtr[t*3+1], v2 = tPtr[t*3+2];
            uint32_t a, b;
            a = v0; b = v1; if (a > b) std::swap(a, b);
            edges.push_back((static_cast<uint64_t>(a) << 32) | b);
            a = v1; b = v2; if (a > b) std::swap(a, b);
            edges.push_back((static_cast<uint64_t>(a) << 32) | b);
            a = v2; b = v0; if (a > b) std::swap(a, b);
            edges.push_back((static_cast<uint64_t>(a) << 32) | b);
        }
    }
    std::sort(edges.begin(), edges.end());
    size_t open = 0;
    const size_t n = edges.size();
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && edges[j] == edges[i]) ++j;
        if (j - i == 1) ++open;
        i = j;
    }
    return open;
}

static inline float projectErrPx(float err, const Sphere& s, const Vec3& cam, float projScale) {
    if (err < 0.0f) return 0.0f;
    if (err > 1e20f) return 1e20f;
    float d = std::max(length(s.c - cam) - s.r, 0.08f);
    return (err * projScale) / d;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: vgm_forge_c <in.vmh1> <out_prefix> [options]\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    std::string inPath = argv[1];
    std::string outPrefix = argv[2];
    uint32_t clusterTris = 2048;
    uint32_t groupSize = 4;
    int dyadicDepth = 7;
    float weldEps = 0.0f;
    float creaseDeg = 30.0f;
    FemMode femMode = FemMode::BrokenP1;
    uint32_t atomId = 101;
    int maxLods = 6;
    bool hasCam = false;
    Vec3 camPos{0.0f, 0.0f, 0.0f};
    Vec3 camTgt{1.0f, 0.0f, 0.0f};
    float camVfov = 56.0f;
    float camAspect = 16.0f / 9.0f;
    float camProjScale = 720.0f / (2.0f * std::tan(28.0f * 3.14159265f / 180.0f));
    Frustum6 frust;
    std::vector<Box3> trimList;
    std::vector<Box3> maskList;
    uint8_t excludeMaskExport = 0;
    bool hasPhysBubble = false;
    Vec3 physCenter{0.0f, 0.0f, 0.0f};
    float physRadius = 12.0f, physMaxErr = 0.05f;
    uint32_t pruneIslands = 0;
    float targetRatio = 0.50f;
    // --emit <csv>: none (default) | all | comma-separated subset of {lod0,root,cut1px,cut4px,culled,masked,phys_bubble}
    bool emitLod0 = false, emitRoot = false, emitCut1 = false, emitCut4 = false;
    bool emitCulled = false, emitMasked = false, emitPhys = false;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cluster-tris" && i + 1 < argc) clusterTris = std::stoul(argv[++i]);
        else if (a == "--group-size" && i + 1 < argc) groupSize = std::stoul(argv[++i]);
        else if (a == "--dyadic-depth" && i + 1 < argc) dyadicDepth = std::stoi(argv[++i]);
        else if (a == "--weld" && i + 1 < argc) weldEps = std::stof(argv[++i]);
        else if (a == "--crease-deg" && i + 1 < argc) creaseDeg = std::stof(argv[++i]);
        else if (a == "--atom-id" && i + 1 < argc) atomId = std::stoul(argv[++i]);
        else if (a == "--max-lods" && i + 1 < argc) maxLods = std::stoi(argv[++i]);
        else if (a == "--prune-islands" && i + 1 < argc) pruneIslands = std::stoul(argv[++i]);
        else if (a == "--target-ratio" && i + 1 < argc) targetRatio = std::stof(argv[++i]);
        else if (a == "--exclude-mask" && i + 1 < argc) excludeMaskExport = static_cast<uint8_t>(std::stoul(argv[++i]));
        else if (a == "--emit" && i + 1 < argc) {
            std::string csv = argv[++i];
            size_t pos = 0;
            while (pos <= csv.size()) {
                size_t comma = csv.find(',', pos);
                std::string tok = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
                if (tok == "none" || tok.empty()) {
                    // leave false
                } else if (tok == "all") {
                    emitLod0 = emitRoot = emitCut1 = emitCut4 = emitCulled = emitMasked = emitPhys = true;
                } else if (tok == "lod0") emitLod0 = true;
                else if (tok == "root") emitRoot = true;
                else if (tok == "cut1px") emitCut1 = true;
                else if (tok == "cut4px") emitCut4 = true;
                else if (tok == "culled") emitCulled = true;
                else if (tok == "masked") emitMasked = true;
                else if (tok == "phys_bubble") emitPhys = true;
                else {
                    std::cerr << "[ERROR] Unknown --emit target: '" << tok
                              << "' (expected none|all|lod0,root,cut1px,cut4px,culled,masked,phys_bubble)\n";
                    return 1;
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }
        else if (a == "--trim-box" && i + 6 < argc) {
            Box3 bx;
            bx.x0 = std::stof(argv[++i]); bx.x1 = std::stof(argv[++i]);
            bx.y0 = std::stof(argv[++i]); bx.y1 = std::stof(argv[++i]);
            bx.z0 = std::stof(argv[++i]); bx.z1 = std::stof(argv[++i]);
            trimList.push_back(bx);
        } else if (a == "--mask-box" && i + 7 < argc) {
            Box3 bx;
            bx.bit = static_cast<uint8_t>(std::stoul(argv[++i]) & 7u);
            bx.x0 = std::stof(argv[++i]); bx.x1 = std::stof(argv[++i]);
            bx.y0 = std::stof(argv[++i]); bx.y1 = std::stof(argv[++i]);
            bx.z0 = std::stof(argv[++i]); bx.z1 = std::stof(argv[++i]);
            maskList.push_back(bx);
        } else if (a == "--mode" && i + 1 < argc) {
            std::string ms = argv[++i];
            if (ms == "continuous") femMode = FemMode::ContinuousP1;
            else if (ms == "naive") femMode = FemMode::NaiveQem;
            else femMode = FemMode::BrokenP1;
        } else if (a == "--cam" && i + 4 < argc) {
            hasCam = true;
            camPos.x = std::stof(argv[++i]);
            camPos.y = std::stof(argv[++i]);
            camPos.z = std::stof(argv[++i]);
            camVfov = std::stof(argv[++i]);
            camProjScale = 720.0f / (2.0f * std::tan(camVfov * 0.5f * 3.14159265f / 180.0f));
        } else if (a == "--cam-lookat" && i + 8 < argc) {
            hasCam = true;
            camPos.x = std::stof(argv[++i]); camPos.y = std::stof(argv[++i]); camPos.z = std::stof(argv[++i]);
            camTgt.x = std::stof(argv[++i]); camTgt.y = std::stof(argv[++i]); camTgt.z = std::stof(argv[++i]);
            camVfov = std::stof(argv[++i]);
            camAspect = std::stof(argv[++i]);
            camProjScale = 720.0f / (2.0f * std::tan(camVfov * 0.5f * 3.14159265f / 180.0f));
            frust.initLookAt(camPos, camTgt, camVfov, camAspect);
        } else if (a == "--phys-bubble" && i + 5 < argc) {
            hasPhysBubble = true;
            physCenter.x = std::stof(argv[++i]); physCenter.y = std::stof(argv[++i]); physCenter.z = std::stof(argv[++i]);
            physRadius = std::stof(argv[++i]);
            physMaxErr = std::stof(argv[++i]);
        }
    }
    const float creaseCos = std::cos(creaseDeg * 3.14159265f / 180.0f);
    if (dyadicDepth < 0 || dyadicDepth > 30) {
        std::cerr << "[ERROR] --dyadic-depth must be in [0, 30], got " << dyadicDepth << "\n";
        return 1;
    }

    MeshData mesh;
    if (!loadVmh1(inPath, mesh, atomId)) {
        std::cerr << "Failed loading " << inPath << "\n";
        return 1;
    }
    std::printf("[vgm_forge] Loaded %s: %zu verts, %zu tris (mode=%s, clusterTris=%u, G=%u, dyadic_d=%d)\n",
                inPath.c_str(), mesh.pos.size(), mesh.tris.size() / 3,
                femMode == FemMode::BrokenP1 ? "broken_p1" : (femMode == FemMode::ContinuousP1 ? "continuous_p1" : "naive_qem"),
                clusterTris, groupSize, dyadicDepth);

    if (weldEps > 0.0f) weldVertices(mesh, weldEps);
    if (pruneIslands > 0) pruneTinyIslands(mesh, pruneIslands);
    if (!trimList.empty()) trimBoxes(mesh, trimList);
    if (femMode == FemMode::BrokenP1 && weldEps > 0.0f) {
        computeBrokenP1CornerNormals(mesh, creaseCos);
    }

    // Compute bounds & snap onto exact dyadic integer lattice
    Vec3 mn{1e30f,1e30f,1e30f}, mx{-1e30f,-1e30f,-1e30f};
    for (const auto& p : mesh.pos) {
        mn.x = std::min(mn.x, p.x); mn.y = std::min(mn.y, p.y); mn.z = std::min(mn.z, p.z);
        mx.x = std::max(mx.x, p.x); mx.y = std::max(mx.y, p.y); mx.z = std::max(mx.z, p.z);
    }
    Vec3 ctr{(mn.x + mx.x) * 0.5f, (mn.y + mx.y) * 0.5f, (mn.z + mx.z) * 0.5f};
    DyadicLattice lat;
    lat.init(dyadicDepth, ctr);
    double maxHalfSpan = std::max({
        std::abs(static_cast<double>(mx.x) - lat.originX),
        std::abs(static_cast<double>(mn.x) - lat.originX),
        std::abs(static_cast<double>(mx.y) - lat.originY),
        std::abs(static_cast<double>(mn.y) - lat.originY),
        std::abs(static_cast<double>(mx.z) - lat.originZ),
        std::abs(static_cast<double>(mn.z) - lat.originZ)
    });
    if (maxHalfSpan / lat.stepM > 32766.0) {
        int safeDepth = std::max(0, static_cast<int>(std::floor(std::log2(32766.0 / std::max(maxHalfSpan, 1e-6)))));
        std::cerr << "[ERROR] Mesh half-span (" << maxHalfSpan << " m, full span " << (2.0 * maxHalfSpan)
                  << " m) exceeds signed int16 .vgm_macro range at dyadic_depth=" << dyadicDepth
                  << " (step=" << (lat.stepM * 1000.0) << " mm, max full span="
                  << (2.0 * 32766.0 * lat.stepM) << " m). Use --dyadic-depth " << safeDepth << " or lower.\n";
        return 1;
    }
    for (auto& p : mesh.pos) p = lat.snap(p);
    // CRITICAL TOPOLOGICAL INVARIANT: Weld vertices that snapped onto the exact same dyadic lattice node!
    weldSnappedLattice(mesh, lat);
    std::printf("[Dyadic Lattice] depth=%d step=%.4f mm | bbox=(%.2f..%.2f, %.2f..%.2f, %.2f..%.2f)\n",
                lat.depth, lat.stepM * 1000.0, mn.x, mx.x, mn.y, mx.y, mn.z, mx.z);

    // Level 0 partitioning — partition triangles by exact generic --mask-box bitmask so 1-bit non-destructive
    // footprints (cutaways, sunken courts/kivas, chronological phases) have LOD0 edge precision!
    std::vector<std::vector<MacroCluster>> levels;
    if (!maskList.empty()) {
        std::unordered_map<uint8_t, std::vector<uint32_t>> bucketT;
        std::unordered_map<uint8_t, std::vector<Vec3>> bucketCN;
        size_t nt = mesh.tris.size() / 3;
        for (size_t t = 0; t < nt; ++t) {
            Vec3 c = (mesh.pos[mesh.tris[t*3]] + mesh.pos[mesh.tris[t*3+1]] + mesh.pos[mesh.tris[t*3+2]]) * (1.0f / 3.0f);
            uint8_t fm = 0;
            for (const auto& bx : maskList) if (bx.contains(c)) fm |= static_cast<uint8_t>(1u << bx.bit);
            auto& dstT = bucketT[fm];
            auto& dstCN = bucketCN[fm];
            for (int k = 0; k < 3; ++k) {
                dstT.push_back(mesh.tris[t*3+k]);
                dstCN.push_back(mesh.cornerNorm[t*3+k]);
            }
        }
        std::vector<MacroCluster> allL0;
        for (auto& kv : bucketT) {
            uint8_t fm = kv.first;
            auto part = partitionMacroClusters(mesh, kv.second, bucketCN[fm], clusterTris, 0, atomId);
            for (auto& cl : part) {
                cl.footprintMask = fm;
                allL0.push_back(std::move(cl));
            }
        }
        levels.push_back(std::move(allL0));
    } else {
        levels.push_back(partitionMacroClusters(mesh, mesh.tris, mesh.cornerNorm, clusterTris, 0, atomId));
    }

    for (auto& cl : levels[0]) {
        cl.ownError = -1.0f;
        cl.ownSphere = cl.cullSphere;
        cl.zoneMask = 1u;
    }
    std::printf("  LOD 0: %zu macro-clusters, %zu tris\n", levels[0].size(), mesh.tris.size() / 3);

    std::vector<DagGroup> groups;
    uint32_t nextGroupId = 0;

    for (int L = 0; L < maxLods; ++L) {
        auto& cur = levels[L];
        if (cur.size() <= 1) break;

        auto grouped = groupClusters(cur, groupSize);
        if (grouped.size() == cur.size() && cur.size() > 1) break;

        // Mark exterior boundary vertices locked (shared across DIFFERENT groups!)
        std::vector<int32_t> vOwner(mesh.pos.size(), -1);
        std::vector<uint8_t> vLocked(mesh.pos.size(), 0);
        for (size_t gi = 0; gi < grouped.size(); ++gi) {
            for (uint32_t cid : grouped[gi]) {
                for (uint32_t v : cur[cid].tris) {
                    if (vOwner[v] == -1) vOwner[v] = static_cast<int32_t>(gi);
                    else if (vOwner[v] != static_cast<int32_t>(gi)) vLocked[v] = 1;
                }
            }
        }

        const size_t nG = grouped.size();
        std::vector<SimplifiedOut> simpRes(nG);
        std::vector<uint32_t> gIds(nG);
        for (size_t gi = 0; gi < nG; ++gi) {
            gIds[gi] = nextGroupId++;
            DagGroup dg;
            dg.id = gIds[gi];
            dg.lod = L;
            groups.push_back(dg);
        }

        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t gi = 0; gi < nG; ++gi) {
            std::vector<uint32_t> gTris;
            std::vector<Vec3> gCN;
            for (uint32_t cid : grouped[gi]) {
                gTris.insert(gTris.end(), cur[cid].tris.begin(), cur[cid].tris.end());
                gCN.insert(gCN.end(), cur[cid].cornerNorm.begin(), cur[cid].cornerNorm.end());
            }
            simpRes[gi] = simplifyGroupBrokenP1(mesh, gTris, gCN, vLocked, lat, targetRatio, creaseCos, femMode);
        }

        // Phase A: serial vertex append + group metadata calculation
        std::vector<float> grpErrs(nG, 0.0f);
        std::vector<Sphere> grpSphs(nG);
        std::vector<uint8_t> grpAllMasks(nG, 0xFFu), grpMixedMasks(nG, 0u), grpZonesArr(nG, 0u);
        for (size_t gi = 0; gi < nG; ++gi) {
            auto& sr = simpRes[gi];
            uint32_t vBase = static_cast<uint32_t>(mesh.pos.size());
            mesh.pos.insert(mesh.pos.end(), sr.newPos.begin(), sr.newPos.end());
            mesh.norm.insert(mesh.norm.end(), sr.newNorm.begin(), sr.newNorm.end());
            mesh.cav.insert(mesh.cav.end(), sr.newCav.begin(), sr.newCav.end());
            mesh.inten.insert(mesh.inten.end(), sr.newInt.begin(), sr.newInt.end());
            mesh.rgb.insert(mesh.rgb.end(), sr.newRgb.begin(), sr.newRgb.end());
            mesh.hasRgb.insert(mesh.hasRgb.end(), sr.newHasRgb.begin(), sr.newHasRgb.end());
            for (auto& v : sr.triVerts) {
                if (v & 0x80000000u) v = vBase + (v & 0x7FFFFFFFu);
            }

            float maxChildErr = 0.0f;
            std::vector<Sphere> childSph;
            childSph.reserve(grouped[gi].size());
            uint8_t allMask = 0xFFu, anyMask = 0u, anyMixed = 0u, grpZones = 0u;
            for (uint32_t cid : grouped[gi]) {
                maxChildErr = std::max(maxChildErr, std::max(0.0f, cur[cid].ownError));
                childSph.push_back(cur[cid].ownSphere);
                allMask &= cur[cid].footprintMask;
                anyMask |= cur[cid].footprintMask;
                anyMixed |= cur[cid].mixedMask;
                grpZones |= cur[cid].zoneMask;
            }
            uint8_t grpMixed = anyMixed | (anyMask & static_cast<uint8_t>(~allMask));
            float grpErr = std::max(maxChildErr + sr.localError, maxChildErr * 1.001f + 1e-5f);
            Sphere grpSph = mergeSpheres(childSph);

            grpErrs[gi] = grpErr;
            grpSphs[gi] = grpSph;
            grpAllMasks[gi] = allMask;
            grpMixedMasks[gi] = grpMixed;
            grpZonesArr[gi] = grpZones;

            for (uint32_t cid : grouped[gi]) {
                cur[cid].groupId = gIds[gi];
                cur[cid].parentError = grpErr;
                cur[cid].parentSphere = grpSph;
                cur[cid].parentMixed = grpMixed;
            }
        }

        // Phase B: parallel parent cluster partitioning across groups (read-only on mesh!)
        std::vector<std::vector<MacroCluster>> grpParents(nG);
        #pragma omp parallel for schedule(dynamic, 1)
        for (size_t gi = 0; gi < nG; ++gi) {
            grpParents[gi] = partitionMacroClusters(
                mesh, simpRes[gi].triVerts, simpRes[gi].cornerNorm, clusterTris, L + 1, atomId);
        }

        // Phase C: deterministic ordered concatenation into nextLevel
        std::vector<MacroCluster> nextLevel;
        size_t nextTrisTotal = 0;
        for (size_t gi = 0; gi < nG; ++gi) {
            for (auto& pcl : grpParents[gi]) {
                pcl.childGroupId = gIds[gi];
                pcl.ownError = grpErrs[gi];
                pcl.ownSphere = grpSphs[gi];
                pcl.footprintMask = grpAllMasks[gi];
                pcl.mixedMask = grpMixedMasks[gi];
                pcl.zoneMask = grpZonesArr[gi];
                nextTrisTotal += pcl.tris.size() / 3;
                nextLevel.push_back(std::move(pcl));
            }
        }
        std::printf("  LOD %d: %zu macro-clusters, %zu tris (%zu child groups)\n",
                    L + 1, nextLevel.size(), nextTrisTotal, nG);
        if (nextLevel.empty()) break;
        levels.push_back(std::move(nextLevel));
        if (levels.back().size() <= 1) break;
    }

    uint32_t rootGid = nextGroupId++;
    for (auto& cl : levels.back()) {
        cl.groupId = rootGid;
        cl.parentError = 1e30f;
        cl.parentSphere = cl.ownSphere;
        cl.parentMixed = 0;
    }

    std::vector<MacroCluster*> allClusters;
    for (auto& lv : levels) {
        for (auto& cl : lv) {
            cl.id = static_cast<uint32_t>(allClusters.size());
            allClusters.push_back(&cl);
        }
    }

    auto tBuild = std::chrono::steady_clock::now();
    std::printf("[DAG Built] %zu levels, %zu total macro-clusters, %u groups in %.2fs\n",
                levels.size(), allClusters.size(), nextGroupId,
                std::chrono::duration<double>(tBuild - t0).count());

    // Exact Stateless CPU DAG Cut with optional 6-plane Frustum + Subterranean Zone Occlusion Culling!
    auto runCut = [&](const Vec3& cam, float projS, float tau, uint8_t excludeMask, bool doFrust, uint8_t visibleZones, std::vector<const MacroCluster*>& outSel) {
        outSel.clear();
        auto tc0 = std::chrono::steady_clock::now();
        for (const auto* cl : allClusters) {
            if ((cl->footprintMask & excludeMask) != 0) continue;
            float pErr = ((cl->parentMixed & excludeMask) != 0) ? 1e30f : projectErrPx(cl->parentError, cl->parentSphere, cam, projS);
            if (pErr <= tau) continue;
            float oErr = ((cl->mixedMask & excludeMask) != 0) ? 1e30f : projectErrPx(cl->ownError, cl->ownSphere, cam, projS);
            if (oErr > tau && cl->childGroupId != 0xFFFFFFFFu) continue;
            // Frustum + Subterranean Room/Zone Occlusion Culling on active cut nodes!
            if (doFrust && !frust.intersects(cl->cullSphere)) continue;
            if (visibleZones != 0xFFu && (cl->zoneMask & visibleZones) == 0) continue;
            outSel.push_back(cl);
        }
        auto tc1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(tc1 - tc0).count();
    };

    // Bounded-Error Physics-Tolerance Local Bubble Cut: <= maxErrM inside radius around actor, Root outside!
    auto runPhysBubbleCut = [&](const Vec3& center, float rad, float maxErrM, std::vector<const MacroCluster*>& outSel) {
        outSel.clear();
        auto tc0 = std::chrono::steady_clock::now();
        auto effErr = [&](float err, const Sphere& s) -> float {
            if (err < 0.0f) return 0.0f;
            if (err > 1e20f) return 1e20f;
            float dist = length(s.c - center) - s.r;
            // Outside actor bubble -> allow coarse Root (error threshold = 100m); inside bubble -> strict maxErrM!
            return (dist <= rad) ? err : 0.0f;
        };
        for (const auto* cl : allClusters) {
            float pErr = effErr(cl->parentError, cl->parentSphere);
            if (pErr <= maxErrM) continue;
            float oErr = effErr(cl->ownError, cl->ownSphere);
            if (oErr > maxErrM && cl->childGroupId != 0xFFFFFFFFu) continue;
            outSel.push_back(cl);
        }
        auto tc1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(tc1 - tc0).count();
    };

    std::vector<const MacroCluster*> lod0Sel, rootSel, cut1Sel, cut4Sel, cutCulledSel, cutAwaySel, physSel, monoSel;
    for (const auto& cl : levels[0]) lod0Sel.push_back(&cl);
    for (const auto& cl : levels.back()) rootSel.push_back(&cl);

    size_t openLod0 = countOpenEdgesExact(mesh, lod0Sel);
    size_t openRoot = countOpenEdgesExact(mesh, rootSel);
    std::printf("[Topology Audit] LOD0 open_edges=%zu | Root open_edges=%zu (delta=%+lld)\n",
                openLod0, openRoot, static_cast<long long>(openRoot) - static_cast<long long>(openLod0));

    if (emitLod0) writeVmh1Split(outPrefix + "_lod0.vmh2", mesh, lod0Sel);
    if (emitRoot) writeVmh1Split(outPrefix + "_root.vmh2", mesh, rootSel);

    if (hasCam) {
        double us1 = runCut(camPos, camProjScale, 1.0f, 0u, false, 0xFFu, cut1Sel);
        double us4 = runCut(camPos, camProjScale, 4.0f, 0u, false, 0xFFu, cut4Sel);
        double usC = runCut(camPos, camProjScale, 1.0f, 0u, frust.valid, 0xFFu, cutCulledSel);

        size_t open1 = countOpenEdgesExact(mesh, cut1Sel);
        size_t open4 = countOpenEdgesExact(mesh, cut4Sel);

        auto sumTris = [](const std::vector<const MacroCluster*>& s) {
            size_t n = 0; for (auto* c : s) n += c->tris.size() / 3; return n;
        };
        size_t t0c = sumTris(lod0Sel), t1c = sumTris(cut1Sel), t4c = sumTris(cut4Sel), tCc = sumTris(cutCulledSel);
        std::printf("[CPU DAG Cut] tau=1.0px: %.1f us -> %zu cls (%zu / %zu tris = %.1f%%) | open_edges=%zu (delta=%+lld)\n",
                    us1, cut1Sel.size(), t1c, t0c, 100.0 * t1c / std::max<size_t>(1, t0c),
                    open1, static_cast<long long>(open1) - static_cast<long long>(openLod0));
        std::printf("[CPU DAG Cut] tau=4.0px: %.1f us -> %zu cls (%zu / %zu tris = %.1f%%) | open_edges=%zu (delta=%+lld)\n",
                    us4, cut4Sel.size(), t4c, t0c, 100.0 * t4c / std::max<size_t>(1, t0c),
                    open4, static_cast<long long>(open4) - static_cast<long long>(openLod0));
        if (frust.valid) {
            std::printf("[CPU Frustum Culled Cut] tau=1.0px: %.1f us -> %zu cls (%zu / %zu tris = %.1f%%, -%.1f%% overdraw cut!)\n",
                        usC, cutCulledSel.size(), tCc, t0c, 100.0 * tCc / std::max<size_t>(1, t0c),
                        100.0 * (1.0 - static_cast<double>(tCc) / std::max<size_t>(1, t1c)));
            if (emitCulled) writeVmh1Split(outPrefix + "_cut1px_culled.vmh2", mesh, cutCulledSel);
        }

        if (emitCut1) writeVmh1Split(outPrefix + "_cut1px.vmh2", mesh, cut1Sel);
        if (emitCut4) writeVmh1Split(outPrefix + "_cut4px.vmh2", mesh, cut4Sel);

        if (excludeMaskExport != 0u) {
            double usM = runCut(camPos, camProjScale, 1.0f, excludeMaskExport, false, 0xFFu, monoSel);
            std::printf("[Non-Destructive Footprint Mask 0x%02x] tau=1.0px: %.1f us -> %zu cls (%zu / %zu tris)\n",
                        excludeMaskExport, usM, monoSel.size(), sumTris(monoSel), t0c);
            if (emitMasked) writeVmh1Split(outPrefix + "_masked.vmh2", mesh, monoSel);
        }
    } else if (excludeMaskExport != 0u) {
        for (const auto& cl : levels[0]) if ((cl.footprintMask & excludeMaskExport) == 0) monoSel.push_back(&cl);
        if (emitMasked) writeVmh1Split(outPrefix + "_masked.vmh2", mesh, monoSel);
    }

    if (hasPhysBubble) {
        double usP = runPhysBubbleCut(physCenter, physRadius, physMaxErr, physSel);
        size_t tP = 0; for (auto* c : physSel) tP += c->tris.size() / 3;
        size_t openP = countOpenEdgesExact(mesh, physSel);
        std::printf("[Physics Bubble Cut] R=%.1fm err<=%.1fcm: %.1f us -> %zu cls (%zu tris) | open_edges=%zu (delta=%+lld)\n",
                    physRadius, physMaxErr * 100.0f, usP, physSel.size(), tP,
                    openP, static_cast<long long>(openP) - static_cast<long long>(openLod0));
        if (emitPhys) writeVmh1Split(outPrefix + "_phys_bubble.vmh2", mesh, physSel);
    }

    // Write compact flat mmap-ready VGM2 .vgm_macro archive (cluster metadata + dyadic header + 14B/corner w/ RGB+I!)
    {
        const std::string arcPath = outPrefix + ".vgm_macro";
        std::ofstream arc(arcPath, std::ios::binary);
        if (!arc) {
            std::cerr << "[ERROR] Cannot open archive for writing: " << arcPath << "\n";
            return 1;
        }
        const char mag[4] = {'V','G','M','2'};
        uint32_t nCl = static_cast<uint32_t>(allClusters.size());
        uint32_t nLv = static_cast<uint32_t>(levels.size());
        arc.write(mag, 4);
        arc.write(reinterpret_cast<const char*>(&nCl), 4);
        arc.write(reinterpret_cast<const char*>(&nLv), 4);
        arc.write(reinterpret_cast<const char*>(&lat.depth), 4);
        arc.write(reinterpret_cast<const char*>(&lat.originX), 8);
        arc.write(reinterpret_cast<const char*>(&lat.originY), 8);
        arc.write(reinterpret_cast<const char*>(&lat.originZ), 8);
        arc.write(reinterpret_cast<const char*>(&lat.stepM), 8);
        const size_t kHdrBytes = 32 + 3 * sizeof(Sphere) + 3;
        std::vector<uint8_t> clBuf;
        const double invStep = 1.0 / lat.stepM;
        size_t int16ClampCount = 0;
        for (const auto* cl : allClusters) {
            uint32_t ntCl = static_cast<uint32_t>(cl->tris.size() / 3);
            const size_t totalBytes = kHdrBytes + cl->tris.size() * 14;
            clBuf.resize(totalBytes);
            uint8_t* ptr = clBuf.data();
            auto putPod = [&](const void* src, size_t nBytes) {
                std::memcpy(ptr, src, nBytes);
                ptr += nBytes;
            };
            putPod(&cl->id, 4);
            putPod(&cl->lod, 4);
            putPod(&cl->groupId, 4);
            putPod(&cl->childGroupId, 4);
            putPod(&cl->sourceAtomId, 4);
            putPod(&ntCl, 4);
            putPod(&cl->ownError, 4);
            putPod(&cl->parentError, 4);
            putPod(&cl->cullSphere, sizeof(Sphere));
            putPod(&cl->ownSphere, sizeof(Sphere));
            putPod(&cl->parentSphere, sizeof(Sphere));
            putPod(&cl->footprintMask, 1);
            putPod(&cl->mixedMask, 1);
            putPod(&cl->parentMixed, 1);
            // 14B/corner: int16 qxyz(6) + snorm8 nxyz(3) + u8 cav(1) + u8 rgb(3) + u8 inten(1)
            for (size_t i = 0; i < cl->tris.size(); ++i) {
                uint32_t v = cl->tris[i];
                int64_t rx = std::llround((mesh.pos[v].x - lat.originX) * invStep);
                int64_t ry = std::llround((mesh.pos[v].y - lat.originY) * invStep);
                int64_t rz = std::llround((mesh.pos[v].z - lat.originZ) * invStep);
                if (rx < -32768 || rx > 32767 || ry < -32768 || ry > 32767 || rz < -32768 || rz > 32767) {
                    int16ClampCount++;
                }
                int16_t qx = static_cast<int16_t>(std::clamp<int64_t>(rx, -32768, 32767));
                int16_t qy = static_cast<int16_t>(std::clamp<int64_t>(ry, -32768, 32767));
                int16_t qz = static_cast<int16_t>(std::clamp<int64_t>(rz, -32768, 32767));
                const Vec3& cn = cl->cornerNorm[i];
                int8_t nx8 = static_cast<int8_t>(std::clamp(std::round(cn.x * 127.0f), -127.0f, 127.0f));
                int8_t ny8 = static_cast<int8_t>(std::clamp(std::round(cn.y * 127.0f), -127.0f, 127.0f));
                int8_t nz8 = static_cast<int8_t>(std::clamp(std::round(cn.z * 127.0f), -127.0f, 127.0f));
                uint8_t c8 = static_cast<uint8_t>(std::clamp(std::round(mesh.cav[v] * 255.0f), 0.0f, 255.0f));
                uint8_t r8 = static_cast<uint8_t>(std::clamp(std::round(mesh.rgb[v].x * 255.0f), 0.0f, 255.0f));
                uint8_t g8 = static_cast<uint8_t>(std::clamp(std::round(mesh.rgb[v].y * 255.0f), 0.0f, 255.0f));
                uint8_t b8 = static_cast<uint8_t>(std::clamp(std::round(mesh.rgb[v].z * 255.0f), 0.0f, 255.0f));
                uint8_t i8 = static_cast<uint8_t>(std::clamp(std::round(mesh.inten[v] * 255.0f), 0.0f, 255.0f));
                std::memcpy(ptr,     &qx, 2);
                std::memcpy(ptr + 2, &qy, 2);
                std::memcpy(ptr + 4, &qz, 2);
                ptr[6] = static_cast<uint8_t>(nx8);
                ptr[7] = static_cast<uint8_t>(ny8);
                ptr[8] = static_cast<uint8_t>(nz8);
                ptr[9] = c8;
                ptr[10] = r8;
                ptr[11] = g8;
                ptr[12] = b8;
                ptr[13] = i8;
                ptr += 14;
            }
            arc.write(reinterpret_cast<const char*>(clBuf.data()), static_cast<std::streamsize>(clBuf.size()));
        }
        arc.flush();
        if (!arc.good()) {
            std::cerr << "[ERROR] I/O failure writing archive: " << arcPath << "\n";
            return 1;
        }
        arc.close();
        if (int16ClampCount > 0) {
            std::cerr << "[ERROR] " << int16ClampCount
                      << " vertex corners exceeded signed int16 range during .vgm_macro quantization at dyadic_depth="
                      << dyadicDepth << " (QEM displaced vertex past bbox). Use --dyadic-depth "
                      << std::max(0, dyadicDepth - 1) << ".\n";
            return 1;
        }
    }

    auto tEnd = std::chrono::steady_clock::now();
    std::printf("[vgm_forge DONE] Total %.2fs\n", std::chrono::duration<double>(tEnd - t0).count());
    return 0;
}
