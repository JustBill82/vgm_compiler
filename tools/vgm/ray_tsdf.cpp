// Subject-Agnostic Out-of-Core Posed Multi-Station Ray-Carved Curless-Levoy TSDF Mesher
// Streams binary VRP1 posed point clouds (exact scanner tripod origins + XYZ + RGB + intensity)
// into a continuous sub-voxel truncated signed distance field (TSDF) with:
//   - Range-weighted narrow-band ray integration (close crisp scans dominate distant grazing noise)
//   - Asymmetric behind-surface thickness (preserves thin freestanding walls without back-face bleed)
//   - Free-space ray carving (vaporizes moving tourists/dust while preserving multi-hit vegetation!)
//   - Observed-band Marching Cubes (zero fake sky-to-shadow curtain walls!)
//   - Unified outward-into-air winding (works simultaneously on open exteriors AND interior galleries!)
//   - Sparse exact range-weighted RGB + intensity + geometric mean-curvature cavity -> VMH1 output
//
// Compile: g++ -O3 -std=c++20 -fopenmp -Wall tools/vgm/ray_tsdf.cpp -o tools/vgm/ray_tsdf

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

// Lock-free saturating uint16 increment (prevents check-then-update wrap 65535 -> 0 under OpenMP contention)
static inline void satInc16(uint16_t& slot) {
    std::atomic_ref<uint16_t> a(slot);
    uint16_t cur = a.load(std::memory_order_relaxed);
    while (cur < 65535u &&
           !a.compare_exchange_weak(cur, static_cast<uint16_t>(cur + 1u), std::memory_order_relaxed)) {
    }
}

// Exact ray-AABB slab intersection clipping [tMin, tMax] in-place
static inline bool clipRayAABB(
    float ox, float oy, float oz, float dx, float dy, float dz,
    float bMinX, float bMinY, float bMinZ, float bMaxX, float bMaxY, float bMaxZ,
    float& tMin, float& tMax
) {
    auto clipAxis = [&](float o, float d, float lo, float hi) -> bool {
        if (std::fabs(d) < 1e-8f) {
            return (o >= lo && o <= hi);
        }
        float inv = 1.0f / d;
        float t0 = (lo - o) * inv;
        float t1 = (hi - o) * inv;
        if (t0 > t1) std::swap(t0, t1);
        if (t0 > tMin) tMin = t0;
        if (t1 < tMax) tMax = t1;
        return tMin <= tMax;
    };
    return clipAxis(ox, dx, bMinX, bMaxX) &&
           clipAxis(oy, dy, bMinY, bMaxY) &&
           clipAxis(oz, dz, bMinZ, bMaxZ);
}

// Paul Bourke Marching Cubes lookup tables
static const int EDGE_TABLE[256] = {
0x0  , 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c,
0x80c, 0x905, 0xa0f, 0xb06, 0xc0a, 0xd03, 0xe09, 0xf00,
0x190, 0x99 , 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90,
0x230, 0x339, 0x33 , 0x13a, 0x636, 0x73f, 0x435, 0x53c,
0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
0x3a0, 0x2a9, 0x1a3, 0xaa , 0x7a6, 0x6af, 0x5a5, 0x4ac,
0xbac, 0xaa5, 0x9af, 0x8a6, 0xfaa, 0xea3, 0xda9, 0xca0,
0x460, 0x569, 0x663, 0x76a, 0x66 , 0x16f, 0x265, 0x36c,
0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60,
0x5f0, 0x4f9, 0x7f3, 0x6fa, 0x1f6, 0xff , 0x3f5, 0x2fc,
0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55 , 0x15c,
0xe5c, 0xf55, 0xc5f, 0xd56, 0xa5a, 0xb53, 0x859, 0x950,
0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc ,
0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0,
0x8c0, 0x9c9, 0xac3, 0xbca, 0xcc6, 0xdcf, 0xec5, 0xfcc,
0xcc , 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c,
0x15c, 0x55 , 0x35f, 0x256, 0x55a, 0x453, 0x759, 0x650,
0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
0x2fc, 0x3f5, 0xff , 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0,
0xb60, 0xa69, 0x963, 0x86a, 0xf66, 0xe6f, 0xd65, 0xc6c,
0x36c, 0x265, 0x16f, 0x66 , 0x76a, 0x663, 0x569, 0x460,
0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac,
0x4ac, 0x5a5, 0x6af, 0x7a6, 0xaa , 0x1a3, 0x2a9, 0x3a0,
0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33 , 0x339, 0x230,
0xe90, 0xf99, 0xc93, 0xd9a, 0xa96, 0xb9f, 0x895, 0x99c,
0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99 , 0x190,
0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c,
0x70c, 0x605, 0x50f, 0x406, 0x30a, 0x203, 0x109, 0x0
};

static const int8_t TRI_TABLE[256][16] = {
{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1},
{3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1},
{3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1},
{3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1},
{9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1},
{9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
{2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1},
{8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1},
{9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
{4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1},
{3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1},
{1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1},
{4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1},
{4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1},
{9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
{5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1},
{2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1},
{9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1},
{0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1},
{2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1},
{10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1},
{4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1},
{5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1},
{5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1},
{9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1},
{0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1},
{1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1},
{10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1},
{8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1},
{2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1},
{7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1},
{9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1},
{2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1},
{11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1},
{9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1},
{5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1},
{11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1},
{11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
{1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1},
{9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1},
{5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1},
{2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
{0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1},
{5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1},
{6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1},
{3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1},
{6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1},
{5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1},
{1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1},
{10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1},
{6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1},
{8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1},
{7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1},
{3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1},
{5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1},
{0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1},
{9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1},
{8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1},
{5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1},
{0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1},
{6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1},
{10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1},
{10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1},
{8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1},
{1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1},
{3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1},
{0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1},
{10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1},
{3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1},
{6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1},
{9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1},
{8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1},
{3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1},
{6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1},
{0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1},
{10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1},
{10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1},
{2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1},
{7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1},
{7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1},
{2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1},
{1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1},
{11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1},
{8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1},
{0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1},
{7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
{10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
{2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1},
{6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1},
{7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1},
{2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1},
{1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1},
{10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1},
{10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1},
{0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1},
{7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1},
{6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1},
{8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1},
{9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1},
{6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1},
{4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1},
{10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1},
{8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1},
{0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1},
{1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1},
{8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1},
{10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1},
{4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1},
{10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1},
{5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
{11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1},
{9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1},
{6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1},
{7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1},
{3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1},
{7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1},
{9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1},
{3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1},
{6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1},
{9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1},
{1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1},
{4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1},
{7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1},
{6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1},
{3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1},
{0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1},
{6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1},
{0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1},
{11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1},
{6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1},
{5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1},
{9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1},
{1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1},
{1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1},
{10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1},
{0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1},
{5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1},
{10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1},
{11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1},
{9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1},
{7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1},
{2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1},
{8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1},
{9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1},
{9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1},
{1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1},
{9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1},
{9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1},
{5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1},
{0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1},
{10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1},
{2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1},
{0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1},
{0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1},
{9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1},
{5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1},
{3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1},
{5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1},
{8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1},
{0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1},
{9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1},
{0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1},
{1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1},
{3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1},
{4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1},
{9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1},
{11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1},
{11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1},
{2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1},
{9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1},
{3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1},
{1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1},
{4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1},
{4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1},
{0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1},
{3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1},
{3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1},
{0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1},
{9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1},
{1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1},
{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}
};

struct ColorAccum {
    float r = 0.0f, g = 0.0f, b = 0.0f, inten = 0.0f, w = 0.0f;
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: ray_tsdf <res_m> <out.vmh1> --bbox x0 x1 y0 y1 z0 z1 [options] <in1.vrp1> [in2.vrp1 ...]\n"
                     "Options:\n"
                     "  --trunc-vox K       Front truncation band in voxels (default: 2.8)\n"
                     "  --behind-vox K      Behind-surface thickness in voxels (default: 1.6)\n"
                     "  --max-range M       Max laser ray range in meters (default: 55.0)\n"
                     "  --min-weight W      Minimum accumulated TSDF weight (default: 0.25)\n"
                     "  --carve-ratio R     Free-space air/hit ratio to drop stray dust (default: 14.0)\n"
                     "  --fill-gaps N       Pinhole gap-fill iterations (default: 2)\n"
                     "  --smooth-iters N    Gentle narrow-band Laplacian passes (default: 0)\n"
                     "  --polish-iters N    TSDF-clamped Taubin + Bilateral facet polish passes (default: 0)\n"
                     "  --splat-dist M      Distance beyond which lateral grazing splat closes ring gaps (default: 6.0, 0=off)\n"
                     "  --ground-seal       Seal unobserved sub-surface voxels directly under exterior ground\n"
                     "  --closed-solid      Treat unobserved rock behind interior gallery walls as solid (0 holes)\n"
                     "  --exclude-box x0 x1 y0 y1 z0 z1  Pre-TSDF exclude points inside box (e.g. modern tin roofs/poles)\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    const float res = std::stof(argv[1]);
    const std::string outPath = argv[2];

    float x0 = 0, x1 = 0, y0 = 0, y1 = 0, z0 = 0, z1 = 0;
    bool hasBbox = false;
    float truncVox = 2.8f;
    float behindVox = 1.6f;
    float maxRange = 55.0f;
    float minWeight = 0.25f;
    float carveRatio = 14.0f;
    int fillGaps = 2;
    int smoothIters = 0;
    int polishIters = 0;
    float splatDist = 6.0f;
    bool groundSeal = false;
    bool closedSolid = false;
    struct ExclBox { float x0, x1, y0, y1, z0, z1; };
    std::vector<ExclBox> exclBoxes;
    std::vector<std::string> vrpFiles;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bbox" && i + 6 < argc) {
            hasBbox = true;
            x0 = std::stof(argv[++i]); x1 = std::stof(argv[++i]);
            y0 = std::stof(argv[++i]); y1 = std::stof(argv[++i]);
            z0 = std::stof(argv[++i]); z1 = std::stof(argv[++i]);
        } else if (a == "--exclude-box" && i + 6 < argc) {
            ExclBox eb;
            eb.x0 = std::stof(argv[++i]); eb.x1 = std::stof(argv[++i]);
            eb.y0 = std::stof(argv[++i]); eb.y1 = std::stof(argv[++i]);
            eb.z0 = std::stof(argv[++i]); eb.z1 = std::stof(argv[++i]);
            exclBoxes.push_back(eb);
        } else if (a == "--trunc-vox" && i + 1 < argc) truncVox = std::stof(argv[++i]);
        else if (a == "--behind-vox" && i + 1 < argc) behindVox = std::stof(argv[++i]);
        else if (a == "--max-range" && i + 1 < argc) maxRange = std::stof(argv[++i]);
        else if (a == "--min-weight" && i + 1 < argc) minWeight = std::stof(argv[++i]);
        else if (a == "--carve-ratio" && i + 1 < argc) carveRatio = std::stof(argv[++i]);
        else if (a == "--fill-gaps" && i + 1 < argc) fillGaps = std::stoi(argv[++i]);
        else if (a == "--smooth-iters" && i + 1 < argc) smoothIters = std::stoi(argv[++i]);
        else if (a == "--polish-iters" && i + 1 < argc) polishIters = std::stoi(argv[++i]);
        else if (a == "--splat-dist" && i + 1 < argc) splatDist = std::stof(argv[++i]);
        else if (a == "--ground-seal") groundSeal = true;
        else if (a == "--closed-solid") closedSolid = true;
        else vrpFiles.push_back(a);
    }
    if (!hasBbox || vrpFiles.empty()) {
        std::cerr << "Error: --bbox and at least one .vrp1 file are required.\n";
        return 1;
    }

    const int nx = static_cast<int>(std::ceil((x1 - x0) / res));
    const int ny = static_cast<int>(std::ceil((y1 - y0) / res));
    const int nz = static_cast<int>(std::ceil((z1 - z0) / res));
    const size_t nTotal = static_cast<size_t>(nx) * ny * nz;
    const size_t sX = static_cast<size_t>(ny) * nz;
    const size_t sY = static_cast<size_t>(nz);
    const float invRes = 1.0f / res;
    const float truncM = truncVox * res;
    const float behindM = behindVox * res;

    // True peak voxel RAM is 15 B/voxel:
    //   Pass 1: sdfSum(4) + wSum(4) + airCnt(2) + hitCnt(2) + hitScanCnt(1) + airScanCnt(1) + curFlags(1) = 15 B
    //   Norm:   free curFlags(-1), alloc state(+1) = 15 B, then free wSum/airCnt/hitScanCnt/airScanCnt(-8) -> 7 B
    //   Pass 2: alloc surfId(+4) -> 11 B, free hitCnt(-2) -> 9 B; FillGaps: +sdfTmp(4) +stateNext(1) -> 14 B
    std::printf("[ray_tsdf] Grid %dx%dx%d @ %.3fm (%.1fM voxels, %.2f GB peak @ 15 B/voxel) | trunc=%.2fm behind=%.2fm maxR=%.1fm\n",
                nx, ny, nz, res, nTotal / 1e6, (nTotal * 15.0) / 1e9, truncM, behindM, maxRange);

    std::vector<float> sdfSum(nTotal, 0.0f);
    std::vector<float> wSum(nTotal, 0.0f);
    std::vector<uint16_t> airCnt(nTotal, 0);
    std::vector<uint16_t> hitCnt(nTotal, 0);
    std::vector<uint8_t> hitScanCnt(nTotal, 0);
    std::vector<uint8_t> airScanCnt(nTotal, 0);
    // Bit 0 = curHit, Bit 1 = curAir (updated via atomic_ref<uint8_t>::fetch_or, zero data race!)
    std::vector<uint8_t> curFlags(nTotal, 0);

    // Shared validated VRP1 scan stream reader across Pass 1 and Pass 2
    auto forEachVrp1Scan = [&](auto&& onScan, uint32_t* outTotalScans) -> bool {
        std::vector<float> xyz, inten;
        std::vector<uint8_t> rgb;
        for (const std::string& path : vrpFiles) {
            std::ifstream f(path, std::ios::binary);
            if (!f) { std::cerr << "Failed opening " << path << "\n"; return false; }
            char mag[4];
            f.read(mag, 4);
            if (!f.good() || std::memcmp(mag, "VRP1", 4) != 0) {
                std::cerr << "Invalid VRP1 magic in " << path << "\n";
                return false;
            }
            uint32_t nScans = 0;
            f.read(reinterpret_cast<char*>(&nScans), 4);
            if (!f.good()) {
                std::cerr << "Truncated VRP1 header in " << path << "\n";
                return false;
            }
            if (outTotalScans) *outTotalScans += nScans;
            for (uint32_t si = 0; si < nScans; ++si) {
                float ox = 0.0f, oy = 0.0f, oz = 0.0f;
                uint32_t nPts = 0;
                f.read(reinterpret_cast<char*>(&ox), 4);
                f.read(reinterpret_cast<char*>(&oy), 4);
                f.read(reinterpret_cast<char*>(&oz), 4);
                f.read(reinterpret_cast<char*>(&nPts), 4);
                if (!f.good()) {
                    std::cerr << "Truncated VRP1 scan header in " << path << " (scan " << si << ")\n";
                    return false;
                }
                xyz.resize(static_cast<size_t>(nPts) * 3);
                rgb.resize(static_cast<size_t>(nPts) * 3);
                inten.resize(nPts);
                if (nPts > 0) {
                    f.read(reinterpret_cast<char*>(xyz.data()), static_cast<std::streamsize>(xyz.size() * 4));
                    f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
                    f.read(reinterpret_cast<char*>(inten.data()), static_cast<std::streamsize>(inten.size() * 4));
                    if (!f.good()) {
                        std::cerr << "Truncated VRP1 scan payload in " << path << " (scan " << si << ")\n";
                        return false;
                    }
                }
                onScan(ox, oy, oz, nPts, xyz, rgb, inten);
            }
        }
        return true;
    };

    // Shared point-acceptance predicate enforced identically in BOTH Pass 1 and Pass 2!
    const float maxRange2 = maxRange * maxRange;
    auto acceptPoint = [&](float px, float py, float pz, float ox, float oy, float oz, float& dist2Out) -> bool {
        float vx = px - ox, vy = py - oy, vz = pz - oz;
        float d2 = vx * vx + vy * vy + vz * vz;
        if (d2 < 0.04f || d2 > maxRange2) return false;
        if (px < x0 - truncM || px > x1 + truncM ||
            py < y0 - truncM || py > y1 + truncM ||
            pz < z0 - truncM || pz > z1 + truncM) {
            return false;
        }
        for (const auto& eb : exclBoxes) {
            if (px >= eb.x0 && px <= eb.x1 && py >= eb.y0 && py <= eb.y1 && pz >= eb.z0 && pz <= eb.z1) {
                return false;
            }
        }
        dist2Out = d2;
        return true;
    };

    // Pass 1: Stream all VRP1 posed scans -> Curless-Levoy ray-carved narrow-band TSDF + multi-scan ghost carving
    uint64_t totalPts = 0, usedPts = 0;
    uint32_t totalScans = 0;
    const float bandStep = 0.50f * res;
    const float carveStep = 1.35f * res;
    const float gridX1 = x0 + nx * res;
    const float gridY1 = y0 + ny * res;
    const float gridZ1 = z0 + nz * res;

    bool p1Ok = forEachVrp1Scan(
        [&](float ox, float oy, float oz, uint32_t nPts,
            const std::vector<float>& xyz, const std::vector<uint8_t>& /*rgb*/, const std::vector<float>& /*inten*/) {
            totalPts += nPts;
            uint64_t scanUsed = 0;
            #pragma omp parallel for schedule(static) reduction(+:scanUsed)
            for (size_t i = 0; i < nPts; ++i) {
                float px = xyz[i * 3 + 0];
                float py = xyz[i * 3 + 1];
                float pz = xyz[i * 3 + 2];
                float dist2 = 0.0f;
                if (!acceptPoint(px, py, pz, ox, oy, oz, dist2)) continue;
                float dist = std::sqrt(dist2);
                float invD = 1.0f / dist;
                float dx = (px - ox) * invD;
                float dy = (py - oy) * invD;
                float dz = (pz - oz) * invD;
                scanUsed++;

                // Range-dependent confidence weight: close high-density scans dominate distant grazing noise!
                float w = 1.0f / (1.0f + 0.03f * dist2);

                // Mark direct hit voxel + distinct-scan hit flag (race-free CAS + atomic_ref)
                int hix = static_cast<int>(std::floor((px - x0) * invRes));
                int hiy = static_cast<int>(std::floor((py - y0) * invRes));
                int hiz = static_cast<int>(std::floor((pz - z0) * invRes));
                if (hix >= 0 && hix < nx && hiy >= 0 && hiy < ny && hiz >= 0 && hiz < nz) {
                    size_t hIdx = static_cast<size_t>(hix) * sX + static_cast<size_t>(hiy) * sY + hiz;
                    std::atomic_ref<uint8_t>(curFlags[hIdx]).fetch_or(1u, std::memory_order_relaxed);
                    satInc16(hitCnt[hIdx]);
                }

                // A. Narrow-band signed distance along ray [dist - truncM, dist + behindM], slab-clipped to bbox!
                float tStart = std::max(0.15f, dist - truncM);
                float tEnd = dist + behindM;
                if (clipRayAABB(ox, oy, oz, dx, dy, dz, x0, y0, z0, gridX1, gridY1, gridZ1, tStart, tEnd)) {
                    size_t lastIdx = SIZE_MAX;
                    for (float t = tStart; t <= tEnd; t += bandStep) {
                        float qx = ox + dx * t;
                        float qy = oy + dy * t;
                        float qz = oz + dz * t;
                        int ix = static_cast<int>(std::floor((qx - x0) * invRes));
                        int iy = static_cast<int>(std::floor((qy - y0) * invRes));
                        int iz = static_cast<int>(std::floor((qz - z0) * invRes));
                        if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) continue;
                        size_t idx = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY + iz;
                        if (idx == lastIdx) continue;
                        lastIdx = idx;

                        // Exact signed projection of voxel center onto laser ray at hit point P
                        float cx = x0 + (ix + 0.5f) * res;
                        float cy = y0 + (iy + 0.5f) * res;
                        float cz = z0 + (iz + 0.5f) * res;
                        float sd = (cx - px) * dx + (cy - py) * dy + (cz - pz) * dz;
                        if (sd < -truncM || sd > behindM) continue;
                        // Gentle taper behind surface so opposing faces of thin walls win cleanly
                        float wt = (sd > 0.0f) ? (w * std::max(0.25f, 1.0f - sd / (behindM * 1.15f))) : w;
                        #pragma omp atomic update
                        sdfSum[idx] += sd * wt;
                        #pragma omp atomic update
                        wSum[idx] += wt;
                    }
                }

                // A2. Elevation-aware horizontal grazing splat: ONLY on shallow downward ground/plaza rays
                if (splatDist > 0.0f && dist > splatDist && dz < -0.02f && dz > -0.52f &&
                    hix >= 2 && hix < nx - 2 && hiy >= 2 && hiy < ny - 2 && hiz >= 1 && hiz < nz - 1) {
                    int radXY = (dist > splatDist * 2.4f) ? 2 : 1;
                    float inv2Sig2 = 1.0f / (2.0f * (radXY * res) * (radXY * res));
                    for (int lx = -radXY; lx <= radXY; ++lx) {
                        for (int ly = -radXY; ly <= radXY; ++ly) {
                            if (lx == 0 && ly == 0) continue;
                            int ix = hix + lx, iy = hiy + ly, iz = hiz;
                            float cx = x0 + (ix + 0.5f) * res;
                            float cy = y0 + (iy + 0.5f) * res;
                            float cz = z0 + (iz + 0.5f) * res;
                            float rx = cx - px, ry = cy - py, rz = cz - pz;
                            float sd = rx * dx + ry * dy + rz * dz;
                            if (sd < -truncM * 0.70f || sd > behindM) continue;
                            float perp2 = (rx*rx + ry*ry + rz*rz) - sd * sd;
                            float wLat = 0.30f * w * std::exp(-perp2 * inv2Sig2);
                            if (wLat < 1e-4f) continue;
                            size_t idx = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY + iz;
                            #pragma omp atomic update
                            sdfSum[idx] += sd * wLat;
                            #pragma omp atomic update
                            wSum[idx] += wLat;
                        }
                    }
                }

                // B. Free-space ray carving [0.30m .. dist - truncM * 1.15], slab-clipped to bbox!
                if ((i & 1u) == 0u && dist > truncM + 0.4f) {
                    float cStart = 0.30f;
                    float cEnd = dist - truncM * 1.15f;
                    if (clipRayAABB(ox, oy, oz, dx, dy, dz, x0, y0, z0, gridX1, gridY1, gridZ1, cStart, cEnd)) {
                        size_t lastAir = SIZE_MAX;
                        for (float t = cStart; t < cEnd; t += carveStep) {
                            float qx = ox + dx * t;
                            float qy = oy + dy * t;
                            float qz = oz + dz * t;
                            int ix = static_cast<int>(std::floor((qx - x0) * invRes));
                            int iy = static_cast<int>(std::floor((qy - y0) * invRes));
                            int iz = static_cast<int>(std::floor((qz - z0) * invRes));
                            if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) continue;
                            size_t idx = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY + iz;
                            if (idx == lastAir) continue;
                            lastAir = idx;
                            std::atomic_ref<uint8_t>(curFlags[idx]).fetch_or(2u, std::memory_order_relaxed);
                            satInc16(airCnt[idx]);
                        }
                    }
                }
            }
            // Commit per-scan distinct hit/air counts strictly inside scan's clamped reach AABB (O(scan_subbox)!)
            const float scanReach = maxRange + behindM + 2.0f * res;
            const int sx0 = std::clamp(static_cast<int>(std::floor((ox - scanReach - x0) * invRes)), 0, nx);
            const int sx1 = std::clamp(static_cast<int>(std::ceil((ox + scanReach - x0) * invRes)), 0, nx);
            const int sy0 = std::clamp(static_cast<int>(std::floor((oy - scanReach - y0) * invRes)), 0, ny);
            const int sy1 = std::clamp(static_cast<int>(std::ceil((oy + scanReach - y0) * invRes)), 0, ny);
            const int sz0 = std::clamp(static_cast<int>(std::floor((oz - scanReach - z0) * invRes)), 0, nz);
            const int sz1 = std::clamp(static_cast<int>(std::ceil((oz + scanReach - z0) * invRes)), 0, nz);
            if (sx0 < sx1 && sy0 < sy1 && sz0 < sz1) {
                #pragma omp parallel for schedule(static)
                for (int ix = sx0; ix < sx1; ++ix) {
                    const size_t bx = static_cast<size_t>(ix) * sX;
                    for (int iy = sy0; iy < sy1; ++iy) {
                        const size_t base = bx + static_cast<size_t>(iy) * sY;
                        for (int iz = sz0; iz < sz1; ++iz) {
                            const size_t vi = base + static_cast<size_t>(iz);
                            uint8_t fl = curFlags[vi];
                            if (fl) {
                                if ((fl & 1u) && hitScanCnt[vi] < 255) hitScanCnt[vi]++;
                                if ((fl & 2u) && airScanCnt[vi] < 255) airScanCnt[vi]++;
                                curFlags[vi] = 0;
                            }
                        }
                    }
                }
            }
            usedPts += scanUsed;
        },
        &totalScans
    );
    if (!p1Ok) return 1;
    curFlags.clear(); curFlags.shrink_to_fit();

    auto tPass1 = std::chrono::steady_clock::now();
    std::printf("[Pass 1 TSDF] %u scans, %.2fM / %.2fM pts integrated in %.2fs\n",
                totalScans, usedPts / 1e6, totalPts / 1e6,
                std::chrono::duration<double>(tPass1 - t0).count());

    // Normalize TSDF in-place into sdfSum + multi-scan consensus ghost vaporizer BEFORE allocating surfId
    // (frees wSum/airCnt/hitScanCnt/airScanCnt immediately -> true peak voxel RAM stays <= 15 B/voxel!)
    //   state: 0 = unobserved, 1 = observed narrow-band surface, 2 = observed free air
    std::vector<uint8_t> state(nTotal, 0);
    size_t nObsSurf = 0, nCarvedSpeckle = 0;
    #pragma omp parallel for schedule(static) reduction(+:nObsSurf, nCarvedSpeckle)
    for (size_t i = 0; i < nTotal; ++i) {
        float w = wSum[i];
        uint16_t ac = airCnt[i];
        uint16_t hc = hitCnt[i];
        uint8_t hScans = hitScanCnt[i];
        uint8_t aScans = airScanCnt[i];
        if (w >= minWeight) {
            // Compare carveRatio * hc in float (prevents uint16_t wrap UB when hc > 4681!)
            // Multi-scan ghost vaporizer (hScans<=1 && aScans>=2 && ac>=3) + true carveRatio ratio test
            bool isTransientGhost =
                (hScans <= 1 && aScans >= 2 && ac >= 3) ||
                (hScans <= 1 && aScans >= 1 &&
                 static_cast<float>(ac) > carveRatio * static_cast<float>(std::max<uint16_t>(1, hc))) ||
                (hScans <= 1 && hc <= 1 && w < minWeight * 1.6f);
            if (isTransientGhost) {
                sdfSum[i] = -truncM;
                state[i] = 2;
                nCarvedSpeckle++;
            } else {
                sdfSum[i] = std::clamp(sdfSum[i] / w, -truncM, behindM);
                state[i] = 1;
                nObsSurf++;
            }
        } else if (ac >= 1) {
            sdfSum[i] = -truncM;
            state[i] = 2;
        } else {
            sdfSum[i] = behindM;
            state[i] = 0;
        }
    }
    wSum.clear(); wSum.shrink_to_fit();
    airCnt.clear(); airCnt.shrink_to_fit();
    hitScanCnt.clear(); hitScanCnt.shrink_to_fit();
    airScanCnt.clear(); airScanCnt.shrink_to_fit();
    std::printf("[Field] Observed narrow-band=%zu (%.2fM), carved transient ghosts=%zu\n",
                nObsSurf, nObsSurf / 1e6, nCarvedSpeckle);

    // Build sparse surface color index table for all voxels with hitCnt > 0, then free hitCnt immediately!
    std::vector<int32_t> surfId(nTotal, -1);
    size_t nSurf = 0;
    for (size_t i = 0; i < nTotal; ++i) {
        if (hitCnt[i] > 0) surfId[i] = static_cast<int32_t>(nSurf++);
    }
    hitCnt.clear(); hitCnt.shrink_to_fit();
    std::vector<ColorAccum> colors(nSurf);
    std::printf("[Color Table] %zu surface hit voxels (%.1f MB)\n", nSurf, (nSurf * sizeof(ColorAccum)) / 1e6);

    // Pass 2: Fast hit-only range-weighted RGB + intensity accumulation sharing validated reader & acceptPoint!
    bool p2Ok = forEachVrp1Scan(
        [&](float ox, float oy, float oz, uint32_t nPts,
            const std::vector<float>& xyz, const std::vector<uint8_t>& rgb, const std::vector<float>& inten) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nPts; ++i) {
                float px = xyz[i * 3 + 0], py = xyz[i * 3 + 1], pz = xyz[i * 3 + 2];
                float dist2 = 0.0f;
                if (!acceptPoint(px, py, pz, ox, oy, oz, dist2)) continue;
                int ix = static_cast<int>(std::floor((px - x0) * invRes));
                int iy = static_cast<int>(std::floor((py - y0) * invRes));
                int iz = static_cast<int>(std::floor((pz - z0) * invRes));
                if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) continue;
                int32_t sid = surfId[static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY + iz];
                if (sid < 0) continue;
                float w = 1.0f / (1.0f + 0.03f * dist2);
                auto& ca = colors[sid];
                float r = rgb[i * 3 + 0] * (1.0f / 255.0f);
                float g = rgb[i * 3 + 1] * (1.0f / 255.0f);
                float b = rgb[i * 3 + 2] * (1.0f / 255.0f);
                float iv = inten[i];
                // Sky-bleed / chromatic-aberration suppression on grazing doorway silhouettes:
                float cw = w;
                if (b > r * 1.18f && b > g * 1.12f && b > 0.25f) {
                    cw *= 0.04f;
                    float neu = std::min(r, g);
                    b = neu * 0.96f;
                }
                #pragma omp atomic update
                ca.r += r * cw;
                #pragma omp atomic update
                ca.g += g * cw;
                #pragma omp atomic update
                ca.b += b * cw;
                #pragma omp atomic update
                ca.inten += iv * cw;
                #pragma omp atomic update
                ca.w += cw;
            }
        },
        nullptr
    );
    if (!p2Ok) return 1;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nSurf; ++i) {
        if (colors[i].w > 1e-8f) {
            float invW = 1.0f / colors[i].w;
            colors[i].r *= invW;
            colors[i].g *= invW;
            colors[i].b *= invW;
            colors[i].inten *= invW;
        }
    }

    auto tPass2 = std::chrono::steady_clock::now();
    std::printf("[Pass 2 Color] Exact weighted RGB+I finished in %.2fs\n",
                std::chrono::duration<double>(tPass2 - tPass1).count());

    // Optional exterior sub-surface earth closure: seals strictly up to 2 unobserved voxels below observed ground/roof
    // Uses temporary state=3 during downward sweep so sealing NEVER cascades down empty columns/doorways!
    if (groundSeal) {
        size_t sealed = 0;
        #pragma omp parallel for schedule(dynamic, 16) reduction(+:sealed)
        for (int ix = 1; ix < nx - 1; ++ix) {
            for (int iy = 1; iy < ny - 1; ++iy) {
                size_t base = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY;
                for (int iz = nz - 2; iz >= 1; --iz) {
                    size_t idx = base + iz;
                    if (state[idx] == 0 && state[idx + 1] == 1 && sdfSum[idx + 1] > -0.15f * res) {
                        state[idx] = 3;
                        sdfSum[idx] = behindM;
                        sealed++;
                        if (iz >= 2 && state[idx - 1] == 0) {
                            state[idx - 1] = 3;
                            sdfSum[idx - 1] = behindM;
                            sealed++;
                        }
                    }
                }
            }
        }
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < nTotal; ++i) {
            if (state[i] == 3) state[i] = 1;
        }
        std::printf("[GroundSeal] Sealed %zu sub-surface earth voxels\n", sealed);
    }

    // Multi-pass 3x3x3 pinhole gap fill inside observed narrow-band (closes scanner tripod circles cleanly!)
    std::vector<float> sdfTmp;
    for (int it = 0; it < fillGaps; ++it) {
        sdfTmp = sdfSum;
        std::vector<uint8_t> stateNext = state;
        size_t filled = 0;
        #pragma omp parallel for schedule(dynamic, 8) reduction(+:filled)
        for (int ix = 1; ix < nx - 1; ++ix) {
            for (int iy = 1; iy < ny - 1; ++iy) {
                size_t base = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY;
                for (int iz = 1; iz < nz - 1; ++iz) {
                    size_t idx = base + iz;
                    if (state[idx] != 0) continue;
                    int cnt1 = 0, cntAir = 0;
                    float sumS = 0.0f;
                    for (int dx = -1; dx <= 1; ++dx) {
                        size_t bx = static_cast<size_t>(ix + dx) * sX;
                        for (int dy = -1; dy <= 1; ++dy) {
                            size_t bxy = bx + static_cast<size_t>(iy + dy) * sY;
                            for (int dz = -1; dz <= 1; ++dz) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                uint8_t st = state[bxy + (iz + dz)];
                                if (st == 1) { cnt1++; sumS += sdfSum[bxy + (iz + dz)]; }
                                else if (st == 2) cntAir++;
                            }
                        }
                    }
                    if (cnt1 >= 8 || (cnt1 >= 5 && cntAir >= 3)) {
                        sdfTmp[idx] = sumS / static_cast<float>(cnt1);
                        stateNext[idx] = 1;
                        filled++;
                    }
                }
            }
        }
        sdfSum.swap(sdfTmp);
        state.swap(stateNext);
        std::printf("[FillGaps %d] Filled %zu pinhole voxels\n", it + 1, filled);
    }

    // Gentle narrow-band Laplacian denoise strictly where all 6 neighbors are observed
    for (int it = 0; it < smoothIters; ++it) {
        sdfTmp = sdfSum;
        #pragma omp parallel for schedule(dynamic, 8)
        for (int ix = 1; ix < nx - 1; ++ix) {
            for (int iy = 1; iy < ny - 1; ++iy) {
                size_t base = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY;
                for (int iz = 1; iz < nz - 1; ++iz) {
                    size_t idx = base + iz;
                    if (state[idx] != 1) continue;
                    if (state[idx - sX] == 0 || state[idx + sX] == 0 ||
                        state[idx - sY] == 0 || state[idx + sY] == 0 ||
                        state[idx - 1]  == 0 || state[idx + 1]  == 0) continue;
                    float avg = (sdfSum[idx - sX] + sdfSum[idx + sX] +
                                 sdfSum[idx - sY] + sdfSum[idx + sY] +
                                 sdfSum[idx - 1]  + sdfSum[idx + 1]) * (1.0f / 6.0f);
                    sdfTmp[idx] = sdfSum[idx] * 0.80f + avg * 0.20f;
                }
            }
        }
        sdfSum.swap(sdfTmp);
    }
    sdfTmp.clear(); sdfTmp.shrink_to_fit();

    // Observed-Band Indexed Marching Cubes (ZERO sky-to-shadow curtain walls!)
    std::vector<float> outPos, outInt, outRgb;
    std::vector<uint8_t> outHasRgb;
    std::vector<uint32_t> outTris;
    outPos.reserve(3000000 * 3);
    outTris.reserve(6000000 * 3);
    std::unordered_map<uint64_t, uint32_t> edgeVerts;
    edgeVerts.reserve(2500000);

    auto getEdgeVert = [&](int ax, int ay, int az, int bx, int by, int bz, float va, float vb) -> uint32_t {
        if (ax > bx || ay > by || az > bz) {
            std::swap(ax, bx); std::swap(ay, by); std::swap(az, bz);
            std::swap(va, vb);
        }
        int axis = (bx > ax) ? 0 : ((by > ay) ? 1 : 2);
        uint64_t key = (static_cast<uint64_t>(ax) << 40) | (static_cast<uint64_t>(ay) << 24) |
                       (static_cast<uint64_t>(az) << 8) | static_cast<uint64_t>(axis);
        auto it = edgeVerts.find(key);
        if (it != edgeVerts.end()) return it->second;

        float denom = vb - va;
        float t = (std::fabs(denom) > 1e-9f) ? std::clamp(-va / denom, 0.02f, 0.98f) : 0.5f;
        float px = x0 + (ax + (bx - ax) * t + 0.5f) * res;
        float py = y0 + (ay + (by - ay) * t + 0.5f) * res;
        float pz = z0 + (az + (bz - az) * t + 0.5f) * res;

        // Weighted average of nearest real RGB+I surface voxels in 3x3x3 (fallback to 5x5x5 across filled gaps!)
        int cx = std::clamp(static_cast<int>(std::floor((px - x0) * invRes)), 2, nx - 3);
        int cy = std::clamp(static_cast<int>(std::floor((py - y0) * invRes)), 2, ny - 3);
        int cz = std::clamp(static_cast<int>(std::floor((pz - z0) * invRes)), 2, nz - 3);
        float sr = 0, sg = 0, sb = 0, si = 0, sw = 0;
        auto sampleColorRad = [&](int rad) {
            for (int dx = -rad; dx <= rad; ++dx) {
                size_t b_x = static_cast<size_t>(cx + dx) * sX;
                for (int dy = -rad; dy <= rad; ++dy) {
                    size_t b_xy = b_x + static_cast<size_t>(cy + dy) * sY;
                    for (int dz = -rad; dz <= rad; ++dz) {
                        int32_t sid = surfId[b_xy + (cz + dz)];
                        if (sid < 0 || colors[sid].w <= 1e-8f) continue;
                        float vx = x0 + (cx + dx + 0.5f) * res - px;
                        float vy = y0 + (cy + dy + 0.5f) * res - py;
                        float vz = z0 + (cz + dz + 0.5f) * res - pz;
                        float w = 1.0f / (0.04f * res * res + vx*vx + vy*vy + vz*vz);
                        sr += colors[sid].r * w;
                        sg += colors[sid].g * w;
                        sb += colors[sid].b * w;
                        si += colors[sid].inten * w;
                        sw += w;
                    }
                }
            }
        };
        sampleColorRad(1);
        if (sw <= 1e-8f) sampleColorRad(2);

        uint32_t vid = static_cast<uint32_t>(outPos.size() / 3);
        outPos.push_back(px); outPos.push_back(py); outPos.push_back(pz);
        if (sw > 1e-8f) {
            float invW = 1.0f / sw;
            outRgb.push_back(sr * invW);
            outRgb.push_back(sg * invW);
            outRgb.push_back(sb * invW);
            outInt.push_back(si * invW);
            outHasRgb.push_back(1);
        } else {
            outRgb.push_back(0.45f); outRgb.push_back(0.42f); outRgb.push_back(0.36f);
            outInt.push_back(0.50f);
            outHasRgb.push_back(0);
        }
        edgeVerts.emplace(key, vid);
        return vid;
    };

    static const int C_OFF[8][3] = {
        {0,0,0}, {1,0,0}, {1,1,0}, {0,1,0},
        {0,0,1}, {1,0,1}, {1,1,1}, {0,1,1}
    };
    static const int E_CORNERS[12][2] = {
        {0,1},{1,2},{2,3},{3,0},
        {4,5},{5,6},{6,7},{7,4},
        {0,4},{1,5},{2,6},{3,7}
    };

    for (int ix = 1; ix < nx - 2; ++ix) {
        for (int iy = 1; iy < ny - 2; ++iy) {
            for (int iz = 1; iz < nz - 2; ++iz) {
                float val[8];
                int cubeIdx = 0;
                int nSurfCorner = 0;
                int nObsCorner = 0;
                bool hasUnobs = false;
                for (int c = 0; c < 8; ++c) {
                    size_t ci = static_cast<size_t>(ix + C_OFF[c][0]) * sX +
                                static_cast<size_t>(iy + C_OFF[c][1]) * sY + (iz + C_OFF[c][2]);
                    uint8_t st = state[ci];
                    if (st == 0) {
                        hasUnobs = true;
                        if (!closedSolid) break;
                    } else {
                        nObsCorner++;
                        if (st == 1) nSurfCorner++;
                    }
                    val[c] = sdfSum[ci];
                    if (val[c] < 0.0f) cubeIdx |= (1 << c);
                }
                // Strict Curless-Levoy observed-band gate (or duct-safe solid-rock closure for subterranean galleries!)
                // Requiring nSurfCorner >= 2 in closedSolid keeps open ray-empty acoustic/light ducts uncapped
                // while still sealing every 3cm stone mortar crevice watertight!
                if (closedSolid) {
                    if (nObsCorner == 0 || nSurfCorner < 2) continue;
                } else {
                    if (hasUnobs || nSurfCorner < 2) continue;
                }
                int emask = EDGE_TABLE[cubeIdx];
                if (emask == 0) continue;

                uint32_t ev[12];
                for (int e = 0; e < 12; ++e) {
                    if (emask & (1 << e)) {
                        int a = E_CORNERS[e][0], b = E_CORNERS[e][1];
                        ev[e] = getEdgeVert(
                            ix + C_OFF[a][0], iy + C_OFF[a][1], iz + C_OFF[a][2],
                            ix + C_OFF[b][0], iy + C_OFF[b][1], iz + C_OFF[b][2],
                            val[a], val[b]
                        );
                    }
                }
                for (int t = 0; TRI_TABLE[cubeIdx][t] != -1; t += 3) {
                    uint32_t i0 = ev[TRI_TABLE[cubeIdx][t]];
                    uint32_t i1 = ev[TRI_TABLE[cubeIdx][t + 1]];
                    uint32_t i2 = ev[TRI_TABLE[cubeIdx][t + 2]];
                    if (i0 != i1 && i1 != i2 && i2 != i0) {
                        outTris.push_back(i0);
                        outTris.push_back(i1);
                        outTris.push_back(i2);
                    }
                }
            }
        }
    }

    const size_t nv = outPos.size() / 3;
    const size_t nt = outTris.size() / 3;
    std::printf("[MC Done] %zu vertices, %zu triangles!\n", nv, nt);

    // Universal outward-into-air winding verification using exact SDF gradient (works for BOTH exterior & interior!)
    int airOk = 0, tested = 0;
    size_t stepT = std::max<size_t>(1, nt / 4000);
    for (size_t t = 0; t < nt; t += stepT) {
        uint32_t a = outTris[t * 3], b = outTris[t * 3 + 1], c = outTris[t * 3 + 2];
        float ax = outPos[a*3], ay = outPos[a*3+1], az = outPos[a*3+2];
        float bx = outPos[b*3], by = outPos[b*3+1], bz = outPos[b*3+2];
        float cx = outPos[c*3], cy = outPos[c*3+1], cz = outPos[c*3+2];
        float nx_ = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
        float ny_ = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
        float nz_ = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        float len = std::sqrt(nx_*nx_ + ny_*ny_ + nz_*nz_);
        if (len < 1e-8f) continue;
        nx_ /= len; ny_ /= len; nz_ /= len;
        float mx = (ax + bx + cx) * (1.0f / 3.0f);
        float my = (ay + by + cy) * (1.0f / 3.0f);
        float mz = (az + bz + cz) * (1.0f / 3.0f);
        auto sampleSdf = [&](float sx, float sy, float sz) -> float {
            int ix = std::clamp(static_cast<int>(std::floor((sx - x0) * invRes)), 0, nx - 1);
            int iy = std::clamp(static_cast<int>(std::floor((sy - y0) * invRes)), 0, ny - 1);
            int iz = std::clamp(static_cast<int>(std::floor((sz - z0) * invRes)), 0, nz - 1);
            return sdfSum[static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY + iz];
        };
        float sp = sampleSdf(mx + nx_ * res * 0.75f, my + ny_ * res * 0.75f, mz + nz_ * res * 0.75f);
        float sm = sampleSdf(mx - nx_ * res * 0.75f, my - ny_ * res * 0.75f, mz - nz_ * res * 0.75f);
        if (sp < sm) airOk++; // Outward normal points toward negative SDF (air)!
        tested++;
    }
    float okFrac = tested > 0 ? (static_cast<float>(airOk) / tested) : 1.0f;
    if (okFrac < 0.5f) {
        for (size_t t = 0; t < nt; ++t) std::swap(outTris[t * 3 + 1], outTris[t * 3 + 2]);
        std::printf("[Winding] Flipped to OUTWARD-INTO-AIR (was %.2f -> now %.2f)\n", okFrac, 1.0f - okFrac);
    } else {
        std::printf("[Winding] Verified OUTWARD-INTO-AIR (%.2f)\n", okFrac);
    }

    // Optional TSDF-Clamped Sub-Voxel Facet Polish (--polish-iters N, default 0 -> bit-identical bypass)
    // Stage A: Volume-preserving Taubin (lambda=0.45, mu=-0.47) kills staircase ripples on oblique rock slopes.
    // Stage B: Bilateral Face-Normal Filtering (sigma_r=22 deg) + vertex projection snaps melted 45-70 deg bevels.
    // Hard Epistemic Envelope: ||v_new - v_mc|| <= 0.35 * res AND |sampleSdf(v_new)| <= 0.35 * res!
    if (polishIters > 0 && nv > 0 && nt > 0) {
        auto tPol0 = std::chrono::steady_clock::now();
        const float maxDisp = 0.35f * res;
        const float maxDisp2 = maxDisp * maxDisp;
        const float maxSdf = 0.35f * res;

        auto sampleSdfTrilinear = [&](float sx, float sy, float sz) -> float {
            float fx = (sx - x0) * invRes - 0.5f;
            float fy = (sy - y0) * invRes - 0.5f;
            float fz = (sz - z0) * invRes - 0.5f;
            int ix = static_cast<int>(std::floor(fx));
            int iy = static_cast<int>(std::floor(fy));
            int iz = static_cast<int>(std::floor(fz));
            if (ix < 0 || ix >= nx - 1 || iy < 0 || iy >= ny - 1 || iz < 0 || iz >= nz - 1) return 1e9f;
            float tx = fx - ix, ty = fy - iy, tz = fz - iz;
            size_t b00 = static_cast<size_t>(ix) * sX + static_cast<size_t>(iy) * sY + iz;
            size_t b10 = b00 + sX;
            size_t b01 = b00 + sY;
            size_t b11 = b10 + sY;
            if (state[b00] == 0 || state[b00 + 1] == 0 || state[b10] == 0 || state[b10 + 1] == 0 ||
                state[b01] == 0 || state[b01 + 1] == 0 || state[b11] == 0 || state[b11 + 1] == 0) {
                return 1e9f;
            }
            float c00 = sdfSum[b00] * (1.0f - tx) + sdfSum[b10] * tx;
            float c10 = sdfSum[b01] * (1.0f - tx) + sdfSum[b11] * tx;
            float c01 = sdfSum[b00 + 1] * (1.0f - tx) + sdfSum[b10 + 1] * tx;
            float c11 = sdfSum[b01 + 1] * (1.0f - tx) + sdfSum[b11 + 1] * tx;
            float c0 = c00 * (1.0f - ty) + c10 * ty;
            float c1 = c01 * (1.0f - ty) + c11 * ty;
            return c0 * (1.0f - tz) + c1 * tz;
        };

        auto clampToEnvelope = [&](size_t i, float prevX, float prevY, float prevZ,
                                   float candX, float candY, float candZ,
                                   const std::vector<float>& orig,
                                   float& outX, float& outY, float& outZ) {
            float ox_ = orig[i * 3 + 0], oy_ = orig[i * 3 + 1], oz_ = orig[i * 3 + 2];
            float dx = candX - ox_, dy = candY - oy_, dz = candZ - oz_;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > maxDisp2) {
                float sc = maxDisp / std::sqrt(d2);
                candX = ox_ + dx * sc;
                candY = oy_ + dy * sc;
                candZ = oz_ + dz * sc;
            }
            float sCand = std::fabs(sampleSdfTrilinear(candX, candY, candZ));
            if (sCand <= maxSdf) {
                outX = candX; outY = candY; outZ = candZ;
                return;
            }
            // Binary-search step back toward prev so vertex stays strictly inside |SDF| <= 0.35 * res
            float lo = 0.0f, hi = 1.0f;
            float bx = prevX, by = prevY, bz = prevZ;
            for (int bs = 0; bs < 5; ++bs) {
                float mid = 0.5f * (lo + hi);
                float mx = prevX + (candX - prevX) * mid;
                float my = prevY + (candY - prevY) * mid;
                float mz = prevZ + (candZ - prevZ) * mid;
                if (std::fabs(sampleSdfTrilinear(mx, my, mz)) <= maxSdf) {
                    bx = mx; by = my; bz = mz;
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            outX = bx; outY = by; outZ = bz;
        };

        const std::vector<float> origPos = outPos;
        std::vector<float> tmpPos(nv * 3);

        // Build flat CSR vertex-to-face incidence & detect boundary vertices (lock open borders!)
        std::vector<uint32_t> vfOff(nv + 1, 0);
        for (size_t t = 0; t < nt; ++t) {
            vfOff[outTris[t * 3 + 0] + 1]++;
            vfOff[outTris[t * 3 + 1] + 1]++;
            vfOff[outTris[t * 3 + 2] + 1]++;
        }
        for (size_t i = 0; i < nv; ++i) vfOff[i + 1] += vfOff[i];
        std::vector<uint32_t> vfIdx(vfOff[nv]);
        std::vector<uint32_t> vfCur = vfOff;
        for (size_t t = 0; t < nt; ++t) {
            uint32_t a = outTris[t * 3 + 0], b = outTris[t * 3 + 1], c = outTris[t * 3 + 2];
            vfIdx[vfCur[a]++] = static_cast<uint32_t>(t);
            vfIdx[vfCur[b]++] = static_cast<uint32_t>(t);
            vfIdx[vfCur[c]++] = static_cast<uint32_t>(t);
        }

        // Build edge table to find boundary vertices AND face-to-face adjacency in O(nt log nt)
        struct EdgeRef { uint64_t key; uint32_t face; };
        std::vector<EdgeRef> edges;
        edges.reserve(nt * 3);
        for (size_t t = 0; t < nt; ++t) {
            uint32_t vs[3] = {outTris[t * 3], outTris[t * 3 + 1], outTris[t * 3 + 2]};
            for (int k = 0; k < 3; ++k) {
                uint32_t u = vs[k], v = vs[(k + 1) % 3];
                if (u > v) std::swap(u, v);
                edges.push_back({(static_cast<uint64_t>(u) << 32) | v, static_cast<uint32_t>(t)});
            }
        }
        std::sort(edges.begin(), edges.end(), [](const EdgeRef& a, const EdgeRef& b) { return a.key < b.key; });
        std::vector<uint8_t> isBndVert(nv, 0);
        std::vector<int32_t> faceNbr(nt * 3, -1);
        std::vector<uint8_t> faceNbrCnt(nt, 0);
        for (size_t i = 0; i < edges.size(); ) {
            size_t j = i + 1;
            while (j < edges.size() && edges[j].key == edges[i].key) ++j;
            if (j - i == 1) {
                uint32_t u = static_cast<uint32_t>(edges[i].key >> 32);
                uint32_t v = static_cast<uint32_t>(edges[i].key & 0xFFFFFFFFu);
                isBndVert[u] = 1; isBndVert[v] = 1;
            } else if (j - i == 2) {
                uint32_t f0 = edges[i].face, f1 = edges[i + 1].face;
                if (faceNbrCnt[f0] < 3) faceNbr[static_cast<size_t>(f0) * 3 + faceNbrCnt[f0]++] = static_cast<int32_t>(f1);
                if (faceNbrCnt[f1] < 3) faceNbr[static_cast<size_t>(f1) * 3 + faceNbrCnt[f1]++] = static_cast<int32_t>(f0);
            }
            i = j;
        }
        edges.clear(); edges.shrink_to_fit();

        auto computeFaceStats = [&](const std::vector<float>& pos, std::vector<float>& fn, std::vector<float>& fa) -> double {
            fn.resize(nt * 3);
            fa.resize(nt);
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < nt; ++t) {
                uint32_t a = outTris[t * 3], b = outTris[t * 3 + 1], c = outTris[t * 3 + 2];
                float ax = pos[a*3], ay = pos[a*3+1], az = pos[a*3+2];
                float bx = pos[b*3], by = pos[b*3+1], bz = pos[b*3+2];
                float cx = pos[c*3], cy = pos[c*3+1], cz = pos[c*3+2];
                float nx_ = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
                float ny_ = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
                float nz_ = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
                float len = std::sqrt(nx_*nx_ + ny_*ny_ + nz_*nz_);
                fa[t] = 0.5f * len;
                if (len > 1e-10f) {
                    fn[t*3] = nx_ / len; fn[t*3+1] = ny_ / len; fn[t*3+2] = nz_ / len;
                } else {
                    fn[t*3] = 0.0f; fn[t*3+1] = 0.0f; fn[t*3+2] = 1.0f;
                }
            }
            // Staircase roughness proxy: mean (1 - dot(n_i, n_j)) over smooth-band face pairs (< 40 deg)
            double varSum = 0.0;
            size_t varCnt = 0;
            #pragma omp parallel for schedule(static) reduction(+:varSum,varCnt)
            for (size_t t = 0; t < nt; ++t) {
                float nx_ = fn[t*3], ny_ = fn[t*3+1], nz_ = fn[t*3+2];
                for (int k = 0; k < 3; ++k) {
                    int32_t nb = faceNbr[t*3 + k];
                    if (nb < 0) continue;
                    float dp = std::clamp(nx_*fn[nb*3] + ny_*fn[nb*3+1] + nz_*fn[nb*3+2], -1.0f, 1.0f);
                    if (dp > 0.766f) { // < 40 deg (non-crease neighborhood)
                        varSum += static_cast<double>(1.0f - dp);
                        varCnt++;
                    }
                }
            }
            return varCnt > 0 ? (varSum / static_cast<double>(varCnt)) : 0.0;
        };

        std::vector<float> fNorm, fArea, fNormNext;
        double varBefore = computeFaceStats(outPos, fNorm, fArea);

        // Stage A: Volume-Preserving Taubin lambda|mu Smoothing (lambda=0.45, mu=-0.47)
        const float taubinSteps[2] = {0.45f, -0.47f};
        for (int it = 0; it < polishIters; ++it) {
            for (int pass = 0; pass < 2; ++pass) {
                const float factor = taubinSteps[pass];
                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < nv; ++i) {
                    float px = outPos[i*3], py = outPos[i*3+1], pz = outPos[i*3+2];
                    if (isBndVert[i]) {
                        tmpPos[i*3] = px; tmpPos[i*3+1] = py; tmpPos[i*3+2] = pz;
                        continue;
                    }
                    uint32_t fb = vfOff[i], fe = vfOff[i + 1];
                    float sx = 0, sy = 0, sz = 0;
                    int cnt = 0;
                    for (uint32_t fi = fb; fi < fe; ++fi) {
                        uint32_t t = vfIdx[fi];
                        for (int k = 0; k < 3; ++k) {
                            uint32_t u = outTris[t * 3 + k];
                            if (u == i) continue;
                            sx += outPos[u*3]; sy += outPos[u*3+1]; sz += outPos[u*3+2];
                            cnt++;
                        }
                    }
                    if (cnt == 0) {
                        tmpPos[i*3] = px; tmpPos[i*3+1] = py; tmpPos[i*3+2] = pz;
                        continue;
                    }
                    float invC = 1.0f / static_cast<float>(cnt);
                    float cx = px + factor * (sx * invC - px);
                    float cy = py + factor * (sy * invC - py);
                    float cz = pz + factor * (sz * invC - pz);
                    clampToEnvelope(i, px, py, pz, cx, cy, cz, origPos, tmpPos[i*3], tmpPos[i*3+1], tmpPos[i*3+2]);
                }
                outPos.swap(tmpPos);
            }
        }

        // Stage B: Bilateral Face-Normal Filtering (sigma_r = 22 deg) + Vertex Projection
        computeFaceStats(outPos, fNorm, fArea);
        fNormNext.resize(nt * 3);
        const float inv2SigmaR2 = 0.5f / (0.3839724f * 0.3839724f); // 22 deg in radians
        for (int it = 0; it < polishIters; ++it) {
            #pragma omp parallel for schedule(static)
            for (size_t t = 0; t < nt; ++t) {
                float nx_ = fNorm[t*3], ny_ = fNorm[t*3+1], nz_ = fNorm[t*3+2];
                float wSelf = std::max(fArea[t], 1e-8f);
                float sx = nx_ * wSelf, sy = ny_ * wSelf, sz = nz_ * wSelf;
                for (int k = 0; k < 3; ++k) {
                    int32_t nb = faceNbr[t*3 + k];
                    if (nb < 0) continue;
                    float mx = fNorm[nb*3], my = fNorm[nb*3+1], mz = fNorm[nb*3+2];
                    float dp = std::clamp(nx_*mx + ny_*my + nz_*mz, -1.0f, 1.0f);
                    float ang = std::acos(dp);
                    float wr = std::exp(-ang * ang * inv2SigmaR2);
                    float w = std::max(fArea[nb], 1e-8f) * wr;
                    sx += mx * w; sy += my * w; sz += mz * w;
                }
                float l = std::sqrt(sx*sx + sy*sy + sz*sz);
                if (l > 1e-10f) { fNormNext[t*3] = sx / l; fNormNext[t*3+1] = sy / l; fNormNext[t*3+2] = sz / l; }
                else { fNormNext[t*3] = nx_; fNormNext[t*3+1] = ny_; fNormNext[t*3+2] = nz_; }
            }
            fNorm.swap(fNormNext);
        }

        // Project vertices onto filtered face planes (2 conservative steps, strictly clamped to 0.35*res envelope)
        for (int projIt = 0; projIt < 2; ++projIt) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < nv; ++i) {
                float px = outPos[i*3], py = outPos[i*3+1], pz = outPos[i*3+2];
                if (isBndVert[i]) {
                    tmpPos[i*3] = px; tmpPos[i*3+1] = py; tmpPos[i*3+2] = pz;
                    continue;
                }
                uint32_t fb = vfOff[i], fe = vfOff[i + 1];
                float dx = 0, dy = 0, dz = 0, wSum = 0;
                for (uint32_t fi = fb; fi < fe; ++fi) {
                    uint32_t t = vfIdx[fi];
                    uint32_t a = outTris[t*3], b = outTris[t*3+1], c = outTris[t*3+2];
                    float cx = (outPos[a*3] + outPos[b*3] + outPos[c*3]) * (1.0f / 3.0f);
                    float cy = (outPos[a*3+1] + outPos[b*3+1] + outPos[c*3+1]) * (1.0f / 3.0f);
                    float cz = (outPos[a*3+2] + outPos[b*3+2] + outPos[c*3+2]) * (1.0f / 3.0f);
                    float fnx = fNorm[t*3], fny = fNorm[t*3+1], fnz = fNorm[t*3+2];
                    float proj = (cx - px) * fnx + (cy - py) * fny + (cz - pz) * fnz;
                    float w = std::max(fArea[t], 1e-8f);
                    dx += w * proj * fnx; dy += w * proj * fny; dz += w * proj * fnz;
                    wSum += w;
                }
                if (wSum > 1e-10f) {
                    float invW = 0.65f / wSum;
                    clampToEnvelope(i, px, py, pz, px + dx * invW, py + dy * invW, pz + dz * invW,
                                    origPos, tmpPos[i*3], tmpPos[i*3+1], tmpPos[i*3+2]);
                } else {
                    tmpPos[i*3] = px; tmpPos[i*3+1] = py; tmpPos[i*3+2] = pz;
                }
            }
            outPos.swap(tmpPos);
        }

        double varAfter = computeFaceStats(outPos, fNorm, fArea);
        double dispSqSum = 0.0;
        float maxD = 0.0f, maxSdfObs = 0.0f;
        for (size_t i = 0; i < nv; ++i) {
            float dx = outPos[i*3] - origPos[i*3];
            float dy = outPos[i*3+1] - origPos[i*3+1];
            float dz = outPos[i*3+2] - origPos[i*3+2];
            float d = std::sqrt(dx*dx + dy*dy + dz*dz);
            dispSqSum += static_cast<double>(d) * d;
            if (d > maxD) maxD = d;
            if (d > 1e-6f) {
                float sv = std::fabs(sampleSdfTrilinear(outPos[i*3], outPos[i*3+1], outPos[i*3+2]));
                if (sv < 1e8f && sv > maxSdfObs) maxSdfObs = sv;
            }
        }
        double rmsD = std::sqrt(dispSqSum / static_cast<double>(nv));
        double polSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tPol0).count();
        std::printf("[Polish] iters=%d %.2fs | max_disp=%.2fmm (limit %.2fmm) rms_disp=%.2fmm | max_sdf=%.2fmm | normal_var %.5f -> %.5f (%.1f%% drop)\n",
                    polishIters, polSec, maxD * 1000.0f, maxDisp * 1000.0f, rmsD * 1000.0, maxSdfObs * 1000.0f,
                    varBefore, varAfter, varBefore > 1e-12 ? (1.0 - varAfter / varBefore) * 100.0 : 0.0);
    }

    // Area-weighted vertex normals + geometric cavity (mean curvature proxy)
    std::vector<float> vNorm(nv * 3, 0.0f);
    std::vector<float> vNbrSum(nv * 3, 0.0f);
    std::vector<uint32_t> vDeg(nv, 0);
    for (size_t t = 0; t < nt; ++t) {
        uint32_t a = outTris[t * 3], b = outTris[t * 3 + 1], c = outTris[t * 3 + 2];
        float ax = outPos[a*3], ay = outPos[a*3+1], az = outPos[a*3+2];
        float bx = outPos[b*3], by = outPos[b*3+1], bz = outPos[b*3+2];
        float cx = outPos[c*3], cy = outPos[c*3+1], cz = outPos[c*3+2];
        float fnx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
        float fny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
        float fnz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        uint32_t vs[3] = {a, b, c};
        for (int k = 0; k < 3; ++k) {
            vNorm[vs[k]*3 + 0] += fnx;
            vNorm[vs[k]*3 + 1] += fny;
            vNorm[vs[k]*3 + 2] += fnz;
        }
        auto addEdge = [&](uint32_t u, uint32_t v) {
            vNbrSum[u*3 + 0] += outPos[v*3 + 0];
            vNbrSum[u*3 + 1] += outPos[v*3 + 1];
            vNbrSum[u*3 + 2] += outPos[v*3 + 2];
            vDeg[u]++;
        };
        addEdge(a, b); addEdge(b, a);
        addEdge(b, c); addEdge(c, b);
        addEdge(c, a); addEdge(a, c);
    }

    std::vector<float> vCav(nv, 0.5f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nv; ++i) {
        float nx_ = vNorm[i*3], ny_ = vNorm[i*3+1], nz_ = vNorm[i*3+2];
        float len = std::sqrt(nx_*nx_ + ny_*ny_ + nz_*nz_);
        if (len > 1e-8f) { nx_ /= len; ny_ /= len; nz_ /= len; }
        else { nx_ = 0; ny_ = 0; nz_ = 1; }
        vNorm[i*3] = nx_; vNorm[i*3+1] = ny_; vNorm[i*3+2] = nz_;
        if (vDeg[i] > 0) {
            float invD = 1.0f / static_cast<float>(vDeg[i]);
            float dx = vNbrSum[i*3] * invD - outPos[i*3];
            float dy = vNbrSum[i*3+1] * invD - outPos[i*3+1];
            float dz = vNbrSum[i*3+2] * invD - outPos[i*3+2];
            float curv = (dx * nx_ + dy * ny_ + dz * nz_) / res;
            vCav[i] = std::clamp(0.68f - curv * 1.25f, 0.18f, 1.0f);
        }
    }

    // Write VMH1
    std::ofstream out(outPath, std::ios::binary);
    if (!out) { std::cerr << "Failed opening output: " << outPath << "\n"; return 1; }
    const char magic[4] = {'V','M','H','1'};
    uint32_t nv32 = static_cast<uint32_t>(nv), nt32 = static_cast<uint32_t>(nt);
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&nv32), 4);
    out.write(reinterpret_cast<const char*>(&nt32), 4);
    out.write(reinterpret_cast<const char*>(&res), 4);
    out.write(reinterpret_cast<const char*>(outPos.data()), static_cast<std::streamsize>(nv * 12));
    out.write(reinterpret_cast<const char*>(vNorm.data()), static_cast<std::streamsize>(nv * 12));
    out.write(reinterpret_cast<const char*>(vCav.data()), static_cast<std::streamsize>(nv * 4));
    out.write(reinterpret_cast<const char*>(outInt.data()), static_cast<std::streamsize>(nv * 4));
    out.write(reinterpret_cast<const char*>(outRgb.data()), static_cast<std::streamsize>(nv * 12));
    out.write(reinterpret_cast<const char*>(outHasRgb.data()), static_cast<std::streamsize>(nv));
    out.write(reinterpret_cast<const char*>(outTris.data()), static_cast<std::streamsize>(nt * 12));
    out.close();

    auto tEnd = std::chrono::steady_clock::now();
    std::printf("[ray_tsdf DONE] Wrote %s (%zu verts, %zu tris) in %.2fs total\n",
                outPath.c_str(), nv, nt, std::chrono::duration<double>(tEnd - t0).count());
    return 0;
}
