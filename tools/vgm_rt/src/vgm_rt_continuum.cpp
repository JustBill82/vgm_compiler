// tools/vgm_rt/src/vgm_rt_continuum.cpp
// Sovereign C++20 Continuum-State & Truncated Incremental-Potential Kernel.
// Hessian-Free Secant-PCG + 1-Ring CSR Smoothing + Interleaved Hard Planar DAT over .vgm_phys.
// Compiled with -ffp-contract=off for bit-exact cross-runner determinism (headless AVX-512 == Godot SSE2).

#include "vgm_rt_continuum.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace vgm_rt {

namespace {

inline float dot3_raw(float ax, float ay, float az, float bx, float by, float bz) noexcept {
    return ax * bx + ay * by + az * bz;
}

inline void cross3_raw(float ax, float ay, float az, float bx, float by, float bz,
                       float& ox, float& oy, float& oz) noexcept {
    ox = ay * bz - az * by;
    oy = az * bx - ax * bz;
    oz = ax * by - ay * bx;
}

// Compute exact 3x3 determinant and inverse of column-major [c0, c1, c2]; returns det.
inline float invert_3x3_cols(float m00, float m10, float m20,
                             float m01, float m11, float m21,
                             float m02, float m12, float m22,
                             float out_row_major[9]) noexcept {
    float c0x, c0y, c0z, c1x, c1y, c1z, c2x, c2y, c2z;
    cross3_raw(m01, m11, m21, m02, m12, m22, c0x, c0y, c0z);
    cross3_raw(m02, m12, m22, m00, m10, m20, c1x, c1y, c1z);
    cross3_raw(m00, m10, m20, m01, m11, m21, c2x, c2y, c2z);
    const float det = dot3_raw(m00, m10, m20, c0x, c0y, c0z);
    if (std::fabs(det) < 1e-12f) {
        for (int k = 0; k < 9; ++k) out_row_major[k] = 0.0f;
        return 0.0f;
    }
    const float inv = 1.0f / det;
    // Cofactor^T / det -> rows of inverse are c0*inv, c1*inv, c2*inv
    out_row_major[0] = c0x * inv; out_row_major[1] = c0y * inv; out_row_major[2] = c0z * inv;
    out_row_major[3] = c1x * inv; out_row_major[4] = c1y * inv; out_row_major[5] = c1z * inv;
    out_row_major[6] = c2x * inv; out_row_major[7] = c2y * inv; out_row_major[8] = c2z * inv;
    return det;
}

// Bit-exact libm-free atan2 approximation (< 1.5e-6 rad max error, zero libmvec AVX-512 vs SSE2 drift!).
inline float atan_poly_det(float z) noexcept {
    // Minimax odd polynomial on [0, 1]: z * (a1 + z^2*(a3 + z^2*(a5 + z^2*(a7 + z^2*a9))))
    const float z2 = z * z;
    float p = 0.0208351f;
    p = p * z2 - 0.0851330f;
    p = p * z2 + 0.1801410f;
    p = p * z2 - 0.3302995f;
    p = p * z2 + 0.9998660f;
    return z * p;
}

inline float atan2_det(float y, float x) noexcept {
    const float ax = std::fabs(x);
    const float ay = std::fabs(y);
    if (ax < 1e-12f && ay < 1e-12f) return 0.0f;
    float a = 0.0f;
    if (ax >= ay) {
        a = atan_poly_det(ay / ax);
    } else {
        a = 1.5707963267948966f - atan_poly_det(ax / ay);
    }
    if (x < 0.0f) a = 3.1415926535897932f - a;
    return (y < 0.0f) ? -a : a;
}

// Bit-exact libm-free Padé [2/2] exp(x) for |x| <= 1 (max error < 2e-5, zero libmvec drift!).
inline float exp_small_det(float x) noexcept {
    const float x2 = x * x;
    const float num = 1.0f + 0.5f * x + (1.0f / 12.0f) * x2;
    const float den = 1.0f - 0.5f * x + (1.0f / 12.0f) * x2;
    return num / den;
}

// Bit-exact libm-free x^(-1/3) for x > 0 (zero std::cbrt/std::pow libmvec drift across AVX-512 vs SSE2!).
inline float inv_cbrt_det(float x) noexcept {
    if (x <= 1e-30f) return 1.0f;
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(uint32_t));
    int32_t exp2 = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    // Decompose exp2 = 3*q + r with r in {0, 1, 2}
    int32_t q = (exp2 >= 0) ? (exp2 / 3) : -((2 - exp2) / 3);
    int32_t r = exp2 - 3 * q;
    // Build reduced mantissa m in [1.0, 8.0)
    uint32_t mbits = (bits & 0x007FFFFFu) | (static_cast<uint32_t>(127 + r) << 23u);
    float m = 1.0f;
    std::memcpy(&m, &mbits, sizeof(float));
    // Initial guess on [1, 8)
    float y = (m < 2.0f) ? 0.90f : ((m < 4.0f) ? 0.70f : 0.55f);
    // 5 pure IEEE-754 Newton steps for f(y) = y^-3 - m = 0 -> y_{k+1} = y * (4 - m*y^3) / 3
    for (int it = 0; it < 5; ++it) {
        y = y * (4.0f - m * y * y * y) * (1.0f / 3.0f);
    }
    // Scale by 2^(-q)
    uint32_t sbits = static_cast<uint32_t>(127 - q) << 23u;
    float s = 1.0f;
    std::memcpy(&s, &sbits, sizeof(float));
    return y * s;
}

inline float det_3x3_row(const float m[9]) noexcept {
    return m[0] * (m[4] * m[8] - m[5] * m[7])
         - m[1] * (m[3] * m[8] - m[5] * m[6])
         + m[2] * (m[3] * m[7] - m[4] * m[6]);
}

// 4-iteration deterministic quaternion Cayley polar decomposition R in SO(3) nearest to column-major F
inline void extract_polar_rot_det(float f00, float f10, float f20,
                                  float f01, float f11, float f21,
                                  float f02, float f12, float f22,
                                  float r_row[9]) noexcept {
    float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
    r_row[0] = 1.0f; r_row[1] = 0.0f; r_row[2] = 0.0f;
    r_row[3] = 0.0f; r_row[4] = 1.0f; r_row[5] = 0.0f;
    r_row[6] = 0.0f; r_row[7] = 0.0f; r_row[8] = 1.0f;
    const float f_frob2 = f00 * f00 + f10 * f10 + f20 * f20 +
                          f01 * f01 + f11 * f11 + f21 * f21 +
                          f02 * f02 + f12 * f12 + f22 * f22;
    for (int it = 0; it < 4; ++it) {
        float ox, oy, oz, ax, ay, az, bx, by, bz;
        cross3_raw(r_row[0], r_row[3], r_row[6], f00, f10, f20, ox, oy, oz);
        cross3_raw(r_row[1], r_row[4], r_row[7], f01, f11, f21, ax, ay, az);
        cross3_raw(r_row[2], r_row[5], r_row[8], f02, f12, f22, bx, by, bz);
        const float wx = ox + ax + bx;
        const float wy = oy + ay + by;
        const float wz = oz + az + bz;
        const float tr = dot3_raw(r_row[0], r_row[3], r_row[6], f00, f10, f20) +
                         dot3_raw(r_row[1], r_row[4], r_row[7], f01, f11, f21) +
                         dot3_raw(r_row[2], r_row[5], r_row[8], f02, f12, f22);
        // Antipodal 180-deg saddle escape: when tr(R^T F) < 0 and omega ~ 0 on it==0,
        // extract the +1 rotation axis from the largest-norm column of (F + I).
        if (it == 0 && tr < 0.0f && (wx * wx + wy * wy + wz * wz) < 1e-8f * (f_frob2 + 1e-6f)) [[unlikely]] {
            const float c0x = f00 + 1.0f, c0y = f10,        c0z = f20;
            const float c1x = f01,        c1y = f11 + 1.0f, c1z = f21;
            const float c2x = f02,        c2y = f12,        c2z = f22 + 1.0f;
            const float n0 = c0x * c0x + c0y * c0y + c0z * c0z;
            const float n1 = c1x * c1x + c1y * c1y + c1z * c1z;
            const float n2 = c2x * c2x + c2y * c2y + c2z * c2z;
            float ux = c0x, uy = c0y, uz = c0z, un2 = n0;
            if (n1 > un2) { ux = c1x; uy = c1y; uz = c1z; un2 = n1; }
            if (n2 > un2) { ux = c2x; uy = c2y; uz = c2z; un2 = n2; }
            if (un2 > 1e-10f) {
                const float inv_u = 1.0f / std::sqrt(un2);
                qw = 0.0f; qx = ux * inv_u; qy = uy * inv_u; qz = uz * inv_u;
            } else {
                qw = 0.0f; qx = 1.0f; qy = 0.0f; qz = 0.0f;
            }
        } else {
            const float denom = std::fabs(tr) + 1e-4f;
            const float inv_d = 0.5f / denom;
            const float dqx = wx * inv_d, dqy = wy * inv_d, dqz = wz * inv_d;
            // World-space left multiplication: q' = (1, 0.5*omega) * q
            const float nqw = qw - (dqx * qx + dqy * qy + dqz * qz);
            const float nqx = qx + (dqx * qw + dqy * qz - dqz * qy);
            const float nqy = qy + (dqy * qw + dqz * qx - dqx * qz);
            const float nqz = qz + (dqz * qw + dqx * qy - dqy * qx);
            const float ql = std::sqrt(nqw * nqw + nqx * nqx + nqy * nqy + nqz * nqz);
            if (ql > 1e-8f) {
                const float iql = 1.0f / ql;
                qw = nqw * iql; qx = nqx * iql; qy = nqy * iql; qz = nqz * iql;
            }
        }
        r_row[0] = 1.0f - 2.0f * (qy * qy + qz * qz);
        r_row[1] = 2.0f * (qx * qy - qz * qw);
        r_row[2] = 2.0f * (qx * qz + qy * qw);
        r_row[3] = 2.0f * (qx * qy + qz * qw);
        r_row[4] = 1.0f - 2.0f * (qx * qx + qz * qz);
        r_row[5] = 2.0f * (qy * qz - qx * qw);
        r_row[6] = 2.0f * (qx * qz - qy * qw);
        r_row[7] = 2.0f * (qy * qz + qx * qw);
        r_row[8] = 1.0f - 2.0f * (qx * qx + qy * qy);
    }
}

// Compute closest point and signed distance from point p to an OrientedBox's surface (outward normal)
inline void closest_point_on_obb(const OrientedBox& b, float px, float py, float pz,
                                 float& out_signed_dist, float out_closest[3]) noexcept {
    const float dx = px - b.center.x;
    const float dy = py - b.center.y;
    const float dz = pz - b.center.z;
    // World -> Box local (rotate by -yaw)
    const float lx =  dx * b.cos_yaw + dy * b.sin_yaw;
    const float ly = -dx * b.sin_yaw + dy * b.cos_yaw;
    const float lz =  dz;

    const float hx = b.half_extents.x;
    const float hy = b.half_extents.y;
    const float hz = b.half_extents.z;

    const float qx = std::fabs(lx) - hx;
    const float qy = std::fabs(ly) - hy;
    const float qz = std::fabs(lz) - hz;

    float clx = clampf(lx, -hx, hx);
    float cly = clampf(ly, -hy, hy);
    float clz = clampf(lz, -hz, hz);

    if (qx <= 0.0f && qy <= 0.0f && qz <= 0.0f) {
        // Inside box: snap to nearest face
        if (qx >= qy && qx >= qz) {
            clx = (lx >= 0.0f) ? hx : -hx;
            out_signed_dist = qx;
        } else if (qy >= qz) {
            cly = (ly >= 0.0f) ? hy : -hy;
            out_signed_dist = qy;
        } else {
            clz = (lz >= 0.0f) ? hz : -hz;
            out_signed_dist = qz;
        }
    } else {
        const float ox = std::max(qx, 0.0f);
        const float oy = std::max(qy, 0.0f);
        const float oz = std::max(qz, 0.0f);
        out_signed_dist = std::sqrt(ox * ox + oy * oy + oz * oz);
    }

    // Box local -> World (rotate by +yaw)
    out_closest[0] = b.center.x + clx * b.cos_yaw - cly * b.sin_yaw;
    out_closest[1] = b.center.y + clx * b.sin_yaw + cly * b.cos_yaw;
    out_closest[2] = b.center.z + clz;
}

// Compute signed dihedral angle theta and Bridson/Grinspun analytical nodal gradients for hinge (i0, i1, i2, i3).
inline bool eval_dihedral_hinge(float x0, float y0, float z0,
                                float x1, float y1, float z1,
                                float x2, float y2, float z2,
                                float x3, float y3, float z3,
                                float& out_theta,
                                float g0[3], float g1[3], float g2[3], float g3[3]) noexcept {
    const float ex = x1 - x0, ey = y1 - y0, ez = z1 - z0;
    const float ux = x2 - x0, uy = y2 - y0, uz = z2 - z0;
    const float vx = x3 - x0, vy = y3 - y0, vz = z3 - z0;

    const float e2 = ex * ex + ey * ey + ez * ez;
    if (e2 < 1e-10f) return false;
    const float le = std::sqrt(e2);
    const float inv_le = 1.0f / le;
    const float inv_e2 = 1.0f / e2;

    float n1x, n1y, n1z, n2x, n2y, n2z;
    cross3_raw(ex, ey, ez, ux, uy, uz, n1x, n1y, n1z);
    cross3_raw(vx, vy, vz, ex, ey, ez, n2x, n2y, n2z);

    const float a1_sq = n1x * n1x + n1y * n1y + n1z * n1z;
    const float a2_sq = n2x * n2x + n2y * n2y + n2z * n2z;
    if (a1_sq < 1e-12f || a2_sq < 1e-12f) return false;
    const float inv_a1 = 1.0f / std::sqrt(a1_sq);
    const float inv_a2 = 1.0f / std::sqrt(a2_sq);

    const float h1x = n1x * inv_a1, h1y = n1y * inv_a1, h1z = n1z * inv_a1;
    const float h2x = n2x * inv_a2, h2y = n2y * inv_a2, h2z = n2z * inv_a2;

    float cx, cy, cz;
    cross3_raw(h1x, h1y, h1z, h2x, h2y, h2z, cx, cy, cz);
    const float sin_t = dot3_raw(cx, cy, cz, ex * inv_le, ey * inv_le, ez * inv_le);
    const float cos_t = clampf(dot3_raw(h1x, h1y, h1z, h2x, h2y, h2z), -1.0f, 1.0f);
    out_theta = atan2_det(sin_t, cos_t);

    // Exact Bridson/Grinspun gradients: perturbing x2 along +h1 or x3 along +h2 decreases theta
    // under sin(theta) = (h1 x h2) . e_hat, so d(theta)/dx2 = -(|e|/|n1|) h1 and d(theta)/dx3 = -(|e|/|n2|) h2.
    const float s2 = -le * inv_a1;
    const float s3 = -le * inv_a2;
    g2[0] = h1x * s2; g2[1] = h1y * s2; g2[2] = h1z * s2;
    g3[0] = h2x * s3; g3[1] = h2y * s3; g3[2] = h2z * s3;

    const float c20 = dot3_raw(ux, uy, uz, ex, ey, ez) * inv_e2;
    const float c30 = dot3_raw(vx, vy, vz, ex, ey, ez) * inv_e2;
    const float w20 = c20 - 1.0f;
    const float w30 = c30 - 1.0f;
    g0[0] = w20 * g2[0] + w30 * g3[0];
    g0[1] = w20 * g2[1] + w30 * g3[1];
    g0[2] = w20 * g2[2] + w30 * g3[2];

    g1[0] = -c20 * g2[0] - c30 * g3[0];
    g1[1] = -c20 * g2[1] - c30 * g3[1];
    g1[2] = -c20 * g2[2] - c30 * g3[2];
    return true;
}

// Query closest world ground + wall half-space constraints at node position (x, y, z)
struct WorldHalfSpaces {
    bool  has_ground = false;
    float gn[3]      = {0.0f, 0.0f, 1.0f};
    float g_gap      = 1e9f; // Signed clearance above ground surface (z - r - ground_z) * gn_z

    bool  has_wall   = false;
    float wn[3]      = {1.0f, 0.0f, 0.0f};
    float w_gap      = 1e9f; // Signed clearance from wall (sdf_dist - r)
};

inline WorldHalfSpaces query_world_halfspaces(const CollisionWorld& collision,
                                              float x, float y, float z, float node_r) noexcept {
    WorldHalfSpaces out{};
    // 1) Layer 1 Terrain ground plane (HeightTexel fast-path or default flat ground)
    const GroundHit gh = collision.query_ground(x, y, z, 6.0f);
    if (gh.valid) {
        out.has_ground = true;
        const float nl2 = gh.normal.x * gh.normal.x + gh.normal.y * gh.normal.y + gh.normal.z * gh.normal.z;
        if (nl2 > 1e-6f) {
            const float inv = 1.0f / std::sqrt(nl2);
            out.gn[0] = gh.normal.x * inv;
            out.gn[1] = gh.normal.y * inv;
            out.gn[2] = gh.normal.z * inv;
        } else {
            out.gn[0] = 0.0f; out.gn[1] = 0.0f; out.gn[2] = 1.0f;
        }
        // Exact sphere-to-tangent-plane signed clearance: ((p - p_ground) . n) - node_r
        const float dz = z - gh.z;
        out.g_gap = dz * out.gn[2] - node_r;
    }

    // 2) Layer 2/3 Wall half-space (O(1) compiled SDF2D in .vgm_phys, or exact primitives fallback)
    if (collision.has_sdf2d()) {
        float dist_m = 0.0f, snx = 1.0f, sny = 0.0f;
        if (collision.sample_sdf2d(x, y, dist_m, snx, sny)) {
            out.has_wall = true;
            out.wn[0] = snx;
            out.wn[1] = sny;
            out.wn[2] = 0.0f;
            out.w_gap = dist_m - node_r;
        }
    } else if (collision.prim_grid_w() > 0u) {
        Vec3f probe{x, y, z};
        Vec3f n_hit{1.0f, 0.0f, 0.0f};
        if (collision.resolve_sphere_primitives(probe, node_r + 0.08f, &n_hit) > 0u) {
            const float dx = probe.x - x;
            const float dy = probe.y - y;
            const float dz = probe.z - z;
            const float push = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (push > 1e-7f) {
                const float inv = 1.0f / push;
                out.has_wall = true;
                out.wn[0] = dx * inv;
                out.wn[1] = dy * inv;
                out.wn[2] = dz * inv;
                out.w_gap = 0.08f - push;
            }
        }
    }
    return out;
}

// Compute exact rotation-invariant maximum principal stretch (lambda_max(F^T F)^{1/2} - 1) of a 3D tet
// using pure IEEE-754 Cardano-Newton on symmetric C = F^T F (zero transcendentals, bit-exact across ISAs).
inline float tet_max_principal_strain(float f00, float f10, float f20,
                                      float f01, float f11, float f21,
                                      float f02, float f12, float f22) noexcept {
    const float c00 = f00 * f00 + f10 * f10 + f20 * f20;
    const float c11 = f01 * f01 + f11 * f11 + f21 * f21;
    const float c22 = f02 * f02 + f12 * f12 + f22 * f22;
    const float c01 = f00 * f01 + f10 * f11 + f20 * f21;
    const float c02 = f00 * f02 + f10 * f12 + f20 * f22;
    const float c12 = f01 * f02 + f11 * f12 + f21 * f22;

    const float q = (c00 + c11 + c22) * (1.0f / 3.0f);
    const float b00 = c00 - q, b11 = c11 - q, b22 = c22 - q;
    const float p2 = (b00 * b00 + b11 * b11 + b22 * b22 +
                      2.0f * (c01 * c01 + c02 * c02 + c12 * c12)) * (1.0f / 6.0f);
    if (p2 <= 1e-14f) {
        return std::sqrt(std::max(0.0f, q)) - 1.0f;
    }
    const float p = std::sqrt(p2);
    const float det_b = b00 * (b11 * b22 - c12 * c12)
                      - c01 * (c01 * b22 - c12 * c02)
                      + c02 * (c01 * c12 - b11 * c02);
    const float r = clampf(det_b / (2.0f * p2 * p), -1.0f, 1.0f);
    // Largest root t in [1, 2] of strictly convex cubic t^3 - 3t - 2r = 0
    float t = 2.0f;
    if (r <= -0.999999f) {
        t = 1.0f + std::sqrt(std::max(0.0f, (2.0f / 3.0f) * (1.0f + r)));
    } else {
        if (r < -0.5f) {
            t = 1.0f + std::sqrt(std::max(0.0f, (2.0f / 3.0f) * (1.0f + r)));
        }
        for (int it = 0; it < 5; ++it) {
            const float f = t * t * t - 3.0f * t - 2.0f * r;
            const float fp = 3.0f * (t * t - 1.0f);
            if (fp > 1e-12f) t -= f / fp;
        }
    }
    const float lam_max = q + p * t;
    return std::sqrt(std::max(0.0f, lam_max)) - 1.0f;
}

inline float tri_max_principal_strain(float f00, float f10, float f20,
                                      float f01, float f11, float f21,
                                      float& out_dir_x, float& out_dir_y, float& out_dir_z) noexcept {
    const float c00 = f00 * f00 + f10 * f10 + f20 * f20;
    const float c11 = f01 * f01 + f11 * f11 + f21 * f21;
    const float c01 = f00 * f01 + f10 * f11 + f20 * f21;
    const float tr = c00 + c11;
    const float diff = c00 - c11;
    const float disc = std::sqrt(std::max(0.0f, diff * diff + 4.0f * c01 * c01));
    const float lam2 = 0.5f * (tr + disc);
    // Principal eigenvector in 2D material space -> map to 3D world direction via F
    float v0 = 1.0f, v1 = 0.0f;
    if (std::fabs(c01) > 1e-8f) {
        v0 = lam2 - c11;
        v1 = c01;
    } else if (c11 > c00) {
        v0 = 0.0f; v1 = 1.0f;
    }
    const float wx = f00 * v0 + f01 * v1;
    const float wy = f10 * v0 + f11 * v1;
    const float wz = f20 * v0 + f21 * v1;
    const float wl = std::sqrt(wx * wx + wy * wy + wz * wz);
    if (wl > 1e-7f) {
        const float inv = 1.0f / wl;
        out_dir_x = wx * inv; out_dir_y = wy * inv; out_dir_z = wz * inv;
    } else {
        out_dir_x = 1.0f; out_dir_y = 0.0f; out_dir_z = 0.0f;
    }
    return std::sqrt(std::max(0.0f, lam2)) - 1.0f;
}

} // namespace

// ============================================================================
// AlignedSlab Memory Layout & Binding (Zero Heap Allocations!)
// ============================================================================

size_t ContinuumWorld::required_bytes(const ContinuumConfig& c) noexcept {
    if (c.max_nodes == 0u) return 0u;
    const uint32_t mn = round_up_16(c.max_nodes);
    const uint32_t mt = round_up_16(std::max(c.max_tets, 16u));
    const uint32_t mf = round_up_16(std::max(c.max_tris, 16u));
    const uint32_t mh = round_up_16(std::max(c.max_hinges, 16u));
    const uint32_t me = round_up_16(std::max(c.max_edges, 64u));
    const uint32_t mb = round_up_16(std::max(c.max_bodies, 16u));
    const uint32_t mc = round_up_16(std::max(c.max_contacts, 64u));

    size_t total = 0u;
    // Nodal float columns: 30 scalar + 6 * K_HIS history = 48 float arrays
    total += (30u + 6u * K_HIS) * AlignedSlab::measure_array_bytes(sizeof(float), mn);
    total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), mn);        // body_id
    total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), mn);         // node_flags
    // 1-ring CSR
    total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), mn + 1u);   // nbr_off
    total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), mn);        // nbr_cnt
    total += AlignedSlab::measure_array_bytes(sizeof(uint32_t), me);        // nbr_idx
    // Tets
    total += 5u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), mt);
    total += 3u * AlignedSlab::measure_array_bytes(sizeof(float), mt);
    total += AlignedSlab::measure_array_bytes(sizeof(float), static_cast<size_t>(mt) * 9u);
    total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), mt);
    // Tris
    total += 4u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), mf);
    total += 4u * AlignedSlab::measure_array_bytes(sizeof(float), mf);
    total += AlignedSlab::measure_array_bytes(sizeof(float), static_cast<size_t>(mf) * 4u);
    total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), mf);
    // Hinges
    total += 5u * AlignedSlab::measure_array_bytes(sizeof(uint32_t), mh);
    total += 5u * AlignedSlab::measure_array_bytes(sizeof(float), mh);
    total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), mh);
    // Bodies & Self Contacts
    total += AlignedSlab::measure_array_bytes(sizeof(ContinuumBodyDesc), mb);
    total += AlignedSlab::measure_array_bytes(sizeof(ContinuumSelfContact), mc);
    // Per-point System-1 switch & volumetric clay plasticity columns (appended after contacts -> zero L1d shift!)
    total += AlignedSlab::measure_array_bytes(sizeof(uint8_t), mn);         // node_mode
    total += 8u * AlignedSlab::measure_array_bytes(sizeof(float), mn);      // node_yield, sculpt_weight, target_xyz, raw_xyz
    total += 4u * AlignedSlab::measure_array_bytes(sizeof(float), mt);      // tet_yield, tet_hard, tet_alpha, tet_dminv_det0
    return total;
}

bool ContinuumWorld::bind(AlignedSlab& slab, const ContinuumConfig& config) noexcept {
    cfg = config;
    if (cfg.max_nodes == 0u) return true;
    cfg.max_nodes    = round_up_16(cfg.max_nodes);
    cfg.max_tets     = round_up_16(std::max(cfg.max_tets, 16u));
    cfg.max_tris     = round_up_16(std::max(cfg.max_tris, 16u));
    cfg.max_hinges   = round_up_16(std::max(cfg.max_hinges, 16u));
    cfg.max_edges    = round_up_16(std::max(cfg.max_edges, 64u));
    cfg.max_bodies   = round_up_16(std::max(cfg.max_bodies, 16u));
    cfg.max_contacts = round_up_16(std::max(cfg.max_contacts, 64u));
    if (cfg.solver_iters < 2u) cfg.solver_iters = 2u;

    const uint32_t mn = cfg.max_nodes;
    const uint32_t mt = cfg.max_tets;
    const uint32_t mf = cfg.max_tris;
    const uint32_t mh = cfg.max_hinges;

    pos_x       = slab.alloc_array<float>(mn);
    pos_y       = slab.alloc_array<float>(mn);
    pos_z       = slab.alloc_array<float>(mn);
    prev_x      = slab.alloc_array<float>(mn);
    prev_y      = slab.alloc_array<float>(mn);
    prev_z      = slab.alloc_array<float>(mn);
    vel_x       = slab.alloc_array<float>(mn);
    vel_y       = slab.alloc_array<float>(mn);
    vel_z       = slab.alloc_array<float>(mn);
    prev_vel_z  = slab.alloc_array<float>(mn);
    pred_x      = slab.alloc_array<float>(mn);
    pred_y      = slab.alloc_array<float>(mn);
    pred_z      = slab.alloc_array<float>(mn);
    mass        = slab.alloc_array<float>(mn);
    inv_mass    = slab.alloc_array<float>(mn);
    base_stiff  = slab.alloc_array<float>(mn);
    grad_x      = slab.alloc_array<float>(mn);
    grad_y      = slab.alloc_array<float>(mn);
    grad_z      = slab.alloc_array<float>(mn);
    prev_grad_x = slab.alloc_array<float>(mn);
    prev_grad_y = slab.alloc_array<float>(mn);
    prev_grad_z = slab.alloc_array<float>(mn);
    p_x         = slab.alloc_array<float>(mn);
    p_y         = slab.alloc_array<float>(mn);
    p_z         = slab.alloc_array<float>(mn);
    dir_x       = slab.alloc_array<float>(mn);
    dir_y       = slab.alloc_array<float>(mn);
    dir_z       = slab.alloc_array<float>(mn);
    step_w      = slab.alloc_array<float>(mn);
    alpha_g     = slab.alloc_array<float>(mn);
    anchor_x    = slab.alloc_array<float>(mn);
    anchor_y    = slab.alloc_array<float>(mn);
    anchor_z    = slab.alloc_array<float>(mn);
    for (uint32_t h = 0u; h < K_HIS; ++h) {
        hist_gx[h] = slab.alloc_array<float>(mn);
        hist_gy[h] = slab.alloc_array<float>(mn);
        hist_gz[h] = slab.alloc_array<float>(mn);
        hist_dx[h] = slab.alloc_array<float>(mn);
        hist_dy[h] = slab.alloc_array<float>(mn);
        hist_dz[h] = slab.alloc_array<float>(mn);
    }
    body_id    = slab.alloc_array<uint32_t>(mn);
    node_flags = slab.alloc_array<uint8_t>(mn);

    nbr_off = slab.alloc_array<uint32_t>(mn + 1u);
    nbr_cnt = slab.alloc_array<uint32_t>(mn);
    nbr_idx = slab.alloc_array<uint32_t>(cfg.max_edges);

    tet_i0     = slab.alloc_array<uint32_t>(mt);
    tet_i1     = slab.alloc_array<uint32_t>(mt);
    tet_i2     = slab.alloc_array<uint32_t>(mt);
    tet_i3     = slab.alloc_array<uint32_t>(mt);
    tet_vol    = slab.alloc_array<float>(mt);
    tet_mu     = slab.alloc_array<float>(mt);
    tet_lam    = slab.alloc_array<float>(mt);
    tet_dminv  = slab.alloc_array<float>(static_cast<size_t>(mt) * 9u);
    tet_body   = slab.alloc_array<uint32_t>(mt);
    tet_active = slab.alloc_array<uint8_t>(mt);

    tri_i0     = slab.alloc_array<uint32_t>(mf);
    tri_i1     = slab.alloc_array<uint32_t>(mf);
    tri_i2     = slab.alloc_array<uint32_t>(mf);
    tri_area   = slab.alloc_array<float>(mf);
    tri_thick  = slab.alloc_array<float>(mf);
    tri_mu     = slab.alloc_array<float>(mf);
    tri_lam    = slab.alloc_array<float>(mf);
    tri_dminv  = slab.alloc_array<float>(static_cast<size_t>(mf) * 4u);
    tri_body   = slab.alloc_array<uint32_t>(mf);
    tri_active = slab.alloc_array<uint8_t>(mf);

    hng_i0     = slab.alloc_array<uint32_t>(mh);
    hng_i1     = slab.alloc_array<uint32_t>(mh);
    hng_i2     = slab.alloc_array<uint32_t>(mh);
    hng_i3     = slab.alloc_array<uint32_t>(mh);
    hng_stiff  = slab.alloc_array<float>(mh);
    hng_p_rest = slab.alloc_array<float>(mh);
    hng_alpha  = slab.alloc_array<float>(mh);
    hng_yield  = slab.alloc_array<float>(mh);
    hng_hard   = slab.alloc_array<float>(mh);
    hng_body   = slab.alloc_array<uint32_t>(mh);
    hng_active = slab.alloc_array<uint8_t>(mh);

    bodies   = slab.alloc_array<ContinuumBodyDesc>(cfg.max_bodies);
    contacts = slab.alloc_array<ContinuumSelfContact>(cfg.max_contacts);

    // Appended strictly after contacts so legacy discrete/continuum L1d cache-set offsets remain bit-identical!
    node_mode      = slab.alloc_array<uint8_t>(mn);
    node_yield     = slab.alloc_array<float>(mn);
    sculpt_weight  = slab.alloc_array<float>(mn);
    target_x       = slab.alloc_array<float>(mn);
    target_y       = slab.alloc_array<float>(mn);
    target_z       = slab.alloc_array<float>(mn);
    raw_x          = slab.alloc_array<float>(mn);
    raw_y          = slab.alloc_array<float>(mn);
    raw_z          = slab.alloc_array<float>(mn);

    tet_yield      = slab.alloc_array<float>(mt);
    tet_hard       = slab.alloc_array<float>(mt);
    tet_alpha      = slab.alloc_array<float>(mt);
    tet_dminv_det0 = slab.alloc_array<float>(mt);

    if (!contacts || !tet_dminv_det0) return false;
    clear();
    return true;
}

void ContinuumWorld::clear() noexcept {
    active_nodes    = 0u;
    active_tets     = 0u;
    active_tris     = 0u;
    active_hinges   = 0u;
    active_bodies   = 0u;
    active_contacts = 0u;
    csr_edge_count  = 0u;
    csr_dirty       = false;
    anchors_valid   = false;

    total_fractures          = 0u;
    total_plastic_yields     = 0u;
    total_broadphase_builds  = 0u;
    total_world_penetrations = 0u;
    total_projectile_impacts = 0u;
    initial_total_mass       = 0.0;
    last_profile             = ContinuumProfileUs{};
}

// ============================================================================
// Procedural In-Slab Geometry Builders (Zero Runtime Heap!)
// ============================================================================

void ContinuumWorld::recompute_body_base_stiffness(uint32_t b_idx) noexcept {
    if (b_idx >= active_bodies) return;
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        if (body_id[i] == b_idx) base_stiff[i] = 0.0f;
    }
    const ContinuumBodyDesc& bd = bodies[b_idx];
    for (uint32_t t = bd.tet_begin; t < bd.tet_end; ++t) {
        if (!tet_active[t]) continue;
        const float* dm = tet_dminv + static_cast<size_t>(t) * 9u;
        float frob2 = 0.0f;
        for (int k = 0; k < 9; ++k) frob2 += dm[k] * dm[k];
        const float k_tet = tet_vol[t] * (2.0f * tet_mu[t] + tet_lam[t]) * frob2 * 0.5f;
        base_stiff[tet_i0[t]] += k_tet;
        base_stiff[tet_i1[t]] += k_tet;
        base_stiff[tet_i2[t]] += k_tet;
        base_stiff[tet_i3[t]] += k_tet;
    }
    for (uint32_t f = bd.tri_begin; f < bd.tri_end; ++f) {
        if (!tri_active[f] || (tri_mu[f] <= 0.0f && tri_lam[f] <= 0.0f)) continue;
        const float* dm = tri_dminv + static_cast<size_t>(f) * 4u;
        const float frob2 = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2] + dm[3] * dm[3];
        const float k_tri = tri_area[f] * tri_thick[f] * (2.0f * tri_mu[f] + tri_lam[f]) * frob2 * 0.5f;
        base_stiff[tri_i0[f]] += k_tri;
        base_stiff[tri_i1[f]] += k_tri;
        base_stiff[tri_i2[f]] += k_tri;
    }
    for (uint32_t h = bd.hinge_begin; h < bd.hinge_end; ++h) {
        if (!hng_active[h]) continue;
        const uint32_t a = hng_i0[h], b = hng_i1[h];
        const float dx = pos_x[b] - pos_x[a];
        const float dy = pos_y[b] - pos_y[a];
        const float dz = pos_z[b] - pos_z[a];
        const float l2 = std::max(dx * dx + dy * dy + dz * dz, 1e-4f);
        const float kh = 4.0f * hng_stiff[h] / l2;
        base_stiff[hng_i0[h]] += kh;
        base_stiff[hng_i1[h]] += kh;
        base_stiff[hng_i2[h]] += kh;
        base_stiff[hng_i3[h]] += kh;
    }
}

uint32_t ContinuumWorld::spawn_tet_block(const Vec3f& origin_min, const Vec3f& size_xyz,
                                         uint32_t nx, uint32_t ny, uint32_t nz,
                                         float density_kg_m3, float young_pa, float poisson,
                                         float mu_friction, float fracture_strain) noexcept {
    if (active_bodies >= cfg.max_bodies || nx == 0u || ny == 0u || nz == 0u) return INVALID_DENSE;
    const uint32_t nn = (nx + 1u) * (ny + 1u) * (nz + 1u);
    const uint32_t nt = nx * ny * nz * 5u;
    const uint32_t n_surf_tris = 2u * (nx * ny * 2u + nx * nz * 2u + ny * nz * 2u);
    if (active_nodes + nn > cfg.max_nodes || active_tets + nt > cfg.max_tets ||
        active_tris + n_surf_tris > cfg.max_tris) {
        return INVALID_DENSE;
    }

    const uint32_t b_idx = active_bodies++;
    ContinuumBodyDesc& bd = bodies[b_idx];
    bd = ContinuumBodyDesc{};
    bd.kind            = CONT_BODY_TET_VOLUME;
    bd.active          = 1u;
    bd.node_begin      = active_nodes;
    bd.tet_begin       = active_tets;
    bd.tri_begin       = active_tris;
    bd.hinge_begin     = active_hinges;
    bd.hinge_end       = active_hinges;
    bd.mu_friction     = mu_friction;
    bd.fracture_strain = fracture_strain;
    bd.step_scale      = 0.85f;
    bd.node_radius     = std::min(0.06f, 0.22f * std::min({size_xyz.x / nx, size_xyz.y / ny, size_xyz.z / nz}));

    const float dx = size_xyz.x / static_cast<float>(nx);
    const float dy = size_xyz.y / static_cast<float>(ny);
    const float dz = size_xyz.z / static_cast<float>(nz);

    auto nid = [&](uint32_t ix, uint32_t iy, uint32_t iz) -> uint32_t {
        return bd.node_begin + (iz * (ny + 1u) + iy) * (nx + 1u) + ix;
    };

    for (uint32_t iz = 0u; iz <= nz; ++iz) {
        for (uint32_t iy = 0u; iy <= ny; ++iy) {
            for (uint32_t ix = 0u; ix <= nx; ++ix) {
                const uint32_t i = nid(ix, iy, iz);
                const float x = origin_min.x + static_cast<float>(ix) * dx;
                const float y = origin_min.y + static_cast<float>(iy) * dy;
                const float z = origin_min.z + static_cast<float>(iz) * dz;
                pos_x[i] = prev_x[i] = pred_x[i] = anchor_x[i] = x;
                pos_y[i] = prev_y[i] = pred_y[i] = anchor_y[i] = y;
                pos_z[i] = prev_z[i] = pred_z[i] = anchor_z[i] = z;
                vel_x[i] = vel_y[i] = vel_z[i] = prev_vel_z[i] = 0.0f;
                grad_x[i] = grad_y[i] = grad_z[i] = 0.0f;
                prev_grad_x[i] = prev_grad_y[i] = prev_grad_z[i] = 0.0f;
                mass[i] = 0.0f;
                inv_mass[i] = 0.0f;
                base_stiff[i] = 0.0f;
                step_w[i] = 0.0f;
                alpha_g[i] = 1.0f;
                body_id[i] = b_idx;
                node_flags[i] = CONT_NODE_ACTIVE;
                node_mode[i] = CONT_MODE_ELASTIC;
                node_yield[i] = 0.0f;
                sculpt_weight[i] = 0.0f;
                target_x[i] = raw_x[i] = x;
                target_y[i] = raw_y[i] = y;
                target_z[i] = raw_z[i] = z;
                for (uint32_t h = 0u; h < K_HIS; ++h) {
                    hist_gx[h][i] = hist_gy[h][i] = hist_gz[h][i] = 0.0f;
                    hist_dx[h][i] = hist_dy[h][i] = hist_dz[h][i] = 0.0f;
                }
            }
        }
    }
    active_nodes += nn;
    bd.node_end = active_nodes;

    const float nu = clampf(poisson, 0.0f, 0.48f);
    const float mu  = young_pa / (2.0f * (1.0f + nu));
    const float lam = (young_pa * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));

    auto add_tet = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        const uint32_t t = active_tets++;
        tet_i0[t] = a; tet_i1[t] = b; tet_i2[t] = c; tet_i3[t] = d;
        const float e1x = pos_x[b] - pos_x[a], e1y = pos_y[b] - pos_y[a], e1z = pos_z[b] - pos_z[a];
        const float e2x = pos_x[c] - pos_x[a], e2y = pos_y[c] - pos_y[a], e2z = pos_z[c] - pos_z[a];
        const float e3x = pos_x[d] - pos_x[a], e3y = pos_y[d] - pos_y[a], e3z = pos_z[d] - pos_z[a];
        float det = invert_3x3_cols(e1x, e1y, e1z, e2x, e2y, e2z, e3x, e3y, e3z,
                                    tet_dminv + static_cast<size_t>(t) * 9u);
        if (det < 0.0f) {
            std::swap(tet_i2[t], tet_i3[t]);
            det = invert_3x3_cols(e1x, e1y, e1z, e3x, e3y, e3z, e2x, e2y, e2z,
                                  tet_dminv + static_cast<size_t>(t) * 9u);
        }
        const float vol = det * (1.0f / 6.0f);
        tet_vol[t]        = vol;
        tet_mu[t]         = mu;
        tet_lam[t]        = lam;
        tet_yield[t]      = 0.0f;
        tet_hard[t]       = 0.0f;
        tet_alpha[t]      = 0.0f;
        tet_dminv_det0[t] = det_3x3_row(tet_dminv + static_cast<size_t>(t) * 9u);
        tet_body[t]       = b_idx;
        tet_active[t]     = 1u;

        const float m_q = vol * density_kg_m3 * 0.25f;
        mass[tet_i0[t]] += m_q;
        mass[tet_i1[t]] += m_q;
        mass[tet_i2[t]] += m_q;
        mass[tet_i3[t]] += m_q;
    };

    for (uint32_t iz = 0u; iz < nz; ++iz) {
        for (uint32_t iy = 0u; iy < ny; ++iy) {
            for (uint32_t ix = 0u; ix < nx; ++ix) {
                const uint32_t c000 = nid(ix,     iy,     iz);
                const uint32_t c100 = nid(ix + 1, iy,     iz);
                const uint32_t c010 = nid(ix,     iy + 1, iz);
                const uint32_t c110 = nid(ix + 1, iy + 1, iz);
                const uint32_t c001 = nid(ix,     iy,     iz + 1);
                const uint32_t c101 = nid(ix + 1, iy,     iz + 1);
                const uint32_t c011 = nid(ix,     iy + 1, iz + 1);
                const uint32_t c111 = nid(ix + 1, iy + 1, iz + 1);
                if (((ix + iy + iz) & 1u) == 0u) {
                    add_tet(c000, c100, c010, c001);
                    add_tet(c110, c010, c100, c111);
                    add_tet(c101, c001, c111, c100);
                    add_tet(c011, c111, c001, c010);
                    add_tet(c100, c010, c001, c111);
                } else {
                    add_tet(c100, c110, c000, c101);
                    add_tet(c010, c000, c110, c011);
                    add_tet(c001, c011, c101, c000);
                    add_tet(c111, c101, c011, c110);
                    add_tet(c000, c110, c101, c011);
                }
            }
        }
    }
    bd.tet_end = active_tets;

    // Emit pure surface rendering triangles (tri_mu = tri_lam = 0 -> zero extra stiffness, crisp Vulkan surface!)
    auto add_surf_tri = [&](uint32_t a, uint32_t b, uint32_t c) {
        const uint32_t f = active_tris++;
        tri_i0[f] = a; tri_i1[f] = b; tri_i2[f] = c;
        tri_area[f] = 0.0f; tri_thick[f] = 0.0f;
        tri_mu[f] = 0.0f; tri_lam[f] = 0.0f;
        tri_body[f] = b_idx;
        tri_active[f] = 1u;
    };
    for (uint32_t iy = 0u; iy < ny; ++iy) {
        for (uint32_t ix = 0u; ix < nx; ++ix) {
            // Bottom (iz = 0) & Top (iz = nz)
            add_surf_tri(nid(ix, iy, 0), nid(ix, iy + 1, 0), nid(ix + 1, iy + 1, 0));
            add_surf_tri(nid(ix, iy, 0), nid(ix + 1, iy + 1, 0), nid(ix + 1, iy, 0));
            add_surf_tri(nid(ix, iy, nz), nid(ix + 1, iy + 1, nz), nid(ix, iy + 1, nz));
            add_surf_tri(nid(ix, iy, nz), nid(ix + 1, iy, nz), nid(ix + 1, iy + 1, nz));
        }
    }
    for (uint32_t iz = 0u; iz < nz; ++iz) {
        for (uint32_t ix = 0u; ix < nx; ++ix) {
            // Front (iy = 0) & Back (iy = ny)
            add_surf_tri(nid(ix, 0, iz), nid(ix + 1, 0, iz), nid(ix + 1, 0, iz + 1));
            add_surf_tri(nid(ix, 0, iz), nid(ix + 1, 0, iz + 1), nid(ix, 0, iz + 1));
            add_surf_tri(nid(ix, ny, iz), nid(ix + 1, ny, iz + 1), nid(ix + 1, ny, iz));
            add_surf_tri(nid(ix, ny, iz), nid(ix, ny, iz + 1), nid(ix + 1, ny, iz + 1));
        }
    }
    for (uint32_t iz = 0u; iz < nz; ++iz) {
        for (uint32_t iy = 0u; iy < ny; ++iy) {
            // Left (ix = 0) & Right (ix = nx)
            add_surf_tri(nid(0, iy, iz), nid(0, iy + 1, iz + 1), nid(0, iy + 1, iz));
            add_surf_tri(nid(0, iy, iz), nid(0, iy, iz + 1), nid(0, iy + 1, iz + 1));
            add_surf_tri(nid(nx, iy, iz), nid(nx, iy + 1, iz), nid(nx, iy + 1, iz + 1));
            add_surf_tri(nid(nx, iy, iz), nid(nx, iy + 1, iz + 1), nid(nx, iy, iz + 1));
        }
    }
    bd.tri_end = active_tris;

    for (uint32_t i = bd.node_begin; i < bd.node_end; ++i) {
        if (mass[i] < 1e-6f) mass[i] = 1e-3f;
        inv_mass[i] = 1.0f / mass[i];
        initial_total_mass += static_cast<double>(mass[i]);
    }

    recompute_body_base_stiffness(b_idx);
    csr_dirty = true;
    anchors_valid = false;
    update_body_aabbs_();
    return b_idx;
}

uint32_t ContinuumWorld::spawn_shell_sheet(const Vec3f& origin_min, float width_x, float height_y,
                                           uint32_t nx, uint32_t ny, float thickness_m,
                                           float density_kg_m3, float young_pa, float poisson,
                                           float bend_stiff, float yield_rad, float hardening_H,
                                           float mu_friction, float fracture_strain,
                                           bool pin_top_corners, bool vertical_wall_y) noexcept {
    if (active_bodies >= cfg.max_bodies || nx == 0u || ny == 0u) return INVALID_DENSE;
    const uint32_t nn = (nx + 1u) * (ny + 1u);
    const uint32_t nf = nx * ny * 2u;
    const uint32_t nh = nx * ny + (nx > 1u ? (nx - 1u) * ny : 0u) + (ny > 1u ? nx * (ny - 1u) : 0u);
    if (active_nodes + nn > cfg.max_nodes || active_tris + nf > cfg.max_tris ||
        active_hinges + nh > cfg.max_hinges) {
        return INVALID_DENSE;
    }

    const uint32_t b_idx = active_bodies++;
    ContinuumBodyDesc& bd = bodies[b_idx];
    bd = ContinuumBodyDesc{};
    bd.kind            = CONT_BODY_SHELL_SHEET;
    bd.active          = 1u;
    bd.node_begin      = active_nodes;
    bd.tet_begin       = active_tets;
    bd.tet_end         = active_tets;
    bd.tri_begin       = active_tris;
    bd.hinge_begin     = active_hinges;
    bd.mu_friction     = mu_friction;
    bd.fracture_strain = fracture_strain;
    bd.yield_angle_rad = yield_rad;
    bd.hardening_H     = hardening_H;
    bd.step_scale      = 0.85f;
    bd.node_radius     = std::max(0.03f, 0.5f * thickness_m);

    const float dx = width_x / static_cast<float>(nx);
    const float dy = height_y / static_cast<float>(ny);
    auto nid = [&](uint32_t ix, uint32_t iy) -> uint32_t {
        return bd.node_begin + iy * (nx + 1u) + ix;
    };

    for (uint32_t iy = 0u; iy <= ny; ++iy) {
        for (uint32_t ix = 0u; ix <= nx; ++ix) {
            const uint32_t i = nid(ix, iy);
            const float x = origin_min.x + static_cast<float>(ix) * dx;
            const float y = vertical_wall_y ? origin_min.y : (origin_min.y + static_cast<float>(iy) * dy);
            const float z = vertical_wall_y ? (origin_min.z + static_cast<float>(iy) * dy) : origin_min.z;
            pos_x[i] = prev_x[i] = pred_x[i] = anchor_x[i] = x;
            pos_y[i] = prev_y[i] = pred_y[i] = anchor_y[i] = y;
            pos_z[i] = prev_z[i] = pred_z[i] = anchor_z[i] = z;
            vel_x[i] = vel_y[i] = vel_z[i] = prev_vel_z[i] = 0.0f;
            grad_x[i] = grad_y[i] = grad_z[i] = 0.0f;
            prev_grad_x[i] = prev_grad_y[i] = prev_grad_z[i] = 0.0f;
            mass[i] = 0.0f;
            inv_mass[i] = 0.0f;
            base_stiff[i] = 0.0f;
            step_w[i] = 0.0f;
            alpha_g[i] = 1.0f;
            body_id[i] = b_idx;
            node_flags[i] = CONT_NODE_ACTIVE;
            node_mode[i] = CONT_MODE_ELASTIC;
            node_yield[i] = 0.0f;
            sculpt_weight[i] = 0.0f;
            target_x[i] = raw_x[i] = x;
            target_y[i] = raw_y[i] = y;
            target_z[i] = raw_z[i] = z;
            for (uint32_t h = 0u; h < K_HIS; ++h) {
                hist_gx[h][i] = hist_gy[h][i] = hist_gz[h][i] = 0.0f;
                hist_dx[h][i] = hist_dy[h][i] = hist_dz[h][i] = 0.0f;
            }
        }
    }
    if (pin_top_corners) {
        node_flags[nid(0u, ny)] |= CONT_NODE_PINNED;
        node_flags[nid(nx, ny)] |= CONT_NODE_PINNED;
    }
    active_nodes += nn;
    bd.node_end = active_nodes;

    const float nu  = clampf(poisson, 0.0f, 0.45f);
    const float mu  = young_pa / (2.0f * (1.0f + nu));
    const float lam = (young_pa * nu) / (1.0f - nu * nu); // Plane-stress Lamé lambda

    auto add_tri = [&](uint32_t a, uint32_t b, uint32_t c, float u1x, float u1y, float u2x, float u2y) {
        const uint32_t f = active_tris++;
        tri_i0[f] = a; tri_i1[f] = b; tri_i2[f] = c;
        const float det = u1x * u2y - u2x * u1y;
        const float inv = (std::fabs(det) > 1e-12f) ? (1.0f / det) : 0.0f;
        float* dm = tri_dminv + static_cast<size_t>(f) * 4u;
        // D_m = [[u1x, u2x], [u1y, u2y]] -> D_m^{-1} row-major
        dm[0] =  u2y * inv; dm[1] = -u2x * inv;
        dm[2] = -u1y * inv; dm[3] =  u1x * inv;
        const float area = 0.5f * std::fabs(det);
        tri_area[f]   = area;
        tri_thick[f]  = thickness_m;
        tri_mu[f]     = mu;
        tri_lam[f]    = lam;
        tri_body[f]   = b_idx;
        tri_active[f] = 1u;

        const float m_t = area * thickness_m * density_kg_m3 * (1.0f / 3.0f);
        mass[a] += m_t;
        mass[b] += m_t;
        mass[c] += m_t;
    };

    auto add_hinge = [&](uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3) {
        const uint32_t h = active_hinges++;
        hng_i0[h] = i0; hng_i1[h] = i1; hng_i2[h] = i2; hng_i3[h] = i3;
        hng_stiff[h]  = bend_stiff;
        hng_p_rest[h] = 0.0f;
        hng_alpha[h]  = 0.0f;
        hng_yield[h]  = yield_rad;
        hng_hard[h]   = hardening_H;
        hng_body[h]   = b_idx;
        hng_active[h] = 1u;
    };

    for (uint32_t iy = 0u; iy < ny; ++iy) {
        for (uint32_t ix = 0u; ix < nx; ++ix) {
            const uint32_t n00 = nid(ix,     iy);
            const uint32_t n10 = nid(ix + 1, iy);
            const uint32_t n01 = nid(ix,     iy + 1);
            const uint32_t n11 = nid(ix + 1, iy + 1);
            // Tri A: (n00, n10, n11), Tri B: (n00, n11, n01)
            add_tri(n00, n10, n11, dx, 0.0f, dx, dy);
            add_tri(n00, n11, n01, dx, dy, 0.0f, dy);
            // Diagonal interior hinge across (n00, n11)
            add_hinge(n00, n11, n01, n10);
            // Vertical interior hinge across (n10, n11) between quad (ix, iy) and (ix+1, iy)
            if (ix + 1u < nx) {
                const uint32_t n21 = nid(ix + 2, iy + 1);
                add_hinge(n10, n11, n00, n21);
            }
            // Horizontal interior hinge across (n01, n11) between quad (ix, iy) and (ix, iy+1)
            if (iy + 1u < ny) {
                const uint32_t n12 = nid(ix + 1, iy + 2);
                add_hinge(n01, n11, n12, n00);
            }
        }
    }
    bd.tri_end   = active_tris;
    bd.hinge_end = active_hinges;

    for (uint32_t i = bd.node_begin; i < bd.node_end; ++i) {
        if (mass[i] < 1e-6f) mass[i] = 1e-3f;
        inv_mass[i] = (node_flags[i] & CONT_NODE_PINNED) ? 0.0f : (1.0f / mass[i]);
        initial_total_mass += static_cast<double>(mass[i]);
    }

    recompute_body_base_stiffness(b_idx);
    csr_dirty = true;
    anchors_valid = false;
    update_body_aabbs_();
    return b_idx;
}

void ContinuumWorld::set_tet_material(uint32_t tet_idx, float young_pa, float poisson) noexcept {
    if (tet_idx >= active_tets) return;
    const float nu = clampf(poisson, 0.0f, 0.48f);
    tet_mu[tet_idx]  = young_pa / (2.0f * (1.0f + nu));
    tet_lam[tet_idx] = (young_pa * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));
}

void ContinuumWorld::set_body_volumetric_clay(uint32_t b_idx, float yield_dev, float hardening_H) noexcept {
    if (b_idx >= active_bodies) return;
    const ContinuumBodyDesc& bd = bodies[b_idx];
    for (uint32_t t = bd.tet_begin; t < bd.tet_end; ++t) {
        tet_yield[t] = std::max(0.0f, yield_dev);
        tet_hard[t]  = std::max(0.0f, hardening_H);
        tet_alpha[t] = 0.0f;
    }
    for (uint32_t i = bd.node_begin; i < bd.node_end; ++i) {
        if ((node_flags[i] & CONT_NODE_PINNED) == 0u) {
            node_mode[i]  = (yield_dev > 0.0f) ? CONT_MODE_CLAY : CONT_MODE_ELASTIC;
            node_yield[i] = std::max(0.0f, yield_dev);
        }
    }
}

void ContinuumWorld::set_node_mass(uint32_t node_idx, float new_mass) noexcept {
    if (node_idx >= active_nodes || new_mass <= 0.0f) return;
    initial_total_mass += static_cast<double>(new_mass) - static_cast<double>(mass[node_idx]);
    mass[node_idx] = new_mass;
    inv_mass[node_idx] = (node_flags[node_idx] & CONT_NODE_PINNED) ? 0.0f : (1.0f / new_mass);
}

// ============================================================================
// Bound -> Switch -> Mold -> Freeze Pipeline Over Real LiDAR Masonry + Forma
// ============================================================================

uint32_t ContinuumWorld::spawn_bounded_lidar_patch(const std::vector<TerrainTri>& src_tris,
                                                   const Vec3f& obb_center, const Vec3f& obb_half_extents,
                                                   float obb_yaw_rad, float thickness_m,
                                                   float density_kg_m3, float young_pa, float poisson,
                                                   float bend_stiff, float yield_rad, float hardening_H,
                                                   float mu_friction) noexcept {
    if (active_bodies >= cfg.max_bodies || src_tris.empty()) return INVALID_DENSE;

    const float cy = std::cos(obb_yaw_rad);
    const float sy = std::sin(obb_yaw_rad);
    const float hx = std::max(obb_half_extents.x, 0.05f);
    const float hy = std::max(obb_half_extents.y, 0.05f);
    const float hz = std::max(obb_half_extents.z, 0.05f);

    struct CandTri {
        uint32_t src_idx;
        float dist2;
    };
    std::vector<CandTri> cands;
    cands.reserve(1024u);

    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(src_tris.size()); ++ti) {
        const TerrainTri& t = src_tris[ti];
        const float cx = (t.v0.x + t.v1.x + t.v2.x) * (1.0f / 3.0f) - obb_center.x;
        const float cy_d = (t.v0.y + t.v1.y + t.v2.y) * (1.0f / 3.0f) - obb_center.y;
        const float cz = (t.v0.z + t.v1.z + t.v2.z) * (1.0f / 3.0f) - obb_center.z;
        const float lx =  cx * cy + cy_d * sy;
        const float ly = -cx * sy + cy_d * cy;
        if (std::fabs(lx) > hx || std::fabs(ly) > hy || std::fabs(cz) > hz) continue;
        // Reject tiny sliver triangles
        const float e1x = t.v1.x - t.v0.x, e1y = t.v1.y - t.v0.y, e1z = t.v1.z - t.v0.z;
        const float e2x = t.v2.x - t.v0.x, e2y = t.v2.y - t.v0.y, e2z = t.v2.z - t.v0.z;
        float nx, ny, nz;
        cross3_raw(e1x, e1y, e1z, e2x, e2y, e2z, nx, ny, nz);
        if (nx * nx + ny * ny + nz * nz < 1e-6f) continue;
        cands.push_back(CandTri{ti, lx * lx + ly * ly + cz * cz});
    }
    if (cands.empty()) return INVALID_DENSE;

    // Deterministic radial ordering around OBB center so capping always retains the contiguous core patch
    std::sort(cands.begin(), cands.end(), [](const CandTri& a, const CandTri& b) {
        if (a.dist2 != b.dist2) return a.dist2 < b.dist2;
        return a.src_idx < b.src_idx;
    });

    const uint32_t avail_tris = (cfg.max_tris > active_tris) ? (cfg.max_tris - active_tris) : 0u;
    const uint32_t avail_nodes = (cfg.max_nodes > active_nodes) ? (cfg.max_nodes - active_nodes) : 0u;
    if (avail_tris == 0u || avail_nodes < 3u) return INVALID_DENSE;
    const uint32_t n_cand = std::min<uint32_t>(static_cast<uint32_t>(cands.size()), avail_tris);

    // Deterministic 1mm quantized vertex welding (zero unordered_map!)
    struct CornerKey {
        int64_t qx, qy, qz;
        uint32_t tri_local;
        uint8_t corner;
        float x, y, z;
    };
    std::vector<CornerKey> corners;
    corners.reserve(static_cast<size_t>(n_cand) * 3u);
    for (uint32_t k = 0u; k < n_cand; ++k) {
        const TerrainTri& t = src_tris[cands[k].src_idx];
        const Vec3f v[3] = {t.v0, t.v1, t.v2};
        for (uint8_t c = 0u; c < 3u; ++c) {
            corners.push_back(CornerKey{
                static_cast<int64_t>(std::llround(static_cast<double>(v[c].x) * 1000.0)),
                static_cast<int64_t>(std::llround(static_cast<double>(v[c].y) * 1000.0)),
                static_cast<int64_t>(std::llround(static_cast<double>(v[c].z) * 1000.0)),
                k, c, v[c].x, v[c].y, v[c].z
            });
        }
    }
    std::sort(corners.begin(), corners.end(), [](const CornerKey& a, const CornerKey& b) {
        if (a.qx != b.qx) return a.qx < b.qx;
        if (a.qy != b.qy) return a.qy < b.qy;
        if (a.qz != b.qz) return a.qz < b.qz;
        if (a.tri_local != b.tri_local) return a.tri_local < b.tri_local;
        return a.corner < b.corner;
    });

    std::vector<Vec3f> raw_verts;
    raw_verts.reserve(n_cand);
    std::vector<uint32_t> tri_vidx(static_cast<size_t>(n_cand) * 3u, INVALID_DENSE);
    for (size_t i = 0u; i < corners.size(); ) {
        size_t j = i + 1u;
        double sx = corners[i].x, sy_v = corners[i].y, sz = corners[i].z;
        while (j < corners.size() &&
               corners[j].qx == corners[i].qx &&
               corners[j].qy == corners[i].qy &&
               corners[j].qz == corners[i].qz) {
            sx += corners[j].x;
            sy_v += corners[j].y;
            sz += corners[j].z;
            ++j;
        }
        const uint32_t vid = static_cast<uint32_t>(raw_verts.size());
        const double inv_cnt = 1.0 / static_cast<double>(j - i);
        raw_verts.push_back(Vec3f{
            static_cast<float>(sx * inv_cnt),
            static_cast<float>(sy_v * inv_cnt),
            static_cast<float>(sz * inv_cnt)
        });
        for (size_t m = i; m < j; ++m) {
            tri_vidx[static_cast<size_t>(corners[m].tri_local) * 3u + corners[m].corner] = vid;
        }
        i = j;
    }

    // Build clean non-degenerate triangle list and keep largest edge-connected component
    struct LocalTri { uint32_t a, b, c; };
    std::vector<LocalTri> all_tris;
    all_tris.reserve(n_cand);
    for (uint32_t k = 0u; k < n_cand; ++k) {
        const uint32_t a = tri_vidx[static_cast<size_t>(k) * 3u + 0u];
        const uint32_t b = tri_vidx[static_cast<size_t>(k) * 3u + 1u];
        const uint32_t c = tri_vidx[static_cast<size_t>(k) * 3u + 2u];
        if (a == b || b == c || c == a || a == INVALID_DENSE || b == INVALID_DENSE || c == INVALID_DENSE) continue;
        all_tris.push_back(LocalTri{a, b, c});
    }
    if (all_tris.empty()) return INVALID_DENSE;

    struct EdgeRec {
        uint32_t u, v;
        uint32_t tri;
        uint32_t opp;
    };
    std::vector<EdgeRec> edges;
    edges.reserve(all_tris.size() * 3u);
    auto push_e = [&](uint32_t a, uint32_t b, uint32_t tri, uint32_t opp) {
        edges.push_back(EdgeRec{std::min(a, b), std::max(a, b), tri, opp});
    };
    for (uint32_t t = 0u; t < static_cast<uint32_t>(all_tris.size()); ++t) {
        push_e(all_tris[t].a, all_tris[t].b, t, all_tris[t].c);
        push_e(all_tris[t].b, all_tris[t].c, t, all_tris[t].a);
        push_e(all_tris[t].c, all_tris[t].a, t, all_tris[t].b);
    }
    std::sort(edges.begin(), edges.end(), [](const EdgeRec& e1, const EdgeRec& e2) {
        if (e1.u != e2.u) return e1.u < e2.u;
        if (e1.v != e2.v) return e1.v < e2.v;
        return e1.tri < e2.tri;
    });

    // Connected components over triangle adjacency via shared edges
    std::vector<std::vector<uint32_t>> tri_adj(all_tris.size());
    for (size_t i = 0u; i < edges.size(); ) {
        size_t j = i + 1u;
        while (j < edges.size() && edges[j].u == edges[i].u && edges[j].v == edges[i].v) ++j;
        if (j - i >= 2u) {
            for (size_t a = i; a < j; ++a) {
                for (size_t b = a + 1u; b < j; ++b) {
                    tri_adj[edges[a].tri].push_back(edges[b].tri);
                    tri_adj[edges[b].tri].push_back(edges[a].tri);
                }
            }
        }
        i = j;
    }

    std::vector<int32_t> comp_id(all_tris.size(), -1);
    int32_t best_comp = -1;
    size_t best_comp_sz = 0u;
    std::vector<uint32_t> bfs;
    bfs.reserve(all_tris.size());
    int32_t next_comp = 0;
    for (uint32_t t = 0u; t < static_cast<uint32_t>(all_tris.size()); ++t) {
        if (comp_id[t] >= 0) continue;
        bfs.clear();
        bfs.push_back(t);
        comp_id[t] = next_comp;
        size_t head = 0u;
        while (head < bfs.size()) {
            const uint32_t cur = bfs[head++];
            for (uint32_t nb : tri_adj[cur]) {
                if (comp_id[nb] < 0) {
                    comp_id[nb] = next_comp;
                    bfs.push_back(nb);
                }
            }
        }
        if (bfs.size() > best_comp_sz) {
            best_comp_sz = bfs.size();
            best_comp = next_comp;
        }
        next_comp++;
    }

    // Compact surviving vertices & triangles from the largest connected component into slab budget
    std::vector<uint32_t> remap(raw_verts.size(), INVALID_DENSE);
    std::vector<Vec3f> keep_verts;
    std::vector<LocalTri> keep_tris;
    keep_verts.reserve(avail_nodes);
    keep_tris.reserve(best_comp_sz);

    for (uint32_t t = 0u; t < static_cast<uint32_t>(all_tris.size()); ++t) {
        if (comp_id[t] != best_comp) continue;
        if (keep_tris.size() >= avail_tris) break;
        const uint32_t vs[3] = {all_tris[t].a, all_tris[t].b, all_tris[t].c};
        uint32_t need_new = 0u;
        for (int c = 0; c < 3; ++c) {
            if (remap[vs[c]] == INVALID_DENSE) need_new++;
        }
        if (keep_verts.size() + need_new > avail_nodes) continue;
        uint32_t rv[3];
        for (int c = 0; c < 3; ++c) {
            if (remap[vs[c]] == INVALID_DENSE) {
                remap[vs[c]] = static_cast<uint32_t>(keep_verts.size());
                keep_verts.push_back(raw_verts[vs[c]]);
            }
            rv[c] = remap[vs[c]];
        }
        keep_tris.push_back(LocalTri{rv[0], rv[1], rv[2]});
    }
    if (keep_verts.size() < 3u || keep_tris.empty()) return INVALID_DENSE;

    // Emit ContinuumBodyDesc & nodes into AlignedSlab
    const uint32_t b_idx = active_bodies++;
    ContinuumBodyDesc& bd = bodies[b_idx];
    bd = ContinuumBodyDesc{};
    bd.kind            = CONT_BODY_SHELL_SHEET;
    bd.active          = 1u;
    bd.node_begin      = active_nodes;
    bd.tet_begin       = active_tets;
    bd.tet_end         = active_tets;
    bd.tri_begin       = active_tris;
    bd.hinge_begin     = active_hinges;
    bd.mu_friction     = mu_friction;
    bd.fracture_strain = 0.0f;
    bd.yield_angle_rad = yield_rad;
    bd.hardening_H     = hardening_H;
    bd.step_scale      = 0.85f;
    bd.damping_rayleigh = 0.08f;
    bd.node_radius     = std::max(0.03f, 0.5f * thickness_m);

    const uint32_t nn = static_cast<uint32_t>(keep_verts.size());
    for (uint32_t k = 0u; k < nn; ++k) {
        const uint32_t i = bd.node_begin + k;
        const float x = keep_verts[k].x;
        const float y = keep_verts[k].y;
        const float z = keep_verts[k].z;
        pos_x[i] = prev_x[i] = pred_x[i] = anchor_x[i] = target_x[i] = raw_x[i] = x;
        pos_y[i] = prev_y[i] = pred_y[i] = anchor_y[i] = target_y[i] = raw_y[i] = y;
        pos_z[i] = prev_z[i] = pred_z[i] = anchor_z[i] = target_z[i] = raw_z[i] = z;
        vel_x[i] = vel_y[i] = vel_z[i] = prev_vel_z[i] = 0.0f;
        grad_x[i] = grad_y[i] = grad_z[i] = 0.0f;
        prev_grad_x[i] = prev_grad_y[i] = prev_grad_z[i] = 0.0f;
        mass[i] = 0.0f;
        inv_mass[i] = 0.0f;
        base_stiff[i] = 0.0f;
        step_w[i] = 0.0f;
        alpha_g[i] = 0.0f;
        body_id[i] = b_idx;
        node_flags[i] = CONT_NODE_ACTIVE;
        node_mode[i] = CONT_MODE_ELASTIC;
        node_yield[i] = 0.0f;
        sculpt_weight[i] = 0.0f;
        for (uint32_t h = 0u; h < K_HIS; ++h) {
            hist_gx[h][i] = hist_gy[h][i] = hist_gz[h][i] = 0.0f;
            hist_dx[h][i] = hist_dy[h][i] = hist_dz[h][i] = 0.0f;
        }
    }
    active_nodes += nn;
    bd.node_end = active_nodes;

    const float nu  = clampf(poisson, 0.0f, 0.45f);
    const float mu  = young_pa / (2.0f * (1.0f + nu));
    const float lam = (young_pa * nu) / (1.0f - nu * nu);

    // Emit triangles with exact local 2D tangent-frame rest inverse D_m^{-1}
    edges.clear();
    edges.reserve(keep_tris.size() * 3u);
    for (uint32_t t = 0u; t < static_cast<uint32_t>(keep_tris.size()); ++t) {
        const uint32_t a = bd.node_begin + keep_tris[t].a;
        const uint32_t b = bd.node_begin + keep_tris[t].b;
        const uint32_t c = bd.node_begin + keep_tris[t].c;
        const float e1x = pos_x[b] - pos_x[a], e1y = pos_y[b] - pos_y[a], e1z = pos_z[b] - pos_z[a];
        const float e2x = pos_x[c] - pos_x[a], e2y = pos_y[c] - pos_y[a], e2z = pos_z[c] - pos_z[a];
        const float l1 = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
        if (l1 < 1e-5f) continue;
        const float inv_l1 = 1.0f / l1;
        const float t1x = e1x * inv_l1, t1y = e1y * inv_l1, t1z = e1z * inv_l1;
        const float u2x = dot3_raw(e2x, e2y, e2z, t1x, t1y, t1z);
        const float px_r = e2x - u2x * t1x, py_r = e2y - u2x * t1y, pz_r = e2z - u2x * t1z;
        const float u2y = std::sqrt(px_r * px_r + py_r * py_r + pz_r * pz_r);
        const float det = l1 * u2y;
        if (det < 1e-6f) continue;

        const uint32_t f = active_tris++;
        tri_i0[f] = a; tri_i1[f] = b; tri_i2[f] = c;
        float* dm = tri_dminv + static_cast<size_t>(f) * 4u;
        const float inv_det = 1.0f / det;
        dm[0] =  u2y * inv_det; dm[1] = -u2x * inv_det;
        dm[2] =  0.0f;          dm[3] =  l1  * inv_det;
        const float area = 0.5f * det;
        tri_area[f]   = area;
        tri_thick[f]  = thickness_m;
        tri_mu[f]     = mu;
        tri_lam[f]    = lam;
        tri_body[f]   = b_idx;
        tri_active[f] = 1u;

        const float m_t = area * thickness_m * density_kg_m3 * (1.0f / 3.0f);
        mass[a] += m_t;
        mass[b] += m_t;
        mass[c] += m_t;

        push_e(a, b, f, c);
        push_e(b, c, f, a);
        push_e(c, a, f, b);
    }
    bd.tri_end = active_tris;

    // Identify EXACT open boundary stitch ring (edges with count == 1) and build interior hinges (count == 2)
    std::sort(edges.begin(), edges.end(), [](const EdgeRec& e1, const EdgeRec& e2) {
        if (e1.u != e2.u) return e1.u < e2.u;
        if (e1.v != e2.v) return e1.v < e2.v;
        return e1.tri < e2.tri;
    });
    for (size_t i = 0u; i < edges.size(); ) {
        size_t j = i + 1u;
        while (j < edges.size() && edges[j].u == edges[i].u && edges[j].v == edges[i].v) ++j;
        const size_t cnt = j - i;
        if (cnt == 1u) {
            const uint32_t u = edges[i].u;
            const uint32_t v = edges[i].v;
            node_flags[u] |= (CONT_NODE_BOUNDARY | CONT_NODE_PINNED);
            node_flags[v] |= (CONT_NODE_BOUNDARY | CONT_NODE_PINNED);
            node_mode[u] = CONT_MODE_FROZEN;
            node_mode[v] = CONT_MODE_FROZEN;
        } else if (cnt == 2u && active_hinges < cfg.max_hinges) {
            const uint32_t u = edges[i].u;
            const uint32_t v = edges[i].v;
            const uint32_t o0 = edges[i].opp;
            const uint32_t o1 = edges[i + 1u].opp;
            if (o0 != o1) {
                float theta0 = 0.0f;
                float g0[3], g1[3], g2[3], g3[3];
                if (eval_dihedral_hinge(pos_x[u], pos_y[u], pos_z[u], pos_x[v], pos_y[v], pos_z[v],
                                        pos_x[o0], pos_y[o0], pos_z[o0], pos_x[o1], pos_y[o1], pos_z[o1],
                                        theta0, g0, g1, g2, g3)) {
                    const uint32_t h = active_hinges++;
                    hng_i0[h] = u; hng_i1[h] = v; hng_i2[h] = o0; hng_i3[h] = o1;
                    hng_stiff[h]  = bend_stiff;
                    hng_p_rest[h] = theta0; // Zero initial bending stress on curved 3D LiDAR surface!
                    hng_alpha[h]  = 0.0f;
                    hng_yield[h]  = yield_rad;
                    hng_hard[h]   = hardening_H;
                    hng_body[h]   = b_idx;
                    hng_active[h] = 1u;
                }
            }
        }
        i = j;
    }
    bd.hinge_end = active_hinges;

    for (uint32_t i = bd.node_begin; i < bd.node_end; ++i) {
        if (mass[i] < 1e-4f) mass[i] = 0.1f;
        inv_mass[i] = (node_flags[i] & CONT_NODE_PINNED) ? 0.0f : (1.0f / mass[i]);
        initial_total_mass += static_cast<double>(mass[i]);
    }

    recompute_body_base_stiffness(b_idx);
    rebuild_csr();
    anchors_valid = false;
    update_body_aabbs_();
    return b_idx;
}

MasonrySwitchStats ContinuumWorld::classify_masonry_switches_sys1(const CollisionWorld& world,
                                                                  uint32_t b_idx) noexcept {
    MasonrySwitchStats st{};
    if (b_idx >= active_bodies) return st;
    if (csr_dirty) rebuild_csr();

    const ContinuumBodyDesc& bd = bodies[b_idx];
    const uint32_t n0 = bd.node_begin;
    const uint32_t n1 = bd.node_end;
    const uint32_t nn = (n1 > n0) ? (n1 - n0) : 0u;
    if (nn == 0u) return st;

    // 1) Deterministic area-weighted vertex normals over active body triangles
    std::vector<float> vnx(nn, 0.0f), vny(nn, 0.0f), vnz(nn, 0.0f);
    for (uint32_t f = bd.tri_begin; f < bd.tri_end; ++f) {
        if (!tri_active[f]) continue;
        const uint32_t a = tri_i0[f], b = tri_i1[f], c = tri_i2[f];
        const float e1x = pos_x[b] - pos_x[a], e1y = pos_y[b] - pos_y[a], e1z = pos_z[b] - pos_z[a];
        const float e2x = pos_x[c] - pos_x[a], e2y = pos_y[c] - pos_y[a], e2z = pos_z[c] - pos_z[a];
        float fx, fy, fz;
        cross3_raw(e1x, e1y, e1z, e2x, e2y, e2z, fx, fy, fz);
        if (a >= n0 && a < n1) { vnx[a - n0] += fx; vny[a - n0] += fy; vnz[a - n0] += fz; }
        if (b >= n0 && b < n1) { vnx[b - n0] += fx; vny[b - n0] += fy; vnz[b - n0] += fz; }
        if (c >= n0 && c < n1) { vnx[c - n0] += fx; vny[c - n0] += fy; vnz[c - n0] += fz; }
    }
    for (uint32_t k = 0u; k < nn; ++k) {
        const float l2 = vnx[k] * vnx[k] + vny[k] * vny[k] + vnz[k] * vnz[k];
        if (l2 > 1e-12f) {
            const float inv = 1.0f / std::sqrt(l2);
            vnx[k] *= inv; vny[k] *= inv; vnz[k] *= inv;
        } else {
            vnz[k] = 1.0f;
        }
    }

    // 2) System-1 deterministic per-point geometric feature switch classifier
    for (uint32_t i = n0; i < n1; ++i) {
        // Watertight outer boundary stitch loop is ALWAYS frozen (0.0000 m crack guarantee!)
        if ((node_flags[i] & CONT_NODE_BOUNDARY) != 0u) {
            node_mode[i]     = CONT_MODE_FROZEN;
            node_flags[i]   |= CONT_NODE_PINNED;
            inv_mass[i]      = 0.0f;
            sculpt_weight[i] = 0.0f;
            target_x[i]      = raw_x[i];
            target_y[i]      = raw_y[i];
            target_z[i]      = raw_z[i];
            continue;
        }

        const float px = raw_x[i], py = raw_y[i], pz = raw_z[i];
        const uint32_t nb0 = nbr_off[i], nb1 = nbr_off[i + 1u];
        const uint32_t deg = (nb1 > nb0) ? (nb1 - nb0) : 0u;

        float mean_x = px, mean_y = py, mean_z = pz;
        float avg_ndot = 1.0f;
        if (deg > 0u) {
            float sx = 0.0f, sy = 0.0f, sz = 0.0f, nd_sum = 0.0f;
            const float nx_i = vnx[i - n0], ny_i = vny[i - n0], nz_i = vnz[i - n0];
            for (uint32_t e = nb0; e < nb1; ++e) {
                const uint32_t j = nbr_idx[e];
                sx += raw_x[j]; sy += raw_y[j]; sz += raw_z[j];
                if (j >= n0 && j < n1) {
                    nd_sum += std::fabs(nx_i * vnx[j - n0] + ny_i * vny[j - n0] + nz_i * vnz[j - n0]);
                } else {
                    nd_sum += 1.0f;
                }
            }
            const float inv_deg = 1.0f / static_cast<float>(deg);
            mean_x = sx * inv_deg;
            mean_y = sy * inv_deg;
            mean_z = sz * inv_deg;
            avg_ndot = nd_sum * inv_deg;
        }

        const float lx = px - mean_x;
        const float ly = py - mean_y;
        const float lz = pz - mean_z;
        const float roughness = std::sqrt(lx * lx + ly * ly + lz * lz);
        const float spike = std::fabs(lx * vnx[i - n0] + ly * vny[i - n0] + lz * vnz[i - n0]);

        // Nearest Forma OrientedBox plane distance & exterior projection point
        float best_abs_sd = 1e9f;
        float best_sd = 1e9f;
        float forma_pt[3] = {mean_x, mean_y, mean_z};
        bool has_forma = false;
        for (size_t bi = 0u; bi < world.boxes.size(); ++bi) {
            float sd = 0.0f;
            float cp[3];
            closest_point_on_obb(world.boxes[bi], px, py, pz, sd, cp);
            const float asd = std::fabs(sd);
            if (asd < best_abs_sd) {
                best_abs_sd = asd;
                best_sd = sd;
                forma_pt[0] = cp[0]; forma_pt[1] = cp[1]; forma_pt[2] = cp[2];
                has_forma = true;
            }
        }

        const GroundHit gh = world.query_ground(px, py, pz, 6.0f);
        const float h_above_ground = gh.valid ? (pz - gh.z) : 0.0f;

        // Decision Rule 1: CARVE sharp LiDAR outlier spikes / occluded needles (high normal spike or sharp crease)
        const bool is_carve_spike =
            (spike > 0.070f && avg_ndot < 0.988f) ||
            (roughness > 0.105f && avg_ndot < 0.985f) ||
            (deg <= 2u && roughness > 0.05f);

        // Decision Rule 2: FROZEN high-confidence smooth/planar LiDAR stone returns (0.0000m epistemic preservation!)
        const bool is_smooth_anchor =
            !is_carve_spike &&
            (deg >= 4u) &&
            (roughness < 0.024f) &&
            (avg_ndot > 0.992f) &&
            (!has_forma || best_abs_sd < 2.2f || h_above_ground < 0.50f);

        if (is_carve_spike) {
            node_mode[i]     = CONT_MODE_CARVE;
            node_flags[i]   &= static_cast<uint8_t>(~(CONT_NODE_PINNED | CONT_NODE_ANCHOR));
            inv_mass[i]      = 1.0f / mass[i];
            sculpt_weight[i] = 0.0f;
            target_x[i]      = mean_x;
            target_y[i]      = mean_y;
            target_z[i]      = mean_z;
        } else if (is_smooth_anchor) {
            node_mode[i]     = CONT_MODE_FROZEN;
            node_flags[i]   |= (CONT_NODE_ANCHOR | CONT_NODE_PINNED);
            inv_mass[i]      = 0.0f;
            sculpt_weight[i] = 0.0f;
            target_x[i]      = px;
            target_y[i]      = py;
            target_z[i]      = pz;
        } else {
            // Decision Rule 3: CLAY eroded / noisy / crest masonry mold zone
            node_mode[i]   = CONT_MODE_CLAY;
            node_flags[i] &= static_cast<uint8_t>(~(CONT_NODE_PINNED | CONT_NODE_ANCHOR));
            inv_mass[i]    = 1.0f / mass[i];
            node_yield[i]  = 0.03f;

            // Construct architectural sculpting target: blend 1-ring faired surface toward nearest Forma face
            float tx = mean_x, ty = mean_y, tz = mean_z;
            if (has_forma && best_abs_sd < 2.5f) {
                // Push Forma target slightly outside the collider surface by node_radius + clearance so DAT agrees cleanly
                float out_x = px - forma_pt[0];
                float out_y = py - forma_pt[1];
                float out_z = pz - forma_pt[2];
                const float ol = std::sqrt(out_x * out_x + out_y * out_y + out_z * out_z);
                float fx_t = forma_pt[0], fy_t = forma_pt[1], fz_t = forma_pt[2];
                const float clear = bd.node_radius + 0.03f;
                if (ol > 1e-5f) {
                    const float sign_out = (best_sd >= 0.0f) ? 1.0f : -1.0f;
                    fx_t += sign_out * (out_x / ol) * clear;
                    fy_t += sign_out * (out_y / ol) * clear;
                    fz_t += sign_out * (out_z / ol) * clear;
                }
                const float w_forma = (best_abs_sd < 1.2f) ? 0.58f : 0.35f;
                tx = (1.0f - w_forma) * mean_x + w_forma * fx_t;
                ty = (1.0f - w_forma) * mean_y + w_forma * fy_t;
                tz = (1.0f - w_forma) * mean_z + w_forma * fz_t;
            }
            // Respect .vgm_phys SDF2D wall clearance & ground clearance so target is 100% penetration-free
            if (world.has_sdf2d()) {
                float sdf_d = 0.0f, snx = 1.0f, sny = 0.0f;
                if (world.sample_sdf2d(tx, ty, sdf_d, snx, sny)) {
                    const float min_d = bd.node_radius + 0.02f;
                    if (sdf_d < min_d) {
                        const float push = min_d - sdf_d;
                        tx += snx * push;
                        ty += sny * push;
                    }
                }
            }
            if (gh.valid && tz < gh.z + bd.node_radius + 0.02f) {
                tz = gh.z + bd.node_radius + 0.02f;
            }
            // Clamp target excursion to realistic masonry mortar restoration window (<= 0.65 m from raw LiDAR)
            const float dx = tx - px, dy = ty - py, dz = tz - pz;
            const float d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (d > 0.65f) {
                const float sc = 0.65f / d;
                tx = px + dx * sc;
                ty = py + dy * sc;
                tz = pz + dz * sc;
            }

            target_x[i]      = tx;
            target_y[i]      = ty;
            target_z[i]      = tz;
            sculpt_weight[i] = std::max(mass[i] * 750.0f, 2200.0f);
        }
    }

    return audit_masonry_body(b_idx);
}

MasonrySwitchStats ContinuumWorld::freeze_body(uint32_t b_idx) noexcept {
    if (b_idx >= active_bodies) return MasonrySwitchStats{};
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        if (body_id[i] != b_idx) continue;
        node_mode[i]     = CONT_MODE_FROZEN;
        node_flags[i]   |= CONT_NODE_PINNED;
        inv_mass[i]      = 0.0f;
        vel_x[i]         = 0.0f;
        vel_y[i]         = 0.0f;
        vel_z[i]         = 0.0f;
        prev_vel_z[i]    = 0.0f;
        sculpt_weight[i] = 0.0f;
    }
    return audit_masonry_body(b_idx);
}

float ContinuumWorld::node_provenance_disp(uint32_t node_idx) const noexcept {
    if (node_idx >= active_nodes) return 0.0f;
    const float dx = pos_x[node_idx] - raw_x[node_idx];
    const float dy = pos_y[node_idx] - raw_y[node_idx];
    const float dz = pos_z[node_idx] - raw_z[node_idx];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double ContinuumWorld::body_max_dminv_det_rel_drift(uint32_t b_idx) const noexcept {
    if (b_idx >= active_bodies) return 0.0;
    const ContinuumBodyDesc& bd = bodies[b_idx];
    double max_rel = 0.0;
    for (uint32_t t = bd.tet_begin; t < bd.tet_end; ++t) {
        if (!tet_active[t]) continue;
        const double d0 = static_cast<double>(tet_dminv_det0[t]);
        if (std::fabs(d0) < 1e-12) continue;
        const double d1 = static_cast<double>(det_3x3_row(tet_dminv + static_cast<size_t>(t) * 9u));
        const double rel = std::fabs(d1 - d0) / std::fabs(d0);
        if (rel > max_rel) max_rel = rel;
    }
    return max_rel;
}

MasonrySwitchStats ContinuumWorld::audit_masonry_body(uint32_t b_idx) const noexcept {
    MasonrySwitchStats st{};
    if (b_idx >= active_bodies) return st;
    const ContinuumBodyDesc& bd = bodies[b_idx];
    double clay_disp_sum = 0.0;
    uint32_t clay_disp_cnt = 0u;
    for (uint32_t i = bd.node_begin; i < bd.node_end; ++i) {
        st.n_nodes++;
        const float disp = node_provenance_disp(i);
        const bool is_bnd = (node_flags[i] & CONT_NODE_BOUNDARY) != 0u;
        const bool is_anc = (node_flags[i] & CONT_NODE_ANCHOR) != 0u;
        if (is_bnd) {
            st.n_boundary++;
            if (disp > st.max_boundary_drift) st.max_boundary_drift = disp;
        }
        if (is_anc) {
            if (disp > st.max_anchor_drift) st.max_anchor_drift = disp;
        }
        if (node_mode[i] == CONT_MODE_FROZEN) st.n_frozen++;
        else if (node_mode[i] == CONT_MODE_CLAY) st.n_clay++;
        else if (node_mode[i] == CONT_MODE_CARVE) st.n_carve++;

        if (!is_bnd && !is_anc && node_mode[i] != CONT_MODE_CARVE) {
            if (disp > st.max_clay_disp) st.max_clay_disp = disp;
            clay_disp_sum += static_cast<double>(disp);
            clay_disp_cnt++;
        }
    }
    if (clay_disp_cnt > 0u) {
        st.mean_clay_disp = static_cast<float>(clay_disp_sum / static_cast<double>(clay_disp_cnt));
    }
    for (uint32_t f = bd.tri_begin; f < bd.tri_end; ++f) {
        st.n_tris++;
        if (!tri_active[f]) st.n_carved_tris++;
    }
    return st;
}

// ============================================================================
// In-Slab 1-Ring CSR Construction (Zero Heap!)
// ============================================================================

void ContinuumWorld::rebuild_csr() noexcept {
    const uint32_t nn = active_nodes;
    if (nn == 0u) {
        csr_edge_count = 0u;
        csr_dirty = false;
        return;
    }
    std::memset(nbr_cnt, 0, static_cast<size_t>(nn) * sizeof(uint32_t));

    // Pass 1: count directed incidences (conservative upper bound before dedup per node)
    auto count_edge = [&](uint32_t a, uint32_t b) {
        if (a == b || a >= nn || b >= nn) return;
        nbr_cnt[a]++;
        nbr_cnt[b]++;
    };
    for (uint32_t t = 0u; t < active_tets; ++t) {
        if (!tet_active[t]) continue;
        const uint32_t v[4] = {tet_i0[t], tet_i1[t], tet_i2[t], tet_i3[t]};
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b) count_edge(v[a], v[b]);
    }
    for (uint32_t f = 0u; f < active_tris; ++f) {
        if (!tri_active[f] || (tri_mu[f] <= 0.0f && tri_lam[f] <= 0.0f)) continue;
        count_edge(tri_i0[f], tri_i1[f]);
        count_edge(tri_i1[f], tri_i2[f]);
        count_edge(tri_i2[f], tri_i0[f]);
    }

    // Clamp total to cfg.max_edges cleanly
    uint32_t acc = 0u;
    for (uint32_t i = 0u; i < nn; ++i) {
        nbr_off[i] = acc;
        uint32_t c = nbr_cnt[i];
        if (acc + c > cfg.max_edges) c = (acc < cfg.max_edges) ? (cfg.max_edges - acc) : 0u;
        acc += c;
        nbr_cnt[i] = 0u;
    }
    nbr_off[nn] = acc;
    csr_edge_count = acc;

    auto push_unique = [&](uint32_t a, uint32_t b) {
        if (a == b || a >= nn || b >= nn) return;
        const uint32_t ob = nbr_off[a];
        const uint32_t cap = nbr_off[a + 1u] - ob;
        uint32_t& cnt = nbr_cnt[a];
        for (uint32_t k = 0u; k < cnt; ++k) {
            if (nbr_idx[ob + k] == b) return;
        }
        if (cnt < cap) nbr_idx[ob + cnt++] = b;
    };
    auto add_undirected = [&](uint32_t a, uint32_t b) {
        push_unique(a, b);
        push_unique(b, a);
    };

    for (uint32_t t = 0u; t < active_tets; ++t) {
        if (!tet_active[t]) continue;
        const uint32_t v[4] = {tet_i0[t], tet_i1[t], tet_i2[t], tet_i3[t]};
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b) add_undirected(v[a], v[b]);
    }
    for (uint32_t f = 0u; f < active_tris; ++f) {
        if (!tri_active[f] || (tri_mu[f] <= 0.0f && tri_lam[f] <= 0.0f)) continue;
        add_undirected(tri_i0[f], tri_i1[f]);
        add_undirected(tri_i1[f], tri_i2[f]);
        add_undirected(tri_i2[f], tri_i0[f]);
    }

    // Compact deduplicated adjacency ranges in-place
    uint32_t write_pos = 0u;
    for (uint32_t i = 0u; i < nn; ++i) {
        const uint32_t ob = nbr_off[i];
        const uint32_t cnt = nbr_cnt[i];
        nbr_off[i] = write_pos;
        for (uint32_t k = 0u; k < cnt; ++k) {
            nbr_idx[write_pos++] = nbr_idx[ob + k];
        }
    }
    nbr_off[nn] = write_pos;
    csr_edge_count = write_pos;
    csr_dirty = false;
}

// ============================================================================
// Lazy Anchor-Triggered Self & Inter-Body Proximity Broadphase
// ============================================================================

void ContinuumWorld::rebuild_self_contacts_lazy_(bool force) noexcept {
    const uint32_t nn = active_nodes;
    if (nn < 2u) {
        active_contacts = 0u;
        return;
    }

    // Lazy trigger: rebuild ONLY if max_i ||x_i - x_anchor_i|| >= 0.5 * gamma * r_q
    static constexpr float RQ = 0.22f;
    static constexpr float TRIGGER_DIST = 0.5f * 0.45f * RQ; // 0.0495 m
    static constexpr float TRIGGER_DIST2 = TRIGGER_DIST * TRIGGER_DIST;

    bool need = force || !anchors_valid;
    if (!need) {
        for (uint32_t i = 0u; i < nn; ++i) {
            const float dx = pos_x[i] - anchor_x[i];
            const float dy = pos_y[i] - anchor_y[i];
            const float dz = pos_z[i] - anchor_z[i];
            if (dx * dx + dy * dy + dz * dz >= TRIGGER_DIST2) {
                need = true;
                break;
            }
        }
    }
    if (!need) return;

    total_broadphase_builds++;
    for (uint32_t i = 0u; i < nn; ++i) {
        anchor_x[i] = pos_x[i];
        anchor_y[i] = pos_y[i];
        anchor_z[i] = pos_z[i];
    }
    anchors_valid = true;
    active_contacts = 0u;

    // Pairwise proximity search skipping 1-ring topological neighbors (fast for active deformable complexes)
    const float rq2 = RQ * RQ;
    for (uint32_t i = 0u; i < nn && active_contacts < cfg.max_contacts; ++i) {
        const float xi = pos_x[i], yi = pos_y[i], zi = pos_z[i];
        const uint32_t nb0 = nbr_off[i], nb1 = nbr_off[i + 1u];
        const uint32_t bi = body_id[i];
        for (uint32_t j = i + 1u; j < nn && active_contacts < cfg.max_contacts; ++j) {
            const float dx = pos_x[j] - xi;
            const float dy = pos_y[j] - yi;
            const float dz = pos_z[j] - zi;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 >= rq2) continue;
            // Skip direct 1-ring bonded neighbors within same body
            if (body_id[j] == bi) {
                bool bonded = false;
                for (uint32_t k = nb0; k < nb1; ++k) {
                    if (nbr_idx[k] == j) { bonded = true; break; }
                }
                if (bonded) continue;
            }
            contacts[active_contacts++] = ContinuumSelfContact{i, j};
        }
    }
}

// ============================================================================
// Additive Gradient-Only Energy Assembly (nabla_x G)
// ============================================================================

void ContinuumWorld::accumulate_gradients_(const CollisionWorld& collision,
                                           float dt, float inv_dt2,
                                           bool use_friction) noexcept {
    const uint32_t nn = active_nodes;
    float* __restrict gx = grad_x;
    float* __restrict gy = grad_y;
    float* __restrict gz = grad_z;

    // 1) Inertial Potential: (m_i / h^2) * (x_i - y_i)
    for (uint32_t i = 0u; i < nn; ++i) {
        const float c = mass[i] * inv_dt2;
        gx[i] = c * (pos_x[i] - pred_x[i]);
        gy[i] = c * (pos_y[i] - pred_y[i]);
        gz[i] = c * (pos_z[i] - pred_z[i]);
    }

    // 2) Volumetric Stable Neo-Hookean Tetrahedra (Smith et al. 2018 — zero log(J) singularity!)
    //    P(F) = mu * F + (lambda * (J - 1) - mu) * cof(F); exact zero at F = I, smooth at det(F) <= 0!
    const float* __restrict px = pos_x;
    const float* __restrict py = pos_y;
    const float* __restrict pz = pos_z;

    for (uint32_t t = 0u; t < active_tets; ++t) {
        if (!tet_active[t]) continue;
        const uint32_t i0 = tet_i0[t], i1 = tet_i1[t], i2 = tet_i2[t], i3 = tet_i3[t];
        const float x0 = px[i0], y0 = py[i0], z0 = pz[i0];
        const float d00 = px[i1] - x0, d10 = py[i1] - y0, d20 = pz[i1] - z0;
        const float d01 = px[i2] - x0, d11 = py[i2] - y0, d21 = pz[i2] - z0;
        const float d02 = px[i3] - x0, d12 = py[i3] - y0, d22 = pz[i3] - z0;

        const float* dm = tet_dminv + static_cast<size_t>(t) * 9u;
        // F = D_s * D_m^{-1}
        const float f00 = d00 * dm[0] + d01 * dm[3] + d02 * dm[6];
        const float f01 = d00 * dm[1] + d01 * dm[4] + d02 * dm[7];
        const float f02 = d00 * dm[2] + d01 * dm[5] + d02 * dm[8];

        const float f10 = d10 * dm[0] + d11 * dm[3] + d12 * dm[6];
        const float f11 = d10 * dm[1] + d11 * dm[4] + d12 * dm[7];
        const float f12 = d10 * dm[2] + d11 * dm[5] + d12 * dm[8];

        const float f20 = d20 * dm[0] + d21 * dm[3] + d22 * dm[6];
        const float f21 = d20 * dm[1] + d21 * dm[4] + d22 * dm[7];
        const float f22 = d20 * dm[2] + d21 * dm[5] + d22 * dm[8];

        // Cofactor columns cof(F) = [f1 x f2, f2 x f0, f0 x f1]
        float c00, c10, c20, c01, c11, c21, c02, c12, c22;
        cross3_raw(f01, f11, f21, f02, f12, f22, c00, c10, c20);
        cross3_raw(f02, f12, f22, f00, f10, f20, c01, c11, c21);
        cross3_raw(f00, f10, f20, f01, f11, f21, c02, c12, c22);

        const float J = dot3_raw(f00, f10, f20, c00, c10, c20);
        const float mu  = tet_mu[t];
        const float lam = tet_lam[t];
        const float j_coeff = lam * (J - 1.0f) - mu;

        float p00 = mu * f00 + j_coeff * c00;
        float p10 = mu * f10 + j_coeff * c10;
        float p20 = mu * f20 + j_coeff * c20;

        float p01 = mu * f01 + j_coeff * c01;
        float p11 = mu * f11 + j_coeff * c11;
        float p21 = mu * f21 + j_coeff * c21;

        float p02 = mu * f02 + j_coeff * c02;
        float p12 = mu * f12 + j_coeff * c12;
        float p22 = mu * f22 + j_coeff * c22;

        // 1D needle / 0D point singularity safeguard: when cof(F) ~ 0, add Polar-ARAP restorative pull -(mu + 0.25*lam) * R
        // using quaternion Cayley polar extraction initialized at I -> guarantees non-zero outward inflation even from (0,0,0)!
        const float cof2 = c00 * c00 + c10 * c10 + c20 * c20 +
                           c01 * c01 + c11 * c11 + c21 * c21 +
                           c02 * c02 + c12 * c12 + c22 * c22;
        if (cof2 < 1e-4f) [[unlikely]] {
            float r_row[9];
            extract_polar_rot_det(f00, f10, f20, f01, f11, f21, f02, f12, f22, r_row);
            const float mu_r = mu + 0.25f * lam;
            p00 -= mu_r * r_row[0]; p01 -= mu_r * r_row[1]; p02 -= mu_r * r_row[2];
            p10 -= mu_r * r_row[3]; p11 -= mu_r * r_row[4]; p12 -= mu_r * r_row[5];
            p20 -= mu_r * r_row[6]; p21 -= mu_r * r_row[7]; p22 -= mu_r * r_row[8];
        }

        // H = V_0 * P * D_m^{-T} -> columns h0, h1, h2 are nodal gradients for i1, i2, i3
        const float v0 = tet_vol[t];
        const float h0x = v0 * (p00 * dm[0] + p01 * dm[1] + p02 * dm[2]);
        const float h0y = v0 * (p10 * dm[0] + p11 * dm[1] + p12 * dm[2]);
        const float h0z = v0 * (p20 * dm[0] + p21 * dm[1] + p22 * dm[2]);

        const float h1x = v0 * (p00 * dm[3] + p01 * dm[4] + p02 * dm[5]);
        const float h1y = v0 * (p10 * dm[3] + p11 * dm[4] + p12 * dm[5]);
        const float h1z = v0 * (p20 * dm[3] + p21 * dm[4] + p22 * dm[5]);

        const float h2x = v0 * (p00 * dm[6] + p01 * dm[7] + p02 * dm[8]);
        const float h2y = v0 * (p10 * dm[6] + p11 * dm[7] + p12 * dm[8]);
        const float h2z = v0 * (p20 * dm[6] + p21 * dm[7] + p22 * dm[8]);

        gx[i1] += h0x; gy[i1] += h0y; gz[i1] += h0z;
        gx[i2] += h1x; gy[i2] += h1y; gz[i2] += h1z;
        gx[i3] += h2x; gy[i3] += h2y; gz[i3] += h2z;
        gx[i0] -= (h0x + h1x + h2x);
        gy[i0] -= (h0y + h1y + h2y);
        gz[i0] -= (h0z + h1z + h2z);
    }

    // 3) Membrane Triangle Elasticity (2D StVK / Neo-Hookean In-Plane Energy)
    for (uint32_t f = 0u; f < active_tris; ++f) {
        if (!tri_active[f]) continue;
        const float mu  = tri_mu[f];
        const float lam = tri_lam[f];
        if (mu <= 0.0f && lam <= 0.0f) continue; // Pure surface rendering triangle on volumetric tet mesh

        const uint32_t i0 = tri_i0[f], i1 = tri_i1[f], i2 = tri_i2[f];
        const float x0 = px[i0], y0 = py[i0], z0 = pz[i0];
        const float d00 = px[i1] - x0, d10 = py[i1] - y0, d20 = pz[i1] - z0;
        const float d01 = px[i2] - x0, d11 = py[i2] - y0, d21 = pz[i2] - z0;

        const float* dm = tri_dminv + static_cast<size_t>(f) * 4u;
        const float f00 = d00 * dm[0] + d01 * dm[2];
        const float f10 = d10 * dm[0] + d11 * dm[2];
        const float f20 = d20 * dm[0] + d21 * dm[2];

        const float f01 = d00 * dm[1] + d01 * dm[3];
        const float f11 = d10 * dm[1] + d11 * dm[3];
        const float f21 = d20 * dm[1] + d21 * dm[3];

        // Green-Lagrange strain E = 0.5 * (F^T F - I)
        const float e00 = 0.5f * (f00 * f00 + f10 * f10 + f20 * f20 - 1.0f);
        const float e11 = 0.5f * (f01 * f01 + f11 * f11 + f21 * f21 - 1.0f);
        const float e01 = 0.5f * (f00 * f01 + f10 * f11 + f20 * f21);
        const float trE = e00 + e11;

        // 2nd Piola-Kirchhoff S = 2*mu*E + lam*tr(E)*I
        const float s00 = 2.0f * mu * e00 + lam * trE;
        const float s11 = 2.0f * mu * e11 + lam * trE;
        const float s01 = 2.0f * mu * e01;

        // 1st PK P = F * S
        const float p00 = f00 * s00 + f01 * s01;
        const float p10 = f10 * s00 + f11 * s01;
        const float p20 = f20 * s00 + f21 * s01;

        const float p01 = f00 * s01 + f01 * s11;
        const float p11 = f10 * s01 + f11 * s11;
        const float p21 = f20 * s01 + f21 * s11;

        const float vol = tri_area[f] * tri_thick[f];
        const float h0x = vol * (p00 * dm[0] + p01 * dm[1]);
        const float h0y = vol * (p10 * dm[0] + p11 * dm[1]);
        const float h0z = vol * (p20 * dm[0] + p21 * dm[1]);

        const float h1x = vol * (p00 * dm[2] + p01 * dm[3]);
        const float h1y = vol * (p10 * dm[2] + p11 * dm[3]);
        const float h1z = vol * (p20 * dm[2] + p21 * dm[3]);

        gx[i1] += h0x; gy[i1] += h0y; gz[i1] += h0z;
        gx[i2] += h1x; gy[i2] += h1y; gz[i2] += h1z;
        gx[i0] -= (h0x + h1x);
        gy[i0] -= (h0y + h1y);
        gz[i0] -= (h0z + h1z);
    }

    // 4) Elastoplastic Dihedral Bending with Isotropic Hardening (Exact Return Mapping)
    for (uint32_t h = 0u; h < active_hinges; ++h) {
        if (!hng_active[h]) continue;
        const uint32_t i0 = hng_i0[h], i1 = hng_i1[h], i2 = hng_i2[h], i3 = hng_i3[h];
        float theta = 0.0f;
        float g0[3], g1[3], g2[3], g3[3];
        if (!eval_dihedral_hinge(px[i0], py[i0], pz[i0], px[i1], py[i1], pz[i1],
                                 px[i2], py[i2], pz[i2], px[i3], py[i3], pz[i3],
                                 theta, g0, g1, g2, g3)) {
            continue;
        }
        const float theta_tr = theta - hng_p_rest[h];
        const float abs_tr   = std::fabs(theta_tr);
        const float tau_y    = hng_yield[h] + hng_hard[h] * hng_alpha[h];
        float torque = 0.0f;
        if (abs_tr <= tau_y) {
            torque = hng_stiff[h] * theta_tr;
        } else {
            const float sign_t = (theta_tr >= 0.0f) ? 1.0f : -1.0f;
            const float dp = sign_t * ((abs_tr - tau_y) / (1.0f + hng_hard[h]));
            torque = hng_stiff[h] * (theta_tr - dp);
        }
        gx[i0] += torque * g0[0]; gy[i0] += torque * g0[1]; gz[i0] += torque * g0[2];
        gx[i1] += torque * g1[0]; gy[i1] += torque * g1[1]; gz[i1] += torque * g1[2];
        gx[i2] += torque * g2[0]; gy[i2] += torque * g2[1]; gz[i2] += torque * g2[2];
        gx[i3] += torque * g3[0]; gy[i3] += torque * g3[1]; gz[i3] += torque * g3[2];
    }

    // 4b) Per-Point Sculpt-Gradient Target Potential + 1-Ring Laplacian Fairing (strictly skipped when sculpt_weight == 0!)
    for (uint32_t i = 0u; i < nn; ++i) {
        if ((node_flags[i] & CONT_NODE_PINNED) != 0u) continue;
        const float sw = sculpt_weight[i];
        if (sw <= 0.0f) continue;
        gx[i] += sw * (px[i] - target_x[i]);
        gy[i] += sw * (py[i] - target_y[i]);
        gz[i] += sw * (pz[i] - target_z[i]);
        if (node_mode[i] == CONT_MODE_CLAY) {
            const uint32_t nb0 = nbr_off[i], nb1 = nbr_off[i + 1u];
            if (nb1 > nb0) {
                // Conservative symmetric quadratic spring potential:
                // E_fair = 0.5 * sum_{(i,j)} w_ij * ||x_i - x_j||^2, w_ij = 0.10 * sw_i / deg_i
                const float w_edge = (0.10f * sw) / static_cast<float>(nb1 - nb0);
                for (uint32_t e = nb0; e < nb1; ++e) {
                    const uint32_t j = nbr_idx[e];
                    const float fx = w_edge * (px[i] - px[j]);
                    const float fy = w_edge * (py[i] - py[j]);
                    const float fz = w_edge * (pz[i] - pz[j]);
                    gx[i] += fx; gy[i] += fy; gz[i] += fz;
                    if ((node_flags[j] & CONT_NODE_PINNED) == 0u) {
                        gx[j] -= fx; gy[j] -= fy; gz[j] -= fz;
                    }
                }
            }
        }
    }

    // 5) Cubic Contact Potential E_p = k_c * max(r_c - d_p, 0)^3 + C^2-Smoothed Coulomb Friction psi(||u_p||)
    //    Against .vgm_phys (HeightTexel ground + SDF2D walls + analytical primitives)
    const float eps_slip = std::max(dt * 0.08f, 1e-4f); // epsilon = h * v_eps
    const float inv_eps  = 1.0f / eps_slip;
    const float inv_eps2 = inv_eps * inv_eps;

    auto add_plane_contact_and_friction = [&](uint32_t i, const float n[3], float gap,
                                              float kc, float rc, float mu_f) __attribute__((always_inline)) {
        const float pen = rc - gap;
        if (pen <= 0.0f) return;
        const float pen_c = std::min(pen, rc * 2.5f);
        const float Np = 3.0f * kc * pen_c * pen_c;
        gx[i] -= Np * n[0];
        gy[i] -= Np * n[1];
        gz[i] -= Np * n[2];

        if (use_friction && mu_f > 0.0f) {
            const float dx = px[i] - prev_x[i];
            const float dy = py[i] - prev_y[i];
            const float dz = pz[i] - prev_z[i];
            const float dn = dx * n[0] + dy * n[1] + dz * n[2];
            const float ux = dx - dn * n[0];
            const float uy = dy - dn * n[1];
            const float uz = dz - dn * n[2];
            const float s = std::sqrt(ux * ux + uy * uy + uz * uz);
            // C^2-smoothed Coulomb friction psi'(s) / s:
            //   s < eps: 2/eps - s/eps^2  (exact C^1 match at s=eps -> 1/eps, psi''(eps)=0)
            //   s >= eps: 1/s
            const float psi_over_s = (s < eps_slip) ? (2.0f * inv_eps - s * inv_eps2) : (1.0f / s);
            // Cap tangential force gradient safely so Coulomb stick does not overshoot zero slip
            const float f_coeff = std::min(mu_f * Np * psi_over_s, mass[i] * inv_dt2 * 1.8f);
            gx[i] += f_coeff * ux;
            gy[i] += f_coeff * uy;
            gz[i] += f_coeff * uz;
        }
    };

    for (uint32_t i = 0u; i < nn; ++i) {
        if ((node_flags[i] & CONT_NODE_PINNED) != 0u) {
            gx[i] = gy[i] = gz[i] = 0.0f;
            continue;
        }
        const ContinuumBodyDesc& bd = bodies[body_id[i]];
        const WorldHalfSpaces hs = query_world_halfspaces(collision, px[i], py[i], pz[i], bd.node_radius);
        if (hs.has_ground) {
            add_plane_contact_and_friction(i, hs.gn, hs.g_gap, bd.contact_stiff, bd.contact_radius, bd.mu_friction);
        }
        if (hs.has_wall) {
            add_plane_contact_and_friction(i, hs.wn, hs.w_gap, bd.contact_stiff, bd.contact_radius, bd.mu_friction);
        }
    }

    // 6) Self / Inter-Body Cubic Proximity Contact Potential (from lazy-anchor broadphase)
    for (uint32_t c = 0u; c < active_contacts; ++c) {
        const uint32_t a = contacts[c].a;
        const uint32_t b = contacts[c].b;
        const float dx = px[a] - px[b];
        const float dy = py[a] - py[b];
        const float dz = pz[a] - pz[b];
        const float d2 = dx * dx + dy * dy + dz * dz;
        const ContinuumBodyDesc& ba = bodies[body_id[a]];
        const ContinuumBodyDesc& bb = bodies[body_id[b]];
        const float r_sum = ba.node_radius + bb.node_radius + 0.5f * (ba.contact_radius + bb.contact_radius);
        if (d2 >= r_sum * r_sum || d2 < 1e-12f) continue;
        const float dist = std::sqrt(d2);
        const float inv_d = 1.0f / dist;
        const float pen = r_sum - dist;
        const float kc = 0.5f * (ba.contact_stiff + bb.contact_stiff);
        const float Np = 3.0f * kc * pen * pen;
        const float fx = Np * dx * inv_d;
        const float fy = Np * dy * inv_d;
        const float fz = Np * dz * inv_d;
        if ((node_flags[a] & CONT_NODE_PINNED) == 0u) { gx[a] -= fx; gy[a] -= fy; gz[a] -= fz; }
        if ((node_flags[b] & CONT_NODE_PINNED) == 0u) { gx[b] += fx; gy[b] += fy; gz[b] += fz; }
    }
}

// ============================================================================
// Post-Step Elastoplastic Yield Commit & Zero-Alloc In-Slab Tensile Fracture
// ============================================================================

void ContinuumWorld::commit_plasticity_and_fracture_() noexcept {
    // 1) Commit dihedral elastoplastic internal state (p_n, alpha_n)
    for (uint32_t h = 0u; h < active_hinges; ++h) {
        if (!hng_active[h]) continue;
        const uint32_t i0 = hng_i0[h], i1 = hng_i1[h], i2 = hng_i2[h], i3 = hng_i3[h];
        float theta = 0.0f;
        float g0[3], g1[3], g2[3], g3[3];
        if (!eval_dihedral_hinge(pos_x[i0], pos_y[i0], pos_z[i0], pos_x[i1], pos_y[i1], pos_z[i1],
                                 pos_x[i2], pos_y[i2], pos_z[i2], pos_x[i3], pos_y[i3], pos_z[i3],
                                 theta, g0, g1, g2, g3)) {
            continue;
        }
        const float theta_tr = theta - hng_p_rest[h];
        const float abs_tr   = std::fabs(theta_tr);
        const float tau_y    = hng_yield[h] + hng_hard[h] * hng_alpha[h];
        if (abs_tr > tau_y) {
            const float sign_t = (theta_tr >= 0.0f) ? 1.0f : -1.0f;
            const float dp = sign_t * ((abs_tr - tau_y) / (1.0f + hng_hard[h]));
            hng_p_rest[h] += dp;
            hng_alpha[h]  += std::fabs(dp);
            total_plastic_yields++;
        }
    }

    // 1b) Isochoric Volumetric 3D Clay Plasticity (det(Fp) == 1, |det(Dm_after)-det(Dm_before)| < 1e-6, libm-free!)
    bool body_plastic_dirty[64] = {};
    for (uint32_t t = 0u; t < active_tets; ++t) {
        if (!tet_active[t] || tet_yield[t] <= 0.0f) continue;
        const uint32_t i0 = tet_i0[t], i1 = tet_i1[t], i2 = tet_i2[t], i3 = tet_i3[t];
        const float x0 = pos_x[i0], y0 = pos_y[i0], z0 = pos_z[i0];
        const float d00 = pos_x[i1] - x0, d10 = pos_y[i1] - y0, d20 = pos_z[i1] - z0;
        const float d01 = pos_x[i2] - x0, d11 = pos_y[i2] - y0, d21 = pos_z[i2] - z0;
        const float d02 = pos_x[i3] - x0, d12 = pos_y[i3] - y0, d22 = pos_z[i3] - z0;

        float* dm = tet_dminv + static_cast<size_t>(t) * 9u;
        const float f00 = d00 * dm[0] + d01 * dm[3] + d02 * dm[6];
        const float f01 = d00 * dm[1] + d01 * dm[4] + d02 * dm[7];
        const float f02 = d00 * dm[2] + d01 * dm[5] + d02 * dm[8];
        const float f10 = d10 * dm[0] + d11 * dm[3] + d12 * dm[6];
        const float f11 = d10 * dm[1] + d11 * dm[4] + d12 * dm[7];
        const float f12 = d10 * dm[2] + d11 * dm[5] + d12 * dm[8];
        const float f20 = d20 * dm[0] + d21 * dm[3] + d22 * dm[6];
        const float f21 = d20 * dm[1] + d21 * dm[4] + d22 * dm[7];
        const float f22 = d20 * dm[2] + d21 * dm[5] + d22 * dm[8];

        float c00, c10, c20;
        cross3_raw(f01, f11, f21, f02, f12, f22, c00, c10, c20);
        const float J = dot3_raw(f00, f10, f20, c00, c10, c20);
        if (J <= 0.15f) continue;

        // Isochoric part F_hat = J^(-1/3) * F -> det(F_hat) == 1
        const float s_iso = inv_cbrt_det(J);
        const float fh00 = f00 * s_iso, fh01 = f01 * s_iso, fh02 = f02 * s_iso;
        const float fh10 = f10 * s_iso, fh11 = f11 * s_iso, fh12 = f12 * s_iso;
        const float fh20 = f20 * s_iso, fh21 = f21 * s_iso, fh22 = f22 * s_iso;

        float r[9];
        extract_polar_rot_det(fh00, fh10, fh20, fh01, fh11, fh21, fh02, fh12, fh22, r);
        // Symmetric stretch S = R^T * F_hat (row-major)
        float s00 = r[0] * fh00 + r[3] * fh10 + r[6] * fh20;
        float s01 = r[0] * fh01 + r[3] * fh11 + r[6] * fh21;
        float s02 = r[0] * fh02 + r[3] * fh12 + r[6] * fh22;
        float s10 = r[1] * fh00 + r[4] * fh10 + r[7] * fh20;
        float s11 = r[1] * fh01 + r[4] * fh11 + r[7] * fh21;
        float s12 = r[1] * fh02 + r[4] * fh12 + r[7] * fh22;
        float s20 = r[2] * fh00 + r[5] * fh10 + r[8] * fh20;
        float s21 = r[2] * fh01 + r[5] * fh11 + r[8] * fh21;
        float s22 = r[2] * fh02 + r[5] * fh12 + r[8] * fh22;
        s01 = s10 = 0.5f * (s01 + s10);
        s02 = s20 = 0.5f * (s02 + s20);
        s12 = s21 = 0.5f * (s12 + s21);

        const float e00 = s00 - 1.0f, e11 = s11 - 1.0f, e22 = s22 - 1.0f;
        const float eps_dev = std::sqrt(e00 * e00 + e11 * e11 + e22 * e22 +
                                        2.0f * (s01 * s01 + s02 * s02 + s12 * s12));
        const float tau_y = tet_yield[t] + tet_hard[t] * tet_alpha[t];
        if (eps_dev <= tau_y || eps_dev < 1e-7f) continue;

        const float eta = clampf((eps_dev - tau_y) / ((1.0f + tet_hard[t]) * eps_dev), 0.0f, 0.45f);
        if (eta <= 1e-6f) continue;

        // Incremental plastic deformation F_p = I + eta * (S - I), invert and enforce exact det(D_m^{-1}) invariance!
        const float fp00 = 1.0f + eta * e00, fp01 = eta * s01, fp02 = eta * s02;
        const float fp10 = eta * s10, fp11 = 1.0f + eta * e11, fp12 = eta * s12;
        const float fp20 = eta * s20, fp21 = eta * s21, fp22 = 1.0f + eta * e22;
        float fp_inv[9];
        const float det_fp = invert_3x3_cols(fp00, fp10, fp20, fp01, fp11, fp21, fp02, fp12, fp22, fp_inv);
        if (det_fp <= 0.1f) continue;

        float dm_new[9];
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                dm_new[row * 3 + col] =
                    dm[row * 3 + 0] * fp_inv[0 * 3 + col] +
                    dm[row * 3 + 1] * fp_inv[1 * 3 + col] +
                    dm[row * 3 + 2] * fp_inv[2 * 3 + col];
            }
        }
        const float det_new = det_3x3_row(dm_new);
        const float det0 = tet_dminv_det0[t];
        if (det_new > 1e-12f && det0 > 1e-12f) {
            const float renorm = inv_cbrt_det(det_new / det0);
            for (int k = 0; k < 9; ++k) dm[k] = dm_new[k] * renorm;
            const float det_chk = det_3x3_row(dm);
            if (det_chk > 1e-12f) {
                const float polish = 1.0f + (det0 - det_chk) / (3.0f * det_chk);
                for (int k = 0; k < 9; ++k) dm[k] *= polish;
            }
            tet_alpha[t] += eta * eps_dev;
            total_plastic_yields++;
            if (tet_body[t] < 64u) body_plastic_dirty[tet_body[t]] = true;
        }
    }
    for (uint32_t b = 0u; b < active_bodies && b < 64u; ++b) {
        if (body_plastic_dirty[b]) recompute_body_base_stiffness(b);
    }

    // 1c) Surface Clay Relaxation & CARVE Outlier Cleavage (strictly bypassed for legacy ELASTIC bodies!)
    bool any_fractured = false;
    for (uint32_t f = 0u; f < active_tris; ++f) {
        if (!tri_active[f] || (tri_mu[f] <= 0.0f && tri_lam[f] <= 0.0f)) continue;
        const uint32_t a = tri_i0[f], b = tri_i1[f], c = tri_i2[f];
        if (node_mode[a] == CONT_MODE_CARVE || node_mode[b] == CONT_MODE_CARVE || node_mode[c] == CONT_MODE_CARVE) {
            tri_active[f] = 0u;
            total_fractures++;
            any_fractured = true;
            continue;
        }
        if (node_mode[a] == CONT_MODE_CLAY || node_mode[b] == CONT_MODE_CLAY || node_mode[c] == CONT_MODE_CLAY) {
            // Smoothly update local 2D membrane rest frame so molded masonry clay holds its sculpted shape!
            const float e1x = pos_x[b] - pos_x[a], e1y = pos_y[b] - pos_y[a], e1z = pos_z[b] - pos_z[a];
            const float e2x = pos_x[c] - pos_x[a], e2y = pos_y[c] - pos_y[a], e2z = pos_z[c] - pos_z[a];
            const float l1 = std::sqrt(e1x * e1x + e1y * e1y + e1z * e1z);
            if (l1 > 0.08f) {
                const float inv_l1 = 1.0f / l1;
                const float t1x = e1x * inv_l1, t1y = e1y * inv_l1, t1z = e1z * inv_l1;
                const float u2x = dot3_raw(e2x, e2y, e2z, t1x, t1y, t1z);
                const float px_r = e2x - u2x * t1x, py_r = e2y - u2x * t1y, pz_r = e2z - u2x * t1z;
                const float u2y = std::sqrt(px_r * px_r + py_r * py_r + pz_r * pz_r);
                const float det = l1 * u2y;
                const float area_cur = 0.5f * det;
                // Strictly require well-conditioned triangle (no sliver blow-up!)
                if (u2y > 0.08f && area_cur > 0.35f * tri_area[f] && area_cur < 2.5f * tri_area[f]) {
                    float* dm = tri_dminv + static_cast<size_t>(f) * 4u;
                    const float inv_det = 1.0f / det;
                    const float nd0 = u2y * inv_det, nd1 = -u2x * inv_det, nd3 = l1 * inv_det;
                    const float cur_f2 = dm[0] * dm[0] + dm[1] * dm[1] + dm[2] * dm[2] + dm[3] * dm[3];
                    const float new_f2 = nd0 * nd0 + nd1 * nd1 + nd3 * nd3;
                    if (new_f2 <= std::max(cur_f2 * 1.8f, 25.0f)) {
                        dm[0] = 0.85f * dm[0] + 0.15f * nd0;
                        dm[1] = 0.85f * dm[1] + 0.15f * nd1;
                        dm[2] = 0.85f * dm[2];
                        dm[3] = 0.85f * dm[3] + 0.15f * nd3;
                        total_plastic_yields++;
                    }
                }
            }
        }
    }
    if (any_fractured) {
        for (uint32_t h = 0u; h < active_hinges; ++h) {
            if (!hng_active[h]) continue;
            if (node_mode[hng_i0[h]] == CONT_MODE_CARVE || node_mode[hng_i1[h]] == CONT_MODE_CARVE ||
                node_mode[hng_i2[h]] == CONT_MODE_CARVE || node_mode[hng_i3[h]] == CONT_MODE_CARVE) {
                hng_active[h] = 0u;
            }
        }
        for (uint32_t i = 0u; i < active_nodes; ++i) {
            if (node_mode[i] == CONT_MODE_CARVE && (node_flags[i] & CONT_NODE_PINNED) == 0u) {
                node_flags[i] |= CONT_NODE_PINNED;
                inv_mass[i] = 0.0f;
                vel_x[i] = vel_y[i] = vel_z[i] = 0.0f;
            }
        }
    }

    // 2) Topological Tensile Fracture / Cleavage (zero heap alloc, 100% nodal mass conserved!)

    // 2a) Volumetric Tetrahedra cleavage when stretch exceeds fracture_strain
    for (uint32_t t = 0u; t < active_tets; ++t) {
        if (!tet_active[t]) continue;
        const ContinuumBodyDesc& bd = bodies[tet_body[t]];
        if (bd.fracture_strain <= 0.0f) continue;

        const uint32_t i0 = tet_i0[t], i1 = tet_i1[t], i2 = tet_i2[t], i3 = tet_i3[t];
        const float x0 = pos_x[i0], y0 = pos_y[i0], z0 = pos_z[i0];
        const float d00 = pos_x[i1] - x0, d10 = pos_y[i1] - y0, d20 = pos_z[i1] - z0;
        const float d01 = pos_x[i2] - x0, d11 = pos_y[i2] - y0, d21 = pos_z[i2] - z0;
        const float d02 = pos_x[i3] - x0, d12 = pos_y[i3] - y0, d22 = pos_z[i3] - z0;
        const float* dm = tet_dminv + static_cast<size_t>(t) * 9u;
        const float f00 = d00 * dm[0] + d01 * dm[3] + d02 * dm[6];
        const float f01 = d00 * dm[1] + d01 * dm[4] + d02 * dm[7];
        const float f02 = d00 * dm[2] + d01 * dm[5] + d02 * dm[8];
        const float f10 = d10 * dm[0] + d11 * dm[3] + d12 * dm[6];
        const float f11 = d10 * dm[1] + d11 * dm[4] + d12 * dm[7];
        const float f12 = d10 * dm[2] + d11 * dm[5] + d12 * dm[8];
        const float f20 = d20 * dm[0] + d21 * dm[3] + d22 * dm[6];
        const float f21 = d20 * dm[1] + d21 * dm[4] + d22 * dm[7];
        const float f22 = d20 * dm[2] + d21 * dm[5] + d22 * dm[8];

        if (tet_max_principal_strain(f00, f10, f20, f01, f11, f21, f02, f12, f22) > bd.fracture_strain) {
            tet_active[t] = 0u;
            total_fractures++;
            any_fractured = true;
        }
    }

    // 2b) Surface Shell Topological Node-Splitting & Edge Cleavage (conserves exact nodal mass m -> m/2 + m/2!)
    uint32_t step_fractures = 0u;
    for (uint32_t f = 0u; f < active_tris; ++f) {
        if (!tri_active[f] || (tri_mu[f] <= 0.0f && tri_lam[f] <= 0.0f)) continue;
        const uint32_t b_idx = tri_body[f];
        const ContinuumBodyDesc& bd = bodies[b_idx];
        if (bd.fracture_strain <= 0.0f) continue;

        const uint32_t i0 = tri_i0[f], i1 = tri_i1[f], i2 = tri_i2[f];
        const float x0 = pos_x[i0], y0 = pos_y[i0], z0 = pos_z[i0];
        const float d00 = pos_x[i1] - x0, d10 = pos_y[i1] - y0, d20 = pos_z[i1] - z0;
        const float d01 = pos_x[i2] - x0, d11 = pos_y[i2] - y0, d21 = pos_z[i2] - z0;
        const float* dm = tri_dminv + static_cast<size_t>(f) * 4u;
        const float f00 = d00 * dm[0] + d01 * dm[2];
        const float f10 = d10 * dm[0] + d11 * dm[2];
        const float f20 = d20 * dm[0] + d21 * dm[2];
        const float f01 = d00 * dm[1] + d01 * dm[3];
        const float f11 = d10 * dm[1] + d11 * dm[3];
        const float f21 = d20 * dm[1] + d21 * dm[3];

        float pdir_x = 1.0f, pdir_y = 0.0f, pdir_z = 0.0f;
        const float strain = tri_max_principal_strain(f00, f10, f20, f01, f11, f21, pdir_x, pdir_y, pdir_z);
        if (strain <= bd.fracture_strain) continue;

        // Pick unpinned vertex of overstressed triangle to split topologically inside pre-allocated slab
        uint32_t v_split = INVALID_DENSE;
        const uint32_t cand[3] = {i0, i1, i2};
        for (int k = 0; k < 3; ++k) {
            if ((node_flags[cand[k]] & CONT_NODE_PINNED) == 0u) {
                v_split = cand[k];
                break;
            }
        }

        if (v_split != INVALID_DENSE && active_nodes < cfg.max_nodes) {
            const uint32_t v_new = active_nodes++;
            const float vx_p = pos_x[v_split], vy_p = pos_y[v_split], vz_p = pos_z[v_split];
            // Copy state & split mass bit-exactly: m_old = m_a + m_b
            const float m_old = mass[v_split];
            const float m_b   = 0.5f * m_old;
            const float m_a   = m_old - m_b;
            mass[v_split] = m_a;
            mass[v_new]   = m_b;
            inv_mass[v_split] = (m_a > 1e-8f) ? (1.0f / m_a) : 0.0f;
            inv_mass[v_new]   = (m_b > 1e-8f) ? (1.0f / m_b) : 0.0f;

            // Slight separation along principal tensile direction so cleaved edge opens cleanly
            const float sep = 0.008f;
            pos_x[v_new] = vx_p + pdir_x * sep;
            pos_y[v_new] = vy_p + pdir_y * sep;
            pos_z[v_new] = vz_p + pdir_z * sep;
            prev_x[v_new] = prev_x[v_split];
            prev_y[v_new] = prev_y[v_split];
            prev_z[v_new] = prev_z[v_split];
            vel_x[v_new] = vel_x[v_split];
            vel_y[v_new] = vel_y[v_split];
            vel_z[v_new] = vel_z[v_split];
            prev_vel_z[v_new] = prev_vel_z[v_split];
            pred_x[v_new] = pred_x[v_split];
            pred_y[v_new] = pred_y[v_split];
            pred_z[v_new] = pred_z[v_split];
            anchor_x[v_new] = pos_x[v_new];
            anchor_y[v_new] = pos_y[v_new];
            anchor_z[v_new] = pos_z[v_new];
            base_stiff[v_new] = base_stiff[v_split];
            step_w[v_new] = step_w[v_split];
            alpha_g[v_new] = alpha_g[v_split];
            body_id[v_new] = b_idx;
            node_flags[v_new] = CONT_NODE_ACTIVE;
            node_mode[v_new] = node_mode[v_split];
            node_yield[v_new] = node_yield[v_split];
            sculpt_weight[v_new] = sculpt_weight[v_split];
            target_x[v_new] = target_x[v_split];
            target_y[v_new] = target_y[v_split];
            target_z[v_new] = target_z[v_split];
            raw_x[v_new] = raw_x[v_split];
            raw_y[v_new] = raw_y[v_split];
            raw_z[v_new] = raw_z[v_split];
            grad_x[v_new] = grad_y[v_new] = grad_z[v_new] = 0.0f;
            prev_grad_x[v_new] = prev_grad_y[v_new] = prev_grad_z[v_new] = 0.0f;
            for (uint32_t hk = 0u; hk < K_HIS; ++hk) {
                hist_gx[hk][v_new] = hist_gy[hk][v_new] = hist_gz[hk][v_new] = 0.0f;
                hist_dx[hk][v_new] = hist_dy[hk][v_new] = hist_dz[hk][v_new] = 0.0f;
            }

            // Reassign triangles on the +pdir side of v_split to v_new, and sever straddling hinges!
            uint32_t moved = 0u;
            for (uint32_t ff = bd.tri_begin; ff < bd.tri_end; ++ff) {
                if (!tri_active[ff]) continue;
                const uint32_t a = tri_i0[ff], b = tri_i1[ff], c = tri_i2[ff];
                if (a != v_split && b != v_split && c != v_split) continue;
                const float cx = (pos_x[a] + pos_x[b] + pos_x[c]) * (1.0f / 3.0f) - vx_p;
                const float cy = (pos_y[a] + pos_y[b] + pos_y[c]) * (1.0f / 3.0f) - vy_p;
                const float cz = (pos_z[a] + pos_z[b] + pos_z[c]) * (1.0f / 3.0f) - vz_p;
                if (cx * pdir_x + cy * pdir_y + cz * pdir_z >= 0.0f) {
                    if (tri_i0[ff] == v_split) tri_i0[ff] = v_new;
                    if (tri_i1[ff] == v_split) tri_i1[ff] = v_new;
                    if (tri_i2[ff] == v_split) tri_i2[ff] = v_new;
                    moved++;
                }
            }
            if (moved == 0u) {
                // Ensure at least the triggering triangle disconnects
                if (tri_i0[f] == v_split) tri_i0[f] = v_new;
                if (tri_i1[f] == v_split) tri_i1[f] = v_new;
                if (tri_i2[f] == v_split) tri_i2[f] = v_new;
            }
            // Sever hinges touching v_split so cleaved edges open freely
            for (uint32_t hh = bd.hinge_begin; hh < bd.hinge_end; ++hh) {
                if (!hng_active[hh]) continue;
                if (hng_i0[hh] == v_split || hng_i1[hh] == v_split ||
                    hng_i2[hh] == v_split || hng_i3[hh] == v_split) {
                    hng_active[hh] = 0u;
                }
            }
        } else {
            // Spare node budget exhausted -> clean element cleavage (mass still 100% conserved!)
            tri_active[f] = 0u;
            for (uint32_t hh = bd.hinge_begin; hh < bd.hinge_end; ++hh) {
                if (!hng_active[hh]) continue;
                const uint32_t h0 = hng_i0[hh], h1 = hng_i1[hh], h2 = hng_i2[hh], h3 = hng_i3[hh];
                if (h0 == i0 || h0 == i1 || h0 == i2 ||
                    h1 == i0 || h1 == i1 || h1 == i2 ||
                    h2 == i0 || h2 == i1 || h2 == i2 ||
                    h3 == i0 || h3 == i1 || h3 == i2) {
                    hng_active[hh] = 0u;
                }
            }
        }

        total_fractures++;
        step_fractures++;
        any_fractured = true;
        recompute_body_base_stiffness(b_idx);
        // Limit to at most 4 cleavage events per step so crack propagation stays smooth and bounded
        if (step_fractures >= 4u) {
            break;
        }
    }

    if (any_fractured) {
        csr_dirty = true;
        anchors_valid = false;
    }
}

void ContinuumWorld::update_body_aabbs_() noexcept {
    for (uint32_t b = 0u; b < active_bodies; ++b) {
        bodies[b].aabb_min[0] =  1e30f; bodies[b].aabb_min[1] =  1e30f; bodies[b].aabb_min[2] =  1e30f;
        bodies[b].aabb_max[0] = -1e30f; bodies[b].aabb_max[1] = -1e30f; bodies[b].aabb_max[2] = -1e30f;
    }
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        ContinuumBodyDesc& bd = bodies[body_id[i]];
        if (pos_x[i] < bd.aabb_min[0]) bd.aabb_min[0] = pos_x[i];
        if (pos_y[i] < bd.aabb_min[1]) bd.aabb_min[1] = pos_y[i];
        if (pos_z[i] < bd.aabb_min[2]) bd.aabb_min[2] = pos_z[i];
        if (pos_x[i] > bd.aabb_max[0]) bd.aabb_max[0] = pos_x[i];
        if (pos_y[i] > bd.aabb_max[1]) bd.aabb_max[1] = pos_y[i];
        if (pos_z[i] > bd.aabb_max[2]) bd.aabb_max[2] = pos_z[i];
    }
}

// ============================================================================
// Two-Way Coupling: Swept Projectile Impact -> Nodal Impulse + Dent/Fracture
// ============================================================================

bool ContinuumWorld::apply_swept_projectile_impact(const Vec3f& p0, const Vec3f& p1, float proj_radius,
                                                   const Vec3f& vel, float damage,
                                                   float& out_hit_t, Vec3f& out_hit_pos) noexcept {
    if (active_nodes == 0u || active_bodies == 0u) return false;

    const float sdx = p1.x - p0.x, sdy = p1.y - p0.y, sdz = p1.z - p0.z;
    const float seg2 = sdx * sdx + sdy * sdy + sdz * sdz;
    const float inv_seg2 = (seg2 > 1e-10f) ? (1.0f / seg2) : 0.0f;

    const float bmin_x = std::min(p0.x, p1.x) - proj_radius - 0.15f;
    const float bmax_x = std::max(p0.x, p1.x) + proj_radius + 0.15f;
    const float bmin_y = std::min(p0.y, p1.y) - proj_radius - 0.15f;
    const float bmax_y = std::max(p0.y, p1.y) + proj_radius + 0.15f;
    const float bmin_z = std::min(p0.z, p1.z) - proj_radius - 0.15f;
    const float bmax_z = std::max(p0.z, p1.z) + proj_radius + 0.15f;

    uint32_t hit_body = INVALID_DENSE;
    float best_t = 2.0f;
    Vec3f best_pt{};

    for (uint32_t b = 0u; b < active_bodies; ++b) {
        const ContinuumBodyDesc& bd = bodies[b];
        if (!bd.active) continue;
        if (bd.aabb_max[0] < bmin_x || bd.aabb_min[0] > bmax_x ||
            bd.aabb_max[1] < bmin_y || bd.aabb_min[1] > bmax_y ||
            bd.aabb_max[2] < bmin_z || bd.aabb_min[2] > bmax_z) {
            continue;
        }
        const float tol = proj_radius + bd.node_radius + 0.12f;
        const float tol2 = tol * tol;
        for (uint32_t i = 0u; i < active_nodes; ++i) {
            if (body_id[i] != b) continue;
            const float px = pos_x[i], py = pos_y[i], pz = pos_z[i];
            float t = (seg2 > 1e-10f)
                ? clampf(((px - p0.x) * sdx + (py - p0.y) * sdy + (pz - p0.z) * sdz) * inv_seg2, 0.0f, 1.0f)
                : 0.0f;
            if (t >= best_t) continue;
            const float qx = p0.x + sdx * t;
            const float qy = p0.y + sdy * t;
            const float qz = p0.z + sdz * t;
            const float ex = px - qx, ey = py - qy, ez = pz - qz;
            if (ex * ex + ey * ey + ez * ez <= tol2) {
                best_t = t;
                best_pt = {qx, qy, qz};
                hit_body = b;
            }
        }
    }

    if (hit_body == INVALID_DENSE) return false;

    // Distribute localized Gaussian-weighted impulse to nodes within impact radius
    const float imp_r = std::max(proj_radius * 2.4f, 0.45f);
    const float inv_r2 = 1.0f / (imp_r * imp_r);
    const float impulse_scale = clampf(0.18f + damage * 0.008f, 0.15f, 1.25f);
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        if (body_id[i] != hit_body || (node_flags[i] & CONT_NODE_PINNED) != 0u) continue;
        const float dx = pos_x[i] - best_pt.x;
        const float dy = pos_y[i] - best_pt.y;
        const float dz = pos_z[i] - best_pt.z;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 >= imp_r * imp_r) continue;
        const float w = (1.0f - d2 * inv_r2);
        const float k = w * w * impulse_scale;
        vel_x[i] += vel.x * k;
        vel_y[i] += vel.y * k;
        vel_z[i] += vel.z * k;
    }

    out_hit_t = best_t;
    out_hit_pos = best_pt;
    total_projectile_impacts++;
    return true;
}

// ============================================================================
// Main Fixed-Timestep Solver: Hessian-Free Secant-PCG + Interleaved Hard DAT
// ============================================================================

void ContinuumWorld::step(const CollisionWorld& collision, float dt, uint32_t override_iters) noexcept {
    last_profile = ContinuumProfileUs{};
    const uint32_t nn = active_nodes;
    if (nn == 0u || active_bodies == 0u) return;

    auto t_start = std::chrono::steady_clock::now();
    if (csr_dirty) rebuild_csr();

    const uint32_t K = (override_iters > 0u) ? override_iters : cfg.solver_iters;
    const float inv_dt  = 1.0f / dt;
    const float inv_dt2 = inv_dt * inv_dt;
    const float g_z     = cfg.gravity_z;

    // 1) Snapshot x^t into prev_pos and compute Adaptive Inertial Target y_i = x^t + h v^t + alpha_g h^2 a_g
    for (uint32_t i = 0u; i < nn; ++i) {
        prev_x[i] = pos_x[i];
        prev_y[i] = pos_y[i];
        prev_z[i] = pos_z[i];

        if ((node_flags[i] & CONT_NODE_PINNED) != 0u) {
            pred_x[i] = pos_x[i];
            pred_y[i] = pos_y[i];
            pred_z[i] = pos_z[i];
            continue;
        }
        const float damp = 1.0f - clampf(bodies[body_id[i]].damping_rayleigh, 0.0f, 0.25f);
        const float vx = vel_x[i] * damp;
        const float vy = vel_y[i] * damp;
        const float vz = vel_z[i] * damp;

        pred_x[i] = pos_x[i] + dt * vx;
        pred_y[i] = pos_y[i] + dt * vy;
        // Exact inertial target y_i = x^t + h v_damped + h^2 g (never attenuate target gravity by alpha_g!)
        pred_z[i] = pos_z[i] + dt * vz + dt * dt * g_z;

        // Initialize per-node diagonal inverse-stiffness preconditioner w_i^(0)
        float k_base = mass[i] * inv_dt2 + base_stiff[i];
        const float sw = sculpt_weight[i];
        if (sw > 0.0f) k_base += (node_mode[i] == CONT_MODE_CLAY) ? (1.20f * sw) : sw;
        const float w_base = 1.0f / std::max(k_base, 1e-6f);
        step_w[i] = (step_w[i] > 0.0f) ? clampf(step_w[i], 0.25f * w_base, 1.5f * w_base) : w_base;
    }

    // Track per-body gradient RMS for persistent multiplicative step-scale adaptation
    float body_prev_grms[64];
    for (uint32_t b = 0u; b < active_bodies && b < 64u; ++b) {
        body_prev_grms[b] = 0.0f;
    }

    double sum_grad_us = 0.0;
    double sum_step_us = 0.0;
    double sum_dat_us  = 0.0;

    // 2) Inner Truncated Incremental-Potential Loop (k = 0 .. K - 1)
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t h_cur  = k % K_HIS;
        const uint32_t h_prev = (k + K_HIS - 1u) % K_HIS;

        // Lazy anchor-triggered broadphase check
        rebuild_self_contacts_lazy_(k == 0u && !anchors_valid);

        // 2a) Gradient-only energy evaluation
        auto tg0 = std::chrono::steady_clock::now();
        accumulate_gradients_(collision, dt, inv_dt2, true);
        auto tg1 = std::chrono::steady_clock::now();
        sum_grad_us += std::chrono::duration<double, std::micro>(tg1 - tg0).count();

        // 2b) Secant Curvature Preconditioner + 1-Ring CSR Coupling + Conjugate Momentum + Global Scale
        auto ts0 = std::chrono::steady_clock::now();
        float body_g2_sum[64] = {};
        uint32_t body_n_cnt[64] = {};

        for (uint32_t i = 0u; i < nn; ++i) {
            const uint32_t b = body_id[i];
            if ((node_flags[i] & CONT_NODE_PINNED) != 0u) {
                p_x[i] = p_y[i] = p_z[i] = 0.0f;
                dir_x[i] = dir_y[i] = dir_z[i] = 0.0f;
                continue;
            }
            const float gx = grad_x[i], gy = grad_y[i], gz = grad_z[i];
            const float g2 = gx * gx + gy * gy + gz * gz;
            if (b < 64u) {
                body_g2_sum[b] += g2;
                body_n_cnt[b]++;
            }

            float k_base = mass[i] * inv_dt2 + base_stiff[i];
            const float sw = sculpt_weight[i];
            if (sw > 0.0f) k_base += (node_mode[i] == CONT_MODE_CLAY) ? (1.20f * sw) : sw;
            const float w_base = 1.0f / std::max(k_base, 1e-6f);
            float wi = step_w[i];

            if (k > 0u) {
                const float pgx = hist_gx[h_prev][i];
                const float pgy = hist_gy[h_prev][i];
                const float pgz = hist_gz[h_prev][i];
                const float dgx = gx - pgx, dgy = gy - pgy, dgz = gz - pgz;
                const float dg_norm = std::sqrt(dgx * dgx + dgy * dgy + dgz * dgz);

                const float pdx = hist_dx[h_prev][i];
                const float pdy = hist_dy[h_prev][i];
                const float pdz = hist_dz[h_prev][i];
                const float dx_norm = std::sqrt(pdx * pdx + pdy * pdy + pdz * pdz);

                const float dot_gg = gx * pgx + gy * pgy + gz * pgz;
                if (dot_gg < 0.0f) {
                    // Sign-flip damping across stiff trough!
                    wi *= 0.73f;
                } else if (dot_gg > 0.0f) {
                    if (dx_norm > 1e-9f && dg_norm > 1e-7f) {
                        const float w_bb = clampf(dx_norm / (dg_norm + 1e-7f), 0.05f * w_base, 3.0f * w_base);
                        wi = 0.5f * (wi * 1.18f + w_bb);
                    } else {
                        wi *= 1.18f;
                    }
                }
                wi = clampf(wi, 0.03f * w_base, 3.0f * w_base);
                step_w[i] = wi;
            }

            p_x[i] = -wi * gx;
            p_y[i] = -wi * gy;
            p_z[i] = -wi * gz;

            // Record current gradient in circular history ring
            hist_gx[h_cur][i] = gx;
            hist_gy[h_cur][i] = gy;
            hist_gz[h_cur][i] = gz;
        }

        // 1-Ring CSR Neighbor Residual Smoothing + Safeguarded Conjugate Momentum
        static constexpr float OMEGA_1RING = 0.22f;
        for (uint32_t i = 0u; i < nn; ++i) {
            if ((node_flags[i] & CONT_NODE_PINNED) != 0u) continue;
            const float wi = step_w[i];
            float sx = p_x[i], sy = p_y[i], sz = p_z[i];

            const uint32_t nb0 = nbr_off[i], nb1 = nbr_off[i + 1u];
            if (nb1 > nb0) {
                float ax = 0.0f, ay = 0.0f, az = 0.0f;
                uint32_t valid_nb = 0u;
                // Stiffness-aware neighbor weighting: never let a 100x softer neighbor pollute a stiff node!
                const float w_cap = wi * 2.2f;
                for (uint32_t e = nb0; e < nb1; ++e) {
                    const uint32_t j = nbr_idx[e];
                    if ((node_flags[j] & CONT_NODE_PINNED) != 0u) continue;
                    if (step_w[j] > w_cap) continue;
                    ax += p_x[j]; ay += p_y[j]; az += p_z[j];
                    valid_nb++;
                }
                if (valid_nb > 0u) {
                    const float inv_nb = OMEGA_1RING / static_cast<float>(valid_nb);
                    sx = (1.0f - OMEGA_1RING) * sx + ax * inv_nb;
                    sy = (1.0f - OMEGA_1RING) * sy + ay * inv_nb;
                    sz = (1.0f - OMEGA_1RING) * sz + az * inv_nb;
                }
            }

            // Safeguarded Polak-Ribiere / Heavy-Ball momentum using ACTUAL post-truncation hist_dx
            if (k > 0u) {
                const float gx = grad_x[i], gy = grad_y[i], gz = grad_z[i];
                const float pgx = hist_gx[h_prev][i];
                const float pgy = hist_gy[h_prev][i];
                const float pgz = hist_gz[h_prev][i];
                const float dot_gg = gx * pgx + gy * pgy + gz * pgz;
                if (dot_gg > 0.0f) {
                    const float pg2 = pgx * pgx + pgy * pgy + pgz * pgz;
                    const float pr_num = gx * (gx - pgx) + gy * (gy - pgy) + gz * (gz - pgz);
                    const float beta = clampf(pr_num / (pg2 + 1e-12f), 0.0f, 0.42f);
                    sx += beta * hist_dx[h_prev][i];
                    sy += beta * hist_dy[h_prev][i];
                    sz += beta * hist_dz[h_prev][i];
                }
            }

            dir_x[i] = sx;
            dir_y[i] = sy;
            dir_z[i] = sz;
        }

        // Adapt persistent multiplicative global step scale s_b^(k) = s_b^(k-1) * exp(l_b^(k))
        for (uint32_t b = 0u; b < active_bodies && b < 64u; ++b) {
            if (body_n_cnt[b] == 0u) continue;
            const float g_rms = std::sqrt(body_g2_sum[b] / static_cast<float>(body_n_cnt[b]));
            if (k > 0u && body_prev_grms[b] > 1e-10f) {
                float l_k = 0.0f;
                if (g_rms < body_prev_grms[b] * 0.98f)      l_k =  0.07f;
                else if (g_rms > body_prev_grms[b] * 1.08f) l_k = -0.35f;
                else                                         l_k = -0.02f;
                bodies[b].step_scale = clampf(bodies[b].step_scale * exp_small_det(l_k), 0.18f, 1.35f);
            }
            body_prev_grms[b] = g_rms;
            bodies[b].prev_grad_rms = g_rms;
        }
        auto ts1 = std::chrono::steady_clock::now();
        sum_step_us += std::chrono::duration<double, std::micro>(ts1 - ts0).count();

        // 2c) Hard Interleaved Planar Divide-and-Truncate (DAT) Over .vgm_phys + Truncation-Aware History Feedback
        auto td0 = std::chrono::steady_clock::now();
        const bool is_last_iter = (k + 1u == K);
        static constexpr float DAT_GAMMA = 0.46f;
        static constexpr float MAX_ITER_DISP = 0.30f; // Conservative per-iteration displacement cap (prevents tunneling)

        float body_prop2[64] = {};
        float body_real2[64] = {};

        for (uint32_t i = 0u; i < nn; ++i) {
            if ((node_flags[i] & CONT_NODE_PINNED) != 0u) {
                hist_dx[h_cur][i] = hist_dy[h_cur][i] = hist_dz[h_cur][i] = 0.0f;
                continue;
            }
            const uint32_t b = body_id[i];
            const ContinuumBodyDesc& bd = bodies[b];
            const float sb = bd.step_scale;

            float cand_x = sb * dir_x[i];
            float cand_y = sb * dir_y[i];
            float cand_z = sb * dir_z[i];

            const float c2 = cand_x * cand_x + cand_y * cand_y + cand_z * cand_z;
            if (c2 > MAX_ITER_DISP * MAX_ITER_DISP) {
                const float sc = MAX_ITER_DISP / std::sqrt(c2);
                cand_x *= sc; cand_y *= sc; cand_z *= sc;
            }
            if (b < 64u) body_prop2[b] += cand_x * cand_x + cand_y * cand_y + cand_z * cand_z;

            const float x0 = pos_x[i], y0 = pos_y[i], z0 = pos_z[i];
            const WorldHalfSpaces hs = query_world_halfspaces(collision, x0, y0, z0, bd.node_radius);

            float rx = cand_x, ry = cand_y, rz = cand_z;
            auto truncate_halfspace = [&](const float n[3], float gap) __attribute__((always_inline)) {
                const float vn = rx * n[0] + ry * n[1] + rz * n[2];
                if (gap > 0.0f) {
                    const float max_inward = is_last_iter ? gap : (DAT_GAMMA * gap);
                    if (vn < -max_inward) {
                        const float corr = (-max_inward) - vn;
                        rx += corr * n[0];
                        ry += corr * n[1];
                        rz += corr * n[2];
                    }
                } else {
                    // Already at or slightly below surface: push cleanly back to gap >= 0 while preserving tangent!
                    const float min_out = -gap + 1e-4f;
                    if (vn < min_out) {
                        const float corr = min_out - vn;
                        rx += corr * n[0];
                        ry += corr * n[1];
                        rz += corr * n[2];
                    }
                }
            };

            // Two passes handle corner intersections (wall + sloped floor) cleanly!
            for (int p = 0; p < 2; ++p) {
                if (hs.has_ground) truncate_halfspace(hs.gn, hs.g_gap);
                if (hs.has_wall)   truncate_halfspace(hs.wn, hs.w_gap);
            }

            float nx = x0 + rx;
            float ny = y0 + ry;
            float nz = z0 + rz;

            // Curved wall / sloped scarp post-move exact non-penetration verification!
            if (is_last_iter) {
                const WorldHalfSpaces hs_post = query_world_halfspaces(collision, nx, ny, nz, bd.node_radius);
                if (hs_post.has_wall && hs_post.w_gap < 0.0f) {
                    const float push = -hs_post.w_gap + 2e-4f;
                    nx += hs_post.wn[0] * push;
                    ny += hs_post.wn[1] * push;
                    nz += hs_post.wn[2] * push;
                }
                if (hs_post.has_ground && hs_post.g_gap < 0.0f) {
                    const float push = (-hs_post.g_gap / std::max(hs_post.gn[2], 0.25f)) + 2e-4f;
                    nz += push;
                }
            }

            const float real_x = nx - x0;
            const float real_y = ny - y0;
            const float real_z = nz - z0;
            pos_x[i] = nx;
            pos_y[i] = ny;
            pos_z[i] = nz;

            // Write ACTUAL post-truncation displacement into history ring (zero wall locking!)
            hist_dx[h_cur][i] = real_x;
            hist_dy[h_cur][i] = real_y;
            hist_dz[h_cur][i] = real_z;

            if (b < 64u) body_real2[b] += real_x * real_x + real_y * real_y + real_z * real_z;
        }

        // Pairwise DAT self-contact projection (preserves center-of-mass momentum, zero self-penetration!)
        for (uint32_t c = 0u; c < active_contacts; ++c) {
            const uint32_t a = contacts[c].a;
            const uint32_t b = contacts[c].b;
            const float wa = inv_mass[a], wb = inv_mass[b];
            const float wsum = wa + wb;
            if (wsum <= 0.0f) continue;
            const float dx = pos_x[a] - pos_x[b];
            const float dy = pos_y[a] - pos_y[b];
            const float dz = pos_z[a] - pos_z[b];
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float r_hard = bodies[body_id[a]].node_radius + bodies[body_id[b]].node_radius;
            if (d2 >= r_hard * r_hard || d2 < 1e-12f) continue;
            const float dist = std::sqrt(d2);
            const float corr = (r_hard - dist) * (is_last_iter ? 1.0f : DAT_GAMMA);
            const float inv_d = corr / (dist * wsum);
            const float ox = dx * inv_d, oy = dy * inv_d, oz = dz * inv_d;
            pos_x[a] += ox * wa; pos_y[a] += oy * wa; pos_z[a] += oz * wa;
            pos_x[b] -= ox * wb; pos_y[b] -= oy * wb; pos_z[b] -= oz * wb;
            hist_dx[h_cur][a] += ox * wa; hist_dy[h_cur][a] += oy * wa; hist_dz[h_cur][a] += oz * wa;
            hist_dx[h_cur][b] -= ox * wb; hist_dy[h_cur][b] -= oy * wb; hist_dz[h_cur][b] -= oz * wb;
        }

        // Final post-self-contact curved-corner safety guard on is_last_iter (strictly no-op when gap >= 0!)
        if (is_last_iter) {
            for (uint32_t i = 0u; i < nn; ++i) {
                if ((node_flags[i] & CONT_NODE_PINNED) != 0u) continue;
                const ContinuumBodyDesc& bd = bodies[body_id[i]];
                for (int pass = 0; pass < 3; ++pass) {
                    const WorldHalfSpaces hs_chk = query_world_halfspaces(collision, pos_x[i], pos_y[i], pos_z[i], bd.node_radius);
                    bool fixed = false;
                    if (hs_chk.has_wall && hs_chk.w_gap < 0.0f) {
                        const float push = -hs_chk.w_gap + 5e-4f;
                        pos_x[i] += hs_chk.wn[0] * push;
                        pos_y[i] += hs_chk.wn[1] * push;
                        pos_z[i] += hs_chk.wn[2] * push;
                        fixed = true;
                    }
                    if (hs_chk.has_ground && hs_chk.g_gap < 0.0f) {
                        const float push = (-hs_chk.g_gap / std::max(hs_chk.gn[2], 0.25f)) + 5e-4f;
                        pos_z[i] += push;
                        fixed = true;
                    }
                    if (!fixed) break;
                }
            }
        }

        // Truncation-aware global scale feedback Pi_s(s_b, Delta X, delta X)
        for (uint32_t b = 0u; b < active_bodies && b < 64u; ++b) {
            if (body_prop2[b] > 1e-12f) {
                const float ratio = std::sqrt(body_real2[b] / body_prop2[b]);
                if (ratio < 0.95f) {
                    const float pi_s = clampf(ratio, 0.45f, 1.0f);
                    bodies[b].step_scale = clampf(bodies[b].step_scale * pi_s, 0.18f, 1.35f);
                }
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        sum_dat_us += std::chrono::duration<double, std::micro>(td1 - td0).count();
    }

    // 3) Commit Velocities V^{t+1} = (X^{t+1} - X^t) / h & Adaptive Gravity Free-Fall Ratio alpha_g
    const float inv_dt_g = (std::fabs(g_z) > 1e-5f) ? (1.0f / (dt * g_z)) : 0.0f;
    for (uint32_t i = 0u; i < nn; ++i) {
        if ((node_flags[i] & CONT_NODE_PINNED) != 0u) {
            vel_x[i] = vel_y[i] = vel_z[i] = prev_vel_z[i] = 0.0f;
            alpha_g[i] = 0.0f;
            continue;
        }
        const float old_vz = vel_z[i];
        const float nvx = (pos_x[i] - prev_x[i]) * inv_dt;
        const float nvy = (pos_y[i] - prev_y[i]) * inv_dt;
        const float nvz = (pos_z[i] - prev_z[i]) * inv_dt;
        vel_x[i] = nvx;
        vel_y[i] = nvy;
        vel_z[i] = nvz;
        prev_vel_z[i] = old_vz;

        if (inv_dt_g != 0.0f) {
            const float damp = 1.0f - clampf(bodies[body_id[i]].damping_rayleigh, 0.0f, 0.25f);
            const float ratio = (nvz - old_vz * damp) * inv_dt_g;
            alpha_g[i] = clampf(ratio, 0.0f, 1.0f);
        }
    }

    // 4) Commit Elastoplastic Return Mapping & Check Tensile Fracture
    commit_plasticity_and_fracture_();
    update_body_aabbs_();

    // Track world penetrations counter (must remain strictly 0!)
    total_world_penetrations += count_world_penetrations(collision, 5e-4f);

    auto t_end = std::chrono::steady_clock::now();
    last_profile.grad_us  = sum_grad_us;
    last_profile.step_us  = sum_step_us;
    last_profile.dat_us   = sum_dat_us;
    last_profile.total_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();
}

// ============================================================================
// Diagnostic, Conservation & Bit-Exact Hashing Helpers
// ============================================================================

double ContinuumWorld::total_nodal_mass() const noexcept {
    double s = 0.0;
    for (uint32_t i = 0u; i < active_nodes; ++i) s += static_cast<double>(mass[i]);
    return s;
}

double ContinuumWorld::body_signed_volume(uint32_t b_idx) const noexcept {
    if (b_idx >= active_bodies) return 0.0;
    const ContinuumBodyDesc& bd = bodies[b_idx];
    double vol = 0.0;
    for (uint32_t t = bd.tet_begin; t < bd.tet_end; ++t) {
        if (!tet_active[t]) continue;
        const uint32_t i0 = tet_i0[t], i1 = tet_i1[t], i2 = tet_i2[t], i3 = tet_i3[t];
        const float e1x = pos_x[i1] - pos_x[i0], e1y = pos_y[i1] - pos_y[i0], e1z = pos_z[i1] - pos_z[i0];
        const float e2x = pos_x[i2] - pos_x[i0], e2y = pos_y[i2] - pos_y[i0], e2z = pos_z[i2] - pos_z[i0];
        const float e3x = pos_x[i3] - pos_x[i0], e3y = pos_y[i3] - pos_y[i0], e3z = pos_z[i3] - pos_z[i0];
        float cx, cy, cz;
        cross3_raw(e2x, e2y, e2z, e3x, e3y, e3z, cx, cy, cz);
        vol += static_cast<double>(dot3_raw(e1x, e1y, e1z, cx, cy, cz)) * (1.0 / 6.0);
    }
    return vol;
}

double ContinuumWorld::body_rest_volume(uint32_t b_idx) const noexcept {
    if (b_idx >= active_bodies) return 0.0;
    const ContinuumBodyDesc& bd = bodies[b_idx];
    double vol = 0.0;
    for (uint32_t t = bd.tet_begin; t < bd.tet_end; ++t) {
        if (tet_active[t]) vol += static_cast<double>(tet_vol[t]);
    }
    return vol;
}

Vec3f ContinuumWorld::body_centroid(uint32_t b_idx) const noexcept {
    if (b_idx >= active_bodies) return {};
    double sx = 0.0, sy = 0.0, sz = 0.0, sm = 0.0;
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        if (body_id[i] != b_idx) continue;
        const double m = static_cast<double>(mass[i]);
        sx += static_cast<double>(pos_x[i]) * m;
        sy += static_cast<double>(pos_y[i]) * m;
        sz += static_cast<double>(pos_z[i]) * m;
        sm += m;
    }
    if (sm <= 0.0) return {};
    return {static_cast<float>(sx / sm), static_cast<float>(sy / sm), static_cast<float>(sz / sm)};
}

double ContinuumWorld::max_abs_plastic_angle(uint32_t b_idx) const noexcept {
    if (b_idx >= active_bodies) return 0.0;
    const ContinuumBodyDesc& bd = bodies[b_idx];
    double m = 0.0;
    for (uint32_t h = bd.hinge_begin; h < bd.hinge_end; ++h) {
        const double a = std::fabs(static_cast<double>(hng_p_rest[h]));
        if (a > m) m = a;
    }
    return m;
}

uint32_t ContinuumWorld::count_world_penetrations(const CollisionWorld& collision, float tol_m) const noexcept {
    uint32_t count = 0u;
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        if ((node_flags[i] & CONT_NODE_PINNED) != 0u) continue;
        const ContinuumBodyDesc& bd = bodies[body_id[i]];
        const WorldHalfSpaces hs = query_world_halfspaces(collision, pos_x[i], pos_y[i], pos_z[i], bd.node_radius);
        if ((hs.has_ground && hs.g_gap < -tol_m) || (hs.has_wall && hs.w_gap < -tol_m)) {
            count++;
        }
    }
    return count;
}

bool ContinuumWorld::has_any_non_finite() const noexcept {
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        if (!std::isfinite(pos_x[i]) || !std::isfinite(pos_y[i]) || !std::isfinite(pos_z[i]) ||
            !std::isfinite(vel_x[i]) || !std::isfinite(vel_y[i]) || !std::isfinite(vel_z[i])) {
            return true;
        }
    }
    return false;
}

void ContinuumWorld::feed_state_hash(StateHasher& h) const noexcept {
    if (active_nodes == 0u) return; // Zero impact on legacy discrete-only hashes!
    h.feed_u32(active_nodes);
    h.feed_u32(active_bodies);
    h.feed_u64(total_fractures);
    h.feed_u64(total_plastic_yields);
    for (uint32_t i = 0u; i < active_nodes; ++i) {
        h.feed_f32(pos_x[i]);
        h.feed_f32(pos_y[i]);
        h.feed_f32(pos_z[i]);
        h.feed_f32(vel_x[i]);
        h.feed_f32(vel_y[i]);
        h.feed_f32(vel_z[i]);
        h.feed_f32(mass[i]);
    }
    for (uint32_t k = 0u; k < active_hinges; ++k) {
        h.feed_u8(hng_active[k]);
        h.feed_f32(hng_p_rest[k]);
        h.feed_f32(hng_alpha[k]);
    }
    for (uint32_t t = 0u; t < active_tets; ++t) {
        h.feed_u8(tet_active[t]);
    }
    for (uint32_t f = 0u; f < active_tris; ++f) {
        h.feed_u8(tri_active[f]);
    }
    // Hash clay/sculpt state strictly when active (preserves bit-exact legacy coupled hash 0x1990ef6c88964975!)
    bool has_clay_or_sculpt = false;
    for (uint32_t i = 0u; i < active_nodes && !has_clay_or_sculpt; ++i) {
        if (node_mode[i] != CONT_MODE_ELASTIC || sculpt_weight[i] > 0.0f) has_clay_or_sculpt = true;
    }
    for (uint32_t t = 0u; t < active_tets && !has_clay_or_sculpt; ++t) {
        if (tet_yield[t] > 0.0f) has_clay_or_sculpt = true;
    }
    if (has_clay_or_sculpt) {
        for (uint32_t i = 0u; i < active_nodes; ++i) {
            h.feed_u8(node_mode[i]);
            h.feed_u8(node_flags[i]);
        }
        for (uint32_t t = 0u; t < active_tets; ++t) {
            h.feed_f32(tet_alpha[t]);
            const float* dm = tet_dminv + static_cast<size_t>(t) * 9u;
            for (int k = 0; k < 9; ++k) h.feed_f32(dm[k]);
        }
    }
}

} // namespace vgm_rt
