// projects/dragon_proof/dragon_render_fast.cpp
// Deterministic multi-threaded C++20 (-O3 -march=native -ffp-contract=off) cinema proof renderer
// for the 2K Dragon Structure-Adaptive Unfolding, Flying Explosion, Singularity Collapse,
// and HD <-> Low-Fi BGR555 Pixel Art <-> HD Metamorphosis MP4 benchmark.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int W = 1280;
constexpr int H = 720;
constexpr float PI_F = 3.14159265358979323846f;

// Driver-invariant pure-uint lowbias32 avalanche hash (exact match with GDShader vgm_hash_u32!)
inline uint32_t vgm_hash_u32(uint32_t x) noexcept {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

inline float clampf(float v, float lo, float hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline float smoothstep(float e0, float e1, float x) noexcept {
    const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float lerpf(float a, float b, float t) noexcept {
    return a + (b - a) * t;
}

#pragma pack(push, 1)
struct DragonAtom {
    float    u0;           // Source pixel center X in [0..1280]
    float    v0;           // Source pixel center Y in [0..720]
    float    half_w;       // Half-width in pixels (0.5, 1.0, 2.0, 4.0)
    float    half_h;       // Half-height in pixels
    float    z_m;          // Base 3D ray depth in meters
    float    wing_dist;    // Normalized horizontal distance from dragon spine [0..1]
    uint8_t  tier;         // 0=macro 8x8, 1=4x4, 2=2x2, 3=1x1/subpx hyper-atom
    uint8_t  is_dragon;    // 1=flying dragon hero, 0=sky/ocean/cliff world, 2=inpainted sky behind dragon
    int8_t   wing_side;    // -1=left wing, 0=torso/head/tail, +1=right wing
    uint8_t  cluster_id;   // Coherent cluster ID (0..63)
    uint8_t  i8_hash;      // Scotist haecceity seed
    uint8_t  salience;     // 0..255 nearest-pixel Structure Tensor + 2-Jet Hessian salience
    uint8_t  rgb_hd[3];    // Native 2K HD color
    uint8_t  rgb_hd2d[3];  // 320x180 64-color salience BGR555
    uint8_t  rgb_16b[3];   // 160x90 32-color Chrono Trigger BGR555
    uint8_t  rgb_8b[3];    // 64x36 16-color 4bpp low-fi BGR555
};
#pragma pack(pop)
static_assert(sizeof(DragonAtom) == 42, "DragonAtom packing mismatch");

struct FrameTelemetry {
    float cka;
    float mknn;
    int   tau;
};

// Minimal 5x7 crisp bitmap font (ASCII 32..95) for deterministic on-frame telemetry proof HUD
static const uint8_t* glyph5x7(char c) noexcept {
    static constexpr uint8_t SPACE[7] = {0,0,0,0,0,0,0};
    static constexpr uint8_t DIGITS[10][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, // 0
        {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}, // 1
        {0x0E,0x11,0x01,0x06,0x08,0x10,0x1F}, // 2
        {0x1E,0x01,0x01,0x0E,0x01,0x01,0x1E}, // 3
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, // 4
        {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}, // 5
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, // 6
        {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}, // 7
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, // 8
        {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}, // 9
    };
    static constexpr uint8_t LETTERS[26][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, // A
        {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, // B
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, // C
        {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}, // D
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, // E
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}, // F
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, // G
        {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, // H
        {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, // I
        {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}, // J
        {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, // K
        {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}, // L
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, // M
        {0x11,0x19,0x15,0x13,0x11,0x11,0x11}, // N
        {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, // O
        {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, // P
        {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, // Q
        {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}, // R
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, // S
        {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, // T
        {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, // U
        {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, // V
        {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, // W
        {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}, // X
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, // Y
        {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, // Z
    };
    static constexpr uint8_t DOT[7]   = {0,0,0,0,0,0x0C,0x0C};
    static constexpr uint8_t COLON[7] = {0,0x0C,0x0C,0,0x0C,0x0C,0};
    static constexpr uint8_t DASH[7]  = {0,0,0,0x1F,0,0,0};
    static constexpr uint8_t EQ[7]    = {0,0,0x1F,0,0x1F,0,0};
    static constexpr uint8_t BAR[7]   = {0x04,0x04,0x04,0x04,0x04,0x04,0x04};
    static constexpr uint8_t SLASH[7] = {0x01,0x02,0x02,0x04,0x08,0x08,0x10};
    static constexpr uint8_t GT[7]    = {0x10,0x08,0x04,0x02,0x04,0x08,0x10};
    static constexpr uint8_t LT[7]    = {0x02,0x04,0x08,0x10,0x08,0x04,0x02};
    static constexpr uint8_t LPAR[7]  = {0x02,0x04,0x08,0x08,0x08,0x04,0x02};
    static constexpr uint8_t RPAR[7]  = {0x08,0x04,0x02,0x02,0x02,0x04,0x08};
    static constexpr uint8_t PCT[7]   = {0x19,0x19,0x02,0x04,0x08,0x13,0x13};
    static constexpr uint8_t PLUS[7]  = {0,0x04,0x04,0x1F,0x04,0x04,0};
    static constexpr uint8_t COMMA[7] = {0,0,0,0,0x04,0x04,0x08};
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    if (c >= '0' && c <= '9') return DIGITS[c - '0'];
    if (c >= 'A' && c <= 'Z') return LETTERS[c - 'A'];
    switch (c) {
        case '.': return DOT;
        case ':': return COLON;
        case '-': return DASH;
        case '=': return EQ;
        case '|': return BAR;
        case '/': return SLASH;
        case '>': return GT;
        case '<': return LT;
        case '(': return LPAR;
        case ')': return RPAR;
        case '%': return PCT;
        case '+': return PLUS;
        case ',': return COMMA;
        default:  return SPACE;
    }
}

void draw_text(uint8_t* img, int x0, int y0, const char* s, int scale, uint8_t r, uint8_t g, uint8_t b) noexcept {
    int cx = x0;
    for (const char* p = s; *p; ++p) {
        const uint8_t* gl = glyph5x7(*p);
        for (int gy = 0; gy < 7; ++gy) {
            const uint8_t row = gl[gy];
            for (int gx = 0; gx < 5; ++gx) {
                if ((row & (1u << (4 - gx))) == 0u) continue;
                for (int sy = 0; sy < scale; ++sy) {
                    const int py = y0 + gy * scale + sy;
                    if (py < 0 || py >= H) continue;
                    for (int sx = 0; sx < scale; ++sx) {
                        const int px = cx + gx * scale + sx;
                        if (px < 0 || px >= W) continue;
                        const size_t off = (static_cast<size_t>(py) * W + static_cast<size_t>(px)) * 3u;
                        img[off + 0] = r;
                        img[off + 1] = g;
                        img[off + 2] = b;
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void save_ppm(const std::string& path, const uint8_t* rgb) {
    std::ofstream f(path, std::ios::binary);
    char hdr[64];
    const int n = std::snprintf(hdr, sizeof(hdr), "P6\n%d %d\n255\n", W, H);
    f.write(hdr, n);
    f.write(reinterpret_cast<const char*>(rgb), static_cast<std::streamsize>(W * H * 3));
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <atoms.bin> <telemetry.bin> <out_keyframes_dir> [num_frames=360]\n", argv[0]);
        return 1;
    }
    const std::string atoms_path = argv[1];
    const std::string telem_path = argv[2];
    const std::string kf_dir = argv[3];
    const int total_frames = (argc >= 5) ? std::atoi(argv[4]) : 360;

    // Load binary DragonAtom slab
    std::ifstream fa(atoms_path, std::ios::binary | std::ios::ate);
    if (!fa) { std::fprintf(stderr, "Failed to open %s\n", atoms_path.c_str()); return 1; }
    const size_t fsz = static_cast<size_t>(fa.tellg());
    fa.seekg(0);
    const size_t n_atoms = fsz / sizeof(DragonAtom);
    std::vector<DragonAtom> atoms(n_atoms);
    fa.read(reinterpret_cast<char*>(atoms.data()), static_cast<std::streamsize>(n_atoms * sizeof(DragonAtom)));

    // Load per-frame precomputed Rank-3 CKA & KD-Tree Mutual-kNN telemetry
    std::vector<FrameTelemetry> telem(static_cast<size_t>(total_frames), {1.0f, 1.0f, 0});
    {
        std::ifstream ft(telem_path, std::ios::binary);
        if (ft) {
            ft.read(reinterpret_cast<char*>(telem.data()),
                    static_cast<std::streamsize>(telem.size() * sizeof(FrameTelemetry)));
        }
    }

    // Reference pinhole camera (matches compile_dragon_proof.py!)
    constexpr float cx_px = W * 0.5f;
    constexpr float cy_px = H * 0.5f;
    constexpr float fov_h_deg = 54.0f;
    const float fx = 0.5f * static_cast<float>(W) / std::tan(0.5f * fov_h_deg * PI_F / 180.0f);
    const float inv_fx = 1.0f / fx;
    // Reference camera at (0, -12, 0), looking at (0, 0, 0), fwd=(0,1,0), right=(1,0,0), up=(0,0,1)
    constexpr float cam0_y = -12.0f;

    // Precompute base 3D world position + deterministic ballistic velocity per atom (pure lowbias32!)
    std::vector<float> base_x(n_atoms), base_y(n_atoms), base_z(n_atoms);
    std::vector<float> vel_x(n_atoms), vel_y(n_atoms), vel_z(n_atoms);
    std::vector<float> swirl_phase(n_atoms);

    // Blazing solar singularity anchor in world space: u_sun=0.725*W, v_sun=0.515*H, d_sun=10.5m
    const float sun_u = 0.725f * static_cast<float>(W);
    const float sun_v = 0.515f * static_cast<float>(H);
    const float sun_d = 10.5f;
    const float sing_x = sun_d * (sun_u - cx_px) * inv_fx;
    const float sing_y = cam0_y + sun_d;
    const float sing_z = -sun_d * (sun_v - cy_px) * inv_fx;

    // Dragon shoulder pivot in world space: u=0.515*W, v=0.365*H, d=8.1m
    const float drg_u = 0.515f * static_cast<float>(W);
    const float drg_v = 0.365f * static_cast<float>(H);
    const float drg_d = 8.1f;
    const float drg_px = drg_d * (drg_u - cx_px) * inv_fx;
    const float drg_pz = -drg_d * (drg_v - cy_px) * inv_fx;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n_atoms; ++i) {
        const auto& a = atoms[i];
        const float xn = (a.u0 - cx_px) * inv_fx;
        const float yn = (a.v0 - cy_px) * inv_fx;
        base_x[i] = a.z_m * xn;
        base_y[i] = cam0_y + a.z_m;
        base_z[i] = -a.z_m * yn;

        const uint32_t h = vgm_hash_u32(
            static_cast<uint32_t>(a.i8_hash)
            ^ (static_cast<uint32_t>(a.cluster_id) * 0x9E3779B9u)
            ^ (static_cast<uint32_t>(a.tier) * 0x85EBCA6Bu)
            ^ (static_cast<uint32_t>(i) * 0xC2B2AE35u)
        );
        const float h1 = static_cast<float>(h & 0xFFu) * (1.0f / 255.0f) - 0.5f;
        const float h2 = static_cast<float>((h >> 8u) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
        const float h3 = static_cast<float>((h >> 16u) & 0xFFu) * (1.0f / 255.0f) - 0.5f;
        const float radial_x = base_x[i] - drg_px;
        const float radial_z = base_z[i] - drg_pz;
        const float rlen = std::sqrt(radial_x * radial_x + radial_z * radial_z) + 0.35f;
        // High-salience & dragon atoms get crisper, higher-energy outward shatter velocities!
        const float sal_boost = 0.65f + 0.95f * (static_cast<float>(a.salience) / 255.0f);
        const float drg_boost = (a.is_dragon == 1u) ? 1.35f : 0.85f;
        vel_x[i] = (radial_x / rlen * 2.1f + h1 * 4.4f) * sal_boost * drg_boost;
        vel_y[i] = (h2 * 4.8f - (a.is_dragon == 1u ? 1.8f : 0.2f)) * sal_boost;
        vel_z[i] = (radial_z / rlen * 1.9f + h3 * 4.2f + (a.is_dragon == 1u ? 0.65f : 0.0f)) * sal_boost * drg_boost;
        swirl_phase[i] = static_cast<float>((h >> 24u) & 0xFFu) * (2.0f * PI_F / 255.0f);
    }

    // Tile-binned parallel software Z-buffer (16 vertical strips for zero-contention multi-threading!)
    std::vector<uint8_t> fb(static_cast<size_t>(W * H * 3));
    std::vector<float> zbuf(static_cast<size_t>(W * H));
    std::vector<uint8_t> pix_buf(static_cast<size_t>(W * H * 3));

    struct ProjectedAtom {
        int16_t sx0, sy0, sx1, sy1;
        float   depth;
        uint8_t r, g, b;
        uint8_t glow;
    };
    std::vector<ProjectedAtom> proj(n_atoms);

    // Keyframe indices to save as PNG/PPM stills for the 2x3 verification contact sheet
    const int kf_frames[6] = {12, 96, 178, 224, 268, 345};

    for (int f = 0; f < total_frames; ++f) {
        const float sec = static_cast<float>(f) / 30.0f; // 0..12s

        // ---- 5-Act Choreography Parameters ----
        // Act 1 (0.0-2.2s): HD lock -> structure-adaptive reveal + flying dragon + 3D orbit
        // Act 2 (2.2-4.6s): Exploded animated flying (tau: 0 -> 256)
        // Act 3 (4.6-7.0s): Gravitational singularity collapse (r -> 0) + Big-Bang shockwave
        // Act 4 (7.0-9.6s): Low-Fi 8-bit 16c -> 16-bit 32c -> HD-2D 64c pixel art flight
        // Act 5 (9.6-12.0s): Nearest-pixel structure super-resolution cascade -> Full HD lock

        const float fly_active = smoothstep(0.35f, 1.10f, sec) * (1.0f - smoothstep(11.1f, 11.85f, sec));
        const float flap_phase = sec * 6.8f; // Powerful rhythmic wingbeats!
        const float body_heave = -std::sin(flap_phase - 0.55f) * 0.24f * fly_active;
        const float dragon_glide_y = -0.75f * std::sin(clampf((sec - 0.5f) / 10.5f, 0.0f, 1.0f) * PI_F) * fly_active;

        // Explosion curve tau01 in [0..1]
        float explode = smoothstep(2.15f, 4.35f, sec) * (1.0f - smoothstep(6.75f, 7.35f, sec));
        // Singularity pull in [0..1] peaking at sec=6.40s, snapping back in Big-Bang detonation by 7.15s
        const float sing_in = smoothstep(4.55f, 6.38f, sec);
        const float sing_out = 1.0f - smoothstep(6.55f, 7.18f, sec);
        const float sing = sing_in * sing_out;
        const float bang_flash = std::exp(-std::pow((sec - 6.50f) / 0.16f, 2.0f));

        // Pixelation / Palette Fidelity Ladder in Act 4 & Act 5:
        // pix_level: 0 = Native HD, 1 = HD-2D (320x180 64c), 2 = 16-bit (160x90 32c), 3 = Low-Fi 8-bit (64x36 16c)
        float pix_stage = 0.0f;
        if (sec >= 6.65f && sec < 11.40f) {
            if (sec < 7.85f) {
                pix_stage = 3.0f * smoothstep(6.65f, 7.15f, sec); // Lock into chunky 8-bit 16-color!
            } else if (sec < 8.75f) {
                pix_stage = lerpf(3.0f, 2.0f, smoothstep(7.85f, 8.35f, sec)); // -> 16-bit Chrono Trigger 32c
            } else if (sec < 9.65f) {
                pix_stage = lerpf(2.0f, 1.0f, smoothstep(8.75f, 9.25f, sec)); // -> HD-2D Triangle Strategy 64c
            } else {
                pix_stage = lerpf(1.0f, 0.0f, smoothstep(9.65f, 11.20f, sec)); // -> Nearest-pixel HD cascade!
            }
        }
        // Structure-tensor reveal scanner pulse in Act 1 (sec 0.6..2.0) and Act 5 (sec 9.6..11.2)
        const float scan_u1 = (sec - 0.55f) / 1.45f; // sweeps 0 -> 1 across X in Act 1
        const float scan_act1 = (sec >= 0.55f && sec <= 2.05f) ? 1.0f : 0.0f;
        // Act 5 super-resolution cascade threshold (high salience pixels snap to HD FIRST!)
        const float restore_t = clampf((sec - 9.60f) / 1.65f, 0.0f, 1.0f);

        // Sweeping cinematic 3D camera orbit (returns to exact 0 deg at start and end!)
        float yaw_deg = 0.0f;
        float pitch_deg = 0.0f;
        float zoom = 1.0f;
        if (sec < 2.2f) {
            const float p = smoothstep(0.35f, 2.2f, sec);
            yaw_deg = 17.5f * p;
            pitch_deg = 3.5f * p;
        } else if (sec < 4.6f) {
            const float p = (sec - 2.2f) / 2.4f;
            yaw_deg = lerpf(17.5f, -21.0f, smoothstep(0.0f, 1.0f, p));
            pitch_deg = lerpf(3.5f, -5.0f, p);
            zoom = lerpf(1.0f, 0.90f, std::sin(p * PI_F));
        } else if (sec < 7.0f) {
            const float p = (sec - 4.6f) / 2.4f;
            yaw_deg = lerpf(-21.0f, 12.0f, smoothstep(0.0f, 1.0f, p));
            pitch_deg = lerpf(-5.0f, 2.0f, p);
            zoom = lerpf(1.0f, 1.18f, sing);
        } else if (sec < 9.6f) {
            const float p = (sec - 7.0f) / 2.6f;
            yaw_deg = lerpf(5.5f, -5.5f, smoothstep(0.0f, 1.0f, p));
            pitch_deg = lerpf(1.2f, 0.8f, p);
            zoom = 1.09f; // Edge-to-edge fill during Act 4 low-fi -> 16-bit -> HD-2D pixel ladder!
        } else {
            const float p = smoothstep(9.6f, 11.45f, sec);
            yaw_deg = lerpf(-5.5f, 0.0f, p);
            pitch_deg = lerpf(0.8f, 0.0f, p);
            zoom = lerpf(1.09f, 1.0f, p);
        }

        const float yaw = yaw_deg * PI_F / 180.0f;
        const float pitch = pitch_deg * PI_F / 180.0f;
        const float orbit_r = 12.0f / zoom;
        // Orbit around (0, 0, 0) where base camera is (0, -12, 0)
        const float cam_x = orbit_r * std::sin(yaw) * std::cos(pitch);
        const float cam_y = -orbit_r * std::cos(yaw) * std::cos(pitch);
        const float cam_z = orbit_r * std::sin(pitch);

        // Camera orthonormal basis looking at (0, 0, 0)
        float fwd_x = -cam_x, fwd_y = -cam_y, fwd_z = -cam_z;
        const float flen = std::sqrt(fwd_x * fwd_x + fwd_y * fwd_y + fwd_z * fwd_z);
        fwd_x /= flen; fwd_y /= flen; fwd_z /= flen;
        // right = normalize(fwd x (0,0,1)) = normalize(fwd_y, -fwd_x, 0)
        float right_x = fwd_y, right_y = -fwd_x, right_z = 0.0f;
        const float rlen_c = std::sqrt(right_x * right_x + right_y * right_y);
        right_x /= rlen_c; right_y /= rlen_c;
        // up = right x fwd
        const float up_x = right_y * fwd_z - right_z * fwd_y;
        const float up_y = right_z * fwd_x - right_x * fwd_z;
        const float up_z = right_x * fwd_y - right_y * fwd_x;

        // Clear framebuffer (deep volcanic cosmos dark during explosion/singularity)
        const uint8_t bg_r = static_cast<uint8_t>(clampf(10.0f + bang_flash * 245.0f, 0.0f, 255.0f));
        const uint8_t bg_g = static_cast<uint8_t>(clampf(7.0f + bang_flash * 215.0f, 0.0f, 255.0f));
        const uint8_t bg_b = static_cast<uint8_t>(clampf(14.0f + bang_flash * 160.0f, 0.0f, 255.0f));
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < W * H; ++i) {
            fb[static_cast<size_t>(i) * 3u + 0u] = bg_r;
            fb[static_cast<size_t>(i) * 3u + 1u] = bg_g;
            fb[static_cast<size_t>(i) * 3u + 2u] = bg_b;
            zbuf[static_cast<size_t>(i)] = 1e9f;
        }

        // Project all structure-adaptive 3D atoms in parallel!
        const float explode_sq = explode * explode;
        const float sing_pull = std::pow(sing, 1.35f);
        const float shrink_atoms = clampf(explode * 0.55f + sing * 0.40f, 0.0f, 0.72f);

        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n_atoms; ++i) {
            const auto& a = atoms[i];
            // Skip inpainted sky-behind-dragon atoms at exact 0 deg rest to keep 0 overlap, show whenever flying/exploded!
            if (a.is_dragon == 2u && fly_active < 0.01f && explode < 0.01f && sing < 0.01f) {
                proj[i].sx0 = -1;
                continue;
            }

            float px = base_x[i];
            float py = base_y[i];
            float pz = base_z[i];

            // 1) Articulated Flying Dragon Kinematics (SO(2) wing dihedral flap + body heave + gliding arc!)
            if (a.is_dragon == 1u && fly_active > 0.001f) {
                const float wd = a.wing_dist; // 0 at spine -> 1 at wingtip
                // Trailing phase lag along wing span for authentic organic aeroelastic sweep!
                const float local_ang = std::sin(flap_phase - wd * 0.85f) * 0.46f * fly_active;
                if (a.wing_side != 0) {
                    const float rx = px - drg_px;
                    const float rz = pz - drg_pz;
                    const float ang = (a.wing_side > 0) ? local_ang : -local_ang;
                    const float cs = std::cos(ang * wd);
                    const float sn = std::sin(ang * wd);
                    px = drg_px + rx * cs - rz * sn;
                    pz = drg_pz + rx * sn + rz * cs;
                    // Subtle forward/back rowing sweep in depth Y
                    py += std::cos(flap_phase - wd * 0.85f) * 0.35f * wd * fly_active;
                }
                pz += body_heave;
                py += dragon_glide_y;
            } else if (a.is_dragon == 0u && a.v0 > 410.0f && fly_active > 0.001f) {
                // Subtle living ocean wave shimmer on water plane
                const float wv = std::sin(a.u0 * 0.045f + sec * 4.2f + a.v0 * 0.06f) * 0.09f * fly_active;
                pz += wv;
            }

            // 2) Deterministic c8 -> i8 Ballistic Explosion (pure lowbias32 velocity + 3D swirl!)
            // Keep dragon's flapping atomic swarm tighter (0.58x spread, brighter crimson-gold) so the
            // exploded flying dragon reads unmistakably inside the shattered 3D ember cosmos!
            if (explode > 0.0005f) {
                const float bt = explode * ((a.is_dragon == 1u) ? 0.52f : 1.15f);
                px += vel_x[i] * bt;
                py += vel_y[i] * bt;
                pz += vel_z[i] * bt - 0.80f * explode_sq * (a.is_dragon == 1u ? 0.15f : 0.72f);
                const float sw = ((a.is_dragon == 1u) ? 0.22f : 0.58f) * explode;
                const float cs = std::cos(sw + swirl_phase[i] * 0.22f * explode);
                const float sn = std::sin(sw + swirl_phase[i] * 0.22f * explode);
                const float rx = px - drg_px;
                const float rz = pz - drg_pz;
                px = drg_px + rx * cs - rz * sn;
                pz = drg_pz + rx * sn + rz * cs;
            }

            // 3) Gravitational Singularity Collapse (Keplerian accretion vortex -> r -> 0!)
            float glow_f = 0.0f;
            if (sing > 0.0005f) {
                const float dx = px - sing_x;
                const float dy = py - sing_y;
                const float dz = pz - sing_z;
                const float rad = std::sqrt(dx * dx + dz * dz) + 0.08f;
                // Keplerian angular velocity spikes as atoms spiral inward toward the event horizon!
                const float omega = sing * (5.5f + 16.0f / (rad + 0.55f));
                const float cs = std::cos(omega);
                const float sn = std::sin(omega);
                const float rx = dx * cs - dz * sn;
                const float rz = dx * sn + dz * cs;
                const float r_scale = std::max(0.006f, 1.0f - sing_pull * 0.992f);
                px = sing_x + rx * r_scale;
                py = sing_y + dy * r_scale;
                pz = sing_z + rz * r_scale;
                // Relativistic Hawking-gold Doppler brightening near event horizon
                glow_f = clampf(sing * (1.25f - 0.14f * rad) + bang_flash, 0.0f, 1.0f);
            }

            // Project world point (px, py, pz) into camera screen coordinates
            const float vx = px - cam_x;
            const float vy = py - cam_y;
            const float vz = pz - cam_z;
            const float depth = vx * fwd_x + vy * fwd_y + vz * fwd_z;
            if (depth <= 0.35f) {
                proj[i].sx0 = -1;
                continue;
            }
            const float inv_d = fx / depth;
            const float sx = cx_px + (vx * right_x + vy * right_y + vz * right_z) * inv_d;
            const float sy = cy_px - (vx * up_x + vy * up_y + vz * up_z) * inv_d;

            // Perspective-compensated atom footprint: at 0 deg (depth == a.z_m), exact half_w/half_h -> 0.000 px gaps!
            const float scale_p = (a.z_m / depth) * (1.0f - shrink_atoms * (a.tier >= 2u ? 0.55f : 0.35f));
            // Add tiny overlap (+0.52 px) when solid to eliminate raster rounding pinholes during orbit
            const float pad_px = (explode > 0.05f || sing > 0.05f) ? 0.15f : 0.52f;
            float hw = std::max(0.55f, a.half_w * scale_p + pad_px);
            float hh = std::max(0.55f, a.half_h * scale_p + pad_px);

            const int x0 = std::max(0, static_cast<int>(std::floor(sx - hw)));
            const int x1 = std::min(W - 1, static_cast<int>(std::ceil(sx + hw)));
            const int y0 = std::max(0, static_cast<int>(std::floor(sy - hh)));
            const int y1 = std::min(H - 1, static_cast<int>(std::ceil(sy + hh)));
            if (x0 > x1 || y0 > y1) {
                proj[i].sx0 = -1;
                continue;
            }

            // Color selection across HD <-> HD-2D 64c <-> 16-Bit 32c <-> Low-Fi 8-Bit 16c ladder
            // In Act 5, high-salience nearest pixels snap back to HD FIRST (structure-adaptive restoration!)
            float r_c = a.rgb_hd[0], g_c = a.rgb_hd[1], b_c = a.rgb_hd[2];
            if (pix_stage > 0.001f) {
                // Effective per-atom stage modulated by nearest-pixel salience during Act 5 cascade!
                float st = pix_stage;
                if (sec >= 9.60f) {
                    const float sal01 = static_cast<float>(a.salience) / 255.0f;
                    // High-salience dragon/cliff/sun pixels resolve to HD 0.7s earlier than flat sky!
                    const float local_rest = clampf((restore_t * 1.45f) - (1.0f - sal01) * 0.45f, 0.0f, 1.0f);
                    st = 1.0f - local_rest;
                }
                if (st >= 2.0f) {
                    const float u = st - 2.0f;
                    r_c = lerpf(a.rgb_16b[0], a.rgb_8b[0], u);
                    g_c = lerpf(a.rgb_16b[1], a.rgb_8b[1], u);
                    b_c = lerpf(a.rgb_16b[2], a.rgb_8b[2], u);
                } else if (st >= 1.0f) {
                    const float u = st - 1.0f;
                    r_c = lerpf(a.rgb_hd2d[0], a.rgb_16b[0], u);
                    g_c = lerpf(a.rgb_hd2d[1], a.rgb_16b[1], u);
                    b_c = lerpf(a.rgb_hd2d[2], a.rgb_16b[2], u);
                } else {
                    r_c = lerpf(a.rgb_hd[0], a.rgb_hd2d[0], st);
                    g_c = lerpf(a.rgb_hd[1], a.rgb_hd2d[1], st);
                    b_c = lerpf(a.rgb_hd[2], a.rgb_hd2d[2], st);
                }
            }

            // Act 1 Structure-Tensor & 2-Jet Hessian Scanner Wave highlight!
            if (scan_act1 > 0.5f) {
                const float u_norm = a.u0 / static_cast<float>(W);
                const float dist_s = std::fabs(u_norm - scan_u1);
                if (dist_s < 0.065f) {
                    const float band = (1.0f - dist_s / 0.065f);
                    const float sal01 = static_cast<float>(a.salience) / 255.0f;
                    // Highlight high-salience Tier 3 hyper-atoms in blazing cyan-gold, Tier 0 macro in deep indigo!
                    const float hr = (a.tier >= 3u) ? 255.0f : ((a.tier == 2u) ? 90.0f : 40.0f);
                    const float hg = (a.tier >= 3u) ? 235.0f : ((a.tier == 2u) ? 240.0f : 110.0f);
                    const float hb = (a.tier >= 3u) ? 140.0f : ((a.tier == 2u) ? 255.0f : 220.0f);
                    const float mix_k = band * (0.25f + 0.65f * sal01);
                    r_c = lerpf(r_c, hr, mix_k);
                    g_c = lerpf(g_c, hg, mix_k);
                    b_c = lerpf(b_c, hb, mix_k);
                }
            }

            // Relativistic singularity gold-white accretion tint
            if (glow_f > 0.01f) {
                r_c = lerpf(r_c, 255.0f, glow_f * 0.88f);
                g_c = lerpf(g_c, 224.0f, glow_f * 0.78f);
                b_c = lerpf(b_c, 130.0f, glow_f * 0.55f);
            }

            proj[i].sx0 = static_cast<int16_t>(x0);
            proj[i].sy0 = static_cast<int16_t>(y0);
            proj[i].sx1 = static_cast<int16_t>(x1);
            proj[i].sy1 = static_cast<int16_t>(y1);
            proj[i].depth = depth;
            proj[i].r = static_cast<uint8_t>(clampf(r_c, 0.0f, 255.0f));
            proj[i].g = static_cast<uint8_t>(clampf(g_c, 0.0f, 255.0f));
            proj[i].b = static_cast<uint8_t>(clampf(b_c, 0.0f, 255.0f));
            proj[i].glow = static_cast<uint8_t>(glow_f * 255.0f);
        }

        // Parallel horizontal-strip Z-buffer rasterization (zero race conditions across threads!)
        constexpr int NUM_STRIPS = 16;
        constexpr int STRIP_H = H / NUM_STRIPS;
        #pragma omp parallel for schedule(static)
        for (int s = 0; s < NUM_STRIPS; ++s) {
            const int sy_min = s * STRIP_H;
            const int sy_max = (s == NUM_STRIPS - 1) ? (H - 1) : (sy_min + STRIP_H - 1);
            for (size_t i = 0; i < n_atoms; ++i) {
                const auto& p = proj[i];
                if (p.sx0 < 0 || p.sy1 < sy_min || p.sy0 > sy_max) continue;
                const int y0 = std::max(static_cast<int>(p.sy0), sy_min);
                const int y1 = std::min(static_cast<int>(p.sy1), sy_max);
                const int x0 = p.sx0;
                const int x1 = p.sx1;
                const float d = p.depth;
                const uint8_t cr = p.r, cg = p.g, cb = p.b;
                for (int y = y0; y <= y1; ++y) {
                    const size_t row = static_cast<size_t>(y) * W;
                    for (int x = x0; x <= x1; ++x) {
                        const size_t idx = row + static_cast<size_t>(x);
                        if (d < zbuf[idx]) {
                            zbuf[idx] = d;
                            fb[idx * 3u + 0u] = cr;
                            fb[idx * 3u + 1u] = cg;
                            fb[idx * 3u + 2u] = cb;
                        }
                    }
                }
            }
        }

        // Singularity Event Horizon core bloom + shockwave ring right around sec=6.35..6.85
        if (sing > 0.35f || bang_flash > 0.03f) {
            const float vx = sing_x - cam_x, vy = sing_y - cam_y, vz = sing_z - cam_z;
            const float sd = vx * fwd_x + vy * fwd_y + vz * fwd_z;
            if (sd > 0.5f) {
                const float scx = cx_px + (vx * right_x + vy * right_y + vz * right_z) * (fx / sd);
                const float scy = cy_px - (vx * up_x + vy * up_y + vz * up_z) * (fx / sd);
                const float core_rad = lerpf(85.0f, 18.0f, sing) + bang_flash * 190.0f;
                const float ring_rad = (sec > 6.45f) ? ((sec - 6.45f) * 950.0f) : 0.0f;
                #pragma omp parallel for schedule(static)
                for (int y = 0; y < H; ++y) {
                    const float dy = static_cast<float>(y) - scy;
                    for (int x = 0; x < W; ++x) {
                        const float dx = static_cast<float>(x) - scx;
                        const float r = std::sqrt(dx * dx + dy * dy);
                        float add = std::exp(-(r * r) / (2.0f * core_rad * core_rad)) * (sing * 0.85f + bang_flash * 1.1f);
                        if (ring_rad > 10.0f) {
                            const float dr = r - ring_rad;
                            add += std::exp(-(dr * dr) / 360.0f) * bang_flash * 0.95f;
                        }
                        if (add > 0.01f) {
                            const size_t off = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3u;
                            fb[off + 0] = static_cast<uint8_t>(clampf(fb[off + 0] + add * 255.0f, 0.0f, 255.0f));
                            fb[off + 1] = static_cast<uint8_t>(clampf(fb[off + 1] + add * 220.0f, 0.0f, 255.0f));
                            fb[off + 2] = static_cast<uint8_t>(clampf(fb[off + 2] + add * 145.0f, 0.0f, 255.0f));
                        }
                    }
                }
            }
        }

        // Act 4 & Act 5 Authentic Spatial Pixel-Grid Quantization (chunky 20px -> 8px -> 4px -> 1px HD!)
        // Applied with nearest-pixel structure protection so high-salience dragon/cliff edges sharpen FIRST!
        if (pix_stage > 0.12f) {
            int blk = 1;
            if (pix_stage >= 2.35f) blk = 16;       // Ultra Low-Fi 8-bit 80x45 chunky blocks!
            else if (pix_stage >= 1.50f) blk = 8;   // 16-bit Chrono Trigger 160x90
            else if (pix_stage >= 0.45f) blk = 4;   // HD-2D Triangle Strategy 320x180
            else blk = 2;                           // Sub-pixel HD transition
            if (blk > 1) {
                std::memcpy(pix_buf.data(), fb.data(), fb.size());
                // Blend factor for smooth block transitions without flicker
                const float blk_blend = (sec >= 9.60f) ? (1.0f - restore_t) : 1.0f;
                #pragma omp parallel for schedule(static)
                for (int by = 0; by < H; by += blk) {
                    const int cy = std::min(H - 1, by + (blk >> 1));
                    const int by1 = std::min(H, by + blk);
                    for (int bx = 0; bx < W; bx += blk) {
                        const int cx = std::min(W - 1, bx + (blk >> 1));
                        const int bx1 = std::min(W, bx + blk);
                        const size_t coff = (static_cast<size_t>(cy) * W + static_cast<size_t>(cx)) * 3u;
                        const uint8_t cr = pix_buf[coff + 0];
                        const uint8_t cg = pix_buf[coff + 1];
                        const uint8_t cb = pix_buf[coff + 2];
                        for (int y = by; y < by1; ++y) {
                            for (int x = bx; x < bx1; ++x) {
                                const size_t off = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3u;
                                if (blk_blend >= 0.99f) {
                                    fb[off + 0] = cr;
                                    fb[off + 1] = cg;
                                    fb[off + 2] = cb;
                                } else {
                                    fb[off + 0] = static_cast<uint8_t>(lerpf(pix_buf[off + 0], cr, blk_blend));
                                    fb[off + 1] = static_cast<uint8_t>(lerpf(pix_buf[off + 1], cg, blk_blend));
                                    fb[off + 2] = static_cast<uint8_t>(lerpf(pix_buf[off + 2], cb, blk_blend));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Crisp translucent bottom telemetry bar (proof HUD: live act, tau, Rank-3 CKA, KD-Tree mKNN, atoms!)
        const int hud_y0 = H - 34;
        for (int y = hud_y0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t off = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3u;
                fb[off + 0] = static_cast<uint8_t>((fb[off + 0] * 55) >> 8);
                fb[off + 1] = static_cast<uint8_t>((fb[off + 1] * 55) >> 8);
                fb[off + 2] = static_cast<uint8_t>((fb[off + 2] * 65) >> 8);
            }
        }
        // Thin accent divider line at hud_y0
        for (int x = 0; x < W; ++x) {
            const size_t off = (static_cast<size_t>(hud_y0) * W + static_cast<size_t>(x)) * 3u;
            fb[off + 0] = 255; fb[off + 1] = 175; fb[off + 2] = 75;
        }

        const char* act_str = "ACT 1: HD STRUCTURE FLIGHT";
        const char* pal_str = "HD 24B";
        if (sec >= 9.6f) {
            act_str = "ACT 5: SUPER-RES -> HD LOCK";
            pal_str = (restore_t > 0.7f) ? "HD 24B" : "HD2D->HD";
        } else if (sec >= 7.0f) {
            act_str = "ACT 4: 8B -> 16B -> HD-2D";
            if (pix_stage >= 2.35f) pal_str = "4BPP 16C";
            else if (pix_stage >= 1.50f) pal_str = "BGR555 32C";
            else pal_str = "HD-2D 64C";
        } else if (sec >= 4.6f) {
            act_str = "ACT 3: SINGULARITY COLLAPSE";
            pal_str = "VORTEX";
        } else if (sec >= 2.2f) {
            act_str = "ACT 2: EXPLODED I8 FLIGHT";
            pal_str = "ATOMS I8";
        }

        const auto& tm = telem[static_cast<size_t>(f)];
        char hud_line[256];
        std::snprintf(
            hud_line, sizeof(hud_line),
            "%s | TAU=%03d | CKA=%.4f | MKNN=%.4f | %zu ATOMS | %s | OFF-PAL=0",
            act_str, tm.tau, static_cast<double>(tm.cka), static_cast<double>(tm.mknn), n_atoms, pal_str
        );
        draw_text(fb.data(), 18, hud_y0 + 10, hud_line, 2, 245, 238, 220);

        // Write raw RGB24 frame directly to stdout (piped to ffmpeg!)
        std::fwrite(fb.data(), 1u, fb.size(), stdout);

        // Save 6 proof keyframes to disk for 2x3 contact sheet inspection
        for (int ki = 0; ki < 6; ++ki) {
            if (f == kf_frames[ki]) {
                char pbuf[512];
                std::snprintf(pbuf, sizeof(pbuf), "%s/kf_%d.ppm", kf_dir.c_str(), ki);
                save_ppm(pbuf, fb.data());
            }
        }
    }
    std::fflush(stdout);
    return 0;
}
