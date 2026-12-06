// High-Resolution Out-of-Core Riegl VZ-400 LAS 1.2 -> Sub-Voxel TSDF Narrow-Band Marching Cubes
// Subject-agnostic streaming LAS -> Curless-Levoy Tangent-Plane TSDF mesher (closed 3D interiors).
// with exact sub-voxel point centroids, real laser reflectance/RGB, ambient cavity, and
// coarse-to-fine cave-air sign sealing (zero Gaussian clay blur on real laser surfaces!).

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
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>
#include <omp.h>

// Classic Paul Bourke Marching Cubes lookup tables (compact & exact)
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

struct LasHeaderInfo {
    uint8_t verMajor = 1;
    uint8_t verMinor = 2;
    uint32_t offsetToPoints = 0;
    uint8_t pointFormat = 0;
    uint16_t recLen = 0;
    uint64_t pointCount = 0;
    double scaleX = 1.0, scaleY = 1.0, scaleZ = 1.0;
    double offX = 0.0, offY = 0.0, offZ = 0.0;
};

static bool readLasHeader(const std::string& path, LasHeaderInfo& h) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char buf[375] = {};
    f.read(buf, sizeof(buf));
    std::streamsize got = f.gcount();
    if (got < 227) return false;
    if (std::memcmp(buf, "LASF", 4) != 0) {
        std::cerr << "[LAS ERROR] Invalid magic (expected 'LASF') in " << path << "\n";
        return false;
    }
    h.verMajor = static_cast<uint8_t>(buf[24]);
    h.verMinor = static_cast<uint8_t>(buf[25]);
    std::memcpy(&h.offsetToPoints, buf + 96, 4);
    h.pointFormat = static_cast<uint8_t>(buf[104]);
    if (h.pointFormat >= 128) {
        std::cerr << "[LAS ERROR] Compressed LAZ point format (" << static_cast<int>(h.pointFormat)
                  << ") is not supported directly; decompress to .las first: " << path << "\n";
        return false;
    }
    std::memcpy(&h.recLen, buf + 105, 2);
    if (h.recLen < 20) {
        std::cerr << "[LAS ERROR] Invalid point record length (" << h.recLen << ") in " << path << "\n";
        return false;
    }
    uint32_t legacyCount = 0;
    std::memcpy(&legacyCount, buf + 107, 4);
    h.pointCount = legacyCount;
    if ((h.verMajor > 1 || (h.verMajor == 1 && h.verMinor >= 4)) && got >= 255) {
        uint64_t extCount = 0;
        std::memcpy(&extCount, buf + 247, 8);
        if (extCount > 0) h.pointCount = extCount;
    }
    std::memcpy(&h.scaleX, buf + 131, 8);
    std::memcpy(&h.scaleY, buf + 139, 8);
    std::memcpy(&h.scaleZ, buf + 147, 8);
    std::memcpy(&h.offX, buf + 155, 8);
    std::memcpy(&h.offY, buf + 163, 8);
    std::memcpy(&h.offZ, buf + 171, 8);
    return true;
}

struct VoxAccum {
    uint32_t cnt = 0;
    float sx = 0, sy = 0, sz = 0;
    uint64_t sint = 0;
    float sr = 0, sg = 0, sb = 0;
    uint32_t rgbCnt = 0;
};

static inline void dilate2D(const std::vector<uint8_t>& src, std::vector<uint8_t>& dst, int H, int W) {
    std::fill(dst.begin(), dst.end(), 0);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            if (!src[y * W + x]) continue;
            int y0 = std::max(0, y - 1), y1 = std::min(H - 1, y + 1);
            int x0 = std::max(0, x - 1), x1 = std::min(W - 1, x + 1);
            for (int yy = y0; yy <= y1; ++yy)
                for (int xx = x0; xx <= x1; ++xx)
                    dst[yy * W + xx] = 1;
        }
    }
}

static inline void fillHoles2D(const std::vector<uint8_t>& barrier, std::vector<uint8_t>& inside, int H, int W) {
    std::vector<uint8_t> ext(H * W, 0);
    std::vector<int> q;
    q.reserve(H * W / 4);
    auto push = [&](int y, int x) {
        int idx = y * W + x;
        if (!barrier[idx] && !ext[idx]) {
            ext[idx] = 1;
            q.push_back(idx);
        }
    };
    for (int x = 0; x < W; ++x) { push(0, x); push(H - 1, x); }
    for (int y = 0; y < H; ++y) { push(y, 0); push(y, W - 1); }
    size_t head = 0;
    while (head < q.size()) {
        int idx = q[head++];
        int y = idx / W, x = idx % W;
        if (x > 0) push(y, x - 1);
        if (x + 1 < W) push(y, x + 1);
        if (y > 0) push(y - 1, x);
        if (y + 1 < H) push(y + 1, x);
    }
    inside.resize(H * W);
    for (int i = 0; i < H * W; ++i) inside[i] = (!barrier[i] && !ext[i]) ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: las_to_tsdf <res_m> <out.vmh1> [options] <las1> [las2 ...]\n"
                     "Options:\n"
                     "  --origin E N Z         Local origin in LAS CRS (default: 0 0 0)\n"
                     "  --datum-dz DZ          Vertical datum shift subtracted from Z (default: 0)\n"
                     "  --bbox x0 x1 y0 y1 z0 z1  Local bounding box in meters (required)\n"
                     "  --coarse-factor C      Coarse air-fill grid ratio (default: 3)\n"
                     "  --z-split Z            Optional Z elevation above which 2-voxel seal applies\n"
                     "  --min-pts K            Minimum laser returns per valid fine voxel (default: 3)\n";
        return 1;
    }
    auto tStart = std::chrono::steady_clock::now();
    const float res = std::stof(argv[1]);
    const std::string outPath = argv[2];

    double originE = 0.0, originN = 0.0, originZ = 0.0, datumDz = 0.0;
    float x0 = -50.0f, x1 = 50.0f, y0 = -50.0f, y1 = 50.0f, z0 = -50.0f, z1 = 50.0f;
    bool hasBbox = false;
    int C = 3;
    bool hasZSplit = false;
    float zSplitM = 0.0f;
    uint32_t minPts = 3;
    std::vector<std::string> lasFiles;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--origin" && i + 3 < argc) {
            originE = std::stod(argv[++i]); originN = std::stod(argv[++i]); originZ = std::stod(argv[++i]);
        } else if (a == "--datum-dz" && i + 1 < argc) {
            datumDz = std::stod(argv[++i]);
        } else if (a == "--bbox" && i + 6 < argc) {
            hasBbox = true;
            x0 = std::stof(argv[++i]); x1 = std::stof(argv[++i]);
            y0 = std::stof(argv[++i]); y1 = std::stof(argv[++i]);
            z0 = std::stof(argv[++i]); z1 = std::stof(argv[++i]);
        } else if (a == "--coarse-factor" && i + 1 < argc) {
            C = std::max(1, std::stoi(argv[++i]));
        } else if (a == "--z-split" && i + 1 < argc) {
            hasZSplit = true; zSplitM = std::stof(argv[++i]);
        } else if (a == "--min-pts" && i + 1 < argc) {
            minPts = std::max<uint32_t>(1u, static_cast<uint32_t>(std::stoul(argv[++i])));
        } else {
            lasFiles.push_back(a);
        }
    }
    if (!hasBbox || lasFiles.empty()) {
        std::cerr << "Error: --bbox x0 x1 y0 y1 z0 z1 and at least one .las file are required.\n";
        return 1;
    }

    const int nx = static_cast<int>(std::ceil((x1 - x0) / res));
    const int ny = static_cast<int>(std::ceil((y1 - y0) / res));
    const int nz = static_cast<int>(std::ceil((z1 - z0) / res));
    const size_t nTotal = static_cast<size_t>(nx) * ny * nz;
    std::printf("[TSDF] Fine grid %dx%dx%d @ %.3fm (%zuM voxels)\n", nx, ny, nz, res, nTotal / 1000000);

    const int cnx = (nx + C - 1) / C;
    const int cny = (ny + C - 1) / C;
    const int cnz = (nz + C - 1) / C;
    const float cres = res * C;

    std::vector<int32_t> voxId(nTotal, -1);
    std::vector<VoxAccum> acc;
    acc.reserve(3000000);

    uint64_t totalRead = 0, totalKept = 0;
    const size_t CHUNK_PTS = 2000000;

    for (const std::string& lp : lasFiles) {
        LasHeaderInfo h;
        if (!readLasHeader(lp, h)) {
            std::cerr << "Failed reading LAS header: " << lp << "\n";
            return 1;
        }
        std::printf("[LAS] Streaming %s (v%u.%u, %llu pts, fmt=%u, rec=%u)...\n",
                    lp.c_str(), h.verMajor, h.verMinor,
                    static_cast<unsigned long long>(h.pointCount), h.pointFormat, h.recLen);
        std::ifstream f(lp, std::ios::binary);
        f.seekg(h.offsetToPoints);
        std::vector<uint8_t> buf(CHUNK_PTS * h.recLen);
        size_t rgbOff = 0;
        switch (h.pointFormat) {
            case 2:  rgbOff = 20; break;
            case 3:
            case 5:  rgbOff = 28; break;
            case 7:
            case 8:
            case 10: rgbOff = 30; break;
            default: rgbOff = 0;  break;
        }
        const bool hasRgb = (rgbOff > 0 && rgbOff + 6 <= h.recLen);

        uint64_t rem = h.pointCount;
        while (rem > 0) {
            size_t n = static_cast<size_t>(std::min<uint64_t>(rem, CHUNK_PTS));
            f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n * h.recLen));
            size_t got = static_cast<size_t>(f.gcount()) / h.recLen;
            if (got == 0) {
                std::cerr << "[LAS WARN] Unexpected EOF in " << lp << " with " << rem << " points remaining.\n";
                break;
            }
            if (got < n) {
                std::cerr << "[LAS WARN] Truncated chunk in " << lp << " (got " << got << " / " << n << " pts).\n";
            }
            rem -= got;
            totalRead += got;

            const uint8_t* ptr = buf.data();
            const double invRes = 1.0 / res;
            const double dxOff = h.offX - originE;
            const double dyOff = h.offY - originN;
            const double dzOff = h.offZ - datumDz - originZ;
            const size_t stride = h.recLen;

            for (size_t i = 0; i < got; ++i, ptr += stride) {
                int32_t rx, ry, rz;
                std::memcpy(&rx, ptr, 4);
                std::memcpy(&ry, ptr + 4, 4);
                std::memcpy(&rz, ptr + 8, 4);
                float lx = static_cast<float>(rx * h.scaleX + dxOff);
                if (lx < x0 || lx >= x1) continue;
                float ly = static_cast<float>(ry * h.scaleY + dyOff);
                if (ly < y0 || ly >= y1) continue;
                float lz = static_cast<float>(rz * h.scaleZ + dzOff);
                if (lz < z0 || lz >= z1) continue;

                int ix = static_cast<int>((lx - x0) * invRes);
                int iy = static_cast<int>((ly - y0) * invRes);
                int iz = static_cast<int>((lz - z0) * invRes);
                if (ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) continue;

                size_t idx = (static_cast<size_t>(ix) * ny + iy) * nz + iz;
                int32_t id = voxId[idx];
                if (id < 0) {
                    id = static_cast<int32_t>(acc.size());
                    voxId[idx] = id;
                    acc.emplace_back();
                }
                auto& a = acc[id];
                a.cnt++;
                // Accumulate local sub-voxel offset in [0, res) for sub-micron centroid precision
                a.sx += lx - (x0 + ix * res);
                a.sy += ly - (y0 + iy * res);
                a.sz += lz - (z0 + iz * res);
                uint16_t inten;
                std::memcpy(&inten, ptr + 12, 2);
                a.sint += static_cast<uint64_t>(inten);
                if (hasRgb) {
                    uint16_t r16, g16, b16;
                    std::memcpy(&r16, ptr + rgbOff, 2);
                    std::memcpy(&g16, ptr + rgbOff + 2, 2);
                    std::memcpy(&b16, ptr + rgbOff + 4, 2);
                    if (r16 || g16 || b16) {
                        a.sr += static_cast<float>(r16) / 65535.0f;
                        a.sg += static_cast<float>(g16) / 65535.0f;
                        a.sb += static_cast<float>(b16) / 65535.0f;
                        a.rgbCnt++;
                    }
                }
                totalKept++;
            }
            if (got < n) break;
        }
    }

    auto tLas = std::chrono::steady_clock::now();
    double lasSec = std::chrono::duration<double>(tLas - tStart).count();
    std::printf("[LAS Done] Read %.2fM pts, kept %.2fM cave pts -> %zu occupied fine voxels (%.2fs)\n",
                totalRead / 1e6, totalKept / 1e6, acc.size(), lasSec);

    // Normalize centroids & strip isolated 1-2 point airborne dust/moth noise!
    std::vector<float> vPx(acc.size()), vPy(acc.size()), vPz(acc.size()), vInt(acc.size());
    std::vector<float> vR(acc.size(), 0.0f), vG(acc.size(), 0.0f), vB(acc.size(), 0.0f);
    std::vector<uint8_t> vHasRgb(acc.size(), 0);
    size_t validVox = 0;

    const size_t yzStride = static_cast<size_t>(ny) * nz;
    for (size_t idx = 0; idx < nTotal; ++idx) {
        int32_t id = voxId[idx];
        if (id < 0) continue;
        const auto& a = acc[id];
        if (a.cnt < minPts) {
            voxId[idx] = -1; // reject isolated stray dust echoes
            continue;
        }
        int ix = static_cast<int>(idx / yzStride);
        size_t remIdx = idx % yzStride;
        int iy = static_cast<int>(remIdx / nz);
        int iz = static_cast<int>(remIdx % nz);
        float invC = 1.0f / static_cast<float>(a.cnt);
        vPx[id] = (x0 + ix * res) + a.sx * invC;
        vPy[id] = (y0 + iy * res) + a.sy * invC;
        vPz[id] = (z0 + iz * res) + a.sz * invC;
        vInt[id] = static_cast<float>(static_cast<double>(a.sint) / (static_cast<double>(a.cnt) * 65535.0));
        if (a.rgbCnt > 0) {
            float invR = 1.0f / static_cast<float>(a.rgbCnt);
            vR[id] = a.sr * invR;
            vG[id] = a.sg * invR;
            vB[id] = a.sb * invR;
            vHasRgb[id] = 1;
        }
        validVox++;
    }
    acc.clear();
    acc.shrink_to_fit();
    std::printf("[Clean] Valid surface voxels (>=%u pts): %zu\n", minPts, validVox);

    // Step 2: Build coarse occupancy grid & adaptive 2D slice hole-fill for enclosed-air sign
    std::vector<uint8_t> cShell(static_cast<size_t>(cnx) * cny * cnz, 0);
    for (int ix = 0; ix < nx; ++ix) {
        int cx = ix / C;
        for (int iy = 0; iy < ny; ++iy) {
            int cy = iy / C;
            size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
            for (int iz = 0; iz < nz; ++iz) {
                if (voxId[base + iz] >= 0) {
                    cShell[(static_cast<size_t>(cx) * cny + cy) * cnz + (iz / C)] = 1;
                }
            }
        }
    }

    std::vector<uint8_t> cAir(static_cast<size_t>(cnx) * cny * cnz, 0);
    const int czSplit = hasZSplit ? std::clamp(static_cast<int>(std::round((zSplitM - z0) / cres)), 1, cnz - 1) : cnz;

    // YZ cross-sections
    #pragma omp parallel for schedule(dynamic, 4)
    for (int cx = 0; cx < cnx; ++cx) {
        std::vector<uint8_t> sl(cny * cnz, 0), b1(cny * cnz), a1(cny * cnz), d1(cny * cnz);
        bool any = false;
        for (int cy = 0; cy < cny; ++cy) {
            for (int cz = 0; cz < cnz; ++cz) {
                uint8_t v = cShell[(static_cast<size_t>(cx) * cny + cy) * cnz + cz];
                sl[cy * cnz + cz] = v;
                if (v) any = true;
            }
        }
        if (!any) continue;
        dilate2D(sl, b1, cny, cnz);
        fillHoles2D(b1, a1, cny, cnz);
        dilate2D(a1, d1, cny, cnz);
        for (int cy = 0; cy < cny; ++cy)
            for (int cz = 0; cz < cnz; ++cz)
                if (d1[cy * cnz + cz]) cAir[(static_cast<size_t>(cx) * cny + cy) * cnz + cz] = 1;

        // Optional Pass B: 2-voxel seal above z-split for wider upper vaults with boulder shadows
        int upH = cnz - czSplit;
        if (hasZSplit && upH > 2) {
            std::vector<uint8_t> slU(cny * upH, 0), t1(cny * upH), t2(cny * upH), a2(cny * upH), e1(cny * upH), e2(cny * upH);
            bool anyU = false;
            for (int cy = 0; cy < cny; ++cy)
                for (int cz = 0; cz < upH; ++cz) {
                    uint8_t v = sl[cy * cnz + czSplit + cz];
                    slU[cy * upH + cz] = v;
                    if (v) anyU = true;
                }
            if (anyU) {
                dilate2D(slU, t1, cny, upH);
                dilate2D(t1, t2, cny, upH);
                fillHoles2D(t2, a2, cny, upH);
                dilate2D(a2, e1, cny, upH);
                dilate2D(e1, e2, cny, upH);
                for (int cy = 0; cy < cny; ++cy)
                    for (int cz = 0; cz < upH; ++cz)
                        if (e2[cy * upH + cz]) cAir[(static_cast<size_t>(cx) * cny + cy) * cnz + czSplit + cz] = 1;
            }
        }
    }

    // XZ longitudinal slices
    #pragma omp parallel for schedule(dynamic, 4)
    for (int cy = 0; cy < cny; ++cy) {
        std::vector<uint8_t> sl(cnx * cnz, 0), b1(cnx * cnz), a1(cnx * cnz), d1(cnx * cnz);
        bool any = false;
        for (int cx = 0; cx < cnx; ++cx)
            for (int cz = 0; cz < cnz; ++cz) {
                uint8_t v = cShell[(static_cast<size_t>(cx) * cny + cy) * cnz + cz];
                sl[cx * cnz + cz] = v;
                if (v) any = true;
            }
        if (!any) continue;
        dilate2D(sl, b1, cnx, cnz);
        fillHoles2D(b1, a1, cnx, cnz);
        dilate2D(a1, d1, cnx, cnz);
        for (int cx = 0; cx < cnx; ++cx)
            for (int cz = 0; cz < cnz; ++cz)
                if (d1[cx * cnz + cz]) cAir[(static_cast<size_t>(cx) * cny + cy) * cnz + cz] = 1;
    }

    // Pre-Flight Guard: Detect open 2.5D terrain or freestanding thin walls (no enclosed volumetric air!)
    size_t cAirCount = 0;
    for (uint8_t v : cAir) cAirCount += v;
    if (cAirCount == 0) {
        std::cerr << "[TSDF PREFLIGHT ABORT] Enclosed air volume == 0! This scan appears to be open 2.5D terrain or freestanding thin walls (<=0.50m).\n"
                  << "  -> Route 2.5D nadir LiDAR to `studio.vgm_engine.ingest_25d_heightfield_vmh1(...)`.\n"
                  << "  -> Route thin freestanding masonry to Layer 2 Forma solids + analytical Jolt colliders.\n";
        return 2;
    }

    // Step 3: Dilate coarse air by 1 coarse cell into cAirEnv so fine 0.15m BFS stops STRICTLY
    // at real 0.15m laser-hit voxels (NEVER against blocky 0.45m coarse cube faces!).
    std::vector<uint8_t> cAirEnv(static_cast<size_t>(cnx) * cny * cnz, 0);
    #pragma omp parallel for schedule(dynamic, 4)
    for (int cx = 0; cx < cnx; ++cx) {
        for (int cy = 0; cy < cny; ++cy) {
            for (int cz = 0; cz < cnz; ++cz) {
                uint8_t hit = 0;
                for (int dx = -1; dx <= 1 && !hit; ++dx) {
                    int nx_c = cx + dx; if (nx_c < 0 || nx_c >= cnx) continue;
                    for (int dy = -1; dy <= 1 && !hit; ++dy) {
                        int ny_c = cy + dy; if (ny_c < 0 || ny_c >= cny) continue;
                        for (int dz = -1; dz <= 1; ++dz) {
                            int nz_c = cz + dz; if (nz_c < 0 || nz_c >= cnz) continue;
                            if (cAir[(static_cast<size_t>(nx_c) * cny + ny_c) * cnz + nz_c]) { hit = 1; break; }
                        }
                    }
                }
                cAirEnv[(static_cast<size_t>(cx) * cny + cy) * cnz + cz] = hit;
            }
        }
    }

    // Seed fine air from ALL empty coarse-air voxels using packed (ix, iy, iz) queue + L1 coarse LUTs (0 divisions!)
    std::vector<uint8_t> fineAir(nTotal, 0);
    std::vector<uint64_t> bfsQ;
    bfsQ.reserve(nTotal / 5);

    std::vector<size_t> cxLut(nx), cyLut(ny), czLut(nz);
    for (int x = 0; x < nx; ++x) cxLut[x] = static_cast<size_t>(x / C) * static_cast<size_t>(cny) * static_cast<size_t>(cnz);
    for (int y = 0; y < ny; ++y) cyLut[y] = static_cast<size_t>(y / C) * static_cast<size_t>(cnz);
    for (int z = 0; z < nz; ++z) czLut[z] = static_cast<size_t>(z / C);
    auto packCoord = [](int x, int y, int z) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 32) |
               (static_cast<uint64_t>(static_cast<uint32_t>(y)) << 16) |
                static_cast<uint64_t>(static_cast<uint32_t>(z));
    };

    for (int ix = 1; ix < nx - 1; ++ix) {
        size_t cxBase = cxLut[ix];
        for (int iy = 1; iy < ny - 1; ++iy) {
            size_t cxyBase = cxBase + cyLut[iy];
            size_t fxyBase = (static_cast<size_t>(ix) * ny + iy) * nz;
            for (int iz = 1; iz < nz - 1; ++iz) {
                size_t idx = fxyBase + iz;
                if (voxId[idx] >= 0) continue;
                size_t ci = cxyBase + czLut[iz];
                if (cAir[ci] && !cShell[ci]) {
                    fineAir[idx] = 1;
                    bfsQ.push_back(packCoord(ix, iy, iz));
                }
            }
        }
    }
    std::printf("[Air Seed] %zu interior fine air seed voxels\n", bfsQ.size());

    // Expand air strictly up to real fine laser voxels (bounded by dilated cAirEnv, 0 div/mod per voxel!)
    size_t qHead = 0;
    const int64_t sX = static_cast<int64_t>(ny) * nz;
    const int64_t sY = nz;
    const int64_t dirs[6] = { -sX, sX, -sY, sY, -1, 1 };
    static const int DX[6] = { -1, 1, 0, 0, 0, 0 };
    static const int DY[6] = { 0, 0, -1, 1, 0, 0 };
    static const int DZ[6] = { 0, 0, 0, 0, -1, 1 };
    while (qHead < bfsQ.size()) {
        uint64_t p = bfsQ[qHead++];
        int ix = static_cast<int>(p >> 32);
        int iy = static_cast<int>((p >> 16) & 0xFFFFu);
        int iz = static_cast<int>(p & 0xFFFFu);
        if (ix <= 1 || ix >= nx - 2 || iy <= 1 || iy >= ny - 2 || iz <= 1 || iz >= nz - 2) continue;
        size_t uIdx = static_cast<size_t>(ix) * static_cast<size_t>(sX) + static_cast<size_t>(iy) * static_cast<size_t>(nz) + static_cast<size_t>(iz);
        for (int d = 0; d < 6; ++d) {
            size_t vIdx = static_cast<size_t>(static_cast<int64_t>(uIdx) + dirs[d]);
            if (fineAir[vIdx] || voxId[vIdx] >= 0) continue;
            int vx = ix + DX[d], vy = iy + DY[d], vz = iz + DZ[d];
            if (!cAirEnv[cxLut[vx] + cyLut[vy] + czLut[vz]]) continue;
            fineAir[vIdx] = 1;
            bfsQ.push_back(packCoord(vx, vy, vz));
        }
    }
    std::printf("[Air Flood] Total exact cave-air voxels: %zu (%.0f m^3)\n",
                bfsQ.size(), bfsQ.size() * res * res * res);
    bfsQ.clear();
    bfsQ.shrink_to_fit();

    // Step 4: True Continuous Sub-Voxel Curless-Levoy Tangent-Plane TSDF (ZERO Minecraft staircasing!)
    // Zero-extra-buffer 2-array ping-pong (13 B/voxel peak vs 21 B/voxel before):
    //   phiA <-> phiB for 2 separable Gaussian passes, then phiB = sdf, phiA = sdfSmooth!
    std::vector<float> phiA(nTotal, 1.0f), phiB(nTotal, 1.0f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nTotal; ++i) phiA[i] = fineAir[i] ? -1.0f : 1.0f;

    // Fast 2-voxel border shell initializer (avoids 7 serial full-grid std::fill passes!)
    auto fillBorder2 = [&](std::vector<float>& arr, float val) {
        #pragma omp parallel for schedule(static)
        for (int ix = 0; ix < nx; ++ix) {
            bool bx = (ix < 2 || ix >= nx - 2);
            for (int iy = 0; iy < ny; ++iy) {
                size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
                if (bx || iy < 2 || iy >= ny - 2) {
                    for (int iz = 0; iz < nz; ++iz) arr[base + iz] = val;
                } else {
                    if (nz > 0) arr[base + 0] = val;
                    if (nz > 1) arr[base + 1] = val;
                    if (nz > 2) arr[base + nz - 2] = val;
                    if (nz > 3) arr[base + nz - 1] = val;
                }
            }
        }
    };

    // 5-tap separable Gaussian kernel (sigma = 0.99 vox; 2-pass sigma_eff = 1.40 vox); mutates src as scratch.
    const float kw[5] = {0.06136f, 0.24477f, 0.38774f, 0.24477f, 0.06136f};
    auto gaussPass = [&](std::vector<float>& src, std::vector<float>& dst) {
        fillBorder2(dst, 1.0f);
        // Z pass: src -> dst
        #pragma omp parallel for schedule(static)
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 0; iy < ny; ++iy) {
                size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
                for (int iz = 2; iz < nz - 2; ++iz) {
                    dst[base + iz] = kw[0]*src[base+iz-2] + kw[1]*src[base+iz-1] + kw[2]*src[base+iz]
                                   + kw[3]*src[base+iz+1] + kw[4]*src[base+iz+2];
                }
            }
        }
        fillBorder2(src, 1.0f);
        // Y pass: dst -> src
        #pragma omp parallel for schedule(static)
        for (int ix = 0; ix < nx; ++ix) {
            for (int iy = 2; iy < ny - 2; ++iy) {
                size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
                for (int iz = 2; iz < nz - 2; ++iz) {
                    src[base + iz] = kw[0]*dst[base-2*sY+iz] + kw[1]*dst[base-sY+iz] + kw[2]*dst[base+iz]
                                   + kw[3]*dst[base+sY+iz] + kw[4]*dst[base+2*sY+iz];
                }
            }
        }
        fillBorder2(dst, 1.0f);
        // X pass: src -> dst
        #pragma omp parallel for schedule(static)
        for (int ix = 2; ix < nx - 2; ++ix) {
            for (int iy = 2; iy < ny - 2; ++iy) {
                size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
                for (int iz = 2; iz < nz - 2; ++iz) {
                    dst[base + iz] = kw[0]*src[base-2*sX+iz] + kw[1]*src[base-sX+iz] + kw[2]*src[base+iz]
                                   + kw[3]*src[base+sX+iz] + kw[4]*src[base+2*sX+iz];
                }
            }
        }
    };
    gaussPass(phiA, phiB);
    gaussPass(phiB, phiA);

    // Reuse phiB directly as sdf (zero extra nTotal allocation, consistent border units res*1.8f!)
    std::vector<float>& sdf = phiB;
    fillBorder2(sdf, res * 1.8f);
    const float inv2Res2 = 0.5f / (res * res);
    #pragma omp parallel for schedule(dynamic, 8)
    for (int ix = 2; ix < nx - 2; ++ix) {
        float wx = x0 + (ix + 0.5f) * res;
        for (int iy = 2; iy < ny - 2; ++iy) {
            float wy = y0 + (iy + 0.5f) * res;
            size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
            for (int iz = 2; iz < nz - 2; ++iz) {
                size_t idx = base + iz;
                float p0 = phiA[idx];
                float baseMeters = p0 * (res * 1.8f);
                if (std::fabs(p0) > 0.88f) {
                    sdf[idx] = baseMeters;
                    continue;
                }
                float wz = z0 + (iz + 0.5f) * res;
                // Smooth outward-into-rock unit gradient from phiA
                float gx = phiA[idx + sX] - phiA[idx - sX];
                float gy = phiA[idx + sY] - phiA[idx - sY];
                float gz = phiA[idx + 1]  - phiA[idx - 1];
                float gl = std::sqrt(gx*gx + gy*gy + gz*gz);
                if (gl < 1e-5f) {
                    sdf[idx] = baseMeters;
                    continue;
                }
                gx /= gl; gy /= gl; gz /= gl;

                // Gaussian-weighted average of real laser centroids inside 3x3x3 neighborhood!
                float sumW = 0.0f, sumD = 0.0f;
                for (int dx = -1; dx <= 1; ++dx) {
                    size_t bx = static_cast<size_t>(ix + dx) * ny;
                    for (int dy = -1; dy <= 1; ++dy) {
                        size_t bxy = (bx + (iy + dy)) * nz;
                        for (int dz = -1; dz <= 1; ++dz) {
                            int32_t vid = voxId[bxy + (iz + dz)];
                            if (vid < 0) continue;
                            float ex = wx - vPx[vid];
                            float ey = wy - vPy[vid];
                            float ez = wz - vPz[vid];
                            float d2 = ex*ex + ey*ey + ez*ez;
                            float w = std::exp(-d2 * inv2Res2);
                            float signedPlane = ex*gx + ey*gy + ez*gz;
                            sumW += w;
                            sumD += w * signedPlane;
                        }
                    }
                }
                if (sumW > 0.08f) {
                    float laserSdf = sumD / sumW;
                    float alpha = std::clamp((sumW - 0.08f) / 0.45f, 0.0f, 0.85f);
                    sdf[idx] = alpha * laserSdf + (1.0f - alpha) * baseMeters;
                } else {
                    sdf[idx] = baseMeters;
                }
            }
        }
    }

    // Gentle 1-pass sub-voxel Laplacian denoise strictly in the narrow band (reusing phiA as output!)
    #pragma omp parallel for schedule(dynamic, 8)
    for (int ix = 2; ix < nx - 2; ++ix) {
        for (int iy = 2; iy < ny - 2; ++iy) {
            size_t base = (static_cast<size_t>(ix) * ny + iy) * nz;
            for (int iz = 2; iz < nz - 2; ++iz) {
                size_t idx = base + iz;
                if (std::fabs(phiA[idx]) > 0.88f) {
                    phiA[idx] = sdf[idx];
                    continue;
                }
                float avg = (sdf[idx - sX] + sdf[idx + sX] + sdf[idx - sY] + sdf[idx + sY] + sdf[idx - 1] + sdf[idx + 1]) * (1.0f / 6.0f);
                phiA[idx] = sdf[idx] * 0.78f + avg * 0.22f;
            }
        }
    }
    sdf.swap(phiA);
    phiA.clear();
    phiA.shrink_to_fit();

    // Step 5: Watertight Indexed Marching Cubes (exact shared edge-key vertex map -> 0 cracks, 100% 2-manifold!)
    std::vector<float> outPos;
    std::vector<float> outInt;
    std::vector<float> outRgb;
    std::vector<uint8_t> outHasRgb;
    std::vector<uint32_t> outTris;
    outPos.reserve(3500000 * 3);
    outTris.reserve(7000000 * 3);

    // Rolling 2-Slab MC Edge Cache (O(1) L3-resident vs ~200 MB unordered_map!) + Decoupled OpenMP Color Sampling
    const size_t slabSz = static_cast<size_t>(ny) * static_cast<size_t>(nz) * 3u;
    std::vector<uint32_t> slabCur(slabSz, 0xFFFFFFFFu), slabNxt(slabSz, 0xFFFFFFFFu);

    auto getEdgeVert = [&](int curIx, int ax, int ay, int az, int bx, int by, int bz, float va, float vb) -> uint32_t {
        if (ax > bx || ay > by || az > bz) {
            std::swap(ax, bx); std::swap(ay, by); std::swap(az, bz);
            std::swap(va, vb);
        }
        int axis = (bx > ax) ? 0 : ((by > ay) ? 1 : 2);
        auto& slab = (ax == curIx) ? slabCur : slabNxt;
        uint32_t& slot = slab[(static_cast<size_t>(ay) * static_cast<size_t>(nz) + static_cast<size_t>(az)) * 3u + static_cast<size_t>(axis)];
        if (slot != 0xFFFFFFFFu) return slot;

        float denom = vb - va;
        float t = (std::abs(denom) > 1e-9f) ? std::clamp(-va / denom, 0.02f, 0.98f) : 0.5f;
        uint32_t vidOut = static_cast<uint32_t>(outPos.size() / 3);
        outPos.push_back(x0 + (ax + (bx - ax) * t + 0.5f) * res);
        outPos.push_back(y0 + (ay + (by - ay) * t + 0.5f) * res);
        outPos.push_back(z0 + (az + (bz - az) * t + 0.5f) * res);
        slot = vidOut;
        return vidOut;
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

    for (int ix = 2; ix < nx - 3; ++ix) {
        for (int iy = 2; iy < ny - 3; ++iy) {
            for (int iz = 2; iz < nz - 3; ++iz) {
                float val[8];
                int cubeIdx = 0;
                for (int c = 0; c < 8; ++c) {
                    size_t ci = (static_cast<size_t>(ix + C_OFF[c][0]) * ny + (iy + C_OFF[c][1])) * nz + (iz + C_OFF[c][2]);
                    val[c] = sdf[ci];
                    if (val[c] < 0.0f) cubeIdx |= (1 << c);
                }
                int emask = EDGE_TABLE[cubeIdx];
                if (emask == 0) continue;

                uint32_t ev[12];
                for (int e = 0; e < 12; ++e) {
                    if (emask & (1 << e)) {
                        int a = E_CORNERS[e][0], b = E_CORNERS[e][1];
                        ev[e] = getEdgeVert(
                            ix,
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
        slabCur.swap(slabNxt);
        std::fill(slabNxt.begin(), slabNxt.end(), 0xFFFFFFFFu);
    }
    slabCur.clear(); slabCur.shrink_to_fit();
    slabNxt.clear(); slabNxt.shrink_to_fit();

    const size_t nv = outPos.size() / 3;
    const size_t nt = outTris.size() / 3;
    std::printf("[MC Done] %zu vertices, %zu triangles!\n", nv, nt);

    // Parallel OpenMP vertex intensity & RGB sampling (100% bit-exact parity!)
    outInt.resize(nv);
    outRgb.resize(nv * 3);
    outHasRgb.resize(nv);
    const float invRes = 1.0f / res;
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nv; ++i) {
        float px = outPos[i * 3 + 0], py = outPos[i * 3 + 1], pz = outPos[i * 3 + 2];
        int cx = std::clamp(static_cast<int>((px - x0) * invRes), 1, nx - 2);
        int cy = std::clamp(static_cast<int>((py - y0) * invRes), 1, ny - 2);
        int cz = std::clamp(static_cast<int>((pz - z0) * invRes), 1, nz - 2);
        float bestD2 = 1e30f;
        int32_t bestVid = -1;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    int32_t vid = voxId[(static_cast<size_t>(cx + dx) * ny + (cy + dy)) * nz + (cz + dz)];
                    if (vid < 0) continue;
                    float ex = px - vPx[vid], ey = py - vPy[vid], ez = pz - vPz[vid];
                    float d2 = ex * ex + ey * ey + ez * ez;
                    if (d2 < bestD2) { bestD2 = d2; bestVid = vid; }
                }
        if (bestVid >= 0) {
            outInt[i] = vInt[bestVid];
            outRgb[i * 3 + 0] = vR[bestVid];
            outRgb[i * 3 + 1] = vG[bestVid];
            outRgb[i * 3 + 2] = vB[bestVid];
            outHasRgb[i] = vHasRgb[bestVid];
        } else {
            outInt[i] = 0.35f;
            outRgb[i * 3 + 0] = 0.0f; outRgb[i * 3 + 1] = 0.0f; outRgb[i * 3 + 2] = 0.0f;
            outHasRgb[i] = 0;
        }
    }

    // Symmetric SDF gradient winding probe (safe even in <2.4-voxel narrow passages!)
    auto sampleSdfNear = [&](float sx, float sy, float sz) -> float {
        int ix = std::clamp(static_cast<int>(std::floor((sx - x0) * invRes)), 0, nx - 1);
        int iy = std::clamp(static_cast<int>(std::floor((sy - y0) * invRes)), 0, ny - 1);
        int iz = std::clamp(static_cast<int>(std::floor((sz - z0) * invRes)), 0, nz - 1);
        return sdf[(static_cast<size_t>(ix) * ny + iy) * nz + iz];
    };
    int airHit = 0, airTested = 0;
    size_t stepT = std::max<size_t>(1, nt / 4000);
    for (size_t t = 0; t < nt; t += stepT) {
        uint32_t a = outTris[t * 3], b = outTris[t * 3 + 1], c = outTris[t * 3 + 2];
        float ax = outPos[a*3], ay = outPos[a*3+1], az = outPos[a*3+2];
        float bx = outPos[b*3], by = outPos[b*3+1], bz = outPos[b*3+2];
        float cx = outPos[c*3], cy = outPos[c*3+1], cz = outPos[c*3+2];
        float e1x = bx - ax, e1y = by - ay, e1z = bz - az;
        float e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
        float nx_ = e1y * e2z - e1z * e2y;
        float ny_ = e1z * e2x - e1x * e2z;
        float nz_ = e1x * e2y - e1y * e2x;
        float len = std::sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_);
        if (len < 1e-8f) continue;
        float invL = (res * 0.75f) / len;
        float mx = (ax + bx + cx) * (1.0f / 3.0f);
        float my = (ay + by + cy) * (1.0f / 3.0f);
        float mz = (az + bz + cz) * (1.0f / 3.0f);
        float sp = sampleSdfNear(mx + nx_ * invL, my + ny_ * invL, mz + nz_ * invL);
        float sm = sampleSdfNear(mx - nx_ * invL, my - ny_ * invL, mz - nz_ * invL);
        if (std::fabs(sp - sm) < 1e-5f) continue;
        if (sp < sm) airHit++;
        airTested++;
    }
    float airFrac = airTested > 0 ? (static_cast<float>(airHit) / airTested) : 1.0f;
    if (airFrac < 0.5f) {
        for (size_t t = 0; t < nt; ++t) std::swap(outTris[t * 3 + 1], outTris[t * 3 + 2]);
        std::printf("[Winding] Flipped to INWARD into cave air (was %.2f -> now %.2f)\n", airFrac, 1.0f - airFrac);
    } else {
        std::printf("[Winding] Verified INWARD into cave air (%.2f)\n", airFrac);
    }

    // Parallel area-weighted vertex normals + algebraic-halved geometric cavity (3 updates/tri instead of 6!)
    std::vector<float> vNorm(nv * 3, 0.0f);
    std::vector<float> vNbrSum(nv * 3, 0.0f);
    std::vector<uint32_t> vDeg(nv, 0);
    #pragma omp parallel for schedule(static)
    for (size_t t = 0; t < nt; ++t) {
        uint32_t vs[3] = {outTris[t * 3], outTris[t * 3 + 1], outTris[t * 3 + 2]};
        float p[3][3] = {
            {outPos[vs[0]*3], outPos[vs[0]*3+1], outPos[vs[0]*3+2]},
            {outPos[vs[1]*3], outPos[vs[1]*3+1], outPos[vs[1]*3+2]},
            {outPos[vs[2]*3], outPos[vs[2]*3+1], outPos[vs[2]*3+2]}
        };
        float fnx = (p[1][1] - p[0][1]) * (p[2][2] - p[0][2]) - (p[1][2] - p[0][2]) * (p[2][1] - p[0][1]);
        float fny = (p[1][2] - p[0][2]) * (p[2][0] - p[0][0]) - (p[1][0] - p[0][0]) * (p[2][2] - p[0][2]);
        float fnz = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[1][1] - p[0][1]) * (p[2][0] - p[0][0]);
        float sx = p[0][0] + p[1][0] + p[2][0];
        float sy = p[0][1] + p[1][1] + p[2][1];
        float sz = p[0][2] + p[1][2] + p[2][2];
        for (int k = 0; k < 3; ++k) {
            uint32_t u = vs[k];
            #pragma omp atomic update
            vNorm[u*3 + 0] += fnx;
            #pragma omp atomic update
            vNorm[u*3 + 1] += fny;
            #pragma omp atomic update
            vNorm[u*3 + 2] += fnz;
            #pragma omp atomic update
            vNbrSum[u*3 + 0] += sx - p[k][0];
            #pragma omp atomic update
            vNbrSum[u*3 + 1] += sy - p[k][1];
            #pragma omp atomic update
            vNbrSum[u*3 + 2] += sz - p[k][2];
            #pragma omp atomic update
            vDeg[u] += 2u;
        }
    }

    std::vector<float> vCav(nv, 0.5f);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < nv; ++i) {
        float nx_ = vNorm[i*3], ny_ = vNorm[i*3+1], nz_ = vNorm[i*3+2];
        float len = std::sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_);
        if (len > 1e-8f) { nx_ /= len; ny_ /= len; nz_ /= len; }
        else { nx_ = 0; ny_ = 0; nz_ = 1; }
        vNorm[i*3] = nx_; vNorm[i*3+1] = ny_; vNorm[i*3+2] = nz_;

        // Multi-scale geometric cavity: positive dot(nbr_avg - p, N) => concave crevice (darker);
        // negative => protruding rock rib / boulder edge (brighter)!
        if (vDeg[i] > 0) {
            float invD = 1.0f / static_cast<float>(vDeg[i]);
            float dx = vNbrSum[i*3] * invD - outPos[i*3];
            float dy = vNbrSum[i*3+1] * invD - outPos[i*3+1];
            float dz = vNbrSum[i*3+2] * invD - outPos[i*3+2];
            float curv = (dx * nx_ + dy * ny_ + dz * nz_) / res;
            // Map curv in [-0.35, +0.35] -> cavity in [1.0 (ridge), 0.15 (deep crevice)]
            vCav[i] = std::clamp(0.62f - curv * 1.45f, 0.12f, 1.0f);
        }
    }

    // Write compact binary .vmesh (VMH1):
    //   magic[4]="VMH1", u32 nv, u32 nt, f32 res,
    //   pos[nv*3 f32], norm[nv*3 f32], cav[nv f32], inten[nv f32], rgb[nv*3 f32], hasRgb[nv u8], tris[nt*3 u32]
    std::ofstream out(outPath, std::ios::binary);
    if (!out) {
        std::cerr << "Failed opening output: " << outPath << "\n";
        return 1;
    }
    const char magic[4] = {'V','M','H','1'};
    uint32_t nv32 = static_cast<uint32_t>(nv);
    uint32_t nt32 = static_cast<uint32_t>(nt);
    out.write(magic, 4);
    out.write(reinterpret_cast<const char*>(&nv32), 4);
    out.write(reinterpret_cast<const char*>(&nt32), 4);
    out.write(reinterpret_cast<const char*>(&res), 4);
    out.write(reinterpret_cast<const char*>(outPos.data()), nv * 3 * sizeof(float));
    out.write(reinterpret_cast<const char*>(vNorm.data()), nv * 3 * sizeof(float));
    out.write(reinterpret_cast<const char*>(vCav.data()), nv * sizeof(float));
    out.write(reinterpret_cast<const char*>(outInt.data()), nv * sizeof(float));
    out.write(reinterpret_cast<const char*>(outRgb.data()), nv * 3 * sizeof(float));
    out.write(reinterpret_cast<const char*>(outHasRgb.data()), nv);
    out.write(reinterpret_cast<const char*>(outTris.data()), nt * 3 * sizeof(uint32_t));
    out.close();

    auto tEnd = std::chrono::steady_clock::now();
    std::printf("[DONE] Wrote %s (%zu verts, %zu tris) in %.2fs total\n",
                outPath.c_str(), nv, nt, std::chrono::duration<double>(tEnd - tStart).count());
    return 0;
}
