// Random access leaf geometry (FractalGeometry/LeafStencil.swift): every vertex of every representative with
// one connectivity, from its control points and the connectivity's tables. Threads are (vertex, leaf); each
// kernel reads only the previous kernel's output, so a group of leaves is five dispatches.

#include <metal_stdlib>
using namespace metal;

struct LeafParams {
  uint controls;   // Control points per leaf
  uint fine;       // Fine vertices per leaf
  uint thickCount; // Thickened neighborhood vertices per leaf (0 without thickness)
  uint out;        // Output vertices per leaf
  uint leaves;     // Leaves in this group
};

// Fine vertex positions (xyz) and thicknesses (w): weighted sums of the control points
kernel void leafFine(constant LeafParams& P [[buffer(0)]], device const float* W [[buffer(1)]],
                     device const float4* controls [[buffer(2)]], device float4* fine [[buffer(3)]],
                     uint2 gid [[thread_position_in_grid]]) {
  uint v = gid.x, leaf = gid.y;
  if (v >= P.fine || leaf >= P.leaves) return;
  device const float* w = W + v * P.controls;
  device const float4* c = controls + leaf * P.controls;
  float4 s = 0;
  for (uint k = 0; k < P.controls; k++) s += w[k] * c[k];
  fine[leaf * P.fine + v] = s;
}

// Area weighted vertex normals over the triangles incident to each vertex (CSR: start[v] ..< start[v + 1] in
// incident, triangle vertices in tris), from positions in xyz
kernel void leafNormals(constant LeafParams& P [[buffer(0)]], constant uint& count [[buffer(1)]],
                        device const uint* start [[buffer(2)]], device const uint* incident [[buffer(3)]],
                        device const uint* tris [[buffer(4)]], device const float4* X [[buffer(5)]],
                        device float4* N [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  uint v = gid.x, leaf = gid.y;
  if (v >= count || leaf >= P.leaves) return;
  device const float4* x = X + leaf * count;
  float3 n = 0;
  for (uint k = start[v]; k < start[v + 1]; k++) {
    uint t = incident[k];
    float3 a = x[tris[3 * t]].xyz, b = x[tris[3 * t + 1]].xyz, c = x[tris[3 * t + 2]].xyz;
    n += cross(b - a, c - a);
  }
  float l = length(n);
  N[leaf * count + v] = float4(l > 0 ? n / l : n, 0);
}

// Offset vertices: fine vertex base[j] moved by offset[j] times its thickness along its normal
kernel void leafOffset(constant LeafParams& P [[buffer(0)]], constant uint& count [[buffer(1)]],
                       device const uint* base [[buffer(2)]], device const float* offset [[buffer(3)]],
                       device const float4* fine [[buffer(4)]], device const float4* N [[buffer(5)]],
                       device float4* Y [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  uint j = gid.x, leaf = gid.y;
  if (j >= count || leaf >= P.leaves) return;
  uint b = leaf * P.fine + base[j];
  float4 f = fine[b];
  Y[leaf * count + j] = float4(f.xyz + offset[j] * f.w * N[b].xyz, 0);
}

// Output vertices: positions as leafOffset, normals gathered from the thickened neighborhood (or the fine mesh)
kernel void leafOut(constant LeafParams& P [[buffer(0)]], device const uint* base [[buffer(1)]],
                    device const float* offset [[buffer(2)]], device const uint* normalSrc [[buffer(3)]],
                    device const float4* fine [[buffer(4)]], device const float4* N [[buffer(5)]],
                    device const float4* NY [[buffer(6)]], device float* positions [[buffer(7)]],
                    device float* normals [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
  uint i = gid.x, leaf = gid.y;
  if (i >= P.out || leaf >= P.leaves) return;
  uint b = leaf * P.fine + base[i];
  float4 f = fine[b];
  float3 p = f.xyz + offset[i] * f.w * N[b].xyz;
  float3 n = P.thickCount ? NY[leaf * P.thickCount + normalSrc[i]].xyz : N[leaf * P.fine + normalSrc[i]].xyz;
  uint o = 3 * (leaf * P.out + i);
  positions[o] = p.x; positions[o + 1] = p.y; positions[o + 2] = p.z;
  normals[o] = n.x; normals[o + 1] = n.y; normals[o + 2] = n.z;
}
