// Path tracer matching Mitsuba 0.4's 'path' integrator on the poster scenes: instanced triangle meshes with
// smooth vertex normals, a plastic ground plane, sky environment map plus directional sun, MIS with the power
// heuristic, Russian roulette from depth 5, and a Gaussian reconstruction filter (stddev 0.5 pixels).

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Uniforms {
  float4 camOrigin;   // xyz
  float4 camForward;  // xyz
  float4 camRight;    // xyz, scaled by tan(fov/2)
  float4 camUp;       // xyz, scaled by tan(fov/2) * height / width
  float4 sunDir;      // xyz: toward the sun
  float4 sunIrradiance;
  float4 goldEta;
  float4 goldK;
  uint2 fullSize;     // Full image size, defining the camera
  uint2 offset;       // Pixel offset of this render within the full image
  uint2 size;         // Size of this render
  uint sampleStart;   // Index of the first sample in this dispatch
  uint samples;       // Samples per pixel in this dispatch
  uint maxDepth;
  uint material;      // 0 = diffuse colors, 1 = gold
  uint envWidth;
  uint envHeight;
  uint seed;
  float groundDiffuse;
  float plasticEta;
  float plasticFdrInt;
  float plasticSpecularWeight;
  uint flags;         // 1 = ground plane, 2 = write the G-buffer from the first sample, 4 = shared jitter
  float2 jitter;      // With flag 4, the first sample's offset from the pixel center, the same for every pixel
};

struct RepInfo {
  uint vertexOffset;
  uint indexOffset;
  uint patchOffset;  // Analytic mode: first patch of this rep
  uint layers;       // Analytic mode: 0 = triangles, 1 = single surface, 2 = thickened (top and bottom)
  float4 color;
};

// MARK: Analytic Loop patches
//
// Each patch is an exact piece of the Loop limit surface: a quartic Bezier triangle, with a quartic thickness.
// Thickened surfaces are S + s h/2 N for s = +1 (top) and -1 (bottom, reversed orientation).

constant bool analytic [[function_constant(0)]];

struct Patch {
  float P[45];  // 15 control points relative to `origin`, (i,j,k) with k outer and j inner, barycentric (w,u,v)
  float H[15];
  float origin[3];  // The first control point, so small pieces keep full float precision
  float pad;
};

struct PatchEval {
  float3 S, Su, Sv;
  float h, hu, hv;
};

// Quartic Bezier triangle value and first derivatives: de Casteljau to the linear level, fully unrolled with
// constant indices so everything stays in registers
struct PatchRegs {
  float3 p[15];
  float h[15];
};

inline PatchRegs loadPatch(device const Patch& q) {
  PatchRegs r;
  r.p[0] = float3(q.P[0], q.P[1], q.P[2]);
  r.p[1] = float3(q.P[3], q.P[4], q.P[5]);
  r.p[2] = float3(q.P[6], q.P[7], q.P[8]);
  r.p[3] = float3(q.P[9], q.P[10], q.P[11]);
  r.p[4] = float3(q.P[12], q.P[13], q.P[14]);
  r.p[5] = float3(q.P[15], q.P[16], q.P[17]);
  r.p[6] = float3(q.P[18], q.P[19], q.P[20]);
  r.p[7] = float3(q.P[21], q.P[22], q.P[23]);
  r.p[8] = float3(q.P[24], q.P[25], q.P[26]);
  r.p[9] = float3(q.P[27], q.P[28], q.P[29]);
  r.p[10] = float3(q.P[30], q.P[31], q.P[32]);
  r.p[11] = float3(q.P[33], q.P[34], q.P[35]);
  r.p[12] = float3(q.P[36], q.P[37], q.P[38]);
  r.p[13] = float3(q.P[39], q.P[40], q.P[41]);
  r.p[14] = float3(q.P[42], q.P[43], q.P[44]);
  r.h[0] = q.H[0];
  r.h[1] = q.H[1];
  r.h[2] = q.H[2];
  r.h[3] = q.H[3];
  r.h[4] = q.H[4];
  r.h[5] = q.H[5];
  r.h[6] = q.H[6];
  r.h[7] = q.H[7];
  r.h[8] = q.H[8];
  r.h[9] = q.H[9];
  r.h[10] = q.H[10];
  r.h[11] = q.H[11];
  r.h[12] = q.H[12];
  r.h[13] = q.H[13];
  r.h[14] = q.H[14];
  return r;
}

inline PatchEval evalPatch(thread const PatchRegs& r, float u, float v) {
  float w = 1 - u - v;
  float3 a3_0_0 = w * r.p[0] + u * r.p[1] + v * r.p[5];
  float b3_0_0 = w * r.h[0] + u * r.h[1] + v * r.h[5];
  float3 a3_1_0 = w * r.p[1] + u * r.p[2] + v * r.p[6];
  float b3_1_0 = w * r.h[1] + u * r.h[2] + v * r.h[6];
  float3 a3_2_0 = w * r.p[2] + u * r.p[3] + v * r.p[7];
  float b3_2_0 = w * r.h[2] + u * r.h[3] + v * r.h[7];
  float3 a3_3_0 = w * r.p[3] + u * r.p[4] + v * r.p[8];
  float b3_3_0 = w * r.h[3] + u * r.h[4] + v * r.h[8];
  float3 a3_0_1 = w * r.p[5] + u * r.p[6] + v * r.p[9];
  float b3_0_1 = w * r.h[5] + u * r.h[6] + v * r.h[9];
  float3 a3_1_1 = w * r.p[6] + u * r.p[7] + v * r.p[10];
  float b3_1_1 = w * r.h[6] + u * r.h[7] + v * r.h[10];
  float3 a3_2_1 = w * r.p[7] + u * r.p[8] + v * r.p[11];
  float b3_2_1 = w * r.h[7] + u * r.h[8] + v * r.h[11];
  float3 a3_0_2 = w * r.p[9] + u * r.p[10] + v * r.p[12];
  float b3_0_2 = w * r.h[9] + u * r.h[10] + v * r.h[12];
  float3 a3_1_2 = w * r.p[10] + u * r.p[11] + v * r.p[13];
  float b3_1_2 = w * r.h[10] + u * r.h[11] + v * r.h[13];
  float3 a3_0_3 = w * r.p[12] + u * r.p[13] + v * r.p[14];
  float b3_0_3 = w * r.h[12] + u * r.h[13] + v * r.h[14];
  float3 a2_0_0 = w * a3_0_0 + u * a3_1_0 + v * a3_0_1;
  float b2_0_0 = w * b3_0_0 + u * b3_1_0 + v * b3_0_1;
  float3 a2_1_0 = w * a3_1_0 + u * a3_2_0 + v * a3_1_1;
  float b2_1_0 = w * b3_1_0 + u * b3_2_0 + v * b3_1_1;
  float3 a2_2_0 = w * a3_2_0 + u * a3_3_0 + v * a3_2_1;
  float b2_2_0 = w * b3_2_0 + u * b3_3_0 + v * b3_2_1;
  float3 a2_0_1 = w * a3_0_1 + u * a3_1_1 + v * a3_0_2;
  float b2_0_1 = w * b3_0_1 + u * b3_1_1 + v * b3_0_2;
  float3 a2_1_1 = w * a3_1_1 + u * a3_2_1 + v * a3_1_2;
  float b2_1_1 = w * b3_1_1 + u * b3_2_1 + v * b3_1_2;
  float3 a2_0_2 = w * a3_0_2 + u * a3_1_2 + v * a3_0_3;
  float b2_0_2 = w * b3_0_2 + u * b3_1_2 + v * b3_0_3;
  float3 a1_0_0 = w * a2_0_0 + u * a2_1_0 + v * a2_0_1;
  float b1_0_0 = w * b2_0_0 + u * b2_1_0 + v * b2_0_1;
  float3 a1_1_0 = w * a2_1_0 + u * a2_2_0 + v * a2_1_1;
  float b1_1_0 = w * b2_1_0 + u * b2_2_0 + v * b2_1_1;
  float3 a1_0_1 = w * a2_0_1 + u * a2_1_1 + v * a2_0_2;
  float b1_0_1 = w * b2_0_1 + u * b2_1_1 + v * b2_0_2;
  PatchEval e;
  e.S = w * a1_0_0 + u * a1_1_0 + v * a1_0_1;
  e.Su = 4 * (a1_1_0 - a1_0_0);
  e.Sv = 4 * (a1_0_1 - a1_0_0);
  e.h = w * b1_0_0 + u * b1_1_0 + v * b1_0_1;
  e.hu = 4 * (b1_1_0 - b1_0_0);
  e.hv = 4 * (b1_0_1 - b1_0_0);
  return e;
}


// Ray against one layer (s = 0 or +-1/2): Newton on S + s h N - (o + t d) = 0, started from the flat triangle.
// The Jacobian drops the h dN term, which is curvature times thickness.
// o is relative to the patch origin; noise is the float resolution of ray positions near the patch
inline bool intersectLayer(thread const PatchRegs& q, float s, float3 o, float3 d, float tmin, float tmax,
                           float noise, thread float& tOut, thread float2& uvOut) {
  float3 p0 = q.p[0], p1 = q.p[4], p2 = q.p[14];
  float3 nf = normalize(cross(p1 - p0, p2 - p0));
  p0 += s * q.h[0] * nf;
  p1 += s * q.h[4] * nf;
  p2 += s * q.h[14] * nf;
  // Flat triangle guess (Moller-Trumbore, unclamped)
  float3 e1 = p1 - p0, e2 = p2 - p0, pv = cross(d, e2);
  float det = dot(e1, pv);
  if (abs(det) < 1e-20f) return false;
  float inv = 1 / det;
  float3 tv = o - p0;
  float u = dot(tv, pv) * inv;
  float3 qv = cross(tv, e1);
  float v = dot(d, qv) * inv, t = dot(e2, qv) * inv;
  if (u < -0.5f || v < -0.5f || u + v > 1.5f) return false;
  u = clamp(u, 0.0f, 1.0f);
  v = clamp(v, 0.0f, 1.0f - u);
  // Domain resolution: positional noise over the piece size
  float tol = max(2e-6f, 4 * noise / (length(e1) + length(e2)));
  for (int it = 0; it < 8; it++) {
    PatchEval e = evalPatch(q, u, v);
    float3 N = normalize(cross(e.Su, e.Sv));
    float3 Q = e.S + s * e.h * N, Qu = e.Su + s * e.hu * N, Qv = e.Sv + s * e.hv * N;
    float3 F = Q - (o + t * d);
    // Solve [Qu Qv -d] x = -F by Cramer's rule
    float3 c = cross(Qv, -d);
    float D = dot(Qu, c);
    if (abs(D) < 1e-30f) return false;
    float iD = 1 / D;
    float du = -dot(F, c) * iD;
    float dv = -dot(Qu, cross(F, -d)) * iD;
    float dt = -dot(Qu, cross(Qv, F)) * iD;
    u += du;
    v += dv;
    t += dt;
    if (u < -0.25f || v < -0.25f || u + v > 1.25f) return false;
    // Converged once the step is below the domain resolution
    if (abs(du) + abs(dv) < tol) break;
    if (it == 7) return false;
  }
  const float eps = 1e-5f + tol;
  if (u < -eps || v < -eps || u + v > 1 + eps || t <= tmin || t >= tmax) return false;
  tOut = t;
  uvOut = float2(u, v);
  return true;
}

struct PatchPayload {
  float2 uv;
  uint layer;
};

struct BoxHit {
  bool accept [[accept_intersection]];
  float distance [[distance]];
};

[[intersection(bounding_box, triangle_data, instancing, world_space_data)]]
BoxHit quarticIntersection(float3 o [[origin]], float3 d [[direction]], float tmin [[min_distance]],
                           float tmax [[max_distance]], uint prim [[primitive_id]], uint uid [[user_instance_id]],
                           ray_data PatchPayload& payload [[payload]],
                           device const Patch* patches [[buffer(0)]], device const RepInfo* reps [[buffer(1)]]) {
  RepInfo rep = reps[uid];
  device const Patch& patch = patches[rep.patchOffset + prim];
  PatchRegs q = loadPatch(patch);
  float3 origin = float3(patch.origin[0], patch.origin[1], patch.origin[2]);
  // Float resolution of points along the ray near the patch, in object space
  float noise = 1.2e-7f * (length(o) + length(origin));
  o -= origin;
  BoxHit r;
  r.accept = false;
  r.distance = tmax;
  float t;
  float2 uv;
  if (rep.layers == 1) {
    if (intersectLayer(q, 0, o, d, tmin, tmax, noise, t, uv)) {
      r.accept = true;
      r.distance = t;
      payload.uv = uv;
      payload.layer = 0;
    }
  } else {
    for (uint l = 0; l < 2; l++) {
      if (intersectLayer(q, l == 0 ? 0.5f : -0.5f, o, d, tmin, r.distance, noise, t, uv)) {
        r.accept = true;
        r.distance = t;
        payload.uv = uv;
        payload.layer = l;
      }
    }
  }
  return r;
}

typedef intersection_function_table<triangle_data, instancing, world_space_data> PatchTable;

// MARK: Random numbers

inline uint hash(uint x) {
  x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
  return x;
}

struct Rng {
  uint state;
  float next() {
    state = state * 747796405u + 2891336453u;
    uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    w = (w >> 22u) ^ w;
    return float(w >> 8) * (1.0f / 16777216.0f);
  }
};

// MARK: Sampling helpers

inline float3x3 frameFromNormal(float3 n) {
  float s = n.z >= 0 ? 1.0f : -1.0f;
  float a = -1.0f / (s + n.z);
  float b = n.x * n.y * a;
  float3 t = float3(1 + s * n.x * n.x * a, s * b, -s * n.x);
  float3 bt = float3(b, s + n.y * n.y * a, -n.y);
  return float3x3(t, bt, n);
}

inline float3 cosineHemisphere(float2 u) {
  float r = sqrt(u.x), phi = 2 * M_PI_F * u.y;
  return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0f, 1 - u.x)));
}

inline float powerHeuristic(float a, float b) {
  a *= a; b *= b;
  return a / (a + b);
}

// Mitsuba's fresnelDielectricExt
inline float fresnelDielectric(float cosThetaI, float eta) {
  float scale = cosThetaI > 0 ? 1 / eta : eta;
  float cosThetaTSqr = 1 - (1 - cosThetaI * cosThetaI) * (scale * scale);
  if (cosThetaTSqr <= 0) return 1;
  float ci = abs(cosThetaI), ct = sqrt(cosThetaTSqr);
  float rs = (ci - eta * ct) / (ci + eta * ct);
  float rp = (eta * ci - ct) / (eta * ci + ct);
  return 0.5f * (rs * rs + rp * rp);
}

// Mitsuba's fresnelConductorExact, per channel
inline float3 fresnelConductor(float cosThetaI, float3 eta, float3 k) {
  float c2 = cosThetaI * cosThetaI, s2 = 1 - c2, s4 = s2 * s2;
  float3 temp1 = eta * eta - k * k - s2;
  float3 a2pb2 = sqrt(temp1 * temp1 + 4 * k * k * eta * eta);
  float3 a = sqrt(0.5f * (a2pb2 + temp1));
  float3 term1 = a2pb2 + c2, term2 = 2 * cosThetaI * a;
  float3 rs2 = (term1 - term2) / (term1 + term2);
  float3 term3 = a2pb2 * c2 + s4, term4 = term2 * s2;
  float3 rp2 = rs2 * (term3 - term4) / (term3 + term4);
  return 0.5f * (rp2 + rs2);
}

// MARK: Environment map

inline float2 envUV(float3 d) {
  float phi = atan2(d.x, d.y);
  if (phi < 0) phi += 2 * M_PI_F;
  float theta = acos(clamp(d.z, -1.0f, 1.0f));
  return float2(phi * (0.5f / M_PI_F), theta * (1 / M_PI_F));
}

inline float3 envLookup(constant Uniforms& U, device const float4* env, float3 d) {
  float2 uv = envUV(d);
  float x = uv.x * U.envWidth - 0.5f, y = uv.y * U.envHeight - 0.5f;
  float fx = floor(x), fy = floor(y);
  float tx = x - fx, ty = y - fy;
  int x0 = int(fx), y0 = int(fy);
  int w = int(U.envWidth), h = int(U.envHeight);
  int xa = (x0 % w + w) % w, xb = (x0 + 1) % w;
  int ya = clamp(y0, 0, h - 1), yb = clamp(y0 + 1, 0, h - 1);
  float3 a = mix(env[ya * w + xa].xyz, env[ya * w + xb].xyz, tx);
  float3 b = mix(env[yb * w + xa].xyz, env[yb * w + xb].xyz, tx);
  return mix(a, b, ty);
}

// Pdf (solid angle) of sampling direction d from the piecewise constant texel distribution
inline float envPdf(constant Uniforms& U, device const float* pdfTable, float3 d) {
  float2 uv = envUV(d);
  int x = min(int(uv.x * U.envWidth), int(U.envWidth) - 1);
  int y = min(int(uv.y * U.envHeight), int(U.envHeight) - 1);
  float sinTheta = sqrt(max(1e-12f, 1 - d.z * d.z));
  return pdfTable[y * U.envWidth + x] / sinTheta;
}

inline uint upperBound(device const float* cdf, uint n, float u) {
  // First index i in [0,n) with cdf[i+1] > u, for cdf of length n+1
  uint lo = 0, hi = n;
  while (lo < hi) {
    uint mid = (lo + hi) / 2;
    if (cdf[mid + 1] <= u) lo = mid + 1; else hi = mid;
  }
  return min(lo, n - 1);
}

inline float3 envSample(constant Uniforms& U, device const float* marginal, device const float* conditional,
                        float2 u, thread float2& texel) {
  uint w = U.envWidth, h = U.envHeight;
  uint y = upperBound(marginal, h, u.x);
  float dy = (u.x - marginal[y]) / max(1e-12f, marginal[y + 1] - marginal[y]);
  device const float* row = conditional + y * (w + 1);
  uint x = upperBound(row, w, u.y);
  float dx = (u.y - row[x]) / max(1e-12f, row[x + 1] - row[x]);
  texel = float2(x, y);
  float phi = (x + dx) / w * 2 * M_PI_F, theta = (y + dy) / h * M_PI_F;
  return float3(sin(phi) * sin(theta), cos(phi) * sin(theta), cos(theta));
}

// MARK: Scene intersection

struct Hit {
  bool hit;
  bool ground;
  float t;
  float3 p;
  float3 ng;     // Geometric normal
  float3 ns;     // Shading normal
  float3 color;
  float eps;     // Ray offset scale near this point
};

// NESTED_LEVELS > 2: nested instancing (self-similar instance DAG); the leaf instance's user ID is the rep
#ifndef NESTED_LEVELS
#define NESTED_LEVELS 2
#endif
#if NESTED_LEVELS > 2
typedef intersector<triangle_data, instancing, max_levels<NESTED_LEVELS>, world_space_data> Intersector;
#define LEAF_USER_ID(r) ((r).user_instance_id[(r).instance_count - 1])
#else
typedef intersector<triangle_data, instancing, world_space_data> Intersector;
#define LEAF_USER_ID(r) ((r).user_instance_id)
#endif

inline Hit traceScene(constant Uniforms& U, instance_acceleration_structure accel, float3 o, float3 d, float tmin,
                      device const packed_float3* positions, device const packed_float3* normals,
                      device const uint* indices, device const RepInfo* reps, device const Patch* patches,
                      PatchTable table) {
  Hit h;
  h.hit = false;
  h.ground = false;
  h.t = INFINITY;
  Intersector isect;
  if (!analytic) isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  ray r(o, d, tmin, INFINITY);
  PatchPayload payload;
#if NESTED_LEVELS > 2
  auto result = isect.intersect(r, accel, 0xff);  // Analytic patches aren't supported with nested instancing
#else
  auto result = analytic ? isect.intersect(r, accel, 0xff, table, payload) : isect.intersect(r, accel, 0xff);
#endif
  if (analytic && result.type == intersection_type::bounding_box) {
    h.hit = true;
    h.t = result.distance;
    RepInfo rep = reps[LEAF_USER_ID(result)];
    device const Patch& patch = patches[rep.patchOffset + result.primitive_id];
    PatchRegs q = loadPatch(patch);
    PatchEval e = evalPatch(q, payload.uv.x, payload.uv.y);
    e.S += float3(patch.origin[0], patch.origin[1], patch.origin[2]);
    float s = rep.layers == 1 ? 0.0f : payload.layer == 0 ? 0.5f : -0.5f;
    float3 N = normalize(cross(e.Su, e.Sv));
    float3 pObj = e.S + s * e.h * N;
    float3 gObj = cross(e.Su + s * e.hu * N, e.Sv + s * e.hv * N) * (payload.layer == 1 ? -1.0f : 1.0f);
    float4x3 m = result.object_to_world_transform;
    float3x3 L = float3x3(m[0], m[1], m[2]);
    h.p = L * pObj + m[3];
    h.ng = h.ns = normalize(L * gObj);
    h.color = rep.color.xyz;
    float sc = length(m[0]);
    h.eps = 1e-4f * sc + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  } else if (result.type == intersection_type::triangle) {
    h.hit = true;
    h.t = result.distance;
    RepInfo rep = reps[LEAF_USER_ID(result)];
    uint base = rep.indexOffset + 3 * result.primitive_id;
    uint i0 = indices[base] + rep.vertexOffset, i1 = indices[base + 1] + rep.vertexOffset,
         i2 = indices[base + 2] + rep.vertexOffset;
    float2 b = result.triangle_barycentric_coord;
    float3 p0 = positions[i0], p1 = positions[i1], p2 = positions[i2];
    float3 pObj = (1 - b.x - b.y) * p0 + b.x * p1 + b.y * p2;
    float3 nObj = (1 - b.x - b.y) * float3(normals[i0]) + b.x * float3(normals[i1]) + b.y * float3(normals[i2]);
    float3 gObj = cross(p1 - p0, p2 - p0);
    float4x3 m = result.object_to_world_transform;
    float3x3 L = float3x3(m[0], m[1], m[2]);
    h.p = L * pObj + m[3];
    h.ns = normalize(L * nObj);
    h.ng = normalize(L * gObj);
    h.color = rep.color.xyz;
    float s = length(m[0]);
    h.eps = 1e-4f * s + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  }
  if (U.flags & 1) {
    // Ground disk at z = 0 with radius 1e5, visible from above
    if (d.z < 0 && o.z > 0) {
      float t = -o.z / d.z;
      if (t > tmin && t < h.t) {
        float3 p = o + t * d;
        if (p.x * p.x + p.y * p.y < 1e10f) {
          h.hit = true;
          h.ground = true;
          h.t = t;
          h.p = float3(p.x, p.y, 0);
          h.ng = h.ns = float3(0, 0, 1);
          h.color = float3(U.groundDiffuse);
          h.eps = 4e-6f * max(max(abs(p.x), abs(p.y)), 1.0f);
        }
      }
    }
  }
  return h;
}

inline bool occluded(constant Uniforms& U, instance_acceleration_structure accel, float3 o, float3 d, float tmin,
                     PatchTable table) {
  Intersector isect;
  if (!analytic) isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  isect.accept_any_intersection(true);
  ray r(o, d, tmin, INFINITY);
  PatchPayload payload;
#if NESTED_LEVELS > 2
  auto result = isect.intersect(r, accel, 0xff);  // Analytic patches aren't supported with nested instancing
#else
  auto result = analytic ? isect.intersect(r, accel, 0xff, table, payload) : isect.intersect(r, accel, 0xff);
#endif
  if (result.type != intersection_type::none) return true;
  return (U.flags & 1) && d.z < 0 && o.z > 0;
}

// MARK: Integrator

kernel void pathTrace(constant Uniforms& U [[buffer(0)]],
                      instance_acceleration_structure accel [[buffer(1)]],
                      device const packed_float3* positions [[buffer(2)]],
                      device const packed_float3* normals [[buffer(3)]],
                      device const uint* indices [[buffer(4)]],
                      device const RepInfo* reps [[buffer(5)]],
                      device const float4* env [[buffer(6)]],
                      device const float* envMarginal [[buffer(7)]],
                      device const float* envConditional [[buffer(8)]],
                      device const float* envPdfTable [[buffer(9)]],
                      device const float* filterTable [[buffer(10)]],
                      device float4* accum [[buffer(11)]],
                      device float4* gbuffer [[buffer(12)]],
                      device const Patch* patches [[buffer(13)]],
                      PatchTable table [[buffer(14), function_constant(analytic)]],
                      uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= U.size.x || gid.y >= U.size.y) return;
  uint pixelIndex = gid.y * U.size.x + gid.x;
  uint2 pixel = gid + U.offset;
  float4 sum = 0;

  for (uint s = 0; s < U.samples; s++) {
    uint sampleIndex = U.sampleStart + s;
    Rng rng;
    rng.state = hash(hash(pixel.x + hash(pixel.y + hash(U.seed))) ^ hash(sampleIndex * 0x9e3779b9u + 0x632be5abu));

    // Gaussian filter: importance sample the pixel offset from the tabulated inverse CDF
    float fx = filterTable[min(uint(rng.next() * 1024), 1023u)];
    float fy = filterTable[min(uint(rng.next() * 1024), 1023u)];
    // Temporal antialiasing jitters the whole camera per frame instead (flag 4), keeping the first sample
    // and the G-buffer on one ray
    bool shared = (U.flags & 4) && s == 0;
    if (shared) {
      fx = U.jitter.x;
      fy = U.jitter.y;
    }
    float px = pixel.x + 0.5f + fx, py = pixel.y + 0.5f + fy;
    float sx = 2 * px / U.fullSize.x - 1, sy = 1 - 2 * py / U.fullSize.y;
    float3 d = normalize(U.camForward.xyz + sx * U.camRight.xyz + sy * U.camUp.xyz);
    float3 o = U.camOrigin.xyz;

    float3 L = 0, T = 1;
    float alpha = 0;
    bool specular = true;  // Previous bounce was a delta (or camera)
    float bsdfPdf = 0;
    float tmin = 0.1f;  // Mitsuba nearClip
    // G-buffer for denoising: (shading normal, view depth), (albedo, kind: 0 sky, 1 fractal, 2 ground)
    // It comes from the ray through the pixel center, or with shared jitter from the first sample's ray, so
    // that it agrees with the color and moves only with the camera jitter from frame to frame.
    if ((U.flags & 2) && s == 0 && U.sampleStart == 0) {
      float2 j = (U.flags & 4) ? U.jitter : float2(0);
      float cx = 2 * (pixel.x + 0.5f + j.x) / U.fullSize.x - 1, cy = 1 - 2 * (pixel.y + 0.5f + j.y) / U.fullSize.y;
      float3 dc = normalize(U.camForward.xyz + cx * U.camRight.xyz + cy * U.camUp.xyz);
      float4 g0 = float4(0, 0, 0, INFINITY), g1 = float4(1, 1, 1, 0);
      Hit h = traceScene(U, accel, o, dc, tmin, positions, normals, indices, reps, patches, table);
      if (h.hit) {
        // Albedo divides out of the noisy signal so that patch color edges survive filtering; gold keeps its
        // full signal (albedo 1)
        bool goldHit = !h.ground && U.material == 1;
        float3 albedo = goldHit ? float3(1) : max(h.color, float3(0.02f));
        float3 n = h.ns;
        float z = h.t * dot(dc, U.camForward.xyz);
        float kind = 1;
        if (h.ground) {
          // The ground is a mirror over a dim diffuse base, so its noisy signal is mostly the reflection:
          // describe ground pixels by what they reflect (kind 2), or by the sky (kind 3, no further edges)
          float3 r = reflect(dc, h.ng);
          Hit m = traceScene(U, accel, h.p + h.ng * h.eps, r, h.eps, positions, normals, indices, reps, patches, table);
          kind = m.hit && !m.ground ? 2 : 3;
          albedo = m.hit && !m.ground && U.material != 1 ? max(m.color, float3(0.02f)) : float3(1);
          n = m.hit ? m.ns : h.ng;
          z += m.hit ? m.t * dot(dc, U.camForward.xyz) : 0;
        }
        g0 = float4(n, z);
        g1 = float4(albedo, kind);
      }
      gbuffer[2 * pixelIndex] = g0;
      gbuffer[2 * pixelIndex + 1] = g1;
    }

    for (uint depth = 1;; depth++) {
      Hit h = traceScene(U, accel, o, d, tmin, positions, normals, indices, reps, patches, table);
      if (!h.hit) {
        float3 Le = envLookup(U, env, d);
        if (specular) L += T * Le;
        else L += T * Le * powerHeuristic(bsdfPdf, envPdf(U, envPdfTable, d));
        break;
      }
      if (depth == 1) alpha = 1;
      if (depth >= U.maxDepth) break;

      float3 wi = -d;
      float3 ns = h.ns;
      float cosI = dot(ns, wi);
      if (cosI <= 0) break;  // One sided BSDFs in the shading frame, as in Mitsuba
      float3x3 F = frameFromNormal(ns);
      bool gold = !h.ground && U.material == 1;

      // Material constants
      float Fi = 0, probSpecular = 0;
      float3 diffuse = h.color;
      if (h.ground) {
        Fi = fresnelDielectric(cosI, U.plasticEta);
        probSpecular = Fi * U.plasticSpecularWeight / (Fi * U.plasticSpecularWeight + (1 - Fi) * (1 - U.plasticSpecularWeight));
        diffuse = float3(U.groundDiffuse) / (1 - U.plasticFdrInt);
      }

      float sideEps = h.eps;
      // Emitter sampling (diffuse components only)
      if (!gold) {
        // Sun: directional light, delta in direction so no MIS
        float3 wo = U.sunDir.xyz;
        float cosO = dot(ns, wo);
        if (cosO > 0) {
          float3 off = h.ng * (dot(h.ng, wo) > 0 ? sideEps : -sideEps);
          if (!occluded(U, accel, h.p + off, wo, sideEps, table)) {
            float3 f = diffuse * (cosO / M_PI_F);
            if (h.ground) f *= (1 - Fi) * (1 - fresnelDielectric(cosO, U.plasticEta)) / (U.plasticEta * U.plasticEta);
            L += T * f * U.sunIrradiance.xyz;
          }
        }
        // Sky
        float2 texel;
        float3 we = envSample(U, envMarginal, envConditional, float2(rng.next(), rng.next()), texel);
        float cosE = dot(ns, we);
        if (cosE > 0) {
          float lightPdf = envPdf(U, envPdfTable, we);
          float3 off = h.ng * (dot(h.ng, we) > 0 ? sideEps : -sideEps);
          if (lightPdf > 0 && !occluded(U, accel, h.p + off, we, sideEps, table)) {
            float3 f = diffuse * (cosE / M_PI_F);
            float pdfB = cosE / M_PI_F;
            if (h.ground) {
              f *= (1 - Fi) * (1 - fresnelDielectric(cosE, U.plasticEta)) / (U.plasticEta * U.plasticEta);
              pdfB *= 1 - probSpecular;
            }
            L += T * f * envLookup(U, env, we) / lightPdf * powerHeuristic(lightPdf, pdfB);
          }
        }
      }

      // BSDF sampling
      float3 wo;
      if (gold) {
        wo = 2 * cosI * ns - wi;
        T *= fresnelConductor(cosI, U.goldEta.xyz, U.goldK.xyz);
        specular = true;
      } else if (h.ground && rng.next() < probSpecular) {
        wo = float3(-wi.x, -wi.y, wi.z);
        // Fi / probSpecular, with specular reflectance 1
        T *= Fi / probSpecular;
        specular = true;
      } else {
        float3 local = cosineHemisphere(float2(rng.next(), rng.next()));
        wo = F * local;
        float cosO = local.z;
        if (cosO <= 0) break;
        if (h.ground) {
          T *= diffuse * ((1 - Fi) * (1 - fresnelDielectric(cosO, U.plasticEta)) / (U.plasticEta * U.plasticEta) / (1 - probSpecular));
          bsdfPdf = (1 - probSpecular) * cosO / M_PI_F;
        } else {
          T *= diffuse;
          bsdfPdf = cosO / M_PI_F;
        }
        specular = false;
      }

      // Russian roulette, as Mitsuba (rrDepth 5)
      if (depth >= 5) {
        float q = min(max(T.x, max(T.y, T.z)), 0.95f);
        if (rng.next() >= q) break;
        T /= q;
      }

      o = h.p + h.ng * (dot(h.ng, wo) > 0 ? sideEps : -sideEps);
      d = wo;
      tmin = sideEps;
    }
    if (all(isfinite(L))) sum += float4(L, alpha);
  }
  accum[pixelIndex] += sum;
}

// MARK: Display

kernel void tonemap(device const float4* accum [[buffer(0)]],
                    constant float4& params [[buffer(1)]],  // x = scale (key / log average), y = 1/white^2, z = 1/samples
                    constant uint2& size [[buffer(2)]],
                    texture2d<float, access::write> out [[texture(0)]],
                    uint2 gid [[thread_position_in_grid]]) {
  uint w = out.get_width(), h = out.get_height();
  if (gid.x >= w || gid.y >= h) return;
  float3 rgb;
  if (size.x == w && size.y == h) {
    rgb = accum[gid.y * size.x + gid.x].xyz * params.z;
  } else {
    // Bilinear upscaling from the accumulation resolution
    float2 src = (float2(gid) + 0.5f) * float2(size) / float2(w, h) - 0.5f;
    int2 i0 = int2(floor(src));
    float2 f = src - float2(i0);
    auto at = [&](int x, int y) {
      uint2 c = uint2(clamp(int2(x, y), int2(0), int2(size) - 1));
      return accum[c.y * size.x + c.x].xyz;
    };
    rgb = mix(mix(at(i0.x, i0.y), at(i0.x + 1, i0.y), f.x), mix(at(i0.x, i0.y + 1), at(i0.x + 1, i0.y + 1), f.x), f.y)
          * params.z;
  }
  float lum = dot(rgb, float3(0.212671f, 0.715160f, 0.072169f));
  float Ls = lum * params.x;
  float Ld = Ls * (1 + Ls * params.y) / (1 + Ls);
  rgb = clamp(rgb * (Ld / max(lum, 1e-10f)), 0.0f, 1.0f);
  rgb = select(1.055f * pow(rgb, 1 / 2.4f) - 0.055f, 12.92f * rgb, rgb <= 0.0031308f);
  out.write(float4(rgb, 1), gid);
}

// MARK: Picking

// Distance along one ray to the first surface (fractal or ground), or -1 for sky. ray = (origin, direction).
kernel void pick(constant Uniforms& U [[buffer(0)]],
                 instance_acceleration_structure accel [[buffer(1)]],
                 device const packed_float3* positions [[buffer(2)]],
                 device const packed_float3* normals [[buffer(3)]],
                 device const uint* indices [[buffer(4)]],
                 device const RepInfo* reps [[buffer(5)]],
                 constant float3x2& ray [[buffer(6)]],
                 device float* out [[buffer(7)]],
                 device const Patch* patches [[buffer(13)]],
                 PatchTable table [[buffer(14), function_constant(analytic)]],
                 uint gid [[thread_position_in_grid]]) {
  if (gid > 0) return;
  float3 o = float3(ray[0][0], ray[1][0], ray[2][0]), d = normalize(float3(ray[0][1], ray[1][1], ray[2][1]));
  Hit h = traceScene(U, accel, o, d, 0.1f, positions, normals, indices, reps, patches, table);
  out[0] = h.hit ? h.t : -1;
}

// MARK: Denoising
//
// Edge-avoiding a-trous wavelet filter (Dammertz, Sewtz, Hanika and Lensch, "Edge-avoiding a-trous wavelet
// transform for fast global illumination filtering", HPG 2010), the spatial filter inside SVGF (Schied et al.,
// HPG 2017). Each pass is a 5x5 B3 spline kernel with holes of the given stride, weighted to stop at normal,
// depth and surface kind changes; strides 1, 2, 4, 8, 16 give a 61 pixel footprint for five cheap passes. We
// filter illumination (radiance / albedo) and multiply the albedo back afterwards.

struct DenoiseParams {
  uint2 size;
  uint step;
  float scale;      // 1 / samples for demodulation
  float sigmaNormal;
  float sigmaDepth;
  float sigmaAlbedo;
  float blend;      // Remodulate: fraction of the raw (undenoised) image in the output
  uint edgeRaw;     // Remodulate: use the raw image at G-buffer edges, where it is antialiased and the filter isn't
};

kernel void demodulate(device const float4* accum [[buffer(0)]],
                       device const float4* gbuffer [[buffer(1)]],
                       constant DenoiseParams& P [[buffer(2)]],
                       device float4* out [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= P.size.x || gid.y >= P.size.y) return;
  uint i = gid.y * P.size.x + gid.x;
  float4 c = accum[i] * P.scale;
  out[i] = float4(c.xyz / gbuffer[2 * i + 1].xyz, c.w);
}

kernel void atrous(device const float4* in [[buffer(0)]],
                   device const float4* gbuffer [[buffer(1)]],
                   constant DenoiseParams& P [[buffer(2)]],
                   device float4* out [[buffer(3)]],
                   uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= P.size.x || gid.y >= P.size.y) return;
  int2 size = int2(P.size);
  int2 p = int2(gid);
  uint i = gid.y * P.size.x + gid.x;
  float4 g0 = gbuffer[2 * i], g1 = gbuffer[2 * i + 1];
  if (g1.w == 0) {  // Sky has no noise
    out[i] = in[i];
    return;
  }
  // Screen space depth slope, so that depth tolerance follows the surface's tilt
  auto depthAt = [&](int2 q) { q = clamp(q, int2(0), size - 1); return gbuffer[2 * (q.y * size.x + q.x)].w; };
  float zx = depthAt(p + int2(1, 0)) - depthAt(p - int2(1, 0));
  float zy = depthAt(p + int2(0, 1)) - depthAt(p - int2(0, 1));
  float slope = isfinite(zx) && isfinite(zy) ? 0.5f * max(abs(zx), abs(zy)) : 0.0f;
  const float h[3] = {3.0f / 8, 1.0f / 4, 1.0f / 16};
  float4 sum = 0;
  float wsum = 0;
  for (int dy = -2; dy <= 2; dy++) {
    for (int dx = -2; dx <= 2; dx++) {
      int2 q = p + int2(dx, dy) * int(P.step);
      if (any(q < 0) || any(q >= size)) continue;
      uint j = q.y * size.x + q.x;
      float4 h0 = gbuffer[2 * j], h1 = gbuffer[2 * j + 1];
      if (h1.w != g1.w) continue;
      float wn = pow(max(0.0f, dot(g0.xyz, h0.xyz)), P.sigmaNormal);
      float dist = length(float2(dx, dy)) * P.step;
      float wz = exp(-abs(g0.w - h0.w) / (P.sigmaDepth * slope * dist + 1e-3f * g0.w));
      // Albedo stop: demodulated values only average within one color. Exact for the fractal (whose
      // illumination is shared across patch edges anyway) and essential for the ground, whose dim diffuse
      // base divided by a saturated reflected color is large in the weak channels.
      float3 da = g1.xyz - h1.xyz;
      float wa = exp(-P.sigmaAlbedo * dot(da, da));
      float w = h[abs(dx)] * h[abs(dy)] * wn * wz * wa;
      sum += w * in[j];
      wsum += w;
    }
  }
  out[i] = wsum > 0 ? sum / wsum : in[i];
}

kernel void remodulate(device const float4* in [[buffer(0)]],
                       device const float4* gbuffer [[buffer(1)]],
                       constant DenoiseParams& P [[buffer(2)]],
                       device float4* out [[buffer(3)]],
                       device const float4* raw [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= P.size.x || gid.y >= P.size.y) return;
  uint i = gid.y * P.size.x + gid.x;
  float4 c = in[i];
  float blend = P.blend;
  if (P.edgeRaw) {
    float4 g0 = gbuffer[2 * i], g1 = gbuffer[2 * i + 1];
    int2 size = int2(P.size);
    for (int k = 0; k < 4; k++) {
      int2 q = clamp(int2(gid) + int2(k == 0 ? 1 : k == 1 ? -1 : 0, k == 2 ? 1 : k == 3 ? -1 : 0), int2(0), size - 1);
      uint j = q.y * P.size.x + q.x;
      float4 h0 = gbuffer[2 * j], h1 = gbuffer[2 * j + 1];
      bool edge = h1.w != g1.w || (g1.w != 0 && abs(h0.w - g0.w) > 0.05f * g0.w) || dot(h1.xyz - g1.xyz, h1.xyz - g1.xyz) > 0.01f;
      if (edge) blend = 1;
    }
  }
  out[i] = mix(float4(c.xyz * gbuffer[2 * i + 1].xyz, c.w), raw[i] * P.scale, blend);
}

// MARK: Temporal reuse
//
// Reproject each pixel's first hit into the previous frame and blend with the history there, as SVGF does.
// The first hit point is rebuilt from the pixel center ray and the stored view depth; for the mirror ground
// the depth is to the reflected point, whose mirror image is fixed in world space, so reprojection holds there
// too. History taps count only if they saw the same kind of surface at the expected depth and orientation.

struct TemporalParams {
  float4 origin, forward, right, up;              // This frame's camera (right, up scaled by tan half angles)
  float4 prevOrigin, prevForward, prevRight, prevUp;
  float2 jitter, prevJitter;  // Camera jitter in pixels, this frame and the previous one
  uint2 size;
  float alpha;       // Minimum weight of the new frame
  float maxLength;   // History length cap
  uint valid;        // Whether there is any history
};

// Where this frame's pixel gid saw world point `depth` along its (jittered) ray, in the previous frame's pixel
// coordinates (pixel centers at integers). Infinite depth (sky) reprojects by direction.
inline float2 reproject(constant TemporalParams& P, uint2 gid, float depth, thread bool& ok) {
  float2 s = float2(2 * (gid.x + 0.5f + P.jitter.x) / P.size.x - 1, 1 - 2 * (gid.y + 0.5f + P.jitter.y) / P.size.y);
  float3 ray = P.forward.xyz + s.x * P.right.xyz + s.y * P.up.xyz;
  float3 v = isfinite(depth) ? P.origin.xyz + depth * ray - P.prevOrigin.xyz : ray;
  float z = dot(v, P.prevForward.xyz);
  ok = z > 0;
  float2 ps = float2(dot(v, P.prevRight.xyz) / dot(P.prevRight.xyz, P.prevRight.xyz),
                     dot(v, P.prevUp.xyz) / dot(P.prevUp.xyz, P.prevUp.xyz)) / z;
  return float2((ps.x + 1) * 0.5f * P.size.x, (1 - ps.y) * 0.5f * P.size.y) - 0.5f - P.prevJitter;
}

kernel void temporal(device const float4* current [[buffer(0)]],    // Demodulated illumination, w unused
                     device const float4* gbuffer [[buffer(1)]],
                     constant TemporalParams& P [[buffer(2)]],
                     device float4* out [[buffer(3)]],              // Blended illumination, w = history length
                     device const float4* history [[buffer(4)]],
                     device const float4* prevG [[buffer(5)]],
                     uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= P.size.x || gid.y >= P.size.y) return;
  uint i = gid.y * P.size.x + gid.x;
  float3 c = current[i].xyz;
  float4 g0 = gbuffer[2 * i], g1 = gbuffer[2 * i + 1];
  if (!P.valid || g1.w == 0) {
    out[i] = float4(c, 1);
    return;
  }
  bool ok;
  float2 pp = reproject(P, gid, g0.w, ok);
  float3 world = P.origin.xyz + g0.w * (P.forward.xyz + (2 * (gid.x + 0.5f + P.jitter.x) / P.size.x - 1) * P.right.xyz
                                        + (1 - 2 * (gid.y + 0.5f + P.jitter.y) / P.size.y) * P.up.xyz);
  float z = dot(world - P.prevOrigin.xyz, P.prevForward.xyz);
  if (!ok) {
    out[i] = float4(c, 1);
    return;
  }
  int2 p0 = int2(floor(pp));
  float2 f = pp - float2(p0);
  float4 sum = 0;
  float wsum = 0;
  for (int t = 0; t < 4; t++) {
    int2 q = p0 + int2(t & 1, t >> 1);
    if (any(q < 0) || any(q >= int2(P.size))) continue;
    uint j = q.y * P.size.x + q.x;
    float4 h0 = prevG[2 * j], h1 = prevG[2 * j + 1];
    if (h1.w != g1.w) continue;
    if (abs(h0.w - z) > 0.02f * z) continue;
    if (dot(h0.xyz, g0.xyz) < 0.9f) continue;
    if (dot(h1.xyz - g1.xyz, h1.xyz - g1.xyz) > 0.01f) continue;
    float w = (t & 1 ? f.x : 1 - f.x) * (t >> 1 ? f.y : 1 - f.y);
    sum += w * history[j];
    wsum += w;
  }
  if (wsum < 1e-3f) {
    out[i] = float4(c, 1);
    return;
  }
  float4 h = sum / wsum;
  float length = min(h.w + 1, P.maxLength);
  float a = max(P.alpha, 1 / length);
  out[i] = float4(mix(h.xyz, c, a), length);
}

// MARK: Temporal antialiasing
//
// With the camera jittered per frame, blending each pixel with its reprojected history averages the jittered
// edge positions into antialiased edges (converging to the poster's Gaussian pixel filter, which the jitter
// sequence samples). History is clamped to the range of the current 3x3 neighborhood (in a tonemapped space)
// so that disocclusions and moving reflections don't ghost.

inline float3 compress(float3 c) { return c / (1 + dot(c, float3(0.212671f, 0.715160f, 0.072169f))); }
inline float3 expand(float3 c) { return c / max(1e-4f, 1 - dot(c, float3(0.212671f, 0.715160f, 0.072169f))); }

kernel void taa(device const float4* current [[buffer(0)]],    // Denoised radiance this frame
                device const float4* gbuffer [[buffer(1)]],
                constant TemporalParams& P [[buffer(2)]],
                device float4* out [[buffer(3)]],
                device const float4* history [[buffer(4)]],     // Last frame's output
                uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= P.size.x || gid.y >= P.size.y) return;
  int2 size = int2(P.size);
  uint i = gid.y * P.size.x + gid.x;
  float3 c = compress(current[i].xyz);
  float3 lo = c, hi = c;
  for (int dy = -1; dy <= 1; dy++) {
    for (int dx = -1; dx <= 1; dx++) {
      int2 q = clamp(int2(gid) + int2(dx, dy), int2(0), size - 1);
      float3 n = compress(current[q.y * size.x + q.x].xyz);
      lo = min(lo, n);
      hi = max(hi, n);
    }
  }
  bool ok;
  float2 pp = reproject(P, gid, gbuffer[2 * i].w, ok);
  if (!P.valid || !ok || any(pp < -0.5f) || any(pp > float2(size) - 0.5f)) {
    out[i] = float4(expand(c), 1);
    return;
  }
  // Bilinear history
  int2 p0 = int2(floor(pp));
  float2 f = pp - float2(p0);
  auto at = [&](int2 q) { q = clamp(q, int2(0), size - 1); return compress(history[q.y * size.x + q.x].xyz); };
  float3 h = mix(mix(at(p0), at(p0 + int2(1, 0)), f.x), mix(at(p0 + int2(0, 1)), at(p0 + int2(1, 1)), f.x), f.y);
  h = clamp(h, lo, hi);
  out[i] = float4(expand(mix(h, c, P.alpha)), 1);
}
