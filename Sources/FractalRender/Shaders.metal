// Path tracer converging to Mitsuba 0.4's 'path' integrator on the poster scenes: instanced triangle meshes with
// smooth vertex normals, a plastic ground plane, sky environment map plus directional sun, Russian roulette from
// depth 5, and a Gaussian reconstruction filter (stddev 0.5 pixels).
//
// Unlike Mitsuba, the sky gets no next-event estimation: BSDF sampling alone finds it. The sky is smooth, and a
// cosine sampled direction serves twice, finding the sky when it escapes and continuing the path when it hits,
// so its estimate of all incident light has much less variance than its sky and surface parts separately would.
// Sky light sampling with MIS, even proportional to sky times cosine, took weight from that combined estimate
// and measured no better per sample, while its extra shadow ray cost a third of the render time.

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
  float4 rubySigma;   // Ruby (material 2): xyz absorption per unit of a ball's radius inside, w index of refraction
  float4 sunDisk;     // Ruby scenes: xyz radiance of the sun disk, w cosine of its angular radius
  uint2 band;         // pathTrace: trace only band x of y (rows, or a slice of the adaptive list)
  uint epoch;         // pathTrace with flag 32: threads exit unless the cancel buffer still holds this
  float roughness;    // Rough gold (material 3): GGX alpha; leaf (material 4): GGX alpha of the waxy coat
  float coatEta;      // Leaf: index of refraction of the coat
};

struct RepInfo {
  uint vertexOffset;
  uint indexOffset;
  uint patchOffset;  // Analytic mode: first patch of this rep
  uint layers;       // Analytic mode: 0 = triangles, 1 = single surface, 2 = thickened (top and bottom), 3 = unit sphere
  float4 color;
};

// An instance's user ID: its rep (geometry) in the low 16 bits, and in the high 16 bits zero or one plus the
// rep info entry holding its color (triangle leaves share meshes between patches of different colors)
inline uint geometryRep(uint u) { return u & 0xffffu; }
inline float4 instanceColor4(device const RepInfo* reps, uint u) {
  uint c = u >> 16;
  return reps[c ? c - 1 : (u & 0xffffu)].color;
}
inline float3 instanceColor(device const RepInfo* reps, uint u) { return instanceColor4(reps, u).xyz; }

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
  RepInfo rep = reps[geometryRep(uid)];
  if (rep.layers == 3) {
    // The unit sphere: the nearer root of |o + t d|^2 = 1 beyond tmin, in a cancellation free form
    BoxHit r;
    r.accept = false;
    r.distance = tmax;
    float a = dot(d, d), b = dot(o, d), c = dot(o, o) - 1;
    float disc = b * b - a * c;
    if (disc < 0) return r;
    float q = -(b + copysign(sqrt(disc), b));
    float t0 = c / q, t1 = q / a;
    if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
    float t = t0 > tmin ? t0 : t1;
    if (t > tmin && t < tmax) {
      r.accept = true;
      r.distance = t;
    }
    return r;
  }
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
//
// Quasi-Monte Carlo: each pixel draws its samples from its own randomization of the Sobol sequence, padded in
// 2D (as pbrt-v4's PaddedSobolSampler). Every 2D sample of a path (pixel filter, sky light, BSDF, ...) has its
// own dimension slot, and each slot takes the first two Sobol dimensions, a (0,2)-sequence, at a shuffled index,
// then Owen scrambles them. Owen scrambling keeps the net structure, so any 2^m consecutive samples of one slot
// stratify the unit square in every elementary interval of area 2^-m, while each point is still uniformly
// distributed, so estimates stay unbiased. The per slot shuffle decorrelates slots from each other. Scrambling
// and shuffling use the hash based nested uniform scramble of Burley, "Practical Hash-based Owen Scrambling"
// (JCGT 2020), with Vegdahl's improved Laine-Karras hash.

inline uint hash(uint x) {
  x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16;
  return x;
}

// Owen scramble of the bits of x from the most significant down: each bit flips by a hash of the bits above it
inline uint owenScramble(uint x, uint seed) {
  x = reverse_bits(x);
  x ^= x * 0x3d20adeau;
  x += seed;
  x *= (seed >> 16) | 1u;
  x ^= x * 0x05526c56u;
  x ^= x * 0x53a22864u;
  return reverse_bits(x);
}

// Second Sobol dimension (the first is the bit reversal of the index): generator matrix is Pascal's triangle
// mod 2. Both matrices are upper triangular, so index bits above m only touch output bits below 2^-m, which is
// why shuffling the index with an Owen scramble (which changes high bits) keeps every 2^m block stratified.
inline uint sobol1(uint i) {
  uint x = 0;
  for (uint v = 1u << 31; i; i >>= 1, v ^= v >> 1) {
    if (i & 1) x ^= v;
  }
  return x;
}

inline float unitFloat(uint x) { return float(x >> 8) * (1.0f / 16777216.0f); }

struct Sampler {
  uint index;  // Sample index within the pixel
  uint seed;   // Pixel randomization

  float2 get2D(uint slot) {
    uint s = hash(seed ^ hash(slot + 0x2545f491u));
    uint i = owenScramble(index, s);
    return float2(unitFloat(owenScramble(reverse_bits(i), hash(s ^ 0x68e31da4u))),
                  unitFloat(owenScramble(sobol1(i), hash(s ^ 0xb5297a4du))));
  }

  // The first coordinate of get2D: a scrambled van der Corput sequence
  float get1D(uint slot) {
    uint s = hash(seed ^ hash(slot + 0x2545f491u));
    return unitFloat(owenScramble(reverse_bits(owenScramble(index, s)), hash(s ^ 0x68e31da4u)));
  }
};

// Dimension slots: 0 is the pixel filter, then a fixed set per bounce, so that each slot always serves the same
// decision whatever the path did before
enum BounceSlot : uint {
  slotBsdf,      // BSDF direction (2D)
  slotLobe,      // Ground: specular or diffuse (1D)
  slotRoulette,  // Russian roulette (1D)
  slotsPerBounce
};
inline uint bounceSlot(uint depth, BounceSlot slot) { return 1 + (depth - 1) * slotsPerBounce + slot; }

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

// GGX microfacets (Trowbridge-Reitz), in a local frame with the normal along z; a2 is alpha squared
inline float ggxD(float3 m, float a2) {
  float t = m.z * m.z * (a2 - 1) + 1;
  return a2 / (M_PI_F * t * t);
}
inline float ggxLambda(float3 w, float a2) {
  float c2 = max(w.z * w.z, 1e-8f);
  return 0.5f * (sqrt(1 + a2 * max(0.0f, 1 - c2) / c2) - 1);
}
// Microfacet normal sampled from the distribution of normals visible from wi (Heitz 2018)
inline float3 ggxSampleVisible(float3 wi, float a, float2 u) {
  float3 v = normalize(float3(a * wi.x, a * wi.y, wi.z));
  float3 t1 = v.z < 0.9999f ? normalize(cross(float3(0, 0, 1), v)) : float3(1, 0, 0);
  float3 t2 = cross(v, t1);
  float r = sqrt(u.x), phi = 2 * M_PI_F * u.y;
  float p1 = r * cos(phi), p2 = r * sin(phi);
  float s = 0.5f * (1 + v.z);
  p2 = (1 - s) * sqrt(max(0.0f, 1 - p1 * p1)) + s * p2;
  float3 n = p1 * t1 + p2 * t2 + sqrt(max(0.0f, 1 - p1 * p1 - p2 * p2)) * v;
  return normalize(float3(a * n.x, a * n.y, max(1e-6f, n.z)));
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

// MARK: Scene intersection

struct Hit {
  bool hit;
  bool ground;
  float t;
  float3 p;
  float3 ng;     // Geometric normal
  float3 ns;     // Shading normal
  float3 color;
  float trans;   // Leaf material: fraction of the diffuse albedo transmitted (the color's w)
  float eps;     // Ray offset scale near this point
  float scale;   // Size of what was hit: the radius of an exact sphere, else 1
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
  h.scale = 1;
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
  if (analytic && result.type == intersection_type::bounding_box && reps[geometryRep(LEAF_USER_ID(result))].layers == 3) {
    // Exact sphere: the normal points from its center, and the hit is snapped onto its surface
    h.hit = true;
    h.t = result.distance;
    float4x3 m = result.object_to_world_transform;
    float radius = length(m[0]);
    float3 p = o + h.t * d;
    h.ng = h.ns = normalize(p - m[3]);
    h.p = m[3] + radius * h.ng;
    h.scale = radius;
    h.color = instanceColor(reps, LEAF_USER_ID(result));
    h.trans = instanceColor4(reps, LEAF_USER_ID(result)).w;
    h.eps = 2e-5f * radius + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  } else if (analytic && result.type == intersection_type::bounding_box) {
    h.hit = true;
    h.t = result.distance;
    RepInfo rep = reps[geometryRep(LEAF_USER_ID(result))];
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
    h.color = instanceColor(reps, LEAF_USER_ID(result));
    h.trans = instanceColor4(reps, LEAF_USER_ID(result)).w;
    float sc = length(m[0]);
    h.eps = 1e-4f * sc + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  } else if (result.type == intersection_type::triangle) {
    h.hit = true;
    h.t = result.distance;
    RepInfo rep = reps[geometryRep(LEAF_USER_ID(result))];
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
    h.color = instanceColor(reps, LEAF_USER_ID(result));
    h.trans = instanceColor4(reps, LEAF_USER_ID(result)).w;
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
          h.trans = 0;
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
  // The ground disk, exactly as traceScene sees it: nearly horizontal rays pass beyond its edge to the sky below
  // the horizon, so shadow rays must not treat it as infinite
  if (!(U.flags & 1) || d.z >= 0 || o.z <= 0) return false;
  float t = -o.z / d.z;
  float2 p = o.xy + t * d.xy;
  return t > tmin && dot(p, p) < 1e10f;
}

// Sun visibility through ruby (material 2): the shadow ray passes straight through each ball, losing the
// Fresnel reflection at both surfaces and the absorption along its chord. Refraction is ignored, so the light a
// ball focuses (its caustic) is spread over its colored shadow instead; path tracing can't find a delta sun
// through specular surfaces otherwise. Balls are convex and disjoint, so hits alternate entering and leaving.
inline float3 rubyTransmittance(constant Uniforms& U, instance_acceleration_structure accel, float3 o, float3 d,
                                float tmin, device const packed_float3* positions,
                                device const packed_float3* normals, device const uint* indices,
                                device const RepInfo* reps, device const Patch* patches, PatchTable table) {
  float3 Tr = 1;
  for (int i = 0; i < 64; i++) {
    Hit h = traceScene(U, accel, o, d, tmin, positions, normals, indices, reps, patches, table);
    if (!h.hit) return Tr;
    if (h.ground) return 0;
    float c = dot(h.ns, -d);
    Tr *= 1 - fresnelDielectric(abs(c), U.rubySigma.w);
    if (c < 0) Tr *= exp(-U.rubySigma.xyz * (h.t / h.scale));  // Leaving: absorbed along the chord
    if (max(Tr.x, max(Tr.y, Tr.z)) < 1e-4f) return 0;
    o = h.p + h.ng * (dot(h.ng, d) > 0 ? h.eps : -h.eps);
    tmin = h.eps;
  }
  return 0;
}

// MARK: Integrator

kernel void pathTrace(constant Uniforms& U [[buffer(0)]],
                      instance_acceleration_structure accel [[buffer(1)]],
                      device const packed_float3* positions [[buffer(2)]],
                      device const packed_float3* normals [[buffer(3)]],
                      device const uint* indices [[buffer(4)]],
                      device const RepInfo* reps [[buffer(5)]],
                      device const float4* env [[buffer(6)]],
                      device const float* filterTable [[buffer(10)]],
                      device float4* accum [[buffer(11)]],
                      device float4* gbuffer [[buffer(12)]],
                      device const Patch* patches [[buffer(13)]],
                      PatchTable table [[buffer(14), function_constant(analytic)]],
                      device const uint* active [[buffer(15)]],
                      device const uint* activeCount [[buffer(16)]],
                      device float4* halfAccum [[buffer(17)]],
                      device atomic_uint* cancel [[buffer(18)]],
                      uint2 gid [[thread_position_in_grid]]) {
  // Cancelled (flag 32): the CPU moved the epoch on after this dispatch was encoded
  if ((U.flags & 32) && atomic_load_explicit(cancel, memory_order_relaxed) != U.epoch) return;
  // Adaptive sampling (flag 8): a 1D grid over the list of pixels still converging
  uint pixelIndex;
  uint2 local;
  // A band (U.band.x of U.band.y) is a slice of the list or of the rows
  if (U.flags & 8) {
    uint n = activeCount[0];
    uint start = uint(ulong(n) * U.band.x / U.band.y), end = uint(ulong(n) * (U.band.x + 1) / U.band.y);
    if (gid.x >= end - start) return;
    pixelIndex = active[start + gid.x];
    local = uint2(pixelIndex % U.size.x, pixelIndex / U.size.x);
  } else {
    uint start = U.size.y * U.band.x / U.band.y, end = U.size.y * (U.band.x + 1) / U.band.y;
    local = uint2(gid.x, gid.y + start);
    if (local.x >= U.size.x || local.y >= end) return;
    pixelIndex = local.y * U.size.x + local.x;
  }
  uint2 pixel = local + U.offset;
  float4 sum = 0, evenSum = 0;

  for (uint s = 0; s < U.samples; s++) {
    uint sampleIndex = U.sampleStart + s;
    Sampler sampler = {sampleIndex, hash(pixel.x + hash(pixel.y + hash(U.seed)))};

    // Gaussian filter: importance sample the pixel offset from the tabulated inverse CDF
    float2 uf = sampler.get2D(0);
    float fx = filterTable[min(uint(uf.x * 1024), 1023u)];
    float fy = filterTable[min(uint(uf.y * 1024), 1023u)];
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

    // Ruby scenes: whether every bounce so far was specular, so a miss may see the sun disk. Diffuse bounces
    // light themselves from the sun by sampling it, so their continuations must not count it again.
    bool mirror = true;
    for (uint depth = 1;; depth++) {
      Hit h = traceScene(U, accel, o, d, tmin, positions, normals, indices, reps, patches, table);
      if (!h.hit) {
        L += T * envLookup(U, env, d);
        if (U.material == 2 && mirror && dot(d, U.sunDir.xyz) >= U.sunDisk.w) L += T * U.sunDisk.xyz;
        break;
      }
      if (depth == 1) alpha = 1;
      bool ruby = !h.ground && U.material == 2;
      // A ray leaving a ball crossed its inside: absorption along the way, per unit of the ball's own radius, so
      // that every ball of an exact sphere fractal has the color of the whole
      if (ruby && dot(d, h.ns) > 0) T *= exp(-U.rubySigma.xyz * (h.t / h.scale));
      if (depth >= U.maxDepth) break;

      if (ruby) {
        // Smooth dielectric: reflect with the Fresnel probability, else refract. Both keep the throughput.
        float3 n = h.ns;
        float c = dot(n, -d);  // Positive from outside
        float eta = U.rubySigma.w;
        float3 wo;
        if (sampler.get1D(bounceSlot(depth, slotLobe)) < fresnelDielectric(c, eta)) {
          wo = d + 2 * c * n;
        } else {
          float e = c > 0 ? 1 / eta : eta;
          float3 nn = c > 0 ? n : -n;
          float ca = abs(c);
          wo = normalize(e * d + (e * ca - sqrt(max(0.0f, 1 - e * e * (1 - ca * ca)))) * nn);
        }
        if (depth >= 5) {
          float q = min(max(T.x, max(T.y, T.z)), 0.95f);
          if (sampler.get1D(bounceSlot(depth, slotRoulette)) >= q) break;
          T /= q;
        }
        o = h.p + h.ng * (dot(h.ng, wo) > 0 ? h.eps : -h.eps);
        d = wo;
        tmin = h.eps;
        continue;
      }

      if (!h.ground && U.material >= 3) {
        // Rough gold (3): a GGX conductor. Leaf (4): a thin two sided sheet, diffuse reflection and diffuse
        // transmission (fraction h.trans of the albedo) under a smooth-ish waxy dielectric coat (GGX).
        bool leaf = U.material == 4;
        float3 wi = -d;
        float3 ng = h.ng, ns = h.ns;
        if (leaf && dot(ng, wi) < 0) {
          ng = -ng;
          ns = -ns;
        }
        float3x3 F = frameFromNormal(ns);
        float3x3 Ft = transpose(F);
        float3 wiL = Ft * wi;
        if (wiL.z <= 1e-4f) {
          if (!leaf) break;
          wiL.z = 1e-4f;
          wiL = normalize(wiL);
        }
        float a = max(U.roughness, 0.002f), a2 = a * a;
        float lambdaI = ggxLambda(wiL, a2);
        float Fi = leaf ? fresnelDielectric(wiL.z, U.coatEta) : 0;
        float3 albedo = h.color;
        float tr = leaf ? h.trans : 0;

        // Sun (a directional light)
        float3 sunL = Ft * U.sunDir.xyz;
        if (sunL.z > 0 || (leaf && tr > 0 && sunL.z < 0)) {
          float3 wsun = U.sunDir.xyz;
          float3 off = ng * (dot(ng, wsun) > 0 ? h.eps : -h.eps);
          if (!occluded(U, accel, h.p + off, wsun, h.eps, table)) {
            float3 f = 0;
            if (sunL.z > 0) {
              float3 m = normalize(wiL + sunL);
              float G2 = 1 / (1 + lambdaI + ggxLambda(sunL, a2));
              float3 Fm = leaf ? float3(fresnelDielectric(dot(wiL, m), U.coatEta))
                               : fresnelConductor(dot(wiL, m), U.goldEta.xyz, U.goldK.xyz);
              f += Fm * ggxD(m, a2) * G2 / (4 * wiL.z);
            }
            if (leaf) {
              float Fo = fresnelDielectric(abs(sunL.z), U.coatEta);
              f += (1 - Fi) * (1 - Fo) * albedo * (sunL.z > 0 ? 1 - tr : tr) * abs(sunL.z) / M_PI_F;
            }
            L += T * f * U.sunIrradiance.xyz;
          }
        }

        // Sample the BSDF: the coat's specular lobe with its Fresnel probability, else diffuse
        float3 woL;
        float uLobe = sampler.get1D(bounceSlot(depth, slotLobe));
        if (!leaf || uLobe < Fi) {
          float3 m = ggxSampleVisible(wiL, a, sampler.get2D(bounceSlot(depth, slotBsdf)));
          woL = 2 * dot(wiL, m) * m - wiL;
          if (woL.z <= 0) break;
          float weight = (1 + lambdaI) / (1 + lambdaI + ggxLambda(woL, a2));  // G2 / G1
          if (leaf) T *= weight;  // Fresnel over the probability of choosing this lobe (Fi): about 1
          else T *= fresnelConductor(dot(wiL, m), U.goldEta.xyz, U.goldK.xyz) * weight;
        } else {
          woL = cosineHemisphere(sampler.get2D(bounceSlot(depth, slotBsdf)));
          if ((uLobe - Fi) / (1 - Fi) < tr) woL.z = -woL.z;  // Transmit (reusing the lobe choice's sample)
          T *= albedo * (1 - fresnelDielectric(abs(woL.z), U.coatEta));
          mirror = false;
        }
        float3 wo = F * woL;
        if (depth >= 5) {
          float q = min(max(T.x, max(T.y, T.z)), 0.95f);
          if (sampler.get1D(bounceSlot(depth, slotRoulette)) >= q) break;
          T /= q;
        }
        o = h.p + h.ng * (dot(h.ng, wo) > 0 ? h.eps : -h.eps);
        d = wo;
        tmin = h.eps;
        continue;
      }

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
      // Sun sampling (diffuse components only): a directional light, delta in direction
      if (!gold) {
        float3 wo = U.sunDir.xyz;
        float cosO = dot(ns, wo);
        if (cosO > 0) {
          float3 off = h.ng * (dot(h.ng, wo) > 0 ? sideEps : -sideEps);
          float3 vis = U.material == 2
            ? rubyTransmittance(U, accel, h.p + off, wo, sideEps, positions, normals, indices, reps, patches, table)
            : float3(occluded(U, accel, h.p + off, wo, sideEps, table) ? 0 : 1);
          if (any(vis > 0)) {
            float3 f = diffuse * (cosO / M_PI_F);
            if (h.ground) f *= (1 - Fi) * (1 - fresnelDielectric(cosO, U.plasticEta)) / (U.plasticEta * U.plasticEta);
            L += T * f * vis * U.sunIrradiance.xyz;
          }
        }
      }

      // BSDF sampling
      float3 wo;
      if (gold) {
        wo = 2 * cosI * ns - wi;
        T *= fresnelConductor(cosI, U.goldEta.xyz, U.goldK.xyz);
      } else if (h.ground && sampler.get1D(bounceSlot(depth, slotLobe)) < probSpecular) {
        wo = float3(-wi.x, -wi.y, wi.z);
        // Fi / probSpecular, with specular reflectance 1
        T *= Fi / probSpecular;
      } else {
        float3 local = cosineHemisphere(sampler.get2D(bounceSlot(depth, slotBsdf)));
        wo = F * local;
        float cosO = local.z;
        if (cosO <= 0) break;
        T *= diffuse;
        if (h.ground) T *= (1 - Fi) * (1 - fresnelDielectric(cosO, U.plasticEta)) / (U.plasticEta * U.plasticEta) / (1 - probSpecular);
        mirror = false;
      }

      // Russian roulette, as Mitsuba (rrDepth 5)
      if (depth >= 5) {
        float q = min(max(T.x, max(T.y, T.z)), 0.95f);
        if (sampler.get1D(bounceSlot(depth, slotRoulette)) >= q) break;
        T /= q;
      }

      o = h.p + h.ng * (dot(h.ng, wo) > 0 ? sideEps : -sideEps);
      d = wo;
      tmin = sideEps;
    }
    if (all(isfinite(L))) {
      sum += float4(L, alpha);
      if ((sampleIndex & 1) == 0) evenSum += float4(L, alpha);
    }
  }
  accum[pixelIndex] += sum;
  // Adaptive sampling (flag 16): the even samples alone, for a per pixel error estimate
  if (U.flags & 16) halfAccum[pixelIndex] += evenSum;
}

// MARK: Adaptive sampling
//
// A pixel's error is estimated by comparing the mean of all its samples with the mean of its even samples
// (their difference has about the standard deviation of the full mean), after tonemapping and an approximate
// display gamma so that the threshold is in display units. Pixels whose error, averaged with their converging
// neighbors', falls below the threshold retire for good; the rest are compacted, tile by tile in scan order,
// into the list the path tracer runs over. Retired pixels keep their mean: each dispatch scales their sums up
// by (n + k) / n, so every consumer can still divide by the image's sample count.

struct AdaptiveParams {
  uint2 size;
  float n;          // Samples per pixel so far (sums divide by this)
  float nEven;      // Even samples among them
  float scale;      // Exposure: luminance multiplier before tonemapping
  float invWhite2;  // 1 / white^2
  float threshold;  // Retire below this error, in display units (0 to 1)
  float factor;     // adaptiveScale: (n + k) / n
};

inline float3 adaptiveDisplay(float3 c, constant AdaptiveParams& P) {
  float3 Ls = max(c, 0.0f) * P.scale;
  return sqrt(min(Ls * (1 + Ls * P.invWhite2) / (1 + Ls), 1.0f));
}

kernel void adaptiveScale(constant AdaptiveParams& P [[buffer(0)]], device float4* accum [[buffer(1)]],
                          device const uint* mask [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= P.size.x * P.size.y || mask[gid]) return;
  accum[gid] *= P.factor;
}

kernel void adaptiveError(constant AdaptiveParams& P [[buffer(0)]], device const float4* accum [[buffer(1)]],
                          device const float4* halfAccum [[buffer(2)]], device const uint* mask [[buffer(3)]],
                          device float* err [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= P.size.x * P.size.y) return;
  if (!mask[gid]) {
    err[gid] = -1;
    return;
  }
  float3 a = adaptiveDisplay(accum[gid].xyz / P.n, P), b = adaptiveDisplay(halfAccum[gid].xyz / P.nEven, P);
  float3 d = abs(a - b);
  err[gid] = max(d.x, max(d.y, d.z));
}

// Threadgroups are 8x8 tiles (two SIMD groups of 32)
kernel void adaptiveCompact(constant AdaptiveParams& P [[buffer(0)]], device const float* err [[buffer(1)]],
                            device uint* mask [[buffer(2)]], device uint* active [[buffer(3)]],
                            device atomic_uint* count [[buffer(4)]], uint2 gid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
  bool inside = gid.x < P.size.x && gid.y < P.size.y;
  uint i = gid.y * P.size.x + gid.x;
  bool keep = false;
  if (inside && mask[i]) {
    // Mean error over the converging pixels of the 3x3 neighborhood
    float e = 0, m = 0;
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++) {
        int2 q = int2(gid) + int2(dx, dy);
        if (q.x < 0 || q.y < 0 || q.x >= int(P.size.x) || q.y >= int(P.size.y)) continue;
        float v = err[q.y * P.size.x + q.x];
        if (v >= 0) { e += v; m += 1; }
      }
    keep = e > P.threshold * m;
    if (!keep) mask[i] = 0;
  }
  threadgroup uint sums[2];
  threadgroup uint base;
  uint prefix = simd_prefix_exclusive_sum(uint(keep));
  uint total = simd_sum(uint(keep));
  if (lane == 0) sums[group] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (group == 0 && lane == 0) base = atomic_fetch_add_explicit(count, sums[0] + sums[1], memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (keep) active[base + (group ? sums[0] : 0) + prefix] = i;
}

// Indirect dispatch arguments for the active list: threadgroups of 64
kernel void adaptiveArgs(device const uint* count [[buffer(0)]], device uint* args [[buffer(1)]]) {
  args[0] = (count[0] + 63) / 64;
  args[1] = 1;
  args[2] = 1;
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
