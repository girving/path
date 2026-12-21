// Path tracer for self-similar acceleration structures (SelfSimilarTracer.swift). The integrator, sampling and
// environment code are copies of Shaders.metal; the scene intersection is one of
//
//   hardware: a two-level instance acceleration structure whose instances are baked blocks (several levels of a
//     state's subtree in one mesh, with a rep per triangle for colors), or
//   software (SS_SOFTWARE): Hart's cyclic instancing graph walked with a stack in this kernel. A stack entry is
//     a state and the ray in the state's frame; children are tested against precomputed subtree bounds (boxes in
//     the child's frame, or spheres in the parent's), and geometry is intersected by the hardware intersector on
//     per-state primitive acceleration structures, with the ray in the local frame. Optionally the top levels
//     sit in a hardware instance structure, and descent stops at a level of detail block once a subtree's
//     projected size is a few pixels (footprint termination, for unbounded depth).

#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Uniforms {
  float4 camOrigin;
  float4 camForward;
  float4 camRight;
  float4 camUp;
  float4 sunDir;
  float4 sunIrradiance;
  float4 goldEta;
  float4 goldK;
  uint2 fullSize;
  uint2 offset;
  uint2 size;
  uint sampleStart;
  uint samples;
  uint maxDepth;
  uint material;
  uint envWidth;
  uint envHeight;
  uint seed;
  float groundDiffuse;
  float plasticEta;
  float plasticFdrInt;
  float plasticSpecularWeight;
  uint flags;         // 1 = ground plane, 8 = primary visibility only
  float2 jitter;
  // Software traversal
  float4 lodEye;      // Level of detail is by distance from here
  float lodScale;     // 1 / (pixel angle * target triangle edge in pixels), 0 = no level of detail
  uint levels;        // Levels of the surface (1 << 30: unbounded)
  uint rootCount;
  uint capRem;
  uint top;           // Levels held by the hardware instance structure
  uint unroll;        // Levels per node
  int blockClass;     // Largest level of detail class with blocks, -1 = none
  uint maxSmooth;
  uint boundType;     // 0 = box in the child's frame, 1 = sphere in the parent's frame
  uint leafLevels;    // Nodes with at most this many levels are leaves
  uint ownLods;       // Nodes have a mesh per smoothing level
  int surfelClass;    // Subtrees of this level of detail class or below are surfels (no triangles), -100 = off
  // Portals
  float stopTau;      // Stop at portals smaller than this many ray footprints (0 = never)
  float pixelSpread;  // Footprint growth per unit distance of camera rays
  float diffuseSpread;  // ... of rays after a diffuse bounce
  uint portalFront;   // Whether portal front faces report as front facing
};

// Per block (hardware: by user instance ID; software: by primitive structure index)
struct GeomInfo {
  uint vertexOffset;
  uint indexOffset;
  uint triOffset;
  uint pad;
};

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
  float3 ng;
  float3 ns;
  float3 color;
  float eps;
};

struct Mesh {
  device const packed_float3* positions;
  device const packed_float3* normals;
  device const uint* indices;
  device const ushort* triRep;
  device const float4* colors;
  device const GeomInfo* geom;
};

inline void shadeTriangle(thread Hit& h, Mesh M, uint block, uint prim, float2 b, thread float3& pObj,
                          thread float3& nObj, thread float3& gObj) {
  GeomInfo g = M.geom[block];
  uint base = g.indexOffset + 3 * prim;
  uint i0 = M.indices[base] + g.vertexOffset, i1 = M.indices[base + 1] + g.vertexOffset,
       i2 = M.indices[base + 2] + g.vertexOffset;
  float3 p0 = M.positions[i0], p1 = M.positions[i1], p2 = M.positions[i2];
  pObj = (1 - b.x - b.y) * p0 + b.x * p1 + b.y * p2;
  nObj = (1 - b.x - b.y) * float3(M.normals[i0]) + b.x * float3(M.normals[i1]) + b.y * float3(M.normals[i2]);
  gObj = cross(p1 - p0, p2 - p0);
  h.color = M.colors[M.triRep[g.triOffset + prim]].xyz;
}

typedef intersector<triangle_data, instancing, world_space_data> Intersector;

inline void traceInstances(thread Hit& h, instance_acceleration_structure accel, Mesh M, float3 o, float3 d,
                           float tmin) {
  Intersector isect;
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  ray r(o, d, tmin, h.t);
  auto result = isect.intersect(r, accel, 0xff);
  if (result.type == intersection_type::triangle) {
    h.hit = true;
    h.t = result.distance;
    float3 pObj, nObj, gObj;
    shadeTriangle(h, M, result.user_instance_id, result.primitive_id, result.triangle_barycentric_coord, pObj, nObj,
                  gObj);
    float4x3 m = result.object_to_world_transform;
    float3x3 L = float3x3(m[0], m[1], m[2]);
    h.p = L * pObj + m[3];
    h.ns = normalize(L * nObj);
    h.ng = normalize(L * gObj);
    float s = length(m[0]);
    h.eps = 1e-4f * s + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  }
}

inline bool occludedInstances(instance_acceleration_structure accel, float3 o, float3 d, float tmin) {
  Intersector isect;
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  isect.accept_any_intersection(true);
  ray r(o, d, tmin, INFINITY);
  return isect.intersect(r, accel, 0xff).type != intersection_type::none;
}

#ifdef SS_SOFTWARE

struct SSNode {
  packed_float3 subLo; uint childOffset;
  packed_float3 subHi; uint childCount;
  packed_float3 ownLo; uint ownMesh;    // First mesh (one per smoothing level with ownLods)
  packed_float3 ownHi; uint blockMesh;  // First level of detail block, or ~0
  float size;                           // Longest coarse edge
  float portalDiag;                     // Largest diagonal of this state's portals, in its frame
  uint pad1, pad2;
};

struct SSChild {
  float4 q;               // Parent from child: x_parent = s rotate(q, x_child) + t
  packed_float3 t; float s;
  packed_float3 center; float radius;  // Subtree sphere in the parent's frame
  uint rep;
  packed_float3 hi;       // Portals: the child's box in its frame is (center, hi)
  // The child's own node, inlined (see SSChildData): exact unless the parent is capped and the child is not
  uint state, childOffset, childCount, ownMesh;
  packed_float3 ownLo; float pad0;
  packed_float3 ownHi; float pad1;
};

// The whole subtree of a state as one sample: second moment of its area-weighted normals (for the mean normal
// facing a direction, and the projected area), total area, and mean color, in the state's frame
struct SSSurfel {
  float4 m0;     // M00, M01, M02, M11
  float4 m1;     // M12, M22, area, unused
  float4 color;
};

struct SSLeafMesh {
  primitive_acceleration_structure as;
};

struct SSTlas {
  instance_acceleration_structure as;
};

struct Graph {
  device const SSNode* nodes;
  device const SSChild* children;
  device const uint* index;
  device const SSChild* roots;
  device const SSLeafMesh* leafMesh;
  device const SSSurfel* surfels;
#ifdef SS_PORTAL
  device const SSTlas* tlas;
#endif
#if defined(SS_PORTAL) || defined(SS_STATS)
  device atomic_uint* stats;
#endif
#ifdef SS_TGBOX
  threadgroup const float4* box;  // Experiment: child boxes (lo, hi) in threadgroup memory
#endif
};

#ifndef SS_STACK
#define SS_STACK 48
#endif

inline float3 qrot(float4 q, float3 v) { return v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
inline float3 qinv(float4 q, float3 v) { return v - 2 * cross(q.xyz, q.w * v - cross(q.xyz, v)); }
inline float4 qmul(float4 a, float4 b) {
  return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

inline bool slab(float3 o, float3 d, float3 lo, float3 hi, float tmin, float tmax, thread float& tEnter) {
  float3 inv = 1 / select(d, float3(1e-20f), abs(d) < 1e-20f);
  float3 a = (lo - o) * inv, b = (hi - o) * inv;
  float3 n = min(a, b), f = max(a, b);
  float t0 = max(max(n.x, n.y), max(n.z, tmin)), t1 = min(min(f.x, f.y), min(f.z, tmax));
  tEnter = t0;
  return t0 <= t1;
}

// Slab test with the direction's reciprocal precomputed
inline bool slabInv(float3 o, float3 inv, float3 lo, float3 hi, float tmin, float tmax, thread float& tEnter) {
  float3 a = (lo - o) * inv, b = (hi - o) * inv;
  float3 n = min(a, b), f = max(a, b);
  float t0 = max(max(n.x, n.y), max(n.z, tmin)), t1 = min(min(f.x, f.y), min(f.z, tmax));
  tEnter = t0;
  return t0 <= t1;
}

struct SSEntry {
  float4 q;    // World from local rotation
  float4 ot;   // Local origin, entry distance
  float4 dr;   // Local direction (world distances)
  uint state;
  uint rem;    // Levels below
};

struct SSResult {
  float t;
  uint leafMesh;
  uint prim;
  float2 bary;
  float4 q;
  float scale;
  float3 normal;  // Surfel hits (leafMesh == ~0, prim = state)
};

// Closest hit (or any hit) of the graph in (tmin, tmax)
struct SSCount { uint nodes, tests, pushes, leaf; };
#ifdef SS_STATS
#define COUNT(field) cnt.field++
#else
#define COUNT(field)
#endif

inline bool traceGraphImpl(constant Uniforms& U, Graph G, float3 o, float3 d, float tmin, float tmax, bool any,
                           thread SSResult& best, thread SSCount& cnt);

// Compact traversal. The walk is depth first, so when an entry is popped its parent's frame is still the latest
// frame written at the parent's depth: everything pushed after the entry, which could have overwritten that slot,
// has already been popped. So frames live in an array by depth, and a stack entry is 16 bytes: the child record,
// its parent's slot, levels below, and where the ray enters the child's box. Child boxes are stored in the
// parent's frame, so testing a child needs no change of frame; only children the ray enters pay for one.
struct SSFrame {
  float4 q;  // World from local rotation
  float3 o;  // Local origin
  float3 d;  // Local direction (world distances)
};

struct SSSmall {
  uint child;  // Index into children, or into roots with the top bit
  uint slot;   // Parent's frame slot
  uint rem;    // Levels below the child
  float t;     // Entry distance
};

#ifndef SS_FRAMES
#define SS_FRAMES 64
#endif

#ifdef SS_LITE
// Stackless traversal with a few registers of state. Hardware ray queries slow down several times when the
// calling thread holds a large private array, so instead of a stack and a frame per level we keep only the ray in
// the current node's frame and, per level, the child record taken (low 24 bits) and which of that node's children
// are done (high 8 bits). Going up applies the child's transform forward; going down takes the nearest child not
// yet done whose box the ray enters before the best hit. Rounding in recomputed frames can only reorder siblings:
// the done masks guarantee each is visited once. Hit distances are unchanged by similarities, so hits are exact.
// The current node's data, carried in registers
struct SSCur {
  uint childOffset, childCount, ownMesh;
  float3 ownLo, ownHi;
};

struct SSTrav {
  uint path[SS_FRAMES];
  SSCur cur;
  float3 o0, d0, o, d;
  int level;
  int sp;     // 1 while traversing
  bool fresh; // the current node was just entered: test its own mesh
  uint pend;  // Own mesh whose hardware query is parked (~0 if none), so a SIMD group can run them together
  float tmin;
  bool any, found;
  SSResult best;
};

inline device const SSChild& travRecord(Graph G, thread SSTrav& T, int l) {
  uint i = T.path[l] & 0xffffffu;
  return l == 0 ? G.roots[i] : G.children[i];
}

// A record's node: inlined, or looked up when the record was entered from a capped parent below the cap
inline SSCur travNode(constant Uniforms& U, Graph G, device const SSChild& c, uint rem, bool exact) {
  SSCur n;
  if (exact && c.state != ~0u) {
    n.childOffset = c.childOffset;
    n.childCount = c.childCount;
    n.ownMesh = c.ownMesh;
    n.ownLo = float3(c.ownLo);
    n.ownHi = float3(c.ownHi);
  } else {
    device const SSNode& m = G.nodes[G.index[c.rep * (U.capRem + 1) + min(rem, U.capRem)]];
    n.childOffset = m.childOffset;
    n.childCount = m.childCount;
    n.ownMesh = m.ownMesh;
    n.ownLo = float3(m.ownLo);
    n.ownHi = float3(m.ownHi);
  }
  return n;
}

// Whether a record entered at depth rem from a parent at rem + K has the right inlined node
inline bool travExact(constant Uniforms& U, uint rem) { return !(rem + U.unroll >= U.capRem && rem < U.capRem); }

// Enter the first root from r on whose subtree box the ray hits; stop if none
inline void travRoot(constant Uniforms& U, Graph G, thread SSTrav& T, uint r) {
  const uint cap = U.capRem;
  for (; r < U.rootCount; r++) {
    device const SSChild& c = G.roots[r];
    float3 ol = qinv(c.q, T.o0 - float3(c.t)) / c.s, dl = qinv(c.q, T.d0) / c.s;
    device const SSNode& n = G.nodes[G.index[c.rep * (cap + 1) + min(U.levels - 1, cap)]];
    float3 inv = 1 / select(dl, float3(1e-20f), abs(dl) < 1e-20f);
    float te;
    if (!slabInv(ol, inv, float3(n.subLo), float3(n.subHi), T.tmin, T.best.t, te)) continue;
    T.o = ol;
    T.d = dl;
    T.level = 0;
    T.path[0] = r;
    T.cur = travNode(U, G, c, U.levels - 1, true);
    T.fresh = true;
    return;
  }
  T.sp = 0;
}

inline void travBegin(constant Uniforms& U, Graph G, thread SSTrav& T, float3 o, float3 d, float tmin, float tmax, bool any) {
  T.sp = 1;
  T.tmin = tmin;
  T.any = any;
  T.found = false;
  T.best.t = tmax;
  T.o0 = o;
  T.d0 = d;
  T.pend = ~0u;
  travRoot(U, G, T, 0);
}

// The parked hardware query of the current node's own mesh
inline void travLeaf(constant Uniforms& U, Graph G, thread SSTrav& T, thread intersector<triangle_data>& isect) {
  uint mesh = T.pend;
  T.pend = ~0u;
  isect.accept_any_intersection(T.any);
  auto r = isect.intersect(ray(T.o, T.d, T.tmin, T.best.t), G.leafMesh[mesh].as);
  if (r.type == intersection_type::triangle) {
    T.found = true;
    T.best.t = r.distance;
    T.best.leafMesh = mesh;
    T.best.prim = r.primitive_id;
    T.best.bary = r.triangle_barycentric_coord;
    T.best.scale = 1 / length(T.d);
    float4 q = float4(0, 0, 0, 1);
    for (int k = 0; k <= T.level; k++) q = qmul(q, travRecord(G, T, k).q);
    T.best.q = q;
    if (T.any) T.sp = 0;
  }
}

inline void travStep(constant Uniforms& U, Graph G, thread SSTrav& T, thread SSCount& cnt,
                     thread intersector<triangle_data>& isect) {
  const uint K = U.unroll;
  for (int guard = 0; guard < 64; guard++) {
    int l = T.level;
    uint rem = U.levels - 1 - uint(l) * K;
    float3 inv = 1 / select(T.d, float3(1e-20f), abs(T.d) < 1e-20f);
    bool own = U.levels - 1 - rem >= U.top;
    float te;
    if (T.fresh) {
      T.fresh = false;
      COUNT(nodes);
      if (own && T.cur.ownMesh != ~0u && slabInv(T.o, inv, T.cur.ownLo, T.cur.ownHi, T.tmin, T.best.t, te)) {
        COUNT(leaf);
#ifdef SS_LEAFBATCH
        T.pend = T.cur.ownMesh;
        return;
#endif
        isect.accept_any_intersection(T.any);
        auto r = isect.intersect(ray(T.o, T.d, T.tmin, T.best.t), G.leafMesh[T.cur.ownMesh].as);
        if (r.type == intersection_type::triangle) {
          T.found = true;
          T.best.t = r.distance;
          T.best.leafMesh = T.cur.ownMesh;
          T.best.prim = r.primitive_id;
          T.best.bary = r.triangle_barycentric_coord;
          T.best.scale = 1 / length(T.d);
          float4 q = float4(0, 0, 0, 1);
          for (int k = 0; k <= l; k++) q = qmul(q, travRecord(G, T, k).q);
          T.best.q = q;
          if (T.any) {
            T.sp = 0;
            return;
          }
        }
      }
    }
    // Nearest child not yet done
    bool descend = rem >= K && !(own && rem < U.leafLevels);
    int pick = -1;
    float pickT = INFINITY;
    uint done = T.path[l] >> 24;
    if (descend) {
      for (uint i = 0; i < T.cur.childCount; i++) {
        if (done & (1u << i)) continue;
        COUNT(tests);
#ifdef SS_TGBOX
        uint bi = T.cur.childOffset + i;
        float3 blo = G.box[bi].xyz, bhi = float3(G.box[bi].w, G.box[SS_TGBOX + bi].xy);
#else
        device const SSChild& ch = G.children[T.cur.childOffset + i];
        float3 blo = float3(ch.center), bhi = float3(ch.hi);
#endif
        if (slabInv(T.o, inv, blo, bhi, T.tmin, T.best.t, te) && te < pickT) {
          pick = int(i);
          pickT = te;
        }
      }
    }
    if (pick >= 0) {
      COUNT(pushes);
      T.path[l] |= 1u << (24 + pick);
      uint ci = T.cur.childOffset + uint(pick);
      device const SSChild& ch = G.children[ci];
      T.o = qinv(ch.q, T.o - float3(ch.t)) / ch.s;
      T.d = qinv(ch.q, T.d) / ch.s;
      T.level = l + 1;
      T.path[l + 1] = ci;
      T.cur = travNode(U, G, ch, rem - K, travExact(U, rem - K));
      T.fresh = true;
      return;
    }
    // Done here: up to the parent, or on to the next root
    if (l == 0) {
      travRoot(U, G, T, (T.path[0] & 0xffffffu) + 1);
      return;
    }
    device const SSChild& c = travRecord(G, T, l);
    T.o = c.s * qrot(c.q, T.o) + float3(c.t);
    T.d = c.s * qrot(c.q, T.d);
    T.level = l - 1;
    T.cur = travNode(U, G, travRecord(G, T, l - 1), rem + K, l == 1 || travExact(U, rem + K));
  }
}
#else
// Compact traversal as a resumable state machine: begin() sets up a ray, each step() pops one entry. Running it
// to completion is ordinary traversal; the persistent kernel instead interleaves steps with fetching new rays.
struct SSTrav {
  SSSmall stack[SS_STACK];
  SSFrame frames[SS_FRAMES];
  int sp;
  float tmin;
  bool any, found;
  SSResult best;
};

inline void travBegin(constant Uniforms& U, Graph G, thread SSTrav& T, float3 o, float3 d, float tmin, float tmax, bool any) {
  T.sp = 0;
  T.tmin = tmin;
  T.any = any;
  T.found = false;
  T.best.t = tmax;
  T.frames[0].q = float4(0, 0, 0, 1);
  T.frames[0].o = o;
  T.frames[0].d = d;
  for (uint i = 0; i < U.rootCount && T.sp < SS_STACK; i++) {
    SSSmall e = {i | 0x80000000u, 0, U.levels - 1, tmin};
    T.stack[T.sp++] = e;
  }
}

inline void travStep(constant Uniforms& U, Graph G, thread SSTrav& T, thread SSCount& cnt,
                     thread intersector<triangle_data>& isect) {
  const uint cap = U.capRem, K = U.unroll;
  SSSmall e = T.stack[--T.sp];
  if (e.t >= T.best.t) return;
  // Enter the child: its frame from its parent's
  bool root = e.child & 0x80000000u;
  device const SSChild& c = root ? G.roots[e.child & 0x7fffffffu] : G.children[e.child];
  SSFrame P = T.frames[e.slot];
  float3 ol = qinv(c.q, P.o - float3(c.t)) / c.s, dl = qinv(c.q, P.d) / c.s;
  uint state = G.index[c.rep * (cap + 1) + min(e.rem, cap)];
  device const SSNode& n = G.nodes[state];
  float te;
  float3 inv = 1 / select(dl, float3(1e-20f), abs(dl) < 1e-20f);
  if (root && !slabInv(ol, inv, float3(n.subLo), float3(n.subHi), T.tmin, T.best.t, te)) return;
  COUNT(nodes);
  uint slot = min(e.slot + 1, uint(SS_FRAMES - 1));
  float4 q = qmul(P.q, c.q);
  T.frames[slot].q = q;
  T.frames[slot].o = ol;
  T.frames[slot].d = dl;
  uint rem = e.rem;
  uint level = U.levels - 1 - rem;
  bool own = level >= U.top;
  bool descend = rem >= K && !(own && rem < U.leafLevels);
  if (own && n.ownMesh != ~0u && slabInv(ol, inv, float3(n.ownLo), float3(n.ownHi), T.tmin, T.best.t, te)) {
    COUNT(leaf);
#ifdef SS_NO_LEAF
    if (T.any) T.sp = 0;
    return;
#endif
    isect.accept_any_intersection(T.any);
    auto r = isect.intersect(ray(ol, dl, T.tmin, T.best.t), G.leafMesh[n.ownMesh].as);
    if (r.type == intersection_type::triangle) {
      T.found = true;
      T.best.t = r.distance;
      T.best.leafMesh = n.ownMesh;
      T.best.prim = r.primitive_id;
      T.best.bary = r.triangle_barycentric_coord;
      T.best.q = q;
      T.best.scale = 1 / length(dl);
      if (T.any) {
        T.sp = 0;
        return;
      }
    }
  }
  if (!descend) return;
  int first = T.sp;
  for (uint i = 0; i < n.childCount; i++) {
    uint ci = n.childOffset + i;
    device const SSChild& ch = G.children[ci];
    COUNT(tests);
    if (!slabInv(ol, inv, float3(ch.center), float3(ch.hi), T.tmin, T.best.t, te)) continue;
    if (T.sp >= SS_STACK) continue;
    COUNT(pushes);
    SSSmall x = {ci, slot, rem - K, te};
    int j = T.sp++;
    if (!T.any) {
      for (; j > first && T.stack[j - 1].t < te; j--) T.stack[j] = T.stack[j - 1];
    }
    T.stack[j] = x;
  }
}

#endif

inline bool traceGraphCompact(constant Uniforms& U, Graph G, float3 o, float3 d, float tmin, float tmax, bool any,
                              thread SSResult& best, thread SSCount& cnt) {
  SSTrav T;
  intersector<triangle_data> isect;
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  travBegin(U, G, T, o, d, tmin, tmax, any);
#ifdef SS_LEAFBATCH
  for (int guard = 0; T.sp > 0 && guard < 100000; guard++) {
    if (T.pend != ~0u) travLeaf(U, G, T, isect);
    else travStep(U, G, T, cnt, isect);
  }
#else
  for (int guard = 0; T.sp > 0 && guard < 100000; guard++) travStep(U, G, T, cnt, isect);
#endif
  best = T.best;
  return T.found;
}

inline bool traceGraph(constant Uniforms& U, Graph G, float3 o, float3 d, float tmin, float tmax, bool any,
                       thread SSResult& best) {
  SSCount cnt = {0, 0, 0, 0};
#ifdef SS_COMPACT
  bool r = traceGraphCompact(U, G, o, d, tmin, tmax, any, best, cnt);
#else
  bool r = traceGraphImpl(U, G, o, d, tmin, tmax, any, best, cnt);
#endif
#ifdef SS_STATS
  // Totals per ray, then a histogram of nodes visited
  atomic_fetch_add_explicit(&G.stats[0], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[1], cnt.nodes, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[2], cnt.tests, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[3], cnt.pushes, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[4], cnt.leaf, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[8 + min(cnt.nodes / 4, 247u)], 1, memory_order_relaxed);
  // Lockstep cost: each SIMD group pays for its busiest lane on every lane
  uint groupMax = simd_max(cnt.nodes), lanes = simd_sum(1u);
  if (simd_is_first()) {
    atomic_fetch_add_explicit(&G.stats[5], groupMax * 32, memory_order_relaxed);
    atomic_fetch_add_explicit(&G.stats[6], lanes, memory_order_relaxed);
    atomic_fetch_add_explicit(&G.stats[7], 1, memory_order_relaxed);
  }
#endif
  return r;
}

inline bool traceGraphImpl(constant Uniforms& U, Graph G, float3 o, float3 d, float tmin, float tmax, bool any,
                           thread SSResult& best, thread SSCount& cnt) {
  SSEntry stack[SS_STACK];
  int sp = 0;
  best.t = tmax;
  bool found = false;
  intersector<triangle_data> isect;
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  isect.accept_any_intersection(any);
  const uint cap = U.capRem, K = U.unroll;
  for (uint i = 0; i < U.rootCount; i++) {
    SSChild c = G.roots[i];
    uint rem = U.levels - 1;
    uint state = G.index[c.rep * (cap + 1) + min(rem, cap)];
    float3 ol = qinv(c.q, o - float3(c.t)) / c.s, dl = qinv(c.q, d) / c.s;
    float te;
    SSNode n = G.nodes[state];
    if (!slab(ol, dl, n.subLo, n.subHi, tmin, best.t, te)) continue;
    SSEntry e;
    e.q = c.q;
    e.ot = float4(ol, te);
    e.dr = float4(dl, 0);
    e.state = state;
    e.rem = rem;
    stack[sp++] = e;
  }
  for (int guard = 0; sp > 0 && guard < 100000; guard++) {
    SSEntry e = stack[--sp];
    if (e.ot.w >= best.t) continue;
    COUNT(nodes);
    SSNode n = G.nodes[e.state];
    float3 ol = e.ot.xyz, dl = e.dr.xyz;
    uint rem = e.rem;
    uint level = U.levels - 1 - rem;
    float scale = 1 / length(dl);
    bool descend = rem >= K;
    uint mesh = n.ownMesh;
    bool own = level >= U.top;
    bool block = false;  // The mesh is a block of the whole subtree
    if (U.lodScale > 0) {
      float dist = max(length(o + max(e.ot.w, tmin) * d - U.lodEye.xyz), 0.1f);
      int c = max(0, int(ceil(log2(scale * n.size * U.lodScale / dist))));
      if (c <= U.surfelClass && own) {
        // Reyes style: the subtree's box is the geometry. Rays that start inside the box skip it (no
        // self-shadowing by neighbors); coverage is the subtree's projected area over the box's, accepted
        // stochastically.
        float3 inv = 1 / select(dl, float3(1e-20f), abs(dl) < 1e-20f);
        float3 a = (float3(n.subLo) - ol) * inv, b = (float3(n.subHi) - ol) * inv;
        float3 lo = min(a, b), hi = max(a, b);
        float t0 = max(lo.x, max(lo.y, lo.z)), t1 = min(hi.x, min(hi.y, hi.z));
        if (t0 > tmin && t0 <= t1 && t0 < best.t) {
          SSSurfel s = G.surfels[e.state];
          float3 v = dl * scale;
          float3 Mv = float3(s.m0.x * v.x + s.m0.y * v.y + s.m0.z * v.z, s.m0.y * v.x + s.m0.w * v.y + s.m1.x * v.z,
                             s.m0.z * v.x + s.m1.x * v.y + s.m1.y * v.z);
          float3 ext = float3(n.subHi) - float3(n.subLo);
          float boxArea = ext.y * ext.z * abs(v.x) + ext.x * ext.z * abs(v.y) + ext.x * ext.y * abs(v.z);
          float cover = 0.5f * sqrt(max(0.0f, s.m1.z * dot(v, Mv))) / boxArea;
          uint hsh = hash(as_type<uint>(t0) ^ hash(e.state + 0x9e3779b9u * as_type<uint>(ol.x)));
          if (float(hsh >> 8) * (1.0f / 16777216.0f) < cover) {
            float t = min(0.5f * (t0 + t1), best.t);
            found = true;
            best.t = t;
            best.leafMesh = ~0u;
            best.prim = e.state;
            best.q = e.q;
            best.scale = scale * length(ext);
            best.normal = -Mv;
            if (any) return true;
          }
        }
        continue;
      }
      if (c <= U.blockClass && n.blockMesh != ~0u && own) {
        mesh = n.blockMesh + c;
        descend = false;
        block = true;
      } else if (U.ownLods) {
        mesh += min(uint(c), U.maxSmooth);
      }
    } else if (own && rem < U.leafLevels) {
      descend = false;
    }
    float te;
    if (own && mesh != ~0u && slab(ol, dl, block ? float3(n.subLo) : float3(n.ownLo), block ? float3(n.subHi) : float3(n.ownHi), tmin,
                                   best.t, te)) {
      COUNT(leaf);
      auto r = isect.intersect(ray(ol, dl, tmin, best.t), G.leafMesh[mesh].as);
      if (r.type == intersection_type::triangle) {
        found = true;
        best.t = r.distance;
        best.leafMesh = mesh;
        best.prim = r.primitive_id;
        best.bary = r.triangle_barycentric_coord;
        best.q = e.q;
        best.scale = scale;
        if (any) return true;
      }
    }
    if (!descend) continue;
    int first = sp;
    for (uint i = 0; i < n.childCount; i++) {
      device const SSChild& c = G.children[n.childOffset + i];
      COUNT(tests);
      if (U.boundType == 2) {
        // The child's box is stored in this frame: test before paying for the child's frame
        if (!slab(ol, dl, float3(c.center), float3(c.hi), tmin, best.t, te)) continue;
      } else if (U.boundType == 1) {
        // Sphere in this frame, before paying for the child's frame
        float3 m = float3(c.center) - ol;
        float dd = dot(dl, dl), b = dot(m, dl), disc = b * b - dd * (dot(m, m) - c.radius * c.radius);
        if (disc < 0) continue;
        float sq = sqrt(disc);
        te = max((b - sq) / dd, tmin);
        if (te > min((b + sq) / dd, best.t)) continue;
      }
      float3 oc = qinv(c.q, ol - float3(c.t)) / c.s, dc = qinv(c.q, dl) / c.s;
      uint state = G.index[c.rep * (cap + 1) + min(rem - K, cap)];
      if (U.boundType == 0) {
        device const SSNode& cn = G.nodes[state];
        if (!slab(oc, dc, cn.subLo, cn.subHi, tmin, best.t, te)) continue;
      }
      if (sp >= SS_STACK) continue;
      COUNT(pushes);
      SSEntry x;
      x.q = qmul(e.q, c.q);
      x.ot = float4(oc, te);
      x.dr = float4(dc, 0);
      x.state = state;
      x.rem = rem - K;
      // Keep this node's children sorted, nearest on top
      int j = sp++;
#ifdef SS_SORT_ANY
      {
#else
      if (!any) {
#endif
        for (; j > first && stack[j - 1].ot.w < te; j--) stack[j] = stack[j - 1];
      }
      stack[j] = x;
    }
  }
  return found;
}


#ifdef SS_PORTAL

// Recursive re-tracing through portals. Each state has an ordinary two-level instance structure holding K levels
// of its subtree as patch instances, plus one portal per subtree K levels down: a box (the child's bound in the
// child's frame) whose user ID is the child's index. A frame is a state and the ray in the state's frame, so
// precision is relative to the state at every depth. Portals normally show front faces only. Boxes nest, so a
// frame entered through a portal's front face starts outside all of its own portals. A frame that holds the
// ray's origin may start inside some of its portals; those show their back faces within a portal diameter.

#ifndef SS_STACK
#define SS_STACK 16
#endif

struct PFrame {
  float4 q;    // World from local rotation
  float4 ot;   // Local origin, where to resume
  float4 dr;   // Local direction (world distances)
  uint state;
  uint rem;
  uint origin;  // The ray's origin may be inside this frame's portals
  uint mark;    // Hits found before this frame was pushed
};

struct PResult {
  float t;
  uint user;      // Block of the mesh hit, or ~0 for a surfel (prim = state)
  uint prim;
  float2 bary;
  float4 q;
  float4x3 m;     // State from mesh
  float scale;
  float3 normal;
};

inline bool tracePortals(constant Uniforms& U, Graph G, float3 o, float3 d, float tmin, float tmax, bool anyHit,
                         float2 fp, thread PResult& best) {
  PFrame stack[SS_STACK];
  int sp = 0;
  best.t = tmax;
  uint hits = 0, traces = 0, descents = 0, wasted = 0;
  const uint cap = U.capRem, K = U.unroll;
  intersector<triangle_data, instancing, world_space_data> isect;
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);
  // Portals are front faces only; geometry instances disable culling
#ifndef SS_NO_CULL
  isect.set_triangle_cull_mode(triangle_cull_mode::back);
#endif
  for (uint i = 0; i < U.rootCount; i++) {
    SSChild c = G.roots[i];
    PFrame f;
    f.rem = U.levels - 1;
    f.state = G.index[c.rep * (cap + 1) + min(f.rem, cap)];
    f.q = c.q;
    f.ot = float4(qinv(c.q, o - float3(c.t)) / c.s, tmin);
    f.dr = float4(qinv(c.q, d) / c.s, 0);
    device const SSNode& rn = G.nodes[f.state];
    float3 start = f.ot.xyz + tmin * f.dr.xyz;
    f.origin = all(start >= float3(rn.subLo)) && all(start <= float3(rn.subHi));
#ifdef SS_NO_ORIGIN
    f.origin = 0;  // Experiment only: wrong near ray origins
#endif
    f.mark = 0;
    if (sp < SS_STACK) stack[sp++] = f;
  }
  for (int guard = 0; sp > 0 && guard < 4096; guard++) {
    PFrame f = stack[sp - 1];
    if (f.origin) {
      // A portal that contains the ray's start shows only its back face, within one portal diameter of the
      // start. Until then trace without culling, and past the nearest hit look at portal back faces alone.
      device const SSNode& n = G.nodes[f.state];
      float tLimit = tmin + n.portalDiag / length(f.dr.xyz);
      if (f.ot.w >= tLimit || f.rem < K) {
        stack[sp - 1].origin = 0;
        continue;
      }
      bool ahead = f.ot.w < best.t;
      isect.set_triangle_cull_mode(ahead ? triangle_cull_mode::none : triangle_cull_mode::front);
      auto r = isect.intersect(ray(f.ot.xyz, f.dr.xyz, f.ot.w, ahead ? best.t : tLimit), G.tlas[f.state].as,
                               ahead ? 0xff : 2);
      isect.set_triangle_cull_mode(triangle_cull_mode::back);
      traces++;
      if (r.type == intersection_type::none) {
        if (ahead && best.t < tLimit) {
          stack[sp - 1].ot.w = best.t;
        } else {
          if (sp > int(U.rootCount) && f.mark == hits) wasted++;
          sp--;
        }
        continue;
      }
      if (!(r.user_instance_id & 0x80000000u)) {
        hits++;
        best.t = r.distance;
        best.user = r.user_instance_id;
        best.prim = r.primitive_id;
        best.bary = r.triangle_barycentric_coord;
        best.q = f.q;
        best.m = r.object_to_world_transform;
        best.scale = 1 / length(f.dr.xyz);
        if (anyHit) break;
        stack[sp - 1].ot.w = best.t;
        continue;
      }
      float tp = r.distance;
      stack[sp - 1].ot.w = tp * 1.000001f + 1e-30f;
      device const SSChild& c = G.children[n.childOffset + (r.user_instance_id & 0x7fffffffu)];
      float3 oc = qinv(c.q, f.ot.xyz - float3(c.t)) / c.s, dc = qinv(c.q, f.dr.xyz) / c.s;
      bool front = r.triangle_front_facing;
      if (!front) {
        // Entered earlier through its front face, unless the start is inside
        float3 pc = oc + tmin * dc;
        if (any(pc < float3(c.center)) || any(pc > float3(c.hi))) continue;
      }
      if (sp >= SS_STACK) continue;
      PFrame x;
      x.rem = f.rem - K;
      x.state = G.index[c.rep * (cap + 1) + min(x.rem, cap)];
      x.q = qmul(f.q, c.q);
      x.ot = float4(oc, front ? tp * 0.999999f : tmin);
      x.dr = float4(dc, 0);
      x.origin = front ? 0 : 1;
      x.mark = hits;
      stack[sp++] = x;
      descents++;
      continue;
    }
    bool done = f.ot.w >= best.t;
#ifdef SS_ANY_ALL
    isect.accept_any_intersection(anyHit);  // Experiment only: right when there are no portals
#endif
    if (!done) {
      auto r = isect.intersect(ray(f.ot.xyz, f.dr.xyz, f.ot.w, best.t), G.tlas[f.state].as, 0xff);
      traces++;
      if (r.type == intersection_type::none) {
        done = true;
      } else if (!(r.user_instance_id & 0x80000000u)) {
        // Geometry: the closest thing in this frame
        hits++;
        best.t = r.distance;
        best.user = r.user_instance_id;
        best.prim = r.primitive_id;
        best.bary = r.triangle_barycentric_coord;
        best.q = f.q;
        best.m = r.object_to_world_transform;
        best.scale = 1 / length(f.dr.xyz);
        if (anyHit) break;
        done = true;
      } else {
        float tp = r.distance;
        stack[sp - 1].ot.w = tp * 1.000001f + 1e-30f;
        const bool front = true, enter = true;
        if (enter) {
          device const SSNode& n = G.nodes[f.state];
          device const SSChild& c = G.children[n.childOffset + (r.user_instance_id & 0x7fffffffu)];
          PFrame x;
          x.rem = f.rem - K;
          x.state = G.index[c.rep * (cap + 1) + min(x.rem, cap)];
          float3 oc = qinv(c.q, f.ot.xyz - float3(c.t)) / c.s, dc = qinv(c.q, f.dr.xyz) / c.s;
          bool stop = false;
          if (U.stopTau > 0 && front) {
            // Reyes stop: the subtree is below the ray's footprint, so its box is the geometry
            device const SSNode& cn = G.nodes[x.state];
            float scale = 1 / length(dc);
            if (scale * cn.size < U.stopTau * (fp.x + fp.y * tp)) {
              stop = true;
              SSSurfel sf = G.surfels[x.state];
              float3 v = dc * scale;
              float3 Mv = float3(sf.m0.x * v.x + sf.m0.y * v.y + sf.m0.z * v.z, sf.m0.y * v.x + sf.m0.w * v.y + sf.m1.x * v.z,
                                 sf.m0.z * v.x + sf.m1.x * v.y + sf.m1.y * v.z);
              float3 ext = float3(cn.subHi) - float3(cn.subLo);
              float boxArea = ext.y * ext.z * abs(v.x) + ext.x * ext.z * abs(v.y) + ext.x * ext.y * abs(v.z);
              float cover = 0.5f * sqrt(max(0.0f, sf.m1.z * dot(v, Mv))) / boxArea;
              uint hsh = hash(as_type<uint>(tp) ^ hash(x.state + 0x9e3779b9u * as_type<uint>(oc.x)));
              if (float(hsh >> 8) * (1.0f / 16777216.0f) < cover) {
                hits++;
                best.t = tp;
                best.user = ~0u;
                best.prim = x.state;
                best.q = qmul(f.q, c.q);
                best.scale = scale * length(ext);
                best.normal = -Mv;
                if (anyHit) break;
                done = true;
              }
            }
          }
          if (!stop && sp < SS_STACK) {
            x.q = qmul(f.q, c.q);
            x.ot = float4(oc, tp * 0.999999f);
            x.dr = float4(dc, 0);
            x.origin = 0;
            x.mark = hits;
            stack[sp++] = x;
            descents++;
            continue;
          }
        }
      }
    }
    if (done) {
      if (sp > int(U.rootCount) && f.mark == hits) wasted++;
      sp--;
    }
  }
#ifdef SS_STATS
  atomic_fetch_add_explicit(&G.stats[min(traces, 127u)], 1, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[128], descents, memory_order_relaxed);
  atomic_fetch_add_explicit(&G.stats[129], wasted, memory_order_relaxed);
#endif
  return hits > 0;
}

#endif

#define SCENE_PARAMS instance_acceleration_structure accel, Mesh M, Graph G
#define SCENE_ARGS accel, M, G

#else

#define SCENE_PARAMS instance_acceleration_structure accel, Mesh M
#define SCENE_ARGS accel, M

#endif

inline Hit traceScene(constant Uniforms& U, SCENE_PARAMS, float3 o, float3 d, float tmin, float2 fp) {
  Hit h;
  h.hit = false;
  h.ground = false;
  h.t = INFINITY;
#ifdef SS_PORTAL
  PResult pr;
  if (tracePortals(U, G, o, d, tmin, h.t, false, fp, pr)) {
    h.hit = true;
    h.t = pr.t;
    float3 pObj, nObj, gObj;
    if (pr.user == ~0u) {
      nObj = gObj = pr.normal;
      h.color = G.surfels[pr.prim].color.xyz;
    } else {
      shadeTriangle(h, M, pr.user, pr.prim, pr.bary, pObj, nObj, gObj);
      float3x3 L = float3x3(pr.m[0], pr.m[1], pr.m[2]);
      nObj = L * nObj;
      gObj = L * gObj;
    }
    h.p = o + pr.t * d;
    h.ns = normalize(qrot(pr.q, nObj));
    h.ng = normalize(qrot(pr.q, gObj));
    // Offset by the patch's own scale (frame scale times instance scale), as the flat renderer does
    h.eps = 1e-4f * pr.scale * (pr.user == ~0u ? 1.0f : length(pr.m[0])) + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  }
#elif defined(SS_SOFTWARE)
  if (U.top > 0) traceInstances(h, accel, M, o, d, tmin);
  SSResult r;
  if (traceGraph(U, G, o, d, tmin, h.t, false, r)) {
    h.hit = true;
    h.t = r.t;
    float3 pObj, nObj, gObj;
    if (r.leafMesh == ~0u) {
      nObj = gObj = r.normal;
      h.color = G.surfels[r.prim].color.xyz;
    } else {
      shadeTriangle(h, M, r.leafMesh, r.prim, r.bary, pObj, nObj, gObj);
    }
    h.p = o + r.t * d;
    h.ns = normalize(qrot(r.q, nObj));
    h.ng = normalize(qrot(r.q, gObj));
    h.eps = 1e-4f * r.scale + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  }
#else
  traceInstances(h, accel, M, o, d, tmin);
#endif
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

inline bool occluded(constant Uniforms& U, SCENE_PARAMS, float3 o, float3 d, float tmin, float2 fp) {
  if ((U.flags & 1) && d.z < 0 && o.z > 0) return true;
#ifdef SS_PORTAL
  PResult pr;
  return tracePortals(U, G, o, d, tmin, INFINITY, true, fp, pr);
#elif defined(SS_SOFTWARE)
  if (U.top > 0 && occludedInstances(accel, o, d, tmin)) return true;
  SSResult r;
  return traceGraph(U, G, o, d, tmin, INFINITY, true, r);
#else
  return occludedInstances(accel, o, d, tmin);
#endif
}

// MARK: Integrator

kernel void pathTrace(constant Uniforms& U [[buffer(0)]],
                      instance_acceleration_structure accel [[buffer(1)]],
                      device const packed_float3* positions [[buffer(2)]],
                      device const packed_float3* normals [[buffer(3)]],
                      device const uint* indices [[buffer(4)]],
                      device const GeomInfo* geom [[buffer(5)]],
                      device const float4* env [[buffer(6)]],
                      device const float* envMarginal [[buffer(7)]],
                      device const float* envConditional [[buffer(8)]],
                      device const float* envPdfTable [[buffer(9)]],
                      device const float* filterTable [[buffer(10)]],
                      device float4* accum [[buffer(11)]],
                      device const ushort* triRep [[buffer(12)]],
                      device const float4* colors [[buffer(13)]],
#ifdef SS_SOFTWARE
                      device const SSNode* nodes [[buffer(14)]],
                      device const SSChild* children [[buffer(15)]],
                      device const uint* stateIndex [[buffer(16)]],
                      device const SSChild* roots [[buffer(17)]],
                      device const SSLeafMesh* leafMesh [[buffer(18)]],
                      device const SSSurfel* surfels [[buffer(19)]],
#ifdef SS_PORTAL
                      device const SSTlas* tlas [[buffer(20)]],
#endif
#if defined(SS_PORTAL) || defined(SS_STATS)
                      device atomic_uint* stats [[buffer(21)]],
#endif
#endif
                      uint2 gid [[thread_position_in_grid]]) {
  Mesh M = {positions, normals, indices, triRep, colors, geom};
#ifdef SS_SOFTWARE
#if defined(SS_PORTAL)
  Graph G = {nodes, children, stateIndex, roots, leafMesh, surfels, tlas, stats};
#elif defined(SS_STATS)
  Graph G = {nodes, children, stateIndex, roots, leafMesh, surfels, stats};
#else
  Graph G = {nodes, children, stateIndex, roots, leafMesh, surfels};
#endif
#endif
  if (gid.x >= U.size.x || gid.y >= U.size.y) return;
  uint pixelIndex = gid.y * U.size.x + gid.x;
#ifdef SS_SCRAMBLE
  // Experiment: scatter pixels across threads (a bijection mod the pixel count), so SIMD groups lose coherence
  {
    uint n = U.size.x * U.size.y;
    pixelIndex = uint((ulong(pixelIndex) * 2654435761ul) % ulong(n));
    gid = uint2(pixelIndex % U.size.x, pixelIndex / U.size.x);
  }
#endif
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
    float2 fp = float2(0, U.pixelSpread);  // Ray footprint: width at the origin, growth per unit distance
    for (uint depth = 1;; depth++) {
      Hit h = traceScene(U, SCENE_ARGS, o, d, tmin, fp);
      if (!h.hit) {
        float3 Le = envLookup(U, env, d);
        if (specular) L += T * Le;
        else L += T * Le * powerHeuristic(bsdfPdf, envPdf(U, envPdfTable, d));
        break;
      }
      if (depth == 1) alpha = 1;
      fp.x += fp.y * h.t;
      if (U.flags & 8) {
        // Primary visibility: color times a headlight
        L = h.color * abs(dot(h.ns, d));
        break;
      }
#ifdef SS_LEAN
      break;  // Experiment: no shading code at all, to measure traversal alone
#endif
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
          if (!occluded(U, SCENE_ARGS, h.p + off, wo, sideEps, fp)) {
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
          if (lightPdf > 0 && !occluded(U, SCENE_ARGS, h.p + off, we, sideEps, fp)) {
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
        fp.y = max(fp.y, U.diffuseSpread);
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


#if defined(SS_SOFTWARE) && defined(SS_PERSISTENT) && !defined(SS_PORTAL)

#ifndef SS_REFILL
#define SS_REFILL 8
#endif

// MARK: Persistent path tracing
//
// Shader traversal diverges: a group of 32 lanes runs as long as its busiest lane, lanes whose path ended sit
// idle until the group's longest path finishes, and the three places a bounce traces (path ray, sun shadow, sky
// shadow) each run with only the lanes that took that branch. Here a fixed pool of threads loops: every
// iteration each lane issues exactly one ray through a single trace site, then advances its own path, and a lane
// whose path ends takes the next (pixel, sample) from a global counter. Random numbers are drawn in the same order
// as pathTrace, so images match it sample for sample.

// One ray for a lane: a path ray (closest hit, shaded) or a shadow ray (any hit)
inline Hit traceQuery(constant Uniforms& U, SCENE_PARAMS, float3 o, float3 d, float tmin, bool shadow) {
  Hit h;
  h.hit = false;
  h.ground = false;
  h.t = INFINITY;
  bool groundBlocks = shadow && (U.flags & 1) && d.z < 0 && o.z > 0;
  SSResult r;
  bool found = !groundBlocks && traceGraph(U, G, o, d, tmin, INFINITY, shadow, r);
  if (shadow) {
    h.hit = groundBlocks || found;
    return h;
  }
  if (found) {
    h.hit = true;
    h.t = r.t;
    float3 pObj, nObj, gObj;
    shadeTriangle(h, M, r.leafMesh, r.prim, r.bary, pObj, nObj, gObj);
    h.p = o + r.t * d;
    h.ns = normalize(qrot(r.q, nObj));
    h.ng = normalize(qrot(r.q, gObj));
    h.eps = 1e-4f * r.scale + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
  }
  if ((U.flags & 1) && d.z < 0 && o.z > 0) {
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
  return h;
}

kernel void pathTracePersistent(constant Uniforms& U [[buffer(0)]],
                                instance_acceleration_structure accel [[buffer(1)]],
                                device const packed_float3* positions [[buffer(2)]],
                                device const packed_float3* normals [[buffer(3)]],
                                device const uint* indices [[buffer(4)]],
                                device const GeomInfo* geom [[buffer(5)]],
                                device const float4* env [[buffer(6)]],
                                device const float* envMarginal [[buffer(7)]],
                                device const float* envConditional [[buffer(8)]],
                                device const float* envPdfTable [[buffer(9)]],
                                device const float* filterTable [[buffer(10)]],
                                device atomic_float* accum [[buffer(11)]],
                                device const ushort* triRep [[buffer(12)]],
                                device const float4* colors [[buffer(13)]],
                                device const SSNode* nodes [[buffer(14)]],
                                device const SSChild* children [[buffer(15)]],
                                device const uint* stateIndex [[buffer(16)]],
                                device const SSChild* roots [[buffer(17)]],
                                device const SSLeafMesh* leafMesh [[buffer(18)]],
                                device const SSSurfel* surfels [[buffer(19)]],
#ifdef SS_STATS
                                device atomic_uint* stats [[buffer(21)]],
#endif
                                device atomic_uint* work [[buffer(22)]]
#ifdef SS_TGBOX
                                , uint tid [[thread_index_in_threadgroup]], uint tgSize [[threads_per_threadgroup]]
#endif
                                ) {
  Mesh M = {positions, normals, indices, triRep, colors, geom};
#ifdef SS_STATS
  Graph G = {nodes, children, stateIndex, roots, leafMesh, surfels, stats};
#else
  Graph G = {nodes, children, stateIndex, roots, leafMesh, surfels};
#endif
#ifdef SS_TGBOX
  // Box i as (lo.xyz, hi.x) at i and (hi.yz, -, -) at SS_TGBOX + i: 24 bytes of the 32 used per child
  threadgroup float4 box[2 * SS_TGBOX];
  for (uint i = tid; i < SS_TGBOX; i += tgSize) {
    device const SSChild& ch = children[i];
    box[i] = float4(float3(ch.center), ch.hi[0]);
    box[SS_TGBOX + i] = float4(ch.hi[1], ch.hi[2], 0, 0);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  G.box = box;
#endif
  const uint pixels = U.size.x * U.size.y, total = pixels * U.samples;

  // Path state
  bool active = false;
  uint pixelIndex = 0;
  Rng rng;
  float3 o = 0, d = 0, L = 0, T = 1;
  float alpha = 0, bsdfPdf = 0, tmin = 0;
  bool specular = true;
  float2 fp = 0;
  uint depth = 1;
  // Pending rays: 0 = path ray, 1 = sun shadow, 2 = sky shadow; shadow rays add their contribution if unblocked
  uint step = 0;
  bool sunPending = false, skyPending = false, cont = false;
  float3 sunO = 0, skyO = 0, skyD = 0, sunC = 0, skyC = 0;
  float sunEps = 0, skyEps = 0;

  // Traversal state of this lane's current ray
  SSTrav Q;
  Q.sp = 0;
  bool issued = false, exhausted = false, groundBlocks = false, shadow = false;
  float3 qo = 0, qd = 0;
  SSCount cnt = {0, 0, 0, 0};
  intersector<triangle_data> isect;
  isect.assume_geometry_type(geometry_type::triangle);
  isect.force_opacity(forced_opacity::opaque);

  for (uint guard = 0; guard < 100000000; guard++) {
    // Traverse until enough lanes have finished their ray to be worth refilling together
    for (;;) {
#ifdef SS_LEAFBATCH
      // Lanes with a parked hardware query wait until enough of the group has one, then all run together
      bool parked = Q.pend != ~0u;
      bool trav = Q.sp > 0 && !parked;
      uint busy = simd_sum(trav ? 1u : 0u), want = simd_sum(parked ? 1u : 0u);
      if (want > 0 && (want >= SS_LEAFBATCH || busy == 0)) {
        if (parked) travLeaf(U, G, Q, isect);
        continue;
      }
      uint ready = simd_sum(Q.sp == 0 && !exhausted ? 1u : 0u);
#else
      bool trav = Q.sp > 0;
      uint busy = simd_sum(trav ? 1u : 0u);
      uint ready = simd_sum(!trav && !exhausted ? 1u : 0u);
#endif
      if (busy == 0 || ready >= SS_REFILL) break;
#ifdef SS_STATS
      if (simd_is_first()) atomic_fetch_add_explicit(&G.stats[5], 32u, memory_order_relaxed);
#endif
      if (trav) travStep(U, G, Q, cnt, isect);
    }
#ifdef SS_STATS
    if (simd_is_first()) atomic_fetch_add_explicit(&G.stats[7], 1u, memory_order_relaxed);
    if (Q.sp == 0 && active) atomic_fetch_add_explicit(&G.stats[6], 1u, memory_order_relaxed);
#endif

    // Lanes whose ray is done: shade it and advance the path
    if (active && issued && Q.sp == 0) {
      issued = false;
#ifdef SS_STATS
      atomic_fetch_add_explicit(&G.stats[0], 1u, memory_order_relaxed);
      atomic_fetch_add_explicit(&G.stats[1], cnt.nodes, memory_order_relaxed);
      atomic_fetch_add_explicit(&G.stats[2], cnt.tests, memory_order_relaxed);
      atomic_fetch_add_explicit(&G.stats[3], cnt.pushes, memory_order_relaxed);
      atomic_fetch_add_explicit(&G.stats[4], cnt.leaf, memory_order_relaxed);
      atomic_fetch_add_explicit(&G.stats[8 + min(cnt.nodes / 4, 247u)], 1u, memory_order_relaxed);
      cnt = {0, 0, 0, 0};
#endif
      Hit h;
      h.hit = false;
      h.ground = false;
      h.t = INFINITY;
      if (shadow) {
        h.hit = groundBlocks || Q.found;
      } else {
        if (Q.found) {
          h.hit = true;
          h.t = Q.best.t;
          float3 pObj, nObj, gObj;
          shadeTriangle(h, M, Q.best.leafMesh, Q.best.prim, Q.best.bary, pObj, nObj, gObj);
          h.p = qo + Q.best.t * qd;
          h.ns = normalize(qrot(Q.best.q, nObj));
          h.ng = normalize(qrot(Q.best.q, gObj));
          h.eps = 1e-4f * Q.best.scale + 4e-6f * max(max(abs(h.p.x), abs(h.p.y)), abs(h.p.z));
        }
        if ((U.flags & 1) && qd.z < 0 && qo.z > 0) {
          float t = -qo.z / qd.z;
          if (t > Q.tmin && t < h.t) {
            float3 p = qo + t * qd;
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
      bool finished = false;
      if (shadow) {
        if (!h.hit) L += step == 1 ? sunC : skyC;
        if (step == 1 && skyPending) step = 2;
        else if (cont) step = 0;
        else finished = true;
      } else {
        // Path ray: the body of pathTrace's bounce loop, with shadow rays queued instead of traced
        sunPending = skyPending = cont = false;
        if (!h.hit) {
          float3 Le = envLookup(U, env, d);
          if (specular) L += T * Le;
          else L += T * Le * powerHeuristic(bsdfPdf, envPdf(U, envPdfTable, d));
          finished = true;
        } else {
          if (depth == 1) alpha = 1;
          fp.x += fp.y * h.t;
          if (U.flags & 8) {
            L = h.color * abs(dot(h.ns, d));
            finished = true;
          } else if (depth >= U.maxDepth) {
            finished = true;
          } else {
            float3 wi = -d;
            float3 ns = h.ns;
            float cosI = dot(ns, wi);
            if (cosI <= 0) {
              finished = true;
            } else {
              float3x3 F = frameFromNormal(ns);
              bool gold = !h.ground && U.material == 1;
              float Fi = 0, probSpecular = 0;
              float3 diffuse = h.color;
              if (h.ground) {
                Fi = fresnelDielectric(cosI, U.plasticEta);
                probSpecular = Fi * U.plasticSpecularWeight / (Fi * U.plasticSpecularWeight + (1 - Fi) * (1 - U.plasticSpecularWeight));
                diffuse = float3(U.groundDiffuse) / (1 - U.plasticFdrInt);
              }
              float sideEps = h.eps;
              if (!gold) {
                float3 wo = U.sunDir.xyz;
                float cosO = dot(ns, wo);
                if (cosO > 0) {
                  float3 f = diffuse * (cosO / M_PI_F);
                  if (h.ground) f *= (1 - Fi) * (1 - fresnelDielectric(cosO, U.plasticEta)) / (U.plasticEta * U.plasticEta);
                  sunPending = true;
                  sunO = h.p + h.ng * (dot(h.ng, wo) > 0 ? sideEps : -sideEps);
                  sunEps = sideEps;
                  sunC = T * f * U.sunIrradiance.xyz;
                }
                float2 texel;
                float3 we = envSample(U, envMarginal, envConditional, float2(rng.next(), rng.next()), texel);
                float cosE = dot(ns, we);
                if (cosE > 0) {
                  float lightPdf = envPdf(U, envPdfTable, we);
                  if (lightPdf > 0) {
                    float3 f = diffuse * (cosE / M_PI_F);
                    float pdfB = cosE / M_PI_F;
                    if (h.ground) {
                      f *= (1 - Fi) * (1 - fresnelDielectric(cosE, U.plasticEta)) / (U.plasticEta * U.plasticEta);
                      pdfB *= 1 - probSpecular;
                    }
                    skyPending = true;
                    skyO = h.p + h.ng * (dot(h.ng, we) > 0 ? sideEps : -sideEps);
                    skyD = we;
                    skyEps = sideEps;
                    skyC = T * f * envLookup(U, env, we) / lightPdf * powerHeuristic(lightPdf, pdfB);
                  }
                }
              }
              // BSDF sampling
              float3 wo;
              bool alive = true;
              if (gold) {
                wo = 2 * cosI * ns - wi;
                T *= fresnelConductor(cosI, U.goldEta.xyz, U.goldK.xyz);
                specular = true;
              } else if (h.ground && rng.next() < probSpecular) {
                wo = float3(-wi.x, -wi.y, wi.z);
                T *= Fi / probSpecular;
                specular = true;
              } else {
                float3 local = cosineHemisphere(float2(rng.next(), rng.next()));
                wo = F * local;
                float cosO = local.z;
                if (cosO <= 0) {
                  alive = false;
                } else {
                  if (h.ground) {
                    T *= diffuse * ((1 - Fi) * (1 - fresnelDielectric(cosO, U.plasticEta)) / (U.plasticEta * U.plasticEta) / (1 - probSpecular));
                    bsdfPdf = (1 - probSpecular) * cosO / M_PI_F;
                  } else {
                    T *= diffuse;
                    bsdfPdf = cosO / M_PI_F;
                  }
                  specular = false;
                  fp.y = max(fp.y, U.diffuseSpread);
                }
              }
              if (alive && depth >= 5) {
                float q = min(max(T.x, max(T.y, T.z)), 0.95f);
                if (rng.next() >= q) alive = false;
                else T /= q;
              }
              if (alive) {
                cont = true;
                o = h.p + h.ng * (dot(h.ng, wo) > 0 ? sideEps : -sideEps);
                d = wo;
                tmin = sideEps;
                depth++;
              }
              if (sunPending) step = 1;
              else if (skyPending) step = 2;
              else if (cont) step = 0;
              else finished = true;
            }
          }
        }
      }
      if (finished) {
        if (all(isfinite(L))) {
          atomic_fetch_add_explicit(&accum[4 * pixelIndex + 0], L.x, memory_order_relaxed);
          atomic_fetch_add_explicit(&accum[4 * pixelIndex + 1], L.y, memory_order_relaxed);
          atomic_fetch_add_explicit(&accum[4 * pixelIndex + 2], L.z, memory_order_relaxed);
          atomic_fetch_add_explicit(&accum[4 * pixelIndex + 3], alpha, memory_order_relaxed);
        }
        active = false;
      }
    }

    // Lanes without a path claim new ones
    if (!exhausted || active) {
      // Lanes without a path claim the next items, one atomic per group
      bool need = !active;
      uint want = simd_sum(need ? 1u : 0u);
      if (want > 0) {
        uint base = 0;
        if (simd_is_first()) base = atomic_fetch_add_explicit(work, want, memory_order_relaxed);
        base = simd_broadcast_first(base);
        uint item = base + simd_prefix_exclusive_sum(need ? 1u : 0u);
        if (need && item >= total) exhausted = true;
        if (need && item < total) {
          uint s = item / pixels;
          pixelIndex = item - s * pixels;
#ifdef SS_SCRAMBLE
          pixelIndex = uint((ulong(pixelIndex) * 2654435761ul) % ulong(pixels));
#endif
          uint2 pixel = uint2(pixelIndex % U.size.x, pixelIndex / U.size.x) + U.offset;
          uint sampleIndex = U.sampleStart + s;
          rng.state = hash(hash(pixel.x + hash(pixel.y + hash(U.seed))) ^ hash(sampleIndex * 0x9e3779b9u + 0x632be5abu));
          float fx = filterTable[min(uint(rng.next() * 1024), 1023u)];
          float fy = filterTable[min(uint(rng.next() * 1024), 1023u)];
          float px = pixel.x + 0.5f + fx, py = pixel.y + 0.5f + fy;
          float sx = 2 * px / U.fullSize.x - 1, sy = 1 - 2 * py / U.fullSize.y;
          d = normalize(U.camForward.xyz + sx * U.camRight.xyz + sy * U.camUp.xyz);
          o = U.camOrigin.xyz;
          L = 0;
          T = 1;
          alpha = 0;
          specular = true;
          bsdfPdf = 0;
          tmin = 0.1f;
          fp = float2(0, U.pixelSpread);
          depth = 1;
          step = 0;
          active = true;
        }
      }
    }
    if (simd_all(!active)) break;

    // Start the next ray of every lane that needs one
    if (active && !issued) {
      issued = true;
      shadow = step != 0;
      qo = step == 0 ? o : step == 1 ? sunO : skyO;
      qd = step == 0 ? d : step == 1 ? U.sunDir.xyz : skyD;
      float qt = step == 0 ? tmin : step == 1 ? sunEps : skyEps;
      groundBlocks = shadow && (U.flags & 1) && qd.z < 0 && qo.z > 0;
      travBegin(U, G, Q, qo, qd, qt, INFINITY, shadow);
      if (groundBlocks) Q.sp = 0;
    }
  }
}

#endif
