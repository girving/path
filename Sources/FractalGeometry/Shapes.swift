// Instanced self-similar shapes beyond the developed curves: the Sierpinski tetrahedron and a 3D fern. Each is a
// few small meshes, placed many times by uniform scale, rotation and translation (instances keep their normals
// right only under uniform scaling).

import Foundation
import simd

/// Mesh from positions and triangles, with area weighted vertex normals
func meshGeometry(_ X: [SIMD3<Double>], _ tris: [Tri], transforms: [Mat4], colors: [Int32]? = nil) -> RepGeometry {
  RepGeometry(positions: X, normals: TriangleSoup(tris).vertexNormals(X), tris: tris, transforms: transforms,
              boundary: false, colors: colors)
}

func similarity(scale: Double, rotation R: simd_double3x3 = matrix_identity_double3x3, translation t: SIMD3<Double>)
  -> Mat4
{
  Mat4(SIMD4(scale * R.columns.0, 0), SIMD4(scale * R.columns.1, 0), SIMD4(scale * R.columns.2, 0), SIMD4(t, 1))
}

// MARK: Sierpinski tetrahedron

/// Regular tetrahedron of edge 2 standing on z = 0, base centered on the z axis
let tetrahedronCorners: [SIMD3<Double>] = {
  let r = 2 / sqrt(3.0), h = 2 * sqrt(2.0 / 3)
  return (0..<3).map { k in
    let a = 2 * Double.pi * Double(k) / 3 + .pi / 2
    return SIMD3(r * cos(a), r * sin(a), 0)
  } + [SIMD3(0, 0, h)]
}()

/// The Sierpinski tetrahedron after `levels` subdivisions: 4^levels tetrahedra of edge 2^(1 - levels), each a
/// half size copy of its parent toward one corner. Faces are flat (each face has its own vertices).
public func sierpinskiSurface(levels: Int) -> Surface {
  let v = tetrahedronCorners
  // Faces outward: each omits one corner
  var X: [SIMD3<Double>] = [], tris: [Tri] = []
  for omit in 0..<4 {
    var f = (0..<4).filter { $0 != omit }.map { v[$0] }
    let n = simd_cross(f[1] - f[0], f[2] - f[0])
    if simd_dot(n, f[0] - v[omit]) < 0 { f.swapAt(1, 2) }
    let b = Int32(X.count)
    X += f
    tris.append(Tri(b, b + 1, b + 2))
  }
  var origins: [SIMD3<Double>] = [.zero]
  var scale = 1.0
  for _ in 0..<levels {
    scale /= 2
    origins = origins.flatMap { o in v.map { o + scale * $0 } }
  }
  let lift = SIMD3<Double>(0, 0, 0.002)
  let transforms = origins.map { similarity(scale: scale, translation: $0 + lift) }
  var rep = meshGeometry(X, tris, transforms: transforms)
  rep.normals = tris.flatMap { t -> [SIMD3<Double>] in
    let n = simd_normalize(simd_cross(X[Int(t.y)] - X[Int(t.x)], X[Int(t.z)] - X[Int(t.x)]))
    return [n, n, n]
  }
  return Surface(reps: [rep], groundTransform: matrix_identity_double4x4, interiorCount: 1, boundaryCount: 0,
                 patchCount: transforms.count)
}

// MARK: Fern

/// A stem segment: a slender ellipsoid along x from 0 to 1 (a little longer, so neighbors overlap smoothly)
func stemMesh(radius: Double) -> ([SIMD3<Double>], [Tri]) {
  let (X, tris) = icosphere(levels: 2)
  return (X.map { SIMD3(0.5 + 0.6 * $0.x, radius * $0.y, radius * $0.z) }, tris)
}

/// A leaflet: an open, slightly cupped sheet along x from 0 to 1, rounded at both ends, curling down at the tip
func leafletMesh(width: Double) -> ([SIMD3<Double>], [Tri]) {
  let nu = 14, nv = 6
  var X: [SIMD3<Double>] = [], tris: [Tri] = []
  for i in 0...nu {
    let u = Double(i) / Double(nu)
    let w = width * pow(sin(.pi * u), 0.6) * (1 - 0.35 * u)
    for j in 0...nv {
      let s = 2 * Double(j) / Double(nv) - 1
      X.append(SIMD3(u, s * w, 0.6 * w * s * s - 0.12 * u * u))
    }
  }
  for i in 0..<nu {
    for j in 0..<nv {
      let a = Int32(i * (nv + 1) + j), b = a + Int32(nv + 1)
      tris += [Tri(a, b, a + 1), Tri(a + 1, b, b + 1)]
    }
  }
  return (X, tris)
}

public struct FernParams: Sendable {
  public var fronds = 9
  /// Young fronds, still unfurling
  public var young = 2
  /// Pinnation depth: 3 is tripinnate (frond, pinna, pinnule, then leaflets)
  public var depth = 3
  /// Rachis nodes at each depth, from the frond down
  public var nodes = [22, 14, 10, 7]
  public var seed: UInt64 = 7
  public init() {}
}

/// Fern palette entries: rgb is linear albedo, w the fraction of it transmitted (the leaf material)
public let fernPalette: [SIMD4<Double>] = {
  var p: [SIMD4<Double>] = [SIMD4(0.16, 0.13, 0.05, 0), SIMD4(0.10, 0.16, 0.04, 0)]  // Stems: brown, green
  for k in 0..<10 {
    // Leaflets: deep green near the base of each frond to bright young green at its tip
    let u = Double(k) / 9
    p.append(SIMD4(0.05 + 0.10 * u, 0.20 + 0.16 * u, 0.025 + 0.02 * u, 0.45))
  }
  // Old fronds: yellowing toward the tip
  p += [SIMD4(0.14, 0.24, 0.04, 0.45), SIMD4(0.24, 0.26, 0.05, 0.5), SIMD4(0.34, 0.27, 0.06, 0.55)]
  return p
}()

/// A clump of tripinnate fronds arching out from the origin. A frond is a gently curving rachis of tapering
/// segments; at each node a pair of pinnae leaves it, each a smaller frond of the same construction, down to
/// leaflets. Pinna size follows a lanceolate outline: small at the base, largest a third of the way up, shrinking
/// to the tip.
public func fernSurface(_ p: FernParams = FernParams()) -> Surface {
  var rng = SplitMix(seed: p.seed)
  var stems: [Mat4] = [], stemColors: [Int32] = []
  var leaves: [Mat4] = [], leafColors: [Int32] = []

  func rotation(_ axis: SIMD3<Double>, _ angle: Double) -> simd_double3x3 {
    simd_double3x3(simd_quatd(angle: angle, axis: simd_normalize(axis)))
  }

  /// Uniform in [lo, hi]
  func vary(_ lo: Double, _ hi: Double) -> Double { lo + (hi - lo) * rng.uniform() }

  /// How a frond grows: overall arch, a curl that coils its tip (young fronds unfurling), and leaflet color
  struct Growth {
    var bend: Double
    var curl = 0.0
    var color: (Double) -> Int32
  }

  /// A frond along frame R's x axis (y: side, z: its upper face), from o, of total length `length`. u0 is where
  /// it sits along the main frond (0 base to 1 tip), for leaflet color. Every level varies at random: node
  /// count, segment wander and twist, pinna angles, sizes and spacing, and the odd missing or stunted pinna.
  func frond(_ o: SIMD3<Double>, _ R: simd_double3x3, length: Double, depth: Int, level: Int, u0: Double,
             growth g: Growth) {
    let base = p.nodes[min(level, p.nodes.count - 1)]
    let n = max(3, base + Int(vary(-0.25, 0.25) * Double(base)))
    var o = o, R = R
    // Segment lengths shrink toward the tip, summing to length
    let shrink = vary(0.925, 0.955)
    var seg = length * (1 - shrink) / (1 - pow(shrink, Double(n)))
    let bend = level == 0 ? g.bend : vary(-0.04, -0.012)  // Arch down along the frond
    let wander = level == 0 ? vary(-0.04, 0.04) : vary(-0.02, 0.02), twist = vary(-0.03, 0.03)
    let bare = level == 0 ? 2 + Int(vary(0, 2.99)) : 0  // The stipe: bare nodes at the base of a frond
    let spacing = vary(0.25, 0.45)  // Where along each segment the pinna pair attaches, left and right apart
    for i in 0..<n {
      let u = Double(i) / Double(n)
      stems.append(similarity(scale: seg, rotation: R, translation: o))
      stemColors.append(level == 0 ? 0 : 1)
      let end = o + seg * R.columns.0
      if i >= bare {
        // Lanceolate outline over the leafy part
        let v = Double(i - bare) / Double(max(1, n - bare))
        let outline = pow(sin(.pi * min(1, 0.15 + 0.95 * v)), 0.9) * (1 - 0.55 * v)
        let curled = 1 - 0.6 * min(1, g.curl * 4)  // Unfurling fronds have small, tight pinnae
        for side in [-1.0, 1.0] {
          if rng.uniform() < (level == 0 ? 0.02 : 0.05) { continue }  // Missing
          var size = length * (level == 0 ? 0.30 : 0.42) * outline * curled * vary(0.8, 1.15)
          if rng.uniform() < 0.04 { size *= 0.5 }  // Stunted
          // Pinna frame: swing out from the rachis in its plane, tilt the face up a little, droop slightly
          let swing = side * (.pi / 2 - 0.55 - 0.25 * v + vary(-0.12, 0.12) - 0.8 * g.curl)
          var Rp = R * rotation(SIMD3(0, 0, 1), swing)
          Rp = Rp * rotation(SIMD3(1, 0, 0), side * (0.25 + vary(-0.15, 0.15)))
          Rp = Rp * rotation(SIMD3(0, 1, 0), vary(0.0, 0.16))
          let at = o + (side < 0 ? spacing : spacing + 0.4) * seg * R.columns.0
          let uChild = level == 0 ? v : u0
          guard size > 0 else { continue }
          if depth == 0 {
            leaves.append(similarity(scale: size * 1.1, rotation: Rp, translation: at))
            leafColors.append(g.color(uChild))
          } else {
            frond(at, Rp, length: size, depth: depth - 1, level: level + 1, u0: uChild,
                  growth: Growth(bend: 0, curl: g.curl, color: g.color))
          }
        }
      }
      o = end
      // Arch (more toward the tip), coil, and a little wander and twist
      let coil = level == 0 ? g.curl * 9 * pow(u, 3) : g.curl * 2 * u
      R = R * rotation(SIMD3(0, 1, 0), -bend * (1 + 1.5 * u) + coil)
      R = R * rotation(SIMD3(0, 0, 1), wander + vary(-0.015, 0.015))
      R = R * rotation(SIMD3(1, 0, 0), twist)
      seg *= shrink
    }
    // Leaflet at the very tip
    if depth == 0 || level >= 1 {
      leaves.append(similarity(scale: seg * 1.8, rotation: R, translation: o))
      leafColors.append(g.color(u0))
    }
  }

  let up = SIMD3<Double>(0, 0, 1)
  func plant(elevation: Double, phi: Double, length: Double, growth: Growth) {
    let x = SIMD3(cos(elevation) * cos(phi), cos(elevation) * sin(phi), sin(elevation))
    let z = simd_normalize(up - simd_dot(up, x) * x)
    let y = simd_cross(z, x)
    frond(SIMD3(0, 0, -0.05), simd_double3x3(x, y, z), length: length, depth: p.depth - 1, level: 0, u0: 0,
          growth: growth)
  }
  // Mature fronds, the oldest lowest and longest, yellowing
  for k in 0..<p.fronds {
    let phi = 2 * Double.pi * (Double(k) + vary(-0.35, 0.35)) / Double(p.fronds)
    let old = rng.uniform() < 0.25
    let shift = Int(vary(-2, 2.99))  // Some fronds a little darker or lighter
    let color: (Double) -> Int32 = old
      ? { u in Int32(12 + min(2, Int(u * 3))) }
      : { u in Int32(2 + max(0, min(9, Int(u * 10) + shift))) }
    plant(elevation: old ? vary(0.55, 0.8) : vary(0.85, 1.25), phi: phi,
          length: (old ? 3.1 : 2.7) * vary(0.85, 1.15),
          growth: Growth(bend: (old ? -0.04 : -0.03) * vary(0.6, 1.4), color: color))
  }
  // Young fronds unfurling from the center, their tips still coiled
  for _ in 0..<p.young {
    plant(elevation: vary(1.2, 1.4), phi: vary(0, 2 * .pi), length: vary(1.3, 1.9),
          growth: Growth(bend: -0.01, curl: vary(0.35, 0.5), color: { _ in 11 }))
  }

  // Fronds rise from just below the ground; any leaflet tip that reaches the ground rests on it
  let lift = matrix_identity_double4x4
  let (sX, sT) = stemMesh(radius: 0.05)
  let (lX, lT) = leafletMesh(width: 0.17)
  let reps = [meshGeometry(sX, sT, transforms: stems.map { lift * $0 }, colors: stemColors),
              meshGeometry(lX, lT, transforms: leaves.map { lift * $0 }, colors: leafColors)]
  var s = Surface(reps: reps, groundTransform: matrix_identity_double4x4, interiorCount: 2, boundaryCount: 0,
                  patchCount: stems.count + leaves.count)
  s.palette = fernPalette
  s.colorCount = fernPalette.count
  return s
}

/// Small deterministic generator for shape layouts
struct SplitMix {
  var state: UInt64
  init(seed: UInt64) { state = seed }
  mutating func next() -> UInt64 {
    state &+= 0x9E37_79B9_7F4A_7C15
    var z = state
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
  }
  mutating func uniform() -> Double { Double(next() >> 11) / Double(1 << 53) }
}
