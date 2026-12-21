// Sphere flake (Haines, "A Proposal for Standard Graphics Environments", 1987): a sphere carrying nine spheres a
// third its radius, touching it, six around its equator and three above, each carrying nine more facing away from
// it, and so on. Rendered as one unit sphere, intersected exactly (or tessellated), instanced once per ball.

import Foundation
import simd

/// Unit icosphere: the icosahedron split `levels` times, projected to the sphere, with exact normals
public func icosphere(levels: Int) -> (positions: [SIMD3<Double>], tris: [Tri]) {
  let g = (1 + sqrt(5.0)) / 2
  var X: [SIMD3<Double>] = [
    SIMD3(-1, g, 0), SIMD3(1, g, 0), SIMD3(-1, -g, 0), SIMD3(1, -g, 0),
    SIMD3(0, -1, g), SIMD3(0, 1, g), SIMD3(0, -1, -g), SIMD3(0, 1, -g),
    SIMD3(g, 0, -1), SIMD3(g, 0, 1), SIMD3(-g, 0, -1), SIMD3(-g, 0, 1),
  ].map { simd_normalize($0) }
  var tris: [Tri] = [
    Tri(0, 11, 5), Tri(0, 5, 1), Tri(0, 1, 7), Tri(0, 7, 10), Tri(0, 10, 11),
    Tri(1, 5, 9), Tri(5, 11, 4), Tri(11, 10, 2), Tri(10, 7, 6), Tri(7, 1, 8),
    Tri(3, 9, 4), Tri(3, 4, 2), Tri(3, 2, 6), Tri(3, 6, 8), Tri(3, 8, 9),
    Tri(4, 9, 5), Tri(2, 4, 11), Tri(6, 2, 10), Tri(8, 6, 7), Tri(9, 8, 1),
  ]
  for _ in 0..<levels {
    var mid: [SIMD2<Int32>: Int32] = [:]
    func midpoint(_ a: Int32, _ b: Int32) -> Int32 {
      let key = SIMD2(min(a, b), max(a, b))
      if let m = mid[key] { return m }
      X.append(simd_normalize(X[Int(a)] + X[Int(b)]))
      let m = Int32(X.count - 1)
      mid[key] = m
      return m
    }
    var next: [Tri] = []
    next.reserveCapacity(4 * tris.count)
    for t in tris {
      let ab = midpoint(t.x, t.y), bc = midpoint(t.y, t.z), ca = midpoint(t.z, t.x)
      next += [Tri(t.x, ab, ca), Tri(t.y, bc, ab), Tri(t.z, ca, bc), Tri(ab, bc, ca)]
    }
    tris = next
  }
  return (X, tris)
}

/// Ball transforms (uniform scale, rotation, translation of the unit sphere), the root of radius 1 at the origin
/// with its "up" along +z. Level 0 is the root alone.
public func sphereFlakeTransforms(levels: Int) -> [Mat4] {
  // Child directions in the parent's frame, where the parent's axis (away from its own parent) is +z
  var dirs: [SIMD3<Double>] = []
  for k in 0..<6 {
    let a = Double(k) * .pi / 3
    dirs.append(SIMD3(cos(a), sin(a), 0))
  }
  let lat = Double.pi / 3
  for k in 0..<3 {
    let a = Double(k) * 2 * .pi / 3 + .pi / 6
    dirs.append(SIMD3(cos(lat) * cos(a), cos(lat) * sin(a), sin(lat)))
  }
  // Child frame: its axis along the direction, its own equator rotated by the direction's azimuth so that rings
  // don't line up from level to level
  func frame(_ z: SIMD3<Double>) -> simd_double3x3 {
    let helper = abs(z.z) < 0.9 ? SIMD3<Double>(0, 0, 1) : SIMD3<Double>(1, 0, 0)
    let x = simd_normalize(simd_cross(helper, z))
    let y = simd_cross(z, x)
    return simd_double3x3(x, y, z)
  }
  let childLocal: [Mat4] = dirs.map { d in
    let R = frame(d)
    let s = 1.0 / 3
    return Mat4(SIMD4(s * R.columns.0, 0), SIMD4(s * R.columns.1, 0), SIMD4(s * R.columns.2, 0),
                SIMD4((1 + s) * d, 1))
  }
  var level: [Mat4] = [matrix_identity_double4x4]
  var all = level
  for _ in 0..<levels {
    var next: [Mat4] = []
    next.reserveCapacity(level.count * 9)
    for A in level { for C in childLocal { next.append(A * C) } }
    all += next
    level = next
  }
  return all
}

/// The sphere flake as an instanced surface: root of the given radius, resting just above the ground
public func sphereFlakeSurface(levels: Int, radius: Double, analytic: Bool = true, sphereLevels: Int = 6) -> Surface {
  let (X, tris) = icosphere(levels: sphereLevels)
  var transforms = sphereFlakeTransforms(levels: levels)
  // Lowest point over all balls, to set the flake on the ground with a small gap
  var lowest = Double.infinity
  for A in transforms { lowest = min(lowest, A.columns.3.z - simd_length(SIMD3(A.columns.0.x, A.columns.0.y, A.columns.0.z))) }
  let lift = Mat4(SIMD4(radius, 0, 0, 0), SIMD4(0, radius, 0, 0), SIMD4(0, 0, radius, 0),
                  SIMD4(0, 0, radius * (0.01 - lowest), 1))
  transforms = transforms.map { lift * $0 }
  var rep = RepGeometry(positions: X, normals: X, tris: tris, transforms: transforms, boundary: false)
  rep.sphere = analytic
  return Surface(reps: [rep], groundTransform: matrix_identity_double4x4, interiorCount: 1, boundaryCount: 0,
                 patchCount: transforms.count)
}
