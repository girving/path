// Exact limit surface of our (modified) Loop subdivision as quartic Bezier triangles, for analytic ray tracing.
//
// A triangle whose 12 point control net (its vertices and their neighbors) is all interior and of valence 6 is
// a regular patch: its limit surface is a quartic box spline, which we convert exactly to a Bezier triangle by
// sampling exact limit positions at its 15 domain points and interpolating. (geode's modified rules give edges
// at an irregular vertex an enlarged stencil, so we need the whole net regular, not just the three vertices.)
//
// Near an irregular vertex the limit surface is an infinite sequence of rings of such pieces shrinking toward
// it. We subdivide locally (re-extracting a 3 ring neighborhood at each level, which keeps every value we use
// exact) and emit each piece as soon as it is regular. The ray tracer's BVH then picks the ring, the job Stam's
// eigenbasis evaluation does in closed form. At `maxLevel` the remaining pieces at the irregular vertex are
// emitted as flat triangles of their control points; with the default they are far smaller than the level 5
// triangles the posters were rendered with.
//
// Thickness is subdivided with the same rules, so it is a scalar quartic on each piece too.

import Foundation
import simd

/// One piece of limit surface: quartic Bezier control points for position and thickness, plus where it lies
/// in its coarse triangle's domain (barycentric (u, v) of the corners; corner x at (0, 0), y at (1, 0), z at (0, 1))
public struct QuarticPatch: Sendable {
  public var P: [SIMD3<Double>]  // 15, in `quarticIndices` order
  public var H: [Double]         // 15 thickness coefficients
  public var coarse: Int         // Own coarse triangle
  public var domain: [SIMD2<Double>]  // 3 corners
  public var level: Int          // Subdivision level of this piece (relative to the coarse mesh)
  public var flat: Bool          // A truncation cap rather than exact limit surface
}

/// Quartic Bezier indices (i, j, k), i + j + k = 4, for barycentric (w, u, v) = (1 - u - v, u, v)
public let quarticIndices: [SIMD3<Int>] = {
  var r: [SIMD3<Int>] = []
  for k in 0...4 { for j in 0...(4 - k) { r.append(SIMD3(4 - j - k, j, k)) } }
  return r
}()

private func factorial(_ n: Int) -> Double { n <= 1 ? 1 : Double(n) * factorial(n - 1) }

/// Bernstein basis values at (u, v)
func quarticBasis(_ u: Double, _ v: Double) -> [Double] {
  let w = 1 - u - v
  return quarticIndices.map { idx in
    24 / (factorial(idx.x) * factorial(idx.y) * factorial(idx.z)) * pow(w, Double(idx.x)) * pow(u, Double(idx.y))
      * pow(v, Double(idx.z))
  }
}

/// Inverse of the 15x15 matrix of Bernstein values at the domain points (i, j, k) / 4: control points from samples
let quarticInterpolation: [[Double]] = {
  let n = 15
  var a = quarticIndices.map { quarticBasis(Double($0.y) / 4, Double($0.z) / 4) }  // a[sample][basis]
  var inv = (0..<n).map { i in (0..<n).map { j in i == j ? 1.0 : 0 } }
  for c in 0..<n {
    let p = (c..<n).max { abs(a[$0][c]) < abs(a[$1][c]) }!
    a.swapAt(c, p)
    inv.swapAt(c, p)
    let s = 1 / a[c][c]
    for j in 0..<n { a[c][j] *= s; inv[c][j] *= s }
    for r in 0..<n where r != c && a[r][c] != 0 {
      let f = a[r][c]
      for j in 0..<n { a[r][j] -= f * a[c][j]; inv[r][j] -= f * inv[c][j] }
    }
  }
  return inv  // control[i] = sum_j inv[i][j] * sample[j]
}()

extension QuarticPatch {
  public func position(_ u: Double, _ v: Double) -> SIMD3<Double> {
    zip(quarticBasis(u, v), P).reduce(SIMD3<Double>.zero) { $0 + $1.0 * $1.1 }
  }

  public func thickness(_ u: Double, _ v: Double) -> Double {
    zip(quarticBasis(u, v), H).reduce(0) { $0 + $1.0 * $1.1 }
  }

  /// The same surface over the sub-triangle with local corners a, b, c, as its own patch
  func restricted(_ a: SIMD2<Double>, _ b: SIMD2<Double>, _ c: SIMD2<Double>) -> QuarticPatch {
    var samplesP: [SIMD3<Double>] = [], samplesH: [Double] = []
    for idx in quarticIndices {
      let q = (Double(idx.x) * a + Double(idx.y) * b + Double(idx.z) * c) / 4
      samplesP.append(position(q.x, q.y))
      samplesH.append(thickness(q.x, q.y))
    }
    var r = self
    r.P = quarticInterpolation.map { row in zip(row, samplesP).reduce(SIMD3<Double>.zero) { $0 + $1.0 * $1.1 } }
    r.H = quarticInterpolation.map { row in zip(row, samplesH).reduce(0) { $0 + $1.0 * $1.1 } }
    func map(_ p: SIMD2<Double>) -> SIMD2<Double> {
      domain[0] + p.x * (domain[1] - domain[0]) + p.y * (domain[2] - domain[0])
    }
    r.domain = [map(a), map(b), map(c)]
    return r
  }

  /// Split into 4^levels sub-patches (exact; smaller pieces give the intersector better starting points)
  public func split(_ levels: Int) -> [QuarticPatch] {
    guard levels > 0 else { return [self] }
    let x = SIMD2<Double>(0, 0), y = SIMD2<Double>(1, 0), z = SIMD2<Double>(0, 1)
    let e0 = (x + y) / 2, e1 = (y + z) / 2, e2 = (z + x) / 2
    return [restricted(x, e0, e2), restricted(e0, y, e1), restricted(e2, e1, z), restricted(e0, e1, e2)]
      .flatMap { $0.split(levels - 1) }
  }
}

/// A small mesh with values, for local subdivision
nonisolated(unsafe) public var extractRings = 3
nonisolated(unsafe) public var analyticSplit = 0

struct LocalMesh {
  var mesh: TriangleSoup
  var X: [SIMD3<Double>]
  var T: [Double]
  /// Vertex is on this mesh's boundary
  var onBoundary: [Bool]
  var neighbors: [[Int32]]

  init(_ mesh: TriangleSoup, _ X: [SIMD3<Double>], _ T: [Double]) {
    self.mesh = mesh
    self.X = X
    self.T = T
    neighbors = mesh.sortedNeighbors()
    onBoundary = [Bool](repeating: false, count: X.count)
    for s in mesh.boundarySegments() {
      onBoundary[Int(s.x)] = true
      onBoundary[Int(s.y)] = true
    }
  }

  /// The triangles within `rings` vertex rings of triangle t, as a new mesh; returns it and t's index there
  func extract(around t: Int, rings: Int) -> (LocalMesh, Int) {
    let incident = mesh.incident()
    var verts = Set([mesh.tris[t].x, mesh.tris[t].y, mesh.tris[t].z])
    var tris = Set([t])
    for _ in 0..<rings {
      var next = verts
      for v in verts {
        for f in incident[Int(v)] {
          tris.insert(Int(f))
          let tri = mesh.tris[Int(f)]
          next.formUnion([tri.x, tri.y, tri.z])
        }
      }
      verts = next
    }
    let order = [t] + tris.subtracting([t]).sorted()
    var map = [Int32: Int32]()
    var newX: [SIMD3<Double>] = [], newT: [Double] = []
    var newTris: [Tri] = []
    for f in order {
      var tri = mesh.tris[f]
      for i in 0..<3 {
        let v = tri[i]
        if map[v] == nil {
          map[v] = Int32(newX.count)
          newX.append(X[Int(v)])
          newT.append(T[Int(v)])
        }
        tri[i] = map[v]!
      }
      newTris.append(tri)
    }
    return (LocalMesh(TriangleSoup(newTris), newX, newT), 0)
  }

  /// Whether triangle t's whole control net is interior and regular
  func regular(_ t: Int) -> Bool {
    let tri = mesh.tris[t]
    for i in 0..<3 {
      let v = Int(tri[i])
      if onBoundary[v] || neighbors[v].count != 6 { return false }
      for n in neighbors[v] where onBoundary[Int(n)] || neighbors[Int(n)].count != 6 { return false }
    }
    return true
  }

  /// Whether triangle t's control net reaches this mesh's boundary
  func netTouchesBoundary(_ t: Int) -> Bool {
    let tri = mesh.tris[t]
    for i in 0..<3 {
      let v = Int(tri[i])
      if onBoundary[v] { return true }
      for n in neighbors[v] where onBoundary[Int(n)] { return true }
    }
    return false
  }

  func subdivided() -> LocalMesh {
    let s = TriangleSubdivision(mesh)
    return LocalMesh(s.fine, s.apply(X), s.apply(T))
  }
}

/// Exact limit patches for a representative's own triangles, or nil for representatives on the surface's true
/// boundary (their creased border strip isn't handled yet). The rep mesh's outer ring is a subdivision boundary
/// in the original pipeline too, so pieces whose net reaches it are subdivided further like irregular ones; one
/// level suffices there. `preLevels` subdivisions first make irregular vertices isolated and pieces small; rings
/// around irregular vertices stop at `maxLevel`.
public func analyticPatches(_ rep: Representative, count: Int, preLevels: Int = 2, maxLevel: Int = 9,
                            split: Int = 0) -> [QuarticPatch]? {
  if rep.boundary { return nil }
  let base = LocalMesh(rep.mesh, rep.X, rep.thick)
  let out = (0..<count).flatMap { limitPieces(base, triangle: $0, preLevels: preLevels, maxLevel: maxLevel) }
  return split > 0 ? out.flatMap { $0.split(split) } : out
}

/// Exact limit pieces of one triangle of a local mesh (its `coarse` field is the triangle's index)
func limitPieces(_ base: LocalMesh, triangle: Int, preLevels: Int, maxLevel: Int) -> [QuarticPatch] {
  var out: [QuarticPatch] = []
  func emitFlat(_ m: LocalMesh, _ t: Int, domain: [SIMD2<Double>], level: Int) {
    let f = m.mesh.tris[t]
    let a = m.X[Int(f.x)], b = m.X[Int(f.y)], c = m.X[Int(f.z)]
    let ta = m.T[Int(f.x)], tb = m.T[Int(f.y)], tc = m.T[Int(f.z)]
    let P = quarticIndices.map { (Double($0.x) * a + Double($0.y) * b + Double($0.z) * c) / 4 }
    let H = quarticIndices.map { (Double($0.x) * ta + Double($0.y) * tb + Double($0.z) * tc) / 4 }
    out.append(QuarticPatch(P: P, H: H, coarse: triangle, domain: domain, level: level, flat: true))
  }
  func children(_ d: [SIMD2<Double>]) -> [[SIMD2<Double>]] {
    let x = d[0], y = d[1], z = d[2]
    let e0 = (x + y) / 2, e1 = (y + z) / 2, e2 = (z + x) / 2
    return [[x, e0, e2], [e0, y, e1], [e2, e1, z], [e0, e1, e2]]
  }
  func recurse(_ m: LocalMesh, _ t: Int, domain: [SIMD2<Double>], level: Int) {
    let (local, lt) = m.extract(around: t, rings: extractRings)
    if level >= preLevels && local.regular(lt) {
      var p = regularPatch(local, lt)
      p.coarse = triangle
      p.domain = domain
      p.level = level
      out.append(p)
    } else if level >= maxLevel {
      emitFlat(local, lt, domain: domain, level: level)
    } else {
      let fine = local.subdivided()
      for (c, d) in children(domain).enumerated() { recurse(fine, 4 * lt + c, domain: d, level: level + 1) }
    }
  }
  recurse(base, triangle, domain: [SIMD2(0, 0), SIMD2(1, 0), SIMD2(0, 1)], level: 0)
  return out
}

/// Locate the piece containing domain point q; returns it with its local coordinates
func locate(_ pieces: [QuarticPatch], _ q: SIMD2<Double>) -> (QuarticPatch, Double, Double)? {
  for p in pieces {
    let a = p.domain[0], e1 = p.domain[1] - a, e2 = p.domain[2] - a
    let det = e1.x * e2.y - e1.y * e2.x
    let d = q - a
    let u = (d.x * e2.y - d.y * e2.x) / det, w = (e1.x * d.y - e1.y * d.x) / det
    if u >= -1e-9 && w >= -1e-9 && u + w <= 1 + 1e-9 { return (p, u, w) }
  }
  return nil
}

nonisolated(unsafe) public var nearIrregular = 0.0

/// Check patches against exact limit positions of regular vertices of the rep mesh subdivided `levels` times.
/// Returns (max position error, max thickness error, points checked).
public func checkAnalyticPatches(_ rep: Representative, count: Int, patches: [QuarticPatch], levels: Int = 6)
  -> (Double, Double, Int)
{
  let (fine, X, T) = loopSmooth(rep.mesh, rep.X, rep.thick, levels: levels)
  let local = LocalMesh(fine, X, T)
  let n = 1 << levels
  var byCoarse = [Int: [QuarticPatch]]()
  for p in patches { byCoarse[p.coarse, default: []].append(p) }
  var maxP = 0.0, maxH = 0.0, checked = 0
  nearIrregular = 0
  for t in 0..<count {
    var grid = [SIMD2<Int>: Int32]()
    func walk(_ tri: Int, _ depth: Int, _ c: [SIMD2<Int>]) {
      if depth == levels {
        let f = fine.tris[tri]
        for i in 0..<3 { grid[c[i]] = f[i] }
        return
      }
      let x = c[0], y = c[1], z = c[2]
      let e0 = (x &+ y) / 2, e1 = (y &+ z) / 2, e2 = (z &+ x) / 2
      let kids = [[x, e0, e2], [e0, y, e1], [e2, e1, z], [e0, e1, e2]]
      for k in 0..<4 { walk(4 * tri + k, depth + 1, kids[k]) }
    }
    walk(t, 0, [SIMD2(0, 0), SIMD2(n, 0), SIMD2(0, n)])
    for (g, v) in grid {
      let vi = Int(v)
      // The regular limit mask is exact only if the whole 2-ring is regular (modified stencils reach that far)
      func ok(_ u: Int) -> Bool { !local.onBoundary[u] && local.neighbors[u].count == 6 }
      guard ok(vi), local.neighbors[vi].allSatisfy({ n in ok(Int(n)) && local.neighbors[Int(n)].allSatisfy { ok(Int($0)) } })
      else {
        // Near irregular vertices: compare with the raw level `levels` vertex (not a limit, but close)
        let q = SIMD2<Double>(Double(g.x), Double(g.y)) / Double(n)
        if !local.onBoundary[vi], let (p, u, w) = locate(byCoarse[t] ?? [], q), !p.flat {
          nearIrregular = max(nearIrregular, simd_length(p.position(u, w) - X[vi]))
        }
        continue
      }
      let nb = local.neighbors[vi]
      let limitP = 0.5 * X[vi] + nb.reduce(SIMD3<Double>.zero) { $0 + X[Int($1)] } / 12
      let limitH = 0.5 * T[vi] + nb.reduce(0) { $0 + T[Int($1)] } / 12
      let q = SIMD2<Double>(Double(g.x), Double(g.y)) / Double(n)
      // Find a patch containing q
      if let (p, u, w) = locate(byCoarse[t] ?? [], q), !p.flat {
        maxP = max(maxP, simd_length(p.position(u, w) - limitP))
        maxH = max(maxH, abs(p.thickness(u, w) - limitH))
        checked += 1
      }
    }
  }
  return (maxP, maxH, checked)
}
