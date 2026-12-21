// Smoothness of our modified Loop scheme at irregular vertices: subdivision matrix eigenstructure and the
// characteristic map, per valence. The limit surface is C1 at a valence k vertex iff the subdominant eigenvalue
// is real, double and strictly dominates the rest (after 1), and the characteristic map is regular and injective.

import Accelerate
import Foundation
import simd

public struct ValenceReport: Sendable {
  public var valence: Int
  public var eigenvalues: [Double]  // Sorted by modulus, descending (moduli; complex ones flagged below)
  public var complexPairs: Int      // Among the top 6
  public var ringSize: Int
  public var leakage: Double        // Dependence of the ring on vertices outside it (should be 0)
  public var jacobianMin: Double, jacobianMax: Double  // Characteristic map Jacobian over the first ring, normalized
  public var winding: Double        // Turns of the characteristic map's ring boundary around the origin
}

extension LocalMesh {
  /// Canonical BFS order of the vertices within `rings` of v, starting rotations at neighbor n0
  func canonical(_ v: Int, _ n0: Int, rings: Int) -> [Int] {
    var order = [v], depth = [v: 0], parent = [v: n0]
    var i = 0
    while i < order.count {
      let u = order[i]
      i += 1
      if depth[u]! == rings { continue }
      let nb = neighbors[u].map(Int.init)
      let s = nb.firstIndex(of: parent[u]!) ?? 0
      for j in 0..<nb.count {
        let w = nb[(s + j) % nb.count]
        if depth[w] == nil {
          depth[w] = depth[u]! + 1
          parent[w] = u
          order.append(w)
        }
      }
    }
    return order
  }
}

/// Analyze the irregular vertex v of a rep's mesh
func analyzeValence(_ base: LocalMesh, vertex v: Int, rings: Int = 3) -> ValenceReport {
  let k = base.neighbors[v].count
  // Local mesh around a triangle at v, big enough that `rings` rings stay exact after one subdivision
  let inc = base.mesh.incident()
  let (local, _) = base.extract(around: Int(inc[v][0]), rings: rings + 3)
  // Find v in local by position
  let lv = local.X.firstIndex(of: base.X[v])!
  let tri = local.mesh.incident()[lv][0]
  let f = local.mesh.tris[Int(tri)]
  let fine = local.subdivided()
  // Child-triangle bookkeeping: v at corner c; its next corner's edge point is the matching fine neighbor
  let c = (0..<3).first { Int(f[$0]) == lv }!
  let n0 = Int(f[(c + 1) % 3])
  let ft = [fine.mesh.tris[4 * Int(tri)], fine.mesh.tris[4 * Int(tri) + 1], fine.mesh.tris[4 * Int(tri) + 2]][c]
  let fv = Int(ft[c]), fn0 = Int(ft[(c + 1) % 3])
  let coarseRing = local.canonical(lv, n0, rings: rings)
  let fineRing = fine.canonical(fv, fn0, rings: rings)
  precondition(coarseRing.count == fineRing.count)
  let n = coarseRing.count
  // Subdivision matrix by unit vectors over all local vertices; record leakage from outside the ring
  let sub = TriangleSubdivision(local.mesh)
  var S = [Double](repeating: 0, count: n * n)  // Column major
  var leakage = 0.0
  let inRing = Set(coarseRing)
  var col = [Int: Int]()
  for (i, u) in coarseRing.enumerated() { col[u] = i }
  for u in 0..<local.X.count {
    var e = [Double](repeating: 0, count: local.X.count)
    e[u] = 1
    let r = sub.apply(e)
    for (i, w) in fineRing.enumerated() where r[w] != 0 {
      if let j = col[u] { S[j * n + i] = r[w] } else if !inRing.contains(u) { leakage = max(leakage, abs(r[w])) }
    }
  }
  // Eigen decomposition
  var A = S
  var N = __CLPK_integer(n), lda = N, ldvl = __CLPK_integer(1), ldvr = N, info = __CLPK_integer(0)
  var wr = [Double](repeating: 0, count: n), wi = [Double](repeating: 0, count: n)
  var vl = [Double](repeating: 0, count: 1), vr = [Double](repeating: 0, count: n * n)
  var lwork = __CLPK_integer(8 * n)
  var work = [Double](repeating: 0, count: Int(lwork))
  var jobvl = Int8(UInt8(ascii: "N")), jobvr = Int8(UInt8(ascii: "V"))
  dgeev_(&jobvl, &jobvr, &N, &A, &lda, &wr, &wi, &vl, &ldvl, &vr, &ldvr, &work, &lwork, &info)
  precondition(info == 0)
  let order = (0..<n).sorted { hypot(wr[$0], wi[$0]) > hypot(wr[$1], wi[$1]) }
  let complexPairs = order.prefix(6).filter { wi[$0] != 0 }.count / 2
  // Characteristic map: the two subdominant eigenvectors (columns order[1], order[2]) as planar positions.
  // If they are a complex pair, dgeev stores real and imaginary parts in consecutive columns.
  var X = local.X.map { _ in SIMD3<Double>.zero }
  let a = order[1], b = order[2]
  let (ca, cb) = wi[a] != 0 ? (min(a, b), min(a, b) + 1) : (a, b)
  for (i, u) in coarseRing.enumerated() { X[u] = SIMD3(vr[ca * n + i], vr[cb * n + i], 0) }
  // Characteristic map near v: exact pieces of the triangles around v, a few levels deep
  var plane = local
  plane.X = X
  let ringTris = local.mesh.incident()[lv].map(Int.init)
  var jmin = Double.infinity, jmax = -Double.infinity
  var angle = 0.0
  var prev: SIMD3<Double>? = nil, first: SIMD3<Double>? = nil
  // Walk the triangles around v in rotation order so the loop below is closed and ordered
  let nb = local.neighbors[lv].map(Int.init)
  for (i, a) in nb.enumerated() {
    let b = nb[(i + 1) % nb.count]
    guard let t = ringTris.first(where: { let f = local.mesh.tris[$0]; return [f.x, f.y, f.z].contains(Int32(a))
      && [f.x, f.y, f.z].contains(Int32(b)) }) else { continue }
    let pieces = limitPieces(plane, triangle: t, preLevels: 0, maxLevel: 4).filter { !$0.flat }
    for p in pieces {
      for i in 0...8 {
        for j in 0...(8 - i) {
          let u = Double(i) / 8, w = Double(j) / 8, h = 1e-6
          let du = (p.position(u + h, w) - p.position(u - h, w)) / (2 * h)
          let dw = (p.position(u, w + h) - p.position(u, w - h)) / (2 * h)
          let J = (du.x * dw.y - du.y * dw.x) * pow(4, Double(p.level))  // per unit coarse domain area
          jmin = min(jmin, J)
          jmax = max(jmax, J)
        }
      }
    }
    // Loop from the midpoint of edge (v, a) to that of (v, b) inside t, in domain coordinates
    let f = local.mesh.tris[t]
    let corners = [SIMD2<Double>(0, 0), SIMD2(1, 0), SIMD2(0, 1)]
    func dom(_ u: Int) -> SIMD2<Double> { corners[(0..<3).first { Int(f[$0]) == u }!] }
    let dv = dom(lv), da = dom(a), db = dom(b)
    for s in 0...32 {
      let q = (dv + (1 - Double(s) / 32) * (da - dv) / 2 + Double(s) / 32 * (db - dv) / 2)
      guard let (p, u, w) = locate(pieces, q) else { continue }
      let cur = p.position(u, w)
      if let pr = prev { angle += atan2(pr.x * cur.y - pr.y * cur.x, pr.x * cur.x + pr.y * cur.y) }
      if first == nil { first = cur }
      prev = cur
    }
  }
  if let pr = prev, let cur = first { angle += atan2(pr.x * cur.y - pr.y * cur.x, pr.x * cur.x + pr.y * cur.y) }
  let scale = max(abs(jmin), abs(jmax))
  return ValenceReport(valence: k, eigenvalues: order.prefix(8).map { hypot(wr[$0], wi[$0]) }, complexPairs: complexPairs,
                       ringSize: n, leakage: leakage, jacobianMin: jmin / scale, jacobianMax: jmax / scale,
                       winding: angle / (2 * .pi))
}

/// Regular patch of a local mesh triangle (exact quartic Bezier), shared with analyticPatches
func regularPatch(_ m: LocalMesh, _ t: Int) -> QuarticPatch {
  let m2 = m.subdivided().subdivided()
  var grid = [SIMD2<Int>: Int32]()
  func walk(_ tri: Int, _ depth: Int, _ corners: [SIMD2<Int>]) {
    if depth == 2 {
      let f = m2.mesh.tris[tri]
      for i in 0..<3 { grid[corners[i]] = f[i] }
      return
    }
    let x = corners[0], y = corners[1], z = corners[2]
    let e0 = (x &+ y) / 2, e1 = (y &+ z) / 2, e2 = (z &+ x) / 2
    let kids = [[x, e0, e2], [e0, y, e1], [e2, e1, z], [e0, e1, e2]]
    for c in 0..<4 { walk(4 * tri + c, depth + 1, kids[c]) }
  }
  walk(t, 0, [SIMD2(0, 0), SIMD2(4, 0), SIMD2(0, 4)])
  var sampleP: [SIMD3<Double>] = [], sampleH: [Double] = []
  for idx in quarticIndices {
    let v = Int(grid[SIMD2(idx.y, idx.z)]!)
    let nb = m2.neighbors[v]
    precondition(nb.count == 6 && !m2.onBoundary[v])
    sampleP.append(0.5 * m2.X[v] + nb.reduce(SIMD3<Double>.zero) { $0 + m2.X[Int($1)] } / 12)
    sampleH.append(0.5 * m2.T[v] + nb.reduce(0) { $0 + m2.T[Int($1)] } / 12)
  }
  let P = quarticInterpolation.map { row in zip(row, sampleP).reduce(SIMD3<Double>.zero) { $0 + $1.0 * $1.1 } }
  let H = quarticInterpolation.map { row in zip(row, sampleH).reduce(0) { $0 + $1.0 * $1.1 } }
  return QuarticPatch(P: P, H: H, coarse: 0, domain: [SIMD2(0, 0), SIMD2(1, 0), SIMD2(0, 1)], level: 0, flat: false)
}

/// One report per distinct interior irregular valence among the reps (isolated vertices only)
public func valenceReports(_ reps: [Representative]) -> [ValenceReport] {
  var seen = Set<Int>(), out: [ValenceReport] = []
  for rep in reps where !rep.boundary {
    // Subdivide twice so irregular vertices are isolated, as in analyticPatches
    let m = LocalMesh(rep.mesh, rep.X, rep.thick).subdivided().subdivided()
    for v in 0..<m.X.count where !m.onBoundary[v] && m.neighbors[v].count != 6 && !seen.contains(m.neighbors[v].count) {
      // Need 6 rings around v free of boundary, and no other irregular vertex within 3
      var dist = [v: 0], queue = [v], clean = true
      var qi = 0
      while qi < queue.count {
        let u = queue[qi]
        qi += 1
        if dist[u]! >= 6 { continue }
        for w in m.neighbors[u].map(Int.init) where dist[w] == nil {
          dist[w] = dist[u]! + 1
          if m.onBoundary[w] || (m.neighbors[w].count != 6 && dist[w]! <= 3) { clean = false }
          queue.append(w)
        }
      }
      if !clean { continue }
      seen.insert(m.neighbors[v].count)
      out.append(analyzeValence(m, vertex: v))
    }
  }
  return out.sorted { $0.valence < $1.valence }
}
