// Classify patches of a branching mesh into representatives up to similarity transforms, then smooth and
// thicken each representative. Ported from fractal_helper's classify_loop_patches and make_manifold, and
// dragon.py's smoothed_instances, thicken_mesh and thicken_instances.

import Foundation
import simd

/// Column-major 4x4 similarity transform in double precision
public typealias Mat4 = simd_double4x4

/// A patch representative before smoothing: its neighborhood mesh in normalized coordinates
public struct Representative {
  public var boundary: Bool
  public var mesh: TriangleSoup  // Own triangles first (count of them), then neighbors
  public var X: [SIMD3<Double>]
  public var thick: [Double]
  public var transforms: [Mat4]
  /// Per instance color index, when colors come from elsewhere (triangle leaves); nil: the rep's own color
  public var colors: [Int32]? = nil
}

/// Final renderable geometry for one representative, in its normalized coordinates
public struct RepGeometry: Sendable {
  public var positions: [SIMD3<Double>]
  public var normals: [SIMD3<Double>]
  public var tris: [Tri]
  public var transforms: [Mat4]
  public var boundary: Bool
  /// Per instance color index (parallel to transforms), or nil for the rep's own color
  public var colors: [Int32]? = nil
  /// Exact limit surface pieces, when built for analytic ray tracing (nil: render the triangles)
  public var patches: [QuarticPatch]? = nil
  /// Whether patches are thickened into two layers
  public var thick = false
  /// The unit sphere, intersected exactly (positions, normals and tris then only describe it for previews)
  public var sphere = false

  public init(positions: [SIMD3<Double>], normals: [SIMD3<Double>], tris: [Tri], transforms: [Mat4], boundary: Bool,
              colors: [Int32]? = nil) {
    self.positions = positions; self.normals = normals; self.tris = tris; self.transforms = transforms
    self.boundary = boundary; self.colors = colors
  }
}

/// Add the neighbors of a vertex not yet seen, starting from the earliest seen neighbor
private func addRotatedNeighbors(_ neighbors: [Int32], _ map: inout [Int32: Int32], _ verts: inout [Int32]) {
  var start = -1
  var score = Int32.max
  for (a, v) in neighbors.enumerated() {
    if let s = map[v], score > s {
      start = a
      score = s
    }
  }
  precondition(start >= 0)
  let n = neighbors.count
  for j in 0..<n {
    let a = neighbors[(start + j) % n]
    if map[a] == nil {
      map[a] = Int32(map.count)
      verts.append(a)
    }
  }
}

/// One vertex per (triangle,corner), merged across shared edges
func makeManifold(_ tris: [Tri], _ X: [SIMD3<Double>], _ thick: [Double])
  -> (TriangleSoup, [SIMD3<Double>], [Double])
{
  let mesh = TriangleSoup(tris)
  let adjacent = mesh.adjacent()
  var parent = Array(0..<Int32(3 * tris.count))
  func find(_ x: Int32) -> Int32 {
    var x = x
    while parent[Int(x)] != x {
      parent[Int(x)] = parent[Int(parent[Int(x)])]
      x = parent[Int(x)]
    }
    return x
  }
  func merge(_ a: Int32, _ b: Int32) {
    let ra = find(a), rb = find(b)
    if ra != rb { parent[Int(max(ra, rb))] = min(ra, rb) }
  }
  for t0 in 0..<tris.count {
    let n0 = tris[t0]
    for i in 0..<3 {
      let t1 = Int(adjacent[t0][i])
      if t1 >= 0 {
        let n1 = tris[t1]
        let j = [n1.x, n1.y, n1.z].firstIndex(of: n0[(i + 1) % 3])!
        merge(Int32(3 * t0 + i), Int32(3 * t1 + (j + 1) % 3))
        merge(Int32(3 * t0 + (i + 1) % 3), Int32(3 * t1 + j))
      }
    }
  }
  var index = [Int32](repeating: -1, count: 3 * tris.count)
  var X2: [SIMD3<Double>] = [], thick2: [Double] = []
  var tris2 = [Tri](repeating: .zero, count: tris.count)
  for t in 0..<tris.count {
    for i in 0..<3 {
      let r = Int(find(Int32(3 * t + i)))
      if index[r] < 0 {
        index[r] = Int32(X2.count)
        X2.append(X[Int(tris[t][i])])
        thick2.append(thick[Int(tris[t][i])])
      }
      tris2[t][i] = index[r]
    }
  }
  return (TriangleSoup(tris2), X2, thick2)
}

/// Group patches of `count` consecutive triangles into representatives, matching signatures to 1e-4
public func classifyLoopPatches(_ mesh: TriangleSoup, _ X: [SIMD3<Double>], _ thickness: [Double], count: Int,
                                twoRing: Bool, standard: Bool = false)
  -> (interior: [Representative], boundary: [Representative], patchRep: [Int32], patchTransform: [Mat4])
{
  let tolerance = 1e-4
  precondition(count >= 1 && mesh.nodes == X.count && X.count == thickness.count)
  let patches = mesh.tris.count / count
  precondition(mesh.tris.count == count * patches)
  let neighbors = mesh.sortedNeighbors()
  let adjacent = mesh.adjacent()
  let incident = mesh.incident()

  struct Rep {
    var boundary: Bool
    var X: [SIMD3<Double>]
    var thick: [Double]
    var tris: [Tri]
    var transforms: [Mat4]
  }
  var reps: [Rep] = []
  // Bucket reps by signature length and a coarse hash of the first few points, then compare exactly
  var buckets = [Int: [Int]]()
  var patchRep = [Int32](repeating: -1, count: patches)
  var patchTransform = [Mat4](repeating: Mat4(diagonal: SIMD4(repeating: 1)), count: patches)

  // Each patch's neighborhood in its own frame, computed in parallel blocks, then matched in order
  struct Local {
    var boundary = false
    var transform = Mat4(diagonal: SIMD4(repeating: 1))
    var verts: [Int32] = []
    var sig: [SIMD3<Double>] = []
    var sigThick: [Double] = []
  }
  func local(_ p: Int) -> Local {
    var L = Local()
    for i in 0..<count where adjacent[count * p + i].min() < 0 {
      L.boundary = true
      break
    }
    let tri = mesh.tris[count * p]
    let x0 = X[Int(tri.y)]
    var dx = X[Int(tri.x)] - x0
    let scale = simd_length(dx)
    dx /= scale
    let inv = 1 / scale
    var dy = X[Int(tri.z)] - x0
    dy -= simd_dot(dy, dx) * dx
    dy = simd_normalize(dy)
    let dz = simd_cross(dx, dy)
    L.transform = Mat4(columns: (SIMD4(scale * dx, 0), SIMD4(scale * dy, 0), SIMD4(scale * dz, 0), SIMD4(x0, 1)))
    // Collect our vertices
    var map = [Int32: Int32]()
    var verts: [Int32] = []
    for t in (count * p)..<(count * p + count) {
      for v in [mesh.tris[t].x, mesh.tris[t].y, mesh.tris[t].z] where map[v] == nil {
        map[v] = Int32(verts.count)
        verts.append(v)
      }
    }
    let ours = verts.count
    // One ring
    for i in 0..<ours { addRotatedNeighbors(neighbors[Int(verts[i])], &map, &verts) }
    // Two ring vertices adjacent to extraordinary vertices (modified Loop has a larger stencil)
    let ring = verts.count
    for i in ours..<ring where !standard && (twoRing || neighbors[Int(verts[i])].count != 6) {
      addRotatedNeighbors(neighbors[Int(verts[i])], &map, &verts)
    }
    // Signature
    L.sig.reserveCapacity(verts.count)
    L.sigThick.reserveCapacity(verts.count)
    for v in verts {
      let d = X[Int(v)] - x0
      L.sig.append(inv * SIMD3(simd_dot(d, dx), simd_dot(d, dy), simd_dot(d, dz)))
      L.sigThick.append(inv * thickness[Int(v)])
    }
    L.verts = verts
    return L
  }

  let block = 1 << 16
  let locals = UnsafeMutableBufferPointer<Local>.allocate(capacity: min(block, max(patches, 1)))
  locals.initialize(repeating: Local())
  defer { locals.deallocate() }
  for start in stride(from: 0, to: patches, by: block) {
    let n = min(block, patches - start)
    let chunk = 1024
    DispatchQueue.concurrentPerform(iterations: (n + chunk - 1) / chunk) { c in
      for i in (c * chunk)..<min(n, (c + 1) * chunk) { locals[i] = local(start + i) }
    }
    for i in 0..<n {
      let p = start + i
      let L = locals[i]
      let sig = L.sig
      // Match against existing reps in creation order (only same-length signatures can match)
      var found = -1
      for r in buckets[sig.count, default: []] {
        let rx = reps[r].X
        var ok = true
        for i in 0..<sig.count where simd_length_squared(rx[i] - sig[i]) > tolerance * tolerance {
          ok = false
          break
        }
        if ok {
          found = r
          break
        }
      }
      patchTransform[p] = L.transform
      if found >= 0 {
        reps[found].transforms.append(L.transform)
        patchRep[p] = Int32(found)
        continue
      }
      patchRep[p] = Int32(reps.count)
      // New representative: own triangles first, then triangles incident to collected vertices
      var map = [Int32: Int32]()
      for (k, v) in L.verts.enumerated() { map[v] = Int32(k) }
      var tris: [Int32] = []
      var triSet = Set<Int32>()
      for i in 0..<count {
        let t = Int32(count * p + i)
        tris.append(t)
        triSet.insert(t)
      }
      for v in L.verts {
        for t in incident[Int(v)] where triSet.insert(t).inserted { tris.append(t) }
      }
      var localTris: [Tri] = []
      for t in tris {
        let m = mesh.tris[Int(t)]
        if let a = map[m.x], let b = map[m.y], let c = map[m.z] { localTris.append(Tri(a, b, c)) }
      }
      buckets[sig.count, default: []].append(reps.count)
      reps.append(Rep(boundary: L.boundary, X: sig, thick: L.sigThick, tris: localTris, transforms: [L.transform]))
    }
  }

  var interior: [Representative] = [], boundary: [Representative] = []
  var index = [Int32](repeating: 0, count: reps.count)  // Original rep -> position in interior + boundary
  let nInterior = reps.filter { !$0.boundary }.count
  for (i, r) in reps.enumerated() {
    let (m, x, t) = makeManifold(r.tris, r.X, r.thick)
    let rep = Representative(boundary: r.boundary, mesh: m, X: x, thick: t, transforms: r.transforms)
    if r.boundary {
      index[i] = Int32(nInterior + boundary.count)
      boundary.append(rep)
    } else {
      index[i] = Int32(interior.count)
      interior.append(rep)
    }
  }
  return (interior, boundary, patchRep.map { index[Int($0)] }, patchTransform)
}

/// Thicken a surface along its normals, with a creased border strip of `layers` layers (dragon.py's thicken_mesh)
func thickenMesh(_ mesh: TriangleSoup, _ X: [SIMD3<Double>], _ thick: [Double], _ normals: [SIMD3<Double>],
                 border: [SIMD2<Int32>], layers: Int) -> (TriangleSoup, [SIMD3<Double>], [Int32])
{
  let n = X.count
  var Y = [SIMD3<Double>]()
  Y.reserveCapacity(2 * n)
  for i in 0..<n { Y.append(X[i] + 0.5 * thick[i] * normals[i]) }
  for i in 0..<n { Y.append(X[i] - 0.5 * thick[i] * normals[i]) }
  let borderNodes = Array(Set(border.flatMap { [$0.x, $0.y] })).sorted()
  let m = borderNodes.count
  var inv = [Int32: Int32]()
  for (i, b) in borderNodes.enumerated() { inv[b] = Int32(i) }
  for k in 0...layers {
    let s = Double(k) / Double(layers)
    for b in borderNodes { Y.append((1 - s) * Y[Int(b)] + s * Y[Int(b) + n]) }
  }
  let base = border.map { SIMD2(inv[$0.x]! + Int32(2 * n), inv[$0.y]! + Int32(2 * n)) }
  var tris = mesh.tris
  for t in mesh.tris { tris.append(Tri(t.z, t.y, t.x) &+ Int32(n)) }
  for k in 0..<layers {
    let bk = Int32(k * m), bk1 = Int32((k + 1) * m)
    for e in base { tris.append(Tri(e.y + bk, e.x + bk, e.y + bk1)) }
    for e in base { tris.append(Tri(e.x + bk1, e.y + bk1, e.x + bk)) }
  }
  let nodes = (0..<Int32((layers + 1) * m)).map { $0 + Int32(2 * n) }
  return (TriangleSoup(tris), Y, nodes)
}

/// Smooth one representative with its neighborhood, cut to its own triangles, and thicken
/// Level-S smoothing of a rep's neighborhood: coarser levels of detail take their vertices from it, so they lie
/// on the surface the posters render instead of on a shrunken approximation of it
public struct FineSurface: Sendable {
  public var X: [SIMD3<Double>], thick: [Double], normals: [SIMD3<Double>]
  public init(_ rep: Representative, levels: Int) {
    let (m, X, t) = loopSmooth(rep.mesh, rep.X, rep.thick, levels: levels)
    self.X = X
    thick = t
    normals = m.vertexNormals(X)
  }
}

public func buildRepGeometry(_ rep: Representative, count: Int, smooth: Int, thickness: Bool, layers: Int,
                             fine: FineSurface? = nil, standard: Bool = false) -> RepGeometry
{
  var (sm, sX, st) = loopSmooth(rep.mesh, rep.X, rep.thick, levels: smooth, standard: standard)
  var norm = sm.vertexNormals(sX)
  if let f = fine {
    // Subdivision keeps old vertices first, so vertex v here is vertex v of the finer smoothing
    for v in sX.indices {
      sX[v] = f.X[v]
      st[v] = f.thick[v]
      norm[v] = f.normals[v]
    }
  }
  let ownTris = count * (1 << (2 * smooth))
  let cutTris = Array(sm.tris[0..<ownTris])
  // Interior (own) vertices first, in sorted order, then the rest
  let interior = Array(Set(cutTris.flatMap { [$0.x, $0.y, $0.z] })).sorted()
  let nv = sX.count
  var vmap = [Int32](repeating: -1, count: nv)
  for (i, v) in interior.enumerated() { vmap[Int(v)] = Int32(i) }
  var next = Int32(interior.count)
  for v in 0..<nv where vmap[v] < 0 {
    vmap[v] = next
    next += 1
  }
  var X = [SIMD3<Double>](repeating: .zero, count: nv), T = [Double](repeating: 0, count: nv)
  var N = [SIMD3<Double>](repeating: .zero, count: nv)
  for v in 0..<nv {
    X[Int(vmap[v])] = sX[v]
    T[Int(vmap[v])] = st[v]
    N[Int(vmap[v])] = norm[v]
  }
  func remap(_ t: Tri) -> Tri { Tri(vmap[Int(t.x)], vmap[Int(t.y)], vmap[Int(t.z)]) }
  let cut = TriangleSoup(cutTris.map(remap))
  let full = TriangleSoup(sm.tris.map(remap))
  let nodes = interior.count

  if !thickness {
    return RepGeometry(positions: Array(X[0..<nodes]), normals: Array(N[0..<nodes]), tris: cut.tris,
                       transforms: rep.transforms, boundary: rep.boundary)
  }
  // Thicken representative with neighbors, to get normals that see across the patch boundary
  let (fullMesh, fullX, fullBorder) = thickenMesh(full, X, T, N, border: full.boundarySegments(), layers: layers)
  let fullNormals = fullMesh.vertexNormals(fullX)
  // Thicken representative without neighbors, keeping only true boundary edges
  let border = fullMesh.boundarySegments().filter { $0.x < Int32(nodes) && $0.y < Int32(nodes) }
  let (mesh, Y, cutBorder) = thickenMesh(cut, Array(X[0..<nodes]), Array(T[0..<nodes]), Array(N[0..<nodes]),
                                         border: border, layers: layers)
  var normals = [SIMD3<Double>](repeating: .zero, count: Y.count)
  for i in 0..<nodes {
    normals[i] = fullNormals[i]
    normals[nodes + i] = fullNormals[nv + i]
  }
  let b = cutBorder.count / (layers + 1), fb = fullBorder.count / (layers + 1)
  for k in 0...layers {
    for i in 0..<b { normals[Int(cutBorder[b * k + i])] = fullNormals[Int(fullBorder[fb * k + i])] }
  }
  // Drop vertices no triangle uses (thickenMesh keeps the unused originals of border copies)
  return compact(RepGeometry(positions: Y, normals: normals, tris: mesh.tris, transforms: rep.transforms,
                             boundary: rep.boundary))
}

func compact(_ g: RepGeometry) -> RepGeometry {
  var map = [Int32](repeating: -1, count: g.positions.count)
  var P: [SIMD3<Double>] = [], N: [SIMD3<Double>] = []
  var tris = g.tris
  for t in tris.indices {
    for i in 0..<3 {
      let v = Int(tris[t][i])
      if map[v] < 0 {
        map[v] = Int32(P.count)
        P.append(g.positions[v])
        N.append(g.normals[v])
      }
      tris[t][i] = map[v]
    }
  }
  return RepGeometry(positions: P, normals: N, tris: tris, transforms: g.transforms, boundary: g.boundary)
}
