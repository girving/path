// Triangle soup topology, matching geode's TriangleSoup conventions where the ordering matters

import simd

public typealias Tri = SIMD3<Int32>

@inline(__always) func edgeKey(_ a: Int32, _ b: Int32) -> UInt64 {
  UInt64(UInt32(bitPattern: a)) << 32 | UInt64(UInt32(bitPattern: b))
}

public struct TriangleSoup {
  public var tris: [Tri]
  public let nodes: Int

  public init(_ tris: [Tri]) {
    self.tris = tris
    var n: Int32 = -1
    for t in tris { n = max(n, t.max()) }
    nodes = Int(n) + 1
  }

  /// Undirected edges in geode's segment_soup order: per triangle (x,y),(y,z),(z,x), sorted, first occurrence
  public func segments() -> [SIMD2<Int32>] { segmentIndex().edges }

  /// Segments plus a per-vertex lookup from (lo,hi) to segment index
  func segmentIndex() -> (edges: [SIMD2<Int32>], index: VertexMap) {
    var map = VertexMap(nodes: nodes, capacity: 3 * tris.count)
    var edges: [SIMD2<Int32>] = []
    edges.reserveCapacity(tris.count * 3 / 2 + 8)
    for t in tris {
      for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
        let lo = min(a, b), hi = max(a, b)
        if map.get(lo, hi) == nil {
          map.set(lo, hi, Int32(edges.count))
          edges.append(SIMD2(lo, hi))
        }
      }
    }
    return (edges, map)
  }

  /// Incident triangles per vertex, in increasing triangle order
  public func incident() -> [[Int32]] {
    var inc = [[Int32]](repeating: [], count: nodes)
    for (t, tri) in tris.enumerated() {
      for i in 0..<3 { inc[Int(tri[i])].append(Int32(t)) }
    }
    return inc
  }

  /// Directed edge -> triangle containing it
  func directedEdges() -> VertexMap {
    var d = VertexMap(nodes: nodes, capacity: 3 * tris.count)
    for (t, tri) in tris.enumerated() {
      d.set(tri.x, tri.y, Int32(t))
      d.set(tri.y, tri.z, Int32(t))
      d.set(tri.z, tri.x, Int32(t))
    }
    return d
  }

  /// adjacent[t][i] is the triangle across the edge (tri[i],tri[i+1]), or -1
  public func adjacent() -> [SIMD3<Int32>] {
    let d = directedEdges()
    return tris.map { t in
      SIMD3(d.get(t.y, t.x) ?? -1, d.get(t.z, t.y) ?? -1, d.get(t.x, t.z) ?? -1)
    }
  }

  /// Neighbors of each vertex in counterclockwise order, starting at a boundary neighbor if there is one.
  /// Matches geode's sorted_neighbors up to rotation for interior vertices, exactly for boundary vertices.
  public func sortedNeighbors() -> [[Int32]] {
    // Per vertex fans in CSR form: (j,k) for each triangle (i,j,k)
    var counts = [Int32](repeating: 0, count: nodes + 1)
    for t in tris {
      counts[Int(t.x) + 1] += 1
      counts[Int(t.y) + 1] += 1
      counts[Int(t.z) + 1] += 1
    }
    for i in 0..<nodes { counts[i + 1] += counts[i] }
    var fill = counts
    var fj = [Int32](repeating: 0, count: 3 * tris.count), fk = fj
    for t in tris {
      for (i, j, k) in [(t.x, t.y, t.z), (t.y, t.z, t.x), (t.z, t.x, t.y)] {
        let p = Int(fill[Int(i)])
        fj[p] = j
        fk[p] = k
        fill[Int(i)] += 1
      }
    }
    var result = [[Int32]](repeating: [], count: nodes)
    for i in 0..<nodes {
      let lo = Int(counts[i]), hi = Int(counts[i + 1])
      if lo == hi { continue }
      // Fans are small: linear scans beat hashing
      func next(_ j: Int32) -> Int32? {
        for p in lo..<hi where fj[p] == j { return fk[p] }
        return nil
      }
      func hasPrev(_ j: Int32) -> Bool {
        for p in lo..<hi where fk[p] == j { return true }
        return false
      }
      // Start at a neighbor with no predecessor if one exists
      var start = fj[lo]
      var boundary = false
      for p in lo..<hi where !hasPrev(fj[p]) {
        start = fj[p]
        boundary = true
        break
      }
      let count = (hi - lo) + (boundary ? 1 : 0)
      var ring = [Int32]()
      ring.reserveCapacity(count)
      ring.append(start)
      var j = start
      while ring.count < count {
        guard let k = next(j) else { fatalError("sorted_neighbors failed: node \(i)") }
        ring.append(k)
        j = k
      }
      result[i] = ring
    }
    return result
  }

  /// Boundary segments, directed as they appear in a triangle, in segment order (geode's boundary_mesh)
  public func boundarySegments() -> [SIMD2<Int32>] {
    let d = directedEdges()
    var out: [SIMD2<Int32>] = []
    for s in segments() {
      let ij = d.get(s.x, s.y) != nil, ji = d.get(s.y, s.x) != nil
      if ij && !ji { out.append(s) } else if ji && !ij { out.append(SIMD2(s.y, s.x)) }
    }
    return out
  }

  /// Area weighted vertex normals (geode's vertex_normals)
  public func vertexNormals(_ X: [SIMD3<Double>]) -> [SIMD3<Double>] {
    var n = [SIMD3<Double>](repeating: .zero, count: X.count)
    for t in tris {
      let i = Int(t.x), j = Int(t.y), k = Int(t.z)
      let c = simd_cross(X[j] - X[i], X[k] - X[i])
      n[i] += c; n[j] += c; n[k] += c
    }
    for i in n.indices {
      let l = simd_length(n[i])
      if l > 0 { n[i] /= l }
    }
    return n
  }
}

/// Map from (a,b) vertex pairs to values, stored as small per-vertex lists (vertex degrees are small).
/// Lists are chained through arrays to avoid per-vertex allocations.
struct VertexMap {
  var head: [Int32]
  var next: [Int32] = []
  var key: [Int32] = []
  var value: [Int32] = []

  init(nodes: Int, capacity: Int) {
    head = [Int32](repeating: -1, count: max(0, nodes))
    next.reserveCapacity(capacity)
    key.reserveCapacity(capacity)
    value.reserveCapacity(capacity)
  }

  func get(_ a: Int32, _ b: Int32) -> Int32? {
    var e = head[Int(a)]
    while e >= 0 {
      if key[Int(e)] == b { return value[Int(e)] }
      e = next[Int(e)]
    }
    return nil
  }

  mutating func set(_ a: Int32, _ b: Int32, _ v: Int32) {
    var e = head[Int(a)]
    while e >= 0 {
      if key[Int(e)] == b {
        value[Int(e)] = v
        return
      }
      e = next[Int(e)]
    }
    next.append(head[Int(a)])
    key.append(b)
    value.append(v)
    head[Int(a)] = Int32(key.count - 1)
  }
}
