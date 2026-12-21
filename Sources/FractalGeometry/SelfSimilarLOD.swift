// Self-similar acceleration: the pieces that don't depend on Metal. The surface is a graph-directed IFS: a state
// is (rep, levels below), states repeat once there are more than a few levels below, and a state's subtree is
// its own patch plus transformed copies of its children's subtrees. From that we get
//
//   * level of detail meshes for each rep (Loop levels 0...smooth),
//   * baked blocks: several levels of one state's subtree as a single mesh, with a smoothing level per level,
//   * bounds of whole subtrees (boxes in the state's frame, and spheres), from a shallow expansion plus a
//     sphere fixed point for the tail (Hart's bounding volume recurrence),
//   * cuts: the instance list for two-level hardware instancing, either fixed (top levels as patches, baked
//     blocks below) or view dependent (descend until a subtree is a few pixels, then one level of detail block),
//   * tables for traversal in a shader: states, children with relative transforms, bounds.

import Foundation
import simd

public struct BakedMesh: Sendable {
  public var positions: [Float] = []  // 3 per vertex
  public var normals: [Float] = []
  public var indices: [UInt32] = []
  public var triRep: [UInt16] = []  // Rep per triangle, for colors
  public var triangles: Int { indices.count / 3 }
  public init() {}
}

public struct BlockKey: Hashable, Sendable {
  public var rep: Int32
  public var rem: Int32  // Levels below the root of the block, capped where it stops mattering
  public var schedule: [Int8]  // Smoothing level of each level of the block
  public init(rep: Int32, rem: Int32, schedule: [Int8]) {
    self.rep = rep
    self.rem = rem
    self.schedule = schedule
  }
}

public struct CutInstance: Sendable {
  public var block: Int32
  public var transform: Mat4  // World from block
}

public struct Cut: Sendable {
  public var keys: [BlockKey] = []
  public var instances: [CutInstance] = []
  public var patchInstances = 0, blockInstances = 0, deepest = 0, shadowTightened = 0
}

public struct CutParams: Sendable {
  /// Fixed cut: levels < top are patches at full smoothing; each level `top` node is one block of `blockLevels`
  /// levels (nil: all that remain), smoothed at `blockSmooth` falling by `lodRate` triangle sizes per level
  public var top = 0
  public var blockLevels: Int? = nil
  public var blockSmooth = 5
  public var lodRate = 0.0
  /// View dependent cut: tau > 0 is the target triangle edge in pixels as seen from `eye`
  public var tau = 0.0
  /// World direction toward the sun. When set, a subtree is also refined to the pixel size at its shadow: the
  /// segment from it along the sunlight down to the ground, where sharp shadows of far geometry can land near the
  /// camera.
  public var sun: SIMD3<Double>? = nil
  public var eye = SIMD3<Double>.zero
  public var pixelAngle = 1e-3
  /// Largest level of detail class that becomes a block (-1: patches only)
  public var blockClass = 3
  /// Extra levels at smoothing 0 below a block's last level
  public var extra = 2
  public init() {}
}

public final class SelfSimilarSystem: @unchecked Sendable {
  public let params: SurfaceParams
  public let levels: Int  // 1 << 30 when unbounded
  public let unbounded: Bool
  public let rules: NestedRules
  public let ground: Mat4
  public let shrink: Double
  public let lambda: Double  // log2(1 / shrink)
  public let maxSmooth: Int
  public let lods: [[RepGeometry]]  // [rep][smooth]
  public let edge: [Double]  // Longest coarse edge of each rep's own triangles
  public let ownRadius: [Double]  // About the local origin, over all levels of detail
  public let subRadius: [Double]  // Whole subtree, about the local origin
  public let ownLo: [SIMD3<Double>], ownHi: [SIMD3<Double>]
  public var repCount: Int { lods.count }
  public var branching: Int { rules.branching }
  public var stages: Int { rules.stages }
  public var rootRem: Int { levels - 1 }

  /// `levels` nil: unbounded. The ground plane comes from the surface at the poster's depth.
  public init(_ p: SurfaceParams, levels: Int?) {
    var q = p
    q.level = levels ?? 64
    q.nested = false
    q.analytic = false
    let (r, rules) = buildRepresentativesSelfSimilar(q, flatLevels: min(p.level, q.level))
    let surface = finishSurface(q, r)
    params = q
    unbounded = levels == nil
    self.levels = levels ?? 1 << 30
    self.rules = rules
    shrink = LSystem(p.type).shrink
    lambda = -log2(shrink)
    maxSmooth = q.smooth
    let n = r.reps.count, S = q.smooth
    let out = UnsafeMutableBufferPointer<[RepGeometry]>.allocate(capacity: n)
    out.initialize(repeating: [])
    defer { out.deallocate() }
    let coarse = r.reps, count = r.count
    timed("lod meshes") {
      DispatchQueue.concurrentPerform(iterations: n) { i in
        var g: [RepGeometry] = []
        let fine = FineSurface(coarse[i], levels: S)
        for s in 0..<S {
          var x = buildRepGeometry(coarse[i], count: count, smooth: s, thickness: q.thickness != 0,
                                   layers: max(1, q.borderLayers), fine: fine)
          x.transforms = []
          g.append(x)
        }
        var top = surface.reps[i]
        top.transforms = []
        g.append(top)
        out[i] = g
      }
    }
    lods = Array(out)
    var edge = [Double](), own = [Double](), lo = [SIMD3<Double>](), hi = [SIMD3<Double>]()
    for i in 0..<n {
      var e = 0.0
      for t in coarse[i].mesh.tris[0..<count] {
        let a = coarse[i].X[Int(t.x)], b = coarse[i].X[Int(t.y)], c = coarse[i].X[Int(t.z)]
        e = max(e, simd_length(a - b), simd_length(b - c), simd_length(c - a))
      }
      edge.append(e)
      var rad = 0.0, l = SIMD3<Double>(repeating: .infinity), h = -l
      for g in lods[i] {
        for x in g.positions {
          rad = max(rad, simd_length_squared(x))
          l = simd_min(l, x)
          h = simd_max(h, x)
        }
      }
      own.append(rad.squareRoot())
      lo.append(l)
      hi.append(h)
    }
    self.edge = edge
    ownRadius = own
    ownLo = lo
    ownHi = hi
    // Sphere fixed point about the local origins: rho(r) = max(own, max over children |t| + s rho(child)), with
    // a rep's children taken over every stage it has rules for. Converges since s < 1.
    var rho = own
    for _ in 0..<200 {
      var change = 0.0
      for (key, children) in rules.rules {
        var x = rho[Int(key.rep)]
        for ch in children {
          let t = ch.transform.columns.3, s = simd_length(ch.transform.columns.0)
          x = max(x, simd_length(SIMD3(t.x, t.y, t.z)) + s * rho[Int(ch.rep)])
        }
        change = max(change, x - rho[Int(key.rep)])
        rho[Int(key.rep)] = x
      }
      if change < 1e-12 { break }
    }
    subRadius = rho

    // Ground: the lowest point along up sits at z = 0. At the poster's depth this is the poster's ground; deeper
    // surfaces reach lower, so find their lowest point by branch and bound over the state tree with the
    // subtree spheres.
    if levels == p.level {
      ground = surface.groundTransform
    } else {
      let R = rotationMatrix(q.rotation)
      let up = R.transpose * SIMD3<Double>(0, 0, 1)
      let rootRem = (levels ?? 1 << 30) - 1
      let top = out.map { $0[S].positions }
      // H(rep, u, d): the least u . x over the subtree of rep to d levels down, in rep's frame. The directions a
      // rep sees are few (frames differ by the curve's turning angles), so memoize on rounded directions.
      struct Key: Hashable { var rep: Int32; var u: SIMD3<Int64>; var d: Int32; var stage: Int32 }
      var memo = [Key: Double]()
      let maxDepth = Int((log(1e-8) / log(shrink)).rounded(.up))
      func H(_ rep: Int32, _ u: SIMD3<Double>, _ rem: Int, _ d: Int) -> Double {
        let key = Key(rep: rep, u: SIMD3(Int64((u.x * 1e7).rounded()), Int64((u.y * 1e7).rounded()), Int64((u.z * 1e7).rounded())),
                      d: Int32(d), stage: Int32(min(rem, rules.stages)))
        if let h = memo[key] { return h }
        var h = Double.infinity
        for x in top[Int(rep)] { h = min(h, simd_dot(u, x)) }
        if d > 0 && rem > 0 {
          for ch in rules.children(rep, remaining: rem) {
            let T = ch.transform
            let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2, c3 = T.columns.3
            let s = simd_length(SIMD3(c0.x, c0.y, c0.z))
            // u in the child's frame (rotation only)
            let v = SIMD3(simd_dot(SIMD3(c0.x, c0.y, c0.z), u), simd_dot(SIMD3(c1.x, c1.y, c1.z), u),
                          simd_dot(SIMD3(c2.x, c2.y, c2.z), u)) / s
            h = min(h, simd_dot(u, SIMD3(c3.x, c3.y, c3.z)) + s * H(ch.rep, v, rem - 1, d - 1))
          }
        }
        memo[key] = h
        return h
      }
      var best = Double.infinity
      timed("ground (memoized support)") {
        for r in rules.roots {
          let T = r.transform
          let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2, c3 = T.columns.3
          let s = simd_length(SIMD3(c0.x, c0.y, c0.z))
          let v = SIMD3(simd_dot(SIMD3(c0.x, c0.y, c0.z), up), simd_dot(SIMD3(c1.x, c1.y, c1.z), up),
                        simd_dot(SIMD3(c2.x, c2.y, c2.z), up)) / s
          best = min(best, simd_dot(up, SIMD3(c3.x, c3.y, c3.z)) + s * H(r.rep, v, rootRem, min(rootRem, maxDepth)))
        }
      }
      log("  support memo: \(memo.count) entries")
      log(String(format: "  min dot = %.17g", best))
      let t = -(R * (best * up))
      ground = Mat4(columns: (SIMD4(R.columns.0, 0), SIMD4(R.columns.1, 0), SIMD4(R.columns.2, 0), SIMD4(t, 1)))
    }
  }

  public func children(_ rep: Int32, rem: Int) -> [(rep: Int32, transform: Mat4)] {
    rem <= 0 ? [] : rules.children(rep, remaining: rem)
  }

  /// Visit the subtree of (rep, rem) down to relative level `depth - 1`
  public func descend(_ rep: Int32, rem: Int, depth: Int, _ T: Mat4 = matrix_identity_double4x4, level: Int = 0,
                      _ visit: (_ rep: Int32, _ T: Mat4, _ level: Int, _ rem: Int) -> Void) {
    visit(rep, T, level, rem)
    if level + 1 >= depth || rem <= 0 { return }
    for ch in rules.children(rep, remaining: rem) {
      descend(ch.rep, rem: rem - 1, depth: depth, T * ch.transform, level: level + 1, visit)
    }
  }

  public func key(rep: Int32, rem: Int, schedule: [Int8]) -> BlockKey {
    // A single patch is its rep, whatever is below
    BlockKey(rep: rep, rem: schedule.count == 1 ? 0 : Int32(min(rem, schedule.count - 1 + stages)), schedule: schedule)
  }

  public func bake(_ key: BlockKey) -> BakedMesh {
    var m = BakedMesh()
    descend(key.rep, rem: Int(key.rem), depth: key.schedule.count) { rep, T, level, _ in
      let g = lods[Int(rep)][Int(key.schedule[level])]
      let base = UInt32(m.positions.count / 3)
      let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2, c3 = T.columns.3
      let A = simd_double3x3(SIMD3(c0.x, c0.y, c0.z), SIMD3(c1.x, c1.y, c1.z), SIMD3(c2.x, c2.y, c2.z))
      let t = SIMD3(c3.x, c3.y, c3.z)
      let inv = 1 / simd_length(A.columns.0)
      for x in g.positions {
        let y = A * x + t
        m.positions.append(Float(y.x)); m.positions.append(Float(y.y)); m.positions.append(Float(y.z))
      }
      for x in g.normals {
        let y = inv * (A * x)
        m.normals.append(Float(y.x)); m.normals.append(Float(y.y)); m.normals.append(Float(y.z))
      }
      for tri in g.tris {
        m.indices.append(base + UInt32(tri.x)); m.indices.append(base + UInt32(tri.y)); m.indices.append(base + UInt32(tri.z))
      }
      m.triRep.append(contentsOf: repeatElement(UInt16(rep), count: g.tris.count))
    }
    return m
  }

  /// Level of detail schedule of a block whose root wants smoothing `c`: each level keeps the triangle size
  /// at or below the root's, until patches are smaller than a triangle, then `extra` levels at smoothing 0
  public func classSchedule(_ c: Int, extra: Int) -> [Int8] {
    var s: [Int8] = []
    var j = 0
    while true {
      let x = c - Int((Double(j) * lambda + 1e-9).rounded(.down))
      if x < 0 { break }
      s.append(Int8(min(x, maxSmooth)))
      j += 1
    }
    return s + [Int8](repeating: 0, count: extra)
  }

  public func cut(_ p: CutParams) -> Cut {
    var cut = Cut()
    var index = [BlockKey: Int32]()
    func block(_ k: BlockKey) -> Int32 {
      if let i = index[k] { return i }
      let i = Int32(cut.keys.count)
      index[k] = i
      cut.keys.append(k)
      return i
    }
    let full = [Int8(maxSmooth)]
    let classes = (0...maxSmooth).map { classSchedule($0, extra: p.extra) }
    func visit(_ rep: Int32, _ T: Mat4, _ rem: Int, _ level: Int) {
      cut.deepest = max(cut.deepest, level)
      if p.tau > 0 {
        let t = T.columns.3, s = simd_length(T.columns.0)
        let center = SIMD3(t.x, t.y, t.z), rho = s * subRadius[Int(rep)]
        var dist = simd_length(center - p.eye)
        if let sun = p.sun, sun.z > 0 {
          // Closest point to the eye on the shadow segment c - u sun, u in [0, (c.z + rho) / sun.z]
          let hi = max(0, (center.z + rho) / sun.z)
          let u = min(max(simd_dot(p.eye - center, -sun), 0), hi)
          let ds = simd_length(center - u * sun - p.eye)
          if ds < 0.9 * dist { cut.shadowTightened += 1 }
          dist = min(dist, ds)
        }
        dist = max(dist - rho, 0.1)
        let px = s * edge[Int(rep)] / (dist * p.pixelAngle * p.tau)
        let c = max(0, Int(log2(px).rounded(.up)))
        if c <= p.blockClass {
          cut.instances.append(CutInstance(block: block(key(rep: rep, rem: rem, schedule: classes[c])), transform: T))
          cut.blockInstances += 1
          return
        }
        cut.instances.append(CutInstance(block: block(BlockKey(rep: rep, rem: 0, schedule: [Int8(min(c, maxSmooth))])),
                                         transform: T))
      } else if level == p.top {
        let n = min(rem + 1, p.blockLevels ?? .max)
        let schedule = (0..<n).map { j in
          Int8(max(0, min(maxSmooth, p.blockSmooth - Int((Double(j) * lambda * p.lodRate + 1e-9).rounded(.down)))))
        }
        cut.instances.append(CutInstance(block: block(key(rep: rep, rem: rem, schedule: schedule)), transform: T))
        cut.blockInstances += 1
        if n <= rem {
          // Blocks of `blockLevels` levels, stacked
          descend(rep, rem: rem, depth: n + 1, T) { r, M, l, m in
            if l == n { visit(r, M, m, p.top) }
          }
        }
        return
      } else {
        cut.instances.append(CutInstance(block: block(BlockKey(rep: rep, rem: 0, schedule: full)), transform: T))
      }
      cut.patchInstances += 1
      for ch in children(rep, rem: rem) { visit(ch.rep, T * ch.transform, rem - 1, level + 1) }
    }
    for r in rules.roots { visit(r.rep, ground * r.transform, rootRem, 0) }
    return cut
  }

  // MARK: Tables for traversal in a shader

  public struct State: Sendable {
    public var rep: Int32
    public var rem: Int  // Capped at capRem
    public var lo = SIMD3<Double>.zero, hi = SIMD3<Double>.zero  // Subtree box in the local frame
    public var center = SIMD3<Double>.zero, radius = 0.0  // Subtree sphere
    public var children: [(rep: Int32, transform: Mat4)] = []  // `unroll` levels down
  }

  public struct Tables: Sendable {
    public var unroll: Int
    public var capRem: Int
    public var states: [State]
    public var index: [Int32]  // [rep * (capRem + 1) + min(rem, capRem)], -1 if unreachable
    public var roots: [(rep: Int32, transform: Mat4)]
  }

  /// States (rep, min(rem, capRem)) reachable from the roots in steps of `unroll` levels, with subtree bounds.
  /// `leaf` is the most levels a state may have below it for callers to treat it specially (baked leaves).
  /// Box of the subtree of (rep, rem), mapped by `M`, in the frame `M` maps into: every level of detail vertex
  /// to `depth` levels down, and subtree spheres below. Tighter than a transformed box when `M` rotates.
  public func subtreeBox(_ rep: Int32, rem: Int, _ M: Mat4, depth: Int) -> (SIMD3<Double>, SIMD3<Double>) {
    var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
    descend(rep, rem: rem, depth: depth + 1, M) { r, T, l, _ in
      let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2, c3 = T.columns.3
      let A = simd_double3x3(SIMD3(c0.x, c0.y, c0.z), SIMD3(c1.x, c1.y, c1.z), SIMD3(c2.x, c2.y, c2.z))
      let t = SIMD3(c3.x, c3.y, c3.z)
      if l == depth {
        let rad = simd_length(A.columns.0) * subRadius[Int(r)]
        lo = simd_min(lo, t - SIMD3(repeating: rad))
        hi = simd_max(hi, t + SIMD3(repeating: rad))
      } else {
        for g in lods[Int(r)] {
          for x in g.positions {
            let y = A * x + t
            lo = simd_min(lo, y)
            hi = simd_max(hi, y)
          }
        }
      }
    }
    return (lo, hi)
  }

  public func tables(unroll K: Int, leaf: Int) -> Tables {
    // Expansion depth for bounds: around 64 descendants
    let depth = max(1, Int((log(64.0) / log(Double(branching))).rounded()))
    let cap = max(leaf, depth, K) + stages + K
    var index = [Int32](repeating: -1, count: repCount * (cap + 1))
    var states: [State] = []
    var queue: [(Int32, Int)] = []
    func add(_ rep: Int32, _ rem: Int) {
      let m = min(rem, cap)
      if index[Int(rep) * (cap + 1) + m] >= 0 { return }
      index[Int(rep) * (cap + 1) + m] = Int32(states.count)
      states.append(State(rep: rep, rem: m))
      queue.append((rep, rem))
    }
    for r in rules.roots { add(r.rep, rootRem) }
    while let (rep, rem) = queue.popLast() {
      let i = Int(index[Int(rep) * (cap + 1) + min(rem, cap)])
      var ch: [(rep: Int32, transform: Mat4)] = []
      // A capped state stands for every rem >= cap, whose descendants K levels down agree
      let m = min(rem, cap)
      descend(rep, rem: m, depth: K + 1) { r, T, l, _ in if l == K { ch.append((r, T)) } }
      states[i].children = ch
      for c in ch {
        if rem >= cap {
          // Any rem >= cap: the child is capped too, or within K of the cap
          add(c.rep, cap)
          if !unbounded { for j in 1...K { add(c.rep, cap - j) } }
        } else if rem >= K {
          add(c.rep, rem - K)
        }
      }
    }
    // Bounds: every level of detail vertex of the descendants to `depth` levels, tail spheres below
    let n = states.count
    let out = UnsafeMutableBufferPointer<State>.allocate(capacity: n)
    _ = out.initialize(from: states)
    defer { out.deallocate() }
    DispatchQueue.concurrentPerform(iterations: n) { i in
      var s = out[i]
      var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
      func each(_ f: (SIMD3<Double>, Double) -> Void) {
        descend(s.rep, rem: s.rem, depth: depth + 1) { r, T, l, m in
          let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2, c3 = T.columns.3
          let A = simd_double3x3(SIMD3(c0.x, c0.y, c0.z), SIMD3(c1.x, c1.y, c1.z), SIMD3(c2.x, c2.y, c2.z))
          let t = SIMD3(c3.x, c3.y, c3.z)
          if l == depth {
            f(t, simd_length(A.columns.0) * subRadius[Int(r)])
          } else {
            for g in lods[Int(r)] { for x in g.positions { f(A * x + t, 0) } }
          }
        }
      }
      each { x, r in
        lo = simd_min(lo, x - SIMD3(repeating: r))
        hi = simd_max(hi, x + SIMD3(repeating: r))
      }
      let pad = 1e-4 * simd_length(hi - lo)
      s.lo = lo - SIMD3(repeating: pad)
      s.hi = hi + SIMD3(repeating: pad)
      s.center = 0.5 * (lo + hi)
      var rad = 0.0
      each { x, r in rad = max(rad, simd_length(x - s.center) + r) }
      s.radius = rad + pad
      out[i] = s
    }
    return Tables(unroll: K, capRem: cap, states: Array(out), index: index, roots: rules.roots)
  }
}

extension SelfSimilarSystem {
  /// Walk the tables as the shader does, to `depth` nodes down, checking that states exist, that their children
  /// match the rules, and that every node's box (in the root's frame) contains its patch
  public func check(_ t: Tables, depth: Int) -> String {
    var missing = 0, mismatched = 0, outside = 0, visited = 0
    let cap = t.capRem, K = t.unroll
    func visit(_ rep: Int32, _ rem: Int, _ T: Mat4, _ level: Int, _ boxes: [(Mat4, SIMD3<Double>, SIMD3<Double>)]) {
      let i = t.index[Int(rep) * (cap + 1) + min(rem, cap)]
      if i < 0 { missing += 1; return }
      visited += 1
      let s = t.states[Int(i)]
      var truth: [(rep: Int32, transform: Mat4)] = []
      descend(rep, rem: rem, depth: K + 1) { r, M, l, _ in if l == K { truth.append((r, M)) } }
      if truth.count != s.children.count || zip(truth, s.children).contains(where: { $0.rep != $1.rep || maxAbsDiff($0.transform, $1.transform) > 1e-9 }) {
        mismatched += 1
      }
      let all = boxes + [(T.inverse, s.lo, s.hi)]
      for (inv, lo, hi) in all {
        for x in lods[Int(rep)][maxSmooth].positions {
          let y = inv * T * SIMD4(x, 1)
          let p = SIMD3(y.x, y.y, y.z)
          if any(p .< lo) || any(p .> hi) { outside += 1; break }
        }
      }
      if level + 1 >= depth || rem < K { return }
      for ch in truth { visit(ch.rep, rem - K, T * ch.transform, level + 1, all) }
    }
    for r in t.roots { visit(r.rep, rootRem, r.transform, 0, []) }
    return "visited \(visited), missing states \(missing), mismatched children \(mismatched), patches outside an ancestor's box \(outside)"
  }
}
