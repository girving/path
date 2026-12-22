// Developed fractal surfaces as instanced, thickened subdivision surfaces (dragon.py), and the scenes
// used for the posters (poster.txt, SConstruct, render-dragon)

import Foundation
import simd

public struct SurfaceParams: Sendable, Hashable {
  public var type: FractalType
  public var level: Int
  public var scaleLevel = -1
  public var smooth = 5
  public var cornerShift = 1.0 / 20
  public var size = 150.0
  public var thickness = 0.0
  public var thicknessAlpha = -1.0
  public var zScale = 0.5
  public var borderLayers = 1
  public var twoRing = false
  public var rearrange: (Int, Int)? = nil
  public var rotation = SIMD4<Double>(1, 0, 0, 0)  // Quaternion (s,x,y,z) giving the up frame
  /// Also build exact limit patches for analytic ray tracing
  public var analytic = false
  /// Render with nested instancing from the self-similar rules, so depth costs no memory
  public var nested = false
  /// Standard Loop subdivision, with single triangles as the instanced pieces: a triangle's subdivided surface
  /// then depends only on the vertices adjacent to its corners, so far fewer distinct pieces need meshes
  /// (Gosper: 1116 at any depth, against 1338 patches of 8 triangles). Colors stay per patch representative.
  public var triangleLeaves = false
  /// Patches carry their level as a color index (for a palette that runs from the base curve to the rim),
  /// instead of one color per representative
  public var colorByLevel = false

  public init(type: FractalType, level: Int) {
    self.type = type
    self.level = level
  }

  public static func == (a: Self, b: Self) -> Bool { a.key == b.key }
  public func hash(into h: inout Hasher) { h.combine(key) }
  public var key: String {
    "\(type.rawValue)-l\(level)-s\(scaleLevel)-sm\(smooth)-cs\(cornerShift)-sz\(size)-t\(thickness)-ta\(thicknessAlpha)"
      + "-z\(zScale)-b\(borderLayers)-r\(twoRing)-ra\(rearrange.map { "\($0.0),\($0.1)" } ?? "")-q\(rotation)" + (analytic ? "-analytic" : "") + (nested ? "-nested" : "")
      + (triangleLeaves ? "-tri" : "") + (colorByLevel ? "-lc" : "")
  }
}

/// Renderable instanced surface: representatives in their normalized frames, plus world transforms
public struct Surface: Sendable {
  public var reps: [RepGeometry]  // Final order: colors are assigned by index
  public var groundTransform: Mat4  // World = groundTransform * patch transform
  public var interiorCount: Int
  public var boundaryCount: Int
  public var patchCount: Int
  /// Nested instancing: the self-similar rules, instead of flat transforms (which then only cover the top levels)
  public var nested: NestedRules? = nil
  /// Number of patch colors, when reps carry per-instance color indices (triangle leaves)
  public var colorCount: Int? = nil
  /// Colors for those indices (rgb, and w for materials that use it), instead of random wheel colors
  public var palette: [SIMD4<Double>]? = nil

  public var instanceCount: Int { nested != nil ? patchCount : reps.reduce(0) { $0 + $1.transforms.count } }
}

func heights(_ levels: Int, shrink: Double, zScale: Double) -> [Double] {
  var h: [Double] = []
  var z = 0.0
  for level in 0...levels {
    h.append(z)
    z += zScale * pow(shrink, Double(level))
  }
  return h
}

/// fractal_helper's branching_mesh
func branchingMesh(branching: Int, levels: Int, base: Int, closed: Bool) -> TriangleSoup {
  precondition(branching >= 2 && levels >= 1)
  let c = closed ? 1 : 0
  var tris: [Tri] = []
  var n = base - (1 - c)
  var lo = 0
  for _ in 0..<levels {
    let hi = lo + n + 1 - c, lom = n + 1 - c, him = branching * n + 1 - c
    for i in 0..<n {
      let a = lo + i, ap = lo + (i + 1) % lom
      let b = hi + branching * i
      let mid = branching / 2
      tris.append(Tri(Int32(ap), Int32(a), Int32(b + mid)))
      for j in 0..<mid { tris.append(Tri(Int32(a), Int32(b + j), Int32(hi + (branching * i + j + 1) % him))) }
      for j in mid..<branching { tris.append(Tri(Int32(ap), Int32(b + j), Int32(hi + (branching * i + j + 1) % him))) }
    }
    lo = hi
    n *= branching
  }
  return TriangleSoup(tris)
}

public func log(_ s: String) {
  FileHandle.standardError.write((s + "\n").data(using: .utf8)!)
}

func timed<R>(_ name: String, _ f: () throws -> R) rethrows -> R {
  let start = Date()
  let r = try f()
  log(String(format: "  %@: %.2f s", name, Date().timeIntervalSince(start)))
  return r
}

/// Rotation matrix of a quaternion (s,x,y,z)
public func rotationMatrix(_ q: SIMD4<Double>) -> simd_double3x3 {
  let q = simd_normalize(q)
  return simd_double3x3(simd_quatd(ix: q.y, iy: q.z, iz: q.w, r: q.x))
}

/// Coarse representatives of a surface, before smoothing: interior ones first (unless rearranged)
public struct Representatives {
  public var reps: [Representative]
  public var count: Int  // Own triangles per representative
  public var interiorCount: Int, boundaryCount: Int, patchCount: Int
  /// Per patch of the branching mesh: its representative (index into reps before any rearrangement) and transform
  public var patchRep: [Int32] = []
  public var patchTransform: [Mat4] = []
  public var branching = 0, base = 0, closed = false
  /// Number of patch colors, when reps carry per-instance color indices (triangle leaves)
  public var colorCount: Int? = nil
  /// Colors for those indices (rgb, and w for materials that use it), instead of random wheel colors
  public var palette: [SIMD4<Double>]? = nil
  /// The branching mesh this came from, with positions and thicknesses
  public var mesh: TriangleSoup? = nil
  public var X: [SIMD3<Double>] = [], thick: [Double] = []
}

/// leaves: generates smoothed and thickened representatives from per connectivity tables (the GPU's
/// LeafGenerator); nil smooths each one on the CPU
public func buildSurface(_ p: SurfaceParams, leaves: LeafEvaluator? = nil) -> Surface {
  if p.triangleLeaves { return finishSurface(p, buildTriangleRepresentatives(p), leaves: leaves) }
  let (r, rules) = buildRepresentativesSelfSimilar(p, flatLevels: p.nested ? 19 : nil)
  var s = finishSurface(p, r, leaves: leaves)
  if p.nested {
    s.nested = rules
    // Patches at all levels: roots times 1 + b + ... + b^(levels-1)
    let b = Double(rules.branching)
    s.patchCount = Int(Double(rules.roots.count) * (pow(b, Double(p.level)) - 1) / (b - 1))
  }
  return s
}

public func buildRepresentatives(_ p: SurfaceParams) -> Representatives {
  buildRepresentatives(p, meshLevel: p.level)
}

/// Representatives of the surface truncated at `meshLevel` <= p.level, in the same coordinates and thickness as
/// the full surface (scale and thickness don't depend on the truncation)
func buildRepresentatives(_ p: SurfaceParams, meshLevel: Int) -> Representatives {
  log("building \(p.type.rawValue) level \(meshLevel)" + (meshLevel < p.level ? " (of \(p.level))" : ""))
  let system = LSystem(p.type)
  let closed = system.closed
  let shrink = system.shrink
  let scaleLevels = p.scaleLevel >= 0 ? p.scaleLevel : p.level
  var curves = timed("curves") { system.iterate(levels: max(meshLevel, scaleLevels)) }
  shiftCorners(&curves, shift: p.cornerShift, closed: closed)
  let open = closed ? 0 : 1
  let branching = (curves[1].count - open) / (curves[0].count - open)
  precondition(curves[1].count - open == branching * (curves[0].count - open))
  let base = curves[0].count

  // Mesh and positions
  let mesh = timed("branching mesh") { branchingMesh(branching: branching, levels: meshLevel, base: base, closed: closed) }
  let h = heights(max(meshLevel, scaleLevels), shrink: shrink, zScale: p.zScale)
  var X: [SIMD3<Double>] = []
  for (curve, z) in zip(curves[0...meshLevel], h) { for c in curve { X.append(SIMD3(c.x, c.y, z)) } }
  precondition(mesh.nodes == X.count)
  var lo = SIMD3<Double>(repeating: .infinity), hi = SIMD3<Double>(repeating: -.infinity)
  for (curve, z) in zip(curves[0...scaleLevels], h) {
    for c in curve {
      lo = simd_min(lo, SIMD3(c.x, c.y, z))
      hi = simd_max(hi, SIMD3(c.x, c.y, z))
    }
  }
  let sizes = hi - lo
  let scale = p.size / sizes.max()
  let center = 0.5 * (lo + hi)
  X = X.map { scale * ($0 - center) }

  // Thickness field: thickness * alpha^(level - scaleLevel), or alpha^(level - p.level) without a scale level
  let alpha = p.thicknessAlpha < 0 ? shrink : p.thicknessAlpha
  let factor = p.thickness / pow(alpha, Double(p.scaleLevel >= 0 ? p.scaleLevel : p.level))
  var thick: [Double] = []
  for level in 0...meshLevel {
    let count = (base + (closed ? 1 : 0) - 1) * Int(pow(Double(branching), Double(level))) + 1 - (closed ? 1 : 0)
    thick.append(contentsOf: repeatElement(factor * pow(alpha, Double(level)), count: count))
  }

  // Classify into representatives
  let count = 1 + branching
  let (interior, boundary, patchRep, patchTransform) = timed("classify") {
    classifyLoopPatches(mesh, X, thick, count: count, twoRing: p.twoRing)
  }
  log("  patches = \(mesh.tris.count / count), representatives = \(interior.count) interior + \(boundary.count) boundary")
  var ordered = interior + boundary
  var finalRep = patchRep
  if let (a, b) = p.rearrange {
    ordered = Array(interior[..<a]) + Array(boundary[..<b]) + Array(interior[a...]) + Array(boundary[b...])
    let nI = Int32(interior.count), a32 = Int32(a), b32 = Int32(b)
    finalRep = patchRep.map { r in
      r < nI ? (r < a32 ? r : b32 + r) : (r - nI < b32 ? a32 + r - nI : r)
    }
  }
  return Representatives(reps: ordered, count: count, interiorCount: interior.count, boundaryCount: boundary.count,
                         patchCount: mesh.tris.count / count, patchRep: finalRep, patchTransform: patchTransform,
                         branching: branching, base: base, closed: closed, mesh: mesh, X: X, thick: thick)
}

/// Single triangles of the branching mesh as representatives (standard Loop rules), each instance carrying the
/// color index of its patch's representative so that colors match the patch build
func buildTriangleRepresentatives(_ p: SurfaceParams) -> Representatives {
  let patches = buildRepresentatives(p)
  let mesh = patches.mesh!
  let (interior, boundary, triRep, triTransform) = timed("classify triangles") {
    classifyLoopPatches(mesh, patches.X, patches.thick, count: 1, twoRing: false, standard: true)
  }
  var reps = interior + boundary
  for i in reps.indices {
    reps[i].transforms = []
    reps[i].colors = []
  }
  // Patches come level by level, each level `branching` times the size of the one before
  var patchLevel: [Int32] = []
  if p.colorByLevel {
    var n = patches.base - (patches.closed ? 0 : 1)
    for level in 0..<p.level {
      patchLevel += repeatElement(Int32(level), count: n)
      n *= patches.branching
    }
  }
  for t in 0..<mesh.tris.count {
    let r = Int(triRep[t])
    reps[r].transforms.append(triTransform[t])
    reps[r].colors!.append(p.colorByLevel ? patchLevel[t / patches.count] : patches.patchRep[t / patches.count])
  }
  log("  triangle representatives = \(interior.count) interior + \(boundary.count) boundary")
  var r = Representatives(reps: reps, count: 1, interiorCount: interior.count, boundaryCount: boundary.count,
                          patchCount: mesh.tris.count)
  r.colorCount = p.colorByLevel ? p.level : patches.reps.count
  return r
}

func finishSurface(_ p: SurfaceParams, _ r: Representatives, leaves: LeafEvaluator? = nil) -> Surface {
  let count = r.count, ordered = r.reps, interiorCount = r.interiorCount, boundaryCount = r.boundaryCount

  // Smooth and thicken each representative: from connectivity tables when an evaluator is given (the analytic
  // patches still come from the CPU), else directly
  let reps = timed("smooth+thicken") {
    // Only triangle leaves: patch representatives' dense tables are far too large at poster depth
    if let leaves, p.triangleLeaves, !p.analytic {
      do { return try repGeometryByTopology(ordered, count: count, p: p, evaluator: leaves) } catch {
        log("  leaf generation failed, smoothing on the CPU: \(error)")
      }
    }
    let n = ordered.count
    let out = UnsafeMutableBufferPointer<RepGeometry?>.allocate(capacity: n)
    out.initialize(repeating: nil)
    defer { out.deallocate() }
    DispatchQueue.concurrentPerform(iterations: n) { r in
      var g = buildRepGeometry(ordered[r], count: count, smooth: p.smooth, thickness: p.thickness != 0,
                               layers: p.borderLayers, standard: p.triangleLeaves)
      g.colors = ordered[r].colors
      if p.analytic {
        g.patches = analyticPatches(ordered[r], count: count, split: analyticSplit)
        g.thick = p.thickness != 0
      }
      out[r] = g
    }
    return out.map { $0! }
  }

  // Ground: the lowest point along up sits at z = 0
  let R = rotationMatrix(p.rotation)
  let up = R.transpose * SIMD3<Double>(0, 0, 1)
  let minDot = timed("ground") { minInstanceDot(reps, up: up) }
  log(String(format: "  min dot = %.17g", minDot))
  let t = -(R * (minDot * up))
  let G = Mat4(columns: (SIMD4(R.columns.0, 0), SIMD4(R.columns.1, 0), SIMD4(R.columns.2, 0), SIMD4(t, 1)))
  var surface = Surface(reps: reps, groundTransform: G, interiorCount: interiorCount, boundaryCount: boundaryCount,
                        patchCount: r.patchCount)
  surface.colorCount = r.colorCount
  return surface
}

func minInstanceDot(_ reps: [RepGeometry], up: SIMD3<Double>) -> Double {
  var jobs: [(Int, Int)] = []
  for (r, rep) in reps.enumerated() {
    let n = rep.transforms.count
    var s = 0
    while s < n {
      jobs.append((r, s))
      s += 4096
    }
  }
  let results = UnsafeMutableBufferPointer<Double>.allocate(capacity: jobs.count)
  defer { results.deallocate() }
  DispatchQueue.concurrentPerform(iterations: jobs.count) { j in
    let (r, s) = jobs[j]
    let rep = reps[r]
    var best = Double.infinity
    for A in rep.transforms[s..<min(s + 4096, rep.transforms.count)] {
      let upt = simd_dot(up, SIMD3(A.columns.3.x, A.columns.3.y, A.columns.3.z))
      let b = SIMD3(simd_dot(SIMD3(A.columns.0.x, A.columns.0.y, A.columns.0.z), up),
                    simd_dot(SIMD3(A.columns.1.x, A.columns.1.y, A.columns.1.z), up),
                    simd_dot(SIMD3(A.columns.2.x, A.columns.2.y, A.columns.2.z), up))
      var m = Double.infinity
      for x in rep.positions { m = min(m, simd_dot(b, x)) }
      best = min(best, upt + m)
    }
    results[j] = best
  }
  return results.min() ?? 0
}

/// The middle of the developed surface of a closed curve standing upright (no rotation): halfway up the axis
/// through the centroid of its base polygon. Cameras aim here, so that orbiting turns the surface about its axis.
public func developedCenter(_ p: SurfaceParams) -> SIMD3<Double> {
  let system = LSystem(p.type)
  let levels = max(p.level, p.scaleLevel)
  var curves = system.iterate(levels: levels)
  shiftCorners(&curves, shift: p.cornerShift, closed: system.closed)
  let scaleLevels = p.scaleLevel >= 0 ? p.scaleLevel : p.level
  var lo = SIMD2<Double>(repeating: .infinity), hi = SIMD2<Double>(repeating: -.infinity)
  for curve in curves[0...scaleLevels] {
    for c in curve {
      lo = simd_min(lo, c)
      hi = simd_max(hi, c)
    }
  }
  let h = heights(levels, shrink: system.shrink, zScale: p.zScale)
  let scale = p.size / max(hi.x - lo.x, hi.y - lo.y, h[scaleLevels])
  let centroid = curves[0].reduce(SIMD2<Double>(0, 0), +) / Double(curves[0].count)
  return SIMD3(scale * (centroid - 0.5 * (lo + hi)), 0.5 * scale * h[p.level])
}
