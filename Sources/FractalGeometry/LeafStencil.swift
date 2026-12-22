// Random access leaf geometry. Loop subdivision is linear, so every fine vertex of a representative's smoothed
// neighborhood is a fixed weighted sum of its control points, with weights that depend only on the
// neighborhood's connectivity. Thickening then offsets each fine vertex along its normal by a multiple of its
// thickness, and every output vertex of buildRepGeometry is such an offset of one fine vertex, with the normal
// of one vertex of the thickened neighborhood. A LeafTopology holds all of that for one connectivity, so a GPU
// (or this file's CPU reference) can generate any vertex of any representative with that connectivity directly
// from its control points.

import Foundation
import simd

public struct LeafTopology: Sendable {
  /// Control points per representative (its neighborhood vertices)
  public let controls: Int
  /// Fine vertices of the smoothed neighborhood, as weights of the control points: row v is W[v * controls ..<]
  public let weights: [Float]
  public var fineCount: Int { weights.count / controls }
  /// Triangles of the smoothed neighborhood (fine vertex indices), for base normals
  public let fineTris: [Tri]
  /// Whether output vertices are offset (thickened surfaces)
  public let thick: Bool
  /// Vertices of the thickened neighborhood: fine vertex and offset multiple of its thickness along its normal
  public let thickBase: [Int32], thickOffset: [Float]
  /// Triangles of the thickened neighborhood, for the output normals
  public let thickTris: [Tri]
  /// Output vertices: fine vertex, offset multiple, and the thickened neighborhood vertex whose normal they take
  /// (without thickness: the fine vertex itself, offset 0, and its own normal)
  public let outBase: [Int32], outOffset: [Float], outNormal: [Int32]
  /// Output triangles, the same for every representative with this connectivity
  public let outTris: [Tri]

  /// Key for grouping representatives: connectivity and control point count
  public static func key(_ rep: Representative, count: Int) -> String {
    var h = Hasher()
    for t in rep.mesh.tris { h.combine(t.x); h.combine(t.y); h.combine(t.z) }
    return "\(rep.X.count)-\(rep.mesh.tris.count)-\(count)-\(h.finalize())"
  }

  /// Tables for representatives with `rep`'s connectivity, following buildRepGeometry step by step
  public init(_ rep: Representative, count: Int, smooth: Int, thickness: Bool, layers: Int, standard: Bool) {
    let nc = rep.X.count
    controls = nc
    // Weights: subdivide each control point's indicator
    var mesh = rep.mesh
    var basis: [[Double]] = (0..<nc).map { k in (0..<nc).map { $0 == k ? 1.0 : 0.0 } }  // basis[k][v]
    for _ in 0..<smooth {
      let sub = TriangleSubdivision(mesh, standard: standard)
      basis = basis.map { sub.apply($0) }
      mesh = sub.fine
    }
    let nv = mesh.nodes
    // Vertex order of buildRepGeometry: own vertices first, in sorted order, then the rest
    let ownTris = count * (1 << (2 * smooth))
    let cutTris = Array(mesh.tris[0..<ownTris])
    let interior = Array(Set(cutTris.flatMap { [$0.x, $0.y, $0.z] })).sorted()
    var vmap = [Int32](repeating: -1, count: nv)
    for (i, v) in interior.enumerated() { vmap[Int(v)] = Int32(i) }
    var next = Int32(interior.count)
    for v in 0..<nv where vmap[v] < 0 {
      vmap[v] = next
      next += 1
    }
    var W = [Float](repeating: 0, count: nv * nc)
    for v in 0..<nv {
      for k in 0..<nc { W[Int(vmap[v]) * nc + k] = Float(basis[k][v]) }
    }
    weights = W
    func remap(_ t: Tri) -> Tri { Tri(vmap[Int(t.x)], vmap[Int(t.y)], vmap[Int(t.z)]) }
    let cut = TriangleSoup(cutTris.map(remap))
    let full = TriangleSoup(mesh.tris.map(remap))
    fineTris = full.tris
    let nodes = interior.count
    thick = thickness

    if !thickness {
      thickBase = []; thickOffset = []; thickTris = []
      outBase = (0..<Int32(nodes)).map { $0 }
      outOffset = [Float](repeating: 0, count: nodes)
      outNormal = outBase
      outTris = cut.tris
      return
    }
    // Thickened neighborhood, as thickenMesh lays it out: +1/2 copies, -1/2 copies, then border layers
    func offsets(_ n: Int, _ borderNodes: [Int32]) -> ([Int32], [Float]) {
      var base: [Int32] = [], off: [Float] = []
      for i in 0..<n { base.append(Int32(i)); off.append(0.5) }
      for i in 0..<n { base.append(Int32(i)); off.append(-0.5) }
      for k in 0...layers {
        let s = Double(k) / Double(layers)
        for b in borderNodes { base.append(b); off.append(Float(0.5 - s)) }
      }
      return (base, off)
    }
    let fullBorderSegs = full.boundarySegments()
    let zerosV = [SIMD3<Double>](repeating: .zero, count: nv), zerosT = [Double](repeating: 0, count: nv)
    let (fullMesh, _, fullBorder) = thickenMesh(full, zerosV, zerosT, zerosV, border: fullBorderSegs, layers: layers)
    (thickBase, thickOffset) = offsets(nv, Array(Set(fullBorderSegs.flatMap { [$0.x, $0.y] })).sorted())
    thickTris = fullMesh.tris
    // Own part, thickened with only the true boundary edges
    let border = fullMesh.boundarySegments().filter { $0.x < Int32(nodes) && $0.y < Int32(nodes) }
    let zn = [SIMD3<Double>](repeating: .zero, count: nodes)
    let (cutMesh, _, cutBorder) = thickenMesh(cut, zn, [Double](repeating: 0, count: nodes), zn, border: border,
                                              layers: layers)
    let (cutBase, cutOffset) = offsets(nodes, Array(Set(border.flatMap { [$0.x, $0.y] })).sorted())
    var normalSrc = [Int32](repeating: -1, count: cutBase.count)
    for i in 0..<nodes {
      normalSrc[i] = Int32(i)
      normalSrc[nodes + i] = Int32(nv + i)
    }
    let b = cutBorder.count / (layers + 1), fb = fullBorder.count / (layers + 1)
    for k in 0...layers {
      for i in 0..<b { normalSrc[Int(cutBorder[b * k + i])] = fullBorder[fb * k + i] }
    }
    // compact(): vertices in order of first use
    var map = [Int32](repeating: -1, count: cutBase.count)
    var ob: [Int32] = [], oo: [Float] = [], on: [Int32] = []
    var tris = cutMesh.tris
    for t in tris.indices {
      for i in 0..<3 {
        let v = Int(tris[t][i])
        if map[v] < 0 {
          map[v] = Int32(ob.count)
          ob.append(cutBase[v]); oo.append(cutOffset[v]); on.append(normalSrc[v])
        }
        tris[t][i] = map[v]
      }
    }
    outBase = ob; outOffset = oo; outNormal = on; outTris = tris
  }

  /// CPU reference: a representative's geometry from its control points (rep.X, rep.thick)
  public func evaluate(_ rep: Representative) -> RepGeometry {
    let nv = fineCount
    var X = [SIMD3<Double>](repeating: .zero, count: nv), T = [Double](repeating: 0, count: nv)
    for v in 0..<nv {
      for k in 0..<controls {
        let w = Double(weights[v * controls + k])
        if w != 0 {
          X[v] += w * rep.X[k]
          T[v] += w * rep.thick[k]
        }
      }
    }
    let N = TriangleSoup(fineTris).vertexNormals(X)
    var normals: [SIMD3<Double>]
    if thick {
      let Y = thickBase.indices.map { j in
        let b = Int(thickBase[j])
        return X[b] + Double(thickOffset[j]) * T[b] * N[b]
      }
      let NY = TriangleSoup(thickTris).vertexNormals(Y)
      normals = outNormal.map { NY[Int($0)] }
    } else {
      normals = outNormal.map { N[Int($0)] }
    }
    let P = outBase.indices.map { i in
      let b = Int(outBase[i])
      return X[b] + Double(outOffset[i]) * T[b] * N[b]
    }
    return RepGeometry(positions: P, normals: normals, tris: outTris, transforms: rep.transforms,
                       boundary: rep.boundary)
  }
}

/// Generates representatives' geometry from their connectivity's tables (on the GPU, in FractalRender)
public protocol LeafEvaluator: Sendable {
  /// Geometry of each group's representatives, in order
  func evaluate(_ groups: [(topology: LeafTopology, reps: [Representative])]) throws -> [[RepGeometry]]
}

/// Smooth and thicken representatives through their connectivities' tables: tables are built once per
/// connectivity (in parallel), then the evaluator generates every representative's vertices
func repGeometryByTopology(_ reps: [Representative], count: Int, p: SurfaceParams, evaluator: LeafEvaluator) throws
  -> [RepGeometry]
{
  var groups: [String: [Int]] = [:], order: [String] = []
  for (i, r) in reps.enumerated() {
    let k = LeafTopology.key(r, count: count)
    if groups[k] == nil { order.append(k) }
    groups[k, default: []].append(i)
  }
  let tables = timed("leaf tables") {
    let out = UnsafeMutableBufferPointer<LeafTopology?>.allocate(capacity: order.count)
    out.initialize(repeating: nil)
    defer { out.deallocate() }
    DispatchQueue.concurrentPerform(iterations: order.count) { g in
      out[g] = LeafTopology(reps[groups[order[g]]![0]], count: count, smooth: p.smooth, thickness: p.thickness != 0,
                            layers: p.borderLayers, standard: p.triangleLeaves)
    }
    return out.map { $0! }
  }
  log("  \(reps.count) representatives in \(order.count) connectivities")
  let results = try timed("leaf geometry") {
    try evaluator.evaluate(order.indices.map { g in (tables[g], groups[order[g]]!.map { reps[$0] }) })
  }
  var geometry = [RepGeometry?](repeating: nil, count: reps.count)
  for (g, k) in order.enumerated() {
    for (j, i) in groups[k]!.enumerated() { geometry[i] = results[g][j] }
  }
  return geometry.map { $0! }
}
