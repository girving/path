import Testing
import simd
@testable import FractalGeometry
import FractalRender

/// Leaf tables reproduce buildRepGeometry: same triangles, and positions and normals within float rounding
@Test(arguments: [true, false])
func leafTopologyMatchesBuild(triangles: Bool) {
  var p = Posters.named("gosper-front")!.surface
  p.level = 4
  p.rearrange = nil
  p.smooth = 3
  p.triangleLeaves = triangles
  let r = triangles ? buildTriangleRepresentatives(p) : buildRepresentatives(p)
  var tables = [String: LeafTopology]()
  var worstP = 0.0, worstN = 0.0
  for rep in r.reps {
    let key = LeafTopology.key(rep, count: r.count)
    let t = tables[key] ?? LeafTopology(rep, count: r.count, smooth: p.smooth, thickness: p.thickness != 0,
                                         layers: p.borderLayers, standard: triangles)
    tables[key] = t
    let a = buildRepGeometry(rep, count: r.count, smooth: p.smooth, thickness: p.thickness != 0,
                             layers: p.borderLayers, standard: triangles)
    let b = t.evaluate(rep)
    #expect(a.tris == b.tris)
    guard a.positions.count == b.positions.count else {
      Issue.record("vertex counts \(a.positions.count) vs \(b.positions.count)")
      continue
    }
    for i in a.positions.indices {
      worstP = max(worstP, simd_distance(a.positions[i], b.positions[i]))
      worstN = max(worstN, simd_distance(a.normals[i], b.normals[i]))
    }
  }
  print("leaf tables: \(r.reps.count) reps, \(tables.count) connectivities, worst position \(worstP), normal \(worstN)")
  #expect(worstP < 1e-5 && worstN < 1e-4)
}

/// The GPU leaf generator reproduces buildRepGeometry
@Test(arguments: [true, false])
func gpuLeavesMatchBuild(triangles: Bool) throws {
  var p = Posters.named("gosper-front")!.surface
  p.level = 4
  p.rearrange = nil
  p.smooth = 3
  p.triangleLeaves = triangles
  let r = triangles ? buildTriangleRepresentatives(p) : buildRepresentatives(p)
  let gpu = try repGeometryByTopology(r.reps, count: r.count, p: p, evaluator: LeafGenerator())
  var worstP = 0.0, worstN = 0.0
  for (rep, b) in zip(r.reps, gpu) {
    let a = buildRepGeometry(rep, count: r.count, smooth: p.smooth, thickness: p.thickness != 0,
                             layers: p.borderLayers, standard: triangles)
    #expect(a.tris == b.tris && a.transforms.count == b.transforms.count)
    guard a.positions.count == b.positions.count else {
      Issue.record("vertex counts \(a.positions.count) vs \(b.positions.count)")
      continue
    }
    for i in a.positions.indices {
      worstP = max(worstP, simd_distance(a.positions[i], b.positions[i]))
      worstN = max(worstN, simd_distance(a.normals[i], b.normals[i]))
    }
  }
  print("gpu leaves: \(r.reps.count) reps, worst position \(worstP), normal \(worstN)")
  #expect(worstP < 1e-5 && worstN < 1e-4)
}
