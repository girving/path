// GPU leaf generation: runs Leaves.metal over every connectivity group of representatives, generating each
// representative's smoothed and thickened vertices from its control points and the group's tables
// (FractalGeometry/LeafStencil.swift). All groups go in one command buffer.

import FractalGeometry
import Foundation
import Metal

public final class LeafGenerator: LeafEvaluator, @unchecked Sendable {
  let device: MTLDevice
  let queue: MTLCommandQueue
  let fine, normals, offset, out: MTLComputePipelineState

  public init(device: MTLDevice? = nil) throws {
    guard let device = device ?? MTLCreateSystemDefaultDevice() else { throw RenderError("no Metal device") }
    self.device = device
    queue = device.makeCommandQueue()!
    guard let url = Bundle.module.url(forResource: "Leaves", withExtension: "metal") else {
      throw RenderError("missing Leaves.metal")
    }
    let library = try device.makeLibrary(source: try String(contentsOf: url, encoding: .utf8), options: nil)
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
      try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    }
    fine = try pipeline("leafFine")
    normals = try pipeline("leafNormals")
    offset = try pipeline("leafOffset")
    out = try pipeline("leafOut")
  }

  struct Params { var controls, fine, thickCount, out, leaves: UInt32 }

  /// Incident triangle lists per vertex (CSR) and flattened triangle vertices
  static func incidence(_ tris: [Tri], vertices: Int) -> (start: [UInt32], incident: [UInt32], flat: [UInt32]) {
    var start = [UInt32](repeating: 0, count: vertices + 1)
    for t in tris { for k in 0..<3 { start[Int(t[k]) + 1] += 1 } }
    for v in 0..<vertices { start[v + 1] += start[v] }
    var fill = start, incident = [UInt32](repeating: 0, count: Int(start[vertices]))
    for (i, t) in tris.enumerated() {
      for k in 0..<3 {
        incident[Int(fill[Int(t[k])])] = UInt32(i)
        fill[Int(t[k])] += 1
      }
    }
    return (start, incident, tris.flatMap { [UInt32($0.x), UInt32($0.y), UInt32($0.z)] })
  }

  public func evaluate(_ groups: [(topology: LeafTopology, reps: [Representative])]) throws -> [[RepGeometry]] {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    var outputs: [(MTLBuffer, MTLBuffer)] = []
    func buffer<T>(_ a: [T]) -> MTLBuffer {
      a.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: max($0.count, 4), options: .storageModeShared)! }
    }
    func scratch(_ count: Int) -> MTLBuffer { device.makeBuffer(length: max(count, 1) * 16, options: .storageModePrivate)! }
    func dispatch(_ p: MTLComputePipelineState, _ width: Int, _ leaves: Int, _ buffers: [MTLBuffer?], _ params: Params,
                  count: UInt32? = nil) {
      enc.setComputePipelineState(p)
      var params = params
      enc.setBytes(&params, length: MemoryLayout<Params>.size, index: 0)
      var first = 1
      if var c = count {
        enc.setBytes(&c, length: 4, index: 1)
        first = 2
      }
      for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: first + i) }
      enc.dispatchThreads(MTLSize(width: width, height: leaves, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: min(width, 64), height: 1, depth: 1))
      enc.memoryBarrier(scope: .buffers)
    }
    for (topo, reps) in groups {
      let n = reps.count, nf = topo.fineCount, nt = topo.thick ? topo.thickBase.count : 0, no = topo.outBase.count
      let params = Params(controls: UInt32(topo.controls), fine: UInt32(nf), thickCount: UInt32(nt), out: UInt32(no),
                          leaves: UInt32(n))
      var controls = [SIMD4<Float>]()
      controls.reserveCapacity(n * topo.controls)
      for r in reps {
        for k in 0..<topo.controls { controls.append(SIMD4(SIMD3<Float>(r.X[k]), Float(r.thick[k]))) }
      }
      let F = scratch(n * nf), N = scratch(n * nf)
      dispatch(fine, nf, n, [buffer(topo.weights), buffer(controls), F], params)
      let fi = Self.incidence(topo.fineTris, vertices: nf)
      dispatch(normals, nf, n, [buffer(fi.start), buffer(fi.incident), buffer(fi.flat), F, N], params, count: UInt32(nf))
      var NY: MTLBuffer? = nil
      if nt > 0 {
        let Y = scratch(n * nt), ny = scratch(n * nt)
        dispatch(offset, nt, n, [buffer(topo.thickBase.map { UInt32($0) }), buffer(topo.thickOffset), F, N, Y], params,
                 count: UInt32(nt))
        let ti = Self.incidence(topo.thickTris, vertices: nt)
        dispatch(normals, nt, n, [buffer(ti.start), buffer(ti.incident), buffer(ti.flat), Y, ny], params,
                 count: UInt32(nt))
        NY = ny
      }
      let P = device.makeBuffer(length: max(n * no * 12, 4), options: .storageModeShared)!
      let Nout = device.makeBuffer(length: max(n * no * 12, 4), options: .storageModeShared)!
      dispatch(out, no, n, [buffer(topo.outBase.map { UInt32($0) }), buffer(topo.outOffset),
                            buffer(topo.outNormal.map { UInt32($0) }), F, N, NY ?? N, P, Nout], params)
      outputs.append((P, Nout))
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let e = cb.error { throw RenderError("leaf generation failed: \(e)") }
    return zip(groups, outputs).map { group, buffers in
      let (topo, reps) = group, no = topo.outBase.count
      let p = buffers.0.contents().assumingMemoryBound(to: Float.self)
      let q = buffers.1.contents().assumingMemoryBound(to: Float.self)
      return reps.enumerated().map { j, r in
        func read(_ a: UnsafeMutablePointer<Float>) -> [SIMD3<Double>] {
          (0..<no).map { i in
            let o = 3 * (j * no + i)
            return SIMD3(Double(a[o]), Double(a[o + 1]), Double(a[o + 2]))
          }
        }
        var g = RepGeometry(positions: read(p), normals: read(q), tris: topo.outTris, transforms: r.transforms,
                            boundary: r.boundary)
        g.colors = r.colors
        return g
      }
    }
  }
}
