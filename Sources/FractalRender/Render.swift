// Metal scene setup: one primitive acceleration structure per representative, one instance acceleration
// structure with every patch, the sky, and progressive accumulation

import Foundation
import Metal
import simd
import FractalGeometry

public struct RenderSettings: Sendable {
  public var camera: Camera
  public var sunSky: SunSky
  public var material: Material
  public var colorSeed: UInt32
  public var maxDepth: Int
  public var groundDiffuse = 0.1
  public var plasticIntIOR = 1.49  // Polypropylene
  public var plasticExtIOR = 1.000277  // Air
  // Gold (Au) complex index of refraction, converted to RGB as Mitsuba does for its Au.eta/k.spd data
  public var goldEta = SIMD3<Double>(0.1431189557, 0.3749570432, 1.4424785571)
  public var goldK = SIMD3<Double>(3.9831604247, 2.3857207478, 1.6032152899)
  /// Ruby (corundum with chromium): index of refraction, and absorption per unit of a ball's radius inside (scale
  /// invariant, so each ball of a sphere fractal has the same color; red passes)
  public var rubyIOR = 1.77
  public var rubySigma = SIMD3<Double>(0.12, 1.6, 1.1)
  /// Angular radius of the sun disk seen in mirror reflections and refractions of ruby scenes, in degrees
  public var sunRadius = 0.2655
  /// Per channel corrections fit against the Mitsuba renders (see `fractal calibrate`)
  public var sunTint = SIMD3<Double>(1, 1, 1)
  public var skyTint = SIMD3<Double>(1, 1, 1)

  public init(scene: PosterScene) {
    camera = scene.camera
    sunSky = SunSky(sunDirection: scene.sunDirection)
    material = scene.material
    colorSeed = scene.colorSeed
    maxDepth = scene.maxDepth
    groundDiffuse = scene.groundDiffuse
    roughness = scene.roughness
  }
  /// GGX roughness of the rough gold and leaf materials
  public var roughness = 0.1
}

struct Uniforms {
  var camOrigin = SIMD4<Float>.zero
  var camForward = SIMD4<Float>.zero
  var camRight = SIMD4<Float>.zero
  var camUp = SIMD4<Float>.zero
  var sunDir = SIMD4<Float>.zero
  var sunIrradiance = SIMD4<Float>.zero
  var goldEta = SIMD4<Float>.zero
  var goldK = SIMD4<Float>.zero
  var fullSize = SIMD2<UInt32>.zero
  var offset = SIMD2<UInt32>.zero
  var size = SIMD2<UInt32>.zero
  var sampleStart: UInt32 = 0
  var samples: UInt32 = 0
  var maxDepth: UInt32 = 10
  var material: UInt32 = 0
  var envWidth: UInt32 = 0
  var envHeight: UInt32 = 0
  var seed: UInt32 = 0
  var groundDiffuse: Float = 0.1
  var plasticEta: Float = 1
  var plasticFdrInt: Float = 0
  var plasticSpecularWeight: Float = 0.5
  var flags: UInt32 = 1
  var jitter = SIMD2<Float>.zero
  var rubySigma = SIMD4<Float>.zero  // xyz absorption per unit length, w index of refraction
  var sunDisk = SIMD4<Float>.zero  // xyz radiance of the sun disk, w cosine of its angular radius
  var band = SIMD2<UInt32>(0, 1)  // pathTrace: trace only band x of y (rows, or a slice of the adaptive list)
  var epoch: UInt32 = 0  // pathTrace with flag 32: threads exit unless the cancel buffer still holds this
  var roughness: Float = 0.1  // Rough gold: GGX alpha; leaf: the coat's GGX alpha
  var coatEta: Float = 1.45  // Leaf: the coat's index of refraction
}

struct RepInfo {
  var vertexOffset: UInt32
  var indexOffset: UInt32
  var patchOffset: UInt32 = 0
  var layers: UInt32 = 0  // 0 = triangles, 1 = single surface patches, 2 = thickened patches, 3 = unit sphere
  var color: SIMD4<Float>
}

/// Mitsuba's fresnelDiffuseReflectance (exact version), by numerical integration
func fresnelDiffuseReflectance(_ eta: Double) -> Double {
  let n = 100000
  var sum = 0.0
  for i in 0..<n {
    // Integrate 2 * F(mu) * mu dmu over [0,1]
    let mu = (Double(i) + 0.5) / Double(n)
    sum += 2 * fresnelDielectricExt(mu, eta) * mu
  }
  return sum / Double(n)
}

func fresnelDielectricExt(_ cosThetaI: Double, _ eta: Double) -> Double {
  let scale = cosThetaI > 0 ? 1 / eta : eta
  let cosThetaTSqr = 1 - (1 - cosThetaI * cosThetaI) * (scale * scale)
  if cosThetaTSqr <= 0 { return 1 }
  let ci = abs(cosThetaI), ct = cosThetaTSqr.squareRoot()
  let rs = (ci - eta * ct) / (ci + eta * ct)
  let rp = (eta * ci - ct) / (eta * ci + ct)
  return 0.5 * (rs * rs + rp * rp)
}

/// Inverse CDF of Mitsuba's truncated Gaussian filter (stddev 0.5, radius 2), at 1024 quantiles
func gaussianFilterTable() -> [Float] {
  let stddev = 0.5, radius = 4 * stddev
  let alpha = -1 / (2 * stddev * stddev)
  func w(_ x: Double) -> Double { max(0, exp(alpha * x * x) - exp(alpha * radius * radius)) }
  let n = 100000
  var cdf = [0.0]
  for i in 0..<n {
    let x = -radius + (Double(i) + 0.5) / Double(n) * 2 * radius
    cdf.append(cdf.last! + w(x))
  }
  let total = cdf.last!
  var table = [Float]()
  var j = 0
  for i in 0..<1024 {
    let u = (Double(i) + 0.5) / 1024 * total
    while cdf[j + 1] < u { j += 1 }
    let t = (u - cdf[j]) / (cdf[j + 1] - cdf[j])
    table.append(Float(-radius + (Double(j) + t) / Double(n) * 2 * radius))
  }
  return table
}

public final class Renderer: @unchecked Sendable {
  public let device: MTLDevice
  let queue: MTLCommandQueue
  let pipeline: MTLComputePipelineState
  let tonemapPipeline: MTLComputePipelineState
  let pickPipeline: MTLComputePipelineState
  let demodulatePipeline: MTLComputePipelineState
  let atrousPipeline: MTLComputePipelineState
  let remodulatePipeline: MTLComputePipelineState
  let temporalPipeline: MTLComputePipelineState
  let taaPipeline: MTLComputePipelineState
  let adaptiveScalePipeline, adaptiveErrorPipeline, adaptiveCompactPipeline, adaptiveArgsPipeline: MTLComputePipelineState
  /// Bound in place of a G-buffer when none is written
  let dummyBuffer: MTLBuffer
  /// Cancellation: cancellable dispatches carry the epoch they were encoded in, and their threads exit on start
  /// once cancel() has moved this buffer's epoch on (already running threads finish their paths)
  let cancelBuffer: MTLBuffer
  public private(set) var epoch: UInt32 = 0
  /// Make every cancellable dispatch already encoded skip its remaining work
  public func cancel() {
    epoch &+= 1
    cancelBuffer.contents().storeBytes(of: epoch, as: UInt32.self)
  }
  let positions: MTLBuffer
  let normals: MTLBuffer
  let indices: MTLBuffer
  let repInfo: MTLBuffer
  /// First rep info entry holding a patch color (triangle leaves)
  var colorBase = 0
  /// Analytic mode: quartic patches (64 floats each), their bounding boxes, and intersection function tables
  let analytic: Bool
  var patchBuffer: MTLBuffer?
  var boxBuffer: MTLBuffer?
  var pathTable: MTLIntersectionFunctionTable?
  var pickTable: MTLIntersectionFunctionTable?
  var primitiveAS: [MTLAccelerationStructure] = []
  var instanceAS: MTLAccelerationStructure!
  var env: MTLBuffer!
  let filterTable: MTLBuffer
  var envSize = (0, 0)
  public var settings: RenderSettings
  /// Random seed for the path sampler; different seeds give independent noise
  public var seed: UInt32 = 0
  var uniformsBase = Uniforms()
  public let surface: Surface

  /// Compiled shader libraries, by preprocessor macros: compiling from source takes a noticeable fraction of a
  /// second, and every renderer (one per viewer tab, scene or test) uses the same source
  nonisolated(unsafe) static var libraries: [String: MTLLibrary] = [:]
  static let librariesLock = NSLock()
  static func library(_ device: MTLDevice, source: String, options: MTLCompileOptions) throws -> MTLLibrary {
    let key = (options.preprocessorMacros ?? [:]).map { "\($0.key)=\($0.value)" }.sorted().joined(separator: ",")
    librariesLock.lock()
    defer { librariesLock.unlock() }
    if let l = libraries[key], l.device === device { return l }
    let l = try device.makeLibrary(source: source, options: options)
    libraries[key] = l
    return l
  }

  public init(surface: Surface, settings: RenderSettings) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw RenderError("no Metal device") }
    precondition(device.supportsRaytracing)
    self.device = device
    self.surface = surface
    self.settings = settings
    queue = device.makeCommandQueue()!

    // Shaders, compiled from source at startup
    guard let url = Bundle.module.url(forResource: "Shaders", withExtension: "metal") else {
      throw RenderError("missing Shaders.metal")
    }
    let source = try String(contentsOf: url, encoding: .utf8)
    let options = MTLCompileOptions()
    options.mathMode = .fast
    if let nested = surface.nested {
      precondition(!surface.reps.contains { $0.patches != nil || $0.sphere }, "analytic patches don't support nested instancing")
      // Instance levels: top, one per chunk of node levels, then the primitive level
      let chunk = Renderer.nestedChunk(branching: nested.branching)
      options.preprocessorMacros = ["NESTED_LEVELS": NSNumber(value: (nested.levels + chunk - 1) / chunk + 2)]
    }
    let library = try Renderer.library(device, source: source, options: options)
    let isAnalytic = surface.reps.contains { $0.patches != nil || $0.sphere }
    analytic = isAnalytic
    let constants = MTLFunctionConstantValues()
    var flag = isAnalytic
    constants.setConstantValue(&flag, type: .bool, index: 0)
    let intersection = try library.makeFunction(name: "quarticIntersection", constantValues: constants)
    func tracing(_ name: String) throws -> MTLComputePipelineState {
      let d = MTLComputePipelineDescriptor()
      d.computeFunction = try library.makeFunction(name: name, constantValues: constants)
      if isAnalytic {
        let linked = MTLLinkedFunctions()
        linked.functions = [intersection]
        d.linkedFunctions = linked
      }
      return try device.makeComputePipelineState(descriptor: d, options: [], reflection: nil)
    }
    pipeline = try tracing("pathTrace")
    tonemapPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "tonemap")!)
    pickPipeline = try tracing("pick")
    demodulatePipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "demodulate")!)
    atrousPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "atrous")!)
    remodulatePipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "remodulate")!)
    temporalPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "temporal")!)
    taaPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "taa")!)
    func plain(_ name: String) throws -> MTLComputePipelineState {
      try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    }
    adaptiveScalePipeline = try plain("adaptiveScale")
    adaptiveErrorPipeline = try plain("adaptiveError")
    adaptiveCompactPipeline = try plain("adaptiveCompact")
    adaptiveArgsPipeline = try plain("adaptiveArgs")
    dummyBuffer = device.makeBuffer(length: 32, options: .storageModePrivate)!
    cancelBuffer = device.makeBuffer(length: 4, options: .storageModeShared)!
    cancelBuffer.contents().storeBytes(of: UInt32(0), as: UInt32.self)

    // Geometry buffers
    var P: [Float] = [], N: [Float] = [], I: [UInt32] = []
    var infos: [RepInfo] = []
    let colors = surface.palette.map { p in surface.reps.indices.map { SIMD3(p[$0 % p.count].x, p[$0 % p.count].y, p[$0 % p.count].z) } }
      ?? patchColors(count: surface.reps.count, seed: settings.colorSeed)
    var offsets: [(Int, Int, Int)] = []  // vertex offset, index offset, triangle count
    var patchData: [Float] = [], boxes: [Float] = []
    for (r, rep) in surface.reps.enumerated() {
      let vo = P.count / 3, io = I.count
      let c = colors[r]
      var info = RepInfo(vertexOffset: UInt32(vo), indexOffset: UInt32(io),
                         color: SIMD4(Float(c.x), Float(c.y), Float(c.z), 1))
      if let patches = rep.patches {
        // Bounding boxes: control hull, grown by the largest half thickness for thickened surfaces
        info.patchOffset = UInt32(patchData.count / 64)
        info.layers = rep.thick ? 2 : 1
        offsets.append((-1 - patchData.count / 64, 0, patches.count))
        for q in patches {
          let o = q.P[0]
          for p in q.P { patchData += [Float(p.x - o.x), Float(p.y - o.y), Float(p.z - o.z)] }
          for h in q.H { patchData.append(Float(h)) }
          patchData += [Float(o.x), Float(o.y), Float(o.z), 0]
          var lo = q.P[0], hi = q.P[0]
          for p in q.P {
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
          }
          let grow = (rep.thick ? 0.5 * q.H.map(abs).max()! : 0) + 1e-5 * simd_length(hi - lo)
          lo -= SIMD3(repeating: grow)
          hi += SIMD3(repeating: grow)
          boxes += [Float(lo.x), Float(lo.y), Float(lo.z), Float(hi.x), Float(hi.y), Float(hi.z)]
        }
      } else if rep.sphere {
        // One box around the unit sphere; a placeholder patch keeps box and patch indices together
        info.patchOffset = UInt32(patchData.count / 64)
        info.layers = 3
        offsets.append((-1 - patchData.count / 64, 0, 1))
        patchData += [Float](repeating: 0, count: 64)
        let r: Float = 1 + 1e-5
        boxes += [-r, -r, -r, r, r, r]
      } else {
        for p in rep.positions { P += [Float(p.x), Float(p.y), Float(p.z)] }
        for n in rep.normals { N += [Float(n.x), Float(n.y), Float(n.z)] }
        for t in rep.tris { I += [UInt32(t.x), UInt32(t.y), UInt32(t.z)] }
        offsets.append((vo, io, rep.tris.count))
      }
      infos.append(info)
    }
    if analytic {
      patchBuffer = device.makeBuffer(bytes: patchData, length: patchData.count * 4, options: .storageModeShared)!
      boxBuffer = device.makeBuffer(bytes: boxes, length: boxes.count * 4, options: .storageModeShared)!
      log("  analytic: \(patchData.count / 64) patches, \(patchData.count * 4 / 1_000_000) MB")
    }
    if P.isEmpty { P = [0, 0, 0]; N = [0, 0, 1]; I = [0, 0, 0] }
    positions = device.makeBuffer(bytes: P, length: P.count * 4, options: .storageModeShared)!
    normals = device.makeBuffer(bytes: N, length: N.count * 4, options: .storageModeShared)!
    indices = device.makeBuffer(bytes: I, length: I.count * 4, options: .storageModeShared)!
    // Triangle leaves: patch colors as extra entries, which instances name in the high bits of their user IDs
    colorBase = infos.count
    if let palette = surface.palette {
      for c in palette { infos.append(RepInfo(vertexOffset: 0, indexOffset: 0, color: SIMD4<Float>(c))) }
    } else if let n = surface.colorCount {
      for c in patchColors(count: n, seed: settings.colorSeed) {
        infos.append(RepInfo(vertexOffset: 0, indexOffset: 0, color: SIMD4(Float(c.x), Float(c.y), Float(c.z), 1)))
      }
    }
    precondition(infos.count < 0xffff, "rep and color entries must fit in 16 bits")
    repInfo = device.makeBuffer(bytes: infos, length: infos.count * MemoryLayout<RepInfo>.stride,
                                options: .storageModeShared)!
    let table = gaussianFilterTable()
    filterTable = device.makeBuffer(bytes: table, length: table.count * 4, options: .storageModeShared)!

    try buildAccelerationStructures(offsets)
    if analytic {
      func table(_ pipeline: MTLComputePipelineState) -> MTLIntersectionFunctionTable {
        let d = MTLIntersectionFunctionTableDescriptor()
        d.functionCount = 1
        let t = pipeline.makeIntersectionFunctionTable(descriptor: d)!
        t.setFunction(pipeline.functionHandle(function: intersection)!, index: 0)
        t.setBuffer(patchBuffer, offset: 0, index: 0)
        t.setBuffer(repInfo, offset: 0, index: 1)
        return t
      }
      pathTable = table(pipeline)
      pickTable = table(pickPipeline)
    }
    updateLighting()
  }

  func buildAccelerationStructures(_ offsets: [(Int, Int, Int)]) throws {
    let start = Date()
    // Primitive structures, built together with one scratch buffer
    var descriptors: [MTLPrimitiveAccelerationStructureDescriptor] = []
    var sizes: [MTLAccelerationStructureSizes] = []
    for (vo, io, count) in offsets {
      if vo < 0 {
        let g = MTLAccelerationStructureBoundingBoxGeometryDescriptor()
        g.boundingBoxBuffer = boxBuffer
        g.boundingBoxBufferOffset = (-1 - vo) * 24
        g.boundingBoxStride = 24
        g.boundingBoxCount = count
        g.opaque = true
        g.intersectionFunctionTableOffset = 0
        let d = MTLPrimitiveAccelerationStructureDescriptor()
        d.geometryDescriptors = [g]
        descriptors.append(d)
        sizes.append(device.accelerationStructureSizes(descriptor: d))
        continue
      }
      let g = MTLAccelerationStructureTriangleGeometryDescriptor()
      g.vertexBuffer = positions
      g.vertexBufferOffset = vo * 12
      g.vertexStride = 12
      g.vertexFormat = .float3
      g.indexBuffer = indices
      g.indexBufferOffset = io * 4
      g.indexType = .uint32
      g.triangleCount = count
      g.opaque = true
      let d = MTLPrimitiveAccelerationStructureDescriptor()
      d.geometryDescriptors = [g]
      descriptors.append(d)
      sizes.append(device.accelerationStructureSizes(descriptor: d))
    }
    let align = 256
    var scratchOffsets: [Int] = []
    var scratchTotal = 0
    for s in sizes {
      scratchOffsets.append(scratchTotal)
      scratchTotal += (s.buildScratchBufferSize + align - 1) / align * align
    }
    let scratch = device.makeBuffer(length: max(scratchTotal, 16), options: .storageModePrivate)!
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeAccelerationStructureCommandEncoder()!
    for (i, d) in descriptors.enumerated() {
      let a = device.makeAccelerationStructure(size: sizes[i].accelerationStructureSize)!
      enc.build(accelerationStructure: a, descriptor: d, scratchBuffer: scratch, scratchBufferOffset: scratchOffsets[i])
      primitiveAS.append(a)
    }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let e = cb.error { throw e }

    if let nested = surface.nested {
      try buildNested(nested)
      log(String(format: "  acceleration structures: %d reps, nested over %d levels, %.2f s", primitiveAS.count,
                 nested.levels, Date().timeIntervalSince(start)))
      return
    }

    // Instances
    let count = surface.instanceCount
    let stride = MemoryLayout<MTLAccelerationStructureUserIDInstanceDescriptor>.stride
    let instanceBuffer = device.makeBuffer(length: count * stride, options: .storageModeShared)!
    let inst = instanceBuffer.contents().bindMemory(to: MTLAccelerationStructureUserIDInstanceDescriptor.self,
                                                    capacity: count)
    var k = 0
    let G = surface.groundTransform
    for (r, rep) in surface.reps.enumerated() {
      for (j, A) in rep.transforms.enumerated() {
        let M = G * A
        var d = MTLAccelerationStructureUserIDInstanceDescriptor()
        d.transformationMatrix = MTLPackedFloat4x3(columns: (
          MTLPackedFloat3Make(Float(M.columns.0.x), Float(M.columns.0.y), Float(M.columns.0.z)),
          MTLPackedFloat3Make(Float(M.columns.1.x), Float(M.columns.1.y), Float(M.columns.1.z)),
          MTLPackedFloat3Make(Float(M.columns.2.x), Float(M.columns.2.y), Float(M.columns.2.z)),
          MTLPackedFloat3Make(Float(M.columns.3.x), Float(M.columns.3.y), Float(M.columns.3.z))))
        d.options = .opaque
        d.mask = 0xff
        d.intersectionFunctionTableOffset = 0
        d.accelerationStructureIndex = UInt32(r)
        d.userID = UInt32(r) | (rep.colors.map { UInt32(colorBase + Int($0[j]) + 1) << 16 } ?? 0)
        inst[k] = d
        k += 1
      }
    }
    let id = MTLInstanceAccelerationStructureDescriptor()
    id.instanceDescriptorType = .userID
    id.instancedAccelerationStructures = primitiveAS
    id.instanceCount = count
    id.instanceDescriptorBuffer = instanceBuffer
    let isizes = device.accelerationStructureSizes(descriptor: id)
    instanceAS = device.makeAccelerationStructure(size: isizes.accelerationStructureSize)!
    let iscratch = device.makeBuffer(length: isizes.buildScratchBufferSize, options: .storageModePrivate)!
    let cb2 = queue.makeCommandBuffer()!
    let enc2 = cb2.makeAccelerationStructureCommandEncoder()!
    enc2.build(accelerationStructure: instanceAS, descriptor: id, scratchBuffer: iscratch, scratchBufferOffset: 0)
    enc2.endEncoding()
    cb2.commit()
    cb2.waitUntilCompleted()
    if let e = cb2.error { throw e }
    log(String(format: "  acceleration structures: %d reps, %d instances, %.2f s", primitiveAS.count, count,
               Date().timeIntervalSince(start)))
  }

  /// Levels of the fractal flattened into each nested node: about 64 to 512 patches per node
  nonisolated(unsafe) public static var nestedPatchesPerNode = 256.0
  static func nestedChunk(branching: Int) -> Int {
    max(1, Int((log(nestedPatchesPerNode) / log(Double(branching))).rounded()))
  }

  static func packed(_ M: Mat4) -> MTLPackedFloat4x3 {
    MTLPackedFloat4x3(columns: (
      MTLPackedFloat3Make(Float(M.columns.0.x), Float(M.columns.0.y), Float(M.columns.0.z)),
      MTLPackedFloat3Make(Float(M.columns.1.x), Float(M.columns.1.y), Float(M.columns.1.z)),
      MTLPackedFloat3Make(Float(M.columns.2.x), Float(M.columns.2.y), Float(M.columns.2.z)),
      MTLPackedFloat3Make(Float(M.columns.3.x), Float(M.columns.3.y), Float(M.columns.3.z))))
  }

  /// Nested instancing: node (rep, levels below) holds its patches `chunk` levels deep as rep instances, plus the
  /// nodes below as instances. Nodes are shared, so memory grows with reps times depth, not with patches.
  var nestedNodes: [MTLAccelerationStructure] = []
  func buildNested(_ nested: NestedRules) throws {
    let chunk = Renderer.nestedChunk(branching: nested.branching)
    struct Key: Hashable { var rep: Int32; var remaining: Int }
    var nodes = [Key: MTLAccelerationStructure]()
    func buildInstanceAS(_ items: [(as: MTLAccelerationStructure, transform: Mat4, user: UInt32)])
      -> MTLAccelerationStructure
    {
      var list: [MTLAccelerationStructure] = []
      var index = [ObjectIdentifier: UInt32]()
      let stride = MemoryLayout<MTLAccelerationStructureUserIDInstanceDescriptor>.stride
      let buffer = device.makeBuffer(length: max(1, items.count) * stride, options: .storageModeShared)!
      let inst = buffer.contents().bindMemory(to: MTLAccelerationStructureUserIDInstanceDescriptor.self,
                                              capacity: items.count)
      for (k, item) in items.enumerated() {
        let id = ObjectIdentifier(item.as)
        if index[id] == nil {
          index[id] = UInt32(list.count)
          list.append(item.as)
        }
        var d = MTLAccelerationStructureUserIDInstanceDescriptor()
        d.transformationMatrix = Renderer.packed(item.transform)
        d.options = .opaque
        d.mask = 0xff
        d.intersectionFunctionTableOffset = 0
        d.accelerationStructureIndex = index[id]!
        d.userID = item.user
        inst[k] = d
      }
      let desc = MTLInstanceAccelerationStructureDescriptor()
      desc.instanceDescriptorType = .userID
      desc.instancedAccelerationStructures = list
      desc.instanceCount = items.count
      desc.instanceDescriptorBuffer = buffer
      let sizes = device.accelerationStructureSizes(descriptor: desc)
      let a = device.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
      let scratch = device.makeBuffer(length: max(16, sizes.buildScratchBufferSize), options: .storageModePrivate)!
      let cb = queue.makeCommandBuffer()!
      let enc = cb.makeAccelerationStructureCommandEncoder()!
      enc.build(accelerationStructure: a, descriptor: desc, scratchBuffer: scratch, scratchBufferOffset: 0)
      enc.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      return a
    }
    func node(_ key: Key) -> MTLAccelerationStructure {
      if let a = nodes[key] { return a }
      var items: [(as: MTLAccelerationStructure, transform: Mat4, user: UInt32)] = []
      func visit(_ rep: Int32, _ T: Mat4, _ remaining: Int, _ depth: Int) {
        items.append((primitiveAS[Int(rep)], T, UInt32(rep)))
        if remaining == 0 { return }
        for ch in nested.children(rep, remaining: remaining) {
          if depth + 1 == chunk {
            items.append((node(Key(rep: ch.rep, remaining: remaining - 1)), T * ch.transform, UInt32.max))
          } else {
            visit(ch.rep, T * ch.transform, remaining - 1, depth + 1)
          }
        }
      }
      visit(key.rep, Mat4(diagonal: SIMD4(repeating: 1)), key.remaining, 0)
      let a = buildInstanceAS(items)
      nodes[key] = a
      nestedNodes.append(a)
      return a
    }
    let G = surface.groundTransform
    let top = nested.roots.map { r in (as: node(Key(rep: r.rep, remaining: nested.levels - 1)), transform: G * r.transform,
                                       user: UInt32.max) }
    instanceAS = buildInstanceAS(top)
    log("  nested: \(nodes.count) nodes, \(chunk) levels per node")
  }

  /// Bake the sky and the sun
  public func updateLighting() {
    let s = settings.sunSky
    let (w, h, texels) = s.environmentMap()
    envSize = (w, h)
    let data = texels.map { t in
      let c = t * settings.skyTint
      return SIMD4(Float(c.x), Float(c.y), Float(c.z), 0)
    }
    env = device.makeBuffer(bytes: data, length: data.count * 16, options: .storageModeShared)!

    var u = Uniforms()
    let sun = s.sunLightDirection, irr = s.sunIrradiance * settings.sunTint
    u.sunDir = SIMD4(Float(sun.x), Float(sun.y), Float(sun.z), 0)
    u.sunIrradiance = SIMD4(Float(irr.x), Float(irr.y), Float(irr.z), 0)
    u.goldEta = SIMD4(SIMD3<Float>(settings.goldEta), 0)
    u.goldK = SIMD4(SIMD3<Float>(settings.goldK), 0)
    u.envWidth = UInt32(w)
    u.envHeight = UInt32(h)
    u.maxDepth = UInt32(settings.maxDepth)
    switch settings.material {
    case .colors: u.material = 0
    case .gold: u.material = 1
    case .ruby: u.material = 2
    case .roughGold: u.material = 3
    case .leaf: u.material = 4
    }
    u.roughness = Float(settings.roughness)
    u.rubySigma = SIMD4(SIMD3<Float>(settings.rubySigma), Float(settings.rubyIOR))
    let cosSun = cos(settings.sunRadius * .pi / 180)
    let sunL = irr / (2 * .pi * (1 - cosSun))
    u.sunDisk = SIMD4(Float(sunL.x), Float(sunL.y), Float(sunL.z), Float(cosSun))
    u.groundDiffuse = Float(settings.groundDiffuse)
    let eta = settings.plasticIntIOR / settings.plasticExtIOR
    u.plasticEta = Float(eta)
    u.plasticFdrInt = Float(fresnelDiffuseReflectance(1 / eta))
    // Mitsuba: specular sampling weight from average reflectances (specular 1, diffuse 0.1)
    let dAvg = settings.groundDiffuse, sAvg = 1.0
    u.plasticSpecularWeight = Float(sAvg / (dAvg + sAvg))
    uniformsBase = u
  }

  /// Accumulation target for a region of an image
  public final class Accumulator: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let width: Int, height: Int
    public var samples = 0
    init(device: MTLDevice, width: Int, height: Int) {
      self.width = width
      self.height = height
      buffer = device.makeBuffer(length: width * height * 16, options: .storageModeShared)!
      memset(buffer.contents(), 0, width * height * 16)
    }
    public func reset() {
      memset(buffer.contents(), 0, width * height * 16)
      samples = 0
      traced = 0
      adaptive?.reset()
    }
    /// Per pixel adaptive sampling state, when enabled (Renderer.enableAdaptive)
    public var adaptive: Adaptive?
    /// Samples actually traced, over all pixels (adaptive sampling stops tracing converged pixels)
    public internal(set) var traced = 0
    /// Average samples traced per pixel
    public var averageSamples: Double { Double(traced) / Double(max(1, width * height)) }
    /// Averaged RGBA
    public func pixels() -> [SIMD4<Float>] {
      let p = buffer.contents().bindMemory(to: SIMD4<Float>.self, capacity: width * height)
      let s = 1 / Float(max(1, samples))
      return (0..<(width * height)).map { p[$0] * s }
    }
  }

  /// Adaptive sampling state for one accumulator: even-sample sums, per pixel error, which pixels still converge,
  /// and the compacted list of those pixels with its length and indirect dispatch arguments
  public final class Adaptive: @unchecked Sendable {
    let half, err, mask, list, count, args: MTLBuffer
    let pixels: Int
    /// Whether the list has been built (until then every pixel is traced)
    var compacted = false
    /// Samples at the last update
    public internal(set) var updatedAt = 0
    init(device: MTLDevice, pixels: Int) {
      self.pixels = pixels
      half = device.makeBuffer(length: pixels * 16, options: .storageModePrivate)!
      err = device.makeBuffer(length: pixels * 4, options: .storageModePrivate)!
      completedCount = pixels
      mask = device.makeBuffer(length: pixels * 4, options: .storageModeShared)!
      list = device.makeBuffer(length: pixels * 4, options: .storageModePrivate)!
      count = device.makeBuffer(length: 4, options: .storageModeShared)!
      args = device.makeBuffer(length: 12, options: .storageModePrivate)!
      reset()
    }
    /// Pixels still converging, as of the last completed update (the count buffer itself is cleared and
    /// refilled while an update runs, so it is read only once that command buffer completes)
    public var activeCount: Int {
      lock.lock()
      defer { lock.unlock() }
      return completedCount
    }
    var completedCount: Int
    let lock = NSLock()
    func reset() {
      compacted = false
      updatedAt = 0
      let m = mask.contents().bindMemory(to: UInt32.self, capacity: pixels)
      for i in 0..<pixels { m[i] = 1 }
      count.contents().storeBytes(of: UInt32(pixels), as: UInt32.self)
      lock.lock()
      completedCount = pixels
      generation += 1
      lock.unlock()
      needsClear = true
    }
    var needsClear = true
    /// Bumped by reset, so an update that completes after a reset doesn't overwrite the fresh count
    var generation = 0
  }

  /// Turn on adaptive sampling for an accumulator: its samples also go into an even-sample buffer, and after
  /// encodeAdaptiveUpdate only pixels still converging are traced
  public func enableAdaptive(_ acc: Accumulator) {
    if acc.adaptive == nil { acc.adaptive = Adaptive(device: device, pixels: acc.width * acc.height) }
  }

  struct AdaptiveParams {
    var size: SIMD2<UInt32>
    var n, nEven, scale, invWhite2, threshold, factor: Float
  }

  func adaptiveParams(_ acc: Accumulator) -> AdaptiveParams {
    AdaptiveParams(size: SIMD2(UInt32(acc.width), UInt32(acc.height)), n: Float(acc.samples),
                   nEven: Float((acc.samples + 1) / 2), scale: 1, invWhite2: 0, threshold: 0, factor: 1)
  }

  /// Estimate each converging pixel's error, retire those below `threshold` (display units, with the viewer's
  /// exposure), and rebuild the list of the rest
  public func encodeAdaptiveUpdate(_ cb: MTLCommandBuffer, acc: Accumulator, key: Float, white: Float,
                                   threshold: Float) {
    guard let a = acc.adaptive, acc.samples > 0 else { return }
    var P = adaptiveParams(acc)
    P.scale = key
    P.invWhite2 = 1 / (white * white)
    P.threshold = threshold
    let n = a.pixels
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(adaptiveErrorPipeline)
    enc.setBytes(&P, length: MemoryLayout<AdaptiveParams>.stride, index: 0)
    enc.setBuffer(acc.buffer, offset: 0, index: 1)
    enc.setBuffer(a.half, offset: 0, index: 2)
    enc.setBuffer(a.mask, offset: 0, index: 3)
    enc.setBuffer(a.err, offset: 0, index: 4)
    enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    enc.endEncoding()
    let blit = cb.makeBlitCommandEncoder()!
    blit.fill(buffer: a.count, range: 0..<4, value: 0)
    blit.endEncoding()
    let c = cb.makeComputeCommandEncoder()!
    c.setComputePipelineState(adaptiveCompactPipeline)
    c.setBytes(&P, length: MemoryLayout<AdaptiveParams>.stride, index: 0)
    c.setBuffer(a.err, offset: 0, index: 1)
    c.setBuffer(a.mask, offset: 0, index: 2)
    c.setBuffer(a.list, offset: 0, index: 3)
    c.setBuffer(a.count, offset: 0, index: 4)
    c.dispatchThreads(MTLSize(width: acc.width, height: acc.height, depth: 1),
                      threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    c.memoryBarrier(scope: .buffers)
    c.setComputePipelineState(adaptiveArgsPipeline)
    c.setBuffer(a.count, offset: 0, index: 0)
    c.setBuffer(a.args, offset: 0, index: 1)
    c.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    c.endEncoding()
    a.compacted = true
    a.updatedAt = acc.samples
    a.lock.lock()
    let generation = a.generation
    a.lock.unlock()
    cb.addCompletedHandler { _ in
      a.lock.lock()
      if a.generation == generation { a.completedCount = Int(a.count.contents().load(as: UInt32.self)) }
      a.lock.unlock()
    }
  }

  public func makeAccumulator(width: Int, height: Int) -> Accumulator {
    Accumulator(device: device, width: width, height: height)
  }

  /// Camera origin, forward, and right and up scaled by the tangents of the half angles, as the shaders use them
  public func cameraVectors(_ camera: Camera, width: Int, height: Int) -> [SIMD4<Float>] {
    let f = simd_normalize(camera.target - camera.origin)
    let r = simd_normalize(simd_cross(f, camera.up))
    let up = simd_cross(r, f)
    let tanX = tan(camera.fov * .pi / 360)
    let tanY = tanX * Double(height) / Double(width)
    return [camera.origin, f, r * tanX, up * tanY].map { SIMD4(SIMD3<Float>($0), 0) }
  }

  func uniforms(camera: Camera, fullWidth: Int, fullHeight: Int, offset: SIMD2<Int>, acc: Accumulator,
                samples: Int) -> Uniforms
  {
    var u = uniformsBase
    let f = simd_normalize(camera.target - camera.origin)
    let r = simd_normalize(simd_cross(f, camera.up))
    let up = simd_cross(r, f)
    let tanX = tan(camera.fov * .pi / 360)
    let tanY = tanX * Double(fullHeight) / Double(fullWidth)
    u.camOrigin = SIMD4(SIMD3<Float>(camera.origin), 0)
    u.camForward = SIMD4(SIMD3<Float>(f), 0)
    u.camRight = SIMD4(SIMD3<Float>(r * tanX), 0)
    u.camUp = SIMD4(SIMD3<Float>(up * tanY), 0)
    u.fullSize = SIMD2(UInt32(fullWidth), UInt32(fullHeight))
    u.offset = SIMD2(UInt32(offset.x), UInt32(offset.y))
    u.size = SIMD2(UInt32(acc.width), UInt32(acc.height))
    u.seed = seed
    u.sampleStart = UInt32(acc.samples)
    u.samples = UInt32(samples)
    return u
  }

  /// Encode `samples` more samples per pixel into an accumulator
  ///
  /// band (k, m): trace only the k-th of m bands of the pixels, so that one slow pass can be spread over several
  /// command buffers. Band 0 does the bookkeeping (sample counts, retired pixel scaling) for the whole pass; bands
  /// 1 ..< m must follow with the same arguments, and the accumulator is consistent only after the last one.
  public func encode(_ cb: MTLCommandBuffer, camera: Camera, fullWidth: Int, fullHeight: Int,
                     offset: SIMD2<Int> = .zero, acc: Accumulator, samples: Int, maxDepth: Int? = nil,
                     gbuffer: GBuffer? = nil, jitter: SIMD2<Float>? = nil, band: (Int, Int) = (0, 1),
                     cancellable: Bool = false)
  {
    let continuing = band.0 > 0
    var u = uniforms(camera: camera, fullWidth: fullWidth, fullHeight: fullHeight, offset: offset, acc: acc,
                     samples: samples)
    if continuing { u.sampleStart = UInt32(acc.samples - samples) }
    u.band = SIMD2(UInt32(band.0), UInt32(band.1))
    if cancellable {
      u.flags |= 32
      u.epoch = epoch
    }
    if let maxDepth { u.maxDepth = UInt32(maxDepth) }
    if let gbuffer {
      precondition(gbuffer.width == acc.width && gbuffer.height == acc.height && u.sampleStart == 0)
      u.flags |= 2
    }
    if let jitter {
      u.flags |= 4
      u.jitter = jitter
    }
    let adaptive = acc.adaptive
    if let a = adaptive {
      u.flags |= 16
      if a.needsClear && !continuing {
        let blit = cb.makeBlitCommandEncoder()!
        blit.fill(buffer: a.half, range: 0..<a.half.length, value: 0)
        blit.endEncoding()
        a.needsClear = false
      }
      if a.compacted {
        u.flags |= 8
      }
      if a.compacted && !continuing {
        // Retired pixels keep their means as the sample count grows
        var P = adaptiveParams(acc)
        P.factor = Float(acc.samples + samples) / Float(acc.samples)
        let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(adaptiveScalePipeline)
        e.setBytes(&P, length: MemoryLayout<AdaptiveParams>.stride, index: 0)
        e.setBuffer(acc.buffer, offset: 0, index: 1)
        e.setBuffer(a.mask, offset: 0, index: 2)
        e.dispatchThreads(MTLSize(width: a.pixels, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        e.endEncoding()
      }
    }
    if !continuing {
      // As of the last completed update: an overcount while a newer update is in flight
      acc.traced += (adaptive?.activeCount ?? acc.width * acc.height) * samples
      acc.samples += samples
    }
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipeline)
    enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
    enc.setAccelerationStructure(instanceAS, bufferIndex: 1)
    enc.setBuffer(positions, offset: 0, index: 2)
    enc.setBuffer(normals, offset: 0, index: 3)
    enc.setBuffer(indices, offset: 0, index: 4)
    enc.setBuffer(repInfo, offset: 0, index: 5)
    enc.setBuffer(env, offset: 0, index: 6)
    enc.setBuffer(filterTable, offset: 0, index: 10)
    enc.setBuffer(acc.buffer, offset: 0, index: 11)
    enc.setBuffer(gbuffer?.buffer ?? dummyBuffer, offset: 0, index: 12)
    bindAnalytic(enc, pathTable)
    enc.setBuffer(adaptive?.list ?? dummyBuffer, offset: 0, index: 15)
    enc.setBuffer(adaptive?.count ?? dummyBuffer, offset: 0, index: 16)
    enc.setBuffer(adaptive?.half ?? dummyBuffer, offset: 0, index: 17)
    enc.setBuffer(cancelBuffer, offset: 0, index: 18)
    if let a = adaptive, a.compacted {
      enc.dispatchThreadgroups(indirectBuffer: a.args, indirectBufferOffset: 0,
                               threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    } else {
      // Rows of this band (the shader offsets them)
      let rows = (acc.height * (band.0 + 1)) / band.1 - (acc.height * band.0) / band.1
      let tg = MTLSize(width: 8, height: 8, depth: 1)
      enc.dispatchThreads(MTLSize(width: acc.width, height: max(1, rows), depth: 1), threadsPerThreadgroup: tg)
    }
    enc.endEncoding()
  }

  public func makeCommandBuffer() -> MTLCommandBuffer { queue.makeCommandBuffer()! }

  func bindAnalytic(_ enc: MTLComputeCommandEncoder, _ table: MTLIntersectionFunctionTable?) {
    enc.useResources(primitiveAS, usage: .read)
    if !nestedNodes.isEmpty { enc.useResources(nestedNodes, usage: .read) }
    enc.setBuffer(patchBuffer ?? dummyBuffer, offset: 0, index: 13)
    if let table, let patchBuffer {
      enc.setIntersectionFunctionTable(table, bufferIndex: 14)
      enc.useResource(patchBuffer, usage: .read)
      enc.useResource(repInfo, usage: .read)
    }
  }

  /// Render a region of an image to completion, in batches that keep each command buffer short
  public func render(camera: Camera, fullWidth: Int, fullHeight: Int, offset: SIMD2<Int> = .zero,
                     width: Int, height: Int, samples: Int, progress: Bool = true) -> Accumulator
  {
    let acc = makeAccumulator(width: width, height: height)
    // Aim for roughly 50M paths per command buffer
    let perBatch = max(1, min(samples, 50_000_000 / max(1, width * height)))
    let start = Date()
    var buffers: [MTLCommandBuffer] = []
    var done = 0
    while done < samples {
      let n = min(perBatch, samples - done)
      let cb = makeCommandBuffer()
      encode(cb, camera: camera, fullWidth: fullWidth, fullHeight: fullHeight, offset: offset, acc: acc, samples: n)
      cb.commit()
      buffers.append(cb)
      done += n
      // Keep a few command buffers in flight
      if buffers.count >= 3 { buffers.removeFirst().waitUntilCompleted() }
    }
    for cb in buffers { cb.waitUntilCompleted() }
    if progress {
      let t = Date().timeIntervalSince(start)
      log(String(format: "  rendered %dx%d at %d spp in %.2f s (%.1f Mpaths/s)", width, height, samples, t,
                 Double(width * height * samples) / t / 1e6))
    }
    return acc
  }

  /// Distance from `origin` along `direction` to the first visible surface (fractal or ground), or nil for sky.
  /// Synchronous: one ray, so it costs a GPU round trip of well under a millisecond.
  public func pick(camera: Camera, origin: SIMD3<Double>, direction: SIMD3<Double>) -> Double? {
    let acc = makeAccumulator(width: 1, height: 1)
    var u = uniforms(camera: camera, fullWidth: 1, fullHeight: 1, offset: .zero, acc: acc, samples: 1)
    // float3x2 in Metal is three columns of float2: (origin.i, direction.i) per axis
    var ray = [Float](repeating: 0, count: 6)
    for i in 0..<3 { ray[2 * i] = Float(origin[i]); ray[2 * i + 1] = Float(direction[i]) }
    let out = device.makeBuffer(length: 4, options: .storageModeShared)!
    let cb = makeCommandBuffer()
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pickPipeline)
    enc.setBytes(&u, length: MemoryLayout<Uniforms>.stride, index: 0)
    enc.setAccelerationStructure(instanceAS, bufferIndex: 1)
    enc.setBuffer(positions, offset: 0, index: 2)
    enc.setBuffer(normals, offset: 0, index: 3)
    enc.setBuffer(indices, offset: 0, index: 4)
    enc.setBuffer(repInfo, offset: 0, index: 5)
    enc.setBytes(&ray, length: 24, index: 6)
    enc.setBuffer(out, offset: 0, index: 7)
    bindAnalytic(enc, pickTable)
    enc.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    let t = out.contents().load(as: Float.self)
    return t > 0 ? Double(t) : nil
  }

  /// Encode a tonemapped display of an accumulator into a texture
  public func encodeTonemap(_ cb: MTLCommandBuffer, acc: Accumulator, texture: MTLTexture, key: Float,
                            logAverage: Float, white: Float)
  {
    var params = SIMD4<Float>(key / logAverage, 1 / max(1e-6, white * white), 1 / Float(max(1, acc.samples)), 0)
    var size = SIMD2<UInt32>(UInt32(acc.width), UInt32(acc.height))
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(tonemapPipeline)
    enc.setBuffer(acc.buffer, offset: 0, index: 0)
    enc.setBytes(&params, length: 16, index: 1)
    enc.setBytes(&size, length: 8, index: 2)
    enc.setTexture(texture, index: 0)
    enc.dispatchThreads(MTLSize(width: texture.width, height: texture.height, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    enc.endEncoding()
  }
}

/// First hit normals, depths and albedos, written by the first sample of a fresh accumulator
public final class GBuffer: @unchecked Sendable {
  public let width: Int, height: Int
  let buffer: MTLBuffer

  init(device: MTLDevice, width: Int, height: Int) {
    self.width = width
    self.height = height
    buffer = device.makeBuffer(length: max(32, 32 * width * height), options: .storageModePrivate)!
  }
}

extension Renderer {
  public func makeGBuffer(width: Int, height: Int) -> GBuffer { GBuffer(device: device, width: width, height: height) }
}

/// Edge-avoiding a-trous denoiser (Shaders.metal) for low sample count images, with optional temporal reuse
/// (reprojected history, as in SVGF) for moving previews
public final class Denoiser: @unchecked Sendable {
  let renderer: Renderer
  var ping: MTLBuffer?, pong: MTLBuffer?
  /// History: illumination after the first spatial pass (fed back as SVGF does), and its G-buffer
  var history: MTLBuffer?, historyNext: MTLBuffer?, historyG: MTLBuffer?
  var previousCamera: [SIMD4<Float>]?
  var previousJitter = SIMD2<Float>.zero
  /// Temporal antialiasing history (final output) and its scratch
  var taaHistory: MTLBuffer?, taaNext: MTLBuffer?
  var jitterIndex = 0
  lazy var filterTable = gaussianFilterTable()
  var count = 0
  public var iterations = 5
  /// Exponent on the normal dot product, and depth tolerance in units of the local depth slope
  public var sigmaNormal: Float = 64
  public var sigmaDepth: Float = 1
  /// Inverse squared albedo distance scale
  public var sigmaAlbedo: Float = 100
  /// Temporal: minimum weight of the new frame, and history length cap
  public var temporalAlpha: Float = 0.1
  public var maxHistory: Float = 32
  /// Weight of the new frame in temporal antialiasing
  public var taaAlpha: Float = 0.1
  /// Without temporal reuse, show the raw (antialiased) image at G-buffer edges
  public var edgeRaw = false

  /// The next camera jitter (pixels): a Halton (2, 3) sequence through the Gaussian pixel filter's inverse CDF,
  /// so temporal antialiasing converges to the posters' pixel filter
  public func nextJitter() -> SIMD2<Float> {
    jitterIndex = jitterIndex % 16 + 1
    func halton(_ i: Int, _ b: Int) -> Double {
      var f = 1.0, r = 0.0, i = i
      while i > 0 { f /= Double(b); r += f * Double(i % b); i /= b }
      return r
    }
    let n = filterTable.count
    return SIMD2(filterTable[min(n - 1, Int(halton(jitterIndex, 2) * Double(n)))],
                 filterTable[min(n - 1, Int(halton(jitterIndex, 3) * Double(n)))])
  }

  public init(renderer: Renderer) { self.renderer = renderer }

  /// Forget the history (e.g. after a jump)
  public func resetHistory() { previousCamera = nil }

  struct Params {
    var size: SIMD2<UInt32>
    var step: UInt32
    var scale: Float
    var sigmaNormal: Float
    var sigmaDepth: Float
    var sigmaAlbedo: Float
    var blend: Float
    var edgeRaw: UInt32
  }

  struct TemporalParams {
    var cam: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    var prev: (SIMD4<Float>, SIMD4<Float>, SIMD4<Float>, SIMD4<Float>)
    var jitter: SIMD2<Float>
    var prevJitter: SIMD2<Float>
    var size: SIMD2<UInt32>
    var alpha: Float
    var maxLength: Float
    var valid: UInt32
  }

  /// Denoise `acc` (whose G-buffer is `g`) into `out`, which then holds one sample's worth. `blend` mixes
  /// in that fraction of the raw image, to fade from denoised to unbiased as samples accumulate. With a
  /// camera, reuse the previous frame's result (temporal reprojection); `acc` should then be one fresh frame.
  public func encode(_ cb: MTLCommandBuffer, acc: Renderer.Accumulator, gbuffer g: GBuffer, out: Renderer.Accumulator,
                     blend: Float = 0, camera: Camera? = nil, jitter: SIMD2<Float> = .zero) {
    let n = acc.width * acc.height
    precondition(g.width == acc.width && g.height == acc.height && out.width == acc.width && out.height == acc.height)
    let device = renderer.device
    if count != n {
      ping = device.makeBuffer(length: 16 * n, options: .storageModePrivate)
      pong = device.makeBuffer(length: 16 * n, options: .storageModePrivate)
      history = nil
      taaHistory = nil
      count = n
      previousCamera = nil
    }
    var p = Params(size: SIMD2(UInt32(acc.width), UInt32(acc.height)), step: 1, scale: 1 / Float(max(1, acc.samples)),
                   sigmaNormal: sigmaNormal, sigmaDepth: sigmaDepth, sigmaAlbedo: sigmaAlbedo, blend: blend,
                   edgeRaw: camera == nil && edgeRaw ? 1 : 0)
    let enc = cb.makeComputeCommandEncoder()!
    let grid = MTLSize(width: acc.width, height: acc.height, depth: 1)
    let tg = MTLSize(width: 8, height: 8, depth: 1)
    func pass(_ pipeline: MTLComputePipelineState, _ input: MTLBuffer, _ output: MTLBuffer) {
      enc.setComputePipelineState(pipeline)
      enc.setBuffer(input, offset: 0, index: 0)
      enc.setBuffer(g.buffer, offset: 0, index: 1)
      enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 2)
      enc.setBuffer(output, offset: 0, index: 3)
      enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
    }
    var a = ping!, b = pong!
    pass(renderer.demodulatePipeline, acc.buffer, a)
    var t: TemporalParams? = nil
    if let camera {
      if history == nil {
        history = device.makeBuffer(length: 16 * n, options: .storageModePrivate)
        historyNext = device.makeBuffer(length: 16 * n, options: .storageModePrivate)
        historyG = device.makeBuffer(length: 32 * n, options: .storageModePrivate)
        taaHistory = device.makeBuffer(length: 16 * n, options: .storageModePrivate)
        taaNext = device.makeBuffer(length: 16 * n, options: .storageModePrivate)
      }
      let cur = renderer.cameraVectors(camera, width: acc.width, height: acc.height)
      let prev = previousCamera ?? cur
      t = TemporalParams(cam: (cur[0], cur[1], cur[2], cur[3]), prev: (prev[0], prev[1], prev[2], prev[3]),
                         jitter: jitter, prevJitter: previousJitter, size: p.size, alpha: temporalAlpha,
                         maxLength: maxHistory, valid: previousCamera == nil ? 0 : 1)
      enc.setComputePipelineState(renderer.temporalPipeline)
      enc.setBuffer(a, offset: 0, index: 0)
      enc.setBuffer(g.buffer, offset: 0, index: 1)
      enc.setBytes(&t!, length: MemoryLayout<TemporalParams>.stride, index: 2)
      enc.setBuffer(b, offset: 0, index: 3)
      enc.setBuffer(history, offset: 0, index: 4)
      enc.setBuffer(historyG, offset: 0, index: 5)
      enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
      swap(&a, &b)
      previousCamera = cur
      previousJitter = jitter
    }
    for i in 0..<iterations {
      p.step = 1 << i
      if i == 0 && camera != nil {
        // The first spatial pass becomes next frame's history
        pass(renderer.atrousPipeline, a, historyNext!)
        swap(&history, &historyNext)
        a = history!
      } else {
        // Write only to the scratch buffers, never over the history
        let target = a === ping! ? pong! : ping!
        pass(renderer.atrousPipeline, a, target)
        a = target
      }
    }
    enc.setBuffer(acc.buffer, offset: 0, index: 4)
    if var tp = t {
      // Remodulate to scratch, then temporal antialiasing into the output history
      let remod = a === ping! ? pong! : ping!
      pass(renderer.remodulatePipeline, a, remod)
      tp.alpha = taaAlpha
      // The TAA history is an image at pixel centers: reproject centers, ignoring the jitter
      tp.jitter = .zero
      tp.prevJitter = .zero
      enc.setComputePipelineState(renderer.taaPipeline)
      enc.setBuffer(remod, offset: 0, index: 0)
      enc.setBuffer(g.buffer, offset: 0, index: 1)
      enc.setBytes(&tp, length: MemoryLayout<TemporalParams>.stride, index: 2)
      enc.setBuffer(taaNext, offset: 0, index: 3)
      enc.setBuffer(taaHistory, offset: 0, index: 4)
      enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
      enc.endEncoding()
      swap(&taaHistory, &taaNext)
      let blit = cb.makeBlitCommandEncoder()!
      blit.copy(from: taaHistory!, sourceOffset: 0, to: out.buffer, destinationOffset: 0, size: 16 * n)
      blit.copy(from: g.buffer, sourceOffset: 0, to: historyG!, destinationOffset: 0, size: 32 * n)
      blit.endEncoding()
    } else {
      pass(renderer.remodulatePipeline, a, out.buffer)
      enc.endEncoding()
    }
    out.samples = 1
  }
}

public struct RenderError: Error, CustomStringConvertible {
  public var description: String
  public init(_ s: String) { description = s }
}
