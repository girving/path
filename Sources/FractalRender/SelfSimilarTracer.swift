// Ray tracing structures that exploit the self-similarity of the surfaces (see SelfSimilarLOD.swift and
// SelfSimilar.metal). Two families, both leaning on the hardware intersector for triangles:
//
//   hardware: two-level instancing over a cut of the state tree. Instances are baked blocks: single patches, or
//     several levels of a state's subtree in one mesh. A fixed cut trades memory (deeper blocks) for instance
//     count; a view dependent cut stops at a level of detail block once a subtree is a few pixels, so the
//     instance count is bounded at any depth.
//   software: the state graph walked in the compute kernel (Hart's object instancing), with K levels unrolled
//     per node, hardware intersection of each node's mesh in its local frame, optionally the top D levels in a
//     hardware instance structure, baked leaves of L levels, and footprint termination for unbounded depth.

import Foundation
import Metal
import simd
import FractalGeometry

public enum SelfSimilarStructure: Sendable {
  case hardware(CutParams)
  /// top: levels in a hardware instance structure. unroll: levels per node. leaf: nodes with at most this many
  /// levels are single meshes. tau > 0: footprint termination with level of detail blocks up to `blockClass`.
  /// surfel: with tau, subtrees of this level of detail class or below are single samples (no triangles)
  case software(top: Int, unroll: Int, leaf: Int, sphere: Bool, parentBox: Bool = false, tau: Double, blockClass: Int, extra: Int, stats: Bool = false,
                surfel: Int? = nil)
  /// Recursive re-tracing: per state, a two-level structure of `unroll` levels of patches plus a portal box per
  /// subtree below. stopTau > 0: stop at portals below that many ray footprints (surfel hit); the footprint
  /// grows by the pixel angle for camera rays and by diffuseSpread after a diffuse bounce. stats: count traces.
  case portal(unroll: Int, stopTau: Double, diffuseSpread: Double, stats: Bool)
}

struct SSUniforms {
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
  var lodEye = SIMD4<Float>.zero
  var lodScale: Float = 0
  var levels: UInt32 = 0
  var rootCount: UInt32 = 0
  var capRem: UInt32 = 0
  var top: UInt32 = 0
  var unroll: UInt32 = 1
  var blockClass: Int32 = -1
  var maxSmooth: UInt32 = 5
  var boundType: UInt32 = 0
  var leafLevels: UInt32 = 0
  var ownLods: UInt32 = 0
  var surfelClass: Int32 = -100
  var stopTau: Float = 0
  var pixelSpread: Float = 0
  var diffuseSpread: Float = 0
  var portalFront: UInt32 = 1
}

struct SSGeomInfo {
  var vertexOffset: UInt32, indexOffset: UInt32, triOffset: UInt32, pad: UInt32 = 0
}

struct SSNodeData {
  var subLo: (Float, Float, Float), childOffset: UInt32
  var subHi: (Float, Float, Float), childCount: UInt32
  var ownLo: (Float, Float, Float), ownMesh: UInt32
  var ownHi: (Float, Float, Float), blockMesh: UInt32
  var size: Float, portalDiag: Float = 0, pad: (UInt32, UInt32) = (0, 0)
}

struct SSChildData {
  var q: SIMD4<Float>
  var t: (Float, Float, Float), s: Float
  var center: (Float, Float, Float), radius: Float
  var rep: UInt32, hi: (Float, Float, Float) = (0, 0, 0)
  // The child's own node, inlined so traversal needs no further lookups: its state when the parent is exact, or
  // capped when the parent is capped (valid unless the child falls below the cap); .max when unknown
  var state: UInt32 = .max, childOffset: UInt32 = 0, childCount: UInt32 = 0, ownMesh: UInt32 = .max
  var ownLo: (Float, Float, Float) = (0, 0, 0), pad0: Float = 0
  var ownHi: (Float, Float, Float) = (0, 0, 0), pad1: Float = 0
}

private func f3(_ v: SIMD3<Double>) -> (Float, Float, Float) { (Float(v.x), Float(v.y), Float(v.z)) }

/// Mitsuba's fresnelDiffuseReflectance by numerical integration (as Render.swift)
private func ssFresnelDiffuseReflectance(_ eta: Double) -> Double {
  func fresnel(_ cosThetaI: Double) -> Double {
    let scale = cosThetaI > 0 ? 1 / eta : eta
    let cosThetaTSqr = 1 - (1 - cosThetaI * cosThetaI) * (scale * scale)
    if cosThetaTSqr <= 0 { return 1 }
    let ci = abs(cosThetaI), ct = cosThetaTSqr.squareRoot()
    let rs = (ci - eta * ct) / (ci + eta * ct), rp = (eta * ci - ct) / (eta * ci + ct)
    return 0.5 * (rs * rs + rp * rp)
  }
  let n = 100000
  var sum = 0.0
  for i in 0..<n {
    let mu = (Double(i) + 0.5) / Double(n)
    sum += 2 * fresnel(mu) * mu
  }
  return sum / Double(n)
}

/// Inverse CDF of Mitsuba's truncated Gaussian filter (as Render.swift)
private func ssGaussianFilterTable() -> [Float] {
  let stddev = 0.5, radius = 4 * stddev
  let alpha = -1 / (2 * stddev * stddev)
  func w(_ x: Double) -> Double { max(0, exp(alpha * x * x) - exp(alpha * radius * radius)) }
  let n = 100000
  var cdf = [0.0]
  for i in 0..<n { cdf.append(cdf.last! + w(-radius + (Double(i) + 0.5) / Double(n) * 2 * radius)) }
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

public final class SelfSimilarTracer: @unchecked Sendable {
  public let device: MTLDevice
  let queue: MTLCommandQueue
  let pipeline: MTLComputePipelineState
  public let system: SelfSimilarSystem
  public let structure: SelfSimilarStructure
  public var settings: RenderSettings
  public var seed: UInt32 = 0
  /// Shade first hits only (color times a headlight)
  public var primaryOnly = false
  /// Persistent threads with a single trace site (shader traversal only)
  public private(set) var persistent = false
  let workCounters: MTLBuffer

  var buffers: [MTLBuffer] = []  // Everything counted as memory
  var positions, normals, indices, triRep, geom, colors: MTLBuffer!
  var nodes, children, stateIndex, roots, leafMeshTable, surfels, tlasTable, statsBuffer: MTLBuffer?
  var stateAS: [MTLAccelerationStructure] = []
  var leafMesh: [MTLAccelerationStructure] = []
  var instanceAS: MTLAccelerationStructure!
  var env, envMarginal, envConditional, envPdf, filterTable: MTLBuffer!
  var uniformsBase = SSUniforms()

  // Statistics
  public private(set) var buildSeconds = 0.0
  public private(set) var instanceCount = 0
  public private(set) var blockCount = 0
  public private(set) var triangleCount = 0
  public private(set) var stateCount = 0
  public private(set) var cutDepth = 0
  public private(set) var geometryBytes = 0
  public private(set) var structureBytes = 0
  public var memoryBytes: Int { geometryBytes + structureBytes }

  /// `camera` and `width` set the level of detail for view dependent structures
  public init(system: SelfSimilarSystem, settings: RenderSettings, structure: SelfSimilarStructure,
              camera: Camera, width: Int) throws {
    guard let device = MTLCreateSystemDefaultDevice() else { throw RenderError("no Metal device") }
    self.device = device
    self.system = system
    self.settings = settings
    self.structure = structure
    queue = device.makeCommandQueue()!
    workCounters = device.makeBuffer(length: 4 * 4096, options: .storageModeShared)!
    let start = Date()
    let pixelAngle = 2 * tan(camera.fov * .pi / 360) / Double(width)

    // The blocks each structure needs, and its instances
    var keys: [BlockKey] = []
    var index = [BlockKey: UInt32]()
    func block(_ k: BlockKey) -> UInt32 {
      if let i = index[k] { return i }
      index[k] = UInt32(keys.count)
      keys.append(k)
      return index[k]!
    }
    var entries: [UInt32] = []  // Software: block of each primitive structure slot
    var instances: [(block: UInt32, transform: Mat4)] = []
    var u = SSUniforms()
    u.pixelSpread = Float(pixelAngle)
    var macros: [String: NSObject] = [:]
    var nodeData: [SSNodeData] = [], childData: [SSChildData] = [], rootData: [SSChildData] = []
    var boundOwnMeshes = false  // Replace own-mesh boxes by the bounds of the baked meshes
    var tables: SelfSimilarSystem.Tables? = nil
    var surfelData: [SIMD4<Float>] = [.zero, .zero, .zero]
    // Portals: instances of each state's structure (user ID, with the top bit for portals)
    var stateInstances: [[(block: UInt32, transform: Mat4, user: UInt32)]] = []
    let cubeKey = BlockKey(rep: -1, rem: 0, schedule: [])
    let S = system.maxSmooth
    func childRecord(_ rep: Int32, _ T: Mat4, center: SIMD3<Double>, radius: Double) -> SSChildData {
      let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2, c3 = T.columns.3
      let s = simd_length(SIMD3(c0.x, c0.y, c0.z))
      let R = simd_double3x3(SIMD3(c0.x, c0.y, c0.z) / s, SIMD3(c1.x, c1.y, c1.z) / s, SIMD3(c2.x, c2.y, c2.z) / s)
      let q = simd_quatd(R)
      let c = R * center * s + SIMD3(c3.x, c3.y, c3.z)
      return SSChildData(q: SIMD4(Float(q.imag.x), Float(q.imag.y), Float(q.imag.z), Float(q.real)),
                         t: f3(SIMD3(c3.x, c3.y, c3.z)), s: Float(s), center: f3(c), radius: Float(s * radius),
                         rep: UInt32(rep))
    }
    switch structure {
    case .hardware(var p):
      p.eye = camera.origin
      p.pixelAngle = pixelAngle
      if ProcessInfo.processInfo.environment["SS_NO_SHADOW_LOD"] == nil {
        p.sun = settings.sunSky.sunLightDirection
      }
      let cut = system.cut(p)
      keys = cut.keys
      instances = cut.instances.map { (UInt32($0.block), $0.transform) }
      cutDepth = cut.deepest
      log("  cut: \(cut.instances.count) instances, \(cut.shadowTightened) nodes tightened by their shadow")
    case .portal(let K, let stopTau, let diffuseSpread, let stats):
      var t = system.tables(unroll: K, leaf: 0)
      let cap = t.capRem
      // States a child of `s` can be: exactly rem - K, or for a capped parent anything from cap - K up
      func candidates(_ s: SelfSimilarSystem.State, _ rep: Int32) -> [Int] {
        let range = s.rem == cap ? Array((cap - K)...cap) : [s.rem - K]
        return range.compactMap { m in
          let i = t.index[Int(rep) * (cap + 1) + m]
          return i >= 0 ? Int(i) : nil
        }
      }
      func childBox(_ s: SelfSimilarSystem.State, _ rep: Int32) -> (SIMD3<Double>, SIMD3<Double>) {
        var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
        for i in candidates(s, rep) {
          lo = simd_min(lo, t.states[i].lo)
          hi = simd_max(hi, t.states[i].hi)
        }
        return (lo, hi)
      }
      // Nest the boxes: each state's box contains its portals' boxes (a fixed point, contracting over K levels)
      for _ in 0..<100 {
        var growth = 0.0
        for i in t.states.indices {
          let s = t.states[i]
          var lo = s.lo, hi = s.hi
          for ch in s.children {
            let (clo, chi) = childBox(s, ch.rep)
            for k in 0..<8 {
              let c = SIMD4(k & 1 == 0 ? clo.x : chi.x, k & 2 == 0 ? clo.y : chi.y, k & 4 == 0 ? clo.z : chi.z, 1)
              let x = ch.transform * c
              lo = simd_min(lo, SIMD3(x.x, x.y, x.z))
              hi = simd_max(hi, SIMD3(x.x, x.y, x.z))
            }
          }
          growth = max(growth, simd_reduce_max(simd_max(s.lo - lo, hi - s.hi)) / simd_length(hi - lo))
          t.states[i].lo = lo
          t.states[i].hi = hi
        }
        if growth < 1e-7 { break }
      }
      for i in t.states.indices {
        let pad = SIMD3<Double>(repeating: 1e-5 * simd_length(t.states[i].hi - t.states[i].lo))
        t.states[i].lo -= pad
        t.states[i].hi += pad
      }
      tables = t
      let cube = block(cubeKey)
      for s in t.states {
        let r = Int(s.rep)
        nodeData.append(SSNodeData(subLo: f3(s.lo), childOffset: UInt32(childData.count),
                                   subHi: f3(s.hi), childCount: UInt32(s.children.count),
                                   ownLo: f3(s.lo), ownMesh: .max, ownHi: f3(s.hi), blockMesh: .max,
                                   size: Float(system.edge[r])))
        var diag = 0.0
        for ch in s.children {
          let (lo, hi) = childBox(s, ch.rep)
          diag = max(diag, simd_length(ch.transform.columns.0) * simd_length(hi - lo))
        }
        nodeData[nodeData.count - 1].portalDiag = Float(1.001 * diag)
        var list: [(block: UInt32, transform: Mat4, user: UInt32)] = []
        system.descend(s.rep, rem: s.rem, depth: K) { rep, T, _, _ in
          let b = block(BlockKey(rep: rep, rem: 0, schedule: [Int8(S)]))
          list.append((b, T, b))
        }
        for (i, ch) in s.children.enumerated() {
          let (lo, hi) = childBox(s, ch.rep)
          var c = childRecord(ch.rep, ch.transform, center: .zero, radius: 0)
          c.center = f3(lo)
          c.hi = f3(hi)
          childData.append(c)
          // Unit cube to the child's box, then to this state's frame
          let e = hi - lo
          let B = Mat4(columns: (SIMD4(e.x, 0, 0, 0), SIMD4(0, e.y, 0, 0), SIMD4(0, 0, e.z, 0), SIMD4(lo, 1)))
          list.append((cube, ch.transform * B, 0x8000_0000 | UInt32(i)))
        }
        stateInstances.append(list)
      }
      for r in t.roots { rootData.append(childRecord(r.rep, system.ground * r.transform, center: .zero, radius: 0)) }
      u.levels = UInt32(system.levels)
      u.rootCount = UInt32(rootData.count)
      log("  portal: \(rootData.count) roots, \(t.states.count) states")
      u.capRem = UInt32(cap)
      u.unroll = UInt32(K)
      u.maxSmooth = UInt32(S)
      u.stopTau = Float(stopTau)
      u.diffuseSpread = Float(diffuseSpread)
      if stopTau > 0 {
        surfelData = SelfSimilarTracer.surfels(system, t, colors: patchColors(count: system.repCount, seed: settings.colorSeed))
      }
      macros["SS_SOFTWARE"] = NSNumber(value: 1)
      macros["SS_PORTAL"] = NSNumber(value: 1)
      if stats { macros["SS_STATS"] = NSNumber(value: 1) }
      for flag in ["SS_NO_ORIGIN", "SS_NO_CULL", "SS_ANY_ALL"] where ProcessInfo.processInfo.environment[flag] != nil {
        macros[flag] = NSNumber(value: 1)
      }
      let fan = Int(pow(Double(system.branching), Double(K)))
      // Frames nest one per K levels; frames holding the origin push every portal that contains it
      macros["SS_STACK"] = NSNumber(value: ProcessInfo.processInfo.environment["SS_STACK"].flatMap { Int($0) } ?? min(64, 24 + fan / 16))
      stateCount = t.states.count
    case .software(let top, let K, let leaf, let sphere, let parentBox, let tau, let blockClass, let extra, let stats, let surfel):
      precondition(top % K == 0, "top must be a multiple of unroll")
      let lod = tau > 0
      let classes = lod && blockClass >= 0 ? (0...blockClass).map { system.classSchedule($0, extra: extra) } : []
      let t = system.tables(unroll: K, leaf: max(leaf, classes.map(\.count).max() ?? 0))
      tables = t
      let cap = t.capRem
      for s in t.states {
        let capped = s.rem == cap
        // A child's state: exact below the cap, and capped under a capped parent (which the shader only trusts
        // when the child's depth is still at or beyond the cap)
        func childState(_ rep: Int32) -> UInt32 {
          let m = capped ? cap : s.rem - K
          guard m >= 0 else { return .max }
          let i = t.index[Int(rep) * (cap + 1) + m]
          return i >= 0 ? UInt32(i) : .max
        }
        // Levels this state can sit at, to skip meshes that the top structure always covers
        let lowest = system.unbounded ? 1 << 40 : system.levels - 1 - s.rem
        var own = UInt32.max, blk = UInt32.max
        if lowest + K > top {
          own = UInt32(entries.count)
          if lod && K == 1 {
            for sm in 0...S { entries.append(block(BlockKey(rep: s.rep, rem: 0, schedule: [Int8(sm)]))) }
          } else {
            let n = !capped && !lod && s.rem < leaf ? s.rem + 1 : min(K, s.rem + 1)
            entries.append(block(system.key(rep: s.rep, rem: s.rem, schedule: [Int8](repeating: Int8(S), count: n))))
          }
          if capped && !classes.isEmpty {
            blk = UInt32(entries.count)
            for c in classes { entries.append(block(system.key(rep: s.rep, rem: s.rem, schedule: c))) }
          }
        }
        let r = Int(s.rep)
        // The node's mesh box: a block of K levels (or a leaf) is bounded by the subtree box
        let single = K == 1 && (lod || s.rem >= leaf || capped)
        nodeData.append(SSNodeData(subLo: f3(s.lo), childOffset: UInt32(childData.count),
                                   subHi: f3(s.hi), childCount: UInt32(s.children.count),
                                   ownLo: f3(single ? system.ownLo[r] : s.lo), ownMesh: own,
                                   ownHi: f3(single ? system.ownHi[r] : s.hi), blockMesh: blk,
                                   size: Float(system.edge[r])))
        for ch in s.children {
          if parentBox {
            // The child's subtree box in this state's frame, from its points: the states it can be are exactly
            // rem - K, or for a capped parent anything from cap - K up
            let range = capped ? Array(max(0, cap - K)...cap) : [s.rem - K]
            var lo = SIMD3<Double>(repeating: .infinity), hi = -lo
            let depth = max(1, Int((log(64.0) / log(Double(system.branching))).rounded()))
            for m in range where m >= 0 && t.index[Int(ch.rep) * (cap + 1) + m] >= 0 {
              let (l, h) = system.subtreeBox(ch.rep, rem: m, ch.transform, depth: depth)
              lo = simd_min(lo, l)
              hi = simd_max(hi, h)
            }
            let pad = SIMD3<Double>(repeating: 1e-6 * simd_length(hi - lo))
            var c = childRecord(ch.rep, ch.transform, center: .zero, radius: 0)
            c.center = f3(lo - pad)
            c.hi = f3(hi + pad)
            c.state = childState(ch.rep)
            childData.append(c)
            continue
          }
          // Sphere of the child at its largest (capped) state
          var radius = 0.0, center = SIMD3<Double>.zero
          for m in stride(from: cap, through: 0, by: -1) {
            let i = t.index[Int(ch.rep) * (cap + 1) + m]
            if i >= 0 {
              // Enclose every state of this rep the child could be
              let st = t.states[Int(i)]
              if radius == 0 {
                center = st.center
                radius = st.radius
              } else {
                radius = max(radius, simd_length(st.center - center) + st.radius)
              }
            }
          }
          var c = childRecord(ch.rep, ch.transform, center: center, radius: radius)
          c.state = childState(ch.rep)
          childData.append(c)
        }
      }
      for r in t.roots {
        var c = childRecord(r.rep, system.ground * r.transform, center: .zero, radius: 0)
        let i = t.index[Int(r.rep) * (cap + 1) + min(system.rootRem, cap)]
        if i >= 0 { c.state = UInt32(i) }
        rootData.append(c)
      }
      boundOwnMeshes = !lod
      // Top levels as patch instances
      if top > 0 {
        for r in t.roots {
          system.descend(r.rep, rem: system.rootRem, depth: top, system.ground * r.transform) { rep, T, _, _ in
            let b = block(BlockKey(rep: rep, rem: 0, schedule: [Int8(S)]))
            var e = entries.firstIndex(of: b)
            if e == nil {
              e = entries.count
              entries.append(b)
            }
            instances.append((UInt32(e!), T))
          }
        }
      }
      u.lodEye = SIMD4(SIMD3<Float>(camera.origin), 0)
      u.lodScale = lod ? Float(1 / (pixelAngle * tau)) : 0
      u.levels = UInt32(system.levels)
      u.rootCount = UInt32(rootData.count)
      log("  portal: \(rootData.count) roots, \(t.states.count) states")
      u.capRem = UInt32(cap)
      u.top = UInt32(top)
      u.unroll = UInt32(K)
      u.blockClass = Int32(classes.count - 1)
      u.maxSmooth = UInt32(S)
      u.boundType = parentBox ? 2 : sphere ? 1 : 0
      u.leafLevels = UInt32(leaf)
      u.ownLods = lod && K == 1 ? 1 : 0
      if lod, let surfel {
        u.surfelClass = Int32(surfel)
        surfelData = SelfSimilarTracer.surfels(system, t, colors: patchColors(count: system.repCount, seed: settings.colorSeed))
      }
      let fan = Int(pow(Double(system.branching), Double(K)))
      let depth = system.unbounded || lod ? 48 : (system.levels + K - 1) / K
      macros["SS_SOFTWARE"] = NSNumber(value: 1)
      if stats { macros["SS_STATS"] = NSNumber(value: 1) }
      // Experiments: SS_MACROS="NAME=value,FLAG" adds preprocessor definitions
      for item in (ProcessInfo.processInfo.environment["SS_MACROS"] ?? "").split(separator: ",") {
        let kv = item.split(separator: "=", maxSplits: 1)
        macros[String(kv[0])] = NSNumber(value: kv.count > 1 ? Int(kv[1]) ?? 1 : 1)
      }
      if parentBox && !lod {
        if ProcessInfo.processInfo.environment["SS_PERSISTENT"] != nil {
          macros["SS_PERSISTENT"] = NSNumber(value: 1)
          if let r = ProcessInfo.processInfo.environment["SS_REFILL"].flatMap({ Int($0) }) {
            macros["SS_REFILL"] = NSNumber(value: r)
          }
          persistent = true
        }
        macros["SS_COMPACT"] = NSNumber(value: 1)
        if ProcessInfo.processInfo.environment["SS_LITE"] != nil {
          precondition(fan <= 8 && childData.count < 1 << 24, "stackless traversal needs at most 8 children per node")
          macros["SS_LITE"] = NSNumber(value: 1)
          if let b = ProcessInfo.processInfo.environment["SS_LEAFBATCH"].flatMap({ Int($0) }) {
            macros["SS_LEAFBATCH"] = NSNumber(value: b)
          }
          // Experiment: child boxes in threadgroup memory when they fit
          if ProcessInfo.processInfo.environment["SS_TGBOX"] != nil && persistent && childData.count * 32 <= 32768 {
            macros["SS_TGBOX"] = NSNumber(value: childData.count)
          }
        }
        macros["SS_FRAMES"] = NSNumber(value: min(64, depth + 2))
      }
      macros["SS_STACK"] = NSNumber(value: min(512, max(Int(ProcessInfo.processInfo.environment["SS_MINSTACK"] ?? "") ?? 64, depth * (fan - 1) + rootData.count + 1)))
      if ProcessInfo.processInfo.environment["SS_SORT_ANY"] != nil { macros["SS_SORT_ANY"] = NSNumber(value: 1) }
      stateCount = t.states.count
    }
    let software = tables != nil
    if !software || !stateInstances.isEmpty { entries = (0..<UInt32(keys.count)).map { $0 } }

    // Shaders
    guard let url = Bundle.module.url(forResource: "SelfSimilar", withExtension: "metal") else {
      throw RenderError("missing SelfSimilar.metal")
    }
    let options = MTLCompileOptions()
    options.mathMode = .fast
    options.preprocessorMacros = macros
    let library = try device.makeLibrary(source: String(contentsOf: url, encoding: .utf8), options: options)
    pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: persistent ? "pathTracePersistent" : "pathTrace")!)
    log("  pathTrace: max \(pipeline.maxTotalThreadsPerThreadgroup) threads per group, simd width \(pipeline.threadExecutionWidth)")

    // Bake blocks
    let n = keys.count
    let baked = UnsafeMutableBufferPointer<BakedMesh>.allocate(capacity: n)
    baked.initialize(repeating: BakedMesh())
    defer { baked.deinitialize(); baked.deallocate() }
    let allKeys = keys
    DispatchQueue.concurrentPerform(iterations: n) { i in
      if allKeys[i] == cubeKey {
        // Unit cube, counter-clockwise seen from outside
        var m = BakedMesh()
        for k in 0..<8 { m.positions += [Float(k & 1), Float(k >> 1 & 1), Float(k >> 2 & 1)] }
        m.normals = m.positions
        m.indices = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]
        m.triRep = [UInt16](repeating: 0, count: 12)
        baked[i] = m
      } else {
        baked[i] = system.bake(allKeys[i])
      }
    }
    var vo = [Int](), io = [Int]()
    var nv = 0, ni = 0
    for m in baked {
      vo.append(nv)
      io.append(ni)
      nv += m.positions.count / 3
      ni += m.indices.count
    }
    triangleCount = ni / 3
    blockCount = n
    func make(_ length: Int) -> MTLBuffer {
      let b = device.makeBuffer(length: max(16, length), options: .storageModeShared)!
      buffers.append(b)
      return b
    }
    func make<T>(_ a: [T]) -> MTLBuffer {
      let b = make(a.count * MemoryLayout<T>.stride)
      a.withUnsafeBytes { if $0.count > 0 { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
      return b
    }
    positions = make(nv * 12)
    normals = make(nv * 12)
    indices = make(ni * 4)
    triRep = make(ni / 3 * 2)
    for (i, m) in baked.enumerated() {
      m.positions.withUnsafeBytes { positions.contents().advanced(by: vo[i] * 12).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
      m.normals.withUnsafeBytes { normals.contents().advanced(by: vo[i] * 12).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
      m.indices.withUnsafeBytes { indices.contents().advanced(by: io[i] * 4).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
      m.triRep.withUnsafeBytes { triRep.contents().advanced(by: io[i] / 3 * 2).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
    }
    geom = make(entries.map { e in
      SSGeomInfo(vertexOffset: UInt32(vo[Int(e)]), indexOffset: UInt32(io[Int(e)]), triOffset: UInt32(io[Int(e)] / 3))
    })
    let palette = patchColors(count: system.repCount, seed: settings.colorSeed)
    colors = make(palette.map { SIMD4<Float>(Float($0.x), Float($0.y), Float($0.z), 1) })

    // Primitive structures, a few hundred MB of scratch at a time
    var pending: [(MTLAccelerationStructure, MTLPrimitiveAccelerationStructureDescriptor, Int)] = []
    var scratchTotal = 0
    func flush() throws {
      if pending.isEmpty { return }
      let scratch = device.makeBuffer(length: max(scratchTotal, 16), options: .storageModePrivate)!
      let cb = queue.makeCommandBuffer()!
      let enc = cb.makeAccelerationStructureCommandEncoder()!
      var offset = 0
      for (a, d, size) in pending {
        enc.build(accelerationStructure: a, descriptor: d, scratchBuffer: scratch, scratchBufferOffset: offset)
        offset += size
      }
      enc.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      if let e = cb.error { throw e }
      pending = []
      scratchTotal = 0
    }
    for i in 0..<n {
      let g = MTLAccelerationStructureTriangleGeometryDescriptor()
      g.vertexBuffer = positions
      g.vertexBufferOffset = vo[i] * 12
      g.vertexStride = 12
      g.vertexFormat = .float3
      g.indexBuffer = indices
      g.indexBufferOffset = io[i] * 4
      g.indexType = .uint32
      g.triangleCount = baked[i].triangles
      g.opaque = true
      let d = MTLPrimitiveAccelerationStructureDescriptor()
      d.geometryDescriptors = [g]
      let sizes = device.accelerationStructureSizes(descriptor: d)
      let a = device.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
      leafMesh.append(a)
      let size = (sizes.buildScratchBufferSize + 255) / 256 * 256
      pending.append((a, d, size))
      scratchTotal += size
      if scratchTotal > 256 << 20 { try flush() }
    }
    try flush()

    // Instance structures: the main one (a single unused instance when it holds nothing), and one per state
    // for portals
    func buildInstances(_ list: [(block: UInt32, transform: Mat4, user: UInt32)]) throws -> MTLAccelerationStructure {
      let stride = MemoryLayout<MTLAccelerationStructureUserIDInstanceDescriptor>.stride
      let instanceBuffer = device.makeBuffer(length: list.count * stride, options: .storageModeShared)!
      let inst = instanceBuffer.contents().bindMemory(to: MTLAccelerationStructureUserIDInstanceDescriptor.self,
                                                      capacity: list.count)
      for (k, x) in list.enumerated() {
        let M = x.transform
        var d = MTLAccelerationStructureUserIDInstanceDescriptor()
        d.transformationMatrix = MTLPackedFloat4x3(columns: (
          MTLPackedFloat3Make(Float(M.columns.0.x), Float(M.columns.0.y), Float(M.columns.0.z)),
          MTLPackedFloat3Make(Float(M.columns.1.x), Float(M.columns.1.y), Float(M.columns.1.z)),
          MTLPackedFloat3Make(Float(M.columns.2.x), Float(M.columns.2.y), Float(M.columns.2.z)),
          MTLPackedFloat3Make(Float(M.columns.3.x), Float(M.columns.3.y), Float(M.columns.3.z))))
        // Portals show front faces only (the shader culls back faces); geometry is never culled
        d.options = x.user & 0x8000_0000 != 0 ? [.opaque]
          : [.opaque, .disableTriangleCulling]
        d.mask = x.user & 0x8000_0000 != 0 ? 2 : 1
        d.intersectionFunctionTableOffset = 0
        d.accelerationStructureIndex = entries[Int(x.block)]
        d.userID = x.user
        inst[k] = d
      }
      let id = MTLInstanceAccelerationStructureDescriptor()
      id.instanceDescriptorType = .userID
      id.instancedAccelerationStructures = leafMesh
      id.instanceCount = list.count
      id.instanceDescriptorBuffer = instanceBuffer
      let isizes = device.accelerationStructureSizes(descriptor: id)
      let a = device.makeAccelerationStructure(size: isizes.accelerationStructureSize)!
      let iscratch = device.makeBuffer(length: isizes.buildScratchBufferSize, options: .storageModePrivate)!
      let cb = queue.makeCommandBuffer()!
      let enc = cb.makeAccelerationStructureCommandEncoder()!
      enc.build(accelerationStructure: a, descriptor: id, scratchBuffer: iscratch, scratchBufferOffset: 0)
      enc.endEncoding()
      cb.commit()
      pendingBuilds.append(cb)
      if pendingBuilds.count >= 16 {
        for cb in pendingBuilds { cb.waitUntilCompleted() }
        pendingBuilds = []
      }
      return a
    }
    var pendingBuilds: [MTLCommandBuffer] = []
    if instances.isEmpty { instances = [(0, matrix_identity_double4x4)] }
    instanceCount = instances.count + stateInstances.reduce(0) { $0 + $1.count }
    instanceAS = try buildInstances(instances.map { ($0.block, $0.transform, $0.block) })
    for list in stateInstances { stateAS.append(try buildInstances(list)) }
    for cb in pendingBuilds {
      cb.waitUntilCompleted()
      if let e = cb.error { throw e }
    }

    if let t = tables {
      // A node's own mesh (K levels of patches, or a leaf subtree) is much smaller than its subtree box, which
      // bounded it before baking: rays that enter a loose box make a hardware query that misses
      if boundOwnMeshes {
        for i in nodeData.indices where nodeData[i].ownMesh != .max {
          let m = baked[Int(entries[Int(nodeData[i].ownMesh)])]
          guard m.positions.count >= 3 else { continue }
          var lo = SIMD3<Float>(repeating: .infinity), hi = -lo
          for v in stride(from: 0, to: m.positions.count, by: 3) {
            let p = SIMD3(m.positions[v], m.positions[v + 1], m.positions[v + 2])
            lo = simd_min(lo, p)
            hi = simd_max(hi, p)
          }
          let pad = 1e-6 * simd_length(hi - lo)
          nodeData[i].ownLo = (lo.x - pad, lo.y - pad, lo.z - pad)
          nodeData[i].ownHi = (hi.x + pad, hi.y + pad, hi.z + pad)
        }
      }
      // Inline each record's node
      func inline(_ c: inout SSChildData) {
        guard c.state != .max else { return }
        let n = nodeData[Int(c.state)]
        c.childOffset = n.childOffset
        c.childCount = n.childCount
        c.ownMesh = n.ownMesh
        c.ownLo = n.ownLo
        c.ownHi = n.ownHi
      }
      for i in childData.indices { inline(&childData[i]) }
      for i in rootData.indices { inline(&rootData[i]) }
      nodes = make(nodeData)
      children = make(childData)
      stateIndex = make(t.index.map { UInt32(bitPattern: $0) })
      roots = make(rootData)
      leafMeshTable = make(entries.map { leafMesh[Int($0)].gpuResourceID })
      surfels = make(surfelData)
      if !stateAS.isEmpty { tlasTable = make(stateAS.map { $0.gpuResourceID }) }
      statsBuffer = device.makeBuffer(length: 4 * 256, options: .storageModeShared)!
      memset(statsBuffer!.contents(), 0, 4 * 256)
    }
    geometryBytes = buffers.reduce(0) { $0 + $1.length }
    structureBytes = leafMesh.reduce(0) { $0 + $1.size } + instanceAS.size + stateAS.reduce(0) { $0 + $1.size }
    buildSeconds = Date().timeIntervalSince(start)

    let table = ssGaussianFilterTable()
    filterTable = device.makeBuffer(bytes: table, length: table.count * 4, options: .storageModeShared)!
    uniformsBase = u
    updateLighting()
  }

  /// Shader traversal statistics since the last call (needs stats): per ray, nodes visited (mean, 99th
  /// percentile), child boxes tested, children pushed, leaf hardware calls
  public func traversalStats() -> (nodes: Double, p99: Int, tests: Double, pushes: Double, leaf: Double,
                                   simdEfficiency: Double, activeLanes: Double, rays: Double) {
    guard let b = statsBuffer else { return (0, 0, 0, 0, 0, 0, 0, 0) }
    let p = b.contents().bindMemory(to: UInt32.self, capacity: 256)
    let rays = max(1, Double(p[0]))
    var acc = 0.0, p99 = 0
    for i in 0..<248 {
      acc += Double(p[8 + i])
      if acc >= 0.99 * rays { p99 = 4 * i; break }
    }
    let r = (Double(p[1]) / rays, p99, Double(p[2]) / rays, Double(p[3]) / rays, Double(p[4]) / rays,
             Double(p[1]) / max(1, Double(p[5])), Double(p[6]) / max(1, Double(p[7])), rays)
    memset(b.contents(), 0, 4 * 256)
    return r
  }

  /// Portal statistics since the last call (needs stats: true): traces per ray (mean, 99th percentile), portal
  /// descents per ray, and the fraction of descents that found nothing
  public func portalStats() -> (mean: Double, p99: Int, descents: Double, wasted: Double) {
    guard let b = statsBuffer else { return (0, 0, 0, 0) }
    let p = b.contents().bindMemory(to: UInt32.self, capacity: 130)
    let hist = (0..<128).map { Double(p[$0]) }
    let rays = max(1, hist.reduce(0, +))
    var acc = 0.0, p99 = 0
    for (i, h) in hist.enumerated() {
      acc += h
      if acc >= 0.99 * rays { p99 = i; break }
    }
    let mean = hist.enumerated().reduce(0.0) { $0 + Double($1.offset) * $1.element } / rays
    let result = (mean, p99, Double(p[128]) / rays, Double(p[129]) / max(1, Double(p[128])))
    memset(b.contents(), 0, 4 * 130)
    return result
  }

  /// Per state: second moment of area-weighted normals, area and mean color of the subtree a few levels down
  static func surfels(_ system: SelfSimilarSystem, _ t: SelfSimilarSystem.Tables, colors: [SIMD3<Double>]) -> [SIMD4<Float>] {
    let depth = max(1, Int((log(64.0) / log(Double(system.branching))).rounded()))
    let lod = min(1, system.maxSmooth)
    let n = t.states.count
    let out = UnsafeMutableBufferPointer<SIMD4<Float>>.allocate(capacity: 3 * n)
    defer { out.deallocate() }
    DispatchQueue.concurrentPerform(iterations: n) { i in
      var M = simd_double3x3(0), area = 0.0, color = SIMD3<Double>.zero
      system.descend(t.states[i].rep, rem: t.states[i].rem, depth: depth) { rep, T, _, _ in
        let c0 = T.columns.0, c1 = T.columns.1, c2 = T.columns.2
        let A = simd_double3x3(SIMD3(c0.x, c0.y, c0.z), SIMD3(c1.x, c1.y, c1.z), SIMD3(c2.x, c2.y, c2.z))
        let g = system.lods[Int(rep)][lod]
        for tri in g.tris {
          let a = A * g.positions[Int(tri.x)], b = A * g.positions[Int(tri.y)], c = A * g.positions[Int(tri.z)]
          let v = 0.5 * simd_cross(b - a, c - a)
          let w = simd_length(v)
          if w <= 0 { continue }
          let nn = v / w
          M += w * simd_double3x3(nn * nn.x, nn * nn.y, nn * nn.z)
          area += w
          color += w * colors[Int(rep)]
        }
      }
      color /= max(area, 1e-30)
      out[3 * i] = SIMD4(Float(M[0][0]), Float(M[1][0]), Float(M[2][0]), Float(M[1][1]))
      out[3 * i + 1] = SIMD4(Float(M[2][1]), Float(M[2][2]), Float(area), 0)
      out[3 * i + 2] = SIMD4(Float(color.x), Float(color.y), Float(color.z), 1)
    }
    return Array(out)
  }

  /// Bake the sky and its sampling distribution, and the sun (as Renderer.updateLighting)
  func updateLighting() {
    let s = settings.sunSky
    let (w, h, texels) = s.environmentMap()
    var data = [SIMD4<Float>](), weights = [Double]()
    for y in 0..<h {
      let sinTheta = sin((Double(y) + 0.5) * .pi / Double(h))
      for x in 0..<w {
        let t = texels[y * w + x] * settings.skyTint
        data.append(SIMD4(Float(t.x), Float(t.y), Float(t.z), 0))
        let c = texels[y * w + x]
        weights.append(max(0, 0.212671 * c.x + 0.715160 * c.y + 0.072169 * c.z) * sinTheta)
      }
    }
    let total = weights.reduce(0, +)
    var marginal: [Float] = [0], conditional: [Float] = [], pdf: [Float] = []
    var acc = 0.0
    for y in 0..<h {
      let row = weights[(y * w)..<((y + 1) * w)]
      let rowSum = row.reduce(0, +)
      acc += rowSum
      marginal.append(Float(acc / total))
      var c = 0.0
      conditional.append(0)
      for v in row {
        c += v
        conditional.append(Float(rowSum > 0 ? c / rowSum : 0))
      }
      for v in row { pdf.append(Float(v / total * Double(w * h) / (2 * .pi * .pi))) }
    }
    env = device.makeBuffer(bytes: data, length: data.count * 16, options: .storageModeShared)!
    envMarginal = device.makeBuffer(bytes: marginal, length: marginal.count * 4, options: .storageModeShared)!
    envConditional = device.makeBuffer(bytes: conditional, length: conditional.count * 4, options: .storageModeShared)!
    envPdf = device.makeBuffer(bytes: pdf, length: pdf.count * 4, options: .storageModeShared)!
    let sun = s.sunLightDirection, irr = s.sunIrradiance * settings.sunTint
    uniformsBase.sunDir = SIMD4(Float(sun.x), Float(sun.y), Float(sun.z), 0)
    uniformsBase.sunIrradiance = SIMD4(Float(irr.x), Float(irr.y), Float(irr.z), 0)
    uniformsBase.goldEta = SIMD4(SIMD3<Float>(settings.goldEta), 0)
    uniformsBase.goldK = SIMD4(SIMD3<Float>(settings.goldK), 0)
    uniformsBase.envWidth = UInt32(w)
    uniformsBase.envHeight = UInt32(h)
    uniformsBase.maxDepth = UInt32(settings.maxDepth)
    uniformsBase.material = settings.material == .gold ? 1 : 0
    uniformsBase.groundDiffuse = Float(settings.groundDiffuse)
    let eta = settings.plasticIntIOR / settings.plasticExtIOR
    uniformsBase.plasticEta = Float(eta)
    uniformsBase.plasticFdrInt = Float(ssFresnelDiffuseReflectance(1 / eta))
    uniformsBase.plasticSpecularWeight = Float(1.0 / (settings.groundDiffuse + 1.0))
  }

  /// Render an image; returns it with the seconds spent
  public func render(camera: Camera, width: Int, height: Int, samples: Int) -> (image: FloatImage, seconds: Double) {
    let accum = device.makeBuffer(length: width * height * 16, options: .storageModeShared)!
    memset(accum.contents(), 0, width * height * 16)
    var u = uniformsBase
    let f = simd_normalize(camera.target - camera.origin)
    let r = simd_normalize(simd_cross(f, camera.up))
    let up = simd_cross(r, f)
    let tanX = tan(camera.fov * .pi / 360)
    let tanY = tanX * Double(height) / Double(width)
    u.camOrigin = SIMD4(SIMD3<Float>(camera.origin), 0)
    u.camForward = SIMD4(SIMD3<Float>(f), 0)
    u.camRight = SIMD4(SIMD3<Float>(r * tanX), 0)
    u.camUp = SIMD4(SIMD3<Float>(up * tanY), 0)
    u.fullSize = SIMD2(UInt32(width), UInt32(height))
    u.size = u.fullSize
    u.seed = seed
    if primaryOnly { u.flags |= 8 }
    let perBatch = max(1, min(samples, 50_000_000 / max(1, width * height)))
    let start = Date()
    var inFlight: [MTLCommandBuffer] = []
    var done = 0, batchIndex = 0
    // Profiling: SS_CAPTURE=<file>.gputrace records the first batch for Xcode (run with METAL_CAPTURE_ENABLED=1)
    let capturePath = ProcessInfo.processInfo.environment["SS_CAPTURE"]
    while done < samples {
      let n = min(perBatch, samples - done)
      u.sampleStart = UInt32(done)
      u.samples = UInt32(n)
      let capturing = capturePath != nil && batchIndex == 0
      if capturing, let capturePath {
        let d = MTLCaptureDescriptor()
        d.captureObject = queue
        d.destination = .gpuTraceDocument
        d.outputURL = URL(fileURLWithPath: capturePath)
        do { try MTLCaptureManager.shared().startCapture(with: d) } catch { log("  capture failed: \(error)") }
      }
      let cb = queue.makeCommandBuffer()!
      let enc = cb.makeComputeCommandEncoder()!
      enc.setComputePipelineState(pipeline)
      enc.setBytes(&u, length: MemoryLayout<SSUniforms>.stride, index: 0)
      enc.setAccelerationStructure(instanceAS, bufferIndex: 1)
      enc.setBuffer(positions, offset: 0, index: 2)
      enc.setBuffer(normals, offset: 0, index: 3)
      enc.setBuffer(indices, offset: 0, index: 4)
      enc.setBuffer(geom, offset: 0, index: 5)
      enc.setBuffer(env, offset: 0, index: 6)
      enc.setBuffer(envMarginal, offset: 0, index: 7)
      enc.setBuffer(envConditional, offset: 0, index: 8)
      enc.setBuffer(envPdf, offset: 0, index: 9)
      enc.setBuffer(filterTable, offset: 0, index: 10)
      enc.setBuffer(accum, offset: 0, index: 11)
      enc.setBuffer(triRep, offset: 0, index: 12)
      enc.setBuffer(colors, offset: 0, index: 13)
      if let nodes {
        enc.setBuffer(nodes, offset: 0, index: 14)
        enc.setBuffer(children, offset: 0, index: 15)
        enc.setBuffer(stateIndex, offset: 0, index: 16)
        enc.setBuffer(roots, offset: 0, index: 17)
        enc.setBuffer(leafMeshTable, offset: 0, index: 18)
        enc.setBuffer(surfels, offset: 0, index: 19)
        enc.setBuffer(statsBuffer, offset: 0, index: 21)
        if let tlasTable {
          enc.setBuffer(tlasTable, offset: 0, index: 20)
          enc.useResources(stateAS, usage: .read)
        }
      }
      enc.useResources(leafMesh, usage: .read)
      if persistent {
        // A fixed pool of threads takes (pixel, sample) items from this batch's counter
        let slot = (batchIndex % 4096) * 4
        workCounters.contents().advanced(by: slot).storeBytes(of: UInt32(0), as: UInt32.self)
        enc.setBuffer(workCounters, offset: slot, index: 22)
        let threads = ProcessInfo.processInfo.environment["SS_THREADS"].flatMap { Int($0) } ?? 65536
        enc.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: ProcessInfo.processInfo.environment["SS_TGSIZE"].flatMap { Int($0) } ?? 64, height: 1, depth: 1))
      } else {
        enc.dispatchThreads(MTLSize(width: width, height: height, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
      }
      batchIndex += 1
      enc.endEncoding()
      cb.commit()
      if capturing {
        cb.waitUntilCompleted()
        MTLCaptureManager.shared().stopCapture()
      }
      inFlight.append(cb)
      done += n
      if inFlight.count >= 3 { inFlight.removeFirst().waitUntilCompleted() }
    }
    for cb in inFlight {
      cb.waitUntilCompleted()
      if let e = cb.error { log("  render error: \(e)") }
    }
    let seconds = Date().timeIntervalSince(start)
    let p = accum.contents().bindMemory(to: SIMD4<Float>.self, capacity: width * height)
    let s = 1 / Float(max(1, samples))
    return (FloatImage(width: width, height: height, pixels: (0..<(width * height)).map { p[$0] * s }), seconds)
  }
}

extension Renderer {
  /// Bytes of geometry buffers and acceleration structures, for comparison with SelfSimilarTracer
  public var memoryBytes: Int {
    positions.length + normals.length + indices.length + repInfo.length
      + primitiveAS.reduce(0) { $0 + $1.size } + nestedNodes.reduce(0) { $0 + $1.size } + (instanceAS?.size ?? 0)
  }
}
