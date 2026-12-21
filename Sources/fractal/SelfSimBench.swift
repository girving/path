// fractal selfsim-bench <scene> --configs "flat;hw:D=0,L=1;cut:tau=1,c=3;sw:K=1" [--levels N|inf] [--spp N]
//   [--scale S] [--dir DIR] [--primary 1] [--out results.tsv]
//
// Benchmarks self-similar ray tracing structures (SelfSimilarTracer) against each other and the existing flat
// and nested renderers: memory, build time, speed, and image difference from the first config.
//
//   flat, nested                 the existing Renderer (flat only at the scene's own depth)
//   hw:D=,L=,lod=,s=             fixed cut: D top levels as patches, then stacked baked blocks of L levels
//                                (L=0: one block of everything below), smoothing s falling by lod per level
//   cut:tau=,c=,e=               view dependent cut: triangle edge tau pixels, blocks up to class c, e extra levels
//   portal:K=,tau=,spread=,stats   recursive re-tracing through portals (K levels per state structure)
//   sw:D=,K=,L=,b=box|sphere     shader traversal: D top levels in hardware, K levels per node, leaves of L
//      [,tau=,c=,e=]             levels; with tau, footprint termination into level of detail blocks

import Foundation
import FractalGeometry
import FractalRender
import simd

func selfSimBench(_ opts: Options) throws {
  let sc = scene(opts.positional.first)
  let spp = opts.int("spp") ?? 16
  let scale = opts.double("scale") ?? 0.5
  let w = Int(Double(sc.width) * scale), h = Int(Double(sc.height) * scale)
  let dir = URL(fileURLWithPath: opts.flags["dir"] ?? ".")
  let levelsFlag = opts.flags["levels"] ?? "\(sc.surface.level)"
  let levels = levelsFlag == "inf" ? nil : Int(levelsFlag)
  let primary = opts.int("primary") == 1
  let repeats = opts.int("repeats") ?? 3
  let configs = (opts.flags["configs"] ?? "flat;hw:D=0,L=1").split(separator: ";").map(String.init)
  var system: SelfSimilarSystem? = nil
  var systemSeconds = 0.0
  var reference: FloatImage? = nil
  if let r = opts.flags["ref"] { reference = try FloatImage.readEXR(URL(fileURLWithPath: r)) }
  var rows: [String] = []
  if let depth = opts.int("check") {
    let sys = SelfSimilarSystem(sc.surface, levels: levels)
    for K in 1...2 { print("K=\(K): " + sys.check(sys.tables(unroll: K, leaf: 0), depth: depth / K)) }
    return
  }
  // Contention probe: a fixed hardware structure timed next to every measurement, since the GPU may be shared
  var probe: SelfSimilarTracer? = nil
  func probeRate() throws -> Double {
    if opts.int("probe") == 0 { return 0 }
    if system == nil { system = SelfSimilarSystem(sc.surface, levels: levels) }
    if probe == nil {
      var p = CutParams()
      p.tau = 2
      probe = try SelfSimilarTracer(system: system!, settings: RenderSettings(scene: sc), structure: .hardware(p),
                                    camera: sc.camera, width: w)
      _ = probe!.render(camera: sc.camera, width: w, height: h, samples: 1)
    }
    return (0..<2).map { _ in Double(w * h * 4) / probe!.render(camera: sc.camera, width: w, height: h, samples: 4).seconds / 1e6 }.max()!
  }
  for config in configs {
    let parts = config.split(separator: ":", maxSplits: 1).map(String.init)
    var kv = [String: String]()
    if parts.count > 1 {
      for item in parts[1].split(separator: ",") {
        let p = item.split(separator: "=").map(String.init)
        kv[p[0]] = p.count > 1 ? p[1] : "1"
      }
    }
    func int(_ k: String, _ d: Int) -> Int { kv[k].flatMap { Int($0) } ?? d }
    func dbl(_ k: String, _ d: Double) -> Double { kv[k].flatMap { Double($0) } ?? d }
    var image: FloatImage
    var seconds = Double.infinity, build = 0.0
    var memory = 0, instances = 0, blocks = 0, triangles = 0, detail = ""
    var portalDetail = ""
    let label = config.replacingOccurrences(of: ":", with: "-").replacingOccurrences(of: ",", with: "-")
      .replacingOccurrences(of: "=", with: "")
    if parts[0] == "flat" || parts[0] == "nested" {
      precondition(!primary, "the existing renderer has no primary-only mode")
      var p = sc.surface
      p.nested = parts[0] == "nested"
      if let levels { p.level = levels } else { continue }
      let t0 = Date()
      let surf = buildSurface(p)
      let renderer = try Renderer(surface: surf, settings: RenderSettings(scene: sc))
      build = Date().timeIntervalSince(t0)
      _ = renderer.render(camera: sc.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: 1, progress: false)
      var acc: Renderer.Accumulator! = nil
      for attempt in 0..<(opts.int("tries") ?? 20) {
        let before = try probeRate()
        seconds = .infinity
        for _ in 0..<repeats {
          let t1 = Date()
          acc = renderer.render(camera: sc.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: spp,
                                progress: false)
          seconds = min(seconds, Date().timeIntervalSince(t1))
        }
        if min(before, try probeRate()) >= (opts.double("quiet") ?? 0) { break }
        log("  busy GPU (attempt \(attempt)), waiting")
        sleep(10)
      }
      image = FloatImage(width: w, height: h, pixels: acc.pixels())
      memory = renderer.memoryBytes
      instances = surf.patchCount
      blocks = surf.reps.count
      triangles = surf.reps.reduce(0) { $0 + $1.tris.count }
    } else {
      if system == nil {
        let t0 = Date()
        system = SelfSimilarSystem(sc.surface, levels: levels)
        systemSeconds = Date().timeIntervalSince(t0)
      }
      let structure: SelfSimilarStructure
      switch parts[0] {
      case "hw":
        var p = CutParams()
        p.top = int("D", 0)
        let L = int("L", 1)
        p.blockLevels = L == 0 ? nil : L
        p.blockSmooth = int("s", system!.maxSmooth)
        p.lodRate = dbl("lod", 0)
        structure = .hardware(p)
      case "cut":
        var p = CutParams()
        p.tau = dbl("tau", 1)
        p.blockClass = int("c", 3)
        p.extra = int("e", 2)
        structure = .hardware(p)
      case "sw":
        structure = .software(top: int("D", 0), unroll: int("K", 1), leaf: int("L", 0), sphere: kv["b"] == "sphere",
                              parentBox: kv["b"] == "parent",
                              tau: dbl("tau", 0), blockClass: int("c", 3), extra: int("e", 2), stats: kv["stats"] != nil,
                              surfel: kv["surf"].flatMap { Int($0) })
      case "portal":
        structure = .portal(unroll: int("K", 8), stopTau: dbl("tau", 0), diffuseSpread: dbl("spread", 0.02),
                            stats: kv["stats"] != nil)
      default:
        fatalError("unknown config \(config)")
      }
      var settings = RenderSettings(scene: sc)
      if let m = opts.int("max-depth") { settings.maxDepth = m }
      let tracer = try SelfSimilarTracer(system: system!, settings: settings, structure: structure,
                                         camera: sc.camera, width: w)
      tracer.primaryOnly = primary
      tracer.seed = UInt32(opts.int("seed") ?? 0)
      build = tracer.buildSeconds
      _ = tracer.render(camera: sc.camera, width: w, height: h, samples: 1)
      image = tracer.render(camera: sc.camera, width: w, height: h, samples: spp).image
      // Measure while the GPU is quiet: retry while the probe before or after is below the threshold
      let quiet = opts.double("quiet") ?? 0
      for attempt in 0..<(opts.int("tries") ?? 20) {
        let before = try probeRate()
        seconds = .infinity
        for _ in 0..<repeats {
          let r = tracer.render(camera: sc.camera, width: w, height: h, samples: spp)
          image = r.image
          seconds = min(seconds, r.seconds)
        }
        if min(before, try probeRate()) >= quiet { break }
        log("  busy GPU (attempt \(attempt)), waiting")
        sleep(10)
      }
      memory = tracer.memoryBytes
      if kv["stats"] != nil, case .software = structure {
        _ = tracer.traversalStats()
        _ = tracer.render(camera: sc.camera, width: w, height: h, samples: 1)
        let st = tracer.traversalStats()
        portalDetail = String(format: ", per ray: nodes %.1f (p99 %d), child tests %.1f, pushes %.1f, leaf calls %.1f; SIMD efficiency %.0f%%, active lanes %.1f of 32; rays per sample %.2f",
                              st.nodes, st.p99, st.tests, st.pushes, st.leaf, 100 * st.simdEfficiency, st.activeLanes,
                              st.rays / Double(w * h))
      } else if kv["stats"] != nil {
        _ = tracer.portalStats()
        _ = tracer.render(camera: sc.camera, width: w, height: h, samples: 1)
        let st = tracer.portalStats()
        portalDetail = String(format: ", traces/ray mean %.2f p99 %d, descents/ray %.2f, wasted %.0f%%", st.mean, st.p99,
                              st.descents, 100 * st.wasted)
      }
      instances = tracer.instanceCount
      blocks = tracer.blockCount
      triangles = tracer.triangleCount
      detail = "states \(tracer.stateCount), cut depth \(tracer.cutDepth), system \(String(format: "%.2f", systemSeconds)) s" + portalDetail
    }
    let name = "\(sc.name)-\(levelsFlag)-\(label)"
    try image.tonemapped(key: 0.3).writePNG(dir.appendingPathComponent("\(name).png"))
    if opts.flags["save"] == config || opts.flags["save"] == "all" {
      try image.writeEXRFile(dir.appendingPathComponent("\(name)-s\(opts.int("seed") ?? 0).exr"))
    }
    let rate = Double(w * h * spp) / seconds / 1e6
    let probed = try probeRate()
    var line = String(format: "%@: %d instances, %d blocks, %.2fM tris, %.1f MB, build %.2f s, %.1f M%@/s",
                      name, instances, blocks, Double(triangles) / 1e6, Double(memory) / 1e6, build, rate,
                      primary ? "rays" : "paths")
    var mae = -1.0
    if let ref = reference {
      let c = compare(image, ref)
      mae = c.tonemappedMAE
      line += String(format: ", vs ref: MAE %.3f/255, rel RMSE %.4f, within 5%% %.1f%%", c.tonemappedMAE, c.relRMSE,
                     100 * c.within5)
    } else {
      reference = image
    }
    line += String(format: ", probe %.0f", probed)
    if !detail.isEmpty { line += " (\(detail))" }
    print(line)
    rows.append("\(sc.name)\t\(levelsFlag)\t\(config)\t\(instances)\t\(blocks)\t\(triangles)\t\(memory)\t"
                + String(format: "%.3f\t%.2f\t%.4f\t%.1f", build, rate, mae, probed))
  }
  if let out = opts.flags["out"] {
    let url = URL(fileURLWithPath: out)
    var text = (try? String(contentsOf: url, encoding: .utf8)) ?? "scene\tlevels\tconfig\tinstances\tblocks\ttriangles\tbytes\tbuild\trate\tmae\tprobe\n"
    text += rows.joined(separator: "\n") + "\n"
    try text.write(to: url, atomically: true, encoding: .utf8)
  }
}
