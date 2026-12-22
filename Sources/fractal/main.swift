// fractal: render the poster fractals with a Metal path tracer, compare against the Mitsuba renders, or
// view them interactively
//
//   fractal list
//   fractal render <scene> [--width W --height H | --scale S] [--spp N] [--seed N] [--max-depth D] [-o out.exr]
//                          [--png out.png]
//   fractal compare <scene> [--spp N]     render at the reference resolution and compare
//   fractal noise <scene> [--spp N]       compare two independent renders, to measure the noise floor
//   fractal error <ref.exr> <image.exr>...  and  fractal bias <a1> <a2> <b1> <b2>   (see Stats.swift)
//   fractal geometry <scene> [level]
//   fractal view [scene]

import Foundation
import FractalGeometry
import FractalRender
import simd

struct Options {
  var positional: [String] = []
  var flags: [String: String] = [:]

  init(_ args: ArraySlice<String>) {
    var it = args.makeIterator()
    while let a = it.next() {
      if a.hasPrefix("-") {
        let k = a.trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        flags[k] = it.next() ?? ""
      } else {
        positional.append(a)
      }
    }
  }

  func int(_ k: String) -> Int? { flags[k].flatMap { Int($0) } }
  func double(_ k: String) -> Double? { flags[k].flatMap { Double($0) } }
}

// The Mitsuba renders live in the poster repository (github.com/girving/poster): $POSTER_DIR, or a checkout
// next to this one
let repoRoot = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
  .deletingLastPathComponent()
// (worktrees nest inside the main checkout, so look beside each enclosing directory)
let posterRoot: URL = {
  if let dir = ProcessInfo.processInfo.environment["POSTER_DIR"] { return URL(fileURLWithPath: dir) }
  var dir = repoRoot
  while dir.path != "/" {
    let candidate = dir.deletingLastPathComponent().appendingPathComponent("poster")
    if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("renders").path) { return candidate }
    dir = dir.deletingLastPathComponent()
  }
  return repoRoot.deletingLastPathComponent().appendingPathComponent("poster")
}()
let rendersDir = posterRoot.appendingPathComponent("renders")

func scene(_ name: String?) -> PosterScene {
  guard let name, var s = Posters.named(name) else {
    print("scenes: " + Posters.gallery.map(\.name).joined(separator: " "))
    exit(1)
  }
  // --triangles: standard Loop rules with single triangles as instanced pieces
  if CommandLine.arguments.contains("--triangles") { s.surface.triangleLeaves = true }
  return s
}

/// Smooths and thickens representatives on the GPU (--cpu-leaves: directly on the CPU)
let gpuLeaves: LeafEvaluator? = CommandLine.arguments.contains("--cpu-leaves") ? nil : try? LeafGenerator()

/// Geometry cache shared by scenes with identical surfaces
nonisolated(unsafe) var surfaces: [String: Surface] = [:]
func surface(_ s: PosterScene) -> Surface {
  if let c = surfaces[s.geometryKey] { return c }
  let built = buildSceneSurface(s, leaves: gpuLeaves)
  surfaces[s.geometryKey] = built
  return built
}

/// The reference image for a scene, stitched for tiled renders
func reference(_ s: PosterScene) throws -> FloatImage {
  if s.reference.hasSuffix(".exr") { return try FloatImage.readEXR(rendersDir.appendingPathComponent(s.reference)) }
  return try stitchTiles(name: s.reference, width: s.width, height: s.height)
}

/// Blend 1000x1000 tiles with 10 pixel overlaps in log space, as ./stitch and gallery.py do
func stitchTiles(name: String, width: Int, height: Int, tile: Int = 1000, overlap: Int = 10) throws -> FloatImage {
  var acc = [SIMD4<Float>](repeating: .zero, count: width * height)
  let tx = (width + tile - 1) / tile, ty = (height + tile - 1) / tile
  for t0 in 0..<tx {
    for t1 in 0..<ty {
      let img = try FloatImage.readEXR(rendersDir.appendingPathComponent("\(name)/\(name)-\(t0 * ty + t1).exr"))
      let lo = (tile * t0, tile * t1), hi = (min(width, lo.0 + tile), min(height, lo.1 + tile))
      let lop = (max(0, lo.0 - overlap), max(0, lo.1 - overlap))
      let hip = (min(width, hi.0 + overlap), min(height, hi.1 + overlap))
      precondition(img.width == hip.0 - lop.0 && img.height == hip.1 - lop.1)
      for y in 0..<img.height {
        for x in 0..<img.width {
          func r(_ n: Int, _ lo: Int, _ lop: Int, _ hi: Int, _ hip: Int, _ i: Int) -> Float {
            let b0 = Float(2 * (lo - lop)), b1 = Float(hi - 1 - lop - (hip - hi))
            let c = (b0 + b1) / 2, h = (b1 - b0) / 2
            return min(1, 1 - (abs(Float(i) - c) - h) / Float(2 * overlap + 1))
          }
          let a = r(img.width, lo.0, lop.0, hi.0, hip.0, x) * r(img.height, lo.1, lop.1, hi.1, hip.1, y)
          let p = img[x, y]
          let l = SIMD4<Float>(log(p.x + 1e-10), log(p.y + 1e-10), log(p.z + 1e-10), 1)
          acc[(lop.1 + y) * width + lop.0 + x] += a * l
        }
      }
    }
  }
  return FloatImage(width: width, height: height, pixels: acc.map { v in
    SIMD4(exp(v.x / v.w), exp(v.y / v.w), exp(v.z / v.w), 1)
  })
}

func render(_ s: PosterScene, width: Int, height: Int, spp: Int, settings: RenderSettings? = nil,
            seed: UInt32 = 0) throws -> FloatImage {
  let surf = surface(s)
  let renderer = try Renderer(surface: surf, settings: settings ?? RenderSettings(scene: s))
  renderer.seed = seed
  let acc = renderer.render(camera: s.camera, fullWidth: width, fullHeight: height, width: width, height: height,
                            samples: spp)
  return FloatImage(width: width, height: height, pixels: acc.pixels())
}

func maxAbsDiffSig(_ a: Representative, _ b: Representative) -> Double {
  guard a.X.count == b.X.count else { return .infinity }
  return zip(a.X, b.X).reduce(0.0) { max($0, simd_length($1.0 - $1.1)) }
}

func maxAbs(_ m: Mat4) -> Double {
  var x = 0.0
  for c in 0..<4 { for r in 0..<4 { x = max(x, abs(m[c][r])) } }
  return x
}

let args = CommandLine.arguments
let command = args.count > 1 ? args[1] : "view"
let opts = Options(args.dropFirst(2))

do {
  switch command {
  case "list":
    for s in Posters.gallery {
      let what = s.shape.map { "\($0)" } ?? "\(s.surface.type.rawValue) level \(s.surface.level)"
      print("\(s.name): \(what), \(s.width)x\(s.height)")
    }

  case "gallery":
    // The README gallery: fractal gallery [-o images/gallery.jpg] [--width 1920] [--spp 1024]
    try writeGallery(to: URL(fileURLWithPath: opts.flags["o"] ?? "images/gallery.jpg"),
                     width: opts.int("width") ?? 1920, spp: opts.int("spp") ?? 1024)

  case "geometry":
    var p = scene(opts.positional.first).surface
    if opts.positional.count > 1 {
      p.level = Int(opts.positional[1])!
      p.rearrange = nil
    }
    let start = Date()
    let s = buildSurface(p, leaves: gpuLeaves)
    print("reps \(s.reps.count) (\(s.interiorCount) interior + \(s.boundaryCount) boundary), instances \(s.instanceCount), "
          + String(format: "%.2f s", Date().timeIntervalSince(start)))
    for (i, r) in s.reps.enumerated() {
      print("  rep-\(i): \(r.tris.count) triangles, \(r.positions.count) vertices, \(r.transforms.count) instances")
    }

  case "analytic-check":
    let p = scene(opts.positional.first).surface
    let r = buildRepresentatives(p)
    let limit = opts.int("reps") ?? 8
    extractRings = opts.int("rings") ?? 3
    for (i, rep) in r.reps.prefix(limit).enumerated() {
      let start = Date()
      guard let patches = analyticPatches(rep, count: r.count, maxLevel: opts.int("max-level") ?? 9) else {
        print("rep-\(i): boundary, skipped")
        continue
      }
      let t = Date().timeIntervalSince(start)
      let flat = patches.filter(\.flat).count
      var levels = [Int: Int]()
      for q in patches { levels[q.level, default: 0] += 1 }
      let size = rep.X.reduce(0.0) { max($0, simd_length($1 - rep.X[0])) }
      let (eP, eH, n) = checkAnalyticPatches(rep, count: r.count, patches: patches, levels: opts.int("levels") ?? 6)
      print(String(format: "rep-%d: %d patches (%d flat) in %.3f s, levels %@; checked %d points: max error %.2e (size %.3g), thickness %.2e; near irregular vs raw mesh %.2e",
                   i, patches.count, flat, t, levels.sorted { $0.key < $1.key }.map { "\($0.key):\($0.value)" }.joined(separator: " "),
                   n, eP, size, eH, nearIrregular))
    }

  case "analytic":
    // Triangles vs exact patches: same scene, camera, seed and sample count
    analyticSplit = opts.int("split") ?? 0
    let sc = scene(opts.positional.first)
    let spp = opts.int("spp") ?? 64
    let ref = try reference(sc)
    let w = ref.width, h = ref.height
    let dir = URL(fileURLWithPath: opts.flags["dir"] ?? ".")
    var images: [FloatImage] = []
    for analytic in [false, true] {
      var p = sc.surface
      p.analytic = analytic
      let start = Date()
      let surf = buildSurface(p, leaves: gpuLeaves)
      let built = Date().timeIntervalSince(start)
      let renderer = try Renderer(surface: surf, settings: RenderSettings(scene: sc))
      // Warm up, then time
      _ = renderer.render(camera: sc.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: 1, progress: false)
      let t0 = Date()
      let acc = renderer.render(camera: sc.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: spp,
                                progress: false)
      let t = Date().timeIntervalSince(t0)
      let image = FloatImage(width: w, height: h, pixels: acc.pixels())
      images.append(image)
      let name = analytic ? "analytic" : "triangles"
      try image.writeEXRFile(dir.appendingPathComponent("\(sc.name)-\(name).exr"))
      try image.tonemapped(key: 0.3).writePNG(dir.appendingPathComponent("\(sc.name)-\(name).png"))
      let patches = surf.reps.reduce(0) { $0 + ($1.patches?.count ?? 0) }
      let tris = surf.reps.reduce(0) { $0 + ($1.patches == nil ? $1.tris.count : 0) }
      print(String(format: "%@: %dx%d %d spp in %.2f s = %.1f Mpaths/s; geometry %.1f s; %d patches + %d triangles; vs reference %@",
                   name, w, h, spp, t, Double(w * h * spp) / t / 1e6, built, patches, tris, "\(compare(image, ref))"))
    }
    print("analytic vs triangles: \(compare(images[1], images[0]))")
    // Signed luminance difference map: red where analytic is darker, green where brighter
    var diff = images[0]
    for i in diff.pixels.indices {
      let a = images[1].pixels[i], b = images[0].pixels[i]
      let la = 0.2126 * a.x + 0.7152 * a.y + 0.0722 * a.z, lb = 0.2126 * b.x + 0.7152 * b.y + 0.0722 * b.z
      let r = (la - lb) / max(lb, 1e-3)
      diff.pixels[i] = SIMD4(max(0, -r) * 4, max(0, r) * 4, 0, 1)
    }
    try diff.writePNG(dir.appendingPathComponent("\(sc.name)-diff.png"))

  case "selfsim":
    // Is (parent rep, child index) -> (child rep, relative transform) a function? Then the surface is a finite
    // self-similar system and can be built instantly at any depth.
    var p = scene(opts.positional.first).surface
    if opts.positional.count > 1 { p.level = Int(opts.positional[1])!; p.rearrange = nil }
    let r = buildRepresentatives(p)
    let b = r.branching, c = r.closed ? 1 : 0
    var start = 0, n = r.base - (1 - c)
    struct Key: Hashable { var rep: Int32; var child: Int }
    var rules = [Key: [(Int32, Mat4)]]()
    var conflicts = 0, total = 0
    let skipLast = opts.int("skip-last") ?? 0
    var conflictLevels = [Int: Int]()
    for level in 0..<p.level - 1 {
      if level >= p.level - 1 - skipLast { break }
      for i in 0..<n {
        let parent = start + i
        let P = r.patchTransform[parent].inverse
        for j in 0..<b {
          let child = start + n + b * i + j
          let rel = P * r.patchTransform[child]
          let key = Key(rep: r.patchRep[parent], child: j)
          total += 1
          if let known = rules[key] {
            if !known.contains(where: { $0.0 == r.patchRep[child] && maxAbs($0.1 - rel) < 1e-6 }) {
              rules[key]!.append((r.patchRep[child], rel))
              conflicts += 1
              conflictLevels[level, default: 0] += 1
            }
          } else {
            rules[key] = [(r.patchRep[child], rel)]
          }
        }
      }
      start += n
      n *= b
      _ = level
    }
    let ambiguous = rules.values.filter { $0.count > 1 }.count
    print("\(r.reps.count) reps (\(r.interiorCount) interior), \(rules.count) rules over \(total) parent-child pairs; "
          + "\(ambiguous) ambiguous keys, \(conflicts) conflicting pairs, by parent level \(conflictLevels.sorted { $0.key < $1.key })")

  case "selfsim-check":
    // Self-similar expansion vs full classification: same reps, same instances
    let p = scene(opts.positional.first).surface
    var t0 = Date()
    let full = buildRepresentatives(p)
    let tFull = Date().timeIntervalSince(t0)
    t0 = Date()
    let fast = buildRepresentativesSelfSimilar(p).0
    let tFast = Date().timeIntervalSince(t0)
    var worst = 0.0, mismatched = 0
    for (a, b) in zip(full.reps, fast.reps) {
      if a.transforms.count != b.transforms.count || maxAbsDiffSig(a, b) > 1e-9 { mismatched += 1; continue }
      // Instance order can differ: match whole transforms through a grid hash of their translations
      var grid = [SIMD3<Int64>: [Mat4]]()
      func cell(_ m: Mat4) -> SIMD3<Int64> {
        SIMD3(Int64((m.columns.3.x * 1e4).rounded()), Int64((m.columns.3.y * 1e4).rounded()), Int64((m.columns.3.z * 1e4).rounded()))
      }
      for m in a.transforms { grid[cell(m), default: []].append(m) }
      for m in b.transforms {
        let c = cell(m)
        var best = Double.infinity
        for dx in -1...1 { for dy in -1...1 { for dz in -1...1 {
          for q in grid[c &+ SIMD3(Int64(dx), Int64(dy), Int64(dz))] ?? [] { best = min(best, maxAbs(q - m)) }
        } } }
        worst = max(worst, best)
      }
    }
    print(String(format: "%@: full %.2f s, self-similar %.3f s; reps %d vs %d, %d mismatched, patches %d vs %d, worst translation diff %.2e",
                 p.type.rawValue, tFull, tFast, full.reps.count, fast.reps.count, mismatched, full.patchCount, fast.patchCount, worst))

  case "nested":
    // Flat vs nested instancing at the poster depth, then nested at deeper levels
    let sc = scene(opts.positional.first)
    if let n = opts.double("per-node") { Renderer.nestedPatchesPerNode = n }
    let spp = opts.int("spp") ?? 16
    let scale = opts.double("scale") ?? 0.5
    let w = Int(Double(sc.width) * scale), h = Int(Double(sc.height) * scale)
    let dir = URL(fileURLWithPath: opts.flags["dir"] ?? ".")
    var flat: FloatImage? = nil
    let extra = (opts.flags["levels"] ?? "").split(separator: ",").compactMap { Int($0) }
    for (nested, level) in [(false, sc.surface.level), (true, sc.surface.level)] + extra.map { (true, $0) } {
      var p = sc.surface
      p.nested = nested
      p.level = level
      let t0 = Date()
      let surf = buildSurface(p, leaves: gpuLeaves)
      let renderer = try Renderer(surface: surf, settings: RenderSettings(scene: sc))
      let built = Date().timeIntervalSince(t0)
      _ = renderer.render(camera: sc.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: 1, progress: false)
      let t1 = Date()
      let acc = renderer.render(camera: sc.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: spp,
                                progress: false)
      let t = Date().timeIntervalSince(t1)
      let image = FloatImage(width: w, height: h, pixels: acc.pixels())
      let name = "\(sc.name)-\(nested ? "nested" : "flat")-\(level)"
      try image.tonemapped(key: 0.3).writePNG(dir.appendingPathComponent("\(name).png"))
      var line = String(format: "%@: %d patches, build+AS %.2f s, %.1f Mpaths/s", name, surf.patchCount, built,
                        Double(w * h * spp) / t / 1e6)
      if let f = flat { line += ", vs flat: \(compare(image, f))" } else { flat = image }
      print(line)
    }

  case "selfsim-bench":
    try selfSimBench(opts)

  case "valence-check":
    var seen = Set<Int>()
    for name in opts.positional.isEmpty ? Posters.all.map(\.name) : opts.positional {
      let r = buildRepresentatives(scene(name).surface)
      var present = [Int: Int]()
      for rep in r.reps where !rep.boundary {
        let nb = rep.mesh.sortedNeighbors()
        var bd = Set<Int32>()
        for e in rep.mesh.boundarySegments() { bd.insert(e.x); bd.insert(e.y) }
        for v in 0..<nb.count where !bd.contains(Int32(v)) && nb[v].count != 6 { present[nb[v].count, default: 0] += 1 }
      }
      print("\(name): interior irregular valences in interior reps \(present.sorted { $0.key < $1.key })")
      for v in valenceReports(r.reps) where !seen.contains(v.valence) {
        seen.insert(v.valence)
        let ev = v.eigenvalues.map { String(format: "%.6f", $0) }.joined(separator: " ")
        print(String(format: "%@ valence %d: |eigenvalues| %@ (complex pairs in top 6: %d), ring %d, leakage %.1e, "
                     + "char map Jacobian %.3f..%.3f, winding %.4f", name, v.valence, ev, v.complexPairs, v.ringSize,
                     v.leakage, v.jacobianMin, v.jacobianMax, v.winding))
      }
    }

  case "render":
    var s = scene(opts.positional.first)
    let scale = opts.double("scale") ?? 0.5
    let w = opts.int("width") ?? Int(Double(s.width) * scale), h = opts.int("height") ?? Int(Double(s.height) * scale)
    // Overrides for framing new scenes: camera --cx --cy --cz, target --tx --ty --tz, --fov, sun --sx --sy --sz,
    // --rough, --ground
    let c = s.camera
    s.camera.origin = SIMD3(opts.double("cx") ?? c.origin.x, opts.double("cy") ?? c.origin.y, opts.double("cz") ?? c.origin.z)
    s.camera.target = SIMD3(opts.double("tx") ?? c.target.x, opts.double("ty") ?? c.target.y, opts.double("tz") ?? c.target.z)
    s.camera.fov = opts.double("fov") ?? c.fov
    let sun = s.sunDirection
    s.sunDirection = SIMD3(opts.double("sx") ?? sun.x, opts.double("sy") ?? sun.y, opts.double("sz") ?? sun.z)
    s.roughness = opts.double("rough") ?? s.roughness
    s.groundDiffuse = opts.double("ground") ?? s.groundDiffuse
    var settings = RenderSettings(scene: s)
    if let d = opts.int("max-depth") { settings.maxDepth = d }
    let image = try render(s, width: w, height: h, spp: opts.int("spp") ?? 256, settings: settings,
                           seed: UInt32(opts.int("seed") ?? 0))
    let out = opts.flags["o"] ?? "\(s.name).exr"
    try image.writeEXRFile(URL(fileURLWithPath: out))
    try image.tonemapped(key: Float(opts.double("key") ?? 0.3)).writePNG(URL(fileURLWithPath: opts.flags["png"] ?? out.replacingOccurrences(of: ".exr", with: ".png")))
    print("wrote \(out)")

  case "sphereflake":
    // The gallery's ruby sphere flake, with overrides: fractal sphereflake [--levels 6] [--width 2000] [--height 1500]
    // [--spp 256] [--cx --cy --cz camera] [--tz target height] [--fov] [--sx --sy --sz sun] [--ground] [--tessellated 1]
    var s = Posters.sphereFlake
    let levels = opts.int("levels") ?? s.sphereFlakeLevels!
    let w = opts.int("width") ?? 2000, h = opts.int("height") ?? 1500
    let start = Date()
    let surf = sphereFlakeSurface(levels: levels, radius: 1, analytic: opts.flags["tessellated"] == nil)
    log(String(format: "sphere flake: %d balls, %.2f s", surf.patchCount, Date().timeIntervalSince(start)))
    let c = s.camera
    s.camera.origin = SIMD3(opts.double("cx") ?? c.origin.x, opts.double("cy") ?? c.origin.y, opts.double("cz") ?? c.origin.z)
    s.camera.target.z = opts.double("tz") ?? c.target.z
    s.camera.fov = opts.double("fov") ?? c.fov
    let sun = s.sunDirection
    s.sunDirection = SIMD3(opts.double("sx") ?? sun.x, opts.double("sy") ?? sun.y, opts.double("sz") ?? sun.z)
    s.groundDiffuse = opts.double("ground") ?? s.groundDiffuse
    if let d = opts.int("max-depth") { s.maxDepth = d }
    let renderer = try Renderer(surface: surf, settings: RenderSettings(scene: s))
    renderer.seed = UInt32(opts.int("seed") ?? 0)
    let t0 = Date()
    let acc = renderer.render(camera: s.camera, fullWidth: w, fullHeight: h, width: w, height: h,
                              samples: opts.int("spp") ?? 256)
    let image = FloatImage(width: w, height: h, pixels: acc.pixels())
    log(String(format: "rendered %dx%d in %.2f s", w, h, Date().timeIntervalSince(t0)))
    let out = opts.flags["o"] ?? "sphereflake.exr"
    try image.writeEXRFile(URL(fileURLWithPath: out))
    try image.tonemapped(key: Float(opts.double("key") ?? 0.3)).writePNG(URL(fileURLWithPath: out.replacingOccurrences(of: ".exr", with: ".png")))
    print("wrote \(out)")

  case "compare":
    let s = scene(opts.positional.first)
    let ref = try reference(s)
    let image = try render(s, width: ref.width, height: ref.height, spp: opts.int("spp") ?? 64)
    let dir = URL(fileURLWithPath: opts.flags["dir"] ?? ".")
    try image.writeEXRFile(dir.appendingPathComponent("\(s.name).exr"))
    let key: Float = 0.3
    try image.tonemapped(key: key).writePNG(dir.appendingPathComponent("\(s.name).png"))
    try ref.tonemapped(key: key).writePNG(dir.appendingPathComponent("\(s.name)-ref.png"))
    print("\(s.name): \(compare(image, ref, key: key))")

  case "adaptive":
    // Adaptive vs fixed sampling at equal paths, against a converged render: display-space error (mean and
    // 99.9th percentile, in 8 bit units) and paths traced
    let s = scene(opts.positional.first)
    let w = opts.int("width") ?? s.width / 4, h = opts.int("height") ?? s.height / 4
    let renderer = try Renderer(surface: surface(s), settings: RenderSettings(scene: s))
    let truthSpp = opts.int("truth") ?? 4096
    renderer.seed = 99
    let truth = renderer.render(camera: s.camera, fullWidth: w, fullHeight: h, width: w, height: h,
                                samples: truthSpp).pixels()
    renderer.seed = 1
    let ex = FloatImage(width: w, height: h, pixels: truth).reinhardParameters(key: 0.3)
    func display(_ c: SIMD4<Float>) -> SIMD3<Float> {
      let L = simd_max(SIMD3(c.x, c.y, c.z), .zero) * ex.scale
      return simd_min(L * (1 + L / (ex.white * ex.white)) / (1 + L), SIMD3(repeating: 1)).squareRoot()
    }
    let truthD = truth.map(display)
    func errors(_ px: [SIMD4<Float>]) -> String {
      var e = zip(px, truthD).map { simd_reduce_max(simd_abs(display($0) - $1)) * 255 }
      let mean = e.reduce(0, +) / Float(e.count)
      e.sort()
      return String(format: "mean %.3f, p99 %.2f, p99.9 %.2f /255", mean, e[e.count * 99 / 100], e[e.count * 999 / 1000])
    }
    let threshold = Float(opts.flags["threshold"].flatMap(Double.init) ?? 0.004)
    let maxSpp = opts.int("spp") ?? 4096
    let acc = renderer.makeAccumulator(width: w, height: h)
    renderer.enableAdaptive(acc)
    var paths = 0
    let start = Date()
    while acc.samples < maxSpp && acc.adaptive!.activeCount > 0 {
      let active = acc.adaptive!.activeCount
      let n = min(maxSpp - acc.samples, acc.samples < 4 ? 1 : max(1, acc.samples / 4))
      let cb = renderer.makeCommandBuffer()
      renderer.encode(cb, camera: s.camera, fullWidth: w, fullHeight: h, acc: acc, samples: n)
      paths += active * n
      if acc.samples >= 32 { renderer.encodeAdaptiveUpdate(cb, acc: acc, key: ex.scale, white: ex.white, threshold: threshold) }
      let t0 = Date()
      cb.commit()
      cb.waitUntilCompleted()
      let dt = Date().timeIntervalSince(t0)
      if opts.flags["verbose"] != nil {
        print(String(format: "  %d spp: %d active, %d samples in %.1f ms, %.0f Mpaths/s", acc.samples,
                     acc.adaptive!.activeCount, n, 1000 * dt, Double(active * n) / dt / 1e6))
      }
    }
    let t = Date().timeIntervalSince(start)
    let equalSpp = max(1, Int((Double(paths) / Double(w * h)).rounded()))
    print(String(format: "%@ %dx%d, threshold %.4f: adaptive stopped at %d spp (%d active), %.1f paths/pixel, %.2f s",
                 s.name, w, h, threshold, acc.samples, acc.adaptive!.activeCount, Double(paths) / Double(w * h), t))
    print("  adaptive:        \(errors(acc.pixels()))")
    let fixed = renderer.render(camera: s.camera, fullWidth: w, fullHeight: h, width: w, height: h, samples: equalSpp,
                                progress: false)
    print("  fixed \(equalSpp) spp:  \(errors(fixed.pixels()))")
    let fixedFull = renderer.render(camera: s.camera, fullWidth: w, fullHeight: h, width: w, height: h,
                                    samples: acc.samples, progress: false)
    print("  fixed \(acc.samples) spp: \(errors(fixedFull.pixels()))")

  case "cancel-cost":
    // Throughput with and without the cancel check, alternating to cancel out thermal drift
    let s = scene(opts.positional.first)
    let w = s.width / 4, h = s.height / 4, spp = opts.int("spp") ?? 32
    let renderer = try Renderer(surface: surface(s), settings: RenderSettings(scene: s))
    var times = [false: [Double](), true: [Double]()]
    for round in 0..<6 {
      for c in [false, true] {
        let acc = renderer.makeAccumulator(width: w, height: h)
        let cb = renderer.makeCommandBuffer()
        renderer.encode(cb, camera: s.camera, fullWidth: w, fullHeight: h, acc: acc, samples: spp, cancellable: c)
        cb.commit()
        cb.waitUntilCompleted()
        if round > 0 { times[c]!.append(cb.gpuEndTime - cb.gpuStartTime) }
      }
    }
    let a = times[false]!.sorted()[2], b = times[true]!.sorted()[2]
    print(String(format: "%@: %.1f ms without the check, %.1f ms with (%+.2f%%)", s.name, 1000 * a, 1000 * b,
                 100 * (b / a - 1)))

  case "noise":
    // Compare two renders with independent seeds against each other. If the reference has N times our
    // samples, pure noise predicts a reference comparison error of this self error times sqrt((1 + 1/N) / 2).
    let s = scene(opts.positional.first)
    let ref = try reference(s)
    let spp = opts.int("spp") ?? 64
    let a = try render(s, width: ref.width, height: ref.height, spp: spp, seed: 1)
    let b = try render(s, width: ref.width, height: ref.height, spp: spp, seed: 2)
    print("\(s.name) self: \(compare(a, b, key: 0.3))")
    print("\(s.name) vs ref: \(compare(a, ref, key: 0.3))")

  case "denoise":
    // Preview quality check: 1 spp (by default) at preview resolution, raw and denoised, against a converged render
    let s = scene(opts.positional.first)
    let w = opts.int("width") ?? s.width / 6, h = opts.int("height") ?? s.height / 6
    let spp = opts.int("spp") ?? 1
    let renderer = try Renderer(surface: surface(s), settings: RenderSettings(scene: s))
    let truth = FloatImage(width: w, height: h, pixels: renderer.render(camera: s.camera, fullWidth: w, fullHeight: h,
                                                                         width: w, height: h, samples: 1024).pixels())
    renderer.seed = 7
    let acc = renderer.makeAccumulator(width: w, height: h), out = renderer.makeAccumulator(width: w, height: h)
    let g = renderer.makeGBuffer(width: w, height: h)
    let denoiser = Denoiser(renderer: renderer)
    if let it = opts.int("iterations") { denoiser.iterations = it }
    if let sn = opts.double("sigma-normal") { denoiser.sigmaNormal = Float(sn) }
    if let sd = opts.double("sigma-depth") { denoiser.sigmaDepth = Float(sd) }
    var times: [Double] = [], traceTimes: [Double] = []
    for _ in 0..<5 {
      acc.reset()
      let cb = renderer.makeCommandBuffer()
      renderer.encode(cb, camera: s.camera, fullWidth: w, fullHeight: h, acc: acc, samples: spp, gbuffer: g)
      cb.commit()
      cb.waitUntilCompleted()
      let cb2 = renderer.makeCommandBuffer()
      denoiser.encode(cb2, acc: acc, gbuffer: g, out: out)
      cb2.commit()
      cb2.waitUntilCompleted()
      traceTimes.append(cb.gpuEndTime - cb.gpuStartTime)
      times.append(cb2.gpuEndTime - cb2.gpuStartTime)
    }
    log(String(format: "  %dx%d: trace %.2f ms, denoise %.2f ms (best of 5)", w, h, 1000 * traceTimes.min()!,
               1000 * times.min()!))
    let noisy = FloatImage(width: w, height: h, pixels: acc.pixels())
    let clean = FloatImage(width: w, height: h, pixels: out.pixels())
    let dir = URL(fileURLWithPath: opts.flags["dir"] ?? ".")
    try noisy.tonemapped(key: 0.3).writePNG(dir.appendingPathComponent("\(s.name)-noisy.png"))
    try clean.tonemapped(key: 0.3).writePNG(dir.appendingPathComponent("\(s.name)-denoised.png"))
    try truth.tonemapped(key: 0.3).writePNG(dir.appendingPathComponent("\(s.name)-truth.png"))
    print("\(s.name) noisy:    \(compare(noisy, truth, key: 0.3))")
    print("\(s.name) denoised: \(compare(clean, truth, key: 0.3))")

  case "denoise-sequence":
    // Temporal denoising check: orbit the camera by --degrees per frame for --frames frames at 1 spp, and report
    // frame to frame flicker of the tonemapped output (mean and 99th percentile of |change| per pixel, /255) and
    // the last frame's error against a converged render at its camera. --temporal 0 turns reuse off.
    let s = scene(opts.positional.first)
    let w = opts.int("width") ?? s.width / 6, h = opts.int("height") ?? s.height / 6
    let frames = opts.int("frames") ?? 30, degrees = opts.double("degrees") ?? 0
    let temporal = (opts.int("temporal") ?? 1) != 0
    let renderer = try Renderer(surface: surface(s), settings: RenderSettings(scene: s))
    let acc = renderer.makeAccumulator(width: w, height: h), out = renderer.makeAccumulator(width: w, height: h)
    let g = renderer.makeGBuffer(width: w, height: h)
    let denoiser = Denoiser(renderer: renderer)
    if let a = opts.double("alpha") { denoiser.temporalAlpha = Float(a) }
    func cameraAt(_ i: Int) -> Camera {
      var c = s.camera
      let q = simd_quatd(angle: Double(i) * degrees * .pi / 180, axis: SIMD3(0, 0, 1))
      c.origin = c.target + q.act(c.origin - c.target)
      return c
    }
    let truth = FloatImage(width: w, height: h, pixels: renderer.render(camera: cameraAt(frames - 1), fullWidth: w,
                                                                         fullHeight: h, width: w, height: h,
                                                                         samples: 1024, progress: false).pixels())
    let (scale, white) = truth.reinhardParameters(key: 0.3)
    var previous: [SIMD4<Float>]? = nil
    var flicker: [Float] = []
    var last: FloatImage? = nil
    for i in 0..<frames {
      renderer.seed = UInt32(100 + i)
      acc.reset()
      let cam = cameraAt(i)
      let cb = renderer.makeCommandBuffer()
      let jitter = temporal ? denoiser.nextJitter() : nil
      renderer.encode(cb, camera: cam, fullWidth: w, fullHeight: h, acc: acc, samples: 1, gbuffer: g, jitter: jitter)
      denoiser.encode(cb, acc: acc, gbuffer: g, out: out, camera: temporal ? cam : nil, jitter: jitter ?? .zero)
      cb.commit()
      cb.waitUntilCompleted()
      let img = FloatImage(width: w, height: h, pixels: out.pixels())
      var tm = img.tonemapped(scale: scale, white: white).pixels
      if degrees != 0 && i >= frames - 9 {
        // Moving: flicker of the error against a converged render at the same camera, so that legitimate
        // motion doesn't count
        let t = FloatImage(width: w, height: h, pixels: renderer.render(camera: cam, fullWidth: w, fullHeight: h,
                                                                         width: w, height: h, samples: 256,
                                                                         progress: false).pixels())
        let tt = t.tonemapped(scale: scale, white: white).pixels
        for k in tm.indices { tm[k] -= tt[k] }
      }
      if let previous, degrees == 0 ? i >= frames / 2 : i >= frames - 8 {
        for k in tm.indices { flicker.append(simd_reduce_max(simd_abs(tm[k] - previous[k])[SIMD3(0, 1, 2)]) * 255) }
      }
      previous = tm
      last = img
    }
    flicker.sort()
    let dir = URL(fileURLWithPath: opts.flags["dir"] ?? ".")
    try last!.tonemapped(scale: scale, white: white).writePNG(dir.appendingPathComponent("\(s.name)-seq\(temporal ? "-temporal" : "").png"))
    try truth.tonemapped(scale: scale, white: white).writePNG(dir.appendingPathComponent("\(s.name)-seq-truth.png"))
    print(String(format: "%@ temporal %@, %.2f deg/frame: flicker mean %.2f p99 %.1f /255; last frame: ", s.name,
                 temporal ? "on" : "off", degrees, flicker.reduce(0, +) / Float(max(1, flicker.count)),
                 flicker.isEmpty ? 0 : flicker[flicker.count * 99 / 100]) + "\(compare(last!, truth, key: 0.3))")

  case "calibrate":
    // Fit per channel sun and sky scales: reference ~ a * sun-only + b * sky-only, by least squares
    let s = scene(opts.positional.first)
    let ref = try reference(s)
    let spp = opts.int("spp") ?? 64
    var sunOnly = RenderSettings(scene: s), skyOnly = RenderSettings(scene: s)
    sunOnly.skyTint = .zero
    skyOnly.sunTint = .zero
    let f = opts.int("down") ?? 4
    let A = try render(s, width: ref.width, height: ref.height, spp: spp, settings: sunOnly).downsample(f)
    let B = try render(s, width: ref.width, height: ref.height, spp: spp, settings: skyOnly).downsample(f)
    let R = ref.downsample(f)
    var result: [String] = []
    for c in 0..<3 {
      var aa = 0.0, ab = 0.0, bb = 0.0, ar = 0.0, br = 0.0
      for i in R.pixels.indices {
        let a = Double(A.pixels[i][c]), b = Double(B.pixels[i][c]), r = Double(R.pixels[i][c])
        aa += a * a; ab += a * b; bb += b * b; ar += a * r; br += b * r
      }
      let det = aa * bb - ab * ab
      let x = (ar * bb - br * ab) / det, y = (aa * br - ab * ar) / det
      result.append(String(format: "%@: sun %.5f sky %.5f", ["r", "g", "b"][c], x, y))
    }
    print("\(s.name): " + result.joined(separator: ", "))

  case "error":
    try errorCommand(opts.positional)

  case "bias":
    try biasCommand(opts.positional, block: opts.int("block") ?? 16, png: opts.flags["png"])

  case "view":
    runViewer(initial: opts.positional.first)

  default:
    print("usage: fractal list | geometry <scene> [level] | render <scene> | compare <scene> | view [scene]")
  }
} catch {
  print("error: \(error)")
  exit(1)
}
