// Render regression: small, few-sample renders of the poster scenes (at reduced fractal depth) and the ruby
// sphere flake, compared against committed reference frames. Seeds are fixed, so on one GPU a frame matches its
// reference almost exactly; the tolerances are a few times the seed-to-seed noise, so different GPUs and
// compilers pass while a change in shading, geometry or framing fails. Needs Metal ray tracing, so it is skipped
// on machines without it (such as virtualized CI runners).
//
// Regenerate the references after an intended change: UPDATE_REFERENCES=1 swift test --filter RenderTests

import Foundation
import Metal
import Testing
import simd
import FractalGeometry
import FractalRender

let referenceDir = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("References")
let hasRaytracing = MTLCreateSystemDefaultDevice()?.supportsRaytracing == true

struct Frame: CustomStringConvertible, Sendable {
  var name: String
  var surface: @Sendable () -> Surface
  var settings: RenderSettings
  var description: String { name }
}

/// A poster scene with its fractal shallower by `drop` levels (keeping its scale), so geometry builds instantly
func posterFrame(_ name: String, drop: Int) -> Frame {
  let s = Posters.named(name)!
  var p = s.surface
  p.level -= drop
  p.scaleLevel -= drop
  p.rearrange = nil  // Patch indices of the full depth fractal
  p.smooth = 3  // Two fewer subdivision levels than the posters: 16 times fewer triangles, still smooth at 160x120
  let params = p
  return Frame(name: name, surface: { buildSurface(params) }, settings: RenderSettings(scene: s))
}

let frames: [Frame] = [
  posterFrame("dragon-front", drop: 8),
  posterFrame("dragon-gold", drop: 8),
  posterFrame("koch-side", drop: 3),
  posterFrame("gosper-front", drop: 3),
  posterFrame("gosper-side", drop: 2),
  {
    var camera = Camera(origin: SIMD3(6.6, -4.8, 4.6), target: SIMD3(0, 0, 1.25))
    camera.fov = 40
    var settings = RenderSettings(camera: camera, sunDirection: SIMD3(-0.55, 0.75, 0.42), material: .ruby,
                                  maxDepth: 48)
    settings.groundDiffuse = 0.3
    return Frame(name: "sphereflake", surface: { sphereFlakeSurface(levels: 3, radius: 1) }, settings: settings)
  }(),
]

let frameWidth = 160, frameHeight = 120, frameSamples = 32

func renderFrame(_ f: Frame, seed: UInt32 = 0) throws -> FloatImage {
  let renderer = try Renderer(surface: f.surface(), settings: f.settings)
  renderer.seed = seed
  let acc = renderer.render(camera: f.settings.camera, fullWidth: frameWidth, fullHeight: frameHeight,
                            width: frameWidth, height: frameHeight, samples: frameSamples)
  return FloatImage(width: frameWidth, height: frameHeight, pixels: acc.pixels())
}

/// Differences between two frames, in tonemapped luminance (Reinhard, exposed for the second frame), which is
/// bounded so that a rare very bright sample (a glint of the sun disk) can't dominate: the ratio of their means,
/// and the mean relative difference of 8x8 pixel block means over blocks that aren't nearly black
func frameDifference(_ a: FloatImage, _ b: FloatImage) -> (ratio: Double, blocks: Double) {
  precondition(a.width == b.width && a.height == b.height)
  func lum(_ p: SIMD4<Float>) -> Double { Double(0.2126 * p.x + 0.7152 * p.y + 0.0722 * p.z) }
  let logAverage = exp(b.pixels.reduce(0.0) { $0 + log(1e-4 + lum($1)) } / Double(b.pixels.count))
  let key = 0.3 / logAverage
  func tone(_ p: SIMD4<Float>) -> Double {
    let x = key * lum(p)
    return x / (1 + x)
  }
  let ta = a.pixels.map(tone), tb = b.pixels.map(tone)
  let n = 8
  var err = 0.0, count = 0
  for by in 0..<(a.height / n) {
    for bx in 0..<(a.width / n) {
      var ba = 0.0, bb = 0.0
      for y in (by * n)..<(by * n + n) {
        for x in (bx * n)..<(bx * n + n) {
          ba += ta[y * a.width + x]
          bb += tb[y * b.width + x]
        }
      }
      let m = 0.5 * (ba + bb)
      if m < 1e-2 * Double(n * n) { continue }
      err += abs(ba - bb) / m
      count += 1
    }
  }
  return (ta.reduce(0, +) / tb.reduce(0, +), err / Double(max(count, 1)))
}

@Test(.enabled(if: hasRaytracing, "needs Metal ray tracing"), arguments: frames)
func renderMatchesReference(_ f: Frame) throws {
  let image = try renderFrame(f)
  let url = referenceDir.appendingPathComponent("\(f.name).exr")
  if ProcessInfo.processInfo.environment["UPDATE_REFERENCES"] != nil {
    try FileManager.default.createDirectory(at: referenceDir, withIntermediateDirectories: true)
    try image.writeEXRFile(url)
    return
  }
  let reference = try FloatImage.readEXR(url)
  let d = frameDifference(image, reference)
  // Measured: another seed differs by at most 0.07% (ratio) and 0.75% (blocks); a 3% brighter sun moves the
  // ratio by 0.5% to 1.4%
  #expect(abs(d.ratio - 1) < 0.005, "\(f.name): mean brightness ratio \(d.ratio)")
  #expect(d.blocks < 0.02, "\(f.name): mean 8x8 block difference \(d.blocks)")
}

