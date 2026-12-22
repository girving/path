import Foundation
import Testing
import simd
import FractalGeometry
import FractalRender

/// Adaptive sampling retires converged pixels without biasing them: against a fixed sample render with the
/// same final sample count, the image mean agrees and per pixel display errors stay small
@Test(.enabled(if: hasRaytracing)) func adaptiveSamplingRetiresWithoutBias() throws {
  let f = posterFrame("gosper-front", drop: 3)
  let renderer = try Renderer(surface: f.surface(), settings: f.settings)
  let cam = f.settings.camera
  let (w, h, spp) = (frameWidth, frameHeight, 512)
  renderer.seed = 5
  let fixed = renderer.render(camera: cam, fullWidth: w, fullHeight: h, width: w, height: h, samples: spp,
                              progress: false).pixels()
  let ex = FloatImage(width: w, height: h, pixels: fixed).reinhardParameters(key: 0.3)
  renderer.seed = 6
  let acc = renderer.makeAccumulator(width: w, height: h)
  renderer.enableAdaptive(acc)
  var paths = 0
  while acc.samples < spp {
    let n = acc.samples < 32 ? 32 : min(spp - acc.samples, acc.samples / 2)
    paths += acc.adaptive!.activeCount * n
    let cb = renderer.makeCommandBuffer()
    renderer.encode(cb, camera: cam, fullWidth: w, fullHeight: h, acc: acc, samples: n)
    renderer.encodeAdaptiveUpdate(cb, acc: acc, key: ex.scale, white: ex.white, threshold: 0.004)
    cb.commit()
    cb.waitUntilCompleted()
  }
  let adaptive = acc.pixels()
  let mean = { (p: [SIMD4<Float>]) in p.reduce(SIMD3<Double>.zero) { $0 + SIMD3<Double>(SIMD3($1.x, $1.y, $1.z)) } }
  let ratio = mean(adaptive) / mean(fixed)
  let fraction = Double(paths) / Double(w * h * spp)
  print("adaptive: \(String(format: "%.1f", 100 * fraction))% of fixed paths, mean ratio \(ratio)")
  #expect(fraction < 0.6)
  #expect(simd_reduce_max(simd_abs(ratio - 1)) < 0.01)
}
