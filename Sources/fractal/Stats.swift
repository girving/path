// Sampling quality measurements on EXR renders of the same view
//
//   fractal error <reference.exr> <image.exr>...      error of each image against a converged reference (which
//                                                     may be several renders to average, as a.exr+b.exr)
//   fractal bias <a1.exr> <a2.exr> <b1.exr> <b2.exr>  whether renderer b converges to renderer a's image, from
//                                                     two independent seeds of each at equal sample counts,
//                                                     with --png z.png mapping z scores per block

import Foundation
import FractalRender

func lum(_ p: SIMD4<Float>) -> Double { 0.212671 * Double(p.x) + 0.715160 * Double(p.y) + 0.072169 * Double(p.z) }

/// Relative RMSE, the usual per pixel sqrt(mean((x - r)^2 / (r^2 + eps))) over channels, with eps set by the
/// image's mean luminance so that the metric doesn't depend on exposure; and plain RMSE over mean, of luminance.
func errorStats(_ image: FloatImage, _ ref: FloatImage) -> (rel: Double, rmse: Double, mean: Double) {
  precondition(image.width == ref.width && image.height == ref.height)
  let mean = ref.pixels.reduce(0.0) { $0 + lum($1) } / Double(ref.pixels.count)
  let eps = (0.1 * mean) * (0.1 * mean)
  var rel = 0.0, se = 0.0
  for (p, r) in zip(image.pixels, ref.pixels) {
    for c in 0..<3 {
      let d = Double(p[c] - r[c])
      rel += d * d / (Double(r[c]) * Double(r[c]) + eps)
    }
    let d = lum(p) - lum(r)
    se += d * d
  }
  let n = Double(ref.pixels.count)
  return ((rel / (3 * n)).squareRoot(), (se / n).squareRoot() / mean, mean)
}

func errorCommand(_ paths: [String]) throws {
  let refs = try paths[0].split(separator: "+").map { try FloatImage.readEXR(URL(fileURLWithPath: String($0))) }
  var ref = refs[0]
  for r in refs.dropFirst() { for i in ref.pixels.indices { ref.pixels[i] += r.pixels[i] } }
  for i in ref.pixels.indices { ref.pixels[i] /= Float(refs.count) }
  for path in paths.dropFirst() {
    let e = errorStats(try FloatImage.readEXR(URL(fileURLWithPath: path)), ref)
    print(String(format: "%@ relRMSE %.5f RMSE/mean %.5f mean %.5g", path, e.rel, e.rmse, e.mean))
  }
}

/// Bias check on block means of luminance. Each renderer's own seed difference estimates the noise of its block
/// means, so with d = mean(b) - mean(a) per block, sum d^2 / sum (noise_a^2 + noise_b^2) is about 1 when b is
/// unbiased relative to a, and the signed mean differences over regions should be within their error bars.
func biasCommand(_ paths: [String], block: Int, png: String?) throws {
  let im = try paths.map { try FloatImage.readEXR(URL(fileURLWithPath: $0)) }
  let w = im[0].width / block, h = im[0].height / block
  // Block means of luminance: m[k][block]
  var m = [[Double]](repeating: [Double](repeating: 0, count: w * h), count: 4)
  for k in 0..<4 {
    for y in 0..<(h * block) {
      for x in 0..<(w * block) { m[k][(y / block) * w + x / block] += lum(im[k][x, y]) }
    }
    for i in 0..<(w * h) { m[k][i] /= Double(block * block) }
  }
  let n = w * h
  var a = [Double](repeating: 0, count: n), d = a, v = a
  for i in 0..<n {
    a[i] = (m[0][i] + m[1][i]) / 2
    d[i] = (m[2][i] + m[3][i]) / 2 - a[i]
    v[i] = (m[0][i] - m[1][i]) * (m[0][i] - m[1][i]) / 4 + (m[2][i] - m[3][i]) * (m[2][i] - m[3][i]) / 4
  }
  // z scores against noise pooled over 5x5 neighborhoods of blocks (relative to each block's brightness, which
  // varies less across a neighborhood than the noise itself)
  var z = [Double](repeating: 0, count: n)
  for y in 0..<h {
    for x in 0..<w {
      var s = 0.0, c = 0.0
      for j in max(0, y - 2)...min(h - 1, y + 2) {
        for i in max(0, x - 2)...min(w - 1, x + 2) {
          let k = j * w + i
          s += v[k] / max(1e-20, a[k] * a[k])
          c += 1
        }
      }
      let k = y * w + x
      z[k] = d[k] / max(1e-20, a[k]) / max(1e-20, (s / c).squareRoot())
    }
  }
  func report(_ name: String, _ blocks: [Int]) {
    guard !blocks.isEmpty else { return }
    let sa = blocks.reduce(0.0) { $0 + a[$1] }, sd = blocks.reduce(0.0) { $0 + d[$1] }
    let sv = blocks.reduce(0.0) { $0 + v[$1] }
    let chi = blocks.reduce(0.0) { $0 + d[$1] * d[$1] / max(1e-20, a[$1] * a[$1]) }
      / blocks.reduce(0.0) { $0 + v[$1] / max(1e-20, a[$1] * a[$1]) }
    let big = blocks.filter { abs(z[$0]) > 3 }.count
    let worst = blocks.map { abs(z[$0]) }.max()!
    print(String(format: "  %-11@ %4d blocks: mean rel diff %+.2e +- %.2e (%+.1f sigma), chi2/dof %.3f, |z|>3 %d, max |z| %.1f",
                 name, blocks.count, sd / sa, sv.squareRoot() / sa, sd / max(1e-20, sv.squareRoot()), chi, big, worst))
  }
  print("bias of \(paths[2]), \(paths[3]) against \(paths[0]), \(paths[1]) (\(block)x\(block) blocks):")
  let all = Array(0..<n)
  report("all", all)
  // Brightness quartiles of renderer a, darkest first
  let sorted = all.sorted { a[$0] < a[$1] }
  for q in 0..<4 { report("quartile \(q + 1)", Array(sorted[(q * n / 4)..<((q + 1) * n / 4)])) }
  // Image quadrants
  for q in 0..<4 {
    report("quadrant \(q + 1)", all.filter { ($0 % w < w / 2) == (q % 2 == 0) && ($0 / w < h / 2) == (q < 2) })
  }
  // Map of z scores: red where b is darker, green where brighter, full at |z| = 5
  if let png {
    let map = FloatImage(width: w, height: h, pixels: z.map { SIMD4(Float(max(0, -$0) / 5), Float(max(0, $0) / 5), 0, 1) })
    try map.writePNG(URL(fileURLWithPath: png))
  }
  // The worst blocks, with their own noise estimate (one degree of freedom) next to the pooled one
  for k in all.sorted(by: { abs(z[$0]) > abs(z[$1]) }).prefix(3) {
    print(String(format: "  worst: block (%d, %d) mean %.4g, rel diff %+.2e, z %+.1f, own noise %.2e",
                 k % w, k / w, a[k], d[k] / a[k], z[k], v[k].squareRoot() / a[k]))
  }
}
