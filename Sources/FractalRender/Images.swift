// Image I/O (OpenEXR via ImageIO, PNG), mtsutil's Reinhard tonemap, and image comparison

import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import Accelerate

public struct FloatImage: Sendable {
  public var width: Int
  public var height: Int
  public var pixels: [SIMD4<Float>]  // Row major, top row first, linear RGB plus alpha

  public init(width: Int, height: Int, pixels: [SIMD4<Float>]) {
    precondition(pixels.count == width * height)
    self.width = width
    self.height = height
    self.pixels = pixels
  }

  public subscript(x: Int, y: Int) -> SIMD4<Float> {
    get { pixels[y * width + x] }
    set { pixels[y * width + x] = newValue }
  }

  public func crop(x: Int, y: Int, width w: Int, height h: Int) -> FloatImage {
    var p: [SIMD4<Float>] = []
    p.reserveCapacity(w * h)
    for j in y..<(y + h) { p.append(contentsOf: pixels[(j * width + x)..<(j * width + x + w)]) }
    return FloatImage(width: w, height: h, pixels: p)
  }

  /// Box downsample by an integer factor
  public func downsample(_ f: Int) -> FloatImage {
    if f == 1 { return self }
    let w = width / f, h = height / f
    var p = [SIMD4<Float>](repeating: .zero, count: w * h)
    for y in 0..<h {
      for x in 0..<w {
        var s = SIMD4<Float>.zero
        for j in 0..<f { for i in 0..<f { s += self[x * f + i, y * f + j] } }
        p[y * w + x] = s / Float(f * f)
      }
    }
    return FloatImage(width: w, height: h, pixels: p)
  }

  // MARK: Files

  func cgImage(_ data: Data, bitsPerComponent: Int, bytesPerPixel: Int, float: Bool, alpha: CGImageAlphaInfo,
               linear: Bool) -> CGImage
  {
    let cs = CGColorSpace(name: linear ? CGColorSpace.extendedLinearSRGB : CGColorSpace.sRGB)!
    var info = alpha.rawValue
    if float { info |= CGBitmapInfo.floatComponents.rawValue | CGBitmapInfo.byteOrder32Little.rawValue }
    return CGImage(width: width, height: height, bitsPerComponent: bitsPerComponent,
                   bitsPerPixel: 8 * bytesPerPixel, bytesPerRow: width * bytesPerPixel, space: cs,
                   bitmapInfo: CGBitmapInfo(rawValue: info), provider: CGDataProvider(data: data as CFData)!,
                   decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
  }

  /// 8 bit sRGB image of already tonemapped pixels
  public func srgbImage() -> CGImage {
    var bytes = [UInt8](repeating: 255, count: width * height * 4)
    for (i, p) in pixels.enumerated() {
      for c in 0..<3 { bytes[4 * i + c] = UInt8(max(0, min(255, (p[c] * 255 + 0.5).rounded(.down)))) }
    }
    return cgImage(Data(bytes), bitsPerComponent: 8, bytesPerPixel: 4, float: false, alpha: .noneSkipLast,
                   linear: false)
  }

  /// Write 8 bit sRGB (already tonemapped) as PNG
  public func writePNG(_ url: URL) throws {
    try write(srgbImage(), url, type: UTType.png.identifier)
  }

  func write(_ image: CGImage, _ url: URL, type: String) throws {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, type as CFString, 1, nil) else {
      throw RenderError("can't write \(url.path)")
    }
    CGImageDestinationAddImage(dest, image, nil)
    if !CGImageDestinationFinalize(dest) { throw RenderError("failed writing \(url.path)") }
  }

  // MARK: Tonemapping

  /// mtsutil tonemap -p key,0: Reinhard with white point at the maximum luminance, then sRGB (as gallery.py)
  public func tonemapped(key: Float) -> FloatImage {
    let (scale, white) = reinhardParameters(key: key)
    return FloatImage(width: width, height: height, pixels: pixels.map { p in
      reinhard(SIMD3(p.x, p.y, p.z), scale: scale, white: white)
    })
  }

  /// Tonemap with given Reinhard parameters (to show several images with one exposure)
  public func tonemapped(scale: Float, white: Float) -> FloatImage {
    FloatImage(width: width, height: height, pixels: pixels.map { p in
      reinhard(SIMD3(p.x, p.y, p.z), scale: scale, white: white)
    })
  }

  public func reinhardParameters(key: Float) -> (scale: Float, white: Float) {
    var logSum = 0.0, maxLum: Float = 0
    for p in pixels {
      let l = luminance(p)
      logSum += Double(log(l + 1e-3))
      maxLum = max(maxLum, l)
    }
    let scale = key / Float(exp(logSum / Double(pixels.count)))
    return (scale, maxLum * scale)
  }
}

@inline(__always) public func luminance(_ p: SIMD4<Float>) -> Float {
  0.212671 * p.x + 0.715160 * p.y + 0.072169 * p.z
}

func reinhard(_ rgb: SIMD3<Float>, scale: Float, white: Float) -> SIMD4<Float> {
  let lum = 0.212671 * rgb.x + 0.715160 * rgb.y + 0.072169 * rgb.z
  let L = lum * scale
  let Ld = L * (1 + L / (white * white)) / (1 + L)
  var c = simd_clamp(rgb * (Ld / max(lum, 1e-10)), SIMD3(repeating: 0), SIMD3(repeating: 1))
  for i in 0..<3 { c[i] = c[i] <= 0.0031308 ? 12.92 * c[i] : 1.055 * pow(c[i], 1 / 2.4) - 0.055 }
  return SIMD4(c, 1)
}

import simd

/// Statistics comparing a render against a reference
public struct Comparison: CustomStringConvertible {
  public var meanRatio: SIMD3<Double>  // Mean of ours / mean of reference, per channel
  public var relRMSE: Double  // sqrt(mean((a-b)^2)) / mean(b), over luminance
  public var medianLogError: Double  // Median |log(a/b)| over luminance
  public var within5: Double  // Fraction of pixels with luminance within 5%
  public var tonemappedMAE: Double  // Mean absolute 8 bit difference after the poster tonemap

  public var description: String {
    String(format: "mean ratio (%.4f %.4f %.4f), rel RMSE %.4f, median |log err| %.4f, within 5%% %.1f%%, tonemapped MAE %.2f/255",
           meanRatio.x, meanRatio.y, meanRatio.z, relRMSE, medianLogError, 100 * within5, tonemappedMAE)
  }
}

public func compare(_ a: FloatImage, _ b: FloatImage, key: Float = 0.3) -> Comparison {
  precondition(a.width == b.width && a.height == b.height)
  var sa = SIMD3<Double>.zero, sb = SIMD3<Double>.zero
  var se = 0.0, lb = 0.0
  var logs: [Float] = []
  logs.reserveCapacity(a.pixels.count)
  var within = 0
  for (p, q) in zip(a.pixels, b.pixels) {
    sa += SIMD3(Double(p.x), Double(p.y), Double(p.z))
    sb += SIMD3(Double(q.x), Double(q.y), Double(q.z))
    let la = luminance(p), lq = luminance(q)
    se += Double((la - lq) * (la - lq))
    lb += Double(lq)
    let e = abs(log((la + 1e-4) / (lq + 1e-4)))
    logs.append(e)
    if e < 0.05 { within += 1 }
  }
  logs.sort()
  let n = Double(a.pixels.count)
  // Tonemap both with the reference's parameters
  let (scale, white) = b.reinhardParameters(key: key)
  var mae = 0.0
  for (p, q) in zip(a.pixels, b.pixels) {
    let x = reinhard(SIMD3(p.x, p.y, p.z), scale: scale, white: white)
    let y = reinhard(SIMD3(q.x, q.y, q.z), scale: scale, white: white)
    mae += Double(abs(x.x - y.x) + abs(x.y - y.y) + abs(x.z - y.z)) / 3
  }
  return Comparison(meanRatio: sa / sb, relRMSE: (se / n).squareRoot() / (lb / n),
                    medianLogError: Double(logs[logs.count / 2]), within5: Double(within) / n,
                    tonemappedMAE: 255 * mae / n)
}
