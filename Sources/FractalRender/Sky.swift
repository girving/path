// Mitsuba 0.4's sunsky emitter: Hosek-Wilkie RGB sky baked into a 512x256 environment map, plus a
// Preetham sun as a directional light (sunRadiusScale = 0). Ported from Mitsuba's sky.cpp, sunsky.cpp and
// sunsky/sunmodel.h. Directions are in world space with z up; Mitsuba's sky frame has y up and is mapped to
// the world by a rotation taking y to z, so local (x,y,z) = world (x,z,-y).

import Foundation
import simd

public struct SunSky: Sendable {
  public var sunDirection: SIMD3<Double>  // World direction toward the sun, as given to Mitsuba
  public var turbidity = 3.0
  public var albedo = 0.2
  public var stretch = 1.1
  public var resolution = 512
  public var scale = 1.0

  public init(sunDirection: SIMD3<Double>) { self.sunDirection = simd_normalize(sunDirection) }

  /// Sun position in Mitsuba's spherical coordinates: zenith angle and azimuth atan2(x,-z) in the local frame
  var sunCoords: (zenith: Double, azimuth: Double) {
    let s = sunDirection
    var az = atan2(s.x, s.y)
    if az < 0 { az += 2 * .pi }
    return (acos(max(-1, min(1, s.z))), az)
  }

  /// World direction for Mitsuba spherical coordinates
  static func direction(zenith: Double, azimuth: Double) -> SIMD3<Double> {
    SIMD3(sin(azimuth) * sin(zenith), cos(azimuth) * sin(zenith), cos(zenith))
  }

  // MARK: Sky

  struct HosekState {
    var configs: [[Double]]  // [channel][9]
    var radiances: [Double]  // [channel]
  }

  static func cookConfiguration(_ dataset: [Double], _ turbidity: Double, _ albedo: Double, _ elevation: Double)
    -> [Double]
  {
    let t = Int(turbidity)
    let rem = turbidity - Double(t)
    let e = pow(elevation / (.pi / 2), 1.0 / 3)
    func bez(_ base: Int, _ i: Int, stride: Int) -> Double {
      let m = { (k: Int) in dataset[base + i + stride * k] }
      return pow(1 - e, 5) * m(0) + 5 * pow(1 - e, 4) * e * m(1) + 10 * pow(1 - e, 3) * e * e * m(2)
        + 10 * pow(1 - e, 2) * e * e * e * m(3) + 5 * (1 - e) * pow(e, 4) * m(4) + pow(e, 5) * m(5)
    }
    var config = [Double](repeating: 0, count: 9)
    for i in 0..<9 {
      config[i] = (1 - albedo) * (1 - rem) * bez(9 * 6 * (t - 1), i, stride: 9)
        + albedo * (1 - rem) * bez(9 * 6 * 10 + 9 * 6 * (t - 1), i, stride: 9)
      if t < 10 {
        config[i] += (1 - albedo) * rem * bez(9 * 6 * t, i, stride: 9)
          + albedo * rem * bez(9 * 6 * 10 + 9 * 6 * t, i, stride: 9)
      }
    }
    return config
  }

  static func cookRadiance(_ dataset: [Double], _ turbidity: Double, _ albedo: Double, _ elevation: Double) -> Double {
    let t = Int(turbidity)
    let rem = turbidity - Double(t)
    let e = pow(elevation / (.pi / 2), 1.0 / 3)
    func bez(_ base: Int) -> Double {
      let m = { (k: Int) in dataset[base + k] }
      return pow(1 - e, 5) * m(0) + 5 * pow(1 - e, 4) * e * m(1) + 10 * pow(1 - e, 3) * e * e * m(2)
        + 10 * pow(1 - e, 2) * e * e * e * m(3) + 5 * (1 - e) * pow(e, 4) * m(4) + pow(e, 5) * m(5)
    }
    var r = (1 - albedo) * (1 - rem) * bez(6 * (t - 1)) + albedo * (1 - rem) * bez(6 * 10 + 6 * (t - 1))
    if t < 10 { r += (1 - albedo) * rem * bez(6 * t) + albedo * rem * bez(6 * 10 + 6 * t) }
    return r
  }

  static func radianceInternal(_ c: [Double], _ theta: Double, _ gamma: Double) -> Double {
    let expM = exp(c[4] * gamma)
    let rayM = cos(gamma) * cos(gamma)
    let mieM = (1 + cos(gamma) * cos(gamma)) / pow(1 + c[8] * c[8] - 2 * c[8] * cos(gamma), 1.5)
    let zenith = cos(theta).squareRoot()
    return (1 + c[0] * exp(c[1] / (cos(theta) + 0.01)))
      * (c[2] + c[3] * expM + c[5] * rayM + c[6] * mieM + c[7] * zenith)
  }

  func hosekState() -> HosekState {
    let elevation = 0.5 * .pi - sunCoords.zenith
    precondition(elevation >= 0, "sun below the horizon")
    var configs: [[Double]] = [], radiances: [Double] = []
    for c in 0..<3 {
      configs.append(Self.cookConfiguration(datasetsRGB[c], turbidity, albedo, elevation))
      radiances.append(Self.cookRadiance(datasetsRGBRad[c], turbidity, albedo, elevation))
    }
    return HosekState(configs: configs, radiances: radiances)
  }

  /// Sky radiance (linear sRGB) at Mitsuba spherical coordinates
  func skyRadiance(_ state: HosekState, zenith: Double, azimuth: Double) -> SIMD3<Double> {
    let sun = sunCoords
    let theta = zenith / stretch
    if cos(theta) <= 0 { return .zero }
    let cosGamma = cos(theta) * cos(sun.zenith) + sin(theta) * sin(sun.zenith) * cos(azimuth - sun.azimuth)
    let gamma = acos(max(-1, min(1, cosGamma)))
    var r = SIMD3<Double>.zero
    for c in 0..<3 {
      r[c] = Self.radianceInternal(state.configs[c], theta, gamma) * state.radiances[c] / 106.856980
    }
    return simd_max(r, .zero) * scale
  }

  /// The sky rasterized as Mitsuba does: resolution x resolution/2 texels, pixel centers, row = zenith
  public func environmentMap() -> (width: Int, height: Int, texels: [SIMD3<Double>]) {
    let w = resolution, h = resolution / 2
    let state = hosekState()
    var texels = [SIMD3<Double>](repeating: .zero, count: w * h)
    for y in 0..<h {
      let theta = (Double(y) + 0.5) * .pi / Double(h)
      for x in 0..<w {
        let phi = (Double(x) + 0.5) * 2 * .pi / Double(w)
        texels[y * w + x] = skyRadiance(state, zenith: theta, azimuth: phi)
      }
    }
    return (w, h, texels)
  }

  // MARK: Sun

  /// Direction toward the directional sun: Mitsuba stretches its zenith angle along with the sky
  public var sunLightDirection: SIMD3<Double> {
    let s = sunCoords
    return Self.direction(zenith: s.zenith * stretch, azimuth: s.azimuth)
  }

  /// Sun irradiance (linear sRGB) on a surface facing it
  public var sunIrradiance: SIMD3<Double> {
    let theta = (0.5358 * 0.5) * .pi / 180
    let solidAngle = 2 * .pi * (1 - cos(theta))
    return Self.sunRadiance(zenith: sunCoords.zenith, turbidity: turbidity) * solidAngle * scale
  }

  static let koWavelengths: [Double] = [
    300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 350, 355, 445, 450, 455, 460, 465, 470, 475, 480, 485, 490, 495,
    500, 505, 510, 515, 520, 525, 530, 535, 540, 545, 550, 555, 560, 565, 570, 575, 580, 585, 590, 595, 600, 605, 610,
    620, 630, 640, 650, 660, 670, 680, 690, 700, 710, 720, 730, 740, 750, 760, 770, 780, 790,
  ]
  static let koAmplitudes: [Double] = [
    10.0, 4.8, 2.7, 1.35, 0.8, 0.380, 0.160, 0.075, 0.04, 0.019, 0.007, 0.0, 0.003, 0.003, 0.004, 0.006, 0.008, 0.009,
    0.012, 0.014, 0.017, 0.021, 0.025, 0.03, 0.035, 0.04, 0.045, 0.048, 0.057, 0.063, 0.07, 0.075, 0.08, 0.085, 0.095,
    0.103, 0.110, 0.12, 0.122, 0.12, 0.118, 0.115, 0.12, 0.125, 0.130, 0.12, 0.105, 0.09, 0.079, 0.067, 0.057, 0.048,
    0.036, 0.028, 0.023, 0.018, 0.014, 0.011, 0.010, 0.009, 0.007, 0.004, 0.0, 0.0,
  ]
  static let kgWavelengths: [Double] = [759, 760, 770, 771]
  static let kgAmplitudes: [Double] = [0, 3.0, 0.210, 0]
  static let kwaWavelengths: [Double] = [689, 690, 700, 710, 720, 730, 740, 750, 760, 770, 780, 790, 800]
  static let kwaAmplitudes: [Double] = [0, 0.160e-1, 0.240e-1, 0.125e-1, 0.100e+1, 0.870, 0.610e-1, 0.100e-2,
                                        0.100e-4, 0.100e-4, 0.600e-3, 0.175e-1, 0.360e-1]
  static let solWavelengths: [Double] = (0..<38).map { 380 + 10 * Double($0) }
  static let solAmplitudes: [Double] = [
    16559.0, 16233.7, 21127.5, 25888.2, 25829.1, 24232.3, 26760.5, 29658.3, 30545.4, 30057.5, 30663.7, 28830.4,
    28712.1, 27825.0, 27100.6, 27233.6, 26361.3, 25503.8, 25060.2, 25311.6, 25355.9, 25134.2, 24631.5, 24173.2,
    23685.3, 23212.1, 22827.7, 22339.8, 21970.2, 21526.7, 21097.9, 20728.3, 20240.4, 19870.8, 19427.2, 19072.4,
    18628.9, 18259.2,
  ]

  /// Mitsuba's InterpolatedSpectrum::eval: piecewise linear, zero outside the sampled range
  static func interpolate(_ xs: [Double], _ ys: [Double], _ x: Double) -> Double {
    if x < xs.first! || x > xs.last! { return 0 }
    var i = 0
    while i + 2 < xs.count && xs[i + 1] < x { i += 1 }
    let t = (x - xs[i]) / (xs[i + 1] - xs[i])
    return (1 - t) * ys[i] + t * ys[i + 1]
  }

  static func sunRadiance(zenith theta: Double, turbidity: Double) -> SIMD3<Double> {
    let beta = 0.04608365822050 * turbidity - 0.04586025928522
    let m = 1 / (cos(theta) + 0.15 * pow(93.885 - theta / .pi * 180, -1.253))
    var wavelengths: [Double] = [], data: [Double] = []
    for i in 0..<91 {
      let lambda = 350 + 5 * Double(i)
      let tauR = exp(-m * 0.008735 * pow(lambda / 1000, -4.08))
      let tauA = exp(-m * beta * pow(lambda / 1000, -1.3))
      let tauO = exp(-m * interpolate(koWavelengths, koAmplitudes, lambda) * 0.35)
      let kg = interpolate(kgWavelengths, kgAmplitudes, lambda)
      let tauG = exp(-1.41 * kg * m / pow(1 + 118.93 * kg * m, 0.45))
      let kwa = interpolate(kwaWavelengths, kwaAmplitudes, lambda)
      let tauWA = exp(-0.2385 * kwa * 2 * m / pow(1 + 20.07 * kwa * 2 * m, 0.45))
      data.append(interpolate(solWavelengths, solAmplitudes, lambda) * tauR * tauA * tauO * tauG * tauWA)
      wavelengths.append(lambda)
    }
    return simd_max(spectrumToRGB { interpolate(wavelengths, data, $0) }, .zero)
  }
}

// MARK: Color

/// CIE 1931 2 degree matching functions, multi-lobe Gaussian fit (Wyman, Sloan and Shirley 2013)
func cieXYZ(_ l: Double) -> SIMD3<Double> {
  func g(_ mu: Double, _ s1: Double, _ s2: Double) -> Double {
    let t = (l - mu) / (l < mu ? s1 : s2)
    return exp(-0.5 * t * t)
  }
  let x = 1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2)
  let y = 0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1)
  let z = 1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8)
  return SIMD3(x, y, z)
}

/// Mitsuba's RGB-mode Spectrum::fromContinuousSpectrum: integrate against CIE XYZ (normalized so a unit
/// spectrum has Y = 1), then convert to linear sRGB
func spectrumToRGB(_ f: (Double) -> Double) -> SIMD3<Double> {
  var xyz = SIMD3<Double>.zero
  var norm = 0.0
  for i in 0...470 {
    let l = 360 + Double(i)
    let c = cieXYZ(l)
    xyz += c * f(l)
    norm += c.y
  }
  xyz /= norm
  return SIMD3(3.240479 * xyz.x - 1.537150 * xyz.y - 0.498535 * xyz.z,
               -0.969256 * xyz.x + 1.875991 * xyz.y + 0.041556 * xyz.z,
               0.055648 * xyz.x - 0.204043 * xyz.y + 1.057311 * xyz.z)
}
