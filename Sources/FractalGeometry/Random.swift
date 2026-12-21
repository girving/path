// numpy's legacy RandomState (MT19937) and geode's wheel_color, to reproduce the original patch colors

import Foundation

public struct MT19937 {
  var mt = [UInt32](repeating: 0, count: 624)
  var index = 624

  /// numpy.random.seed(int): init_genrand
  public init(seed: UInt32) {
    mt[0] = seed
    for i in 1..<624 {
      mt[i] = 1812433253 &* (mt[i - 1] ^ (mt[i - 1] >> 30)) &+ UInt32(i)
    }
  }

  public mutating func next() -> UInt32 {
    if index >= 624 {
      for i in 0..<624 {
        let y = (mt[i] & 0x8000_0000) | (mt[(i + 1) % 624] & 0x7fff_ffff)
        mt[i] = mt[(i + 397) % 624] ^ (y >> 1) ^ ((y & 1) != 0 ? 0x9908_b0df : 0)
      }
      index = 0
    }
    var y = mt[index]
    index += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9d2c_5680
    y ^= (y << 15) & 0xefc6_0000
    y ^= y >> 18
    return y
  }

  /// numpy random_sample / uniform(0,1)
  public mutating func uniform() -> Double {
    let a = next() >> 5, b = next() >> 6
    return (Double(a) * 67108864 + Double(b)) / 9007199254740992
  }
}

/// geode's hsv_to_rgb(hue,1,1)
public func wheelColor(_ hue: Double) -> SIMD3<Double> {
  var h = fmod(hue, 1)
  if h < 0 { h += 1 }
  h *= 6
  let i = min(5, Int(h))
  let f = h - Double(i)
  let v = 1.0, p = 0.0, q = 1 - f, t = f
  switch i {
  case 0: return SIMD3(v, t, p)
  case 1: return SIMD3(q, v, p)
  case 2: return SIMD3(p, v, t)
  case 3: return SIMD3(p, q, v)
  case 4: return SIMD3(t, p, v)
  default: return SIMD3(v, p, q)
  }
}

/// render-dragon's colors: numpy.random.seed(seed); wheel_color(uniform(0,1,size=reps))
public func patchColors(count: Int, seed: UInt32) -> [SIMD3<Double>] {
  var rng = MT19937(seed: seed)
  return (0..<max(1, count)).map { _ in wheelColor(rng.uniform()) }
}
