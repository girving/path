// L-system fractal curves, as in otherlab/fractal's dragon.py and fractal_helper's iterate_L_system

import Foundation

public enum FractalType: String, Sendable, CaseIterable {
  case dragon, terdragon, koch, gosper, sierpinski
}

public struct LSystem: Sendable {
  public var startAngles: [Double]  // Start angle increment per level (cycled)
  public var shrink: Double
  public var axiom: String
  public var rules: [Character: String]
  public var turns: [Character: Double]

  public init(_ type: FractalType) {
    switch type {
    case .dragon:
      self.init(startAngles: [.pi / 4], shrink: (0.5).squareRoot(), axiom: "fx",
                rules: ["x": "x-yf", "y": "fx+y"], turns: ["+": .pi / 2, "-": -.pi / 2])
    case .terdragon:
      self.init(startAngles: [.pi / 6], shrink: (1.0 / 3).squareRoot(), axiom: "f",
                rules: ["f": "f-f+f"], turns: ["+": 2 * .pi / 3, "-": -2 * .pi / 3])
    case .koch:
      self.init(startAngles: [0], shrink: 1.0 / 3, axiom: "f+f+fc",
                rules: ["f": "f-f+f-f"], turns: ["+": 2 * .pi / 3, "-": -.pi / 3])
    case .gosper:
      let a = atan2((3.0 / 28).squareRoot(), (25.0 / 28).squareRoot())
      self.init(startAngles: [-a], shrink: (1.0 / 7).squareRoot(), axiom: "fx",
                rules: ["x": "x+yf++yf-fx--fxfx-yf+", "y": "-fx+yfyf++yf+fx--fx-y"],
                turns: ["+": .pi / 3, "-": -.pi / 3])
    case .sierpinski:
      self.init(startAngles: [.pi / 3, -.pi / 3], shrink: 0.5, axiom: "xf",
                rules: ["x": "yf-xf-y", "y": "xf+yf+x"], turns: ["+": .pi / 3, "-": -.pi / 3])
    }
  }

  public init(startAngles: [Double], shrink: Double, axiom: String, rules: [Character: String],
              turns: [Character: Double]) {
    self.startAngles = startAngles
    self.shrink = shrink
    self.axiom = axiom
    self.rules = rules
    self.turns = turns
  }

  public var closed: Bool { axiom.last == "c" }

  /// Curves for levels 0...levels, before corner shifting
  public func iterate(levels: Int) -> [[SIMD2<Double>]] {
    precondition(levels >= 0)
    var curves: [[SIMD2<Double>]] = []
    var pattern = Array(axiom)
    var startAngle = 0.0
    for level in 0...levels {
      let step = pow(shrink, Double(level))
      var angle = startAngle
      startAngle += startAngles[level % startAngles.count]
      var x = SIMD2<Double>(0, 0)
      var curve = [x]
      for c in pattern {
        if c == "f" {
          x += step * SIMD2(cos(angle), sin(angle))
          curve.append(x)
        } else if let t = turns[c] {
          angle += t
        }
      }
      if pattern.last == "c" {
        precondition(simd_length(curve[0] - curve.last!) < 0.01 * step)
        curve.removeLast()
      }
      curves.append(curve)
      if level == levels { break }
      var fine: [Character] = []
      fine.reserveCapacity(pattern.count * 8)
      for c in pattern {
        if let r = rules[c] { fine.append(contentsOf: r) } else { fine.append(c) }
      }
      pattern = fine
    }
    return curves
  }
}

import simd

/// Shift corners inwards by corner_shift times the discrete Laplacian, as in dragon.py
func shiftCorners(_ curves: inout [[SIMD2<Double>]], shift: Double, closed: Bool) {
  for l in curves.indices {
    let c = curves[l]
    let n = c.count
    var out = c
    if closed {
      for i in 0..<n {
        let p = c[(i + n - 1) % n], q = c[(i + 1) % n]
        out[i] = c[i] + shift * (p + q - 2 * c[i])
      }
    } else if n > 2 {
      for i in 1..<(n - 1) {
        out[i] = c[i] + shift * (c[i - 1] + c[i + 1] - 2 * c[i])
      }
    }
    curves[l] = out
  }
}
