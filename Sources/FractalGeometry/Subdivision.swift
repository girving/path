// Modified Loop subdivision, ported from geode's TriangleSubdivision (including its boundary and
// extraordinary vertex rules, which enlarge the stencil around irregular vertices), and standard Loop
// subdivision (Loop's vertex weights and the regular edge rule everywhere). Under the standard rules a
// triangle's subdivided surface depends only on the vertices adjacent to its corners, so triangles with the
// same such neighborhood (up to similarity) can share one mesh.

import Foundation
import simd

private let loopAlpha: [Double] = [0.59635416666666663, 0.7957589285714286, 0.4375, 0.5, 0.54546609462891005, 0.625,
                                   0.62427255647332092, 0.62242088005687379, 0.62007316864426665, 0.61765326579615698]
private let loopBeta: [Double] = [0.79427083333333337, 0.21986607142857142, 0.625, 0.640625, 0.65906781074217002, 0.625,
                                  0.65755300218905677, 0.68203664141560383, 0.70086166999263333, 0.7155692017233628]
private let loopWeights: [[Double]] = [
  [0.375, 0.12500000000000003, 0.12499999999999992],
  [0.3828125, 0.125, 0.0078125, 0.12499999999999997],
  [0.39452882373436315, 0.12152669943749474, 0.010742794066409203, 0.010742794066409215, 0.12152669943749467],
  [0.375, 0.125, 2.0543252740130525e-33, 0, 8.217301096052199e-33, 0.12499999999999978],
  [0.34891546271823215, 0.15006402219953882, 0.0018402318203779792, 0.0024145157154956943, 0.0024145157154956925,
   0.0018402318203779731, 0.15006402219953874],
  [0.32273792109013977, 0.16623201537498475, 0.009140199808831068, 0.0042771449789161626, 0, 0.0042771449789161644,
   0.0091401998088310541, 0.16623201537498475],
  [0.29838474383698516, 0.17504577596148707, 0.021066016880964596, 0.0025694273647703116, 0.0025572428706021103,
   0.0025572428706021064, 0.0025694273647703229, 0.021066016880964544, 0.17504577596148699],
  [0.2764028273524804, 0.17852258978956867, 0.034911074051062363, 0.00036971064127200895, 0.0057798127035380894, 0,
   0.0057798127035380877, 0.0003697106412720109, 0.034911074051062328, 0.17852258978956859],
]

private func lambda(_ n: Int) -> Double { 0.375 + 0.25 * cos(2 * .pi / Double(n)) }

func newLoopAlpha(_ n: Int) -> Double {
  if n >= 1 && n <= 10 { return loopAlpha[n - 1] }
  let l = lambda(n)
  return 1 - l * (4 + l * (5 * l - 8)) / (2 * (1 - l)) + l * l
}

/// Loop's own vertex weight: alpha = 1 - n beta with beta = (5/8 - (3/8 + cos(2 pi / n) / 4)^2) / n
func standardLoopAlpha(_ n: Int) -> Double {
  let c = 0.375 + 0.25 * cos(2 * .pi / Double(n))
  return 1 - (0.625 - c * c)
}

func newLoopBeta(_ n: Int) -> Double {
  if n >= 1 && n <= 10 { return loopBeta[n - 1] }
  let l = lambda(n)
  return l * (4 + l * (5 * l - 8)) / (2 * (1 - l))
}

func newLoopWeight(_ n: Int, _ j: Int) -> Double {
  if n >= 3 && n <= 10 { return loopWeights[n - 3][j] }
  let u = cos(2 * .pi / Double(n) * Double(j))
  let l = lambda(n)
  let a = 1 / l - 1.5 + u
  return 2 * l * l * l / (Double(n) * (1 - l)) * (1 + u) * a * a
}

/// One level of subdivision: the fine mesh plus a sparse matrix from coarse to fine values
public struct TriangleSubdivision {
  public let coarse: TriangleSoup
  public let fine: TriangleSoup
  // Sparse rows: fine vertex -> [(coarse vertex, weight)]
  let rowStart: [Int32]
  let cols: [Int32]
  let weights: [Double]

  public init(_ coarse: TriangleSoup, corners: Set<Int32> = [], standard: Bool = false) {
    self.coarse = coarse
    let (segments, segIndex) = coarse.segmentIndex()
    let offset = coarse.nodes
    func edge(_ a: Int32, _ b: Int32) -> Int32 {
      Int32(offset) + segIndex.get(min(a, b), max(a, b))!
    }
    var fineTris: [Tri] = []
    fineTris.reserveCapacity(4 * coarse.tris.count)
    for t in coarse.tris {
      let e0 = edge(t.x, t.y), e1 = edge(t.y, t.z), e2 = edge(t.z, t.x)
      fineTris.append(Tri(t.x, e0, e2))
      fineTris.append(Tri(e0, t.y, e1))
      fineTris.append(Tri(e2, e1, t.z))
      fineTris.append(Tri(e0, e1, e2))
    }
    fine = TriangleSoup(fineTris)
    // The vertices opposite each interior edge, for the standard edge rule
    var opposite = [SIMD2<Int32>](repeating: SIMD2(-1, -1), count: standard ? segments.count : 0)
    if standard {
      for t in coarse.tris {
        for (a, b, c) in [(t.x, t.y, t.z), (t.y, t.z, t.x), (t.z, t.x, t.y)] {
          let i = Int(segIndex.get(min(a, b), max(a, b))!)
          if opposite[i].x < 0 { opposite[i].x = c } else { opposite[i].y = c }
        }
      }
    }

    // Weights
    let neighbors = coarse.sortedNeighbors()
    var boundaryNeighbors = [[Int32]](repeating: [], count: offset)
    for s in coarse.boundarySegments() {
      boundaryNeighbors[Int(s.x)].append(s.y)
      boundaryNeighbors[Int(s.y)].append(s.x)
    }
    var rowStart: [Int32] = [0]
    var cols: [Int32] = []
    var weights: [Double] = []
    rowStart.reserveCapacity(offset + segments.count + 1)
    // Small sparse row with linear lookup (rows have at most a few dozen entries)
    struct Row {
      var keys: [Int32] = []
      var values: [Double] = []
      subscript(k: Int32) -> Double {
        get { keys.firstIndex(of: k).map { values[$0] } ?? 0 }
        set {
          if let i = keys.firstIndex(of: k) { values[i] = newValue } else { keys.append(k); values.append(newValue) }
        }
      }
      subscript(k: Int32, default d: Double) -> Double {
        get { self[k] }
        set { self[k] = newValue }
      }
    }
    var row = Row()
    func flush() {
      for i in row.keys.indices.sorted(by: { row.keys[$0] < row.keys[$1] }) {
        cols.append(row.keys[i])
        weights.append(row.values[i])
      }
      rowStart.append(Int32(cols.count))
      row.keys.removeAll(keepingCapacity: true)
      row.values.removeAll(keepingCapacity: true)
    }
    for i in 0..<offset {
      let ni = neighbors[i], bi = boundaryNeighbors[i]
      if ni.isEmpty || corners.contains(Int32(i)) || (!bi.isEmpty && bi.count != 2) {
        row[Int32(i)] = 1
      } else if bi.count == 2 {
        row[Int32(i)] = 0.75
        row[bi[0], default: 0] += 0.125
        row[bi[1], default: 0] += 0.125
      } else {
        let alpha = standard ? standardLoopAlpha(ni.count) : newLoopAlpha(ni.count)
        row[Int32(i)] = alpha
        let other = (1 - alpha) / Double(ni.count)
        for j in ni { row[j] = other }
      }
      flush()
    }
    for e in segments {
      let n = [neighbors[Int(e.x)], neighbors[Int(e.y)]]
      let b0 = boundaryNeighbors[Int(e.x)], b1 = boundaryNeighbors[Int(e.y)]
      if !b0.isEmpty && !b1.isEmpty && b0.contains(e.y) {
        row[e.x] = 0.5
        row[e.y] = 0.5
      } else if standard {
        let o = opposite[Int(segIndex.get(min(e.x, e.y), max(e.x, e.y))!)]
        row[e.x] = 0.375
        row[e.y] = 0.375
        row[o.x] = 0.125
        row[o.y] = 0.125
      } else if n[0].count == 6 && n[1].count == 6 {
        let j = n[0].firstIndex(of: e.y)!
        let c0 = n[0][(j + 5) % 6], c1 = n[0][(j + 1) % 6]
        row[e.x] = 0.375
        row[e.y] = 0.375
        row[c0] = 0.125
        row[c1] = 0.125
      } else {
        let factor = n[0].count != 6 && n[1].count != 6 ? 0.5 : 1
        let ends = [e.x, e.y]
        for k in 0..<2 where n[k].count != 6 {
          let m = n[k].count
          row[ends[k], default: 0] += factor * (1 - newLoopBeta(m))
          let start = n[k].firstIndex(of: ends[1 - k])!
          for j in 0..<m {
            row[n[k][(start + j) % m], default: 0] += factor * newLoopWeight(m, j)
          }
        }
      }
      flush()
    }
    self.rowStart = rowStart
    self.cols = cols
    self.weights = weights
  }

  public func apply<V: SIMDScalarOrVector>(_ x: [V]) -> [V] {
    precondition(x.count == coarse.nodes)
    let n = rowStart.count - 1
    var out = [V](repeating: .zero, count: n)
    for r in 0..<n {
      var s = V.zero
      for k in Int(rowStart[r])..<Int(rowStart[r + 1]) { s = s + V.scale(weights[k], x[Int(cols[k])]) }
      out[r] = s
    }
    return out
  }
}

/// Values that can be Loop subdivided
public protocol SIMDScalarOrVector {
  static var zero: Self { get }
  static func + (a: Self, b: Self) -> Self
  static func scale(_ w: Double, _ x: Self) -> Self
}
extension Double: SIMDScalarOrVector {
  public static func scale(_ w: Double, _ x: Double) -> Double { w * x }
}
extension SIMD3<Double>: SIMDScalarOrVector {
  public static func scale(_ w: Double, _ x: SIMD3<Double>) -> SIMD3<Double> { w * x }
}

/// Apply `levels` rounds of Loop subdivision to a mesh with positions and thicknesses
public func loopSmooth(_ mesh: TriangleSoup, _ X: [SIMD3<Double>], _ thick: [Double], levels: Int,
                       standard: Bool = false) -> (TriangleSoup, [SIMD3<Double>], [Double])
{
  var mesh = mesh, X = X, thick = thick
  for _ in 0..<levels {
    let sub = TriangleSubdivision(mesh, standard: standard)
    X = sub.apply(X)
    thick = sub.apply(thick)
    mesh = sub.fine
  }
  return (mesh, X, thick)
}
