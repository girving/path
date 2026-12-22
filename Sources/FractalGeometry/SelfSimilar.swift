// The surfaces are finite self-similar systems: a patch's representative and its children's representatives and
// relative transforms follow a fixed rule, except within a few levels of the bottom edge, where neighborhoods see
// the boundary. We learn the rules from a shallow build (milliseconds), check that they are closed, and expand
// them to any depth without classifying every patch.

import Foundation
import simd

/// Just the rule structure (no meshes), for building nested acceleration structures
public struct NestedRules: Sendable {
  public var roots: [(rep: Int32, transform: Mat4)]
  public var rules: [SelfSimilarRules.Key: [(rep: Int32, transform: Mat4)]]
  public var stages: Int
  public var branching: Int
  public var levels: Int

  public func children(_ rep: Int32, remaining: Int) -> [(rep: Int32, transform: Mat4)] {
    rules[SelfSimilarRules.Key(rep: rep, stage: Int32(min(remaining, stages)))]!
  }
}

public struct SelfSimilarRules {
  public struct Key: Hashable, Sendable {
    public var rep: Int32
    public var stage: Int32  // Levels below this patch, capped at `stages`
  }
  public var reps: [Representative]  // Transforms empty; final (color) order
  public var count: Int, interiorCount: Int, boundaryCount: Int
  public var branching: Int
  public var stages: Int
  public var roots: [(rep: Int32, transform: Mat4)]  // Level 0 patches
  public var rules: [Key: [(rep: Int32, transform: Mat4)]]  // Children in order, transforms relative to the parent
  public var learnedLevel: Int
}

enum RuleError: Error { case conflict, missing }

/// Learn rules from the surface truncated at `level`, valid for any depth >= level
func learnRules(_ p: SurfaceParams, level: Int, stages: Int) throws -> SelfSimilarRules {
  let r = buildRepresentatives(p, meshLevel: level)
  let b = r.branching, c = r.closed ? 1 : 0
  var rules = [SelfSimilarRules.Key: [(rep: Int32, transform: Mat4)]]()
  var start = 0, n = r.base - (1 - c)
  let roots = (0..<n).map { (rep: r.patchRep[$0], transform: r.patchTransform[$0]) }
  for k in 0..<(level - 1) {
    let stage = Int32(min(level - 1 - k, stages))
    for i in 0..<n {
      let parent = start + i
      let P = r.patchTransform[parent].inverse
      let children = (0..<b).map { j -> (rep: Int32, transform: Mat4) in
        let child = start + n + b * i + j
        return (r.patchRep[child], P * r.patchTransform[child])
      }
      let key = SelfSimilarRules.Key(rep: r.patchRep[parent], stage: stage)
      if let known = rules[key] {
        for (x, y) in zip(known, children) where x.rep != y.rep || maxAbsDiff(x.transform, y.transform) > 1e-6 {
          throw RuleError.conflict
        }
      } else {
        rules[key] = children
      }
    }
    start += n
    n *= b
  }
  var reps = r.reps
  for i in reps.indices { reps[i].transforms = [] }
  return SelfSimilarRules(reps: reps, count: r.count, interiorCount: r.interiorCount, boundaryCount: r.boundaryCount,
                          branching: b, stages: stages, roots: roots, rules: rules, learnedLevel: level)
}

func maxAbsDiff(_ a: Mat4, _ b: Mat4) -> Double {
  var x = 0.0
  for i in 0..<4 { for j in 0..<4 { x = max(x, abs(a[i][j] - b[i][j])) } }
  return x
}

extension SelfSimilarRules {
  /// Whether every state reachable in a surface of `levels` levels has a rule (simulated level by level on sets
  /// of representatives, which is cheap)
  func closed(levels: Int) -> Bool {
    var frontier = Set(roots.map(\.rep))
    for k in 0..<(levels - 1) {
      let stage = Int32(min(levels - 1 - k, stages))
      var next = Set<Int32>()
      for rep in frontier {
        guard let children = rules[Key(rep: rep, stage: stage)] else { return false }
        for ch in children { next.insert(ch.rep) }
      }
      frontier = next
    }
    return true
  }

  /// Representatives with their instance transforms for a surface of `levels` levels
  public func expand(levels: Int, colorByLevel: Bool = false) -> Representatives {
    var reps = self.reps
    if colorByLevel { for i in reps.indices { reps[i].colors = [] } }
    func visit(_ rep: Int32, _ T: Mat4, _ remaining: Int) {
      reps[Int(rep)].transforms.append(T)
      if colorByLevel { reps[Int(rep)].colors!.append(Int32(levels - 1 - remaining)) }
      if remaining == 0 { return }
      let key = Key(rep: rep, stage: Int32(min(remaining, stages)))
      for ch in rules[key]! { visit(ch.rep, T * ch.transform, remaining - 1) }
    }
    for root in roots { visit(root.rep, root.transform, levels - 1) }
    let patches = reps.reduce(0) { $0 + $1.transforms.count }
    var r = Representatives(reps: reps, count: count, interiorCount: interiorCount, boundaryCount: boundaryCount,
                            patchCount: patches)
    if colorByLevel { r.colorCount = levels }
    return r
  }
}

/// Learn rules at the shallowest level that gives closed, conflict free rules for `p.level` levels
public func selfSimilarRules(_ p: SurfaceParams, stages: Int = 3) -> SelfSimilarRules {
  let system = LSystem(p.type)
  let curves = system.iterate(levels: 1)
  let open = system.closed ? 0 : 1
  let b = max(2, (curves[1].count - open) / (curves[0].count - open))
  // Start where the shallow mesh has a few thousand patches
  var level = max(stages + 3, min(p.level, Int((log(4000.0) / log(Double(b))).rounded(.up))))
  while true {
    if level >= p.level { return try! learnRules(p, level: p.level, stages: stages) }
    if let rules = try? learnRules(p, level: level, stages: stages), rules.closed(levels: p.level) { return rules }
    level += 1
  }
}

/// Representatives via learned rules: same result as buildRepresentatives, far faster for deep surfaces. With
/// `nested`, instances are only expanded to `flatLevels` (enough for the ground plane), and the rules come along
/// for nested instancing.
public func buildRepresentativesSelfSimilar(_ p: SurfaceParams, flatLevels: Int? = nil) -> (Representatives, NestedRules) {
  let rules = timed("learn rules") { selfSimilarRules(p) }
  log("  rules learned at level \(rules.learnedLevel): \(rules.rules.count) rules")
  let r = timed("expand") { rules.expand(levels: min(p.level, flatLevels ?? p.level), colorByLevel: p.colorByLevel) }
  return (r, NestedRules(roots: rules.roots, rules: rules.rules, stages: rules.stages, branching: rules.branching,
                         levels: p.level))
}
