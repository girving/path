// The poster scenes: geometry from poster.txt, views and render settings from render-dragon and SConstruct

import Foundation
import simd

public enum Material: String, Sendable {
  case colors  // Diffuse, one random wheel color per representative
  case gold  // Smooth gold conductor
  case ruby  // Smooth dielectric with red absorption inside
  case roughGold  // Gold conductor with GGX microfacets (roughness)
  case leaf  // Thin two sided leaf: diffuse reflection and transmission under a glossy coat (roughness)
}

/// Geometry other than a developed fractal surface
public enum Shape: Sendable, Equatable {
  case sphereFlake(levels: Int)
  case sierpinski(levels: Int)
  case fern
}

public struct Camera: Sendable {
  public var origin: SIMD3<Double>
  public var target: SIMD3<Double>
  public var up = SIMD3<Double>(0, 0, 1)
  public var fov = 60.0  // Horizontal, degrees (Mitsuba's default fovAxis x)

  public init(origin: SIMD3<Double>, target: SIMD3<Double>) {
    self.origin = origin
    self.target = target
  }
}

public struct PosterScene: Sendable {
  public var name: String
  public var surface: SurfaceParams
  public var camera: Camera
  public var sunDirection = SIMD3<Double>(0.1, 0.1, 1)
  public var colorSeed: UInt32 = 1618
  public var material = Material.colors
  public var width: Int
  public var height: Int
  public var maxDepth = 10
  /// Reference render in ../renders, at its own resolution
  public var reference: String
  /// Other geometry instead of the fractal surface (which is then unused)
  public var shape: Shape? = nil
  public var groundDiffuse = 0.1
  /// GGX roughness for the rough gold and leaf materials
  public var roughness = 0.1
  /// Colors by level, from the base curve to the rim, interpolated over the surface's levels, instead of one
  /// color per representative: rgb is linear albedo, w the fraction of it transmitted (the leaf material)
  public var gradient: [SIMD4<Double>]? = nil

  public var sphereFlakeLevels: Int? {
    if case .sphereFlake(let levels) = shape { return levels }
    return nil
  }

  /// Identifies the geometry, for sharing it between scenes
  public var geometryKey: String { shape.map { "\($0)" } ?? sceneSurface.key }

  /// The surface parameters, colored by level when there is a gradient
  var sceneSurface: SurfaceParams {
    var p = surface
    p.colorByLevel = gradient != nil
    return p
  }

  /// The gradient sampled at each level
  func levelPalette() -> [SIMD4<Double>]? {
    guard let g = gradient else { return nil }
    let n = surface.level
    return (0..<n).map { level in
      let u = Double(level) / Double(max(1, n - 1)) * Double(g.count - 1)
      let i = min(Int(u), g.count - 2)
      return g[i] + (u - Double(i)) * (g[i + 1] - g[i])
    }
  }
}

/// The scene's geometry: its fractal surface, or its shape
public func buildSceneSurface(_ s: PosterScene, leaves: LeafEvaluator? = nil) -> Surface {
  switch s.shape {
  case .sphereFlake(let levels): return sphereFlakeSurface(levels: levels, radius: 1)
  case .sierpinski(let levels): return sierpinskiSurface(levels: levels)
  case .fern: return fernSurface()
  case nil:
    var surface = buildSurface(s.sceneSurface, leaves: leaves)
    surface.palette = s.levelPalette()
    return surface
  }
}

/// render-dragon's camera pullback: move the origin away from the target by a fraction of their distance
func pullback(_ o: SIMD3<Double>, _ t: SIMD3<Double>, _ f: Double) -> SIMD3<Double> { o + f * (o - t) }

public enum Posters {
  static var dragon: SurfaceParams {
    var p = SurfaceParams(type: .dragon, level: 19)
    p.scaleLevel = 17
    p.smooth = 5
    p.cornerShift = 0.05
    p.size = 150
    p.thickness = 0.025
    p.zScale = 0.5
    p.borderLayers = 8
    p.twoRing = true
    p.rotation = SIMD4(0, -0.9999999984957032, 5.4850649339629963e-05, 0)
    return p
  }

  static var koch: SurfaceParams {
    var p = SurfaceParams(type: .koch, level: 8)
    p.scaleLevel = 6
    p.smooth = 5
    p.borderLayers = 8
    p.thickness = 0.01
    p.rearrange = (80, 39)
    p.twoRing = true
    return p
  }

  static func gosper(level: Int, rotation: SIMD4<Double>, rearrange: (Int, Int)?) -> SurfaceParams {
    var p = SurfaceParams(type: .gosper, level: level)
    p.scaleLevel = 4
    p.smooth = 5
    p.cornerShift = 0.01
    p.thickness = 0.3
    p.borderLayers = 8
    p.twoRing = true
    p.rotation = rotation
    p.rearrange = rearrange
    return p
  }

  static let gosperFrontRotation = SIMD4<Double>(-5.4497675157361205e-09, -0.61958769628079802, 0.78492744035194328,
                                                 -5.7771780692661481e-09)
  static let gosperBackRotation = SIMD4<Double>(4.9634164601974635e-09, -0.9374474864151201, -0.3481267157429479,
                                                -1.0434993813479565e-08)
  static let gosperSideRotation = SIMD4<Double>(0.88225156371353819, -0.40498582943483014, 0.019493838923558819,
                                                0.23924599584114714)

  static let gosperOrigin = SIMD3<Double>(-37.548031375625783, 174.33524984605464, 94.06447355517362)
  static let gosperTarget = SIMD3<Double>(2.9977420980846889, -0.88814677571724876, 21.815315250732041)

  public static let all: [PosterScene] = {
    var scenes: [PosterScene] = []

    // Dragon front: view 'front' raises origin and target by 5 and pulls back by .1
    let dfO = SIMD3<Double>(-49.412825379531753, 208.92850880962186, 78.324132111435546 + 5)
    let dfT = SIMD3<Double>(1.8198107879612146, -9.5738105894434717, 53.519032449873805 + 5)
    let dragonCamera = Camera(origin: pullback(dfO, dfT, 0.1), target: dfT)
    scenes.append(PosterScene(name: "dragon-front", surface: dragon, camera: dragonCamera, colorSeed: 194514,
                              width: 8000, height: 6000, reference: "dragon-front.exr"))
    scenes.append(PosterScene(name: "dragon-gold", surface: dragon, camera: dragonCamera, material: .gold,
                              width: 8000, height: 6000, maxDepth: 20, reference: "dragon-gold"))

    // Koch side: pull back by .2, then rotate about the target by -10 degrees around z
    let kT = SIMD3<Double>(-6.5876712447798162, -17.224156513626859, 44.43756566063562)
    var kO = pullback(SIMD3(0.22170089213766708, 123.93437270853076, 180.33272525228978), kT, 0.2)
    let a = -10 * Double.pi / 180
    let d = kO - kT
    kO = kT + SIMD3(cos(a) * d.x - sin(a) * d.y, sin(a) * d.x + cos(a) * d.y, d.z)
    scenes.append(PosterScene(name: "koch-side", surface: koch, camera: Camera(origin: kO, target: kT),
                              colorSeed: 184853, width: 8000, height: 6000, reference: "koch-side.exr"))

    // Gosper views
    let front = gosper(level: 6, rotation: gosperFrontRotation, rearrange: (388, 494))
    let back = gosper(level: 6, rotation: gosperBackRotation, rearrange: (388, 494))
    let side = gosper(level: 5, rotation: gosperSideRotation, rearrange: nil)
    let gO = pullback(gosperOrigin, gosperTarget, 0.2)
    scenes.append(PosterScene(name: "gosper-front", surface: front, camera: Camera(origin: gO, target: gosperTarget),
                              colorSeed: 184811, width: 4000, height: 3000, reference: "gosper-front.exr"))
    var b = PosterScene(name: "gosper-back", surface: back, camera: Camera(origin: gO, target: gosperTarget),
                        colorSeed: 184811, width: 4000, height: 3000, reference: "gosper-back.exr")
    b.sunDirection = simd_normalize(simd_normalize(gO - gosperTarget) + SIMD3(0, 0, 0.25))
    scenes.append(b)
    let oT = SIMD3<Double>(4.2833936284253209, -10.03950863326339, 21.144571304972139)
    let oO = pullback(SIMD3(-128.8615749233883, -80.825171896664514, 131.82615051315565), oT, 0.3)
    scenes.append(PosterScene(name: "gosper-other", surface: front, camera: Camera(origin: oO, target: oT),
                              colorSeed: 184811, width: 4000, height: 3000, reference: "gosper-other.exr"))
    let sT = SIMD3<Double>(-1.8413109040436795, 8.757791108450121, 17.952745587243811)
    let sO = pullback(SIMD3(106.14852758526946, 184.76928051872716, 86.739813112730673), sT, 0.2)
    scenes.append(PosterScene(name: "gosper-side", surface: side, camera: Camera(origin: sO, target: sT),
                              colorSeed: 184811, width: 4000, height: 3000, reference: "gosper-side"))
    return scenes
  }()

  /// Haines' sphere flake in translucent ruby, lit from low behind so the balls glow
  public static let sphereFlake: PosterScene = {
    var camera = Camera(origin: SIMD3(6.6, -4.8, 4.6), target: SIMD3(0, 0, 1.25))
    camera.fov = 40
    var s = PosterScene(name: "sphere-flake", surface: SurfaceParams(type: .koch, level: 0), camera: camera,
                        sunDirection: SIMD3(-0.55, 0.75, 0.42), material: .ruby, width: 6000, height: 4500,
                        maxDepth: 48, reference: "")
    s.shape = .sphereFlake(levels: 6)
    s.groundDiffuse = 0.3
    return s
  }()

  /// The Sierpinski tetrahedron in slightly rough gold
  public static let sierpinski: PosterScene = {
    // Aim at the centroid (height 2·sqrt(2/3)/4), so orbiting turns the tetrahedron about its own center
    let center = SIMD3<Double>(0, 0, sqrt(2.0 / 3) / 2)
    var camera = Camera(origin: center + SIMD3(4.6, -2.6, 0.8), target: center)
    camera.fov = 40
    var s = PosterScene(name: "sierpinski", surface: SurfaceParams(type: .koch, level: 0), camera: camera,
                        sunDirection: SIMD3(0.3, -0.6, 0.75), material: .roughGold, width: 4000, height: 3000,
                        reference: "")
    s.shape = .sierpinski(levels: 8)
    s.groundDiffuse = 0.3
    s.roughness = 0.25
    return s
  }()

  /// A clump of tripinnate fern fronds, lit from behind so the leaves glow
  public static let fern: PosterScene = {
    var camera = Camera(origin: SIMD3(5.0, -4.6, 4.2), target: SIMD3(0, 0, 0.6))
    camera.fov = 45
    var s = PosterScene(name: "fern", surface: SurfaceParams(type: .koch, level: 0), camera: camera,
                        sunDirection: SIMD3(-0.5, 0.6, 0.5), material: .leaf, width: 4000, height: 3000,
                        maxDepth: 16, reference: "")
    s.shape = .fern
    s.groundDiffuse = 0.3
    s.roughness = 0.3
    return s
  }()

  /// A coral: the pentadendrite developed from a pentagon into one thin, smooth sheet, translucent and lit from
  /// behind so that it glows, colored by level from the deep base to the pale rim
  public static let coral: PosterScene = {
    var p = SurfaceParams(type: .pentadendrite, level: 7)
    p.scaleLevel = 5
    p.smooth = 5
    p.cornerShift = 0.05
    p.zScale = 0.9
    p.borderLayers = 8
    p.twoRing = true
    // Aim at the middle of the axis of symmetry, so orbiting turns the coral about itself
    let center = developedCenter(p)
    var camera = Camera(origin: center + SIMD3(74, -240, 328), target: center)
    camera.fov = 40
    var s = PosterScene(name: "coral", surface: p, camera: camera, sunDirection: SIMD3(-0.3, 0.8, 0.35),
                        material: .leaf, width: 4000, height: 3000, maxDepth: 16, reference: "")
    s.groundDiffuse = 0.02  // Dark and glossy, so the coral's reflection shows
    s.roughness = 0.3
    // Indigo, violet, pink, orange, cream; 0.6 of each transmitted
    s.gradient = [SIMD3(0.02, 0.02, 0.15), SIMD3(0.35, 0.03, 0.45), SIMD3(1, 0.12, 0.3), SIMD3(1, 0.55, 0.15),
                  SIMD3(1, 0.95, 0.75)].map { SIMD4($0, 0.6) }
    return s
  }()

  /// Everything the viewers show: the posters, then scenes without a Mitsuba reference
  public static let gallery: [PosterScene] = all + [sphereFlake, coral]
  /// Scenes kept out of the app menu but still renderable by name
  public static let hidden: [PosterScene] = [sierpinski, fern]

  public static func named(_ name: String) -> PosterScene? { (gallery + hidden).first { $0.name == name } }
}
