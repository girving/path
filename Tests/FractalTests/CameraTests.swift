import Testing
import simd
import FractalGeometry
@testable import FractalViewer

/// Project a world point to view points (y down)
func project(_ o: OrbitCamera, _ w: SIMD3<Double>, size: SIMD2<Double>) -> SIMD2<Double> {
  let eye = o.target + o.rotation.act(SIMD3(0, 0, o.distance))
  let c = o.rotation.inverse.act(w - eye)
  let tanX = tan(o.fov * .pi / 360), tanY = tanX * size.y / size.x
  let sx = c.x / -c.z / tanX, sy = c.y / -c.z / tanY
  return SIMD2((sx + 1) / 2 * size.x, (1 - sy) / 2 * size.y)
}

/// Drag in small steps, as touch events arrive
func dragSteps(_ cam: inout OrbitCamera, _ g: inout OrbitCamera.Grab, _ d: SIMD2<Double>, steps: Int = 6) {
  for _ in 0..<steps { cam.drag(&g, by: d / Double(steps)) }
}

/// Where the arcball isn't needed, the touched point follows the finger closely
@Test(arguments: [0.3, 1.9])
func grabbedPointFollowsFinger(depthFactor: Double) {
  let cam0 = OrbitCamera(Camera(origin: SIMD3(-49, 209, 83), target: SIMD3(2, -9, 58)))
  let size = SIMD2<Double>(390, 700)
  let start = SIMD2<Double>(150, 300)
  let hit = cam0.distance * depthFactor
  let eye = cam0.target + cam0.rotation.act(SIMD3(0, 0, cam0.distance))
  let world = eye + hit * cam0.rotation.act(cam0.ray(start, in: size))
  for d in [SIMD2<Double>(20, 10), SIMD2(-30, -40), SIMD2(5, 30)] {
    var cam = cam0
    var g = cam.grab(at: start, in: size, hit: hit)
    dragSteps(&cam, &g, d, steps: 40)
    let p = project(cam, world, size: size)
    #expect(simd_distance(p, start + d) < 0.1 * simd_length(d), "dragged by \(d), point at \(p - start)")
  }
}

@Test func panKeepsPointUnderFinger() {
  var cam = OrbitCamera(Camera(origin: SIMD3(10, -40, 20), target: SIMD3(0, 0, 5)))
  let size = SIMD2<Double>(400, 800), start = SIMD2<Double>(100, 500)
  let hit = cam.distance * 0.8
  let eye = cam.target + cam.rotation.act(SIMD3(0, 0, cam.distance))
  let world = eye + hit * cam.rotation.act(cam.ray(start, in: size))
  let g = cam.grab(at: start, in: size, hit: hit)
  cam.pan(dx: 37, dy: -21, depth: g.depth, size: size)
  #expect(simd_distance(project(cam, world, size: size), start + SIMD2(37, -21)) < 1e-6)
}

/// Touching the very center still rotates the scene
@Test func centerTouchRotates() {
  var cam = OrbitCamera(Camera(origin: SIMD3(0, -50, 10), target: SIMD3(0, 0, 10)))
  let size = SIMD2<Double>(400, 800)
  var g = cam.grab(at: SIMD2(200, 400), in: size, hit: cam.distance * 0.9)
  let r0 = cam.rotation
  dragSteps(&cam, &g, SIMD2(40, 0))
  #expect(abs(simd_dot(r0.vector, cam.rotation.vector)) < cos(0.05))
}

/// Whatever part of the screen is touched moves in the direction of the drag: closely unless the touched
/// point is near the limb of its sphere about the pivot (where no rotation about the pivot carries it outward),
/// and never against it
@Test(arguments: [0.3, 0.5, 0.7, 0.85, 1.3, 2.0])
func touchedPartMovesWithDrag(depthFactor: Double) {
  let cam0 = OrbitCamera(Camera(origin: SIMD3(-49, 209, 83), target: SIMD3(2, -9, 58)))
  let size = SIMD2<Double>(390, 760)
  for start in [SIMD2<Double>(195, 380), SIMD2(120, 300), SIMD2(300, 600), SIMD2(60, 700), SIMD2(330, 90)] {
    let r = cam0.ray(start, in: size)
    let hit = cam0.distance * depthFactor / -r.z  // View depth = depthFactor * distance
    let eye = cam0.target + cam0.rotation.act(SIMD3(0, 0, cam0.distance))
    let world = eye + hit * cam0.rotation.act(r)
    // Angle at the touched point between the pivot and the eye: 90 degrees is the limb
    let offset = hit * r - SIMD3(0, 0, -cam0.distance)
    let limb = acos(simd_dot(simd_normalize(offset), -r)) * 180 / .pi
    let close = simd_length(offset) >= cam0.arcballRadius(size) ? abs(limb - 90) > 25 : abs(depthFactor - 1) > 0.25
    for k in 0..<8 {
      let angle = Double(k) * .pi / 4
      let d = SIMD2(cos(angle), sin(angle)) * 6
      var cam = cam0
      var g = cam0.grab(at: start, in: size, hit: hit)
      dragSteps(&cam, &g, d)
      let moved = project(cam, world, size: size) - project(cam0, world, size: size)
      let cosine = simd_dot(moved, d) / max(1e-12, simd_length(moved) * simd_length(d))
      #expect(cosine > (close ? 0.7 : 0), "depth \(depthFactor) at \(start) (limb \(limb)), drag \(d): moved \(moved)")
    }
  }
}

@Test func zoomApproachesCenterSurfaceWithoutPassing() {
  var cam = OrbitCamera(Camera(origin: SIMD3(0, -50, 10), target: SIMD3(0, 0, 10)))
  let eye0 = cam.target + cam.rotation.act(SIMD3(0, 0, cam.distance))
  var s = 30.0  // Center surface depth
  let surface = eye0 + cam.rotation.act(SIMD3(0, 0, -s))
  for _ in 0..<50 {
    cam.zoom(0.8, aboutDepth: s)
    s *= 0.8
  }
  let eye = cam.target + cam.rotation.act(SIMD3(0, 0, cam.distance))
  #expect(simd_distance(eye + cam.rotation.act(SIMD3(0, 0, -s)), surface) < 1e-9)
  #expect(s > 0 && cam.distance > s)
}
