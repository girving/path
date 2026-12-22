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
@Test(arguments: [0.3, 0.6])
func grabbedPointFollowsFinger(depthFactor: Double) {
  let cam0 = OrbitCamera(Camera(origin: SIMD3(-49, 209, 83), target: SIMD3(2, -9, 58)))
  let size = SIMD2<Double>(390, 700)
  let start = SIMD2<Double>(150, 300)
  let hit = cam0.distance * depthFactor
  let eye = cam0.target + cam0.rotation.act(SIMD3(0, 0, cam0.distance))
  let world = eye + hit * cam0.rotation.act(cam0.ray(start, in: size))
  for d in [SIMD2<Double>(20, 10), SIMD2(-30, -40), SIMD2(5, 30)] {
    var cam = cam0
    var g = cam.beginDrag(at: start, in: size, hit: hit, centerDepth: cam0.distance)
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

/// Whatever part of the screen is touched, at whatever depth (nearer than the center surface, beside it, or far
/// behind it like distant ground), both the touched point and the surface at the view center move in the
/// direction of the drag: the touched point closely unless it is near the limb of its sphere about the pivot,
/// and neither ever against it
@Test(arguments: [0.3, 0.6, 1.0, 1.3, 2.0, 5.0])
func touchedPartAndCenterMoveWithDrag(depthFactor: Double) {
  let cam0 = OrbitCamera(Camera(origin: SIMD3(-49, 209, 83), target: SIMD3(2, -9, 58)))
  let size = SIMD2<Double>(390, 760)
  let s = cam0.distance  // Center surface depth
  let eye = cam0.target + cam0.rotation.act(SIMD3(0, 0, cam0.distance))
  let center = cam0.target
  for start in [SIMD2<Double>(195, 380), SIMD2(120, 300), SIMD2(300, 600), SIMD2(60, 700), SIMD2(330, 90),
                SIMD2(10, 10), SIMD2(380, 750)] {
    let r = cam0.ray(start, in: size)
    let hit = s * depthFactor / -r.z  // View depth = depthFactor * s
    let world = eye + hit * cam0.rotation.act(r)
    for k in 0..<8 {
      let angle = Double(k) * .pi / 4
      let d = SIMD2(cos(angle), sin(angle)) * 6
      var cam = cam0
      var g = cam.beginDrag(at: start, in: size, hit: hit, centerDepth: s)
      // The touched point starts well on the near side of its sphere about the new pivot
      let offset = hit * r - SIMD3(0, 0, -cam.distance)
      let limb = acos(simd_dot(simd_normalize(offset), -r)) * 180 / .pi
      let close = simd_length(offset) >= cam.arcballRadius(size) ? limb < 65 : true
      dragSteps(&cam, &g, d)
      for (name, p, minCos) in [("touched", world, close ? 0.7 : 0), ("center", center, 0)] {
        let moved = project(cam, p, size: size) - project(cam0, p, size: size)
        let cosine = simd_dot(moved, d) / max(1e-12, simd_length(moved) * simd_length(d))
        #expect(cosine > minCos, "\(name): depth \(depthFactor) at \(start) (limb \(limb)), drag \(d): moved \(moved)")
      }
    }
  }
}

/// A long drag never carries the held point over its limb, so the scene keeps turning the same way: each step's
/// rotation (in camera space) turns about the camera's up axis in the same sense, and never stalls for good
@Test func longDragNeverReverses() {
  let cam0 = OrbitCamera(Camera(origin: SIMD3(0, -50, 10), target: SIMD3(0, 0, 10)))
  let size = SIMD2<Double>(390, 760)
  for (start, depth) in [(SIMD2<Double>(195, 380), 0.9), (SIMD2(60, 600), 0.9), (SIMD2(370, 200), 3.0)] {
    var cam = cam0
    var g = cam.beginDrag(at: start, in: size, hit: cam0.distance * depth, centerDepth: cam0.distance)
    var total = 0.0
    for _ in 0..<400 {
      let before = cam.rotation
      cam.drag(&g, by: SIMD2(3, 0))
      let step = (before.inverse * cam.rotation).normalized  // Camera space rotation of the camera
      let turn = 2 * step.imag.y * (step.real < 0 ? -1 : 1)
      #expect(turn < 1e-12, "step turned the camera the wrong way by \(turn)")
      total -= turn
    }
    #expect(total > 1, "a long drag turned only \(total) radians")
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
