// Orbit camera with its orientation stored as a quaternion. Drags compose incremental rotations in camera
// space (an arcball), so there is no gimbal lock and no preferred up direction.

import simd
import FractalGeometry

/// Orbit camera: target, distance, and camera-to-world rotation (camera looks down its -z axis)
public struct OrbitCamera: Sendable {
  public var target: SIMD3<Double>
  public var distance: Double
  public var rotation: simd_quatd
  public var fov: Double

  public init(_ c: Camera) {
    target = c.target
    distance = simd_length(c.origin - c.target)
    let back = simd_normalize(c.origin - c.target)
    let right = simd_normalize(simd_cross(c.up, back))
    let up = simd_cross(back, right)
    rotation = simd_quatd(simd_double3x3(columns: (right, up, back)))
    fov = c.fov
  }

  public var camera: Camera {
    var c = Camera(origin: target + rotation.act(SIMD3(0, 0, distance)), target: target)
    c.up = rotation.act(SIMD3(0, 1, 0))
    c.fov = fov
    return c
  }

  /// Arcball: a drag of (dx,dy) points (y up) rotates about the camera space axis perpendicular to it
  public mutating func orbit(dx: Double, dy: Double, radiansPerPoint: Double) {
    let len = (dx * dx + dy * dy).squareRoot()
    guard len > 0 else { return }
    let axis = SIMD3(dy, -dx, 0) / len
    rotation = simd_normalize(rotation * simd_quatd(angle: len * radiansPerPoint, axis: axis))
  }

  /// Twist about the view direction (two finger rotate)
  public mutating func roll(_ angle: Double) {
    rotation = simd_normalize(rotation * simd_quatd(angle: angle, axis: SIMD3(0, 0, 1)))
  }

  /// Move the target with the view plane, so a drag of (dx,dy) points (y up) slides the scene under the cursor
  public mutating func pan(dx: Double, dy: Double, pointsPerRadian: Double) {
    let scale = distance * tan(fov * .pi / 360) / pointsPerRadian
    target -= rotation.act(SIMD3(dx, dy, 0)) * scale
  }

  public mutating func zoom(_ factor: Double) { distance *= factor }

  /// Move the pivot along the view axis to the given depth without moving the camera
  public mutating func repivot(depth: Double) {
    guard depth > 0 else { return }
    let eye = target + rotation.act(SIMD3(0, 0, distance))
    target = eye - rotation.act(SIMD3(0, 0, depth))
    distance = depth
  }

  /// Put the pivot behind the surface at the view center (depth s), at 1.5 s, like the center of a globe
  /// whose near side is what we touch. Surface points in front of the pivot move with a drag; ones at its
  /// depth sit on the globe's limb, where a drag can't carry them outward; ones behind it move against it.
  public mutating func pivotBehind(surfaceDepth s: Double) {
    repivot(depth: 1.5 * s)
  }

  /// Zoom by scaling the camera and pivot about the surface point at the view center (depth s): the camera
  /// approaches that surface without ever passing it, and the pivot stays proportionally behind it
  public mutating func zoom(_ factor: Double, aboutDepth s: Double) {
    let eye = target + rotation.act(SIMD3(0, 0, distance))
    let center = eye - rotation.act(SIMD3(0, 0, s))
    target = center + factor * (target - center)
    distance *= factor
  }

  // MARK: Grabbing
  //
  // In camera space the eye is at the origin looking down -z and the pivot (target) is at (0, 0, -distance).
  // A drag holds a point: the surface point touched, or for touches near the pivot (where rotation barely
  // moves the surface) a point on the arcball sphere about the pivot along the touch ray, on the side the
  // touched surface is on. Each drag step applies the smallest rotation about the pivot that moves the held
  // point's screen position by the finger's motion: damped least squares on the 2x3 map from rotation to screen
  // motion. Its result is a positive semidefinite transform of the finger motion, so the held point never
  // moves against the drag; it follows exactly where it can, and slows where it can't (near the pivot, or near
  // its own silhouette, past which no rotation about the pivot can carry it).

  /// Camera space direction of the ray through a view point (in points, y down) of a view of the given size
  public func ray(_ p: SIMD2<Double>, in size: SIMD2<Double>) -> SIMD3<Double> {
    let tanX = tan(fov * .pi / 360), tanY = tanX * size.y / size.x
    let sx = 2 * p.x / size.x - 1, sy = 1 - 2 * p.y / size.y
    return simd_normalize(SIMD3(sx * tanX, sy * tanY, -1))
  }

  public struct Grab: Sendable {
    let size: SIMD2<Double>
    /// Held point minus pivot, camera space, updated as the drag rotates the scene
    var offset: SIMD3<Double>
    /// Depth of the touched point along the view axis, for panning
    public let depth: Double
  }

  /// The arcball sphere's radius: 80% of the way to the nearer view edge at the pivot
  func arcballRadius(_ size: SIMD2<Double>) -> Double {
    0.8 * distance * tan(fov * .pi / 360) * min(1, size.y / size.x)
  }

  /// Start a drag at view point p. `hit` is the distance along the ray to the surface there, if any.
  public func grab(at p: SIMD2<Double>, in size: SIMD2<Double>, hit: Double?) -> Grab {
    let r = ray(p, in: size)
    let center = SIMD3(0, 0, -distance)
    let radius = arcballRadius(size)
    guard let hit, hit > 0 else {
      return Grab(size: size, offset: Self.spherePoint(r, center: center, radius: radius, back: false), depth: distance)
    }
    let q = hit * r
    if simd_length(q - center) >= radius {
      return Grab(size: size, offset: q - center, depth: -q.z)
    }
    let behind = -q.z > distance
    return Grab(size: size, offset: Self.spherePoint(r, center: center, radius: radius, back: behind), depth: -q.z)
  }

  /// Where the ray from the eye with direction r meets the sphere (as an offset from its center); off the
  /// sphere, the sphere point nearest the ray
  static func spherePoint(_ r: SIMD3<Double>, center: SIMD3<Double>, radius: Double, back: Bool) -> SIMD3<Double> {
    let b = simd_dot(r, center)
    let disc = b * b - simd_length_squared(center) + radius * radius
    if disc >= 0 {
      let s = back ? b + disc.squareRoot() : b - disc.squareRoot()
      return s * r - center
    }
    let q = b * r - center
    return q * (radius / simd_length(q))
  }

  /// The scene rotation (camera space axis times angle, about the pivot) that best moves the held point's
  /// screen position by `delta` points (y down)
  func dragRotation(_ g: Grab, delta: SIMD2<Double>) -> SIMD3<Double> {
    let a = g.offset
    let x = a + SIMD3(0, 0, -distance)          // Held point, camera space
    let z = max(1e-9, -x.z)
    let f = 0.5 * g.size.x / tan(fov * .pi / 360)  // Points per unit of x / depth
    // Screen motion (u right, v down) of a camera space displacement dx: J dx
    let J = simd_double3x2(rows: [SIMD3(f / z, 0, f * x.x / (z * z)), SIMD3(0, -f / z, -f * x.y / (z * z))])
    // Displacement of the held point for rotation vector w: w x a = S w
    let S = simd_double3x3(rows: [SIMD3(0, a.z, -a.y), SIMD3(-a.z, 0, a.x), SIMD3(a.y, -a.x, 0)])
    let M = J * S  // 2x3: rotation vector to screen motion
    // Damping: directions whose gain is well below an arcball point's are slowed rather than forced
    let gain = f * arcballRadius(g.size) / distance
    let lambda = 0.0625 * gain * gain
    let MMt = M * M.transpose + simd_double2x2(diagonal: SIMD2(repeating: lambda))
    return M.transpose * (MMt.inverse * delta)
  }

  /// Move the held point by `delta` points (y down) by rotating the scene about the pivot
  public mutating func drag(_ g: inout Grab, by delta: SIMD2<Double>) {
    let w = dragRotation(g, delta: delta)
    let angle = simd_length(w)
    guard angle > 0 else { return }
    let q = simd_quatd(angle: angle, axis: w / angle)
    g.offset = q.act(g.offset)
    rotation = simd_normalize(rotation * q.inverse)
  }

  /// Pan so that a point at the given view-axis depth follows a drag of (dx, dy) points (y down)
  public mutating func pan(dx: Double, dy: Double, depth: Double, size: SIMD2<Double>) {
    let scale = 2 * depth * tan(fov * .pi / 360) / size.x
    target -= rotation.act(SIMD3(dx, -dy, 0)) * scale
  }
}
