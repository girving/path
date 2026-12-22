import Foundation
import FractalGeometry
import FractalRender

/// Geometry shared between tabs with the same surface; concurrent requests for one surface build it once
public final class SurfaceCache: @unchecked Sendable {
  public static let shared = SurfaceCache()
  /// Smooths and thickens representatives on the GPU
  static let leaves = try? LeafGenerator()
  private var cache: [String: Surface] = [:]
  private var pending: [String: NSCondition] = [:]
  private let lock = NSLock()

  /// The scene as the viewer builds it: triangle leaves (standard Loop rules, one shared leaf per distinct
  /// triangle neighborhood, generated on the GPU), which build in about a second at poster depth instead of
  /// tens of seconds and gigabytes per representative patch.
  public static func viewerScene(_ scene: PosterScene) -> PosterScene {
    var s = scene
    s.surface.triangleLeaves = true
    return s
  }

  public func surface(_ original: PosterScene) -> Surface {
    let scene = Self.viewerScene(original)
    let key = scene.geometryKey
    lock.lock()
    if let s = cache[key] {
      lock.unlock()
      return s
    }
    if let c = pending[key] {
      lock.unlock()
      c.lock()
      while true {
        lock.lock()
        if let s = cache[key] {
          lock.unlock()
          c.unlock()
          return s
        }
        lock.unlock()
        c.wait()
      }
    }
    let c = NSCondition()
    pending[key] = c
    lock.unlock()
    let s = buildSceneSurface(scene, leaves: Self.leaves)
    lock.lock()
    cache[key] = s
    pending[key] = nil
    lock.unlock()
    c.lock()
    c.broadcast()
    c.unlock()
    return s
  }

  /// Drop cached geometry except that of the given scenes (to bound memory on iPhone)
  public func keep(only scenes: [PosterScene]) {
    let keys = Set(scenes.map { Self.viewerScene($0).geometryKey })
    lock.lock()
    cache = cache.filter { keys.contains($0.key) }
    lock.unlock()
  }
}
