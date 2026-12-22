import Foundation
import FractalGeometry

/// Geometry shared between tabs with the same surface; concurrent requests for one surface build it once
public final class SurfaceCache: @unchecked Sendable {
  public static let shared = SurfaceCache()
  private var cache: [String: Surface] = [:]
  private var pending: [String: NSCondition] = [:]
  private let lock = NSLock()

  /// The scene as the viewer builds it. iPhone drops one subdivision level: the poster depth (smooth 5) takes
  /// about 40 s and over 4 GB to build there, and the phone kills the app; one level less is a quarter of it.
  public static func viewerScene(_ scene: PosterScene) -> PosterScene {
    var s = scene
    #if os(iOS)
    if s.sphereFlakeLevels == nil { s.surface.smooth = min(s.surface.smooth, 4) }
    #endif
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
    let s = buildSceneSurface(scene)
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
