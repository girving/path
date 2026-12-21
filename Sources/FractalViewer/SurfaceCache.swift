import Foundation
import FractalGeometry

/// Geometry shared between tabs with the same surface; concurrent requests for one surface build it once
public final class SurfaceCache: @unchecked Sendable {
  public static let shared = SurfaceCache()
  private var cache: [String: Surface] = [:]
  private var pending: [String: NSCondition] = [:]
  private let lock = NSLock()

  public func surface(_ p: SurfaceParams) -> Surface {
    lock.lock()
    if let s = cache[p.key] {
      lock.unlock()
      return s
    }
    if let c = pending[p.key] {
      lock.unlock()
      c.lock()
      while true {
        lock.lock()
        if let s = cache[p.key] {
          lock.unlock()
          c.unlock()
          return s
        }
        lock.unlock()
        c.wait()
      }
    }
    let c = NSCondition()
    pending[p.key] = c
    lock.unlock()
    let s = buildSurface(p)
    lock.lock()
    cache[p.key] = s
    pending[p.key] = nil
    lock.unlock()
    c.lock()
    c.broadcast()
    c.unlock()
    return s
  }

  /// Drop cached geometry, keeping only the given surfaces (to bound memory on iPhone)
  public func keep(only keys: Set<String>) {
    lock.lock()
    cache = cache.filter { keys.contains($0.key) }
    lock.unlock()
  }
}
