// Progressive path traced view of one poster scene, shared by the Mac viewer and the iPhone app. While the
// camera moves we trace 1 sample per pixel at reduced resolution; once it has been still for a moment we
// restart at full resolution and keep accumulating samples until `maxSamples`, then stop drawing.
//
// Mac: drag to orbit, shift-drag or right-drag to pan, scroll or pinch to zoom, R to reset, D toggles denoising.
// iPhone: one finger orbits, two fingers pan, pinch zooms, twist rolls, double tap resets.

import Foundation
import MetalKit
import os
import simd
import FractalGeometry
import FractalRender

#if os(macOS)
import AppKit
public typealias PlatformLabel = NSTextField
#else
import UIKit
public typealias PlatformLabel = UILabel
#endif

@MainActor
public final class FractalView: MTKView, MTKViewDelegate {
  public let scene: PosterScene
  public private(set) var renderer: Renderer?
  var building = false
  public var orbit: OrbitCamera
  public let initial: OrbitCamera
  var lastMove = Date.distantPast
  var moving = false
  public private(set) var full: Renderer.Accumulator?
  var preview: Renderer.Accumulator?
  // Denoising: G-buffers and denoised copies for the preview and the early full resolution image
  var denoiser: Denoiser?, previewDenoiser: Denoiser?
  var previewG: GBuffer?, previewOut: Renderer.Accumulator?
  var fullG: GBuffer?, fullOut: Renderer.Accumulator?
  /// Edge-avoiding a-trous denoising of the drag preview and of the first samples after it (D toggles on Mac)
  public var denoise = true
  /// The full resolution image fades from denoised to raw by this many samples
  public var denoiseFadeSamples = 256
  /// After the camera stops, keep showing the (temporally converging) preview until the full image has this many
  public var handoffSamples = 8
  var exposure: (scale: Float, white: Float)? = nil
  var inFlight = 0
  /// Samples in the image last shown, so a converged image isn't redrawn
  var shownSamples = -1
  let status = PlatformLabel()
  var frameTimes: [Double] = []
  var lastFrame = Date()
  /// Stop refining here. The phone stops sooner to save battery and heat.
  public var maxSamples: Int
  /// Adaptive sampling: a pixel stops getting samples once its estimated error (in display units, 0 to 1, after
  /// tonemapping and an approximate gamma) falls below this; 0 traces every pixel to maxSamples
  public var adaptiveThreshold: Float = 0.002
  /// Samples before any pixel may retire
  public var adaptiveMinSamples = 32

  /// A pass split into bands: the next band to trace (0: none pending), how many, and the pass's arguments
  var band = 0, bands = 1, bandSamples = 1, bandGBuffer = false
  /// Most bands a pass is split into
  public var maxBands = 8

  /// Commit a frame's command buffer, counting it in flight; refining frames' GPU times steer pathScale, unless
  /// a drag cancelled their work
  func commitRefine(_ cb: MTLCommandBuffer, renderer: Renderer, refining: Bool = true) {
    inFlight += 1
    let name = scene.name
    let epoch = renderer.epoch
    cb.addCompletedHandler { cb in
      let gpu = cb.gpuEndTime - cb.gpuStartTime
      if let e = cb.error { print("\(name): GPU error: \(e)"); FractalView.perfLogger.error("\(name, privacy: .public): GPU error: \(String(describing: e), privacy: .public)") }
      Task { @MainActor in
        self.inFlight -= 1
        self.statGPU.append(gpu)
        if refining && gpu > 0 && renderer.epoch == epoch {
          self.pathScale = min(8, max(0.02, self.pathScale * min(1.25, max(0.5, self.refineFrameTime / gpu))))
        }
      }
    }
    cb.commit()
  }

  /// Whether the still image needs no more samples: every pixel converged, or maxSamples reached
  func refineDone(_ acc: Renderer.Accumulator) -> Bool {
    acc.samples >= maxSamples || (acc.adaptive.map { $0.updatedAt > 0 && $0.activeCount == 0 } ?? false)
  }
  /// Linear downscale while moving
  public var previewScale: Int
  /// Rough per frame work while refining
  public var pathsPerFrame = 2_000_000
  /// Scales pathsPerFrame to keep refining frames near refineFrameTime of GPU time: the pixels left late in
  /// adaptive sampling (glints, edges) cost several times an average path
  var pathScale = 1.0
  public var refineFrameTime = 0.025
  // Performance log, once a second while drawing: stdout (devicectl --console) and the unified log
  // (subsystem: the app's bundle ID, category perf)
  static let perfLogger = Logger(subsystem: Bundle.main.bundleIdentifier ?? "path", category: "perf")
  var statFrames = 0
  var statGPU: [Double] = []
  var statStart = Date()
  var statMoving = 0
  /// Called when the scene's renderer is ready, with the build time
  public var onReady: ((TimeInterval) -> Void)?

  public init(scene: PosterScene) {
    self.scene = scene
    orbit = OrbitCamera(scene.camera)
    initial = orbit
    #if os(macOS)
    maxSamples = 1 << 16
    previewScale = 2
    #else
    maxSamples = 4096
    previewScale = 3
    #endif
    let device = MTLCreateSystemDefaultDevice()!
    super.init(frame: CGRect(x: 0, y: 0, width: 1200, height: 900), device: device)
    delegate = self
    framebufferOnly = false
    colorPixelFormat = .bgra8Unorm
    preferredFramesPerSecond = 60
    autoResizeDrawable = true
    setupStatus()
    setupInput()
    setStatus("\(scene.name): waiting")
  }

  required init(coder: NSCoder) { fatalError() }

  func setupStatus() {
    status.translatesAutoresizingMaskIntoConstraints = false
    status.textColor = .white
    #if os(macOS)
    status.isEditable = false
    status.isBordered = false
    status.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
    status.backgroundColor = NSColor.black.withAlphaComponent(0.4)
    status.drawsBackground = true
    #else
    status.font = .monospacedSystemFont(ofSize: 11, weight: .regular)
    status.backgroundColor = UIColor.black.withAlphaComponent(0.4)
    status.layer.cornerRadius = 4
    status.clipsToBounds = true
    #endif
    addSubview(status)
    #if os(macOS)
    let bottom = status.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -8)
    #else
    let bottom = status.bottomAnchor.constraint(equalTo: safeAreaLayoutGuide.bottomAnchor, constant: -8)
    #endif
    #if os(iOS)
    status.adjustsFontSizeToFitWidth = true
    status.minimumScaleFactor = 0.6
    #endif
    NSLayoutConstraint.activate([status.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8), bottom,
                                 status.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -8)])
  }

  func setStatus(_ s: String) {
    #if os(macOS)
    status.stringValue = s
    #else
    status.text = " \(s) "
    #endif
  }

  /// Build geometry and acceleration structures off the main thread, once
  func ensureBuilt() {
    guard renderer == nil, !building else { return }
    building = true
    setStatus("\(scene.name): building geometry…")
    let scene = self.scene
    Task.detached(priority: .userInitiated) {
      do {
        let start = Date()
        let surface = SurfaceCache.shared.surface(scene)
        let r = try Renderer(surface: surface, settings: RenderSettings(scene: scene))
        let t = Date().timeIntervalSince(start)
        await MainActor.run {
          self.renderer = r
          self.building = false
          self.full?.reset()
          self.shownSamples = -1
          self.perf(String(format: "%@ ready in %.1f s (%d reps, %d instances)", scene.name, t,
                           surface.reps.count, surface.instanceCount))
          self.onReady?(t)
        }
      } catch {
        await MainActor.run { self.setStatus("\(scene.name): \(error)") }
      }
    }
  }

  /// Free the renderer (and its GPU memory); it is rebuilt when the view is shown again
  public func releaseRenderer() {
    guard !building else { return }
    renderer = nil
    denoiser = nil
    previewDenoiser = nil
    full = nil
    preview = nil
    previewG = nil; previewOut = nil; fullG = nil; fullOut = nil
    shownSamples = -1
  }

  func perf(_ s: String) {
    print(s)
    Self.perfLogger.info("\(s, privacy: .public)")
  }

  public func cameraChanged() {
    lastMove = Date()
    if !moving { renderer?.cancel() }  // Skip refine work still queued on the GPU
    moving = true
  }

  public func resetCamera() {
    orbit = initial
    cameraChanged()
  }

  // MARK: Rendering

  public nonisolated func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {
    MainActor.assumeIsolated {
      self.full = nil
      self.preview = nil
      self.previewG = nil; self.previewOut = nil; self.fullG = nil; self.fullOut = nil
      self.shownSamples = -1
    }
  }

  public nonisolated func draw(in view: MTKView) {
    MainActor.assumeIsolated { self.frame() }
  }

  var visible: Bool {
    #if os(macOS)
    guard let window, window.occlusionState.contains(.visible) else { return false }
    return window.tabGroup?.selectedWindow.map { $0 === window } ?? true
    #else
    return window != nil && !isHidden
    #endif
  }

  func frame() {
    guard visible else { return }
    ensureBuilt()
    guard let renderer, inFlight < 2 else { return }
    let size = drawableSize
    let w = Int(size.width), h = Int(size.height)
    guard w > 0, h > 0 else { return }
    if moving && Date().timeIntervalSince(lastMove) > 0.15 {
      moving = false
      full?.reset()
      band = 0
      shownSamples = -1
    }
    // A converged image that is already on screen needs no more work
    if !moving, band == 0, let full, full.width == w, full.height == h, refineDone(full),
       shownSamples == full.samples {
      return
    }
    let camera = orbit.camera
    let cb = renderer.makeCommandBuffer()
    if denoiser == nil {
      denoiser = Denoiser(renderer: renderer)
      denoiser!.edgeRaw = true
      previewDenoiser = Denoiser(renderer: renderer)
    }
    let acc: Renderer.Accumulator
    var shown: Renderer.Accumulator

    /// One reduced resolution frame at 1 spp: with denoising, jittered and temporally reused (SVGF style
    /// reprojection plus temporal antialiasing)
    func previewFrame() -> Renderer.Accumulator {
      let pw = max(1, w / previewScale), ph = max(1, h / previewScale)
      if preview == nil || preview!.width != pw || preview!.height != ph {
        preview = renderer.makeAccumulator(width: pw, height: ph)
        previewG = renderer.makeGBuffer(width: pw, height: ph)
        previewOut = renderer.makeAccumulator(width: pw, height: ph)
      }
      let p = preview!
      p.reset()
      guard denoise else {
        renderer.encode(cb, camera: camera, fullWidth: pw, fullHeight: ph, acc: p, samples: 1)
        return p
      }
      let jitter = previewDenoiser!.nextJitter()
      renderer.encode(cb, camera: camera, fullWidth: pw, fullHeight: ph, acc: p, samples: 1, gbuffer: previewG,
                      jitter: jitter)
      previewDenoiser!.encode(cb, acc: p, gbuffer: previewG!, out: previewOut!, camera: camera, jitter: jitter)
      return previewOut!
    }

    if moving {
      shown = previewFrame()
      acc = preview!
    } else {
      if full == nil || full!.width != w || full!.height != h {
        full = renderer.makeAccumulator(width: w, height: h)
        if adaptiveThreshold > 0 { renderer.enableAdaptive(full!) }
        fullG = renderer.makeGBuffer(width: w, height: h)
        fullOut = renderer.makeAccumulator(width: w, height: h)
      }
      acc = full!
      var passDone = false
      if band > 0 {
        // The next band of a pass split over several frames
        renderer.encode(cb, camera: camera, fullWidth: w, fullHeight: h, acc: acc, samples: bandSamples,
                        gbuffer: bandGBuffer ? fullG : nil, band: (band, bands), cancellable: true)
        band += 1
        if band == bands {
          band = 0
          passDone = true
        }
      } else if !refineDone(acc) {
        // Grow samples per frame as the image settles, but keep each frame near pathsPerFrame (over the pixels
        // still converging) so that the view stays responsive when the next drag starts. When even one sample
        // of every pixel is too much for a frame, split the pass into bands traced in successive frames.
        let paths = Double(pathsPerFrame) * pathScale
        let perPixel = paths / Double(max(1, acc.adaptive?.activeCount ?? (w * h)))
        var n = min(maxSamples - acc.samples, acc.samples < 4 ? 1 : min(max(1, Int(perPixel)), acc.samples / 4))
        if perPixel < 1 {
          n = 1
          bands = min(maxBands, Int((1 / perPixel).rounded(.up)))
        } else {
          bands = 1
        }
        bandSamples = n
        bandGBuffer = acc.samples == 0
        renderer.encode(cb, camera: camera, fullWidth: w, fullHeight: h, acc: acc, samples: n,
                        gbuffer: bandGBuffer ? fullG : nil, band: (0, bands), cancellable: true)
        if bands > 1 { band = 1 } else { passDone = true }
      }
      // Retire converged pixels: first after adaptiveMinSamples, then every eighth of the samples so far
      if passDone, let a = acc.adaptive, let ex = exposure, acc.samples >= adaptiveMinSamples,
         acc.samples - a.updatedAt >= max(8, acc.samples / 8) {
        renderer.encodeAdaptiveUpdate(cb, acc: acc, key: ex.scale, white: ex.white, threshold: adaptiveThreshold)
      }
      if band > 0 {
        // Mid pass: the image is inconsistent until the last band, so keep the last frame on screen
        commitRefine(cb, renderer: renderer)
        return
      }
      shown = acc
      if denoise && acc.samples < handoffSamples {
        shown = previewFrame()
      } else if denoise && acc.samples < denoiseFadeSamples {
        denoiser!.encode(cb, acc: acc, gbuffer: fullG!, out: fullOut!,
                         blend: Float(acc.samples) / Float(denoiseFadeSamples))
        shown = fullOut!
      }
    }
    if exposure == nil && !moving && acc.samples >= 4 {
      exposure = estimateExposure(acc)
    }
    let ex = exposure ?? (scale: 3, white: 20)
    guard let drawable = currentDrawable else {
      commitRefine(cb, renderer: renderer, refining: !moving && acc.samples >= 4)
      return
    }
    renderer.encodeTonemap(cb, acc: shown, texture: drawable.texture, key: ex.scale, logAverage: 1, white: ex.white)
    cb.present(drawable)
    commitRefine(cb, renderer: renderer, refining: !moving && acc.samples >= 4)
    shownSamples = moving ? -1 : acc.samples

    let now = Date()
    if now.timeIntervalSince(lastFrame) > 0.5 {  // Idle gap (converged image): start a fresh report
      statStart = now
      statFrames = 0
      statMoving = 0
    }
    statFrames += 1
    if moving { statMoving += 1 }
    if now.timeIntervalSince(statStart) >= 1 {
      let dt = now.timeIntervalSince(statStart)
      let gpu = statGPU.isEmpty ? 0 : statGPU.reduce(0, +) / Double(statGPU.count)
      let thermal = ["nominal", "fair", "serious", "critical"][ProcessInfo.processInfo.thermalState.rawValue]
      let active = 100 * Double(acc.adaptive?.activeCount ?? acc.width * acc.height) / Double(acc.width * acc.height)
      perf(String(format: "%@ %@%@ %.1f fps, gpu %.1f ms avg %.1f max, %.0f spp average (%d max) %dx%d, %.1f%% active, thermal %@",
                  scene.name, statMoving == statFrames ? "moving" : statMoving == 0 ? "refining" : "mixed",
                  denoise ? " denoised" : "", Double(statFrames) / dt, 1000 * gpu, 1000 * (statGPU.max() ?? 0),
                  acc.averageSamples, acc.samples, acc.width, acc.height, active, thermal))
      statFrames = 0
      statMoving = 0
      statGPU = []
      statStart = now
    }
    frameTimes.append(now.timeIntervalSince(lastFrame))
    lastFrame = now
    if frameTimes.count > 30 { frameTimes.removeFirst() }
    let fps = Double(frameTimes.count) / max(1e-6, frameTimes.reduce(0, +))
    // Short enough for a phone in portrait: the scene menu already names the scene
    let state = moving ? "moving" : refineDone(acc) ? "done" : "refining"
    var text = moving ? state : String(format: "%@  %.0f spp", state, acc.averageSamples)
    if !moving, let a = acc.adaptive, a.updatedAt > 0, !refineDone(acc) {
      text += String(format: "  %.0f%% left", 100 * Double(a.activeCount) / Double(acc.width * acc.height))
    }
    setStatus(" " + text + String(format: "  %.0f fps ", fps))
  }

  /// Reinhard parameters from the current image (key 0.3, as the posters), computed once per view
  func estimateExposure(_ acc: Renderer.Accumulator) -> (Float, Float) {
    let img = FloatImage(width: acc.width, height: acc.height, pixels: acc.pixels())
    let step = max(1, acc.width / 400)
    let small = FloatImage(width: acc.width / step, height: acc.height / step, pixels:
      (0..<(acc.height / step)).flatMap { y in (0..<(acc.width / step)).map { x in img[x * step, y * step] } })
    return small.reinhardParameters(key: 0.3)
  }

  /// The current refined image, if any samples have accumulated
  public func currentImage() -> FloatImage? {
    guard let acc = full, acc.samples > 0 else { return nil }
    return FloatImage(width: acc.width, height: acc.height, pixels: acc.pixels())
  }

  // MARK: Input

  var grab: OrbitCamera.Grab?
  var grabTouches = 0
  var lastPan = SIMD2<Double>.zero

  var viewSize: SIMD2<Double> { SIMD2(Double(bounds.width), Double(bounds.height)) }

  /// Depth of the surface at the center of the view, if any
  func centerDepth() -> Double? {
    let cam = orbit.camera
    let forward = orbit.rotation.act(SIMD3(0, 0, -1))
    guard let t = renderer?.pick(camera: cam, origin: cam.origin, direction: forward), t > 0.1 else { return nil }
    return t
  }

  /// Zoom anchor: the center surface's depth at the start of a zoom gesture, scaled along with the zoom
  var zoomDepth: Double?

  func beginZoom() { zoomDepth = centerDepth() }

  func zoom(_ factor: Double) {
    if let s = zoomDepth {
      orbit.zoom(factor, aboutDepth: s)
      zoomDepth = s * factor
    } else {
      orbit.zoom(factor)
    }
    cameraChanged()
  }

  /// Start grabbing whatever is under view point p (points, y down)
  func beginGrab(at p: SIMD2<Double>) {
    zoomDepth = nil  // The camera moves, so a zoom anchor from before is stale
    let size = viewSize
    let dir = orbit.rotation.act(orbit.ray(p, in: size))
    let cam = orbit.camera
    let hit = renderer?.pick(camera: cam, origin: cam.origin, direction: dir)
    grab = orbit.beginDrag(at: p, in: size, hit: hit, centerDepth: centerDepth())
    lastPan = p
  }

  func dragGrab(to p: SIMD2<Double>) {
    guard grab != nil else { return }
    orbit.drag(&grab!, by: p - lastPan)
    lastPan = p
    cameraChanged()
  }

  func panGrab(to p: SIMD2<Double>) {
    guard let grab else { return }
    let d = p - lastPan
    lastPan = p
    orbit.pan(dx: d.x, dy: d.y, depth: grab.depth, size: viewSize)
    cameraChanged()
  }

  #if os(macOS)
  func setupInput() {}

  public override var acceptsFirstResponder: Bool { true }

  func point(_ e: NSEvent) -> SIMD2<Double> {
    let p = convert(e.locationInWindow, from: nil)
    return SIMD2(Double(p.x), Double(bounds.height - p.y))
  }

  public override func mouseDown(with e: NSEvent) { beginGrab(at: point(e)) }
  public override func rightMouseDown(with e: NSEvent) { beginGrab(at: point(e)) }

  public override func mouseDragged(with e: NSEvent) {
    if e.modifierFlags.contains(.shift) { panGrab(to: point(e)) } else { dragGrab(to: point(e)) }
  }

  public override func rightMouseDragged(with e: NSEvent) { panGrab(to: point(e)) }

  public override func scrollWheel(with e: NSEvent) {
    if e.phase == .began || e.phase == [] || zoomDepth == nil { beginZoom() }
    zoom(exp(-0.01 * e.scrollingDeltaY))
  }

  public override func magnify(with e: NSEvent) {
    if e.phase == .began || zoomDepth == nil { beginZoom() }
    zoom(1 / (1 + e.magnification))
  }

  public override func keyDown(with e: NSEvent) {
    switch e.charactersIgnoringModifiers {
    case "r": resetCamera()
    case "d":
      denoise.toggle()
      shownSamples = -1
      full?.reset()
    default: super.keyDown(with: e)
    }
  }
  #else
  func setupInput() {
    isMultipleTouchEnabled = true
    let pan = UIPanGestureRecognizer(target: self, action: #selector(pan(_:)))
    pan.maximumNumberOfTouches = 2
    let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinch(_:)))
    let twist = UIRotationGestureRecognizer(target: self, action: #selector(twist(_:)))
    let tap = UITapGestureRecognizer(target: self, action: #selector(doubleTap(_:)))
    tap.numberOfTapsRequired = 2
    for g in [pan, pinch, twist, tap] as [UIGestureRecognizer] {
      g.delegate = self
      addGestureRecognizer(g)
    }
  }

  /// One finger orbits, holding the grabbed point under it; two fingers pan, holding it under their centroid.
  /// A change in finger count starts a fresh grab where the fingers are.
  @objc func pan(_ g: UIPanGestureRecognizer) {
    let loc = g.location(in: self)
    var p = SIMD2(Double(loc.x), Double(loc.y))
    switch g.state {
    case .began:
      // Recognition starts after some movement; grab where the touch went down
      let t = g.translation(in: self)
      p -= SIMD2(Double(t.x), Double(t.y))
      grabTouches = g.numberOfTouches
      beginGrab(at: p)
      if grabTouches == 1 { dragGrab(to: p + SIMD2(Double(t.x), Double(t.y))) }
    case .changed:
      if g.numberOfTouches != grabTouches {
        grabTouches = g.numberOfTouches
        beginGrab(at: p)
      } else if grabTouches == 1 {
        dragGrab(to: p)
      } else {
        panGrab(to: p)
      }
    default:
      grab = nil
    }
  }

  @objc func pinch(_ g: UIPinchGestureRecognizer) {
    if g.state == .began { beginZoom() }
    zoom(1 / max(0.01, g.scale))
    g.scale = 1
  }

  @objc func twist(_ g: UIRotationGestureRecognizer) {
    // Screen rotation is clockwise for positive angles; turning the camera the other way turns the scene with the fingers
    orbit.roll(-g.rotation)
    g.rotation = 0
    cameraChanged()
  }

  @objc func doubleTap(_ g: UITapGestureRecognizer) { resetCamera() }
  #endif
}

#if os(iOS)
extension FractalView: UIGestureRecognizerDelegate {
  /// Pinch, twist and two finger pan work together
  public nonisolated func gestureRecognizer(_ g: UIGestureRecognizer,
                                            shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
    true
  }
}
#endif
