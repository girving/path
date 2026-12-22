// Mac viewer: one native window tab per poster scene, each a FractalView (Sources/FractalViewer).
// Controls: drag to orbit, shift-drag or right-drag to pan, scroll or pinch to zoom, R to reset to the
// poster camera, S to save the current view (EXR + PNG).

import AppKit
import FractalGeometry
import FractalRender
import FractalViewer
import UniformTypeIdentifiers

/// FractalView plus saving through a sheet
@MainActor
final class MacFractalView: NSView {
  let view: FractalView

  init(scene: PosterScene) {
    view = FractalView(scene: scene)
    super.init(frame: NSRect(x: 0, y: 0, width: 1200, height: 900))
    view.translatesAutoresizingMaskIntoConstraints = false
    addSubview(view)
    NSLayoutConstraint.activate([
      view.leadingAnchor.constraint(equalTo: leadingAnchor), view.trailingAnchor.constraint(equalTo: trailingAnchor),
      view.topAnchor.constraint(equalTo: topAnchor), view.bottomAnchor.constraint(equalTo: bottomAnchor),
    ])
  }

  required init?(coder: NSCoder) { fatalError() }

  override func keyDown(with e: NSEvent) {
    if e.charactersIgnoringModifiers == "s" { save() } else { view.keyDown(with: e) }
  }

  func save() {
    guard let img = view.currentImage() else { return }
    let panel = NSSavePanel()
    panel.allowedContentTypes = [UTType(filenameExtension: "exr")!]
    panel.nameFieldStringValue = "\(view.scene.name).exr"
    panel.beginSheetModal(for: window!) { response in
      guard response == .OK, let url = panel.url else { return }
      do {
        try img.writeEXRFile(url)
        try img.tonemapped(key: 0.3).writePNG(url.deletingPathExtension().appendingPathExtension("png"))
      } catch {
        NSAlert(error: error).runModal()
      }
    }
  }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
  var windows: [NSWindow] = []
  let initial: String?

  init(initial: String?) { self.initial = initial }

  func applicationDidFinishLaunching(_ n: Notification) {
    NSWindow.allowsAutomaticWindowTabbing = true
    for scene in Posters.gallery {
      let w = NSWindow(contentRect: NSRect(x: 100, y: 100, width: 1200, height: 900),
                       styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
      w.title = scene.name
      w.tabbingIdentifier = "fractal"
      w.tabbingMode = .preferred
      w.contentView = MacFractalView(scene: scene)
      w.isReleasedWhenClosed = false
      if let first = windows.first {
        first.addTabbedWindow(w, ordered: .above)
      } else {
        w.center()
        w.makeKeyAndOrderFront(nil)
      }
      windows.append(w)
    }
    let start = windows.first { $0.title == initial } ?? windows[0]
    start.makeKeyAndOrderFront(nil)
    start.makeFirstResponder((start.contentView as? MacFractalView)?.view)
    NSApp.activate()
  }

  func applicationShouldTerminateAfterLastWindowClosed(_ app: NSApplication) -> Bool { true }
}

@MainActor
func makeMenu() -> NSMenu {
  let main = NSMenu()
  let appItem = NSMenuItem()
  main.addItem(appItem)
  let app = NSMenu()
  app.addItem(withTitle: "Quit Fractal", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
  appItem.submenu = app
  let windowItem = NSMenuItem()
  main.addItem(windowItem)
  let window = NSMenu(title: "Window")
  window.addItem(withTitle: "Show Previous Tab", action: #selector(NSWindow.selectPreviousTab(_:)), keyEquivalent: "{")
  window.addItem(withTitle: "Show Next Tab", action: #selector(NSWindow.selectNextTab(_:)), keyEquivalent: "}")
  windowItem.submenu = window
  NSApp.windowsMenu = window
  return main
}

func runViewer(initial: String?) {
  MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.regular)
    let delegate = AppDelegate(initial: initial)
    app.delegate = delegate
    app.mainMenu = makeMenu()
    app.run()
  }
}
