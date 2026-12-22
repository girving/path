// path: the poster fractals on iPhone. A scene menu in the top left corner picks a scene; each scene is a
// progressive path traced FractalView (Sources/FractalViewer, shared with the Mac viewer). One finger orbits,
// two fingers pan, pinch zooms, twist rolls, double tap resets to the poster camera.

import SwiftUI
import FractalGeometry
import FractalViewer

@main
struct PathApp: App {
  var body: some SwiftUI.Scene {
    WindowGroup { ContentView() }
  }
}

/// Keeps a view per visited scene, and the renderers (geometry and GPU memory) of only the last few
@MainActor @Observable
final class Views {
  /// The last scene shown (or `-scene <name>` at launch)
  var selected: String = UserDefaults.standard.string(forKey: "scene").flatMap { Posters.named($0)?.name }
    ?? Posters.gallery[0].name
  private var views: [String: FractalView] = [:]
  private var recent: [String] = []
  let keepRenderers = 2

  func view(_ name: String) -> FractalView {
    if let v = views[name] { return v }
    let v = FractalView(scene: Posters.named(name)!)
    views[name] = v
    return v
  }

  func select(_ name: String) {
    selected = name
    UserDefaults.standard.set(name, forKey: "scene")
    recent.removeAll { $0 == name }
    recent.insert(name, at: 0)
    let kept = recent.prefix(keepRenderers)
    for (n, v) in views where !kept.contains(n) { v.releaseRenderer() }
    SurfaceCache.shared.keep(only: kept.compactMap { Posters.named($0) })
  }
}

func displayName(_ name: String) -> String {
  name.split(separator: "-").map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined(separator: " ")
}

struct ContentView: View {
  @State var views = Views()

  var body: some View {
    RenderView(view: views.view(views.selected))
      .ignoresSafeArea()
      .overlay(alignment: .topLeading) { sceneMenu.padding(.leading, 16).padding(.top, 4) }
      .background(.black)
      .preferredColorScheme(.dark)
      .statusBarHidden()
      .onAppear { views.select(views.selected) }
  }

  /// The current scene's name in a small glass capsule; tapping it lists every scene
  var sceneMenu: some View {
    Menu {
      Picker("Scene", selection: Binding(get: { views.selected }, set: { views.select($0) })) {
        ForEach(Posters.gallery, id: \.name) { Text(displayName($0.name)).tag($0.name) }
      }
    } label: {
      HStack(spacing: 5) {
        Text(displayName(views.selected))
        Image(systemName: "chevron.down").font(.system(size: 10, weight: .bold))
      }
      .font(.system(size: 14, weight: .semibold))
      .foregroundStyle(.white)
      .padding(.horizontal, 12)
      .padding(.vertical, 7)
      .glassEffect(.regular.interactive(), in: .capsule)
    }
  }
}

/// Hosts the selected FractalView; views persist across scene switches so their camera and samples survive
struct RenderView: UIViewRepresentable {
  let view: FractalView

  func makeUIView(context: Context) -> UIView {
    let container = UIView()
    container.backgroundColor = .black
    return container
  }

  func updateUIView(_ container: UIView, context: Context) {
    guard view.superview !== container else { return }
    container.subviews.forEach { $0.removeFromSuperview() }
    view.translatesAutoresizingMaskIntoConstraints = false
    container.addSubview(view)
    NSLayoutConstraint.activate([
      view.leadingAnchor.constraint(equalTo: container.leadingAnchor),
      view.trailingAnchor.constraint(equalTo: container.trailingAnchor),
      view.topAnchor.constraint(equalTo: container.topAnchor),
      view.bottomAnchor.constraint(equalTo: container.bottomAnchor),
    ])
  }
}
