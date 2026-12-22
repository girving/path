// path: the poster fractals on iPhone. Chrome style tabs along the top pick a scene; each tab is a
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

/// Keeps a view per visited tab, and the renderers (geometry and GPU memory) of only the last few
@MainActor @Observable
final class Views {
  var selected: String = Posters.gallery[0].name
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
    recent.removeAll { $0 == name }
    recent.insert(name, at: 0)
    let kept = recent.prefix(keepRenderers)
    for (n, v) in views where !kept.contains(n) { v.releaseRenderer() }
    SurfaceCache.shared.keep(only: Set(kept.compactMap { Posters.named($0)?.geometryKey }))
  }
}

func displayName(_ name: String) -> String {
  name.split(separator: "-").map { $0.prefix(1).uppercased() + $0.dropFirst() }.joined(separator: " ")
}

struct ContentView: View {
  @State var views = Views()
  let strip = Color(white: 0.13)
  let active = Color(white: 0.3)

  var body: some View {
    VStack(spacing: 0) {
      tabs
      RenderView(view: views.view(views.selected))
        .ignoresSafeArea(edges: .bottom)
    }
    .background(strip)
    .preferredColorScheme(.dark)
    .onAppear { views.select(views.selected) }
  }

  var tabs: some View {
    ScrollViewReader { proxy in
      ScrollView(.horizontal, showsIndicators: false) {
        HStack(alignment: .bottom, spacing: 2) {
          ForEach(Posters.gallery, id: \.name) { scene in
            let on = scene.name == views.selected
            Text(displayName(scene.name))
              .font(.system(size: 13, weight: on ? .semibold : .regular))
              .foregroundStyle(on ? .white : Color(white: 0.7))
              .lineLimit(1)
              .padding(.horizontal, 14)
              .padding(.vertical, 8)
              .background(UnevenRoundedRectangle(topLeadingRadius: 9, topTrailingRadius: 9)
                .fill(on ? active : Color(white: 0.19)))
              .contentShape(Rectangle())
              .onTapGesture {
                views.select(scene.name)
                withAnimation { proxy.scrollTo(scene.name, anchor: .center) }
              }
              .id(scene.name)
          }
        }
        .padding(.horizontal, 8)
        .padding(.top, 4)
      }
      .overlay(alignment: .bottom) { active.frame(height: 2) }
    }
  }
}

/// Hosts the selected FractalView; views persist across tab switches so their camera and samples survive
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
