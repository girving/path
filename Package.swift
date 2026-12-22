// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "path",
  platforms: [.macOS("27.0"), .iOS("27.0")],
  products: [
    .library(name: "FractalViewer", targets: ["FractalViewer"]),
  ],
  targets: [
    // Geometry: L-systems, branching meshes, patch instancing, Loop subdivision, thickening
    .target(name: "FractalGeometry"),
    // Metal path tracer, sun/sky model, images
    .target(name: "FractalRender", dependencies: ["FractalGeometry"], resources: [.copy("Shaders.metal"), .copy("SelfSimilar.metal"), .copy("Leaves.metal")]),
    // Interactive progressive viewer shared by the Mac tool and the iOS app (iOS/)
    .target(name: "FractalViewer", dependencies: ["FractalGeometry", "FractalRender"]),
    // Command line tool and Mac viewer
    .executableTarget(name: "fractal", dependencies: ["FractalGeometry", "FractalRender", "FractalViewer"]),
    .testTarget(name: "FractalTests", dependencies: ["FractalGeometry", "FractalRender", "FractalViewer"]),
  ]
)
