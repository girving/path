path
====

[![build](https://github.com/girving/path/actions/workflows/build.yml/badge.svg)](https://github.com/girving/path/actions/workflows/build.yml)

A GPU path tracer, in Swift and Metal, for the developed fractal surfaces of

* [Geoffrey Irving and Henry Segerman, "Developing fractal curves"](http://naml.us/~irving/papers/irving_segerman2012_fractal.pdf)

It reproduces the posters in [girving/poster](https://github.com/girving/poster), originally rendered with
Mitsuba 0.4 from geometry built by [otherlab/fractal](https://github.com/otherlab/fractal), nearly pixel for pixel
and in seconds per image. It also has an interactive viewer for the Mac and an iPhone app (`path`). Each refines
progressively when the camera stops moving, with an edge-aware temporal denoiser for the preview while it moves.

| | | |
|:-:|:-:|:-:|
| <img src="images/dragon-front.jpg" width="280"><br>Dragon curve | <img src="images/dragon-gold.jpg" width="280"><br>Gold dragon curve | <img src="images/koch-side.jpg" width="280"><br>Koch snowflake |
| <img src="images/gosper-front.jpg" width="280"><br>Gosper curve, front | <img src="images/gosper-back.jpg" width="280"><br>Gosper curve, back | <img src="images/gosper-other.jpg" width="280"><br>Gosper curve, another view |
| <img src="images/gosper-side.jpg" width="280"><br>Gosper curve, side | <img src="images/sphere-flake.jpg" width="280"><br>Sphere flake in ruby | <img src="images/coral.jpg" width="280"><br>Coral (pentadendrite) |

Every scene in the app's menu, rendered by this path tracer (1200×900, 512 samples per pixel, 2 to 10 s each).
The first seven are the posters; the original Mitsuba renders are in [girving/poster](https://github.com/girving/poster).
Regenerate them with `.build/release/fractal render <scene> --width 1200 --height 900 --spp 512`.

Usage
-----

You need macOS 27 and Xcode with Swift 6.2. Comparisons read the Mitsuba renders from a checkout of
[girving/poster](https://github.com/girving/poster) next to this one (`../poster`), or from `$POSTER_DIR`.

```sh
swift build -c release
.build/release/fractal list                      # scenes: the posters, sphere-flake, coral
.build/release/fractal render koch-side --spp 256 -o koch.exr --png koch.png
.build/release/fractal compare koch-side         # render at the poster resolution, compare with Mitsuba
.build/release/fractal view                      # interactive viewer, one tab per scene
swift test
```

In the viewer, dragging rotates about the point under the cursor, keeping it under the cursor. The camera is a
quaternion, so there is no gimbal lock. Scroll or pinch to zoom; `S` saves the current view as EXR and PNG.

To build and install the iPhone app (it needs `xcodegen`):

```sh
iOS/install.sh                                   # DEVICE=<udid> to pick another phone
```

How it works
------------

* **Geometry** (`Sources/FractalGeometry`): L-systems, branching meshes, and patches of the developed surface,
  instanced by similarity transforms. Each patch is a thickened Loop subdivision surface, using the same
  subdivision rules as geode, so triangles match the original pipeline. `SelfSimilar.swift` learns the finite
  set of self-similarity rules, so a surface at any depth builds in a fraction of a second.
* **Rendering** (`Sources/FractalRender`): a Metal path tracer matching Mitsuba 0.4's `path` integrator:
  * Hosek–Wilkie sun and sky, next-event estimation with MIS, diffuse, gold conductor and plastic ground BSDFs,
    Russian roulette, a Gaussian pixel filter.
  * Hardware ray tracing over two-level instancing.
  * Native OpenEXR output.
* **Viewer** (`Sources/FractalViewer`): progressive accumulation, GPU picking for exact drag tracking, an
  edge-aware à-trous denoiser with temporal reprojection, and temporal antialiasing. The Mac viewer and the
  iPhone app share it.
* **Deeper levels** (work in progress): `SelfSimilarTracer.swift` and `SelfSimilar.metal` trace the
  self-similar structure directly, in a shader. A ray re-enters a small cyclic graph of rule states instead of
  an explicit instance tree, so memory stays flat with depth and levels can be unbounded.

License
-------

See [girving/poster](https://github.com/girving/poster) for the posters themselves.
