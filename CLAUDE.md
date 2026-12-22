# path

GPU path tracer (Swift + Metal) for the developed fractal surfaces of Irving and Segerman, "Developing fractal
curves" (http://naml.us/~irving/papers/irving_segerman2012_fractal.pdf). It reproduces the Mitsuba posters of
github.com/girving/poster nearly pixel for pixel. See README.md for usage.

## Related repositories

- `../poster` (github.com/girving/poster): the original Mitsuba renders (`renders/*.exr`) that
  `fractal compare` checks against, the scene definitions (`poster.txt`, `SConstruct`, `render-dragon`) that
  `Posters.swift` was ported from, and the poster LaTeX. Override its location with `$POSTER_DIR`.
- github.com/otherlab/fractal and geode: the original geometry pipeline (L-systems, Loop subdivision with geode's
  rules, thickening). FractalGeometry ports it; when geode differs from the standard scheme, match geode,
  because that is what the posters were rendered from. The paper explains the math.
- Mitsuba 0.4: the original renderer. The shaders match its `path` integrator, `sunsky` emitter and BSDFs.

## Design rules

- Path tracing is the only render mode. Changes to sampling must stay unbiased.
- Verification is `swift test -c release` and CI (`.github/workflows/build.yml`, named `build`): the render
  regression test compares six small frames (the posters at reduced depth, and the ruby sphere flake) against
  `Tests/FractalTests/References/` in about a tenth of a second. Don't run routine `fractal compare` checks
  against the Mitsuba posters; keep those for deliberate accuracy work. After an intended change to the
  images, regenerate the references (`UPDATE_REFERENCES=1 swift test -c release --filter RenderTests`), look at
  them, and say so in the commit.
- Prefer clean designs and quality over raw speed, then make the chosen design as fast as possible.
- The camera is a quaternion. Drags keep the grabbed point under the finger.
- SVG output (planned) is a pure image postprocess that knows nothing about geometry. An edge-respecting
  triangulation of the rendered image gets smooth gradient fills.
- Swift 6.2, macOS 27 and iOS 27 targets, 2-space indent, concise comments that explain why.

## Commands

- `swift build -c release`, `swift test -c release` (release so geometry is quick; testing stays enabled)
- `.build/release/fractal compare <scene>`: render and compare with the poster render (MAE in 8-bit units).
- `.build/release/fractal sphereflake`: the ruby sphere flake (`--levels`, `--width`, `--height`, `--spp`).
- `.build/release/fractal selfsim-bench <scene> --configs "flat;sw:K=1,b=parent" --levels 19`: time and check
  the deep-level tracer against flat instancing. `SS_*` environment variables switch experimental variants
  (see `SelfSimilarTracer.swift`).
- `iOS/install.sh`: build the `path` iPhone app and install it on a phone. The team, bundle ID and device come
  from `iOS/local.env`, which is not committed.

## Working notes

- GPU timing is sensitive to other GPU users, including other Claude sessions. Hold the shared lock
  `mkdir /tmp/gpu-bench.lock` (remove it after) around timed runs, keep each run under about 2 minutes, and
  repeat suspicious numbers.
- Don't commit build outputs (`.build`, `iOS/build`, the generated Xcode project).
- Push to GitHub only occasionally, batching several commits, to keep CI load low. Run `swift test -c release`
  locally before each commit instead.
