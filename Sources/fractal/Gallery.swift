// The README gallery: every scene in the app menu, tiled edge to edge with its name drawn over it
import CoreGraphics
import CoreText
import Foundation
import FractalGeometry
import FractalRender
import ImageIO
import UniformTypeIdentifiers

let galleryTitles = [
  "dragon-front": "Dragon curve", "dragon-gold": "Gold dragon curve", "koch-side": "Koch snowflake",
  "gosper-front": "Gosper curve, front", "gosper-back": "Gosper curve, back", "gosper-other": "Gosper curve, oblique",
  "gosper-side": "Gosper curve, side", "sphere-flake": "Sphere flake", "coral": "Coral",
]

/// The README's scenes, row by row; each row spans the full width, so rows of different lengths still tile
let galleryRows = [["koch-side", "sphere-flake", "coral"],
                   ["dragon-front", "dragon-gold", "gosper-front", "gosper-side"]]

/// Render the gallery scenes and write one JPEG tiling them edge to edge, labeled in their lower left corners
func writeGallery(to url: URL, width W: Int, spp: Int) throws {
  let heights = galleryRows.map { W / $0.count * 3 / 4 }
  let H = heights.reduce(0, +)
  let cs = CGColorSpace(name: CGColorSpace.sRGB)!
  let ctx = CGContext(data: nil, width: W, height: H, bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
  let font = CTFontCreateWithName("HelveticaNeue-Medium" as CFString, CGFloat(heights.min()!) / 13, nil)
  var top = 0
  for (row, names) in galleryRows.enumerated() {
    let th = heights[row], tw = W / names.count
    for (i, name) in names.enumerated() {
      guard let s = Posters.named(name) else { throw RenderError("no scene \(name)") }
      let start = Date()
      let image = try render(s, width: tw, height: th, spp: spp, settings: RenderSettings(scene: s), seed: 0)
      // CoreGraphics puts the origin at the bottom left
      let x = CGFloat(i * tw), y = CGFloat(H - top - th), h = CGFloat(th)
      ctx.draw(image.tonemapped(key: 0.3).srgbImage(), in: CGRect(x: x, y: y, width: CGFloat(tw), height: h))
      // A soft dark fade behind the label, then the label with a faint shadow
      let fade = CGGradient(colorsSpace: cs, colors: [CGColor(gray: 0, alpha: 0.45), CGColor(gray: 0, alpha: 0)] as CFArray,
                            locations: [0, 1])!
      ctx.saveGState()
      ctx.clip(to: CGRect(x: x, y: y, width: CGFloat(tw), height: h * 0.25))
      ctx.drawLinearGradient(fade, start: CGPoint(x: x, y: y), end: CGPoint(x: x, y: y + h * 0.25), options: [])
      ctx.restoreGState()
      let text = NSAttributedString(string: galleryTitles[name] ?? name, attributes: [
        NSAttributedString.Key(kCTFontAttributeName as String): font,
        NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(gray: 1, alpha: 0.95),
      ])
      ctx.saveGState()
      ctx.setShadow(offset: CGSize(width: 0, height: -1), blur: 4, color: CGColor(gray: 0, alpha: 0.6))
      ctx.textPosition = CGPoint(x: x + CTFontGetSize(font) * 0.7, y: y + CTFontGetSize(font) * 0.7)
      CTLineDraw(CTLineCreateWithAttributedString(text), ctx)
      ctx.restoreGState()
      print("\(name): \(String(format: "%.1f", Date().timeIntervalSince(start))) s")
    }
    top += th
  }
  guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
    throw RenderError("can't write \(url.path)")
  }
  CGImageDestinationAddImage(dest, ctx.makeImage()!, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary)
  if !CGImageDestinationFinalize(dest) { throw RenderError("failed writing \(url.path)") }
  print("wrote \(url.path), \(W)x\(H)")
}
