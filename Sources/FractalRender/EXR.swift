// Minimal OpenEXR scanline reader/writer: half or float channels, NONE/ZIPS/ZIP compression. Enough for
// Mitsuba's RGBA half ZIP files and our own output. Color channels are stored as is (not premultiplied).

import Foundation
import Compression

enum EXR {
  struct Channel {
    var name: String
    var type: Int32  // 0 uint, 1 half, 2 float
  }

  static func zlibDecompress(_ data: Data, expected: Int) throws -> Data {
    // Skip the 2 byte zlib header; Compression's ZLIB is raw deflate
    let body = data.dropFirst(2)
    var out = Data(count: expected)
    let n = out.withUnsafeMutableBytes { dst in
      body.withUnsafeBytes { src in
        compression_decode_buffer(dst.bindMemory(to: UInt8.self).baseAddress!, expected,
                                  src.bindMemory(to: UInt8.self).baseAddress!, body.count, nil, COMPRESSION_ZLIB)
      }
    }
    if n != expected { throw RenderError("EXR: zlib decode gave \(n) bytes, expected \(expected)") }
    return out
  }

  static func zlibCompress(_ data: Data) -> Data {
    let cap = data.count + data.count / 10 + 1024
    var out = Data(count: cap)
    let n = out.withUnsafeMutableBytes { dst in
      data.withUnsafeBytes { src in
        compression_encode_buffer(dst.bindMemory(to: UInt8.self).baseAddress!, cap,
                                  src.bindMemory(to: UInt8.self).baseAddress!, data.count, nil, COMPRESSION_ZLIB)
      }
    }
    var a: UInt32 = 1, b: UInt32 = 0
    for byte in data {
      a = (a + UInt32(byte)) % 65521
      b = (b + a) % 65521
    }
    var result = Data([0x78, 0x9c])
    result.append(out.prefix(n))
    let adler = (b << 16) | a
    result.append(contentsOf: [UInt8(adler >> 24), UInt8((adler >> 16) & 255), UInt8((adler >> 8) & 255), UInt8(adler & 255)])
    return result
  }

  /// EXR's ZIP predictor and byte interleaving
  static func unpredict(_ d: inout [UInt8]) {
    for i in 1..<max(1, d.count) { d[i] = d[i - 1] &+ d[i] &- 128 }
    let half = (d.count + 1) / 2
    var out = [UInt8](repeating: 0, count: d.count)
    for i in 0..<d.count { out[i] = i % 2 == 0 ? d[i / 2] : d[half + i / 2] }
    d = out
  }

  static func predict(_ d: [UInt8]) -> [UInt8] {
    let half = (d.count + 1) / 2
    var t = [UInt8](repeating: 0, count: d.count)
    for i in 0..<d.count {
      if i % 2 == 0 { t[i / 2] = d[i] } else { t[half + i / 2] = d[i] }
    }
    var out = t
    for i in stride(from: d.count - 1, to: 0, by: -1) { out[i] = t[i] &- t[i - 1] &+ 128 }
    return out
  }

  static func read(_ url: URL) throws -> FloatImage {
    let data = try Data(contentsOf: url)
    var pos = 0
    func u8() -> UInt8 { defer { pos += 1 }; return data[data.startIndex + pos] }
    func i32() -> Int32 {
      var v: UInt32 = 0
      for k in 0..<4 { v |= UInt32(u8()) << (8 * k) }
      return Int32(bitPattern: v)
    }
    func u64() -> UInt64 {
      var v: UInt64 = 0
      for k in 0..<8 { v |= UInt64(u8()) << (8 * k) }
      return v
    }
    func str() -> String {
      var s = [UInt8]()
      while true {
        let c = u8()
        if c == 0 { break }
        s.append(c)
      }
      return String(decoding: s, as: UTF8.self)
    }
    guard i32() == 20000630 else { throw RenderError("not an EXR file: \(url.path)") }
    _ = i32()
    var channels: [Channel] = []
    var compression = 0
    var window = (0, 0, 0, 0)
    while true {
      let name = str()
      if name.isEmpty { break }
      _ = str()
      let size = Int(i32())
      let end = pos + size
      switch name {
      case "channels":
        while true {
          let c = str()
          if c.isEmpty { break }
          let t = i32()
          pos += 12
          channels.append(Channel(name: c, type: t))
        }
      case "compression": compression = Int(u8())
      case "dataWindow": window = (Int(i32()), Int(i32()), Int(i32()), Int(i32()))
      default: break
      }
      pos = end
    }
    let w = window.2 - window.0 + 1, h = window.3 - window.1 + 1
    let linesPerBlock = compression == 3 ? 16 : 1
    let blocks = (h + linesPerBlock - 1) / linesPerBlock
    var offsets: [Int] = []
    for _ in 0..<blocks { offsets.append(Int(u64())) }
    let sizes = channels.map { $0.type == 1 ? 2 : 4 }
    let lineBytes = w * sizes.reduce(0, +)
    var pixels = [SIMD4<Float>](repeating: SIMD4(0, 0, 0, 1), count: w * h)
    let index: [Int?] = channels.map { ["R": 0, "G": 1, "B": 2, "A": 3][$0.name] }
    for b in 0..<blocks {
      pos = offsets[b]
      let y0 = Int(i32()) - window.1
      let size = Int(i32())
      let lines = min(linesPerBlock, h - y0)
      let raw = data.subdata(in: (data.startIndex + pos)..<(data.startIndex + pos + size))
      var bytes: [UInt8]
      if compression == 0 || size == lineBytes * lines {
        bytes = [UInt8](raw)
      } else if compression == 2 || compression == 3 {
        bytes = [UInt8](try zlibDecompress(raw, expected: lineBytes * lines))
        unpredict(&bytes)
      } else {
        throw RenderError("EXR compression \(compression) not supported")
      }
      bytes.withUnsafeBytes { buf in
        var off = 0
        for l in 0..<lines {
          let y = y0 + l
          for (c, ch) in channels.enumerated() {
            for x in 0..<w {
              let v: Float
              if ch.type == 1 {
                v = Float(Float16(bitPattern: buf.loadUnaligned(fromByteOffset: off + 2 * x, as: UInt16.self)))
              } else {
                v = buf.loadUnaligned(fromByteOffset: off + 4 * x, as: Float.self)
              }
              if let i = index[c] { pixels[y * w + x][i] = v }
            }
            off += w * sizes[c]
          }
        }
      }
    }
    return FloatImage(width: w, height: h, pixels: pixels)
  }

  /// Write RGBA half, ZIP compressed
  static func write(_ image: FloatImage, _ url: URL) throws {
    var out = Data()
    func i32(_ v: Int32) { withUnsafeBytes(of: v.littleEndian) { out.append(contentsOf: $0) } }
    func f32(_ v: Float) { withUnsafeBytes(of: v) { out.append(contentsOf: $0) } }
    func str(_ s: String) { out.append(contentsOf: Array(s.utf8)); out.append(0) }
    func attr(_ name: String, _ type: String, _ body: Data) {
      str(name); str(type); i32(Int32(body.count)); out.append(body)
    }
    let w = image.width, h = image.height
    i32(20000630)
    i32(2)
    var ch = Data()
    for c in ["A", "B", "G", "R"] {
      ch.append(contentsOf: Array(c.utf8)); ch.append(0)
      withUnsafeBytes(of: Int32(1)) { ch.append(contentsOf: $0) }
      ch.append(contentsOf: [0, 0, 0, 0])
      withUnsafeBytes(of: Int32(1)) { ch.append(contentsOf: $0) }
      withUnsafeBytes(of: Int32(1)) { ch.append(contentsOf: $0) }
    }
    ch.append(0)
    attr("channels", "chlist", ch)
    attr("compression", "compression", Data([3]))
    var box = Data()
    for v in [Int32(0), 0, Int32(w - 1), Int32(h - 1)] { withUnsafeBytes(of: v) { box.append(contentsOf: $0) } }
    attr("dataWindow", "box2i", box)
    attr("displayWindow", "box2i", box)
    attr("lineOrder", "lineOrder", Data([0]))
    var par = Data(); withUnsafeBytes(of: Float(1)) { par.append(contentsOf: $0) }
    attr("pixelAspectRatio", "float", par)
    var swc = Data(); withUnsafeBytes(of: Float(0)) { swc.append(contentsOf: $0) }; swc.append(swc)
    attr("screenWindowCenter", "v2f", swc)
    attr("screenWindowWidth", "float", par)
    out.append(0)
    let blocks = (h + 15) / 16
    let tableStart = out.count
    out.append(Data(count: 8 * blocks))
    // Compress blocks in parallel
    var chunks = [Data](repeating: Data(), count: blocks)
    chunks.withUnsafeMutableBufferPointer { cbuf in
      DispatchQueue.concurrentPerform(iterations: blocks) { b in
        let y0 = 16 * b, lines = min(16, h - y0)
        var raw = [UInt8]()
        raw.reserveCapacity(lines * w * 8)
        for y in y0..<(y0 + lines) {
          for c in [3, 2, 1, 0] {
            for x in 0..<w {
              let v = Float16(image.pixels[y * w + x][c]).bitPattern
              raw.append(UInt8(v & 255)); raw.append(UInt8(v >> 8))
            }
          }
        }
        let z = zlibCompress(Data(predict(raw)))
        cbuf[b] = z.count < raw.count ? z : Data(raw)
      }
    }
    var offsets: [UInt64] = []
    for b in 0..<blocks {
      offsets.append(UInt64(out.count))
      i32(Int32(16 * b))
      i32(Int32(chunks[b].count))
      out.append(chunks[b])
    }
    out.withUnsafeMutableBytes { buf in
      for (b, o) in offsets.enumerated() { buf.storeBytes(of: o.littleEndian, toByteOffset: tableStart + 8 * b, as: UInt64.self) }
    }
    _ = f32
    try out.write(to: url)
  }
}

extension FloatImage {
  public static func readEXR(_ url: URL) throws -> FloatImage { try EXR.read(url) }
  public func writeEXRFile(_ url: URL) throws { try EXR.write(self, url) }
}
