// Reads text from images with Apple Vision. Usage: ocr <list.txt> <out.json>
// Language correction is off, so misread characters are not silently fixed.
import Foundation
import Vision

let paths = try! String(contentsOfFile: CommandLine.arguments[1], encoding: .utf8).split(separator: "\n").map(String.init)
var results = [String: String](minimumCapacity: paths.count)
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: paths.count) { i in
    let url = URL(fileURLWithPath: paths[i])
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = false
    let handler = VNImageRequestHandler(url: url)
    try? handler.perform([request])
    let lines = (request.results ?? []).sorted {
        abs($0.boundingBox.midY - $1.boundingBox.midY) > 0.01 ? $0.boundingBox.midY > $1.boundingBox.midY : $0.boundingBox.minX < $1.boundingBox.minX
    }.compactMap { $0.topCandidates(1).first?.string }
    lock.lock(); results[paths[i]] = lines.joined(separator: "\n"); lock.unlock()
}
let data = try! JSONSerialization.data(withJSONObject: results, options: [.sortedKeys])
try! data.write(to: URL(fileURLWithPath: CommandLine.arguments[2]))
