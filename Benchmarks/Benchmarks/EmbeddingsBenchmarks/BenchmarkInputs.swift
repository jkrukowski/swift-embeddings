import Embeddings
import Foundation
import Hub

// Resolve the checkpoint once, outside the measurements, including for load benchmarks.
func modelFolder(_ id: String) async throws -> URL {
    if let base = ProcessInfo.processInfo.environment["MODEL_PATH"] {
        return URL(filePath: base).appending(path: "models").appending(path: id)
    }
    return try await HubApi().snapshot(
        from: id,
        matching: ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"]
    )
}

// Isolate lookup, dimension truncation and normalization from tokenization.
struct FixedTokenizer: TextTokenizer {
    let unknownTokenId: Int? = nil
    let ids = Array(0..<Int32(12))

    func tokenizeText(_ text: String, maxLength: Int?, addSpecialTokens: Bool) -> [Int32] {
        ids
    }
}

func temporaryWordVectorURL() -> URL {
    URL.temporaryDirectory.appending(path: "word2vec-\(UUID().uuidString).txt")
}

// A small deterministic text checkpoint, generated outside the measurements.
func writeWordVectors(to url: URL) throws {
    let rows = 10_000
    let dimensions = 50
    var lines = "\(rows) \(dimensions)\n"
    for row in 0..<rows {
        lines += "word\(row)"
        for column in 0..<dimensions {
            let value = (row * (column + 1) + column * column) % 10007 - 5003
            lines += " \(Float(value) / 8192)"
        }
        lines += "\n"
    }
    try lines.write(to: url, atomically: true, encoding: .utf8)
}

func makeWordVectorBundle() async throws -> Word2Vec.ModelBundle {
    let file = temporaryWordVectorURL()
    try writeWordVectors(to: file)
    defer { try? FileManager.default.removeItem(at: file) }
    return try await Word2Vec.loadModelBundle(from: file)
}
