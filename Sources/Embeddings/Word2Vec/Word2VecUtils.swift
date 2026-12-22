import CoreML
import Foundation
import Hub
import MLTensorUtils

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension Word2Vec {
    public static func loadModelBundle(
        from hubRepoId: String,
        downloadBase: URL? = nil,
        useBackgroundSession: Bool = false,
        loadConfig: LoadConfig = LoadConfig()
    ) async throws -> Word2Vec.ModelBundle {
        let modelFolder = try await downloadModelFromHub(
            from: hubRepoId,
            downloadBase: downloadBase,
            useBackgroundSession: useBackgroundSession,
            globs: [loadConfig.modelConfig.weightsFileName]
        )
        let modelFile = modelFolder.appendingPathComponent(loadConfig.modelConfig.weightsFileName)
        return try await loadModelBundle(from: modelFile)
    }

    public static func loadModelBundle(
        from modelFile: URL
    ) async throws -> Word2Vec.ModelBundle {
        let data = try Data(contentsOf: modelFile, options: .mappedIfSafe)
        return try data.withUnsafeBytes { (bytes: UnsafeRawBufferPointer) in
            var reader = WordVectorReader(remaining: bytes)
            let (rows, columns) = try reader.readHeader()
            var keyToIndex = [String: Int](minimumCapacity: rows)
            var indexToKey = [Int: String](minimumCapacity: rows)
            let embeddings = try MLTensor(
                unsafeUninitializedShape: [rows, columns],
                scalarType: Float.self
            ) { buffer in
                let values = buffer.bindMemory(to: Float.self)
                var row = 0
                while let parts = reader.nextRow() {
                    if parts.isEmpty { continue }
                    if row >= rows || parts.count != columns + 1 {
                        throw EmbeddingsError.invalidFile
                    }
                    let word = parts[0]
                    keyToIndex[word] = row
                    indexToKey[row] = word
                    for column in 0..<columns {
                        if let value = Float(parts[column + 1]) {
                            values[row * columns + column] = value
                        } else {
                            throw EmbeddingsError.invalidFile
                        }
                    }
                    row += 1
                }
                if row != rows { throw EmbeddingsError.invalidFile }
            }
            return Word2Vec.ModelBundle(
                keyToIndex: keyToIndex,
                indexToKey: indexToKey,
                embeddings: embeddings
            )
        }
    }
}

private struct WordVectorReader {
    private static let newlines = CharacterSet.newlines
    private static let whitespaces = CharacterSet.whitespaces
    var remaining: UnsafeRawBufferPointer

    mutating func readHeader() throws -> (rows: Int, columns: Int) {
        // Every value needs at least a delimiter and one digit. Bound the
        // allocation before trusting the dimensions in the text header.
        guard let header = nextRow(), header.count == 2,
            let rows = Int(header[0]), rows > 0,
            let columns = Int(header[1]), columns > 0,
            rows <= remaining.count / columns / 2,
            rows <= Int.max / columns / MemoryLayout<Float>.stride
        else { throw EmbeddingsError.invalidFile }
        return (rows, columns)
    }

    mutating func nextRow() -> [String]? {
        guard !remaining.isEmpty else { return nil }
        var lineBreak = remaining.endIndex..<remaining.endIndex
        var hasUnicodeSeparator = false
        for index in remaining.indices {
            // Skip printable ASCII so the numeric fields don't need UTF-8 decoding.
            if (0x20...0x7E).contains(remaining[index]) { continue }
            var bytes = remaining[index...].makeIterator()
            var decoder = UTF8()
            if case .scalarValue(let scalar) = decoder.decode(&bytes) {
                if Self.newlines.contains(scalar) {
                    lineBreak = index..<(index + scalar.utf8.count)
                    break
                }
                if !scalar.isASCII && Self.whitespaces.contains(scalar) {
                    hasUnicodeSeparator = true
                }
            }
        }
        let line = UnsafeRawBufferPointer(rebasing: remaining[..<lineBreak.lowerBound])
        remaining = UnsafeRawBufferPointer(rebasing: remaining[lineBreak.upperBound...])
        if hasUnicodeSeparator {
            // Foundation also treats zero-width space (U+200B) as a delimiter.
            return String(decoding: line, as: UTF8.self)
                .components(separatedBy: Self.whitespaces).filter { !$0.isEmpty }
        }
        let fields = line.split {
            $0 == UInt8(ascii: " ") || $0 == UInt8(ascii: "\t")
        }
        return fields.map { String(decoding: $0, as: UTF8.self) }
    }
}
