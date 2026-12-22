import CoreML
import Foundation
import MLTensorUtils
import Testing
import TestingUtils

@testable import Embeddings

struct Word2VecTests {
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    private func load(_ text: String) async throws -> Word2Vec.ModelBundle {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data(text.utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        return try await Word2Vec.loadModelBundle(from: url)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func loadAndGatherRows() async throws {
        let bundle = try await load("3 2\r\ncafé 0.25 -1e-3\r\n\r\n猫\t2 3\nlast  4.5\u{a0}-6")
        #expect(bundle.embeddings.shape == [3, 2])
        #expect(bundle.indexToKey[1] == "猫")
        let batch = try #require(bundle.batchEncode(["last", "?", "café", "猫", "last"]))
        #expect(batch.shape == [4, 2])
        let values = await batch.scalars(of: Float.self)
        #expect(values == [4.5, -6, 0.25, -0.001, 2, 3, 4.5, -6])
        #expect(bundle.batchEncode([]) == nil)
        #expect(bundle.batchEncode(["?"]) == nil)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test(arguments: ["\n", "\r\n", "\r", "\u{b}", "\u{c}", "\u{85}", "\u{2028}", "\u{2029}"])
    func loadWithDifferentLineEndings(_ newline: String) async throws {
        let rows = ["2 2", "€ 1 2", "", "猫 3 4"]
        let bundle = try await load(rows.joined(separator: newline))
        #expect(bundle.keyToIndex == ["€": 0, "猫": 1])
        #expect(await bundle.embeddings.scalars(of: Float.self) == [1, 2, 3, 4])
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test(arguments: ["\t", " ", "\u{a0}", "\u{200b}", "\u{200b} \t", "\u{3000}"])
    func loadWithDifferentFieldSeparators(_ separator: String) async throws {
        let header = ["2", "2"].joined(separator: separator)
        let row = ["café", "1", "2"].joined(separator: separator)
        let bundle = try await load("\(header)\n\(row)\n猫 3\(separator)4")
        #expect(bundle.keyToIndex == ["café": 0, "猫": 1])
        #expect(await bundle.embeddings.scalars(of: Float.self) == [1, 2, 3, 4])
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test(arguments: [
        "", "-1 2\na 1 2", "\(Int.max) 2\na 1 2", "1 0\na", "2 2\na 1.0 2.0\n",
        "1 2\na 1 2\nb 3 4", "1 2\na 1.000", "1 2\na 1 invalid",
    ])
    func rejectsMalformedCheckpoint(_ text: String) async {
        await #expect(throws: EmbeddingsError.invalidFile) { try await load(text) }
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func concurrentSimilarityQueries() async throws {
        let bundle = try await load("4 2\na 1 0\nb 2 0.1\nc 0 3\nd -0.2 4")
        async let horizontal = bundle.mostSimilar(to: "a")
        async let vertical = bundle.mostSimilar(to: "c")
        let (first, second) = await (horizontal, vertical)
        #expect(first.map(\.word) == ["b"])
        #expect(second.map(\.word) == ["d"])
        #expect(await bundle.mostSimilar(to: "d").map(\.word) == ["c"])
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func tiedScoresRespectTopK() async throws {
        let bundle = try await load("4 2\na 1 0\nb 1 0\nc 1 0\nd 1 0")
        for word in bundle.keyToIndex.keys {
            for topK in [1, 2] {
                let matches = await bundle.mostSimilar(to: word, topK: topK)
                #expect(matches.count == topK)
                #expect(!matches.contains { $0.word == word })
            }
        }
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func mostSimilar() async {
        let modelBundle = Word2Vec.ModelBundle(
            keyToIndex: ["a": 0, "b": 1, "c": 2, "d": 3],
            indexToKey: [0: "a", 1: "b", 2: "c", 3: "d"],
            embeddings: MLTensor.float(shape: [4, 2])
        )
        let result1 = await modelBundle.mostSimilar(to: "a", topK: 3)
        let words1 = result1.map(\.word)
        let scores1 = result1.map(\.score)
        #expect(words1 == ["b", "c", "d"])
        #expect(allClose(scores1, [0.8320502, 0.78086865, 0.7592565]) == true)

        let result2 = await modelBundle.mostSimilar(to: "c")
        let words2 = result2.map(\.word)
        let scores2 = result2.map(\.score)
        #expect(words2 == ["d"])
        #expect(allClose(scores2, [0.9994259]) == true)

        #expect(await modelBundle.mostSimilar(to: "c", topK: 0).isEmpty)
        #expect(await modelBundle.mostSimilar(to: "a", topK: Int.max).map(\.word) == words1)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func encode() async throws {
        let modelBundle = Word2Vec.ModelBundle(
            keyToIndex: ["a": 0, "b": 1, "c": 2, "d": 3],
            indexToKey: [0: "a", 1: "b", 2: "c", 3: "d"],
            embeddings: MLTensor.float(shape: [4, 2])
        )
        #expect(modelBundle.encode("e") == nil)

        let encoded = try #require(modelBundle.encode("a"))
        #expect(encoded.shape == [2])
        let encodedShapedArray = await encoded.shapedArray(of: Float.self).scalars
        #expect(encodedShapedArray == [0.0, 1.0])

        let batchEncoded = try #require(modelBundle.batchEncode(["a", "c", "d", "e"]))
        #expect(batchEncoded.shape == [3, 2])
        let batchEncodedShapedArray = await batchEncoded.shapedArray(of: Float.self).scalars
        #expect(batchEncodedShapedArray == [0.0, 1.0, 4.0, 5.0, 6.0, 7.0])
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func mostSimilarWithIntegerEmbeddings() async {
        let bundle = Word2Vec.ModelBundle(
            keyToIndex: ["a": 0, "b": 1, "c": 2],
            indexToKey: [0: "a", 1: "b", 2: "c"],
            embeddings: MLTensor(shape: [3, 2], scalars: [3, 4, 4, 3, 0, 5] as [Int32])
        )
        let result = await bundle.mostSimilar(to: "a", topK: 2)
        #expect(result.map(\.word) == ["b", "c"])
        #expect(allClose(result.map(\.score), [0.96, 0.8]))
    }
}
