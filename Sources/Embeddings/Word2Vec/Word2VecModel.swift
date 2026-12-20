import CoreML
import Foundation
import MLTensorUtils
import os

public enum Word2Vec {}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension Word2Vec {
    public struct ModelBundle: Sendable {
        public let keyToIndex: [String: Int]
        public let indexToKey: [Int: String]
        public let embeddings: MLTensor
        private let rowNorms = OSAllocatedUnfairLock<MLTensor?>(initialState: nil)

        public init(
            keyToIndex: [String: Int],
            indexToKey: [Int: String],
            embeddings: MLTensor
        ) {
            self.keyToIndex = keyToIndex
            self.indexToKey = indexToKey
            self.embeddings = embeddings
        }

        public func encode(_ word: String) -> MLTensor? {
            batchEncode([word])?.squeezingShape(at: 0)
        }

        public func batchEncode(_ words: [String]) -> MLTensor? {
            let indices = words.compactMap { keyToIndex[$0].map(Int32.init) }
            if indices.isEmpty { return nil }
            return withMLTensorComputePolicy(.cpuOnly) {
                embeddings.gathering(atIndices: MLTensor(indices), alongAxis: 0)
            }
        }

        public func mostSimilar(
            to word: String,
            topK: Int = 1
        ) async -> [(word: String, score: Float)] {
            guard topK > 0, let wordIndex = keyToIndex[word] else {
                return []
            }
            // Only similarity searches need norms. Cache one scalar per word
            // across queries without retaining a second embedding matrix.
            let norms = rowNorms.withLock { cached in
                if let cached { return cached }
                let result = (norm(embeddings, alongAxes: 1) + Float.ulpOfOne).expandingShape(at: 1)
                cached = result
                return result
            }
            let normalizedEmbeddings = embeddings / norms
            let wordVector = normalizedEmbeddings.gathering(
                atIndices: MLTensor([Int32(wordIndex)]),
                alongAxis: 0
            ).squeezingShape(at: 0)
            let similarities = normalizedEmbeddings.matmul(wordVector)

            // +1 to account for the input word. NOTE: using `topK` function results in a hard crash
            let count = min(topK, similarities.shape[0] - 1) + 1
            let sorted = similarities.argsort(descendingOrder: true)
            let indices = sorted.gathering(atIndices: MLTensor(0..<Int32(count)), alongAxis: 0)
            let values = similarities.gathering(atIndices: indices, alongAxis: 0)

            async let topIndices = indices.shapedArray(of: Int32.self).scalars
            async let topScores = values.shapedArray(of: Float.self).scalars

            return await zip(topIndices, topScores)
                .filter { Int($0.0) != wordIndex }
                .prefix(topK)
                .compactMap { index, score in
                    indexToKey[Int(index)].map { ($0, score) }
                }
        }
    }
}
