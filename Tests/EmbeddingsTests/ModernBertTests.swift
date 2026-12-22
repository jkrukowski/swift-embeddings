import CoreML
import MLTensorUtils
import Testing
import TestingUtils

@testable import Embeddings

struct ModernBertTests {
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func updateAttentionMaskAllUnmasked() async throws {
        let batchSize = 1
        let seqLen = 6
        let localAttention = 4
        let attentionMask = MLTensor(ones: [batchSize, seqLen], scalarType: Float.self)

        let (globalMask, slidingMask) = ModernBert.Model.updateAttentionMask(
            attentionMask,
            sequenceLength: seqLen,
            localAttention: localAttention
        )

        let globalData = try await #require(globalMask).scalars(of: Float.self)
        let slidingData = try await #require(slidingMask).scalars(of: Float.self)

        #expect(globalData.allSatisfy { $0 == 0.0 })
        #expect(
            allClose(
                slidingData,
                [
                    0.0, 0.0, 0.0, -1e+09, -1e+09, -1e+09,
                    0.0, 0.0, 0.0, 0.0, -1e+09, -1e+09,
                    0.0, 0.0, 0.0, 0.0, 0, -1e+09,
                    -1e+09, 0.0, 0.0, 0.0, 0.0, 0.0,
                    -1e+09, -1e+09, 0.0, 0.0, 0.0, 0.0,
                    -1e+09, -1e+09, -1e+09, 0.0, 0.0, 0.0,
                ]
            )
        )
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func updateAttentionMaskAllMasked() async throws {
        let batchSize = 1
        let seqLen = 4
        let localAttention = 4
        let attentionMask = MLTensor(zeros: [batchSize, seqLen], scalarType: Float.self)

        let (globalMask, slidingMask) = ModernBert.Model.updateAttentionMask(
            attentionMask,
            sequenceLength: seqLen,
            localAttention: localAttention
        )

        let globalData = try await #require(globalMask).scalars(of: Float.self)
        let slidingData = try await #require(slidingMask).scalars(of: Float.self)

        #expect(globalData.allSatisfy { $0 == -1e9 })
        #expect(slidingData.allSatisfy { $0 == -1e9 })
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func updateAttentionMaskWithMaskedPositions() async throws {
        let batchSize = 1
        let seqLen = 6
        let localAttention = 4
        var attentionMaskData = [Float](repeating: 1.0, count: seqLen)
        attentionMaskData[4] = 0.0  // Mask position 4
        let attentionMask = MLTensor(
            shape: [batchSize, seqLen],
            scalars: attentionMaskData
        )

        let (globalMask, slidingMask) = ModernBert.Model.updateAttentionMask(
            attentionMask,
            sequenceLength: seqLen,
            localAttention: localAttention
        )

        let globalData = try await #require(globalMask).scalars(of: Float.self)
        let slidingData = try await #require(slidingMask).scalars(of: Float.self)

        #expect(globalMask?.shape == [batchSize, 1, 1, seqLen])
        #expect(globalData == [0, 0, 0, 0, -1e9, 0])

        #expect(
            allClose(
                slidingData,
                [
                    0.0, 0.0, 0.0, -1e+09, -1e+09, -1e+09,
                    0.0, 0.0, 0.0, 0.0, -1e+09, -1e+09,
                    0.0, 0.0, 0.0, 0.0, -1e+09, -1e+09,
                    -1e+09, 0.0, 0.0, 0.0, -1e+09, 0.0,
                    -1e+09, -1e+09, 0.0, 0.0, -1e+09, 0.0,
                    -1e+09, -1e+09, -1e+09, 0.0, -1e+09, 0.0,
                ]
            )
        )
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func windowCoversEveryToken() async throws {
        let unpadded = ModernBert.Model.updateAttentionMask(
            nil,
            sequenceLength: 3,
            localAttention: 4
        )
        #expect(unpadded.global == nil)
        #expect(unpadded.local == nil)

        let mask = MLTensor(shape: [2, 3], scalars: [1, 1, 0, 1, 1, 1], scalarType: Float.self)
        let padded = ModernBert.Model.updateAttentionMask(
            mask,
            sequenceLength: 3,
            localAttention: 4
        )
        for mask in [padded.global, padded.local] {
            let mask = try #require(mask)
            #expect(mask.shape == [2, 1, 1, 3])
            #expect(await mask.scalars(of: Float.self) == [0, 0, -1e9, 0, 0, 0])
        }
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func windowAndPaddingBroadcastAcrossRows() async throws {
        let mask = MLTensor(shape: [2, 3], scalars: [1, 1, 0, 1, 1, 1], scalarType: Float.self)
        let padded = ModernBert.Model.updateAttentionMask(
            mask,
            sequenceLength: 3,
            localAttention: 2
        )
        let local = try #require(padded.local)
        #expect(local.shape == [2, 1, 3, 3])
        #expect(
            await local.scalars(of: Float.self) == [
                0, 0, -1e9, 0, 0, -1e9, -1e9, 0, -1e9,
                0, 0, -1e9, 0, 0, 0, -1e9, 0, 0,
            ]
        )
    }
}
