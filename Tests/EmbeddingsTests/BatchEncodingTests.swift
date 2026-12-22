import CoreML
import Testing
import TestingUtils

@testable import Embeddings

struct BatchEncodingTests {
    private struct Tokenizer: TextTokenizer {
        let unknownTokenId: Int? = nil

        func tokenizeText(_ text: String, maxLength: Int?, addSpecialTokens: Bool) throws -> [Int32]
        {
            Array(1...Int32(text.count))
        }
    }

    private func batch(_ lengths: [Int]) throws -> BatchTokenizeResult {
        try Tokenizer().tokenizeTextsPaddingToLongest(
            lengths.map { String(repeating: "a", count: $0) },
            padTokenId: 999
        )
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func mixedLengthsUseOnePassAndExcludePadding() async throws {
        let lengths = [7, 384, 11, 3, 7]
        let batch = try batch(lengths)
        let cases: [(PostProcess, [Float])] = [
            (.meanPool(normalize: false), [4, 192.5, 6, 2, 4]),
            (.lastTokenPool(normalize: false), lengths.map { Float($0) }),
            (.clsTokenPool(normalize: false), [1, 1, 1, 1, 1]),
        ]
        for (pooling, expected) in cases {
            var shapes = [[Int]]()
            let output = batch.encode(postProcess: pooling) { ids, _ in
                shapes.append(ids.shape)
                return ids.cast(to: Float.self).expandingShape(at: 2)
            }
            #expect(shapes == [batch.shape])
            #expect(output.shape == [5, 1])
            #expect(await output.scalars(of: Float.self) == expected)
        }
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test(arguments: [[384], [7, 7], [7, 13, 9], [384, 384, 383, 384]])
    func skipsPaddingMaskForUniformLengths(_ lengths: [Int]) throws {
        let input = try batch(lengths)
        let needsMask = Set(lengths).count > 1
        _ = input.encode(postProcess: nil) { ids, mask in
            #expect(ids.shape == input.shape)
            #expect((mask != nil) == needsMask)
            return ids
        }
    }

    #if compiler(>=6.2) && os(macOS)
        @available(macOS 15.0, *)
        @Test func poolingRequiresFloatingPointStates() async {
            await #expect(processExitsWith: .failure) {
                let states = MLTensor(shape: [1, 2, 1], scalars: [1, 2] as [Int32])
                _ = processResult(states, with: .meanPool(normalize: false))
            }
        }
    #endif

    #if !arch(x86_64)
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        private func float16Bert() -> Bert.ModelBundle {
            let embeddings = Bert.Embeddings(
                wordEmbeddings: { $0.cast(to: Float16.self).expandingShape(at: 2) },
                positionEmbeddings: { MLTensor(zeros: $0.shape + [1], scalarType: Float16.self) },
                tokenTypeEmbeddings: { MLTensor(zeros: $0.shape + [1], scalarType: Float16.self) },
                layerNorm: { $0 }
            )
            let attention = Bert.SelfAttention(
                query: { $0 },
                key: { $0 },
                value: { $0 },
                numAttentionHeads: 1,
                attentionHeadSize: 1,
                allHeadSize: 1
            )
            let layer = Bert.Layer(
                attention: Bert.Attention(
                    selfAttention: attention,
                    output: Bert.SelfOutput(dense: { $0 }, layerNorm: { $0 })
                ),
                intermediate: Bert.Intermediate(dense: { $0 * 0 }),
                output: Bert.Output(dense: { $0 }, layerNorm: { $0 })
            )
            let model = Bert.Model(
                embeddings: embeddings,
                encoder: Bert.Encoder(layers: [layer]),
                pooler: Bert.Pooler { $0 }
            )
            return Bert.ModelBundle(model: model, tokenizer: Tokenizer())
        }

        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        @Test func float16BertPreservesSingleAndBatchOutputTypes() async throws {
            let bundle = float16Bert()
            let cases: [PostProcess?] = [
                nil,
                .clsTokenPool(normalize: false),
                .meanPool(normalize: false),
                .lastTokenPool(normalize: false),
                .clsTokenPool(normalize: true),
                .meanPool(normalize: true),
                .lastTokenPool(normalize: true),
            ]
            for pooling in cases {
                let options = EncodeOptions(maxLength: 8, postProcess: pooling)
                let single = try bundle.encode("ab", options: options)
                try #require(single.scalarType is Float16.Type)
                let expected = await single.scalars(of: Float16.self)
                #expect(expected.allSatisfy { $0.isFinite })

                for texts in [["ab"], ["ab", "cd"], ["ab", "c"]] {
                    let output = try bundle.batchEncode(texts, options: options)
                    try #require(output.scalarType is Float16.Type)
                    let values = await output.scalars(of: Float16.self)
                    #expect(values.allSatisfy { $0.isFinite })
                    #expect(Array(values.prefix(expected.count)) == expected)
                }
            }
        }

        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        @Test func float16PoolingAvoidsOverflow() async throws {
            // The sum and squared norms overflow Float16, but the mean fits.
            let input = MLTensor(
                shape: [2, 2, 1],
                scalars: [40_000, 60_000, 40_000, 0],
                scalarType: Float16.self
            )
            let padded = try batch([2, 1])
            let cases: [(PostProcess, Float16)] = [
                (.clsTokenPool(normalize: false), 40_000),
                (.meanPool(normalize: false), Float16(50_000)),
                (.lastTokenPool(normalize: false), 60_000),
            ]
            for (pooling, expected) in cases {
                let pooled = padded.encode(postProcess: pooling) { _, _ in input }
                try #require(pooled.scalarType is Float16.Type)
                #expect(await pooled.scalars(of: Float16.self) == [expected, 40_000])

                let normalized = padded.encode(postProcess: pooling.withNormalize(true)) { _, _ in
                    input
                }
                try #require(normalized.scalarType is Float16.Type)
                #expect(await normalized.scalars(of: Float16.self) == [1, 1])
            }
        }
    #endif

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func rawOutputKeepsPaddedPositions() async throws {
        let batch = try batch([7, 384, 11, 3])
        let output = batch.encode(postProcess: nil) { ids, _ in
            ids.expandingShape(at: 2)
        }
        #expect(output.shape == [4, 384, 1])
        #expect(await output.scalars(of: Int32.self) == batch.tokens)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func preservesCustomMasks() async throws {
        let batch = try batch([7, 7])
        for prefix: [Float] in [[0, 1], [1, 0, 1], [0.5], Array(repeating: 0, count: 7)] {
            var mask = batch.attentionMask
            mask.replaceSubrange(0..<prefix.count, with: prefix)
            let input = BatchTokenizeResult(
                tokens: batch.tokens,
                attentionMask: mask,
                shape: batch.shape
            )
            var observed: MLTensor?
            _ = input.encode(postProcess: nil) { ids, attention in
                observed = attention
                return ids
            }
            #expect(await observed?.scalars(of: Float.self) == mask)
        }
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func customBertLayersKeepBatchShapeAndSkipUnusedPooler() async throws {
        let model = Bert.Model(
            embeddings: Bert.Embeddings(
                wordEmbeddings: { ids in
                    #expect(ids.shape == [4, 384])
                    return ids.cast(to: Float.self).expandingShape(at: 2)
                },
                positionEmbeddings: { MLTensor(zeros: $0.shape + [1], scalarType: Float.self) },
                tokenTypeEmbeddings: { MLTensor(zeros: $0.shape + [1], scalarType: Float.self) },
                layerNorm: { $0 }
            ),
            encoder: Bert.Encoder(layers: []),
            pooler: Bert.Pooler { input in
                Issue.record("Bundle encoding should use the sequence output directly")
                return input
            }
        )
        let bundle = Bert.ModelBundle(model: model, tokenizer: Tokenizer())
        let output = try bundle.batchEncode(["ab", String(repeating: "b", count: 384), "cd", "efg"])
        #expect(output.shape == [4, 1])
        #expect(await output.scalars(of: Float.self) == [1, 1, 1, 1])
    }
}
