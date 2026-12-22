import CoreML
import MLTensorUtils
import Testing
import TestingUtils
import XCTest

@testable import Embeddings

struct BertTests {
    #if compiler(>=6.2) && os(macOS)
        @available(macOS 15.0, *)
        @Test func attentionRequiresFloatingPointValues() async {
            await #expect(processExitsWith: .failure) {
                let input = MLTensor(zeros: [1, 1, 1], scalarType: Float.self)
                _ = bertSelfAttention(
                    query: input,
                    key: input,
                    value: MLTensor(ones: [1, 1, 1], scalarType: Int32.self),
                    attentionMask: nil,
                    numAttentionHeads: 1,
                    attentionHeadSize: 1,
                    allHeadSize: 1
                )
            }
        }
    #endif

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func attentionScalesAfterTheDotProduct() async {
        // Halving this query first can flush it to zero on the GPU.
        let query = MLTensor(shape: [1, 1, 4], scalars: [Float.leastNormalMagnitude, 0, 0, 0])
        let key = MLTensor(
            shape: [1, 5, 4],
            scalars: [Float(2e38)] + Array(repeating: 0, count: 19)
        )
        let value = MLTensor(
            shape: [1, 5, 4],
            scalars: [Float(1)] + Array(repeating: 0, count: 19)
        )
        for policy in [MLComputePolicy.cpuOnly, .cpuAndGPU] {
            let (attention, bert, reference) = withMLTensorComputePolicy(policy) {
                let scores = query.matmul(key.transposed(permutation: 0, 2, 1)) * 0.5
                let expected = scores.softmax(alongAxis: -1).matmul(value)
                let attention = sdpa(query: query, key: key, value: value)
                let bert = bertSelfAttention(
                    query: query,
                    key: key,
                    value: value,
                    attentionMask: nil,
                    numAttentionHeads: 1,
                    attentionHeadSize: 4,
                    allHeadSize: 4
                )
                return (attention, bert, expected)
            }
            let expected = await reference.scalars(of: Float.self)
            for output in [attention, bert] {
                let actual = await output.scalars(of: Float.self)
                #expect(allClose(actual, expected))
            }
        }
    }

    #if !arch(x86_64)
        @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
        @Test func float16AttentionScoresDoNotOverflow() async throws {
            // Each unscaled dot product is 64 * 40 * 40 = 102,400, above the Float16 maximum.
            let hidden = MLTensor(repeating: 40, shape: [1, 2, 64], scalarType: Float16.self)
            let value = MLTensor(
                shape: [1, 2, 64],
                scalars: Array(repeating: 1, count: 64) + Array(repeating: 3, count: 64),
                scalarType: Float16.self
            )
            let mask = MLTensor(
                shape: [1, 1, 1, 2],
                scalars: [0, -10_000],
                scalarType: Float.self
            )
            for (attentionMask, expected) in [(nil, Float16(2)), (mask, Float16(1))] {
                let output = bertSelfAttention(
                    query: hidden,
                    key: hidden,
                    value: value,
                    attentionMask: attentionMask,
                    numAttentionHeads: 1,
                    attentionHeadSize: 64,
                    allHeadSize: 64
                )
                try #require(output.scalarType is Float16.Type)
                let values = await output.scalars(of: Float16.self)
                #expect(values.allSatisfy { $0 == expected })
            }
        }
    #endif

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func pooler() async {
        let pooler1 = Bert.Pooler(
            dense: MLTensorUtils.linear(
                weight: MLTensor.float(shape: [5, 5]),
                bias: nil
            )
        )
        let result1 = pooler1(
            MLTensor.float(shape: [1, 3, 5])
        )
        let data1 = await result1.scalars(of: Float.self)

        #expect(result1.shape == [1, 5])
        #expect(allClose(data1, [1, 1, 1, 1, 1]) == true)

        let pooler2 = Bert.Pooler(
            dense: MLTensorUtils.linear(
                weight: MLTensor.float(shape: [5, 5]),
                bias: MLTensor.float(shape: [5])
            )
        )
        let result2 = pooler2(
            MLTensor.float(shape: [1, 3, 5])
        )
        let data2 = await result2.scalars(of: Float.self)

        #expect(result2.shape == [1, 5])
        #expect(allClose(data2, [1, 1, 1, 1, 1]) == true)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func intermediate() async {
        let intermediate1 = Bert.Intermediate(
            dense: MLTensorUtils.linear(
                weight: MLTensor.float(shape: [2, 3]),
                bias: nil
            )
        )
        let result1 = intermediate1(
            hiddenStates: MLTensor.float(shape: [1, 2, 3])
        )
        let data1 = await result1.scalars(of: Float.self)

        #expect(result1.shape == [1, 2, 2])
        #expect(allClose(data1, [5.0, 14.0, 14.0, 50.0]) == true)

        let intermediate2 = Bert.Intermediate(
            dense: MLTensorUtils.linear(
                weight: MLTensor.float(shape: [2, 3]),
                bias: MLTensor.float(shape: [2])
            )
        )
        let result2 = intermediate2(
            hiddenStates: MLTensor.float(shape: [1, 2, 3])
        )
        let data2 = await result2.scalars(of: Float.self)

        #expect(result2.shape == [1, 2, 2])
        #expect(allClose(data2, [5.0, 15.0, 14.0, 51.0]) == true)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func output() async {
        let output1 = Bert.Output(
            dense: MLTensorUtils.linear(
                weight: MLTensor.float(shape: [4, 4]),
                bias: nil
            ),
            layerNorm: MLTensorUtils.layerNorm(
                weight: MLTensor.float(shape: [4]),
                bias: MLTensor.float(shape: [4]),
                epsilon: 1e-5
            )
        )

        let result1 = output1(
            hiddenStates: MLTensor.float(shape: [1, 2, 4]),
            inputTensor: MLTensor.float(shape: [1, 2, 4])
        )
        let data1 = await result1.scalars(of: Float.self)

        #expect(result1.shape == [1, 2, 4])
        #expect(
            allClose(
                data1,
                [0.0, 0.5527864, 2.8944273, 7.0249224, 0.0, 0.5527864, 2.8944273, 7.0249224]
            )
                == true
        )

        let output2 = Bert.Output(
            dense: MLTensorUtils.linear(
                weight: MLTensor.float(shape: [4, 4]),
                bias: MLTensor.float(shape: [4])
            ),
            layerNorm: MLTensorUtils.layerNorm(
                weight: MLTensor.float(shape: [4]),
                bias: MLTensor.float(shape: [4]),
                epsilon: 1e-5
            )
        )

        let result2 = output2(
            hiddenStates: MLTensor.float(shape: [1, 2, 4]),
            inputTensor: MLTensor.float(shape: [1, 2, 4])
        )
        let data2 = await result2.scalars(of: Float.self)

        #expect(result2.shape == [1, 2, 4])
        #expect(
            allClose(
                data2,
                [0.0, 0.55278635, 2.8944273, 7.0249224, 0.0, 0.5527864, 2.8944273, 7.0249224]
            )
                == true
        )
    }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
final class BertEmbeddingTests: XCTestCase {
    // NOTE: this test is not stable when running using `Testing` library, not sure why
    func testEmbeddings() async {
        let wordEmbeddings = MLTensorUtils.embedding(weight: MLTensor.float(shape: [2, 4]))
        let positionEmbeddings = MLTensorUtils.embedding(weight: MLTensor.float(shape: [1, 4]))
        let tokenTypeEmbeddings = MLTensorUtils.embedding(weight: MLTensor.float(shape: [2, 4]))
        let embeddings = Bert.Embeddings(
            wordEmbeddings: wordEmbeddings,
            positionEmbeddings: positionEmbeddings,
            tokenTypeEmbeddings: tokenTypeEmbeddings,
            layerNorm: MLTensorUtils.layerNorm(
                weight: MLTensor.float(shape: [4]),
                bias: MLTensor.float(shape: [4]),
                epsilon: 1e-5
            )
        )

        let result = embeddings(inputIds: MLTensor.int32(shape: [1, 2]))
        let data = await result.scalars(of: Float.self)

        XCTAssertEqual(result.shape, [1, 2, 4])
        XCTAssertTrue(
            allClose(data, [0, 0.552787, 2.89443, 7.02492, 0, 0.552787, 2.89443, 7.02492])
        )
    }
}
