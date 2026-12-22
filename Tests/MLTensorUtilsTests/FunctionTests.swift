import CoreML
import Numerics
import Testing
import TestingUtils

@testable import MLTensorUtils

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func additiveCasualMask() async {
    let result = additiveCausalMask(3)

    #expect(result.shape == [3, 3])
    let resultArray = await result.scalars(of: Float.self)
    let expectedArray: [Float] = [0, -1e9, -1e9, 0, 0, -1e9, 0, 0, 0]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func attentionWithMoreKeysThanHeadDimensions() async {
    let query = MLTensor.float(shape: [1, 2, 6, 4]) / 48
    let key = MLTensor.float(shape: [1, 2, 10, 4]) / 80
    let value = 1 - key
    let mask = MLTensor([Float](repeating: 0, count: 8) + [-1e9, -1e9])
    let scores = query.matmul(key.transposed(permutation: 0, 1, 3, 2))
    for scale: Float? in [nil, 0.3] {
        for bias: MLTensor? in [nil, mask] {
            let scaled = scores * (scale ?? 0.5)
            let expected = (bias.map { scaled + $0 } ?? scaled).softmax(alongAxis: -1).matmul(value)
            let output = sdpa(query: query, key: key, value: value, mask: bias, scale: scale)
            #expect(output.shape == [1, 2, 6, 4])
            let actual = await output.scalars(of: Float.self)
            let reference = await expected.scalars(of: Float.self)
            #expect(allClose(actual, reference, absoluteTolerance: 1e-6, relativeTolerance: 0))
        }
    }
}

#if !arch(x86_64)
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func float16AttentionMatchesZeroMask() async throws {
        // The first softmax probability underflows in Float16 before weighting the value.
        let query = MLTensor(ones: [1, 1, 1], scalarType: Float16.self)
        let key = MLTensor(shape: [1, 2, 1], scalars: [-20, 0], scalarType: Float16.self)
        let value = MLTensor(shape: [1, 2, 1], scalars: [60_000, 0], scalarType: Float16.self)
        let mask = MLTensor(zeros: [1, 2], scalarType: Float.self)
        let output = sdpa(query: query, key: key, value: value)
        let masked = sdpa(query: query, key: key, value: value, mask: mask)

        try #require(output.scalarType is Float16.Type)
        try #require(masked.scalarType is Float16.Type)
        let actual = await output.scalars(of: Float16.self)
        let expected = await masked.scalars(of: Float16.self)
        #expect(actual == expected)
        #expect(actual[0] > 0)
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func float16AttentionScoresDoNotOverflow() async throws {
        // Each unscaled dot product is 64 * 40 * 40 = 102,400, above the Float16 maximum.
        let query = MLTensor(repeating: 40, shape: [1, 1, 2, 64], scalarType: Float16.self)
        let value = MLTensor(shape: [1, 1, 2, 1], scalars: [1, 3], scalarType: Float16.self)
        for policy in [MLComputePolicy.cpuOnly, .cpuAndGPU] {
            let output = withMLTensorComputePolicy(policy) {
                sdpa(query: query, key: query, value: value)
            }
            try #require(output.scalarType is Float16.Type)
            #expect(await output.scalars(of: Float16.self) == [2, 2])
        }
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func float16CausalMaskKeepsVisibleTokens() async throws {
        let mask = additiveCausalMask(2, scalarType: Float16.self)
        try #require(mask.scalarType is Float16.Type)
        let values = await mask.scalars(of: Float16.self)
        #expect(values[0] == 0)
        #expect(values[1] < -10_000)
        #expect(values[2] == 0)
        #expect(values[3] == 0)
    }
#endif

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func norm() async {
    let x = MLTensor(
        shape: [2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let result = norm(x)

    #expect(result.shape == [2])
    let resultArray = await result.scalars(of: Float.self)
    let expectedArray: [Float] = [3.7417, 8.7749]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func cosineSimilarity1D() async {
    let x = MLTensor(
        shape: [1, 6],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let y = MLTensor(
        shape: [1, 6],
        scalars: [4, 5, 6, 7, 8, 9],
        scalarType: Float.self
    )
    let result = cosineSimilarity(x, y)

    #expect(result.shape == [1, 1])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [0.980653]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func cosineSimilarity2D() async {
    let x = MLTensor(
        shape: [2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let y = MLTensor(
        shape: [2, 3],
        scalars: [4, 5, 6, 7, 8, 9],
        scalarType: Float.self
    )
    let result = cosineSimilarity(x, y)

    #expect(result.shape == [2, 2])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [0.9746318, 0.4090946, 2.3452077, 0.9981909]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func cosineSimilaritySameTensor() async {
    let x = MLTensor(
        shape: [2, 3],
        scalars: [1, 2, 3, 1, 2, 3],
        scalarType: Float.self
    )
    let result = cosineSimilarity(x, x)

    #expect(result.shape == [2, 2])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [1.0, 1.0, 1.0, 1.0]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func dotProduct1D() async {
    let x = MLTensor(
        shape: [6],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let y = MLTensor(
        shape: [6],
        scalars: [4, 5, 6, 7, 8, 9],
        scalarType: Float.self
    )
    let result = dotProduct(x, y)

    #expect(result.shape == [])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [154]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func dotProduct2D() async {
    let x = MLTensor(
        shape: [2, 2],
        scalars: [1, 0, 0, 1],
        scalarType: Float.self
    )
    let y = MLTensor(
        shape: [2, 2],
        scalars: [4, 5, 6, 7],
        scalarType: Float.self
    )
    let result = dotProduct(x, y)

    #expect(result.shape == [2, 2])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [4, 5, 6, 7]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func euclideanDistance1D() async {
    let x = MLTensor(
        shape: [6],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let y = MLTensor(
        shape: [6],
        scalars: [4, 5, 6, 7, 8, 9],
        scalarType: Float.self
    )
    let result = euclideanDistance(x, y, alongAxes: 0)

    #expect(result.shape == [])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [7.34846]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func euclideanDistance2D() async {
    let x = MLTensor(
        shape: [2, 2],
        scalars: [1, 0, 0, 1],
        scalarType: Float.self
    )
    let y = MLTensor(
        shape: [2, 2],
        scalars: [4, 5, 6, 7],
        scalarType: Float.self
    )
    let result = euclideanDistance(x, y, alongAxes: 1)

    #expect(result.shape == [2])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [5.83095, 8.48528]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func euclideanDistanceSameTensor() async {
    let x = MLTensor(
        shape: [6],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let result = euclideanDistance(x, x, alongAxes: 0)

    #expect(result.shape == [])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [0.0]
    #expect(allClose(resultArray, expectedArray) == true)
}

#if compiler(>=6.2) && os(macOS)
    @available(macOS 15.0, *)
    @Test func normalizationRequiresFloatingPointEmbeddings() async {
        await #expect(processExitsWith: .failure) {
            _ = normalizeEmbeddings(MLTensor([3, 4] as [Int32]))
        }
    }

    @available(macOS 15.0, *)
    @Test func attentionRequiresFloatingPointInputs() async {
        await #expect(processExitsWith: .failure) {
            let query = MLTensor(zeros: [1, 1], scalarType: Int32.self)
            let input = MLTensor(zeros: [1, 1], scalarType: Float.self)
            _ = sdpa(query: query, key: input, value: input)
        }
        await #expect(processExitsWith: .failure) {
            let key = MLTensor(zeros: [1, 1], scalarType: Int32.self)
            let input = MLTensor(zeros: [1, 1], scalarType: Float.self)
            _ = sdpa(query: input, key: key, value: input)
        }
        await #expect(processExitsWith: .failure) {
            let query = MLTensor(zeros: [1, 1], scalarType: Float.self)
            let key = MLTensor(zeros: [2, 1], scalarType: Float.self)
            let value = MLTensor(shape: [2, 1], scalars: [true, false])
            _ = sdpa(query: query, key: key, value: value)
        }
    }
#endif
