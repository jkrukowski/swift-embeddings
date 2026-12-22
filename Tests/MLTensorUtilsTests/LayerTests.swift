import CoreML
import Numerics
import Testing
import TestingUtils

@testable import MLTensorUtils

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func embeddingLayer1D() async {
    let embedding = embedding(weight: MLTensor.float(shape: [12]))
    let result = embedding(MLTensor([0, 2, 4] as [Int32]))

    #expect(result.shape == [3])
    let resultArray = await result.scalars(of: Float.self)
    #expect(resultArray == [0, 2, 4])
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func embeddingLayer2D() async {
    let embedding = embedding(weight: MLTensor.float(shape: [6, 2]))
    let result = embedding(MLTensor([0, 2, 4] as [Int32]))

    #expect(result.shape == [3, 2])
    let resultArray = await result.scalars(of: Float.self)
    #expect(resultArray == [0, 1, 4, 5, 8, 9])
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func embeddingLayer3D() async {
    let embedding = embedding(weight: MLTensor.float(shape: [2, 2, 2]))
    let result = embedding(MLTensor([0, 1] as [Int32]))

    #expect(result.shape == [2, 2, 2])
    let resultArray = await result.scalars(of: Float.self)
    #expect(resultArray == [0, 1, 2, 3, 4, 5, 6, 7])
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func layerNorm1D() async {
    let weight = MLTensor(
        shape: [3],
        scalars: [1, 2, 3],
        scalarType: Float.self
    )
    let bias = MLTensor(
        shape: [3],
        scalars: [4, 5, 6],
        scalarType: Float.self
    )
    let layerNorm = layerNorm(weight: weight, bias: bias, epsilon: 1e-5)
    let input = MLTensor(
        shape: [2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let result = layerNorm(input)

    #expect(result.shape == [2, 3])
    let resultArray = await result.scalars(of: Float.self)
    let expectedArray: [Float] = [2.7753, 5.0000, 9.6742, 2.7753, 5.0000, 9.6742]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func layerNorm2D() async {
    let weight = MLTensor(
        shape: [2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let bias = MLTensor(
        shape: [2, 3],
        scalars: [4, 5, 6, 7, 8, 9],
        scalarType: Float.self
    )
    let layerNorm = layerNorm(weight: weight, bias: bias, epsilon: 1e-5)
    let input = MLTensor(
        shape: [1, 2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let result = layerNorm(input)

    #expect(result.shape == [1, 2, 3])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [2.7753, 5.0000, 9.6742, 2.1011, 8.0000, 16.3484]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func layerNorm3D() async {
    let weight = MLTensor(
        shape: [1, 2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let bias = MLTensor(
        shape: [1, 2, 3],
        scalars: [4, 5, 6, 7, 8, 9],
        scalarType: Float.self
    )
    let layerNorm = layerNorm(weight: weight, bias: bias, epsilon: 1e-5)
    let input = MLTensor(
        shape: [1, 2, 3],
        scalars: [1, 2, 3, 4, 5, 6],
        scalarType: Float.self
    )
    let result = layerNorm(input)

    #expect(result.shape == [1, 2, 3])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] = [2.7753, 5.0000, 9.6742, 2.1011, 8.0000, 16.3484]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func roPE() async {
    let input = MLTensor(
        shape: [3, 4],
        scalars: [1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10],
        scalarType: Float.self
    )
    let roPE = roPE(dims: 4, base: 10_000)
    let result = roPE(input)

    #expect(result.shape == [3, 4])
    let resultArray = await result.shapedArray(of: Float.self).scalars
    let expectedArray: [Float] =
        [
            1.0, 2.0, 3.0, 4.0,
            -2.88762, 4.92975, 6.6077, 7.04965,
            -11.0967, 7.79841, 2.61976, 10.158,
        ]
    #expect(allClose(resultArray, expectedArray) == true)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func partialRoPEPreservesSuffixOfEveryHead() async {
    let rows: [Float] = [1, 2, 3, 4, 17, 18, 4, 5, 6, 7, 19, 20]
    let input = MLTensor(shape: [1, 2, 2, 6], scalars: rows + rows)
    let layer = roPE(dims: 4)
    let output = layer(input)
    let expected: [Float] = [1, 2, 3, 4, 17, 18, -2.88762, 4.92975, 6.6077, 7.04965, 19, 20]
    #expect(output.shape == input.shape)
    #expect(await allClose(output.scalars(of: Float.self), expected + expected))
}

#if !arch(x86_64)
    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func float16PartialRoPEPreservesSuffix() async throws {
        let input = MLTensor(shape: [2, 3], scalars: [1, 0, 2, 1, 0, 3] as [Float16])
        let output = roPE(dims: 2)(input)
        try #require(output.scalarType is Float16.Type)
        let values = await output.scalars(of: Float16.self)
        #expect(values == [1, 0, 2, Float16(cos(1.0)), Float16(sin(1.0)), 3])
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func float16LayerNormAvoidsOverflowAndPreservesZeroVariance() async throws {
        let layer = layerNorm(
            weight: MLTensor([1, 2] as [Float16]),
            bias: MLTensor(zeros: [2], scalarType: Float.self),
            epsilon: 1e-12
        )
        let output = layer(MLTensor(shape: [2, 2], scalars: [512, -512, 1, 1] as [Float16]))
        try #require(output.scalarType is Float16.Type)
        #expect(await output.scalars(of: Float16.self) == [1, -2, 0, 0])
    }

    @available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
    @Test func float16RMSNormAvoidsOverflow() async throws {
        let layer = rmsNorm(weight: MLTensor([1, 2] as [Float16]), epsilon: 1e-6)
        let output = layer(MLTensor([512, -512] as [Float16]))
        try #require(output.scalarType is Float16.Type)
        #expect(await output.scalars(of: Float16.self) == [1, -2])
    }
#endif

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
@Test func integerInputsKeepFractionalResults() async throws {
    // Two positions, a rotated pair and an unrotated suffix.
    let input = MLTensor(shape: [2, 3], scalars: [1, 0, 2, 1, 0, 3] as [Int32])
    let rotated = roPE(dims: 2)(input)
    try #require(rotated.scalarType is Float.Type)
    #expect(allClose(await rotated.scalars(of: Float.self), [1, 0, 2, Float.cos(1), Float.sin(1), 3]))

    let norm = layerNorm(
        weight: MLTensor(ones: [2], scalarType: Float.self),
        bias: MLTensor(zeros: [2], scalarType: Float.self),
        epsilon: 0
    )(MLTensor(shape: [1, 2], scalars: [1, 2] as [Int32]))
    try #require(norm.scalarType is Float.Type)
    #expect(allClose(await norm.scalars(of: Float.self), [-1, 1]))
}
