import CoreML
import Foundation

/// Computes [scaled dot product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
/// with floating-point queries, keys, and values.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func sdpa(
    query: MLTensor,
    key: MLTensor,
    value: MLTensor,
    mask: MLTensor? = nil,
    scale: Float? = nil
) -> MLTensor {
    preconditionFloatingPoint(query, name: "query")
    preconditionFloatingPoint(key, name: "key")
    preconditionFloatingPoint(value, name: "value")
    precondition(
        query.rank >= 2,
        "query must have at least 2 dimensions, got shape \(query.shape)"
    )
    precondition(
        key.rank >= 2,
        "key must have at least 2 dimensions, got shape \(key.shape)"
    )
    precondition(
        value.rank >= 2,
        "value must have at least 2 dimensions, got shape \(value.shape)"
    )
    precondition(
        query.rank == key.rank,
        "query and key must have the same rank, got query: \(query.rank), key: \(key.rank)"
    )
    precondition(
        key.rank == value.rank,
        "key and value must have the same rank, got key: \(key.rank), value: \(value.rank)"
    )

    let queryLastDim = query.shape[query.shape.count - 1]
    let scaleFactor = scale ?? (1.0 / sqrt(Float(queryLastDim)))

    let rank = key.rank
    var permutation = Array(0..<rank)
    permutation[rank - 2] = rank - 1
    permutation[rank - 1] = rank - 2
    let keyTransposed = key.transposed(permutation: permutation)

    // Compute the dot products in Float32: Float16 products can exceed 65,504
    // and become infinite. Scale afterwards, because scaling queries first can
    // flush small values to zero on the GPU. Keep small probabilities in
    // Float32 until they have weighted the values.
    let scores =
        query.cast(to: Float.self).matmul(keyTransposed.cast(to: Float.self)) * scaleFactor
    let logits = mask.map { scores + $0 } ?? scores
    return logits.softmax(alongAxis: -1).matmul(value).cast(like: value)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
package func preconditionFloatingPoint(
    _ tensor: MLTensor,
    name: StaticString,
    file: StaticString = #fileID,
    line: UInt = #line
) {
    precondition(
        tensor.scalarType is any BinaryFloatingPoint.Type,
        "\(name) must be a floating-point tensor, got \(tensor.scalarType)",
        file: file,
        line: line
    )
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func norm(_ x: MLTensor, alongAxes: Int = 1, keepRank: Bool = false) -> MLTensor {
    x.squared().sum(alongAxes: alongAxes, keepRank: keepRank).squareRoot()
}

/// Normalizes floating-point embeddings along the specified axis.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func normalizeEmbeddings(
    _ embeddings: MLTensor,
    alongAxes: Int = -1,
    keepRank: Bool = true,
    eps: Float = 1e-9
) -> MLTensor {
    preconditionFloatingPoint(embeddings, name: "embeddings")
    // Squaring a Float16 value as small as 256 would overflow.
    let values = embeddings.cast(to: Float.self)
    let norm = norm(values, alongAxes: alongAxes, keepRank: keepRank)
    return (values / pointwiseMax(norm, MLTensor(eps))).cast(like: embeddings)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func cosineSimilarity(_ x: MLTensor, _ y: MLTensor, alongAxes: Int = 1) -> MLTensor {
    let normX = norm(x, alongAxes: alongAxes)
    let normY = norm(y, alongAxes: alongAxes)
    return x.matmul(y.transposed()) / (normX * normY)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func dotProduct(_ x: MLTensor, _ y: MLTensor) -> MLTensor {
    x.transposed().matmul(y)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func cosineDistance(_ x: MLTensor, _ y: MLTensor, alongAxes: Int = 1) -> MLTensor {
    1 - cosineSimilarity(x, y, alongAxes: alongAxes)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func euclideanDistance(_ x: MLTensor, _ y: MLTensor, alongAxes: Int = 1) -> MLTensor {
    (x - y).squared().sum(alongAxes: alongAxes).squareRoot()
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func additiveCausalMask<Scalar: MLTensorScalar>(
    _ n: Int32,
    scalarType: Scalar.Type = Float.self
) -> MLTensor {
    let indices = MLTensor(0..<n)
    let mask = indices.expandingShape(at: 1) .< indices.expandingShape(at: 0)
    // Apply the penalty before casting so unmasked Float16 entries stay zero.
    return (mask.cast(to: Float.self) * -1e9).cast(to: scalarType)
}
