import CoreML
import Foundation
import MLTensorUtils

/// Limit the lifetime of Core ML's temporary buffers to a single layer.
/// The returned state remains alive for the next layer.
///
/// On arm64, `Float16` input of at most 131,072 values runs every layer on the
/// CPU and ignores the current `MLComputePolicy`.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
func applyLayers<Layer>(
    _ layers: [Layer],
    to input: MLTensor,
    _ apply: (Layer, MLTensor) -> MLTensor
) -> MLTensor {
    var state = input
    for layer in layers {
        state = autoreleasepool {
            #if arch(arm64)
                // For up to 256 KiB of Float16 activations, CPU execution avoids
                // repeated GPU dispatches for the small operations in each layer.
                if input.scalarType == Float16.self, input.scalarCount <= 131_072 {
                    return withMLTensorComputePolicy(.cpuOnly) { apply(layer, state) }
                }
            #endif
            return apply(layer, state)
        }
    }
    return state
}

/// Keep sparse lookups on the CPU. A GPU gather can copy the entire
/// vocabulary to retrieve just a few rows.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
func vocabularyEmbedding(weight: MLTensor) -> MLTensorUtils.Layer {
    { ids in
        withMLTensorComputePolicy(.cpuOnly) {
            weight.gathering(atIndices: ids, alongAxis: 0)
        }
    }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
private func splitHeads(_ tensor: MLTensor, count: Int, size: Int) -> MLTensor {
    tensor.reshaped(to: [tensor.shape[0], tensor.shape[1], count, size])
}

/// Shared by the BERT, RoBERTa and XLM-RoBERTa encoders.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
func bertSelfAttention(
    query: MLTensor,
    key: MLTensor,
    value: MLTensor,
    attentionMask: MLTensor?,
    numAttentionHeads: Int,
    attentionHeadSize: Int,
    allHeadSize: Int
) -> MLTensor {
    preconditionFloatingPoint(query, name: "query")
    preconditionFloatingPoint(key, name: "key")
    preconditionFloatingPoint(value, name: "value")
    let queries = splitHeads(query, count: numAttentionHeads, size: attentionHeadSize)
        .transposed(permutation: 0, 2, 1, 3)
    // Go straight to [batch, heads, headSize, tokens] for Q @ Kᵀ.
    let keys = splitHeads(key, count: numAttentionHeads, size: attentionHeadSize)
        .transposed(permutation: 0, 2, 3, 1)
    let values = splitHeads(value, count: numAttentionHeads, size: attentionHeadSize)
        .transposed(permutation: 0, 2, 1, 3)
    // Like `sdpa`: keep scores and probabilities in Float32, so Float16 products
    // cannot overflow and small probabilities do not underflow.
    let scores =
        queries.cast(to: Float.self).matmul(keys.cast(to: Float.self))
        / sqrt(Float(attentionHeadSize))
    let logits = attentionMask.map { scores + $0.cast(to: Float.self) } ?? scores
    let context = logits.softmax(alongAxis: -1).matmul(values).cast(like: values)
        .transposed(permutation: 0, 2, 1, 3)
    return context.reshaped(to: [context.shape[0], context.shape[1], allHeadSize])
}
