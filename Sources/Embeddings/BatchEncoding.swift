import CoreML

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
extension BatchTokenizeResult {
    func encode(
        postProcess: PostProcess?,
        forward: (MLTensor, MLTensor?) -> MLTensor
    ) -> MLTensor {
        let inputIds = MLTensor(shape: shape, scalars: tokens)
        let needsMask = attentionMask.contains { $0 != 1 }
        let mask = needsMask ? MLTensor(shape: shape, scalars: attentionMask) : nil
        let output = forward(inputIds, mask)
        return processResult(output, with: postProcess, attentionMask: mask)
    }
}
