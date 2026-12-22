import CoreML

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public typealias Layer = @Sendable (MLTensor) -> MLTensor

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func identity() -> Layer {
    { $0 }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func embedding(weight: MLTensor) -> Layer {
    { x in
        weight.gathering(atIndices: x, alongAxis: 0)
    }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func linear(weight: MLTensor, bias: MLTensor? = nil) -> Layer {
    // Hoist the weight transpose out of the per-call closure so it is built
    // once when the layer is created rather than on every forward pass.
    let weightTransposed = weight.transposed()
    return { x in
        if let bias {
            x.matmul(weightTransposed) + bias
        } else {
            x.matmul(weightTransposed)
        }
    }
}

/// Creates a layer normalization function for floating-point tensors.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func layerNorm(weight: MLTensor, bias: MLTensor, epsilon: Float) -> Layer {
    preconditionFloatingPoint(weight, name: "layerNorm weight")
    preconditionFloatingPoint(bias, name: "layerNorm bias")
    return { x in
        preconditionFloatingPoint(x, name: "layerNorm input")
        // Compute the variance before rounding back to the activation type.
        let values = x.cast(to: Float.self)
        let mean = values.mean(alongAxes: -1, keepRank: true)
        let xshift = values - mean
        let variance = xshift.squared().mean(alongAxes: -1, keepRank: true)
        let invstd = (variance + epsilon).rsqrt()
        let norm = xshift * invstd
        return (norm * weight + bias).cast(like: x)
    }
}

/// Creates an RMS normalization function for floating-point tensors.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func rmsNorm(weight: MLTensor, epsilon: Float) -> Layer {
    preconditionFloatingPoint(weight, name: "rmsNorm weight")
    return { x in
        preconditionFloatingPoint(x, name: "rmsNorm input")
        let values = x.cast(to: Float.self)
        let variance = values.squared().mean(alongAxes: -1, keepRank: true)
        let norm = values * (variance + epsilon).rsqrt()
        return norm.cast(like: x) * weight
    }
}

/// Creates a rotary position embedding layer for floating-point inputs.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func roPE(dims: Int, base: Int = 10_000) -> Layer {
    { x in
        preconditionFloatingPoint(x, name: "roPE input")
        let length = x.shape[x.rank - 2]
        let (cos, sin) = createCosSinTheta(length: length, dims: dims, base: Float(base))
        return computeRoPE(costheta: cos, sintheta: sin, x: x, dims: dims)
    }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
func computeRoPE(
    costheta: MLTensor,
    sintheta: MLTensor,
    x: MLTensor,
    dims: Int
) -> MLTensor {
    // Split both rotary halves in one operation. Some models leave a
    // suffix of each attention head unrotated.
    let half = dims / 2
    let tail = x.shape[x.rank - 1] - dims
    let parts =
        tail == 0
        ? x.split(count: 2, alongAxis: -1)
        : x.split(sizes: [half, half, tail], alongAxis: -1)
    let cos = costheta.cast(like: x)
    let sin = sintheta.cast(like: x)
    let rx1 = parts[0] * cos - parts[1] * sin
    let rx2 = parts[0] * sin + parts[1] * cos
    let rotated = tail == 0 ? [rx1, rx2] : [rx1, rx2, parts[2]]
    return MLTensor(concatenating: rotated, alongAxis: -1)
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
func createCosSinTheta(
    length: Int,
    dims: Int,
    offset: Int = 0,
    base: Float = 10_000
) -> (cos: MLTensor, sin: MLTensor) {
    let half = Float(dims / 2)
    let positions = MLTensor(rangeFrom: Float(offset), to: Float(length), by: 1)
    let freqs = (-MLTensor(rangeFrom: Float(0), to: half, by: 1) * (log(base) / half)).exp()
    let theta = positions.reshaped(to: [-1, 1]) * freqs.reshaped(to: [1, -1])
    return (theta.cos(), theta.sin())
}
