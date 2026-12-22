import CoreML

public enum GELUApproximation {
    case fast
    case precise
    case tanh
}

// Ref: https://github.com/ml-explore/mlx-swift/blob/86ad75ab1ee96cd70325732b37cd830f87d7e43f/Source/MLXNN/Activations.swift#L659
/// Applies the GELU activation.
///
/// - Note: For the exact form (`approximation == nil`) with `Float32` input of at
///   most 1 MiB, the polynomial runs on the CPU and ignores the current
///   `MLComputePolicy`. The exponential still uses the current policy.
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func gelu(_ x: MLTensor, approximation: GELUApproximation? = nil) -> MLTensor {
    switch approximation {
    case .none:
        let scaled = x / sqrt(2 as Float)
        // Keep exp on the caller's compute policy because CPU and GPU exponentials
        // can differ by a few ulps. For up to 1 MiB of Float32 activations the
        // remaining polynomial is cheaper on CPU than repeated GPU dispatches.
        let gaussian = (-scaled * scaled).exp()
        if x.scalarType == Float.self, x.scalarCount <= 1_048_576 / MemoryLayout<Float>.stride {
            return withMLTensorComputePolicy(.cpuOnly) {
                gelu(x, scaled: scaled, gaussian: gaussian)
            }
        }
        return gelu(x, scaled: scaled, gaussian: gaussian)
    case .fast:
        return x * sigmoid(1.702 * x)
    case .precise, .tanh:
        return 0.5 * x * (1 + (sqrt(2 / Float.pi) * (x + 0.044715 * x.pow(3))).tanh())
    }
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
private func gelu(_ x: MLTensor, scaled: MLTensor, gaussian: MLTensor) -> MLTensor {
    x * (1 + erf(scaled, gaussian: gaussian)) / 2
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func sigmoid(_ x: MLTensor) -> MLTensor {
    1 / (1 + (-x).exp())
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func silu(_ x: MLTensor) -> MLTensor {
    x * sigmoid(x)
}

// Ref: https://en.wikipedia.org/wiki/Error_function#Numerical_approximations
@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
public func erf(_ x: MLTensor) -> MLTensor {
    erf(x, gaussian: (-x * x).exp())
}

@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, watchOS 11.0, *)
private func erf(_ x: MLTensor, gaussian: MLTensor) -> MLTensor {
    let a1: Float = 0.254829592
    let a2: Float = -0.284496736
    let a3: Float = 1.421413741
    let a4: Float = -1.453152027
    let a5: Float = 1.061405429
    let p: Float = 0.3275911

    let sign = x.sign()
    let x = x.abs()

    let t = 1 / (1 + p * x)
    let y = 1 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * gaussian

    return sign * y
}
