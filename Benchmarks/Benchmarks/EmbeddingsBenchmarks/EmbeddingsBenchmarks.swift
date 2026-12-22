import Benchmark
import CoreML
import Embeddings
import Foundation
import MLTensorUtils

private enum ModelId {
    static let bert = "sentence-transformers/all-MiniLM-L6-v2"
    static let qwen3 = "jkrukowski/Qwen3-Embedding-0.6B-F32"
    static let modernBert = "answerdotai/ModernBERT-base"
    static let nomicBert = "nomic-ai/nomic-embed-text-v1.5"
    static let xlmRoberta = "FacebookAI/xlm-roberta-base"
    static let roberta = "FacebookAI/roberta-base"
    static let clip = "jkrukowski/clip-vit-base-patch32"
    static let model2Vec = "minishlab/potion-base-2M"
    static let staticEmbeddings = "sentence-transformers/static-retrieval-mrl-en-v1"
}

private let sampleText = "The quick brown fox jumps over the lazy dog."

// 25 repetitions of ten WordPieces, four more words and two special tokens.
private func makeLongText() -> String {
    String(repeating: sampleText + " ", count: 25) + "This is the end"
}

private func makeSampleBatch() -> [String] {
    [
        sampleText,
        "A journey of a thousand miles begins with a single step.",
        "To be or not to be, that is the question.",
        "All that glitters is not gold.",
        "The early bird catches the worm.",
        "Actions speak louder than words.",
        "Better late than never, but never late is better.",
        "A picture is worth a thousand words.",
    ]
}

let benchmarks: @Sendable () -> Void = {
    Benchmark.defaultConfiguration = .init(
        metrics: [
            .wallClock,
            .throughput,
            .peakMemoryResident,
            .mallocCountTotal,
        ],
        maxIterations: 100
    )

    Benchmark("Load Bert ModelBundle") { benchmark, folder in
        for _ in benchmark.scaledIterations {
            blackHole(try await Bert.loadModelBundle(from: folder))
        }
    } setup: {
        try await modelFolder(ModelId.bert)
    }

    Benchmark(
        "Load and encode (Bert)",
        configuration: .init(warmupIterations: 0, maxIterations: 1)
    ) { benchmark, folder in
        for _ in benchmark.scaledIterations {
            let bundle = try await Bert.loadModelBundle(from: folder)
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await modelFolder(ModelId.bert)
    }

    // Wait for Core ML to finish computing the embedding in every timed iteration.
    Benchmark("Encode (Bert)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await Bert.loadModelBundle(from: modelFolder(ModelId.bert))
    }

    Benchmark("Encode 256 tokens (Bert)") { benchmark, inputs in
        let (bundle, text) = inputs
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(text).shapedArray(of: Float.self))
        }
    } setup: {
        (try await Bert.loadModelBundle(from: modelFolder(ModelId.bert)), makeLongText())
    }

    Benchmark("Batch encode (Bert)") { benchmark, inputs in
        let (bundle, texts) = inputs
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.batchEncode(texts).shapedArray(of: Float.self))
        }
    } setup: {
        (try await Bert.loadModelBundle(from: modelFolder(ModelId.bert)), makeSampleBatch())
    }

    Benchmark("Mixed lengths (Bert)") { benchmark, inputs in
        let (bundle, texts) = inputs
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.batchEncode(texts).shapedArray(of: Float.self))
        }
    } setup: { () async throws -> (Bert.ModelBundle, [String]) in
        let bundle = try await Bert.loadModelBundle(from: modelFolder(ModelId.bert))
        let batch = makeSampleBatch()
        return (bundle, [batch[0], makeLongText(), batch[1], batch[2]])
    }

    Benchmark(
        "Encode (Qwen3)",
        configuration: .init(
            maxDuration: .seconds(20),
            maxIterations: 50
        )
    ) { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await Qwen3.loadModelBundle(from: modelFolder(ModelId.qwen3))
    }

    Benchmark("Encode (ModernBert)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await ModernBert.loadModelBundle(
            from: modelFolder(ModelId.modernBert),
            loadConfig: .addWeightKeyPrefix("model.")
        )
    }

    Benchmark("Encode (NomicBert)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await NomicBert.loadModelBundle(from: modelFolder(ModelId.nomicBert))
    }

    Benchmark("Encode (XLMRoberta)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await XLMRoberta.loadModelBundle(
            from: modelFolder(ModelId.xlmRoberta),
            loadConfig: .addWeightKeyPrefix("roberta.")
        )
    }

    Benchmark("Encode (Roberta)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await Roberta.loadModelBundle(
            from: modelFolder(ModelId.roberta),
            loadConfig: .addWeightKeyPrefix("roberta.")
        )
    }

    Benchmark("Encode (Clip)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await Clip.loadModelBundle(from: modelFolder(ModelId.clip))
    }

    Benchmark("Encode (Model2Vec)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await Model2Vec.loadModelBundle(from: modelFolder(ModelId.model2Vec))
    }

    Benchmark("Batch encode (Model2Vec)") { benchmark, inputs in
        let (bundle, texts) = inputs
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.batchEncode(texts).shapedArray(of: Float.self))
        }
    } setup: {
        (
            try await Model2Vec.loadModelBundle(from: modelFolder(ModelId.model2Vec)),
            makeSampleBatch()
        )
    }

    Benchmark("Encode (StaticEmbeddings)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(try await bundle.encode(sampleText).shapedArray(of: Float.self))
        }
    } setup: {
        try await StaticEmbeddings.loadModelBundle(
            from: modelFolder(ModelId.staticEmbeddings),
            loadConfig: .staticEmbeddings
        )
    }

    Benchmark("RoPE (12 tokens)") { benchmark, inputs in
        let (rotate, tensor) = inputs
        for _ in benchmark.scaledIterations {
            let result = withMLTensorComputePolicy(.cpuAndGPU) { rotate(tensor) }
            blackHole(await result.shapedArray(of: Float.self))
        }
    } setup: {
        (
            roPE(dims: 64),
            MLTensor(ones: [1, 12, 12, 64], scalarType: Float.self)
        )
    }

    Benchmark("SDPA (1024 tokens)") { benchmark, tensor in
        for _ in benchmark.scaledIterations {
            let result = withMLTensorComputePolicy(.cpuAndGPU) {
                sdpa(query: tensor, key: tensor, value: tensor)
            }
            blackHole(await result.shapedArray(of: Float.self))
        }
    } setup: {
        MLTensor(ones: [1, 12, 1024, 64], scalarType: Float.self)
    }

    Benchmark("Batch truncate (StaticEmbeddings, synthetic)") { benchmark, inputs in
        let (bundle, texts) = inputs
        for _ in benchmark.scaledIterations {
            let result = try bundle.batchEncode(texts, normalize: true, truncateDimension: 384)
            blackHole(await result.shapedArray(of: Float.self))
        }
    } setup: { () -> (StaticEmbeddings.ModelBundle, [String]) in
        let bundle = StaticEmbeddings.ModelBundle(
            model: StaticEmbeddings.Model(
                embeddings: MLTensor(ones: [128, 1024], scalarType: Float.self)
            ),
            tokenizer: FixedTokenizer()
        )
        return (bundle, makeSampleBatch())
    }

    let wordFile = temporaryWordVectorURL()
    Benchmark("Load Word2Vec (synthetic)") { benchmark in
        for _ in benchmark.scaledIterations {
            blackHole(try await Word2Vec.loadModelBundle(from: wordFile))
        }
    } setup: {
        try writeWordVectors(to: wordFile)
    } teardown: {
        try FileManager.default.removeItem(at: wordFile)
    }

    Benchmark("Batch encode (Word2Vec, synthetic)") { benchmark, inputs in
        let (bundle, words) = inputs
        for _ in benchmark.scaledIterations {
            if let vectors = bundle.batchEncode(words) {
                blackHole(await vectors.shapedArray(of: Float.self))
            } else {
                preconditionFailure("Missing words in generated vocabulary")
            }
        }
    } setup: { () async throws -> (Word2Vec.ModelBundle, [String]) in
        let bundle = try await makeWordVectorBundle()
        let words = [3, 312, 912, 4182, 12, 37, 460, 9087].map { "word\($0)" }
        return (bundle, words)
    }

    Benchmark("Word2Vec most similar (synthetic)") { benchmark, bundle in
        for _ in benchmark.scaledIterations {
            blackHole(await bundle.mostSimilar(to: "word3", topK: 5))
        }
    } setup: {
        try await makeWordVectorBundle()
    }
}
