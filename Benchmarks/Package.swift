// swift-tools-version: 6.1
import PackageDescription

let package = Package(
    name: "benchmarks",
    platforms: [
        .macOS(.v15)
    ],
    dependencies: [
        .package(name: "swift-embeddings", path: ".."),
        .package(url: "https://github.com/huggingface/swift-transformers.git", from: "1.4.0"),
        .package(url: "https://github.com/ordo-one/benchmark", from: "1.33.0"),
    ],
    targets: [
        .executableTarget(
            name: "EmbeddingsBenchmarks",
            dependencies: [
                .product(name: "Embeddings", package: "swift-embeddings"),
                .product(name: "MLTensorUtils", package: "swift-embeddings"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Benchmark", package: "benchmark"),
            ],
            path: "Benchmarks/EmbeddingsBenchmarks",
            plugins: [
                .plugin(name: "BenchmarkPlugin", package: "benchmark")
            ]
        )
    ]
)
