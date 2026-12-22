# `swift-embeddings`

[![](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2Fjkrukowski%2Fswift-embeddings%2Fbadge%3Ftype%3Dswift-versions)](https://swiftpackageindex.com/jkrukowski/swift-embeddings)
[![](https://img.shields.io/endpoint?url=https%3A%2F%2Fswiftpackageindex.com%2Fapi%2Fpackages%2Fjkrukowski%2Fswift-embeddings%2Fbadge%3Ftype%3Dplatforms)](https://swiftpackageindex.com/jkrukowski/swift-embeddings)

Run embedding models locally in `Swift` using `MLTensor`.
Inspired by [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings).

## Supported Models Architectures

### BERT (Bidirectional Encoder Representations from Transformers)

Some of the supported models on `Hugging Face`:

- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [sentence-transformers/msmarco-bert-base-dot-v5](https://huggingface.co/sentence-transformers/msmarco-bert-base-dot-v5)
- [sentence-transformers/LaBSE](https://huggingface.co/sentence-transformers/LaBSE)
- [thenlper/gte-base](https://huggingface.co/thenlper/gte-base)
- [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)

NOTE: `google-bert/bert-base-uncased` is supported but `weightKeyTransform` must be provided in the `LoadConfig`:

```swift
let modelBundle = try await Bert.loadModelBundle(
    from: "google-bert/bert-base-uncased",
    loadConfig: .googleBert
)
```

### ModernBERT

Some of the supported models on `Hugging Face`:

- [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base)
- [nomic-ai/modernbert-embed-base](https://huggingface.co/nomic-ai/modernbert-embed-base)

NOTE: `answerdotai/ModernBERT-base` is supported but weights must be prefixed with `model.`

```swift
let modelBundle = try await ModernBert.loadModelBundle(
    from: "answerdotai/ModernBERT-base",
    loadConfig: .addWeightKeyPrefix("model.")
)
```

### NomicBERT (Nomic Embed)

Some of the supported models on `Hugging Face`:

- [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5)

### RoBERTa (Robustly Optimized BERT Approach)

Some of the supported models on `Hugging Face`:

- [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base)

NOTE: Weights in `FacebookAI/roberta-base` must be prefixed with `roberta.`, this has to be provided in the `LoadConfig`:

```swift
let modelBundle = try await Roberta.loadModelBundle(
    from: "FacebookAI/roberta-base",
    loadConfig: .addWeightKeyPrefix("roberta.")
)
```

### XLM-RoBERTa (Cross-lingual Language Model - Robustly Optimized BERT Approach)

Some of the supported models on `Hugging Face`:

- [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base)
- [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small)
- [sentence-transformers/paraphrase-multilingual-mpnet-base-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2)
- [tomaarsen/xlm-roberta-base-multilingual-en-ar-fr-de-es-tr-it](https://huggingface.co/tomaarsen/xlm-roberta-base-multilingual-en-ar-fr-de-es-tr-it)

NOTE: Weights in `FacebookAI/xlm-roberta-base` must be prefixed with `roberta.`, this has to be provided in the `LoadConfig`:

```swift
let modelBundle = try await XLMRoberta.loadModelBundle(
    from: "FacebookAI/xlm-roberta-base",
    loadConfig: .addWeightKeyPrefix("roberta.")
)
```

### Qwen3 (Qwen3 Embedding)

Decoder-only embedding models that use last-token pooling. By default `encode` / `batchEncode` apply
`.lastTokenPool(normalize: true)`.
Some of the supported models on `Hugging Face`:

- [jkrukowski/Qwen3-Embedding-0.6B-F32](https://huggingface.co/jkrukowski/Qwen3-Embedding-0.6B-F32)

```swift
let modelBundle = try await Qwen3.loadModelBundle(
    from: "jkrukowski/Qwen3-Embedding-0.6B-F32"
)
let encoded = try modelBundle.encode("The cat is black")
```

The original [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
checkpoint uses `BF16`, which `MLTensor` cannot represent. Use weights converted
to `Float16` or `Float32`. On Intel Macs, use `Float32` for macOS and Mac Catalyst
because the safetensors loader cannot load `Float16` weights on x86_64.

### CLIP (Contrastive Language–Image Pre-training)

NOTE: only text encoding is supported for now.
Some of the supported models on `Hugging Face`:

- [jkrukowski/clip-vit-base-patch16](https://huggingface.co/jkrukowski/clip-vit-base-patch16)
- [jkrukowski/clip-vit-base-patch32](https://huggingface.co/jkrukowski/clip-vit-base-patch32)
- [jkrukowski/clip-vit-large-patch14](https://huggingface.co/jkrukowski/clip-vit-large-patch14)

### Word2Vec

Word2Vec reads the text file one row at a time and keeps the vocabulary and
vector matrix in memory. The first call to `mostSimilar` caches one norm per
word for later searches. For disk-backed storage, see
[SQLiteVec](https://github.com/jkrukowski/SQLiteVec).

Supported models on Hugging Face include

- [jkrukowski/glove-twitter-25](https://huggingface.co/jkrukowski/glove-twitter-25)
- [jkrukowski/glove-twitter-50](https://huggingface.co/jkrukowski/glove-twitter-50)
- [jkrukowski/glove-twitter-100](https://huggingface.co/jkrukowski/glove-twitter-100)
- [jkrukowski/glove-twitter-200](https://huggingface.co/jkrukowski/glove-twitter-200)

### Model2Vec

More info [here](https://huggingface.co/blog/Pringled/model2vec).

Some of the supported models on `Hugging Face`:

- [minishlab/potion-base-2M](https://huggingface.co/minishlab/potion-base-2M)
- [minishlab/potion-base-4M](https://huggingface.co/minishlab/potion-base-4M)
- [minishlab/potion-base-8M](https://huggingface.co/minishlab/potion-base-8M)
- [minishlab/potion-retrieval-32M](https://huggingface.co/minishlab/potion-retrieval-32M)
- [minishlab/potion-base-32M](https://huggingface.co/minishlab/potion-base-32M)
- [minishlab/M2V_base_output](https://huggingface.co/minishlab/M2V_base_output)

### Static Embeddings

More info [here](https://huggingface.co/blog/static-embeddings).

Some of the supported models on `Hugging Face`:

- [sentence-transformers/static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1)
- [sentence-transformers/static-similarity-mrl-multilingual-v1](https://huggingface.co/sentence-transformers/static-similarity-mrl-multilingual-v1)

## Installation

Add the following to your `Package.swift` file. In the package dependencies add:

```swift
dependencies: [
    .package(url: "https://github.com/jkrukowski/swift-embeddings", from: "0.0.16")
]
```

In the target dependencies add:

```swift
dependencies: [
    .product(name: "Embeddings", package: "swift-embeddings")
]
```

## Usage

### Encoding

```swift
import Embeddings

// load model and tokenizer from Hugging Face
let modelBundle = try await Bert.loadModelBundle(
    from: "sentence-transformers/all-MiniLM-L6-v2"
)

// encode text
let encoded = try modelBundle.encode("The cat is black")
let result = await encoded.cast(to: Float.self).shapedArray(of: Float.self).scalars

// print result
print(result)
```

### Batch Encoding

```swift
import Embeddings
import MLTensorUtils

let texts = [
    "The cat is black",
    "The dog is black",
    "The cat sleeps well"
]
let modelBundle = try await Bert.loadModelBundle(
    from: "sentence-transformers/all-MiniLM-L6-v2"
)
let encoded = try modelBundle.batchEncode(texts).cast(to: Float.self)
let distance = cosineDistance(encoded, encoded)
let result = await distance.shapedArray(of: Float.self).scalars
print(result)
```

Transformer bundles pad each batch to its longest input and encode it in a
single pass. Grouping similarly sized texts can reduce peak memory. With
`postProcess = nil`, the result keeps all token positions, including padding.

### Encode Options

The transformer model bundles (`Bert`, `ModernBert`, `NomicBert`, `Qwen3`, `Roberta`,
`XLMRoberta`, `Clip`) share a single `EncodeOptions` struct on `encode` / `batchEncode`:

- `maxLength` — maximum number of tokens per input sequence.
- `padTokenId` — padding token id used by `batchEncode` (`nil` uses the model's own id).
- `postProcess` — how the token-level output is pooled (see below).
- `computePolicy` — the `MLComputePolicy` for the underlying `MLTensor` work.

When you don't pass `options`, each bundle uses its `defaultEncodeOptions`. These are derived at
load time from the model's `sentence-transformers` configuration (`modules.json`,
`*_Pooling/config.json`, the `sentence_*_config.json` transformer config, and the tokenizer's
`model_max_length`) when present — so a
`sentence-transformers` model is pooled correctly out of the box (e.g.
`nomic-ai/nomic-embed-text-v1.5` → `.meanPool(normalize: false)`, `nomic-ai/modernbert-embed-base` →
`.meanPool(normalize: true)`). For plain checkpoints with no such configuration, the bundle falls
back to a per-model static default (`.bert`, `.modernBert`, `.nomicBert`, `.qwen3`,
`.roberta`, `.xlmRoberta`, `.clip`). `Clip` has no `sentence-transformers` layout, so it always
uses `.clip`.

To override, start from a static default (or `bundle.defaultEncodeOptions`) and set the fields you
need:

```swift
var options = EncodeOptions.bert
options.postProcess = .meanPool(normalize: true)
options.computePolicy = .cpuOnly
let encoded = try modelBundle.encode("The cat is black", options: options)
```

#### Pooling (`postProcess`)

- `.clsTokenPool(normalize:)` — use the first (`[CLS]`) token.
- `.meanPool(normalize:)` — average the (attention-masked) tokens.
- `.lastTokenPool(normalize:)` — use the last non-padding token.
- `nil` — return the raw token-level output without pooling.

(`normalize: true` L2-normalizes the pooled embedding.)

Both `encode` and `batchEncode` return `Float16` tensors for `Float16` weights
and `Float32` tensors for `Float32` weights. This applies to raw token output
and all pooling options, including normalization.
Mean pooling and normalization use `Float32` internally to avoid overflow.
Rotary position embeddings (`roPE`) return `Float32` queries and keys for the
same reason. Attention returns the value tensor's floating-point type.
To read either type as Swift `Float` values, use
`await encoded.cast(to: Float.self).shapedArray(of: Float.self).scalars`.
`Model2Vec` and `StaticEmbeddings` always return `Float32`, whatever the weight type.

When building custom transformer layers, supply `Float16` or `Float32` tensors
for attention queries, keys and values, rotary inputs, normalization inputs and
parameters, and token states passed to pooling. Use a floating-point type for
additive attention masks so they can represent negative penalties. Token IDs
and tokenizer padding masks keep their existing types.

When not derived from a `sentence-transformers` config, pooling defaults match each model's
convention (`.clsTokenPool(normalize: false)` for `Bert` / `Roberta` / `XLMRoberta`,
`.lastTokenPool(normalize: true)` for `Qwen3`, `nil` for `ModernBert` / `NomicBert`).

#### Compute policy (`computePolicy`)

Defaults to `.cpuAndGPU`, which also works around an occasional crash in the underlying
`BNNS` matmul implementation, see more [here](https://github.com/jkrukowski/swift-embeddings/issues/17).
Use `.cpuOnly` if you observe high memory usage.

Some steps always run on the CPU, whatever policy you set:

- Embedding-table lookups (token embeddings, `Model2Vec` and `StaticEmbeddings` pooling),
  so the whole vocabulary is never copied to the GPU.
- Each transformer layer, when the activations are `Float16` and have at most 131,072
  values (256 KiB).
- The exact `gelu` polynomial, when the activations are `Float32` and take at most 1 MiB.

For these small inputs, CPU work is faster than many short GPU dispatches. Larger inputs
use the policy you set.

`Clip` also uses `EncodeOptions`, but its pooling is fixed (EOS token → projection → L2
normalize), so `postProcess` is ignored.

The embedding-table bundles (`Model2Vec`, `StaticEmbeddings`) take their relevant
parameters (`normalize`, `truncateDimension`, `maxLength`, `computePolicy`) directly on
`encode` / `batchEncode`.

## Command Line Demo

To run the command line demo, use the following command:

```bash
swift run embeddings-cli <subcommand> [--model-id <model-id>] [--model-file <model-file>] [--text <text>] [--max-length <max-length>]
```

Subcommands:

```bash
bert                    Encode text using BERT model
modern-bert             Encode text using ModernBERT model
nomic-bert              Encode text using Nomic embedding model
qwen3                   Encode text using Qwen3 embedding model
clip                    Encode text using CLIP model
model2vec               Encode text using Model2Vec model
roberta                 Encode text using RoBERTa model
static-embeddings       Encode text using Static Embeddings model
xlm-roberta             Encode text using XLMRoberta model
word2vec                Encode word using Word2Vec model
```

Command line options:

```bash
--model-id <model-id>                       Id of the model to use
--model-file <model-file>                   Path to the model file (only for `Word2Vec`)
--text <text>                               Text to encode
--max-length <max-length>                   Maximum length of the input (not for `Word2Vec`)
-h, --help                                  Show help information.
```

## Tests

Run the unit tests with:

```bash
swift test --no-parallel
```

Run them serially. When tests run in parallel, Core ML can crash while it
compiles several GPU graphs at the same time.

The model accuracy tests compare Swift output against a Python reference. They are
skipped unless `UV_PATH` points at a [`uv`](https://github.com/astral-sh/uv) binary.
`uv` installs the versions pinned in [generate.py](Tests/AccuracyTests/Scripts/generate.py).
Nomic relies on `get_extended_attention_mask` from Transformers 4.x.

Run the tests with `--no-parallel` because concurrent model forward passes can
crash the underlying `MLTensor`/`BNNS` matrix multiplication.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 UV_PATH=$(which uv) CI_DISABLE_NETWORK_MONITOR=1 \
    swift test --no-parallel --filter AccuracyTests
```

- `PYTORCH_ENABLE_MPS_FALLBACK=1` lets the `PyTorch` reference fall back to CPU for ops
  unsupported on `MPS`.
- `CI_DISABLE_NETWORK_MONITOR=1` disables the network monitor (models are downloaded
  before the comparison runs).

## Benchmarks

The [benchmark package](Benchmarks/README.md) measures model loading, encoding
latency and peak memory on macOS 15 or later with Swift 6.1 or later.
From the repository root, list the cases or run the six that need no model
downloads.

```bash
swift package --package-path Benchmarks benchmark list
swift package --package-path Benchmarks --disable-sandbox benchmark \
  --filter '.*(RoPE|SDPA|synthetic).*' --time-units microseconds
```

The full suite uses nine checkpoints (about 6 GB of weights). By default,
setup fetches them from Hugging Face. To use local files, set `MODEL_PATH`
to the directory containing `models/<organization>/<model>/`.

```bash
swift package --package-path Benchmarks --disable-sandbox benchmark
```

See the [Apple M1 results](Benchmarks/README.md#release-results-on-apple-m1)
and [commands for individual models](Benchmarks/README.md#running).

## Code Formatting

This project uses [swift-format](https://github.com/swiftlang/swift-format). To format the code run:

```bash
swift format . -i -r --configuration .swift-format
```

## Acknowledgements

This project is based on and uses some of the code from:

- [mlx-embeddings](https://github.com/Blaizzy/mlx-embeddings)
