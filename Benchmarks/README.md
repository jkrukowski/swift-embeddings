# Benchmarks

Run these commands from `Benchmarks/` on macOS 15 or later with Swift 6.1
or later. [Benchmark](https://github.com/ordo-one/benchmark) builds the
local library in release mode and runs each case in a separate process.
See the [Apple M1 results](#release-results-on-apple-m1) for the comparison
with `main`.

## Running

List all 21 cases, then run the six that use generated inputs. Once SwiftPM
has resolved the package dependencies, these six cases run offline.

```bash
swift package benchmark list
swift package --disable-sandbox benchmark \
  --filter '.*(RoPE|SDPA|synthetic).*' --time-units microseconds
```

The other 15 cases fetch checkpoints from Hugging Face during setup.
To use local files, set `MODEL_PATH` to the directory **above** `models/`.
For example, if MiniLM is in
`$HOME/Documents/huggingface/models/sentence-transformers/all-MiniLM-L6-v2/`,
set the variable before running any model cases.

```bash
export MODEL_PATH="$HOME/Documents/huggingface"
```

Choose a filter or omit it to run the full suite.

```bash
# Six MiniLM cases
swift package --disable-sandbox benchmark \
  --filter '.*(\(Bert\)|Load Bert).*' --time-units microseconds

# Pretrained Qwen3 and StaticEmbeddings
swift package --disable-sandbox benchmark \
  --filter '.*Encode \((Qwen3|StaticEmbeddings)\).*' --time-units microseconds

# All 21 cases, using all nine checkpoints
swift package --disable-sandbox benchmark --time-units microseconds
```

### Checkpoints

The links identify the Float32 revisions used for the benchmarks below.
The nine weight files total about 6 GB. Keep the tokenizers, model configuration
and any Sentence Transformers subdirectories alongside the weights.
CLIP uses `vocab.json` and `merges.txt`. StaticEmbeddings expects
`0_StaticEmbedding/model.safetensors` and `0_StaticEmbedding/tokenizer.json`.

| Model | Path under `$MODEL_PATH/models/` | Weights |
| --- | --- | ---: |
| MiniLM (Bert) | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) | 91 MB |
| Qwen3 | [jkrukowski/Qwen3-Embedding-0.6B-F32](https://huggingface.co/jkrukowski/Qwen3-Embedding-0.6B-F32/tree/ee8d02830dbd8d360b0151f5a46c777fc0334302) | 2,383 MB |
| ModernBERT | [answerdotai/ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8) | 599 MB |
| NomicBERT | [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5/tree/e9b6763023c676ca8431644204f50c2b100d9aab) | 547 MB |
| XLM-RoBERTa | [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base/tree/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089) | 1,116 MB |
| RoBERTa | [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base/tree/e2da8e2f811d1448a5b465c236feacd80ffbac7b) | 499 MB |
| CLIP | [jkrukowski/clip-vit-base-patch32](https://huggingface.co/jkrukowski/clip-vit-base-patch32/tree/dedf8d2f9ecd451db92cf0cce835a3860e1f8b05) | 605 MB |
| Model2Vec | [minishlab/potion-base-2M](https://huggingface.co/minishlab/potion-base-2M/tree/14a13cec05bc06a71787df81317c0de6b6d2fbf4) | 8 MB |
| StaticEmbeddings | [sentence-transformers/static-retrieval-mrl-en-v1](https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/tree/f60985c706f192d45d218078e49e5a8b6f15283a) | 125 MB |

## What the cases measure

- **Load** constructs the model bundle from a local checkpoint. **Load and
  encode** also waits for the first embedding. It runs once per process
  without warmup. The operating system may cache files between runs.
- **Encode** loads the model in setup. Each timed iteration tokenizes the
  input, runs inference and waits for Core ML to materialize the Float32
  result. Short encode cases use “The quick brown fox jumps over the lazy dog.”
  Each model uses its default options. ModernBERT returns token embeddings.
  Pretrained StaticEmbeddings returns all 1,024 dimensions.
- **Batch encode** uses eight short sentences for MiniLM and Model2Vec.
  **Mixed lengths** places a 256-token passage second in a batch of four.
  MiniLM pads the short inputs to 256 tokens and encodes the four inputs in
  one pass. Throughput counts batches per second.
- **Rotary position embeddings (RoPE)** use 12 tokens. **Scaled dot product
  attention (SDPA)** uses 1,024 tokens. Both use 12 heads of 64 dimensions
  and `.cpuAndGPU`.
- **Synthetic StaticEmbeddings** pools eight sequences of 12 fixed token
  IDs, truncates each vector from 1,024 to 384 dimensions and normalizes it.
- **Word2Vec** uses a generated file of 10,000 words with 50 dimensions each.
  Separate cases load the file, look up eight words and find one word’s
  five nearest neighbors. The warmup search fills the vector norm cache.

## Release results on Apple M1

Read each pair as **main (`47d2f40`) → optimized**. Only the library
sources changed between builds. Both used the same benchmarks, local
checkpoints and dependencies, including `swift-transformers` 1.4.0,
`swift-safetensors` 0.1.1 and Benchmark 1.34.0. The machine was a 16 GB
Apple M1 MacBook Air running macOS 27.3 and Swift 6.4.2.

Each case ran four times per build, alternating which build went first.
Most cases ran one warmup and up to 100 timed iterations with Benchmark's
default one-second limit. On `main`, this yielded only two timed iterations
per run for ModernBERT and three for NomicBERT. Qwen3 ran up to 50 iterations
or 20 seconds. The first-embedding case produced one observation per run.

- **Latency** is the median of the four p50 wall-clock times. The change
  column uses the unrounded percentiles. Negative values mean less time
  per operation.
- **Peak resident memory** is the median of four peak readings from
  Benchmark's `.peakMemoryResident` metric, in decimal MB. The runner samples
  resident memory after warmup. It can miss brief peaks and some GPU memory.

| Benchmark | Latency (ms) | Change | Peak resident (MB) |
| --- | ---: | ---: | ---: |
| Load MiniLM | 30.70 → 30.76 | +0.2% | 236 → 235 |
| MiniLM, load and first embedding | 352.6 → 288.3 | -18.2% | 198 → 183 |
| MiniLM, short | 36.6 → 20.9 | -42.8% | 214 → 194 |
| MiniLM, 256 tokens | 39.6 → 33.3 | -15.9% | 218 → 195 |
| MiniLM, eight short | 39.6 → 27.3 | -31.0% | 217 → 247 |
| MiniLM, mixed | 103.8 → 101.5 | -2.2% | 221 → 205 |
| Qwen3 | 772.8 → 170.3 | -78.0% | 2,660 → 2,340 |
| ModernBERT | 850.7 → 106.2 | -87.5% | 804 → 764 |
| NomicBERT | 460.5 → 62.5 | -86.4% | 769 → 750 |
| XLM-RoBERTa | 91.8 → 44.9 | -51.1% | 1,306 → 1,293 |
| RoBERTa | 65.9 → 43.6 | -33.9% | 654 → 649 |
| CLIP | 52.9 → 42.8 | -18.9% | 374 → 357 |
| Model2Vec | 0.484 → 0.104 | -78.5% | 53 → 43 |
| Model2Vec, eight short | 1.86 → 0.707 | -62.0% | 67 → 44 |
| StaticEmbeddings | 6.23 → 0.107 | -98.3% | 188 → 160 |
| StaticEmbeddings, synthetic batch | 45.4 → 1.08 | -97.6% | 60 → 42 |
| Word2Vec, load | 127.9 → 32.0 | -74.9% | 55 → 38 |
| Word2Vec, eight words | 0.079 → 0.017 | -78.5% | 34 → 24 |
| Word2Vec, five neighbors | 1.09 → 0.942 | -13.7% | 38 → 32 |
| RoPE, 12 tokens | 11.6 → 1.11 | -90.4% | 58 → 45 |
| SDPA, 1,024 tokens | 9.36 → 6.83 | -27.1% | 47 → 41 |

Encoding eight short sentences with MiniLM took 31% less time and increased
peak resident memory by about 30 MB. This tradeoff held in all four rounds.
Qwen3 memory readings varied widely, from 893 to 2,671 MB on `main` and
609 to 2,591 MB on the optimized build. The medians alone provide too little
evidence to conclude that Qwen3 memory use fell.

SDPA skips the all-zero attention mask when no mask is supplied. It still
scales the dot product after multiplication because scaling queries first
can round small values to zero on the GPU.

### Effect of updating swift-transformers

Seven cases ran for another four paired rounds with the optimized library
on both sides. Only `swift-transformers` (1.3.3 → 1.4.0), `swift-jinja`
(2.1.0 → 3.4.0) and `yyjson` (0.12.0 → 0.13.0) changed.

| Benchmark | 1.3.3 (ms) | 1.4.0 (ms) | Change |
| --- | ---: | ---: | ---: |
| Load MiniLM | 43.7 | 29.8 | -31.8% |
| MiniLM, load and first embedding | 303.5 | 282.1 | -7.1% |
| MiniLM, short | 20.99 | 21.37 | +1.8% |
| MiniLM, 256 tokens | 32.70 | 33.22 | +1.6% |
| Qwen3 | 167.6 | 167.2 | -0.2% |
| Model2Vec | 0.1087 | 0.1042 | -4.2% |
| StaticEmbeddings | 0.1123 | 0.1076 | -4.2% |

### Output checks

Across the benchmark inputs, 16 of 19 output arrays matched `main` exactly.
Only Model2Vec and StaticEmbeddings differed. The largest absolute difference
across all 1,319,192 values was `2.38e-6`. All 19 arrays matched exactly
across the dependency update. Word2Vec returned the same five neighbors in
the same order with identical scores for each of eight queries.

All 19 [accuracy tests](../README.md#tests) passed with Python Transformers
4.57.6 and Sentence Transformers 5.2.0. Maximum absolute differences from
Python were `1.64e-7` across the 256-token MiniLM passage and mixed batch,
`4.54e-7` for Qwen3 and `9.54e-7` for StaticEmbeddings. Both Swift builds
produced identical values for the padded ModernBERT Base batch, differing
from Python by up to `0.000158`.

A separate 384-token MiniLM input exposed an existing truncation difference.
Swift keeps the first 256 token IDs. Sentence Transformers reserves the
last position for `[SEP]`. Using the same token IDs in Python reduced the
maximum difference across the single input and batch from `0.00504` to
`1.64e-7` on both builds.

### Float16 output checks

The benchmarks read Float32 outputs with `shapedArray(of: Float.self)`.
If you substitute Float16 weights in a transformer model, use
`shapedArray(of: Float16.self)` for that model's encode cases.
`Model2Vec` and `StaticEmbeddings` always return Float32.

On arm64, transformer layers run on the CPU when their input contains
at most 131,072 Float16 values (256 KiB). On the M1, the CPU was faster than
`.cpuAndGPU` for the tested MiniLM, RoBERTa, ModernBERT and Qwen3 inputs
up to that size. At 196,608 values, RoBERTa was faster with GPU access.
Larger inputs retain the selected compute policy.

We tested MiniLM, RoBERTa and XLM-RoBERTa with the original Float32 weights
and Float16 copies on `.cpuOnly` and `.cpuAndGPU`. The inputs covered two
lengths, single texts, one-item batches, uniform batches and padded batches,
with raw token output and all six pooling options. All 672 outputs were
finite and matched the weight type. On `main`, some Float16 models returned
Float32 for batches and normalized embeddings.

We also compared 19 Float16 outputs across the nine checkpoints with
Python using the same precision. The lowest cosine similarity was 0.999992
across sentence embeddings and non-padding token vectors. Including
ModernBERT's padding positions lowered the minimum to 0.998739. The largest
absolute differences for normalized MiniLM and Qwen3 embeddings were
`0.000366` and `0.000488`, respectively.

## Saving a comparison

Use the same machine, Swift toolchain, benchmark code and local checkpoints
for both builds. SwiftPM resolves the benchmark package separately. Keep
the same `Benchmarks/Package.resolved` across runs, since Git ignores that
file and a fresh checkout can select different versions.

To reproduce the library comparison above, use this branch’s package
manifests and benchmark directory for both builds. Start with `Sources/`
from `47d2f40` and save a baseline from `Benchmarks/`.

```bash
swift package --disable-sandbox benchmark baseline update main
```

Switch to the optimized library sources and compare with the saved baseline
in the same directory.

```bash
swift package --disable-sandbox benchmark baseline compare main
```
