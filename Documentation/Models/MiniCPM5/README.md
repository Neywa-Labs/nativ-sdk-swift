# MiniCPM5 MoE

[OpenBMB MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
is a text model for chat, reasoning, coding and tool use. The SDK supports its
`minicpm5_moe` architecture, including gated full attention, sigmoid routing with
selection-only correction bias, shared experts and the initial dense layer.

## Loading and generation

```swift
import Foundation
import NativSDK

let model = try await NativModel.loadModel(
    from: .directory(URL(fileURLWithPath: "/path/to/MiniCPM5-15B-A2.5B-mobile")),
    expertStreaming: .init(
        cacheSizeBytes: 1024 * 1024 * 1024,
        expertBatchSize: 16,
        sharedExpertBuffers: true))
let input = try await model.prepare(input: UserInput(
    chat: [.user("Write a Python function to merge overlapping intervals.")]))
let options = ModelGenerationOptions(
    prefill: .init(stepSize: 256),
    output: .init(maxTokens: 2048))
for try await event in model.generate(prepared: input, options: options) {
    switch event {
    case .chunk(let text): print(text, terminator: "")
    case .reasoning(let text): print(text, terminator: "")
    default: break
    }
}
```

Omit `expertStreaming` for resident inference. Both official separate-expert BF16
weights and native MLX stacked experts are supported. Python's `language_model.`
namespace is accepted for resident loading; use unwrapped native keys for streaming.
The cache budget excludes resident weights, KV cache and other process memory.

The original chat template enables thinking by default. To request direct answers,
pass `additionalContext: ["enable_thinking": false]` to `UserInput`; no checkpoint
or global setting needs changing. Native function/param XML calls, including
CDATA argument values, are parsed into tool events. Use `ToolSpec` to declare tools.

## Conversion

The default conversion policy uses the requested bit width for quantizable layers.
Routers remain floating point and compute in FP32, matching the reference.

For an already stacked native MLX BF16 checkpoint:

```bash
swift run -c release nativ convert ./source-mlx-bf16 ./MiniCPM5-15B-A2.5B-mobile --quant-predicate mixed
```

This explicit mobile recipe uses 3-bit affine routed experts and 4-bit affine
attention, shared/dense MLPs, embeddings and output head, all with group size 64.
Other tensors retain their source precision. The upstream tokenizer, thinking
behavior and generation configuration are preserved. Quantization can change
answers; a small validation set does not establish full benchmark accuracy.

The generic Expert Streaming cache and grouped projection execution are reused.
Prefetch follows recent routing history.

## Source and validation

The implementation follows `mlx-vlm/models/minicpm5_moe` and the official
Apache-2.0 checkpoint. Unit tests cover Python numerical references, cached decode,
selection bias, separate/stacked expert loading, quantized streaming, mixed-policy
metadata and the native tool-call format. The full 524,288-token context is not
covered by these tests.
