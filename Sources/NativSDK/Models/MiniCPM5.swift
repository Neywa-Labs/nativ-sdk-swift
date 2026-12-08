// MiniCPM5 MoE: https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B (Apache-2.0).
// Reference: mlx-vlm/mlx_vlm/models/minicpm5_moe.
import Foundation
import MLX
import MLXNN

public struct MiniCPM5Configuration: Decodable, Sendable {
    var hiddenSize: Int
    var intermediateSize: Int
    var moeIntermediateSize: Int
    var vocabularySize: Int
    var hiddenLayers: Int
    var attentionHeads: Int
    var kvHeads: Int
    var headDim: Int
    var experts: Int
    var sharedExperts: Int
    var expertsPerToken: Int
    var denseLayers: Int
    var routedScale: Float
    var rmsNormEps: Float
    var ropeTheta: Float
    var groups: Int
    var selectedGroups: Int
    var normalizeScores: Bool
    var attentionBias: Bool
    var mlpBias: Bool
    var gatedAttention: Bool
    var tiedEmbeddings: Bool
    private var activation: String
    private var ropeType: String

    enum CodingKeys: String, CodingKey {
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case moeIntermediateSize = "moe_intermediate_size"
        case vocabularySize = "vocab_size"
        case hiddenLayers = "num_hidden_layers"
        case attentionHeads = "num_attention_heads"
        case kvHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case experts = "n_routed_experts"
        case sharedExperts = "n_shared_experts"
        case expertsPerToken = "num_experts_per_tok"
        case denseLayers = "first_k_dense_replace"
        case routedScale = "routed_scaling_factor"
        case rmsNormEps = "rms_norm_eps"
        case ropeTheta = "rope_theta"
        case ropeParameters = "rope_parameters"
        case ropeScaling = "rope_scaling"
        case groups = "n_group"
        case selectedGroups = "topk_group"
        case normalizeScores = "norm_topk_prob"
        case attentionBias = "attention_bias"
        case mlpBias = "mlp_bias"
        case gatedAttention = "use_gated_attention"
        case tiedEmbeddings = "tie_word_embeddings"
        case activation = "hidden_act"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        hiddenSize = try c.decode(Int.self, forKey: .hiddenSize)
        intermediateSize = try c.decode(Int.self, forKey: .intermediateSize)
        moeIntermediateSize = try c.decode(Int.self, forKey: .moeIntermediateSize)
        vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        hiddenLayers = try c.decode(Int.self, forKey: .hiddenLayers)
        attentionHeads = try c.decode(Int.self, forKey: .attentionHeads)
        kvHeads = try c.decode(Int.self, forKey: .kvHeads)
        headDim = try c.decode(Int.self, forKey: .headDim)
        experts = try c.decode(Int.self, forKey: .experts)
        sharedExperts = try c.decode(Int.self, forKey: .sharedExperts)
        expertsPerToken = try c.decode(Int.self, forKey: .expertsPerToken)
        denseLayers = try c.decode(Int.self, forKey: .denseLayers)
        routedScale = try c.decodeIfPresent(Float.self, forKey: .routedScale) ?? 1
        rmsNormEps = try c.decodeIfPresent(Float.self, forKey: .rmsNormEps) ?? 1e-6
        ropeTheta = try c.decodeIfPresent(Float.self, forKey: .ropeTheta) ?? 10000
        let rope =
            try c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeParameters)
            ?? c.decodeIfPresent([String: StringOrNumber].self, forKey: .ropeScaling)
        ropeTheta = rope?["rope_theta"]?.asFloat() ?? ropeTheta
        if case .string(let type) = rope?["rope_type"] ?? rope?["type"] {
            ropeType = type
        } else {
            ropeType = "default"
        }
        groups = try c.decodeIfPresent(Int.self, forKey: .groups) ?? 1
        selectedGroups = try c.decodeIfPresent(Int.self, forKey: .selectedGroups) ?? 1
        normalizeScores = try c.decodeIfPresent(Bool.self, forKey: .normalizeScores) ?? true
        attentionBias = try c.decodeIfPresent(Bool.self, forKey: .attentionBias) ?? false
        mlpBias = try c.decodeIfPresent(Bool.self, forKey: .mlpBias) ?? false
        gatedAttention = try c.decodeIfPresent(Bool.self, forKey: .gatedAttention) ?? false
        tiedEmbeddings = try c.decodeIfPresent(Bool.self, forKey: .tiedEmbeddings) ?? false
        activation = try c.decodeIfPresent(String.self, forKey: .activation) ?? "silu"
    }
}

extension MiniCPM5Configuration: ModelConfigurationValidating {
    public func validateModelConfiguration() throws {
        guard hiddenSize > 0, intermediateSize > 0, moeIntermediateSize > 0,
            vocabularySize > 0, hiddenLayers > 0, attentionHeads > 0, kvHeads > 0,
            attentionHeads.isMultiple(of: kvHeads), headDim > 0, headDim.isMultiple(of: 2),
            experts > 0, sharedExperts >= 0, (1...experts).contains(expertsPerToken),
            (0...hiddenLayers).contains(denseLayers), groups > 0,
            experts.isMultiple(of: groups), (1...groups).contains(selectedGroups),
            selectedGroups == groups
                || (experts / groups >= 2
                    && expertsPerToken <= selectedGroups * (experts / groups)),
            routedScale.isFinite, routedScale > 0, rmsNormEps.isFinite, rmsNormEps > 0,
            ropeTheta.isFinite, ropeTheta > 0, ropeType == "default", activation == "silu"
        else {
            throw ModelExecutionError.invalidOptions(
                "Invalid or unsupported MiniCPM5 MoE configuration")
        }
    }
}

enum MiniCPM5Layers {
    final class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "gate_proj") var gate: Linear
        @ModuleInfo(key: "up_proj") var up: Linear
        @ModuleInfo(key: "down_proj") var down: Linear
        init(_ config: MiniCPM5Configuration, intermediateSize: Int) {
            _gate.wrappedValue = Linear(config.hiddenSize, intermediateSize, bias: config.mlpBias)
            _up.wrappedValue = Linear(config.hiddenSize, intermediateSize, bias: config.mlpBias)
            _down.wrappedValue = Linear(intermediateSize, config.hiddenSize, bias: config.mlpBias)
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            down(compiledSiluProduct(gate(x).asType(x.dtype), up(x).asType(x.dtype))).asType(
                x.dtype)
        }
    }

    final class Router: Module {
        @ParameterInfo var weight: MLXArray
        @ParameterInfo(key: "e_score_correction_bias") var correctionBias: MLXArray
        let config: MiniCPM5Configuration
        init(_ config: MiniCPM5Configuration) {
            self.config = config
            _weight.wrappedValue = MLXArray.zeros([config.experts, config.hiddenSize])
            _correctionBias.wrappedValue = MLXArray.zeros([config.experts])
        }
        func callAsFunction(_ x: MLXArray) -> (MLXArray, MLXArray) {
            // Routing matmul, selection and mixing weights use FP32, as in the reference.
            let scores = sigmoid(matmul(x.asType(.float32), weight.asType(.float32).T))
            var ranking = scores + correctionBias
            if config.selectedGroups < config.groups {
                var grouped = ranking.reshaped(x.dim(0), x.dim(1), config.groups, -1)
                let groupScores = top(grouped, k: 2, axis: -1).sum(axis: -1)
                let removed = config.groups - config.selectedGroups
                let indices = argPartition(groupScores, kth: removed - 1, axis: -1)[
                    .ellipsis, ..<removed]
                grouped = putAlong(
                    grouped, indices[.ellipsis, .newAxis], values: MLXArray(-Float.infinity),
                    axis: -2)
                ranking = grouped.reshaped(x.dim(0), x.dim(1), config.experts)
            }
            let indices = stopGradient(
                argPartition(-ranking, kth: config.expertsPerToken - 1, axis: -1)[
                    .ellipsis, ..<config.expertsPerToken])
            var weights = takeAlong(scores, indices, axis: -1)
            if config.normalizeScores {
                weights = weights / (weights.sum(axis: -1, keepDims: true) + Float(1e-20))
            }
            return (indices, weights)
        }
    }

    final class MoE: Module, UnaryLayer {
        let gate: Router
        @ModuleInfo(key: "switch_mlp") var experts: SwitchGLU
        @ModuleInfo(key: "shared_experts") var shared: MLP?
        let scale: Float
        init(_ config: MiniCPM5Configuration) {
            gate = Router(config)
            scale = config.routedScale
            _experts.wrappedValue = SwitchGLU(
                inputDims: config.hiddenSize, hiddenDims: config.moeIntermediateSize,
                numExperts: config.experts, bias: config.mlpBias)
            if config.sharedExperts > 0 {
                _shared.wrappedValue = MLP(
                    config, intermediateSize: config.moeIntermediateSize * config.sharedExperts)
            }
        }
        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let (indices, weights) = gate(x)
            let routed = (weightedExpertSum(experts(x, indices), weights) * scale).asType(x.dtype)
            return shared.map { routed + $0(x) } ?? routed
        }
    }

    final class Attention: Module {
        @ModuleInfo(key: "q_proj") var query: Linear
        @ModuleInfo(key: "k_proj") var key: Linear
        @ModuleInfo(key: "v_proj") var value: Linear
        @ModuleInfo(key: "o_proj") var output: Linear
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let gated: Bool
        let rope: RoPELayer
        init(_ config: MiniCPM5Configuration) {
            heads = config.attentionHeads
            kvHeads = config.kvHeads
            headDim = config.headDim
            gated = config.gatedAttention
            _query.wrappedValue = Linear(
                config.hiddenSize, heads * headDim * (gated ? 2 : 1), bias: config.attentionBias)
            _key.wrappedValue = Linear(
                config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
            _value.wrappedValue = Linear(
                config.hiddenSize, kvHeads * headDim, bias: config.attentionBias)
            _output.wrappedValue = Linear(
                heads * headDim, config.hiddenSize, bias: config.attentionBias)
            rope = RoPE(dimensions: headDim, traditional: false, base: config.ropeTheta)
        }
        func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
            let qAndGate = query(x).asType(x.dtype).reshaped(x.dim(0), x.dim(1), heads, -1)
            // Query and gate rows are interleaved per head in the official checkpoint.
            var q = (gated ? qAndGate[.ellipsis, ..<headDim] : qAndGate).transposed(0, 2, 1, 3)
            var k = key(x).asType(x.dtype).reshaped(x.dim(0), x.dim(1), kvHeads, headDim)
                .transposed(
                    0, 2, 1, 3)
            let v = value(x).asType(x.dtype).reshaped(x.dim(0), x.dim(1), kvHeads, headDim)
                .transposed(
                    0, 2, 1, 3)
            q = applyRotaryPosition(rope, to: q, offset: cache?.ropeOffset)
            k = applyRotaryPosition(rope, to: k, offset: cache?.ropeOffset)
            var result = attentionWithCacheUpdate(
                queries: q, keys: k, values: v, cache: cache, scale: pow(Float(headDim), -0.5),
                mask: createAttentionMask(h: x, cache: cache)
            ).transposed(0, 2, 1, 3)
            if gated { result = result * sigmoid(qAndGate[.ellipsis, headDim...]) }
            return output(result.reshaped(x.dim(0), x.dim(1), -1)).asType(x.dtype)
        }
    }

    final class Layer: Module {
        @ModuleInfo(key: "self_attn") var attention: Attention
        @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
        @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
        @ModuleInfo var mlp: Module
        init(_ config: MiniCPM5Configuration, index: Int) {
            _attention.wrappedValue = Attention(config)
            _inputNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            _postNorm.wrappedValue = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
            _mlp.wrappedValue =
                index < config.denseLayers
                ? MLP(config, intermediateSize: config.intermediateSize) as Module : MoE(config)
        }
        func callAsFunction(_ x: MLXArray, cache: KVCache?) -> MLXArray {
            let h = x + attention(inputNorm(x), cache: cache)
            return h + (mlp as! UnaryLayer)(postNorm(h))
        }
    }

    final class Model: Module {
        @ModuleInfo(key: "embed_tokens") var embedding: Embedding
        let layers: [Layer]
        let norm: RMSNorm
        init(_ config: MiniCPM5Configuration) {
            _embedding.wrappedValue = Embedding(
                embeddingCount: config.vocabularySize, dimensions: config.hiddenSize)
            layers = (0..<config.hiddenLayers).map { Layer(config, index: $0) }
            norm = RMSNorm(dimensions: config.hiddenSize, eps: config.rmsNormEps)
        }
        func callAsFunction(_ tokens: MLXArray, cache: [KVCache]?) -> MLXArray {
            var h = embedding(tokens)
            for (index, layer) in layers.enumerated() { h = layer(h, cache: cache?[index]) }
            return norm(h)
        }
    }
}

public final class MiniCPM5: Module, LLMModel, UnwrappedLanguageModelWeights,
    SeparateExpertWeightsProviding
{
    let config: MiniCPM5Configuration
    let model: MiniCPM5Layers.Model
    @ModuleInfo(key: "lm_head") var lmHead: Linear?
    public var vocabularySize: Int { config.vocabularySize }
    public var loraLayers: [Module] { model.layers }
    public init(_ config: MiniCPM5Configuration) {
        self.config = config
        model = MiniCPM5Layers.Model(config)
        if !config.tiedEmbeddings {
            _lmHead.wrappedValue = Linear(config.hiddenSize, config.vocabularySize, bias: false)
        }
    }
    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        let h = model(inputs, cache: cache)
        return (lmHead.map { $0(h) } ?? model.embedding.asLinear(h)).asType(.float32)
    }
    public func newCache(configuration: KVCacheConfiguration?) throws -> [KVCache] {
        try model.layers.map { _ in
            try makeHybridAttentionKVCache(
                configuration: configuration, slidingWindow: nil, usesSlidingWindow: false)
        }
    }
    func separateExpertWeightNames(for path: String, expert: Int) -> [String] {
        [path.replacingOccurrences(of: ".switch_mlp.", with: ".experts.\(expert).")]
    }
    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = filterLMHeadWeights(
            from: Self.unwrapLanguageModelWeights(weights),
            tiedWordEmbeddings: config.tiedEmbeddings)
        for index in config.denseLayers..<config.hiddenLayers {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                for suffix in ["weight", "scales", "biases", "bias"] {
                    let target = "model.layers.\(index).mlp.switch_mlp.\(projection).\(suffix)"
                    let names = (0..<config.experts).map {
                        separateExpertWeightNames(for: target, expert: $0)[0]
                    }
                    let arrays = names.compactMap { result[$0] }
                    guard result[target] == nil, arrays.count == config.experts else { continue }
                    result[target] = stacked(arrays)
                    for name in names { result.removeValue(forKey: name) }
                }
            }
        }
        return result
    }
    public var toolCallFormat: ToolCallFormat? { .minicpm5 }
    public var reasoningConfig: ReasoningConfig? {
        .init(
            startDelimiter: "<think>", endDelimiter: "</think>", promptStrategy: .none,
            isSpecialToken: true, implicitEndDelimiters: ["<function"])
    }
    public func messageGenerator(tokenizer: any Tokenizer) -> any MessageGenerator {
        ObjectToolArgumentsMessageGenerator()
    }
}

extension MiniCPM5: MixedQuantizationPolicyProviding {
    public func mixedQuantizationPredicate(path: String, module: Module) -> QuantizationDecision {
        .parameters(.init(groupSize: 64, bits: path.contains(".mlp.switch_mlp.") ? 3 : 4))
    }
}
