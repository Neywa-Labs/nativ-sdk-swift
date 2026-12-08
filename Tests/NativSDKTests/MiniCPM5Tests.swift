import Foundation
import MLX
import MLXNN
import XCTest

@testable import NativSDK

final class MiniCPM5Tests: XCTestCase {
    private func config(_ overrides: [String: Any] = [:]) throws -> Data {
        var values: [String: Any] = [
            "model_type": "minicpm5_moe", "hidden_size": 64, "intermediate_size": 128,
            "moe_intermediate_size": 64, "vocab_size": 128, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
            "first_k_dense_replace": 1, "routed_scaling_factor": 3.66,
            "use_gated_attention": true, "rope_theta": 5_000_000, "eos_token_id": [1, 120],
        ]
        values.merge(overrides) { _, rhs in rhs }
        return try JSONSerialization.data(withJSONObject: values)
    }
    private func model(_ overrides: [String: Any] = [:]) throws -> MiniCPM5 {
        let created = try ModelRegistry.default.createModel(
            configuration: config(overrides), modelType: "minicpm5_moe")
        return try XCTUnwrap(created as? MiniCPM5)
    }
    private func directory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return url
    }
    func testPythonReferencePrefillAndCachedDecode() throws {
        let m = try model([
            "hidden_size": 8, "intermediate_size": 16, "moe_intermediate_size": 8,
            "vocab_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        ])
        let url = try XCTUnwrap(
            Bundle.module.url(
                forResource: "minicpm5-reference", withExtension: "safetensors",
                subdirectory: "Fixtures"))
        let arrays = try loadArrays(url: url)
        let weights = arrays.filter { !$0.key.hasPrefix("reference_") }
        try m.update(parameters: .unflattened(m.sanitize(weights: weights)), verify: .all)
        let cache = try m.newCache(configuration: nil)
        let prefill = m(arrays["reference_input"]!, cache: cache)
        XCTAssertLessThan(abs(prefill - arrays["reference_logits"]!).max().item(Float.self), 2e-5)
        let next = m(MLXArray([5, 6], [2, 1]), cache: cache)
        XCTAssertLessThan(abs(next - arrays["reference_next"]!).max().item(Float.self), 2e-5)
        XCTAssertEqual(cache.map(\.offset), [5, 5])
    }
    func testGroupedRoutingUsesUnbiasedScoresAndMasksNegativeGroups() throws {
        let m = try model(["n_group": 2, "topk_group": 1])
        let router = try XCTUnwrap((m.model.layers[1].mlp as? MiniCPM5Layers.MoE)?.gate)
        try router.update(
            parameters: .unflattened([
                "weight": MLXArray([-2.0 as Float, -1, 1, 2])[0..., .newAxis]
                    * MLXArray.ones([4, 64]),
                "e_score_correction_bias": MLXArray([-2.0 as Float, -2, -10, -10]),
            ]), verify: .all)
        let (indices, weights) = router(MLXArray.ones([1, 1, 64]) / 64)
        XCTAssertEqual(Set(indices.asArray(Int.self)), [0, 1])
        let expected = sigmoid(MLXArray([-2.0 as Float, -1]))
        let normalized = expected / expected.sum()
        for (i, w) in zip(indices.asArray(Int.self), weights.asArray(Float.self)) {
            XCTAssertEqual(w, normalized[i].item(Float.self), accuracy: 1e-6)
        }
    }
    func testRejectsUnsupportedConfiguration() throws {
        for values: [String: Any] in [
            ["num_experts_per_tok": 5], ["n_group": 3], ["topk_group": 0],
            ["num_key_value_heads": 3], ["head_dim": 3], ["first_k_dense_replace": 3],
            ["rope_scaling": ["type": "yarn", "factor": 2]], ["hidden_act": "relu"],
        ] { XCTAssertThrowsError(try model(values)) }
    }
    func testSeparateAndStackedExpertsResidentAndStreaming() throws {
        MLXRandom.seed(7)
        for bits: Int? in [nil, 3] {
            let resident = try model()
            if let bits {
                try quantizeByParent(model: resident, groupSize: 64, bits: bits)
            }
            let parameters = Dictionary(uniqueKeysWithValues: resident.parameters().flattened())
            for separate in [false, true] {
                let root = try directory()
                var saved = parameters
                if separate {
                    for (key, value) in parameters where key.contains(".switch_mlp.") {
                        saved.removeValue(forKey: key)
                        for expert in 0..<4 {
                            saved[resident.separateExpertWeightNames(for: key, expert: expert)[0]] =
                                value[expert]
                        }
                    }
                }
                try save(arrays: saved, url: root.appendingPathComponent("model.safetensors"))
                let metadata = bits.map { BaseConfiguration.Quantization(groupSize: 64, bits: $0) }
                for shared in [false, true] {
                    let streamed = try model()
                    try CheckpointLoader.load(
                        modelDirectory: root, model: streamed, quantization: metadata,
                        expertStreaming: .init(
                            cacheSizeBytes: 4 * 1024 * 1024, expertBatchSize: 2,
                            sharedExpertBuffers: shared))
                    let lc = try resident.newCache(configuration: nil)
                    let rc = try streamed.newCache(configuration: nil)
                    for ids in [
                        MLXArray([2, 3, 4], [1, 3]), MLXArray([5], [1, 1]), MLXArray([6], [1, 1]),
                    ] {
                        let lhs = resident(ids, cache: lc)
                        let rhs = streamed(ids, cache: rc)
                        XCTAssertLessThan(abs(lhs - rhs).max().item(Float.self), 2e-4)
                        try InferenceErrorCheck(streamed).check()
                    }
                }
                let reloaded = try model()
                try CheckpointLoader.load(
                    modelDirectory: root, model: reloaded, quantization: metadata)
                let ids = MLXArray([2, 3], [1, 2])
                XCTAssertLessThan(
                    abs(resident(ids, cache: nil) - reloaded(ids, cache: nil)).max().item(
                        Float.self), 2e-4)
            }
        }
    }
    func testNamedXMLToolCallsAndCDATA() throws {
        let parser = MiniCPM5ToolCallParser()
        let call = try XCTUnwrap(
            parser.parse(
                content:
                    "<function name=\"run\"><param name=\"code\"><![CDATA[a < b && c > d\nprint(1)]]></param></function>",
                tools: nil))
        XCTAssertEqual(call.function.name, "run")
        XCTAssertEqual(call.function.argumentsObject["code"] as? String, "a < b && c > d\nprint(1)")
        XCTAssertNotNil(parser.parse(content: "<function name=\"ping\"></function>", tools: nil))
        XCTAssertNil(
            parser.parse(
                content: "<function name=\"run\"><param name=\"x\">1</function>", tools: nil))
        XCTAssertNil(
            parser.parse(
                content:
                    "<function name=\"run\"><param name=\"x\">1</param><param name=\"x\">2</param></function>",
                tools: nil))
    }
    func testMobileRecipeIsExplicitAndPreservesRouters() throws {
        let source = try directory()
        let output = source.appendingPathComponent("mobile")
        let m = try model()
        let weights = Dictionary(uniqueKeysWithValues: m.parameters().flattened())
        try save(
            arrays: weights, metadata: ["format": "mlx"],
            url: source.appendingPathComponent("model.safetensors"))
        try config().write(to: source.appendingPathComponent("config.json"))
        _ = try ModelConversion.convert(source: source, destination: output, recipe: .mixed)
        let data = try Data(contentsOf: output.appendingPathComponent("config.json"))
        let decoded = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let quantization = try XCTUnwrap(decoded.perLayerQuantization)
        XCTAssertEqual(
            quantization.quantization(layer: "model.layers.1.mlp.switch_mlp.gate_proj")?.bits, 3)
        XCTAssertEqual(quantization.quantization(layer: "model.layers.0.self_attn.q_proj")?.bits, 4)
        let loaded = try model()
        try CheckpointLoader.load(
            modelDirectory: output, model: loaded, perLayerQuantization: quantization)
        let router = try XCTUnwrap((loaded.model.layers[1].mlp as? MiniCPM5Layers.MoE)?.gate)
        XCTAssertEqual(
            abs(router.weight - weights["model.layers.1.mlp.gate.weight"]!).max().item(Float.self),
            0)
        let defaults = source.appendingPathComponent("default")
        _ = try ModelConversion.convert(
            source: source, destination: defaults, quantization: .init(groupSize: 64, bits: 8))
        let defaultConfig = try JSONDecoder().decode(
            BaseConfiguration.self,
            from: Data(contentsOf: defaults.appendingPathComponent("config.json")))
        XCTAssertEqual(
            defaultConfig.perLayerQuantization?.quantization(
                layer: "model.layers.1.mlp.switch_mlp.gate_proj")?.bits, 8)
    }

    func testToolFrameEndIgnoresCDATAClosingTags() throws {
        let parser = MiniCPM5ToolCallParser()
        let text =
            "<function name=\"run\"><param name=\"code\"><![CDATA[</function>]]></param></function>tail"
        let end = try XCTUnwrap(parser.frameEnd(in: text))
        let call = try XCTUnwrap(parser.parse(content: String(text[..<end]), tools: nil))
        XCTAssertEqual(call.function.argumentsObject["code"] as? String, "</function>")
        XCTAssertEqual(String(text[end...]), "tail")
    }

    func testNativeToolStreamingAtEveryChunkBoundary() throws {
        let payload =
            "<function name=\"run\"><param name=\"code\"><![CDATA[</function> & x < 3]]></param></function>"
        let properties: [String: any Sendable] = ["code": ["type": "string"]]
        let parameters: [String: any Sendable] = [
            "type": "object", "properties": properties, "required": ["code"],
        ]
        let function: [String: any Sendable] = ["name": "run", "parameters": parameters]
        let tools: [[String: any Sendable]] = [["type": "function", "function": function]]
        for offset in 0...payload.count {
            let processor = ToolCallProcessor(format: .minicpm5, tools: tools)
            let split = payload.index(payload.startIndex, offsetBy: offset)
            var outputs = processor.processChunkOutputs(String(payload[..<split]))
            outputs += processor.processChunkOutputs(String(payload[split...]))
            outputs += processor.processEOSOutputs()
            let calls = outputs.compactMap { output -> ToolCall? in
                if case .toolCall(let call) = output { return call }
                return nil
            }
            XCTAssertEqual(calls.count, 1, "split \(offset)")
            XCTAssertEqual(calls.first?.function.arguments["code"], .string("</function> & x < 3"))
        }
    }

    /// Real-checkpoint integration check; opt-in and never downloads during the unit suite.
    func testLocalCheckpointAgainstPython() throws {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["NATIV_MINICPM5_MODEL"],
            let reference = env["NATIV_MINICPM5_REFERENCE"]
        else {
            throw XCTSkip(
                "Set NATIV_MINICPM5_MODEL and NATIV_MINICPM5_REFERENCE for pretrained parity")
        }
        let root = URL(fileURLWithPath: path)
        let data = try Data(contentsOf: root.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(BaseConfiguration.self, from: data)
        let m = try ModelRegistry.default.createModel(
            configuration: data, modelType: config.modelType)
        let streamed = env["NATIV_MINICPM5_STREAM"] == "1"
        Memory.cacheLimit = 64 * 1024 * 1024
        try CheckpointLoader.load(
            modelDirectory: root, model: m,
            perLayerQuantization: config.perLayerQuantization,
            expertStreaming: streamed
                ? .init(
                    cacheSizeBytes: 1024 * 1024 * 1024, expertBatchSize: 16,
                    sharedExpertBuffers: true) : nil)
        m.train(false)
        let expected = try loadArrays(url: URL(fileURLWithPath: reference))
        let cache = try m.newCache(configuration: nil)
        var input = expected["input_ids"]!
        var maxTV: Float = 0
        var sumTV: Float = 0
        var matches = 0
        let logits = expected["logits"]!
        let tokens = expected["tokens"]!
        for step in 0..<tokens.size {
            let actual = m(.init(tokens: input), cache: cache, state: nil).logits[0, -1].asType(
                .float32)
            let baseline = logits[step]
            let tv = (abs(softmax(actual) - softmax(baseline)).sum() * 0.5).item(Float.self)
            maxTV = max(maxTV, tv)
            sumTV += tv
            if argMax(actual).item(Int.self) == tokens[step].item(Int.self) { matches += 1 }
            try InferenceErrorCheck(m).check()
            input = tokens[step].reshaped(1, 1)
        }
        print(
            "MiniCPM5 Python parity streamed=\(streamed) top1=\(matches)/\(tokens.size) maxTV=\(maxTV) meanTV=\(sumTV / Float(tokens.size))"
        )
        // BF16 attention rounding can change near-tied expert selections. Bound both
        // distribution drift and greedy agreement; the FP32 fixture above checks
        // the architecture at a tighter numerical tolerance.
        XCTAssertLessThan(maxTV, 0.10)
        XCTAssertLessThan(sumTV / Float(tokens.size), 0.01)
        XCTAssertGreaterThanOrEqual(matches * 10, tokens.size * 9)
    }

}
