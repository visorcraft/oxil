// Pure-ANE Core ML inference engine for Cohere Transcribe 2.0 Nano (Apache-2.0).
// Runs exclusively on Apple Neural Engine (`MLComputeUnits.cpuAndNeuralEngine`) for 0% GPU usage.
//
// Attribution:
// - Model weights & architecture: CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0)
// - Pure-ANE Core ML conversion & reference runtime: symphonics / typealias (Apache-2.0)

import CoreML
import Foundation

nonisolated struct VoiceTranscriptionOutput: Sendable {
    let text: String
    let bucket: String
    let audioSeconds: Double
    let totalMs: Double
    let encoderMs: Double
    let decoderMs: Double
    let tokenCount: Int
    let windowCount: Int

    var rtfx: Double {
        guard totalMs > 0 else { return 0 }
        return audioSeconds / (totalMs / 1000.0)
    }
}

@available(macOS 15.0, *)
nonisolated final class VoiceAneEngine: @unchecked Sendable {
    private struct DecoderMeta {
        let layers: Int
        let heads: Int
        let kvHeads: Int
        let headDim: Int
        let hidden: Int
        let vocab: Int
        let maxLen: Int
        let encoderFrames: Int
        let melFrames: Int
        let eosTokenId: Int
        let decoderStartTokenId: Int
        let maskValue: Float
    }

    private struct Bucket {
        let name: String
        let melFrames: Int
        let encFrames: Int
        let decoderMode: String
        let maxEnc: Int
    }

    enum EngineError: Error, CustomStringConvertible {
        case missingModel(String)
        case invalidAsset(String)
        case missingOutput(String)
        case unknownLanguage(String)
        case invalidPrompt

        var description: String {
            switch self {
            case .missingModel(let p): return "Missing ANE voice model asset: \(p)"
            case .invalidAsset(let m): return "Invalid ANE voice model asset: \(m)"
            case .missingOutput(let k): return "Missing Core ML output tensor: \(k)"
            case .unknownLanguage(let l): return "Unsupported voice language: \(l)"
            case .invalidPrompt: return "Failed to construct 6-token ASR decoder prompt"
            }
        }
    }

    private let meta: DecoderMeta
    private let tokenizer: VoiceDecoderTokenizer
    private let melExtractor: VoiceMelExtractor
    private let buckets: [Bucket]
    private let encoders: [String: MLModel]
    private let prefillModels: [String: MLModel]
    private let decodeModels: [String: MLModel]
    private let decoderStates: [String: MLState]

    private let embedFP16: [Float16]
    private let ropeCos: [MLMultiArray]
    private let ropeSin: [MLMultiArray]
    private let prefillSelfMask: MLMultiArray
    private let stepSelfMasks: [MLMultiArray]
    private let writeMasks: [MLMultiArray]
    private let keepMasks: [MLMultiArray]

    private let sampleRate = 16000
    private let hopSeconds = 160.0 / 16000.0
    private let maxWindowSeconds: Double
    private let lock = NSLock()

    static func isPackComplete(at dir: URL) -> Bool {
        let fm = FileManager.default
        let requiredFiles = [
            "decoder_meta.json",
            "assets/decoder_tokenizer.json",
            "assets/mel_filters.f32.bin",
        ]
        guard requiredFiles.allSatisfy({ fm.fileExists(atPath: dir.appendingPathComponent($0).path) }) else {
            return false
        }
        let hasEmbed = ["embed_tokens_int8.bin", "embed_tokens.f16.bin"].contains {
            fm.fileExists(atPath: dir.appendingPathComponent($0).path)
        }
        guard hasEmbed else { return false }
        return ["encoder", "decoder"].allSatisfy { name in
            ["mlmodelc", "mlpackage"].contains { ext in
                fm.fileExists(atPath: dir.appendingPathComponent("\(name).\(ext)").path)
            }
        }
    }

    init(modelDirectory dir: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let fm = FileManager.default
        let metaURL = dir.appendingPathComponent("decoder_meta.json")
        guard fm.fileExists(atPath: metaURL.path) else {
            throw EngineError.missingModel(metaURL.path)
        }
        let metaObj = try JSONSerialization.jsonObject(with: Data(contentsOf: metaURL)) as? [String: Any] ?? [:]
        func readInt(_ key: String) throws -> Int {
            if let v = metaObj[key] as? Int { return v }
            if let v = metaObj[key] as? Double { return Int(v) }
            throw EngineError.invalidAsset("decoder_meta.json missing integer '\(key)'")
        }
        let m = DecoderMeta(
            layers: try readInt("layers"),
            heads: try readInt("heads"),
            kvHeads: try readInt("kv_heads"),
            headDim: try readInt("head_dim"),
            hidden: try readInt("hidden"),
            vocab: try readInt("vocab"),
            maxLen: try readInt("max_len"),
            encoderFrames: try readInt("encoder_frames"),
            melFrames: try readInt("mel_frames"),
            eosTokenId: try readInt("eos_token_id"),
            decoderStartTokenId: try readInt("decoder_start_token_id"),
            maskValue: Float((metaObj["mask_value"] as? Double) ?? -10000.0)
        )
        self.meta = m
        self.maxWindowSeconds = Double(m.melFrames) * hopSeconds

        let assetsDir = dir.appendingPathComponent("assets")
        self.tokenizer = try VoiceDecoderTokenizer(tokenizerJSON: assetsDir.appendingPathComponent("decoder_tokenizer.json"))

        let melURL = assetsDir.appendingPathComponent("mel_filters.f32.bin")
        guard fm.fileExists(atPath: melURL.path) else {
            throw EngineError.missingModel(melURL.path)
        }
        let melData = try Data(contentsOf: melURL)
        let melFilters = melData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        self.melExtractor = try VoiceMelExtractor(melFilters: melFilters, nMel: 128, nBins: 257)

        self.buckets = [
            Bucket(name: "enc_2s",  melFrames: 200,  encFrames: 25,  decoderMode: "short", maxEnc: 80),
            Bucket(name: "enc_6s",  melFrames: 600,  encFrames: 75,  decoderMode: "short", maxEnc: 80),
            Bucket(name: "enc_16s", melFrames: 1600, encFrames: 200, decoderMode: "full",  maxEnc: 440),
            Bucket(name: "enc_35s", melFrames: 3504, encFrames: 438, decoderMode: "full",  maxEnc: 440),
        ]

        // Load multifunction encoder buckets strictly on CPU+ANE (0% GPU)
        let encURL = try Self.resolveCompiledURL("encoder", in: dir)
        var loadedEnc: [String: MLModel] = [:]
        for b in buckets {
            loadedEnc[b.name] = try Self.loadFunction(encURL, functionName: b.name, units: computeUnits)
        }
        self.encoders = loadedEnc

        // Load multifunction stateful decoder modes strictly on CPU+ANE
        let decURL = try Self.resolveCompiledURL("decoder", in: dir)
        var loadedPre: [String: MLModel] = [:]
        var loadedDec: [String: MLModel] = [:]
        var loadedStates: [String: MLState] = [:]
        for decMode in ["short", "full"] {
            loadedPre[decMode] = try Self.loadFunction(decURL, functionName: "prefill_\(decMode)", units: computeUnits)
            let dMod = try Self.loadFunction(decURL, functionName: "decode_\(decMode)", units: computeUnits)
            loadedDec[decMode] = dMod
            loadedStates[decMode] = dMod.makeState()
        }
        self.prefillModels = loadedPre
        self.decodeModels = loadedDec
        self.decoderStates = loadedStates

        // Dequantize INT8 row-wise embeddings once into FP16 lookup table (~33.5 MB)
        let i8URL = dir.appendingPathComponent("embed_tokens_int8.bin")
        let f16URL = dir.appendingPathComponent("embed_tokens.f16.bin")
        let qCount = m.vocab * m.hidden
        if fm.fileExists(atPath: i8URL.path) {
            let data = try Data(contentsOf: i8URL)
            let expected = qCount + m.vocab * 2
            guard data.count == expected else {
                throw EngineError.invalidAsset("embed_tokens_int8.bin size mismatch (\(data.count) != \(expected))")
            }
            var table = [Float16](repeating: 0, count: qCount)
            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                let qPtr = base.assumingMemoryBound(to: Int8.self)
                let sPtr = base.advanced(by: qCount).assumingMemoryBound(to: Float16.self)
                for row in 0..<m.vocab {
                    let scale = Float(sPtr[row])
                    let rowOff = row * m.hidden
                    for c in 0..<m.hidden {
                        table[rowOff + c] = Float16(Float(qPtr[rowOff + c]) * scale)
                    }
                }
            }
            self.embedFP16 = table
        } else if fm.fileExists(atPath: f16URL.path) {
            let data = try Data(contentsOf: f16URL)
            self.embedFP16 = data.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) }
        } else {
            throw EngineError.missingModel(i8URL.path)
        }

        // Precompute RoPE cos/sin [1, 1, headDim, 1] fp16 for pos 0..<maxLen
        let decLen = m.maxLen
        var invFreq = [Float](repeating: 0, count: m.headDim / 2)
        for i in 0..<(m.headDim / 2) {
            invFreq[i] = 1.0 / powf(10000.0, Float(2 * i) / Float(m.headDim))
        }
        var cosArr: [MLMultiArray] = []
        var sinArr: [MLMultiArray] = []
        cosArr.reserveCapacity(decLen)
        sinArr.reserveCapacity(decLen)
        for pos in 0..<decLen {
            let c = try MLMultiArray(shape: [1, 1, NSNumber(value: m.headDim), 1], dataType: .float16)
            let s = try MLMultiArray(shape: [1, 1, NSNumber(value: m.headDim), 1], dataType: .float16)
            c.withUnsafeMutableBytes { cp, _ in
                s.withUnsafeMutableBytes { sp, _ in
                    let cb = cp.bindMemory(to: Float16.self)
                    let sb = sp.bindMemory(to: Float16.self)
                    let half = m.headDim / 2
                    for i in 0..<half {
                        let f = Float(pos) * invFreq[i]
                        let cv = Float16(cosf(f))
                        let sv = Float16(sinf(f))
                        cb[i] = cv
                        cb[i + half] = cv
                        sb[i] = sv
                        sb[i + half] = sv
                    }
                }
            }
            cosArr.append(c)
            sinArr.append(s)
        }
        self.ropeCos = cosArr
        self.ropeSin = sinArr

        // Pre-allocate static causal prefill mask [1, 1, 6, decLen] fp16
        let maskVal = Float16(m.maskValue)
        let pMask = try MLMultiArray(shape: [1, 1, 6, NSNumber(value: decLen)], dataType: .float16)
        pMask.withUnsafeMutableBytes { raw, _ in
            let p = raw.bindMemory(to: Float16.self)
            p.initialize(repeating: maskVal)
            for r in 0..<6 {
                let rowOff = r * decLen
                for c in 0...r { p[rowOff + c] = 0 }
            }
        }
        self.prefillSelfMask = pMask

        // Pre-allocate step self_mask & write/keep state masks
        var sMasks: [MLMultiArray] = []
        var wMasks: [MLMultiArray] = []
        var kMasks: [MLMultiArray] = []
        sMasks.reserveCapacity(decLen)
        wMasks.reserveCapacity(decLen)
        kMasks.reserveCapacity(decLen)
        for pos in 0..<decLen {
            let sm = try MLMultiArray(shape: [1, 1, 1, NSNumber(value: decLen)], dataType: .float16)
            sm.withUnsafeMutableBytes { raw, _ in
                let p = raw.bindMemory(to: Float16.self)
                p.initialize(repeating: maskVal)
                for c in 0...pos { p[c] = 0 }
            }
            let wm = try MLMultiArray(shape: [1, 1, NSNumber(value: decLen), 1], dataType: .float16)
            wm.withUnsafeMutableBytes { raw, _ in
                let p = raw.bindMemory(to: Float16.self)
                p.initialize(repeating: 0)
                p[pos] = 1
            }
            let km = try MLMultiArray(shape: [1, 1, NSNumber(value: decLen), 1], dataType: .float16)
            km.withUnsafeMutableBytes { raw, _ in
                let p = raw.bindMemory(to: Float16.self)
                p.initialize(repeating: 1)
                p[pos] = 0
            }
            sMasks.append(sm)
            wMasks.append(wm)
            kMasks.append(km)
        }
        self.stepSelfMasks = sMasks
        self.writeMasks = wMasks
        self.keepMasks = kMasks
    }

    func warmUp() {
        lock.lock()
        defer { lock.unlock() }
        // Warm short bucket (2s) so first real dictation hits compiled ANE plan immediately.
        _ = try? transcribeWindowLocked(samples: [Float](repeating: 0, count: sampleRate), language: nil, mode: .clean)
    }

    /// Transcribes arbitrary-length 16 kHz mono Float32 samples on Apple Neural Engine.
    func transcribe(samples: [Float], language: String?, mode: VoiceModeKind = .clean) throws -> VoiceTranscriptionOutput {
        lock.lock()
        defer { lock.unlock() }

        let totalT0 = CFAbsoluteTimeGetCurrent()
        let audioSeconds = Double(samples.count) / Double(sampleRate)
        guard !samples.isEmpty else {
            return VoiceTranscriptionOutput(
                text: "", bucket: "none", audioSeconds: 0,
                totalMs: 0, encoderMs: 0, decoderMs: 0, tokenCount: 0, windowCount: 0
            )
        }

        let cleanLang: String?
        if let raw = language?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
           !raw.isEmpty, raw != "auto", raw != "unklang" {
            guard tokenizer.languageTokens[raw] != nil else {
                throw EngineError.unknownLanguage(raw)
            }
            cleanLang = raw
        } else {
            cleanLang = nil
        }

        let ranges = splitWindows(samples)
        var parts: [String] = []
        var encSumMs = 0.0
        var decSumMs = 0.0
        var tokSum = 0
        var lastBucket = "enc_2s"

        for range in ranges {
            let win = try transcribeWindowLocked(
                samples: Array(samples[range]),
                language: cleanLang,
                mode: mode
            )
            if !win.text.isEmpty {
                parts.append(win.text)
            }
            encSumMs += win.encoderMs
            decSumMs += win.decoderMs
            tokSum += win.tokenCount
            lastBucket = win.bucket
        }

        let totalMs = (CFAbsoluteTimeGetCurrent() - totalT0) * 1000.0
        return VoiceTranscriptionOutput(
            text: parts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines),
            bucket: lastBucket,
            audioSeconds: audioSeconds,
            totalMs: totalMs,
            encoderMs: encSumMs,
            decoderMs: decSumMs,
            tokenCount: tokSum,
            windowCount: ranges.count
        )
    }

    private func buildPrompt(language: String?, mode: VoiceModeKind) throws -> [Int] {
        let langId: Int
        if let l = language {
            guard let id = tokenizer.languageTokens[l] else {
                throw EngineError.unknownLanguage(l)
            }
            langId = id
        } else {
            langId = tokenizer.languageTokens["unklang"] ?? tokenizer.id(of: "<|unklang|>") ?? 0
        }
        let fixed = [
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|\(mode.rawValue)|>",
        ].compactMap { tokenizer.id(of: $0) }
        let ids = [meta.decoderStartTokenId] + fixed + [langId]
        guard ids.count == 6 else { throw EngineError.invalidPrompt }
        return ids
    }

    private func transcribeWindowLocked(
        samples: [Float],
        language: String?,
        mode: VoiceModeKind
    ) throws -> (text: String, bucket: String, encoderMs: Double, decoderMs: Double, tokenCount: Int) {
        let maxFrames = buckets.last?.melFrames ?? 3504
        let (rawFeats, validMelRaw) = melExtractor.extract(samples, maxFrames: maxFrames)
        let bucket = buckets.first(where: { $0.melFrames >= max(validMelRaw, 1) }) ?? buckets[buckets.count - 1]
        let tMel = bucket.melFrames
        let tEnc = bucket.encFrames
        let validMel = min(validMelRaw, tMel)

        // Exact mirror of CohereAsrV2EncoderSubsamplingConv2D output lengths
        let l0 = validMel
        let l1 = (l0 + 2 - 3) / 2 + 1
        let l2 = (l1 + 2 - 3) / 2 + 1
        let l3 = (l2 + 2 - 3) / 2 + 1

        let melF16 = try MLMultiArray(shape: [1, 1, NSNumber(value: tMel), 128], dataType: .float16)
        melF16.withUnsafeMutableBytes { dst, _ in
            let p = dst.bindMemory(to: Float16.self)
            p.initialize(repeating: 0)
            let copyCount = min(validMel, rawFeats.count / 128) * 128
            for i in 0..<copyCount { p[i] = Float16(rawFeats[i]) }
        }
        let m0 = try Self.makeBinaryMaskF16([1, 1, tMel, 1], valid: l0)
        let m1 = try Self.makeBinaryMaskF16([1, 1, tMel / 2, 1], valid: l1)
        let m2 = try Self.makeBinaryMaskF16([1, 1, tMel / 4, 1], valid: l2)
        let m3 = try Self.makeBinaryMaskF16([1, 1, tEnc, 1], valid: l3)
        let convMask = try Self.makeBinaryMaskF16([1, 1, 1, tEnc], valid: l3)
        let attnMask = try Self.makeAdditiveMaskF16([1, 1, 1, tEnc], valid: l3, maskVal: Float16(meta.maskValue))

        guard let encModel = encoders[bucket.name] else {
            throw EngineError.missingOutput(bucket.name)
        }
        let encT0 = CFAbsoluteTimeGetCurrent()
        let encOut = try encModel.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: melF16),
            "mask_s0": MLFeatureValue(multiArray: m0),
            "mask_s1": MLFeatureValue(multiArray: m1),
            "mask_s2": MLFeatureValue(multiArray: m2),
            "mask_s3": MLFeatureValue(multiArray: m3),
            "attn_mask": MLFeatureValue(multiArray: attnMask),
            "conv_mask": MLFeatureValue(multiArray: convMask),
        ]))
        let encoderMs = (CFAbsoluteTimeGetCurrent() - encT0) * 1000.0

        let decMode = bucket.decoderMode
        let maxEnc = bucket.maxEnc
        guard let state = decoderStates[decMode],
              let prefillModel = prefillModels[decMode],
              let decodeModel = decodeModels[decMode] else {
            throw EngineError.missingOutput("decoder_\(decMode)")
        }

        let crossMask = try Self.makeAdditiveMaskF16([1, 1, 1, maxEnc], valid: l3, maskVal: Float16(meta.maskValue))
        let promptIds = try buildPrompt(language: language, mode: mode)
        let hidden = meta.hidden
        let promptEmbeds = try MLMultiArray(shape: [1, NSNumber(value: hidden), 1, 6], dataType: .float16)
        promptEmbeds.withUnsafeMutableBytes { dst, _ in
            let p = dst.bindMemory(to: Float16.self)
            for s in 0..<6 {
                let base = promptIds[s] * hidden
                for c in 0..<hidden {
                    p[c * 6 + s] = embedFP16[base + c]
                }
            }
        }

        var preDict: [String: MLFeatureValue] = [
            "inputs_embeds": MLFeatureValue(multiArray: promptEmbeds),
            "self_mask": MLFeatureValue(multiArray: prefillSelfMask),
            "cross_mask": MLFeatureValue(multiArray: crossMask),
        ]
        for layer in 0..<meta.layers {
            guard let ck = encOut.featureValue(for: "cross_k_\(layer)")?.multiArrayValue,
                  let cv = encOut.featureValue(for: "cross_v_\(layer)")?.multiArrayValue else {
                throw EngineError.missingOutput("cross_k/v_\(layer)")
            }
            if tEnc < maxEnc {
                preDict["cross_k_\(layer)_in"] = MLFeatureValue(multiArray: try Self.padCrossKV(ck, tEnc: tEnc, maxEnc: maxEnc))
                preDict["cross_v_\(layer)_in"] = MLFeatureValue(multiArray: try Self.padCrossKV(cv, tEnc: tEnc, maxEnc: maxEnc))
            } else {
                preDict["cross_k_\(layer)_in"] = MLFeatureValue(multiArray: ck)
                preDict["cross_v_\(layer)_in"] = MLFeatureValue(multiArray: cv)
            }
        }

        let decT0 = CFAbsoluteTimeGetCurrent()
        let preOut = try prefillModel.prediction(from: MLDictionaryFeatureProvider(dictionary: preDict), using: state)
        guard let preLogits = preOut.featureValue(for: "logits")?.multiArrayValue else {
            throw EngineError.missingOutput("prefill logits")
        }
        var nextTok = Self.argmax(preLogits)
        var generated: [Int] = []
        generated.reserveCapacity(128)

        let stepEmbed = try MLMultiArray(shape: [1, NSNumber(value: hidden), 1, 1], dataType: .float16)
        var pos = 6
        let maxPos = min(meta.maxLen - 1, 6 + 448 - 1)

        while nextTok != meta.eosTokenId && pos <= maxPos {
            generated.append(nextTok)
            if pos >= maxPos { break }

            stepEmbed.withUnsafeMutableBytes { dst, _ in
                let p = dst.bindMemory(to: Float16.self)
                let base = nextTok * hidden
                for c in 0..<hidden { p[c] = embedFP16[base + c] }
            }
            let out = try decodeModel.prediction(
                from: MLDictionaryFeatureProvider(dictionary: [
                    "inputs_embeds": MLFeatureValue(multiArray: stepEmbed),
                    "cos": MLFeatureValue(multiArray: ropeCos[pos]),
                    "sin": MLFeatureValue(multiArray: ropeSin[pos]),
                    "write_mask": MLFeatureValue(multiArray: writeMasks[pos]),
                    "keep_mask": MLFeatureValue(multiArray: keepMasks[pos]),
                    "self_mask": MLFeatureValue(multiArray: stepSelfMasks[pos]),
                    "cross_mask": MLFeatureValue(multiArray: crossMask),
                ]),
                using: state
            )
            guard let logits = out.featureValue(for: "logits")?.multiArrayValue else {
                throw EngineError.missingOutput("decode logits")
            }
            nextTok = Self.argmax(logits)
            pos += 1
        }
        let decoderMs = (CFAbsoluteTimeGetCurrent() - decT0) * 1000.0
        let text = tokenizer.decode(generated).trimmingCharacters(in: .whitespacesAndNewlines)
        return (text, bucket.name, encoderMs, decoderMs, generated.count)
    }

    private func splitWindows(_ samples: [Float]) -> [Range<Int>] {
        let limit = Int(maxWindowSeconds * Double(sampleRate))
        guard samples.count > limit else { return [0..<samples.count] }
        let target = limit - 6 * sampleRate
        let count = Int((Double(samples.count) / Double(target)).rounded(.up))
        let step = samples.count / count
        let win = sampleRate / 10
        var cuts = [0]
        for k in 1..<count {
            let center = k * step
            let prevCut = cuts.last ?? 0
            let lo = max(prevCut + win, center - 3 * sampleRate)
            let hi = min(samples.count - win, center + 3 * sampleRate)
            var best = center
            var bestEnergy = Float.greatestFiniteMagnitude
            var idx = lo
            while idx + win <= hi {
                var e: Float = 0
                for j in idx..<(idx + win) { e += samples[j] * samples[j] }
                if e < bestEnergy {
                    bestEnergy = e
                    best = idx + win / 2
                }
                idx += win / 2
            }
            cuts.append(best)
        }
        cuts.append(samples.count)
        return zip(cuts, cuts.dropFirst()).map { $0..<$1 }.filter { !$0.isEmpty }
    }

    private static func resolveCompiledURL(_ name: String, in dir: URL) throws -> URL {
        let compiled = dir.appendingPathComponent("\(name).mlmodelc")
        if FileManager.default.fileExists(atPath: compiled.path) {
            return compiled
        }
        let pkg = dir.appendingPathComponent("\(name).mlpackage")
        guard FileManager.default.fileExists(atPath: pkg.path) else {
            throw EngineError.missingModel(compiled.path)
        }
        let temp = try MLModel.compileModel(at: pkg)
        do {
            try FileManager.default.moveItem(at: temp, to: compiled)
            return compiled
        } catch {
            return temp
        }
    }

    private static func loadFunction(_ compiledURL: URL, functionName: String, units: MLComputeUnits) throws -> MLModel {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = units
        cfg.functionName = functionName
        return try MLModel(contentsOf: compiledURL, configuration: cfg)
    }

    private static func makeBinaryMaskF16(_ shape: [Int], valid: Int) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        let n = shape.reduce(1, *)
        arr.withUnsafeMutableBytes { raw, _ in
            let p = raw.bindMemory(to: Float16.self)
            for i in 0..<n { p[i] = i < valid ? 1 : 0 }
        }
        return arr
    }

    private static func makeAdditiveMaskF16(_ shape: [Int], valid: Int, maskVal: Float16) throws -> MLMultiArray {
        let arr = try MLMultiArray(shape: shape.map { NSNumber(value: $0) }, dataType: .float16)
        let n = shape.reduce(1, *)
        arr.withUnsafeMutableBytes { raw, _ in
            let p = raw.bindMemory(to: Float16.self)
            for i in 0..<n { p[i] = i < valid ? 0 : maskVal }
        }
        return arr
    }

    private static func padCrossKV(_ src: MLMultiArray, tEnc: Int, maxEnc: Int) throws -> MLMultiArray {
        let heads = src.shape[1].intValue
        let headDim = src.shape[3].intValue
        let dst = try MLMultiArray(
            shape: [1, NSNumber(value: heads), NSNumber(value: maxEnc), NSNumber(value: headDim)],
            dataType: .float16
        )
        let srcS1 = src.strides[1].intValue
        let srcS2 = src.strides[2].intValue
        let srcS3 = src.strides[3].intValue
        dst.withUnsafeMutableBytes { dRaw, _ in
            let dp = dRaw.bindMemory(to: Float16.self)
            dp.initialize(repeating: 0)
            src.withUnsafeBytes { sRaw in
                let sp = sRaw.bindMemory(to: Float16.self)
                for h in 0..<heads {
                    let dHead = h * maxEnc * headDim
                    let sHead = h * srcS1
                    for t in 0..<tEnc {
                        let dRow = dHead + t * headDim
                        let sRow = sHead + t * srcS2
                        if srcS3 == 1 {
                            for d in 0..<headDim { dp[dRow + d] = sp[sRow + d] }
                        } else {
                            for d in 0..<headDim { dp[dRow + d] = sp[sRow + d * srcS3] }
                        }
                    }
                }
            }
        }
        return dst
    }

    private static func argmax(_ logits: MLMultiArray) -> Int {
        let count = logits.count
        var bestIdx = 0
        var bestVal: Float = -.greatestFiniteMagnitude
        if logits.dataType == .float16 {
            logits.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Float16.self)
                for i in 0..<count {
                    let v = Float(p[i])
                    if v > bestVal {
                        bestVal = v
                        bestIdx = i
                    }
                }
            }
        } else {
            logits.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: Float.self)
                for i in 0..<count {
                    let v = p[i]
                    if v > bestVal {
                        bestVal = v
                        bestIdx = i
                    }
                }
            }
        }
        return bestIdx
    }
}
