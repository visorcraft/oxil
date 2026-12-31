// Log-mel feature extractor (Accelerate/vDSP) & 16 kHz mono WAV reader for OXIL Voice.
// Matches CohereAsrFeatureExtractor (`CohereLabs/cohere-transcribe-2.0-nano`, Apache-2.0;
// Core ML Pure-ANE port reference by symphonics / typealias, Apache-2.0).

import Accelerate
import AVFoundation
import Foundation

nonisolated final class VoiceMelExtractor: @unchecked Sendable {
    let nFFT = 512
    let winLength = 400
    let hop = 160
    let preemphasis: Float = 0.97
    let nMel: Int
    let nBins: Int

    private let filtersT: [Float]   // [nBins * nMel] transposed for vDSP_mmul
    private let window: [Float]     // [nFFT] symmetric Hann len 400 centered in 512
    private let fft: vDSP.FFT<DSPSplitComplex>

    init(melFilters: [Float], nMel: Int = 128, nBins: Int = 257) throws {
        guard melFilters.count == nMel * nBins else {
            throw NSError(
                domain: "OxilVoiceMel",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "mel_filters size mismatch (\(melFilters.count) != \(nMel * nBins))"]
            )
        }
        guard let setup = vDSP.FFT(log2n: 9, radix: .radix2, ofType: DSPSplitComplex.self) else {
            throw NSError(
                domain: "OxilVoiceMel",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Failed to initialize 512-pt vDSP FFT"]
            )
        }
        self.nMel = nMel
        self.nBins = nBins
        self.fft = setup

        var transposed = [Float](repeating: 0, count: nMel * nBins)
        for m in 0..<nMel {
            for b in 0..<nBins {
                transposed[b * nMel + m] = melFilters[m * nBins + b]
            }
        }
        self.filtersT = transposed

        var w = [Float](repeating: 0, count: 512)
        let left = (512 - 400) / 2
        for n in 0..<400 {
            w[left + n] = Float(0.5 - 0.5 * cos(2.0 * Double.pi * Double(n) / Double(400 - 1)))
        }
        self.window = w
    }

    /// Extracts per-band z-normalized log-mel features for 16 kHz mono Float32 samples.
    func extract(_ samples: [Float], maxFrames: Int) -> (features: [Float], validFrames: Int) {
        let n = samples.count
        var out = [Float](repeating: 0, count: maxFrames * nMel)
        let valid = min(n / hop, maxFrames)
        guard n > 0, valid > 1 else { return (out, max(valid, 0)) }

        // 1. Preemphasis + 2. Center zero-padding (256 samples each side)
        let pad = nFFT / 2
        var padded = [Float](repeating: 0, count: n + 2 * pad)
        padded[pad] = samples[0]
        for i in 1..<n {
            padded[pad + i] = samples[i] - preemphasis * samples[i - 1]
        }

        // 3-4. Frame-by-frame 512-pt real FFT -> power spectrum
        let frames = min(1 + n / hop, maxFrames)
        var power = [Float](repeating: 0, count: frames * nBins)
        var frame = [Float](repeating: 0, count: nFFT)
        var re = [Float](repeating: 0, count: nFFT / 2)
        var im = [Float](repeating: 0, count: nFFT / 2)

        for f in 0..<frames {
            let start = f * hop
            padded.withUnsafeBufferPointer { src in
                vDSP.multiply(UnsafeBufferPointer(rebasing: src[start..<(start + nFFT)]), window, result: &frame)
            }
            re.withUnsafeMutableBufferPointer { rp in
                im.withUnsafeMutableBufferPointer { ip in
                    guard let rBase = rp.baseAddress, let iBase = ip.baseAddress else { return }
                    var split = DSPSplitComplex(realp: rBase, imagp: iBase)
                    frame.withUnsafeBytes { raw in
                        if let cBase = raw.bindMemory(to: DSPComplex.self).baseAddress {
                            vDSP_ctoz(cBase, 2, &split, 1, vDSP_Length(nFFT / 2))
                        }
                    }
                    let input = split
                    fft.forward(input: input, output: &split)
                }
            }
            let base = f * nBins
            let dc = re[0] * 0.5
            let nyq = im[0] * 0.5
            power[base] = dc * dc
            power[base + nFFT / 2] = nyq * nyq
            for k in 1..<(nFFT / 2) {
                let r = re[k] * 0.5
                let i = im[k] * 0.5
                power[base + k] = r * r + i * i
            }
        }

        // Slaney mel filterbank + log(x + 2^-24)
        var mel = [Float](repeating: 0, count: frames * nMel)
        vDSP_mmul(power, 1, filtersT, 1, &mel, 1, vDSP_Length(frames), vDSP_Length(nMel), vDSP_Length(nBins))
        mel = vDSP.add(Float(5.960464477539063e-08), mel)
        var count32 = Int32(mel.count)
        mel.withUnsafeMutableBufferPointer { ptr in
            if let base = ptr.baseAddress {
                vvlogf(base, base, &count32)
            }
        }

        // 5. Per-mel-band z-normalization over valid frames only (sample variance N - 1)
        for m in 0..<nMel {
            var sum = 0.0
            for f in 0..<valid { sum += Double(mel[f * nMel + m]) }
            let mean = sum / Double(valid)
            var sq = 0.0
            for f in 0..<valid {
                let d = Double(mel[f * nMel + m]) - mean
                sq += d * d
            }
            let std = (sq / Double(valid - 1)).squareRoot()
            let denom = std + 1e-5
            for f in 0..<valid {
                out[f * nMel + m] = Float((Double(mel[f * nMel + m]) - mean) / denom)
            }
        }
        return (out, valid)
    }

    /// Loads any macOS-supported audio file (WAV, M4A, AIFF, CAF, MP3) and converts it to 16 kHz mono Float32.
    static func loadAudio16kMono(url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        let inFormat = file.processingFormat
        guard let outFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000,
            channels: 1,
            interleaved: false
        ) else {
            throw NSError(domain: "OxilVoiceAudio", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to build 16 kHz format"])
        }

        let inFrameCount = AVAudioFrameCount(file.length)
        guard inFrameCount > 0, let inBuf = AVAudioPCMBuffer(pcmFormat: inFormat, frameCapacity: inFrameCount) else {
            return []
        }
        try file.read(into: inBuf)

        if abs(inFormat.sampleRate - 16000.0) < 0.5 && inFormat.channelCount == 1,
           let ch = inBuf.floatChannelData?[0] {
            return Array(UnsafeBufferPointer(start: ch, count: Int(inBuf.frameLength)))
        }

        guard let converter = AVAudioConverter(from: inFormat, to: outFormat) else {
            throw NSError(domain: "OxilVoiceAudio", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to build audio converter"])
        }
        let ratio = 16000.0 / max(inFormat.sampleRate, 1.0)
        let estFrames = AVAudioFrameCount(ceil(Double(inBuf.frameLength) * ratio)) + 1024
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFormat, frameCapacity: estFrames) else {
            return []
        }

        var consumed = false
        var convError: NSError?
        let status = converter.convert(to: outBuf, error: &convError) { _, outStatus in
            if consumed {
                outStatus.pointee = .endOfStream
                return nil
            }
            consumed = true
            outStatus.pointee = .haveData
            return inBuf
        }
        if status == .error, let err = convError {
            throw err
        }
        guard let ch = outBuf.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: ch, count: Int(outBuf.frameLength)))
    }
}
