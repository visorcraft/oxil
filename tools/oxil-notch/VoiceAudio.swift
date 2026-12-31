// Live 16 kHz mono Float32 microphone capture with 5-band perceptual waveform levels.

import Accelerate
import AVFoundation
import Foundation

final class VoiceAudioRecorder: @unchecked Sendable {
    struct CaptureResult: Sendable {
        let samples: [Float]
        let durationSeconds: Double
        let peakAmplitude: Float
    }

    private let engine = AVAudioEngine()
    private let bufferLock = NSLock()
    private var samples: [Float] = []
    private var smoothedLevels: [Float] = [0.08, 0.08, 0.08, 0.08, 0.08]
    private var isCapturing = false
    private var isTapInstalled = false
    private var targetFormat: AVAudioFormat?
    private var converter: AVAudioConverter?
    private var configObserver: NSObjectProtocol?

    var onLevels: (([Float]) -> Void)?

    init() {
        targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000,
            channels: 1,
            interleaved: false
        )
        configObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: .main
        ) { [weak self] _ in
            self?.handleConfigurationChange()
        }
    }

    deinit {
        if let obs = configObserver {
            NotificationCenter.default.removeObserver(obs)
        }
        stopAndDiscard()
    }

    func start() throws {
        stopAndDiscard()

        let inputNode = engine.inputNode
        let hwFormat = inputNode.outputFormat(forBus: 0)
        guard hwFormat.sampleRate > 0, hwFormat.channelCount > 0 else {
            throw NSError(
                domain: "OxilVoiceAudio",
                code: 10,
                userInfo: [NSLocalizedDescriptionKey: "No active microphone input detected"]
            )
        }
        guard let outFmt = targetFormat,
              let conv = AVAudioConverter(from: hwFormat, to: outFmt) else {
            throw NSError(
                domain: "OxilVoiceAudio",
                code: 11,
                userInfo: [NSLocalizedDescriptionKey: "Unable to initialize 16 kHz audio converter"]
            )
        }
        converter = conv

        bufferLock.lock()
        samples.removeAll(keepingCapacity: true)
        samples.reserveCapacity(16000 * 15)
        smoothedLevels = [0.08, 0.08, 0.08, 0.08, 0.08]
        isCapturing = true
        bufferLock.unlock()

        let ratio = 16000.0 / hwFormat.sampleRate
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: hwFormat) { [weak self] buffer, _ in
            self?.processInputBuffer(buffer, ratio: ratio)
        }
        isTapInstalled = true

        engine.prepare()
        try engine.start()
    }

    func stopAndCollect() -> CaptureResult {
        teardownEngine()

        bufferLock.lock()
        let collected = samples
        samples.removeAll(keepingCapacity: false)
        isCapturing = false
        bufferLock.unlock()

        var peak: Float = 0
        if !collected.isEmpty {
            vDSP_maxmgv(collected, 1, &peak, vDSP_Length(collected.count))
        }
        let duration = Double(collected.count) / 16000.0
        return CaptureResult(samples: collected, durationSeconds: duration, peakAmplitude: peak)
    }

    func stopAndDiscard() {
        teardownEngine()
        bufferLock.lock()
        samples.removeAll(keepingCapacity: false)
        isCapturing = false
        bufferLock.unlock()
    }

    private func teardownEngine() {
        if isTapInstalled {
            engine.inputNode.removeTap(onBus: 0)
            isTapInstalled = false
        }
        if engine.isRunning {
            engine.stop()
        }
        engine.reset()
        converter = nil
    }

    private func handleConfigurationChange() {
        bufferLock.lock()
        let active = isCapturing
        bufferLock.unlock()
        if !active {
            engine.reset()
        }
    }

    private func processInputBuffer(_ buffer: AVAudioPCMBuffer, ratio: Double) {
        guard let outFmt = targetFormat, let conv = converter else { return }
        let frameCap = max(64, AVAudioFrameCount(ceil(Double(buffer.frameLength) * ratio)) + 64)
        guard let outBuf = AVAudioPCMBuffer(pcmFormat: outFmt, frameCapacity: frameCap) else { return }

        var supplied = false
        var err: NSError?
        let status = conv.convert(to: outBuf, error: &err) { _, outStatus in
            if supplied {
                outStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            outStatus.pointee = .haveData
            return buffer
        }
        guard status != .error, outBuf.frameLength > 0, let ch = outBuf.floatChannelData?[0] else {
            return
        }
        let count = Int(outBuf.frameLength)
        let chunk = Array(UnsafeBufferPointer(start: ch, count: count))

        // Compute 5-bar perceptual levels across 5 sub-windows so the waveform dances organically
        let subCount = max(1, count / 5)
        var rawBars = [Float](repeating: 0.08, count: 5)
        for b in 0..<5 {
            let start = min(b * subCount, count - 1)
            let end = (b == 4) ? count : min(count, start + subCount)
            let len = max(1, end - start)
            var rms: Float = 0
            chunk.withUnsafeBufferPointer { ptr in
                if let base = ptr.baseAddress {
                    vDSP_rmsqv(base.advanced(by: start), 1, &rms, vDSP_Length(len))
                }
            }
            let db = 20.0 * log10f(max(rms, 1e-5))
            // Map [-52 dB .. -10 dB] -> [0.10 .. 1.0]
            let norm = max(0.10, min(1.0, (db + 52.0) / 42.0))
            rawBars[b] = norm
        }

        bufferLock.lock()
        guard isCapturing else {
            bufferLock.unlock()
            return
        }
        // Cap max capture at 5 minutes (~19 MB RAM) to guard against forgotten LOCK mode
        if samples.count + count <= 16000 * 300 {
            samples.append(contentsOf: chunk)
        }
        for b in 0..<5 {
            let prev = smoothedLevels[b]
            let target = rawBars[b]
            let alpha: Float = target > prev ? 0.52 : 0.24
            smoothedLevels[b] = prev + (target - prev) * alpha
        }
        let levels = smoothedLevels
        bufferLock.unlock()

        DispatchQueue.main.async { [weak self] in
            self?.onLevels?(levels)
        }
    }
}
