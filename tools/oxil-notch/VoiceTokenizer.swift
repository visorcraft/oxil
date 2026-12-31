// Pure-Swift SentencePiece/BPE decoder tokenizer for Cohere Transcribe 2.0 Nano (Apache-2.0).

import Foundation

nonisolated final class VoiceDecoderTokenizer: @unchecked Sendable {
    static let supportedLanguages: [String] = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"
    ]

    let vocab: [String]
    let specialIds: Set<Int>
    let languageTokens: [String: Int]
    private let idByToken: [String: Int]

    init(tokenizerJSON url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw NSError(
                domain: "OxilVoiceTokenizer",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Missing decoder_tokenizer.json at \(url.path)"]
            )
        }
        let data = try Data(contentsOf: url)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NSError(
                domain: "OxilVoiceTokenizer",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "Invalid JSON in decoder_tokenizer.json"]
            )
        }
        let rawVocab = (obj["vocab"] as? [Any])?.map { ($0 as? String) ?? "" } ?? []
        guard !rawVocab.isEmpty else {
            throw NSError(
                domain: "OxilVoiceTokenizer",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "Empty vocab in decoder_tokenizer.json"]
            )
        }
        self.vocab = rawVocab

        var special = Set<Int>()
        for entry in (obj["added_tokens"] as? [[String: Any]]) ?? [] {
            if (entry["special"] as? Bool) == true, let id = entry["id"] as? Int {
                special.insert(id)
            }
        }
        self.specialIds = special
        self.languageTokens = (obj["language_tokens"] as? [String: Int]) ?? [:]

        var lookup: [String: Int] = [:]
        lookup.reserveCapacity(rawVocab.count)
        for (idx, tok) in rawVocab.enumerated() where lookup[tok] == nil {
            lookup[tok] = idx
        }
        self.idByToken = lookup
    }

    func id(of token: String) -> Int? {
        idByToken[token]
    }

    func decode(_ ids: [Int], skipSpecial: Bool = true) -> String {
        var text = ""
        var bytes: [UInt8] = []

        func flushBytes() {
            guard !bytes.isEmpty else { return }
            if let decoded = String(bytes: bytes, encoding: .utf8) {
                text += decoded
            } else {
                text += String(repeating: "\u{FFFD}", count: bytes.count)
            }
            bytes.removeAll(keepingCapacity: true)
        }

        for id in ids {
            if skipSpecial && specialIds.contains(id) { continue }
            guard id >= 0, id < vocab.count else { continue }
            let piece = vocab[id]
            if let b = Self.byteValue(piece) {
                bytes.append(b)
                continue
            }
            flushBytes()
            text += piece.replacingOccurrences(of: "\u{2581}", with: " ")
        }
        flushBytes()
        if text.hasPrefix(" ") {
            text.removeFirst()
        }
        return text
    }

    private static func byteValue(_ piece: String) -> UInt8? {
        guard piece.utf8.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") else { return nil }
        let hex = piece.dropFirst(3).dropLast()
        return UInt8(hex, radix: 16)
    }
}
