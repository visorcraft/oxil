// Architectural UI components for OXIL Voice inside oxil-notch:
// - VoiceWaveformView: 5-bar live audio level meter on the closed right wing
// - VoiceDrawerView: compact ANE status + permissions + 5-item RAM dictation history in the expanded card

import AppKit
import QuartzCore

/// 5-bar live audio waveform rendered on GPU layers in OXIL's surgical `#ea4e13` accent.
final class VoiceWaveformView: NSView {
    private var bars: [CALayer] = []
    private var levels: [Float] = [0.14, 0.22, 0.28, 0.22, 0.14]

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        for _ in 0..<5 {
            let bar = CALayer()
            bar.backgroundColor = OxilDS.accent.cgColor
            bar.cornerRadius = 1.2
            layer?.addSublayer(bar)
            bars.append(bar)
        }
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func update(levels newLevels: [Float]) {
        guard newLevels.count == 5 else { return }
        levels = newLevels
        layoutBars(animated: !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion)
    }

    override func layout() {
        super.layout()
        layoutBars(animated: false)
    }

    private func layoutBars(animated: Bool) {
        let barW: CGFloat = 2.4
        let gap: CGFloat = 2.4
        let totalW = barW * 5 + gap * 4
        let startX = max(0, (bounds.width - totalW) / 2.0)
        let maxH = max(4, bounds.height - 2)

        CATransaction.begin()
        CATransaction.setDisableActions(!animated)
        CATransaction.setAnimationDuration(0.065)
        for i in 0..<5 {
            let clamped = CGFloat(max(0.14, min(1.0, levels[i])))
            let h = max(3.0, maxH * clamped)
            let x = startX + CGFloat(i) * (barW + gap)
            let y = (bounds.height - h) / 2.0
            bars[i].frame = CGRect(x: x, y: y, width: barW, height: h)
        }
        CATransaction.commit()
    }
}

/// Clickable text preview row with subtle hover highlight for copying the latest dictation.
private final class VoicePreviewRow: NSView {
    private let label = NSTextField(labelWithString: "")
    private var hovered = false
    private var clickable = false
    var onClick: (() -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.cornerRadius = 3
        label.font = NSFont.systemFont(ofSize: 10.0, weight: .regular)
        label.textColor = OxilDS.muted
        label.lineBreakMode = .byTruncatingTail
        addSubview(label)
        updateTrackingAreas()
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func set(text: String, clickable: Bool, copied: Bool) {
        self.clickable = clickable
        label.stringValue = copied ? "Copied ✓  \(text)" : text
        label.textColor = copied
            ? NSColor(srgbRed: 0.29, green: 0.87, blue: 0.50, alpha: 1.0)
            : (clickable ? OxilDS.paper.withAlphaComponent(0.84) : OxilDS.faint)
        refreshHoverStyle()
    }

    private func refreshHoverStyle() {
        layer?.backgroundColor = (hovered && clickable)
            ? OxilDS.paper.withAlphaComponent(0.06).cgColor
            : NSColor.clear.cgColor
    }

    override func layout() {
        super.layout()
        label.frame = CGRect(x: 4, y: (bounds.height - 14) / 2.0, width: max(10, bounds.width - 8), height: 14)
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(
            rect: bounds, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self, userInfo: nil
        ))
    }

    override func mouseEntered(with event: NSEvent) { hovered = true; refreshHoverStyle() }
    override func mouseExited(with event: NSEvent) { hovered = false; refreshHoverStyle() }
    override func mouseUp(with event: NSEvent) {
        if clickable && bounds.contains(convert(event.locationInWindow, from: nil)) {
            onClick?()
        }
    }
}

/// Compact 1-click pill (`1`..`5`) for copying any of the last 5 in-memory dictations.
private final class VoiceSlotButton: NSView {
    private let label = NSTextField(labelWithString: "")
    private var hovered = false
    private var active = false
    var onClick: (() -> Void)?

    init(index: Int) {
        super.init(frame: .zero)
        wantsLayer = true
        layer?.cornerRadius = 3
        layer?.borderWidth = 0.75
        layer?.borderColor = OxilDS.hairline.cgColor
        label.stringValue = "\(index)"
        label.font = NSFont.monospacedDigitSystemFont(ofSize: 8.5, weight: .medium)
        label.textColor = OxilDS.muted
        label.alignment = .center
        addSubview(label)
        updateTrackingAreas()
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func setActive(_ isCopied: Bool) {
        active = isCopied
        refreshStyle()
    }

    private func refreshStyle() {
        if active {
            label.textColor = NSColor(srgbRed: 0.29, green: 0.87, blue: 0.50, alpha: 1.0)
            layer?.borderColor = NSColor(srgbRed: 0.29, green: 0.87, blue: 0.50, alpha: 0.55).cgColor
            layer?.backgroundColor = OxilDS.paper.withAlphaComponent(0.08).cgColor
        } else {
            label.textColor = hovered ? OxilDS.paper : OxilDS.muted
            layer?.borderColor = hovered ? OxilDS.hairlineStrong.cgColor : OxilDS.hairline.cgColor
            layer?.backgroundColor = hovered ? OxilDS.paper.withAlphaComponent(0.07).cgColor : NSColor.clear.cgColor
        }
    }

    override func layout() {
        super.layout()
        label.frame = CGRect(x: 0, y: (bounds.height - 11) / 2.0, width: bounds.width, height: 11)
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(
            rect: bounds, options: [.mouseEnteredAndExited, .activeAlways, .inVisibleRect],
            owner: self, userInfo: nil
        ))
    }

    override func mouseEntered(with event: NSEvent) { hovered = true; refreshStyle() }
    override func mouseExited(with event: NSEvent) { hovered = false; refreshStyle() }
    override func mouseUp(with event: NSEvent) {
        if bounds.contains(convert(event.locationInWindow, from: nil)) {
            onClick?()
        }
    }
}

/// Compact architectural Voice drawer displayed inside the expanded notch card when `--voice` is active.
final class VoiceDrawerView: NSView {
    private let statusDot = CALayer()
    private let statusLbl = NSTextField(labelWithString: "VOICE · ANE")
    private let metaLbl = NSTextField(labelWithString: "FN · AUTO · CLEAN")
    private var fixBtn: EditorialButton!
    private let previewRow = VoicePreviewRow()
    private var slotButtons: [VoiceSlotButton] = []

    private var historyCount = 0
    private var showFixButton = false

    var onFixPermission: (() -> Void)?
    var onCopyHistory: ((Int) -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true

        statusDot.cornerRadius = 2.5
        statusDot.backgroundColor = OxilDS.faint.cgColor
        layer?.addSublayer(statusDot)

        statusLbl.font = NSFont.monospacedSystemFont(ofSize: 8.5, weight: .semibold)
        statusLbl.textColor = OxilDS.muted

        metaLbl.font = NSFont.monospacedSystemFont(ofSize: 8.5, weight: .regular)
        metaLbl.textColor = OxilDS.faint
        metaLbl.alignment = .right

        fixBtn = EditorialButton(title: "Fix", showDot: false) { [weak self] in
            self?.onFixPermission?()
        }
        fixBtn.isHidden = true

        previewRow.onClick = { [weak self] in
            self?.onCopyHistory?(0)
        }

        [statusLbl, metaLbl, fixBtn, previewRow].forEach { addSubview($0) }

        for idx in 0..<5 {
            let btn = VoiceSlotButton(index: idx + 1)
            btn.isHidden = true
            btn.onClick = { [weak self] in
                self?.onCopyHistory?(idx)
            }
            addSubview(btn)
            slotButtons.append(btn)
        }
    }

    required init?(coder: NSCoder) { nil }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    func update(snapshot s: VoiceSnapshot) {
        let readyGreen = NSColor(srgbRed: 0.29, green: 0.87, blue: 0.50, alpha: 1.0)
        let perms = s.permissions

        showFixButton = !perms.allReady
        fixBtn.isHidden = !showFixButton

        if !perms.microphoneGranted {
            statusDot.backgroundColor = OxilDS.accent.cgColor
            statusLbl.stringValue = "VOICE · ALLOW MICROPHONE"
            statusLbl.textColor = OxilDS.accent
        } else if !perms.accessibilityGranted {
            statusDot.backgroundColor = OxilDS.accent.cgColor
            statusLbl.stringValue = "VOICE · ALLOW ACCESSIBILITY"
            statusLbl.textColor = OxilDS.accent
        } else if s.modelLoading {
            statusDot.backgroundColor = OxilDS.faint.cgColor
            statusLbl.stringValue = "VOICE · WARMING ANE…"
            statusLbl.textColor = OxilDS.muted
        } else if let err = s.modelError {
            statusDot.backgroundColor = OxilDS.accent.cgColor
            statusLbl.stringValue = "VOICE · \(err.uppercased())"
            statusLbl.textColor = OxilDS.accent
        } else if s.modelReady {
            switch s.state {
            case .listening(let locked, _, _):
                statusDot.backgroundColor = OxilDS.accent.cgColor
                statusLbl.stringValue = locked ? "VOICE · LOCKED" : "VOICE · LISTENING"
                statusLbl.textColor = OxilDS.accent
            case .transcribing:
                statusDot.backgroundColor = OxilDS.accent.cgColor
                statusLbl.stringValue = "VOICE · ANE TRANSCRIBING"
                statusLbl.textColor = OxilDS.accent
            default:
                statusDot.backgroundColor = readyGreen.cgColor
                statusLbl.stringValue = "VOICE · ANE READY (0% GPU)"
                statusLbl.textColor = OxilDS.paper.withAlphaComponent(0.82)
            }
        } else {
            statusDot.backgroundColor = OxilDS.faint.cgColor
            statusLbl.stringValue = "VOICE · IDLE"
            statusLbl.textColor = OxilDS.muted
        }

        metaLbl.stringValue = "\(s.hotkeyBadge) · \(s.languageBadge) · \(s.modeLabel)"

        historyCount = s.history.count
        if let latest = s.history.first {
            let copied = (s.lastCopiedId == latest.id)
            previewRow.set(text: latest.text, clickable: true, copied: copied)
            previewRow.toolTip = "Click to copy latest dictation (\(latest.latencyMs) ms)"
        } else {
            let hint = "Hold \(s.hotkeyBadge) to dictate · Double-tap for LOCK · Esc cancels"
            previewRow.set(text: hint, clickable: false, copied: false)
            previewRow.toolTip = nil
        }

        let showSlots = historyCount > 1
        for i in 0..<5 {
            if showSlots && i < historyCount {
                let item = s.history[i]
                slotButtons[i].isHidden = false
                slotButtons[i].setActive(s.lastCopiedId == item.id)
                slotButtons[i].toolTip = item.text
            } else {
                slotButtons[i].isHidden = true
            }
        }

        needsLayout = true
    }

    override func layout() {
        super.layout()
        let w = bounds.width
        let topY = bounds.height - 15

        statusDot.frame = CGRect(x: 0, y: topY + 3, width: 5, height: 5)
        let fixW: CGFloat = showFixButton ? 34 : 0
        if showFixButton {
            fixBtn.frame = CGRect(x: w - fixW, y: topY - 2, width: fixW, height: 16)
        }

        let metaSize = metaLbl.intrinsicContentSize
        let metaW = min(145, max(54, ceil(metaSize.width) + 2))
        let metaRight = showFixButton ? (w - fixW - 6) : w
        metaLbl.frame = CGRect(x: metaRight - metaW, y: topY, width: metaW, height: 12)
        statusLbl.frame = CGRect(x: 9, y: topY, width: max(40, metaRight - metaW - 14), height: 12)

        // Bottom row: latest dictation preview + 1..5 history copy buttons
        let showSlots = historyCount > 1
        let slotW: CGFloat = 17
        let slotGap: CGFloat = 3
        let slotsTotalW: CGFloat = showSlots
            ? (CGFloat(historyCount) * slotW + CGFloat(max(0, historyCount - 1)) * slotGap + 6)
            : 0

        previewRow.frame = CGRect(x: -4, y: 1, width: max(40, w - slotsTotalW + 4), height: 19)

        if showSlots {
            var sx = w - CGFloat(historyCount) * slotW - CGFloat(historyCount - 1) * slotGap
            for i in 0..<historyCount {
                slotButtons[i].frame = CGRect(x: sx, y: 2, width: slotW, height: 17)
                sx += slotW + slotGap
            }
        }
    }
}
