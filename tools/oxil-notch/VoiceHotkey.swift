// Global hotkey listener for OXIL Voice:
// - Hold hotkey (>= 170 ms) = Push-to-Talk (0 ms silent pre-roll so first syllable is never clipped)
// - Double-tap hotkey (< 340 ms) = Hands-free LOCK mode (single tap stops & transcribes)
// - Esc at any time = Cancel immediately without pasting
// - Any other key / modifier pressed while holding Fn = Anti-false-trigger cancel

import AppKit
import Carbon
import Foundation

final class VoiceHotkeyMonitor {
    private var kind: VoiceHotkeyKind
    private var eventTap: CFMachPort?
    private var runLoopSource: CFRunLoopSource?
    private var globalMonitor: Any?
    private var localMonitor: Any?

    // Gesture state machine (accessed exclusively on main thread)
    private var isKeyDown = false
    private var isPttActive = false
    private var isLocked = false
    private var comboCancelled = false
    private var suppressNextRelease = false
    private var lastQuickTapUpAt: CFAbsoluteTime = 0
    private var pttTimer: DispatchWorkItem?

    private let holdThresholdSec: Double = 0.17
    private let doubleTapWindowSec: Double = 0.34

    var onPreRollStart: (() -> Void)?
    var onListeningActivated: ((Bool) -> Void)? // locked: Bool
    var onCommitCapture: (() -> Void)?
    var onDiscardPreRoll: (() -> Void)?
    var onCancelCapture: (() -> Void)?

    var isTapActive: Bool { eventTap != nil }

    init(kind: VoiceHotkeyKind) {
        self.kind = kind
    }

    deinit {
        stop()
    }

    func updateKind(_ newKind: VoiceHotkeyKind) {
        guard newKind != kind else { return }
        resetState()
        kind = newKind
    }

    func start() {
        stop()
        if installCGEventTap() {
            return
        }
        // Fallback when Accessibility/Input Monitoring is not yet granted: NSEvent monitors
        // still catch modifier flags in many contexts until CGEventTap succeeds.
        globalMonitor = NSEvent.addGlobalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] ev in
            self?.handleNSEvent(ev)
        }
        localMonitor = NSEvent.addLocalMonitorForEvents(matching: [.flagsChanged, .keyDown]) { [weak self] ev in
            self?.handleNSEvent(ev)
            return ev
        }
    }

    func retryEventTapIfNeeded() {
        guard eventTap == nil else { return }
        if AXIsProcessTrusted() || CGPreflightListenEventAccess() {
            start()
        }
    }

    func forceReset() {
        resetState()
    }

    func stop() {
        resetState()
        if let src = runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), src, .commonModes)
            runLoopSource = nil
        }
        if let tap = eventTap {
            CGEvent.tapEnable(tap: tap, enable: false)
            eventTap = nil
        }
        if let gm = globalMonitor {
            NSEvent.removeMonitor(gm)
            globalMonitor = nil
        }
        if let lm = localMonitor {
            NSEvent.removeMonitor(lm)
            localMonitor = nil
        }
    }

    private func resetState() {
        pttTimer?.cancel()
        pttTimer = nil
        isKeyDown = false
        isPttActive = false
        isLocked = false
        comboCancelled = false
        suppressNextRelease = false
        lastQuickTapUpAt = 0
    }

    private func installCGEventTap() -> Bool {
        let mask = (CGEventMask(1) << CGEventType.flagsChanged.rawValue)
            | (CGEventMask(1) << CGEventType.keyDown.rawValue)
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        let callback: CGEventTapCallBack = { _, type, event, userInfo in
            guard let userInfo else { return Unmanaged.passUnretained(event) }
            let monitor = Unmanaged<VoiceHotkeyMonitor>.fromOpaque(userInfo).takeUnretainedValue()
            if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
                if let tap = monitor.eventTap {
                    CGEvent.tapEnable(tap: tap, enable: true)
                }
                return Unmanaged.passUnretained(event)
            }
            let keyCode = Int(event.getIntegerValueField(.keyboardEventKeycode))
            let flags = event.flags
            let isFlags = (type == .flagsChanged)
            DispatchQueue.main.async {
                monitor.processEvent(isFlagsChanged: isFlags, keyCode: keyCode, cgFlags: flags)
            }
            return Unmanaged.passUnretained(event)
        }

        guard let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: mask,
            callback: callback,
            userInfo: refcon
        ) else {
            return false
        }

        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, tap, 0)
        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)
        eventTap = tap
        runLoopSource = source
        return true
    }

    private func handleNSEvent(_ ev: NSEvent) {
        let isFlags = (ev.type == .flagsChanged)
        let keyCode = Int(ev.keyCode)
        var cgFlags: CGEventFlags = []
        if ev.modifierFlags.contains(.function) { cgFlags.insert(.maskSecondaryFn) }
        if ev.modifierFlags.contains(.option) { cgFlags.insert(.maskAlternate) }
        if ev.modifierFlags.contains(.command) { cgFlags.insert(.maskCommand) }
        if ev.modifierFlags.contains(.control) { cgFlags.insert(.maskControl) }
        if ev.modifierFlags.contains(.shift) { cgFlags.insert(.maskShift) }
        processEvent(isFlagsChanged: isFlags, keyCode: keyCode, cgFlags: cgFlags)
    }

    private func processEvent(isFlagsChanged: Bool, keyCode: Int, cgFlags: CGEventFlags) {
        // Esc cancels active dictation in any mode
        if !isFlagsChanged && keyCode == kVK_Escape {
            if isPttActive || isLocked || isKeyDown {
                pttTimer?.cancel()
                pttTimer = nil
                let wasActive = isPttActive || isLocked
                isLocked = false
                isPttActive = false
                comboCancelled = isKeyDown
                lastQuickTapUpAt = 0
                if wasActive {
                    onCancelCapture?()
                } else {
                    onDiscardPreRoll?()
                }
            }
            return
        }

        if kind == .ctrlSpace {
            handleCtrlSpace(isFlagsChanged: isFlagsChanged, keyCode: keyCode, cgFlags: cgFlags)
            return
        }

        // Any normal keyDown while holding our modifier hotkey cancels (prevents Fn+Backspace, Fn+Arrow, Fn+F11)
        if !isFlagsChanged {
            if isKeyDown && !isLocked {
                cancelActiveCombo()
            }
            return
        }

        let targetKeyCode: Int
        let targetFlag: CGEventFlags
        let forbiddenModifiers: CGEventFlags
        switch kind {
        case .fn:
            targetKeyCode = Int(kVK_Function) // 63
            targetFlag = .maskSecondaryFn
            forbiddenModifiers = [.maskCommand, .maskControl, .maskAlternate, .maskShift]
        case .rightOption:
            targetKeyCode = Int(kVK_RightOption) // 61
            targetFlag = .maskAlternate
            forbiddenModifiers = [.maskCommand, .maskControl, .maskShift]
        case .rightCommand:
            targetKeyCode = Int(kVK_RightCommand) // 54
            targetFlag = .maskCommand
            forbiddenModifiers = [.maskAlternate, .maskControl, .maskShift]
        case .ctrlSpace:
            return
        }

        // Another modifier pressed while holding our hotkey -> cancel combo
        if keyCode != targetKeyCode {
            if isKeyDown && !isLocked && !cgFlags.intersection(forbiddenModifiers).isEmpty {
                cancelActiveCombo()
            }
            return
        }

        let pressed = cgFlags.contains(targetFlag)
        let hasOtherMods = !cgFlags.intersection(forbiddenModifiers).isEmpty
        let now = CFAbsoluteTimeGetCurrent()

        if pressed {
            guard !isKeyDown else { return }
            if hasOtherMods {
                comboCancelled = true
                return
            }
            isKeyDown = true
            comboCancelled = false

            // Single tap while in LOCK mode -> stop & transcribe
            if isLocked {
                isLocked = false
                suppressNextRelease = true
                lastQuickTapUpAt = 0
                onCommitCapture?()
                return
            }

            // Double-tap -> enter hands-free LOCK mode immediately
            if lastQuickTapUpAt > 0 && (now - lastQuickTapUpAt) <= doubleTapWindowSec {
                lastQuickTapUpAt = 0
                isLocked = true
                isPttActive = false
                pttTimer?.cancel()
                pttTimer = nil
                onPreRollStart?()
                onListeningActivated?(true)
                return
            }

            // Normal press: start silent 0 ms pre-roll, promote to visible PTT after holdThresholdSec
            onPreRollStart?()
            let work = DispatchWorkItem { [weak self] in
                guard let self, self.isKeyDown, !self.comboCancelled, !self.isLocked else { return }
                self.isPttActive = true
                self.onListeningActivated?(false)
            }
            pttTimer?.cancel()
            pttTimer = work
            DispatchQueue.main.asyncAfter(deadline: .now() + holdThresholdSec, execute: work)
        } else {
            guard isKeyDown || comboCancelled else { return }
            isKeyDown = false
            pttTimer?.cancel()
            pttTimer = nil

            if suppressNextRelease {
                suppressNextRelease = false
                return
            }
            if comboCancelled {
                comboCancelled = false
                return
            }
            if isLocked {
                // Releasing the second tap of a double-tap stays in hands-free LOCK mode
                return
            }
            if isPttActive {
                isPttActive = false
                onCommitCapture?()
            } else {
                // Quick tap (< holdThresholdSec): discard silent pre-roll and arm double-tap window
                lastQuickTapUpAt = now
                onDiscardPreRoll?()
            }
        }
    }

    private func handleCtrlSpace(isFlagsChanged: Bool, keyCode: Int, cgFlags: CGEventFlags) {
        guard !isFlagsChanged, keyCode == kVK_Space else { return }
        let isCtrlOnly = cgFlags.contains(.maskControl)
            && !cgFlags.contains(.maskCommand)
            && !cgFlags.contains(.maskAlternate)
        guard isCtrlOnly else { return }

        if isLocked {
            isLocked = false
            onCommitCapture?()
        } else {
            isLocked = true
            onPreRollStart?()
            onListeningActivated?(true)
        }
    }

    private func cancelActiveCombo() {
        pttTimer?.cancel()
        pttTimer = nil
        let wasVisible = isPttActive
        isPttActive = false
        comboCancelled = true
        lastQuickTapUpAt = 0
        if wasVisible {
            onCancelCapture?()
        } else {
            onDiscardPreRoll?()
        }
    }
}
