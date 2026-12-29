//! Narrow fail-fast helpers: typed GPU-wait timeout classification, the process-wide Metal 4
//! poison flag (`OxilContext::m4_poisoned`), and the tap-quarantine signal probe.

use crate::MetalError;
use crate::ffi_gpu::raw_gpu;

/// Message prefix emitted by `OxilCommandStream::wait_and_check_committed` on a GPU-wait timeout.
pub(crate) const GPU_WAIT_TIMEOUT_PREFIX: &str = "oxil-metal: Metal 4 GPU wait timed out after ";

/// Classifies a `cxx::Exception` message + the thread-local error kind recorded immediately
/// before the C++ throw into a typed [`MetalError`].
pub(crate) fn classify_metal_error(msg: &str, kind: u32, secs: u64) -> MetalError {
    if kind == 1 && msg.starts_with(GPU_WAIT_TIMEOUT_PREFIX) {
        let parsed = if secs != 0 {
            secs
        } else {
            msg[GPU_WAIT_TIMEOUT_PREFIX.len()..]
                .strip_suffix('s')
                .and_then(|n| n.parse().ok())
                .unwrap_or(0)
        };
        MetalError::GpuWaitTimeout { secs: parsed }
    } else {
        MetalError::Runtime(msg.to_owned())
    }
}

impl From<cxx::Exception> for MetalError {
    fn from(exc: cxx::Exception) -> Self {
        let msg = exc.what().to_owned();
        let kind = raw_gpu::oxil_metal_take_error_kind();
        let secs = if kind == 1 {
            raw_gpu::oxil_metal_take_error_secs()
        } else {
            0
        };
        classify_metal_error(&msg, kind, secs)
    }
}

/// `true` once a confirmed Metal 4 GPU-wait timeout has poisoned the process. While poisoned,
/// every new `OxilCommandStream` constructs with `prefer_metal4 = false` (`queue_m3_`).
#[must_use]
pub fn m4_poisoned() -> bool {
    raw_gpu::oxil_metal_m4_poisoned()
}

/// Whether the stalled submission's `MTLSharedEvent` reached its target value (`true` when no
/// stall is recorded). Tap-buffer quarantine holds buffers until this returns `true`.
#[must_use]
pub fn m4_stall_event_signaled() -> bool {
    raw_gpu::oxil_metal_m4_stall_event_signaled()
}

/// Effective Metal 4 wait/abandon threshold in seconds (default 60; env/config field override).
#[must_use]
pub fn m4_wait_timeout_secs() -> u64 {
    raw_gpu::oxil_metal_m4_wait_timeout_secs()
}

/// Sets the Metal 4 wait/abandon threshold in seconds (clamped to `1..=600` by the engine).
/// Process-global configuration field applied at `oxil-server` startup.
pub fn set_m4_wait_timeout_secs(secs: u64) {
    raw_gpu::oxil_metal_set_m4_wait_timeout_secs(secs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timeout_classification_maps_to_typed_error() {
        let msg = "oxil-metal: Metal 4 GPU wait timed out after 30s";
        let e = classify_metal_error(msg, 1, 30);
        assert!(matches!(e, MetalError::GpuWaitTimeout { secs: 30 }));
        assert!(
            e.to_string().contains("30"),
            "message keeps the elapsed seconds"
        );
        // Seconds are recovered from the message when the kind carries none.
        assert!(matches!(
            classify_metal_error(msg, 1, 0),
            MetalError::GpuWaitTimeout { secs: 30 }
        ));
        // A stale timeout kind must never misclassify an unrelated exception message.
        assert!(matches!(
            classify_metal_error("oxil-metal: boom", 1, 30),
            MetalError::Runtime(_)
        ));
        assert!(matches!(
            classify_metal_error(msg, 0, 0),
            MetalError::Runtime(_)
        ));
    }

    #[test]
    fn poison_flag_demotes_new_streams_to_metal3() {
        let caps = crate::probe_caps();
        let before = raw_gpu::oxil_metal_test_stream_uses_metal4(true);
        raw_gpu::oxil_metal_test_set_m4_poisoned(true);
        let poisoned = m4_poisoned();
        let after = raw_gpu::oxil_metal_test_stream_uses_metal4(true);
        raw_gpu::oxil_metal_test_set_m4_poisoned(false);
        assert!(poisoned, "poison flag must be visible process-wide");
        if caps.has_metal4_queue && caps.has_residency_set {
            assert!(
                before,
                "control: a Metal 4 host must use Metal 4 before poisoning"
            );
        }
        assert!(
            !after,
            "a new OxilCommandStream must construct on queue_m3_ after a confirmed stall"
        );
        assert!(!m4_poisoned(), "test hook resets the poison flag");
    }
}
