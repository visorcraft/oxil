//! `cxx` FFI bridge for the lock-free Metal 4 GPU queue-wait / stall telemetry and the narrow
//! fail-fast controls (wait threshold config, poison flag, typed error kind, quarantine probes).

#[allow(unsafe_code, missing_docs, clippy::similar_names)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_gpu {
    struct GpuQueueStatsRaw {
        last_wait_secs: u64,
        max_wait_secs: u64,
        stalls_total: u64,
        stalls_survived: u64,
        wait_timeouts: u64,
        recoveries: u64,
        inflight_commits: u64,
        timeout_cap_secs: u64,
        stall_secs: u64,
        stall_active: bool,
    }

    unsafe extern "C++" {
        include!("oxil_gpu_telemetry.hpp");

        fn oxil_metal_gpu_queue_stats() -> GpuQueueStatsRaw;
        fn oxil_metal_set_m4_feedback(enabled: bool);
        fn oxil_metal_m4_poisoned() -> bool;
        fn oxil_metal_m4_wait_timeout_secs() -> u64;
        fn oxil_metal_set_m4_wait_timeout_secs(secs: u64);
        fn oxil_metal_m4_stall_event_signaled() -> bool;
        fn oxil_metal_take_error_kind() -> u32;
        fn oxil_metal_take_error_secs() -> u64;
        // Test-only hooks: called by `fail_fast::tests`, never from the server hot path.
        #[allow(dead_code)]
        fn oxil_metal_test_set_m4_poisoned(poisoned: bool);
        #[allow(dead_code)]
        fn oxil_metal_test_stream_uses_metal4(prefer_metal4: bool) -> bool;
    }
}
