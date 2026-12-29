#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

struct GpuQueueStatsRaw;

// Outcome of one patient Metal 4 completion wait (`OxilCommandStream::wait_and_check_committed`).
enum class M4WaitOutcome : std::uint8_t {
  Signaled,  // the stream's MTLSharedEvent reached the target value
  Failed,    // the commit feedback handler reported a GPU error for this generation
  TimedOut,  // the wait/abandon threshold elapsed without either of the above
};

// Lock-free Metal 4 GPU queue-wait / stall telemetry. Updated only at the single patient wait
// site (`OxilCommandStream::wait_and_check_committed`, `OxilCommandStream::commit`, and the
// `m4_poisoned_` recovery in `OxilCommandStream::begin`) and read lock-free by `/health` through
// `oxil_metal_gpu_queue_stats()`. Every field is an atomic store or RMW; neither path takes a
// mutex, matching the lock-light style of `OxilContext`.
struct GpuQueueTelemetry {
  std::atomic<std::uint64_t> last_wait_secs{0};
  std::atomic<std::uint64_t> max_wait_secs{0};
  std::atomic<std::uint64_t> stalls_total{0};
  std::atomic<std::uint64_t> stalls_survived{0};
  std::atomic<std::uint64_t> wait_timeouts{0};
  std::atomic<std::uint64_t> recoveries{0};
  std::atomic<std::uint64_t> inflight_commits{0};
  std::atomic<std::uint64_t> timeout_cap_secs{0};
  std::atomic<bool> stall_active{false};
  std::atomic<std::int64_t> stall_since_ns{0};
  // Process-wide fail-fast poison: stays `true` for the rest of the process after the first
  // confirmed GPU-wait timeout. `/health`'s `gpu_wait_stalled` reads `stall_active || poisoned`.
  std::atomic<bool> poisoned{false};
};

// C++17 inline function-local static: one instance shared by every translation unit.
inline GpuQueueTelemetry& gpu_queue_telemetry() noexcept {
  static GpuQueueTelemetry telemetry;
  return telemetry;
}

// Default wait/abandon threshold (seconds): the wait that crosses this threshold fails the request
// at the server boundary, quarantines the submission, and demotes new work to Metal 3.
// 60 s gives base 7/8-core M1 Macs plenty of headroom for large cold-prefill commits while still
// failing fast well before an indefinite driver hang (`--m4-wait-timeout-secs` overrides down to 1 s).
inline constexpr std::uint64_t kM4StallWarnSecs = 60ULL;

inline std::int64_t gpu_wait_now_ns() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// A wait is about to be abandoned at the threshold: bump `stalls_total` and arm the live
// `stall_active` / `stall_secs` gauge that `/health` reports while the wait is still blocked.
inline void gpu_queue_note_stall_begin() noexcept {
  auto& t = gpu_queue_telemetry();
  t.stalls_total.fetch_add(1, std::memory_order_relaxed);
  t.stall_since_ns.store(gpu_wait_now_ns(), std::memory_order_relaxed);
  t.stall_active.store(true, std::memory_order_release);
}

// End of one Metal 4 completion wait (`waited_secs` is 0 for an already-signalled event).
// `cap_secs` mirrors the effective wait/abandon threshold so `/health` reports it.
inline void gpu_queue_note_wait_end(
    std::uint64_t waited_secs,
    std::uint64_t cap_secs,
    bool stalled,
    M4WaitOutcome outcome) noexcept {
  auto& t = gpu_queue_telemetry();
  t.timeout_cap_secs.store(cap_secs, std::memory_order_relaxed);
  t.last_wait_secs.store(waited_secs, std::memory_order_relaxed);
  std::uint64_t prev = t.max_wait_secs.load(std::memory_order_relaxed);
  while (waited_secs > prev &&
         !t.max_wait_secs.compare_exchange_weak(
             prev, waited_secs, std::memory_order_relaxed)) {
  }
  if (stalled) {
    if (outcome == M4WaitOutcome::Signaled) {
      t.stalls_survived.fetch_add(1, std::memory_order_relaxed);
    }
    t.stall_active.store(false, std::memory_order_release);
    t.stall_since_ns.store(0, std::memory_order_relaxed);
  }
  if (outcome == M4WaitOutcome::TimedOut) {
    t.wait_timeouts.fetch_add(1, std::memory_order_relaxed);
  }
}

// One Metal 4 command buffer was committed to `queue_m4_` with an unobserved completion.
inline void gpu_queue_note_commit_queued() noexcept {
  gpu_queue_telemetry().inflight_commits.fetch_add(1, std::memory_order_relaxed);
}

// The CPU stopped tracking a committed Metal 4 command buffer (signalled, failed, timed out, or
// drained by `abort()`). Clamped at 0 so a future refactor can never underflow the gauge.
inline void gpu_queue_note_commit_retired() noexcept {
  auto& t = gpu_queue_telemetry();
  std::uint64_t prev = t.inflight_commits.load(std::memory_order_relaxed);
  while (prev > 0ULL &&
         !t.inflight_commits.compare_exchange_weak(
             prev, prev - 1ULL, std::memory_order_relaxed)) {
  }
}

// A poisoned stream re-initialised fresh allocators, rings, and shared event in `begin()`.
inline void gpu_queue_note_recovery() noexcept {
  gpu_queue_telemetry().recoveries.fetch_add(1, std::memory_order_relaxed);
}

// First confirmed GPU wait timeout: poison the process for its remaining lifetime. `gpu_stalled`
// on `/health` stays `true` while poisoned (see `oxil_metal_gpu_queue_stats`).
inline void gpu_queue_note_poisoned() noexcept {
  auto& t = gpu_queue_telemetry();
  if (t.stall_since_ns.load(std::memory_order_relaxed) == 0) {
    t.stall_since_ns.store(gpu_wait_now_ns(), std::memory_order_relaxed);
  }
  t.poisoned.store(true, std::memory_order_release);
}

// Test-only reset so unit tests can verify the no-poison control path in the same process.
inline void gpu_queue_reset_poison_for_test() noexcept {
  auto& t = gpu_queue_telemetry();
  t.poisoned.store(false, std::memory_order_release);
  t.stall_active.store(false, std::memory_order_release);
  t.stall_since_ns.store(0, std::memory_order_relaxed);
}

// Effective Metal 4 wait/abandon threshold (seconds): `oxil_metal_set_m4_wait_timeout_secs` wins,
// else `OXIL_M4_WAIT_TIMEOUT_SECS`, else `kM4StallWarnSecs` (30), clamped to `1..600`.
std::uint64_t gpu_m4_wait_timeout_secs() noexcept;

// Process-wide fail-fast poison flag (set on the first confirmed GPU-wait timeout).
bool oxil_metal_m4_poisoned();
// Effective Metal 4 wait/abandon threshold in seconds (drives `/health.gpu_wait_timeout_secs`).
std::uint64_t oxil_metal_m4_wait_timeout_secs();
// Config field setter: overrides the env/default threshold (clamped to `1..600` seconds).
void oxil_metal_set_m4_wait_timeout_secs(std::uint64_t secs);
// Whether the stalled submission's `MTLSharedEvent` reached its target value (`true` when no
// stall is recorded). Tap quarantine holds backing buffers until this returns `true`.
bool oxil_metal_m4_stall_event_signaled();

// Thread-local typed error classification, set immediately before the timeout throw in
// `wait_and_check_committed` so the Rust `MetalError` conversion does not depend on string parsing.
// `g_oxil_error_kind == 1` means `GpuWaitTimeout` with `g_oxil_error_secs` elapsed.
inline thread_local std::uint32_t g_oxil_error_kind = 0;
inline thread_local std::uint64_t g_oxil_error_secs = 0;

inline void oxil_error_note_gpu_wait_timeout(std::uint64_t secs) noexcept {
  g_oxil_error_kind = 1;
  g_oxil_error_secs = secs;
}

inline std::uint32_t oxil_metal_take_error_kind() noexcept {
  const std::uint32_t kind = g_oxil_error_kind;
  g_oxil_error_kind = 0;
  return kind;
}

inline std::uint64_t oxil_metal_take_error_secs() noexcept {
  const std::uint64_t secs = g_oxil_error_secs;
  g_oxil_error_secs = 0;
  return secs;
}

// Test hooks used by `oxil-metal` lib unit tests (see `src/fail_fast.rs`).
void oxil_metal_test_set_m4_poisoned(bool poisoned);
bool oxil_metal_test_stream_uses_metal4(bool prefer_metal4);

#ifdef __OBJC__
// Patient Metal 4 completion wait (1 s poll cadence, effective threshold cap). Emits one
// `[oxil-metal] warn:` line when the wait crosses the threshold and records the wait in
// `gpu_queue_telemetry()`.
M4WaitOutcome wait_m4_event_tracked(
    id<MTLSharedEvent> ev,
    std::uint64_t target,
    int max_secs,
    const std::atomic<std::uint64_t>* fail_gen) noexcept;
#endif

// Lock-free snapshot for `/health`; `stall_secs` is derived from the steady clock at read time.
GpuQueueStatsRaw oxil_metal_gpu_queue_stats();

// Explicit runtime override for per-commit Metal 4 GPU timing feedback (`--gpu-timing` flag).
void oxil_metal_set_m4_feedback(bool enabled);

}  // namespace oxil::metal
