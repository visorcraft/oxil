#include "oxil_gpu_telemetry.hpp"
#include "oxil_perf_diag.hpp"

#include "oxil-metal/src/ffi_gpu.rs.h"

#include "oxil_context.hpp"
#include "oxil_encoder.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace oxil::metal {

namespace {

// 0 = unset (resolve `OXIL_M4_WAIT_TIMEOUT_SECS` / default once).
std::atomic<std::uint64_t> g_m4_wait_secs_override{0};

std::uint64_t clamp_wait_secs(long raw) noexcept {
  return static_cast<std::uint64_t>(std::clamp(raw, 1L, 600L));
}

}  // namespace

std::uint64_t gpu_m4_wait_timeout_secs() noexcept {
  const std::uint64_t override_secs = g_m4_wait_secs_override.load(std::memory_order_relaxed);
  if (override_secs > 0ULL) return override_secs;
  static const std::uint64_t secs = []() {
    const char* s = std::getenv("OXIL_M4_WAIT_TIMEOUT_SECS");
    const long raw = (s && s[0]) ? std::strtol(s, nullptr, 10)
                                 : static_cast<long>(kM4StallWarnSecs);
    return clamp_wait_secs(raw);
  }();
  return secs;
}

std::uint64_t oxil_metal_m4_wait_timeout_secs() { return gpu_m4_wait_timeout_secs(); }

void oxil_metal_set_m4_wait_timeout_secs(std::uint64_t secs) {
  const std::uint64_t clamped = clamp_wait_secs(static_cast<long>(std::min<std::uint64_t>(secs, 600ULL)));
  g_m4_wait_secs_override.store(clamped, std::memory_order_relaxed);
  gpu_queue_telemetry().timeout_cap_secs.store(clamped, std::memory_order_relaxed);
}

bool oxil_metal_m4_poisoned() { return OxilContext::instance().m4_poisoned(); }

bool oxil_metal_m4_stall_event_signaled() {
  return OxilContext::instance().m4_stall_event_signaled();
}

void oxil_metal_test_set_m4_poisoned(bool poisoned) {
  if (poisoned) {
    OxilContext::instance().note_m4_poisoned();
  } else {
    OxilContext::instance().reset_m4_poison_for_test();
    gpu_queue_reset_poison_for_test();
  }
}

bool oxil_metal_test_stream_uses_metal4(bool prefer_metal4) {
  @autoreleasepool {
    OxilCommandStream stream(prefer_metal4, /*attach_weights=*/false);
    return stream.using_metal4();
  }
}

M4WaitOutcome wait_m4_event_tracked(
    id<MTLSharedEvent> ev,
    std::uint64_t target,
    int max_secs,
    const std::atomic<std::uint64_t>* fail_gen) noexcept {
  const auto start = std::chrono::steady_clock::now();
  bool done = (ev.signaledValue >= target);
  bool failed = fail_gen && fail_gen->load(std::memory_order_acquire) >= target;
  bool stalled = false;
  for (int sec = 0; !done && !failed && sec < max_secs; ++sec) {
    [ev waitUntilSignaledValue:target timeoutMS:1000];
    done = (ev.signaledValue >= target);
    failed = fail_gen && fail_gen->load(std::memory_order_acquire) >= target;
    if (!done && !failed && sec == max_secs - 1) {
      stalled = true;
      gpu_queue_note_stall_begin();
    }
  }
  const auto waited = std::chrono::duration_cast<std::chrono::seconds>(
      std::chrono::steady_clock::now() - start);
  const M4WaitOutcome outcome = failed ? M4WaitOutcome::Failed
      : (done ? M4WaitOutcome::Signaled : M4WaitOutcome::TimedOut);
  if (outcome == M4WaitOutcome::TimedOut) {
    // One log line in the existing `[oxil-metal] warn:` style: the request fails at the server
    // boundary, the dead submission is quarantined, and new work is demoted to Metal 3.
    std::fprintf(stderr,
        "[oxil-metal] warn: Metal 4 GPU wait exceeded %ds; abandoning request and demoting new streams to Metal 3\n",
        max_secs);
  }
  gpu_queue_note_wait_end(
      static_cast<std::uint64_t>(waited.count()),
      static_cast<std::uint64_t>(max_secs),
      stalled,
      outcome);
  return outcome;
}

GpuQueueStatsRaw oxil_metal_gpu_queue_stats() {
  auto& t = gpu_queue_telemetry();
  GpuQueueStatsRaw out{};
  out.last_wait_secs = t.last_wait_secs.load(std::memory_order_relaxed);
  out.max_wait_secs = t.max_wait_secs.load(std::memory_order_relaxed);
  out.stalls_total = t.stalls_total.load(std::memory_order_relaxed);
  out.stalls_survived = t.stalls_survived.load(std::memory_order_relaxed);
  out.wait_timeouts = t.wait_timeouts.load(std::memory_order_relaxed);
  out.recoveries = t.recoveries.load(std::memory_order_relaxed);
  out.inflight_commits = t.inflight_commits.load(std::memory_order_relaxed);
  out.timeout_cap_secs = t.timeout_cap_secs.load(std::memory_order_relaxed);
  // `gpu_stalled` stays true while the process is poisoned: there is still an unobserved
  // submission on the queue even though no CPU thread is blocked in the wait any more.
  out.stall_active = t.stall_active.load(std::memory_order_acquire) ||
      t.poisoned.load(std::memory_order_acquire);
  out.stall_secs = 0ULL;
  if (out.stall_active) {
    const std::int64_t since = t.stall_since_ns.load(std::memory_order_relaxed);
    const std::int64_t now = gpu_wait_now_ns();
    if (since > 0 && now > since) {
      out.stall_secs = static_cast<std::uint64_t>((now - since) / 1000000000LL);
    }
  }
  return out;
}

void oxil_metal_set_m4_feedback(bool enabled) {
  OxilPerfCounters::instance().set_m4_feedback_override(enabled ? 1 : -1);
}

}  // namespace oxil::metal
