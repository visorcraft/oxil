//! Narrow fail-fast: typed GPU-wait timeout throw, process-lifetime Metal 4 quarantine, and the
//! completion wait that never re-enters a poisoned stream (`OxilCommandStream`).
//!
//! Maintainer lifetime rules honoured here:
//!   1. A dead submission's `MTL4CommandBuffer` / `MTL4CommandAllocator`s / uniform rings /
//!      `MTLSharedEvent` are moved into `OxilContext`'s process-lifetime quarantine vector
//!      (`retired_m4_`) and never released or reset while the process lives.
//!   2. Once a wait times out the process is poisoned (`OxilContext::m4_poisoned()`): this stream
//!      never waits again, and `begin()` demotes it (and every new stream is constructed) on
//!      `queue_m3_`; transient residency sets are left untouched.
//!   3. The stalled stream's `MTLSharedEvent` + target value are recorded so Rust tap-buffer
//!      quarantine can hold backing buffers until `signaledValue >= target`.

#include "oxil_encoder.hpp"
#include "oxil_feedback_state.hpp"
#include "oxil_gpu_telemetry.hpp"
#include "oxil_perf_diag.hpp"

#include <time.h>

#include <mutex>
#include <stdexcept>
#include <string>

namespace oxil::metal {

void OxilCommandStream::retire_m4_resources() {
#if OXIL_HAS_METAL4_SDK
  if (@available(macOS 26.0, *)) {
    OxilContext::RetiredM4Submission retired;
    retired.cb = cb_m4_;
    retired.alloc0 = alloc_m4_[0];
    retired.alloc1 = alloc_m4_[1];
    retired.ring0 = uniform_ring_[0];
    retired.ring1 = uniform_ring_[1];
    retired.event = event_m4_;
    retired.arg_table = arg_table_;
    retired.fb_handler = fb_handler_m4_;
    if (fb_m4_) retired.feedback_state = std::static_pointer_cast<void>(fb_m4_);
    if (retired.cb || retired.alloc0 || retired.alloc1 || retired.ring0 || retired.ring1 ||
        retired.event || retired.arg_table || retired.fb_handler) {
      // Quarantine law: never ARC-release (or reset) handles a dead submission may still reference.
      OxilContext::instance().retire_m4_resources(std::move(retired));
    }
    cb_m4_ = nil;
    alloc_m4_[0] = nil;
    alloc_m4_[1] = nil;
    uniform_ring_[0] = nil;
    uniform_ring_[1] = nil;
    event_m4_ = nil;
    arg_table_ = nil;
    fb_handler_m4_ = nil;
    fb_m4_.reset();
    event_val_ = 0;
    uniform_cursor_ = 0;
  }
#endif
}

void OxilCommandStream::wait_and_check_committed() {
  if (!committed_pending_) return;
  const std::uint64_t t0_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
  if (use_m4_) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
      auto& ctx = OxilContext::instance();
      if (m4_poisoned_ || ctx.m4_poisoned()) {
        // Lifetime law: a poisoned stream (or any Metal 4 stream after the process is poisoned)
        // never waits again; the submission stays quarantined and tracking is dropped.
        committed_pending_ = false;
        gpu_queue_note_commit_retired();
        return;
      }
      const std::uint64_t target = event_val_;
      const int max_secs = static_cast<int>(gpu_m4_wait_timeout_secs());
      const M4WaitOutcome outcome = wait_m4_event_tracked(
          event_m4_, target, max_secs, fb_m4_ ? &fb_m4_->fail_gen : nullptr);
      const bool done = (outcome == M4WaitOutcome::Signaled);
      const bool failed = (outcome == M4WaitOutcome::Failed);
      committed_pending_ = false;
      gpu_queue_note_commit_retired();
      if (fb_m4_) {
        const double gm = fb_m4_->gpu_ms.load(std::memory_order_acquire);
        if (gm > 0.0) last_gpu_ms_ = gm;
      }
      if (failed || (fb_m4_ && fb_m4_->fail_gen.load(std::memory_order_acquire) >= target)) {
        std::string msg;
        { std::lock_guard<std::mutex> lk(fb_m4_->mu); msg = fb_m4_->err_msg; }
        m4_poisoned_ = true;
        throw std::runtime_error("oxil-metal Metal 4 command buffer failed: " + msg);
      }
      if (!done) {
        // Confirmed stall at the wait/abandon threshold: poison the process (new streams take
        // `queue_m3_`), record the stalled event for tap quarantine, and throw the typed timeout
        // that Rust maps to `MetalError::GpuWaitTimeout`.
        m4_poisoned_ = true;
        ctx.note_m4_stall(event_m4_, target);
        oxil_error_note_gpu_wait_timeout(static_cast<std::uint64_t>(max_secs));
        throw std::runtime_error(
            "oxil-metal: Metal 4 GPU wait timed out after " + std::to_string(max_secs) + "s");
      }
      OxilPerfCounters::instance().record_cb(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0_ns, 0.0);
      return;
    }
#endif
  }
  if (cb_m3_) {
    [cb_m3_ waitUntilCompleted];
    const CFTimeInterval gs = cb_m3_.GPUStartTime, ge = cb_m3_.GPUEndTime;
    last_gpu_ms_ = (ge > gs) ? ((ge - gs) * 1000.0) : 0.0;
    const MTLCommandBufferStatus st = cb_m3_.status;
    std::string msg;
    if (st == MTLCommandBufferStatusError) {
      msg = cb_m3_.error.localizedDescription.UTF8String
          ? cb_m3_.error.localizedDescription.UTF8String
          : "unknown Metal GPU error";
    }
    cb_m3_ = nil;
    committed_pending_ = false;
    OxilPerfCounters::instance().record_cb(
        clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0_ns, last_gpu_ms_);
    if (st == MTLCommandBufferStatusError) {
      throw std::runtime_error("oxil-metal command buffer failed: " + msg);
    }
  } else {
    committed_pending_ = false;
  }
}

}  // namespace oxil::metal
