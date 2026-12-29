//! Rust-side buffer quarantine for the stalled Metal 4 submission.
//!
//! Lifetime rule: once a GPU-wait timeout has poisoned the process, any MLX `Tensor` whose
//! backing `MTLBuffer` may still be referenced by the dead submission must never return to MLX's
//! allocator pool. [`QuarantinedTensor`] parks such a tensor in a leak list while `m4_poisoned()`
//! holds and the stalled `MTLSharedEvent` has not reached its target; once the event signals, the
//! parked tensors are released and normal drops resume. `Tensor` is `!Send`, so parking is
//! thread-local; a thread exiting while still poisoned leaks its parked tensors instead of
//! returning them to MLX.

use std::cell::RefCell;

use oxil_backend::Tensor;
use oxil_backend::oxil_metal;

use crate::ModelError;

/// Parked tensors for this thread. At thread exit, any tensor still quarantined is leaked (its
/// `MTLBuffer` never returns to MLX's pool) rather than dropped while the submission is dead.
struct Parked(Vec<Tensor>);

impl Parked {
    fn clear(&mut self) {
        self.0.clear();
    }
}

impl Drop for Parked {
    fn drop(&mut self) {
        if oxil_metal::m4_poisoned() && !oxil_metal::m4_stall_event_signaled() {
            for tensor in self.0.drain(..) {
                std::mem::forget(tensor);
            }
        }
    }
}

thread_local! {
    static PARKED: RefCell<Parked> = const { RefCell::new(Parked(Vec::new())) };
}

/// Releases tensors parked by earlier poisoned drops once the stalled submission has completed.
fn release_signaled() {
    if !oxil_metal::m4_stall_event_signaled() {
        return;
    }
    let _ = PARKED.try_with(|parked| {
        if let Ok(mut parked) = parked.try_borrow_mut() {
            parked.clear();
        }
    });
}

/// Syncs the Direct Metal commit stream before reusing scratch taps; fails fast with
/// [`ModelError::GpuStall`] while the process is poisoned (the dead submission may still own
/// the buffers).
pub(super) fn sync_for_taps() -> Result<(), ModelError> {
    if oxil_metal::m4_poisoned() {
        return Err(ModelError::GpuStall {
            secs: oxil_metal::m4_wait_timeout_secs(),
        });
    }
    oxil_metal::qwen4_sync().map_err(ModelError::from)?;
    oxil_metal::clear_transient_residency();
    Ok(())
}

/// A `Tensor` whose backing `MTLBuffer` must not return to MLX's pool while the Metal 4 queue is
/// poisoned and the stalled submission is unobserved.
pub(super) struct QuarantinedTensor(Option<Tensor>);

impl QuarantinedTensor {
    pub(super) fn new(tensor: Tensor) -> Self {
        Self(Some(tensor))
    }

    /// Hands the tensor back to the caller (only valid once the stall has cleared or never
    /// happened); `None` means the tensor was already released.
    pub(super) fn into_inner(mut self) -> Option<Tensor> {
        self.0.take()
    }
}

impl Drop for QuarantinedTensor {
    fn drop(&mut self) {
        let Some(tensor) = self.0.take() else {
            return;
        };
        release_signaled();
        if !oxil_metal::m4_poisoned() || oxil_metal::m4_stall_event_signaled() {
            return;
        }
        // Park for this thread: while the dead submission is unobserved the MTLBuffer must not
        // return to MLX's allocator pool (a later `release_signaled` clears the list).
        let mut slot = Some(tensor);
        let _ = PARKED.try_with(|parked| {
            if let Ok(mut parked) = parked.try_borrow_mut()
                && let Some(tensor) = slot.take()
            {
                parked.0.push(tensor);
            }
        });
        if let Some(tensor) = slot {
            // Thread-local unavailable (being destroyed) or borrowed: leak instead of freeing.
            std::mem::forget(tensor);
        }
    }
}
