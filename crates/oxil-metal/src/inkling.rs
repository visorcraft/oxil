//! Direct Metal Inkling 2 decode attention slice (`OxilCommandStream`, Apple7/8 Metal 3.1).

use crate::ffi_inkling::raw_inkling;

/// Returns whether the direct Metal Inkling attention slice is enabled on this host.
#[must_use]
pub fn direct_enabled() -> bool {
    raw_inkling::oxil_metal_inkling_direct_enabled()
}

/// Monotonic count of direct Inkling attention dispatches (diagnostics / benchmark activation).
#[must_use]
pub fn direct_steps() -> u64 {
    raw_inkling::oxil_metal_inkling_direct_steps()
}
