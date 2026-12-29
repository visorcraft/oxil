//! `cxx` bridge for the direct Metal Inkling 2 attention slice.

#[allow(unsafe_code, missing_docs)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_inkling {
    unsafe extern "C++" {
        include!("oxil_inkling_api.hpp");

        fn oxil_metal_inkling_direct_enabled() -> bool;
        fn oxil_metal_inkling_direct_steps() -> u64;
    }
}
