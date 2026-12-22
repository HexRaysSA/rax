//! Guest memory callbacks of native regions.
//!
//! A helper reports failure when an access faults or when native code must not
//! perform it, such as a store to a code page. The region then exits at that
//! instruction and direct execution owns its faults and side effects.

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod atomic;
#[cfg(target_arch = "x86_64")]
mod cmpccxadd;
#[cfg(target_arch = "x86_64")]
mod enter;
#[cfg(target_arch = "x86_64")]
mod helper_ops;
#[cfg(target_arch = "x86_64")]
mod load;
#[cfg(target_arch = "x86_64")]
mod pair;
#[cfg(target_arch = "x86_64")]
mod store;
#[cfg(target_arch = "x86_64")]
mod string;
#[cfg(target_arch = "x86_64")]
mod vector;

#[cfg(target_arch = "aarch64")]
pub(super) use aarch64::{rax_x86_a64_mem_load, rax_x86_a64_mem_store};
#[cfg(target_arch = "x86_64")]
pub(super) use {
    atomic::{rax_jit_mem_atomic_rmw, rax_jit_mem_cas},
    cmpccxadd::rax_jit_cmpccxadd,
    enter::rax_jit_enter,
    helper_ops::{rax_jit_cache_control, rax_jit_cmpxchg8b16b, rax_jit_x87_op, rax_jit_xsave},
    load::rax_jit_mem_load,
    pair::{rax_jit_pair_load, rax_jit_pair_store},
    store::rax_jit_mem_store,
    string::rax_jit_string_op,
    vector::{rax_jit_vec_load, rax_jit_vec_store},
};
