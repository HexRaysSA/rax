//! Guest memory callbacks of native regions.
//!
//! A helper reports failure when an access faults or when native code must not
//! perform it, such as a store to a code page. The region then exits at that
//! instruction and direct execution owns its faults and side effects.

mod atomic;
mod cmpccxadd;
mod enter;
mod guest_stack;
mod helper_ops;
mod inline_tables;
mod load;
mod pair;
mod save_area;
mod store;
mod string;
mod vector;
#[cfg(test)]
mod watch_tests;

pub(super) use {
    atomic::{rax_jit_mem_atomic_rmw, rax_jit_mem_cas},
    cmpccxadd::rax_jit_cmpccxadd,
    enter::rax_jit_enter,
    guest_stack::GuestStack,
    helper_ops::{rax_jit_cache_control, rax_jit_cmpxchg8b16b, rax_jit_x87_op},
    load::rax_jit_mem_load,
    pair::{rax_jit_pair_load, rax_jit_pair_store},
    save_area::rax_jit_xsave,
    store::rax_jit_mem_store,
    string::rax_jit_string_op,
    vector::{rax_jit_vec_load, rax_jit_vec_store},
};
