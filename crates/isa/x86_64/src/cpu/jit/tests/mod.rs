use super::*;

mod retirement;
mod vsib_compat;

/// Declare that no store to the code of `region` is outstanding, so that it
/// continues behind a serializing instruction.
#[cfg(target_arch = "x86_64")]
fn settle_source(cpu: &mut X86_64Vcpu, region: &JitRegion) {
    cpu.jit_register_source(region);
    cpu.serialize_instructions();
}

#[cfg(target_arch = "aarch64")]
mod aarch64;
#[cfg(target_arch = "x86_64")]
mod ac;
mod address_spaces;
#[cfg(target_arch = "x86_64")]
mod apx_crc32;
#[cfg(target_arch = "x86_64")]
mod apx_group3;
#[cfg(target_arch = "x86_64")]
mod apx_prefix;
#[cfg(target_arch = "x86_64")]
mod atomic;
mod batches;
mod bit_strings;
#[cfg(target_arch = "x86_64")]
mod cache_maintenance;
#[cfg(target_arch = "x86_64")]
mod call;
mod census;
#[cfg(target_arch = "x86_64")]
mod chain;
#[cfg(target_arch = "x86_64")]
mod chained_instructions;
#[cfg(target_arch = "x86_64")]
mod cli;
#[cfg(target_arch = "x86_64")]
mod clts;
#[cfg(target_arch = "x86_64")]
mod cmpccxadd;
mod components_in_use;
mod conversions;
#[cfg(target_arch = "x86_64")]
mod cpuid;
#[cfg(target_arch = "x86_64")]
mod decimal_adjust;
#[cfg(target_arch = "x86_64")]
mod descriptor_table;
#[cfg(target_arch = "x86_64")]
mod enter;
#[cfg(target_arch = "x86_64")]
mod extended_registers;
#[cfg(target_arch = "x86_64")]
mod far_call;
#[cfg(target_arch = "x86_64")]
mod far_jump;
#[cfg(target_arch = "x86_64")]
mod far_pointer_load;
#[cfg(target_arch = "x86_64")]
mod far_return;
#[cfg(target_arch = "x86_64")]
mod far_transfers;
#[cfg(target_arch = "x86_64")]
mod fast_system_transfer;
mod fault_delivery;
mod fault_slices;
#[cfg(target_arch = "x86_64")]
mod fence_alias;
mod flag_images;
#[cfg(target_arch = "x86_64")]
mod fp_estimate;
#[cfg(target_arch = "x86_64")]
mod fsgsbase;
mod fused_and_half;
mod host;
mod hot_loops;
#[cfg(target_arch = "x86_64")]
mod hypercall;
mod interrupt_window;
#[cfg(target_arch = "x86_64")]
mod invlpg;
#[cfg(target_arch = "x86_64")]
mod invpcid;
#[cfg(target_arch = "x86_64")]
mod io;
#[cfg(target_arch = "x86_64")]
mod leave;
mod level_changes;
#[cfg(target_arch = "x86_64")]
mod linked_calls;
#[cfg(target_arch = "x86_64")]
mod linked_mxcsr;
#[cfg(target_arch = "x86_64")]
mod lmsw;
mod masked_bytes;
mod masked_extraction;
#[cfg(target_arch = "x86_64")]
mod memory_exits;
#[cfg(target_arch = "x86_64")]
mod mmx;
#[cfg(target_arch = "x86_64")]
mod mmx_memory_source;
mod mode_changes;
#[cfg(target_arch = "x86_64")]
mod monitor_mwait;
#[cfg(target_arch = "x86_64")]
mod msr;
#[cfg(target_arch = "x86_64")]
mod mxcsr;
#[cfg(target_arch = "x86_64")]
mod narrow_memory;
#[cfg(target_arch = "x86_64")]
mod near_targets;
#[cfg(target_arch = "x86_64")]
mod opmask;
#[cfg(target_arch = "x86_64")]
mod optimized_programs;
mod page_crossings;
mod page_loops;
mod page_rights;
#[cfg(target_arch = "x86_64")]
mod pkru;
#[cfg(target_arch = "x86_64")]
mod planner;
#[cfg(target_arch = "x86_64")]
mod pmc;
#[cfg(target_arch = "x86_64")]
mod pop_segment;
mod port_loops;
mod prefix_fields;
mod privilege_changes;
mod quadratic_estimates;
mod random_kernel;
mod random_operands;
mod random_programs;
mod random_segments;
#[cfg(target_arch = "x86_64")]
mod read_control;
#[cfg(target_arch = "x86_64")]
mod read_debug;
mod refused_accesses;
mod refused_instructions;
#[cfg(target_arch = "x86_64")]
mod regions;
mod register_pairs;
mod repeated_comparisons;
mod repeated_strings;
mod replaced_functions;
#[cfg(target_arch = "x86_64")]
mod reserved_nop;
mod rex2_vector;
#[cfg(target_arch = "x86_64")]
mod save_area;
#[cfg(target_arch = "x86_64")]
mod scalar;
#[cfg(target_arch = "x86_64")]
mod selector;
#[cfg(target_arch = "x86_64")]
mod selector_query;
#[cfg(target_arch = "x86_64")]
mod selector_verify;
mod shared_pages;
#[cfg(target_arch = "x86_64")]
mod smsw;
mod source_changes;
#[cfg(target_arch = "x86_64")]
mod spared_registers;
#[cfg(target_arch = "x86_64")]
mod split_blocks;
#[cfg(target_arch = "x86_64")]
mod sse_sequences;
#[cfg(target_arch = "x86_64")]
mod stack_flags;
#[cfg(target_arch = "x86_64")]
mod staged_memory;
mod state_transfers;
#[cfg(target_arch = "x86_64")]
mod sti;
#[cfg(target_arch = "x86_64")]
mod string_io;
#[cfg(target_arch = "x86_64")]
mod string_operands;
#[cfg(target_arch = "x86_64")]
mod swapgs;
mod system_calls;
mod system_sequences;
#[cfg(target_arch = "x86_64")]
mod tsc;
mod user_page_access;
#[cfg(target_arch = "x86_64")]
mod vector_frames;
#[cfg(target_arch = "x86_64")]
mod vector_memory_inline;
#[cfg(target_arch = "x86_64")]
mod vector_memory_source;
mod virtual_8086;
#[cfg(target_arch = "x86_64")]
mod vsib;
#[cfg(target_arch = "x86_64")]
mod vsib_loops;
#[cfg(target_arch = "x86_64")]
mod vsib_modes;
#[cfg(target_arch = "x86_64")]
mod write_control;
#[cfg(target_arch = "x86_64")]
mod write_debug;
#[cfg(target_arch = "x86_64")]
mod x87_control;
#[cfg(target_arch = "x86_64")]
mod x87_data;
#[cfg(target_arch = "x86_64")]
mod x87_reserved;
