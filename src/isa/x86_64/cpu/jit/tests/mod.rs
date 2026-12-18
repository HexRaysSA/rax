use super::*;

mod retirement;
mod vsib_compat;

#[cfg(target_arch = "x86_64")]
mod ac;
#[cfg(target_arch = "x86_64")]
mod apx_crc32;
#[cfg(target_arch = "x86_64")]
mod apx_group3;
#[cfg(target_arch = "x86_64")]
mod apx_prefix;
#[cfg(target_arch = "x86_64")]
mod cache_maintenance;
#[cfg(target_arch = "x86_64")]
mod call;
#[cfg(target_arch = "x86_64")]
mod cli;
#[cfg(target_arch = "x86_64")]
mod clts;
#[cfg(target_arch = "x86_64")]
mod cmpccxadd;
#[cfg(target_arch = "x86_64")]
mod cpuid;
#[cfg(target_arch = "x86_64")]
mod descriptor_table;
#[cfg(target_arch = "x86_64")]
mod enter;
#[cfg(target_arch = "x86_64")]
mod far_call;
#[cfg(target_arch = "x86_64")]
mod far_jump;
#[cfg(target_arch = "x86_64")]
mod far_pointer_load;
#[cfg(target_arch = "x86_64")]
mod far_return;
#[cfg(target_arch = "x86_64")]
mod fast_system_transfer;
#[cfg(target_arch = "x86_64")]
mod fence_alias;
#[cfg(target_arch = "x86_64")]
mod fp_estimate;
#[cfg(target_arch = "x86_64")]
mod fsgsbase;
#[cfg(target_arch = "x86_64")]
mod hypercall;
#[cfg(target_arch = "x86_64")]
mod invlpg;
#[cfg(target_arch = "x86_64")]
mod invpcid;
#[cfg(target_arch = "x86_64")]
mod io;
#[cfg(target_arch = "x86_64")]
mod leave;
#[cfg(target_arch = "x86_64")]
mod lmsw;
#[cfg(target_arch = "x86_64")]
mod mmx;
#[cfg(target_arch = "x86_64")]
mod mmx_memory_source;
#[cfg(target_arch = "x86_64")]
mod monitor_mwait;
#[cfg(target_arch = "x86_64")]
mod msr;
#[cfg(target_arch = "x86_64")]
mod mxcsr;
#[cfg(target_arch = "x86_64")]
mod opmask;
#[cfg(target_arch = "x86_64")]
mod pkru;
#[cfg(target_arch = "x86_64")]
mod pmc;
#[cfg(target_arch = "x86_64")]
mod pop_segment;
#[cfg(target_arch = "x86_64")]
mod read_control;
#[cfg(target_arch = "x86_64")]
mod read_debug;
#[cfg(target_arch = "x86_64")]
mod regions;
#[cfg(target_arch = "x86_64")]
mod reserved_nop;
#[cfg(target_arch = "x86_64")]
mod scalar;
#[cfg(target_arch = "x86_64")]
mod selector;
#[cfg(target_arch = "x86_64")]
mod selector_query;
#[cfg(target_arch = "x86_64")]
mod selector_verify;
#[cfg(target_arch = "x86_64")]
mod smsw;
#[cfg(target_arch = "x86_64")]
mod stack_flags;
#[cfg(target_arch = "x86_64")]
mod sti;
#[cfg(target_arch = "x86_64")]
mod string_io;
#[cfg(target_arch = "x86_64")]
mod swapgs;
#[cfg(target_arch = "x86_64")]
mod tsc;
#[cfg(target_arch = "x86_64")]
mod vector_memory_source;
#[cfg(target_arch = "x86_64")]
mod vsib;
#[cfg(target_arch = "x86_64")]
mod write_control;
#[cfg(target_arch = "x86_64")]
mod write_debug;
#[cfg(target_arch = "x86_64")]
mod x87_control;
#[cfg(target_arch = "x86_64")]
mod x87_reserved;
