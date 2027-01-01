//! Translation of guest code into native regions.

use rax_memory::ordering::{HostOrdering, host_supports_lrcpc};
use rax_smir::abi::aarch64::x86_guest::mxcsr_all_masked;
#[cfg(test)]
use rax_smir::ir::{SmirFunction, ops::OpKind, types::BlockId};
use rax_smir::lift::x86_64::X86LiftMode;
use rax_smir::lower::aarch64::{ResolvedTsoStrategy, X86A64RegionOptions, lower_x86_region};
#[cfg(test)]
use rax_smir::lower::aarch64::{X86A64InstructionClass, X86A64RegionCode};
use rax_smir::optimize::moving_objects::accesses_through;
use rax_smir::runtime::ExecMem;
use rax_smir::runtime::page_changes::ComparedPages;

use super::super::JitRegion;
use super::super::compile::JIT_LIFT_WINDOW;
use super::super::diagnostics::jit_bail_log;
#[cfg(test)]
use super::super::profile::{InsnClass, RegionProfile};
use super::decoded::Decoder;
use super::extensions::Extensions;
use super::graph::{CodeWindow, build_region};
use super::returns;
use super::source::RegionSource;
use crate::cpu::{Result, X86_64Vcpu};

#[cfg(test)]
fn uses_operation(function: &SmirFunction, matches: impl Fn(&OpKind) -> bool) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.ops)
        .any(|op| matches(&op.kind))
}

/// Execution class and refusal of each instruction by guest PC.
#[cfg(test)]
fn profile(
    function: &SmirFunction,
    exits: impl IntoIterator<Item = u64>,
    code: &X86A64RegionCode,
) -> RegionProfile {
    let pc = |id: &BlockId| function.get_block(*id).map(|block| block.guest_pc);
    let classes = code.instructions.iter().filter_map(|(id, class)| {
        let class = match class {
            X86A64InstructionClass::Native => InsnClass::Native,
            X86A64InstructionClass::Helper => InsnClass::Helper,
            X86A64InstructionClass::Callout => InsnClass::Callout,
            X86A64InstructionClass::Exit => InsnClass::Exit,
        };
        Some((pc(id)?, class))
    });
    let classes = exits
        .into_iter()
        .map(|pc| (pc, InsnClass::Exit))
        .chain(classes);
    let refusals = code
        .refusals
        .iter()
        .filter_map(|(id, error)| Some((pc(id)?, error.to_string())));
    RegionProfile::from_classes(classes, refusals)
}

impl X86_64Vcpu {
    /// Compile the region at the current RIP. Returns `None` outside the PC
    /// bounds and if the code is not readable.
    ///
    /// Every region checks its budget on backward edges and behind its calls and
    /// never contains a callee, so the options that select this on other hosts
    /// have no effect.
    pub(in crate::cpu) fn jit_compile_region_with_options(
        &mut self,
        _yield_backward_edges: bool,
        _allow_call: bool,
        snapshot: Option<&[u8]>,
    ) -> Result<Option<JitRegion>> {
        if !returns::are_available() {
            return Ok(None);
        }
        let mode = self.jit_execution_mode();
        let started = self.jit_timer();
        let entry = self.regs.rip;
        let Some((linear, length)) = self.jit_code_window(entry, mode) else {
            return Ok(None);
        };
        let owned;
        let bytes = match snapshot {
            Some(bytes) => &bytes[..bytes.len().min(length)],
            None => {
                let Some(window) = self.jit_read_lift_window(linear, length) else {
                    return Ok(None);
                };
                owned = window;
                &owned
            }
        };
        let extensions = Extensions::of(self);
        let code_limit = self.code_limit();
        let window = CodeWindow {
            entry,
            bytes,
            mode,
            code_limit,
            segmented: self.jit_needs_segmented_addressing(),
            stack_width_16: !self.sregs.cs.l && !self.sregs.ss.db,
            extensions,
        };
        let Some(graph) = build_region(&window) else {
            return Ok(None);
        };
        let base = linear.wrapping_sub(entry);
        let mode32 = mode != X86LiftMode::Mode64;
        let Some(source_pages) =
            JitRegion::collect_source_pages_with_base(&graph.function, base, mode32)
        else {
            return Ok(None);
        };
        let moving = self.jit_take_moving_registers(entry);
        let to_moving_objects = accesses_through(&graph.function, &moving);
        self.jit_host.scattered.add(to_moving_objects);
        let options = X86A64RegionOptions {
            exits: graph.exits,
            callouts: graph.callouts,
            no_memory: !self.jit_mem,
            no_control_transfer: !self.jit_call,
            mode32,
            code_limit: u32::try_from(code_limit)
                .ok()
                .filter(|&limit| limit != u32::MAX),
            apx: extensions.apx,
            tbm: extensions.tbm,
            tso: self.jit_tso_strategy(),
            jump_cache: true,
            exact_fp: !mxcsr_all_masked(self.mxcsr),
            expects_distances: self.jit_host.distances.are_used(),
            recent_pages: true,
            scattered: self.jit_host.scattered.known(),
        };
        let decoder = Decoder::new(self, window.entry, window.bytes);
        let decode = |guest_pc| decoder.address(guest_pc);
        let code = match lower_x86_region(&graph.function, &options, &decode) {
            Ok(code) => code,
            Err(error) => {
                if jit_bail_log() {
                    eprintln!("[JIT-BAIL] lower-err:{error:?} @ {entry:#x}");
                }
                return Ok(None);
            }
        };
        let decoded_calls = decoder.into_calls();
        let Ok(exec) = ExecMem::new(&code.code) else {
            return Ok(None);
        };
        if let (Some(started), Some(stats)) = (started, &mut self.jit_host.stats) {
            stats.count_region(code.instructions.len(), code.code.len(), started.elapsed());
        }
        Ok(Some(JitRegion {
            exec,
            entry_offset: code.entry_offset,
            chain_offset: code.chain_offset,
            source_frames: self.jit_source_frames(&source_pages),
            source: RegionSource::collect(&graph.function, base, mode32, &source_pages),
            source_pages,
            end_rip: JitRegion::end_of_code(&graph.function, entry),
            code_limit,
            max_slice_insns: Some(u64::from(code.max_slice_instructions)),
            exec_valid_gen: Default::default(),
            exec_valid_cr3: Default::default(),
            exec_valid_ctx: Default::default(),
            marked_code_epoch: Default::default(),
            #[cfg(test)]
            uses_timestamp: uses_operation(&graph.function, |op| {
                matches!(
                    op,
                    OpKind::X86ReadTsc(..)
                        | OpKind::X86ReadPmc(..)
                        | OpKind::X86Msr(..)
                        | OpKind::X86Random { .. }
                )
            }),
            #[cfg(test)]
            uses_io: uses_operation(&graph.function, |op| {
                matches!(op, OpKind::IoIn { .. } | OpKind::IoOut { .. })
            }),
            #[cfg(test)]
            profile: profile(&graph.function, options.exits.into_values(), &code),
            compared_pages: ComparedPages::new(code.compared_pages, code.instructions.len() as u64),
            _helper_ops: code.helper_ops,
            _decoded_calls: decoded_calls,
        }))
    }

    /// Bits 2 to 6 and 52 to 63 of the region key: the policy that native code
    /// contains, and the extensions and registers of the CPU. CR3 uses the bits
    /// in between.
    pub(in crate::cpu) fn jit_policy_tag(&self) -> u64 {
        // If the hardware orders the accesses of the thread, only the comparisons of
        // strings have different code.
        let ordering = match self.mmu.host_ordering() {
            HostOrdering::Relaxed => 0,
            HostOrdering::AcquireRelease => 1,
            HostOrdering::Barriers => 2,
            HostOrdering::HardwareTso => 3,
        };
        (u64::from(self.jit_mem) << 2)
            | (u64::from(self.jit_call) << 3)
            | (ordering << 4)
            | (u64::from(mxcsr_all_masked(self.mxcsr)) << 6)
            | (Extensions::of(self).key() << 52)
    }

    fn jit_tso_strategy(&self) -> ResolvedTsoStrategy {
        match self.mmu.host_ordering() {
            HostOrdering::Relaxed => ResolvedTsoStrategy::Relaxed,
            HostOrdering::HardwareTso => ResolvedTsoStrategy::HardwareAppleTso,
            HostOrdering::AcquireRelease if host_supports_lrcpc() => {
                ResolvedTsoStrategy::SoftwareLrcpc
            }
            HostOrdering::AcquireRelease | HostOrdering::Barriers => {
                ResolvedTsoStrategy::SoftwareDmb
            }
        }
    }

    /// Linear address of `entry` and the length of the code window there. It does
    /// not contain the place where the instruction pointer or the linear address
    /// wraps.
    fn jit_code_window(&self, entry: u64, mode: X86LiftMode) -> Option<(u64, usize)> {
        let mut length = JIT_LIFT_WINDOW as u64;
        let mut linear = entry;
        if mode != X86LiftMode::Mode64 {
            linear = self.segment_linear(self.sregs.cs.base, entry);
            length = length
                .min((1u64 << 32).saturating_sub(linear))
                .min((self.code_limit() + 1).saturating_sub(entry));
        }
        if let Some((low, high)) = self.jit_pc_bounds {
            if !(low..high).contains(&entry) {
                return None;
            }
            length = length.min(high - entry);
        }
        (length != 0).then_some((linear, length as usize))
    }
}
