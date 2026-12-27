//! Table through which near returns find the code behind their calls.
//!
//! A processor predicts that a host return goes behind the last host call. Native
//! code therefore makes a host call for each guest call and leaves an entry with
//! the return address and the code behind the call. The near return of the callee
//! compares its target with this entry. Without a match it searches the region
//! like any other transfer.

use std::collections::HashMap;
use std::sync::OnceLock;

use rax_smir::abi::aarch64::x86_guest::X86A64ReturnEntry;
use rax_smir::ir::SmirFunction;
use rax_smir::ir::types::{BlockId, FunctionId};
use rax_smir::lower::aarch64::{X86A64RegionOptions, lower_x86_region};
use rax_smir::runtime::ExecMem;

const TABLE_SIZE: usize = X86A64ReturnEntry::TABLE_SIZE;

/// Guest PC of unused entries. A program can return to every address, so their
/// code has to be right for it.
const UNUSED_PC: u64 = 0;

/// A region that has no instructions and ends in front of [`UNUSED_PC`].
struct UnusedReturn {
    /// Keeps the code alive.
    _code: ExecMem,
    /// Where it expects control from any region.
    host_address: u64,
}

/// The entry without a call, or `None` without memory for its code. No region may
/// run then.
fn unused_return() -> Option<X86A64ReturnEntry> {
    static UNUSED: OnceLock<Option<UnusedReturn>> = OnceLock::new();
    let unused = UNUSED
        .get_or_init(|| {
            let entry = BlockId(0);
            let mut function = SmirFunction::new(FunctionId(0), entry, UNUSED_PC);
            function.attrs.x86_instruction_retirement = true;
            let options = X86A64RegionOptions {
                exits: HashMap::from([(entry, UNUSED_PC)]),
                jump_cache: true,
                ..Default::default()
            };
            let region = lower_x86_region(&function, &options, &|_| None).ok()?;
            let code = ExecMem::new(&region.code).ok()?;
            Some(UnusedReturn {
                host_address: code.mapping_bounds().0 as u64 + region.chain_offset as u64,
                _code: code,
            })
        })
        .as_ref()?;
    Some(X86A64ReturnEntry {
        guest_pc: UNUSED_PC,
        host_address: unused.host_address,
    })
}

/// Whether a [`ReturnTable`] can have entries.
pub(super) fn are_available() -> bool {
    unused_return().is_some()
}

/// The entries of calls, which only native code writes. They are valid as long as
/// the regions with the calls are.
pub(super) struct ReturnTable(Box<[X86A64ReturnEntry; TABLE_SIZE]>);

impl ReturnTable {
    /// A table without entries. Only code that exists if [`are_available`] holds
    /// uses it.
    pub(super) fn new() -> Self {
        let unused = unused_return().unwrap_or(X86A64ReturnEntry {
            guest_pc: UNUSED_PC,
            host_address: 0,
        });
        Self(Box::new([unused; TABLE_SIZE]))
    }

    /// Drop all entries.
    pub(super) fn clear(&mut self) {
        if let Some(unused) = unused_return() {
            self.0.fill(unused);
        }
    }

    /// Address for `X86A64ExtState::return_table`.
    pub(super) fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }

    /// Leave an entry like native code does.
    #[cfg(test)]
    pub(super) fn set_for_test(&mut self, index: usize, guest_pc: u64) {
        self.0[index].guest_pc = guest_pc;
    }

    #[cfg(test)]
    pub(super) fn are_unused(&self) -> bool {
        self.0.iter().all(|entry| entry.guest_pc == UNUSED_PC)
    }
}
