//! Instructions without a native form, decoded when their region is compiled.
//!
//! Native code passes one of them to its callout, which runs the handler of the
//! instruction without fetching and decoding it again. This is as correct as
//! native code itself: the region ends or is dropped when its code or mode
//! changes.

use std::cell::RefCell;

use crate::cpu::{DecodeCacheEntry, MAX_INSN_LEN, X86_64Vcpu};

/// What an instruction concerns besides general-purpose registers, flags and
/// memory.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Scope {
    /// Nothing that native code keeps in registers or relies on, except address
    /// translations.
    General,
    /// Any state of the CPU.
    Everything,
}

/// Instruction that native code hands to the runtime.
#[derive(Debug)]
pub(in crate::cpu) struct DecodedCall {
    pub(super) instruction: DecodeCacheEntry,
    #[cfg(target_arch = "aarch64")]
    pub(super) scope: Scope,
}

impl DecodedCall {
    fn new(instruction: DecodeCacheEntry) -> Self {
        Self {
            #[cfg(target_arch = "aarch64")]
            scope: scope(&instruction),
            instruction,
        }
    }
}

#[cfg(test)]
impl super::JitRegion {
    /// Whether the instruction at `pc` runs in the handler of the interpreter.
    pub(in crate::cpu::jit) fn runs_handler_at(&self, pc: u64) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self.profile.region_ends.contains(&pc) {
            return true;
        }
        self._decoded_calls
            .iter()
            .any(|call| call.instruction.rip == pc)
    }
}

#[cfg(target_arch = "aarch64")]
fn scope(instruction: &DecodeCacheEntry) -> Scope {
    let from_opcode = &instruction.bytes[instruction.cursor..instruction.bytes_len];
    let is_general = match *from_opcode {
        // SLDT, STR, VERR and VERW.
        [0x0F, 0x00, modrm, ..] => matches!(modrm >> 3 & 7, 0 | 1 | 4 | 5),
        [0x0F, 0x01, modrm, ..] => match (modrm >> 6, modrm >> 3 & 7) {
            // SGDT, SIDT, SMSW and INVLPG.
            (0..=2, 0 | 1 | 4 | 7) | (3, 4) => true,
            // XGETBV and RDTSCP.
            _ => matches!(modrm, 0xD0 | 0xF9),
        },
        // LAR, LSL, MOV from control and debug registers, RDTSC, RDMSR, RDPMC and
        // CPUID.
        [0x0F, 0x02 | 0x03 | 0x20 | 0x21 | 0x31..=0x33 | 0xA2, ..] => true,
        _ => false,
    };
    if is_general {
        Scope::General
    } else {
        Scope::Everything
    }
}

/// The decoded instructions of a region under construction.
pub(super) struct Decoder<'a> {
    cpu: &'a X86_64Vcpu,
    /// Guest PC of the first one of `bytes`.
    entry: u64,
    bytes: &'a [u8],
    // Native code has the addresses of the elements.
    calls: RefCell<Vec<Box<DecodedCall>>>,
}

impl<'a> Decoder<'a> {
    pub(super) fn new(cpu: &'a X86_64Vcpu, entry: u64, bytes: &'a [u8]) -> Self {
        Self {
            cpu,
            entry,
            bytes,
            calls: RefCell::default(),
        }
    }

    /// Address of the [`DecodedCall`] for the instruction at `guest_pc`, or
    /// `None` if only the interpreter can fetch it: the end of the window may
    /// hide a part of the instruction.
    pub(super) fn address(&self, guest_pc: u64) -> Option<u64> {
        let mut calls = self.calls.borrow_mut();
        let known = calls
            .iter()
            .position(|call| call.instruction.rip == guest_pc);
        let index = match known {
            Some(index) => index,
            None => {
                let instruction = self.decode(guest_pc)?;
                calls.push(Box::new(DecodedCall::new(instruction)));
                calls.len() - 1
            }
        };
        Some(&raw const *calls[index] as u64)
    }

    fn decode(&self, guest_pc: u64) -> Option<DecodeCacheEntry> {
        let offset = usize::try_from(guest_pc.checked_sub(self.entry)?).ok()?;
        let bytes = self.bytes.get(offset..)?;
        if bytes.len() < MAX_INSN_LEN {
            return None;
        }
        self.cpu.decode_ahead(guest_pc, bytes)
    }

    /// Whether the chain executes the instruction at `guest_pc` behind a region
    /// that ends in front of it.
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(super) fn runs_between_regions(&self, guest_pc: u64) -> bool {
        self.decode(guest_pc)
            .is_some_and(|instruction| super::region_end::runs_between_regions(&instruction))
    }

    /// The instructions, which must live as long as the code of the region.
    pub(super) fn into_calls(self) -> Vec<Box<DecodedCall>> {
        self.calls.into_inner()
    }
}
