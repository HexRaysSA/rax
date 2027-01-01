//! Tests of the region runtime on AArch64 hosts.
//!
//! The helpers run the same guest program in two machines: one executes native
//! regions wherever they make progress, the other one only interprets.

mod bit_fields;
mod budget;
pub(super) mod census;
mod chaining;
mod control;
mod decoded;
mod expected_distances;
mod legacy;
mod long_strings;
mod masked_loads;
mod memory;
mod missed_operands;
mod narrow_results;
mod operand_lengths;
mod ordering;
mod page_loops;
mod programs;
mod recent_pages;
mod returns;
mod shared_lookups;
mod stress;
mod supervisor_programs;
mod system;
mod system_registers;
mod time_stamps;
mod vector_loops;
mod vector_programs;
mod vector_zero;
mod vectors;
mod verify;

use std::sync::Arc;

use rax_core::sync::kick::kick_bits;
use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::super::JitRegion;
use super::census::differential::{Random, differences, fill_x87_stack};
use super::census::machine::{Machine, Mode};
use crate::cpu::X86_64Vcpu;

pub(super) use programs::setting;

/// HLT ends every region.
const HLT: u8 = 0xF4;

/// Longest native run between two looks at the program counter.
const SLICE: u64 = 4096;

/// How a program ended.
#[derive(Debug, PartialEq, Eq)]
struct Stop {
    reason: String,
    /// Instructions that the program has retired.
    retired: u64,
}

/// Fill the vector, opmask, MMX and x87 registers, and choose the rounding mode
/// and the handling of denormal numbers. All exceptions stay masked.
pub(super) fn randomize(machine: &mut Machine, seed: u64) {
    /// DAZ, the rounding mode and FTZ.
    const CONTROL: u32 = 0xE040;
    let mut random = Random(seed);
    let cpu = &mut machine.cpu;
    let regs = &mut cpu.regs;
    for value in [&mut regs.xmm, &mut regs.ymm_high] {
        value.as_flattened_mut().fill_with(|| random.operand());
    }
    for value in [regs.zmm_high.as_flattened_mut(), &mut regs.k, &mut regs.mm] {
        value.fill_with(|| random.operand());
    }
    let upper = regs.zmm_ext.as_flattened_mut();
    upper.fill_with(|| random.operand());
    cpu.mxcsr = 0x1F80 | (random.next() as u32 & CONTROL);
    fill_x87_stack(cpu, &mut random);
}

/// Region at RIP, from the region table or compiled now. As in the run loop, its
/// pages have to be accessible.
fn region_at_rip(cpu: &mut X86_64Vcpu) -> Option<Arc<JitRegion>> {
    let key = cpu.jit_cache_key(cpu.regs.rip);
    let limit = cpu.code_limit();
    let region = if let Some(Some(region)) = cpu.jit_cache.get(&key)
        && region.has_code_limit(limit)
    {
        Some(Arc::clone(region))
    } else {
        let region = cpu
            .jit_compile_region_with_options(true, true, None)
            .expect("compilation does not fault")
            .map(Arc::new);
        cpu.jit_cache.insert(key, region.clone());
        region
    };
    region.filter(|region| cpu.jit_source_pages_accessible(region))
}

/// Host instructions of `region`. The first ones are those of its first guest
/// instruction.
fn host_code(region: &JitRegion) -> Vec<u32> {
    let (base, len) = region.exec.mapping_bounds();
    // SAFETY: the mapping belongs to the region and is readable.
    let bytes = unsafe { std::slice::from_raw_parts(base, len) };
    bytes[region.chain_offset..]
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
        .collect()
}

/// Enter the region at RIP. Returns whether it has retired an instruction.
fn run_region(cpu: &mut X86_64Vcpu, limit: u64) -> bool {
    cpu.drain_smc();
    let before = cpu.insn_count;
    if let Some(region) = region_at_rip(cpu) {
        cpu.jit_run_cached_region(&region, limit);
    }
    cpu.insn_count != before
}

/// Whether the next instruction of `machine`, which has flat code or no
/// paging, is a HLT.
fn is_at_halt(machine: &Machine) -> bool {
    let (sregs, rip) = (&machine.cpu.sregs, machine.cpu.regs.rip);
    let address = if sregs.cs.l {
        rip
    } else {
        (sregs.cs.base + rip) & 0xFFFF_FFFF
    };
    let next: Result<u8, _> = machine.memory.read_obj(GuestAddress(address));
    next.is_ok_and(|byte| byte == HLT)
}

/// Execute until the next instruction is a HLT, an instruction stops the CPU
/// or `limit` instructions have retired.
fn execute(machine: &mut Machine, limit: u64, native: bool) -> Stop {
    let start = machine.cpu.insn_count;
    let reason = loop {
        if is_at_halt(machine) {
            break "end".to_string();
        }
        let cpu = &mut machine.cpu;
        let retired = cpu.insn_count - start;
        if retired >= limit {
            break "limit".to_string();
        }
        if native {
            let progressed = run_region(cpu, SLICE.min(limit - retired));
            if let Some(fault) = cpu.jit_report_fault() {
                break format!("{fault:?}");
            }
            if let Some(exit) = cpu.jit_callout_exit.take() {
                break format!("{exit:?}");
            }
            if progressed {
                continue;
            }
        }
        cpu.drain_smc();
        match cpu.step() {
            Ok(None) => {}
            Ok(Some(exit)) => break format!("{exit:?}"),
            Err(error) if cpu.jit_deliver_fault(&error) => {}
            Err(error) => break format!("{error:?}"),
        }
    };
    machine.cpu.drain_smc();
    Stop {
        reason,
        retired: machine.cpu.insn_count - start,
    }
}

/// The same machine twice.
struct Pair {
    native: Machine,
    direct: Machine,
}

impl Pair {
    fn new(mode: Mode) -> Self {
        Self {
            native: Machine::new(mode),
            direct: Machine::new(mode),
        }
    }

    fn both(&mut self, change: impl Fn(&mut Machine)) {
        change(&mut self.native);
        change(&mut self.direct);
    }

    /// Put `code` at `pc`, a HLT behind it, and point RIP at it.
    fn load(&mut self, pc: u64, code: &[u8]) {
        self.both(|machine| {
            machine.reset_cpu();
            machine
                .memory
                .write_slice(&[code, &[HLT]].concat(), GuestAddress(pc))
                .expect("code fits into memory");
            machine.cpu.regs.rip = pc;
        });
    }

    /// Like [`Self::load`] for one of several random programs. A branch of the one
    /// before can have led to any bytes, also to those that the test changes now. The
    /// CPUs do not see these writes, so they get the request of a device that writes
    /// to code.
    fn load_random(&mut self, pc: u64, code: &[u8]) {
        self.load(pc, code);
        self.both(|machine| {
            machine.cpu.kick.raise(kick_bits::SMC);
            machine.cpu.drain_smc();
        });
    }

    /// Run both machines and describe how they differ.
    fn run(&mut self, limit: u64) -> (Stop, Vec<String>) {
        let native = execute(&mut self.native, limit, true);
        let direct = execute(&mut self.direct, limit, false);
        let mut found = self.differences();
        if native != direct {
            found.push(format!("native {native:?} interpreter {direct:?}"));
        }
        (native, found)
    }

    /// Differences of registers and of the complete memory.
    fn differences(&self) -> Vec<String> {
        let mut found = differences(&self.native, &self.direct, 0, &[]);
        // SAFETY: no vCPU runs, so nothing writes to the memory while the
        // slices exist.
        let (native, direct) = unsafe { (image(&self.native), image(&self.direct)) };
        if native != direct {
            let offset = (0..native.len())
                .find(|&offset| native[offset] != direct[offset])
                .unwrap_or_default();
            found.push(format!(
                "memory at {offset:#x}: native={:02x?} interpreter={:02x?}",
                &native[offset..(offset + 16).min(native.len())],
                &direct[offset..(offset + 16).min(direct.len())]
            ));
        }
        found
    }

    /// Like [`Self::run`], but the machines have to agree.
    fn assert_agrees(&mut self, limit: u64, label: &str) -> Stop {
        let (stop, found) = self.run(limit);
        assert!(found.is_empty(), "{label} {stop:?}: {found:#?}");
        stop
    }
}

/// The guest memory.
///
/// # Safety
///
/// Nothing may write to the memory while the slice exists.
unsafe fn image(machine: &Machine) -> &[u8] {
    let len = machine.memory.last_addr().0 as usize + 1;
    let slice = machine
        .memory
        .get_slice(GuestAddress(0), len)
        .expect("the memory is one range");
    // SAFETY: the mapping holds `len` bytes, lives as long as `machine`, and
    // the caller excludes writes.
    unsafe { std::slice::from_raw_parts(slice.ptr_guard().as_ptr(), len) }
}
