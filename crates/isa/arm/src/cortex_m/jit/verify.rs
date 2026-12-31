//! Comparison of native code with the interpreter (`RAX_JIT_VERIFY`).
//!
//! A region runs once with every write logged. Its writes are undone, the
//! interpreter executes the same number of instructions from the same state,
//! and registers and written memory have to agree. Accesses to devices and to
//! the exclusive monitor cannot be repeated, so the region leaves them to the
//! interpreter. The interpreter's state is the one that remains.

use std::collections::BTreeMap;

use rax_model_arm::common::cpu::CpuExit;

use super::code_map::LoggedWrite;
use super::plan::Mode;
use super::{Jit, Leave, Left, Native, registers};
use crate::cortex_m::cpu::CortexMCpu;
use crate::cortex_m::cpu::run::Stop;

/// The longest passes that a compared run can make. Loops stay short enough to
/// repeat.
const MAX_PASSES: u64 = 8;

/// Bytes by address.
type Bytes = BTreeMap<u32, u8>;

/// Gives the bytes of `writes` the values they had before.
fn undo(writes: &[LoggedWrite], bytes: &mut Bytes) {
    for write in writes.iter().rev() {
        for (offset, &old) in (0..).zip(&write.old) {
            bytes.insert(write.address.wrapping_add(offset), old);
        }
    }
}

/// The writes in `log` after those of the first `size` bytes.
fn writes_after(log: &[LoggedWrite], size: usize) -> &[LoggedWrite] {
    let mut end = 0;
    let first = log
        .iter()
        .take_while(|write| {
            end += write.old.len();
            end <= size
        })
        .count();
    &log[first..]
}

impl CortexMCpu {
    /// Logs the bytes a write replaces. Memory that cannot be read has no
    /// value to restore.
    #[cold]
    pub(super) fn log_write(&mut self, address: u32, size: u32) {
        let mut old = vec![0; size as usize];
        if self.memory.read(u64::from(address), &mut old).is_ok()
            && let Some(log) = &mut self.code.log
        {
            log.push(LoggedWrite { address, old });
        }
    }

    fn byte(&self, address: u32) -> Option<u8> {
        let mut byte = [0];
        self.memory
            .read(u64::from(address), &mut byte)
            .is_ok()
            .then_some(byte[0])
    }
}

impl Jit {
    /// Runs the region at `index` once and compares it with the interpreter.
    ///
    /// # Panics
    ///
    /// Panics when they disagree.
    pub(super) fn run_verified(
        &mut self,
        cpu: &mut CortexMCpu,
        index: usize,
        limit: u64,
        mode: Mode,
    ) -> Native {
        // A processor that is created now waits for the end of the session. One
        // that is there already can change the memory between the two runs.
        let session = self.begin_session(cpu);
        let cpu = &mut *session.cpu;
        if self.has_peers() {
            return self.run_regions(cpu, index, limit, mode);
        }
        let mut state = self.registers.take().unwrap_or_else(Self::new_registers);
        registers::load(cpu, &mut state, mode);
        // A region can consist of an instruction that it leaves.
        let longest_path = self.regions[index].longest_path.max(1);
        let limit = limit.min(longest_path * MAX_PASSES);
        let before = cpu.snapshot();
        cpu.code.log = Some(Vec::new());
        let (retired, leave) = self.enter(cpu, index, &mut state, limit, true);
        self.cold = None;
        let native = match leave {
            Leave::Before { loc, fault, .. } => {
                registers::store(cpu, &state, mode, loc, true);
                Native::before_instruction(cpu, retired, fault, Left::Interpret)
            }
            Leave::After { loc, thumb, .. } => {
                registers::store(cpu, &state, mode, loc, thumb);
                Native {
                    steps: retired,
                    stop: None,
                    left: None,
                }
            }
        };
        self.registers = Some(state);

        let native_state = cpu.snapshot();
        let log = cpu.code.log.take().unwrap_or_default();
        let mut original = Bytes::new();
        undo(&log, &mut original);
        let mut written: BTreeMap<u32, Option<u8>> = original
            .keys()
            .map(|&address| (address, cpu.byte(address)))
            .collect();
        for (&address, &old) in &original {
            // The write that is undone succeeded at the same address.
            let _ = cpu.memory.write(u64::from(address), &[old]);
        }

        cpu.restore(before);
        cpu.code.log = Some(Vec::new());
        let stop = self.repeat(cpu, retired, &native);
        let interpreted_state = cpu.snapshot();
        let repeated = cpu.code.log.take().unwrap_or_default();
        if native.left.is_some() {
            // Native code can have written a part of a register list before it
            // left the instruction to the interpreter.
            let finished = repeated.iter().map(|write| write.old.len()).sum();
            let mut unfinished = Bytes::new();
            undo(writes_after(&log, finished), &mut unfinished);
            for (address, old) in unfinished {
                written.insert(address, Some(old));
            }
        }
        let source = &self.regions[index].source;
        assert_eq!(
            native_state, interpreted_state,
            "[RAX_JIT_VERIFY] native code (left) and the interpreter (right) disagree after \
             {retired} instructions from {before:x?}, code {source:x?}"
        );
        let mut replaced = Bytes::new();
        undo(&repeated, &mut replaced);
        for (&address, &old) in &replaced {
            let native = written.get(&address).copied().unwrap_or(Some(old));
            assert_eq!(
                native,
                cpu.byte(address),
                "[RAX_JIT_VERIFY] native code (left) and the interpreter (right) disagree about \
                 the byte at {address:#x} after {retired} instructions from {before:x?}, code \
                 {source:x?}"
            );
        }
        for (&address, &native) in &written {
            assert!(
                replaced.contains_key(&address) || native == cpu.byte(address),
                "[RAX_JIT_VERIFY] only native code wrote {address:#x} in {retired} instructions \
                 from {before:x?}, code {source:x?}"
            );
        }
        Native { stop, ..native }
    }

    /// Executes in the interpreter what `native` did.
    fn repeat(&mut self, cpu: &mut CortexMCpu, retired: u64, native: &Native) -> Option<Stop> {
        // Native code only stops at an instruction that does not retire.
        for step in 0..retired {
            let pc = cpu.pc;
            let result = cpu.execute_one();
            assert_eq!(
                result,
                Ok(CpuExit::Continue),
                "[RAX_JIT_VERIFY] native code continued after instruction {step} of {retired} at \
                 {pc:#x}"
            );
        }
        let expected = native.stop.as_ref()?;
        let before = cpu.snapshot();
        let pc = cpu.pc;
        let result = cpu.execute_one();
        assert_eq!(
            (expected.pc, &expected.result),
            (pc, &result),
            "[RAX_JIT_VERIFY] native code (left) and the interpreter (right) stopped differently \
             after {retired} instructions"
        );
        Some(Stop { before, pc, result })
    }
}
