//! `RAX_JIT_VERIFY`: comparison of native activations with the interpreter.
//!
//! The interpreter first runs ahead to find the bytes that the program stores
//! to, and its stores are undone. The native activation follows as always,
//! except that it leaves helpers to the interpreter. Then its stores are
//! undone as well, the interpreter executes the same number of instructions,
//! and both must agree on registers, frames, the exit and all those bytes.

use rax_model_ebpf::decode::{AtomicKind, EbpfMemWidth};
use rax_model_ebpf::{EbpfCallFrame, EbpfMemFault};
use rax_state::Endian;
use rax_state::ebpf::EbpfRegisters;

use super::run::Event;
use crate::cpu::{EbpfCpu, EbpfExit};
use crate::memory::EbpfMemory;

/// The bytes that each access found or left at its address, in program order.
///
/// Whole accesses are kept, because the bytes of one access need not have
/// addresses of their own: at the end of an SBPF V0 stack frame, an access
/// goes on in the memory of the next frame and not in the gap between them.
type Accesses = Vec<(u64, Vec<u8>)>;

/// Forwards to a memory and keeps what every store replaced.
struct Journal<'a> {
    inner: &'a mut dyn EbpfMemory,
    previous: Accesses,
}

impl Journal<'_> {
    /// Perform `store` on `len` bytes and keep what it replaced. A store that
    /// faults changes nothing.
    fn record<T>(
        &mut self,
        address: u64,
        len: usize,
        store: impl FnOnce(&mut dyn EbpfMemory) -> Result<T, EbpfMemFault>,
    ) -> Result<T, EbpfMemFault> {
        let mut bytes = vec![0; len];
        let readable = self.inner.read_bytes(address, &mut bytes).is_ok();
        let result = store(&mut *self.inner)?;
        assert!(
            readable,
            "[RAX_JIT_VERIFY] stored to unreadable bytes at {address:#x}"
        );
        self.previous.push((address, bytes));
        Ok(result)
    }
}

impl EbpfMemory for Journal<'_> {
    fn fetch_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        self.inner.fetch_bytes(addr, buf)
    }

    fn atomic(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        endian: Endian,
        kind: AtomicKind,
        operand: u64,
        expected: u64,
    ) -> Result<u64, EbpfMemFault> {
        self.record(addr, width.bytes(), |inner| {
            inner.atomic(addr, width, endian, kind, operand, expected)
        })
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        self.inner.read_bytes(addr, buf)
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        self.record(addr, data.len(), |inner| inner.write_bytes(addr, data))
    }
}

/// State before a native activation.
pub(super) struct Checkpoint {
    registers: EbpfRegisters,
    frames: Vec<EbpfCallFrame>,
    instructions: u64,
    /// The bytes at the address of every store that can follow.
    previous: Accesses,
}

impl Checkpoint {
    /// Prepare for an activation of at most `budget` instructions.
    pub fn new(cpu: &mut EbpfCpu, memory: &mut dyn EbpfMemory, budget: u64) -> Self {
        let mut checkpoint = Self {
            registers: cpu.regs.clone(),
            frames: cpu.call_frames.clone(),
            instructions: cpu.insn_count,
            previous: Vec::new(),
        };
        // Helpers can have effects that cannot be undone. Native code stops
        // at them, so what follows a call without its handler has no meaning.
        let syscalls = std::mem::take(&mut cpu.syscall_handlers);
        let btf_helpers = std::mem::take(&mut cpu.btf_helpers);
        let mut journal = Journal {
            inner: memory,
            previous: Vec::new(),
        };
        for _ in 0..budget {
            if !matches!(cpu.step(&mut journal), Ok(None)) {
                break;
            }
        }
        checkpoint.previous = journal.previous;
        cpu.syscall_handlers = syscalls;
        cpu.btf_helpers = btf_helpers;
        cpu.regs = checkpoint.registers.clone();
        cpu.call_frames.clone_from(&checkpoint.frames);
        checkpoint.undo_stores(cpu, memory);
        checkpoint
    }

    /// Put the memory and the instruction count back.
    fn undo_stores(&self, cpu: &mut EbpfCpu, memory: &mut dyn EbpfMemory) {
        cpu.insn_count = self.instructions;
        // Stores can overlap, so the last one is undone first.
        for (address, bytes) in self.previous.iter().rev() {
            let restored = memory.write_bytes(*address, bytes);
            assert!(
                restored.is_ok(),
                "[RAX_JIT_VERIFY] cannot restore {address:#x}"
            );
        }
    }

    /// Current bytes at the address of every store.
    fn stored(&self, memory: &mut dyn EbpfMemory) -> Accesses {
        let mut current = self.previous.clone();
        for (address, bytes) in &mut current {
            let read = memory.read_bytes(*address, bytes);
            assert!(
                read.is_ok(),
                "[RAX_JIT_VERIFY] cannot read {address:#x} again"
            );
        }
        current
    }

    /// Replay the `executed` instructions of the activation that ended with
    /// `event`, and panic when the results differ.
    pub fn verify(
        self,
        cpu: &mut EbpfCpu,
        memory: &mut dyn EbpfMemory,
        event: &Event,
        executed: u64,
    ) {
        let entry = self.registers.pc;
        let native_stored = self.stored(memory);
        self.undo_stores(cpu, memory);
        let native_registers = std::mem::replace(&mut cpu.regs, self.registers.clone());
        let native_frames = std::mem::replace(&mut cpu.call_frames, self.frames.clone());

        let mut exit = None;
        for _ in 0..executed {
            assert_eq!(
                exit, None,
                "[RAX_JIT_VERIFY] eBPF code entered at {entry:#x} ran past an exit"
            );
            exit = match cpu.step(memory) {
                Ok(exit) => exit,
                Err(trap) => Some(EbpfExit::Trap(trap)),
            };
        }
        let native_exit = match event {
            Event::Exit(exit) => Some(*exit),
            _ => None,
        };
        let native = (native_exit, native_registers, native_frames, native_stored);
        let interpreted = (
            exit,
            cpu.regs.clone(),
            cpu.call_frames.clone(),
            self.stored(memory),
        );
        assert_eq!(
            native, interpreted,
            "[RAX_JIT_VERIFY] eBPF code entered at {entry:#x} differs from the interpreter \
             after {executed} instructions"
        );
    }
}
