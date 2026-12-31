//! System calls of user-mode programs, which end the run of the CPU.

use std::sync::atomic::{AtomicU64, Ordering};

use rax_contracts::{RetirementStop, VcpuExit};
use rax_core::error::{GuestMemoryFault, MemoryAccessKind, Result};
use rax_memory::FlatTranslation;
use vm_memory::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use super::*;
use crate::user_mode::{X86SyscallInsn, X86UserTrap};

const DATA: u64 = 0x8000;
const WARM_UP: u64 = 400;
const RUNS: u64 = 100;

/// Linear addresses are physical addresses. Counts the requests for the host
/// address of the page at [`DATA`].
struct Identity {
    memory: Arc<GuestMemoryMmap>,
    requests: AtomicU64,
}

impl FlatTranslation for Identity {
    fn translate(
        &self,
        linear: u64,
        _access: MemoryAccessKind,
    ) -> std::result::Result<u64, GuestMemoryFault> {
        Ok(linear)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        if page != DATA || write {
            return None;
        }
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.memory.get_host_address(GuestAddress(page)).ok()
    }
}

/// `mov eax, [rdi]; add r8, rax; syscall; jmp .-7`. Only the return from the
/// system call leads to the JMP.
const PROGRAM: [u8; 9] = [0x8B, 0x07, 0x49, 0x01, 0xC0, 0x0F, 0x05, 0xEB, 0xF7];
const SYSCALL: u64 = 5;
const RETURN: u64 = 7;

/// How a CPU executes until its next exit.
type Run = fn(&mut X86_64Vcpu) -> Result<VcpuExit>;

const WAYS: [(&str, Run); 2] = [
    ("run", |cpu| cpu.run()),
    ("budget", |cpu| {
        match cpu.run_retirement_budget(1000)?.stop {
            RetirementStop::Exit(exit) => Ok(exit),
            stop => panic!("{stop:?}"),
        }
    }),
];

struct Program {
    cpu: X86_64Vcpu,
    space: Arc<Identity>,
    run: Run,
}

impl Program {
    fn new(run: Run, owner_reports_mappings: bool) -> Self {
        let memory = GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x1_0000)]).unwrap();
        memory.write_slice(&PROGRAM, GuestAddress(0)).unwrap();
        memory.write_obj(3u32, GuestAddress(DATA)).unwrap();
        let memory = Arc::new(memory);
        let space = Arc::new(Identity {
            memory: Arc::clone(&memory),
            requests: AtomicU64::new(0),
        });
        let mut cpu = X86_64Vcpu::new(0, memory);
        cpu.enable_user_mode(space.clone());
        cpu.set_owner_reports_mappings(owner_reports_mappings);
        // A verified run looks up every page again.
        #[cfg(target_arch = "aarch64")]
        {
            cpu.jit_host.verify = false;
        }
        cpu.regs.rip = 0;
        cpu.regs.rdi = DATA;
        Self { cpu, space, run }
    }

    /// Execute `count` system calls.
    fn system_calls(&mut self, count: u64) {
        for _ in 0..count {
            // The end of a time slice is reported as HLT.
            while !matches!((self.run)(&mut self.cpu).unwrap(), VcpuExit::SystemCall) {}
            let trap = X86UserTrap::SystemCall {
                insn: X86SyscallInsn::Syscall,
                insn_rip: SYSCALL,
            };
            assert_eq!(self.cpu.take_user_trap(), Some(trap));
            assert_eq!(self.cpu.regs.rip, RETURN);
        }
    }

    fn requests(&self) -> u64 {
        self.space.requests.load(Ordering::Relaxed)
    }
}

/// The CPU counts the first instruction of each run, because no branch leads to
/// the code behind a system call.
#[test]
fn code_behind_system_calls_becomes_native() {
    for (name, run) in WAYS {
        let mut program = Program::new(run, true);
        program.system_calls(WARM_UP);
        let key = program.cpu.jit_cache_key(RETURN);
        let region = program.cpu.jit_cache.get(&key).cloned().flatten();
        assert!(region.is_some(), "{name}");
        assert_eq!(program.cpu.regs.r8, 3 * WARM_UP, "{name}");

        // Not even the system calls need the interpreter then.
        let interpreted = program.cpu.interpreted;
        program.system_calls(RUNS);
        assert_eq!(program.cpu.interpreted, interpreted, "{name}");
        assert_eq!(program.cpu.regs.r8, 3 * (WARM_UP + RUNS), "{name}");
    }
}

/// The frame of a signal for a fault has RF set. The first instruction behind the
/// return from the signal handler clears it (Intel SDM Vol. 3B, 19.3.1.1).
#[test]
fn native_code_clears_the_resume_flag() {
    for (name, run) in WAYS {
        let mut program = Program::new(run, true);
        program.system_calls(WARM_UP);
        let interpreted = program.cpu.interpreted;
        program.cpu.regs.rflags |= crate::flags::bits::RF;
        program.system_calls(1);
        assert_eq!(program.cpu.interpreted, interpreted, "{name}");
        let flags = program.cpu.regs.rflags;
        assert_eq!(flags & crate::flags::bits::RF, 0, "{name}");
    }
}

/// An owner that reports changes of the address space keeps the translations of
/// the CPU valid. Others can change it during each system call.
#[test]
fn translations_stay_if_their_owner_reports_changes() {
    for (name, run) in WAYS {
        for owner_reports_mappings in [true, false] {
            let label = format!("{name}, {owner_reports_mappings}");
            let mut program = Program::new(run, owner_reports_mappings);
            program.system_calls(WARM_UP);
            let before = program.requests();
            assert_ne!(before, 0, "{label}");
            program.system_calls(RUNS);
            let requests = program.requests() - before;
            if owner_reports_mappings {
                assert_eq!(requests, 0, "{label}");
                program.cpu.invalidate_user_mappings();
                program.system_calls(1);
                assert_eq!(program.requests() - before, 1, "{label}");
            } else {
                assert!(requests >= RUNS, "{label}: {requests}");
            }
        }
    }
}
