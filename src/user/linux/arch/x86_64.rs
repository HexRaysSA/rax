//! Linux x86-64 thread ABI.
//!
//! - System calls: `SYSCALL` with the number in RAX and arguments in RDI,
//!   RSI, RDX, R10, R8, R9; the result returns in RAX, and RCX/R11 hold the
//!   return RIP and RFLAGS (the kernel selects IRET when TF or RF requires it).
//! - `INT 0x80` enters the 32-bit (IA32 emulation) system-call table with
//!   EAX, EBX, ECX, EDX, ESI, EDI, EBP.
//! - Exceptions become signals as in `arch/x86/kernel/traps.c`.

use super::{ArchCaps, CpuEvent, LinuxAddressSpace, fault_signal};
use crate::error::MemoryAccessKind;
use crate::isa::x86_64::{X86EventSource, X86SyscallInsn, X86UserEvent};
use crate::user::cpu::x86_64::{CpuWithSpace as X86UserCpu, X86Exit};
use crate::user::cpu::{AccessFault, AccessFaultKind};
use crate::user::linux::signal::frame::FaultUpdate;
use crate::user::linux::signal::{SIGBUS, SIGFPE, SIGILL, SIGSEGV, SIGTRAP, SigInfo, code};
#[cfg(test)]
use crate::user::mm::AddressSpace;

/// `sizeof(struct rt_sigframe)` on x86-64: `pretcode` (8) + `struct
/// ucontext` (304) + `struct siginfo` (128).
pub const RT_SIGFRAME_SIZE: u64 = 440;

/// `HWCAP2_FSGSBASE`: the kernel enabled `CR4.FSGSBASE`.
pub const HWCAP2_FSGSBASE: u64 = 1 << 1;

/// Capabilities: `AT_HWCAP` is CPUID leaf 1 EDX; `AT_HWCAP2` reports
/// FSGSBASE; the signal frame size is `init_sigframe_size()` computed for the
/// XSAVE area the emulated CPU's XCR0 selects (a compatibility task gets the
/// same `get_sigframe_size()`); `AT_PLATFORM` is `x86_64`, or `i686` for a
/// compatibility task (`COMPAT_ELF_PLATFORM`).
pub fn caps<M: LinuxAddressSpace>(cpu: &X86UserCpu<M>) -> ArchCaps {
    let (_, _, _, edx) = cpu.vcpu().cpuid(1, 0);
    // CPUID.(EAX=0DH,ECX=0):EBX = XSAVE area size for the enabled XCR0.
    let (_, xsave_size, _, _) = cpu.vcpu().cpuid(0xD, 0);
    // MAX_FRAME_SIGINFO_UCTXT_SIZE + MAX_FRAME_PADDING (15) + fpstate size
    // (XSAVE area + FP_XSTATE_MAGIC2 (4)) + MAX_XSAVE_PADDING (63), rounded
    // up to FRAME_ALIGNMENT (16).
    let frame = RT_SIGFRAME_SIZE + 15 + u64::from(xsave_size) + 4 + 63;
    ArchCaps {
        hwcap: u64::from(edx),
        hwcap2: Some(HWCAP2_FSGSBASE),
        hwcap3: None,
        platform: Some(if cpu.compat() { "i686" } else { "x86_64" }),
        minsigstksz: Some(frame.div_ceil(16) * 16),
    }
}

/// `start_thread`: RIP = entry, RSP = sp, RFLAGS = IF, every other register
/// zero (`ELF_PLAT_INIT`), FS/GS bases zero, default x87/SSE control state.
pub fn start<M: LinuxAddressSpace>(cpu: &mut X86UserCpu<M>, entry: u64, sp: u64) {
    let v = cpu.vcpu_mut();
    *v.user_regs_mut() = Default::default();
    v.user_regs_mut().rip = entry;
    v.user_regs_mut().rsp = sp;
    v.set_user_rflags(0x202);
    v.set_fs_base(0);
    v.set_gs_base(0);
    v.set_mxcsr(0x1F80).expect("default MXCSR is valid");
}

/// `fpu__exception_code()`: the `si_code` for a SIMD floating-point
/// exception, from the unmasked exception flags `err`.
fn fp_exception_code(err: u32) -> i32 {
    if err & 0x001 != 0 {
        code::FPE_FLTINV
    } else if err & 0x004 != 0 {
        code::FPE_FLTDIV
    } else if err & 0x008 != 0 {
        code::FPE_FLTOVF
    } else if err & 0x012 != 0 {
        code::FPE_FLTUND
    } else if err & 0x020 != 0 {
        code::FPE_FLTRES
    } else {
        0
    }
}

/// Maps an x86 exception or software interrupt to its Linux signal.
fn event_signal(e: &X86UserEvent, mxcsr: u32, debug_status: u64) -> Result<SigInfo, ()> {
    let fault = |signo, code, addr| Ok(SigInfo::fault(signo, code, addr));
    match (e.source, e.vector) {
        // INT3/INT 3 and INTO/INT 4 use DPL-3 gates (do_int3_user, do_trap).
        (_, 3) => fault(SIGTRAP, code::SI_KERNEL, 0),
        (_, 4) => fault(SIGSEGV, code::SI_KERNEL, 0),
        // Every other vector's gate is DPL 0, so INT n raises #GP(n*8+2).
        (X86EventSource::SoftwareInterrupt, _) => fault(SIGSEGV, code::SI_KERNEL, 0),
        (X86EventSource::Exception, 0) => fault(SIGFPE, code::FPE_INTDIV, e.insn_rip),
        // exc_debug_user/get_si_code: distinguish DR_STEP from ICEBP's
        // status-free #DB, without reusing a previous debug trap's cause.
        (X86EventSource::Exception, 1) => fault(
            SIGTRAP,
            if debug_status & (1 << 14) != 0 {
                code::TRAP_TRACE
            } else if debug_status & 0xf != 0 {
                code::TRAP_HWBKPT
            } else {
                code::TRAP_BRKPT
            },
            e.return_rip,
        ),
        (X86EventSource::Exception, 5) => fault(SIGSEGV, code::SI_KERNEL, 0),
        (X86EventSource::Exception, 6) => fault(SIGILL, code::ILL_ILLOPN, e.insn_rip),
        (X86EventSource::Exception, 11 | 12) => fault(SIGBUS, code::SI_KERNEL, 0),
        (X86EventSource::Exception, 13) => fault(SIGSEGV, code::SI_KERNEL, 0),
        (X86EventSource::Exception, 17) => fault(SIGBUS, code::BUS_ADRALN, 0),
        // #XM: flags set in MXCSR[5:0] whose masks MXCSR[12:7] are clear.
        (X86EventSource::Exception, 19) => fault(
            SIGFPE,
            fp_exception_code(mxcsr & !(mxcsr >> 7) & 0x3f),
            e.insn_rip,
        ),
        // #MF: x87 status is not exported by the core; report the signal
        // without a diagnosis.
        (X86EventSource::Exception, 16) => fault(SIGFPE, code::FPE_FLTUNK, e.insn_rip),
        _ => Err(()),
    }
}

/// The `thread.trap_nr`/`thread.error_code` a trap leaves (`do_trap`,
/// `gp_user_force_sig_segv`, `math_error`): a DPL-0 `INT n` gate is
/// #GP(n * 8 + 2).
pub(crate) fn trap_record(e: &X86UserEvent) -> FaultUpdate {
    let (trap_nr, error_code) = match (e.source, e.vector) {
        (X86EventSource::SoftwareInterrupt, v) if v != 3 && v != 4 => (13, u64::from(v) * 8 + 2),
        (_, v @ (16 | 19)) => (u64::from(v), 0),
        (_, v) => (u64::from(v), e.error_code.unwrap_or(0)),
    };
    FaultUpdate::X86 {
        trap_nr,
        error_code,
        cr2: None,
    }
}

/// `set_signal_archinfo` for a page fault: vector 14, the #PF error code,
/// and cr2. P reports a present page-table entry: a protection violation on
/// a page already populated in `space` (Linux maps a page at its first
/// permitted touch, a read of anonymous memory mapping the zero page) whose
/// protection is not `PROT_NONE` (such entries are not present to the
/// hardware), and any address at or above `TASK_SIZE_MAX`; W marks writes,
/// U is always set, and I marks instruction fetches.
#[cfg(test)]
pub(crate) fn page_fault_record(f: &AccessFault, space: &AddressSpace) -> FaultUpdate {
    page_fault_record_with_space(f, space).expect("local fault-state query cannot fail")
}

fn page_fault_record_with_space<M: LinuxAddressSpace>(
    f: &AccessFault,
    space: &M,
) -> Result<FaultUpdate, String> {
    let mut error_code = 1 << 2;
    let present = f.kind == AccessFaultKind::Permission && space.resident_accessible(f.addr)?;
    if present || f.addr >= (1 << 47) - 4096 {
        error_code |= 1;
    }
    match f.access {
        MemoryAccessKind::Write => error_code |= 1 << 1,
        MemoryAccessKind::Fetch => error_code |= 1 << 4,
        MemoryAccessKind::Read => {}
    }
    Ok(FaultUpdate::X86 {
        trap_nr: 14,
        error_code,
        cr2: Some(f.addr),
    })
}

/// Runs one time slice.
pub fn run<M: LinuxAddressSpace>(cpu: &mut X86UserCpu<M>) -> CpuEvent {
    let exit = cpu.run();
    event(cpu, exit)
}

/// Runs at most `budget` retired guest instructions (deterministic slicing).
pub fn run_budget<M: LinuxAddressSpace>(cpu: &mut X86UserCpu<M>, budget: u64) -> CpuEvent {
    let exit = cpu.run_budget(budget);
    event(cpu, exit)
}

/// Runs one instruction.
pub fn step<M: LinuxAddressSpace>(cpu: &mut X86UserCpu<M>) -> CpuEvent {
    let exit = cpu.step();
    event(cpu, exit)
}

/// The Linux view of how a run ended.
fn event<M: LinuxAddressSpace>(cpu: &mut X86UserCpu<M>, exit: X86Exit) -> CpuEvent {
    let debug_status = if matches!(&exit, X86Exit::Event(e)
        if e.source == X86EventSource::Exception && e.vector == 1)
    {
        let status = cpu.vcpu_mut().capture_user_debug_status();
        // exc_debug_user initializes virtual_dr6, then ptrace_triggered adds
        // each comparator cause. This is a positive-polarity kernel value.
        cpu.vcpu_mut().set_user_debug_status(status & 0x400f);
        let bank = cpu.vcpu().user_debug_registers();
        let instruction = (0..4).any(|i| {
            status & (1 << i) != 0
                && bank[5] >> (i * 2) & 3 != 0
                && bank[5] >> (16 + i * 4) & 3 == 0
        });
        if instruction && status & (1 << 14) == 0 {
            // hw_breakpoint_handler supplies RF for one user-mode retry.
            let flags = cpu.vcpu().user_rflags();
            cpu.vcpu_mut().set_user_rflags(flags | (1 << 16));
        }
        status
    } else {
        0
    };
    match exit {
        X86Exit::Syscall {
            insn: X86SyscallInsn::Syscall,
            ..
        } => {
            let r = cpu.vcpu().user_regs();
            CpuEvent::Syscall {
                nr: r.rax,
                args: [r.rdi, r.rsi, r.rdx, r.r10, r.r8, r.r9],
            }
        }
        X86Exit::Syscall {
            insn: X86SyscallInsn::Sysenter,
            insn_rip,
        } => {
            // SYSENTER is #UD in 64-bit mode on AMD processors and enters the
            // 32-bit compat path with a vDSO-relative return on Intel, which a
            // vDSO-less process cannot use; report it as the #UD it is on AMD.
            cpu.vcpu_mut().user_regs_mut().rip = insn_rip;
            CpuEvent::Signal(
                SigInfo::fault(SIGILL, code::ILL_ILLOPN, insn_rip),
                FaultUpdate::X86 {
                    trap_nr: 6,
                    error_code: 0,
                    cr2: None,
                },
            )
        }
        // INT 0x80 (do_int80_emulation): the number in EAX, the arguments
        // in EBX, ECX, EDX, ESI, EDI, EBP. An i386 process's own system
        // calls; a 64-bit process's compat ones.
        X86Exit::Event(e) if e.source == X86EventSource::SoftwareInterrupt && e.vector == 0x80 => {
            let compat = cpu.compat();
            let r = cpu.vcpu_mut().user_regs_mut();
            r.rip = e.return_rip;
            let lo = |v: u64| v & 0xFFFF_FFFF;
            let nr = lo(r.rax);
            let args = [
                lo(r.rbx),
                lo(r.rcx),
                lo(r.rdx),
                lo(r.rsi),
                lo(r.rdi),
                lo(r.rbp),
            ];
            if compat {
                CpuEvent::Syscall { nr, args }
            } else {
                CpuEvent::CompatSyscall { nr, args }
            }
        }
        X86Exit::Event(e) => match event_signal(&e, cpu.vcpu().mxcsr(), debug_status) {
            Ok(info) => {
                // The frame's saved RIP: past the instruction for traps and
                // for INT3/INTO, the instruction itself for faults and for
                // the #GP a DPL-0 gate raises.
                let rip = match (e.source, e.vector) {
                    (_, 3 | 4) => e.return_rip,
                    (X86EventSource::SoftwareInterrupt, _) => e.insn_rip,
                    _ => e.return_rip,
                };
                cpu.vcpu_mut().user_regs_mut().rip = rip;
                CpuEvent::Signal(info, trap_record(&e))
            }
            Err(()) => CpuEvent::Internal(format!("unexpected x86 event {e:?}")),
        },
        X86Exit::Fault(f) => match page_fault_record_with_space(&f, cpu.space()) {
            Ok(update) => CpuEvent::Signal(fault_signal(&f), update),
            Err(error) => CpuEvent::Internal(error),
        },
        X86Exit::Yield => CpuEvent::Yield,
        X86Exit::Internal(e) => CpuEvent::Internal(e.to_string()),
    }
}
