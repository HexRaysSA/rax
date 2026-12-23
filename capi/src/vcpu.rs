//! The vCPU an engine drives.
//!
//! System-mode engines use the architecture-neutral [`VCpu`] object
//! [`crate::arch::build_vcpu`] builds. User-mode engines (`RAX_MODE_USER`) keep the
//! concrete core so the run loop can take the system call or exception that
//! ended a step, which the neutral exit only signals.

use std::ops::{Deref, DerefMut};

#[cfg(feature = "guest-arm")]
use rax_engine::backend::emulator::aarch64::{A64_EC_BKPT32, A64_EC_BRK, A64UserTrap, Aarch64Vcpu};
#[cfg(feature = "guest-riscv")]
use rax_engine::backend::emulator::riscv::{RiscVVcpu, RvUserTrap};
#[cfg(feature = "guest-x86_64")]
use rax_engine::isa::x86_64::{X86_64Vcpu, X86EventSource, X86SyscallInsn, X86UserTrap};
use rax_engine::vm::vcpu::VCpu;
#[cfg(feature = "guest-riscv")]
use rax_model_riscv::cause;

#[cfg(feature = "guest-arm")]
use crate::arm_user::ArmUserVcpu;
use crate::user::{
    RAX_SYSCALL_INSN_ECALL, RAX_SYSCALL_INSN_SVC, RAX_SYSCALL_INSN_SYSCALL,
    RAX_SYSCALL_INSN_SYSENTER,
};

/// An engine's vCPU.
pub(crate) enum Vcpu {
    /// A system-mode vCPU.
    System(Box<dyn VCpu>),
    /// An x86-64 user-mode core (CPL 3, 64-bit or compatibility mode).
    #[cfg(feature = "guest-x86_64")]
    X86User(Box<X86_64Vcpu>),
    /// An AArch64 user-mode core (EL0).
    #[cfg(feature = "guest-arm")]
    Arm64User(Box<Aarch64Vcpu>),
    /// The shared AArch32 user-mode executor in ARM or Thumb state.
    #[cfg(feature = "guest-arm")]
    ArmUser(Box<ArmUserVcpu>),
    /// An RV64 user-mode hart (U-mode).
    #[cfg(feature = "guest-riscv")]
    RiscvUser(Box<RiscVVcpu>),
}

/// A system call or exception a user-mode core reported, in C API terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UserTrap {
    /// A system-call instruction at `pc` completed; the PC is its resume
    /// address, `pc + len`.
    Syscall {
        pc: u64,
        len: u32,
        insn: u32,
        imm: u32,
    },
    /// An exception raised by the instruction at `pc`. `return_pc` is the
    /// architectural return address.
    Exception {
        vector: u32,
        pc: u64,
        return_pc: u64,
        syndrome: Option<u64>,
        software: bool,
        undefined: bool,
    },
}

impl Vcpu {
    /// Admit all references before replacing an offside engine CPU. Keep the
    /// concrete user variant so trap access remains available after restore.
    pub(crate) fn restore_backend_context(
        &mut self,
        state: &rax_engine::vm::vcpu::CpuState,
        emulator: &rax_engine::vm::snapshot::EmulatorState,
        context: &rax_engine::vm::snapshot::BackendContext,
        resources: &rax_engine::vm::snapshot::PreparedResources,
    ) -> rax_engine::Result<()> {
        self.validate_checkpoint_context(state, emulator, Some(context))?;
        let mut required = std::collections::BTreeSet::new();
        for key in self.checkpoint_resource_references(Some(context))? {
            resources.resolve(key)?;
            required.insert(key);
        }
        if required != resources.keys().collect() {
            return Err(rax_engine::Error::InvalidConfig(
                "context contains unreferenced resources".into(),
            ));
        }
        match self {
            #[cfg(feature = "guest-x86_64")]
            Self::X86User(core) => core.restore_context_with_resources(&context.data, resources),
            Self::System(core) => {
                // The embedding owns an offside CPU over the complete memory map.
                // These backends restore directly and publish their memory rights here.
                if matches!(
                    context.kind,
                    rax_engine::vm::snapshot::AARCH32_CONTEXT
                        | rax_engine::vm::snapshot::AARCH64_CONTEXT
                        | rax_engine::vm::snapshot::CORTEX_M_CONTEXT
                        | rax_engine::vm::snapshot::HEXAGON_CONTEXT
                        | rax_engine::vm::snapshot::RISCV_CONTEXT
                ) {
                    return core.restore_checkpoint_context(state, emulator, Some(context));
                }
                if let Some(replacement) =
                    core.prepare_checkpoint_replacement(state, emulator, Some(context), resources)?
                {
                    *core = replacement;
                    Ok(())
                } else {
                    core.restore_checkpoint_context(state, emulator, Some(context))
                }
            }
            #[cfg(any(feature = "guest-arm", feature = "guest-riscv"))]
            _ => self.restore_checkpoint_context(state, emulator, Some(context)),
        }
    }

    /// Whether this is a user-mode core.
    pub(crate) fn is_user(&self) -> bool {
        !matches!(self, Vcpu::System(_))
    }

    /// Removes the system call or exception that ended the last user-mode
    /// step or run. Always `None` in system mode.
    pub(crate) fn take_user_trap(&mut self) -> Option<UserTrap> {
        match self {
            Vcpu::System(_) => None,
            #[cfg(feature = "guest-arm")]
            Vcpu::ArmUser(core) => core.take_trap(),
            #[cfg(feature = "guest-x86_64")]
            Vcpu::X86User(core) => {
                let resume = core.current_pc();
                core.take_user_trap().map(|trap| match trap {
                    X86UserTrap::SystemCall { insn, insn_rip } => UserTrap::Syscall {
                        pc: insn_rip,
                        // RIP is the return address; the difference is the
                        // encoded length including any prefixes.
                        len: resume.wrapping_sub(insn_rip).min(15) as u32,
                        insn: match insn {
                            X86SyscallInsn::Syscall => RAX_SYSCALL_INSN_SYSCALL,
                            X86SyscallInsn::Sysenter => RAX_SYSCALL_INSN_SYSENTER,
                        },
                        imm: 0,
                    },
                    X86UserTrap::Event(event) => UserTrap::Exception {
                        vector: u32::from(event.vector),
                        pc: event.insn_rip,
                        return_pc: event.return_rip,
                        syndrome: event.error_code,
                        software: event.source == X86EventSource::SoftwareInterrupt,
                        // #UD.
                        undefined: event.vector == 6,
                    },
                })
            }
            #[cfg(feature = "guest-arm")]
            Vcpu::Arm64User(core) => core.take_user_trap().map(|trap| match trap {
                A64UserTrap::Svc { imm, pc } => UserTrap::Syscall {
                    pc,
                    len: 4,
                    insn: RAX_SYSCALL_INSN_SVC,
                    imm: u32::from(imm),
                },
                A64UserTrap::Aarch32Svc { imm, pc, len } => UserTrap::Syscall {
                    pc,
                    len: u32::from(len),
                    insn: RAX_SYSCALL_INSN_SVC,
                    imm,
                },
                A64UserTrap::Exception { ec, iss, pc } => UserTrap::Exception {
                    vector: u32::from(ec),
                    pc,
                    return_pc: pc,
                    syndrome: Some(u64::from(iss)),
                    software: matches!(ec, A64_EC_BRK | A64_EC_BKPT32),
                    undefined: !matches!(ec, A64_EC_BRK | A64_EC_BKPT32),
                },
            }),
            #[cfg(feature = "guest-riscv")]
            Vcpu::RiscvUser(core) => core.take_user_trap().map(|trap| match trap {
                RvUserTrap::Ecall { pc } => UserTrap::Syscall {
                    pc,
                    len: 4,
                    insn: RAX_SYSCALL_INSN_ECALL,
                    imm: 0,
                },
                RvUserTrap::Exception {
                    cause: code,
                    tval,
                    pc,
                } => UserTrap::Exception {
                    vector: code.min(u64::from(u32::MAX)) as u32,
                    pc,
                    return_pc: pc,
                    syndrome: Some(tval),
                    software: code == cause::BREAKPOINT,
                    undefined: code == cause::ILLEGAL_INSTR,
                },
            }),
        }
    }

    /// Discards cached decodes and compiled code for `[start, start + len)`
    /// after a host write or a permission change. User mode maps linear
    /// addresses to guest memory one-to-one, so the range is both. The
    /// AArch64 and RV64 user cores interpret without code caches keyed by
    /// guest address.
    pub(crate) fn invalidate_code(&mut self, start: u64, len: u64) {
        #[cfg(feature = "guest-x86_64")]
        if let Vcpu::X86User(core) = self {
            core.invalidate_code_range(start, len);
        }
    }

    /// Discards every cached decode and compiled region.
    pub(crate) fn invalidate_all_code(&mut self) {
        #[cfg(feature = "guest-x86_64")]
        if let Vcpu::X86User(core) = self {
            core.invalidate_all_code();
        }
    }

    pub(crate) fn arm_user_state(&self) -> Option<crate::arm_user::ArmUserState> {
        match self {
            #[cfg(feature = "guest-arm")]
            Self::ArmUser(core) => Some(core.user_state()),
            _ => None,
        }
    }

    pub(crate) fn set_arm_user_state(&mut self, state: crate::arm_user::ArmUserState) {
        #[cfg(feature = "guest-arm")]
        if let Self::ArmUser(core) = self {
            core.set_user_state(state);
        }
    }
}

impl Deref for Vcpu {
    type Target = dyn VCpu;

    fn deref(&self) -> &Self::Target {
        match self {
            Vcpu::System(core) => core.as_ref(),
            #[cfg(feature = "guest-x86_64")]
            Vcpu::X86User(core) => core.as_ref(),
            #[cfg(feature = "guest-arm")]
            Vcpu::Arm64User(core) => core.as_ref(),
            #[cfg(feature = "guest-arm")]
            Vcpu::ArmUser(core) => core.as_ref(),
            #[cfg(feature = "guest-riscv")]
            Vcpu::RiscvUser(core) => core.as_ref(),
        }
    }
}

impl DerefMut for Vcpu {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Vcpu::System(core) => core.as_mut(),
            #[cfg(feature = "guest-x86_64")]
            Vcpu::X86User(core) => core.as_mut(),
            #[cfg(feature = "guest-arm")]
            Vcpu::Arm64User(core) => core.as_mut(),
            #[cfg(feature = "guest-arm")]
            Vcpu::ArmUser(core) => core.as_mut(),
            #[cfg(feature = "guest-riscv")]
            Vcpu::RiscvUser(core) => core.as_mut(),
        }
    }
}
