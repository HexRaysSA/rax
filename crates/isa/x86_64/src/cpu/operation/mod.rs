//! Instructions of native regions that the runtime completes.
//!
//! The compiler of a region decodes each of them once, with its operands. The
//! functions that execute them are those of the interpreter, which decodes the
//! operands in front of each execution.

mod decode;
#[cfg(test)]
mod tests;

use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_smir::lift::x86_64::X87Form;

use super::X86_64Vcpu;
use crate::decode::{MemoryOperand, Operand, StateTransfer};
use crate::execute::control::{self, FarPointer, FarTransfer};
use crate::execute::data::{self, FrameSize};
use crate::execute::fpu;
use crate::execute::io::{self, Port, StringPort};
use crate::execute::system::{
    self, DescriptorTableRegister, SystemSelector, X86SegmentLoadTarget, X86SelectorQueryAccess,
    X86SelectorVerifyAccess,
};

/// An instruction with its operands. Numbers of registers include all extensions,
/// and sizes are in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operation {
    /// IN
    Input { port: Port, size: u8 },
    /// OUT
    Output { port: Port, size: u8 },
    /// INS
    StringInput(StringPort),
    /// OUTS
    StringOutput(StringPort),

    /// MOV to a segment register
    MoveToSegment {
        target: X86SegmentLoadTarget,
        source: Operand,
        size: u8,
    },
    /// LDS, LES, LFS, LGS and LSS
    LoadFarPointer {
        target: X86SegmentLoadTarget,
        register: u8,
        source: MemoryOperand,
        op_size: u8,
    },
    /// POP of a segment register
    PopSegment {
        target: X86SegmentLoadTarget,
        op_size: u8,
    },

    /// SLDT and STR
    StoreSystemSelector {
        selector: SystemSelector,
        destination: Operand,
        op_size: u8,
    },
    /// LLDT and LTR
    LoadSystemSelector {
        selector: SystemSelector,
        source: Operand,
    },
    /// VERR and VERW
    VerifySelector {
        access: X86SelectorVerifyAccess,
        source: Operand,
    },
    /// LAR and LSL
    QuerySelector {
        access: X86SelectorQueryAccess,
        register: u8,
        source: Operand,
        op_size: u8,
    },
    /// SGDT and SIDT
    StoreDescriptorTable {
        table: DescriptorTableRegister,
        destination: MemoryOperand,
    },
    /// LGDT and LIDT
    LoadDescriptorTable {
        table: DescriptorTableRegister,
        source: MemoryOperand,
        op_size: u8,
    },
    /// ARPL
    AdjustPrivilegeLevel { register: u8, operand: Operand },

    /// SMSW
    StoreStatusWord { destination: Operand, op_size: u8 },
    /// LMSW
    LoadStatusWord { source: Operand },
    /// CLTS
    ClearTaskSwitched,
    /// MOV from a control register
    ReadControl { control: u8, register: u8 },
    /// MOV to a control register
    WriteControl { control: u8, register: u8 },
    /// MOV from a debug register
    ReadDebug { debug: u8, register: u8 },
    /// MOV to a debug register
    WriteDebug { debug: u8, register: u8 },
    /// XGETBV
    ReadExtendedControl,
    /// XSETBV
    WriteExtendedControl,

    /// INVLPG
    InvalidatePage(MemoryOperand),
    /// INVPCID
    InvalidateProcessContext {
        register: u8,
        descriptor: MemoryOperand,
    },
    /// INVD, WBINVD and WBNOINVD
    MaintainCaches,
    /// CLFLUSH, CLFLUSHOPT and CLWB
    FlushCacheLine(MemoryOperand),
    /// UMONITOR
    MonitorAddress(MemoryOperand),
    /// UMWAIT and TPAUSE, with the register that has their control bits
    WaitForDeadline { control: u8 },
    /// SERIALIZE
    Serialize,
    /// XEND
    EndTransaction,

    /// RDTSC, and RDTSCP if it reads the number of the processor too
    ReadTimeStamp { reads_processor: bool },
    /// RDPMC
    ReadPerformanceCounter,
    /// CPUID
    Identify,
    /// RDMSR
    ReadModelSpecific,
    /// WRMSR
    WriteModelSpecific,
    /// RDRAND and RDSEED
    ReadRandom {
        is_seed: bool,
        register: u8,
        op_size: u8,
    },

    /// FXSAVE, FXRSTOR and the XSAVE family
    TransferState {
        transfer: StateTransfer,
        area: MemoryOperand,
        wide_pointers: bool,
    },
    /// An x87 instruction without a memory operand, by its opcode and ModRM byte
    X87 { encoding: [u8; 2], form: X87Form },

    /// Far JMP and CALL
    TransferFar {
        transfer: FarTransfer,
        pointer: FarPointer,
        offset_size: u8,
    },
    /// Far RET
    ReturnFar { op_size: u8, pop_bytes: u16 },
    /// IRET
    ReturnFromInterrupt { op_size: u8 },
    /// INT
    Interrupt { vector: u8 },
    /// INT3
    Breakpoint,
    /// INT1
    DebugTrap,
    /// INTO
    InterruptOnOverflow,
    /// SYSCALL
    SystemCall,
    /// SYSRET
    SystemReturn { is_64: bool },
    /// SYSENTER
    SystemEnter,
    /// SYSEXIT
    SystemExit { is_64: bool },

    /// ENTER
    EnterFrame(FrameSize),
    /// BOUND
    CheckBounds {
        register: u8,
        bounds: MemoryOperand,
        op_size: u8,
    },
}

impl Operation {
    /// Execute the instruction with `length` bytes at RIP, which moves behind it.
    fn perform(&self, cpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
        match self {
            Self::Input { port, size } => io::port_input(cpu, *port, *size, length),
            Self::Output { port, size } => io::port_output(cpu, *port, *size, length),
            Self::StringInput(operands) => io::string_input(cpu, *operands, length),
            Self::StringOutput(operands) => io::string_output(cpu, *operands, length),

            Self::MoveToSegment {
                target,
                source,
                size,
            } => data::move_to_segment(cpu, *target, source, *size, length),
            Self::LoadFarPointer {
                target,
                register,
                source,
                op_size,
            } => data::load_far_pointer(cpu, *target, *register, source, *op_size, length),
            Self::PopSegment { target, op_size } => {
                data::pop_segment(cpu, *target, *op_size, length)
            }

            Self::StoreSystemSelector {
                selector,
                destination,
                op_size,
            } => system::store_system_selector(cpu, *selector, destination, *op_size, length),
            Self::LoadSystemSelector { selector, source } => {
                system::load_system_selector(cpu, *selector, source, length)
            }
            Self::VerifySelector { access, source } => {
                system::verify_selector(cpu, *access, source, length)
            }
            Self::QuerySelector {
                access,
                register,
                source,
                op_size,
            } => system::query_selector(cpu, *access, *register, source, *op_size, length),
            Self::StoreDescriptorTable { table, destination } => {
                system::store_descriptor_table(cpu, *table, destination, length)
            }
            Self::LoadDescriptorTable {
                table,
                source,
                op_size,
            } => system::load_descriptor_table(cpu, *table, source, *op_size, length),
            Self::AdjustPrivilegeLevel { register, operand } => {
                data::adjust_privilege_level(cpu, *register, operand, length)
            }

            Self::StoreStatusWord {
                destination,
                op_size,
            } => system::store_status_word(cpu, destination, *op_size, length),
            Self::LoadStatusWord { source } => system::load_status_word(cpu, source, length),
            Self::ClearTaskSwitched => system::clear_task_switched(cpu, length),
            Self::ReadControl { control, register } => {
                system::read_control_register(cpu, *control, *register, length)
            }
            Self::WriteControl { control, register } => {
                system::write_control_register(cpu, *control, *register, length)
            }
            Self::ReadDebug { debug, register } => {
                system::read_debug_register(cpu, *debug, *register, length)
            }
            Self::WriteDebug { debug, register } => {
                system::write_debug_register(cpu, *debug, *register, length)
            }
            Self::ReadExtendedControl => system::read_extended_control(cpu, length),
            Self::WriteExtendedControl => system::write_extended_control(cpu, length),

            Self::InvalidatePage(operand) => system::invalidate_page(cpu, operand, length),
            Self::InvalidateProcessContext {
                register,
                descriptor,
            } => system::invalidate_process_context(cpu, *register, descriptor, length),
            Self::MaintainCaches => system::maintain_caches(cpu, length),
            Self::FlushCacheLine(operand) => system::flush_cache_line(cpu, operand, length),
            Self::MonitorAddress(operand) => system::monitor_address(cpu, operand, length),
            Self::WaitForDeadline { control } => system::wait_for_deadline(cpu, *control, length),
            Self::Serialize => system::serialize(cpu, length),
            Self::EndTransaction => system::end_transaction(cpu),

            Self::ReadTimeStamp { reads_processor } => {
                system::read_time_stamp(cpu, *reads_processor, length)
            }
            Self::ReadPerformanceCounter => system::read_performance_counter(cpu, length),
            Self::Identify => system::execute_cpuid(cpu, length),
            Self::ReadModelSpecific => system::execute_rdmsr(cpu, length),
            Self::WriteModelSpecific => system::execute_wrmsr(cpu, length),
            Self::ReadRandom {
                is_seed,
                register,
                op_size,
            } => system::read_random(cpu, *is_seed, *register, *op_size, length),

            Self::TransferState {
                transfer,
                area,
                wide_pointers,
            } => cpu.execute_state_transfer(*transfer, area, *wide_pointers, length),
            Self::X87 { encoding, form } => {
                fpu::execute_escape(cpu, *encoding, *form, None, length)
            }

            Self::TransferFar {
                transfer,
                pointer,
                offset_size,
            } => control::transfer_far(cpu, *transfer, pointer, *offset_size, length),
            Self::ReturnFar { op_size, pop_bytes } => {
                control::return_far(cpu, *op_size, *pop_bytes)
            }
            Self::ReturnFromInterrupt { op_size } => control::execute_iret(cpu, *op_size, length),
            Self::Interrupt { vector } => control::execute_int(cpu, *vector, length),
            Self::Breakpoint => control::execute_int3(cpu, length),
            Self::DebugTrap => control::execute_int1(cpu, length),
            Self::InterruptOnOverflow => control::execute_into(cpu, length),
            Self::SystemCall => system::execute_syscall(cpu, length),
            Self::SystemReturn { is_64 } => system::execute_sysret(cpu, *is_64),
            Self::SystemEnter => system::execute_sysenter(cpu, length),
            Self::SystemExit { is_64 } => system::execute_sysexit(cpu, *is_64),

            Self::EnterFrame(frame) => data::enter_frame(cpu, *frame, length),
            Self::CheckBounds {
                register,
                bounds,
                op_size,
            } => data::check_bounds(cpu, *register, bounds, *op_size, length),
        }
    }
}

impl X86_64Vcpu {
    /// Like [`Self::step`] for the instruction at RIP, which is `operation` with
    /// `length` bytes. The caller knows that the code and the mode have not
    /// changed since [`Operation::decode`].
    pub(super) fn step_operation(
        &mut self,
        operation: &Operation,
        length: u64,
    ) -> Result<Option<VcpuExit>> {
        self.attempt(|cpu| {
            cpu.begin_instruction();
            let result = operation.perform(cpu, length);
            cpu.end_attempt(length as usize, &result);
            result
        })
    }
}
