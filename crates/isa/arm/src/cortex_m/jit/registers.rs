//! The exchange of registers between the CPU and native code. `emit` lists
//! what each host register holds.

use rax_smir::abi::aarch64::Aarch64GuestRegs;

use super::emit::{LR, OTHER_SP, SP, SPECIAL, STATUS, special};
use super::plan::{Loc, Mode};
use crate::cortex_m::cpu::CortexMCpu;
use crate::cortex_m::exception::number;
use crate::cortex_m::execute::{XPSR_IT_MASK, XPSR_T};

/// xPSR.Q, GE and IPSR.
const STATUS_MASK: u32 = 0x080F_01FF;
/// The condition flags of xPSR.
const FLAGS_MASK: u32 = 0xF000_0000;

/// The state that selects how code is compiled.
pub(super) fn mode(cpu: &CortexMCpu, poll: bool) -> Mode {
    Mode {
        handler: !cpu.thread_mode,
        privileged: !cpu.thread_mode || cpu.control & 1 == 0,
        process_stack: cpu.thread_mode && cpu.control & 2 != 0,
        unaligned_trap: cpu.scb().unaligned_trap(),
        divide_trap: cpu.scb().div_by_zero_trap(),
        poll,
    }
}

/// Where native code can start or continue. `None` when only the interpreter
/// can execute the next instruction: with EPSR.T clear, with an ITSTATE that
/// no IT instruction sets, or with a stack pointer that is not a multiple of
/// 4, which only the host can set.
pub(super) fn location(cpu: &CortexMCpu) -> Option<Loc> {
    let it = cpu.it_state();
    let runnable =
        cpu.xpsr & XPSR_T != 0 && (it == 0 || it & 0xF != 0) && cpu.current_sp() & 3 == 0;
    runnable.then(|| Loc::new(cpu.pc, it))
}

/// Copies the registers of the CPU into the register file.
pub(super) fn load(cpu: &CortexMCpu, state: &mut Aarch64GuestRegs, mode: Mode) {
    for (register, &value) in state.x.iter_mut().zip(&cpu.regs) {
        *register = u64::from(value);
    }
    let (current, other) = if mode.process_stack {
        (cpu.sp_process, cpu.sp_main)
    } else {
        (cpu.sp_main, cpu.sp_process)
    };
    let negative_priority = cpu.is_active(number::NMI) || cpu.is_active(number::HARD_FAULT);
    let masks = u32::from(cpu.primask) << special::PRIMASK
        | u32::from(cpu.faultmask) << special::FAULTMASK
        | u32::from(cpu.basepri) << special::BASEPRI
        | u32::from(cpu.control) << special::CONTROL
        | u32::from(cpu.event_register) << special::EVENT
        | u32::from(negative_priority) << special::NEGATIVE_PRIORITY
        | u32::from(cpu.reserved) << special::RESERVED;
    let mut set = |register: u8, value: u32| state.x[usize::from(register)] = u64::from(value);
    set(SP, current);
    set(LR, cpu.lr);
    set(STATUS, cpu.xpsr & STATUS_MASK);
    set(SPECIAL, masks);
    set(OTHER_SP, other);
    state.nzcv = u64::from(cpu.xpsr & FLAGS_MASK);
}

/// Copies the register file of code for `mode` into the CPU, which continues at
/// `loc` with EPSR.T as given.
pub(super) fn store(
    cpu: &mut CortexMCpu,
    state: &Aarch64GuestRegs,
    mode: Mode,
    loc: Loc,
    thumb: bool,
) {
    let get = |register: u8| state.x[usize::from(register)] as u32;
    for (value, &register) in cpu.regs.iter_mut().zip(&state.x) {
        *value = register as u32;
    }
    if mode.process_stack {
        (cpu.sp_process, cpu.sp_main) = (get(SP), get(OTHER_SP));
    } else {
        (cpu.sp_main, cpu.sp_process) = (get(SP), get(OTHER_SP));
    }
    cpu.lr = get(LR);
    cpu.pc = loc.pc;
    let it = u32::from(loc.it);
    cpu.xpsr = (cpu.xpsr & !(STATUS_MASK | FLAGS_MASK | XPSR_IT_MASK | XPSR_T))
        | (get(STATUS) & STATUS_MASK)
        | (state.nzcv as u32 & FLAGS_MASK)
        | (it & 3) << 25
        | (it >> 2) << 10
        | if thumb { XPSR_T } else { 0 };
    let masks = get(SPECIAL);
    cpu.primask = masks >> special::PRIMASK & 1 != 0;
    cpu.faultmask = masks >> special::FAULTMASK & 1 != 0;
    cpu.basepri = (masks >> special::BASEPRI) as u8;
    cpu.control = (masks >> special::CONTROL & 3) as u8;
    cpu.event_register = masks >> special::EVENT & 1 != 0;
    cpu.reserved = masks >> special::RESERVED & 1 != 0;
}
