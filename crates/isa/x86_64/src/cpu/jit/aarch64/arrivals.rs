//! The registers at arrivals that lead to a region, see
//! [`arrivals`](rax_smir::runtime::arrivals).

use rax_smir::ir::types::{ArchReg, VReg, X86Reg};
use rax_state::snapshot::Registers;

use crate::cpu::X86_64Vcpu;

/// General-purpose registers without those of Intel APX.
const REGISTERS: usize = 16;

pub(super) type ArrivalTable = rax_smir::runtime::arrivals::ArrivalTable<REGISTERS>;

fn general_registers(registers: &Registers) -> [u64; REGISTERS] {
    let Registers {
        rax,
        rcx,
        rdx,
        rbx,
        rsp,
        rbp,
        rsi,
        rdi,
        r8,
        r9,
        r10,
        r11,
        r12,
        r13,
        r14,
        r15,
        ..
    } = *registers;
    [
        rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15,
    ]
}

impl X86_64Vcpu {
    /// Note an arrival at RIP, for which no region exists.
    pub(in crate::cpu) fn jit_note_arrival(&mut self) {
        let registers = general_registers(&self.regs);
        self.jit_host.arrivals.add(self.regs.rip, &registers);
    }

    /// The registers whose page has changed at many arrivals at `target`, which gets a
    /// region now.
    pub(super) fn jit_take_moving_registers(&mut self, target: u64) -> Vec<VReg> {
        let moving = self.jit_host.arrivals.take_moving(target);
        let register = |number| VReg::Arch(ArchReg::X86(X86Reg::gpr(number as u8)));
        moving.into_iter().map(register).collect()
    }
}
