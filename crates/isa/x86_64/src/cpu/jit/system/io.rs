//! Helper-backed scalar port-I/O native exit bridge.

use crate::cpu::{MAX_INSN_LEN, X86_64Vcpu};
use crate::execute::io::IoPermissionState;
use rax_contracts::VcpuExit;
use rax_smir::abi::x86_64::GuestRegs;

/// Validate dynamic I/O permission and publish one packed external exit.
/// No host `IN`/`OUT` opcode is executed. Zero requests exact direct replay;
/// one guarantees that only the append-only `io_request` field was committed.
/// Bit 0 of `transfer` is the output direction, and the bits from 8 are the
/// length of the instruction.
pub(in crate::cpu::jit) unsafe extern "C" fn rax_jit_io(
    state: *mut GuestRegs,
    port: u32,
    size: u32,
    transfer: u32,
) -> u64 {
    let Some(state) = (unsafe { state.as_mut() }) else {
        return 0;
    };
    let (output, length) = (transfer & 0xFF, transfer >> 8);
    if port > u32::from(u16::MAX)
        || !matches!(size, 1 | 2 | 4)
        || output > 1
        || length > MAX_INSN_LEN as u32
        || state.io_request != 0
        || state.cpl > 3
    {
        return 0;
    }
    let Some(vcpu) = (unsafe { (state.ctx as *mut X86_64Vcpu).as_mut() }) else {
        return 0;
    };
    vcpu.sync_paging_controls_from_values(state.ac_flag != 0, state.pkru);
    let permission = IoPermissionState {
        cr0: state.cr0,
        cr3: state.cr3,
        cr4: state.cr4,
        efer: state.efer,
        cpl: state.cpl as u8,
        rflags: state.interrupt_flags,
    };
    if !vcpu.jit_io_permission_allowed(port as u16, size as u8, permission) {
        return 0;
    }

    let value = if output == 0 {
        0
    } else {
        match size {
            1 => u32::from(state.gpr[0] as u8),
            2 => u32::from(state.gpr[0] as u16),
            4 => state.gpr[0] as u32,
            _ => unreachable!("validated scalar I/O width"),
        }
    };
    state.set_io_request(port as u16, size as u8, output != 0, value);
    state.set_io_instruction_length(length as u8);
    1
}

impl X86_64Vcpu {
    /// Convert a helper-published request into the established VMM exit only
    /// after the native trampoline has restored complete architectural state.
    pub(in crate::cpu::jit) fn complete_jit_io_request(&mut self, state: &mut GuestRegs) {
        let length = u64::from(state.io_instruction_length());
        let Some((port, size, output, value)) = state.take_io_request() else {
            return;
        };
        // Native code has left behind the instruction.
        self.attempted_rip = self.regs.rip.wrapping_sub(length);
        self.jit_callout_exit = Some(if output {
            let bytes = value.to_le_bytes();
            VcpuExit::IoOut {
                port,
                data: bytes[..usize::from(size)].to_vec(),
            }
        } else {
            self.set_io_pending_reg(port, size);
            VcpuExit::IoIn { port, size }
        });
    }
}
