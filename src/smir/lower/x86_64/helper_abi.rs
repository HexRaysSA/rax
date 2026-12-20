use super::X86_64Lowerer;
#[cfg(windows)]
use super::X86Emitter;
#[cfg(windows)]
use crate::smir::ir::types::OpWidth;
use crate::smir::lower::regalloc::PhysReg;
use rax_smir::lower::x86_64::helper_abi::emit_host_c_call;

impl X86_64Lowerer {
    pub(super) fn emit_host_c_helper_call(&mut self, offset: u32) {
        #[cfg(not(windows))]
        {
            self.code.emit_bytes(&[0xff, 0x90]);
            self.code.emit_u32(offset);
        }
        #[cfg(windows)]
        {
            X86Emitter::new(&mut self.code).emit_mov_rm(
                PhysReg::R11,
                PhysReg::Rax,
                offset as i32,
                OpWidth::W64,
            );
            self.emit_host_c_helper_reg(
                PhysReg::R11,
                offset == crate::smir::lower::X86_GUEST_LOAD_FN_OFFSET as u32,
            );
        }
    }

    pub(super) fn emit_host_c_helper_reg(&mut self, target: PhysReg, returns_pair: bool) {
        emit_host_c_call(&mut self.code, target, returns_pair);
    }
}

#[cfg(all(test, feature = "smir-jit", target_arch = "x86_64"))]
mod tests;
