use super::X86_64Lowerer;
#[cfg(windows)]
use super::X86Emitter;
use super::jit::SharedCode;
use crate::regalloc::PhysReg;
#[cfg(windows)]
use rax_smir::ir::types::OpWidth;
use rax_smir::lower::x86_64::helper_abi::emit_host_c_call;

impl X86_64Lowerer {
    pub(super) fn emit_host_c_helper_call(&mut self, offset: u32) {
        self.helper_call_count += 1;
        self.note_helper_retirement(offset as i32);
        #[cfg(not(windows))]
        {
            self.code.emit_bytes(&[0xff, 0x90]);
            self.code.emit_u32(offset);
            self.emit_look_behind_helper();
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
                offset == crate::X86_GUEST_LOAD_FN_OFFSET as u32,
            );
        }
    }

    pub(super) fn emit_host_c_helper_reg(&mut self, target: PhysReg, returns_pair: bool) {
        self.helper_call_count += 1;
        emit_host_c_call(&mut self.code, target, returns_pair);
        self.emit_look_behind_helper();
    }

    /// A request that a helper has made ends the region at the next loop edge.
    /// The results of the helper stay as they are.
    fn emit_look_behind_helper(&mut self) {
        if self.looks_for_requests {
            self.emit_shared_call(SharedCode::LookForRequest);
        }
    }

    /// `CALL RAX` to a Rust leaf function with the System V ABI.
    pub(super) fn emit_sysv_leaf_call_rax(&mut self) {
        self.helper_call_count += 1;
        self.code.emit_bytes(&[0xFF, 0xD0]);
    }
}

#[cfg(all(test, feature = "smir-jit", target_arch = "x86_64"))]
mod tests;
