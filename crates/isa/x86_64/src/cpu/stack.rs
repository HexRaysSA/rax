use super::*;

impl X86_64Vcpu {
    // NOTE: These must NOT modify RSP if the write fails, otherwise page fault
    // handling will corrupt the stack (RSP gets decremented twice on retry).
    #[inline(always)]
    pub(crate) fn stack_segment_base(&self) -> u64 {
        if self.sregs.cs.l {
            0
        } else {
            self.sregs.ss.base
        }
    }

    #[inline(always)]
    pub(super) fn stack_address_size(&self) -> u8 {
        if self.sregs.cs.l {
            8
        } else if self.sregs.ss.db {
            4
        } else {
            2
        }
    }

    #[inline(always)]
    pub(crate) fn stack_pointer_offset(&self) -> u64 {
        match self.stack_address_size() {
            2 => self.regs.rsp & 0xffff,
            4 => self.regs.rsp & 0xffff_ffff,
            8 => self.regs.rsp,
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub(crate) fn set_stack_pointer_offset(&mut self, value: u64) {
        match self.stack_address_size() {
            2 => {
                self.regs.rsp = (self.regs.rsp & !0xffff) | (value & 0xffff);
            }
            4 => {
                self.regs.rsp = value & 0xffff_ffff;
            }
            8 => {
                self.regs.rsp = value;
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub(crate) fn stack_pointer_wrapping_sub(&self, delta: u64) -> u64 {
        match self.stack_address_size() {
            2 => u64::from((self.stack_pointer_offset() as u16).wrapping_sub(delta as u16)),
            4 => u64::from((self.stack_pointer_offset() as u32).wrapping_sub(delta as u32)),
            8 => self.stack_pointer_offset().wrapping_sub(delta),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub(crate) fn stack_pointer_wrapping_add(&self, delta: u64) -> u64 {
        match self.stack_address_size() {
            2 => u64::from((self.stack_pointer_offset() as u16).wrapping_add(delta as u16)),
            4 => u64::from((self.stack_pointer_offset() as u32).wrapping_add(delta as u32)),
            8 => self.stack_pointer_offset().wrapping_add(delta),
            _ => unreachable!(),
        }
    }

    // The pushes store with `write_mem`, which records the replaced bytes while
    // native code is compared with the interpreter.
    pub(crate) fn push64(&mut self, value: u64) -> Result<()> {
        let new_rsp = self.stack_pointer_wrapping_sub(8);
        self.write_mem(self.stack_linear(new_rsp), value, 8)?;
        self.set_stack_pointer_offset(new_rsp);
        Ok(())
    }

    /// Push a 64-bit value to the stack with supervisor privilege.
    /// Used during exception/interrupt delivery where the kernel stack
    /// is accessed regardless of current CPL.
    pub(super) fn push64_supervisor(&mut self, value: u64) -> Result<()> {
        let new_rsp = self.regs.rsp.wrapping_sub(8);
        self.mmu.write_u64_supervisor(new_rsp, value, &self.sregs)?;
        self.regs.rsp = new_rsp;
        Ok(())
    }

    pub(crate) fn pop64(&mut self) -> Result<u64> {
        let rsp = self.stack_pointer_offset();
        let value = self.mmu.read_u64(self.stack_linear(rsp), &self.sregs)?;
        let new_rsp = self.stack_pointer_wrapping_add(8);
        self.set_stack_pointer_offset(new_rsp);
        Ok(value)
    }

    pub(crate) fn push32(&mut self, value: u32) -> Result<()> {
        let new_rsp = self.stack_pointer_wrapping_sub(4);
        self.write_mem(self.stack_linear(new_rsp), u64::from(value), 4)?;
        self.set_stack_pointer_offset(new_rsp);
        Ok(())
    }

    pub(crate) fn push_segment32(&mut self, value: u16) -> Result<()> {
        let new_rsp = self.stack_pointer_wrapping_sub(4);
        self.write_mem(self.stack_linear(new_rsp), u64::from(value), 2)?;
        self.set_stack_pointer_offset(new_rsp);
        Ok(())
    }

    pub(crate) fn pop32(&mut self) -> Result<u32> {
        let rsp = self.stack_pointer_offset();
        let value = self.mmu.read_u32(self.stack_linear(rsp), &self.sregs)?;
        let new_rsp = self.stack_pointer_wrapping_add(4);
        self.set_stack_pointer_offset(new_rsp);
        Ok(value)
    }

    pub(crate) fn push16(&mut self, value: u16) -> Result<()> {
        let new_rsp = self.stack_pointer_wrapping_sub(2);
        self.write_mem(self.stack_linear(new_rsp), u64::from(value), 2)?;
        self.set_stack_pointer_offset(new_rsp);
        Ok(())
    }

    pub(crate) fn pop16(&mut self) -> Result<u16> {
        let rsp = self.stack_pointer_offset();
        let value = self.mmu.read_u16(self.stack_linear(rsp), &self.sregs)?;
        let new_rsp = self.stack_pointer_wrapping_add(2);
        self.set_stack_pointer_offset(new_rsp);
        Ok(value)
    }

    /// Run `access`, the stack accesses of an instruction with more than one of
    /// them, and restore RSP when it fails. The instruction starts again after a
    /// fault and needs the RSP from in front of its first access.
    pub(crate) fn with_restartable_stack<T>(
        &mut self,
        access: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        let rsp = self.regs.rsp;
        let result = access(self);
        if result.is_err() {
            self.regs.rsp = rsp;
        }
        result
    }
}
