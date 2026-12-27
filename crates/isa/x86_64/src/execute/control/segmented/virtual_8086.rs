//! Entry to virtual-8086 mode and its own INT n and IRET (Intel SDM 086
//! Vol. 3B, chapter 22).

use crate::cpu::X86_64Vcpu;
use crate::execute::system::{X86StackFlagsState, evaluate_x86_pop_flags, x86_real_mode_segment};
use crate::flags;
use rax_core::width::OpWidth;

use super::{Frame, Stack, TransferFault};

const CR4_VME: u64 = 1 << 0;
/// Offset of the I/O map base in a 32-bit TSS.
const TSS_IO_MAP_BASE: u64 = 0x66;
/// Size of the software interrupt redirection bit map, which ends at the I/O
/// permission bit map.
const REDIRECTION_MAP_SIZE: u64 = 32;
/// EFLAGS that an entry to virtual-8086 mode loads: all of the defined ones.
const LOADED_FLAGS: u64 = 0x3F_7FD5;

impl X86_64Vcpu {
    fn iopl(&self) -> u64 {
        (self.regs.rflags & flags::bits::IOPL_MASK) >> 12
    }

    /// Continue the task in virtual-8086 mode whose frame an IRET has read up to
    /// `image`, the flags. The rest of the frame is at `stack`.
    pub(super) fn return_to_virtual_8086(
        &mut self,
        mut stack: Stack,
        selector: u16,
        offset: u64,
        image: u64,
    ) -> Result<(), TransferFault> {
        // ESP, SS, ES, DS, FS and GS.
        let mut frame = [0_u64; 6];
        for element in &mut frame {
            *element = self.pop_element(&mut stack, 4)?;
        }
        let code = x86_real_mode_segment(selector, true);
        if offset > u64::from(code.limit) {
            return Err(TransferFault::general_protection(0));
        }

        let segment = |element: u64| x86_real_mode_segment(element as u16, true);
        self.sregs.cs = code;
        self.regs.rip = offset;
        self.regs.rflags = (image & LOADED_FLAGS) | 2;
        self.clear_lazy_flags();
        self.regs.rsp = frame[0];
        self.sregs.ss = segment(frame[1]);
        self.sregs.es = segment(frame[2]);
        self.sregs.ds = segment(frame[3]);
        self.sregs.fs = segment(frame[4]);
        self.sregs.gs = segment(frame[5]);
        Ok(())
    }

    /// IRET in virtual-8086 mode.
    ///
    /// The operation of IRET raises #GP(0) at every IOPL below 3. Vol. 3B,
    /// 22.3.3.5, lets an IRET end a handler that INT n has entered with VME at
    /// such an IOPL, and the frame of this INT n has VIF in the position of IF.
    /// This is the behavior of the operand size 16: IRET loads the flags like
    /// POPF does.
    pub(super) fn return_interrupt_virtual_8086(
        &mut self,
        width: OpWidth,
    ) -> Result<(), TransferFault> {
        let is_virtual = self.iopl() < 3;
        if is_virtual && (self.sregs.cr4 & CR4_VME == 0 || width != OpWidth::W16) {
            return Err(TransferFault::general_protection(0));
        }
        let size = width.bytes() as u8;
        let mut stack = Stack::current(self);
        let offset = self.pop_element(&mut stack, size)?;
        let selector = self.pop_element(&mut stack, size)? as u16;
        let image = self.pop_element(&mut stack, size)?;
        let state = X86StackFlagsState {
            cr0: self.sregs.cr0,
            cr4: self.sregs.cr4,
            rflags: self.regs.rflags,
            cpl: 3,
        };
        // Neither instruction loads VM, IOPL, VIF or VIP at IOPL 3. POPFD clears RF,
        // and IRETD loads it.
        let mut flags = evaluate_x86_pop_flags(state, size, image)
            .map_err(|_| TransferFault::general_protection(0))?;
        if width == OpWidth::W32 {
            flags |= image & flags::bits::RF;
        }
        self.enter_real_mode_code(selector, offset)?;
        self.regs.rsp = stack.rsp();
        self.regs.rflags = flags;
        self.clear_lazy_flags();
        Ok(())
    }

    /// INT n in virtual-8086 mode. Returns `false` if the interrupt goes through
    /// the IDT, and otherwise enters the 8086 handler (Vol. 2A, INT n, and
    /// Vol. 3B, 22.3.3).
    pub(in crate::execute::control) fn interrupt_virtual_8086(
        &mut self,
        vector: u8,
    ) -> Result<bool, TransferFault> {
        let iopl = self.iopl();
        if self.sregs.cr4 & CR4_VME == 0 {
            return if iopl < 3 {
                Err(TransferFault::general_protection(0))
            } else {
                Ok(false)
            };
        }
        if self.interrupt_leaves_virtual_8086(vector)? {
            return if iopl < 3 {
                Err(TransferFault::general_protection(0))
            } else {
                Ok(false)
            };
        }

        let mut target = [0_u8; 4];
        self.mmu
            .read_supervisor(u64::from(vector) * 4, &mut target, &self.sregs)?;
        let offset = u16::from_le_bytes([target[0], target[1]]);
        let selector = u16::from_le_bytes([target[2], target[3]]);

        self.materialize_flags();
        let rflags = self.regs.rflags;
        // At IOPL 3 the program owns IF. At other levels VIF stands for it.
        let (image, disabled) = if iopl == 3 {
            (rflags, flags::bits::IF)
        } else {
            let is_enabled = rflags & flags::bits::VIF != 0;
            let mut image = (rflags | flags::bits::IOPL_MASK) & !flags::bits::IF;
            if is_enabled {
                image |= flags::bits::IF;
            }
            (image, flags::bits::VIF)
        };
        let mut frame = Frame::new(Stack::current(self), 2);
        let return_address = [u64::from(self.sregs.cs.selector), self.regs.rip];
        if !(frame.push(&[image]) && frame.push(&return_address)) {
            return Err(TransferFault::stack(0));
        }
        self.preflight_frame(&frame, 3)?;
        self.write_frame(&frame, 3)?;
        self.regs.rsp = frame.stack.rsp();
        self.regs.rflags &= !(disabled | flags::bits::TF | flags::bits::RF);
        self.enter_real_mode_code(selector, u64::from(offset))?;
        Ok(true)
    }

    /// Whether the redirection bit map of the TSS sends the software interrupt
    /// `vector` to protected mode. A TSS without a bit map raises #GP(0) like one
    /// without an I/O permission bit map.
    fn interrupt_leaves_virtual_8086(&mut self, vector: u8) -> Result<bool, TransferFault> {
        let fault = TransferFault::general_protection(0);
        let limit = u64::from(self.sregs.tr.limit);
        if self.current_tss_format() != Some(true) || limit < TSS_IO_MAP_BASE + 1 {
            return Err(fault);
        }
        let mut map_base = [0_u8; 2];
        self.mmu.read_supervisor(
            self.sregs.tr.base.wrapping_add(TSS_IO_MAP_BASE),
            &mut map_base,
            &self.sregs,
        )?;
        let map = u64::from(u16::from_le_bytes(map_base)).checked_sub(REDIRECTION_MAP_SIZE);
        let Some(offset) = map
            .map(|map| map + u64::from(vector >> 3))
            .filter(|&offset| offset <= limit)
        else {
            return Err(fault);
        };
        let mut byte = [0_u8; 1];
        self.mmu.read_supervisor(
            self.sregs.tr.base.wrapping_add(offset),
            &mut byte,
            &self.sregs,
        )?;
        Ok(byte[0] >> (vector & 7) & 1 != 0)
    }
}
