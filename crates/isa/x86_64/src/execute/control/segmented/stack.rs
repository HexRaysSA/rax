//! Stacks outside 64-bit mode and the frames of far transfers.

use crate::cpu::X86_64Vcpu;
use crate::privilege;
use rax_core::error::{MemoryAccessKind, Result};
use rax_model_x86_64::control::far::selector_error_code;
use rax_state::snapshot::Segment;

use super::{DescriptorMark, LoadedStack, TransferFault};

const TYPE_EXPAND_DOWN: u8 = 0x4;
const TYPE_CODE: u8 = 0x8;
const TYPE_WRITABLE: u8 = 0x2;
/// Limit of each segment in real mode and in virtual-8086 mode.
const REAL_MODE_LIMIT: u32 = 0xFFFF;

/// A stack segment with a stack pointer of its own. A far transfer moves this
/// one while it reads or writes its frame.
#[derive(Clone, Debug)]
pub(crate) struct Stack {
    pub(crate) segment: Segment,
    /// RSP, whose bits above the stack-address size do not change.
    rsp: u64,
}

impl Stack {
    pub(crate) fn new(segment: Segment, rsp: u64) -> Self {
        Self { segment, rsp }
    }

    /// The stack of the running code.
    pub(crate) fn current(vcpu: &X86_64Vcpu) -> Self {
        let mut segment = vcpu.sregs.ss.clone();
        if vcpu.has_real_mode_segments() {
            segment.limit = REAL_MODE_LIMIT;
            segment.type_ = TYPE_WRITABLE;
        }
        Self::new(segment, vcpu.regs.rsp)
    }

    /// RSP for the commit.
    pub(crate) fn rsp(&self) -> u64 {
        self.rsp
    }

    fn mask(&self) -> u64 {
        if self.segment.db {
            u64::from(u32::MAX)
        } else {
            u64::from(u16::MAX)
        }
    }

    fn set_pointer(&mut self, pointer: u64) {
        self.rsp = if self.segment.db {
            pointer & self.mask()
        } else {
            (self.rsp & !self.mask()) | (pointer & self.mask())
        };
    }

    /// Linear address of the `width` bytes at the stack pointer, or `None` if
    /// they are not inside of the segment.
    fn linear(&self, width: u8) -> Option<u64> {
        let offset = self.rsp & self.mask();
        let last = offset + u64::from(width) - 1;
        let limit = u64::from(self.segment.limit);
        let is_inside = last <= self.mask()
            && if self.segment.type_ & TYPE_EXPAND_DOWN != 0 {
                offset > limit
            } else {
                last <= limit
            };
        is_inside.then(|| self.segment.base.wrapping_add(offset) & u64::from(u32::MAX))
    }

    /// Remove `bytes` without reading them.
    pub(crate) fn skip(&mut self, bytes: u16) {
        self.set_pointer(self.rsp.wrapping_add(u64::from(bytes)));
    }

    /// Remove one element and return its linear address.
    pub(crate) fn pop(&mut self, width: u8) -> Option<u64> {
        let linear = self.linear(width)?;
        self.set_pointer(self.rsp.wrapping_add(u64::from(width)));
        Some(linear)
    }

    /// Make room for one element and return its linear address.
    fn push(&mut self, width: u8) -> Option<u64> {
        self.set_pointer(self.rsp.wrapping_sub(u64::from(width)));
        self.linear(width)
    }
}

/// Elements for a stack that no access has written yet.
pub(crate) struct Frame {
    pub(crate) stack: Stack,
    width: u8,
    /// Linear address and value of each element.
    elements: Vec<(u64, u64)>,
}

impl Frame {
    /// An empty frame of elements with `width` bytes.
    pub(crate) fn new(stack: Stack, width: u8) -> Self {
        Self {
            stack,
            width,
            elements: Vec::with_capacity(10),
        }
    }

    /// Add `values`. Returns `false` if the stack has no room for one of them.
    pub(crate) fn push(&mut self, values: &[u64]) -> bool {
        values.iter().all(|&value| {
            let linear = self.stack.push(self.width);
            self.elements.extend(linear.map(|address| (address, value)));
            linear.is_some()
        })
    }
}

impl X86_64Vcpu {
    /// Read the element at the top of `stack` with the privilege of the running
    /// code.
    pub(super) fn pop_element(
        &mut self,
        stack: &mut Stack,
        width: u8,
    ) -> std::result::Result<u64, TransferFault> {
        let address = stack.pop(width).ok_or(TransferFault::stack(0))?;
        Ok(self.read_mem(address, width)?)
    }

    /// Raise #AC for the pushes of a far CALL that stays at CPL 3. The frame of an
    /// inner level has no alignment checks.
    pub(super) fn check_call_frame_alignment(&self, frame: &Frame, level: u8) -> Result<()> {
        if level != 3 {
            return Ok(());
        }
        frame.elements.iter().try_for_each(|&(address, _)| {
            self.check_alignment(address, frame.width, MemoryAccessKind::Write)
        })
    }

    /// Check that code with the privilege `level` can write `frame`.
    pub(crate) fn preflight_frame(&mut self, frame: &Frame, level: u8) -> Result<()> {
        let mut access = self.sregs.clone();
        privilege::set_cpl(&mut access, level);
        for &(address, _) in &frame.elements {
            self.mmu
                .preflight_write_range(address, usize::from(frame.width), &access)?;
        }
        Ok(())
    }

    pub(crate) fn write_frame(&mut self, frame: &Frame, level: u8) -> Result<()> {
        let mut access = self.sregs.clone();
        privilege::set_cpl(&mut access, level);
        for &(address, value) in &frame.elements {
            let bytes = value.to_le_bytes();
            self.mmu
                .write(address, &bytes[..usize::from(frame.width)], &access)?;
        }
        Ok(())
    }

    /// The stack for the privilege `level` from the current TSS. `external` is
    /// the EXT bit of its error codes (Intel SDM 086 Vol. 2A, INT n,
    /// "INTER-PRIVILEGE-LEVEL-INTERRUPT").
    pub(crate) fn load_inner_stack(
        &mut self,
        level: u8,
        external: u32,
    ) -> std::result::Result<LoadedStack, TransferFault> {
        let tss_fault =
            TransferFault::invalid_tss(selector_error_code(self.sregs.tr.selector) | external);
        let Some(is_wide) = self.current_tss_format() else {
            return Err(tss_fault);
        };
        let (offset, pointer_size) = if is_wide {
            (4 + u64::from(level) * 8, 4)
        } else {
            (2 + u64::from(level) * 4, 2)
        };
        if offset + pointer_size + 1 > u64::from(self.sregs.tr.limit) {
            return Err(tss_fault);
        }
        let address = self.sregs.tr.base.wrapping_add(offset);
        let mut pointer = [0_u8; 4];
        self.mmu
            .read_supervisor(address, &mut pointer[..pointer_size as usize], &self.sregs)?;
        let mut selector = [0_u8; 2];
        self.mmu.read_supervisor(
            address.wrapping_add(pointer_size),
            &mut selector,
            &self.sregs,
        )?;
        let rsp = u64::from(u32::from_le_bytes(pointer));
        let selector = u16::from_le_bytes(selector);
        let (segment, mark) = self.load_stack_segment(selector, level, external)?;
        Ok(LoadedStack {
            stack: Stack::new(segment, rsp),
            mark,
        })
    }

    /// Load the stack segment that a TSS names for code with the privilege
    /// `level`.
    pub(super) fn load_stack_segment(
        &mut self,
        selector: u16,
        level: u8,
        external: u32,
    ) -> std::result::Result<(Segment, DescriptorMark), TransferFault> {
        let error_code = selector_error_code(selector) | external;
        let invalid = || TransferFault::invalid_tss(error_code);
        if (selector & 3) as u8 != level {
            return Err(invalid());
        }
        let address = self
            .far_jump_descriptor_address(selector, 8)
            .map_err(|_| invalid())?;
        let raw = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        let segment = data_segment(selector, raw);
        let is_stack = segment.s
            && segment.type_ & (TYPE_CODE | TYPE_WRITABLE) == TYPE_WRITABLE
            && segment.dpl == level;
        if !is_stack {
            return Err(invalid());
        }
        if !segment.present {
            return Err(TransferFault::stack(error_code));
        }
        Ok((segment, DescriptorMark::new(address, raw)))
    }
}

/// The segment of a code or data descriptor after its load.
pub(super) fn data_segment(selector: u16, raw: u64) -> Segment {
    let is_granular = raw >> 55 & 1 != 0;
    let limit = ((raw & 0xFFFF) | ((raw >> 48 & 0xF) << 16)) as u32;
    Segment {
        base: (raw >> 16 & 0xFF_FFFF) | ((raw >> 56) << 24),
        limit: if is_granular {
            limit << 12 | 0xFFF
        } else {
            limit
        },
        selector,
        type_: (raw >> 40 & 0xF) as u8 | 1,
        present: raw >> 47 & 1 != 0,
        dpl: (raw >> 45 & 3) as u8,
        db: raw >> 54 & 1 != 0,
        s: raw >> 44 & 1 != 0,
        l: false,
        g: is_granular,
        avl: raw >> 52 & 1 != 0,
        unusable: false,
    }
}
