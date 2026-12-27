//! Descriptor validation and state commit for far control transfers.

use crate::cpu::X86_64Vcpu;
use crate::execute::system::X86SystemDescriptorFault;
use crate::execute::system::is_canonical_48;
use crate::linear::is_canonical_range;
use rax_core::error::Error;
use rax_core::width::OpWidth;

pub(super) use rax_model_x86_64::control::far::selector_error_code;

pub(crate) use rax_model_x86_64::control::far::{
    X86FarJumpDescriptor, X86FarJumpTarget, X86FarReturnStack, decode_x86_far_call_descriptor,
    decode_x86_far_call_gate_target, decode_x86_far_jump_call_gate_target,
    decode_x86_far_jump_descriptor, decode_x86_far_return_code, decode_x86_far_return_stack,
    validate_x86_far_call_target_offset, x86_far_jump_is_ia32e_call_gate,
};

/// Direct/JIT execution failures before a far-JMP state commit. Native-only
/// preflight failures deliberately carry no architectural classification: the
/// JIT restores its speculative bookkeeping and replays the instruction in the
/// direct interpreter, which delivers the exact exception or MMIO behavior.
pub(crate) enum X86FarJumpLoadFault {
    Architectural(X86SystemDescriptorFault),
    StackSegment,
    Memory(Error),
    NativeDeopt,
}

impl X86_64Vcpu {
    pub(crate) fn far_jump_descriptor_address(
        &self,
        selector: u16,
        size: u64,
    ) -> Result<u64, X86SystemDescriptorFault> {
        let error_code = selector_error_code(selector);
        if selector & 0xFFFC == 0 {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code: 0 });
        }

        let ti = selector & 4 != 0;
        if ti && (self.sregs.ldt.selector & 0xFFFC == 0 || self.sregs.ldt.unusable) {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
        let (base, limit) = if ti {
            (self.sregs.ldt.base, u64::from(self.sregs.ldt.limit))
        } else {
            (self.sregs.gdt.base, u64::from(self.sregs.gdt.limit))
        };
        let offset = u64::from(selector >> 3) * 8;
        let Some(last_offset) = offset.checked_add(size - 1) else {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        };
        if last_offset > limit {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
        let Some(address) = base.checked_add(offset) else {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        };
        let Some(last) = address.checked_add(size - 1) else {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        };
        if !is_canonical_48(address) || !is_canonical_48(last) {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
        Ok(address)
    }

    pub(crate) fn far_jump_plain_read(
        &mut self,
        address: u64,
        size: usize,
        supervisor: bool,
    ) -> bool {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            let mut sregs = self.sregs.clone();
            if supervisor {
                crate::privilege::set_cpl(&mut sregs, 0);
            }
            return self.mmu.read_range_is_plain_ram(address, size, &sregs);
        }
        #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64")))]
        {
            let _ = (address, size, supervisor);
            false
        }
    }

    /// Whether a helper of native code may store `size` bytes at `address` with the
    /// rights of `cpl`. Such a store does not fault, reaches RAM only, and does not
    /// change code of this CPU, also not through another mapping of its page.
    pub(crate) fn far_transfer_may_store(&mut self, address: u64, size: u8, cpl: u8) -> bool {
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            let Some(last) = address.checked_add(u64::from(size) - 1) else {
                return false;
            };
            let mut sregs = self.sregs.clone();
            crate::privilege::set_cpl(&mut sregs, cpl);
            !self.mmu.store_hits_own_code(address, last, &sregs)
                && self
                    .mmu
                    .write_range_is_plain_ram(address, usize::from(size), &sregs)
        }
        #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64")))]
        {
            let _ = (address, size, cpl);
            false
        }
    }

    pub(crate) fn read_far_jump_descriptor_qword(&mut self, address: u64) -> Result<u64, Error> {
        let value = self.mmu.read_u64_supervisor(address, &self.sregs)?;
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        self.push_jit_mem_trace((0, address, 8, value));
        Ok(value)
    }

    pub(crate) fn write_far_jump_descriptor_qword(
        &mut self,
        address: u64,
        value: u64,
    ) -> Result<(), Error> {
        self.mmu.write_u64_supervisor(address, value, &self.sregs)?;
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        self.push_jit_mem_trace((1, address, 8, value));
        Ok(())
    }

    fn read_far_jump_descriptor(
        &mut self,
        selector: u16,
        size: u64,
        native_preflight: bool,
    ) -> Result<(u64, Option<u64>, u64), X86FarJumpLoadFault> {
        let address = self
            .far_jump_descriptor_address(selector, size)
            .map_err(X86FarJumpLoadFault::Architectural)?;
        if native_preflight && !self.far_jump_plain_read(address, size as usize, true) {
            return Err(X86FarJumpLoadFault::NativeDeopt);
        }
        let low = self
            .read_far_jump_descriptor_qword(address)
            .map_err(X86FarJumpLoadFault::Memory)?;
        let high = if size == 16 {
            Some(
                self.read_far_jump_descriptor_qword(address.wrapping_add(8))
                    .map_err(X86FarJumpLoadFault::Memory)?,
            )
        } else {
            None
        };
        Ok((low, high, address))
    }

    fn commit_far_jump_target(
        &mut self,
        descriptor_address: u64,
        old_low: u64,
        target: X86FarJumpTarget,
        native_preflight: bool,
    ) -> Result<(), X86FarJumpLoadFault> {
        if old_low != target.accessed_low {
            if native_preflight && !self.far_transfer_may_store(descriptor_address, 8, 0) {
                return Err(X86FarJumpLoadFault::NativeDeopt);
            }
            // Verification currently restores logged stores through the guest
            // access path. At CPL3 a supervisor-only descriptor would therefore
            // be impossible to undo safely; fail closed and let direct replay
            // perform the implicit accessed-bit transition once.
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            if native_preflight && self.jit_mem_log_active() && self.sregs.cs.selector & 3 != 0 {
                return Err(X86FarJumpLoadFault::NativeDeopt);
            }
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            self.push_jit_mem_log((descriptor_address, 8, old_low));
            self.write_far_jump_descriptor_qword(descriptor_address, target.accessed_low)
                .map_err(X86FarJumpLoadFault::Memory)?;
        }

        self.sregs.cs = target.segment;
        self.regs.rip = target.offset;
        Ok(())
    }

    /// Execute the IA-32e 64-bit-code-segment form of `FF /5`. Pointer,
    /// descriptor, call-gate, and implicit accessed-bit memory effects all
    /// precede the atomic CS:RIP commit. `stack_segment` selects #SS(0) for a
    /// noncanonical SS-based pointer range. `native_preflight` excludes MMIO,
    /// translation faults, and code-page descriptor writes before a helper can
    /// create an observable access that direct replay would duplicate.
    pub(crate) fn jump_far_long_mode(
        &mut self,
        pointer_address: u64,
        offset_width: OpWidth,
        stack_segment: bool,
        native_preflight: bool,
    ) -> Result<(), X86FarJumpLoadFault> {
        if !self.sregs.cs.l || self.sregs.efer & (1 << 10) == 0 {
            return Err(X86FarJumpLoadFault::NativeDeopt);
        }
        let pointer_size: usize = match offset_width {
            OpWidth::W16 => 4,
            OpWidth::W32 => 6,
            OpWidth::W64 => 10,
            OpWidth::W8 | OpWidth::W128 => return Err(X86FarJumpLoadFault::NativeDeopt),
        };
        if !is_canonical_range(pointer_address, pointer_size as u64) {
            return Err(if stack_segment {
                X86FarJumpLoadFault::StackSegment
            } else {
                X86FarJumpLoadFault::Architectural(X86SystemDescriptorFault::GeneralProtection {
                    error_code: 0,
                })
            });
        }
        if native_preflight && !self.far_jump_plain_read(pointer_address, pointer_size, false) {
            return Err(X86FarJumpLoadFault::NativeDeopt);
        }
        let offset_size = offset_width.bits() as u8 / 8;
        let pointer_offset = self
            .read_mem(pointer_address, offset_size)
            .map_err(X86FarJumpLoadFault::Memory)?;
        let selector = self
            .read_mem(pointer_address.wrapping_add(u64::from(offset_size)), 2)
            .map_err(X86FarJumpLoadFault::Memory)? as u16;
        self.jump_far_ia32e(selector, pointer_offset, offset_width, native_preflight)
    }

    /// Far JMP in 64-bit and compatibility mode to `selector`:`pointer_offset`.
    pub(super) fn jump_far_ia32e(
        &mut self,
        selector: u16,
        pointer_offset: u64,
        offset_width: OpWidth,
        native_preflight: bool,
    ) -> Result<(), X86FarJumpLoadFault> {
        if selector & 0xFFFC == 0 {
            return Err(X86FarJumpLoadFault::Architectural(
                X86SystemDescriptorFault::GeneralProtection { error_code: 0 },
            ));
        }

        let cpl = self.cpl();
        let (mut low, _, mut descriptor_address) =
            self.read_far_jump_descriptor(selector, 8, native_preflight)?;
        let high = if x86_far_jump_is_ia32e_call_gate(low, true) {
            descriptor_address = self
                .far_jump_descriptor_address(selector, 16)
                .map_err(X86FarJumpLoadFault::Architectural)?;
            if native_preflight && !self.far_jump_plain_read(descriptor_address, 16, true) {
                return Err(X86FarJumpLoadFault::NativeDeopt);
            }
            Some(
                self.read_far_jump_descriptor_qword(descriptor_address.wrapping_add(8))
                    .map_err(X86FarJumpLoadFault::Memory)?,
            )
        } else {
            None
        };
        let descriptor = decode_x86_far_jump_descriptor(
            selector,
            low,
            high,
            pointer_offset,
            offset_width,
            cpl,
            true,
        )
        .map_err(X86FarJumpLoadFault::Architectural)?;
        let target = match descriptor {
            X86FarJumpDescriptor::Code(target) => target,
            X86FarJumpDescriptor::CallGate(gate) => {
                let (target_low, _, target_address) =
                    self.read_far_jump_descriptor(gate.selector, 8, native_preflight)?;
                descriptor_address = target_address;
                low = target_low;
                decode_x86_far_jump_call_gate_target(gate.selector, low, gate.offset, cpl)
                    .map_err(X86FarJumpLoadFault::Architectural)?
            }
        };

        self.commit_far_jump_target(descriptor_address, low, target, native_preflight)
    }
}
