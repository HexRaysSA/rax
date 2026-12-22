//! Retirement of intercepted instructions and the HLT activity state.

use super::{retirement, sync_exit};
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{hv_vmx_vmcs_field_t, hv_x86_reg_t};
use crate::hvf::x86_64::native::registers::convert::{
    read_register, vmcs_read, vmcs_write, write_register,
};
use rax_core::{Error, Result};

impl HvfCore {
    /// Retire the complete instruction encoding supplied by the VM exit.
    pub(in crate::hvf::x86_64::native) fn advance_current_instruction(&self) -> Result<()> {
        let length = vmcs_read(
            self.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_EXIT_INSTRUCTION_LENGTH,
        )?;
        self.advance_rip(length)
    }

    pub(in crate::hvf::x86_64::native) fn advance_rip(&self, bytes: u64) -> Result<()> {
        self.retire_boundary(Some(bytes))
    }

    pub(super) fn retire_boundary(&self, length: Option<u64>) -> Result<()> {
        self.native_step.ready().map_err(Error::Emulator)?;
        struct Access<'a> {
            vcpu: &'a HvfCore,
            next: Option<u64>,
        }
        impl retirement::Access for Access<'_> {
            type Error = Error;
            fn rflags(&mut self) -> Result<u64> {
                read_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_RFLAGS)
            }
            fn debug_control(&mut self) -> Result<u64> {
                vmcs_read(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_DEBUGCTL,
                )
            }
            fn pending_debug(&mut self) -> Result<u64> {
                vmcs_read(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_PENDING_DBG_EXCEPTIONS,
                )
            }
            fn write_rflags(&mut self, value: u64) -> Result<()> {
                write_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_RFLAGS, value)
            }
            fn write_pending_debug(&mut self, value: u64) -> Result<()> {
                vmcs_write(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_PENDING_DBG_EXCEPTIONS,
                    value,
                )
            }
            fn interruptibility(&mut self) -> Result<u64> {
                vmcs_read(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_INTERRUPTIBILITY_STATE,
                )
            }
            fn advance_ip(&mut self) -> Result<()> {
                if let Some(next) = self.next {
                    write_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_RIP, next)?;
                }
                Ok(())
            }
            fn write_interruptibility(&mut self, value: u64) -> Result<()> {
                vmcs_write(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_INTERRUPTIBILITY_STATE,
                    value,
                )
            }
        }
        let retired = if let Some(bytes) = length {
            let rip = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RIP)?;
            let efer = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_EFER)?;
            let cs = vmcs_read(
                self.vcpu_id,
                hv_vmx_vmcs_field_t::VMCS_GUEST_CS_ACCESS_RIGHTS,
            )?;
            let bits = sync_exit::code_width(efer, cs);
            let next = sync_exit::next_ip(rip, bytes, bits).map_err(|reason| {
                Error::Emulator(format!(
                    "invalid HVF instruction advance:{reason:?},length={bytes},bits={bits}"
                ))
            })?;
            retirement::complete(&mut Access {
                vcpu: self,
                next: Some(next),
            })
        } else {
            retirement::complete_string_iteration(&mut Access {
                vcpu: self,
                next: None,
            })
        };
        retired.map_err(|error| Error::Emulator(self.native_step.poison(error.to_string())))?;
        // VMX monitor-trap boundaries also occur after a successful REP iteration.
        self.native_step.complete_instruction();
        Ok(())
    }

    pub(super) fn wake(&mut self) {
        if self.native_step.ready().is_err() {
            return;
        }
        if let Err(error) = sync_exit::wake(self) {
            self.native_step.poison(error.to_string());
        }
    }
}

impl sync_exit::HaltAccess for HvfCore {
    type Error = Error;
    fn advance_current_instruction(&mut self) -> Result<()> {
        HvfCore::advance_current_instruction(self)
    }
    fn set_halted(&mut self, halted: bool) -> Result<()> {
        vmcs_write(
            self.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_GUEST_ACTIVITY_STATE,
            u64::from(halted),
        )?;
        self.halted = halted;
        Ok(())
    }
}
