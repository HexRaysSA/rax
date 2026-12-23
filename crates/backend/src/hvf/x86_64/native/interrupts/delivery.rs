//! VM-entry fault and interrupt injection through the VMCS.

use super::{event_injection, interrupt_window};
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{hv_vcpuid_t, hv_vmx_vmcs_field_t, hv_x86_reg_t};
use crate::hvf::x86_64::native::registers::convert::{read_register, vmcs_read, vmcs_write};
use crate::hvf::x86_64::native::registers::xsetbv;
use rax_core::{Error, Result};

impl HvfCore {
    pub(in crate::hvf::x86_64::native) fn inject_fault(
        &self,
        fault: xsetbv::XsetbvFault,
    ) -> Result<()> {
        // VM entry uses the actual guest CR0, independently of the guest's
        // MOV-from-CR0 read shadow. Real-address mode never pushes an error code.
        let protected_mode = fault == xsetbv::XsetbvFault::GeneralProtection
            && vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_CR0)? & 1 != 0;
        let (info, error) = fault.injection(protected_mode);
        if let Some(error) = error {
            vmcs_write(
                self.vcpu_id,
                hv_vmx_vmcs_field_t::VMCS_CTRL_VMENTRY_EXCEPTION_ERROR,
                error,
            )?;
        }
        vmcs_write(
            self.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_CTRL_VMENTRY_IRQ_INFO,
            info,
        )
    }

    pub(in crate::hvf::x86_64::native) fn inject_simd_fp_fault(&self, vector: u8) -> Result<()> {
        if !event_injection::inject_fault_without_error(&mut self.event_access(), vector)? {
            return Err(Error::Emulator(
                "VM-entry slot is occupied during an MMIO SIMD floating-point fault".into(),
            ));
        }
        Ok(())
    }

    pub(in crate::hvf::x86_64::native) fn event_access(&self) -> EventAccess<'_> {
        EventAccess { vcpu: self }
    }

    fn inject_event(&mut self, event: event_injection::Event) -> Result<bool> {
        if self.io_ready().is_err() {
            return Ok(false);
        }
        if event == event_injection::Event::Nmi && !self.native_profile()?.virtual_nmis() {
            return Err(Error::InvalidConfig(
                "Intel HVF does not expose virtual NMI blocking".into(),
            ));
        }
        let injected = event_injection::inject(&mut self.event_access(), event)?;
        if injected {
            self.halted = false;
        }
        Ok(injected)
    }

    pub(in crate::hvf::x86_64::native) fn set_interrupt_windows(
        &self,
        mask: u64,
        enabled: bool,
    ) -> Result<bool> {
        struct Controls {
            id: hv_vcpuid_t,
        }
        impl interrupt_window::Access for Controls {
            type Error = Error;
            fn read_controls(&mut self) -> Result<u64> {
                vmcs_read(self.id, hv_vmx_vmcs_field_t::VMCS_CTRL_CPU_BASED)
            }
            fn write_controls(&mut self, value: u64) -> Result<()> {
                vmcs_write(self.id, hv_vmx_vmcs_field_t::VMCS_CTRL_CPU_BASED, value)
            }
        }
        interrupt_window::set_enabled(&mut Controls { id: self.vcpu_id }, mask, enabled).map_err(
            |error| match error {
                interrupt_window::ControlError::Host(error) => error,
                interrupt_window::ControlError::Readback { expected, observed } => {
                    Error::Emulator(format!(
                        "HVF interrupt-window control readback differs: expected {expected:#x}, observed {observed:#x}"
                    ))
                }
            },
        )
    }

    pub(in crate::hvf::x86_64::native) fn inject_interrupt(&mut self, vector: u8) -> Result<bool> {
        self.inject_event(event_injection::Event::Interrupt(vector))
    }

    pub(in crate::hvf::x86_64::native) fn can_inject_interrupt(&self) -> bool {
        if self.io_ready().is_err() {
            return false;
        }
        event_injection::available(
            &mut self.event_access(),
            event_injection::Event::Interrupt(0),
        )
        .unwrap_or(false)
    }

    pub(in crate::hvf::x86_64::native) fn inject_nmi(&mut self) -> Result<bool> {
        self.inject_event(event_injection::Event::Nmi)
    }
}

pub(in crate::hvf::x86_64::native) struct EventAccess<'a> {
    vcpu: &'a HvfCore,
}

impl event_injection::Access for EventAccess<'_> {
    type Error = Error;
    fn entry_information(&mut self) -> Result<u64> {
        vmcs_read(
            self.vcpu.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_CTRL_VMENTRY_IRQ_INFO,
        )
    }
    fn rflags(&mut self) -> Result<u64> {
        read_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_RFLAGS)
    }
    fn interruptibility(&mut self) -> Result<u64> {
        vmcs_read(
            self.vcpu.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_GUEST_INTERRUPTIBILITY_STATE,
        )
    }
    fn write_entry_information(&mut self, information: u64) -> Result<()> {
        vmcs_write(
            self.vcpu.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_CTRL_VMENTRY_IRQ_INFO,
            information,
        )
    }
    fn pending_debug(&mut self) -> Result<u64> {
        vmcs_read(
            self.vcpu.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_GUEST_PENDING_DBG_EXCEPTIONS,
        )
    }
}
