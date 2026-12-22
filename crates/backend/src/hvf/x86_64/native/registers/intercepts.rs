//! VMCS initialization and intercepted CPUID, XSETBV and MSR instructions.

use super::{controls, native_msr, xsetbv};
use crate::hvf::common::rosetta;
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{
    HV_SUCCESS, hv_error_string, hv_vcpuid_t, hv_vmx_capability_t, hv_vmx_read_capability,
    hv_vmx_vmcs_field_t, hv_x86_reg_t,
};
use crate::hvf::x86_64::native::registers::convert::{
    read_register, vmcs_read, vmcs_write, write_register,
};
use rax_contracts::VcpuExit;
use rax_core::{Error, Result};
use tracing::debug;

impl HvfCore {
    /// Execute the VM-exited instruction or inject its architectural fault.
    pub(in crate::hvf::x86_64::native) fn handle_xsetbv(&self) -> Result<()> {
        struct Access<'a> {
            vcpu: &'a HvfCore,
        }
        impl xsetbv::XsetbvAccess for Access<'_> {
            type Error = Error;

            fn input(&mut self) -> Result<xsetbv::XsetbvInput> {
                let id = self.vcpu.vcpu_id;
                let (_, _, features, _) = self.vcpu.cpuid_config.cpuid(1, 0);
                let (low, _, _, high) = self.vcpu.cpuid_config.cpuid(0x0d, 0);
                Ok(xsetbv::XsetbvInput {
                    xsave_supported: features & (1 << 26) != 0,
                    supported_xcr0: u64::from(low) | (u64::from(high) << 32),
                    cr0: read_register(id, hv_x86_reg_t::HV_X86_CR0)?,
                    cr4: read_register(id, hv_x86_reg_t::HV_X86_CR4)?,
                    rflags: read_register(id, hv_x86_reg_t::HV_X86_RFLAGS)?,
                    cs_selector: vmcs_read(id, hv_vmx_vmcs_field_t::VMCS_GUEST_CS_SELECTOR)? as u16,
                    rax: read_register(id, hv_x86_reg_t::HV_X86_RAX)?,
                    rcx: read_register(id, hv_x86_reg_t::HV_X86_RCX)?,
                    rdx: read_register(id, hv_x86_reg_t::HV_X86_RDX)?,
                })
            }

            fn write_xcr0(&mut self, value: u64) -> Result<()> {
                write_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_XCR0, value)
            }

            fn advance_rip(&mut self) -> Result<()> {
                let length = vmcs_read(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_EXIT_INSTRUCTION_LENGTH,
                )?;
                self.vcpu.advance_rip(length)
            }

            fn inject_fault(&mut self, fault: xsetbv::XsetbvFault) -> Result<()> {
                self.vcpu.inject_fault(fault)
            }
        }
        xsetbv::handle_xsetbv(&mut Access { vcpu: self })
    }

    /// Initialize VMCS fields for the vCPU.
    pub(in crate::hvf::x86_64::native) fn init_vmcs(&self) -> Result<()> {
        struct Access {
            id: hv_vcpuid_t,
        }
        impl controls::ControlAccess for Access {
            type Error = Error;
            fn capability(&mut self, field: hv_vmx_capability_t) -> Result<u64> {
                let mut value = 0;
                let status = unsafe { hv_vmx_read_capability(field, &mut value) };
                if status != HV_SUCCESS {
                    return Err(Error::Emulator(format!(
                        "Failed to read VMX capability {field}: {}",
                        hv_error_string(status)
                    )));
                }
                Ok(value)
            }
            fn write(&mut self, field: hv_vmx_vmcs_field_t, value: u64) -> Result<()> {
                vmcs_write(self.id, field, value)
            }
        }
        controls::initialize(&mut Access { id: self.vcpu_id }).map_err(|error| match error {
            controls::ControlError::Host(error) => error,
            controls::ControlError::Inconsistent { capability, bits } => Error::Emulator(format!(
                "VMX capability {capability} requires disallowed control bits {bits:#010x}"
            )),
            controls::ControlError::Unsupported { capability, bits } => Error::Emulator(format!(
                "VMX capability {capability} lacks required control bits {bits:#010x}"
            )),
        })?;
        debug!(vcpu_id = self.vcpu_id, "Initialized VMCS");
        Ok(())
    }

    /// Handle CPUID exit.
    pub(in crate::hvf::x86_64::native) fn handle_cpuid(&self) -> Result<()> {
        let rax = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RAX)?;
        let rcx = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RCX)?;
        let leaf = rax as u32;
        let subleaf = rcx as u32;

        let configured = self.topology_cpuid(leaf, subleaf)?;
        let (eax, ebx, ecx, edx) = if leaf == 1 || (leaf == 0x0d && subleaf == 0) {
            let cr4 = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_CR4)?;
            let xcr0 = if leaf == 0x0d {
                read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_XCR0)?
            } else {
                0
            };
            xsetbv::xsave_cpuid(leaf, subleaf, configured, cr4, xcr0)
        } else {
            configured
        };

        write_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RAX, eax as u64)?;
        write_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RBX, ebx as u64)?;
        write_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RCX, ecx as u64)?;
        write_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RDX, edx as u64)?;

        // Advance RIP past the complete CPUID encoding
        self.advance_current_instruction()?;

        Ok(())
    }

    fn check_msr_access(&self) -> Result<bool> {
        let protected = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_CR0)? & 1 != 0;
        let flags = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RFLAGS)?;
        let selector = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_CS_SELECTOR)?;
        if protected && (flags & (1 << 17) != 0 || selector & 3 != 0) {
            self.inject_fault(xsetbv::XsetbvFault::GeneralProtection)?;
            return Ok(false);
        }
        Ok(true)
    }

    /// Handle RDMSR exit.
    pub(in crate::hvf::x86_64::native) fn handle_rdmsr(&self) -> Result<Option<VcpuExit>> {
        if !self.check_msr_access()? {
            return Ok(None);
        }
        let ecx = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RCX)? as u32;
        if ecx == 0x1b {
            self.handle_apic_base(None)?;
            return Ok(None);
        }

        // Handle common MSRs
        let value = match ecx {
            0xC0000080 => {
                // IA32_EFER - read from VMCS
                vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_EFER)?
            }
            native_msr::STAR
            | native_msr::LSTAR
            | native_msr::CSTAR
            | native_msr::FMASK
            | native_msr::KERNEL_GS_BASE
            | native_msr::TSC_AUX => native_msr::read(self.vcpu_id, ecx)?,
            0xC0000100 => {
                // IA32_FS_BASE - read from VMCS
                vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_FS_BASE)?
            }
            0xC0000101 => {
                // IA32_GS_BASE - read from VMCS
                vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_GS_BASE)?
            }
            0x174 => {
                // IA32_SYSENTER_CS
                vmcs_read(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_SYSENTER_CS,
                )?
            }
            0x175 => {
                // IA32_SYSENTER_ESP
                vmcs_read(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_SYSENTER_ESP,
                )?
            }
            0x176 => {
                // IA32_SYSENTER_EIP
                vmcs_read(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_SYSENTER_EIP,
                )?
            }
            0x1A0 => rosetta::MsrDefaults::default().misc_enable, // IA32_MISC_ENABLE
            0x277 => self.pat,                                    // IA32_PAT
            0x10 => self.read_guest_tsc()?,
            0x6E0 => {
                self.deadline.expire(self.read_guest_tsc()?);
                self.deadline.read()
            }
            _ => {
                debug!(msr = format!("{:#x}", ecx), "Unhandled RDMSR");
                self.inject_fault(xsetbv::XsetbvFault::GeneralProtection)?;
                return Ok(None);
            }
        };

        // Set result in EDX:EAX
        write_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RAX, value & 0xFFFFFFFF)?;
        write_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RDX, value >> 32)?;

        // Advance RIP past the complete RDMSR encoding
        self.advance_current_instruction()?;

        Ok(None)
    }

    /// Handle WRMSR exit.
    pub(in crate::hvf::x86_64::native) fn handle_wrmsr(&mut self) -> Result<Option<VcpuExit>> {
        if !self.check_msr_access()? {
            return Ok(None);
        }
        let ecx = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RCX)? as u32;
        let eax = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RAX)? as u32;
        let edx = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RDX)? as u32;
        let value = ((edx as u64) << 32) | (eax as u64);
        if ecx == 0x1b {
            self.handle_apic_base(Some(value))?;
            return Ok(None);
        }

        match ecx {
            0x277 => {
                if !rax_model_x86_64::system::is_valid_pat(value) {
                    self.inject_fault(xsetbv::XsetbvFault::GeneralProtection)?;
                    return Ok(None);
                }
                self.pat = value;
            }
            0x10 => self.write_guest_tsc(value)?,
            0xC0000080 => {
                // IA32_EFER
                vmcs_write(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_EFER,
                    value,
                )?;
            }
            native_msr::STAR
            | native_msr::LSTAR
            | native_msr::CSTAR
            | native_msr::FMASK
            | native_msr::KERNEL_GS_BASE
            | native_msr::TSC_AUX => native_msr::write(self.vcpu_id, ecx, value)?,
            0xC0000100 => {
                // IA32_FS_BASE
                vmcs_write(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_FS_BASE, value)?;
            }
            0xC0000101 => {
                // IA32_GS_BASE
                vmcs_write(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_GS_BASE, value)?;
            }
            0x174 => {
                // IA32_SYSENTER_CS
                vmcs_write(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_SYSENTER_CS,
                    value,
                )?;
            }
            0x175 => {
                // IA32_SYSENTER_ESP
                vmcs_write(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_SYSENTER_ESP,
                    value,
                )?;
            }
            0x176 => {
                // IA32_SYSENTER_EIP
                vmcs_write(
                    self.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_GUEST_IA32_SYSENTER_EIP,
                    value,
                )?;
            }
            0x6E0 => {
                self.deadline.expire(self.read_guest_tsc()?);
                self.deadline.write(value);
            }
            _ => {
                debug!(
                    msr = format!("{:#x}", ecx),
                    value = format!("{:#x}", value),
                    "Unhandled WRMSR"
                );
                self.inject_fault(xsetbv::XsetbvFault::GeneralProtection)?;
                return Ok(None);
            }
        }

        // Advance RIP past the complete WRMSR encoding
        self.advance_current_instruction()?;

        Ok(None)
    }
}
