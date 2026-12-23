//! SDK access and model binding for the portable priority publication policy.
use super::{cr8, priority};
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{hv_vcpuid_t, hv_vmx_vmcs_field_t, hv_x86_reg_t};
use crate::hvf::x86_64::native::registers::convert::{
    general_register, read_register, vmcs_read, write_register,
};
use crate::hvf::x86_64::native::registers::xsetbv;
use rax_core::{Error, Result};
use rax_devices_pc::lapic::priority::{PriorityHandle, TaskPriority};

pub(in crate::hvf::x86_64::native) type State = priority::State<PriorityHandle>;
impl priority::Register for PriorityHandle {
    fn load(&self) -> u32 {
        PriorityHandle::load(self)
    }
    fn store(&self, value: u32) {
        PriorityHandle::store(self, value);
    }
}
pub(in crate::hvf::x86_64::native) fn new() -> State {
    State::new(TaskPriority::new(0).handle())
}
pub(in crate::hvf::x86_64::native) struct Host(pub hv_vcpuid_t);
impl priority::Host for Host {
    fn read_tpr(&mut self) -> std::result::Result<u64, String> {
        read_register(self.0, hv_x86_reg_t::HV_X86_TPR).map_err(|e| e.to_string())
    }
    fn write_tpr(&mut self, value: u64) -> std::result::Result<(), String> {
        write_register(self.0, hv_x86_reg_t::HV_X86_TPR, value).map_err(|e| e.to_string())
    }
}

impl HvfCore {
    pub(in crate::hvf::x86_64::native) fn handle_cr8(&self, qualification: u64) -> Result<bool> {
        struct Access<'a> {
            vcpu: &'a HvfCore,
        }
        impl cr8::Cr8Access for Access<'_> {
            type Error = Error;
            fn read_gpr(&mut self, index: u8) -> Result<u64> {
                read_register(self.vcpu.vcpu_id, general_register(index)?)
            }
            fn write_gpr(&mut self, index: u8, value: u64) -> Result<()> {
                write_register(self.vcpu.vcpu_id, general_register(index)?, value)
            }
            fn read_tpr(&mut self) -> Result<u64> {
                self.vcpu.priority.read().map_err(Error::Emulator)
            }
            fn write_tpr(&mut self, value: u64) -> Result<()> {
                self.vcpu
                    .priority
                    .write(&mut Host(self.vcpu.vcpu_id), value)
                    .map_err(Error::Emulator)
            }
            fn inject_gp(&mut self) -> Result<()> {
                self.vcpu
                    .inject_fault(xsetbv::XsetbvFault::GeneralProtection)
            }
            fn advance_rip(&mut self) -> Result<()> {
                let length = vmcs_read(
                    self.vcpu.vcpu_id,
                    hv_vmx_vmcs_field_t::VMCS_EXIT_INSTRUCTION_LENGTH,
                )?;
                self.vcpu.advance_rip(length)
            }
        }
        cr8::handle(&mut Access { vcpu: self }, qualification)
    }
}
