//! Pending port and MMIO requests, and the replies that complete them.

use crate::hvf::x86_64::context::Packet;
use crate::hvf::x86_64::io::{mmio, port_io};
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{hv_vmx_vmcs_field_t, hv_x86_reg_t};
use crate::hvf::x86_64::native::interrupts::event_injection;
use crate::hvf::x86_64::native::registers::convert::{general_register, vmcs_read, write_register};
use crate::hvf::x86_64::native::registers::{fp, xsetbv};
use rax_contracts::VcpuExit;
use rax_core::{Error, Result};

impl HvfCore {
    pub(in crate::hvf::x86_64::native) fn io_ready(&self) -> Result<()> {
        self.execution_ready()?;
        self.priority.ready().map_err(Error::Emulator)?;
        self.output.ready().map_err(Error::Emulator)?;
        self.port_input
            .ready()
            .and_then(|()| self.mmio_input.ready())
            .map_err(|error| Error::Emulator(error.into()))
    }

    pub(super) fn pending_device_io(&self) -> Result<Option<VcpuExit>> {
        if let Some(failure) = self
            .port_input
            .failure()
            .or_else(|| self.mmio_input.failure())
        {
            return Err(Error::Emulator(failure.to_string()));
        }
        if self.shutdown {
            return Ok(Some(VcpuExit::Shutdown));
        }
        if let Some(request) = &self.pending_request {
            return Ok(Some(request.exit()));
        }
        self.output
            .pending()
            .map(|packet| packet.map(|packet| packet.exit()))
            .map_err(Error::Emulator)
    }

    fn retire_mmio(&self, length: u64) -> Result<()> {
        self.advance_rip(length)
    }

    pub(super) fn begin_mmio_write(
        &mut self,
        addr: u64,
        length: u64,
        data: Vec<u8>,
    ) -> Result<VcpuExit> {
        self.begin_output(
            Packet::Write {
                address: addr,
                data,
            },
            length,
        )
    }

    pub(super) fn begin_output(&mut self, packet: Packet, length: u64) -> Result<VcpuExit> {
        self.output
            .begin(packet, length)
            .map(|packet| packet.exit())
            .map_err(Error::Emulator)
    }

    pub(super) fn complete_io_out(&mut self) -> Result<()> {
        self.execution_ready()?;
        let mut output = std::mem::take(&mut self.output);
        let result = output.acknowledge(|packet, length| {
            let complete = || -> Result<()> {
                if let Packet::StringWrite { data, progress, .. } = packet {
                    let (updates, length) = progress.updates(data.len() as u8, false);
                    for (index, value) in updates.into_iter().flatten() {
                        write_register(self.vcpu_id, general_register(index as u8)?, value)?;
                    }
                    self.retire_boundary(length)
                } else {
                    if let Packet::F16cWrite { status, .. } = packet
                        && *status != 0
                    {
                        let layout = &self.native_profile()?.xsave;
                        let image = fp::read(self.vcpu_id, layout)?;
                        let mxcsr = layout.read_mxcsr(&image)?;
                        let image = layout.overlay_mxcsr(&image, mxcsr | status)?;
                        fp::write(self.vcpu_id, layout, &image)?;
                    }
                    self.advance_rip(length)
                }
            };
            complete().map_err(|error| error.to_string())
        });
        self.output = output;
        result.map_err(Error::Emulator)
    }

    pub(super) fn io_completion_result(&self) -> Result<()> {
        self.io_ready()
    }

    pub(super) fn complete_io_in(&mut self, data: &[u8]) {
        if let Err(error) = self.execution_ready() {
            if self.mmio_input.pending() {
                self.mmio_input.hold_failure(data, error.to_string());
            } else {
                self.port_input.hold_failure(data, error.to_string());
            }
            return;
        }
        if self.mmio_input.pending() {
            struct Access<'a> {
                vcpu: &'a HvfCore,
            }
            impl mmio::CompletionAccess for Access<'_> {
                type Error = Error;
                fn write_gpr(&mut self, index: usize, value: u64) -> Result<()> {
                    let index = u8::try_from(index)
                        .map_err(|_| Error::Emulator("invalid MMIO GPR index".into()))?;
                    write_register(self.vcpu.vcpu_id, general_register(index)?, value)
                }
                fn write_rflags(&mut self, flags: u64) -> Result<()> {
                    write_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_RFLAGS, flags)
                }
                fn write_xmm(
                    &mut self,
                    index: u8,
                    value: [u8; 16],
                    zero_upper: bool,
                ) -> std::result::Result<(), String> {
                    let write = || -> Result<()> {
                        let id = self.vcpu.vcpu_id;
                        let layout = &self.vcpu.native_profile()?.xsave;
                        let bytes = fp::read(id, layout)?;
                        let updated = layout.overlay_xmm(&bytes, index, value, zero_upper)?;
                        fp::write(id, layout, &updated)
                    };
                    write().map_err(|error| error.to_string())
                }
                fn write_ymm(
                    &mut self,
                    index: u8,
                    value: [u8; 32],
                ) -> std::result::Result<(), String> {
                    let write = || -> Result<()> {
                        let id = self.vcpu.vcpu_id;
                        let layout = &self.vcpu.native_profile()?.xsave;
                        let image = fp::read(id, layout)?;
                        let updated = layout.overlay_ymm(&image, index, value)?;
                        fp::write(id, layout, &updated)
                    };
                    write().map_err(|error| error.to_string())
                }
                fn finish_instruction(&mut self, length: u64) -> Result<()> {
                    self.vcpu.retire_mmio(length)
                }
                fn finish_string_iteration(&mut self) -> std::result::Result<(), String> {
                    self.vcpu
                        .retire_boundary(None)
                        .map_err(|error| error.to_string())
                }
                fn publish_data_breakpoints(
                    &mut self,
                    causes: u64,
                ) -> std::result::Result<(), String> {
                    self.vcpu
                        .retain_data_breakpoints(causes)
                        .map_err(|error| error.to_string())
                }
                fn inject_divide_error(&mut self) -> std::result::Result<(), String> {
                    let installed =
                        event_injection::inject_divide_error(&mut self.vcpu.event_access())
                            .map_err(|error| error.to_string())?;
                    if !installed {
                        return Err("VM-entry slot is occupied during MMIO divide error".into());
                    }
                    Ok(())
                }
                fn write_x87_control(&mut self, value: u16) -> std::result::Result<(), String> {
                    let write = || -> Result<()> {
                        let id = self.vcpu.vcpu_id;
                        let layout = &self.vcpu.native_profile()?.xsave;
                        let image = fp::read(id, layout)?;
                        let updated = layout.overlay_x87_control(&image, value)?;
                        fp::write(id, layout, &updated)
                    };
                    write().map_err(|error| error.to_string())
                }
                fn write_mxcsr(&mut self, value: u32) -> std::result::Result<(), String> {
                    let write = || -> Result<()> {
                        let id = self.vcpu.vcpu_id;
                        let layout = &self.vcpu.native_profile()?.xsave;
                        let image = fp::read(id, layout)?;
                        let updated = layout.overlay_mxcsr(&image, value)?;
                        fp::write(id, layout, &updated)
                    };
                    write().map_err(|error| error.to_string())
                }
                fn write_simd_fp(
                    &mut self,
                    vector: Option<mmio::SimdFpWrite>,
                    mxcsr: u32,
                ) -> std::result::Result<(), String> {
                    self.vcpu
                        .write_simd_fp_state(vector, mxcsr)
                        .map_err(|error| error.to_string())
                }
                fn inject_simd_fp_fault(&mut self, vector: u8) -> std::result::Result<(), String> {
                    self.vcpu
                        .inject_simd_fp_fault(vector)
                        .map_err(|error| error.to_string())
                }
                fn inject_general_protection(&mut self) -> std::result::Result<(), String> {
                    let inject = || -> Result<()> {
                        let slot = vmcs_read(
                            self.vcpu.vcpu_id,
                            hv_vmx_vmcs_field_t::VMCS_CTRL_VMENTRY_IRQ_INFO,
                        )?;
                        if slot & (1 << 31) != 0 {
                            return Err(Error::Emulator(
                                "VM-entry slot is occupied during MMIO MXCSR fault".into(),
                            ));
                        }
                        self.vcpu
                            .inject_fault(xsetbv::XsetbvFault::GeneralProtection)
                    };
                    inject().map_err(|error| error.to_string())
                }
            }
            let mut state = std::mem::take(&mut self.mmio_input);
            state.complete(&mut Access { vcpu: self }, data);
            self.mmio_input = state;
            if self.mmio_input.ready().is_ok() {
                self.pending_request = None;
            }
            return;
        }
        struct Access<'a> {
            vcpu: &'a HvfCore,
        }
        impl port_io::CompletionAccess for Access<'_> {
            type Error = Error;
            fn write_rax(&mut self, value: u64) -> Result<()> {
                write_register(self.vcpu.vcpu_id, hv_x86_reg_t::HV_X86_RAX, value)
            }
            fn advance_instruction(&mut self, length: u64) -> Result<()> {
                self.vcpu.advance_rip(length)
            }
        }
        // Move the private completion state out while the adapter borrows CPU
        // host access; restore it before returning, including retained errors.
        let mut state = std::mem::take(&mut self.port_input);
        state.complete(&mut Access { vcpu: self }, data);
        self.port_input = state;
        if self.port_input.ready().is_ok() {
            self.pending_request = None;
        }
    }
}
