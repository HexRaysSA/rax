//! VM exits, instruction completion and device transactions.

use super::{retirement, run_loop, sync_exit};
use crate::hvf::x86_64::context::Packet;
use crate::hvf::x86_64::io::{mmio, port_io};
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{hv_vcpuid_t, hv_vmx_vmcs_field_t, hv_x86_reg_t};
use crate::hvf::x86_64::native::interrupts::interrupt_window;
use crate::hvf::x86_64::native::memory::registration;
use crate::hvf::x86_64::native::registers::convert::{read_register, vmcs_read, vmcs_read_raw};
use crate::hvf::x86_64::native::registers::fp;
use rax_contracts::VcpuExit;
use rax_core::{Error, Result};

impl run_loop::ExitHandler for HvfCore {
    type Exit = VcpuExit;
    type Error = Error;
    fn prepare(&mut self) -> Result<Option<VcpuExit>> {
        self.execution_ready()?;
        if let Some(exit) = self.pending_device_io()? {
            return Ok(Some(exit));
        }
        self.io_ready()?;
        registration::validate_cpu_backing(&self.memory_layout, &self.mem)?;
        #[cfg(feature = "debug")]
        if self
            .native_step
            .take_completion()
            .map_err(Error::Emulator)?
        {
            return Ok(Some(VcpuExit::GdbStep));
        }
        if self.halted {
            let pending = vmcs_read(
                self.vcpu_id,
                hv_vmx_vmcs_field_t::VMCS_GUEST_PENDING_DBG_EXCEPTIONS,
            )?;
            let shadow = vmcs_read(
                self.vcpu_id,
                hv_vmx_vmcs_field_t::VMCS_GUEST_INTERRUPTIBILITY_STATE,
            )?;
            if retirement::pending_trap(pending, shadow) {
                // Leave the VMCS in HLT: hardware delivers the guest trap and
                // wakes it before executing any subsequent guest instruction.
                self.halted = false;
            } else {
                return Ok(Some(VcpuExit::Hlt));
            }
        }

        Ok(None)
    }
    fn halt(&mut self) -> Result<VcpuExit> {
        sync_exit::halt(self)?;
        Ok(VcpuExit::Hlt)
    }
    fn port_io(&mut self) -> Result<VcpuExit> {
        self.io_ready()?;
        let qualification = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_EXIT_QUALIFICATION)?;
        let io = port_io::decode(qualification).map_err(|reason| {
            Error::Emulator(format!(
                "unsupported HVF port-I/O qualification {qualification:#x}: {reason:?}"
            ))
        })?;
        let length = vmcs_read(
            self.vcpu_id,
            hv_vmx_vmcs_field_t::VMCS_EXIT_INSTRUCTION_LENGTH,
        )?;
        if !(1..=15).contains(&length) {
            return Err(Error::Emulator(format!(
                "invalid HVF port-I/O instruction length {length}"
            )));
        }
        let debug_causes = self.port_breakpoint_causes(io)?;
        let rax = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RAX)?;
        let exit = match io.direction {
            port_io::Direction::In => {
                self.port_input
                    .begin(port_io::PendingInput {
                        io,
                        original_rax: rax,
                        length,
                    })
                    .map_err(|error| Error::Emulator(error.into()))?;
                Ok(VcpuExit::IoIn {
                    port: io.port,
                    size: io.size,
                })
            }
            port_io::Direction::Out => {
                let data = port_io::output_bytes(rax, io.size)
                    .ok_or_else(|| Error::Emulator("invalid HVF output width".into()))?;
                self.begin_output(
                    Packet::PortWrite {
                        port: io.port,
                        data,
                    },
                    length,
                )
            }
        }?;
        if matches!(&exit, VcpuExit::IoIn { .. }) {
            self.pending_request = Some(Packet::from_exit(&exit)?);
        }
        self.retain_data_breakpoints(debug_causes)?;
        Ok(exit)
    }
    fn mmio(&mut self) -> Result<Option<VcpuExit>> {
        self.io_ready()?;
        let plan = self.prepare_mmio()?;
        let avx_error = match &plan.action {
            mmio::Action::YmmRead(_)
            | mmio::Action::YmmWrite(_)
            | mmio::Action::YmmLaneWrite { .. } => {
                Some("HVF YMM MMIO requires enabled guest AVX state")
            }
            mmio::Action::VectorLogic { input, .. }
            | mmio::Action::VectorMaskBlend { input, .. }
                if input.encoding.needs_avx() =>
            {
                Some("HVF vector logic MMIO requires enabled guest AVX state")
            }
            mmio::Action::XmmElementWrite { vex: true, .. } => {
                Some("HVF VEX element extraction requires enabled guest AVX state")
            }
            mmio::Action::VectorBitTest { input, .. } if input.encoding.needs_avx() => {
                Some("HVF packed bit-test MMIO requires enabled guest AVX state")
            }
            mmio::Action::PackedString { input, .. } if input.encoding.needs_avx() => {
                Some("HVF packed-string MMIO requires enabled guest AVX state")
            }
            mmio::Action::UnaryVector(input) if input.encoding.needs_avx() => {
                Some("HVF unary vector MMIO requires enabled guest AVX state")
            }
            _ => None,
        };
        if let Some(error) = avx_error {
            let cr4 = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_CR4)?;
            let xcr0 = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_XCR0)?;
            if !mmio::ymm_enabled(cr4, xcr0) {
                return Err(Error::Emulator(error.into()));
            }
        }
        let fp_encoding = match &plan.action {
            mmio::Action::MxcsrRead { vex } | mmio::Action::MxcsrWrite { vex } => Some(*vex),
            mmio::Action::F16cRead(_) | mmio::Action::F16cWrite(_) => Some(true),
            mmio::Action::PackedConvert(target) => Some(target.encoding().needs_avx()),
            mmio::Action::ScalarConvert(target) => Some(target.vex()),
            mmio::Action::FpToInteger(target) => Some(target.vex),
            _ => None,
        };
        let osxmmexcpt = if let Some(vex) = fp_encoding {
            let cr0 = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_CR0)?;
            let cr4 = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_CR4)?;
            let xcr0 = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_XCR0)?;
            let flags = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RFLAGS)?;
            if !mmio::mxcsr_enabled(vex, cr0, cr4, xcr0, flags) {
                return Err(Error::Emulator(
                    "HVF SIMD floating-point MMIO requires enabled guest FP state".into(),
                ));
            }
            mmio::osxmmexcpt(cr4)
        } else {
            false
        };
        let mut data_causes = self.data_breakpoint_causes(&plan)?;
        let exit = match plan.action {
            mmio::Action::Read(input) => {
                let size = input.size;
                self.mmio_input.begin(input).map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::AluRead(input) => {
                let size = input.size;
                self.mmio_input
                    .begin_alu_read(input)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::Divide(input) => {
                let size = input.size;
                self.mmio_input
                    .begin_divide(input, std::mem::take(&mut data_causes))
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::X87Word(operation) => {
                let cr0 = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_GUEST_CR0)?;
                if !mmio::x87_enabled(cr0) {
                    return Err(Error::Emulator(
                        "HVF x87 MMIO requires enabled guest x87 state".into(),
                    ));
                }
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                let (control, status) = layout.read_x87_words(&image)?;
                match operation {
                    mmio::X87Word::LoadControl => {
                        // FLDCW waits for an older x87 fault before accessing memory.
                        if status & 0x80 != 0 {
                            return Err(Error::Emulator(
                                "HVF FLDCW MMIO exit has an older x87 fault".into(),
                            ));
                        }
                        self.mmio_input
                            .begin_x87_control(plan.length)
                            .map_err(Error::Emulator)?;
                        Ok(VcpuExit::MmioRead {
                            addr: plan.physical,
                            size: mmio::X87_WORD_BYTES,
                        })
                    }
                    mmio::X87Word::StoreControl => self.begin_mmio_write(
                        plan.physical,
                        plan.length,
                        control.to_le_bytes().to_vec(),
                    ),
                    mmio::X87Word::StoreStatus => self.begin_mmio_write(
                        plan.physical,
                        plan.length,
                        status.to_le_bytes().to_vec(),
                    ),
                }
            }
            mmio::Action::MxcsrRead { vex } => {
                let mask = self.native_profile()?.xsave.mxcsr_mask;
                self.mmio_input
                    .begin_mxcsr(plan.length, vex, mask, std::mem::take(&mut data_causes))
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: mmio::MXCSR_BYTES,
                })
            }
            mmio::Action::MxcsrWrite { .. } => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                let value = layout.read_mxcsr(&image)?;
                self.begin_mmio_write(plan.physical, plan.length, value.to_le_bytes().to_vec())
            }
            mmio::Action::F16cRead(target) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                self.mmio_input
                    .begin_f16c(mmio::f16c::Input {
                        target,
                        length: plan.length,
                        mxcsr: layout.read_mxcsr(&image)?,
                        osxmmexcpt,
                        data_causes: std::mem::take(&mut data_causes),
                    })
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: target.memory_size(),
                })
            }
            mmio::Action::F16cWrite(store) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                let mxcsr = layout.read_mxcsr(&image)?;
                let vector = store.source.read(
                    |i| layout.read_xmm(&image, i),
                    |i| layout.read_ymm(&image, i),
                )?;
                let (data, status) = store.convert(&vector, mxcsr);
                if let Some(fault) = mmio::simd_fp_fault(status, mxcsr, osxmmexcpt) {
                    self.write_simd_fp_state(None, mxcsr | status)
                        .and_then(|()| self.inject_simd_fp_fault(fault))
                        .map_err(|error| {
                            Error::Emulator(self.priority.poison(error.to_string()))
                        })?;
                    return Ok(None);
                }
                self.begin_output(
                    Packet::F16cWrite {
                        address: plan.physical,
                        data,
                        store,
                        status,
                    },
                    plan.length,
                )
            }
            mmio::Action::PackedConvert(target) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                self.mmio_input
                    .begin_packed_convert(mmio::packed_convert::Input {
                        target,
                        length: plan.length,
                        mxcsr: layout.read_mxcsr(&image)?,
                        osxmmexcpt,
                        data_causes: std::mem::take(&mut data_causes),
                    })
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: target.memory_size(),
                })
            }
            mmio::Action::ScalarConvert(target) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                self.mmio_input
                    .begin_scalar_convert(mmio::scalar_convert::Input {
                        target,
                        length: plan.length,
                        mxcsr: layout.read_mxcsr(&image)?,
                        osxmmexcpt,
                        data_causes: std::mem::take(&mut data_causes),
                        merge_value: layout.read_xmm(&image, target.source_register())?,
                    })
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: target.memory_size(),
                })
            }
            mmio::Action::FpToInteger(target) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                self.mmio_input
                    .begin_fp_to_integer(mmio::scalar_to_integer::Input {
                        target,
                        length: plan.length,
                        mxcsr: layout.read_mxcsr(&image)?,
                        osxmmexcpt,
                        data_causes: std::mem::take(&mut data_causes),
                    })
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: target.memory_size(),
                })
            }
            mmio::Action::Write(data) => self.begin_mmio_write(plan.physical, plan.length, data),
            mmio::Action::StringLoad(input) => {
                let size = input.size;
                self.mmio_input
                    .begin_string_load(input)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::StringStore { data, progress } => self.begin_output(
                Packet::StringWrite {
                    address: plan.physical,
                    data,
                    progress,
                },
                plan.length,
            ),
            mmio::Action::XmmRead { input, zero_upper } => {
                let size = input.size;
                self.mmio_input
                    .begin_xmm(input, zero_upper)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::XmmWrite(input) => {
                let layout = &self.native_profile()?.xsave;
                let bytes = fp::read(self.vcpu_id, layout)?;
                let value = layout.read_xmm(&bytes, input.index)?;
                if input.size == 16 {
                    self.begin_output(
                        Packet::XmmWrite {
                            address: plan.physical,
                            data: value,
                        },
                        plan.length,
                    )
                } else {
                    let data = value[..usize::from(input.size)].to_vec();
                    self.begin_mmio_write(plan.physical, plan.length, data)
                }
            }
            mmio::Action::XmmLaneRead {
                transfer,
                source,
                zero_upper,
            } => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                let value = layout.read_xmm(&image, source)?;
                let preserved = transfer.lane.preserved().bytes(&value);
                self.mmio_input
                    .begin_xmm_lane(transfer, preserved, zero_upper)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: mmio::xmm_lane::BYTES,
                })
            }
            mmio::Action::XmmLaneWrite(transfer) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                let value = layout.read_xmm(&image, transfer.index)?;
                self.begin_mmio_write(
                    plan.physical,
                    plan.length,
                    transfer.lane.bytes(&value).to_vec(),
                )
            }
            mmio::Action::XmmElementWrite {
                source,
                offset,
                size,
                ..
            } => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                let value = layout.read_xmm(&image, source)?;
                let start = usize::from(offset);
                let data = value[start..start + usize::from(size)].to_vec();
                self.begin_mmio_write(plan.physical, plan.length, data)
            }
            mmio::Action::VectorLogic { input, source } => {
                let left = self.read_mmio_vector(source, input.encoding.size())?;
                let size = input.memory_size();
                self.mmio_input
                    .begin_vector_logic(input, left)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::VectorMaskBlend {
                input,
                source,
                mask,
            } => {
                let width = input.encoding.size();
                let left = self.read_mmio_vector(source, width)?;
                let mask = self.read_mmio_vector(mask, width)?;
                let input = input.capture_blend_mask(&mask).map_err(Error::Emulator)?;
                let size = input.memory_size();
                self.mmio_input
                    .begin_vector_logic(input, left)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::VectorBitTest { input, source } => {
                let size = input.encoding.size();
                let left = self.read_mmio_vector(source, size)?;
                self.mmio_input
                    .begin_vector_bit_test(input, left)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::PackedString { input, source } => {
                let size = mmio::packed_string::BYTES;
                let left = self.read_mmio_vector(source, size)?;
                self.mmio_input
                    .begin_packed_string(input, left[..16].try_into().unwrap())
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::UnaryVector(input) => {
                let size = input.memory_size();
                self.mmio_input
                    .begin_unary_vector(input)
                    .map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size,
                })
            }
            mmio::Action::YmmRead(input) => {
                self.mmio_input.begin_ymm(input).map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRead {
                    addr: plan.physical,
                    size: mmio::YMM_BYTES,
                })
            }
            mmio::Action::YmmWrite(input) => {
                let layout = &self.native_profile()?.xsave;
                let image = fp::read(self.vcpu_id, layout)?;
                self.begin_output(
                    Packet::YmmWrite {
                        address: plan.physical,
                        data: layout.read_ymm(&image, input.index)?,
                    },
                    plan.length,
                )
            }
            mmio::Action::YmmLaneWrite { source, high } => {
                let value = self.read_mmio_vector(source, mmio::YMM_BYTES)?;
                let start = usize::from(high) * 16;
                self.begin_output(
                    Packet::XmmWrite {
                        address: plan.physical,
                        data: value[start..start + 16].try_into().unwrap(),
                    },
                    plan.length,
                )
            }
            mmio::Action::Rmw(input) => {
                let size = input.size;
                let operation = input.operation;
                self.mmio_input.begin_rmw(input).map_err(Error::Emulator)?;
                Ok(VcpuExit::MmioRmw {
                    addr: plan.physical,
                    size,
                    operation,
                })
            }
        }?;
        if matches!(&exit, VcpuExit::MmioRead { .. } | VcpuExit::MmioRmw { .. }) {
            self.pending_request = Some(Packet::from_exit(&exit)?);
        }
        self.retain_data_breakpoints(data_causes)?;
        Ok(Some(exit))
    }
    fn exception(&mut self) -> Result<VcpuExit> {
        struct Access {
            id: hv_vcpuid_t,
        }
        impl sync_exit::ExceptionAccess for Access {
            type Error = Error;
            fn read_vmcs(&mut self, field: u32) -> Result<u64> {
                vmcs_read_raw(self.id, field)
            }
        }
        let vector =
            sync_exit::exception_vector(&mut Access { id: self.vcpu_id })?.ok_or_else(|| {
                Error::Emulator("invalid VMX exception/NMI interruption information".into())
            })?;
        Ok(VcpuExit::Exception(vector))
    }
    fn cpuid(&mut self) -> Result<()> {
        self.handle_cpuid()
    }
    fn rdmsr(&mut self) -> Result<Option<VcpuExit>> {
        self.handle_rdmsr()
    }
    fn wrmsr(&mut self) -> Result<Option<VcpuExit>> {
        self.handle_wrmsr()
    }
    fn shutdown(&mut self) -> Result<VcpuExit> {
        self.shutdown = true;
        Ok(VcpuExit::Shutdown)
    }
    fn interrupt_window(&mut self) -> Result<()> {
        self.set_interrupt_windows(interrupt_window::MASKABLE, false)
            .map(|_| ())
    }
    fn nmi_window(&mut self) -> Result<()> {
        self.set_interrupt_windows(interrupt_window::NMI, false)
            .map(|_| ())
    }
    fn control_register(&mut self) -> Result<()> {
        let qualification = vmcs_read(self.vcpu_id, hv_vmx_vmcs_field_t::VMCS_EXIT_QUALIFICATION)?;
        if self.handle_cr8(qualification)? {
            return Ok(());
        }
        Err(Error::Emulator(format!(
            "unsupported HVF control-register exit qualification {qualification:#x}"
        )))
    }
    fn xsetbv(&mut self) -> Result<()> {
        self.handle_xsetbv()
    }
    fn monitor_trap(&mut self) -> Result<VcpuExit> {
        self.native_step.monitor_trap().map_err(Error::Emulator)?;
        #[cfg(feature = "debug")]
        return Ok(VcpuExit::GdbStep);
        #[cfg(not(feature = "debug"))]
        Err(Error::Emulator(self.native_step.poison(
            "monitor-trap exit in a build without debugger support".into(),
        )))
    }
    fn fail_entry(&mut self, raw_reason: u32) -> Result<VcpuExit> {
        Ok(VcpuExit::FailEntry {
            reason: u64::from(raw_reason),
        })
    }
    fn unknown(&mut self, exit_reason: u32) -> Result<VcpuExit> {
        let rip = read_register(self.vcpu_id, hv_x86_reg_t::HV_X86_RIP)?;
        Ok(VcpuExit::Unknown(format!(
            "Exit reason {} at RIP {:#x}",
            exit_reason, rip
        )))
    }
}
