//! MMIO transactions reconstructed from data aborts, up to PC retirement.

use super::mmio::PendingMmioRead;
use crate::hvf::aarch64::context::{PendingWrite, Retirement};
use crate::hvf::aarch64::native::HvfArm64Core;
use crate::hvf::aarch64::native::bindings::{HV_REG_PC, hv_vcpu_exit};
use rax_contracts::VcpuExit;
use rax_core::{Error, Result};

impl HvfArm64Core {
    /// Handle a data abort exception: emulate the trapped load/store as an
    /// MMIO transaction. A scalar read retains its faulting PC until complete
    /// input is published by `complete_io_in`. A store retains its faulting PC
    /// until the caller acknowledges successful output dispatch.
    pub(in crate::hvf::aarch64::native) fn handle_data_abort(
        &mut self,
        exit_info: &hv_vcpu_exit,
    ) -> Result<VcpuExit> {
        let exc = exit_info.exception;
        let iss = exc.iss();
        let addr = exc.physical_address;

        // Without a valid instruction syndrome (ISV=0: LDP/STP, writeback
        // forms, ...) the access cannot be reconstructed from the ESR alone.
        if (iss >> 24) & 1 == 0 {
            let pc = self.read_gpr(HV_REG_PC).unwrap_or(0);
            return Ok(VcpuExit::Unknown(format!(
                "data abort without ISV at {addr:#x} (pc={pc:#x}); \
                 unsupported instruction form for MMIO"
            )));
        }

        let size = 1u8 << exc.access_size();
        let rt = exc.srt();

        if exc.is_write() {
            let data = if rt < 31 { self.read_gpr(rt)? } else { 0 };
            let data_bytes = match size {
                1 => vec![data as u8],
                2 => (data as u16).to_le_bytes().to_vec(),
                4 => (data as u32).to_le_bytes().to_vec(),
                _ => data.to_le_bytes().to_vec(),
            };
            if exc.instruction_length() != 4 {
                return Err(Error::Emulator(
                    "native scalar MMIO store requires a four-byte AArch64 instruction".into(),
                ));
            }
            let next_pc = self.read_gpr(HV_REG_PC)?.wrapping_add(4);
            self.pending_mmio_write = Some(PendingWrite {
                address: addr,
                data: data_bytes.clone(),
                retirement: Some(Retirement {
                    next_pc,
                    acknowledged: false,
                }),
            });
            Ok(VcpuExit::MmioWrite {
                addr,
                data: data_bytes,
            })
        } else {
            if exc.instruction_length() != 4 {
                return Err(Error::Emulator(
                    "native scalar MMIO read requires a four-byte AArch64 instruction".into(),
                ));
            }
            let retire_pc = self.read_gpr(HV_REG_PC)?.wrapping_add(4);
            self.pending_mmio_read = Some(PendingMmioRead {
                addr,
                rt,
                sign_extend: exc.sign_extend(),
                sixty_four: (iss >> 15) & 1 != 0,
                size,
                retire_pc: Some(retire_pc),
            });
            Ok(VcpuExit::MmioRead { addr, size })
        }
    }

    pub(in crate::hvf::aarch64::native) fn complete_io_in(&mut self, data: &[u8]) {
        let Some(pending) = self.pending_mmio_read else {
            return;
        };
        if data.len() < usize::from(pending.size) {
            return;
        }
        let input = &data[..usize::from(pending.size)];
        if self
            .pending_io_reply
            .as_ref()
            .is_some_and(|saved| saved != input)
        {
            self.io_completion_error = Some(Error::Emulator(
                "native read already has a different staged reply".into(),
            ));
            return;
        }
        self.pending_io_reply = Some(input.to_vec());
        if let Err(error) = self.finish_pending_read() {
            self.io_completion_error = Some(error);
        }
    }

    pub(in crate::hvf::aarch64::native) fn complete_io_out(&mut self) -> Result<()> {
        let lifetime = &self._vm;
        let id = self.id;
        let vcpu = self.vcpu;
        self.pending_mmio_write
            .as_mut()
            .ok_or_else(|| Error::Emulator("native output has no pending store".into()))?
            .acknowledge(|pc| Self::write_gpr_for(lifetime, id, vcpu, HV_REG_PC, pc))?;
        self.pending_mmio_write = None;
        Ok(())
    }

    pub(in crate::hvf::aarch64::native) fn finish_pending_read(&mut self) -> Result<()> {
        let pending = self
            .pending_mmio_read
            .ok_or_else(|| Error::Emulator("staged native reply has no request".into()))?;
        let data = self
            .pending_io_reply
            .as_ref()
            .ok_or_else(|| Error::Emulator("native reply data is absent".into()))?
            .clone();
        match pending.complete(&data, |rt, value| self.write_gpr(rt, value)) {
            Ok(false) => return Err(Error::Emulator("native staged reply is incomplete".into())),
            Err(error) => return Err(error),
            Ok(true) => {}
        }
        self.pending_mmio_read = None;
        self.pending_io_reply = None;
        self.io_completion_error = None;
        Ok(())
    }
}
