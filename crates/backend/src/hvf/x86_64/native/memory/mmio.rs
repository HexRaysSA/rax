//! Decoding of EPT exits into MMIO plans, and the vector state they transfer.

use super::layout;
use crate::hvf::x86_64::io::mmio;
use crate::hvf::x86_64::native::HvfCore;
use crate::hvf::x86_64::native::bindings::{hv_vmx_vmcs_field_t, hv_x86_reg_t};
use crate::hvf::x86_64::native::registers::convert::{general_register, read_register, vmcs_read};
use crate::hvf::x86_64::native::registers::fp;
use rax_core::{Error, Result};
use rax_model_x86_64::inspection::{Paging, PhysicalMemory};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

impl HvfCore {
    pub(in crate::hvf::x86_64::native) fn host_bit_count_decoding() -> mmio::BitCountDecoding {
        let tzcnt: u8;
        let lzcnt: u8;
        // SAFETY: on x86-64 these encodings are count instructions or legacy
        // scans. The nonzero register source is valid for both, and ZF is
        // defined in each case. The assembly uses no pointers, memory or
        // stack and writes only declared register outputs and status flags.
        unsafe {
            core::arch::asm!(
                "tzcnt {scratch}, {source}",
                "setz {tzcnt}",
                "lzcnt {scratch}, {source}",
                "setz {lzcnt}",
                source = in(reg) 0x8000_0000_0000_0001u64,
                scratch = out(reg) _,
                tzcnt = out(reg_byte) tzcnt,
                lzcnt = out(reg_byte) lzcnt,
                options(nomem, nostack),
            );
        }
        // A count sets ZF for this source. A legacy scan clears it. CPUID can
        // hide the count feature even when the instruction executes it.
        mmio::BitCountDecoding {
            tzcnt: tzcnt != 0,
            lzcnt: lzcnt != 0,
        }
    }

    pub(in crate::hvf::x86_64::native) fn read_mmio_vector(
        &self,
        source: u8,
        size: u8,
    ) -> Result<[u8; 32]> {
        let layout = &self.native_profile()?.xsave;
        let image = fp::read(self.vcpu_id, layout)?;
        if size == mmio::YMM_BYTES {
            layout.read_ymm(&image, source)
        } else {
            let mut left = [0; 32];
            left[..16].copy_from_slice(&layout.read_xmm(&image, source)?);
            Ok(left)
        }
    }

    pub(in crate::hvf::x86_64::native) fn write_simd_fp_state(
        &self,
        vector: Option<mmio::SimdFpWrite>,
        mxcsr: u32,
    ) -> Result<()> {
        use mmio::vector_logic::Encoding;
        let layout = &self.native_profile()?.xsave;
        let image = fp::read(self.vcpu_id, layout)?;
        let image = if let Some(vector) = vector {
            if vector.encoding == Encoding::Vex256 {
                layout.overlay_ymm(&image, vector.index, vector.value)?
            } else {
                layout.overlay_xmm(
                    &image,
                    vector.index,
                    vector.value[..16].try_into().unwrap(),
                    vector.encoding == Encoding::Vex128,
                )?
            }
        } else {
            image
        };
        let image = layout.overlay_mxcsr(&image, mxcsr)?;
        fp::write(self.vcpu_id, layout, &image)
    }

    pub(in crate::hvf::x86_64::native) fn prepare_mmio(&self) -> Result<mmio::Plan> {
        use hv_vmx_vmcs_field_t::*;
        struct Memory<'a> {
            ram: &'a GuestMemoryMmap,
            layout: &'a layout::Layout,
        }
        impl PhysicalMemory for Memory<'_> {
            fn contains_ram(&self, address: u64, size: usize) -> bool {
                self.layout.contains_mapped(address, size)
            }
            fn read_physical(
                &mut self,
                address: u64,
                bytes: &mut [u8],
            ) -> std::result::Result<(), String> {
                if !self.layout.contains_logical(address, bytes.len()) {
                    return Err(format!(
                        "HVF instruction/page-table inspection is outside logical RAM at {address:#x}"
                    ));
                }
                self.ram
                    .read_slice(bytes, GuestAddress(address))
                    .map_err(|error| {
                        format!("HVF guest instruction inspection at {address:#x}: {error}")
                    })
            }
        }
        let id = self.vcpu_id;
        let mut registers = [0; 16];
        for (index, value) in registers.iter_mut().enumerate() {
            *value = read_register(id, general_register(index as u8)?)?;
        }
        let mut segments = [0; 6];
        for (value, field) in segments.iter_mut().zip([
            VMCS_GUEST_ES_BASE,
            VMCS_GUEST_CS_BASE,
            VMCS_GUEST_SS_BASE,
            VMCS_GUEST_DS_BASE,
            VMCS_GUEST_FS_BASE,
            VMCS_GUEST_GS_BASE,
        ]) {
            *value = vmcs_read(id, field)?;
        }
        let cr0 = read_register(id, hv_x86_reg_t::HV_X86_CR0)?;
        let cr3 = read_register(id, hv_x86_reg_t::HV_X86_CR3)?;
        let cr4 = read_register(id, hv_x86_reg_t::HV_X86_CR4)?;
        let efer = vmcs_read(id, VMCS_GUEST_IA32_EFER)?;
        let cs = vmcs_read(id, VMCS_GUEST_CS_ACCESS_RIGHTS)?;
        let code_bits = mmio::code_width(efer, cs & (1 << 13) != 0, cs & (1 << 14) != 0);
        let mut pdpte = [0; 4];
        if cr0 & (1 << 31) != 0 && cr4 & (1 << 5) != 0 && efer & (1 << 10) == 0 {
            for (value, field) in pdpte.iter_mut().zip([
                VMCS_GUEST_PDPTE0,
                VMCS_GUEST_PDPTE1,
                VMCS_GUEST_PDPTE2,
                VMCS_GUEST_PDPTE3,
            ]) {
                *value = vmcs_read(id, field)?;
            }
        }
        let context = mmio::Context {
            registers,
            segments,
            code_bits,
            rip: read_register(id, hv_x86_reg_t::HV_X86_RIP)?,
            rflags: read_register(id, hv_x86_reg_t::HV_X86_RFLAGS)?,
            bit_count: self.bit_count,
            paging: Paging {
                cr0,
                cr3,
                cr4,
                efer,
                pdpte,
                physical_bits: self.cpuid_config.cpuid(0x8000_0008, 0).0 & 0xff,
            },
        };
        let record = mmio::ExitRecord {
            qualification: vmcs_read(id, VMCS_EXIT_QUALIFICATION)?,
            linear: vmcs_read(id, VMCS_GUEST_LINEAR_ADDRESS)?,
            physical: vmcs_read(id, VMCS_GUEST_PHYSICAL_ADDRESS)?,
            vectoring_information: vmcs_read(id, VMCS_IDT_VECTORING_INFO)?,
        };
        let guard = self
            .memory_layout
            .read()
            .map_err(|_| Error::Emulator("HVF memory layout lock poisoned".into()))?;
        let memory = guard
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("HVF guest RAM is not registered".into()))?;
        memory.mapping.ready().map_err(Error::Emulator)?;
        mmio::prepare(
            &context,
            &mut Memory {
                ram: &self.mem,
                layout: &memory.mapping.layout,
            },
            record,
        )
        .map_err(Error::Emulator)
    }
}
