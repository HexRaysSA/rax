//! x2APIC MSR interface (`0x800..=0x83F`, Intel SDM Vol. 3A §10.12).
//!
//! Active when `IA32_APIC_BASE.EXTD` (bit 10) and `EN` (bit 11) are both set.
//! Routes directly to the vCPU's attached `LocalApic` controller, enforcing
//! read-only / write-only / reserved-zero semantics per Intel SDM Table 10-6.

use super::X86MsrFault;
use crate::isa::x86_64::cpu::X86_64Vcpu;
use crate::isa::x86_64::identity;

pub(super) const X2APIC_MSR_BASE: u32 = 0x800;
pub(super) const X2APIC_MSR_END: u32 = 0x83F;

#[inline]
pub(super) fn is_x2apic_msr(index: u32) -> bool {
    (X2APIC_MSR_BASE..=X2APIC_MSR_END).contains(&index)
}

/// Read an x2APIC MSR (`0x800..=0x83F`).
pub(super) fn read_x2apic_msr(
    vcpu: &X86_64Vcpu,
    index: u32,
) -> core::result::Result<u64, X86MsrFault> {
    if !identity::x2apic_enabled(vcpu.apic_base) {
        return Err(X86MsrFault::GeneralProtection);
    }
    let Some(controller) = vcpu.mmu.shared_lapic() else {
        return Err(X86MsrFault::GeneralProtection);
    };
    let lapic = controller
        .lock()
        .map_err(|_| X86MsrFault::GeneralProtection)?;

    let offset = u64::from(index - X2APIC_MSR_BASE) << 4;
    let val = match index {
        // APIC ID: full 32-bit x2APIC ID (not shifted by 24 like xAPIC).
        0x802 => u64::from(lapic.read_register(0x020) >> 24),
        // Logical Destination Register: derived cluster ID in x2APIC mode.
        0x80D => {
            let id = lapic.read_register(0x020) >> 24;
            u64::from(((id & 0xFFFF_FFF0) << 12) | (1u32 << (id & 0xF)))
        }
        // ICR: 64-bit combined register (high 32 bits = dest ID, low 32 bits = ICR_LO).
        0x830 => {
            let lo = u64::from(lapic.read_register(0x300));
            let hi = u64::from(lapic.read_register(0x310) >> 24);
            (hi << 32) | lo
        }
        // Write-only MSRs raise #GP(0) on RDMSR.
        0x80B | 0x83F => return Err(X86MsrFault::GeneralProtection),
        // Standard readable 32-bit registers.
        0x803 | 0x808 | 0x80A | 0x80F | 0x810..=0x828 | 0x82F | 0x832..=0x839 | 0x83E => {
            u64::from(lapic.read_register(offset))
        }
        _ => return Err(X86MsrFault::GeneralProtection),
    };
    Ok(val)
}

/// Write an x2APIC MSR (`0x800..=0x83F`).
pub(super) fn write_x2apic_msr(
    vcpu: &mut X86_64Vcpu,
    index: u32,
    value: u64,
) -> core::result::Result<(), X86MsrFault> {
    if !identity::x2apic_enabled(vcpu.apic_base) {
        return Err(X86MsrFault::GeneralProtection);
    }
    let Some(controller) = vcpu.mmu.shared_lapic() else {
        return Err(X86MsrFault::GeneralProtection);
    };
    let mut lapic = controller
        .lock()
        .map_err(|_| X86MsrFault::GeneralProtection)?;

    let offset = u64::from(index - X2APIC_MSR_BASE) << 4;
    match index {
        // Read-only registers raise #GP(0) on WRMSR.
        0x802 | 0x803 | 0x80A | 0x80D | 0x810..=0x827 | 0x839 => {
            return Err(X86MsrFault::GeneralProtection);
        }
        // EOI: non-zero write raises #GP(0) per Intel SDM Vol. 3A §10.12.1.2.
        0x80B => {
            if value != 0 {
                return Err(X86MsrFault::GeneralProtection);
            }
            lapic.write_register(0x0B0, 0);
        }
        // TPR: upper 56 bits reserved zero.
        0x808 => {
            if value > 0xFF {
                return Err(X86MsrFault::GeneralProtection);
            }
            lapic.write_register(0x080, value as u32);
        }
        // ESR: non-zero write raises #GP(0).
        0x828 => {
            if value != 0 {
                return Err(X86MsrFault::GeneralProtection);
            }
            lapic.write_register(0x280, 0);
        }
        // 64-bit ICR: upper 32 bits = destination APIC ID; lower 32 bits = command.
        0x830 => {
            let dest_id = (value >> 32) as u32;
            let lo = value as u32;
            lapic.write_register(0x310, (dest_id & 0xFF) << 24);
            lapic.write_register(0x300, lo);
        }
        // SELF_IPI: vector in bits 7:0, bits 63:8 reserved zero.
        0x83F => {
            if value > 0xFF {
                return Err(X86MsrFault::GeneralProtection);
            }
            // Self-shorthand (0b01 << 18) + Fixed delivery mode (0) + vector.
            let icr_lo = (1u32 << 18) | (value as u32);
            lapic.write_register(0x300, icr_lo);
        }
        // Writable 32-bit control registers (upper 32 bits must be 0).
        0x80F | 0x82F | 0x832..=0x838 | 0x83E => {
            if value >> 32 != 0 {
                return Err(X86MsrFault::GeneralProtection);
            }
            lapic.write_register(offset, value as u32);
        }
        _ => return Err(X86MsrFault::GeneralProtection),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::devices::lapic::LocalApic;
    use std::sync::{Arc, Mutex};
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    #[test]
    fn x2apic_msr_read_write_self_ipi_and_gp_guards() {
        let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());
        let mut vcpu = X86_64Vcpu::new(3, mem);
        let lapic = Arc::new(Mutex::new(LocalApic::new(3)));
        vcpu.mmu.attach_local_apic(lapic.clone());

        // Before EXTD is enabled, x2APIC MSR access raises #GP.
        assert_eq!(
            read_x2apic_msr(&vcpu, 0x802),
            Err(X86MsrFault::GeneralProtection)
        );

        // Enable x2APIC mode.
        vcpu.apic_base |= identity::APIC_BASE_EXTD;
        assert_eq!(read_x2apic_msr(&vcpu, 0x802), Ok(3));
        assert_eq!(read_x2apic_msr(&vcpu, 0x80D), Ok(1 << 3));

        // Write-only / read-only enforcement.
        assert_eq!(
            read_x2apic_msr(&vcpu, 0x80B),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(
            write_x2apic_msr(&mut vcpu, 0x80B, 1),
            Err(X86MsrFault::GeneralProtection)
        );
        assert_eq!(write_x2apic_msr(&mut vcpu, 0x80B, 0), Ok(()));
        assert_eq!(
            write_x2apic_msr(&mut vcpu, 0x802, 0),
            Err(X86MsrFault::GeneralProtection)
        );

        // Enable SVR and issue SELF_IPI for vector 0x45.
        assert_eq!(write_x2apic_msr(&mut vcpu, 0x80F, 0x1FF), Ok(()));
        assert_eq!(write_x2apic_msr(&mut vcpu, 0x83F, 0x45), Ok(()));
        assert_eq!(lapic.lock().unwrap().get_pending_vector(), Some(0x45));
    }
}
