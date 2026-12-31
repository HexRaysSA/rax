//! CPUID instruction.

use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::Result;

use crate::cpu::{InsnContext, X86_64Vcpu};

pub(crate) use rax_model_x86_64::system::cpuid::{X86CpuidState, evaluate_cpuid};

/// CPUID (0x0F 0xA2)
pub fn cpuid(vcpu: &mut X86_64Vcpu, ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    execute_cpuid(vcpu, ctx.cursor as u64)
}

/// CPUID with `length` bytes: EAX, EBX, ECX and EDX of the leaf in EAX and the
/// subleaf in ECX.
pub(crate) fn execute_cpuid(vcpu: &mut X86_64Vcpu, length: u64) -> Result<Option<VcpuExit>> {
    let (eax, ebx, ecx, edx) = evaluate_cpuid(
        vcpu.regs.rax as u32,
        vcpu.regs.rcx as u32,
        X86CpuidState {
            initial_apic_id: vcpu.id(),
            cr4: vcpu.sregs.cr4,
            xcr0: vcpu.xcr0,
            xeon_phi_avx512: vcpu.xeon_phi_avx512,
            vp2intersect: vcpu.vp2intersect,
            sse4a: vcpu.sse4a_enabled(),
            tbm: vcpu.tbm_enabled(),
            xop: vcpu.xop_enabled(),
            apx: vcpu.apx_enabled(),
            x2apic: vcpu.mmu.shared_lapic().is_some(),
        },
    );

    vcpu.regs.rax = eax as u64;
    vcpu.regs.rbx = ebx as u64;
    vcpu.regs.rcx = ecx as u64;
    vcpu.regs.rdx = edx as u64;
    vcpu.regs.rip += length;
    vcpu.serialize_instructions();
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    use crate::cpu::MAX_INSN_LEN;

    fn vcpu() -> X86_64Vcpu {
        let mem =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
        X86_64Vcpu::new(0, mem)
    }

    fn cpuid_ctx() -> InsnContext {
        let instruction = [0x0f, 0xa2];
        let mut bytes = [0; MAX_INSN_LEN];
        bytes[..instruction.len()].copy_from_slice(&instruction);
        InsnContext {
            bytes,
            bytes_len: instruction.len(),
            cursor: 2,
            rex: None,
            rex2: None,
            operand_size_override: false,
            address_size_override: false,
            rep_prefix: None,
            op_size: 4,
            rip_relative_offset: 0,
            segment_override: None,
            evex: None,
            opcode: 0xa2,
            has_lock: false,
            aligned_operand: false,
            narrow_address: None,
            boundary_gp: false,
            boundary_fault: None,
        }
    }

    #[test]
    fn cpuid_sse4a_bit_tracks_feature_gate() {
        let mut vcpu = vcpu();
        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 0x8000_0001;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rcx & (1 << 6), 0);

        let mut ctx = cpuid_ctx();
        vcpu.set_sse4a_enabled(true);
        vcpu.regs.rax = 0x8000_0001;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rcx & (1 << 6), 1 << 6);
    }

    #[test]
    fn cpuid_tbm_bit_tracks_feature_gate() {
        let mut vcpu = vcpu();
        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 0x8000_0001;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rcx & (1 << 21), 0);

        let mut ctx = cpuid_ctx();
        vcpu.set_tbm_enabled(true);
        vcpu.regs.rax = 0x8000_0001;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rcx & (1 << 21), 1 << 21);
        assert_eq!(
            vcpu.regs.rcx & (1 << 11),
            0,
            "the independent XOP bit must remain clear unless explicitly enabled"
        );
    }

    #[test]
    fn cpuid_xop_bit_tracks_feature_gate_independently_from_tbm() {
        let mut vcpu = vcpu();
        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 0x8000_0001;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rcx & (1 << 11), 0);
        assert_eq!(vcpu.regs.rcx & (1 << 21), 0);

        let mut ctx = cpuid_ctx();
        vcpu.set_xop_enabled(true);
        vcpu.regs.rax = 0x8000_0001;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rcx & (1 << 11), 1 << 11);
        assert_eq!(vcpu.regs.rcx & (1 << 21), 0);
    }

    #[test]
    fn cpuid_advertises_implemented_hint_and_cache_features() {
        let mut vcpu = vcpu();

        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 1;
        vcpu.regs.rcx = 0;
        cpuid(&mut vcpu, &mut ctx).unwrap();
        assert_eq!(vcpu.regs.rcx & (1 << 3), 1 << 3);

        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 7;
        vcpu.regs.rcx = 0;
        cpuid(&mut vcpu, &mut ctx).unwrap();
        assert_eq!(vcpu.regs.rcx & (1 << 2), 1 << 2);
        assert_eq!(vcpu.regs.rbx & (1 << 9), 1 << 9);
        assert_eq!(vcpu.regs.rdx & (1 << 9), 0);

        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 0x8000_0001;
        vcpu.regs.rcx = 0;
        cpuid(&mut vcpu, &mut ctx).unwrap();
        assert_eq!(vcpu.regs.rcx & (1 << 8), 1 << 8);

        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 0x8000_0008;
        vcpu.regs.rcx = 0;
        cpuid(&mut vcpu, &mut ctx).unwrap();
        assert_eq!(vcpu.regs.rbx & (1 << 9), 1 << 9);
    }

    #[test]
    fn cpuid_advertises_implemented_debug_extensions_control() {
        let mut vcpu = vcpu();
        let mut ctx = cpuid_ctx();
        vcpu.regs.rax = 1;
        vcpu.regs.rcx = 0;

        cpuid(&mut vcpu, &mut ctx).unwrap();

        assert_eq!(vcpu.regs.rdx & (1 << 2), 1 << 2);
    }
}
