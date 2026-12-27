use super::*;
use crate::execute::system::x86_real_mode_segment;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const EFER_LMA: u64 = 1 << 10;

fn test_vcpu() -> X86_64Vcpu {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    X86_64Vcpu::new(0, mem)
}

fn enable_long_mode(vcpu: &mut X86_64Vcpu) {
    vcpu.sregs.efer = EFER_LMA;
    vcpu.sregs.cs.l = true;
}

#[test]
fn long_mode_stack_helpers_ignore_ss_base() {
    let mut vcpu = test_vcpu();
    enable_long_mode(&mut vcpu);
    vcpu.sregs.ss.base = 0x1000;

    vcpu.regs.rsp = 0x2000;
    vcpu.push64(0x1122_3344_5566_7788).unwrap();
    assert_eq!(vcpu.regs.rsp, 0x1ff8);
    assert_eq!(
        vcpu.mmu.read_u64(0x1ff8, &vcpu.sregs).unwrap(),
        0x1122_3344_5566_7788
    );
    assert_eq!(vcpu.mmu.read_u64(0x2ff8, &vcpu.sregs).unwrap(), 0);
    vcpu.mmu
        .write_u64(0x2ff8, 0x8877_6655_4433_2211, &vcpu.sregs)
        .unwrap();
    assert_eq!(vcpu.pop64().unwrap(), 0x1122_3344_5566_7788);
    assert_eq!(vcpu.regs.rsp, 0x2000);

    vcpu.regs.rsp = 0x2100;
    vcpu.push32(0xaabb_ccdd).unwrap();
    assert_eq!(vcpu.regs.rsp, 0x20fc);
    assert_eq!(vcpu.mmu.read_u32(0x20fc, &vcpu.sregs).unwrap(), 0xaabb_ccdd);
    assert_eq!(vcpu.mmu.read_u32(0x30fc, &vcpu.sregs).unwrap(), 0);
    vcpu.mmu
        .write_u32(0x30fc, 0xddcc_bbaa, &vcpu.sregs)
        .unwrap();
    assert_eq!(vcpu.pop32().unwrap(), 0xaabb_ccdd);
    assert_eq!(vcpu.regs.rsp, 0x2100);

    vcpu.regs.rsp = 0x2200;
    vcpu.push16(0xeeff).unwrap();
    assert_eq!(vcpu.regs.rsp, 0x21fe);
    assert_eq!(vcpu.mmu.read_u16(0x21fe, &vcpu.sregs).unwrap(), 0xeeff);
    assert_eq!(vcpu.mmu.read_u16(0x31fe, &vcpu.sregs).unwrap(), 0);
    vcpu.mmu.write_u16(0x31fe, 0xffee, &vcpu.sregs).unwrap();
    assert_eq!(vcpu.pop16().unwrap(), 0xeeff);
    assert_eq!(vcpu.regs.rsp, 0x2200);
}

/// PUSHA, POPA, far CALL, RETF and IRET restart from the first stack access after
/// a fault of a later one.
#[test]
fn instructions_with_several_stack_accesses_fault_without_moving_rsp() {
    const CR0_PE: u64 = 1;
    // Three words or doublewords fit on the stack in both directions.
    const STACK: u64 = 0x8000;
    const STACK_SIZE: u64 = 0x1000;

    for (instruction, width, pushes) in [
        (&[0x60][..], 4, true),
        (&[0x66, 0x60], 2, true),
        (&[0x61], 4, false),
        (&[0x66, 0x61], 2, false),
        (&[0xCB], 4, false),
        (&[0xCA, 8, 0], 4, false),
        (&[0xCF], 4, false),
        (&[0x9A, 0, 0, 0, 0, 8, 0], 4, true),
        // The far pointer is behind the instruction.
        (&[0xFF, 0x1D, 6, 0, 0, 0, 0, 0, 0, 0, 8, 0], 4, true),
    ] {
        // Far CALL writes and RETF reads two values, IRET reads three.
        let available = if matches!(instruction[0], 0x9A | 0xCA | 0xCB | 0xFF) {
            1
        } else {
            2
        };
        let memory = Arc::new(
            GuestMemoryMmap::<()>::from_ranges(&[
                (GuestAddress(0), 0x1000),
                (GuestAddress(STACK), STACK_SIZE as usize),
            ])
            .unwrap(),
        );
        memory.write_slice(instruction, GuestAddress(0)).unwrap();
        let mut vcpu = X86_64Vcpu::new(0, memory);
        vcpu.sregs.cr0 = CR0_PE;
        vcpu.sregs.cs.db = true;
        vcpu.sregs.ss.db = true;
        vcpu.sregs.gdt.limit = 0xFFFF;
        vcpu.regs.rip = 0;
        vcpu.regs.rsp = if pushes {
            STACK + available * width
        } else {
            STACK + STACK_SIZE - available * width
        };
        let registers = |vcpu: &X86_64Vcpu| {
            let general: [u64; 8] = std::array::from_fn(|index| vcpu.get_reg(index as u8, 8));
            (general, vcpu.regs.rip)
        };
        let before = registers(&vcpu);

        assert!(vcpu.step().is_err(), "{instruction:02x?} does not fault");
        assert_eq!(registers(&vcpu), before, "{instruction:02x?}");
    }
}

/// The low bits of a segment address are not a privilege level, so that IRET and
/// RETF never take SP and SS from the stack in real mode.
#[test]
fn far_returns_in_real_mode_go_to_every_segment() {
    for (instruction, size) in [(0xCF_u8, 6), (0xCB, 4)] {
        for (from, to) in [(0x100_u16, 0x203_u16), (0x103, 0x200), (0x102, 0x301)] {
            let mut vcpu = test_vcpu();
            vcpu.sregs.cr0 = 0;
            vcpu.sregs.cs = x86_real_mode_segment(from, false);
            vcpu.sregs.ss = x86_real_mode_segment(0x400, false);
            vcpu.regs.rip = 0x10;
            vcpu.regs.rsp = 0x80;
            let code = u64::from(from) * 16 + 0x10;
            vcpu.mmu.write_u8(code, instruction, &vcpu.sregs).unwrap();
            for (index, value) in [0x1234, to, 0x0202].into_iter().enumerate() {
                let address = 0x4080 + 2 * index as u64;
                vcpu.mmu.write_u16(address, value, &vcpu.sregs).unwrap();
            }

            vcpu.step().unwrap();

            let found = (
                vcpu.regs.rip,
                vcpu.sregs.cs.selector,
                vcpu.sregs.cs.base,
                vcpu.regs.rsp,
                vcpu.sregs.ss.selector,
            );
            let expected = (0x1234, to, u64::from(to) * 16, 0x80 + size, 0x400);
            assert_eq!(found, expected, "{instruction:#x} from {from:#x}");
        }
    }
}

#[test]
fn non_long_mode_stack_helpers_use_ss_base() {
    let mut vcpu = test_vcpu();
    vcpu.sregs.ss.base = 0x1000;

    vcpu.regs.rsp = 0x2000;
    vcpu.push64(0x0102_0304_0506_0708).unwrap();

    assert_eq!(vcpu.regs.rsp, 0x1ff8);
    assert_eq!(vcpu.mmu.read_u64(0x1ff8, &vcpu.sregs).unwrap(), 0);
    assert_eq!(
        vcpu.mmu.read_u64(0x2ff8, &vcpu.sregs).unwrap(),
        0x0102_0304_0506_0708
    );
}
