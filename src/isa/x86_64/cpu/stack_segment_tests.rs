use super::*;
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
