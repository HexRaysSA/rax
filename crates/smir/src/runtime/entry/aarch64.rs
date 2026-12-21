use super::*;

// movz x0, #42 ; ret  → proves the MAP_JIT W^X mapping executes and the
// identity trampoline marshals a result register back out, independent of
// the lowerer. This is the AArch64 analogue of `exec_mem_runs_raw_block`.
#[test]
fn exec_mem_runs_raw_block_aarch64() {
    // d2800540 movz x0, #42 ; d65f03c0 ret
    let code: [u8; 8] = [0x40, 0x05, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    mem.run_aarch64_identity(0, &mut regs);
    assert_eq!(regs.x[0], 42, "X0 should be 42");
}

#[test]
fn aarch32_exit_result_distinguishes_ordinary_return() {
    let code = 0xd65f_03c0u32.to_le_bytes(); // ret
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch32GuestRegs::default();
    let result = mem.run_aarch32_identity_exit(0, &mut regs);
    assert_eq!(
        result,
        Aarch32NativeExit {
            exited: false,
            pc: 0
        }
    );
}

// add x0, x1, x2 ; ret  → guest GPR marshal IN as well as OUT.
#[test]
fn exec_mem_marshals_inputs_aarch64() {
    // 8b020020 add x0, x1, x2 ; d65f03c0 ret
    let code: [u8; 8] = [0x20, 0x00, 0x02, 0x8b, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.x[1] = 40;
    regs.x[2] = 2;
    mem.run_aarch64_identity(0, &mut regs);
    assert_eq!(regs.x[0], 42, "X0 should be X1+X2");
}

// Exercise the high callee-saved guest registers (x19..x29) round-trip,
// since the trampoline loads/stores those via single ldr/str (not the ldp
// pairs used for x0..x17).
#[test]
fn exec_mem_high_regs_roundtrip_aarch64() {
    // 8b150293 add x19, x20, x21 ; aa1303e0 mov x0, x19 ; d65f03c0 ret
    let code: [u8; 12] = [
        0x93, 0x02, 0x15, 0x8b, 0xe0, 0x03, 0x13, 0xaa, 0xc0, 0x03, 0x5f, 0xd6,
    ];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.x[20] = 100;
    regs.x[21] = 23;
    mem.run_aarch64_identity(0, &mut regs);
    assert_eq!(regs.x[19], 123, "X19 = X20 + X21");
    assert_eq!(regs.x[0], 123, "X0 = X19");
}

// subs x0, x1, x1 ; ret  → NZCV marshals out (5-5=0 sets Z and C).
#[test]
fn exec_mem_nzcv_roundtrip_aarch64() {
    // eb010020 subs x0, x1, x1 ; d65f03c0 ret
    let code: [u8; 8] = [0x20, 0x00, 0x01, 0xeb, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.x[1] = 5;
    mem.run_aarch64_identity(0, &mut regs);
    assert_eq!(regs.x[0], 0, "5 - 5 = 0");
    assert_ne!(regs.nzcv & (1 << 30), 0, "Z (bit 30) set on zero result");
    assert_ne!(regs.nzcv & (1 << 29), 0, "C (bit 29) set: no borrow");
    assert_eq!(regs.nzcv & (1 << 31), 0, "N (bit 31) clear");
}

// FP trampoline: V-register + FPCR/FPSR marshaling. fadd d0,d1,d2 reads the
// low 64 bits (f64) of V1,V2 and writes V0; this proves run_aarch64_identity_fp
// marshals the SIMD/FP register file in and out.
#[test]
fn exec_mem_fp_marshals_v_regs_aarch64() {
    // 1e622820 fadd d0, d1, d2 ; d65f03c0 ret
    let code: [u8; 8] = [0x20, 0x28, 0x62, 0x1e, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.v[2] = (2.0_f64).to_bits(); // V1 low (d1)
    regs.v[4] = (3.0_f64).to_bits(); // V2 low (d2)
    mem.run_aarch64_identity_fp(0, &mut regs);
    assert_eq!(f64::from_bits(regs.v[0]), 5.0, "V0 = V1 + V2 (f64)");
}

fn read_host_fpcr() -> u64 {
    let value: u64;
    unsafe {
        core::arch::asm!(
            "mrs {value}, fpcr",
            value = out(reg) value,
            options(nomem, nostack, preserves_flags)
        );
    }
    value
}

#[test]
fn exec_mem_fp_trampoline_roundtrips_fpcr_aarch64() {
    // d51b4400 msr fpcr, x0 ; d65f03c0 ret
    let code: [u8; 8] = [0x00, 0x44, 0x1b, 0xd5, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.x[0] = 0x00c0_0000;
    let host_fpcr = read_host_fpcr();

    mem.run_aarch64_identity_fp(0, &mut regs);

    assert_eq!(regs.fpcr & 0xffff_ffff, 0x00c0_0000);
    assert_eq!(read_host_fpcr(), host_fpcr, "host FPCR must be restored");
}

// The FP trampoline must still marshal GPRs/NZCV exactly like the scalar one.
#[test]
fn exec_mem_fp_trampoline_preserves_gprs_aarch64() {
    // 8b020020 add x0, x1, x2 ; d65f03c0 ret
    let code: [u8; 8] = [0x20, 0x00, 0x02, 0x8b, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.x[1] = 40;
    regs.x[2] = 2;
    regs.x[25] = 0x1234_5678; // callee-saved guest reg must round-trip
    mem.run_aarch64_identity_fp(0, &mut regs);
    assert_eq!(regs.x[0], 42);
    assert_eq!(regs.x[25], 0x1234_5678);
}

// NZCV marshals IN: cset x0 reads the Z flag we seed in the struct.
// cseteq x0  ==  csinc x0, xzr, xzr, ne  →  x0 = (Z==1) ? 1 : 0.
#[test]
fn exec_mem_nzcv_marshals_in_aarch64() {
    // 9a9f17e0 cset x0, eq ; d65f03c0 ret
    let code: [u8; 8] = [0xe0, 0x17, 0x9f, 0x9a, 0xc0, 0x03, 0x5f, 0xd6];
    let mem = ExecMem::new(&code).expect("ExecMem map");
    let mut regs = Aarch64GuestRegs::default();
    regs.nzcv = 1 << 30; // Z set
    mem.run_aarch64_identity(0, &mut regs);
    assert_eq!(regs.x[0], 1, "cset eq reads the seeded Z flag");
}
