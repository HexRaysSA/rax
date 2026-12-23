use super::*;
use rax_model_riscv::{Csr, FlatMemory, Isa, RiscVConfig, Xlen, cause, decode};

const CODE: u64 = 0x100;
const TRAP_VECTOR: u64 = 0x200;
const TVM: u64 = 1 << 20;
const TW: u64 = 1 << 21;
const SATP: u16 = 0x180;
const WFI: u32 = 0x1050_0073;
const READ_SATP: u32 = 0x1800_2273; // csrrs x4, satp, x0
const WRITE_SATP: u32 = 0x1800_9073; // csrrw x0, satp, x1

fn hart(cfg: RiscVConfig, origin: Priv, status: u64, word: u32) -> RiscVCpu {
    let mut cpu = RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 4096)));
    cpu.set_pc(CODE);
    cpu.write_memory(CODE, &word.to_le_bytes()).unwrap();
    cpu.csr_write(Csr::Mstatus as u16, status).unwrap();
    cpu.csr_write(Csr::Mtvec as u16, TRAP_VECTOR).unwrap();
    cpu.set_privilege(origin);
    cpu
}

fn assert_illegal(cpu: &mut RiscVCpu, word: u32) {
    assert_eq!(cpu.step(), RiscVExit::Trap(Trap::illegal(word)));
    assert_eq!(cpu.pc(), TRAP_VECTOR);
    assert_eq!(cpu.csr_read(Csr::Mepc as u16), Ok(CODE));
    assert_eq!(cpu.csr_read(Csr::Mcause as u16), Ok(cause::ILLEGAL_INSTR));
    assert_eq!(cpu.csr_read(Csr::Mtval as u16), Ok(u64::from(word)));
    assert_eq!(cpu.instret(), 0);
}

fn assert_retired(cpu: &mut RiscVCpu, exit: RiscVExit) {
    assert_eq!(cpu.step(), exit);
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.instret(), 1);
}

fn cpu_with_xlen(xlen: Xlen, isa: Isa) -> RiscVCpu {
    RiscVCpu::new(
        RiscVConfig { xlen, isa },
        Box::new(FlatMemory::new(0, 0x1_0000)),
    )
}

fn cpu(isa: Isa) -> RiscVCpu {
    cpu_with_xlen(Xlen::Rv64, isa)
}

fn run_one(c: &mut RiscVCpu, w: u32) -> RiscVExit {
    c.write_memory(c.pc(), &w.to_le_bytes()).unwrap();
    c.step()
}

#[test]
fn mepc_masks_the_configured_ialign_on_reads_and_mret() {
    let mut no_c = cpu(Isa::rv_i());
    no_c.csr_write(0x341, 0x1003).unwrap();
    assert_eq!(no_c.csr_read(0x341), Ok(0x1000));
    no_c.mret();
    assert_eq!(no_c.pc(), 0x1000);

    let mut with_c = cpu(Isa {
        c: true,
        ..Isa::rv_i()
    });
    with_c.csr_write(0x341, 0x1003).unwrap();
    assert_eq!(with_c.csr_read(0x341), Ok(0x1002));
    with_c.mret();
    assert_eq!(with_c.pc(), 0x1002);
}

#[test]
fn mret_clears_mprv_only_when_returning_below_machine_mode() {
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let isa = Isa::rv64gc();
        let mret = decode(0x3020_0073, xlen, &isa);
        for target in [Priv::User, Priv::Supervisor, Priv::Machine] {
            let mut hart = cpu_with_xlen(xlen, isa);
            let mpie = 1 << 7;
            let mpp = (target as u64) << 11;
            hart.csr_write(0x341, 0x102).unwrap();
            hart.csr_write(0x300, MSTATUS_MPRV | mpp | mpie).unwrap();

            assert_eq!(hart.execute_insn(&mret, 0x1000), Ok(RiscVExit::Continue));
            assert_eq!(hart.privilege(), target);
            assert_eq!(hart.pc(), 0x102);
            let mprv = if target == Priv::Machine {
                MSTATUS_MPRV
            } else {
                0
            };
            let stack_mask = MSTATUS_MPRV | (3 << 11) | mpie | (1 << 3);
            assert_eq!(
                hart.csr_read(0x300).unwrap() & stack_mask,
                mprv | mpie | (1 << 3)
            );
        }
    }
}

#[test]
fn sepc_masks_ialign_and_sret_restores_only_supervisor_stack() {
    let mut hart = cpu(Isa::rv64gc());
    let sret = decode(0x1020_0073, Xlen::Rv64, &Isa::rv64gc());
    let machine_stack = (0b11 << 11) | (1 << 7) | (1 << 3);
    hart.mstatus = machine_stack | (1 << 17) | (1 << 8) | (1 << 5);
    hart.sepc = 0x2003;
    hart.priv_ = Priv::Supervisor;

    assert_eq!(hart.execute_insn(&sret, 0x1000), Ok(RiscVExit::Continue));
    assert_eq!(hart.pc(), 0x2002);
    assert_eq!(hart.privilege(), Priv::Supervisor);
    assert_eq!(hart.mstatus & machine_stack, machine_stack);
    assert_ne!(hart.mstatus & (1 << 1), 0, "SIE <- SPIE");
    assert_ne!(hart.mstatus & (1 << 5), 0, "SPIE <- 1");
    assert_eq!(hart.mstatus & (1 << 8), 0, "SPP <- U");
    assert_eq!(hart.mstatus & (1 << 17), 0, "MPRV clears below M-mode");

    let mut no_c = cpu(Isa::rv_i());
    no_c.csr_write(0x141, 0x3003).unwrap();
    assert_eq!(no_c.csr_read(0x141), Ok(0x3000));
    no_c.priv_ = Priv::Supervisor;
    assert_eq!(no_c.sret(&sret), Ok(()));
    assert_eq!(no_c.pc(), 0x3000);
    assert_eq!(no_c.privilege(), Priv::User);
    assert_eq!(no_c.mstatus & (1 << 1), 0);
    assert_ne!(no_c.mstatus & (1 << 5), 0);
}

#[test]
fn sret_privilege_and_tsr_failures_do_not_commit_state() {
    let sret = decode(0x1020_0073, Xlen::Rv64, &Isa::rv64gc());
    for (privilege, status) in [(Priv::User, 0), (Priv::Supervisor, 1 << 22)] {
        let mut cpu = cpu(Isa::rv64gc());
        cpu.priv_ = privilege;
        cpu.mstatus = status | (1 << 5) | (1 << 8);
        cpu.sepc = 0x2000;
        cpu.pc = 0x1000;
        let before = (cpu.pc, cpu.priv_, cpu.mstatus, cpu.sepc);
        assert_eq!(cpu.sret(&sret), Err(Trap::illegal(sret.raw)));
        assert_eq!((cpu.pc, cpu.priv_, cpu.mstatus, cpu.sepc), before);
    }
}

#[test]
fn sstatus_cannot_escalate_sret_via_mpp() {
    let mut c = cpu(Isa::rv64gc());
    c.csr_write(0x100, 0b11 << 11).unwrap();
    assert_eq!(c.csr_read(0x300).unwrap() & (0b11 << 11), 0);

    c.priv_ = Priv::Supervisor;
    c.mepc = 0x40;
    c.set_pc(0x100);
    assert_eq!(run_one(&mut c, 0x1020_0073), RiscVExit::Continue); // sret
    assert_ne!(c.priv_, Priv::Machine);
}

#[test]
fn privileged_fences_are_flat_memory_noops() {
    let mut c = cpu(Isa::rv64gc());
    c.set_pc(0x300);
    c.set_x(10, 0x4000);
    c.set_x(11, 0x22);
    let sys = |funct7: u32, rs2: u32, rs1: u32| (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | 0x73;
    for w in [
        sys(0x09, 11, 10), // sfence.vma a0, a1
        sys(0x0b, 11, 10), // sinval.vma a0, a1
        sys(0x0c, 0, 0),   // sfence.w.inval
        sys(0x0c, 1, 0),   // sfence.inval.ir
        sys(0x11, 11, 10), // hfence.vvma a0, a1
        sys(0x13, 11, 10), // hinval.vvma a0, a1
        sys(0x31, 11, 10), // hfence.gvma a0, a1
        sys(0x33, 11, 10), // hinval.gvma a0, a1
    ] {
        assert_eq!(run_one(&mut c, w), RiscVExit::Continue);
    }
    assert_eq!(c.x(10), 0x4000);
    assert_eq!(c.x(11), 0x22);
    assert_eq!(c.pc(), 0x300 + 8 * 4);
}

#[test]
fn hypervisor_virtual_load_store_use_flat_memory() {
    let mut c = cpu(Isa::rv64gc());
    c.set_x(1, 0x3000);
    c.write_memory(0x3000, &[0x80, 0x7f, 0x34, 0x12, 0, 0, 0, 0])
        .unwrap();

    // hlv.b x3, (x1)
    assert_eq!(
        run_one(
            &mut c,
            (0x30 << 25) | (1 << 15) | (4 << 12) | (3 << 7) | 0x73
        ),
        RiscVExit::Continue
    );
    assert_eq!(c.x(3), (-128i64) as u64);

    // hlvx.hu x4, (x1)
    assert_eq!(
        run_one(
            &mut c,
            (0x32 << 25) | (3 << 20) | (1 << 15) | (4 << 12) | (4 << 7) | 0x73
        ),
        RiscVExit::Continue
    );
    assert_eq!(c.x(4), 0x7f80);

    // hsv.w x5, (x1)
    c.set_x(5, 0xaabb_ccdd);
    assert_eq!(
        run_one(
            &mut c,
            (0x35 << 25) | (5 << 20) | (1 << 15) | (4 << 12) | 0x73
        ),
        RiscVExit::Continue
    );
    let mut buf = [0u8; 4];
    c.read_memory(0x3000, &mut buf).unwrap();
    assert_eq!(u32::from_le_bytes(buf), 0xaabb_ccdd);
}

#[test]
fn translation_fences_obey_privilege_and_tvm() {
    let fences = [
        (0x1200_0073, true),  // sfence.vma
        (0x1600_0073, true),  // sinval.vma
        (0x1800_0073, false), // sfence.w.inval
        (0x1810_0073, false), // sfence.inval.ir
        (0x2200_0073, false), // hfence.vvma
        (0x2600_0073, false), // hinval.vvma
        (0x6200_0073, true),  // hfence.gvma
        (0x6600_0073, true),  // hinval.gvma
    ];
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let cfg = RiscVConfig {
            xlen,
            ..RiscVConfig::rv64gc()
        };
        for (word, intercepted) in fences {
            assert_illegal(&mut hart(cfg, Priv::User, 0, word), word);
            assert_retired(
                &mut hart(cfg, Priv::Supervisor, 0, word),
                RiscVExit::Continue,
            );
            assert_retired(
                &mut hart(cfg, Priv::Machine, TVM, word),
                RiscVExit::Continue,
            );
            let mut supervisor = hart(cfg, Priv::Supervisor, TVM, word);
            if intercepted {
                assert_illegal(&mut supervisor, word);
            } else {
                assert_retired(&mut supervisor, RiscVExit::Continue);
            }
        }
    }
}

#[test]
fn hypervisor_invalidation_requires_both_extensions() {
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        for h in [false, true] {
            for svinval in [false, true] {
                let isa = Isa {
                    h,
                    svinval,
                    ..Isa::rv64gc()
                };
                for word in [0x2600_0073, 0x6600_0073] {
                    assert_eq!(decode(word, xlen, &isa).is_illegal(), !(h && svinval));
                }
            }
        }
    }
}

#[test]
fn standard_satp_is_bare_and_checks_reads_and_writes_before_side_effects() {
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let cfg = RiscVConfig {
            xlen,
            ..RiscVConfig::rv64gc()
        };
        for word in [READ_SATP, WRITE_SATP] {
            for (origin, status) in [(Priv::User, 0), (Priv::Supervisor, TVM)] {
                let mut cpu = hart(cfg, origin, status, word);
                cpu.set_x(1, u64::MAX);
                cpu.set_x(4, 127);
                assert_illegal(&mut cpu, word);
                assert_eq!(cpu.x(4), 127);
                assert_eq!(cpu.csr_read(SATP), Ok(0));
            }
            for (origin, status) in [(Priv::Supervisor, 0), (Priv::Machine, TVM)] {
                let mut cpu = hart(cfg, origin, status, word);
                cpu.set_x(1, u64::MAX);
                cpu.set_x(4, 127);
                assert_retired(&mut cpu, RiscVExit::Continue);
                assert_eq!(cpu.x(4), if word == READ_SATP { 0 } else { 127 });
                assert_eq!(cpu.csr_read(SATP), Ok(0));
            }
        }
    }
}

#[test]
fn xsoteria_sparse_csr_survives_a_checkpoint() {
    let cfg = RiscVConfig {
        xlen: Xlen::Rv32,
        isa: Isa::ti50(),
    };
    let mut cpu = hart(cfg, Priv::Supervisor, TVM, READ_SATP);
    cpu.csr_write(SATP, 0x1234_5678).unwrap();
    let state = cpu.checkpoint_state();
    cpu.csr_write(SATP, 0).unwrap();
    state.install(&mut cpu);
    assert_retired(&mut cpu, RiscVExit::Continue);
    assert_eq!(cpu.x(4), 0x1234_5678);
}

#[test]
fn wfi_admission_precedes_wakeup_and_survives_a_checkpoint() {
    let cfg = RiscVConfig::rv64gc();
    const SSIP: u64 = 1 << cause::INT_S_SOFTWARE;
    assert_illegal(&mut hart(cfg, Priv::User, 0, WFI), WFI);
    assert_retired(&mut hart(cfg, Priv::Supervisor, 0, WFI), RiscVExit::Wfi);
    assert_retired(&mut hart(cfg, Priv::Machine, TW, WFI), RiscVExit::Wfi);

    // The hart can see this interrupt for wakeup while SIE masks delivery.
    let mut cpu = hart(cfg, Priv::Supervisor, TVM | TW, WFI);
    cpu.csr_write(Csr::Mideleg as u16, SSIP).unwrap();
    cpu.csr_write(Csr::Mie as u16, SSIP).unwrap();
    cpu.csr_write(Csr::Mip as u16, SSIP).unwrap();
    let state = cpu.checkpoint_state();
    cpu.csr_write(Csr::Mstatus as u16, 0).unwrap();
    assert_retired(&mut cpu, RiscVExit::Continue);
    state.clone().install(&mut cpu);
    assert_illegal(&mut cpu, WFI);
    assert_eq!(cpu.csr_read(Csr::Mip as u16), Ok(SSIP));

    state.install(&mut cpu);
    cpu.write_memory(CODE, &READ_SATP.to_le_bytes()).unwrap();
    assert_illegal(&mut cpu, READ_SATP);
}
