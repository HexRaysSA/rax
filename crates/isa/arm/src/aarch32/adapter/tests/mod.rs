//! Instruction-level AArch32 execution for embedders.

use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;

mod arm926_system;
mod device_stores;
mod fp_access;
mod jazelle;
mod native;
mod page_crossing;
mod random_transfers;
mod user_access;
mod xscale;

const CODE: u64 = 0x1000;
const DATA: u64 = 0x2000;

const MOV_R0_42: u32 = 0xE3A0_002A; // mov r0, #42
const STR_R0_R1: u32 = 0xE581_0000; // str r0, [r1]
const LDR_R0_R1: u32 = 0xE591_0000; // ldr r0, [r1]
const SVC_0: u32 = 0xEF00_0000; // svc #0
const WFI: u32 = 0xE320_F003;
const NOP: u32 = 0xE320_F000;
const USER_MODE: u32 = 0x10;
const SVC_MODE: u32 = 0x13;

/// Guest memory at 0 (16 KiB) with `insns` at [`CODE`]; nothing is mapped at
/// or above 0x4000.
fn new_vcpu(insns: &[u32]) -> (Aarch32Vcpu, Arc<GuestMemoryMmap>) {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    for (i, insn) in insns.iter().enumerate() {
        mem.write_slice(&insn.to_le_bytes(), GuestAddress(CODE + 4 * i as u64))
            .unwrap();
    }
    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.set_current_pc(CODE).unwrap();
    (vcpu, mem)
}

/// A vCPU in Thumb state with `code` at [`CODE`].
fn thumb_vcpu(code: &[u8]) -> (Aarch32Vcpu, Arc<GuestMemoryMmap>) {
    let (mut vcpu, mem) = new_vcpu(&[]);
    mem.write_slice(code, GuestAddress(CODE)).unwrap();
    let mut st = state(&vcpu);
    st.regs.cpsr |= 1 << 5; // T
    st.regs.pc = CODE as u32;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    (vcpu, mem)
}

fn state(vcpu: &Aarch32Vcpu) -> Aarch32CpuState {
    match vcpu.get_state().unwrap() {
        CpuState::Aarch32(state) => state,
        other => panic!("expected AArch32 state, got {other:?}"),
    }
}

fn set_r(vcpu: &mut Aarch32Vcpu, reg: usize, value: u32) {
    let mut st = state(vcpu);
    st.regs.r[reg] = value;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
}

fn fault(result: Result<Option<VcpuExit>>) -> GuestMemoryFault {
    match result {
        Err(Error::GuestAccess(fault)) => fault,
        other => panic!("expected a guest access fault, got {other:?}"),
    }
}

#[test]
fn restored_state_controls_legacy_return_pc_alignment() {
    let mut mismatches = Vec::new();
    for (name, opcode) in [
        ("MOVS", 0xe1b0_f00e),
        ("LDMIA", 0xe8f2_8001),
        ("POP alias", 0xe8fd_8001),
    ] {
        for thumb in [false, true] {
            for low in [2, 3] {
                let (mut vcpu, memory) = new_vcpu(&[opcode]);
                let mut input = state(&vcpu);
                let target = CODE as u32 + 0x80;
                let unaligned = target | low;
                input.regs.cpsr = SVC_MODE;
                input.regs.spsr = SVC_MODE | (u32::from(thumb) << 5);
                input.regs.lr = unaligned;
                input.regs.r[2] = DATA as u32;
                input.regs.sp = DATA as u32;
                let expected = target + if thumb { 2 } else { 0 };
                memory
                    .write_slice(&7u32.to_le_bytes(), GuestAddress(DATA))
                    .unwrap();
                memory
                    .write_slice(&unaligned.to_le_bytes(), GuestAddress(DATA + 4))
                    .unwrap();
                let successor = if thumb {
                    0x2207u16.to_le_bytes().to_vec() // MOVS R2,#7
                } else {
                    0xe3a0_2007u32.to_le_bytes().to_vec() // MOV R2,#7
                };
                memory
                    .write_slice(&successor, GuestAddress(u64::from(expected)))
                    .unwrap();
                vcpu.set_state(&CpuState::Aarch32(input.clone())).unwrap();
                assert!(vcpu.step_insn().unwrap().is_none());
                let output = state(&vcpu);
                if (output.regs.pc, output.regs.cpsr) != (expected, input.regs.spsr) {
                    mismatches.push(format!(
                        "{name}, Thumb={thumb}, low={low}: pc={:#x}, cpsr={:#x}",
                        output.regs.pc, output.regs.cpsr
                    ));
                    continue;
                }
                match name {
                    "LDMIA" => assert_eq!(output.regs.r[2], DATA as u32 + 8),
                    "POP alias" => assert_eq!(output.regs.sp, DATA as u32 + 8),
                    _ => {}
                }
                assert!(vcpu.step_insn().unwrap().is_none());
                assert_eq!(state(&vcpu).regs.r[2], 7);
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn code_and_data_anywhere_in_guest_memory_are_used() {
    // The S3C64xx machine vCPU treats addresses outside its RAM window as
    // open bus; this vCPU has no such window.
    let (mut vcpu, mem) = new_vcpu(&[MOV_R0_42, STR_R0_R1]);
    set_r(&mut vcpu, 1, DATA as u32);
    assert!(vcpu.supports_stepping());
    assert!(vcpu.step_insn().unwrap().is_none());
    assert_eq!(vcpu.current_pc(), CODE + 4);
    assert_eq!(vcpu.instruction_count(), 1);
    assert!(vcpu.step_insn().unwrap().is_none());
    assert_eq!(state(&vcpu).regs.r[0], 42);
    let mut stored = [0u8; 4];
    mem.read_slice(&mut stored, GuestAddress(DATA)).unwrap();
    assert_eq!(u32::from_le_bytes(stored), 42);
    assert_eq!(vcpu.instruction_count(), 2);
}

#[test]
fn unmapped_accesses_fault_at_the_first_missing_byte_without_retiring() {
    let (mut vcpu, _) = new_vcpu(&[LDR_R0_R1]);
    set_r(&mut vcpu, 0, 7);
    set_r(&mut vcpu, 1, 0x8000);
    let f = fault(vcpu.step_insn());
    assert_eq!(f.kind, MemoryFaultKind::Unmapped);
    assert_eq!(f.access, MemoryAccessKind::Read);
    assert_eq!(f.address, 0x8000);
    assert_eq!(vcpu.current_pc(), CODE);
    assert_eq!(state(&vcpu).regs.r[0], 7);
    assert_eq!(vcpu.instruction_count(), 0);

    // A word store straddling the end of memory publishes nothing.
    let (mut vcpu, mem) = new_vcpu(&[STR_R0_R1]);
    set_r(&mut vcpu, 0, 0x1122_3344);
    set_r(&mut vcpu, 1, 0x3FFE);
    let f = fault(vcpu.step_insn());
    assert_eq!(
        (f.kind, f.access, f.address),
        (MemoryFaultKind::Unmapped, MemoryAccessKind::Write, 0x4000)
    );
    let mut tail = [0xAAu8; 2];
    mem.read_slice(&mut tail, GuestAddress(0x3FFE)).unwrap();
    assert_eq!(tail, [0, 0]);

    // An instruction fetch from missing memory.
    let (mut vcpu, _) = new_vcpu(&[]);
    vcpu.set_current_pc(0x5000).unwrap();
    let f = fault(vcpu.step_insn());
    assert_eq!(
        (f.kind, f.access, f.address),
        (MemoryFaultKind::Unmapped, MemoryAccessKind::Fetch, 0x5000)
    );
}

#[test]
fn architectural_undefined_instructions_enter_vector_without_retiring() {
    // Thumb UDF is an architectural Undefined exception, not a decoder failure.
    let (mut vcpu, _) = thumb_vcpu(&[0x00, 0xDE]);
    let old = state(&vcpu).regs.cpsr;
    assert!(vcpu.step_insn().unwrap().is_none());
    let st = state(&vcpu);
    assert_eq!(st.regs.pc, 4);
    assert_eq!(st.regs.cpsr & 31, ProcessorMode::Undefined as u32);
    assert_eq!(st.regs.lr, CODE as u32 + 2);
    assert_eq!(st.regs.spsr, old);
    assert_eq!(vcpu.instruction_count(), 0);
}

#[test]
fn unallocated_fp_instructions_enter_the_guest_undefined_handler() {
    use rax_core::guest::Aarch32Isa;

    for thumb in [false, true] {
        for (opcode, disable_d32) in [
            (0xee31_0802u32, false), // Unallocated scalar FP size 0.
            (0xee31_0902u32, false), // VADD.F16 S0,S2,S4 is absent on this profile.
            (0xeef5_2a10, false),    // VMRS R2,MVFR2 is unallocated on Armv7-A.
            (0xfe00_0800, false),    // VCMLA.F16 D0,D0,D0[0],#0 requires FEAT_FCMA.
            (0xecb0_fb04, true),     // VLDMIA R0!,{D15-D16} crosses the D16 boundary.
        ] {
            let (mut vcpu, memory) = if thumb {
                let [a, b, c, d] = opcode.to_le_bytes();
                thumb_vcpu(&[c, d, a, b])
            } else {
                new_vcpu(&[opcode])
            };
            vcpu.cpu.configure_fp_profile(Aarch32Isa::V7A);
            if disable_d32 {
                vcpu.cpu.cp15.cpacr = crate::aarch32::system::cp15::Cpacr::from_bits(0xc0f0_0000);
            }
            set_r(&mut vcpu, 0, DATA as u32);
            set_r(&mut vcpu, 2, 0x1234_5678);
            vcpu.cpu.vfp.dregs.fill(0x7766_5544_3322_1100);
            memory
                .write_slice(&MOV_R0_42.to_le_bytes(), GuestAddress(4))
                .unwrap();
            let before = state(&vcpu).regs;

            let result = vcpu.step_insn();
            assert!(
                matches!(result, Ok(None)),
                "{opcode:#010x}, Thumb={thumb}: {result:?}"
            );
            let after = state(&vcpu).regs;
            assert_eq!(
                (after.pc, after.cpsr & 31),
                (4, ProcessorMode::Undefined as u32)
            );
            let return_offset = if thumb { 2 } else { 4 };
            assert_eq!(
                (after.lr, after.spsr),
                (CODE as u32 + return_offset, before.cpsr)
            );
            assert_eq!(
                (after.r, after.s, after.d_high, after.fpscr),
                (before.r, before.s, before.d_high, before.fpscr)
            );
            assert_eq!(vcpu.instruction_count(), 0);
            assert!(vcpu.step_insn().unwrap().is_none());
            assert_eq!(state(&vcpu).regs.r[0], 42);
            assert_eq!(vcpu.instruction_count(), 1);
        }
    }
}

#[test]
fn fp_admission_preserves_predicate_and_hyp_trap_priority() {
    use rax_core::guest::Aarch32Isa;

    const HALF_ADD: u32 = 0xee31_0902;
    const SINGLE_ADD: u32 = 0xee31_0a02;
    const UNALLOCATED_ADD: u32 = 0xee31_0802;
    const TGE: u32 = 1 << 27;
    const TCP10_AND_TCP11: u32 = 3 << 10;
    const HYP_VECTOR: u32 = 0x14;

    for thumb in [false, true] {
        for (opcode, skip, expected_hsr) in [
            (UNALLOCATED_ADD, true, 0),
            (UNALLOCATED_ADD, false, 0x0200_0000),
            (HALF_ADD, true, 0),
            (HALF_ADD, false, 0x0200_0000),
            (SINGLE_ADD, false, 0x1fe0_000a),
        ] {
            let (mut vcpu, _) = if thumb {
                let [a, b, c, d] = opcode.to_le_bytes();
                thumb_vcpu(&[c, d, a, b])
            } else {
                new_vcpu(&[if skip { opcode & 0x0fff_ffff } else { opcode }])
            };
            vcpu.cpu.configure_fp_profile(Aarch32Isa::V7AVirt);
            vcpu.cpu.set_nonsecure(true);
            vcpu.cpu.change_mode(ProcessorMode::User);
            vcpu.cpu.cpsr.z = false;
            if skip && thumb {
                vcpu.cpu.cpsr.it_state = 0x08; // IT EQ.
            }
            vcpu.cpu.cp15.hcr = TGE;
            vcpu.cpu.cp15.hcptr |= TCP10_AND_TCP11;
            vcpu.cpu.cp15.nsacr = TCP10_AND_TCP11;
            let saved_cpsr = vcpu.cpu.cpsr.to_u32();

            assert!(vcpu.step_insn().unwrap().is_none());
            assert_eq!(vcpu.cpu.cp15.hsr, expected_hsr);
            if skip {
                assert_eq!(vcpu.current_pc(), CODE + 4);
                assert_eq!(vcpu.cpu.cpsr.mode, ProcessorMode::User as u8);
                assert_eq!(vcpu.cpu.cpsr.it_state, 0);
                assert_eq!(vcpu.instruction_count(), 1);
            } else {
                assert_eq!(vcpu.current_pc(), u64::from(HYP_VECTOR));
                assert_eq!(vcpu.cpu.cpsr.mode, ProcessorMode::Hyp as u8);
                assert_eq!(vcpu.cpu.cp15.elr_hyp, CODE as u32);
                assert_eq!(vcpu.cpu.spsr_hyp.to_u32(), saved_cpsr);
                assert_eq!(vcpu.instruction_count(), 0);
            }
        }
    }
}

#[test]
fn svc_is_taken_through_the_vector_table() {
    let (mut vcpu, _) = new_vcpu(&[SVC_0]);
    let mut st = state(&vcpu);
    st.regs.cpsr = USER_MODE;
    st.regs.pc = CODE as u32;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    assert!(vcpu.step_insn().unwrap().is_none());
    let st = state(&vcpu);
    assert_eq!(st.regs.pc, 0x08, "the SVC vector");
    assert_eq!(st.regs.cpsr & 0x1F, SVC_MODE);
    assert_eq!(st.regs.lr, CODE as u32 + 4, "preferred return address");
    assert_eq!(st.regs.spsr & 0x1F, USER_MODE);
    assert_eq!(vcpu.instruction_count(), 1);
}

#[test]
fn thumb_instructions_advance_by_their_length() {
    // movs r0,#5 ; nop (T1)
    let (mut vcpu, _) = thumb_vcpu(&[0x05, 0x20, 0x00, 0xBF]);
    assert!(vcpu.step_insn().unwrap().is_none());
    assert_eq!(vcpu.current_pc(), CODE + 2);
    assert_eq!(state(&vcpu).regs.r[0], 5);
    assert!(vcpu.step_insn().unwrap().is_none());
    assert_eq!(vcpu.current_pc(), CODE + 4);
}

#[test]
fn wfi_halts_until_woken() {
    let (mut vcpu, _) = new_vcpu(&[WFI, MOV_R0_42]);
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    assert_eq!(vcpu.current_pc(), CODE + 4);
    assert!(matches!(vcpu.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    assert_eq!(state(&vcpu).regs.r[0], 0, "a halted vCPU executes nothing");
    vcpu.wake();
    assert!(vcpu.step_insn().unwrap().is_none());
    assert_eq!(state(&vcpu).regs.r[0], 42);
}

#[test]
fn state_round_trips_banked_and_system_registers() {
    let (mut vcpu, _) = new_vcpu(&[NOP]);
    let mut st = state(&vcpu);
    st.regs.cpsr = SVC_MODE | (1 << 7);
    st.regs.sp = 0x3F00;
    st.regs.lr = 0x1234;
    st.regs.spsr = USER_MODE | (1 << 29);
    st.regs.d_high[3] = 0x0123_4567_89AB_CDEF;
    st.sregs.dacr = 0x5555_5555;
    st.sregs.ttbr0 = 0x0000_4000;
    st.sregs.contextidr = 0x42;
    vcpu.set_state(&CpuState::Aarch32(st.clone())).unwrap();
    let back = state(&vcpu);
    assert_eq!(back.regs.cpsr & 0x1FF, st.regs.cpsr & 0x1FF);
    assert_eq!(
        (back.regs.sp, back.regs.lr, back.regs.spsr),
        (0x3F00, 0x1234, st.regs.spsr)
    );
    assert_eq!(back.regs.d_high[3], 0x0123_4567_89AB_CDEF);
    assert_eq!(
        (back.sregs.dacr, back.sregs.ttbr0, back.sregs.contextidr),
        (0x5555_5555, 0x4000, 0x42)
    );
}

#[test]
fn thumb_wait_hints_halt() {
    // movw r0,#40000 ; subs r0,r0,#1 ; bne -6 ; wfi (Thumb): 80 002
    // instructions ending in the wait, not in the memory after it.
    let (mut vcpu, _) = thumb_vcpu(&[0x49, 0xF6, 0x40, 0x40, 0x40, 0x1E, 0xFD, 0xD1, 0x30, 0xBF]);
    assert!(matches!(vcpu.run().unwrap(), VcpuExit::Hlt));
    assert_eq!(
        (vcpu.current_pc(), vcpu.instruction_count()),
        (CODE + 10, 80_002)
    );

    // wfe also waits; yield and sev do not.
    for (hint, waits) in [
        ([0x20, 0xBF], true),
        ([0x10, 0xBF], false),
        ([0x40, 0xBF], false),
    ] {
        let (mut vcpu, _) = thumb_vcpu(&hint);
        let exit = vcpu.step_insn().unwrap();
        assert_eq!(matches!(exit, Some(VcpuExit::Hlt)), waits, "{hint:x?}");
    }
}

#[test]
fn configured_v8_illegal_execution_preempts_an_unmapped_fetch() {
    const IL: u32 = 1 << 20;
    const MISSING: u64 = 0x8000;
    for thumb in [false, true] {
        let (mut cpu, _) = new_vcpu(&[]);
        cpu.cpu
            .configure_fp_profile(rax_core::guest::Aarch32Isa::V8A32);
        let mut saved = state(&cpu);
        saved.regs.cpsr = SVC_MODE | IL | (u32::from(thumb) << 5);
        saved.regs.pc = MISSING as u32;
        cpu.set_state(&CpuState::Aarch32(saved.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let fault = state(&cpu);
        assert_eq!(cpu.current_pc(), 4);
        assert_eq!(cpu.instruction_count(), 0);
        assert_eq!(fault.regs.cpsr & (IL | 31), 0x1b);
        assert_eq!(fault.regs.spsr, saved.regs.cpsr);
        assert_eq!(fault.regs.lr, MISSING as u32 + if thumb { 2 } else { 4 });
    }
}

#[test]
fn jazelle_lstore_faults_before_publishing_either_word_and_can_retry() {
    use crate::aarch32::profile::Aarch32CoreProfile;

    let (mut vcpu, mem) = new_vcpu(&[0x3f]); // lstore_0
    vcpu.configure_core_profile(Aarch32CoreProfile::arm926ejs(true));
    let cpu = &mut vcpu.cpu;
    cpu.jazelle.jmcr = 1;
    cpu.jazelle.joscr = 2;
    cpu.cpsr.j = true;
    cpu.regs[0] = 0x0123_4567;
    cpu.regs[1] = 0x89ab_cdef;
    cpu.regs[4] = (2 << 2) | 2;
    cpu.regs[7] = 0x3ffc;
    cpu.regs[14] = CODE as u32;
    let before = cpu.regs;
    mem.write_slice(&[0xaa; 4], GuestAddress(0x3ffc)).unwrap();
    let f = fault(vcpu.step_insn());
    assert_eq!(
        (f.kind, f.access, f.address),
        (MemoryFaultKind::Unmapped, MemoryAccessKind::Write, 0x4000)
    );
    assert_eq!(vcpu.cpu.regs, before);
    assert_eq!(vcpu.instruction_count(), 0);
    assert_eq!(
        mem.read_obj::<u32>(GuestAddress(0x3ffc)).unwrap(),
        0xaaaa_aaaa
    );

    vcpu.cpu.regs[7] = 0x3ff8;
    assert!(vcpu.step_insn().unwrap().is_none());
    assert_eq!(vcpu.current_pc(), CODE + 1);
    assert_eq!(vcpu.instruction_count(), 1);
    assert_eq!(
        u64::from_le(mem.read_obj(GuestAddress(0x3ff8)).unwrap()),
        0x89ab_cdef_0123_4567
    );
}
