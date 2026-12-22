use super::*;
use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_isa_arm::aarch32::cpu::Psr;
use rax_isa_arm::aarch32::execute::fp_controls::FpAccessContext;
use rax_state::snapshot::CpuState;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const CODE: u32 = 0x100;
const DATA: u32 = 0x2000;
const VADD: u32 = 0xee31_0a02;

fn fixture(words: &[u32]) -> (Aarch32Vcpu, Arc<GuestMemoryMmap>) {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    for (index, word) in words.iter().enumerate() {
        memory
            .write_slice(
                &word.to_le_bytes(),
                GuestAddress(u64::from(CODE) + 4 * index as u64),
            )
            .unwrap();
    }
    let mut cpu = Aarch32Vcpu::new(0, memory.clone());
    cpu.cpu.regs[15] = CODE;
    (cpu, memory)
}

fn state(cpu: &Aarch32Vcpu) -> Vec<u8> {
    cpu.save_context().unwrap()
}

#[test]
fn backend_context_trait_retains_controls_and_rejects_a_conflicting_projection() {
    let (mut source, memory) = fixture(&[]);
    source.cpu.cp15.cpacr = rax_isa_arm::aarch32::system::cp15::Cpacr::from_bits(0x0050_0000);
    source.cpu.vfp.fpexc = 0;
    source.cpu.regs_irq = [0xaabb_ccdd, 0x1122_3344];
    source.excl.address = Some(DATA);
    source.excl.size = 4;
    let context = source.capture_backend_context().unwrap().unwrap();
    let public = source.get_state().unwrap();
    let legacy = rax_state::x86_64::emulator::EmulatorState::default();
    let mut restored = Aarch32Vcpu::new(0, memory);
    restored
        .restore_checkpoint_context(&public, &legacy, Some(&context))
        .unwrap();
    assert_eq!(state(&restored), state(&source));
    let before = state(&restored);
    let mut conflict = public;
    let CpuState::Aarch32(ref mut conflict) = conflict else {
        panic!()
    };
    conflict.regs.r[0] ^= 1;
    let conflict = CpuState::Aarch32(conflict.clone());
    assert!(
        restored
            .restore_checkpoint_context(&conflict, &legacy, Some(&context))
            .is_err()
    );
    assert_eq!(state(&restored), before);
}

#[test]
fn armv7_d32dis_survives_source_free_backend_restore() {
    use rax_core::guest::Aarch32Isa::V7AVirt;
    use rax_isa_arm::aarch32::cpu::ProcessorMode;

    const CPACR: u32 = 0x80f0_0000;
    const NSACR: u32 = 0x0000_cc00;
    const WRITE_CPACR: u32 = 0xee01_0f50;
    const WRITE_NSACR: u32 = 0xee01_1f51;
    const VADD_D16: u32 = 0xee70_0b00;

    for thumb in [false, true] {
        for (cpacr, nsacr, nonsecure) in [(CPACR | (1 << 30), 0, false), (CPACR, NSACR, true)] {
            let words = [WRITE_CPACR, WRITE_NSACR, VADD_D16]
                .map(|word| if thumb { word.rotate_left(16) } else { word });
            let (mut source, original_memory) = fixture(&words);
            source.cpu.configure_fp_profile(V7AVirt);
            source.cpu.cpsr.t = thumb;
            source.cpu.regs[0] = cpacr;
            source.cpu.regs[1] = nsacr;
            source.cpu.vfp.dregs[0] = 1.0f64.to_bits();
            source.cpu.vfp.dregs[16] = 3.0f64.to_bits();
            assert!(source.step_insn().unwrap().is_none()); // MCR CPACR.
            assert!(source.step_insn().unwrap().is_none()); // MCR NSACR.
            assert_eq!(source.instruction_count(), 2);
            source.cpu.set_nonsecure(nonsecure);
            let context = source.capture_backend_context().unwrap().unwrap();
            let public = source.get_state().unwrap();
            drop(source);
            drop(original_memory);

            let (mut restored, _) = fixture(&words);
            restored.cpu.configure_fp_profile(V7AVirt);
            restored
                .restore_checkpoint_context(&public, &Default::default(), Some(&context))
                .unwrap();
            assert_eq!(restored.cpu.cp15.cpacr.bits(), cpacr);
            assert_eq!(restored.cpu.cp15.nsacr, nsacr);
            assert_eq!(restored.cpu.is_secure(), !nonsecure);
            assert!(restored.step_insn().unwrap().is_none());
            assert_eq!(restored.cpu.cpsr.mode, ProcessorMode::Undefined as u8);
            assert_eq!(restored.instruction_count(), 2);
            assert_eq!(restored.cpu.vfp.dregs[16], 3.0f64.to_bits());

            // Clear the control from the guest and retry the same instruction.
            restored.cpu.change_mode(ProcessorMode::Supervisor);
            restored.cpu.set_nonsecure(false);
            restored.cpu.cpsr.t = thumb;
            restored.cpu.regs[0] = CPACR;
            restored.cpu.regs[1] = 0;
            restored.cpu.regs[15] = CODE;
            for _ in 0..3 {
                assert!(restored.step_insn().unwrap().is_none());
            }
            assert_eq!(restored.instruction_count(), 5);
            assert_eq!(restored.cpu.vfp.dregs[16], 2.0f64.to_bits());
        }
    }
}

#[test]
fn detached_aarch32_checkpoint_replacement_keeps_configured_admission() {
    use rax_core::guest::Aarch32Isa::{V7AVirt, V8A32};
    use rax_isa_arm::aarch32::cpu::ProcessorMode;

    const VADD_D16: u32 = 0xee70_0b00;
    const D32_DISABLE: u32 = 0xc0f0_0000;
    let mut failures = Vec::new();
    for isa in [V7AVirt, V8A32] {
        for thumb in [false, true] {
            let words = [if thumb {
                VADD_D16.rotate_left(16)
            } else {
                VADD_D16
            }];
            let (mut source, original_memory) = fixture(&words);
            source.cpu.configure_fp_profile(isa);
            source.cpu.cpsr.t = thumb;
            source.cpu.vfp.dregs[0] = 1.0f64.to_bits();
            source.cpu.vfp.dregs[16] = 3.0f64.to_bits();
            if isa == V7AVirt {
                source.cpu.cp15.cpacr =
                    rax_isa_arm::aarch32::system::cp15::Cpacr::from_bits(D32_DISABLE);
            } else {
                source.cpu.cpsr.il = true;
            }
            let public = source.get_state().unwrap();
            let private = source.capture_backend_context().unwrap().unwrap();
            drop(source);
            drop(original_memory);

            let (mut target, memory) = fixture(&words);
            target.cpu.configure_fp_profile(isa);
            let mut replacement = target
                .prepare_checkpoint_replacement(
                    &public,
                    &Default::default(),
                    Some(&private),
                    &Default::default(),
                )
                .unwrap()
                .unwrap();
            assert!(matches!(
                replacement.step_insn(),
                Err(rax_core::error::Error::InvalidConfig(message))
                    if message == "AArch32 checkpoint CPU has not been published"
            ));
            let bindings = CheckpointBindings::new(&memory, vec![]);
            {
                let scope = bindings.enter().unwrap();
                replacement
                    .prepare_checkpoint_publication(&scope)
                    .unwrap()
                    .commit();
            }
            assert!(replacement.step_insn().unwrap().is_none());
            let CpuState::Aarch32(result) = replacement.get_state().unwrap() else {
                panic!("expected AArch32 public state");
            };
            let observed = (
                replacement.instruction_count(),
                result.regs.pc,
                result.regs.cpsr & 31,
                result.regs.d_high[0],
            );
            if observed != (0, 4, ProcessorMode::Undefined as u32, 3.0f64.to_bits()) {
                failures.push(format!("{isa:?}, Thumb={thumb}: {observed:x?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn embedder_context_preserves_and_validates_the_event_latch() {
    let (mut source, memory) = fixture(&[0xe320_f004, 0xe320_f002, 0xe320_f002]);
    assert!(source.step_insn().unwrap().is_none()); // SEV.
    let raw = source.save_context().unwrap();
    assert!(raw.starts_with(b"RAXA3206"));
    let mut target = Aarch32Vcpu::new(0, memory);

    let mut invalid = raw.clone();
    // The final bool is the WFE wait flag, which requires a halted CPU.
    *invalid.last_mut().unwrap() = 1;
    let before = state(&target);
    assert!(
        target
            .restore_context(&invalid)
            .unwrap_err()
            .to_string()
            .contains("event wait without a halted CPU")
    );
    assert_eq!(state(&target), before);

    target.restore_context(&raw).unwrap();
    assert!(target.step_insn().unwrap().is_none());
    assert!(matches!(target.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    assert_eq!(target.current_pc(), u64::from(CODE) + 12);
    assert_eq!(target.instruction_count(), 3);
}

#[test]
fn standalone_wfi_predicate_selects_a_precise_hyp_trap() {
    for passes in [false, true] {
        let (mut cpu, memory) = fixture(&[0x0320_f003]); // WFIEQ
        cpu.cpu
            .configure_fp_profile(rax_core::guest::Aarch32Isa::V7AVirt);
        cpu.cpu.set_nonsecure(true);
        cpu.cpu.cp15.scr = 1;
        cpu.cpu.cp15.hcr = 1 << 13;
        cpu.cpu.cp15.hvbar = 0x400;
        cpu.cpu.cpsr.z = passes;
        let saved = cpu.cpu.cpsr.to_u32();
        let outcome = cpu.run_retirement_budget(1).unwrap();
        if passes {
            assert_eq!(outcome.retired, 0);
            assert!(matches!(outcome.stop, RetirementStop::StateChange));
            assert_eq!(cpu.cpu.regs[15], 0x414);
            assert_eq!(cpu.cpu.cp15.elr_hyp, CODE);
            assert_eq!(cpu.cpu.cp15.hsr, 0x07e0_0000);
            assert_eq!(cpu.cpu.spsr_hyp.to_u32(), saved);
            let context = cpu.capture_backend_context().unwrap().unwrap();
            let public = cpu.get_state().unwrap();
            let mut restored = Aarch32Vcpu::new(0, memory);
            restored
                .cpu
                .configure_fp_profile(rax_core::guest::Aarch32Isa::V7AVirt);
            restored
                .restore_checkpoint_context(&public, &Default::default(), Some(&context))
                .unwrap();
            assert_eq!(state(&restored), state(&cpu));
        } else {
            assert_eq!(outcome.retired, 1);
            assert!(matches!(outcome.stop, RetirementStop::BudgetExhausted));
            assert_eq!(cpu.cpu.regs[15], CODE + 4);
            assert_eq!(cpu.cpu.cp15.hsr, 0);
        }
    }
}

#[test]
fn legacy_aarch32_embedder_checkpoint_preserves_guest_wait() {
    // WFI; MOV r0, #7.
    let (mut source, memory) = fixture(&[0xe320_f003, 0xe3a0_0007]);
    assert!(matches!(source.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    let public = source.get_state().unwrap();
    let legacy = source.get_emulator_state().unwrap_or_default();
    // Use the unwrapped version 2 wire image written before halt agreement
    // became mandatory. A fresh backend capture writes the stricter version.
    let complete = rax_contracts::backend_context::BackendContext {
        kind: rax_contracts::backend_context::AARCH32_CONTEXT,
        data: source.save_context().unwrap(),
    };
    assert!(complete.data.starts_with(TAG));
    let running = rax_state::x86_64::emulator::EmulatorState::default();
    let mut target = Aarch32Vcpu::new(0, memory);
    for (emulator, context) in [(&legacy, None), (&running, Some(&complete))] {
        target
            .restore_checkpoint_context(&public, emulator, context)
            .unwrap();
        let retired = target.instruction_count();
        assert!(matches!(target.step_insn().unwrap(), Some(VcpuExit::Hlt)));
        assert_eq!(target.instruction_count(), retired);
        assert_eq!(target.current_pc(), u64::from(CODE + 4));
        target
            .restore_checkpoint_context(&public, &running, None)
            .unwrap();
        assert!(target.step_insn().unwrap().is_none());
        assert_eq!(target.cpu.regs[0], 7);
    }
}

#[test]
fn legacy_aarch32_embedder_checkpoint_discards_target_reservation() {
    let (mut target, memory) = fixture(&[0xe192_1f9f, 0xe182_3f91]);
    let data_address = GuestAddress(u64::from(DATA));
    let word = 0x1234_5678u32;
    memory.write_obj(word.to_le(), data_address).unwrap();
    target.cpu.regs[2] = DATA;
    target.set_current_pc(u64::from(CODE + 4)).unwrap();
    let public = target.get_state().unwrap();
    target.set_current_pc(u64::from(CODE)).unwrap();
    assert!(target.step_insn().unwrap().is_none());
    target
        .restore_checkpoint_context(&public, &Default::default(), None)
        .unwrap();
    assert!(target.step_insn().unwrap().is_none());
    assert_eq!(target.cpu.regs[3], 1);
    assert_eq!(u32::from_le(memory.read_obj(data_address).unwrap()), word);
}

#[test]
fn guest_written_cpacr_and_fpexc_survive_context_restore_and_still_fault() {
    // These are the unchanged guest transfers in the two retained predecessor
    // get_state/set_state failures. Capture occurs after the control write.
    for control in [0xee01_0f50, 0xeee8_0a10] {
        let (mut live, memory) = fixture(&[control, VADD]);
        live.cpu.vfp.write_s_bits(0, 0x1234_5678);
        live.cpu.vfp.write_s_bits(2, 0x3f80_0000);
        live.cpu.vfp.write_s_bits(4, 0x3f80_0000);
        assert!(live.step_insn().unwrap().is_none());
        assert_eq!(live.instruction_count(), 1);
        let mut resumed = Aarch32Vcpu::new(0, memory);
        resumed.restore_context(&state(&live)).unwrap();
        assert!(live.step_insn().unwrap().is_none());
        assert!(resumed.step_insn().unwrap().is_none());
        assert_eq!(live.current_pc(), 4);
        assert_eq!(live.instruction_count(), 1);
        assert_eq!(live.cpu.vfp.read_s_bits(0), 0x1234_5678);
        assert_eq!(state(&live), state(&resumed), "control {control:#010x}");
    }
}

#[test]
fn fp_retirement_wraps_after_restore_in_arm_and_thumb() {
    for (thumb, instruction) in [(false, VADD), (true, VADD.rotate_left(16))] {
        for enabled in [true, false] {
            let (mut live, memory) = fixture(&[instruction]);
            live.cpu.cpsr.t = thumb;
            if !enabled {
                live.cpu.vfp.fpexc = 0;
            }
            live.cpu.vfp.write_s_bits(0, 0x1234_5678);
            live.cpu.vfp.write_s_bits(2, 1.0_f32.to_bits());
            live.cpu.vfp.write_s_bits(4, 2.0_f32.to_bits());
            live.insn_count = u64::MAX;

            let mut resumed = Aarch32Vcpu::new(0, memory);
            resumed.restore_context(&state(&live)).unwrap();
            for cpu in [&mut live, &mut resumed] {
                let run = cpu.run_retirement_budget(1).unwrap();
                if enabled {
                    assert!(matches!(run.stop, RetirementStop::BudgetExhausted));
                    assert_eq!(run.retired, 1);
                    assert_eq!(cpu.current_pc(), u64::from(CODE + 4));
                    assert_eq!(cpu.instruction_count(), 0);
                    assert_eq!(cpu.cpu.vfp.read_s_bits(0), 3.0_f32.to_bits());
                } else {
                    assert!(matches!(run.stop, RetirementStop::StateChange));
                    assert_eq!(run.retired, 0);
                    assert_eq!(cpu.current_pc(), 4);
                    assert_eq!(cpu.instruction_count(), u64::MAX);
                    assert_eq!(cpu.cpu.vfp.read_s_bits(0), 0x1234_5678);
                }
            }
            assert_eq!(state(&live), state(&resumed));
        }
    }
}

#[test]
fn all_represented_cpu_fields_and_banked_modes_roundtrip() {
    let (mut live, memory) = fixture(&[]);
    // Populate every CP15 field, including arrays, raw control bits, timer and
    // ID registers. Bounded u32 values also fit the represented u64 registers.
    fn fill(value: &mut serde_json::Value, seed: &mut u32) {
        match value {
            serde_json::Value::Object(fields) => {
                for value in fields.values_mut() {
                    fill(value, seed);
                }
            }
            serde_json::Value::Array(values) => {
                for value in values {
                    fill(value, seed);
                }
            }
            serde_json::Value::Number(_) => {
                *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *value = (*seed).into();
            }
            _ => panic!("unexpected CP15 state field"),
        }
    }
    let mut cp15 = serde_json::to_value(&live.cpu.cp15).unwrap();
    fill(&mut cp15, &mut 0x1234_5678);
    live.cpu.cp15 = serde_json::from_value(cp15).unwrap();
    live.cpu.cp15.ttbr0 = 0xfedc_ba98_7654_3210;
    live.cpu.cp15.cntpct = u64::MAX - 19;
    live.cpu.regs = std::array::from_fn(|i| 0x1000_0000 + i as u32);
    live.cpu.regs_usr = [0x11, 0x12];
    live.cpu.regs_usr_high = [0x18, 0x19, 0x1a, 0x1b, 0x1c];
    live.cpu.regs_fiq = [0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2d, 0x2e];
    live.cpu.regs_irq = [0x31, 0x32];
    live.cpu.regs_svc = [0x41, 0x42];
    live.cpu.regs_mon = [0x51, 0x52];
    live.cpu.regs_abt = [0x61, 0x62];
    live.cpu.regs_und = [0x71, 0x72];
    live.cpu.sp_hyp = 0x81;
    for (index, psr) in [
        &mut live.cpu.spsr_fiq,
        &mut live.cpu.spsr_irq,
        &mut live.cpu.spsr_svc,
        &mut live.cpu.spsr_mon,
        &mut live.cpu.spsr_abt,
        &mut live.cpu.spsr_und,
        &mut live.cpu.spsr_hyp,
    ]
    .into_iter()
    .enumerate()
    {
        *psr = Psr::from_u32(0xf80f_01d0 ^ ((index as u32) << 28));
    }
    live.cpu.vfp.dregs = std::array::from_fn(|i| 0x1234_5678_abcd_0000 + i as u64);
    live.cpu.vfp.fpscr = rax_isa_arm::aarch32::execute::vfp::Fpscr::from_bits(0xf7c8_009f);
    live.cpu.vfp.fpexc = 0x700;
    live.cpu.vfp.fpsid = 0x1234_5678;
    live.cpu.vfp.mvfr0 = 0x1357_9bdf;
    live.cpu.vfp.mvfr1 = 0x2468_ace0;
    live.cpu.vfp.mvfr2 = 0x5566_7788;
    live.cpu.nonsecure = true;
    live.cpu.carry_out = true;
    live.cpu.overflow = true;
    live.cpu.branch_to = Some(0x8000);
    live.insn_count = u64::MAX - 1;
    let saved = state(&live);
    let mut resumed = Aarch32Vcpu::new(0, memory);
    resumed.restore_context(&saved).unwrap();
    assert_eq!(state(&resumed), saved);
    for mode in [
        ProcessorMode::User,
        ProcessorMode::Fiq,
        ProcessorMode::Irq,
        ProcessorMode::Supervisor,
        ProcessorMode::Monitor,
        ProcessorMode::Abort,
        ProcessorMode::Undefined,
        ProcessorMode::Hyp,
        ProcessorMode::System,
    ] {
        live.cpu.change_mode(mode);
        resumed.cpu.change_mode(mode);
        assert_eq!(state(&live), state(&resumed), "mode {mode:?}");
    }
}

#[test]
fn exclusive_load_store_continuation_keeps_the_reservation() {
    // LLVM MC encoding is retained under docs/development/a32-context/.
    let (mut live, memory) = fixture(&[0xe192_1f9f, 0xe182_3f91]);
    live.cpu.regs[2] = DATA;
    memory
        .write_obj(0x1234_5678u32.to_le(), GuestAddress(u64::from(DATA)))
        .unwrap();
    assert!(live.step_insn().unwrap().is_none());
    let saved = state(&live);
    let (mut resumed, restored_memory) = fixture(&[0xe192_1f9f, 0xe182_3f91]);
    restored_memory
        .write_obj(0x1234_5678u32.to_le(), GuestAddress(u64::from(DATA)))
        .unwrap();
    resumed.restore_context(&saved).unwrap();
    assert!(live.step_insn().unwrap().is_none());
    assert!(resumed.step_insn().unwrap().is_none());
    assert_eq!(
        live.cpu.regs[3], 0,
        "STREX must succeed after restored LDREX"
    );
    assert_eq!(state(&live), state(&resumed));
    let a: u32 = memory.read_obj(GuestAddress(u64::from(DATA))).unwrap();
    let b: u32 = restored_memory
        .read_obj(GuestAddress(u64::from(DATA)))
        .unwrap();
    assert_eq!(a, b);
}

#[test]
fn halted_context_keeps_pc_and_count_until_explicit_wake() {
    let (mut live, memory) = fixture(&[0xe320_f003, 0xe320_f000]);
    assert!(matches!(live.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    let mut resumed = Aarch32Vcpu::new(0, memory);
    resumed.restore_context(&state(&live)).unwrap();
    assert!(matches!(resumed.step_insn().unwrap(), Some(VcpuExit::Hlt)));
    assert_eq!(resumed.current_pc(), u64::from(CODE + 4));
    assert_eq!(resumed.instruction_count(), 1);
    live.wake();
    resumed.wake();
    assert!(live.step_insn().unwrap().is_none());
    assert!(resumed.step_insn().unwrap().is_none());
    assert_eq!(state(&live), state(&resumed));
}

#[test]
fn malformed_context_never_partially_changes_the_target() {
    let (live, _) = fixture(&[]);
    let saved = state(&live);
    let (mut target, _) = fixture(&[]);
    target.cpu.regs[0] = 0xdead_beef;
    let before = state(&target);
    for end in 0..saved.len() {
        assert!(
            target.restore_context(&saved[..end]).is_err(),
            "prefix {end}"
        );
        assert_eq!(state(&target), before);
    }
    for mutation in 0..5 {
        let mut context: Context = rax_core::codec::deserialize_strict(&saved[8..]).unwrap();
        match mutation {
            0 => context.id = 1,
            1 => context.cpu.cpsr.mode = 0,
            2 => context.cpu.spsr_irq.ge = 16,
            3 => context.cpu.instruction_size = 3,
            4 => {
                context.exclusive_address = Some(DATA);
                context.exclusive_size = 3;
            }
            _ => unreachable!(),
        }
        let mut raw = TAG.to_vec();
        raw.extend(rax_core::codec::serialize(&context).unwrap());
        assert!(target.restore_context(&raw).is_err(), "mutation {mutation}");
        assert_eq!(state(&target), before);
    }
    let mut trailing = saved.clone();
    trailing.push(0);
    assert!(target.restore_context(&trailing).is_err());
    assert!(target.restore_context(&vec![0; MAX_PAYLOAD + 9]).is_err());
    let unknown = !rax_model_arm::common::features::ArmFeatures::all().bits();
    assert_ne!(unknown, 0);
    let mut unknown_features = saved.clone();
    // Tag, ID, then the first Armv7Cpu field: the u64 feature mask.
    unknown_features[12..20].copy_from_slice(&unknown.to_le_bytes());
    assert!(target.restore_context(&unknown_features).is_err());
    assert_eq!(state(&target), before);
}

#[test]
fn restored_mmu_controls_replace_the_targets_cached_flat_view() {
    let (mut live, memory) = fixture(&[0xe320_f000]);
    let virtual_code = 0x0010_0000 + CODE;
    // Short-descriptor section mapping VA 0x00100000 -> PA 0, domain0,
    // privileged/user RW. The table is at PA0; its index1 entry is PA4.
    memory
        .write_obj(0x0000_0c02u32.to_le(), GuestAddress(4))
        .unwrap();
    live.cpu.cp15.ttbr0 = 0;
    live.cpu.cp15.ttbcr = 0;
    live.cpu.cp15.dacr = 3;
    live.cpu.cp15.sctlr =
        rax_isa_arm::aarch32::system::cp15::Sctlr::from_bits(live.cpu.cp15.sctlr.bits() | 1);
    live.cpu.regs[15] = virtual_code;
    let saved = state(&live);
    let mut resumed = Aarch32Vcpu::new(0, memory);
    assert_eq!(
        resumed
            .translate_addr(u64::from(virtual_code), rax_contracts::MemAccess::Exec)
            .unwrap(),
        u64::from(virtual_code)
    );
    resumed.restore_context(&saved).unwrap();
    assert_eq!(
        resumed
            .translate_addr(u64::from(virtual_code), rax_contracts::MemAccess::Exec)
            .unwrap(),
        u64::from(CODE)
    );
    assert!(live.step_insn().unwrap().is_none());
    assert!(resumed.step_insn().unwrap().is_none());
    assert_eq!(resumed.current_pc(), u64::from(virtual_code + 4));
    assert_eq!(state(&live), state(&resumed));
}

#[test]
fn projected_enclosing_pe_context_is_rejected_before_mutation() {
    let (mut live, _) = fixture(&[]);
    let saved = state(&live);
    let mut context: Context = rax_core::codec::deserialize_strict(&saved[8..]).unwrap();
    context.cpu.fp_access_context = Some(FpAccessContext {
        current_el: 0,
        secure: false,
        have_el2: true,
        have_el3: true,
        el1_aarch64: true,
        el2_aarch64: true,
        el3_aarch64: true,
        el2_enabled: true,
        vhe: false,
        cpacr: 3 << 20,
        fpexc: 1 << 30,
        nsacr: 0xc00,
        hcptr: 0,
        hcr: 0,
        hstr: 0,
        cptr_el2: 0,
        cptr_el3: 0,
    });
    let mut raw = TAG.to_vec();
    raw.extend(rax_core::codec::serialize(&context).unwrap());
    assert!(live.restore_context(&raw).is_err());
    assert_eq!(state(&live), saved);
    live.cpu.fp_access_context = context.cpu.fp_access_context;
    assert!(live.save_context().is_err());
}

#[test]
fn thumb_it_state_and_decoder_mode_survive_the_boundary() {
    let (mut live, memory) = fixture(&[]);
    for (index, halfword) in [0xbf08u16, 0x2001, 0x2102].into_iter().enumerate() {
        memory
            .write_obj(
                halfword.to_le(),
                GuestAddress(u64::from(CODE) + 2 * index as u64),
            )
            .unwrap();
    }
    live.cpu.cpsr.t = true;
    live.cpu.cpsr.z = true;
    assert!(live.step_insn().unwrap().is_none());
    assert_ne!(live.cpu.cpsr.it_state, 0);
    let mut resumed = Aarch32Vcpu::new(0, memory);
    resumed.restore_context(&state(&live)).unwrap();
    for _ in 0..2 {
        assert!(live.step_insn().unwrap().is_none());
        assert!(resumed.step_insn().unwrap().is_none());
        assert_eq!(state(&live), state(&resumed));
    }
    let CpuState::Aarch32(final_state) = resumed.get_state().unwrap() else {
        panic!()
    };
    assert_eq!(&final_state.regs.r[..2], &[1, 2]);
}

#[test]
fn checkpoint_halt_projection_must_match_standalone_cpu() {
    let (mut source, memory) = fixture(&[0xe320_f003]);
    let mut target = Aarch32Vcpu::new(0, memory);
    for halted in [false, true] {
        if halted {
            assert!(matches!(source.step_insn().unwrap(), Some(VcpuExit::Hlt)));
        }
        let cpu = source.get_state().unwrap();
        let private = source.capture_backend_context().unwrap().unwrap();
        let mut public = source.get_emulator_state().unwrap_or_default();
        assert_eq!(public.halted, halted);
        target
            .restore_checkpoint_context(&cpu, &public, Some(&private))
            .unwrap();
        assert_eq!(
            target.get_emulator_state().unwrap_or_default().halted,
            halted
        );

        let before = target.save_context().unwrap();
        public.halted = !halted;
        let error = target
            .restore_checkpoint_context(&cpu, &public, Some(&private))
            .unwrap_err();
        assert!(error.to_string().contains("public halt state"), "{error}");
        assert_eq!(target.save_context().unwrap(), before);
    }

    // The raw API still reads and writes the established layouts. Early
    // complete checkpoint writers could pair those bytes with no public wait.
    let raw = source.save_context().unwrap();
    assert!(raw.starts_with(b"RAXA3202"));
    let legacy = rax_contracts::backend_context::BackendContext {
        kind: rax_contracts::backend_context::AARCH32_CONTEXT,
        data: raw,
    };
    target
        .restore_checkpoint_context(
            &source.get_state().unwrap(),
            &Default::default(),
            Some(&legacy),
        )
        .unwrap();
    assert!(target.get_emulator_state().unwrap().halted);
}

#[test]
fn disabled_fhm_profile_survives_private_context_restore() {
    let (mut source, memory) = fixture(&[0xfc220813]);
    source.cpu.cp15.id_isar6 = 0;
    let raw = source.save_context().unwrap();
    assert!(raw.starts_with(b"RAXA3202"));
    let mut target = Aarch32Vcpu::new(0, memory);
    target.restore_context(&raw).unwrap();
    assert_eq!(target.cpu.cp15.id_isar6, 0);
    let before = target.cpu.vfp.dregs;
    let insn = rax_model_arm::decoder::Aarch32Decoder::decode(0xfc220813).unwrap();
    let mut memory = rax_isa_arm::aarch32::cpu::FlatMemory::new(4096, 0);
    assert!(matches!(
        rax_isa_arm::aarch32::execute::instructions::Executor::new(&mut target.cpu, &mut memory)
            .execute(&insn),
        rax_isa_arm::aarch32::execute::instructions::ExecResult::Undefined
    ));
    assert_eq!(target.cpu.vfp.dregs, before);
}

#[test]
fn miscellaneous_and_fused_profiles_preserve_admission_after_backend_restore() {
    #[derive(serde::Deserialize)]
    struct Case {
        arm_raw: u32,
        thumb_raw: u32,
        kind: String,
    }
    #[derive(serde::Deserialize)]
    struct Cases {
        cases: Vec<Case>,
    }
    let cases: Cases = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../docs/development/a32-fp-controls/feature-admission/misc-and-fma-cases.json"
    )))
    .unwrap();
    assert_eq!(cases.cases.len(), 86);
    let mut count = 0;
    for case in cases.cases {
        for thumb in [false, true] {
            for (fused, miscellaneous) in [(0, 0), (1, 0), (1, 0x43)] {
                let (mut live, memory) = fixture(&[]);
                let raw = if thumb { case.thumb_raw } else { case.arm_raw };
                let bytes = if thumb {
                    let high = ((raw >> 16) as u16).to_le_bytes();
                    let low = (raw as u16).to_le_bytes();
                    [high[0], high[1], low[0], low[1]]
                } else {
                    raw.to_le_bytes()
                };
                memory
                    .write_slice(&bytes, GuestAddress(u64::from(CODE)))
                    .unwrap();
                live.cpu.cpsr.t = thumb;
                live.cpu.vfp.mvfr1 = 0x0211_1111 | (fused << 28);
                live.cpu.vfp.mvfr2 = miscellaneous;
                live.cpu.cp15.id_isar6 = 0;
                let public = live.get_state().unwrap();
                let private = live.capture_backend_context().unwrap().unwrap();
                let mut restored = Aarch32Vcpu::new(0, memory);
                restored
                    .restore_checkpoint_context(
                        &public,
                        &rax_state::x86_64::emulator::EmulatorState::default(),
                        Some(&private),
                    )
                    .unwrap();
                assert_eq!(state(&restored), state(&live));
                let expected = if case.kind == "Fused" {
                    fused == 1
                } else {
                    miscellaneous == 0x43
                };
                for cpu in [&mut live, &mut restored] {
                    let saved_cpsr = cpu.cpu.cpsr.to_u32();
                    let before_fp = (cpu.cpu.vfp.dregs, cpu.cpu.vfp.fpscr.bits());
                    let result = cpu.run_retirement_budget(1).unwrap();
                    assert_eq!(result.retired, u64::from(expected));
                    assert!(matches!(
                        (&result.stop, expected),
                        (RetirementStop::BudgetExhausted, true)
                            | (RetirementStop::StateChange, false)
                    ));
                    assert_eq!(cpu.instruction_count(), u64::from(expected));
                    if expected {
                        assert_eq!(cpu.current_pc(), u64::from(CODE + 4));
                    } else {
                        assert_eq!(cpu.current_pc(), 4);
                        assert_eq!(cpu.cpu.regs[14], CODE + if thumb { 2 } else { 4 });
                        assert_eq!(cpu.cpu.spsr_und.to_u32(), saved_cpsr);
                        assert_eq!((cpu.cpu.vfp.dregs, cpu.cpu.vfp.fpscr.bits()), before_fp);
                    }
                    assert_eq!(cpu.cpu.vfp.mvfr1, 0x0211_1111 | (fused << 28));
                    assert_eq!(cpu.cpu.vfp.mvfr2, miscellaneous);
                }
                assert_eq!(state(&restored), state(&live));
                count += 1;
            }
        }
    }
    assert_eq!(count, 516);
}
