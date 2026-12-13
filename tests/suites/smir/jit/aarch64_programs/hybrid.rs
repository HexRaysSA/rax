//! Scalar peepholes with guest GPRs reserved by the AArch64 entry trampoline.

use super::{
    OptLevel, ProgramState, execute_direct, execute_smir, initial_state, lift_program,
    optimize_function,
};

#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
use super::{Aarch64Lowerer, SmirLowerer, execute_native, execute_raw_hardware};
#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
use rax::smir::lower::runtime::is_aarch64_hybrid_native_safe_excluding;

// Raw EL0 execution must preserve the platform register, state pointer and LR.
// The second word in each pair is assembled with X18/X28/X30 renamed to
// X10/X11/X12. Swap the state in both directions, including read/write aliases.
#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
fn rename_for_hardware(mut state: ProgramState) -> ProgramState {
    state.x.swap(18, 10);
    state.x.swap(28, 11);
    state.x.swap(30, 12);
    state
}

fn check_hybrid_instruction(word: u32, hardware_word: u32) {
    let mut function = lift_program(&[word]);
    function.attrs.preserve_interpreter_frontiers = true;
    let mut states = Vec::new();
    for (nzcv, x28) in [
        (0x2000_0000, 0x0001_6fdf_bec0),
        (0x6000_0000, 8),
        (0x1000_0000, 32),
        (0x4000_0000, 33),
        (0, u64::MAX),
        (0xf000_0000, 0),
    ] {
        let mut state = initial_state(0x8123_abcd_4567_fedc);
        state.x[9] = 0xe000_0000_0000_0000;
        state.x[28] = x28;
        state.nzcv = nzcv;
        let reference = execute_direct(&[word], &state);
        #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
        {
            let raw = execute_raw_hardware(&[hardware_word], &rename_for_hardware(state.clone()));
            assert_eq!(
                rename_for_hardware(raw),
                reference,
                "EL0 vs direct word={word:#010x} NZCV={nzcv:#x} X28={x28:#x}"
            );
        }
        states.push((state, reference));
    }

    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut optimized = function.clone();
        optimize_function(&mut optimized, level);
        for (initial, reference) in &states {
            assert_eq!(
                execute_smir(&optimized, initial),
                *reference,
                "SMIR {level:?} word={word:#010x} initial={initial:?}"
            );
        }

        #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
        {
            assert!(is_aarch64_hybrid_native_safe_excluding(
                &optimized,
                &Default::default(),
                true,
                &Default::default()
            ));
            let mut lowerer = Aarch64Lowerer::new();
            lowerer.set_hybrid_state_regs(true);
            lowerer.set_mem_helpers(true);
            let result = lowerer
                .lower_function(&optimized)
                .unwrap_or_else(|e| panic!("hybrid lowering {level:?} word={word:#010x}: {e:?}"));
            assert!(result.relocations.is_empty());
            let code = lowerer.finalize().unwrap();
            // Catch a direct write to the reserved host GPR before executing it.
            if matches!(word & 31, 18 | 28 | 30) {
                assert!(
                    !code
                        .chunks_exact(4)
                        .any(|bytes| bytes == word.to_le_bytes()),
                    "unmapped destination {level:?} word={word:#010x}"
                );
            }
            for (initial, reference) in &states {
                assert_eq!(
                    execute_native(&code, result.entry_offset, initial),
                    *reference,
                    "hybrid {level:?} word={word:#010x} initial={initial:?}"
                );
            }
        }
    }
}

#[test]
fn variable_shifts_reduce_the_count_modulo_the_register_width() {
    // LSLV, LSRV, ASRV and RORV. Include every equality partition of
    // Rd/Rn/Rm, WZR inputs and the register choices used by dyld and malloc.
    for base in [0x1ac0_2000, 0x9ac0_2000] {
        for operation in 0..4 {
            for (rd, rn, rm) in [
                (12, 11, 10),
                (8, 10, 8),
                (11, 12, 11),
                (1, 1, 2),
                (0, 1, 1),
                (2, 2, 2),
                (0, 31, 2),
                (0, 1, 31),
            ] {
                let word = base | (rm << 16) | (operation << 10) | (rn << 5) | rd;
                let states = [
                    32,
                    33,
                    96,
                    0,
                    1,
                    31,
                    63,
                    64,
                    65,
                    0xffff_ffff_0000_002a,
                    u64::MAX,
                ]
                .map(|count| {
                    let mut state = initial_state(0x8123_abcd_4567_fedc);
                    if rn != 31 {
                        state.x[rn as usize] = 0x0123_4567_8000_ff01;
                    }
                    if rm != 31 {
                        state.x[rm as usize] = count;
                    }
                    state
                });
                super::assert_program_parity_for_states(&[word], &states);
            }
        }
    }
}

#[test]
fn masked_word_shifts_keep_guest_registers_in_hybrid_state() {
    for operation in 0..3 {
        let bits = operation << 10;
        // Guest W28 holds both the count and the result. W18 and W30
        // exercise the other two reserved register mappings independently.
        check_hybrid_instruction(0x1adc_203c | bits, 0x1acb_202b | bits);
        check_hybrid_instruction(0x1adc_225e | bits, 0x1acb_214c | bits);
    }
}

#[test]
#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
fn native_word_shift_fusion_requires_the_exact_mask_and_physical_registers() {
    use rax::smir::ir::flags::FlagUpdate;
    use rax::smir::ir::ops::OpKind;
    use rax::smir::ir::types::SrcOperand;

    for word in [0x1ac8_2148u32, 0x1ac8_2548, 0x1ac8_2948] {
        let function = lift_program(&[word]);
        let mut lowerer = Aarch64Lowerer::new();
        lowerer.lower_function(&function).unwrap();
        let code = lowerer.finalize().unwrap();
        assert_eq!(&code[..4], &word.to_le_bytes());

        for (mask, update) in [(0x3f, FlagUpdate::None), (0x1f, FlagUpdate::All)] {
            let mut invalid = function.clone();
            let OpKind::And { src2, flags, .. } = &mut invalid.blocks[0].ops[0].kind else {
                panic!("expected an explicit count mask");
            };
            *src2 = SrcOperand::Imm(mask);
            *flags = update;
            super::assert_native_rejected(&invalid);
        }
    }
    for word in [0x1adc_2020, 0x1ac2_2240, 0x1ac2_203e] {
        super::assert_native_rejected(&lift_program(&[word]));
    }
}

#[test]
fn conditional_select_uses_guest_sources_and_destinations() {
    for (guest, hardware) in [
        (0x9a9c_0349, 0x9a8b_0349), // CSEL X9, X26, X28, EQ
        (0x1a9e_0649, 0x1a8c_0549), // CSINC W9, W18, W30, EQ
        (0xda9e_165c, 0xda8c_154b), // CSNEG X28, X18, X30, NE
        (0xda9e_039e, 0xda8c_016c), // CSINV X30, X28, X30, EQ
        (0x1a92_13d2, 0x1a8a_118a), // CSEL W18, W30, W18, NE
    ] {
        check_hybrid_instruction(guest, hardware);
    }
}

#[test]
fn unconditional_selects_retain_the_true_operand_even_with_equal_sources() {
    for (guest, hardware) in [
        (0x1a92_e640, 0x1a8a_e540), // CSINC W0, W18, W18, AL
        (0xda9c_f39c, 0xda8b_f16b), // CSINV X28, X28, X28, NV
        (0x5a9c_e79e, 0x5a8b_e56c), // CSNEG W30, W28, W28, AL
        (0x9a9f_f7f2, 0x9a9f_f7ea), // CSINC X18, XZR, XZR, NV
        (0x5a9f_e3fc, 0x5a9f_e3eb), // CSINV W28, WZR, WZR, AL
    ] {
        check_hybrid_instruction(guest, hardware);
    }
}

#[test]
fn bitfield_insert_preserves_guest_destination_bits_and_aliases() {
    for (guest, hardware) in [
        (0xb340_f389, 0xb340_f169), // BFXIL X9, X28, #0, #61
        (0x3304_4392, 0x3304_416a), // BFXIL W18, W28, #4, #13
        (0xb341_fe5e, 0xb341_fd4c), // BFXIL X30, X18, #1, #63
        (0xb343_ff9c, 0xb343_fd6b), // BFXIL X28, X28, #3, #61
    ] {
        check_hybrid_instruction(guest, hardware);
    }
}

#[test]
fn longer_peepholes_respect_state_backed_registers() {
    for (guest, hardware) in [
        (0x93dc_2749, 0x93cb_2749), // EXTR X9, X26, X28, #9
        (0xdac0_0789, 0xdac0_0569), // REV16 X9, X28
        (0xdac0_0b89, 0xdac0_0969), // REV32 X9, X28
        (0xdac0_1789, 0xdac0_1569), // CLS X9, X28
    ] {
        check_hybrid_instruction(guest, hardware);
    }
}

#[test]
fn inverted_logic_tracks_registers_inside_shifted_operands() {
    for (guest, hardware) in [
        (0x4a7c_7f49, 0x4a6b_7f49), // EON W9, W26, W28, LSR #31
        (0x2abc_7b49, 0x2aab_7b49), // ORN W9, W26, W28, ASR #30
        (0x4afc_7f49, 0x4aeb_7f49), // EON W9, W26, W28, ROR #31
        (0xca3c_0f49, 0xca2b_0f49), // EON X9, X26, X28, LSL #3
        (0xcafc_ff5c, 0xcaeb_ff4b), // EON X28, X26, X28, ROR #63
    ] {
        check_hybrid_instruction(guest, hardware);
    }
}
