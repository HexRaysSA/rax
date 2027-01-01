//! Byte offsets in the x86-64 guest register file.

use super::*;
use std::mem::{align_of, size_of};

/// Check fields and their constants against fixed byte offsets.
///
/// Each constant derives from its field, so comparing the two would accept a
/// reordered structure.
macro_rules! assert_offsets {
    ($($field:ident => $constant:ident == $offset:literal,)*) => {
        $(
            assert_eq!(offset_of!(GuestRegs, $field), $offset, "{}", stringify!($field));
            assert_eq!($constant, $offset, "{}", stringify!($constant));
        )*
    };
}

#[test]
fn x86_vector_guest_state_layout_matches_trampoline_offsets() {
    assert_offsets! {
        zmm => X86_GUEST_ZMM_OFFSET == 320,
        k => X86_GUEST_K_OFFSET == 2368,
        vector_active => X86_GUEST_VECTOR_ACTIVE_OFFSET == 2432,
        mxcsr => X86_GUEST_MXCSR_OFFSET == 2440,
        host_mxcsr => X86_HOST_MXCSR_OFFSET == 2444,
        tsc_aux => X86_GUEST_TSC_AUX_OFFSET == 2448,
        pkru => X86_GUEST_PKRU_OFFSET == 2452,
        xcr0 => X86_GUEST_XCR0_OFFSET == 2456,
        xgetbv1 => X86_GUEST_XGETBV1_OFFSET == 2464,
        cr4 => X86_GUEST_CR4_OFFSET == 2472,
        cr0 => X86_GUEST_CR0_OFFSET == 2480,
        cpl => X86_GUEST_CPL_OFFSET == 2488,
        apx_enabled => X86_GUEST_APX_ENABLED_OFFSET == 2496,
        vec_load_fn => X86_GUEST_VEC_LOAD_FN_OFFSET == 2504,
        vec_store_fn => X86_GUEST_VEC_STORE_FN_OFFSET == 2512,
        pair_load_fn => X86_GUEST_PAIR_LOAD_FN_OFFSET == 2520,
        pair_store_fn => X86_GUEST_PAIR_STORE_FN_OFFSET == 2528,
        mm => X86_GUEST_MM_OFFSET == 2536,
        mmx_active => X86_GUEST_MMX_ACTIVE_OFFSET == 2600,
        x87_tag_word => X86_GUEST_X87_TAG_WORD_OFFSET == 2608,
        cpuid_fn => X86_GUEST_CPUID_FN_OFFSET == 2616,
        cpuid_xeon_phi_avx512 => X86_GUEST_CPUID_XEON_PHI_AVX512_OFFSET == 2624,
        cpuid_vp2intersect => X86_GUEST_CPUID_VP2INTERSECT_OFFSET == 2632,
        cpuid_sse4a => X86_GUEST_CPUID_SSE4A_OFFSET == 2640,
        kernel_gs_base => X86_GUEST_KERNEL_GS_BASE_OFFSET == 2648,
        tsc_fn => X86_GUEST_TSC_FN_OFFSET == 2656,
        ac_flag => X86_GUEST_AC_FLAG_OFFSET == 2664,
        cr2 => X86_GUEST_CR2_OFFSET == 2672,
        cr3 => X86_GUEST_CR3_OFFSET == 2680,
        cr8 => X86_GUEST_CR8_OFFSET == 2688,
        dr0 => X86_GUEST_DR0_OFFSET == 2696,
        dr1 => X86_GUEST_DR1_OFFSET == 2704,
        dr2 => X86_GUEST_DR2_OFFSET == 2712,
        dr3 => X86_GUEST_DR3_OFFSET == 2720,
        dr6 => X86_GUEST_DR6_OFFSET == 2728,
        dr7 => X86_GUEST_DR7_OFFSET == 2736,
        vector_scratch => X86_GUEST_VECTOR_SCRATCH_OFFSET == 3008,
        cpuid_tbm => X86_GUEST_CPUID_TBM_OFFSET == 3072,
        cpuid_xop => X86_GUEST_CPUID_XOP_OFFSET == 3080,
    }
    assert_eq!(align_of::<GuestRegs>(), 64);

    let mut regs = GuestRegs::default();
    let low = [0x0101_0101_0101_0101; 8];
    let high = [0x3131_3131_3131_3131; 8];
    regs.set_zmm(0, low);
    regs.set_zmm(31, high);
    assert_eq!(regs.get_zmm(0), low);
    assert_eq!(regs.get_zmm(31), high);
    assert_eq!(regs.mxcsr, 0x1F80);
    assert_eq!(regs.x87_tag_word, 0xFFFF);
    assert_eq!(regs.cpuid_fn, 0);
    assert_eq!(regs.cpuid_xeon_phi_avx512, 0);
    assert_eq!(regs.cpuid_vp2intersect, 0);
    assert_eq!(regs.cpuid_sse4a, 0);
    assert_eq!(regs.cpuid_tbm, 0);
    assert_eq!(regs.cpuid_xop, 0);
    assert_eq!(regs.kernel_gs_base, 0);
    assert_eq!(regs.tsc_fn, 0);
    assert_eq!(regs.vector_scratch, [0; 8]);
}

#[test]
fn x86_scalar_and_system_state_layout_matches_native_offsets() {
    assert_eq!(offset_of!(GuestRegs, gpr), 0);
    assert_offsets! {
        rflags => X86_GUEST_RFLAGS_OFFSET == 256,
        exit_pc => X86_GUEST_EXIT_PC_OFFSET == 264,
        ctx => X86_GUEST_CTX_OFFSET == 272,
        load_fn => X86_GUEST_LOAD_FN_OFFSET == 280,
        store_fn => X86_GUEST_STORE_FN_OFFSET == 288,
        fs_base => X86_GUEST_FS_BASE_OFFSET == 296,
        gs_base => X86_GUEST_GS_BASE_OFFSET == 304,
        call_fn => X86_GUEST_CALL_FN_OFFSET == 312,
        efer => X86_GUEST_EFER_OFFSET == 2744,
        cs_l => X86_GUEST_CS_L_OFFSET == 2752,
        tr_type => X86_GUEST_TR_TYPE_OFFSET == 2760,
        control_write_fn => X86_GUEST_CONTROL_WRITE_FN_OFFSET == 2768,
        msr_fn => X86_GUEST_MSR_FN_OFFSET == 2776,
        tsc_adjust => X86_GUEST_TSC_ADJUST_OFFSET == 2784,
        star => X86_GUEST_STAR_OFFSET == 2792,
        lstar => X86_GUEST_LSTAR_OFFSET == 2800,
        cstar => X86_GUEST_CSTAR_OFFSET == 2808,
        fmask => X86_GUEST_FMASK_OFFSET == 2816,
        sysenter_cs => X86_GUEST_SYSENTER_CS_OFFSET == 2824,
        sysenter_esp => X86_GUEST_SYSENTER_ESP_OFFSET == 2832,
        sysenter_eip => X86_GUEST_SYSENTER_EIP_OFFSET == 2840,
        pmc_fn => X86_GUEST_PMC_FN_OFFSET == 2848,
        descriptor_store_fn => X86_GUEST_DESCRIPTOR_STORE_FN_OFFSET == 2856,
        descriptor_load_fn => X86_GUEST_DESCRIPTOR_LOAD_FN_OFFSET == 2864,
        system_selector_fn => X86_GUEST_SYSTEM_SELECTOR_FN_OFFSET == 2872,
        system_selector_load_fn => X86_GUEST_SYSTEM_SELECTOR_LOAD_FN_OFFSET == 2880,
        far_jump_fn => X86_GUEST_FAR_JUMP_FN_OFFSET == 2888,
        far_call_fn => X86_GUEST_FAR_CALL_FN_OFFSET == 2896,
        far_return_fn => X86_GUEST_FAR_RETURN_FN_OFFSET == 2904,
        interrupt_flags => X86_GUEST_INTERRUPT_FLAGS_OFFSET == 2912,
        cli_fn => X86_GUEST_CLI_FN_OFFSET == 2920,
        interrupt_inhibit => X86_GUEST_INTERRUPT_INHIBIT_OFFSET == 2928,
        sti_fn => X86_GUEST_STI_FN_OFFSET == 2936,
        invlpg_fn => X86_GUEST_INVLPG_FN_OFFSET == 2944,
        fast_system_transfer_fn => X86_GUEST_FAST_SYSTEM_TRANSFER_FN_OFFSET == 2952,
        invpcid_fn => X86_GUEST_INVPCID_FN_OFFSET == 2960,
        cmpccxadd_fn => X86_GUEST_CMPCCXADD_FN_OFFSET == 3088,
        io_fn => X86_GUEST_IO_FN_OFFSET == 3096,
        io_request => X86_GUEST_IO_REQUEST_OFFSET == 3104,
        enter_fn => X86_GUEST_ENTER_FN_OFFSET == 3112,
        stack_flags_fn => X86_GUEST_STACK_FLAGS_FN_OFFSET == 3120,
        stack_flags_rflags => X86_GUEST_STACK_FLAGS_RFLAGS_OFFSET == 3128,
        stack_flags_rflags_valid => X86_GUEST_STACK_FLAGS_RFLAGS_VALID_OFFSET == 3136,
        x87_control_word => X86_GUEST_X87_CONTROL_WORD_OFFSET == 3144,
        x87_status_word => X86_GUEST_X87_STATUS_WORD_OFFSET == 3152,
        x87_data_ptr => X86_GUEST_X87_DATA_PTR_OFFSET == 3160,
        x87_instr_ptr => X86_GUEST_X87_INSTR_PTR_OFFSET == 3168,
        x87_last_opcode => X86_GUEST_X87_LAST_OPCODE_OFFSET == 3176,
        x87_state_active => X86_GUEST_X87_STATE_ACTIVE_OFFSET == 3184,
        x87_payload => X86_GUEST_X87_PAYLOAD_OFFSET == 3192,
        x87_payload_active => X86_GUEST_X87_PAYLOAD_ACTIVE_OFFSET == 3256,
    }
}

#[test]
fn x86_appended_state_layout_is_exact_and_zero_initialized() {
    assert_eq!(offset_of!(GuestRegs, misc_enable), 2968);
    assert_eq!(offset_of!(GuestRegs, pat), 2976);
    assert_eq!(offset_of!(GuestRegs, umwait_control), 2984);
    assert_eq!(offset_of!(GuestRegs, xmm_state_active), 2992);
    assert_eq!(offset_of!(GuestRegs, mxcsr_state_active), 3000);
    assert_eq!(offset_of!(GuestRegs, retirement_active), 3360);
    assert_offsets! {
        x86_vsib_frontier_lane_plus_one => X86_GUEST_VSIB_FRONTIER_LANE_PLUS_ONE_OFFSET == 3264,
        x86_vsib_instruction_ordinal => X86_GUEST_VSIB_INSTRUCTION_ORDINAL_OFFSET == 3272,
        atomic_rmw_fn => X86_GUEST_ATOMIC_RMW_FN_OFFSET == 3280,
        x87_payload_high => X86_GUEST_X87_PAYLOAD_HIGH_OFFSET == 3288,
        retired_count => X86_GUEST_RETIRED_COUNT_OFFSET == 3352,
        control_read_fn => X86_GUEST_CONTROL_READ_FN_OFFSET == 3368,
        x87_op_fn => X86_GUEST_X87_OP_FN_OFFSET == 3376,
        cmpxchg8b16b_fn => X86_GUEST_CMPXCHG8B16B_FN_OFFSET == 3384,
        xsave_fn => X86_GUEST_XSAVE_FN_OFFSET == 3392,
        cache_control_fn => X86_GUEST_CACHE_CONTROL_FN_OFFSET == 3400,
        insn_fallback_fn => X86_GUEST_INSN_FALLBACK_FN_OFFSET == 3408,
        string_op_fn => X86_GUEST_STRING_OP_FN_OFFSET == 3416,
        loop_limit => X86_GUEST_LOOP_LIMIT_OFFSET == 3424,
        cs_base => X86_GUEST_CS_BASE_OFFSET == 3432,
        ds_base => X86_GUEST_DS_BASE_OFFSET == 3440,
        es_base => X86_GUEST_ES_BASE_OFFSET == 3448,
        ss_base => X86_GUEST_SS_BASE_OFFSET == 3456,
        jit_read_tlb => X86_GUEST_READ_TLB_OFFSET == 3464,
        jit_write_tlb => X86_GUEST_WRITE_TLB_OFFSET == 3472,
        cas_fn => X86_GUEST_CAS_FN_OFFSET == 3480,
        exit_request_ptr => X86_GUEST_EXIT_REQUEST_PTR_OFFSET == 3488,
    }
    assert_eq!(offset_of!(GuestRegs, chain_table), 3496);
    assert_eq!(offset_of!(GuestRegs, chain_limit), 3504);
    assert_eq!(offset_of!(GuestRegs, chain_stop), 3512);
    assert_eq!(X86_GUEST_SOURCE_CHECKS_OFFSET, 3520);
    assert_eq!(X86_GUEST_INTERRUPT_SHADOW_OFFSET, 3528);
    assert_eq!(X86_GUEST_FIXED_RFLAGS_OFFSET, 3536);
    assert_eq!(X86_GUEST_TLBS_BY_AC_OFFSET, 3544);
    assert_eq!(X86_GUEST_NEAR_TARGET_LIMIT_OFFSET, 3576);
    assert_eq!(X86_GUEST_INTERRUPT_ENABLE_CPL_OFFSET, 3584);
    assert_eq!(offset_of!(GuestRegs, level_change_fn), 3592);
    assert_eq!(X86_GUEST_LOOP_END_OFFSET, 3600);
    assert_eq!(X86_GUEST_READS_IN_ORDER_OFFSET, 3608);
    // Behind the padding to the alignment of the slots.
    assert_eq!(X86_GUEST_VECTOR_SPILL_OFFSET, 3648);
    assert_eq!(size_of::<GuestRegs>(), 3648 + 16 * X86_VECTOR_SPILL_SLOTS);

    let regs = GuestRegs::default();
    assert_eq!(regs.xmm_state_active, 0);
    assert_eq!(regs.mxcsr_state_active, 0);
    assert_eq!(regs.vector_scratch, [0; 8]);
    assert_eq!(regs.x86_vsib_frontier_lane_plus_one, 0);
    assert_eq!(regs.x86_vsib_instruction_ordinal, 0);
    assert_eq!(regs.atomic_rmw_fn, 0);
    assert_eq!(regs.x87_payload_high, [0; 8]);
    assert_eq!(regs.retired_count, 0);
    assert_eq!(regs.retirement_active, 0);
    assert_eq!(regs.control_read_fn, 0);
    assert_eq!(regs.x87_op_fn, 0);
    assert_eq!(regs.cmpxchg8b16b_fn, 0);
    assert_eq!(regs.xsave_fn, 0);
    assert_eq!(regs.cache_control_fn, 0);
    assert_eq!(regs.insn_fallback_fn, 0);
    assert_eq!(regs.string_op_fn, 0);
    assert_eq!((regs.loop_limit, regs.loop_end), (0, 0));
    assert_eq!(regs.reads_in_order, 1);
    assert_eq!(regs.cs_base, 0);
    assert_eq!(regs.ds_base, 0);
    assert_eq!(regs.es_base, 0);
    assert_eq!(regs.ss_base, 0);
    assert_eq!(regs.cas_fn, 0);
    assert_eq!(regs.exit_request_ptr, 0);
    assert_eq!(regs.chain_table, 0);
    assert_eq!(regs.chain_limit, 0);
    assert_eq!(regs.chain_stop, 0);
    // SAFETY: the pointer of a new frame names a static.
    assert_eq!(unsafe { *(regs.source_checks as *const u16) }, 0);
    assert!(!regs.has_read_tlb());
    assert!(!regs.has_write_tlb());
}

#[test]
fn loops_look_for_a_request_after_a_slice() {
    let limits = |instructions, is_requested| {
        let mut regs = GuestRegs {
            // Close to the end of the count, which can wrap.
            retired_count: u64::MAX - 9,
            ..GuestRegs::default()
        };
        regs.permit_loops(instructions, is_requested);
        [regs.loop_limit, regs.loop_end].map(|limit| limit.wrapping_sub(regs.retired_count))
    };
    assert_eq!(limits(1, false), [1, 1]);
    assert_eq!(limits(X86_LOOP_SLICE, false), [X86_LOOP_SLICE; 2]);
    assert_eq!(limits(1 << 20, false), [X86_LOOP_SLICE, 1 << 20]);
    assert_eq!(limits(1 << 20, true), [0, 1 << 20]);
}

#[test]
fn a_disabled_inline_table_has_no_entry_for_an_address() {
    let table = x86_disabled_tlb() as *const [u64; 2];
    assert!(table.is_aligned());
    for slot in 0..1024 {
        // SAFETY: the table is a static with 1024 entries.
        let [tag, _] = unsafe { table.add(slot).read() };
        // Native code compares with bits 63:12 of an address, and with bits 5:0
        // of the address of an aligned access of up to 64 bytes.
        assert_ne!(tag & 0xFC0, 0, "slot {slot}");
    }

    let entry = 0x7F00_0000_1000_u64;
    let regs = GuestRegs {
        jit_read_tlb: entry,
        ..GuestRegs::default()
    };
    assert!(regs.has_read_tlb());
    assert!(!regs.has_write_tlb());
}

/// Native code multiplies the slot by the size and adds the offsets.
#[test]
fn chain_entries_have_the_layout_that_links_expect() {
    assert_eq!(size_of::<X86ChainEntry>(), 64);
    assert_eq!(align_of::<X86ChainEntry>(), 64);
    assert_eq!(offset_of!(X86ChainEntry, guest_pc), 0);
    assert_eq!(offset_of!(X86ChainEntry, host_address), 8);
    assert_eq!(offset_of!(X86ChainEntry, region_address), 16);
    assert_eq!(offset_of!(X86ChainEntry, linked_address), 24);
    assert_eq!(offset_of!(X86ChainEntry, mxcsr_address), 32);
}

#[test]
fn every_guest_pc_has_two_chain_slots() {
    for guest_pc in [
        0,
        1,
        0x40_1000,
        0xFFFF_FFFF,
        0xFFFF_FFFF_8123_4567,
        u64::MAX,
    ] {
        assert!(x86_chain_slot(guest_pc) + 1 < X86_CHAIN_ENTRIES);
    }
    // Functions and pages with regular distances use different slots.
    for distance in [1, 16, 0x1000, 0x10000] {
        let slots: std::collections::HashSet<_> = (0..64)
            .map(|index| x86_chain_slot(0x40_0000 + index * distance))
            .collect();
        assert!(slots.len() >= 60, "{} slots at {distance:#x}", slots.len());
    }
}
