//! Where the RAX Intel profile and the KVM CPU have different contracts,
//! validate each profile's output before comparing the common state.
use super::*;

fn leaf(n: u32) -> Option<&'static kvm_bindings::kvm_cpuid_entry2> {
    oracle()?
        .supported_cpuid
        .as_slice()
        .iter()
        .find(|e| e.function == n && e.index == 0)
}

pub(super) fn amd() -> bool {
    leaf(0).is_some_and(|e| (e.ebx, e.edx, e.ecx) == (0x68747541, 0x69746e65, 0x444d4163))
}

/// Whether the KVM CPU implements HRESET, which the RAX profile does not.
///
/// Linux omits HRESET from `/proc/cpuinfo`, so ask the CPU. The probe leaves
/// `SCRATCH_ADDR` in EAX, which selects a reserved history component. Intel SDM
/// Vol. 2A, HRESET: that raises #GP(0) where the instruction exists, and #UD
/// where it does not.
pub(super) fn executes_hreset(oracle: &KvmOracle, case: &ExceptionMarkerCase) -> bool {
    case.label.starts_with("hreset_unsupported_")
        && kvm_reaches_exception_marker(oracle, case.op, GP_VECTOR)
}

pub(super) fn supported(host: &HostFeatures, case: &Case) -> bool {
    if !host.supports(case.feat) {
        return false;
    }
    if case.label == "rdtsc_serialize_normalized" {
        return host.supports(Feat::Serialize);
    }
    // SYSENTER in long mode and the Intel m16:64 far-pointer forms
    // require a matching oracle. Other cases in these groups remain portable.
    if case.label.starts_with("sysenter_fast_")
        || case.label.contains("_core_far_control_edge_")
        || case.label == "lfs_core_far_pointer_load_edge_m16_64_selector"
    {
        return !amd();
    }
    true
}

pub(super) fn check(label: &str, interp: &OutCase, kvm: &mut OutCase) {
    match label {
        "cpuid_cpuid_edge_leaf7_core_feature_bits" => {
            let e = leaf(7).unwrap();
            let present =
                (e.ebx & 0x100420 == 0x100420) && e.ecx & 0x100 != 0 && e.edx & 0x4000 != 0;
            assert_eq!(interp.rcx, 1);
            assert_eq!(kvm.rcx, u64::from(present));
            kvm.rcx = 1;
        }
        "cpuid_cpuid_matrix_leaf2_descriptor_count_nonzero" => {
            assert_eq!(interp.rcx, 1);
            assert_eq!(
                kvm.rcx,
                u64::from(leaf(2).is_some_and(|e| e.eax & 0xff != 0))
            );
            kvm.rcx = 1;
        }
        "fxsave64_stores_mxcsr_and_mask" | "fxsave_fxsave_edge_legacy32_mxcsr_and_mask" => {
            // AMD APM vol. 1: MXCSR_MASK[17] advertises misaligned SSE mode.
            assert_eq!(interp.r8, 0xffff);
            assert_eq!(kvm.scratch[40..44], (kvm.r8 as u32).to_le_bytes());
            if amd() {
                kvm.r8 &= !(1 << 17);
                kvm.scratch[42] &= !2;
            }
        }
        "dpps_sse41_simd_dot_edge_nan_payload_reg"
        | "vdpps_avx_simd_dot_edge_xmm_nan_payload_reg"
        | "profile_matrix_dpps_sse41_f32_edge" => {
            // Intel SDM DPPS: horizontal NaN propagation and positioning
            // are implementation-dependent. Require a quiet input payload
            // in each selected lane and still compare the upper vector.
            for word in &mut kvm.zmm[1][..2] {
                for lane in [*word as u32, (*word >> 32) as u32] {
                    assert!(matches!(lane, 0x7fc00000 | 0x7fc00001));
                }
            }
            assert_eq!(interp.zmm[1][..2], [0x7fc000007fc00000, 0x7fc000017fc00001]);
            kvm.zmm[1][..2].copy_from_slice(&interp.zmm[1][..2]);
        }
        _ => {}
    }
}

/// The AVX-512 cases in compatibility mode whose instructions the KVM CPU has.
///
/// An Ice Lake server, for example, has no AVX512_BF16 and raises #UD for
/// VDPBF16PS.
pub(super) fn compat_supported(cases: Vec<CompatStateCase>) -> Vec<CompatStateCase> {
    let host = HostFeatures::detect();
    cases
        .into_iter()
        .filter(|case| {
            let missing = compat_features(case.label)
                .iter()
                .find(|&&feat| !host.supports(feat));
            if let Some(feat) = missing {
                eprintln!("[skip] {}: host lacks {}", case.label, feat.name());
            }
            missing.is_none()
        })
        .collect()
}

/// The extensions that an AVX-512 case in compatibility mode needs.
fn compat_features(label: &str) -> &'static [Feat] {
    match label {
        "avx512_compat_bf16_addr32" => &[Feat::F, Feat::Bf16, Feat::Vl],
        "avx512_compat_vnni_ifma_addr32" => &[Feat::F, Feat::Vnni, Feat::Ifma],
        // VPBROADCASTMW2D belongs to AVX512CD.
        "avx512_compat_selector_broadcast_addr32" => &[Feat::F, Feat::Cd],
        _ => &[Feat::F],
    }
}

pub(super) fn compat(case: &CompatStateCase, interp: &CompatStateOut, kvm: &mut CompatStateOut) {
    if !amd() {
        return;
    }
    match case.label {
        // PUSH Sreg with a 32-bit operand can store either a zero-extended
        // selector or only the low 16 bits of the four-byte stack slot.
        "push_es_compat_operand32_selector"
        | "push_cs_compat_operand32_selector"
        | "push_ds_compat_operand32_selector"
        | "push_ss_compat_operand32_selector" => {
            assert_eq!(interp.stack[62..64], case.input.stack[62..64]);
            if kvm.stack[62..64] == [0, 0] {
                kvm.stack[62..64].copy_from_slice(&case.input.stack[62..64]);
            }
        }
        "rep_movsb32_compat_addr32_zero_count_normalizes_regs" => {
            for (reg, expected, initial) in [
                (&mut kvm.rcx, interp.rcx, case.input.rcx),
                (&mut kvm.rsi, interp.rsi, case.input.rsi),
                (&mut kvm.rdi, interp.rdi, case.input.rdi),
            ] {
                assert_eq!(expected, initial as u32 as u64);
                if *reg == initial {
                    *reg = initial as u32 as u64;
                }
            }
        }
        _ => {}
    }
}

// These reserved encodings can fall through on AMD. Keep the Intel #UD
// assertion on the emulator and require one of the two known hardware markers.
pub(super) fn reserved_fallthrough(label: &str, marker: u32) -> bool {
    marker == FALLTHROUGH_MARKER
        && amd()
        && matches!(
            label,
            "evex_vmovd_store_zero_illegal"
                | "evex_vpextrw_0f_zero_illegal"
                | "evex_vpinsrb_zero_illegal"
                | "evex_vpsrldq_zero_illegal"
                | "kandw_vvvv_k8_illegal"
                | "kmovw_store_reg_k8_illegal"
                | "kunpckbw_vvvv_k8_illegal"
                | "vcvtsi2ss_evex_zero_illegal"
                | "vcvtss2si_evex_zero_illegal"
                | "vucomisd_evex_zero_illegal"
                | "vucomiss_evex_zero_illegal"
        )
}

// Keep independent assertions for programs whose hardware oracle is unavailable
// because of the extra instruction or vendor requirements above.
pub(super) fn check_interpreter_only(label: &str, out: &OutCase) {
    match label {
        "rdtsc_serialize_normalized" => assert_eq!((out.rax, out.rdx), (0, 0)),
        "sysenter_fast_entry" => assert_eq!((out.rbx, out.rcx), (0x7373, 1)),
        "sysenter_fast_syscall_edge_clears_if_and_loads_rsp" => {
            assert_eq!((out.rbx, out.rcx), (0x7374, 1))
        }
        "sysenter_fast_syscall_edge_preserves_non_query_gprs" => {
            assert_eq!((out.rbx, out.rcx), (0x7375, 1))
        }
        "ljmpq_core_far_control_edge_target_roundtrip" => assert_eq!(out.r8, 0x2222),
        "ljmpq_core_far_control_edge_preserves_status_flags" => assert_eq!(out.rcx, 1),
        "lcallq_core_far_control_edge_roundtrip" => assert_eq!((out.r8, out.r9), (0x2222, 0x3333)),
        "lfs_core_far_pointer_load_edge_m16_64_selector" => {
            assert_eq!((out.r8, out.r9), (0x1122334455667788, 0x10))
        }
        _ => panic!("missing profile-specific expectation for {label}"),
    }
}
