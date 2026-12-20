//! Optional instructions used in the hardware differential programs.
//! Classify only at executed instruction boundaries, never in immediates or data.

use kvm_bindings::{KVM_MAX_CPUID_ENTRIES, kvm_cpuid_entry2};
use std::sync::OnceLock;

pub(super) fn cpuid(leaf: u32, subleaf: u32) -> Option<kvm_cpuid_entry2> {
    static MODEL: OnceLock<Option<Vec<kvm_cpuid_entry2>>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let kvm = kvm_ioctls::Kvm::new().ok()?;
            let entries = kvm
                .get_supported_cpuid(KVM_MAX_CPUID_ENTRIES)
                .expect("KVM_GET_SUPPORTED_CPUID");
            Some(entries.as_slice().to_vec())
        })
        .as_ref()?
        .iter()
        .find(|e| e.function == leaf && e.index == subleaf)
        .copied()
}

pub(super) fn is_amd() -> bool {
    cpuid(0, 0).is_some_and(|e| [e.ebx, e.edx, e.ecx] == [0x68747541, 0x69746e65, 0x444d4163])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Feature {
    Avx512Fp16,
    Avx512Bf16,
    AvxVnni,
    Movdiri,
    Movdir64b,
    Serialize,
    Waitpkg,
    Pku,
    Pmu,
    FarPointer64,
    LongModeSysenter,
}

impl Feature {
    fn available(self) -> bool {
        use Feature::*;
        match self {
            Avx512Fp16 => cpuid(7, 0).is_some_and(|e| e.edx & (1 << 23) != 0),
            Avx512Bf16 => cpuid(7, 1).is_some_and(|e| e.eax & (1 << 5) != 0),
            AvxVnni => cpuid(7, 1).is_some_and(|e| e.eax & (1 << 4) != 0),
            Movdiri => cpuid(7, 0).is_some_and(|e| e.ecx & (1 << 27) != 0),
            Movdir64b => cpuid(7, 0).is_some_and(|e| e.ecx & (1 << 28) != 0),
            Serialize => cpuid(7, 0).is_some_and(|e| e.edx & (1 << 14) != 0),
            Waitpkg => cpuid(7, 0).is_some_and(|e| e.ecx & (1 << 5) != 0),
            Pku => cpuid(7, 0).is_some_and(|e| e.ecx & (1 << 3) != 0),
            // AMD APM vol. 3, CALL/JMP (Far) and Table B-4. Even with
            // REX.W the offset in the AMD memory operand is only 32 bits.
            FarPointer64 | LongModeSysenter => !is_amd(),
            Pmu => cpuid(0xa, 0).is_some_and(|e| e.eax & 0xff != 0 && e.eax & 0xff00 != 0),
        }
    }
}

fn required(mut bytes: &[u8]) -> Option<Feature> {
    use Feature::*;
    let mut rex_w = false;
    let mut mandatory = 0;
    while let [
        prefix @ (0x40..=0x4f | 0x66 | 0x67 | 0xf2 | 0xf3),
        rest @ ..,
    ] = bytes
    {
        if matches!(prefix, 0x66 | 0xf2 | 0xf3) {
            mandatory = *prefix;
        }
        rex_w = matches!(prefix, 0x48..=0x4f);
        bytes = rest;
    }
    match bytes {
        [0xff, m, ..] if rex_w && *m < 0xc0 && matches!(m & 0x38, 0x18 | 0x28) => {
            Some(FarPointer64)
        }
        [0x0f, 0x34 | 0x35, ..] => Some(LongModeSysenter),
        [0x62, p0, p1, _, op, ..] => match (p0 & 7, p1 & 0x83, *op) {
            (5 | 6, _, _) => Some(Avx512Fp16),
            (3, 0, 0x08 | 0x0a | 0x26 | 0x27 | 0x56 | 0x57 | 0x66 | 0x67 | 0xc2) | (3, 2, 0xc2) => {
                Some(Avx512Fp16)
            }
            (2, 2, 0x52 | 0x72) | (2, 3, 0x72) => Some(Avx512Bf16),
            _ => None,
        },
        [0xc4, p0, p1, 0x50..=0x53, ..] if p0 & 31 == 2 && p1 & 3 == 1 => Some(AvxVnni),
        [0x0f, 0x38, 0xf9, ..] if mandatory == 0 => Some(Movdiri),
        [0x0f, 0x38, 0xf8, ..] if mandatory == 0x66 => Some(Movdir64b),
        [0x0f, 0x01, 0xe8, ..] => Some(Serialize),
        [0x0f, 0xae, 0xf0..=0xf7, ..] if mandatory != 0 => Some(Waitpkg),
        [0x0f, 0x01, 0xee | 0xef, ..] => Some(Pku),
        [0x0f, 0x33, ..] => Some(Pmu),
        _ => None,
    }
}

pub(super) fn missing(bytes: &[u8]) -> Option<String> {
    required(bytes)
        .filter(|f| !f.available())
        .map(|f| format!("{f:?}"))
}

#[test]
fn distinguishes_optional_encodings() {
    use Feature::*;
    assert_eq!(required(&[0x67, 0x48, 0xff, 0x2f]), Some(FarPointer64));
    assert_eq!(required(&[0x49, 0xff, 0x1f]), Some(FarPointer64));
    assert_eq!(required(&[0xff, 0x1f]), None);
    assert_eq!(required(&[0x48, 0xff, 0x17]), None);
    assert_eq!(required(&[0x48, 0xff, 0xef]), None);
    assert_eq!(required(&[0x48, 0x0f, 0x35]), Some(LongModeSysenter));
    assert_eq!(required(&[0x0f, 0x34]), Some(LongModeSysenter));
    assert_eq!(required(&[0x48, 0x0f, 0x07]), None);
    assert_eq!(
        required(&[0x67, 0x62, 0x95, 0xfe, 8, 0x78]),
        Some(Avx512Fp16)
    );
    assert_eq!(required(&[0x62, 0xf3, 0x7c, 8, 0x66]), Some(Avx512Fp16));
    assert_eq!(required(&[0x62, 0xf3, 0x7d, 8, 0x66]), None);
    assert_eq!(required(&[0x62, 0x92, 0x7e, 0x48, 0x72]), Some(Avx512Bf16));
    assert_eq!(required(&[0x62, 0x92, 0x7d, 0x48, 0x52]), None);
    assert_eq!(required(&[0xc4, 0xe2, 0x79, 0x52]), Some(AvxVnni));
    assert_eq!(
        required(&[0x67, 0x66, 0x41, 0x0f, 0x38, 0xf8]),
        Some(Movdir64b)
    );
    assert_eq!(required(&[0x48, 0xb8, 0x0f, 0x01, 0xe8]), None);
    assert_eq!(required(&[0x0f, 0xae, 0xf0]), None);
    assert_eq!(required(&[0xf3, 0x41, 0x0f, 0xae, 0xf7]), Some(Waitpkg));
}
