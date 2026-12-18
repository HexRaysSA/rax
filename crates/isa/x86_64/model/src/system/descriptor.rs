//! Segment and system descriptor validation and selector queries.

use super::msr::is_canonical_48;
use rax_state::x86_64::Segment;

/// Architectural descriptor-validation faults shared by direct execution and
/// standalone SMIR interpretation. Selector-derived error codes clear RPL but
/// retain the selector index and TI bit, as required by x86 exception format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86SystemDescriptorFault {
    GeneralProtection { error_code: u32 },
    SegmentNotPresent { error_code: u32 },
}

#[inline]
pub fn selector_error_code(selector: u16) -> u32 {
    u32::from(selector & 0xFFFC)
}

/// Ordinary segment register admitted by `MOV Sreg,r/m` (`8E /r`). CS has no
/// encoding in this direction and is deliberately absent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86SegmentLoadTarget {
    Es,
    Ss,
    Ds,
    Fs,
    Gs,
}

/// A validated code/data descriptor and the descriptor qword after the
/// architecturally implicit accessed-bit transition.
#[derive(Debug)]
pub struct X86SegmentLoadDescriptor {
    pub segment: Segment,
    pub accessed_low: u64,
}

#[inline]
fn segment_descriptor_base(raw: u64) -> u64 {
    ((raw >> 16) & 0xFFFF) | (((raw >> 32) & 0xFF) << 16) | (((raw >> 56) & 0xFF) << 24)
}

#[inline]
fn segment_descriptor_limit(raw: u64) -> u32 {
    let raw_limit = ((raw & 0xFFFF) | (((raw >> 48) & 0x0F) << 16)) as u32;
    if raw >> 55 & 1 != 0 {
        (raw_limit << 12) | 0xFFF
    } else {
        raw_limit
    }
}

/// Decode and validate one non-null data/stack selector. Type and privilege
/// checks precede presence, matching the architectural exception priority.
pub fn decode_x86_segment_load_descriptor(
    target: X86SegmentLoadTarget,
    selector: u16,
    raw: u64,
    cpl: u8,
) -> std::result::Result<X86SegmentLoadDescriptor, X86SystemDescriptorFault> {
    let error_code = selector_error_code(selector);
    if selector & 0xFFFC == 0 {
        return Err(X86SystemDescriptorFault::GeneralProtection { error_code: 0 });
    }

    let type_ = ((raw >> 40) & 0x0F) as u8;
    let code_or_data = raw >> 44 & 1 != 0;
    let executable = type_ & 0x8 != 0;
    let readable_or_writable = type_ & 0x2 != 0;
    let conforming = executable && type_ & 0x4 != 0;
    let dpl = ((raw >> 45) & 3) as u8;
    let rpl = (selector & 3) as u8;

    let valid = if target == X86SegmentLoadTarget::Ss {
        code_or_data && !executable && readable_or_writable && rpl == cpl && dpl == cpl
    } else {
        let readable = !executable || readable_or_writable;
        let privilege_ok = conforming || (cpl <= dpl && rpl <= dpl);
        code_or_data && readable && privilege_ok
    };
    if !valid {
        return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
    }
    if raw >> 47 & 1 == 0 {
        return Err(X86SystemDescriptorFault::SegmentNotPresent { error_code });
    }

    Ok(X86SegmentLoadDescriptor {
        segment: Segment {
            base: segment_descriptor_base(raw),
            limit: segment_descriptor_limit(raw),
            selector,
            type_: type_ | 1,
            present: true,
            dpl,
            db: raw >> 54 & 1 != 0,
            s: true,
            l: raw >> 53 & 1 != 0,
            g: raw >> 55 & 1 != 0,
            avl: raw >> 52 & 1 != 0,
            unusable: false,
        },
        accessed_low: raw | (1_u64 << 40),
    })
}

/// Real and virtual-8086 modes load selector-derived 64 KiB segments without
/// consulting a descriptor table. Virtual-8086 caches carry DPL 3.
pub fn x86_real_mode_segment(selector: u16, virtual_8086: bool) -> Segment {
    Segment {
        base: u64::from(selector) << 4,
        limit: 0xFFFF,
        selector,
        type_: 0x3,
        present: true,
        dpl: if virtual_8086 { 3 } else { 0 },
        db: false,
        s: true,
        l: false,
        g: false,
        avl: false,
        unusable: false,
    }
}

/// Decode and validate one LDT system descriptor after the owning GDT bytes
/// have been read. In 64-bit mode the descriptor is 16 bytes: the upper base
/// dword is followed by a reserved dword, and the legacy L/D attribute bits
/// are reserved for this system-descriptor format.
pub fn decode_x86_ldt_descriptor(
    selector: u16,
    low: u64,
    high: Option<u64>,
    long_mode: bool,
) -> std::result::Result<Segment, X86SystemDescriptorFault> {
    let error_code = selector_error_code(selector);
    let type_ = ((low >> 40) & 0x0F) as u8;
    let system = (low >> 44) & 1 == 0;
    if !system || type_ != 0x2 {
        return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
    }

    let mut base =
        ((low >> 16) & 0xFFFF) | (((low >> 32) & 0xFF) << 16) | (((low >> 56) & 0xFF) << 24);
    if long_mode {
        let Some(high) = high else {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        };
        // Figure 9-4 of Intel SDM Vol. 3A reserves descriptor bits 127:96 and
        // lower-descriptor L/D. AMD specifies #GP(selector) for nonzero
        // extended attributes in 64-bit mode.
        if high >> 32 != 0 || (low >> 53) & 0x3 != 0 {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
        base |= (high & 0xFFFF_FFFF) << 32;
        if !is_canonical_48(base) {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
    }

    if (low >> 47) & 1 == 0 {
        return Err(X86SystemDescriptorFault::SegmentNotPresent { error_code });
    }

    let raw_limit = ((low & 0xFFFF) | (((low >> 48) & 0x0F) << 16)) as u32;
    let g = (low >> 55) & 1 != 0;
    let limit = if g {
        (raw_limit << 12) | 0xFFF
    } else {
        raw_limit
    };
    Ok(Segment {
        base,
        limit,
        selector,
        type_,
        present: true,
        dpl: ((low >> 45) & 0x3) as u8,
        db: false,
        s: false,
        l: false,
        g,
        avl: (low >> 52) & 1 != 0,
        unusable: false,
    })
}

/// Fully decoded available TSS descriptor and the low descriptor qword after
/// its architecturally required available-to-busy transition.
pub struct X86TssDescriptor {
    pub segment: Segment,
    pub busy_low: u64,
}

/// Decode and validate one TSS descriptor after all architecturally selected
/// bytes have been read. IA-32e mode admits only the available 32/64-bit TSS
/// type (9); legacy protected mode additionally admits an available 16-bit TSS
/// (type 1). A successful decode reports the busy descriptor image that LTR
/// must commit to the GDT before exposing the new task-register state.
pub fn decode_x86_tss_descriptor(
    selector: u16,
    low: u64,
    high: Option<u64>,
    long_mode: bool,
    ia32e_active: bool,
) -> std::result::Result<X86TssDescriptor, X86SystemDescriptorFault> {
    let error_code = selector_error_code(selector);
    let type_ = ((low >> 40) & 0x0F) as u8;
    let system = (low >> 44) & 1 == 0;
    let available_tss = type_ == 0x9 || !ia32e_active && type_ == 0x1;
    if !system || !available_tss {
        return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
    }

    let mut base =
        ((low >> 16) & 0xFFFF) | (((low >> 32) & 0xFF) << 16) | (((low >> 56) & 0xFF) << 24);
    if long_mode {
        let Some(high) = high else {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        };
        // Intel Figure 9-4 reserves descriptor bits 127:96 and the legacy L/D
        // attributes. AMD specifies #GP(selector) for nonzero extended
        // attributes in 64-bit mode.
        if high >> 32 != 0 || (low >> 53) & 0x3 != 0 {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
        base |= (high & 0xFFFF_FFFF) << 32;
        if !is_canonical_48(base) {
            return Err(X86SystemDescriptorFault::GeneralProtection { error_code });
        }
    }

    if (low >> 47) & 1 == 0 {
        return Err(X86SystemDescriptorFault::SegmentNotPresent { error_code });
    }

    let raw_limit = ((low & 0xFFFF) | (((low >> 48) & 0x0F) << 16)) as u32;
    let g = (low >> 55) & 1 != 0;
    let limit = if g {
        (raw_limit << 12) | 0xFFF
    } else {
        raw_limit
    };
    let busy_type = type_ | 0x2;
    Ok(X86TssDescriptor {
        segment: Segment {
            base,
            limit,
            selector,
            type_: busy_type,
            present: true,
            dpl: ((low >> 45) & 0x3) as u8,
            db: false,
            s: false,
            l: false,
            g,
            avl: (low >> 52) & 1 != 0,
            unusable: false,
        },
        busy_low: low | (1_u64 << 41),
    })
}

#[derive(Clone, Copy)]
struct Descriptor {
    raw: u64,
}

/// Access class selected by VERR/VERW. This is deliberately distinct from a
/// segment-register load: Intel and AMD define verification in terms of type
/// and privilege only, so a clear descriptor Present bit does not make an
/// otherwise admissible selector fail verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86SelectorVerifyAccess {
    Read,
    Write,
}

/// Descriptor value selected by LAR/LSL after the non-faulting selector,
/// descriptor-type, and privilege checks have succeeded. Descriptor presence
/// is deliberately not a validity predicate for either instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86SelectorQueryAccess {
    AccessRights,
    Limit,
}

/// Evaluate the descriptor/type/privilege portion of VERR/VERW after selector
/// nullness, table selection, bounds, and the descriptor read have succeeded.
/// Neither instruction raises a selector-derived protection exception.
pub fn x86_selector_verifies(
    selector: u16,
    raw: u64,
    cpl: u8,
    access: X86SelectorVerifyAccess,
) -> bool {
    let descriptor = Descriptor { raw };
    if !descriptor.is_code_or_data() || !descriptor.visible_from(selector, cpl) {
        return false;
    }

    match access {
        X86SelectorVerifyAccess::Read => !descriptor.executable() || descriptor.type_() & 0x2 != 0,
        X86SelectorVerifyAccess::Write => !descriptor.executable() && descriptor.type_() & 0x2 != 0,
    }
}

impl Descriptor {
    fn type_(self) -> u8 {
        ((self.raw >> 40) & 0x0F) as u8
    }

    fn is_code_or_data(self) -> bool {
        (self.raw >> 44) & 1 != 0
    }

    fn executable(self) -> bool {
        self.type_() & 0x8 != 0
    }

    fn conforming_code(self) -> bool {
        self.executable() && self.type_() & 0x4 != 0
    }

    fn dpl(self) -> u8 {
        ((self.raw >> 45) & 0x3) as u8
    }

    fn visible_from(self, selector: u16, cpl: u8) -> bool {
        if self.is_code_or_data() && self.conforming_code() {
            return true;
        }

        let rpl = (selector & 0x3) as u8;
        cpl <= self.dpl() && rpl <= self.dpl()
    }

    fn access_rights(self) -> u64 {
        ((self.raw >> 40) & 0xFFFF) << 8
    }

    fn limit(self) -> u64 {
        let mut limit = (self.raw & 0xFFFF) | (((self.raw >> 48) & 0x0F) << 16);
        if (self.raw >> 55) & 1 != 0 {
            limit = (limit << 12) | 0xFFF;
        }
        limit
    }
}

fn selector_query_type_valid(
    descriptor: Descriptor,
    ia32e_active: bool,
    access: X86SelectorQueryAccess,
) -> bool {
    if descriptor.is_code_or_data() {
        return true;
    }

    match (ia32e_active, access) {
        (false, X86SelectorQueryAccess::AccessRights) => {
            matches!(
                descriptor.type_(),
                0x1 | 0x2 | 0x3 | 0x4 | 0x5 | 0x9 | 0xB | 0xC
            )
        }
        (false, X86SelectorQueryAccess::Limit) => {
            matches!(descriptor.type_(), 0x1 | 0x2 | 0x3 | 0x9 | 0xB)
        }
        (true, X86SelectorQueryAccess::AccessRights) => {
            matches!(descriptor.type_(), 0x2 | 0x9 | 0xB | 0xC)
        }
        (true, X86SelectorQueryAccess::Limit) => {
            matches!(descriptor.type_(), 0x2 | 0x9 | 0xB)
        }
    }
}

/// Whether an otherwise type-valid LAR/LSL system descriptor occupies the
/// 16-byte IA-32e format. Code/data descriptors always remain 8 bytes.
pub fn x86_selector_query_needs_high(
    raw: u64,
    ia32e_active: bool,
    access: X86SelectorQueryAccess,
) -> bool {
    let descriptor = Descriptor { raw };
    ia32e_active
        && !descriptor.is_code_or_data()
        && selector_query_type_valid(descriptor, ia32e_active, access)
}

/// Evaluate the type, IA-32e extended-descriptor, and privilege portion of
/// LAR/LSL after selector nullness, table selection, bounds, and descriptor
/// memory accesses have completed. Intel defines LAR result bits 19:16 as
/// undefined; this implementation retains the existing deterministic choice
/// of copying the corresponding descriptor bits.
pub fn x86_selector_query(
    selector: u16,
    raw: u64,
    high: Option<u64>,
    cpl: u8,
    ia32e_active: bool,
    access: X86SelectorQueryAccess,
) -> Option<u64> {
    let descriptor = Descriptor { raw };
    if !selector_query_type_valid(descriptor, ia32e_active, access)
        || !descriptor.visible_from(selector, cpl)
    {
        return None;
    }
    if x86_selector_query_needs_high(raw, ia32e_active, access)
        && high.is_none_or(|upper| (upper >> 40) & 0x1F != 0)
    {
        return None;
    }

    Some(match access {
        X86SelectorQueryAccess::AccessRights => descriptor.access_rights(),
        X86SelectorQueryAccess::Limit => descriptor.limit(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn descriptor(type_: u8, dpl: u8, present: bool, system: bool) -> u64 {
        0xBCDE_u64
            | (0x5000_u64 << 16)
            | (0x34_u64 << 32)
            | (u64::from(type_ & 0xF) << 40)
            | (u64::from(!system) << 44)
            | (u64::from(dpl & 3) << 45)
            | (u64::from(present) << 47)
            | (0xA_u64 << 48)
            | (1 << 52)
            | (1 << 54)
            | (1 << 55)
            | (0x12_u64 << 56)
    }

    #[test]
    fn ordinary_segment_descriptor_decode_preserves_cache_and_sets_accessed() {
        let raw = descriptor(0x2, 0, true, false);
        for target in [
            X86SegmentLoadTarget::Es,
            X86SegmentLoadTarget::Ss,
            X86SegmentLoadTarget::Ds,
            X86SegmentLoadTarget::Fs,
            X86SegmentLoadTarget::Gs,
        ] {
            let decoded = decode_x86_segment_load_descriptor(target, 0x10, raw, 0).unwrap();
            assert_eq!(decoded.segment.selector, 0x10);
            assert_eq!(decoded.segment.base, 0x1234_5000);
            assert_eq!(decoded.segment.limit, 0xA_BCDE_FFF);
            assert_eq!(decoded.segment.type_, 0x3);
            assert_eq!(decoded.segment.dpl, 0);
            assert!(decoded.segment.present);
            assert!(decoded.segment.db);
            assert!(decoded.segment.s);
            assert!(decoded.segment.g);
            assert!(decoded.segment.avl);
            assert!(!decoded.segment.unusable);
            assert_eq!(decoded.accessed_low, raw | (1 << 40));
        }
    }

    #[test]
    fn selector_verification_uses_type_and_privilege_but_ignores_presence() {
        for present in [false, true] {
            let read_only = descriptor(0x0, 3, present, false);
            let writable = descriptor(0x2, 3, present, false);
            let execute_only = descriptor(0x8, 3, present, false);
            let readable_code = descriptor(0xA, 3, present, false);
            let conforming_readable = descriptor(0xE, 0, present, false);
            let system = descriptor(0x2, 3, present, true);

            assert!(x86_selector_verifies(
                0x13,
                read_only,
                3,
                X86SelectorVerifyAccess::Read
            ));
            assert!(!x86_selector_verifies(
                0x13,
                read_only,
                3,
                X86SelectorVerifyAccess::Write
            ));
            assert!(x86_selector_verifies(
                0x13,
                writable,
                3,
                X86SelectorVerifyAccess::Write
            ));
            assert!(!x86_selector_verifies(
                0x13,
                execute_only,
                3,
                X86SelectorVerifyAccess::Read
            ));
            assert!(x86_selector_verifies(
                0x13,
                readable_code,
                3,
                X86SelectorVerifyAccess::Read
            ));
            assert!(!x86_selector_verifies(
                0x13,
                readable_code,
                3,
                X86SelectorVerifyAccess::Write
            ));
            assert!(x86_selector_verifies(
                0x13,
                conforming_readable,
                3,
                X86SelectorVerifyAccess::Read
            ));
            assert!(!x86_selector_verifies(
                0x13,
                system,
                3,
                X86SelectorVerifyAccess::Read
            ));
        }

        let dpl_two = descriptor(0x2, 2, true, false);
        assert!(x86_selector_verifies(
            0x12,
            dpl_two,
            2,
            X86SelectorVerifyAccess::Write
        ));
        assert!(!x86_selector_verifies(
            0x13,
            dpl_two,
            2,
            X86SelectorVerifyAccess::Write
        ));
        assert!(!x86_selector_verifies(
            0x12,
            dpl_two,
            3,
            X86SelectorVerifyAccess::Write
        ));
    }

    #[test]
    fn selector_query_type_matrices_privilege_and_presence_are_exact() {
        for present in [false, true] {
            let data = descriptor(0x2, 3, present, false);
            for access in [
                X86SelectorQueryAccess::AccessRights,
                X86SelectorQueryAccess::Limit,
            ] {
                assert!(x86_selector_query(0x13, data, None, 3, false, access).is_some());
                assert!(x86_selector_query(0x13, data, None, 3, true, access).is_some());
            }
        }

        for (access, legacy_valid, ia32e_valid) in [
            (
                X86SelectorQueryAccess::AccessRights,
                &[0x1, 0x2, 0x3, 0x4, 0x5, 0x9, 0xB, 0xC][..],
                &[0x2, 0x9, 0xB, 0xC][..],
            ),
            (
                X86SelectorQueryAccess::Limit,
                &[0x1, 0x2, 0x3, 0x9, 0xB][..],
                &[0x2, 0x9, 0xB][..],
            ),
        ] {
            for type_ in 0..=0xF {
                let raw = descriptor(type_, 3, false, true);
                assert_eq!(
                    x86_selector_query(0x13, raw, None, 3, false, access).is_some(),
                    legacy_valid.contains(&type_),
                    "legacy {access:?} type {type_:#x}"
                );
                let high = ia32e_valid.contains(&type_).then_some(0);
                assert_eq!(
                    x86_selector_query(0x13, raw, high, 3, true, access).is_some(),
                    ia32e_valid.contains(&type_),
                    "IA-32e {access:?} type {type_:#x}"
                );
            }
        }

        let dpl_two = descriptor(0x2, 2, false, false);
        assert!(
            x86_selector_query(0x12, dpl_two, None, 2, true, X86SelectorQueryAccess::Limit)
                .is_some()
        );
        assert!(
            x86_selector_query(0x13, dpl_two, None, 2, true, X86SelectorQueryAccess::Limit)
                .is_none()
        );
        let conforming = descriptor(0xC, 0, false, false);
        assert!(
            x86_selector_query(
                0x13,
                conforming,
                None,
                3,
                true,
                X86SelectorQueryAccess::AccessRights
            )
            .is_some()
        );
    }

    #[test]
    fn selector_query_extended_descriptor_and_values_are_exact() {
        let system = descriptor(0x2, 0, false, true);
        for access in [
            X86SelectorQueryAccess::AccessRights,
            X86SelectorQueryAccess::Limit,
        ] {
            assert!(x86_selector_query_needs_high(system, true, access));
            assert!(x86_selector_query(0x10, system, None, 0, true, access).is_none());
            assert!(x86_selector_query(0x10, system, Some(1 << 40), 0, true, access).is_none());
            assert!(x86_selector_query(0x10, system, Some(0), 0, true, access).is_some());
            assert!(!x86_selector_query_needs_high(system, false, access));
        }

        let data = descriptor(0x2, 0, false, false);
        assert!(!x86_selector_query_needs_high(
            data,
            true,
            X86SelectorQueryAccess::AccessRights
        ));
        assert_eq!(
            x86_selector_query(
                0x10,
                data,
                None,
                0,
                true,
                X86SelectorQueryAccess::AccessRights
            ),
            Some(((data >> 40) & 0xFFFF) << 8)
        );
        assert_eq!(
            x86_selector_query(0x10, data, None, 0, true, X86SelectorQueryAccess::Limit),
            Some(0xA_BCDE_FFF)
        );
    }

    #[test]
    fn ordinary_data_descriptor_type_privilege_and_presence_faults_are_exact() {
        for (name, raw, selector, cpl, expected) in [
            (
                "system",
                descriptor(0x2, 0, true, true),
                0x10,
                0,
                X86SystemDescriptorFault::GeneralProtection { error_code: 0x10 },
            ),
            (
                "unreadable code",
                descriptor(0x8, 0, true, false),
                0x10,
                0,
                X86SystemDescriptorFault::GeneralProtection { error_code: 0x10 },
            ),
            (
                "RPL",
                descriptor(0x2, 0, true, false),
                0x13,
                0,
                X86SystemDescriptorFault::GeneralProtection { error_code: 0x10 },
            ),
            (
                "CPL",
                descriptor(0x2, 2, true, false),
                0x12,
                3,
                X86SystemDescriptorFault::GeneralProtection { error_code: 0x10 },
            ),
            (
                "not present",
                descriptor(0x2, 0, false, false),
                0x10,
                0,
                X86SystemDescriptorFault::SegmentNotPresent { error_code: 0x10 },
            ),
        ] {
            assert_eq!(
                decode_x86_segment_load_descriptor(X86SegmentLoadTarget::Ds, selector, raw, cpl,)
                    .expect_err(name),
                expected,
                "{name}"
            );
        }

        // Readable conforming code is loadable independently of DPL.
        assert!(
            decode_x86_segment_load_descriptor(
                X86SegmentLoadTarget::Ds,
                0x13,
                descriptor(0xE, 0, true, false),
                3,
            )
            .is_ok()
        );
    }

    #[test]
    fn stack_descriptor_requires_writable_data_and_exact_cpl_rpl_dpl() {
        for (raw, selector, cpl) in [
            (descriptor(0x0, 0, true, false), 0x10, 0),
            (descriptor(0x2, 1, true, false), 0x10, 0),
            (descriptor(0x2, 0, true, false), 0x11, 0),
            (descriptor(0xA, 0, true, false), 0x10, 0),
        ] {
            assert!(matches!(
                decode_x86_segment_load_descriptor(X86SegmentLoadTarget::Ss, selector, raw, cpl,),
                Err(X86SystemDescriptorFault::GeneralProtection { error_code: 0x10 })
            ));
        }
        assert!(matches!(
            decode_x86_segment_load_descriptor(
                X86SegmentLoadTarget::Ss,
                0x10,
                descriptor(0x2, 0, false, false),
                0,
            ),
            Err(X86SystemDescriptorFault::SegmentNotPresent { error_code: 0x10 })
        ));
    }

    #[test]
    fn real_and_virtual_8086_segment_images_are_selector_derived() {
        for (virtual_8086, dpl) in [(false, 0), (true, 3)] {
            let segment = x86_real_mode_segment(0xF123, virtual_8086);
            assert_eq!(segment.base, 0xF_1230);
            assert_eq!(segment.limit, 0xFFFF);
            assert_eq!(segment.selector, 0xF123);
            assert_eq!(segment.type_, 0x3);
            assert_eq!(segment.dpl, dpl);
            assert!(segment.present && segment.s);
            assert!(!segment.db);
            assert!(!segment.l);
            assert!(!segment.g);
            assert!(!segment.unusable);
        }
    }
}
