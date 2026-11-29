use super::{Outcome, attrs, call, handle, setup, status};
use crate::user::windows::arch::WinArch;
use crate::user::windows::memory::Mem;
use crate::user::windows::nt::status::*;
use crate::user::windows::security::Subject;
use crate::user::windows::security::token::pointer_records::Class;
use crate::user::windows::wnf::Catalog;

const OWNER: [u8; 16] = [1, 2, 0, 0, 0, 0, 0, 5, 32, 0, 0, 0, 32, 2, 0, 0];
const GROUP: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 18, 0, 0, 0];
const CREATOR_ACE: [u8; 20] = [
    0, 0, 20, 0, 0, 0, 0, 0x10, 1, 1, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0,
];
const USERS_ACE: [u8; 20] = [0, 0, 20, 0, 2, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 5, 11, 0, 0, 0];

pub(super) fn subject() -> Subject {
    let mut subject = Subject {
        statistics: None,
        user_attributes: 0,
        token_pointer_records: Default::default(),
        empty_claims: Default::default(),
        user: OWNER.to_vec(),
        groups: vec![],
        restricted: vec![],
        app_container: false,
        privileges: vec![],
        attributes: None,
    };
    subject
        .token_pointer_records
        .insert(Class::Owner, Box::new(OWNER));
    subject
        .token_pointer_records
        .insert(Class::PrimaryGroup, Box::new(GROUP));
    subject
}

fn input(creator: bool) -> Vec<u8> {
    let mut input = vec![
        1,
        0,
        4,
        0x80,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        20,
        0,
        0,
        0,
        2,
        0,
        48,
        0,
        if creator { 2 } else { 1 },
        0,
        0,
        0,
    ];
    if creator {
        input.extend_from_slice(&CREATOR_ACE);
    }
    input.extend_from_slice(&USERS_ACE);
    input.resize(68, 0xcc);
    input
}

#[test]
fn unnamed_event_retains_security_across_aliases_and_projects_measured_fields() {
    for arch in WinArch::ALL {
        for creator in [true, false] {
            let (mut process, mut thread, output) = setup(arch);
            let p = process.state_mut();
            p.objects
                .select_wnf_catalog(Catalog::selected(vec![], subject()).unwrap());
            let attributes = output + 64;
            let descriptor = output + 128;
            let returned = output + 256;
            let size = if arch.is64() { 48 } else { 24 };
            let width = arch.ptr_size();
            attrs(p, attributes, size, 0, 0);
            p.space
                .wptr(attributes + 4 * width, width, descriptor)
                .unwrap();
            let mut input = input(creator);
            p.space.wr(descriptor, &input).unwrap();
            let before = p.objects.handle_count();
            assert_eq!(
                status(
                    p,
                    &mut thread,
                    "NtCreateEvent",
                    &[output, 0x0200_0000, attributes, 0, 0]
                ),
                STATUS_SUCCESS
            );
            let original = handle(p, output);
            assert_eq!(p.objects.access(original), Some(0x001f_0003));
            let id = p.objects.id(original).unwrap();
            let reader = u64::from(p.objects.open_access(id, false, 0x0002_0000).unwrap());
            let modifier = u64::from(p.objects.open_access(id, false, 2).unwrap());
            p.objects.close(original).unwrap();
            p.space.wr(descriptor, &[0xA5; 68]).unwrap();

            assert_eq!(
                status(
                    p,
                    &mut thread,
                    "NtQuerySecurityObject",
                    &[modifier, 7, 0, 0, returned]
                ),
                STATUS_ACCESS_DENIED
            );
            assert_eq!(p.space.u32(returned).unwrap(), 0xA5A5_A5A5);
            assert_eq!(
                status(
                    p,
                    &mut thread,
                    "NtQuerySecurityObject",
                    &[reader, 8, 0, 0, returned]
                ),
                STATUS_ACCESS_DENIED
            );
            if creator {
                input[32..36].copy_from_slice(&0x001f_0003u32.to_le_bytes());
            } else {
                input.truncate(48);
                input[22] = 28;
            }
            for (mask, owner, group, dacl) in [
                (0, 0, 0, 0),
                (1, 20, 0, 0),
                (2, 0, 20, 0),
                (3, 20, 36, 0),
                (4, 0, 0, 20),
                (5, 20, 0, 36),
                (6, 0, 20, 32),
                (7, 20, 36, 48),
                (16, 0, 0, 0),
                (23, 20, 36, 48),
            ] {
                let mut expected = vec![0; 20];
                expected[0] = 1;
                expected[2] = if dacl == 0 { 0 } else { 4 };
                expected[3] = 0x80;
                expected[4] = owner;
                expected[8] = group;
                expected[16] = dacl;
                if owner != 0 {
                    expected.extend_from_slice(&OWNER);
                }
                if group != 0 {
                    expected.extend_from_slice(&GROUP);
                }
                if dacl != 0 {
                    expected.extend_from_slice(&input[20..]);
                }
                let required = expected.len() as u64;
                p.space.wr(output, &[0xA5; 100]).unwrap();
                assert_eq!(
                    status(
                        p,
                        &mut thread,
                        "NtQuerySecurityObject",
                        &[reader, mask, output, required - 1, returned]
                    ),
                    STATUS_BUFFER_TOO_SMALL
                );
                assert_eq!(p.space.u32(returned).unwrap(), required as u32);
                assert_eq!(p.space.u32(output).unwrap(), 0xA5A5_A5A5);
                assert_eq!(
                    status(
                        p,
                        &mut thread,
                        "NtQuerySecurityObject",
                        &[reader, mask, output, 100, returned]
                    ),
                    STATUS_SUCCESS
                );
                assert_eq!(p.space.u32(returned).unwrap(), required as u32);
                assert_eq!(p.space.bytes(output, required as usize).unwrap(), expected);
                assert_eq!(p.space.u8(output + required).unwrap(), 0xA5);
            }
            p.objects.close(reader).unwrap();
            p.objects.close(modifier).unwrap();
            assert_eq!(p.objects.handle_count(), before);
            assert!(p.objects.obj(id).is_none());
        }
    }
}

#[test]
fn unnamed_event_rejects_unselected_acl_without_publishing() {
    for arch in WinArch::ALL {
        let (mut process, mut thread, output) = setup(arch);
        let p = process.state_mut();
        p.objects
            .select_wnf_catalog(Catalog::selected(vec![], subject()).unwrap());
        let attributes = output + 64;
        let descriptor = output + 128;
        let width = arch.ptr_size();
        attrs(p, attributes, if arch.is64() { 48 } else { 24 }, 0, 0);
        p.space
            .wptr(attributes + 4 * width, width, descriptor)
            .unwrap();
        let mut input = input(true);
        input[28] = 5; // Object-specific allow ACE.
        p.space.wr(descriptor, &input).unwrap();
        let before = p.objects.handle_count();
        let kept = p.space.bytes(output, width as usize).unwrap();
        let result = call(
            p,
            &mut thread,
            "NtCreateEvent",
            &[output, 0x001f_0003, attributes, 0, 0],
        );
        assert!(format!("{result:?}").contains("NT event security descriptor"));
        assert!(matches!(result, Outcome::Fail(_)));
        assert_eq!(p.objects.handle_count(), before);
        assert_eq!(p.space.bytes(output, width as usize).unwrap(), kept);
    }
}

fn administrators_acl(mask: u32, count: u8) -> Vec<u8> {
    let mut acl = vec![2, 0, 8 + 24 * count, 0, count, 0, 0, 0];
    for _ in 0..count {
        acl.extend_from_slice(&[0, 0, 24, 0]);
        acl.extend_from_slice(&mask.to_le_bytes());
        acl.extend_from_slice(&OWNER); // S-1-5-32-544
    }
    acl
}

#[test]
fn unnamed_event_captures_absolute_and_relative_administrators_acl_all_abis() {
    for arch in WinArch::ALL {
        for (relative, mask, count) in [
            (false, 0xe01f_001f, 2),
            (true, 0xe01f_001f, 2),
            (false, 0xe01f_001f, 1),
            (false, 0x001f_001f, 2),
        ] {
            let (mut process, mut thread, output) = setup(arch);
            let p = process.state_mut();
            p.objects
                .select_wnf_catalog(Catalog::selected(vec![], subject()).unwrap());
            let width = arch.ptr_size();
            let attributes = output + 96;
            let descriptor = output + 160;
            let acl = descriptor + if relative { 20 } else { 64 };
            let returned = output + 320;
            attrs(p, attributes, if arch.is64() { 48 } else { 24 }, 0, 0);
            p.space
                .wptr(attributes + 4 * width, width, descriptor)
                .unwrap();
            p.space.wr(descriptor, &[0; 64]).unwrap();
            p.space
                .w32(descriptor, if relative { 0x8004_0001 } else { 0x0004_0001 })
                .unwrap();
            if relative {
                p.space.w32(descriptor + 16, 20).unwrap();
            } else {
                p.space.wptr(descriptor + 4 * width, width, acl).unwrap();
            }
            let input = administrators_acl(mask, count);
            p.space.wr(acl, &input).unwrap();

            let before = p.objects.handle_count();
            assert_eq!(
                status(
                    p,
                    &mut thread,
                    "NtCreateEvent",
                    &[output, 0x001f_0003, attributes, 1, 0]
                ),
                STATUS_SUCCESS,
            );
            let event = handle(p, output);
            assert_eq!(p.objects.access(event), Some(0x001f_0003));
            p.space.wr(acl, &[0xA5; 56]).unwrap();
            p.space.wr(output, &[0xA5; 80]).unwrap();
            let mut expected = vec![
                1, 0, 4, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 20, 0, 0, 0,
            ];
            expected.extend_from_slice(&administrators_acl(0x001f_0003, count));
            let required = expected.len() as u64;
            assert_eq!(
                status(
                    p,
                    &mut thread,
                    "NtQuerySecurityObject",
                    &[event, 4, output, required - 1, returned]
                ),
                STATUS_BUFFER_TOO_SMALL,
            );
            assert_eq!(p.space.u32(returned).unwrap(), required as u32);
            assert_eq!(p.space.u32(output).unwrap(), 0xA5A5_A5A5);
            assert_eq!(
                status(
                    p,
                    &mut thread,
                    "NtQuerySecurityObject",
                    &[event, 4, output, 80, returned]
                ),
                STATUS_SUCCESS,
            );
            assert_eq!(p.space.u32(returned).unwrap(), required as u32);
            assert_eq!(p.space.bytes(output, required as usize).unwrap(), expected);
            assert_eq!(p.space.u8(output + required).unwrap(), 0xA5);
            assert_eq!(status(p, &mut thread, "NtClose", &[event]), STATUS_SUCCESS);
            assert_eq!(p.objects.handle_count(), before);
        }
    }
}

type AceFields<'a> = (u8, u8, u32, &'a [u8]);

fn classic_acl(entries: &[AceFields<'_>], padding: u16, revision: u8) -> Vec<u8> {
    let mut bytes = vec![revision, 0, 0, 0, 0, 0, 0, 0];
    bytes[4..6].copy_from_slice(&(entries.len() as u16).to_le_bytes());
    for &(kind, flags, mask, sid) in entries {
        bytes.extend_from_slice(&[kind, flags]);
        bytes.extend_from_slice(&((8 + sid.len()) as u16).to_le_bytes());
        bytes.extend_from_slice(&mask.to_le_bytes());
        bytes.extend_from_slice(sid);
    }
    let size = bytes.len() as u16 + padding;
    bytes[2..4].copy_from_slice(&size.to_le_bytes());
    bytes.resize(usize::from(size), 0xCC);
    bytes
}

#[test]
fn unnamed_event_assigns_classic_dacls_across_abis() {
    #[derive(Clone, Copy)]
    struct Case<'a> {
        name: &'static str,
        input: Option<&'a [AceFields<'a>]>,
        output: Option<&'a [AceFields<'a>]>,
        padding: u16,
        revision: u8,
        relative: Option<u32>,
        attributes: u32,
        control: u16,
        returned_control: u16,
    }

    let world: &[u8] = &[1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    let authenticated = &USERS_ACE[8..];
    let creator = &CREATOR_ACE[8..];
    let simple = [(0, 0, 2, world)];
    let generic = [
        (0, 0, 0x8000_0000, world),
        (0, 0, 0x4000_0000, world),
        (0, 0, 0x2000_0000, world),
        (0, 0, 0x1000_0000, world),
    ];
    let mapped = [
        (0, 0, 0x20001, world),
        (0, 0, 0x20002, world),
        (0, 0, 0x120000, world),
        (0, 0, 0x1f0003, world),
    ];
    let deny = (1, 0, 0x4000_0000, world);
    let allow = (0, 0, 0x1000_0000, authenticated);
    let mapped_deny = (1, 0, 0x0002_0002, world);
    let mapped_allow = (0, 0, 0x001f_0003, authenticated);
    let deny_first = [deny, allow];
    let allow_first = [allow, deny];
    let mapped_deny_first = [mapped_deny, mapped_allow];
    let mapped_allow_first = [mapped_allow, mapped_deny];
    let invalid_bits = [(0, 0, 0x00c0_fffc, world)];
    let principal_aces = [(0, 0, 0x1000_0000, creator), (0, 0, 2, GROUP.as_slice())];
    let mapped_principals = [(0, 0, 0x001f_0003, creator), (0, 0, 2, GROUP.as_slice())];
    let masked = [(0, 0, 0, world)];
    let inheritable = [1, 2, 4, 8, 16].map(|flags| (0, flags, 0x1000_0000, world));
    let inherited = [
        (0, 1, 0x001f_0003, world),
        (0, 2, 0x001f_0003, world),
        (0, 4, 0x001f_0003, world),
        (0, 8, 0x1000_0000, world),
        (0, 16, 0x001f_0003, world),
    ];
    let special_mask =
        [0x0200_0000, 0x0100_0000, 0x0800_0000, 0x001f_0003].map(|mask| (0, 0, mask, world));
    let filtered_mask = [0, 0, 0, 0x001f_0003].map(|mask| (0, 0, mask, world));
    let inherit_only = [(0, 8, 0x9fff_ffff, world), (1, 8, 0xa021_003a, world)];
    let standard = Case {
        name: "",
        input: Some(&simple),
        output: Some(&simple),
        padding: 0,
        revision: 2,
        relative: Some(20),
        attributes: 0,
        control: 4,
        returned_control: 0x8004,
    };
    let cases = [
        Case {
            name: "empty",
            input: Some(&[]),
            output: Some(&[]),
            ..standard
        },
        Case {
            name: "null",
            input: None,
            output: None,
            ..standard
        },
        Case {
            name: "explicit absolute null",
            input: None,
            output: None,
            relative: None,
            ..standard
        },
        Case {
            name: "generic access",
            input: Some(&generic),
            output: Some(&mapped),
            ..standard
        },
        Case {
            name: "deny before allow",
            input: Some(&deny_first),
            output: Some(&mapped_deny_first),
            ..standard
        },
        Case {
            name: "allow before deny",
            input: Some(&allow_first),
            output: Some(&mapped_allow_first),
            ..standard
        },
        Case {
            name: "unmapped bits",
            input: Some(&invalid_bits),
            output: Some(&masked),
            ..standard
        },
        Case {
            name: "zero mask",
            input: Some(&masked),
            output: Some(&masked),
            ..standard
        },
        Case {
            name: "inheritance flags",
            input: Some(&inheritable),
            output: Some(&inherited),
            ..standard
        },
        Case {
            name: "well-known SIDs",
            input: Some(&principal_aces),
            output: Some(&mapped_principals),
            ..standard
        },
        Case {
            name: "spare capacity",
            padding: 32,
            ..standard
        },
        Case {
            name: "displaced",
            relative: Some(40),
            ..standard
        },
        Case {
            name: "inherit handle",
            attributes: 2,
            ..standard
        },
        Case {
            name: "case insensitive",
            attributes: 0x40,
            ..standard
        },
        Case {
            name: "protected",
            control: 0x1004,
            returned_control: 0x9004,
            ..standard
        },
        Case {
            name: "defaulted",
            control: 0x000c,
            ..standard
        },
        Case {
            name: "protected defaulted",
            control: 0x100c,
            returned_control: 0x9004,
            ..standard
        },
        Case {
            name: "protected null",
            input: None,
            output: None,
            control: 0x1004,
            returned_control: 0x9004,
            ..standard
        },
        Case {
            name: "absolute empty",
            input: Some(&[]),
            output: Some(&[]),
            relative: None,
            ..standard
        },
        Case {
            name: "absolute revision 4",
            revision: 4,
            relative: None,
            ..standard
        },
        Case {
            name: "masked specific access",
            input: Some(&special_mask),
            output: Some(&filtered_mask),
            ..standard
        },
        Case {
            name: "inherit-only masks",
            input: Some(&inherit_only),
            output: Some(&inherit_only),
            ..standard
        },
        Case {
            name: "auto-inheritance request",
            control: 0x0104,
            ..standard
        },
        Case {
            name: "already auto-inherited",
            control: 0x0404,
            ..standard
        },
    ];

    for arch in WinArch::ALL {
        for case in cases {
            let (mut process, mut thread, out) = setup(arch);
            let p = process.state_mut();
            p.objects
                .select_wnf_catalog(Catalog::selected(vec![], subject()).unwrap());
            let width = arch.ptr_size();
            let attributes = out + 256;
            let descriptor = out + 320;
            let returned = out + 640;
            attrs(
                p,
                attributes,
                if arch.is64() { 48 } else { 24 },
                case.attributes,
                0,
            );
            p.space
                .wptr(attributes + 4 * width, width, descriptor)
                .unwrap();
            p.space.wr(descriptor, &[0; 64]).unwrap();
            let acl = case
                .input
                .map(|entries| classic_acl(entries, case.padding, case.revision));
            let control = case.control | if case.relative.is_some() { 0x8000 } else { 0 };
            p.space
                .w32(descriptor, u32::from(control) << 16 | 1)
                .unwrap();
            let acl_address = descriptor + u64::from(case.relative.unwrap_or(64));
            if let Some(offset) = case.relative {
                p.space
                    .w32(descriptor + 16, if acl.is_some() { offset } else { 0 })
                    .unwrap();
            } else {
                p.space
                    .wptr(
                        descriptor + 4 * width,
                        width,
                        if acl.is_some() { acl_address } else { 0 },
                    )
                    .unwrap();
            }
            if let Some(bytes) = acl {
                p.space.wr(acl_address, &bytes).unwrap();
            }

            let args = [out, 0x001f_0003, attributes, 1, 0];
            assert_eq!(
                status(p, &mut thread, "NtCreateEvent", &args),
                0,
                "{arch:?} {}",
                case.name
            );
            let event = handle(p, out);
            assert_eq!(p.objects.access(event), Some(0x001f_0003));
            assert_eq!(
                p.objects.flags(event),
                Some(u32::from(case.attributes & 2 != 0))
            );
            p.space.wr(descriptor, &[0xA5; 256]).unwrap();
            p.space.wr(out, &[0xA5; 256]).unwrap();

            let mut expected = vec![0; 20];
            expected[0] = 1;
            expected[2..4].copy_from_slice(&case.returned_control.to_le_bytes());
            if let Some(entries) = case.output {
                expected[16] = 20;
                expected.extend_from_slice(&classic_acl(entries, 0, case.revision));
            }
            let args = [event, 4, out, 256, returned];
            assert_eq!(
                status(p, &mut thread, "NtQuerySecurityObject", &args),
                0,
                "{arch:?} {}",
                case.name
            );
            assert_eq!(p.space.u32(returned).unwrap(), expected.len() as u32);
            assert_eq!(
                p.space.bytes(out, expected.len()).unwrap(),
                expected,
                "{arch:?} {}",
                case.name
            );
            assert_eq!(p.space.u8(out + expected.len() as u64).unwrap(), 0xA5);
            if case.control & 0x1000 != 0 {
                for mask in [0, 1, 2, 5, 6, 7, 16] {
                    let args = [event, mask, out, 256, returned];
                    assert_eq!(status(p, &mut thread, "NtQuerySecurityObject", &args), 0);
                    let control = if mask & 4 == 0 { 0x8000 } else { 0x9004 };
                    assert_eq!(
                        p.space.u16(out + 2).unwrap(),
                        control,
                        "{arch:?} {}",
                        case.name
                    );
                }
            }
            assert_eq!(status(p, &mut thread, "NtClose", &[event]), 0);
        }
    }
}
