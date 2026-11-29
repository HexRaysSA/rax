//! Native opening retains the existing guest event rather than copying state.
#[path = "event_open_replay.rs"]
mod replay;

use super::*;
use crate::user::windows::nt::status::*;
use crate::user::windows::object_namespace::{LSA_AUTHENTICATION_EVENT, reparse_tests};
use crate::user::windows::security::token::pointer_records::Class;
use crate::user::windows::sync;
use crate::user::windows::wnf::Catalog;

fn named(p: &mut Proc, address: u64, root: u64, name: &str, flags: u32) {
    let width = p.arch.ptr_size();
    let text: Vec<_> = name.encode_utf16().collect();
    attrs(p, address, if p.arch.is64() { 48 } else { 24 }, flags, root);
    p.space
        .wptr(address + 2 * width, width, address + 64)
        .unwrap();
    p.space.wr(address + 64, &[0; 16]).unwrap();
    p.space.w16(address + 64, (text.len() * 2) as u16).unwrap();
    p.space
        .wptr(address + 64 + width, width, address + 128)
        .unwrap();
    p.space.put_wstr(address + 128, &text).unwrap();
}

#[test]
fn named_high_integrity_event_checks_creation_and_filters_reopen_rights() {
    use crate::user::windows::security::Group;
    use crate::user::windows::security::event::HIGH_INTEGRITY_SACL;
    use crate::user::windows::security::token::scalars::{CapturedScalar, Scalars};

    let catalog = |rid: u32| {
        let mut subject = super::security::subject();
        let mut sid = vec![1, 1, 0, 0, 0, 0, 0, 16];
        sid.extend_from_slice(&rid.to_le_bytes());
        subject.groups.push(Group {
            sid,
            attributes: 0x60,
        });
        Catalog::selected(vec![], subject)
            .unwrap()
            .with_primary_token_scalars(
                Scalars::selected([(27, CapturedScalar::Value(1))]).unwrap(),
            )
    };
    let event = "\\BaseNamedObjects\\IntegrityEvent";
    for arch in WinArch::ALL {
        let (mut process, mut thread, out) = setup(arch);
        let p = process.state_mut();
        p.object_namespace = reparse_tests::sample(42);
        let attributes = out + 256;
        let descriptor = out + 512;
        let result = out + 640;
        let length = result + 64;
        named(p, attributes, 0, event, 0x80);
        let security_field = attributes + 4 * arch.ptr_size();
        p.space
            .wptr(security_field, arch.ptr_size(), descriptor)
            .unwrap();
        let mut bytes = [0; 48];
        bytes[0] = 1;
        bytes[2..4].copy_from_slice(&0x9014u16.to_le_bytes());
        bytes[12] = 20;
        bytes[20..].copy_from_slice(&HIGH_INTEGRITY_SACL);
        p.space.wr(descriptor, &bytes).unwrap();

        p.objects.select_wnf_catalog(catalog(0x2000));
        let create = [out, 0x001f0003, attributes, 0, 0];
        assert_eq!(
            status(p, &mut thread, "NtCreateEvent", &create),
            STATUS_PRIVILEGE_NOT_HELD,
        );

        p.objects.select_wnf_catalog(catalog(0x3000));
        assert_eq!(
            status(p, &mut thread, "NtCreateEvent", &create),
            STATUS_SUCCESS
        );
        let creator = handle(p, out);
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtQuerySecurityObject",
                &[creator, 0x10, result, 48, length]
            ),
            STATUS_SUCCESS,
        );
        bytes[2..4].copy_from_slice(&0x8810u16.to_le_bytes());
        assert_eq!(p.space.bytes(result, 48).unwrap(), bytes);
        assert_eq!(p.space.u32(length).unwrap(), 48);

        p.objects.select_wnf_catalog(catalog(0x2000));
        assert_eq!(
            status(p, &mut thread, "NtCreateEvent", &create),
            STATUS_ACCESS_DENIED
        );
        named(p, attributes, 0, event, 0);
        for access in [
            1,
            2,
            0x0002_0000,
            0x0004_0000,
            0x0008_0000,
            0x0001_0000,
            0x2000_0000,
        ] {
            assert_eq!(
                status(p, &mut thread, "NtOpenEvent", &[out, access, attributes]),
                STATUS_ACCESS_DENIED,
            );
        }
        for access in [0x0010_0000, 0x0200_0000] {
            assert_eq!(
                status(p, &mut thread, "NtOpenEvent", &[out, access, attributes]),
                STATUS_SUCCESS
            );
            assert_eq!(p.objects.access(handle(p, out)), Some(0x0010_0000));
        }
    }
}

#[test]
fn native_create_event_reopens_the_global_object_and_preserves_its_state() {
    for arch in WinArch::ALL {
        let (mut process, mut thread, out) = setup(arch);
        let p = process.state_mut();
        p.object_namespace = reparse_tests::sample(42);
        let mut subject = super::security::subject();
        subject
            .token_pointer_records
            .insert(Class::DefaultDacl, Box::from([]));
        p.objects
            .select_wnf_catalog(Catalog::selected(vec![], subject).unwrap());
        let directory = p
            .object_namespace
            .lookup(
                None,
                &"\\Sessions\\42\\BaseNamedObjects"
                    .encode_utf16()
                    .collect::<Vec<_>>(),
                0,
            )
            .unwrap();
        let root = u64::from(p.objects.open_directory(directory, false, 0xf).unwrap());
        let attributes = out + 256;
        named(p, attributes, root, "Global\\QualifiedEvent", 0x80);
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtCreateEvent",
                &[out, 0x1f0003, attributes, 1, 0]
            ),
            STATUS_SUCCESS
        );
        let first = handle(p, out);
        let id = p.objects.id(first).unwrap();

        named(p, attributes, 0, "\\BaseNamedObjects\\QualifiedEvent", 0x82);
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtCreateEvent",
                &[out, 0x100000, attributes, 0, 1]
            ),
            STATUS_OBJECT_NAME_EXISTS
        );
        let alias = handle(p, out);
        assert_eq!(p.objects.id(alias), Some(id));
        assert_eq!(p.objects.flags(alias), Some(1));
        assert_eq!(p.objects.access(alias), Some(0x100000));
        assert_eq!(
            sync::try_objects(p, thread.tid, &[id], false).unwrap(),
            None
        );
        assert_eq!(
            status(p, &mut thread, "NtSetEvent", &[alias, 0]),
            STATUS_ACCESS_DENIED
        );
        assert_eq!(
            status(p, &mut thread, "NtSetEvent", &[first, 0]),
            STATUS_SUCCESS
        );
        assert_eq!(
            sync::try_objects(p, thread.tid, &[id], false).unwrap(),
            Some(0)
        );
        assert_eq!(
            sync::try_objects(p, thread.tid, &[id], false).unwrap(),
            None
        );

        named(p, attributes, 0, "\\BaseNamedObjects\\QualifiedEvent", 0);
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtCreateEvent",
                &[out, 0x100000, attributes, 1, 0]
            ),
            STATUS_OBJECT_NAME_COLLISION
        );
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtCreateMutant",
                &[out, 0x100000, attributes, 0]
            ),
            STATUS_OBJECT_TYPE_MISMATCH
        );
        p.objects.close(first).unwrap();
        assert!(p.objects.obj(id).is_some());
        p.objects.close(alias).unwrap();
        assert!(p.objects.obj(id).is_none());
        assert_eq!(
            status(p, &mut thread, "NtOpenEvent", &[out, 0x100000, attributes]),
            STATUS_OBJECT_NAME_NOT_FOUND
        );
    }
}

#[test]
fn native_named_event_creator_grant_and_dacl_for_reopens() {
    for arch in WinArch::ALL {
        let (mut process, mut thread, out) = setup(arch);
        let p = process.state_mut();
        p.object_namespace = reparse_tests::sample(0);
        let subject = super::security::subject();
        let mut acl = vec![2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0];
        acl.extend_from_slice(&subject.user);
        let acl_bytes = acl.len() as u16;
        acl[2..4].copy_from_slice(&acl_bytes.to_le_bytes());
        acl[10..12].copy_from_slice(&(acl_bytes - 8).to_le_bytes());
        p.objects
            .select_wnf_catalog(Catalog::selected(vec![], subject).unwrap());
        let attributes = out + 256;
        let descriptor = out + 512;
        named(
            p,
            attributes,
            0,
            "\\BaseNamedObjects\\RestrictedEvent",
            0x80,
        );
        p.space
            .wptr(
                attributes + 4 * arch.ptr_size(),
                arch.ptr_size(),
                descriptor,
            )
            .unwrap();
        let mut sd = [0; 20];
        sd[..4].copy_from_slice(&[1, 0, 4, 0x80]);
        sd[16] = 20;
        p.space.wr(descriptor, &sd).unwrap();
        p.space.wr(descriptor + 20, &acl).unwrap();
        assert_eq!(
            status(p, &mut thread, "NtCreateEvent", &[out, 2, attributes, 0, 0]),
            STATUS_SUCCESS
        );
        let creator = handle(p, out);
        assert_eq!(p.objects.access(creator), Some(2));
        assert_eq!(
            status(p, &mut thread, "NtCreateEvent", &[out, 2, attributes, 0, 0]),
            STATUS_ACCESS_DENIED
        );

        named(p, attributes, 0, "\\BaseNamedObjects\\RestrictedEvent", 0);
        assert_eq!(
            status(p, &mut thread, "NtOpenEvent", &[out, 2, attributes]),
            STATUS_ACCESS_DENIED
        );
        assert_eq!(
            status(p, &mut thread, "NtOpenEvent", &[out, 1, attributes]),
            STATUS_SUCCESS
        );
        let read = handle(p, out);
        assert_eq!(p.objects.access(read), Some(1));
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtOpenEvent",
                &[out, 0x0200_0000, attributes]
            ),
            STATUS_SUCCESS
        );
        let maximum = handle(p, out);
        assert_eq!(p.objects.access(maximum), Some(0x0006_0001));
        for handle in [creator, read, maximum] {
            p.objects.close(handle).unwrap();
        }
    }
}

#[test]
fn native_open_event_shares_named_identity_and_last_handle_lifetime_all_abis() {
    for arch in WinArch::ALL {
        for session in [0, 42] {
            let (mut process, mut thread, out) = setup(arch);
            let p = process.state_mut();
            p.object_namespace = reparse_tests::sample(session);
            let base = if session == 0 {
                "\\BaseNamedObjects".to_owned()
            } else {
                format!("\\Sessions\\{session}\\BaseNamedObjects")
            };
            let directory = p
                .object_namespace
                .lookup(None, &base.encode_utf16().collect::<Vec<_>>(), 0)
                .unwrap();
            let root = p.objects.open_directory(directory, false, 0xF).unwrap() as u64;
            let selected = p
                .object_namespace
                .named_win32(
                    session,
                    &"MeasuredOpenEvent".encode_utf16().collect::<Vec<_>>(),
                )
                .unwrap();
            let (id, existed) = p
                .objects
                .try_create_native_named(
                    selected,
                    Object::Event {
                        manual: false,
                        signaled: 1,
                    },
                )
                .unwrap();
            assert!(!existed);
            let creator = p.objects.open_access(id, false, 0x1F0003).unwrap() as u64;
            named(p, out + 256, root, "MeasuredOpenEvent", 2);
            assert_eq!(
                status(p, &mut thread, "NtOpenEvent", &[out, 0x100000, out + 256]),
                0
            );
            let alias = handle(p, out);
            assert_eq!(p.objects.id(alias), Some(id));
            assert_eq!(p.objects.access(alias), Some(0x100000));
            assert_eq!(p.objects.flags(alias), Some(1));
            p.objects.close(creator).unwrap();
            p.objects.close(root).unwrap();
            assert_eq!(
                sync::try_objects(p, thread.tid, &[id], false).unwrap(),
                Some(0)
            );
            assert_eq!(
                sync::try_objects(p, thread.tid, &[id], false).unwrap(),
                None
            );
            p.objects.close(alias).unwrap();
            assert!(p.objects.obj(id).is_none());
        }
    }
}

#[test]
fn native_lsa_readiness_event_retains_its_signal_and_wait_only_grant() {
    for arch in [WinArch::Arm64, WinArch::X86] {
        lsa_readiness_event_retains_its_signal_and_wait_only_grant(arch);
    }
}

fn lsa_readiness_event_retains_its_signal_and_wait_only_grant(arch: WinArch) {
    let (mut process, mut thread, out) = setup(arch);
    let p = process.state_mut();
    super::super::native_profile::kernel_profile(p, 29708, 0xaa64);
    p.object_namespace = reparse_tests::sample(1);
    p.object_namespace.lsa_authentication_initialized = true;

    let attributes = out + 256;
    let open = |p: &mut Proc, thread: &mut Thread, name, flags, access| {
        named(p, attributes, 0, name, flags);
        status(p, thread, "NtOpenEvent", &[out, access, attributes])
    };
    let upper = r"\SECURITY\LSA_AUTHENTICATION_INITIALIZED";
    for (name, expected) in [
        (upper, STATUS_OBJECT_PATH_NOT_FOUND),
        (
            r"\Security\Lsa_Authentication_Initialized",
            STATUS_OBJECT_NAME_NOT_FOUND,
        ),
    ] {
        assert_eq!(open(p, &mut thread, name, 0, 0x0010_0000), expected);
    }
    for access in [0, 2] {
        assert_eq!(
            open(p, &mut thread, upper, 0x40, access),
            STATUS_ACCESS_DENIED
        );
    }
    assert_eq!(
        open(p, &mut thread, LSA_AUTHENTICATION_EVENT, 0, 0x0010_0000),
        0
    );
    let original = handle(p, out);
    let id = p.objects.id(original).unwrap();
    assert_eq!(p.objects.access(original), Some(0x0010_0000));
    assert_eq!(
        status(p, &mut thread, "NtSetEvent", &[original, 0]),
        STATUS_ACCESS_DENIED
    );

    let current = if arch.is64() {
        u64::MAX
    } else {
        u32::MAX.into()
    };
    assert_eq!(
        status(
            p,
            &mut thread,
            "NtDuplicateObject",
            &[current, original, current, out, 2, 0, 0],
        ),
        STATUS_ACCESS_DENIED
    );
    assert_eq!(
        status(
            p,
            &mut thread,
            "NtDuplicateObject",
            &[current, original, current, out, 0, 0, 2],
        ),
        0
    );
    let duplicate = handle(p, out);
    assert_eq!(p.objects.id(duplicate), Some(id));
    assert_eq!(p.objects.access(duplicate), Some(0x0010_0000));
    for handle in [original, duplicate] {
        assert_eq!(
            super::super::native_wait_tests::invoke(p, &mut thread, handle, 1, 0),
            Outcome::Continue
        );
        assert_eq!(thread.cpu.gpr(0), 0);
        p.objects.close(handle).unwrap();
    }
    assert_eq!(open(p, &mut thread, upper, 0x42, 0x0010_0000), 0);
    let reopened = handle(p, out);
    assert_eq!(p.objects.id(reopened), Some(id));
    assert_eq!(p.objects.flags(reopened), Some(1));
    assert!(matches!(
        p.objects.obj(id),
        Some(Object::Event {
            manual: true,
            signaled: 1
        })
    ));
    p.objects.close(reopened).unwrap();
}

#[test]
fn native_open_event_preserves_prior_ntdll_ordinals_and_trap_addresses_all_abis() {
    use crate::user::windows::dll::{self, BuiltinDll};
    use crate::user::windows::loader::builtin;
    let current = dll::find("ntdll.dll").unwrap();
    let family = current
        .exports
        .iter()
        .position(|table| table.iter().any(|export| export.name == "NtOpenEvent"))
        .unwrap();
    assert_eq!(
        family, 16,
        "the sixteen preceding export families retain their order"
    );
    let previous = BuiltinDll {
        name: current.name,
        display: current.display,
        subsystem: current.subsystem,
        exports: &current.exports[..family],
    };
    for arch in WinArch::ALL {
        let before = builtin::build(&previous, arch, 0, &[]);
        let after = builtin::build(current, arch, 0, &[]);
        assert_eq!(after.ordinal_base, before.ordinal_base);
        assert!(after.symbols.len() > before.symbols.len());
        assert_eq!(
            &after.symbols[..before.symbols.len()],
            before.symbols.as_slice(),
            "{arch}"
        );
    }
}

#[test]
fn native_memory_notifications_open_by_name_and_follow_guest_pressure_all_abis() {
    use crate::user::windows::object_namespace::{
        CapturedEntry, KERNEL_OBJECTS_PATH, MemoryNotification, Namespace, SelectedDirectory,
        base_named_object_tests::{captures, table},
    };
    let units = |name: &str| name.encode_utf16().collect::<Vec<_>>();
    let entry = |name, kind| CapturedEntry {
        name: units(name),
        kind: units(kind),
        target: None,
        link_access: None,
        section: None,
    };
    for arch in WinArch::ALL {
        let (mut process, mut thread, out) = setup(arch);
        let p = process.state_mut();
        let mut directories = captures(0);
        directories[0]
            .entries
            .push(entry("KernelObjects", "Directory"));
        let kernel_path = units(KERNEL_OBJECTS_PATH);
        directories.push(SelectedDirectory {
            path: kernel_path.clone(),
            maximum_access: 3,
            system_security_status: STATUS_PRIVILEGE_NOT_HELD,
            force_case_insensitive: false,
            entries: MemoryNotification::ALL
                .map(|condition| entry(condition.leaf(), "Event"))
                .to_vec(),
        });
        p.object_namespace =
            Namespace::selected_for_session_partial(table(), directories, Some(0), &[kernel_path])
                .unwrap();
        let attributes = out + 256;
        let open = |p: &mut Proc, thread: &mut Thread, root, name, flags, access| {
            named(p, attributes, root, name, flags);
            status(p, thread, "NtOpenEvent", &[out, access, attributes])
        };
        let query = |p: &mut Proc, thread: &mut Thread, event| {
            assert_eq!(
                status(p, thread, "NtQueryEvent", &[event, 0, out, 8, 0]),
                STATUS_SUCCESS
            );
            assert_eq!(p.space.u32(out).unwrap(), 0);
            p.space.u32(out + 4).unwrap()
        };
        let low_name = r"\KernelObjects\LowMemoryCondition";
        assert_eq!(
            open(p, &mut thread, 0, low_name, 0, 0),
            STATUS_ACCESS_DENIED
        );
        assert_eq!(open(p, &mut thread, 0, low_name, 0, 0x0010_0001), 0);
        let low = handle(p, out);
        let low_id = p.objects.id(low).unwrap();
        assert_eq!(query(p, &mut thread, low), 0);
        assert_eq!(
            status(p, &mut thread, "NtSetEvent", &[low, 0]),
            STATUS_ACCESS_DENIED
        );
        named(p, attributes, 0, KERNEL_OBJECTS_PATH, 0);
        assert_eq!(
            status(
                p,
                &mut thread,
                "NtOpenDirectoryObject",
                &[out, 1, attributes]
            ),
            0
        );
        let directory = handle(p, out);
        assert_eq!(
            open(p, &mut thread, directory, "lowmemorycondition", 0, 1),
            STATUS_OBJECT_NAME_NOT_FOUND
        );
        assert_eq!(
            open(p, &mut thread, directory, "lowmemorycondition", 0x42, 3),
            0
        );
        let low_alias = handle(p, out);
        assert_eq!(p.objects.id(low_alias), Some(low_id));
        assert_eq!(p.objects.flags(low_alias), Some(1));
        assert_eq!(
            open(
                p,
                &mut thread,
                directory,
                "HighMemoryCondition",
                0,
                0x0010_0001
            ),
            0
        );
        let high = handle(p, out);
        let high_id = p.objects.id(high).unwrap();
        assert_eq!(query(p, &mut thread, high), 1);
        assert_eq!(
            sync::try_objects(p, thread.tid, &[high_id], false).unwrap(),
            Some(0)
        );

        assert_eq!(status(p, &mut thread, "NtSetEvent", &[low_alias, 0]), 0);
        p.objects.refresh_memory_notifications(100, 100);
        assert_eq!(query(p, &mut thread, low), 1);
        assert_eq!(status(p, &mut thread, "NtResetEvent", &[low_alias, 0]), 0);

        for (available, low_state, high_state) in
            [(20, 0, 1), (19, 0, 0), (10, 1, 0), (11, 0, 0), (20, 0, 1)]
        {
            p.objects.refresh_memory_notifications(available, 100);
            assert_eq!(query(p, &mut thread, low), low_state);
            assert_eq!(query(p, &mut thread, high), high_state);
        }
        p.objects.close(low).unwrap();
        p.objects.close(low_alias).unwrap();
        assert_eq!(open(p, &mut thread, 0, low_name, 0, 1), 0);
        let reopened = handle(p, out);
        assert_eq!(p.objects.id(reopened), Some(low_id));
        assert_eq!(query(p, &mut thread, reopened), 0);
    }
}
