//! Native private namespace lifetime and classic boundary enforcement.
use super::event_tests::{attrs, handle, setup, status};
use super::section_map_tests as map;
use super::semaphore_tests::named;
use super::*;
use crate::user::windows::object_namespace::reparse_tests;
use crate::user::windows::security::section::tests::{dacl, subject};
use crate::user::windows::wnf::Catalog;

const WORLD: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
const OTHER: [u8; 12] = [1, 1, 0, 0, 0, 0, 0, 5, 35, 21, 0, 0];
const SENTINEL: u64 = 0x1122_3344;
const DIRECTORY_ALL_ACCESS: u64 = 0x000F_000F;

fn boundary(p: &Proc, address: u64, name: &str, sid: &[u8]) {
    let units: Vec<_> = name.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let mut bytes = Vec::from([0; 16]);
    bytes[..4].copy_from_slice(&1u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(((8 + units.len()) as u32).to_le_bytes());
    bytes.extend(units);
    bytes.resize((bytes.len() + 7) & !7, 0);
    bytes.extend(2u32.to_le_bytes());
    let extent = (8 + sid.len() + 7) & !7;
    bytes.extend((extent as u32).to_le_bytes());
    bytes.extend(sid);
    bytes.resize((bytes.len() + 7) & !7, 0);
    let size = bytes.len() as u32;
    bytes[8..12].copy_from_slice(&size.to_le_bytes());
    p.space.wr(address, &bytes).unwrap();
}

#[test]
fn native_private_namespace_keeps_existing_relative_directories_after_delete_all_abis() {
    for arch in WinArch::ALL {
        let (mut process, mut t, base) = setup(arch);
        let p = process.state_mut();
        p.object_namespace = reparse_tests::sample(42);
        p.objects
            .select_wnf_catalog(Catalog::selected(Vec::new(), subject()).unwrap());
        let out = base;
        let first = base + 1024;
        let second = base + 1280;
        let child = base + 256;
        let maximum = base + 64;
        p.space.w64(maximum, 4096).unwrap();
        boundary(p, first, "RaxLocalNamespaceA", &WORLD);
        boundary(p, second, "RaxLocalNamespaceB", &WORLD);
        let create = [out, DIRECTORY_ALL_ACCESS, 0, first];
        let open = [out, 7, 0, first];
        let other_create = [out, DIRECTORY_ALL_ACCESS, 0, second];
        let other_open = [out, 7, 0, second];
        let failed_output = if arch.is64() { SENTINEL } else { 0 };

        assert_eq!(status(p, &mut t, "NtCreatePrivateNamespace", &create), 0);
        let creator = handle(p, out);
        map::ptr(p, out, SENTINEL);
        assert_eq!(
            status(p, &mut t, "NtCreatePrivateNamespace", &create),
            STATUS_OBJECT_NAME_COLLISION
        );
        assert_eq!(handle(p, out), failed_output);
        assert_eq!(status(p, &mut t, "NtOpenPrivateNamespace", &open), 0);
        let attached = handle(p, out);
        assert_eq!(p.objects.id(creator), p.objects.id(attached));
        assert_eq!(p.objects.access(attached), Some(7));
        assert_eq!(
            status(p, &mut t, "NtCreatePrivateNamespace", &other_create),
            0
        );
        let distinct = handle(p, out);
        assert_ne!(p.objects.id(creator), p.objects.id(distinct));

        named(p, child, creator, "Section", 0x40);
        assert_eq!(
            status(
                p,
                &mut t,
                "NtCreateSection",
                &[out, 6, child, maximum, 4, 0x0800_0000, 0]
            ),
            0
        );
        let section = handle(p, out);
        named(p, child, distinct, "Section", 0x40);
        map::ptr(p, out, SENTINEL);
        assert_eq!(
            status(p, &mut t, "NtOpenSection", &[out, 4, child]),
            STATUS_OBJECT_NAME_NOT_FOUND
        );
        assert_eq!(handle(p, out), 0);
        assert_eq!(
            status(p, &mut t, "NtDeletePrivateNamespace", &[attached]),
            STATUS_ACCESS_DENIED
        );
        assert_eq!(status(p, &mut t, "NtDeletePrivateNamespace", &[creator]), 0);
        map::ptr(p, out, SENTINEL);
        assert_eq!(
            status(p, &mut t, "NtOpenPrivateNamespace", &open),
            STATUS_OBJECT_PATH_NOT_FOUND
        );
        assert_eq!(handle(p, out), failed_output);

        named(p, child, attached, "Section", 0x40);
        assert_eq!(status(p, &mut t, "NtOpenSection", &[out, 4, child]), 0);
        let alias = handle(p, out);
        assert_eq!(p.objects.id(section), p.objects.id(alias));
        p.objects.close(alias).unwrap();
        p.objects.close(section).unwrap();
        p.objects.close(creator).unwrap();
        p.objects.close(attached).unwrap();
        p.objects.close(distinct).unwrap();
        map::ptr(p, out, SENTINEL);
        assert_eq!(
            status(p, &mut t, "NtOpenPrivateNamespace", &other_open),
            STATUS_OBJECT_PATH_NOT_FOUND
        );
        assert_eq!(handle(p, out), failed_output);
        assert_eq!(
            status(p, &mut t, "NtCreatePrivateNamespace", &other_create),
            0
        );
        p.objects.close(handle(p, out)).unwrap();
    }
}

#[test]
fn native_private_namespace_validates_its_boundary_and_open_acl_all_abis() {
    for arch in WinArch::ALL {
        let (mut process, mut t, base) = setup(arch);
        let p = process.state_mut();
        p.object_namespace = reparse_tests::sample(42);
        p.objects
            .select_wnf_catalog(Catalog::selected(Vec::new(), subject()).unwrap());
        let out = base;
        let attributes = base + 256;
        let security = base + 512;
        let permitted = base + 1024;
        let outside = base + 1280;
        boundary(p, permitted, "RaxBoundaryPermitted", &WORLD);
        boundary(p, outside, "RaxBoundaryOutside", &OTHER);
        attrs(p, attributes, if arch.is64() { 48 } else { 24 }, 0, 0);
        p.space.wr(security, &[0; 20]).unwrap();
        p.space.w8(security, 1).unwrap();
        p.space.w16(security + 2, 0x8004).unwrap();
        p.space.w32(security + 16, 20).unwrap();
        p.space.wr(security + 20, &dacl(1)).unwrap();
        let descriptor = attributes + if arch.is64() { 32 } else { 16 };
        map::ptr(p, descriptor, security);
        p.space.w32(permitted + 12, 1).unwrap();

        assert_eq!(
            status(
                p,
                &mut t,
                "NtCreatePrivateNamespace",
                &[out, DIRECTORY_ALL_ACCESS, attributes, permitted]
            ),
            0
        );
        let creator = handle(p, out);
        assert_eq!(p.objects.access(creator), Some(DIRECTORY_ALL_ACCESS as u32));
        map::ptr(p, descriptor, 0);
        p.space.wr(security + 20, &dacl(7)).unwrap();
        p.space.w32(permitted + 12, 0).unwrap();
        assert_eq!(
            status(
                p,
                &mut t,
                "NtOpenPrivateNamespace",
                &[out, 1, attributes, permitted]
            ),
            0
        );
        p.objects.close(handle(p, out)).unwrap();
        map::ptr(p, out, SENTINEL);
        assert_eq!(
            status(
                p,
                &mut t,
                "NtOpenPrivateNamespace",
                &[out, 2, attributes, permitted]
            ),
            STATUS_ACCESS_DENIED
        );
        assert_eq!(handle(p, out), 0);
        assert_eq!(
            status(
                p,
                &mut t,
                "NtCreatePrivateNamespace",
                &[out, DIRECTORY_ALL_ACCESS, 0, outside]
            ),
            STATUS_ACCESS_DENIED
        );
        assert_eq!(
            status(p, &mut t, "NtOpenPrivateNamespace", &[out, 1, 0, outside]),
            STATUS_OBJECT_PATH_NOT_FOUND
        );
        p.objects.close(creator).unwrap();
    }
}
