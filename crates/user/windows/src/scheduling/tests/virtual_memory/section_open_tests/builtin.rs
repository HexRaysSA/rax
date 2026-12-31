//! `\KnownDlls` sections over built-in DLLs, for a process without installed
//! libraries. These states are RAX's own and have no native capture.
use super::super::section_map_tests;
use super::*;
use crate::loader::ModuleKind;
use crate::nt::status::{STATUS_ACCESS_DENIED, STATUS_IMAGE_NOT_AT_BASE, STATUS_SUCCESS};

const CASE_INSENSITIVE: u32 = 0x40;

fn open(p: &mut Proc, t: &mut Thread, at: u64, path: &str, access: u32) -> (u32, u64) {
    let name: Vec<u8> = path.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let (attributes, string, text) = (at + 0x40, at + 0x80, at + 0x100);
    p.space.w64(at, 0).unwrap();
    p.space.wr(text, &name).unwrap();
    p.space.wr(string, &[0; 16]).unwrap();
    p.space.w16(string, name.len() as u16).unwrap();
    p.space.w16(string + 2, name.len() as u16).unwrap();
    p.space.w64(string + 8, text).unwrap();
    p.space.wr(attributes, &[0; 48]).unwrap();
    p.space.w32(attributes, 48).unwrap();
    p.space.w64(attributes + 16, string).unwrap();
    p.space.w32(attributes + 24, CASE_INSENSITIVE).unwrap();
    let status = call(p, t, [at, access.into(), attributes]);
    (status, p.space.u64(at).unwrap())
}

fn builtin(p: &Proc, name: &str) -> (u64, u64) {
    let module = p
        .modules
        .list
        .iter()
        .find(|m| matches!(m.kind, ModuleKind::Builtin(dll) if dll.name == name))
        .unwrap();
    (module.base, module.size)
}

#[test]
fn builtin_known_dll_maps_a_clean_image_with_section_protections() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        let (mut process, mut t) = fixture(arch, "NtOpenSection", SERVICE);
        let p = process.state_mut();
        let at = section_map_tests::scratch(p);
        let (base, size) = builtin(p, "ntdll.dll");
        let clean = p.space.bytes(base, size as usize).unwrap();

        // A patch of the loaded module must not reach the section.
        p.vm.protect(base, 4096, prot::READWRITE).unwrap();
        p.space.wr(base + 0x200, &[0x5A; 16]).unwrap();
        assert_ne!(p.space.bytes(base, size as usize).unwrap(), clean);

        let (status, section) = open(p, &mut t, at, "\\KnownDlls\\ntdll.dll", 0xD);
        assert_eq!(status, STATUS_SUCCESS, "{arch}");
        let module = p.modules.nt_services.as_ref().unwrap().0;
        p.modules.nt_services = Some((
            module,
            crate::scheduling::tests::services_tests::table(arch, "NtMapViewOfSection", 0x28),
        ));
        for slot in [0x10, 0x18, 0x20] {
            p.space.w64(at + slot, 0).unwrap();
        }
        let status = section_map_tests::call(
            p,
            &mut t,
            &[
                section,
                p.arch.ptr(u64::MAX),
                at + 0x10,
                0,
                0,
                at + 0x18,
                at + 0x20,
                1,
                0,
                prot::READONLY.into(),
            ],
        );
        assert_eq!(status, STATUS_IMAGE_NOT_AT_BASE, "{arch}");
        let view = p.space.u64(at + 0x10).unwrap();
        assert_ne!(view, base);
        assert_eq!(p.space.u64(at + 0x20).unwrap(), size);
        assert!(p.space.bytes(view, size as usize).unwrap() == clean);
        for (rva, protect) in [
            (0, prot::READONLY),
            (0x1000, prot::EXECUTE_READ),
            (size - 4096, prot::WRITECOPY),
        ] {
            assert_eq!(p.vm.query(view + rva).unwrap().protect, protect, "{rva:#x}");
        }
    }
}

#[test]
fn builtin_known_dll_sections_share_identity_and_check_the_grant() {
    for arch in [WinArch::X64, WinArch::Arm64] {
        let (mut process, mut t) = fixture(arch, "NtOpenSection", SERVICE);
        let p = process.state_mut();
        let at = section_map_tests::scratch(p);
        let (status, first) = open(p, &mut t, at, "\\KnownDlls\\ntdll.dll", 0xD);
        assert_eq!(status, STATUS_SUCCESS);
        let (status, second) = open(p, &mut t, at, "\\knowndlls\\NTDLL.DLL", 0x4);
        assert_eq!(status, STATUS_SUCCESS);
        assert_ne!(first, second);
        let image = |handle| match p.objects.get(handle) {
            Some(crate::objects::Object::ImageSection(section)) => section.clone(),
            _ => panic!("not an image section"),
        };
        assert!(Arc::ptr_eq(&image(first), &image(second)));

        // SECTION_MAP_WRITE is not granted to an ordinary user.
        let (status, handle) = open(p, &mut t, at, "\\KnownDlls\\ntdll.dll", 0x2);
        assert_eq!((status, handle), (STATUS_ACCESS_DENIED, 0));
    }
}
