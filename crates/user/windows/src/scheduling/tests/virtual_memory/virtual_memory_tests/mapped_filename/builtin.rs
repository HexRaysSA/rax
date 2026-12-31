//! Names of modules in a process without installed libraries. They come from the
//! guest's own paths and have no native capture.
use super::*;

const CLASS: u32 = 2;

#[test]
fn modules_without_installed_libraries_are_named_after_their_guest_path() {
    for arch in WinArch::ALL {
        let (mut process, mut t, base) = setup(arch);
        let p = process.state_mut();
        assert!(p.native.is_none());
        let modules = [p.modules.exe(), &p.modules.list[1]]
            .map(|module| (module.path.clone(), module.base, module.size));

        for (full, start, size) in modules {
            let (drive, path) = full.split_once(':').unwrap();
            assert_eq!(drive, "C");
            let name: Vec<u8> = format!(r"\Device\HarddiskVolume3{path}")
                .encode_utf16()
                .chain([0])
                .flat_map(u16::to_le_bytes)
                .collect();
            let (out, returned) = (base + 128, base + 64);
            let header = 2 * p.arch.ptr_size();
            let required = header + name.len() as u64;

            // The name is that of the module, not of the address.
            for address in [start, start + size - 1] {
                p.space.wr(base, &[0xA5; 2048]).unwrap();
                let status = query(p, &mut t, address, CLASS, out, 1024, returned);
                assert_eq!(status, STATUS_SUCCESS, "{arch} {full}");
                assert_eq!(p.space.u32(returned).unwrap(), required as u32);
                assert_eq!(p.space.u16(out).unwrap() as usize, name.len() - 2);
                assert_eq!(p.space.u16(out + 2).unwrap() as usize, name.len());
                let text = p.space.ptr(out + header / 2, header / 2).unwrap();
                assert_eq!(p.space.bytes(text, name.len()).unwrap(), name);
            }
        }

        // Private memory still has no name.
        let status = query(p, &mut t, base, CLASS, base + 128, 1024, base + 64);
        assert_eq!(status, STATUS_INVALID_ADDRESS, "{arch}");
    }
}
