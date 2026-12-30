use super::*;

/// Builds a file from numbers of a certain width at certain positions.
#[derive(Default)]
struct Builder(Vec<u8>);

impl Builder {
    fn bytes(&mut self, at: usize, bytes: &[u8]) -> &mut Self {
        self.0.resize(self.0.len().max(at + bytes.len()), 0);
        self.0[at..at + bytes.len()].copy_from_slice(bytes);
        self
    }

    fn put(&mut self, at: usize, width: usize, number: u64) -> &mut Self {
        self.bytes(at, &number.to_le_bytes()[..width])
    }

    fn find(&self) -> Vec<Image> {
        find(&self.0)
    }
}

fn find(bytes: &[u8]) -> Vec<Image> {
    let read = |offset: u64, buffer: &mut [u8]| {
        let part = bytes.get(offset as usize..offset as usize + buffer.len());
        part.map(|part| buffer.copy_from_slice(part)).is_some()
    };
    Image::find(bytes.len() as u64, &read)
}

/// A library with a read-only segment, code at 0x1040 and data.
fn elf(is_wide: bool) -> Builder {
    let mut file = Builder::default();
    let (class, header, entry) = if is_wide { (2, 64, 56) } else { (1, 52, 32) };
    file.bytes(0, &[0x7f, b'E', b'L', b'F', class, 1]);
    file.put(16, 2, 3);
    let fields = if is_wide {
        [(32, 8), (54, 2), (56, 2)]
    } else {
        [(28, 4), (42, 2), (44, 2)]
    };
    for ((at, width), number) in fields.into_iter().zip([header, entry, 4]) {
        file.put(at, width, number);
    }
    let notes = 0x800;
    let entries = [
        // Type, flags, offset, address, size in the file and in memory.
        [LOAD, 4, 0, 0, 0x900, 0x900],
        [NOTE, 4, notes, notes, 0x38, 0x38],
        [LOAD, 5, 0x1040, 0x2040, 0x500, 0x500],
        [LOAD, 6, 0x1600, 0x3600, 0x100, 0x1234],
    ];
    const LOAD: u64 = 1;
    const NOTE: u64 = 4;
    for (index, values) in entries.into_iter().enumerate() {
        let at = header as usize + index * entry as usize;
        let places = if is_wide {
            [0, 4, 8, 16, 32, 40]
        } else {
            [0, 24, 4, 8, 16, 20]
        };
        for (index, (place, value)) in places.into_iter().zip(values).enumerate() {
            let width = if is_wide && index > 1 { 8 } else { 4 };
            file.put(at + place, width, value);
        }
    }
    // Another note precedes the build ID.
    let at = notes as usize;
    file.put(at, 4, 4).put(at + 4, 4, 6).put(at + 8, 4, 1);
    file.bytes(at + 12, b"GNU\0").bytes(at + 16, &[9; 6]);
    file.put(at + 24, 4, 4)
        .put(at + 28, 4, 8)
        .put(at + 32, 4, 3);
    file.bytes(at + 36, b"GNU\0").bytes(at + 40, b"build-id");
    file.bytes(0x16ff, &[1]);
    file
}

#[test]
fn elf_files_have_a_build_id_and_a_place() {
    for is_wide in [false, true] {
        let file = elf(is_wide);
        let [image] = &file.find()[..] else {
            panic!("a library is an image");
        };
        assert_eq!(image.format, Format::Elf);
        assert_eq!(image.identity, b"build-id");
        assert_eq!(image.digest, Some(Sha256::digest(&file.0)));
        assert_eq!((image.preferred, image.size), (0, 0x5000));
        // A page of code starts before the segment.
        assert_eq!(image.base(0x7000_2000, 0x1000), Some(0x7000_0000));
        assert_eq!(image.base(0x7000_2040, 0x1040), Some(0x7000_0000));
        // Mapped data does not tell where the code is.
        assert_eq!(image.base(0x7000_0000, 0), None);
        assert_eq!(image.base(0x7000_3000, 0x1540), None);
    }
}

#[test]
fn incomplete_elf_files_are_no_images() {
    let whole = elf(true);
    for length in 0..0x120 {
        assert_eq!(find(&whole.0[..length]), [], "{length:#x}");
    }
    let change = |at: usize, value: u8| {
        let mut file = elf(true);
        file.0[at] = value;
        file.find()
    };
    // Big-endian, an object file, and an endless table.
    for (at, value) in [(5, 2), (16, 1), (55, 0xff), (39, 0xff)] {
        assert_eq!(change(at, value), [], "{at}");
    }
    // A damaged note only means that there is no identity.
    for at in [0x803, 0x807, 0x81b, 0x81f] {
        assert_eq!(change(at, 0xff)[0].identity, [], "{at:#x}");
    }
}

/// A program for one architecture.
fn macho(file: &mut Builder, start: usize) {
    file.put(start, 4, 0xfeed_facf);
    file.put(start + 16, 4, 4)
        .put(start + 20, 4, 3 * 72 + 24)
        .put(start + 32, 4, 0x1b)
        .put(start + 36, 4, 24)
        .bytes(start + 40, &[7; 16]);
    let segments: [(u64, u64, u64, u64, u64); 3] = [
        (0, 1 << 32, 0, 0, 0),
        (1 << 32, 0x8000, 0, 0x8000, 5),
        ((1 << 32) + 0x8000, 0x4000, 0x8000, 0x1000, 3),
    ];
    for (index, (address, size, offset, length, protection)) in segments.into_iter().enumerate() {
        let at = start + 56 + 72 * index;
        file.put(at, 4, 0x19).put(at + 4, 4, 72);
        for (index, value) in [address, size, offset, length].into_iter().enumerate() {
            file.put(at + 24 + 8 * index, 8, value);
        }
        file.put(at + 60, 4, protection);
    }
    file.bytes(start + 0x8fff, &[0]);
}

#[test]
fn mach_o_files_can_hold_several_images() {
    let mut file = Builder::default();
    macho(&mut file, 0);
    let single = file.find();
    assert_eq!(single.len(), 1);
    let image = &single[0];
    assert_eq!(
        (image.format, &image.identity[..]),
        (Format::MachO, &[7; 16][..])
    );
    assert_eq!((image.preferred, image.size), (1 << 32, 0xc000));
    assert_eq!(image.base(0x1_0400_0000, 0), Some(0x1_0400_0000));
    assert_eq!(image.base(0x1_0400_4000, 0x4000), Some(0x1_0400_0000));

    let mut file = Builder::default();
    file.bytes(0, &[0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 2]);
    for (index, start) in [0x4000usize, 0x1_0000].into_iter().enumerate() {
        file.bytes(8 + 20 * index + 8, &(start as u32).to_be_bytes());
        macho(&mut file, start);
    }
    let images = file.find();
    assert_eq!(images.len(), 2);
    let base = |offset| {
        let bases = images.iter().map(|image| image.base(0x5000_0000, offset));
        bases.collect::<Vec<_>>()
    };
    assert_eq!(base(0x4000), [Some(0x5000_0000), None]);
    assert_eq!(base(0x1_4000), [None, Some(0x4fff_c000)]);
    // The magic number of a Java class with version 52.
    assert_eq!(find(&[0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 52, 0, 0]), []);
}

#[test]
fn a_shared_cache_is_one_image() {
    let mut file = Builder::default();
    file.bytes(0, b"dyld_v1  arm64e\0");
    file.put(0x10, 4, 0x100).put(0x14, 4, 2);
    file.bytes(0x58, &[3; 16]);
    let mappings: [[u64; 3]; 2] = [[0x1_8000_0000, 0x4000, 0], [0x1_a000_0000, 0x8000, 0x4000]];
    for (index, numbers) in mappings.into_iter().enumerate() {
        for (field, number) in numbers.into_iter().enumerate() {
            file.put(0x100 + 32 * index + 8 * field, 8, number);
        }
        file.put(0x100 + 32 * index + 28, 4, if index == 0 { 5 } else { 3 });
    }
    let [image] = &file.find()[..] else {
        panic!("a cache is an image");
    };
    assert_eq!((image.format, image.digest), (Format::DyldCache, None));
    assert_eq!((image.preferred, image.size), (0x1_8000_0000, 0x2000_8000));
    assert_eq!(image.base(0x1_9000_0000, 0), Some(0x1_9000_0000));
}

/// A program whose debug directory is in its only section.
fn pe(is_wide: bool) -> Builder {
    let mut file = Builder::default();
    file.bytes(0, b"MZ").put(60, 4, 0x80);
    file.bytes(0x80, b"PE\0\0").put(0x86, 2, 1);
    let (magic, base, directories) = match is_wide {
        true => (0x20b, (24, 8, 0x1_4000_0000), 108),
        false => (0x10b, (28, 4, 0x40_0000), 92),
    };
    let length = directories + 4 + 16 * 8;
    file.put(0x88, 4, 0x1234_5678).put(0x94, 2, length as u64);
    let optional = 0x98;
    file.put(optional, 2, magic)
        .put(optional + base.0, base.1, base.2)
        .put(optional + 56, 4, 0x3000)
        .put(optional + directories, 4, 16)
        .put(optional + directories + 4 + 48, 4, 0x1100)
        .put(optional + directories + 4 + 52, 4, 56);
    let section = optional + length;
    for (at, number) in [(12, 0x1000), (16, 0x600), (20, 0x400), (36, 0x6000_0020)] {
        file.put(section + at, 4, number);
    }
    // The first entry of the directory is of another type.
    file.put(0x500 + 12, 4, 13);
    file.put(0x500 + 28 + 12, 4, 2)
        .put(0x500 + 28 + 24, 4, 0x700);
    file.bytes(0x700, b"RSDS").bytes(0x704, &[5; 16]);
    file.put(0x714, 4, 2).bytes(0x9ff, &[0]);
    file
}

#[test]
fn pe_files_have_the_identity_of_their_debug_information() {
    for is_wide in [false, true] {
        let mut file = pe(is_wide);
        let [image] = &file.find()[..] else {
            panic!("a program is an image");
        };
        let preferred = if is_wide { 0x1_4000_0000 } else { 0x40_0000 };
        assert_eq!((image.format, image.size), (Format::Pe, 0x3000));
        assert_eq!(image.preferred, preferred);
        assert_eq!(image.identity[..16], [5; 16]);
        assert_eq!(image.identity[16..], [2, 0, 0, 0]);
        assert_eq!(image.base(0x7000_1000, 0x400), Some(0x7000_0000));
        file.bytes(0x700, b"NB10");
        let identity = &file.find()[0].identity;
        assert_eq!(identity[..], [0x78, 0x56, 0x34, 0x12, 0, 0x30, 0, 0]);
    }
}

#[test]
fn damaged_files_are_read_safely() {
    let mut files = vec![elf(false).0, elf(true).0, pe(false).0, pe(true).0];
    let mut file = Builder::default();
    macho(&mut file, 0);
    files.push(file.0);
    for file in files {
        for at in 0..file.len().min(0x400) {
            for value in [0, 1, 0x7f, 0xff] {
                let mut file = file.clone();
                file[at] = value;
                for image in find(&file) {
                    image.base(0x1000, 0x1000);
                }
            }
        }
    }
}

#[test]
fn unreadable_files_are_no_images() {
    assert_eq!(Image::find(1 << 40, &|_, _| false), []);
    assert_eq!(find(b""), []);
    assert_eq!(find(b"#!/bin/sh\n"), []);
}
