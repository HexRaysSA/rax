//! Describes an address space to a recording.

use rax_record::image::Image;
use rax_record::session::{Loaded, Region, Source};
use rax_record::system::Access;
use rax_user_core::mm::{AddressSpace, Backing, PageSource, Perms, Vma, WrittenImage};
use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError, Weak};

/// The regions of `space` in ascending order.
pub(super) fn regions(space: &AddressSpace) -> Vec<Region> {
    let (vmas, images) = space.layout();
    let mut regions: Vec<Region> = vmas.iter().map(region).collect();
    for written in images {
        let end = written.base.saturating_add(written.size);
        let first = regions.partition_point(|region| region.end <= written.base);
        // Its loader knows more about the image than any file that is mapped.
        if let Some(region) = regions.get_mut(first).filter(|region| region.start < end) {
            region.image = Some(Loaded {
                base: written.base,
                path: Arc::clone(&written.path),
                image: image_of(&written),
            });
        }
    }
    regions
}

fn region(vma: &Vma) -> Region {
    let rights = [
        (Perms::READ, Access::READ),
        (Perms::WRITE, Access::WRITE),
        (Perms::EXEC, Access::EXECUTE),
    ];
    let access = rights
        .into_iter()
        .filter(|(right, _)| vma.perms.contains(*right))
        .fold(Access::default(), |access, (_, right)| access.with(right));
    let (source, image) = match &vma.backing {
        Backing::Anonymous => (None, None),
        Backing::Source { source, offset } => {
            let identity = source.identity();
            // Contents without a file have no identity.
            let file = match (identity.dev, identity.ino) {
                (0, 0) => [0, address_of(Arc::as_ptr(source))],
                (device, inode) => [device, inode],
            };
            let image = vma
                .perms
                .contains(Perms::EXEC)
                .then(|| loaded(vma, source, *offset))
                .flatten();
            let offset = *offset;
            (Some(Source { file, offset }), image)
        }
        Backing::Shared { object, offset } => {
            let identity = object.identity();
            let file = [identity.dev, identity.ino];
            let offset = *offset;
            (Some(Source { file, offset }), None)
        }
    };
    Region {
        start: vma.start,
        end: vma.end,
        access: match vma.shared {
            true => access.with(Access::SHARED),
            false => access,
        },
        name: vma.name.clone(),
        source,
        image,
    }
}

/// The image whose code is mapped from `offset` of a file.
fn loaded(vma: &Vma, source: &Arc<dyn PageSource>, offset: u64) -> Option<Loaded> {
    let images = images_of(source);
    let base = |image: &Arc<Image>| Some((image.base(vma.start, offset)?, Arc::clone(image)));
    let (base, image) = images.iter().find_map(base)?;
    Some(Loaded {
        base,
        image,
        path: vma.name.clone().unwrap_or_default(),
    })
}

/// The images in a file.
type Images = Arc<[Arc<Image>]>;

/// Images of the files that are mapped, by the address of their source. The
/// address belongs to the source as long as there is a reference to it.
static MAPPED: Mutex<Option<HashMap<u64, (Weak<dyn PageSource>, Images)>>> = Mutex::new(None);
/// Images of the files that a loader has read, by their path on the host.
static READ: Mutex<Option<HashMap<Arc<Path>, Arc<Image>>>> = Mutex::new(None);

fn address_of(source: *const dyn PageSource) -> u64 {
    source.cast::<()>() as usize as u64
}

fn images_of(source: &Arc<dyn PageSource>) -> Images {
    let key = address_of(Arc::as_ptr(source));
    let mut mapped = MAPPED.lock().unwrap_or_else(PoisonError::into_inner);
    let mapped = mapped.get_or_insert_default();
    if let Some((_, images)) = mapped.get(&key) {
        return Arc::clone(images);
    }
    mapped.retain(|_, (source, _)| source.strong_count() != 0);
    let read = |offset, buffer: &mut [u8]| {
        let mut done = 0;
        while done < buffer.len() {
            match source.read_at(offset + done as u64, &mut buffer[done..]) {
                Ok(0) | Err(_) => return false,
                Ok(length) => done += length,
            }
        }
        true
    };
    let images = Image::find(source.len(), &read);
    let images: Images = images.into_iter().map(Arc::new).collect();
    mapped.insert(key, (Arc::downgrade(source), Arc::clone(&images)));
    images
}

fn image_of(written: &WrittenImage) -> Arc<Image> {
    let unknown = || {
        let mut image = Image::default();
        image.preferred = written.base;
        image.size = written.size;
        Arc::new(image)
    };
    let Some(path) = &written.file else {
        return unknown();
    };
    let mut known = READ.lock().unwrap_or_else(PoisonError::into_inner);
    let known = known.get_or_insert_default();
    let image = known.entry(Arc::clone(path));
    Arc::clone(image.or_insert_with(|| read_image(path).map_or_else(|_| unknown(), Arc::new)))
}

fn read_image(path: &Path) -> io::Result<Image> {
    let bytes = std::fs::read(path)?;
    let read = |offset: u64, buffer: &mut [u8]| {
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = start.saturating_add(buffer.len());
        let part = bytes.get(start..end);
        part.map(|part| buffer.copy_from_slice(part)).is_some()
    };
    let images = Image::find(bytes.len() as u64, &read);
    images
        .into_iter()
        .next()
        .ok_or(io::ErrorKind::InvalidData.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_user_core::mm::{BytesSource, Mapping, SpaceConfig};

    const PAGE: u64 = 4096;

    fn space() -> AddressSpace {
        AddressSpace::new(SpaceConfig {
            va_limit: 1 << 40,
            arena_bytes: 1 << 20,
            reserved_phys: Vec::new(),
        })
        .unwrap()
    }

    /// An ELF library whose only segment is code at 0x2000.
    fn library() -> Vec<u8> {
        let mut file = vec![0u8; 0x1800];
        file[..6].copy_from_slice(&[0x7f, b'E', b'L', b'F', 2, 1]);
        let mut put = |at: usize, number: u64| {
            file[at..at + 8].copy_from_slice(&number.to_le_bytes());
        };
        put(16, 3);
        put(32, 64);
        put(54, 56 | 1 << 16);
        put(64, 1 | 5 << 32);
        for (at, number) in [(8, 0x1000), (16, 0x2000), (32, 0x800), (40, 0x3000)] {
            put(64 + at, number);
        }
        file
    }

    #[test]
    fn regions_show_what_is_mapped() {
        let space = space();
        let source: Arc<dyn PageSource> = Arc::new(BytesSource::new(library().into()));
        let mapping = |perms, offset| Mapping {
            backing: Backing::Source {
                source: Arc::clone(&source),
                offset,
            },
            ..Mapping::anonymous(perms).named("/lib/x.so")
        };
        let read = Perms::READ;
        space.map(0x10000, PAGE, mapping(read, 0)).unwrap();
        let code = mapping(read | Perms::EXEC, 0x1000);
        space.map(0x12000, PAGE, code).unwrap();
        let stack = Mapping {
            shared: true,
            ..Mapping::anonymous(read | Perms::WRITE)
        };
        space.map(0x20000, 2 * PAGE, stack).unwrap();

        let regions = regions(&space);
        let places = regions.iter().map(|region| (region.start, region.end));
        let expected = [(0x10000, 0x11000), (0x12000, 0x13000), (0x20000, 0x22000)];
        assert_eq!(places.collect::<Vec<_>>(), expected);
        let access = regions.iter().map(|region| region.access.0);
        assert_eq!(access.collect::<Vec<_>>(), [1, 5, 11]);
        assert_eq!(regions[0].name.as_deref(), Some("/lib/x.so"));
        let sources = regions.iter().map(|region| region.source);
        let sources: Vec<Option<Source>> = sources.collect();
        assert_eq!(sources[0].unwrap().file, sources[1].unwrap().file);
        assert_eq!(sources[1].unwrap().offset, 0x1000);
        assert_eq!(sources[2], None);

        let image = regions[1].image.as_ref().unwrap();
        assert_eq!((image.base, &*image.path), (0x12000, "/lib/x.so"));
        assert_eq!((image.image.preferred, image.image.size), (0x2000, 0x3000));
        assert!(regions[0].image.is_none() && regions[2].image.is_none());
        // The file is read once.
        let again = images_of(&source);
        assert!(Arc::ptr_eq(&again[0], &image.image));
    }

    #[test]
    fn written_images_are_known_while_they_are_mapped() {
        let space = space();
        let memory = || Mapping::anonymous(Perms::READ | Perms::EXEC);
        space.map(0x10000, 4 * PAGE, memory()).unwrap();
        space.note_image(WrittenImage {
            base: 0x10000,
            size: 4 * PAGE,
            path: r"C:\x.dll".into(),
            file: None,
        });
        space.protect(0x10000, PAGE, Perms::READ).unwrap();
        let found = regions(&space);
        assert_eq!(found.len(), 2);
        let image = found[0].image.as_ref().unwrap();
        assert_eq!((image.base, image.image.size), (0x10000, 4 * PAGE));
        assert!(found[1].image.is_none());
        let before = space.layout_epoch();
        space.unmap(0x10000, PAGE).unwrap();
        assert_ne!(space.layout_epoch(), before);
        assert!(regions(&space)[0].image.is_none());
    }
}
