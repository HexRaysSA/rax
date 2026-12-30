//! Shows the memory of a process to a recording.

use rax_record::session::{Extent, GuestMemory};
use rax_user_core::mm::{AddressSpace, Backing};

/// The memory that only the process itself changes.
///
/// Another process can store to a shared mapping at any time. Pages of a file
/// that the process has not used yet are left out as well: what they have is in
/// the file, which can be much larger than the recording.
pub(super) struct Private<'a>(pub &'a AddressSpace);

impl GuestMemory for Private<'_> {
    fn extents(&self) -> Vec<Extent> {
        let mut extents = Vec::new();
        for vma in self.0.vma_snapshot() {
            let is_anonymous = match vma.backing {
                _ if vma.shared => continue,
                Backing::Shared { .. } => continue,
                Backing::Anonymous => true,
                Backing::Source { .. } => false,
            };
            let mut last = vma.start;
            let mut add = |start: u64, end: u64, is_zero: bool| {
                if start < end && (is_anonymous || !is_zero) {
                    extents.push(Extent {
                        start,
                        end,
                        is_zero,
                    });
                }
            };
            for (start, end) in self.0.resident_ranges(vma.start, vma.end) {
                add(last, start, true);
                add(start, end, false);
                last = end;
            }
            add(last, vma.end, true);
        }
        extents
    }

    fn read(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.0.read_raw(address, bytes).is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_user_core::mm::{BytesSource, Mapping, PageSource, Perms, SpaceConfig};
    use std::sync::Arc;

    const PAGE: u64 = 4096;

    #[test]
    fn only_used_pages_have_contents() {
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 40,
            arena_bytes: 1 << 20,
            reserved_phys: Vec::new(),
        })
        .unwrap();
        let memory = || Mapping::anonymous(Perms::READ | Perms::WRITE);
        space.map(0x10000, 4 * PAGE, memory()).unwrap();
        // Nobody can use this, but it is not unknown.
        let reserved = Mapping::anonymous(Perms::empty());
        space.map(1 << 32, 1 << 34, reserved).unwrap();
        let shared = Mapping {
            shared: true,
            ..memory()
        };
        space.map(0x20000, PAGE, shared).unwrap();
        let source: Arc<dyn PageSource> = Arc::new(BytesSource::new(vec![5; 0x2000].into()));
        let file = Mapping {
            backing: Backing::Source { source, offset: 0 },
            ..Mapping::anonymous(Perms::READ)
        };
        space.map(0x30000, 2 * PAGE, file).unwrap();
        for address in [0x11000, 0x12ff0, 0x20000] {
            space.write_raw(address, &[7; 8]).unwrap();
        }
        space.read_raw(0x31000, &mut [0; 1]).unwrap();

        let memory = Private(&space);
        let extents = memory.extents().into_iter();
        let extents = extents.map(|extent| (extent.start, extent.end, extent.is_zero));
        let expected = [
            (0x10000, 0x11000, true),
            (0x11000, 0x13000, false),
            (0x13000, 0x14000, true),
            (0x31000, 0x32000, false),
            (1 << 32, (1 << 32) + (1 << 34), true),
        ];
        assert_eq!(extents.collect::<Vec<_>>(), expected);
        let mut bytes = [0; 0x1000];
        assert!(memory.read(0x12000, &mut bytes));
        assert_eq!((bytes[0xfef], bytes[0xff0], bytes[0xff8]), (0, 7, 0));
        assert!(!memory.read(0x40000, &mut bytes));
    }
}
