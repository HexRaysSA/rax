//! Recognizes guest RAM that nobody has used yet.
//!
//! macOS gives an anonymous page memory at the first access, also for a load. A
//! checkpoint that reads the padding behind the RAM of a small machine would so
//! make another 4 GiB resident, in the source and in the restored machine.

use std::io;

use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};

/// The number of pages that one query covers.
const QUERIED_PAGES: usize = 64;

/// Whether the `length` bytes at `address` belong to private memory of which no
/// page was ever accessed. Such bytes are zero.
///
/// The caller excludes concurrent writers.
pub(super) fn is_untouched(memory: &GuestMemoryMmap, address: u64, length: usize) -> bool {
    let Some(region) = memory.find_region(GuestAddress(address)) else {
        return false;
    };
    let is_private = region.flags() & libc::MAP_ANON != 0 && region.file_offset().is_none();
    let offset = address - region.start_addr().0;
    if !is_private || length == 0 || region.len() - offset < length as u64 {
        return false;
    }
    let page = page_size();
    let start = region.as_ptr() as usize + offset as usize;
    let first = start & !(page - 1);
    let last = (start + length - 1) & !(page - 1);
    let pages = (last - first) / page + 1;
    (0..pages).step_by(QUERIED_PAGES).all(|index| {
        let count = (pages - index).min(QUERIED_PAGES);
        matches!(has_used_page(first + index * page, count), Ok(false))
    })
}

fn page_size() -> usize {
    // SAFETY: `sysconf` reads a constant of the system.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(size).expect("the page size is a positive number")
}

/// Whether one of the `count` pages at the page address `start` is resident, has
/// been paged out or belongs to a file.
fn has_used_page(start: usize, count: usize) -> io::Result<bool> {
    /// The only property of an anonymous page that was never accessed.
    const MINCORE_ANONYMOUS: u8 = 0x80;
    let mut states = [0u8; QUERIED_PAGES];
    // SAFETY: `mincore` does not access the pages and reports an error if they
    // are not mapped. It writes one byte for each of the `count` pages, for
    // which `states` has room.
    let result = unsafe {
        libc::mincore(
            start as *const libc::c_void,
            count * page_size(),
            states[..count].as_mut_ptr().cast(),
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(states[..count]
        .iter()
        .any(|&state| state != MINCORE_ANONYMOUS))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::read_checkpoint_memory;
    use crate::reservations::MemoryDomain;
    use vm_memory::Bytes;

    const SIZE: usize = 1 << 20;

    #[test]
    fn a_page_is_untouched_until_its_first_access() {
        // The page size of Apple silicon. It also applies to a process under
        // Rosetta, which reports 4096 bytes.
        let page = 16384;
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), SIZE)]).unwrap();
        assert!(is_untouched(&memory, 0, SIZE));
        assert!(is_untouched(&memory, 3, SIZE - 3));
        assert!(!is_untouched(&memory, 3, SIZE - 2), "beyond the end");

        let mut bytes = [0; 1];
        memory
            .read_slice(&mut bytes, GuestAddress(5 * page))
            .unwrap();
        memory
            .write_slice(&[1], GuestAddress(9 * page - 1))
            .unwrap();
        for index in 0..SIZE as u64 / page {
            let is_used = index == 5 || index == 8;
            // An Intel host has four pages here, of which only one was used.
            let is_whole = is_untouched(&memory, index * page, page as usize);
            assert_eq!(is_whole, !is_used, "page {index}");
        }
        assert!(is_untouched(&memory, 0, 5 * page as usize));
        assert!(!is_untouched(&memory, 0, 5 * page as usize + 1));
        let rest = SIZE - 9 * page as usize;
        assert!(!is_untouched(&memory, 9 * page - 1, rest));
        assert!(is_untouched(&memory, 9 * page, rest));
    }

    /// The pages of the file are not resident, but contain data.
    #[test]
    fn a_page_of_a_file_is_not_untouched() {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), SIZE)]).unwrap();
        let path = std::env::temp_dir().join(format!("rax-untouched-{}", std::process::id()));
        std::fs::write(&path, vec![0x5a; page_size()]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let start = memory.iter().next().unwrap().as_ptr();
        // SAFETY: the file replaces the first page of the region, which this
        // test owns and does not access at the same time.
        let mapped = unsafe {
            libc::mmap(
                start.cast(),
                page_size(),
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_FIXED,
                std::os::fd::AsRawFd::as_raw_fd(&file),
                0,
            )
        };
        assert_eq!(mapped, start.cast());
        assert!(!is_untouched(&memory, 0, 1));
        let mut bytes = [0; 1];
        read_checkpoint_memory(&memory, 0, &mut bytes).unwrap();
        assert_eq!(bytes, [0x5a]);
    }

    #[test]
    fn a_checkpoint_leaves_untouched_pages_without_memory() {
        let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), SIZE)]).unwrap();
        let mut bytes = vec![0xff; SIZE];
        read_checkpoint_memory(&memory, 0, &mut bytes).unwrap();
        assert_eq!(bytes, vec![0; SIZE]);
        assert!(is_untouched(&memory, 0, SIZE));

        let domain = MemoryDomain::for_memory(&memory);
        domain.freeze().write(0, &bytes).unwrap();
        assert!(is_untouched(&memory, 0, SIZE), "restored zeros");
        bytes[SIZE - 1] = 1;
        domain.freeze().write(0, &bytes).unwrap();
        assert!(!is_untouched(&memory, 0, SIZE));
        assert!(is_untouched(&memory, 0, SIZE / 2));
        let mut restored = vec![0xff; SIZE];
        read_checkpoint_memory(&memory, 0, &mut restored).unwrap();
        assert_eq!(restored, bytes);
    }
}
