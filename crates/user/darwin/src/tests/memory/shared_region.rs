//! The dyld shared region mapped from a supplied cache.

use super::harness::{ENTRY, process_with_profile};
use crate::abi::{DarwinAbi, Errno, tables::nr};
use crate::arch::Rv;
use crate::fd::OpenFile;
use crate::syscall::{Ctx, bsd};
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn embedded_shared_region_maps_supplied_cache_before_reading_slide_info() {
    for abi in [DarwinAbi::X86_64, DarwinAbi::Arm64] {
        let mut p = process_with_profile(abi, true);
        let (_, mut thread) = p.proc.threads.pop_first().unwrap();
        let buf = thread.cpu.sp() - 2048;
        let mut ctx = Ctx {
            proc: &mut p.proc,
            thread: &mut thread,
            nr: 0,
            pc: ENTRY,
        };
        let page = ctx.proc.vm.page;
        let base = 0x2_0000_0000u64;
        let mut bytes = vec![0u8; 2 * page as usize];
        bytes[8..16].copy_from_slice(&0x10u64.to_le_bytes());
        let info = &mut bytes[page as usize..];
        info[0..4].copy_from_slice(&5u32.to_le_bytes());
        info[4..8].copy_from_slice(&(page as u32).to_le_bytes());
        info[8..12].copy_from_slice(&1u32.to_le_bytes());
        info[16..24].copy_from_slice(&0x1_8000_0000u64.to_le_bytes());
        info[24..26].copy_from_slice(&8u16.to_le_bytes());
        let bytes: Arc<[u8]> = bytes.into();
        let files = rax_user_core::supplied_fs::Files::new(BTreeMap::from([(
            "/cache".into(),
            bytes.clone(),
        )]))
        .unwrap();
        let (path, entry) = files.lookup("/cache").unwrap();
        let ino = entry.ino;
        let fd = ctx
            .proc
            .fds
            .install(Arc::new(OpenFile::supplied(path, entry)), false, 0, 256)
            .unwrap();
        let mut fraw = [0; 12];
        fraw[..4].copy_from_slice(&(fd as i32).to_le_bytes());
        fraw[4..8].copy_from_slice(&2u32.to_le_bytes());
        ctx.write(buf, &fraw).unwrap();
        let mut maps = Vec::new();
        for (address, offset, slide_size, slide_start) in
            [(base, 0, 26, base + page), (base + page, page, 0, 0)]
        {
            for n in [address, page, offset, slide_size, slide_start] {
                maps.extend_from_slice(&n.to_le_bytes());
            }
            maps.extend_from_slice(&1u32.to_le_bytes());
            maps.extend_from_slice(&1u32.to_le_bytes());
        }
        ctx.write(buf + 128, &maps).unwrap();
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SHARED_REGION_CHECK_NP,
                &[buf + 256, 0, 0, 0, 0, 0, 0, 0]
            ),
            Err(Errno::ENOMEM)
        );
        ctx.write_u32(buf, 0).unwrap(); // Captured stdin cannot back a cache mapping.
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SHARED_REGION_MAP_AND_SLIDE_2_NP,
                &[1, buf, 2, buf + 128, 0, 0, 0, 0]
            ),
            Err(Errno::EPERM)
        );
        assert!(ctx.proc.space.vma_at(base).is_none());
        ctx.write_u32(buf, fd as u32).unwrap();
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SHARED_REGION_MAP_AND_SLIDE_2_NP,
                &[1, buf, 2, buf + 128, 0, 0, 0, 0]
            ),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u64(base + 8).unwrap(), 0x1_8000_0010);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 0x10);
        assert_eq!(
            ctx.proc.space.vma_at(base).unwrap().backing.identity().ino,
            ino
        );
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SHARED_REGION_CHECK_NP,
                &[buf + 256, 0, 0, 0, 0, 0, 0, 0]
            ),
            Ok(Rv::one(0))
        );
        assert_eq!(ctx.read_u64(buf + 256).unwrap(), base);
        assert_eq!(
            bsd::call(&mut ctx, nr::SHARED_REGION_CHECK_NP, &[0; 8]),
            Ok(Rv::one(0))
        );
        assert!(ctx.proc.shared_region.is_none());
        assert!(ctx.proc.space.vma_at(base).is_none());
        assert!(ctx.proc.space.vma_at(base + page).is_none());
        ctx.write_u32(buf, u32::MAX).unwrap();
        ctx.write_u32(buf + 4, 1).unwrap();
        ctx.write_u64(buf + 136, ctx.proc.config.arena_bytes + page)
            .unwrap();
        assert_eq!(
            bsd::call(
                &mut ctx,
                nr::SHARED_REGION_MAP_AND_SLIDE_2_NP,
                &[1, buf, 1, buf + 128, 0, 0, 0, 0]
            ),
            Err(Errno::ENOMEM)
        );
        assert!(ctx.proc.space.vma_at(base).is_none());
    }
}
