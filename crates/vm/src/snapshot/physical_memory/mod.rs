//! Complete mapped backing, separately framed and checked before restore.
use super::stream::{FallibleBytes, compressed_limit};
use rax_core::error::{Error, Result};
use rax_digest::{OverlappedSha256, Sha256, digest_while};
use std::io::{Read, Write};
use std::sync::OnceLock;
#[cfg(test)]
use vm_memory::Bytes;
use vm_memory::{Address, GuestAddress, GuestMemory, GuestMemoryMmap, GuestMemoryRegion};
pub(super) const MAX_TOTAL: u64 = 68 * 1024 * 1024 * 1024;
const MAX_REGIONS: usize = 128;
const CHUNK: usize = OverlappedSha256::CHUNK;
const TAG: &[u8; 8] = b"RAXRAM01";
fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Emulator(format!("physical memory checkpoint: {message}"))
}
#[derive(Clone)]
struct Region {
    start: u64,
    size: u64,
    digest: [u8; 32],
    data: Vec<u8>,
}
/// Every mapped region, including backing outside reported RAM. Capture and
/// restore require callers to quiesce every independent CPU/DMA/RAM writer.
#[derive(Clone)]
pub struct PhysicalMemorySnapshot {
    regions: Vec<Region>,
    verified: OnceLock<[u8; 32]>,
    verified_projection: OnceLock<ProjectionKey>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ProjectionKey {
    physical: [u8; 32],
    projection: [u8; 32],
    reported: u64,
}
/// A checked immutable checkpoint/target pair. Only this module constructs it.
/// Caller-controlled writers/mapping changes must stay quiescent until commit.
pub(crate) struct PhysicalMemoryRestore<'a> {
    checkpoint: &'a PhysicalMemorySnapshot,
    /// Fingerprint that `checkpoint` was verified with. The borrow keeps the
    /// image unchanged until commit, so commit does not hash it again.
    fingerprint: [u8; 32],
    target: &'a GuestMemoryMmap,
}
impl PhysicalMemoryRestore<'_> {
    pub(crate) fn commit(self) -> Result<()> {
        self.checkpoint
            .write_verified(self.fingerprint, self.target)
    }
    /// The caller retains the mapping and all writer/controller guards through
    /// publication. All compressed input and destination extents were admitted
    /// by prepare_with_projection before entering this method.
    pub(crate) fn commit_in_scope(
        self,
        scope: &crate::memory::checkpoint::CheckpointPublication<'_>,
    ) -> Result<()> {
        self.checkpoint
            .visit_image(self.fingerprint, |address, bytes| {
                scope.write(address, bytes).map_err(invalid)
            })
    }
}
impl std::fmt::Debug for PhysicalMemorySnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhysicalMemorySnapshot")
            .field("layout", &self.layout().collect::<Vec<_>>())
            .finish_non_exhaustive()
    }
}
fn metadata(rows: &[(u64, u64, u64)]) -> Result<u64> {
    if rows.is_empty() || rows.len() > MAX_REGIONS {
        return Err(invalid("region count outside 1..=128"));
    }
    let mut end = 0u128;
    let mut total = 0u64;
    for &(start, size, compressed) in rows {
        if size == 0 || u128::from(start) < end {
            return Err(invalid("empty, unordered or overlapping region"));
        }
        end = u128::from(start) + u128::from(size);
        if end > (1u128 << 64) {
            return Err(invalid("physical address overflow"));
        }
        total = total
            .checked_add(size)
            .ok_or_else(|| invalid("size overflow"))?;
        if total > MAX_TOTAL || compressed > compressed_limit(size) {
            return Err(invalid("region or aggregate size exceeds limit"));
        }
    }
    Ok(total)
}
fn encoder(size: u64) -> Result<zstd::stream::write::Encoder<'static, FallibleBytes>> {
    let limit = usize::try_from(compressed_limit(size)).map_err(invalid)?;
    zstd::stream::write::Encoder::new(
        FallibleBytes {
            bytes: Vec::new(),
            limit,
        },
        3,
    )
    .map_err(invalid)
}
impl PhysicalMemorySnapshot {
    pub fn capture(memory: &GuestMemoryMmap) -> Result<Self> {
        Ok(Self::capture_inner(memory, None)?.0)
    }
    pub(crate) fn capture_with_projection(
        memory: &GuestMemoryMmap,
        reported: u64,
    ) -> Result<(Self, Vec<u8>)> {
        let (state, projection) = Self::capture_inner(memory, Some(reported))?;
        Ok((
            state,
            projection.ok_or_else(|| invalid("missing projection"))?,
        ))
    }
    fn capture_inner(
        memory: &GuestMemoryMmap,
        reported: Option<u64>,
    ) -> Result<(Self, Option<Vec<u8>>)> {
        #[cfg(unix)]
        if memory.iter().any(|r| r.prot() & libc::PROT_READ == 0) {
            return Err(invalid("source mapping is not readable"));
        }
        let layout: Vec<_> = memory
            .iter()
            .take(MAX_REGIONS + 1)
            .map(|r| (r.start_addr().raw_value(), r.len(), 0))
            .collect();
        metadata(&layout)?;
        let mut projection = reported.map(encoder).transpose()?;
        let mut covered = 0u64;
        let mut regions = Vec::new();
        regions.try_reserve_exact(layout.len()).map_err(invalid)?;
        for (start, size, _) in layout {
            let mut output = encoder(size)?;
            let mut digest = OverlappedSha256::new(size);
            let mut offset = 0u64;
            while offset < size {
                let n = (size - offset).min(CHUNK as u64) as usize;
                let address = start
                    .checked_add(offset)
                    .ok_or_else(|| invalid("address overflow"))?;
                let chunk = digest
                    .fill(|buffer| {
                        crate::memory::read_checkpoint_memory(memory, address, &mut buffer[..n])
                            .map(|()| n)
                    })
                    .map_err(invalid)?;
                output.write_all(chunk).map_err(invalid)?;
                if let (Some(reported), Some(projection)) = (reported, projection.as_mut()) {
                    if address < reported {
                        if address != covered {
                            return Err(invalid("reported projection has a hole"));
                        }
                        let count = (reported - address).min(n as u64) as usize;
                        projection.write_all(&chunk[..count]).map_err(invalid)?;
                        covered += count as u64;
                    }
                }
                offset += n as u64;
            }
            regions.push(Region {
                start,
                size,
                digest: digest.finalize(),
                data: output.finish().map_err(invalid)?.bytes,
            });
        }
        if reported.is_some_and(|n| n != covered) {
            return Err(invalid("reported projection is not backed"));
        }
        let projection = projection
            .map(|p| p.finish().map(|p| p.bytes).map_err(invalid))
            .transpose()?;
        let snapshot = Self::new(regions);
        // Both encoders consumed the same successfully read chunks. Successful
        // finish produces complete frames; the captured digests cover their
        // uncompressed contents. Cache only after all construction checks pass.
        if let (Some(reported), Some(projection)) = (reported, projection.as_ref()) {
            let key = snapshot.projection_key(projection, reported)?;
            let _ = snapshot.verified.set(key.physical);
            let _ = snapshot.verified_projection.set(key);
        } else {
            let _ = snapshot.verified.set(snapshot.fingerprint());
        }
        Ok((snapshot, projection))
    }

    fn new(regions: Vec<Region>) -> Self {
        Self {
            regions,
            verified: OnceLock::new(),
            verified_projection: OnceLock::new(),
        }
    }

    /// Include every declared extent, expected digest and compressed byte in
    /// cache identity. A changed image cannot inherit another image's proof.
    fn fingerprint(&self) -> [u8; 32] {
        let mut digest = Sha256::new();
        digest.update(b"RAXRAM01/verified\0");
        digest.update((self.regions.len() as u64).to_le_bytes());
        for region in &self.regions {
            digest.update(region.start.to_le_bytes());
            digest.update(region.size.to_le_bytes());
            digest.update(region.digest);
            digest.update((region.data.len() as u64).to_le_bytes());
            digest.update(&region.data);
        }
        digest.finalize()
    }
    /// Either image can be as large as guest RAM, so both are hashed at the same
    /// time.
    fn projection_key(&self, compressed: &[u8], reported: u64) -> Result<ProjectionKey> {
        let (projection, physical) =
            digest_while(compressed, || Ok::<_, Error>(self.fingerprint()))?;
        Ok(ProjectionKey {
            physical,
            projection,
            reported,
        })
    }
    pub fn layout(&self) -> impl ExactSizeIterator<Item = (u64, u64)> + '_ {
        self.regions.iter().map(|r| (r.start, r.size))
    }
    pub fn total_bytes(&self) -> u64 {
        self.regions.iter().map(|r| r.size).sum()
    }
    pub(super) fn validate_metadata(&self, media_bytes: u64) -> Result<()> {
        let rows: Vec<_> = self
            .regions
            .iter()
            .map(|r| (r.start, r.size, r.data.len() as u64))
            .collect();
        let total = metadata(&rows)?;
        if total.checked_add(media_bytes).is_none_or(|n| n > MAX_TOTAL) {
            return Err(invalid(
                "physical memory plus media exceeds aggregate limit",
            ));
        }
        Ok(())
    }
    /// Decode every region in order and pass its bytes to `visit`. Unless this
    /// image was verified before, the regions are also compared with their
    /// digests.
    ///
    /// The caller has validated the metadata and passes the fingerprint of this
    /// image, so that a large image is not hashed twice. A fingerprint stays
    /// valid as long as the image is borrowed.
    fn visit_image(
        &self,
        fingerprint: [u8; 32],
        mut visit: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        let needs_digest = self.verified.get() != Some(&fingerprint);
        let mut chunk = [0u8; CHUNK];
        for region in &self.regions {
            let mut decoder =
                zstd::stream::read::Decoder::new(region.data.as_slice()).map_err(invalid)?;
            decoder.window_log_max(27).map_err(invalid)?;
            let mut digest = needs_digest.then(|| OverlappedSha256::new(region.size));
            let mut offset = 0u64;
            loop {
                let remaining = region.size - offset;
                let wanted = remaining.min(CHUNK as u64 - 1) as usize + 1;
                let mut read = |buffer: &mut [u8]| decoder.read(&mut buffer[..wanted]);
                let bytes = match &mut digest {
                    Some(digest) => digest.fill(read),
                    None => read(&mut chunk).map(|n| &chunk[..n]),
                }
                .map_err(invalid)?;
                if bytes.is_empty() {
                    break;
                }
                if bytes.len() as u64 > remaining {
                    return Err(invalid("region exceeds declared size"));
                }
                visit(
                    region
                        .start
                        .checked_add(offset)
                        .ok_or_else(|| invalid("address overflow"))?,
                    bytes,
                )?;
                offset += bytes.len() as u64;
            }
            if offset != region.size {
                return Err(invalid("region size mismatch"));
            }
            if let Some(digest) = digest {
                if digest.finalize() != region.digest {
                    return Err(invalid("region SHA-256 mismatch"));
                }
            }
        }
        let _ = self.verified.set(fingerprint);
        Ok(())
    }
    /// Check all compressed bytes/digests without writing guest memory.
    pub fn verify(&self) -> Result<()> {
        self.verify_image().map(|_| ())
    }
    /// Verify the image and return its fingerprint.
    fn verify_image(&self) -> Result<[u8; 32]> {
        self.validate_metadata(0)?;
        let fingerprint = self.fingerprint();
        if self.verified.get() != Some(&fingerprint) {
            self.visit_image(fingerprint, |_, _| Ok(()))?;
        }
        Ok(fingerprint)
    }
    /// Verify the image and the reported projection. Return the fingerprint of
    /// the image.
    pub(super) fn verify_projection(&self, compressed: &[u8], reported: u64) -> Result<[u8; 32]> {
        self.validate_metadata(0)?;
        let key = self.projection_key(compressed, reported)?;
        if self.verified_projection.get() == Some(&key) {
            return Ok(key.physical);
        }
        let mut base = zstd::stream::read::Decoder::new(compressed).map_err(invalid)?;
        base.window_log_max(27).map_err(invalid)?;
        let mut expected = [0u8; CHUNK];
        let mut covered = 0u64;
        self.visit_image(key.physical, |address, bytes| {
            if address < reported {
                if address != covered {
                    return Err(invalid("reported projection has a hole"));
                }
                let n = (reported - address).min(bytes.len() as u64) as usize;
                base.read_exact(&mut expected[..n]).map_err(invalid)?;
                if bytes[..n] != expected[..n] {
                    return Err(invalid("reported and physical memory disagree"));
                }
                covered += n as u64;
            }
            Ok(())
        })?;
        if covered != reported || base.read(&mut expected[..1]).map_err(invalid)? != 0 {
            return Err(invalid("reported projection size mismatch"));
        }
        let _ = self.verified_projection.set(key);
        Ok(key.physical)
    }
    /// All layout/content failures precede the first guest write. The immutable
    /// checkpoint is then decoded again with bounded scratch space. Independent
    /// writers and host mapping faults are outside this transaction contract.
    pub fn restore(&self, memory: &GuestMemoryMmap) -> Result<()> {
        self.validate_target(memory)?;
        let fingerprint = self.verify_image()?;
        self.write_verified(fingerprint, memory)
    }
    pub(crate) fn prepare_with_projection<'a>(
        &'a self,
        memory: &'a GuestMemoryMmap,
        projection: &[u8],
        reported: u64,
    ) -> Result<PhysicalMemoryRestore<'a>> {
        self.validate_target(memory)?;
        let fingerprint = self.verify_projection(projection, reported)?;
        Ok(PhysicalMemoryRestore {
            checkpoint: self,
            fingerprint,
            target: memory,
        })
    }
    /// `fingerprint` is the result of verifying this image.
    fn write_verified(&self, fingerprint: [u8; 32], memory: &GuestMemoryMmap) -> Result<()> {
        let mut previous = [0u8; CHUNK];
        self.visit_image(fingerprint, |address, bytes| {
            // Equal bytes need no host write. This preserves sparse zero-backed
            // mappings without assuming that a fresh or reused target is zero.
            #[cfg(unix)]
            let readable = memory
                .find_region(GuestAddress(address))
                .is_some_and(|r| r.prot() & libc::PROT_READ != 0);
            #[cfg(not(unix))]
            let readable = true;
            if readable {
                crate::memory::read_checkpoint_memory(
                    memory,
                    address,
                    &mut previous[..bytes.len()],
                )
                .map_err(invalid)?;
                if previous[..bytes.len()] == *bytes {
                    return Ok(());
                }
            }
            crate::memory::reservations::write(memory, address, bytes).map_err(invalid)
        })
    }
    pub fn validate_target(&self, memory: &GuestMemoryMmap) -> Result<()> {
        #[cfg(unix)]
        if memory.iter().any(|r| r.prot() & libc::PROT_WRITE == 0) {
            return Err(invalid("destination mapping is not writable"));
        }
        if !self
            .layout()
            .eq(memory.iter().map(|r| (r.start_addr().raw_value(), r.len())))
        {
            return Err(invalid("destination physical layout mismatch"));
        }
        Ok(())
    }
    pub(super) fn encoded_len(&self) -> Result<u64> {
        self.validate_metadata(0)?;
        self.regions
            .iter()
            .try_fold(12 + 56 * self.regions.len() as u64, |n, r| {
                n.checked_add(r.data.len() as u64)
                    .ok_or_else(|| invalid("encoded size overflow"))
            })
    }
    pub(super) fn write_to(&self, writer: &mut impl Write) -> Result<()> {
        self.validate_metadata(0)?;
        writer.write_all(TAG).map_err(invalid)?;
        writer
            .write_all(&(self.regions.len() as u32).to_le_bytes())
            .map_err(invalid)?;
        for r in &self.regions {
            writer.write_all(&r.start.to_le_bytes()).map_err(invalid)?;
            writer.write_all(&r.size.to_le_bytes()).map_err(invalid)?;
            writer.write_all(&r.digest).map_err(invalid)?;
            writer
                .write_all(&(r.data.len() as u64).to_le_bytes())
                .map_err(invalid)?;
        }
        for r in &self.regions {
            writer.write_all(&r.data).map_err(invalid)?;
        }
        Ok(())
    }
    pub(super) fn read_from(reader: &mut impl Read, length: u64, media_bytes: u64) -> Result<Self> {
        let mut reader = reader.take(length);
        let mut tag = [0; 8];
        reader.read_exact(&mut tag).map_err(invalid)?;
        if &tag != TAG {
            return Err(invalid("bad region tag"));
        }
        let mut count = [0; 4];
        reader.read_exact(&mut count).map_err(invalid)?;
        let count = u32::from_le_bytes(count) as usize;
        if count == 0 || count > MAX_REGIONS || length < 12 + count as u64 * 56 {
            return Err(invalid("invalid region table length/count"));
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(count).map_err(invalid)?;
        let mut total_length = 12 + count as u64 * 56;
        for _ in 0..count {
            let mut raw = [0; 56];
            reader.read_exact(&mut raw).map_err(invalid)?;
            let start = u64::from_le_bytes(raw[..8].try_into().unwrap());
            let size = u64::from_le_bytes(raw[8..16].try_into().unwrap());
            let digest: [u8; 32] = raw[16..48].try_into().unwrap();
            let compressed = u64::from_le_bytes(raw[48..].try_into().unwrap());
            total_length = total_length
                .checked_add(compressed)
                .ok_or_else(|| invalid("encoded size overflow"))?;
            rows.push((start, size, digest, compressed));
        }
        let extents: Vec<_> = rows.iter().map(|&(s, n, _, c)| (s, n, c)).collect();
        let total = metadata(&extents)?;
        if total.checked_add(media_bytes).is_none_or(|n| n > MAX_TOTAL) || total_length != length {
            return Err(invalid("aggregate size or encoded length mismatch"));
        }
        let mut regions = Vec::new();
        regions.try_reserve_exact(count).map_err(invalid)?;
        for (start, size, digest, compressed) in rows {
            let count = usize::try_from(compressed).map_err(invalid)?;
            let mut data = Vec::new();
            data.try_reserve_exact(count).map_err(invalid)?;
            data.resize(count, 0);
            reader.read_exact(&mut data).map_err(invalid)?;
            regions.push(Region {
                start,
                size,
                digest,
                data,
            });
        }
        Ok(Self::new(regions))
    }
}

#[cfg(test)]
mod cache_tests;
#[cfg(test)]
mod digest_tests;
